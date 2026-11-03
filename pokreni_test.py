"""
pokreni_test.py - automatski pušta sva pitanja iz Excela kroz isti RAG sistem kao aplikacija
i upisuje SVE (odgovor, dohvaćeni segmenti, vrijeme, CPU, RAM, tokeni) u CSV.

PRIMJER (u LM Studiju je učitan Mistral i pokrenut server):
    python pokreni_test.py --model "Mistral-7B-Instruct-v0.3-Q4_K_M" --pdf pdf_korpus --pitanja pitanja_pilot.xlsx

Kontrolni eksperiment (RAG i bez RAG-a):
    python pokreni_test.py --model "..." --uslov oba

Način pretrage i ostale promjene (svaka kombinacija dobija svoj folder u rezultati/):
    python pokreni_test.py --model "..." --pitanja pitanja_150.xlsx --pretraga hibridna --chunk 500 --top-k 5

Svaki pokret piše u rezultati/<model>__<pretraga>__<emb>__c<chunk>_o<overlap>__k<k>__<uslov>/ :
    odgovori.csv, konfiguracija.json, metrike.json
a jedan red po pokretu se dodaje u rezultati/sve_konfiguracije.csv.

KORAK 5 (ponavljanja mjerenja): isti pokret na podskupu pitanja, pet ponavljanja, zagrijavanje pravim pitanjima:
    python pokreni_test.py --model "..." --pitanja pitanja_150.xlsx --pretraga hibridna --chunk 400 --overlap 100 --top-k 5 ^
        --emb intfloat/multilingual-e5-small --podskup 20 --ponavljanja 5 --zagrijavanje-pitanja 2
    (podskup se bira stratificirano po kategoriji i isti je za sve modele; folder dobija nastavak __podskup20)
    Analiza: python analiza_ponavljanja.py

Ako se prekine (Ctrl+C, nestanak struje...), samo ga ponovo pokreni istom komandom:
već odrađena pitanja se preskaču.

Ulazni Excel - kolone: id | pitanje | referentni_odgovor | dokument | stranica | kategorija | ima_odgovor | domena
(dokument i stranica nisu obavezni; ako ih nema, ne računa se 'retrieval_hit')
"""
import argparse
import csv
import json
import os
import random
import re
import statistics
import sys
import time
from datetime import datetime

import pandas as pd
import psutil

import rag_pipeline as rp
from embeddings import Embedder
from experiment_log import LOG_DIR, log_row
from llm_client import generate_full, list_models
from metrics import LM_KEYWORDS, MetricsTracker
from vector_store import ChromaStore


def load_questions(path):
    df = pd.read_excel(path, dtype=str).fillna("")
    df.columns = [str(c).strip().lower() for c in df.columns]
    for need in ("id", "pitanje"):
        if need not in df.columns:
            raise SystemExit(f"U {path} nedostaje kolona '{need}'.")
    for opt in ("referentni_odgovor", "dokument", "stranica", "kategorija", "ima_odgovor", "domena"):
        if opt not in df.columns:
            df[opt] = ""
    df = df[df["pitanje"].str.strip() != ""].reset_index(drop=True)
    return df


def stratified_subset(df, n, seed=42):
    """Stratificiran, ponovljiv izbor n pitanja po koloni 'kategorija' (metoda najvećih ostataka).
    Ne zavisi od modela: isti fajl pitanja + isti seed = isti podskup. Redoslijed je kao u Excelu."""
    if n <= 0 or n >= len(df):
        return df
    groups = {k: list(g.index) for k, g in df.groupby(df["kategorija"].replace("", "bez-kategorije"), sort=True)}
    exact = {k: n * len(v) / len(df) for k, v in groups.items()}
    take = {k: int(x) for k, x in exact.items()}
    left = n - sum(take.values())
    for k in sorted(exact, key=lambda k: (exact[k] - take[k], len(groups[k])), reverse=True)[:left]:
        take[k] += 1
    rng = random.Random(seed)
    chosen = []
    for k in sorted(groups):
        chosen += rng.sample(groups[k], take[k])
    return df.loc[sorted(chosen)].reset_index(drop=True)


def done_keys(log_path):
    keys = set()
    if not os.path.exists(log_path):
        return keys
    with open(log_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            keys.add((r.get("model"), r.get("uslov"), str(r.get("ponavljanje")), str(r.get("question_id")),
                      str(r.get("chunk_size")), str(r.get("top_k")), r.get("embedder"),
                      str(r.get("strip_repeated")), str(r.get("pretraga"))))
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="oznaka modela koja ide u log (npr. Mistral-7B-Instruct-v0.3-Q4_K_M)")
    ap.add_argument("--pdf", default="pdf_korpus")
    ap.add_argument("--pitanja", default="pitanja_pilot.xlsx")
    ap.add_argument("--uslov", choices=["rag", "bez_rag", "oba"], default="rag")
    ap.add_argument("--ponavljanja", type=int, default=1)
    ap.add_argument("--max-pitanja", type=int, default=0, help="0 = sva pitanja")
    ap.add_argument("--izlaz", default=None,
                    help="putanja CSV-a; default: automatski folder rezultati/<konfiguracija>/odgovori.csv")
    ap.add_argument("--pretraga", choices=["vektorska", "bm25", "hibridna"], default="vektorska")
    ap.add_argument("--ocisti-podnozja", action="store_true", help="ukloni ponavljana podnožja slajdova")
    ap.add_argument("--chunk", type=int, default=rp.CONFIG["chunk_size"])
    ap.add_argument("--overlap", type=int, default=None, help="default: 25%% veličine segmenta")
    ap.add_argument("--top-k", type=int, default=rp.CONFIG["top_k"])
    ap.add_argument("--emb", default=rp.CONFIG["embedder"])
    ap.add_argument("--lm-kljucne-rijeci", nargs="+", default=list(LM_KEYWORDS),
                    help="dijelovi imena procesa LM Studija (provjeri sa check_lmstudio.py)")
    ap.add_argument("--bez-zagrijavanja", action="store_true")
    ap.add_argument("--podskup", type=int, default=0,
                    help="Korak 5: koristi stratificiran podskup od N pitanja (0 = sva); isti za sve modele")
    ap.add_argument("--podskup-seed", type=int, default=42)
    ap.add_argument("--zagrijavanje-pitanja", type=int, default=0,
                    help="zagrijavanje s N pravih pitanja iz podskupa (puni RAG prompt, ne bilježi se); uz osnovno zagrijavanje")
    ap.add_argument("--pauza-s", type=int, default=0, help="pauza (s) između ponavljanja, da se sistem stabilizira")
    ap.add_argument("--model-gb", type=float, default=None,
                    help="veličina fajla modela na disku u GB (upiši ručno; ide u konfiguracija.json)")
    ap.add_argument("--gpu-offload", default="",
                    help="postavka 'GPU offload' u LM Studiju za ovaj model (npr. 'auto', '0', '20/32'); ide u konfiguracija.json")
    args = ap.parse_args()

    cfg = dict(rp.CONFIG)
    cfg.update(embedder=args.emb, chunk_size=args.chunk, top_k=args.top_k,
               overlap=args.overlap if args.overlap is not None else int(args.chunk * 0.25),
               strip_repeated=args.ocisti_podnozja)
    if args.chunk == 800 and args.overlap is None:
        cfg["overlap"] = 200

    out_dir = None
    if args.izlaz is None:
        slug = lambda x: re.sub(r"[^A-Za-z0-9.\-]+", "-", str(x)).strip("-")
        name = (f"{slug(args.model)}__{args.pretraga}__{slug(cfg['embedder'])}__c{cfg['chunk_size']}_o{cfg['overlap']}"
                f"__k{cfg['top_k']}__{args.uslov}" + ("__bez-podnozja" if cfg["strip_repeated"] else "")
                + (f"__podskup{args.podskup}" if args.podskup else ""))
        out_dir = os.path.join(LOG_DIR, name)
        args.izlaz = os.path.join(out_dir, "odgovori.csv")
    else:
        out_dir = os.path.dirname(os.path.abspath(args.izlaz))
    os.makedirs(out_dir, exist_ok=True)
    print(f"Rezultati: {out_dir}")

    # 1) LM Studio server
    models = list_models()
    if models is None:
        sys.exit("LM Studio server nije dostupan na http://127.0.0.1:1234.\n"
                 "-> U LM Studiju: kartica 'Developer' -> uključi 'Start server' (i učitaj model).")
    print("LM Studio server radi. Modeli koje prijavljuje:", ", ".join(models) or "(nijedan)")
    print(f"Oznaka u logu: {args.model}   <- mora odgovarati modelu koji je STVARNO učitan!")

    # 2) pitanja
    qs = load_questions(args.pitanja)
    if args.max_pitanja:
        qs = qs.head(args.max_pitanja)
    if args.podskup:
        qs = stratified_subset(qs, args.podskup, args.podskup_seed)
        qs[["id", "kategorija", "domena", "ima_odgovor", "pitanje"]].to_csv(
            os.path.join(out_dir, "podskup_pitanja.csv"), index=False, encoding="utf-8-sig")
        print("Podskup (isti za sve modele):", ", ".join(qs["id"].astype(str)))
        print(qs.groupby("kategorija").size().to_string())
    print(f"Pitanja: {len(qs)}")

    # 3) indeks (samo ako treba RAG)
    use_rag = args.uslov in ("rag", "oba")
    store = None
    embedder = None
    bm25 = None
    chunks = []
    args.indeksiranje_s = None
    if use_rag:
        print("Učitavam embedding model ...")
        embedder = Embedder(cfg["embedder"])
        chunks, embs = rp.index_pdfs(args.pdf, cfg, embedder)
        store = ChromaStore(persist_directory="./chroma_eksperiment", collection_name="eksperiment")
        store.delete_all()
        t_fill = time.perf_counter()
        rp.fill_store(store, chunks, embs)
        args.indeksiranje_s = round((rp.LAST_INDEX_INFO.get("indeksiranje_s") or 0) + (time.perf_counter() - t_fill), 1)
        print(f"ChromaDB: {store.count()} segmenata | vrijeme indeksiranja: {args.indeksiranje_s} s")
        bm25 = rp.build_bm25(chunks) if args.pretraga in ("bm25", "hibridna") else None

    def retrieve_for(question):
        if args.pretraga == "bm25":
            return rp.retrieve_bm25(bm25, chunks, question, cfg["top_k"])
        q_emb = embedder.embed([question], kind="query")[0]
        if args.pretraga == "hibridna":
            return rp.retrieve_hybrid(store, bm25, chunks, q_emb, question, cfg["top_k"])
        return rp.retrieve(store, q_emb, cfg["top_k"])

    # 4) zagrijavanje (ne bilježi se)
    if not args.bez_zagrijavanja:
        print("Zagrijavanje modela (ovaj odgovor se ne bilježi) ...")
        generate_full("Odgovori jednom riječju: da.", max_tokens=8, temperature=0.0)
        for _, wq in qs.head(args.zagrijavanje_pitanja).iterrows():
            wtext = wq["pitanje"].strip()
            if use_rag:
                wctx = "\n\n".join(r["text"] for r in retrieve_for(wtext))
                wprompt = rp.build_prompt(wctx, wtext) if wctx else rp.build_prompt_no_rag(wtext)
            else:
                wprompt = rp.build_prompt_no_rag(wtext)
            t0 = time.perf_counter()
            generate_full(wprompt, max_tokens=cfg["max_tokens"], temperature=cfg["temperature"])
            print(f"  zagrijavanje pitanjem {wq['id']}: {time.perf_counter() - t0:.1f} s (ne bilježi se)")

    # stanje sistema prije mjerenja (ide u konfiguracija.json)
    vm = psutil.virtual_memory()
    args.stanje_sistema = {"ram_koristeno_mb": round((vm.total - vm.available) / 1048576, 1),
                           "ram_slobodno_mb": round(vm.available / 1048576, 1),
                           "cpu_sistem_pct_3s": psutil.cpu_percent(interval=3)}
    print("Stanje sistema prije mjerenja:", args.stanje_sistema)

    conditions = ["rag", "bez_rag"] if args.uslov == "oba" else [args.uslov]
    already = done_keys(args.izlaz)
    total = len(qs) * len(conditions) * args.ponavljanja
    n_done, n_skipped, times = 0, 0, []
    stats = {"hit": [], "empty": 0, "length": 0, "errors": 0}

    for rep in range(1, args.ponavljanja + 1):
        if rep > 1 and args.pauza_s:
            print(f"Pauza {args.pauza_s} s prije ponavljanja {rep} ...")
            time.sleep(args.pauza_s)
        for cond in conditions:
            for _, q in qs.iterrows():
                key = (args.model, cond, str(rep), str(q["id"]), str(cfg["chunk_size"]),
                       str(cfg["top_k"]), cfg["embedder"], str(cfg["strip_repeated"]), args.pretraga)
                n_done += 1
                if key in already:
                    n_skipped += 1
                    continue

                question = q["pitanje"].strip()
                retrieved, context, hit = [], "", ""
                if cond == "rag":
                    retrieved = retrieve_for(question)
                    context = "\n\n".join(r["text"] for r in retrieved)
                    locs = rp.parse_locations(q["dokument"], q["stranica"])
                    if locs and q["ima_odgovor"].strip().lower() in ("", "da", "yes", "1", "true"):
                        hit = rp.location_hit(retrieved, locs)
                        stats["hit"].append(hit)

                gen = {"model": "", "prompt_tokens": None, "completion_tokens": None, "finish_reason": "", "error": ""}
                metrics, raw = {}, ""
                if cond == "rag" and not context:
                    final = rp.NO_ANSWER
                else:
                    prompt = rp.build_prompt(context, question) if cond == "rag" else rp.build_prompt_no_rag(question)
                    tracker = MetricsTracker(keywords=args.lm_kljucne_rijeci)
                    tracker.start()
                    gen = generate_full(prompt, max_tokens=cfg["max_tokens"], temperature=cfg["temperature"])
                    metrics = tracker.stop()
                    raw = gen["text"]
                    final = rp.clean_answer(raw)

                empty = bool(raw) and not final
                tps = None
                if metrics and gen["completion_tokens"] and metrics["response_time"] > 0:
                    tps = round(gen["completion_tokens"] / metrics["response_time"], 2)

                stats["empty"] += int(empty)
                stats["length"] += int(gen["finish_reason"] == "length")
                stats["errors"] += int(bool(gen["error"]))

                log_row({
                    "model": args.model, "model_server": gen["model"], "uslov": cond, "ponavljanje": rep,
                    "question_id": q["id"], "domena": q["domena"], "kategorija": q["kategorija"],
                    "ima_odgovor": q["ima_odgovor"], "question": question, "pretraga": args.pretraga,
                    "referentni_odgovor": q["referentni_odgovor"],
                    "embedder": cfg["embedder"], "chunk_size": cfg["chunk_size"], "overlap": cfg["overlap"],
                    "top_k": cfg["top_k"], "temperature": cfg["temperature"], "max_tokens": cfg["max_tokens"],
                    "strip_repeated": cfg["strip_repeated"],
                    "n_chunks_retrieved": len(retrieved),
                    "retrieved_sources": "; ".join(sorted({r["doc"] for r in retrieved})),
                    "retrieved_pages": "; ".join(f'{r["doc"]}:{r["start_page"]}-{r["end_page"]}' for r in retrieved),
                    "retrieval_hit": hit, "retrieved_context": context,
                    "raw_answer": raw, "final_answer": final, "empty_after_cleaning": empty,
                    "finish_reason": gen["finish_reason"], "prompt_tokens": gen["prompt_tokens"],
                    "completion_tokens": gen["completion_tokens"], "tokens_per_s": tps,
                    **metrics,
                }, path=args.izlaz)

                rt = metrics.get("response_time")
                if rt:
                    times.append(rt)
                eta = ""
                if times:
                    left = total - n_done
                    eta = f" | preostalo ~{statistics.mean(times) * left / 60:.0f} min"
                warn = ""
                if metrics and metrics.get("lm_procs") == 0:
                    warn = "  !!! LM Studio proces nije pronađen (RAM/CPU nevažeći)"
                print(f"[{n_done}/{total}] {cond} rep{rep} id={q['id']} {rt}s fin={gen['finish_reason'] or '-'} "
                      f"hit={hit if hit != '' else '-'}{eta}{warn}\n      {final[:110]!r}")
                if empty:
                    print("      !!! odgovor prazan nakon čišćenja; sirovi:", repr(raw[:120]))

    print("\n================ SAŽETAK OVOG POKRETANJA ================")
    print(f"Log: {args.izlaz}")
    if n_skipped:
        print(f"Preskočeno (već odrađeno ranije): {n_skipped} od {total}")
    if stats["hit"]:
        print(f"Dohvaćena tačna stranica: {sum(stats['hit'])}/{len(stats['hit'])}")
    print(f"Prazni odgovori nakon čišćenja: {stats['empty']} | presječeni (length): {stats['length']} | greške: {stats['errors']}")
    if times:
        print(f"Vrijeme odgovora: medijan {statistics.median(times):.1f} s, prosjek {statistics.mean(times):.1f} s")

    save_run_summary(args, cfg, out_dir)


def _dir_mb(path):
    """Ukupna veličina foldera u MB (0 ako ne postoji)."""
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return round(total / (1024 * 1024), 1)


def save_run_summary(args, cfg, out_dir):
    """konfiguracija.json + metrike.json u folderu pokreta i jedan red u rezultati/sve_konfiguracije.csv."""
    if not os.path.exists(args.izlaz):
        return
    df = pd.read_csv(args.izlaz, encoding="utf-8-sig")
    df = df[(df["model"] == args.model) & (df["pretraga"] == args.pretraga) & (df["embedder"] == cfg["embedder"])
            & (df["chunk_size"] == cfg["chunk_size"]) & (df["top_k"] == cfg["top_k"])]
    if df.empty:
        return
    df = df.copy()
    df["retrieval_hit"] = pd.to_numeric(df["retrieval_hit"], errors="coerce")
    for c in ("response_time", "tokens_per_s", "cpu_lm_avg", "cpu_lm_peak", "cpu_sys_avg", "ram_lm_peak_mb",
              "ram_lm_delta_mb", "ram_sys_peak_mb", "ram_app_peak_mb", "disk_read_mb", "disk_write_mb", "net_sent_kb", "net_recv_kb",
              "gpu_util_avg", "gpu_util_peak", "gpu_mem_peak_mb"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ima"] = df["ima_odgovor"].astype(str).str.strip().str.lower().isin(["", "da", "yes", "1", "true"])
    df["kaze_nema"] = df["final_answer"].astype(str).str.contains("nije pronađen", case=False)

    def block(d):
        pos, neg = d[d["ima"]], d[~d["ima"]]
        out = {"n": int(len(d))}
        if pos["retrieval_hit"].notna().any():
            out["hit_rate"] = round(float(pos["retrieval_hit"].mean()), 4)
        if len(neg):
            out["bez_odgovora_tacno_odbijeno"] = round(float(neg["kaze_nema"].mean()), 4)
        if len(pos):
            out["sa_odgovorom_pogresno_odbijeno"] = round(float(pos["kaze_nema"].mean()), 4)
        if d["response_time"].notna().any():
            out["latencija_medijan_s"] = round(float(d["response_time"].median()), 2)
            out["latencija_prosjek_s"] = round(float(d["response_time"].mean()), 2)
            out["latencija_p95_s"] = round(float(d["response_time"].quantile(0.95)), 2)
        if d["tokens_per_s"].notna().any():
            out["tokeni_po_s_medijan"] = round(float(d["tokens_per_s"].median()), 2)
        if d["ram_lm_peak_mb"].notna().any():
            out["ram_lm_vrsni_mb"] = round(float(d["ram_lm_peak_mb"].max()), 1)
            out["ram_lm_medijan_vrha_mb"] = round(float(d["ram_lm_peak_mb"].median()), 1)
        if d["ram_sys_peak_mb"].notna().any():
            out["ram_sistem_vrsni_mb"] = round(float(d["ram_sys_peak_mb"].max()), 1)
            out["ram_sistem_medijan_vrha_mb"] = round(float(d["ram_sys_peak_mb"].median()), 1)
        if d["ram_app_peak_mb"].notna().any():
            out["ram_aplikacija_vrsni_mb"] = round(float(d["ram_app_peak_mb"].max()), 1)
            out["ram_aplikacija_medijan_vrha_mb"] = round(float(d["ram_app_peak_mb"].median()), 1)
        if d["cpu_lm_avg"].notna().any():
            out["cpu_lm_prosjek_pct"] = round(float(d["cpu_lm_avg"].mean()), 1)
        if d["cpu_lm_peak"].notna().any():
            out["cpu_lm_vrsni_pct"] = round(float(d["cpu_lm_peak"].max()), 1)
        if d["gpu_util_avg"].notna().any():
            out["gpu_opterecenje_prosjek_pct"] = round(float(d["gpu_util_avg"].mean()), 1)
            out["gpu_opterecenje_vrsno_pct"] = round(float(d["gpu_util_peak"].max()), 1)
            out["gpu_vram_vrsni_mb"] = round(float(d["gpu_mem_peak_mb"].max()), 1)
        if d["disk_read_mb"].notna().any():
            out["disk_citanje_mb_po_upitu"] = round(float(d["disk_read_mb"].mean()), 2)
            out["disk_pisanje_mb_po_upitu"] = round(float(d["disk_write_mb"].mean()), 2)
        if d["net_sent_kb"].notna().any():
            out["mreza_poslano_kb_ukupno"] = round(float(d["net_sent_kb"].sum()), 1)
            out["mreza_primljeno_kb_ukupno"] = round(float(d["net_recv_kb"].sum()), 1)
        return out

    metrike = {}
    for cond, d in df.groupby("uslov"):
        m = {"ukupno": block(d)}
        if d["domena"].astype(str).str.strip().ne("").any():
            m["po_domeni"] = {k: block(g) for k, g in d.groupby("domena")}
        if d["kategorija"].astype(str).str.strip().ne("").any():
            m["po_kategoriji"] = {k: block(g) for k, g in d.groupby("kategorija")}
        metrike[cond] = m
    conf = {"model": args.model, "pretraga": args.pretraga, "uslov": args.uslov, "pitanja": os.path.basename(args.pitanja),
            **{k: cfg[k] for k in ("embedder", "chunk_size", "overlap", "top_k", "temperature", "max_tokens", "strip_repeated")},
            "indeksiranje_s": getattr(args, "indeksiranje_s", None),
            "model_gb_na_disku": args.model_gb, "gpu_offload": args.gpu_offload,
            "podskup": args.podskup or None, "ponavljanja": args.ponavljanja,
            "zagrijavanje_pitanja": args.zagrijavanje_pitanja,
            "stanje_sistema_prije": getattr(args, "stanje_sistema", None),
            "velicina_cache_indeksa_mb": _dir_mb("cache_indeksa"),
            "velicina_chroma_mb": _dir_mb("chroma_eksperiment"),
            "vrijeme": datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(out_dir, "konfiguracija.json"), "w", encoding="utf-8") as f:
        json.dump(conf, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "metrike.json"), "w", encoding="utf-8") as f:
        json.dump(metrike, f, ensure_ascii=False, indent=2)

    zbirni = os.path.join(LOG_DIR, "sve_konfiguracije.csv")
    rows = []
    if os.path.exists(zbirni):
        old = pd.read_csv(zbirni, encoding="utf-8-sig")
        rows = old.to_dict("records")
    folder = os.path.basename(out_dir)
    rows = [r for r in rows if r.get("folder") != folder]
    for cond, m in metrike.items():
        u = m["ukupno"]
        rows.append({"folder": folder, "model": args.model, "pretraga": args.pretraga, "embedder": cfg["embedder"],
                     "chunk_size": cfg["chunk_size"], "overlap": cfg["overlap"], "top_k": cfg["top_k"], "uslov": cond,
                     "n": u["n"], "hit_rate": u.get("hit_rate"),
                     "bez_odgovora_tacno_odbijeno": u.get("bez_odgovora_tacno_odbijeno"),
                     "latencija_medijan_s": u.get("latencija_medijan_s"), "latencija_p95_s": u.get("latencija_p95_s"),
                     "tokeni_po_s_medijan": u.get("tokeni_po_s_medijan"), "ram_lm_vrsni_mb": u.get("ram_lm_vrsni_mb"),
                     "cpu_lm_prosjek_pct": u.get("cpu_lm_prosjek_pct"), "cpu_lm_vrsni_pct": u.get("cpu_lm_vrsni_pct"),
                     "gpu_opterecenje_prosjek_pct": u.get("gpu_opterecenje_prosjek_pct"),
                     "gpu_vram_vrsni_mb": u.get("gpu_vram_vrsni_mb"),
                     "indeksiranje_s": conf["indeksiranje_s"], "vrijeme": conf["vrijeme"]})
    pd.DataFrame(rows).to_csv(zbirni, index=False, encoding="utf-8-sig")
    print(f"Metrike: {os.path.join(out_dir, 'metrike.json')}  |  zbirno: {zbirni}")


if __name__ == "__main__":
    main()