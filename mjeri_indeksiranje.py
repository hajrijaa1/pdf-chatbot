"""
mjeri_indeksiranje.py - ponovljeno mjerenje VREMENA INDEKSIRANJA (i RAM-a pri indeksiranju).

Zašto posebna skripta: u običnim runovima se indeks učitava iz keša (cache_indeksa), pa je zapisano vrijeme
samo prepisano iz prve izgradnje. Ovdje se indeks svaki put gradi ispočetka, u praznom privremenom kešu,
što daje nezavisna mjerenja.

Mjereno je isto što i 'indeksiranje_s' u pokreni_test.py: čitanje PDF-ova + segmentiranje + embeddinzi
(rp.index_pdfs) + ubacivanje u ChromaDB (rp.fill_store). Učitavanje embedding modela u memoriju NIJE uključeno
(kao ni u runovima) i radi se jednom prije prvog mjerenja. LM Studio ne treba biti pokrenut (ne koristi se LLM).

PRIMJER (iz foldera projekta, uz aktiviran .venv):
    python mjeri_indeksiranje.py
    python mjeri_indeksiranje.py --konfig baseline A --ponavljanja 5 --pauza-s 20

Konfiguracije:
    baseline = all-MiniLM-L6-v2, segmenti 800/200
    A        = intfloat/multilingual-e5-small, segmenti 400/100
    B        = intfloat/multilingual-e5-small, segmenti 800/200

Izlaz (rezultati/indeksiranje_ponavljanja/):
    indeksiranje.csv   jedan red po izgradnji
    sazetak.csv        medijan, raspon, 95% t-interval po konfiguraciji
    izvjestaj.md       isto u tekstu, spremno za dnevnik
"""
import argparse
import os
import shutil
import statistics
import tempfile
import threading
import time
from datetime import datetime

import numpy as np
import pandas as pd
import psutil
from scipy import stats

import rag_pipeline as rp
from embeddings import Embedder
from vector_store import ChromaStore

KONFIGURACIJE = {
    "baseline": {"embedder": "all-MiniLM-L6-v2", "chunk_size": 800, "overlap": 200},
    "A": {"embedder": "intfloat/multilingual-e5-small", "chunk_size": 400, "overlap": 100},
    "B": {"embedder": "intfloat/multilingual-e5-small", "chunk_size": 800, "overlap": 200},
}


class Sampler:
    """Uzorkuje RSS ovog Python procesa, ukupni RAM sistema i CPU sistema svakih 0,2 s."""

    def __init__(self):
        self.p = psutil.Process(os.getpid())
        self.app, self.sys_, self.cpu = [], [], []
        self._stop = threading.Event()
        self._t = None

    def _loop(self):
        while not self._stop.is_set():
            self.app.append(self.p.memory_info().rss / 1048576)
            vm = psutil.virtual_memory()
            self.sys_.append((vm.total - vm.available) / 1048576)
            self.cpu.append(psutil.cpu_percent(interval=None))
            self._stop.wait(0.2)

    def start(self):
        psutil.cpu_percent(interval=None)
        self.app.append(self.p.memory_info().rss / 1048576)
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join()
        self.app.append(self.p.memory_info().rss / 1048576)


def t_ci(v):
    v = np.asarray(v, dtype=float)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean() - h), float(v.mean() + h)


def fmt(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="pdf_korpus")
    ap.add_argument("--konfig", nargs="+", default=["baseline", "A"], choices=list(KONFIGURACIJE))
    ap.add_argument("--ponavljanja", type=int, default=5)
    ap.add_argument("--pauza-s", type=int, default=20, help="pauza između izgradnji")
    ap.add_argument("--izlaz", default=os.path.join("rezultati", "indeksiranje_ponavljanja"))
    args = ap.parse_args()
    os.makedirs(args.izlaz, exist_ok=True)

    store = ChromaStore(persist_directory="./chroma_indeksiranje_test", collection_name="indeksiranje_test")
    rows = []
    for ime in args.konfig:
        kc = KONFIGURACIJE[ime]
        cfg = dict(rp.CONFIG)
        cfg.update(embedder=kc["embedder"], chunk_size=kc["chunk_size"], overlap=kc["overlap"], strip_repeated=False)
        print(f"\n===== {ime}: {kc['embedder']}, segmenti {kc['chunk_size']}/{kc['overlap']} =====")
        print("Učitavam embedding model (ne mjeri se) ...")
        embedder = Embedder(cfg["embedder"])
        embedder.embed(["zagrijavanje"])  # prvi poziv modela, ne mjeri se
        for rep in range(1, args.ponavljanja + 1):
            if rep > 1 or ime != args.konfig[0]:
                time.sleep(args.pauza_s)
            vm = psutil.virtual_memory()
            slobodno = round(vm.available / 1048576, 1)
            tmp_cache = tempfile.mkdtemp(prefix="cache_indeksiranje_")  # prazan keš = prava izgradnja
            store.delete_all()
            smp = Sampler()
            t0 = time.perf_counter()
            smp.start()
            chunks, embs = rp.index_pdfs(args.pdf, cfg, embedder, cache_dir=tmp_cache, log=lambda *a, **k: None)
            t_index = time.perf_counter() - t0
            t1 = time.perf_counter()
            rp.fill_store(store, chunks, embs)
            t_fill = time.perf_counter() - t1
            smp.stop()
            total = time.perf_counter() - t0
            shutil.rmtree(tmp_cache, ignore_errors=True)
            row = {
                "konfig": ime, "ponavljanje": rep, "segmenata": len(chunks),
                "indeksiranje_s": round(total, 1), "izgradnja_indeksa_s": round(t_index, 1), "ubacivanje_u_chroma_s": round(t_fill, 1),
                "ram_app_start_mb": round(smp.app[0], 1), "ram_app_vrh_mb": round(max(smp.app), 1),
                "ram_sistem_vrh_mb": round(max(smp.sys_), 1) if smp.sys_ else None,
                "cpu_sistem_prosjek_pct": round(float(np.mean(smp.cpu)), 1) if smp.cpu else None,
                "ram_slobodno_prije_mb": slobodno, "vrijeme": datetime.now().isoformat(timespec="seconds"),
            }
            rows.append(row)
            print(f"  [{ime} {rep}/{args.ponavljanja}] {row['indeksiranje_s']} s | {len(chunks)} segmenata | "
                  f"RAM app vrh {row['ram_app_vrh_mb']} MB | slobodno prije {slobodno} MB")
            pd.DataFrame(rows).to_csv(os.path.join(args.izlaz, "indeksiranje.csv"), index=False, encoding="utf-8-sig")
        del embedder

    df = pd.DataFrame(rows)
    summ = []
    for ime, g in df.groupby("konfig", sort=False):
        v = g["indeksiranje_s"].to_numpy()
        lo, hi = t_ci(v)
        summ.append({
            "konfig": ime, "ponavljanja": len(g), "segmenata": int(g["segmenata"].iloc[0]),
            "indeksiranje_medijan_s": float(np.median(v)), "min_s": float(v.min()), "max_s": float(v.max()),
            "prosjek_s": float(v.mean()), "sd_s": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
            "CI95_t_od_s": lo, "CI95_t_do_s": hi,
            "ram_app_vrh_mb_min": float(g["ram_app_vrh_mb"].min()), "ram_app_vrh_mb_max": float(g["ram_app_vrh_mb"].max()),
            "ram_sistem_vrh_mb_max": float(g["ram_sistem_vrh_mb"].max()),
        })
    S = pd.DataFrame(summ)
    S.round(2).to_csv(os.path.join(args.izlaz, "sazetak.csv"), index=False, encoding="utf-8-sig")

    L = ["# Ponovljeno mjerenje vremena indeksiranja\n",
         "Svaka izgradnja je ispočetka (prazan keš). Vrijeme = čitanje PDF-ova + segmentiranje + embeddinzi + ubacivanje u ChromaDB; "
         "učitavanje embedding modela nije uključeno. RAM je RSS procesa aplikacije (vrh tokom indeksiranja).\n",
         "| Konfiguracija | Segmenata | Ponavljanja | Medijan (s) | Raspon (s) | 95% CI (t) | RAM app vrh (MB) |",
         "|---|---|---|---|---|---|---|"]
    for _, r in S.iterrows():
        L.append(f"| {r.konfig} | {int(r.segmenata)} | {int(r.ponavljanja)} | {fmt(r.indeksiranje_medijan_s)} | "
                 f"{fmt(r.min_s)}–{fmt(r.max_s)} | {fmt(r.CI95_t_od_s)}–{fmt(r.CI95_t_do_s)} | "
                 f"{fmt(r.ram_app_vrh_mb_min, 0)}–{fmt(r.ram_app_vrh_mb_max, 0)} |")
    L.append("\nPojedinačne izgradnje:\n")
    L.append("| Konfiguracija | Ponavljanje | Indeksiranje (s) | RAM app vrh (MB) | RAM sistem vrh (MB) | Slobodno prije (MB) |")
    L.append("|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        L.append(f"| {r.konfig} | {int(r.ponavljanje)} | {fmt(r.indeksiranje_s)} | {fmt(r.ram_app_vrh_mb, 0)} | "
                 f"{fmt(r.ram_sistem_vrh_mb, 0)} | {fmt(r.ram_slobodno_prije_mb, 0)} |")
    L.append("\nOgraničenje: jedno hardversko okruženje i jedan korpus; vrijeme indeksiranja je jednokratni trošak i zavisi od broja i veličine PDF-ova.")
    open(os.path.join(args.izlaz, "izvjestaj.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n" + "\n".join(L))
    print(f"\nSve je u: {args.izlaz}")


if __name__ == "__main__":
    main()