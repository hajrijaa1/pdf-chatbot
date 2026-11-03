"""
retrieval_eksperiment.py - eksperimentalna matrica za pretragu (BEZ LLM-a).

Testira: veličine segmenata x embedding modele x način pretrage (vektorska,
BM25, hibridna) x top-k (3 i 5) nad tvojim testnim skupom pitanja i upisuje
sve u Excel.

Pokretanje (primjer):
    python retrieval_eksperiment.py --pdf pdf_korpus --pitanja testni_skup.xlsx

Ulazni Excel (testni_skup.xlsx) - kolone:
    id | pitanje | referentni_odgovor | dokument | stranica | kategorija | ima_odgovor
  - dokument: naziv PDF fajla (sa ili bez .pdf). Više dokumenata odvoji sa ;
  - stranica: redni broj stranice kako je vidiš u PDF čitaču (1,2,3...), ne
              štampani broj. Raspon: 20-22. Više lokacija: 20; 35-36
  - ima_odgovor: da / ne  (pitanja bez odgovora se ne koriste za Recall/MRR)

Metrike:
  Recall@k  - prosječan udio relevantnih lokacija (dokument+stranica) koje su
              pokrivene sa bar jednim od top-k segmenata
  HitRate@k - udio pitanja kod kojih je pronađena bar jedna relevantna lokacija
  MRR@k     - prosjek 1/rang prvog relevantnog segmenta (0 ako nije u top-k)
"""
import argparse
import os
import re
import time

import chromadb
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import pandas as pd
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from embeddings import Embedder
from pdf_processor import chunk_pages, extract_pages_from_pdf, strip_repeated_lines

# ------------------------------------------------------------------ postavke
BASELINE = {"chunk": 800, "emb": "all-MiniLM-L6-v2", "search": "vektorska", "k": 3}
OVERLAP_RATIO = 0.25      # overlap = 25% segmenta (800 -> 200, kao u radu)
KS = (3, 5)
POOL = 20                 # koliko kandidata uzimamo iz svake pretrage prije fuzije
RRF_K = 60                # konstanta Reciprocal Rank Fusion


# ------------------------------------------------------------------ pomoćno
def norm_doc(name: str) -> str:
    name = str(name).strip().lower()
    name = re.sub(r"\.pdf$", "", name)
    return re.sub(r"\s+", " ", name)


def doc_key(filename: str) -> str:
    """'MED_03_dijabetes_HR.pdf' -> 'med_03' (šifra iz pitanja_150.xlsx); ostali nazivi: kao prije."""
    m = re.match(r"^(prof|si|med|pra)[_\- ]?(\d+)", norm_doc(filename))
    return f"{m.group(1)}_{int(m.group(2)):02d}" if m else norm_doc(filename)


def tokenize(text: str, stem: int = 0):
    toks = re.findall(r"\w+", text.lower())
    return [t[:stem] for t in toks] if stem else toks


def parse_locations(row_id, dok, strana):
    if pd.isna(dok) or pd.isna(strana):
        raise ValueError(f"Pitanje {row_id}: nedostaje 'dokument' ili 'stranica'.")
    docs = [norm_doc(d) for d in str(dok).split(";") if d.strip()]
    pages = [s.strip() for s in str(strana).split(";") if s.strip()]
    if len(pages) == 1 and len(docs) > 1:
        pages = pages * len(docs)
    if len(docs) == 1 and len(pages) > 1:
        docs = docs * len(pages)
    if len(docs) != len(pages):
        raise ValueError(f"Pitanje {row_id}: broj dokumenata i stranica se ne poklapa.")
    locs = []
    for d, p in zip(docs, pages):
        m = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", p)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
        elif re.match(r"^\d+(\.0)?$", p):
            a = b = int(float(p))
        else:
            raise ValueError(f"Pitanje {row_id}: neispravna stranica '{p}'.")
        locs.append((d, min(a, b), max(a, b)))
    return locs


def covers(chunk, loc):
    d, a, b = loc
    return chunk["doc"] == doc_key(d) and not (chunk["end_page"] < a or chunk["start_page"] > b)


def eval_ranking(chunks, ranked, locs, k):
    """ranked = indeksi segmenata po rangu. Vraća (recall, hit, rr)."""
    top = ranked[:k]
    covered = sum(any(covers(chunks[i], l) for i in top) for l in locs)
    first = 0
    for r, i in enumerate(top, 1):
        if any(covers(chunks[i], l) for l in locs):
            first = r
            break
    return covered / len(locs), float(covered > 0), (1.0 / first if first else 0.0), first


def rrf(lists, top):
    sc = {}
    for lst in lists:
        for r, i in enumerate(lst, 1):
            sc[i] = sc.get(i, 0.0) + 1.0 / (RRF_K + r)
    return [i for i, _ in sorted(sc.items(), key=lambda x: -x[1])][:top]


def fmt_top(chunks, ranked, k=5):
    return " | ".join(
        f"{chunks[i]['doc']}:{chunks[i]['start_page']}-{chunks[i]['end_page']}" for i in ranked[:k]
    )


# ------------------------------------------------------------------ učitavanje
def load_corpus(pdf_dir, strip=False):
    pages_by_doc = {}
    for fn in sorted(os.listdir(pdf_dir)):
        if fn.lower().endswith(".pdf"):
            print(f"  čitam {fn} ...")
            pages = extract_pages_from_pdf(os.path.join(pdf_dir, fn))
            pages_by_doc[doc_key(fn)] = strip_repeated_lines(pages) if strip else pages
    if not pages_by_doc:
        raise SystemExit(f"U folderu '{pdf_dir}' nema PDF fajlova.")
    return pages_by_doc


def build_chunks(pages_by_doc, size):
    overlap = int(size * OVERLAP_RATIO)
    out = []
    for doc, pages in pages_by_doc.items():
        for c in chunk_pages(pages, size, overlap):
            out.append({"doc": doc, **c})
    return out, overlap


def load_questions(path, corpus_docs):
    df = pd.read_excel(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    need = {"id", "pitanje", "dokument", "stranica", "ima_odgovor"}
    miss = need - set(df.columns)
    if miss:
        raise SystemExit(f"U {path} nedostaju kolone: {sorted(miss)}")
    for opt in ("kategorija", "domena"):
        if opt not in df.columns:
            df[opt] = ""
    df = df.dropna(subset=["pitanje"]).copy()
    df["ima_odgovor"] = df["ima_odgovor"].astype(str).str.strip().str.lower()
    answerable = df[df["ima_odgovor"].isin(["da", "yes", "1", "true"])].copy()

    locs = []
    for _, r in answerable.iterrows():
        l = parse_locations(r["id"], r["dokument"], r["stranica"])
        for d, _, _ in l:
            if doc_key(d) not in corpus_docs:
                raise SystemExit(
                    f"Pitanje {r['id']}: dokument '{d}' ne postoji u korpusu.\n"
                    f"Dostupni: {sorted(corpus_docs)}"
                )
        locs.append(l)
    answerable["locs"] = locs
    print(f"Pitanja ukupno: {len(df)}, sa odgovorom (koriste se): {len(answerable)}, "
          f"bez odgovora (preskočena u ovom testu): {len(df) - len(answerable)}")
    return answerable.reset_index(drop=True)


# ------------------------------------------------------------------ glavni dio
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="pdf_korpus")
    ap.add_argument("--pitanja", default="testni_skup.xlsx")
    ap.add_argument("--izlaz", default=os.path.join("rezultati", "retrieval_rezultati.xlsx"))
    ap.add_argument("--chunk", type=int, nargs="+", default=[400, 800, 1200])
    ap.add_argument("--emb", nargs="+",
                    default=["all-MiniLM-L6-v2", "intfloat/multilingual-e5-small"])
    ap.add_argument("--ocisti-podnozja", action="store_true",
                    help="ukloni ponavljana podnožja slajdova prije segmentacije")
    ap.add_argument("--stem", type=int, default=0,
                    help="BM25: skrati tokene na prvih N slova (npr. 5) zbog padeža; 0 = isključeno")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.izlaz) or ".", exist_ok=True)

    print("Učitavam korpus...")
    pages_by_doc = load_corpus(args.pdf, args.ocisti_podnozja)
    print(f"Dokumenata: {len(pages_by_doc)}, stranica: {sum(len(p) for p in pages_by_doc.values())}")
    qs = load_questions(args.pitanja, set(pages_by_doc))
    q_texts = qs["pitanje"].tolist()

    client = chromadb.Client(Settings(anonymized_telemetry=False))

    # embedding upita (jednom po modelu) + vrijeme embedovanja jednog upita
    emb_objs, q_embs, q_embed_ms = {}, {}, {}
    for name in args.emb:
        print(f"Učitavam embedding model {name} ...")
        e = Embedder(name)
        embs, t = [], []
        for q in q_texts:
            t0 = time.perf_counter()
            embs.append(e.embed([q], kind="query")[0])
            t.append((time.perf_counter() - t0) * 1000)
        emb_objs[name], q_embs[name], q_embed_ms[name] = e, embs, float(np.mean(t))

    summary, details = [], []

    def add_rows(size, overlap, chunks, emb_label, search, rankings, latency_ms, index_s):
        """rankings: lista rangiranih indeksa segmenata (top POOL) za svako pitanje."""
        for k in KS:
            rec, hit, rr = [], [], []
            for qi, ranked in enumerate(rankings):
                r, h, m, first = eval_ranking(chunks, ranked, qs.loc[qi, "locs"], k)
                rec.append(r); hit.append(h); rr.append(m)
                if k == max(KS):  # detalji samo jednom (top-5 sadrži top-3)
                    details.append({
                        "chunk": size, "embedding": emb_label, "pretraga": search,
                        "id": qs.loc[qi, "id"], "domena": qs.loc[qi, "domena"], "kategorija": qs.loc[qi, "kategorija"],
                        "pitanje": q_texts[qi],
                        "hit@3": eval_ranking(chunks, ranked, qs.loc[qi, "locs"], 3)[1],
                        "hit@5": h,
                        "rang_prvog_pogotka(0=nema)": first,
                        "top5": fmt_top(chunks, ranked, 5),
                    })
            is_base = (size == BASELINE["chunk"] and emb_label == BASELINE["emb"]
                       and search == BASELINE["search"] and k == BASELINE["k"])
            summary.append({
                "chunk": size, "overlap": overlap, "embedding": emb_label, "pretraga": search,
                "top_k": k, "n_segmenata": len(chunks), "n_pitanja": len(rankings),
                "Recall@k": round(float(np.mean(rec)), 4),
                "HitRate@k": round(float(np.mean(hit)), 4),
                "MRR@k": round(float(np.mean(rr)), 4),
                "latencija_pretrage_ms": round(latency_ms, 2),
                "indeksiranje_s": round(index_s, 1),
                "POCETNA": "DA" if is_base else "",
            })

    def save():
        s = pd.DataFrame(summary)
        if not s.empty:
            base = s[s["POCETNA"] == "DA"]
            if not base.empty:
                b = base.iloc[0]
                s["Recall_razlika_od_pocetne"] = (s["Recall@k"] - b["Recall@k"]).round(4)
                s["MRR_razlika_od_pocetne"] = (s["MRR@k"] - b["MRR@k"]).round(4)
        post = pd.DataFrame([
            {"parametar": "overlap", "vrijednost": f"{int(OVERLAP_RATIO*100)}% veličine segmenta"},
            {"parametar": "veličine segmenata", "vrijednost": str(args.chunk)},
            {"parametar": "embedding modeli", "vrijednost": "; ".join(args.emb)},
            {"parametar": "BM25", "vrijednost": f"rank_bm25 BM25Okapi, stem={args.stem}"},
            {"parametar": "TF-IDF (dodatna linija poređenja)", "vrijednost": "sklearn TfidfVectorizer, kosinusna sličnost"},
            {"parametar": "hibridna pretraga", "vrijednost": f"RRF (k={RRF_K}), pool={POOL}"},
            {"parametar": "vektorska metrika", "vrijednost": "kosinusna (Chroma hnsw:space=cosine)"},
            {"parametar": "top-k", "vrijednost": str(list(KS))},
            {"parametar": "pitanja korištena", "vrijednost": str(len(q_texts))},
        ])
        with pd.ExcelWriter(args.izlaz, engine="openpyxl") as w:
            s.to_excel(w, sheet_name="Sazetak", index=False)
            pd.DataFrame(details).to_excel(w, sheet_name="Detalji", index=False)
            post.to_excel(w, sheet_name="Postavke", index=False)
            dd = pd.DataFrame(details)
            if not dd.empty and dd["domena"].astype(str).str.strip().ne("").any():
                dd["MRR@5"] = dd["rang_prvog_pogotka(0=nema)"].apply(lambda r: 1.0 / r if r else 0.0)
                dom = dd.groupby(["chunk", "embedding", "pretraga", "domena"], as_index=False)[
                    ["hit@3", "hit@5", "MRR@5"]].mean().round(4)
                dom.to_excel(w, sheet_name="Po_domeni", index=False)
            for ws in w.book.worksheets:
                ws.freeze_panes = "A2"
                for col in ws.columns:
                    width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:60])
                    ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)

    for size in args.chunk:
        chunks, overlap = build_chunks(pages_by_doc, size)
        texts = [c["text"] for c in chunks]
        print(f"\n=== segment {size} (overlap {overlap}): {len(chunks)} segmenata ===")

        # --- BM25 (ne zavisi od embeddinga) ---
        t0 = time.perf_counter()
        bm25 = BM25Okapi([tokenize(t, args.stem) for t in texts])
        bm_build = time.perf_counter() - t0
        bm_lists, bm_t = [], []
        for q in q_texts:
            t0 = time.perf_counter()
            sc = bm25.get_scores(tokenize(q, args.stem))
            bm_lists.append([int(i) for i in np.argsort(-sc)[:POOL]])
            bm_t.append((time.perf_counter() - t0) * 1000)
        bm_ms = float(np.mean(bm_t))
        add_rows(size, overlap, chunks, "— (nije potreban)", "BM25", bm_lists, bm_ms, bm_build)

        # --- TF-IDF (dodatna linija poređenja; nije u mreži od 30 konfiguracija) ---
        t0 = time.perf_counter()
        vec_tf = TfidfVectorizer(tokenizer=lambda t: tokenize(t, args.stem), lowercase=False, token_pattern=None)
        mat = vec_tf.fit_transform(texts)
        tf_build = time.perf_counter() - t0
        tf_lists, tf_t = [], []
        for q in q_texts:
            t0 = time.perf_counter()
            sc = (mat @ vec_tf.transform([q]).T).toarray().ravel()
            tf_lists.append([int(i) for i in np.argsort(-sc)[:POOL]])
            tf_t.append((time.perf_counter() - t0) * 1000)
        add_rows(size, overlap, chunks, "— (nije potreban)", "TF-IDF (dodatno)", tf_lists,
                 float(np.mean(tf_t)), tf_build)
        save()

        for name in args.emb:
            print(f"  embedding {name}: indeksiram ...")
            t0 = time.perf_counter()
            vecs = emb_objs[name].embed(texts)
            coll_name = f"c_{size}_{abs(hash(name)) % 10**8}"
            coll = client.create_collection(coll_name, metadata={"hnsw:space": "cosine"})
            for i in range(0, len(texts), 1000):
                coll.add(ids=[str(j) for j in range(i, min(i + 1000, len(texts)))],
                         embeddings=vecs[i:i + 1000])
            idx_s = time.perf_counter() - t0

            vec_lists, vec_t = [], []
            for qe in q_embs[name]:
                t0 = time.perf_counter()
                res = coll.query(query_embeddings=[qe], n_results=min(POOL, len(texts)))
                vec_t.append((time.perf_counter() - t0) * 1000)
                vec_lists.append([int(x) for x in res["ids"][0]])
            vec_ms = float(np.mean(vec_t))

            add_rows(size, overlap, chunks, name, "vektorska", vec_lists,
                     vec_ms + q_embed_ms[name], idx_s)
            hyb = [rrf([v, b], POOL) for v, b in zip(vec_lists, bm_lists)]
            add_rows(size, overlap, chunks, name, "hibridna", hyb,
                     vec_ms + bm_ms + q_embed_ms[name], idx_s + bm_build)

            client.delete_collection(coll_name)
            save()

    save()
    print(f"\nGotovo. Rezultati: {args.izlaz}")
    s = pd.DataFrame(summary).sort_values(["MRR@k", "Recall@k"], ascending=False)
    print(s.head(10)[["chunk", "embedding", "pretraga", "top_k", "Recall@k", "MRR@k",
                      "latencija_pretrage_ms"]].to_string(index=False))


if __name__ == "__main__":
    main()