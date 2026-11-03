"""
rag_pipeline.py - JEDNO mjesto za sve što određuje kako sistem radi.
I Streamlit aplikacija (app.py) i skripta za eksperimente (pokreni_test.py)
uvoze OVAJ fajl, pa se u eksperimentu mjeri tačno isto što korisnik dobija.

Ako mijenjaš prompt, čišćenje odgovora ili parametre -> mijenjaš ih samo ovdje,
i nakon toga moraš ponoviti mjerenja.
"""
import hashlib
import json
import os
import pickle
import re
import time

import numpy as np

from pdf_processor import (EXTRACT_VERSION, chunk_pages, extract_pages_from_pdf,
                           find_repeated_lines, strip_repeated_lines)

# ------------------------------------------------------------------ KONFIGURACIJA
# POČETNA konfiguracija (ista kao u radu). Piše se u svaki red CSV loga.
CONFIG = {
    "embedder": "all-MiniLM-L6-v2",
    "chunk_size": 800,
    "overlap": 200,
    "top_k": 3,
    "temperature": 0.0,
    "max_tokens": 400,
    "strip_repeated": False,   # True = ukloni podnožja slajdova (odluka nakon dijagnostike PDF-ova)
}

# Podaci o zadnjem indeksiranju (čita ih pokreni_test.py): trajanje izgradnje indeksa u sekundama.
LAST_INDEX_INFO = {"indeksiranje_s": None, "iz_cache": False}

NO_ANSWER = "Informacija nije pronađena u dokumentu."

# ------------------------------------------------------------------ PROMPTOVI
def build_prompt(context: str, question: str) -> str:
    """Prompt sa dohvaćenim kontekstom (RAG). Tekst je isti kao u aplikaciji."""
    return f"""
Odgovori koristeći isključivo dati tekst.

PRAVILA:
- Odgovori SAMO na jedno pitanje
- NE generiši nova pitanja
- NE ponavljaj pitanje
- Odgovor mora biti na bosanskom jeziku
- Ako nema odgovora → napiši: Informacija nije pronađena u dokumentu.

TEKST:
{context}

PITANJE:
{question}

ODGOVOR:
"""


def build_prompt_no_rag(question: str) -> str:
    """Kontrolni uslov: ista pravila, ali BEZ dohvaćenog teksta (za poređenje RAG naspram bez RAG-a)."""
    return f"""
Odgovori na sljedeće pitanje.

PRAVILA:
- Odgovori SAMO na jedno pitanje
- NE generiši nova pitanja
- NE ponavljaj pitanje
- Odgovor mora biti na bosanskom jeziku

PITANJE:
{question}

ODGOVOR:
"""


def clean_answer(answer: str) -> str:
    """Čišćenje izlaza modela (isto kao u aplikaciji). Sirovi odgovor se uvijek čuva u logu."""
    for stop_word in ["PITANJE:", "PRAVILA:", "TEKST:"]:
        if stop_word in answer:
            answer = answer.split(stop_word)[0].strip()

    if "ODGOVOR:" in answer:
        answer = answer.split("ODGOVOR:")[-1].strip()

    lines = list(dict.fromkeys(answer.split("\n")))   # ukloni duplirane linije
    return "\n".join(lines).strip()


# ------------------------------------------------------------------ DOKUMENTI
def norm_doc(name: str) -> str:
    name = str(name).strip().lower()
    name = re.sub(r"\.pdf$", "", name)
    return re.sub(r"\s+", " ", name)


def load_and_chunk_pdf(path: str, cfg: dict):
    """PDF -> segmenti sa stranicama. Vraća (segmenti, uklonjene_linije)."""
    pages = extract_pages_from_pdf(path)
    removed = []
    if cfg.get("strip_repeated"):
        removed = find_repeated_lines(pages)
        pages = strip_repeated_lines(pages)
    chunks = chunk_pages(pages, cfg["chunk_size"], cfg["overlap"])
    return chunks, removed


def list_pdfs(pdf_dir: str):
    return sorted(f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf"))


def index_pdfs(pdf_dir: str, cfg: dict, embedder, cache_dir: str = "cache_indeksa", log=print):
    """
    Čita sve PDF-ove iz foldera, pravi segmente i embeddinge.
    Rezultat se sprema u cache_dir, pa se kod sljedećih pokretanja (drugi model u LM Studiju)
    ne računa ispočetka. Cache se poništava ako se promijene PDF-ovi ili konfiguracija.
    Vraća (segmenti, embeddinzi).
    """
    t_start = time.perf_counter()
    files = list_pdfs(pdf_dir)
    if not files:
        raise SystemExit(f"U folderu '{pdf_dir}' nema PDF fajlova.")

    sig = {
        "files": [(f, os.path.getsize(os.path.join(pdf_dir, f))) for f in files],
        "embedder": cfg["embedder"], "chunk_size": cfg["chunk_size"],
        "overlap": cfg["overlap"], "strip": bool(cfg.get("strip_repeated")),
        "extract": EXTRACT_VERSION,
    }
    key = hashlib.sha1(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:12]
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"indeks_{key}.pkl")

    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        LAST_INDEX_INFO.update(indeksiranje_s=data.get("build_seconds"), iz_cache=True)
        log(f"Indeks učitan iz cache-a ({len(data['chunks'])} segmenata): {cache_path}")
        return data["chunks"], data["embeddings"]

    chunks = []
    for fn in files:
        c, removed = load_and_chunk_pdf(os.path.join(pdf_dir, fn), cfg)
        for x in c:
            x["doc"] = norm_doc(fn)
        log(f"  {fn}: {len(c)} segmenata" + (f", uklonjeno ponavljanih linija: {len(removed)}" if removed else ""))
        chunks.extend(c)

    log(f"Računam embeddinge za {len(chunks)} segmenata (model {cfg['embedder']}) ...")
    texts = [c["text"] for c in chunks]
    embs = []
    for i in range(0, len(texts), 256):
        embs.extend(embedder.embed(texts[i:i + 256]))
        log(f"  {min(i + 256, len(texts))}/{len(texts)}")

    build_seconds = round(time.perf_counter() - t_start, 1)
    LAST_INDEX_INFO.update(indeksiranje_s=build_seconds, iz_cache=False)
    with open(cache_path, "wb") as f:
        pickle.dump({"chunks": chunks, "embeddings": embs, "sig": sig, "build_seconds": build_seconds}, f)
    return chunks, embs


def fill_store(store, chunks, embs):
    """Ubacuje segmente u ChromaDB sa metapodacima (dokument, stranice)."""
    store.add_documents(
        ids=[str(i) for i in range(len(chunks))],
        embeddings=embs,
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["doc"], "start_page": c["start_page"], "end_page": c["end_page"]} for c in chunks],
    )


def retrieve(store, q_emb, k: int):
    """Vraća listu dohvaćenih segmenata: text, doc, start_page, end_page, distance."""
    res = store.query(q_emb, n_results=k)
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dist = (res.get("distances") or [[]])[0]
    out = []
    for i, d in enumerate(docs):
        m = metas[i] if i < len(metas) else {}
        out.append({
            "text": d,
            "doc": m.get("source", "?"),
            "start_page": m.get("start_page"),
            "end_page": m.get("end_page"),
            "distance": dist[i] if i < len(dist) else None,
        })
    return out


# ------------------------------------------------------------------ BM25 I HIBRIDNA PRETRAGA
RRF_K = 60      # konstanta Reciprocal Rank Fusion
POOL = 20       # koliko kandidata uzimamo iz svake pretrage prije fuzije


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


def build_bm25(chunks):
    from rank_bm25 import BM25Okapi
    return BM25Okapi([tokenize(c["text"]) for c in chunks])


def _as_result(c, score=None):
    return {"text": c["text"], "doc": c["doc"], "start_page": c["start_page"],
            "end_page": c["end_page"], "distance": score}


def retrieve_bm25(bm25, chunks, question: str, k: int):
    scores = bm25.get_scores(tokenize(question))
    top = np.argsort(-scores)[:k]
    return [_as_result(chunks[i], float(scores[i])) for i in top]


def retrieve_hybrid(store, bm25, chunks, q_emb, question: str, k: int):
    """Vektorska + BM25, spojeno Reciprocal Rank Fusion (RRF)."""
    vec = retrieve(store, q_emb, POOL)
    scores = bm25.get_scores(tokenize(question))
    bm_top = np.argsort(-scores)[:POOL]
    fused, items = {}, {}
    for rank, r in enumerate(vec, 1):
        key = (r["doc"], r["start_page"], r["end_page"], r["text"])
        fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + rank)
        items[key] = r
    for rank, i in enumerate(bm_top, 1):
        c = chunks[i]
        key = (c["doc"], c["start_page"], c["end_page"], c["text"])
        fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + rank)
        items.setdefault(key, _as_result(c))
    best = sorted(fused, key=fused.get, reverse=True)[:k]
    return [dict(items[key], distance=fused[key]) for key in best]


# ------------------------------------------------------------------ PROVJERA POGOTKA
def parse_locations(dokument, stranica):
    """'2-OBP', '20' -> [('2-obp', 20, 20)]. Vraća [] ako lokacija nije potpuna."""
    dokument, stranica = str(dokument or "").strip(), str(stranica or "").strip()
    if not dokument or not stranica or stranica.lower() == "nan":
        return []
    docs = [norm_doc(d) for d in dokument.split(";") if d.strip()]
    pages = [s.strip() for s in stranica.split(";") if s.strip()]
    if len(pages) == 1 and len(docs) > 1:
        pages = pages * len(docs)
    if len(docs) == 1 and len(pages) > 1:
        docs = docs * len(pages)
    if len(docs) != len(pages):
        return []
    locs = []
    for d, p in zip(docs, pages):
        m = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", p)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
        elif re.match(r"^\d+(\.0)?$", p):
            a = b = int(float(p))
        else:
            return []
        locs.append((d, min(a, b), max(a, b)))
    return locs


def doc_matches(wanted: str, source: str) -> bool:
    """Blaga provjera naziva: '2-obp' odgovara i izvoru '_2_obp_p2_1_sedmica...'."""
    w = re.sub(r"[^a-z0-9]+", "", wanted.lower())
    s = re.sub(r"[^a-z0-9]+", "", source.lower())
    return bool(w) and (w in s or s in w)


def location_hit(retrieved, locs):
    """1 ako je bar jedan od dohvaćenih segmenata na traženoj stranici traženog dokumenta, inače 0."""
    for r in retrieved:
        for d, a, b in locs:
            if doc_matches(d, r["doc"]) and r["start_page"] is not None \
                    and not (r["end_page"] < a or r["start_page"] > b):
                return 1
    return 0