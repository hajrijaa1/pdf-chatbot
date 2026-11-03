"""
analiza_pokrivenosti.py - poredba uslova (bez RAG-a, baseline, A, B, BM25) na ISTIM pitanjima:
  1) automatska pokrivenost ključnih riječi referentnog odgovora (privremeni pokazatelj tačnosti, NIJE rubrika),
  2) odbijanje (tačno / pogrešno),
  3) uparene statističke testove: Wilcoxon (pokrivenost, po pitanju) i egzaktni McNemar (HitRate pretrage).

Pokretanje (iz foldera projekta):
    python analiza_pokrivenosti.py
    python analiza_pokrivenosti.py --rezultati rezultati

Čita rezultati/*/odgovori.csv (folderi s '__podskup' se preskaču) i prepoznaje uslov po sadržaju:
    bez RAG-a = uslov bez_rag
    baseline  = vektorska, all-MiniLM-L6-v2, 800/200, top-3
    A         = hibridna, e5, 400/100, top-5
    B         = hibridna, e5, 800/200, top-3
    BM25      = bm25 (bilo koja veličina segmenta; navodi se u izlazu)
Pokrivenost: riječi referentnog odgovora od najmanje 4 slova, poređene po prvih 5 znakova (zbog padeža);
udio tih riječi koje se nalaze u odgovoru modela. Računa se na 125 pitanja koja imaju odgovor.
Izlaz: rezultati/pokrivenost_analiza/{pokrivenost.csv, testovi.txt, izvjestaj.md}
"""
import argparse
import glob
import itertools
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

NO_ANS = "nije pronađen"


def stems(text):
    words = re.findall(r"[^\W\d_]{4,}", str(text).lower())
    return {w[:5] for w in words}


def coverage(ref, ans):
    r = stems(ref)
    if not r:
        return np.nan
    a = stems(ans)
    return len(r & a) / len(r)


def label(d):
    r = d.iloc[0]
    if r["uslov"] == "bez_rag":
        return "bez RAG-a"
    p, e, c, k = r["pretraga"], str(r["embedder"]), int(r["chunk_size"]), int(r["top_k"])
    if p == "bm25":
        return f"BM25 (c{c}-k{k})"
    if p == "vektorska" and "MiniLM" in e and c == 800 and k == 3:
        return "baseline"
    if p == "hibridna" and "e5" in e and c == 400 and k == 5:
        return "A"
    if p == "hibridna" and "e5" in e and c == 800 and k == 3:
        return "B"
    return f"{p}-c{c}-k{k}"


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def fmt(x, d=3):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rezultati", default="rezultati")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = os.path.join(args.rezultati, "pokrivenost_analiza")
    os.makedirs(out, exist_ok=True)

    runs = {}
    for f in sorted(glob.glob(os.path.join(args.rezultati, "*", "odgovori.csv"))):
        if "podskup" in os.path.dirname(f):
            continue
        d = pd.read_csv(f, encoding="utf-8-sig")
        if d.empty or d["question_id"].nunique() < 100:
            continue
        d = d.copy()
        d["ima"] = d["ima_odgovor"].astype(str).str.strip().str.lower().isin(["", "da", "yes", "1", "true"])
        d["pokrivenost"] = [coverage(r, a) if i else np.nan for r, a, i in zip(d["referentni_odgovor"], d["final_answer"], d["ima"])]
        d["kaze_nema"] = d["final_answer"].astype(str).str.contains(NO_ANS, case=False)
        d["retrieval_hit"] = pd.to_numeric(d["retrieval_hit"], errors="coerce")
        runs[(d["model"].iloc[0], label(d))] = d
    if not runs:
        raise SystemExit("Nema runova od 150 pitanja u rezultati/.")

    models = sorted({m for m, _ in runs})
    order = ["bez RAG-a", "baseline", "A", "B"]
    labs = sorted({l for _, l in runs}, key=lambda l: (order.index(l) if l in order else 99, l))

    rows = []
    for m in models:
        for l in labs:
            d = runs.get((m, l))
            if d is None:
                continue
            pos, neg = d[d["ima"]], d[~d["ima"]]
            hit = pos[pos["retrieval_hit"] == 1]
            rows.append({
                "model": m, "uslov": l, "pitanja_s_odgovorom": len(pos),
                "pokrivenost_prosjek_125": pos["pokrivenost"].mean(),
                "pokrivenost_medijan_125": pos["pokrivenost"].median(),
                "pokrivenost_kad_pretraga_pogodila": hit["pokrivenost"].mean() if len(hit) else np.nan,
                "n_pretraga_pogodila": len(hit),
                "pokrivenost_kad_pretraga_promasila": pos[pos["retrieval_hit"] == 0]["pokrivenost"].mean() if (pos["retrieval_hit"] == 0).any() else np.nan,
                "hit_rate": pos["retrieval_hit"].mean() if pos["retrieval_hit"].notna().any() else np.nan,
                "tacno_odbijeno": neg["kaze_nema"].mean() if len(neg) else np.nan,
                "pogresno_odbijeno": pos["kaze_nema"].mean(),
            })
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(out, "pokrivenost.csv"), index=False, encoding="utf-8-sig")

    T = ["TESTOVI (uparena poredba na istim pitanjima)\n",
         "Pokrivenost ključnih riječi je automatska aproksimacija tačnosti (ne rubrika). Wilcoxon signed-rank je na nivou pitanja "
         "(125 pitanja s odgovorom), Holm korekcija unutar modela. McNemar je egzaktan (binomni) test na pitanjima gdje se dvije "
         "konfiguracije pretrage razlikuju.\n"]
    pair_rows = []
    for m in models:
        T.append(f"\n=== {m}: pokrivenost, uparena poredba ===")
        have = [l for l in labs if (m, l) in runs]
        comps = list(itertools.combinations(have, 2))
        res = []
        for a, b in comps:
            da = runs[(m, a)].set_index("question_id")["pokrivenost"].dropna()
            db = runs[(m, b)].set_index("question_id")["pokrivenost"].dropna()
            idx = da.index.intersection(db.index)
            x, y = da.loc[idx].to_numpy(), db.loc[idx].to_numpy()
            diff = y - x  # b - a
            try:
                p = stats.wilcoxon(x, y).pvalue if np.any(diff != 0) else 1.0
            except ValueError:
                p = 1.0
            boots = [rng.choice(diff, len(diff)).mean() for _ in range(args.bootstrap)]
            res.append((a, b, len(idx), float(diff.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)), p))
        adj = holm([r[-1] for r in res]) if res else []
        for (a, b, n, dm, lo, hi, p), pa in zip(res, adj):
            T.append(f"  {b} minus {a}: razlika pokrivenosti {dm:+.3f} (95% CI {lo:+.3f} do {hi:+.3f}), n={n}, Wilcoxon p={p:.4g}, Holm p={pa:.4g}")
            pair_rows.append({"model": m, "a": a, "b": b, "n": n, "razlika_b_minus_a": dm, "ci_od": lo, "ci_do": hi, "p": p, "p_holm": pa})
    pd.DataFrame(pair_rows).round(5).to_csv(os.path.join(out, "testovi_pokrivenost.csv"), index=False, encoding="utf-8-sig")

    # McNemar na HitRate (pretraga ne zavisi od modela: uzima se prvi model koji ima oba uslova)
    T.append("\n=== HitRate pretrage: egzaktni McNemar (uparen po pitanjima, 125 pitanja s odgovorom) ===")
    rl = [l for l in labs if l != "bez RAG-a"]
    mc = []
    for a, b in itertools.combinations(rl, 2):
        for m in models:
            if (m, a) in runs and (m, b) in runs:
                da = runs[(m, a)]; db = runs[(m, b)]
                ha = da[da["ima"]].set_index("question_id")["retrieval_hit"]
                hb = db[db["ima"]].set_index("question_id")["retrieval_hit"]
                idx = ha.index.intersection(hb.index)
                x, y = ha.loc[idx].fillna(0).to_numpy(), hb.loc[idx].fillna(0).to_numpy()
                b01 = int(((x == 0) & (y == 1)).sum())  # samo b pogodila
                b10 = int(((x == 1) & (y == 0)).sum())  # samo a pogodila
                p = stats.binomtest(b01, b01 + b10, 0.5).pvalue if (b01 + b10) > 0 else 1.0
                mc.append((a, b, m, int(x.sum()), int(y.sum()), b10, b01, p))
                break
    adj = holm([r[-1] for r in mc]) if mc else []
    for (a, b, m, ha_, hb_, b10, b01, p), pa in zip(mc, adj):
        T.append(f"  {a} ({ha_} pogodaka) naspram {b} ({hb_}): samo {a} pogodila {b10}, samo {b} pogodila {b01}; McNemar p={p:.4g}, Holm p={pa:.4g} (podaci modela {m})")

    # provjera da pretraga ne zavisi od modela
    T.append("\n=== Provjera: pretraga ne zavisi od modela (HitRate po modelu) ===")
    for l in rl:
        vals = []
        for m in models:
            if (m, l) in runs:
                d = runs[(m, l)]
                vals.append(f"{m}: {int(d[d['ima']]['retrieval_hit'].sum())}")
        T.append(f"  {l}: " + "; ".join(vals))
    open(os.path.join(out, "testovi.txt"), "w", encoding="utf-8").write("\n".join(T))

    L = ["# Poredba uslova na istim pitanjima (automatska pokrivenost ključnih riječi)\n",
         "Pokrivenost je automatska aproksimacija tačnosti, ne ocjena po rubrici. Računa se na 125 pitanja s odgovorom (prosjek udjela ključnih riječi referentnog odgovora koje se nalaze u odgovoru modela).\n",
         "| Model | Uslov | Pokrivenost (125) | Pokrivenost kad je pretraga pogodila | Kad je pretraga promašila | HitRate | Tačno odbijeno | Pogrešno odbijeno |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in R.iterrows():
        L.append(f"| {r.model} | {r.uslov} | {fmt(r.pokrivenost_prosjek_125)} | {fmt(r.pokrivenost_kad_pretraga_pogodila)} ({int(r.n_pretraga_pogodila)}) | "
                 f"{fmt(r.pokrivenost_kad_pretraga_promasila)} | {fmt(r.hit_rate)} | {fmt(r.tacno_odbijeno)} | {fmt(r.pogresno_odbijeno)} |")
    L.append("\n```\n" + "\n".join(T) + "\n```")
    open(os.path.join(out, "izvjestaj.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))
    print(f"\nSve je u: {out}")


if __name__ == "__main__":
    main()