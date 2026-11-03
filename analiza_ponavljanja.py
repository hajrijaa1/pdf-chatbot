"""
analiza_ponavljanja.py - analiza ponovljenih mjerenja (podskup pitanja x više ponavljanja x više modela).

Čita sve foldere rezultati/*__podskup*/odgovori.csv (nastaju kad se pokreće pokreni_test.py s --podskup N --ponavljanja 5)
i piše u rezultati/korak5_analiza/ :
    po_ponavljanju.csv          jedan red po (model, konfiguracija, ponavljanje): medijan, P95, tokeni/s, RAM, CPU, disk
    sazetak.csv                 jedan red po (model, konfiguracija): medijan medijana, raspon, 95% CI, varijacija
    testovi.txt                 statistički testovi (samo tamo gdje su metodološki opravdani) + objašnjenje
    distribucija_latencije.png  distribucija latencije po ponavljanjima i modelima
    izvjestaj.md                sve gore u jednom tekstu, spremno za dnevnik i rad

Pokretanje (iz foldera projekta):
    python analiza_ponavljanja.py
    python analiza_ponavljanja.py --rezultati rezultati --filter podskup20 --bootstrap 10000
"""
import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats

NUM = ["response_time", "tokens_per_s", "completion_tokens", "prompt_tokens", "cpu_lm_avg", "ram_lm_peak_mb",
       "ram_app_peak_mb", "ram_sys_peak_mb", "disk_read_mb", "retrieval_hit"]


def fmt(x, d=2):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace(".", ",")


def p95(a):
    return float(np.quantile(a, 0.95))


def load(rez, filt):
    frames = []
    for f in sorted(glob.glob(os.path.join(rez, f"*__{filt}*", "odgovori.csv"))):
        d = pd.read_csv(f, encoding="utf-8-sig")
        if d.empty:
            continue
        for c in NUM:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d["folder"] = os.path.basename(os.path.dirname(f))
        d["konfig"] = (d["pretraga"].astype(str) + "-c" + d["chunk_size"].astype(str) + "-k" + d["top_k"].astype(str))
        d["uslov"] = d["uslov"].astype(str)
        frames.append(d)
    if not frames:
        raise SystemExit(f"Nema foldera rezultati/*__{filt}*/odgovori.csv. Prvo pokreni Korak 5 (--podskup N --ponavljanja 5).")
    return pd.concat(frames, ignore_index=True)


def boot_ci(df, stat, n_boot, rng):
    """Bootstrap po PITANJIMA (klaster): pitanja se uzorkuju s ponavljanjem, sva njihova ponavljanja idu sa njima.
    Tako CI uračunava i razliku među pitanjima i razliku među ponavljanjima."""
    ids = df["question_id"].unique()
    groups = {q: g["response_time"].to_numpy() for q, g in df.groupby("question_id")}
    out = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        out[i] = stat(np.concatenate([groups[q] for q in pick]))
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def t_ci(vals):
    v = np.asarray(vals, dtype=float)
    if len(v) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean() - h), float(v.mean() + h)


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rezultati", default="rezultati")
    ap.add_argument("--filter", default="podskup", help="dio imena foldera (default: podskup)")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    df = load(args.rezultati, args.filter)
    df = df[df["response_time"].notna()].copy()
    out = os.path.join(args.rezultati, "korak5_analiza")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    keys = df[["model", "uslov", "konfig"]].drop_duplicates().sort_values(["konfig", "model"]).values.tolist()

    # ---------- po ponavljanju ----------
    rows = []
    for (m, u, k), g in df.groupby(["model", "uslov", "konfig"]):
        for rep, r in g.groupby("ponavljanje"):
            rows.append({
                "model": m, "uslov": u, "konfig": k, "ponavljanje": int(rep), "n": len(r),
                "latencija_medijan_s": r["response_time"].median(), "latencija_p95_s": p95(r["response_time"]),
                "latencija_prosjek_s": r["response_time"].mean(),
                "tokeni_po_s_medijan": r["tokens_per_s"].median(),
                "ram_lm_vrh_mb": r["ram_lm_peak_mb"].max(), "ram_app_vrh_mb": r["ram_app_peak_mb"].max(),
                "ram_app_medijan_vrha_mb": r["ram_app_peak_mb"].median(),
                "ram_sistem_vrh_mb": r["ram_sys_peak_mb"].max(), "cpu_lm_prosjek_pct": r["cpu_lm_avg"].mean(),
                "upita_disk_preko_50mb": int((r["disk_read_mb"] > 50).sum()),
                "hit_rate": r["retrieval_hit"].mean() if r["retrieval_hit"].notna().any() else np.nan,
            })
    per = pd.DataFrame(rows).sort_values(["konfig", "model", "ponavljanje"])
    per.round(3).to_csv(os.path.join(out, "po_ponavljanju.csv"), index=False, encoding="utf-8-sig")

    # ---------- sažetak ----------
    summ = []
    for m, u, k in keys:
        g = df[(df.model == m) & (df.uslov == u) & (df.konfig == k)]
        p = per[(per.model == m) & (per.uslov == u) & (per.konfig == k)]
        meds = p["latencija_medijan_s"].to_numpy()
        lo_t, hi_t = t_ci(meds)
        lo_b, hi_b = boot_ci(g, np.median, args.bootstrap, rng)
        plo_b, phi_b = boot_ci(g, p95, args.bootstrap, rng)
        tt = t_ci(p["tokeni_po_s_medijan"].to_numpy())
        summ.append({
            "model": m, "uslov": u, "konfig": k, "ponavljanja": len(p), "pitanja": g["question_id"].nunique(),
            "opservacija": len(g),
            "latencija_medijan_s": g["response_time"].median(),
            "medijan_po_ponavljanju_min": meds.min(), "medijan_po_ponavljanju_max": meds.max(),
            "CV_medijana_pct": 100 * meds.std(ddof=1) / meds.mean() if len(meds) > 1 else np.nan,
            "CI95_t_medijana_od": lo_t, "CI95_t_medijana_do": hi_t,
            "CI95_boot_medijana_od": lo_b, "CI95_boot_medijana_do": hi_b,
            "latencija_p95_s": p95(g["response_time"]), "CI95_boot_p95_od": plo_b, "CI95_boot_p95_do": phi_b,
            "tokeni_po_s_medijan": g["tokens_per_s"].median(), "tokeni_po_s_CI95_t_od": tt[0], "tokeni_po_s_CI95_t_do": tt[1],
            "ram_lm_vrh_mb_min": p["ram_lm_vrh_mb"].min(), "ram_lm_vrh_mb_max": p["ram_lm_vrh_mb"].max(),
            "ram_app_vrh_mb_min": p["ram_app_vrh_mb"].min(), "ram_app_vrh_mb_max": p["ram_app_vrh_mb"].max(),
            "ram_sistem_vrh_mb_min": p["ram_sistem_vrh_mb"].min(), "ram_sistem_vrh_mb_max": p["ram_sistem_vrh_mb"].max(),
            "cpu_lm_prosjek_pct": g["cpu_lm_avg"].mean(),
            "upita_disk_preko_50mb": int((g["disk_read_mb"] > 50).sum()),
            "korelacija_latencija_tokeni": g["response_time"].corr(g["completion_tokens"]),
        })
    S = pd.DataFrame(summ)
    S.round(3).to_csv(os.path.join(out, "sazetak.csv"), index=False, encoding="utf-8-sig")

    # ---------- ponovljivost odgovora ----------
    det = []
    for m, u, k in keys:
        g = df[(df.model == m) & (df.uslov == u) & (df.konfig == k)]
        same = g.groupby("question_id")["final_answer"].nunique()
        det.append((m, k, int((same == 1).sum()), len(same)))

    # ---------- testovi ----------
    T = []
    T.append("STATISTIČKI TESTOVI\n")
    T.append("Napomena o opravdanosti: opservacije nisu nezavisne (ista pitanja se ponavljaju), pa se koriste uparene "
             "neparametarske procedure na nivou pitanja (medijan latencije pitanja preko ponavljanja). Uzorak je mali "
             "(oko 20 pitanja), pa p-vrijednosti služe kao dopunska potvrda intervala pouzdanosti, ne kao glavni rezultat. "
             "Testovi se ne koriste za RAM (jedna vrijednost po ponavljanju, 5 vrijednosti) niti za HitRate (pretraga ne zavisi od modela).\n")
    for k in sorted(df["konfig"].unique()):
        sub = df[df.konfig == k]
        mp = sub.groupby(["model", "question_id"])["response_time"].median().unstack(0).dropna()
        models = list(mp.columns)
        T.append(f"\n=== Konfiguracija {k}: poredba modela (uparena po pitanjima, n={len(mp)}) ===")
        if len(models) >= 3:
            fr = stats.friedmanchisquare(*[mp[m] for m in models])
            T.append(f"Friedman test (medijan latencije po pitanju, {len(models)} modela): chi2={fr.statistic:.2f}, p={fr.pvalue:.4g}")
        pairs = list(itertools.combinations(models, 2))
        if pairs:
            pv, eff, lbl = [], [], []
            for a, b in pairs:
                w = stats.wilcoxon(mp[a], mp[b])
                pv.append(w.pvalue)
                eff.append(float((mp[a] - mp[b]).median()))
                lbl.append((a, b))
            adj = holm(np.array(pv))
            T.append("Wilcoxon signed-rank po parovima (Holm korekcija za višestruka poređenja):")
            for (a, b), p_, pa, e in zip(lbl, pv, adj, eff):
                T.append(f"  {a} vs {b}: medijan razlike {e:+.2f} s, p={p_:.4g}, Holm p={pa:.4g}")
        T.append(f"\n--- Stabilnost kroz ponavljanja (ima li sistematskog trenda?), {k} ---")
        for m in models:
            g = sub[sub.model == m]
            tab = g.pivot_table(index="question_id", columns="ponavljanje", values="response_time").dropna()
            if tab.shape[1] >= 3 and len(tab) >= 5:
                fr = stats.friedmanchisquare(*[tab[c] for c in tab.columns])
                T.append(f"  {m}: Friedman preko {tab.shape[1]} ponavljanja (n={len(tab)} pitanja): chi2={fr.statistic:.2f}, p={fr.pvalue:.4g}")
    cfgs = sorted(df["konfig"].unique())
    if len(cfgs) >= 2:
        T.append("\n=== Poredba konfiguracija po modelu (uparena po pitanjima) ===")
        for m in sorted(df["model"].unique()):
            mp = df[df.model == m].groupby(["konfig", "question_id"])["response_time"].median().unstack(0).dropna()
            for a, b in itertools.combinations(mp.columns, 2):
                if len(mp) >= 6:
                    w = stats.wilcoxon(mp[a], mp[b])
                    T.append(f"  {m}: {a} vs {b}: medijan razlike {float((mp[a]-mp[b]).median()):+.2f} s, p={w.pvalue:.4g} (n={len(mp)}, bez korekcije)")
    open(os.path.join(out, "testovi.txt"), "w", encoding="utf-8").write("\n".join(T))

    # ---------- grafikon ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cfgs = sorted(df["konfig"].unique())
        fig, axes = plt.subplots(1, len(cfgs), figsize=(6.5 * len(cfgs), 4.8), squeeze=False)
        for ax, k in zip(axes[0], cfgs):
            sub = df[df.konfig == k]
            models = sorted(sub["model"].unique())
            pos, data, labels, colors = [], [], [], []
            x = 0
            pal = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2"]
            for mi, m in enumerate(models):
                for rep in sorted(sub[sub.model == m]["ponavljanje"].unique()):
                    data.append(sub[(sub.model == m) & (sub.ponavljanje == rep)]["response_time"].to_numpy())
                    pos.append(x)
                    labels.append(f"{rep}")
                    colors.append(pal[mi % len(pal)])
                    x += 1
                x += 1
            bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=True,
                            medianprops={"color": "black"}, flierprops={"markersize": 3})
            for patch, c in zip(bp["boxes"], colors):
                patch.set_facecolor(c)
                patch.set_alpha(0.7)
            ax.set_xticks(pos)
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_yscale("log")
            ax.set_ylabel("Latencija po pitanju (s), log skala")
            ax.set_xlabel("Ponavljanje")
            ax.set_title(f"{k}", pad=26)
            start = 0
            for mi, m in enumerate(models):
                n = sub[sub.model == m]["ponavljanje"].nunique()
                ax.text(start + (n - 1) / 2, 1.01, m, ha="center", va="bottom", fontsize=9, color=pal[mi % len(pal)],
                        transform=ax.get_xaxis_transform())
                start += n + 1
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle("Distribucija latencije po ponavljanjima (medijan = crna linija, kutija = IQR)", y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "distribucija_latencije.png"), dpi=150, bbox_inches="tight")
    except Exception as e:  # grafikon nije presudan
        print("Grafikon nije napravljen:", e)

    # ---------- izvještaj ----------
    L = ["# Korak 5: ponovljena mjerenja\n"]
    L.append(f"Pitanja: {int(S['pitanja'].max())}, ponavljanja: {int(S['ponavljanja'].max())}; "
             "bootstrap CI (po pitanjima) i t-interval preko medijana ponavljanja. RAM je maksimum kroz ponavljanje (RSS).\n")
    for k in sorted(S["konfig"].unique()):
        L.append(f"\n## Konfiguracija {k}\n")
        L.append("| Model | Medijan (s) | CI95 bootstrap | Raspon medijana po ponavljanju | CV | P95 (s) | CI95 P95 | Tokeni/s | "
                 "RAM app (MB) | RAM LM (MB) | RAM sistem (MB) | Upita s diskom >50 MB |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in S[S.konfig == k].iterrows():
            L.append(f"| {r.model} | {fmt(r.latencija_medijan_s)} | {fmt(r.CI95_boot_medijana_od)}–{fmt(r.CI95_boot_medijana_do)} | "
                     f"{fmt(r.medijan_po_ponavljanju_min)}–{fmt(r.medijan_po_ponavljanju_max)} | {fmt(r.CV_medijana_pct,1)}% | "
                     f"{fmt(r.latencija_p95_s)} | {fmt(r.CI95_boot_p95_od)}–{fmt(r.CI95_boot_p95_do)} | {fmt(r.tokeni_po_s_medijan)} | "
                     f"{fmt(r.ram_app_vrh_mb_min,0)}–{fmt(r.ram_app_vrh_mb_max,0)} | {fmt(r.ram_lm_vrh_mb_min,0)}–{fmt(r.ram_lm_vrh_mb_max,0)} | "
                     f"{fmt(r.ram_sistem_vrh_mb_min,0)}–{fmt(r.ram_sistem_vrh_mb_max,0)} | {int(r.upita_disk_preko_50mb)} |")
    L.append("\n## Ponovljivost odgovora (isti odgovor u svih ponavljanja)\n")
    for m, k, a, b in det:
        L.append(f"- {m} ({k}): {a} od {b} pitanja ima identičan odgovor u svim ponavljanjima")
    L.append("\n## Statistički testovi\n```\n" + "\n".join(T) + "\n```")
    L.append("\n## Ograničenja\n- Jedno hardversko okruženje (i5-11400H, 16 GB RAM, bez GPU ubrzanja), pa se apsolutne vrijednosti ne prenose na drugi hardver."
             "\n- Podskup od 20 pitanja iz tri domene (obrazovna/softverska, medicinska, pravna); intervali su široki zbog malog broja pitanja."
             "\n- Pristrasnost testnog skupa: pitanja su pisana prema dokumentima korpusa, a konfiguracija A birana na istim pitanjima."
             "\n- Zavisnost od parametara generisanja (temperatura 0, max 400 tokena, kvantizacija Q4_K_M, kontekst 4096)."
             "\n- Latencija prati broj generisanih tokena, pa je razlika među modelima dijelom razlika u dužini odgovora."
             "\n- Ograničena generalizacija: tri modela, jedan korpus, jezik pitanja bosanski.")
    open(os.path.join(out, "izvjestaj.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))
    print(f"\nSve je u: {out}")


if __name__ == "__main__":
    main()