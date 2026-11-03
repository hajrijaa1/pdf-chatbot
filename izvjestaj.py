"""
izvjestaj.py - pravi Excel izvještaj iz sirovog CSV loga (zamjenjuje izracunaj_prosjeke.py).

    python izvjestaj.py
    python izvjestaj.py --log rezultati/log_eksperimenta.csv --izlaz rezultati/izvjestaj.xlsx

Listovi u Excelu:
  Sazetak   - jedan red po (model, uslov): vrijeme, tokeni/s, CPU, RAM, retrieval pogodak, ocjene, upozorenja
  Sumnjivi  - odgovori koje treba ručno pogledati (prazni, presječeni, vrlo kratki, greške)
  Detalji   - svi redovi loga (tu upisuješ ocjene 0-2 u kolone ocjena_*)
"""
import argparse
import os

import pandas as pd

LOG = os.path.join("rezultati", "log_eksperimenta.csv")
OUT = os.path.join("rezultati", "izvjestaj.xlsx")
GRADES = ["ocjena_tacnost", "ocjena_potkrijepljenost", "ocjena_relevantnost", "ocjena_potpunost"]


def p95(s):
    s = s.dropna()
    return s.quantile(0.95) if len(s) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=LOG)
    ap.add_argument("--izlaz", default=OUT)
    ap.add_argument("--kratko", type=int, default=40, help="odgovor kraći od N znakova = 'kratak'")
    args = ap.parse_args()

    df = pd.read_csv(args.log, encoding="utf-8-sig")
    num = ["response_time", "tokens_per_s", "cpu_lm_avg", "cpu_sys_avg", "ram_lm_start_mb", "ram_lm_peak_mb",
           "ram_lm_delta_mb", "ram_sys_peak_mb", "completion_tokens", "retrieval_hit"] + GRADES
    for c in num:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["final_answer"] = df["final_answer"].fillna("").astype(str)
    df["duzina_odgovora"] = df["final_answer"].str.len()
    df["nije_pronadjeno"] = df["final_answer"].str.contains("Informacija nije pronađena", regex=False)
    df["kratak"] = (df["duzina_odgovora"] < args.kratko) & ~df["nije_pronadjeno"]
    df["presjecen"] = df["finish_reason"].eq("length")
    df["prazan"] = df["empty_after_cleaning"].astype(str).str.lower().eq("true") | df["final_answer"].str.strip().eq("")
    df["greska"] = df["final_answer"].str.startswith("[LLM")

    rows = []
    for (model, uslov), g in df.groupby(["model", "uslov"]):
        r = {
            "model": model, "uslov": uslov, "n_odgovora": len(g),
            "vrijeme_medijan_s": g["response_time"].median(),
            "vrijeme_P95_s": p95(g["response_time"]),
            "tokeni_po_s": g["tokens_per_s"].mean(),
            "cpu_lm_prosjek_%": g["cpu_lm_avg"].mean(),
            "ram_lm_start_MB": g["ram_lm_start_mb"].mean(),
            "ram_lm_vrh_MB": g["ram_lm_peak_mb"].max(),
            "ram_sistem_vrh_MB": g["ram_sys_peak_mb"].max(),
            "retrieval_pogodak_%": (100 * g["retrieval_hit"].mean()) if g["retrieval_hit"].notna().any() else None,
            "nije_pronadjeno": int(g["nije_pronadjeno"].sum()),
            "kratki_odgovori": int(g["kratak"].sum()),
            "presjeceni_length": int(g["presjecen"].sum()),
            "prazni": int(g["prazan"].sum()),
            "greske": int(g["greska"].sum()),
        }
        for c in GRADES:
            r[c + "_prosjek"] = g[c].mean() if g[c].notna().any() else None
        rows.append(r)
    summ = pd.DataFrame(rows).round(2)

    sus = df[df["kratak"] | df["presjecen"] | df["prazan"] | df["greska"]].copy()
    sus["razlog"] = sus.apply(lambda r: ", ".join(k for k, v in
                              (("kratak", r["kratak"]), ("presječen", r["presjecen"]),
                               ("prazan", r["prazan"]), ("greška", r["greska"])) if v), axis=1)
    sus = sus[["model", "uslov", "question_id", "question", "razlog", "response_time", "finish_reason",
               "completion_tokens", "raw_answer", "final_answer", "retrieved_pages"]]

    os.makedirs(os.path.dirname(args.izlaz) or ".", exist_ok=True)
    det = df.drop(columns=["duzina_odgovora", "nije_pronadjeno", "kratak", "presjecen", "prazan", "greska"])
    with pd.ExcelWriter(args.izlaz, engine="openpyxl") as w:
        summ.to_excel(w, sheet_name="Sazetak", index=False)
        sus.to_excel(w, sheet_name="Sumnjivi", index=False)
        det.to_excel(w, sheet_name="Detalji", index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:50])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 50)

    print(summ.T.to_string())
    print(f"\nSumnjivih odgovora: {len(sus)} (list 'Sumnjivi')")
    print("Snimljeno:", args.izlaz)


if __name__ == "__main__":
    main()
