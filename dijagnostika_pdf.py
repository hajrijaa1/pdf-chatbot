"""
dijagnostika_pdf.py - provjerava kako sistem vidi PDF-ove (posebno slajdove s predavanja).

    python dijagnostika_pdf.py --pdf pdf_korpus

Za svaki PDF ispisuje: broj stranica, koliko stranica nema teksta (slika/dijagram),
koje se linije ponavljaju na većini stranica (podnožja slajdova) i primjer segmenata.
Rezultat: rezultati/dijagnostika_pdf.csv
"""
import argparse
import csv
import os
import statistics

from pdf_processor import chunk_pages, clean_text, extract_pages_from_pdf, find_repeated_lines, strip_repeated_lines

try:
    import pdfplumber
except Exception:
    pdfplumber = None


def count_images(path):
    """Broj slika po stranici (slajdovi često imaju logo/pozadinu na svakoj stranici, pa sam broj ne znači mnogo)."""
    if not pdfplumber:
        return None
    try:
        with pdfplumber.open(path) as pdf:
            return [len(p.images) for p in pdf.pages]
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="pdf_korpus")
    ap.add_argument("--chunk", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--prag-prazno", type=int, default=40, help="stranica sa manje znakova = 'bez teksta'")
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.pdf) if f.lower().endswith(".pdf"))
    if not files:
        raise SystemExit(f"U folderu '{args.pdf}' nema PDF fajlova.")

    rows = []
    for fn in files:
        path = os.path.join(args.pdf, fn)
        pages = extract_pages_from_pdf(path)
        lens = [len(clean_text(p)) for p in pages]
        empty = [i + 1 for i, n in enumerate(lens) if n < args.prag_prazno]
        rep = find_repeated_lines(pages)
        stripped = strip_repeated_lines(pages)
        lens_s = [len(clean_text(p)) for p in stripped]
        total, total_s = sum(lens), sum(lens_s)
        ch = chunk_pages(pages, args.chunk, args.overlap)
        ch_s = chunk_pages(stripped, args.chunk, args.overlap)
        imgs = count_images(path)
        # stranice sa slikom I malo teksta = vjerovatno dijagram čiji se sadržaj ne čita
        img_pages = sum(1 for n, ln in zip(imgs, lens) if n and ln < 150) if imgs else None

        print("=" * 78)
        print(f"{fn}")
        print(f"  stranica: {len(pages)} | prosječno znakova po stranici: {statistics.mean(lens):.0f} "
              f"(medijan {statistics.median(lens):.0f})")
        print(f"  stranice bez teksta (<{args.prag_prazno} znakova): {len(empty)}"
              + (f"  -> {empty[:15]}{'...' if len(empty) > 15 else ''}" if empty else ""))
        if img_pages is not None:
            print(f"  stranice sa slikom i malo teksta (<150 znakova, vjerovatno dijagram): {img_pages}")
        if rep:
            print("  linije koje se ponavljaju na većini stranica (podnožja):")
            for l, c in rep[:5]:
                print(f"     {c:>3}x  {l[:90]!r}")
        else:
            print("  nema ponavljanih linija")
        print(f"  tekst: {total} znakova; nakon uklanjanja podnožja: {total_s} ({100 * (total - total_s) / max(total, 1):.1f}% manje)")
        print(f"  segmenata (800/200): {len(ch)}; nakon uklanjanja podnožja: {len(ch_s)}")
        rows.append({"dokument": fn, "stranica": len(pages), "prosj_znakova": round(statistics.mean(lens)),
                     "stranica_bez_teksta": len(empty), "stranica_dijagram_malo_teksta": img_pages,
                     "ponavljane_linije": len(rep), "znakova_ukupno": total, "znakova_bez_podnozja": total_s,
                     "segmenata": len(ch), "segmenata_bez_podnozja": len(ch_s)})
        if ch:
            mid = ch[len(ch) // 2]
            print(f"  primjer segmenta (str. {mid['start_page']}-{mid['end_page']}):")
            print("    | " + mid["text"][:350].replace("\n", "\n    | "))

    os.makedirs("rezultati", exist_ok=True)
    out = os.path.join("rezultati", "dijagnostika_pdf.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nSnimljeno:", out)


if __name__ == "__main__":
    main()
