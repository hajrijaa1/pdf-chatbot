from bisect import bisect_right
from collections import Counter
from typing import List
import re

try:
    import pdfplumber
except Exception:
    pdfplumber = None

try:
    from PyPDF2 import PdfReader
except Exception:
    PdfReader = None


# Verzija ekstrakcije teksta. Povećava se kad se promijeni način čitanja PDF-a,
# da se stari cache indeksa automatski poništi.
EXTRACT_VERSION = 4

# LaTeX PDF-ovi (npr. radovi iz repozitorija) pamte č, ć, š, ž, đ kao dva znaka: slovo + oznaka
# ("tehnicˇkoj", "c´e", "izmed¯u"). Zamjenjuju se pravim slovima.
_ACCENT_PAIRS = {
    "cˇ": "č", "Cˇ": "Č", "sˇ": "š", "Sˇ": "Š", "zˇ": "ž", "Zˇ": "Ž",
    "c´": "ć", "C´": "Ć", "d¯": "đ", "D¯": "Đ",
}
_ACCENT_PATTERN = re.compile("|".join(re.escape(k) for k in _ACCENT_PAIRS))


def fix_accents(text: str) -> str:
    return _ACCENT_PATTERN.sub(lambda m: _ACCENT_PAIRS[m.group(0)], text)


def _is_doubled(tok: str, min_len: int) -> bool:
    return (len(tok) >= min_len and len(tok) % 2 == 0 and tok[0::2] == tok[1::2]
            and any(ch.isalnum() for ch in tok))


def fix_doubled_letters(text: str) -> str:
    """
    Neki PDF-ovi (lažno podebljan tekst) imaju svaki znak udvostručen: "PPRREEVVEENNCCIIJJAA",
    "••eedduukkoovvaattii". Ako stranica ima bar 3 takve riječi sa slovima (4+ znaka), svi tokeni
    sastavljeni od udvojenih znakova (2+ znaka) se skupe na po jedan znak iz para.
    Stranice bez tog problema se ne diraju.
    """
    tokens = re.findall(r"\S+", text)
    if sum(1 for t in tokens if _is_doubled(t, 4) and any(c.isalpha() for c in t)) < 3:
        return text

    def fix(m):
        t = m.group(0)
        return t[::2] if _is_doubled(t, 2) else t

    return re.sub(r"\S+", fix, text)


# Stari YUSCII/ISO 646-YU font: neki stari srpski/bosanski PDF-ovi pamte č,ć,š,đ,ž
# kao znakove ~ } { | `  (npr. "dono{enju", "odgovaraju}oj").
_YUSCII = {"~": "č", "^": "Č", "{": "š", "[": "Š", "}": "ć", "]": "Ć",
           "`": "ž", "@": "Ž", "|": "đ", "\\": "Đ"}
_YUSCII_PATTERN = re.compile(r"[A-Za-z][~{}`|^@\[\]\\][A-Za-z]")


def repair_encoding(pages: List[str]) -> List[str]:
    """
    Ako dokument ima pokvareno YUSCII kodiranje (mnogo znakova ~ { } ` | usred riječi,
    a gotovo nijedno pravo č/ć/š/đ/ž), zamijeni ih pravim slovima. Inače ne dira ništa
    (engleski tekst s uglatim zagradama u literaturi ostaje netaknut).
    """
    pages = [fix_doubled_letters(fix_accents(p)) for p in pages]
    text = "\n".join(pages)
    inside = len(_YUSCII_PATTERN.findall(text))
    real = sum(text.count(c) for c in "čćšđžČĆŠĐŽ")
    if inside >= 50 and real < 0.1 * inside:
        return ["".join(_YUSCII.get(ch, ch) for ch in p) for p in pages]
    return pages


def _column_split(page):
    """
    Vraća x-koordinatu praznine (žlijeba) između dvije kolone teksta, ili None ako stranica
    nije u dvije kolone. Traži uski okomiti pojas (8 pt) blizu sredine stranice koji gotovo
    nijedna riječ ne dodiruje. Kod jednokolonskog teksta, tabela i slajdova svaki okomiti pojas
    siječe riječi u većini redova, pa se stranica ne mijenja.
    """
    words = page.extract_words()
    n = len(words)
    if n < 80:
        return None
    lo, hi = page.width * 0.3, page.width * 0.7
    best_x, best_cnt = None, n + 1
    x = lo
    while x <= hi:
        cnt = sum(1 for w in words if w["x0"] < x + 4 and w["x1"] > x - 4)
        if cnt < best_cnt:
            best_x, best_cnt = x, cnt
        x += 2
    if best_cnt / n > 0.03:
        return None
    left = sum(1 for w in words if w["x1"] <= best_x)
    right = sum(1 for w in words if w["x0"] >= best_x)
    if left / n < 0.3 or right / n < 0.3:
        return None
    return best_x


def _extract(page) -> str:
    """
    Običan extract_text(). Ako se zalijepe riječi (nekoliko 'riječi' duljih od 28 znakova,
    tipično kod LaTeX PDF-ova sa zbijenim razmacima), ponovi s užim razmakom (x_tolerance=2).
    """
    text = page.extract_text() or ""
    long_tokens = [t for t in text.split() if len(t) > 28 and "http" not in t and "/" not in t]
    if len(long_tokens) >= 2 or any(len(t) > 45 for t in long_tokens):
        retry = page.extract_text(x_tolerance=2) or ""
        if retry:
            return retry
    return text


def _page_text(page) -> str:
    x = _column_split(page)
    if x is not None:
        left = _extract(page.crop((0, 0, x, page.height)))
        right = _extract(page.crop((x, 0, page.width, page.height)))
        return left + "\n" + right
    return _extract(page)


def extract_pages_from_pdf(path: str) -> List[str]:
    """
    Vraća listu tekstova, jedan po stranici (indeks 0 = stranica 1).
    Stranice u dvije kolone se čitaju kolonu po kolonu, a pokvareno YUSCII kodiranje se popravlja.
    """
    pages = []

    if pdfplumber:
        try:
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    try:
                        pages.append(_page_text(page))
                    except Exception:
                        pages.append(page.extract_text() or "")
            return repair_encoding(pages)
        except Exception:
            pages = []

    if PdfReader:
        reader = PdfReader(path)
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                pages.append("")
        return repair_encoding(pages)

    raise RuntimeError("Nema PDF parsera (instaliraj pdfplumber ili PyPDF2).")


def extract_text_from_pdf(path: str) -> str:
    return "\n".join(extract_pages_from_pdf(path))


def clean_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def find_repeated_lines(pages: List[str], min_frac: float = 0.4, min_pages: int = 5):
    """Linije koje se ponavljaju na velikom broju stranica (podnožja, zaglavlja slajdova)."""
    if len(pages) < min_pages:
        return []
    cnt = Counter()
    for p in pages:
        for line in {l.strip() for l in p.split("\n") if l.strip()}:
            cnt[line] += 1
    limit = max(2, int(len(pages) * min_frac))
    return [(l, c) for l, c in cnt.most_common() if c >= limit and len(l) <= 150]


def strip_repeated_lines(pages: List[str], min_frac: float = 0.4, min_pages: int = 5) -> List[str]:
    """Uklanja ponavljane linije (podnožje slajda) i same brojeve stranica."""
    rep = {l for l, _ in find_repeated_lines(pages, min_frac, min_pages)}
    out = []
    for p in pages:
        keep = []
        for line in p.split("\n"):
            s = line.strip()
            if s in rep:
                continue
            if re.fullmatch(r"\d{1,3}", s):   # sam broj slajda
                continue
            keep.append(line)
        out.append("\n".join(keep))
    return out


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
    """Sliding window segmentacija (bez posebnog tretmana QA blokova)."""
    chunks = []
    step = max(1, chunk_size - overlap)
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size]
        if len(chunk.strip()) > 50:
            chunks.append(chunk.strip())
        start += step
    return chunks


def chunk_pages(pages: List[str], chunk_size: int = 800, overlap: int = 200) -> List[dict]:
    """
    Isti sliding window kao chunk_text, ali pamti na kojim se stranicama
    segment nalazi. Vraća listu: {"text", "start_page", "end_page"} (stranice od 1).
    """
    cleaned = [clean_text(p) for p in pages]
    text = ""
    starts = []
    for p in cleaned:
        starts.append(len(text))
        text += p + "\n"

    chunks = []
    step = max(1, chunk_size - overlap)
    start = 0
    while start < len(text):
        piece = text[start:start + chunk_size]
        if len(piece.strip()) > 50:
            end = start + len(piece) - 1
            chunks.append({
                "text": piece.strip(),
                "start_page": bisect_right(starts, start),
                "end_page": bisect_right(starts, end),
            })
        start += step
    return chunks