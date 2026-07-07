from typing import List
import re

try:
    import pdfplumber
except:
    pdfplumber = None

try:
    from PyPDF2 import PdfReader
except:
    PdfReader = None


def extract_text_from_pdf(path: str) -> str:
    text_parts = []

    if pdfplumber:
        try:
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    text_parts.append(page.extract_text() or "")
            return "\n".join(text_parts)
        except:
            pass

    if PdfReader:
        reader = PdfReader(path)
        for page in reader.pages:
            try:
                text_parts.append(page.extract_text() or "")
            except:
                text_parts.append("")
        return "\n".join(text_parts)

    raise RuntimeError("Nema PDF parsera.")


def clean_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
    """
    Hybrid chunking:
    - QA blokovi ostaju cijeli
    - ostalo ide sliding window (chunk_size + overlap)
    """

    chunks = []

    qa_blocks = re.split(r'(?=PITANJE:|Pitanje:)', text)

    for block in qa_blocks:
        block = block.strip()
        if not block:
            continue

        # ako je QA blok → ne diraj
        if "PITANJE" in block and "ODGOVOR" in block:
            chunks.append(block)
            continue

        # sliding window
        start = 0
        while start < len(block):
            chunk = block[start:start + chunk_size]
            if len(chunk) > 50:
                chunks.append(chunk.strip())
            start += chunk_size - overlap

    return chunks