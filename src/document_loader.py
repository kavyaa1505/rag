import re
from io import BytesIO
from typing import Dict, Iterable, List

from pdf2image import convert_from_bytes
from PIL import Image
from PyPDF2 import PdfReader
import pytesseract

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

CITATION_PATTERN = re.compile(r"\[\d+(?:,\s*\d+)*\]")
TABLE_PATTERN = re.compile(r"\d+\.\d+\s*(?:\u00B1|\+/-)\s*\d+\.\d+")
URL_PATTERN = re.compile(r"https?://\S+")
FILE_PATTERN = re.compile(r"\b\w+\.pdf\b", re.IGNORECASE)
SOURCE_KEYWORD = re.compile(r"\bsources?\b", re.IGNORECASE)


def _chunk_text(text: str) -> List[str]:
    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)
    while start < text_length:
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return [chunk for chunk in chunks if chunk]


def _extract_text_from_pdf(stream: BytesIO) -> str:
    reader = PdfReader(stream)
    pages = []
    # Text extraction via PDF parser
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    # OCR fallback via rendering pages as images (helps figures)
    try:
        stream.seek(0)
        images = convert_from_bytes(stream.read(), fmt="png")
        for img in images:
            with BytesIO() as buf:
                img.save(buf, format="PNG")
                buf.seek(0)
                pages.append(_extract_text_from_image(buf))
    except Exception:
        pass
    return "\n".join(pages)


def _extract_text_from_image(stream: BytesIO) -> str:
    image = Image.open(stream)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return pytesseract.image_to_string(image)


def _sanitize_text(text: str) -> str:
    text = re.sub(CITATION_PATTERN, "", text)
    text = re.sub(TABLE_PATTERN, "", text)

    lines = text.splitlines()
    filtered = []
    for line in lines:
        stripped = line.strip()
        low = stripped.lower()
        if not stripped:
            continue
        if low.startswith("answer") or low.startswith("sources"):
            continue
        if "in your response" in low or "use correct" in low or "make it only" in low:
            continue
        filtered.append(stripped)

    cleaned = " ".join(filtered)
    cleaned = re.sub(URL_PATTERN, "", cleaned)
    cleaned = re.sub(FILE_PATTERN, "", cleaned)
    cleaned = re.sub(SOURCE_KEYWORD, "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def load_documents(file_streams: Iterable) -> List[Dict]:
    """
    Convert PDF and image uploads into chunked text blocks with metadata.
    """
    chunks: List[Dict] = []
    for uploaded in file_streams:
        name = getattr(uploaded, "name", "upload")
        mime = getattr(uploaded, "type", "").lower()
        uploaded.seek(0)
        raw = BytesIO(uploaded.read())

        if name.lower().endswith(".pdf") or "pdf" in mime:
            text = _extract_text_from_pdf(raw)
            content_type = "document"
        else:
            raw.seek(0)
            text = _extract_text_from_image(raw)
            content_type = "image"

        text = _sanitize_text(text)

        for idx, chunk in enumerate(_chunk_text(text)):
            chunks.append(
                {
                    "text": chunk,
                    "source": name,
                    "chunk_id": idx,
                    "content_type": content_type,
                }
            )

    return chunks
