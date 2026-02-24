"""
ContextRAD — Clinical Document Text Extraction

Extracts text from uploaded clinical documents (referral letters, lab reports,
prior radiology reports, discharge summaries) to feed into the EHR parser.

Strategy:
  1. PDF with embedded text → pdfplumber (fast, exact)
  2. Scanned PDF / image    → pytesseract OCR fallback
  3. Plain image (PNG/JPG)  → pytesseract directly
"""

import io
import tempfile
from pathlib import Path
from typing import List, Optional

import PIL.Image


SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

MIN_TEXT_LENGTH = 30


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Extract text from a clinical document.

    Returns the extracted text string, or an empty string on failure.
    """
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        return _extract_from_pdf(file_bytes)
    elif ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        return _ocr_image_bytes(file_bytes)
    else:
        return ""


def extract_text_multi(files: List[dict]) -> str:
    """Extract and concatenate text from multiple documents.

    Each item in `files` should have keys: 'bytes', 'name'.
    """
    parts = []
    for i, f in enumerate(files, 1):
        text = extract_text(f["bytes"], f["name"]).strip()
        if text:
            parts.append(f"[Document {i}: {f['name']}]\n{text}")
    return "\n\n".join(parts)


def _extract_from_pdf(file_bytes: bytes) -> str:
    """Try pdfplumber text extraction first; fall back to OCR if too little text."""
    text = _pdfplumber_extract(file_bytes)
    if len(text.strip()) >= MIN_TEXT_LENGTH:
        return text.strip()

    return _ocr_pdf_pages(file_bytes)


def _pdfplumber_extract(file_bytes: bytes) -> str:
    try:
        import pdfplumber
        pages_text = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    pages_text.append(t)
        return "\n\n".join(pages_text)
    except Exception:
        return ""


def _ocr_pdf_pages(file_bytes: bytes) -> str:
    """Convert PDF pages to images and OCR each one."""
    try:
        import pdfplumber
        import pytesseract
        pages_text = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                img = page.to_image(resolution=300).original
                text = pytesseract.image_to_string(img, lang="eng")
                if text.strip():
                    pages_text.append(text.strip())
        return "\n\n".join(pages_text)
    except Exception:
        return ""


def _ocr_image_bytes(file_bytes: bytes) -> str:
    """OCR a single image file."""
    try:
        import pytesseract
        img = PIL.Image.open(io.BytesIO(file_bytes))
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        return pytesseract.image_to_string(img, lang="eng").strip()
    except Exception:
        return ""
