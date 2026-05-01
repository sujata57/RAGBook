"""
image_service.py - RAGBook v2.7  (OCR Edition)
================================================
Replaces moondream/llava vision models with Tesseract OCR.
Zero extra disk space. Fully offline. Works on 8GB RAM.

HOW TO INSTALL TESSERACT ON WINDOWS (one time only):
  1. Go to: https://github.com/UB-Mannheim/tesseract/wiki
  2. Download: tesseract-ocr-w64-setup-5.3.4.20240503.exe  (64-bit)
  3. Run the installer. Default path is fine (C:/Program Files/Tesseract-OCR/)
  4. Restart PowerShell
  5. Done. No PATH editing needed — this file finds tesseract automatically.

VERIFY IT WORKS:
  Open PowerShell and run: tesseract --version
  Should print: tesseract 5.x.x
"""

import os, re, hashlib, logging
from datetime import datetime
from typing import List, Dict, Optional

logger = logging.getLogger("RAGBook")

# ── Config ─────────────────────────────────────────────────────────────────
MAX_PAGES_OCR   = 5      # max pages to OCR per PDF  (each ~3s → ~15s total max)
MIN_OCR_CHARS   = 40     # skip pages where OCR returns near nothing
PAGE_RENDER_DPI = 300    # higher = better OCR accuracy; 300 is the sweet spot
OCR_PSM         = 6      # tesseract page seg mode: 6 = uniform text block

# ── Windows tesseract path auto-detection ──────────────────────────────────
# pytesseract needs to know where tesseract.exe lives.
# We check the standard install locations so the user never has to edit PATH.
_TESSERACT_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    r"D:\Tesseract-OCR\tesseract.exe",
    r"C:\Tesseract-OCR\tesseract.exe",
]

def _set_tesseract_path() -> bool:
    """
    Find tesseract.exe on this machine and tell pytesseract where it is.
    Returns True if found, False if not installed.
    Checks common Windows install locations automatically — no PATH editing needed.
    """
    try:
        import pytesseract

        # Check if tesseract is already in system PATH
        import shutil
        if shutil.which("tesseract"):
            logger.info("[OCR] tesseract found in system PATH")
            return True

        # Search known Windows install paths
        for path in _TESSERACT_CANDIDATES:
            if os.path.isfile(path):
                pytesseract.pytesseract.tesseract_cmd = path
                logger.info(f"[OCR] tesseract found at: {path}")
                return True

        # Not found anywhere
        logger.warning(
            "[OCR] tesseract.exe not found. "
            "Install from: https://github.com/UB-Mannheim/tesseract/wiki  "
            "(download tesseract-ocr-w64-setup-5.3.4.20240503.exe)"
        )
        return False

    except ImportError:
        logger.warning("[OCR] pytesseract not installed. Run: pip install pytesseract")
        return False


def _is_available() -> bool:
    """Check that pytesseract, tesseract binary, and PyMuPDF are all present."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        logger.warning("[OCR] PyMuPDF not installed. Run: pip install PyMuPDF")
        return False

    return _set_tesseract_path()


def _render_page_to_image(page):
    """
    Render a PyMuPDF page to a PIL Image at PAGE_RENDER_DPI.
    300 DPI produces a 4.17x scaled image — tesseract reads small text much better.
    """
    from PIL import Image
    import io
    import fitz

    scale = PAGE_RENDER_DPI / 72          # 72 is PDF base DPI
    mat   = fitz.Matrix(scale, scale)
    pix   = page.get_pixmap(matrix=mat, alpha=False)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def _preprocess_for_ocr(pil_image):
    """
    Preprocessing pipeline to improve OCR accuracy on document images.
    Order matters: grayscale first, then upscale, then contrast, then sharpen.
    The 2x upscale is the single biggest improvement for printed document text.
    """
    from PIL import ImageFilter, ImageEnhance, Image

    gray      = pil_image.convert("L")
    w, h      = gray.size
    upscaled  = gray.resize((w * 2, h * 2), Image.LANCZOS)
    enhanced  = ImageEnhance.Contrast(upscaled).enhance(2.0)
    sharpened = enhanced.filter(ImageFilter.SHARPEN)
    return sharpened


def _run_ocr(pil_image) -> str:
    """Run tesseract on a preprocessed image and return cleaned text."""
    import pytesseract

    raw     = pytesseract.image_to_string(pil_image,
                                          config=f"--oem 3 --psm {OCR_PSM}",
                                          lang="eng")
    cleaned = re.sub(r"[ \t]+", " ", raw)             # collapse spaces
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)       # max 2 blank lines
    cleaned = re.sub(r"[^\x20-\x7E\n]", "", cleaned)  # strip non-ASCII garbage
    return cleaned.strip()


def _page_needs_ocr(page) -> bool:
    """
    Two triggers for OCR:
    1. Page has embedded image objects (charts, graphs, photos in digital PDFs)
    2. Page has < 100 chars of extractable text (scanned PDFs, image-only pages)

    Does NOT handle: DOCX embedded images, very low quality scans, handwriting.
    """
    has_images = len(page.get_images(full=False)) > 0
    text_len   = len(page.get_text().strip())
    return has_images or text_len < 100


# ── Main pipeline ───────────────────────────────────────────────────────────

def extract_and_summarize_images(file_bytes: bytes, filename: str,
                                  session_id: str) -> List[Dict]:
    """
    Entry point called by ingestion.py after text ingestion completes.
    Finds pages with images, OCRs them, returns chunks ready for ChromaDB.
    """
    logger.info(f"[OCR] Pipeline STARTED | {filename} | session={session_id}")

    if not _is_available():
        return []

    import fitz

    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as e:
        logger.error(f"[OCR] Could not open {filename}: {e}")
        return []

    chunks         = []
    pages_done     = 0
    ts             = datetime.now().isoformat()

    for page_num, page in enumerate(doc, 1):

        if not _page_needs_ocr(page):
            continue

        if pages_done >= MAX_PAGES_OCR:
            logger.info(f"[OCR] Reached {MAX_PAGES_OCR} page limit, stopping")
            break

        try:
            logger.info(f"[OCR] Processing page {page_num} of {filename}")

            pil_img   = _render_page_to_image(page)
            processed = _preprocess_for_ocr(pil_img)
            ocr_text  = _run_ocr(processed)

            if len(ocr_text) < MIN_OCR_CHARS:
                logger.debug(f"[OCR] Page {page_num}: only {len(ocr_text)} chars — skipping")
                continue

            pages_done += 1

            chunk_text = (
                f"[OCR extracted from {filename}, page {page_num}]\n"
                f"{ocr_text}"
            )
            chunk_id = (
                f"ocr_{hashlib.md5(ocr_text.encode()).hexdigest()[:10]}_p{page_num}"
            )

            chunks.append({
                "id":   chunk_id,
                "text": chunk_text,
                "metadata": {
                    "source":         filename,
                    "page_num":       page_num,
                    "section":        "OCR",
                    "chunk_index":    page_num,
                    "strategy":       "ocr",
                    "is_image_chunk": True,
                    "vision_model":   "tesseract-ocr",
                    "img_hash":       hashlib.md5(ocr_text.encode()).hexdigest()[:8],
                    "timestamp":      ts,
                    "version":        "2.7",
                    "content_hash":   hashlib.md5(chunk_text.encode()).hexdigest()[:12],
                    "entities":       "",
                    "metrics":        "",
                    "years":          "",
                    "access_count":   0,
                    "last_accessed":  ts,
                }
            })

            logger.info(
                f"[OCR] Page {page_num}: {len(ocr_text)} chars extracted | id={chunk_id}"
            )

        except Exception as e:
            logger.error(f"[OCR] Failed on page {page_num} of {filename}: {e}")
            continue

    logger.info(
        f"[OCR] Pipeline DONE | {len(chunks)} chunk(s) from {filename} "
        f"| {pages_done} page(s) processed"
    )
    return chunks


def store_image_chunks(chunks: List[Dict], session_id: str, embeddings_fn) -> int:
    """Embed and store OCR chunks into ChromaDB."""
    if not chunks:
        return 0

    texts = [c["text"] for c in chunks]
    try:
        embeddings = embeddings_fn(texts)
    except Exception as e:
        logger.error(f"[OCR] Embedding failed: {e}")
        return 0

    from ingestion import get_collection
    collection = get_collection(session_id)
    collection.upsert(
        ids       = [c["id"]       for c in chunks],
        embeddings= embeddings,
        documents = texts,
        metadatas = [c["metadata"] for c in chunks],
    )
    logger.info(f"[OCR] Stored {len(chunks)} chunk(s) for session={session_id}")
    return len(chunks)


def get_available_vision_model() -> Optional[str]:
    """Backward-compat shim — old code that calls this won't crash."""
    return "tesseract-ocr"