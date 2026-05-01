"""
ingestion.py - RAGBook v2.3
============================
NEW in v2.3:
  ✅ 5 file types: PDF, TXT, DOCX, PPTX, CSV
  ✅ Progress callback — UI shows chunks/tokens/time live
  ✅ Cleaner text extraction (strips extra whitespace)
  ✅ Windows cp1252 safe logging (no emoji in log messages)

Install new deps:
  pip install python-docx python-pptx
"""

import io, os, re, json, hashlib, logging, threading
from datetime import datetime
from typing import List, Dict, Callable
from pathlib import Path
import chromadb

# ── Logger — Windows cp1252 safe ─────────────────────────────────────────────
os.makedirs("./logs", exist_ok=True)

_fmt = "%(asctime)s | %(levelname)-8s | %(message)s"
_fh  = logging.FileHandler("./logs/ragbook.log", encoding="utf-8")
_fh.setFormatter(logging.Formatter(_fmt))

class _SafeConsoleHandler(logging.StreamHandler):
    def emit(self, record):
        try:
            record.msg = str(record.msg).encode("ascii", errors="replace").decode("ascii")
            super().emit(record)
        except Exception:
            pass

_ch = _SafeConsoleHandler()
_ch.setFormatter(logging.Formatter(_fmt))
logging.root.handlers.clear()
logging.basicConfig(level=logging.INFO, handlers=[_fh, _ch])
logger = logging.getLogger("RAGBook")

# ── Config ────────────────────────────────────────────────────────────────────
CHROMA_DIR    = "./chroma_store"
RAW_STORE_DIR = "./raw_docs"
CHUNK_SIZE    = 500      # increased from 300 — gives more complete context per chunk
CHUNK_OVERLAP = 50       # increased from 30
OLLAMA_BASE   = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL   = os.getenv("EMBED_MODEL", "nomic-embed-text")
FALLBACK_EMBED= "nomic-embed-text"

SUPPORTED_TYPES = ["pdf", "txt", "docx", "pptx", "csv"]

os.makedirs(RAW_STORE_DIR, exist_ok=True)

_ingested_hashes: set = set()
_ingest_lock = threading.Lock()

# ── ChromaDB ──────────────────────────────────────────────────────────────────
_client = None
def get_chroma_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _client

def get_collection(session_id: str):
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)[:63].strip("_-") or "default"
    return get_chroma_client().get_or_create_collection(
        name=safe, metadata={"hnsw:space": "cosine"}
    )

# ── Embeddings ────────────────────────────────────────────────────────────────
EMBED_WORKERS   = 3
EMBED_BATCH_LOG = 50

def _embed_one(args):
    idx, text, model = args
    import requests as _req
    try:
        r = _req.post(f"{OLLAMA_BASE}/api/embeddings",
                      json={"model": model, "prompt": text}, timeout=60)
        r.raise_for_status()
        return idx, r.json()["embedding"]
    except Exception:
        r = _req.post(f"{OLLAMA_BASE}/api/embeddings",
                      json={"model": FALLBACK_EMBED, "prompt": text}, timeout=60)
        r.raise_for_status()
        return idx, r.json()["embedding"]

def embed_texts(texts: List[str], progress_cb: Callable = None) -> List[List[float]]:
    """Parallel embedding with optional progress callback for UI."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    total   = len(texts)
    results = [None] * total
    args    = [(i, t, EMBED_MODEL) for i, t in enumerate(texts)]
    logger.info(f"Embedding {total} chunks | model={EMBED_MODEL} | workers={EMBED_WORKERS}")
    t0   = datetime.now()
    done = 0
    with ThreadPoolExecutor(max_workers=EMBED_WORKERS) as pool:
        futures = {pool.submit(_embed_one, a): a[0] for a in args}
        for future in as_completed(futures):
            idx, emb = future.result()
            results[idx] = emb
            done += 1
            if done % EMBED_BATCH_LOG == 0 or done == total:
                elapsed = (datetime.now() - t0).seconds
                logger.info(f"  Embedded {done}/{total} | {elapsed}s")
            if progress_cb:
                progress_cb(done, total, "embedding")
    elapsed = (datetime.now() - t0).seconds
    logger.info(f"Embedding done: {total} chunks in {elapsed}s")
    return results

# ── Raw Storage ───────────────────────────────────────────────────────────────
def store_raw_document(file_bytes: bytes, filename: str, session_id: str) -> str:
    session_dir = Path(RAW_STORE_DIR) / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    file_hash = hashlib.md5(file_bytes).hexdigest()[:8]
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = session_dir / f"{ts}_{file_hash}_{filename}"
    with open(dest, "wb") as f:
        f.write(file_bytes)
    with open(str(dest) + ".meta.json", "w") as f:
        json.dump({
            "original_name": filename,
            "file_hash":     file_hash,
            "size_bytes":    len(file_bytes),
            "ingested_at":   datetime.now().isoformat(),
            "session_id":    session_id
        }, f, indent=2)
    logger.info(f"Raw stored: {dest.name}")
    return file_hash

# ── Text Extraction — 5 file types ───────────────────────────────────────────
def clean_text(text: str) -> str:
    """Remove excessive whitespace and blank lines."""
    text = re.sub(r'\n{3,}', '\n\n', text)   # max 2 consecutive newlines
    text = re.sub(r'[ \t]{2,}', ' ', text)   # collapse spaces/tabs
    return text.strip()

def extract_text_from_pdf(file_bytes: bytes) -> List[Dict]:
    pages = []
    try:
        import fitz
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for i, page in enumerate(doc):
            t = clean_text(page.get_text())
            if t:
                pages.append({"text": t, "page_num": i + 1})
        logger.info(f"PDF: extracted {len(pages)} pages via PyMuPDF")
    except Exception as e:
        logger.warning(f"PyMuPDF failed ({e}), trying pypdf...")
        try:
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            for i, p in enumerate(reader.pages):
                t = clean_text(p.extract_text() or "")
                if t:
                    pages.append({"text": t, "page_num": i + 1})
            logger.info(f"PDF: extracted {len(pages)} pages via pypdf")
        except Exception as e2:
            logger.error(f"PDF extraction failed: {e2}")
    return pages

def extract_text_from_txt(file_bytes: bytes) -> List[Dict]:
    text = clean_text(file_bytes.decode("utf-8", errors="replace"))
    return [{"text": text, "page_num": 1}]

def extract_text_from_docx(file_bytes: bytes) -> List[Dict]:
    """Extract text from Word documents. Requires: pip install python-docx"""
    try:
        from docx import Document
        doc   = Document(io.BytesIO(file_bytes))
        pages = []
        current_page_lines = []
        page_num = 1
        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            current_page_lines.append(text)
            # Group ~20 paragraphs per "page" since DOCX has no real pages
            if len(current_page_lines) >= 20:
                pages.append({"text": clean_text("\n".join(current_page_lines)), "page_num": page_num})
                current_page_lines = []
                page_num += 1
        if current_page_lines:
            pages.append({"text": clean_text("\n".join(current_page_lines)), "page_num": page_num})
        # Also extract text from tables
        for table in doc.tables:
            table_text = []
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    table_text.append(row_text)
            if table_text:
                pages.append({"text": clean_text("\n".join(table_text)), "page_num": page_num})
                page_num += 1
        logger.info(f"DOCX: extracted {len(pages)} page-groups")
        return pages
    except ImportError:
        logger.error("python-docx not installed. Run: pip install python-docx")
        return []
    except Exception as e:
        logger.error(f"DOCX extraction failed: {e}")
        return []

def extract_text_from_pptx(file_bytes: bytes) -> List[Dict]:
    """Extract text from PowerPoint files. Requires: pip install python-pptx"""
    try:
        from pptx import Presentation
        prs   = Presentation(io.BytesIO(file_bytes))
        pages = []
        for i, slide in enumerate(prs.slides, 1):
            lines = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    lines.append(shape.text.strip())
            if lines:
                pages.append({"text": clean_text("\n".join(lines)), "page_num": i})
        logger.info(f"PPTX: extracted {len(pages)} slides")
        return pages
    except ImportError:
        logger.error("python-pptx not installed. Run: pip install python-pptx")
        return []
    except Exception as e:
        logger.error(f"PPTX extraction failed: {e}")
        return []

def extract_text_from_csv(file_bytes: bytes) -> List[Dict]:
    """Extract text from CSV files — each row becomes a sentence."""
    try:
        import csv
        text    = file_bytes.decode("utf-8", errors="replace")
        reader  = csv.DictReader(io.StringIO(text))
        rows    = list(reader)
        if not rows:
            # Fallback: no header row
            reader2 = csv.reader(io.StringIO(text))
            plain   = [", ".join(row) for row in reader2 if any(row)]
            return [{"text": clean_text("\n".join(plain)), "page_num": 1}]

        # Convert each row to natural language: "field: value, field: value"
        pages    = []
        page_num = 1
        batch    = []
        for row in rows:
            parts = [f"{k}: {v}" for k, v in row.items() if v and v.strip()]
            if parts:
                batch.append(", ".join(parts))
            if len(batch) >= 30:  # group 30 rows per chunk-group
                pages.append({"text": clean_text("\n".join(batch)), "page_num": page_num})
                batch = []
                page_num += 1
        if batch:
            pages.append({"text": clean_text("\n".join(batch)), "page_num": page_num})

        logger.info(f"CSV: extracted {len(rows)} rows into {len(pages)} page-groups")
        return pages
    except Exception as e:
        logger.error(f"CSV extraction failed: {e}")
        return []

def route_extraction(file_bytes: bytes, filename: str) -> List[Dict]:
    """Route to correct extractor based on file extension."""
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        return extract_text_from_pdf(file_bytes)
    elif ext in ("docx", "doc"):
        return extract_text_from_docx(file_bytes)
    elif ext in ("pptx", "ppt"):
        return extract_text_from_pptx(file_bytes)
    elif ext == "csv":
        return extract_text_from_csv(file_bytes)
    elif ext == "txt":
        return extract_text_from_txt(file_bytes)
    else:
        logger.error(f"Unsupported file type: {ext}")
        return []

# ── Entity Extraction ─────────────────────────────────────────────────────────
def extract_entities(text: str) -> Dict:
    metrics = re.findall(
        r'\b\d+\.?\d*\s*(?:GB|MB|KB|ms|%|B|M|K|billion|million|layers?|heads?|dims?)\b',
        text, re.IGNORECASE
    )
    years = re.findall(r'\b(19|20)\d{2}\b', text)
    pcts  = re.findall(r'\b\d+\.?\d*\s*%', text)
    ents  = re.findall(r'\b[A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*\b', text)
    stops = {"The","This","That","These","Those","When","Where","What","How","Why","For","With","From"}
    ents  = [e for e in ents if e not in stops][:10]
    return {
        "metrics":     list(set(metrics))[:5],
        "years":       list(set(years))[:5],
        "percentages": list(set(pcts))[:3],
        "entities":    list(set(ents))[:10]
    }

def detect_section(text: str) -> str:
    for line in text.strip().split('\n')[:4]:
        line = line.strip()
        if line and 3 < len(line) < 80 and not line.endswith('.') and len(line.split()) < 12:
            return line
    return "General"

# ── Chunking Strategies ───────────────────────────────────────────────────────
def recursive_chunk(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> List[str]:
    separators = ["\n\n", "\n", ". ", " ", ""]
    chunks = []
    def _split(t, si):
        if len(t) <= chunk_size:
            if t.strip(): chunks.append(t.strip())
            return
        sep   = separators[si] if si < len(separators) else ""
        parts = t.split(sep) if sep else list(t)
        current = ""
        for part in parts:
            candidate = (current + sep + part).strip() if current else part.strip()
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current.strip(): chunks.append(current.strip())
                ov = current[-overlap:] if len(current) > overlap else current
                current = (ov + sep + part).strip()
                if len(current) > chunk_size and si + 1 < len(separators):
                    _split(current, si + 1)
                    current = ""
        if current.strip(): chunks.append(current.strip())
    _split(text, 0)
    return chunks

def semantic_chunk(text: str, chunk_size=CHUNK_SIZE) -> List[str]:
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if len(s.strip()) > 10]
    if len(sentences) < 3:
        return recursive_chunk(text, chunk_size)
    chunks, current, cur_len = [], [], 0
    for s in sentences:
        if cur_len + len(s) > chunk_size and current:
            chunks.append(" ".join(current))
            current, cur_len = current[-1:], len(current[-1]) if current else 0
        current.append(s)
        cur_len += len(s)
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if c.strip()]

def structure_aware_chunk(text: str, chunk_size=CHUNK_SIZE) -> List[str]:
    sections = re.split(
        r'(?=\n#{1,4}\s|\n\d+\.\s|\n[A-Z][A-Z\s]{3,}\n|\n[*\-]\s)', text
    )
    chunks = []
    for s in [s.strip() for s in sections if s.strip()]:
        if len(s) > chunk_size:
            chunks.extend(recursive_chunk(s, chunk_size))
        else:
            chunks.append(s)
    return chunks or recursive_chunk(text, chunk_size)

def sliding_window_chunk(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> List[str]:
    chunks, start, text = [], 0, text.strip()
    while start < len(text):
        c = text[start:start + chunk_size].strip()
        if c:
            chunks.append(c)
        start += chunk_size - overlap
    return chunks

def content_hash(text: str) -> str:
    return hashlib.md5(text.strip().lower().encode()).hexdigest()[:12]

def chunk_page(page_data: Dict, strategy: str = "recursive") -> List[Dict]:
    text, page_num = page_data["text"], page_data["page_num"]
    section  = detect_section(text)
    chunker  = {
        "recursive": recursive_chunk,
        "semantic":  semantic_chunk,
        "structure": structure_aware_chunk,
        "sliding":   sliding_window_chunk
    }.get(strategy, recursive_chunk)
    result = []
    for i, ct in enumerate(chunker(text)):
        ex = extract_entities(ct)
        result.append({
            "text":      ct,
            "page_num":  page_num,
            "section":   section,
            "chunk_idx": i,
            "strategy":  strategy,
            "entities":  ", ".join(ex["entities"]),
            "metrics":   ", ".join(ex["metrics"]),
            "years":     ", ".join(ex["years"])
        })
    return result

# ── Background Image Processing ───────────────────────────────────────────────
def _process_images_background(file_bytes: bytes, filename: str, session_id: str):
    img_guard_key = f"img_{hashlib.md5(file_bytes).hexdigest()[:8]}_{session_id}"
    with _ingest_lock:
        if img_guard_key in _ingested_hashes:
            logger.info(f"Image processing already done for {filename}, skipping")
            return
        _ingested_hashes.add(img_guard_key)
    try:
        from image_service import extract_and_summarize_images, store_image_chunks
        logger.info(f"[BG] Starting image processing for {filename}")
        image_chunks = extract_and_summarize_images(file_bytes, filename, session_id)
        if image_chunks:
            count = store_image_chunks(image_chunks, session_id, embed_texts)
            logger.info(f"[BG] Done: {count} image chunks stored for {filename}")
        else:
            logger.info(f"[BG] No usable images found in {filename}")
    except ImportError:
        logger.warning("image_service.py not found - skipping image extraction")
    except Exception as e:
        logger.error(f"[BG] Image processing failed: {e}")

# ── Main Ingestion ────────────────────────────────────────────────────────────
def process_and_store_pdf(file_bytes: bytes, filename: str,
                           session_id: str, strategy: str = "recursive",
                           progress_cb: Callable = None) -> str:
    """
    Main entry point for all file types.
    progress_cb(done, total, stage) — optional callback for UI progress bar.
    Stage values: 'chunking', 'embedding', 'storing'
    """
    # Guard: skip if exact same file+session already successfully ingested
    # FIX: Check-only here. Only ADD to the guard AFTER successful ChromaDB storage.
    # Old code added the key immediately — so if Ollama was down and embedding failed,
    # the key was stuck in the guard forever and every retry said "already ingested".
    guard_key = f"{hashlib.md5(file_bytes).hexdigest()[:8]}_{session_id}"
    with _ingest_lock:
        if guard_key in _ingested_hashes:
            logger.info(f"SKIP duplicate ingest: {filename}")
            return f"[SKIP] {filename} already ingested in this session"
        # Do NOT add guard_key here — add it only after successful storage below

    ext = filename.lower().rsplit(".", 1)[-1]
    logger.info(f"INGEST START | {filename} | type={ext} | session={session_id} | strategy={strategy}")
    start = datetime.now()

    # 1. Store raw (immutable)
    file_hash = store_raw_document(file_bytes, filename, session_id)

    # 2. Extract text (all 5 types)
    if progress_cb:
        progress_cb(0, 1, "extracting")
    pages = route_extraction(file_bytes, filename)
    if not pages:
        return f"[WARN] No text extracted from {filename}. Check file is not empty or corrupted."

    # 3. Chunk
    if progress_cb:
        progress_cb(0, len(pages), "chunking")
    all_chunks = []
    for pi, page in enumerate(pages):
        all_chunks.extend(chunk_page(page, strategy=strategy))
        if progress_cb:
            progress_cb(pi + 1, len(pages), "chunking")

    if not all_chunks:
        return f"[WARN] No chunks produced from {filename}"

    # 4. Deduplicate
    seen, unique = set(), []
    for c in all_chunks:
        h = content_hash(c["text"])
        if h not in seen:
            seen.add(h)
            unique.append(c)
    dupes = len(all_chunks) - len(unique)
    logger.info(f"Chunks: {len(all_chunks)} raw -> {len(unique)} unique ({dupes} dupes removed)")

    # 5. Embed — check Ollama is running first to give a clear error message
    try:
        import requests as _req
        _req.get(f"{OLLAMA_BASE}/api/tags", timeout=5)
    except Exception:
        logger.error(f"Embedding error: Ollama is not running. Open a terminal and run: ollama serve")
        return "[ERROR] Ollama is not running. Open a terminal and run: ollama serve — then try ingesting again."

    try:
        embeddings = embed_texts([c["text"] for c in unique], progress_cb=progress_cb)
    except Exception as e:
        logger.error(f"Embedding error: {e}")
        return f"[ERROR] Embedding failed: {e}\nMake sure Ollama is running: ollama serve"

    # 6. Store in ChromaDB
    if progress_cb:
        progress_cb(0, len(unique), "storing")
    collection = get_collection(session_id)
    ts = datetime.now().isoformat()
    ids, docs, metas = [], [], []
    for i, (c, emb) in enumerate(zip(unique, embeddings)):
        ids.append(f"{file_hash}_p{c['page_num']}_c{i}")
        docs.append(c["text"])
        metas.append({
            "source":         filename,
            "file_hash":      file_hash,
            "page_num":       c["page_num"],
            "section":        c["section"][:100],
            "chunk_index":    i,
            "strategy":       c["strategy"],
            "entities":       c["entities"][:200],
            "metrics":        c["metrics"][:200],
            "years":          c["years"][:100],
            "timestamp":      ts,
            "version":        "2.3",
            "content_hash":   content_hash(c["text"]),
            "access_count":   0,
            "last_accessed":  ts,
            "is_image_chunk": False,
        })
    collection.upsert(ids=ids, embeddings=embeddings, documents=docs, metadatas=metas)
    if progress_cb:
        progress_cb(len(unique), len(unique), "storing")

    # FIX: Mark as ingested ONLY after successful storage.
    # This means if Ollama was down and embedding failed, the user can
    # simply start Ollama and click Ingest again — no restart needed.
    with _ingest_lock:
        _ingested_hashes.add(guard_key)

    elapsed = (datetime.now() - start).seconds
    # Approx token count: 4 chars per token
    approx_tokens = sum(len(c["text"]) for c in unique) // 4

    # 7. Image processing in background (PDF only)
    if ext == "pdf":
        t = threading.Thread(
            target=_process_images_background,
            args=(file_bytes, filename, session_id),
            daemon=True
        )
        t.start()
        img_note = " | images processing in background"
    else:
        img_note = ""

    msg = (f"[OK] {filename} | {len(unique)} chunks | ~{approx_tokens} tokens"
           f" | {dupes} dupes removed | {elapsed}s{img_note}")
    logger.info(msg)
    return msg