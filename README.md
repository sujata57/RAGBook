# RAGBook v2.7
### Offline AI Document Intelligence System

> Hybrid RAG · Multi-Hop Retrieval · Local LLM · Zero Cloud Dependency

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![Ollama](https://img.shields.io/badge/LLM-Ollama-black)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-purple)
![SQLite](https://img.shields.io/badge/DB-SQLite-green)
![Offline](https://img.shields.io/badge/Mode-100%25%20Offline-brightgreen)

---

## What is RAGBook?

RAGBook is a fully offline document intelligence system — similar to NotebookLM, but running entirely on your own PC with no internet, no API keys, and no cloud services.

Upload any **PDF, DOCX, PPTX, TXT, or CSV** file and have a grounded, cited conversation with its contents. Every answer is strictly limited to what is in your documents — no hallucination from general knowledge.

Built on the **Retrieval-Augmented Generation (RAG)** architecture with hybrid BM25 + vector search, multi-hop reasoning, and a 9-layer memory system. Everything runs locally via Ollama.

---

## Features

### Core RAG Pipeline
- **Hybrid Search** — BM25 keyword (40%) + vector similarity (60%) combined scoring
- **Multi-Hop Reasoning** — decomposes complex queries into sub-questions across 2 retrieval hops
- **Query Rewriting** — resolves vague pronouns (it, that, this) without biasing retrieval
- **Re-ranking** — removes garbage chunks, near-duplicates, and boosts keyword matches
- **Grounded Generation** — LLM answers strictly from retrieved passages only

### Ingestion Pipeline
- **5 File Types** — PDF, DOCX, PPTX, TXT, CSV
- **4 Chunking Strategies** — recursive, semantic, structure-aware, sliding window (auto-selected)
- **Content-Hash Deduplication** — MD5 per chunk, skips exact duplicates on re-ingest
- **Entity Extraction** — named entities, numeric metrics, year references stored as metadata
- **OCR Pipeline** — Tesseract OCR for image-heavy and scanned PDF pages

### Memory System (9 Layers)
- **L1** Raw file storage (immutable, versioned)
- **L2-L3** ChromaDB vector store + nomic-embed-text embeddings
- **L4** Hybrid retrieval working memory
- **L5** Auto-summarising short-term memory (every 8 turns)
- **L6** Full SQLite chat history (never deleted, restored on reload)
- **L7-L8** Per-session and cross-session user persona
- **L9** Forgetting layer (30-day stale chunk pruning)

### Observability
- **100+ fields logged per query** to SQLite traces table
- **4 log files** — ragbook.log, queries.log, performance.log, errors.log
- **Live Performance Dashboard** — latency charts, retrieval scores, CPU/RAM stats
- **Database Viewer Tab** — browse all 6 SQLite tables live in the browser
- **Debug Expander** — per-answer retrieval details shown inline in chat

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| UI Framework | Streamlit ≥ 1.32 |
| LLM Runtime | Ollama |
| LLM Model | llama3.2:3b (runs on 4–8 GB RAM, no GPU needed) |
| Embedding Model | nomic-embed-text (768-dim, 274 MB) |
| Vector Database | ChromaDB ≥ 0.4.24 |
| Relational Database | SQLite (built-in) |
| PDF Parsing | PyMuPDF ≥ 1.24 + pypdf ≥ 4.1 |
| OCR Engine | Tesseract OCR 5.5.0 via pytesseract |
| Language | Python 3.10+ |

---

## Setup

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.ai) installed
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) installed (for image PDFs)

### Install

```bash
# Pull required models
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# Install Python dependencies
pip install -r requirements.txt
```

### Run

```bash
# Terminal 1 — start LLM runtime
ollama serve

# Terminal 2 — start the app
streamlit run app.py --server.port 8501
```

Open `http://localhost:8501` in your browser.

### First Use
1. **SESSIONS tab** → create a session name
2. **DOCUMENTS tab** → upload a PDF/DOCX → click Ingest All Documents
3. **CHAT tab** → ask any question about your document
4. Click the **Debug expander** under any answer to see retrieval scores

---

## File Structure

```
RAGBook/
├── app.py              — Streamlit UI (6 tabs)
├── ingestion.py        — File extraction, chunking, embedding, storage
├── retrieval.py        — Query pipeline, hybrid search, LLM generation
├── history.py          — Chat history, session management, memory compression
├── logger.py           — Structured trace logging (100+ fields per query)
├── image_service.py    — Tesseract OCR pipeline for image-heavy PDFs
├── requirements.txt    — Python dependencies
├── DEBUGGING_GUIDE.md  — How to read logs and debug issues
└── GAP_ANALYSIS.md     — Feature status and roadmap
```

---

## Accuracy

Tested on text documents with known ground truth:

| Document Type | Accuracy |
|---|---|
| Short story with numerical facts | 9/11 correct (82%) |
| Narrative story | 4/5 correct (80%) |
| HR Policy document | High — all factual queries correct |
| Science notes | High — definitions and formulas correct |

---

## Project Status

| Feature | Status |
|---|---|
| Hybrid BM25 + Vector Retrieval | ✅ Complete |
| 4 Chunking Strategies | ✅ Complete |
| 5 File Type Support | ✅ Complete |
| Multi-Hop Reasoning | ✅ Complete |
| 9-Layer Memory Architecture | ✅ Complete |
| SQLite Chat Persistence | ✅ Complete |
| Tesseract OCR Pipeline | ✅ Complete |
| Full Trace Logging (100+ fields) | ✅ Complete |
| Performance Dashboard | ✅ Complete |
| BGE-M3 Embedding Upgrade | ⚠️ Planned |
| ML Cross-Encoder Re-ranking | ⚠️ Planned |
| Knowledge Graph Layer | 🔲 Roadmap |

---

*RAGBook v2.7 · Built with Python, Streamlit, Ollama, ChromaDB, SQLite, Tesseract OCR*
