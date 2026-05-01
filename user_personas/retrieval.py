"""
retrieval.py — RAGBook v2.1
============================
Upgrades in this version:
  ✅ Much stronger LLM prompt with explicit refusal rules
  ✅ Confidence scoring on retrieved chunks
  ✅ Better context injection — quality over quantity
  ✅ Comprehensive structured logger
  ✅ Image chunk injection support (from image_service.py)
  ✅ Temporal query awareness
  ✅ What LLM should NOT answer — enforced in system prompt
"""

import os, re, math, json, logging, time
from typing import List, Dict, Any, Tuple
from datetime import datetime
import requests

from ingestion import embed_texts, get_collection

# ── Structured Logger ─────────────────────────────────────────────────────────
os.makedirs("./logs", exist_ok=True)

class StructuredLogger:
    """
    Multi-level logger with separate files:
    - ragbook.log        → everything
    - queries.log        → every query in/out with latency + chunk scores
    - errors.log         → errors only
    - performance.log    → timing breakdown per pipeline stage
    """
    def __init__(self):
        fmt = "%(asctime)s | %(levelname)-8s | %(name)-12s | %(message)s"
        datefmt = "%Y-%m-%d %H:%M:%S"

        # Root logger
        self.root = logging.getLogger("RAGBook")
        self.root.setLevel(logging.DEBUG)
        self.root.handlers.clear()

        # ── Handlers ──
        def make_handler(filename, level=logging.DEBUG):
            h = logging.FileHandler(f"./logs/{filename}", encoding="utf-8")
            h.setLevel(level)
            h.setFormatter(logging.Formatter(fmt, datefmt))
            return h

        # Console — INFO only
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt))

        self.root.addHandler(make_handler("ragbook.log"))      # everything
        self.root.addHandler(make_handler("errors.log", logging.ERROR))  # errors only
        self.root.addHandler(console)

        # Separate query logger
        self.qlog = logging.getLogger("RAGBook.queries")
        self.qlog.setLevel(logging.INFO)
        qh = logging.FileHandler("./logs/queries.log", encoding="utf-8")
        qh.setFormatter(logging.Formatter(fmt, datefmt))
        self.qlog.addHandler(qh)
        self.qlog.propagate = True

        # Performance logger
        self.plog = logging.getLogger("RAGBook.perf")
        self.plog.setLevel(logging.INFO)
        ph = logging.FileHandler("./logs/performance.log", encoding="utf-8")
        ph.setFormatter(logging.Formatter(fmt, datefmt))
        self.plog.addHandler(ph)
        self.plog.propagate = False

    def query_in(self, query: str, session_id: str):
        self.qlog.info(f"QUERY_IN  | session={session_id} | '{query}'")

    def query_out(self, query: str, rewritten: str, chunks: list,
                   answer_len: int, latency_ms: int, hops: list):
        scores = [round(c.get('final_score', 0), 3) for c in chunks]
        sources = [c.get('source', '?') for c in chunks]
        self.qlog.info(
            f"QUERY_OUT | latency={latency_ms}ms | hops={len(hops)} | "
            f"chunks={len(chunks)} | scores={scores} | "
            f"sources={sources} | answer_len={answer_len}"
        )
        if rewritten.lower() != query.lower():
            self.qlog.info(f"REWRITE   | '{query}' → '{rewritten}'")

    def perf(self, stage: str, ms: int):
        self.plog.info(f"STAGE={stage:<25} | {ms}ms")

    def chunk_quality(self, chunks: list, query: str):
        for i, c in enumerate(chunks, 1):
            self.root.debug(
                f"CHUNK_{i}  | score={c.get('final_score',0):.3f} | "
                f"bm25={c.get('bm25_score',0):.3f} | vec={c.get('vector_score',0):.3f} | "
                f"src={c.get('source','?')} p.{c.get('page','?')} | "
                f"'{c.get('text','')[:60].strip()}...'"
            )

    def info(self, msg): self.root.info(msg)
    def warning(self, msg): self.root.warning(msg)
    def error(self, msg): self.root.error(msg)
    def debug(self, msg): self.root.debug(msg)

logger = StructuredLogger()

# ── Config ────────────────────────────────────────────────────────────────────
OLLAMA_BASE   = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL     = os.getenv("OLLAMA_LLM", "llama3.2:3b")
TOP_K         = 6
FINAL_TOP_K   = 3
MAX_HISTORY   = 4
MAX_CONTEXT_CHARS = 1800
MAX_HOPS      = 2
MIN_CHUNK_SCORE = 0.15   # chunks below this are noise — discard
MIN_CHUNK_WORDS = 8      # too short = not useful

# ── Embedding Options (easy to switch) ───────────────────────────────────────
EMBED_OPTIONS = {
    "nomic":    {"model": "nomic-embed-text",   "dim": 768,  "note": "Fast, English, 274MB"},
    "bge-m3":   {"model": "bge-m3",             "dim": 1024, "note": "Best quality, multilingual, 570MB"},
    "mxbai":    {"model": "mxbai-embed-large",  "dim": 1024, "note": "Best English quality, 670MB"},
}
ACTIVE_EMBED = os.getenv("EMBED_MODEL", "nomic-embed-text")

# ── BM25 ──────────────────────────────────────────────────────────────────────
class BM25:
    def __init__(self, docs: List[str], k1=1.5, b=0.75):
        self.k1, self.b, self.docs = k1, b, docs
        self.N     = len(docs)
        self.avgdl = sum(len(d.split()) for d in docs) / max(self.N, 1)
        self.tf, self.df = [], {}
        for doc in docs:
            words = doc.lower().split()
            freq = {}
            for w in words: freq[w] = freq.get(w, 0) + 1
            self.tf.append(freq)
            for w in set(words): self.df[w] = self.df.get(w, 0) + 1

    def score(self, query: str, idx: int) -> float:
        s, dl = 0.0, len(self.docs[idx].split())
        for w in query.lower().split():
            if w not in self.tf[idx]: continue
            idf = math.log((self.N - self.df.get(w, 0) + 0.5) / (self.df.get(w, 0) + 0.5) + 1)
            tf_ = self.tf[idx][w] * (self.k1+1) / (self.tf[idx][w] + self.k1*(1-self.b+self.b*dl/self.avgdl))
            s  += idf * tf_
        return s

    def get_scores(self, query: str) -> List[float]:
        return [self.score(query, i) for i in range(self.N)]

# ── Ollama Call ───────────────────────────────────────────────────────────────
def call_ollama(prompt: str, system: str = "", max_tokens: int = 512) -> str:
    messages = []
    if system: messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        resp = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json={"model": LLM_MODEL, "messages": messages, "stream": False,
                  "options": {"temperature": 0.2, "num_ctx": 2048,
                               "num_predict": max_tokens, "top_k": 20, "top_p": 0.9}},
            timeout=180
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    except requests.exceptions.ConnectionError:
        return "❌ Ollama not running. Open terminal: `ollama serve`"
    except requests.exceptions.Timeout:
        return "⏱️ Timeout. Close Chrome/other apps and retry."
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        return f"❌ LLM error: {e}"

# ── System Prompt — The Brain ─────────────────────────────────────────────────
SYSTEM_PROMPT = """You are RAGBook, a precise document intelligence assistant.

YOUR IDENTITY:
- You are a document-grounded AI. You ONLY know what is in the provided context.
- You do NOT have general knowledge, internet access, or memory beyond this conversation.

WHAT YOU MUST DO:
1. Answer ONLY from the numbered document chunks provided in CONTEXT.
2. Cite every factual claim with [1], [2], [3] matching chunk numbers.
3. If a question requires combining info from multiple chunks, do so explicitly.
4. Be precise with numbers, names, dates — quote exactly from context.
5. Structure answers clearly: direct answer first, then supporting evidence.

WHAT YOU MUST NEVER DO:
1. NEVER answer from general knowledge if it's not in the context.
2. NEVER say "I think", "I believe", "probably" — only say what context confirms.
3. NEVER make up citations, page numbers, or sources.
4. NEVER answer questions about: harmful content, personal advice, medical diagnoses,
   legal opinions, financial advice — redirect user to professionals.
5. NEVER hallucinate entities, statistics, or conclusions not present in context.

WHEN CONTEXT IS INSUFFICIENT:
- Say exactly: "The provided documents don't contain enough information to answer this."
- If partially covered: answer what you can, state what's missing.
- NEVER fill gaps with assumptions.

RESPONSE FORMAT:
- Lead with the direct answer in 1-2 sentences.
- Support with evidence from context using [1], [2], [3].
- End with sources list if multiple documents used.
- Keep under 250 words unless user asks for detail."""

# ── Query Rewriting ───────────────────────────────────────────────────────────
def rewrite_query(query: str, history: List[Dict]) -> str:
    if len(query.split()) > 12:
        return query  # already specific enough
    history_ctx = ""
    if history:
        history_ctx = "\n".join(
            f"{'User' if m['role']=='user' else 'AI'}: {m['content'][:150]}"
            for m in history[-3:]
        )
    prompt = f"""Rewrite this search query to be more specific and self-contained.
Rules:
- Expand vague pronouns (it, that, this, the paper) using conversation history
- Add specific technical terms, author names, years if clearly referenced
- If already clear and specific, return it UNCHANGED
- Return ONLY the rewritten query, nothing else, max 15 words

History:
{history_ctx or "None"}

Query: {query}
Rewritten:"""
    r = call_ollama(prompt, max_tokens=40).strip()
    r = re.sub(r'^(Rewritten:|Query:)\s*', '', r).strip()
    if not r or len(r) > 200 or "❌" in r or "⏱️" in r:
        return query
    return r

# ── Temporal Awareness ────────────────────────────────────────────────────────
def extract_temporal_filter(query: str) -> Dict:
    """Detect time-based queries like 'what was true in 2022'"""
    year_match = re.search(r'\b(19|20)(\d{2})\b', query)
    if year_match:
        year = int(year_match.group())
        temporal_words = ['in', 'before', 'after', 'during', 'as of', 'back in', 'was true']
        if any(w in query.lower() for w in temporal_words):
            return {"year": year, "active": True}
    return {"active": False}

# ── Retrieval ─────────────────────────────────────────────────────────────────
def vector_retrieve(query: str, session_id: str, top_k: int = TOP_K,
                     temporal: Dict = None) -> List[Dict]:
    t0 = time.time()
    try:
        qemb = embed_texts([query])[0]
    except Exception as e:
        logger.error(f"Embedding failed: {e}")
        return []

    collection = get_collection(session_id)
    count = collection.count()
    if count == 0:
        logger.warning(f"No chunks in collection for session={session_id}")
        return []

    try:
        results = collection.query(
            query_embeddings=[qemb],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"]
        )
    except Exception as e:
        logger.error(f"ChromaDB query failed: {e}")
        return []

    chunks = []
    if results["documents"] and results["documents"][0]:
        for doc, meta, dist in zip(results["documents"][0],
                                    results["metadatas"][0],
                                    results["distances"][0]):
            # Temporal filter — prefer chunks from target year
            year_boost = 0.0
            if temporal and temporal.get("active"):
                chunk_years = meta.get("years", "")
                if str(temporal["year"]) in chunk_years:
                    year_boost = 0.1
            chunks.append({
                "text":          doc,
                "source":        meta.get("source", "unknown"),
                "page":          meta.get("page_num", "?"),
                "section":       meta.get("section", ""),
                "entities":      meta.get("entities", ""),
                "metrics":       meta.get("metrics", ""),
                "years":         meta.get("years", ""),
                "timestamp":     meta.get("timestamp", ""),
                "version":       meta.get("version", ""),
                "strategy":      meta.get("strategy", ""),
                "chunk_id":      f"{meta.get('file_hash','')}_c{meta.get('chunk_index',0)}",
                "vector_score":  round(1 - dist + year_boost, 4),
                "bm25_score":    0.0,
                "final_score":   0.0,
                "is_image_chunk": meta.get("is_image_chunk", False),
            })

    ms = int((time.time()-t0)*1000)
    logger.perf("vector_retrieve", ms)
    return chunks

def hybrid_retrieve(query: str, session_id: str, top_k: int = TOP_K,
                     temporal: Dict = None) -> List[Dict]:
    """BM25 (40%) + Vector (60%) combined scoring"""
    t0 = time.time()
    chunks = vector_retrieve(query, session_id, top_k=top_k*2, temporal=temporal)
    if not chunks:
        return []

    bm25   = BM25([c["text"] for c in chunks])
    scores = bm25.get_scores(query)
    max_s  = max(scores) if max(scores) > 0 else 1
    norm   = [s/max_s for s in scores]

    for i, c in enumerate(chunks):
        c["bm25_score"]  = round(norm[i], 4)
        c["final_score"] = round(0.4*norm[i] + 0.6*c["vector_score"], 4)

    chunks.sort(key=lambda x: x["final_score"], reverse=True)
    ms = int((time.time()-t0)*1000)
    logger.perf("hybrid_retrieve", ms)
    logger.info(f"Hybrid search | candidates={len(chunks)} | top_score={chunks[0]['final_score'] if chunks else 0}")
    return chunks[:top_k]

def rerank_chunks(query: str, chunks: List[Dict]) -> List[Dict]:
    """Noise filter before LLM sees anything"""
    t0 = time.time()
    if not chunks:
        return []
    query_words = set(query.lower().split())
    seen_words, kept = set(), []

    for c in chunks:
        text  = c["text"]
        score = c["final_score"]
        if score < MIN_CHUNK_SCORE:
            logger.debug(f"DISCARD low_score={score:.3f} | '{text[:40]}'")
            continue
        if len(text.split()) < MIN_CHUNK_WORDS:
            logger.debug(f"DISCARD too_short={len(text.split())} words | '{text[:40]}'")
            continue
        words   = set(text.lower().split())
        overlap = len(words & seen_words) / max(len(words), 1)
        if overlap > 0.7:
            logger.debug(f"DISCARD near_duplicate overlap={overlap:.2f}")
            continue
        seen_words.update(words)
        kw_boost          = min(len(query_words & words) * 0.05, 0.2)
        c["final_score"]  = round(score + kw_boost, 4)
        kept.append(c)

    kept.sort(key=lambda x: x["final_score"], reverse=True)
    ms = int((time.time()-t0)*1000)
    logger.perf("rerank", ms)
    logger.info(f"Re-rank | {len(chunks)} → {len(kept)} chunks after noise filter")
    return kept[:FINAL_TOP_K]

# ── Multi-Hop ─────────────────────────────────────────────────────────────────
def multi_hop_retrieve(query: str, session_id: str,
                        temporal: Dict = None) -> Tuple[List[Dict], List[str]]:
    all_chunks, hop_log = [], []

    # Hop 1 — original
    chunks   = hybrid_retrieve(query, session_id, top_k=3, temporal=temporal)
    reranked = rerank_chunks(query, chunks)
    all_chunks.extend(reranked)
    hop_log.append(f"Hop 1 → '{query[:40]}' → {len(reranked)} chunks")
    logger.info(hop_log[-1])

    if len(reranked) >= 2 or MAX_HOPS < 2:
        return all_chunks, hop_log

    # Hop 2 — decompose
    sub_prompt = f"""Break this question into 1-2 simpler sub-questions for document search.
Question: {query}
Return ONLY sub-questions, one per line, no numbering:"""
    raw = call_ollama(sub_prompt, max_tokens=60)
    sub_qs = [q.strip() for q in raw.strip().split('\n')
              if q.strip() and "❌" not in q and len(q.strip()) > 5][:2]

    seen = {c["text"][:50] for c in all_chunks}
    for sq in sub_qs:
        sc = hybrid_retrieve(sq, session_id, top_k=2, temporal=temporal)
        sr = rerank_chunks(sq, sc)
        new = [c for c in sr if c["text"][:50] not in seen]
        all_chunks.extend(new)
        seen.update(c["text"][:50] for c in new)
        hop_log.append(f"Hop 2 → '{sq[:40]}' → {len(new)} new chunks")
        logger.info(hop_log[-1])

    return all_chunks[:FINAL_TOP_K], hop_log

# ── Context Assembly ──────────────────────────────────────────────────────────
def assemble_context(chunks: List[Dict]) -> str:
    """
    Smart context injection:
    - Ordered by relevance
    - Image chunks labelled as [IMAGE SUMMARY]
    - Source + page + score shown per chunk
    - Hard trimmed to MAX_CONTEXT_CHARS
    """
    parts, total = [], 0
    for i, c in enumerate(chunks, 1):
        chunk_type = "[IMAGE SUMMARY]" if c.get("is_image_chunk") else ""
        header     = f"[{i}] {chunk_type} {c['source']} | p.{c['page']} | score:{c['final_score']:.3f}"
        body       = f"{header}\n{c['text']}"
        if total + len(body) > MAX_CONTEXT_CHARS:
            break
        parts.append(body)
        total += len(body)
    return "\n\n---\n\n".join(parts)

# ── Prompt Builder ────────────────────────────────────────────────────────────
def build_prompt(query: str, context: str, history: List[Dict],
                  rewritten: str = "") -> str:
    history_text = ""
    if history:
        lines_h = []
        for m in history[-MAX_HISTORY:]:
            role = "User" if m["role"] == "user" else "AI"
            lines_h.append(f"{role}: {m['content'][:200]}")
        history_text = "\n".join(lines_h)

    temporal_note = ""
    tf = extract_temporal_filter(query)
    if tf.get("active"):
        temporal_note = f"[TEMPORAL NOTE: User is asking about year {tf['year']}. Prefer chunks from that time period.]"

    no_docs_msg  = "(No documents loaded. Ask user to upload and ingest files.)"
    hist_block   = ("CONVERSATION HISTORY:\n" + history_text) if history_text else ""
    rewrite_note = ("(Internally expanded to: " + rewritten + ")") if rewritten and rewritten.lower() != query.lower() else ""

    parts = [
        "DOCUMENT CONTEXT:",
        context if context else no_docs_msg,
    ]
    if temporal_note: parts.append(temporal_note)
    if hist_block:    parts.append(hist_block)
    parts.append("")
    parts.append("USER QUESTION: " + query)
    if rewrite_note:  parts.append(rewrite_note)
    parts.append("")
    parts.append("Answer using only the context above. Cite sources as [1], [2], [3].")
    return "\n".join(parts)

# ── Main Query Function ───────────────────────────────────────────────────────
def query_documents(query: str, session_id: str,
                     history: List[Dict]) -> Dict[str, Any]:
    t_total = time.time()
    logger.query_in(query, session_id)

    # 1. Rewrite
    t0 = time.time()
    rewritten = rewrite_query(query, history)
    logger.perf("query_rewrite", int((time.time()-t0)*1000))

    # 2. Temporal detection
    temporal = extract_temporal_filter(query)

    # 3. Multi-hop retrieval
    chunks, hops = multi_hop_retrieve(rewritten, session_id, temporal=temporal)
    logger.chunk_quality(chunks, rewritten)

    if not chunks:
        answer = "⚠️ No documents found in this session. Please upload and ingest documents first."
        return {"answer": answer, "sources": [], "rewritten_query": rewritten, "hops": hops}

    # 4. Context assembly
    context = assemble_context(chunks)

    # 5. Build prompt and generate
    t0 = time.time()
    user_prompt = build_prompt(query, context, history, rewritten)
    answer      = call_ollama(user_prompt, SYSTEM_PROMPT)
    logger.perf("llm_generate", int((time.time()-t0)*1000))

    # 6. Sources
    sources = []
    for c in chunks:
        s = f"{c['source']} (p.{c['page']})"
        if s not in sources:
            sources.append(s)

    latency_ms = int((time.time()-t_total)*1000)
    logger.query_out(query, rewritten, chunks, len(answer), latency_ms, hops)
    logger.info(f"DONE | {latency_ms}ms | {len(chunks)} chunks | {len(answer)} chars answer")

    return {"answer": answer, "sources": sources, "rewritten_query": rewritten,
            "hops": hops, "chunks_used": len(chunks), "latency_ms": latency_ms}

# ── Summarize ─────────────────────────────────────────────────────────────────
def get_summary(session_id: str) -> str:
    collection = get_collection(session_id)
    count = collection.count()
    if count == 0:
        return "⚠️ No documents found. Upload and ingest first."
    results  = collection.get(limit=min(15, count), include=["documents","metadatas"])
    combined = "\n\n".join(results["documents"])[:MAX_CONTEXT_CHARS]
    sources  = list(set(m.get("source","?") for m in results["metadatas"]))
    prompt   = f"""Documents: {', '.join(sources)}

CONTENT:
{combined}

Provide a structured summary:
1. Main Topic / Purpose
2. Key Arguments / Findings
3. Important Data, Numbers & Metrics
4. Notable Entities (people, organizations, systems)
5. Conclusions

Under 350 words. Cite sections as [p.X] where relevant."""
    summary = call_ollama(prompt, "You are a precise document summarization expert.")
    return f"**📝 Summary** — {', '.join(sources)}\n\n{summary}"

# ── Forgetting Layer ──────────────────────────────────────────────────────────
def run_forgetting_layer(session_id: str, days_threshold: int = 30) -> str:
    """
    Intelligent chunk pruning:
    - Stale: not accessed in N days
    - Low-quality: very short chunks that survived initial filter
    - Duplicate: content hash duplicates accumulated over time
    """
    collection = get_collection(session_id)
    results    = collection.get(include=["metadatas", "documents"])
    if not results["ids"]:
        return "Nothing to prune."

    now        = datetime.now()
    to_delete  = []
    reasons    = {"stale": 0, "short": 0, "duplicate": 0}
    seen_hashes = set()

    for chunk_id, meta, doc in zip(results["ids"], results["metadatas"], results["documents"]):
        # Rule 1: Stale (not accessed recently)
        last_acc = meta.get("last_accessed", meta.get("timestamp", ""))
        if last_acc:
            try:
                age_days = (now - datetime.fromisoformat(last_acc)).days
                if age_days > days_threshold:
                    to_delete.append(chunk_id)
                    reasons["stale"] += 1
                    continue
            except Exception:
                pass

        # Rule 2: Too short (noise)
        if len(doc.split()) < 6:
            to_delete.append(chunk_id)
            reasons["short"] += 1
            continue

        # Rule 3: Duplicate content hash
        ch = meta.get("content_hash", "")
        if ch and ch in seen_hashes:
            to_delete.append(chunk_id)
            reasons["duplicate"] += 1
            continue
        if ch:
            seen_hashes.add(ch)

    if to_delete:
        collection.delete(ids=to_delete)
        msg = (f"🗑️ Pruned {len(to_delete)} chunks — "
               f"stale:{reasons['stale']} | short:{reasons['short']} | "
               f"duplicate:{reasons['duplicate']}")
        logger.info(f"Forgetting layer | session={session_id} | {msg}")
        return msg

    return f"✅ No chunks need pruning (threshold: {days_threshold} days)"
