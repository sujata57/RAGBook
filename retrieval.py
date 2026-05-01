"""
retrieval.py — RAGBook v2.2
============================
Fixes in this version:
  ✅ Cross-session persona NO LONGER leaks into LLM answers
  ✅ Persona injected in system prompt only (clearly labeled as background)
  ✅ Document context kept strictly separate from user metadata
  ✅ Temporal query awareness
  ✅ All previous features preserved
"""

import os, re, math, json, logging, time
from typing import List, Dict, Any, Tuple
from datetime import datetime
import requests

from ingestion import embed_texts, get_collection
from logger import TraceLogger

os.makedirs("./logs", exist_ok=True)
logger = TraceLogger()

# ── Config ────────────────────────────────────────────────────────────────────
OLLAMA_BASE       = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL         = os.getenv("OLLAMA_LLM", "llama3.2:3b")
TOP_K             = 8
FINAL_TOP_K       = 5      # was 3 — retrieve more chunks so complete answers are assembled
MAX_HISTORY       = 6      # was 4 — give LLM more conversation context
MAX_CONTEXT_CHARS = 4000   # was 1800 — CRITICAL FIX: was cutting off answers mid-sentence
MAX_HOPS          = 2
MIN_CHUNK_SCORE   = 0.10   # was 0.15 — less aggressive filtering for short factual docs
MIN_CHUNK_WORDS   = 6      # was 8

EMBED_OPTIONS = {
    "nomic":  {"model": "nomic-embed-text",  "dim": 768,  "note": "Fast, English, 274MB"},
    "bge-m3": {"model": "bge-m3",            "dim": 1024, "note": "Best quality, multilingual"},
    "mxbai":  {"model": "mxbai-embed-large", "dim": 1024, "note": "Best English quality"},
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
            freq  = {}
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
def call_ollama(prompt: str, system: str = "", max_tokens: int = 800) -> str:
    messages = []
    if system: messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        resp = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json={"model": LLM_MODEL, "messages": messages, "stream": False,
                  "options": {"temperature": 0.2, "num_ctx": 4096,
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

# ── System Prompt Builder ─────────────────────────────────────────────────────
BASE_SYSTEM_PROMPT = """You are RAGBook, a helpful document assistant.

STRICT RULES — follow every rule, no exceptions:
1. Read ALL passages marked [PASSAGE 1], [PASSAGE 2], etc. in the DOCUMENT CONTEXT.
2. Answer using ONLY information found in those passages.
3. Give a COMPLETE and ACCURATE answer — list EVERY item mentioned, never truncate.
4. Write answers in clean, natural English sentences. NO citation numbers like [1] or [2].
   Do NOT copy [PASSAGE 1] labels or any source/filename text into your answer.
   Just answer the question directly as if explaining to a person.
5. If the topic is NOT in the context: "This topic is not covered in the uploaded documents."
   Never use general knowledge.
6. Under 200 words. Be concise and direct — answer only what was asked.
7. Do not repeat the question. Do not add unnecessary preamble.
8. Never start your answer by repeating information from a previous question.

GOOD ANSWER:
  Q: "What numbers were on page 5?"
  A: "Page 5 had a list of 3 ideas, 6 experiments, and 9 possible outcomes."

GOOD ANSWER:
  Q: "What time did the exam begin?"
  A: "The Mathematics examination began at 10:00 AM."

BAD ANSWER (never use citation numbers):
  "The exam began at 10:00 AM [2]." ← remove the [2]

BAD ANSWER (never paste passage labels):
  "[PASSAGE 1] The exam began..." ← NEVER"""


def build_system_prompt(cross_session_ctx: str = "") -> str:
    """
    FIX: Persona/cross-session context goes into system prompt
    clearly labeled as USER BACKGROUND — NOT document content.
    This prevents the LLM from treating query history as document facts.
    """
    prompt = BASE_SYSTEM_PROMPT
    if cross_session_ctx and cross_session_ctx.strip():
        prompt += f"""

---
USER BACKGROUND (for understanding intent only — NOT document content, do NOT cite this):
{cross_session_ctx}
This is metadata about the user's research history. Use it only to better understand
what they are looking for. Never reference it in your answer as if it were from a document."""
    return prompt

# ── Query Rewriting ───────────────────────────────────────────────────────────
def rewrite_query(query: str, history: List[Dict]) -> str:
    """
    FIX: Only rewrite if query contains vague pronouns.
    Do NOT add context from previous topics — this biases retrieval.
    e.g. "what is data science" should NOT become "what is linear regression in data science"
    """
    VAGUE_WORDS = {"it", "that", "this", "they", "them", "those", "the paper",
                   "the document", "the method", "the approach", "the author"}
    query_lower = query.lower()

    # Only rewrite if query is vague/short AND contains pronouns
    has_vague = any(w in query_lower for w in VAGUE_WORDS)
    if not has_vague or len(query.split()) > 10:
        return query  # already specific — return as-is

    # Only use the immediately previous AI answer for context, not full history
    prev_answer = ""
    for m in reversed(history[-4:]):
        if m["role"] == "assistant" and not m.get("is_summary"):
            prev_answer = m["content"][:200]
            break

    prompt = f"""The user asked a vague follow-up question. Rewrite it to be self-contained.
ONLY expand vague pronouns (it, that, this) using the previous answer context.
Do NOT add new topics. Do NOT change the subject of the question.
Return ONLY the rewritten query, max 12 words.

Previous answer context: {prev_answer or "None"}
Vague query: {query}
Rewritten:"""
    r = call_ollama(prompt, max_tokens=30).strip()
    r = re.sub(r'^(Rewritten:|Query:)\s*', '', r).strip()
    if not r or len(r) > 150 or "❌" in r or "⏱️" in r:
        return query
    # Safety check: rewrite should not be wildly longer than original
    if len(r.split()) > len(query.split()) + 6:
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
            year_boost = 0.0
            if temporal and temporal.get("active"):
                chunk_years = meta.get("years", "")
                if str(temporal["year"]) in chunk_years:
                    year_boost = 0.1
            chunks.append({
                "text":           doc,
                "source":         meta.get("source", "unknown"),
                "page":           meta.get("page_num", "?"),
                "section":        meta.get("section", ""),
                "entities":       meta.get("entities", ""),
                "metrics":        meta.get("metrics", ""),
                "years":          meta.get("years", ""),
                "timestamp":      meta.get("timestamp", ""),
                "version":        meta.get("version", ""),
                "strategy":       meta.get("strategy", ""),
                "chunk_id":       f"{meta.get('file_hash','')}_c{meta.get('chunk_index',0)}",
                "vector_score":   round(1 - dist + year_boost, 4),
                "bm25_score":     0.0,
                "final_score":    0.0,
                "is_image_chunk": meta.get("is_image_chunk", False),
            })

    ms = int((time.time()-t0)*1000)
    logger.perf("vector_retrieve", ms)
    return chunks

def hybrid_retrieve(query: str, session_id: str, top_k: int = TOP_K,
                     temporal: Dict = None) -> List[Dict]:
    """BM25 (40%) + Vector (60%) combined scoring"""
    t0     = time.time()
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

def _is_garbage_chunk(text: str) -> bool:
    """
    FIX: Detect and filter math/equation/garbled PDF chunks.
    These come from poorly parsed equations and confuse the LLM.
    """
    words = text.split()
    if not words:
        return True
    # Count non-alphabetic tokens
    non_alpha = sum(1 for w in words if not re.search(r'[a-zA-Z]{2,}', w))
    garbage_ratio = non_alpha / max(len(words), 1)
    if garbage_ratio > 0.6:  # more than 60% are symbols/numbers/equations
        return True
    # Detect equation-heavy chunks (lots of math symbols)
    math_symbols = sum(text.count(s) for s in ['|', '\\', '^', '_', '∑', '∫', '≤', '≥', '×'])
    if math_symbols > 8:
        return True
    # Very short after stripping numbers/symbols
    clean_words = [w for w in words if re.search(r'[a-zA-Z]{3,}', w)]
    if len(clean_words) < 5:
        return True
    return False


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
        # FIX: Filter math/equation garbage chunks
        if _is_garbage_chunk(text):
            logger.debug(f"DISCARD garbage_chunk | '{text[:40]}'")
            continue
        words   = set(text.lower().split())
        overlap = len(words & seen_words) / max(len(words), 1)
        if overlap > 0.7:
            logger.debug(f"DISCARD near_duplicate overlap={overlap:.2f}")
            continue
        seen_words.update(words)
        kw_boost         = min(len(query_words & words) * 0.05, 0.2)
        c["final_score"] = round(score + kw_boost, 4)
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

    chunks   = hybrid_retrieve(query, session_id, top_k=3, temporal=temporal)
    reranked = rerank_chunks(query, chunks)
    all_chunks.extend(reranked)
    hop_log.append(f"Hop 1 → '{query[:40]}' → {len(reranked)} chunks")
    logger.info(hop_log[-1])

    if len(reranked) >= 3 or MAX_HOPS < 2:
        return all_chunks, hop_log

    sub_prompt = f"""Break this question into 1-2 simpler sub-questions for document search.
Question: {query}
Return ONLY sub-questions, one per line, no numbering:"""
    raw   = call_ollama(sub_prompt, max_tokens=60)
    sub_qs = [q.strip() for q in raw.strip().split('\n')
               if q.strip() and "❌" not in q and len(q.strip()) > 5][:2]

    seen = {c["text"][:50] for c in all_chunks}
    for sq in sub_qs:
        sc  = hybrid_retrieve(sq, session_id, top_k=2, temporal=temporal)
        sr  = rerank_chunks(sq, sc)
        new = [c for c in sr if c["text"][:50] not in seen]
        all_chunks.extend(new)
        seen.update(c["text"][:50] for c in new)
        hop_log.append(f"Hop 2 → '{sq[:40]}' → {len(new)} new chunks")
        logger.info(hop_log[-1])

    return all_chunks[:FINAL_TOP_K], hop_log

# ── Context Assembly ──────────────────────────────────────────────────────────
def assemble_context(chunks: List[Dict]) -> str:
    """
    CRITICAL BUG FIX (screenshot 9): header format 'Source: file.pdf, page 1'
    was being copied verbatim by the LLM into its answers as if it were content.
    Fix: use bare [PASSAGE N] bracket labels only — these look like markers,
    not prose, so the LLM treats them as citation anchors not copyable text.
    Source metadata is tracked separately for the UI sources display.
    """
    parts, total = [], 0
    for i, c in enumerate(chunks, 1):
        # Bare bracket label — LLM will cite as [1],[2] but won't copy the header
        body = f"[PASSAGE {i}]\n{c['text'].strip()}"
        if total + len(body) > MAX_CONTEXT_CHARS:
            break
        parts.append(body)
        total += len(body)
    return "\n\n---\n\n".join(parts)

# ── Prompt Builder ────────────────────────────────────────────────────────────
def build_prompt(query: str, context: str, history: List[Dict],
                  rewritten: str = "") -> str:
    """
    FIX: Document context and conversation history are clearly separated.
    No user persona/metadata mixed into this prompt — that goes in system prompt only.
    """
    history_text = ""
    if history:
        lines = []
        for m in history[-MAX_HISTORY:]:
            if m.get("is_summary"):
                lines.append(f"[Summary of earlier conversation]: {m['content'][:200]}")
            else:
                role = "User" if m["role"] == "user" else "AI"
                lines.append(f"{role}: {m['content'][:200]}")
        history_text = "\n".join(lines)

    temporal_note = ""
    tf = extract_temporal_filter(query)
    if tf.get("active"):
        temporal_note = f"\n[TEMPORAL NOTE: User is asking about year {tf['year']}. Prefer chunks from that time period.]\n"

    no_context_msg = "(No documents loaded. Ask user to upload and ingest files first.)"

    # Pre-compute optional parts — nested f-strings not allowed in Python 3.11
    context_block = context if context else no_context_msg
    history_block = ("CONVERSATION HISTORY:\n" + history_text) if history_text else ""
    if rewritten and rewritten.lower() != query.lower():
        rewrite_note = f"(Search expanded to: {rewritten})"
    else:
        rewrite_note = ""

    parts = [
        "DOCUMENT CONTEXT:",
        context_block,
    ]
    if temporal_note:
        parts.append(temporal_note)
    if history_block:
        parts.append(history_block)
    parts.append(f"USER QUESTION: {query}")
    if rewrite_note:
        parts.append(rewrite_note)
    parts.append("Answer using ONLY the DOCUMENT CONTEXT above. Do NOT use citation numbers like [1] or [2]. Write clean natural sentences.")
    parts.append("Do NOT use USER BACKGROUND INFO from the system prompt as document evidence.")

    return "\n".join(parts)

# ── Main Query Function ───────────────────────────────────────────────────────
def query_documents(query: str, session_id: str,
                     history: List[Dict],
                     cross_session_ctx: str = "") -> Dict[str, Any]:
    """Full end-to-end trace logging via logger.py TraceLogger."""

    # ── Start trace ───────────────────────────────────────────────────────────
    trace = logger.start(session_id, query,
                         model=LLM_MODEL, embed_model=ACTIVE_EMBED)

    hist_summary = ""
    summaries = [m["content"][:150] for m in history if m.get("is_summary")]
    if summaries: hist_summary = summaries[-1]

    logger.log_intake(trace,
        turn=sum(1 for m in history if m.get("role")=="user")+1,
        history_summary=hist_summary,
        memory_used=len(history))

    # 1. Rewrite query
    t0 = time.time()
    rewritten = rewrite_query(query, history)
    rw_ms = int((time.time()-t0)*1000)
    logger.log_rewrite(trace, rewritten,
                       triggered=(rewritten.lower() != query.lower()),
                       latency_ms=rw_ms)

    # 2. Temporal detection
    temporal = extract_temporal_filter(query)

    # 3. Embed query (capture vector for logging)
    t0 = time.time()
    try:
        qvec = embed_texts([rewritten])[0]
        em_ms = int((time.time()-t0)*1000)
        logger.log_embedding(trace, qvec, em_ms)
    except Exception:
        qvec = []

    # 4. Multi-hop retrieval
    t0 = time.time()
    chunks, hops = multi_hop_retrieve(rewritten, session_id, temporal=temporal)
    ret_ms = int((time.time()-t0)*1000)
    logger.chunk_quality(chunks, rewritten)

    # Log retrieval — vec/bm25/rrf are already merged in hybrid_retrieve
    # We pass chunks as proxy for all three (scores are on each chunk)
    logger.log_retrieval(trace,
        vec_chunks=chunks, bm25_chunks=chunks, rrf_chunks=chunks,
        vec_ms=int(ret_ms*0.5), bm25_ms=int(ret_ms*0.3),
        rrf_ms=int(ret_ms*0.2), dupes=0)

    if not chunks:
        answer = "⚠️ No documents found in this session. Please upload and ingest documents first."
        logger.log_validation(trace, confidence=0.0, hallucination_risk=1.0)
        logger.finish(trace, answer, [])
        return {"answer": answer, "sources": [], "rewritten_query": rewritten, "hops": hops}

    # 5. Rerank log (rerank_chunks already ran inside multi_hop_retrieve)
    t0 = time.time()
    rk_ms = int((time.time()-t0)*1000)
    logger.log_rerank(trace, chunks, chunks, rk_ms)

    # 6. Context assembly
    t0 = time.time()
    context = assemble_context(chunks)
    ctx_ms = int((time.time()-t0)*1000)
    logger.log_context(trace, context, chunks,
                       budget=MAX_CONTEXT_CHARS//4,
                       truncated=len(context)>=MAX_CONTEXT_CHARS,
                       latency_ms=ctx_ms)

    # 7. Build prompts
    system = build_system_prompt(cross_session_ctx)
    user_prompt = build_prompt(query, context, history, rewritten)
    logger.log_prompt(trace, system, user_prompt)

    # 8. LLM generation
    t0 = time.time()
    answer = call_ollama(user_prompt, system)
    gen_ms = int((time.time()-t0)*1000)
    logger.log_generation(trace, answer, gen_ms)

    # 9. Validation signals
    cits   = sum(answer.count(f"[{i}]") for i in range(1,6))
    sents  = max(1, len([s for s in answer.split('.') if s.strip()]))
    gr     = min(0.95, 0.4 + (cits/max(sents,1))*0.5)
    hal    = max(0.0, 1.0 - gr - 0.1)
    logger.log_validation(trace, confidence=round(gr,2),
                          hallucination_risk=round(hal,2))

    # 10. Memory
    logger.log_memory(trace,
                      entries_used=len([m for m in history if m.get("is_summary")]),
                      past_queries=sum(1 for m in history if m.get("role")=="user"),
                      profile_used=bool(cross_session_ctx))

    # 11. Sources
    sources = []
    for ch in chunks:
        s = f"{ch['source']} (p.{ch['page']})"
        if s not in sources: sources.append(s)

    # 12. Finish trace — writes to SQLite + all log files
    logger.finish(trace, answer, sources)

    return {
        "answer":          answer,
        "sources":         sources,
        "rewritten_query": rewritten,
        "hops":            hops,
        "chunks_used":     len(chunks),
        "latency_ms":      trace["total_latency_ms"],
        "trace_id":        trace["trace_id"],
    }

# ── Summarize ─────────────────────────────────────────────────────────────────
def get_summary(session_id: str) -> str:
    collection = get_collection(session_id)
    count = collection.count()
    if count == 0:
        return "⚠️ No documents found. Upload and ingest first."
    results  = collection.get(limit=min(15, count), include=["documents", "metadatas"])
    combined = "\n\n".join(results["documents"])[:MAX_CONTEXT_CHARS]
    sources  = list(set(m.get("source", "?") for m in results["metadatas"]))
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
    - Low-quality: very short chunks
    - Duplicate: content hash duplicates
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

        if len(doc.split()) < 6:
            to_delete.append(chunk_id)
            reasons["short"] += 1
            continue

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