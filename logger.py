"""
logger.py — RAGBook v2.5
=========================
End-to-end structured logging covering EVERY parameter from mentor spec.

Writes to TWO places simultaneously:
  1. ragbook.db  table: traces        (full structured record per query)
  2. ragbook.db  table: trace_stages  (per-pipeline-stage breakdown)
  3. logs/ragbook.log   (human-readable everything)
  4. logs/queries.log   (query in/out per line, readable summary)
  5. logs/performance.log (per-stage ms timing)
  6. logs/errors.log    (errors only)
  7. logs/traces.ndjson (full JSON per query, one line each)

USAGE in retrieval.py:
    from logger import TraceLogger
    tlog = TraceLogger()

    trace = tlog.start(session_id, raw_query)
    tlog.log_intake(trace, turn=1, ...)
    tlog.log_rewrite(trace, rewritten, triggered, latency_ms)
    tlog.log_embedding(trace, vector, latency_ms)
    tlog.log_retrieval(trace, vec_chunks, bm25_chunks, rrf_chunks, ...)
    tlog.log_rerank(trace, before_chunks, after_chunks, latency_ms)
    tlog.log_context(trace, context_text, chunks, budget, truncated, latency_ms)
    tlog.log_prompt(trace, system_prompt, user_prompt)
    tlog.log_generation(trace, answer, latency_ms)
    tlog.log_validation(trace, confidence, hallucination_risk)
    tlog.log_memory(trace, entries_used, latency_ms)
    tlog.finish(trace, answer, sources)
"""

import os, json, uuid, time, math, sqlite3, logging, hashlib, re
from datetime import datetime
from typing import List, Dict
from contextlib import contextmanager

os.makedirs("./logs", exist_ok=True)
DB_PATH = "./ragbook.db"

_FMT = "%(asctime)s | %(levelname)-8s | %(name)-12s | %(message)s"
_DFT = "%Y-%m-%d %H:%M:%S"

def _mklog(name, fname, level=logging.DEBUG):
    log = logging.getLogger(name)
    log.setLevel(level)
    if not any(isinstance(h, logging.FileHandler) for h in log.handlers):
        h = logging.FileHandler(f"./logs/{fname}", encoding="utf-8")
        h.setFormatter(logging.Formatter(_FMT, _DFT))
        log.addHandler(h)
    log.propagate = False
    return log

_root = _mklog("RAGBook",         "ragbook.log")
_qlog = _mklog("RAGBook.queries", "queries.log")
_plog = _mklog("RAGBook.perf",    "performance.log")
_elog = _mklog("RAGBook.errors",  "errors.log", logging.ERROR)
_tlog = _mklog("RAGBook.traces",  "traces.ndjson")

# Add console output to root
if not any(isinstance(h, logging.StreamHandler) and
           not isinstance(h, logging.FileHandler)
           for h in _root.handlers):
    _ch = logging.StreamHandler()
    _ch.setLevel(logging.INFO)
    _ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", _DFT))
    _root.addHandler(_ch)

@contextmanager
def _db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def _init():
    with _db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS traces (
            trace_id TEXT PRIMARY KEY,
            session_id TEXT, user_id TEXT DEFAULT 'local',
            timestamp_start TEXT, timestamp_end TEXT,
            total_latency_ms INTEGER,
            model_used TEXT, model_version TEXT,
            embedding_model_version TEXT, system_version TEXT DEFAULT 'RAGBook-v2.5',
            raw_query TEXT, normalized_query TEXT,
            query_language TEXT DEFAULT 'en', query_token_count INTEGER,
            detected_intent TEXT, conversation_turn_number INTEGER DEFAULT 1,
            previous_context_summary TEXT, session_memory_used INTEGER DEFAULT 0,
            toxicity_score REAL DEFAULT 0.0, pii_detected INTEGER DEFAULT 0,
            policy_flags TEXT DEFAULT '[]',
            rewrite_triggered INTEGER DEFAULT 0,
            rewrite_model_used TEXT, rewrite_prompt_tokens INTEGER,
            rewrite_output_tokens INTEGER, rewrite_latency_ms INTEGER,
            rewritten_query TEXT, query_variants_generated INTEGER DEFAULT 0,
            semantic_expansions TEXT DEFAULT '[]', keyword_expansions TEXT DEFAULT '[]',
            entity_extractions TEXT DEFAULT '[]', rewrite_candidates TEXT DEFAULT '[]',
            rewrite_selection_strategy TEXT DEFAULT 'single', selected_rewrite TEXT,
            embedding_model TEXT, embedding_dimension INTEGER,
            embedding_latency_ms INTEGER, embedding_vector_hash TEXT,
            embedding_norm REAL, embedding_cache_hit INTEGER DEFAULT 0,
            embedding_cache_latency_ms INTEGER DEFAULT 0,
            vector_top_k_requested INTEGER, vector_index_type TEXT DEFAULT 'cosine',
            vector_search_latency_ms INTEGER, vector_results_ids TEXT DEFAULT '[]',
            vector_scores TEXT DEFAULT '[]', vector_chunk_lengths TEXT DEFAULT '[]',
            bm25_top_k_requested INTEGER, bm25_latency_ms INTEGER,
            bm25_results_ids TEXT DEFAULT '[]', bm25_scores TEXT DEFAULT '[]',
            bm25_document_ids TEXT DEFAULT '[]',
            rrf_k_constant REAL DEFAULT 60.0, rrf_combined_results_ids TEXT DEFAULT '[]',
            rrf_scores TEXT DEFAULT '[]', rrf_rank_positions TEXT DEFAULT '[]',
            rrf_latency_ms INTEGER,
            metadata_filters_applied TEXT DEFAULT '[]',
            documents_filtered_out INTEGER DEFAULT 0,
            filter_reasons TEXT DEFAULT '[]', remaining_candidates_count INTEGER,
            filter_latency_ms INTEGER DEFAULT 0,
            candidate_chunks_count INTEGER, candidate_chunk_ids TEXT DEFAULT '[]',
            candidate_chunk_sources TEXT DEFAULT '[]',
            candidate_chunk_lengths TEXT DEFAULT '[]',
            candidate_chunk_token_ests TEXT DEFAULT '[]',
            unique_documents_retrieved INTEGER DEFAULT 0,
            duplicate_chunks_removed INTEGER DEFAULT 0,
            duplicate_documents_removed INTEGER DEFAULT 0,
            reranker_model TEXT DEFAULT 'rule_based',
            reranker_batch_size INTEGER, reranker_latency_ms INTEGER,
            reranker_input_pairs_count INTEGER,
            rerank_scores TEXT DEFAULT '[]',
            rerank_score_distribution TEXT DEFAULT '{}',
            score_gap_top1_top2 REAL, score_std_dev REAL,
            final_top_k INTEGER,
            selected_chunk_ids TEXT DEFAULT '[]',
            selected_chunk_scores TEXT DEFAULT '[]',
            selected_chunk_sources TEXT DEFAULT '[]',
            selected_chunk_positions TEXT DEFAULT '[]',
            dropped_chunk_ids TEXT DEFAULT '[]', drop_reasons TEXT DEFAULT '[]',
            context_token_budget INTEGER, context_tokens_used INTEGER,
            context_truncation_applied INTEGER DEFAULT 0,
            context_compression_applied INTEGER DEFAULT 0,
            context_summary_generated INTEGER DEFAULT 0,
            context_chunk_order TEXT DEFAULT '[]',
            context_chunk_token_counts TEXT DEFAULT '[]',
            context_total_tokens INTEGER,
            assembled_context_hash TEXT, assembled_context_preview TEXT,
            system_prompt_tokens INTEGER, instruction_tokens INTEGER,
            context_tokens INTEGER, user_query_tokens INTEGER,
            prompt_total_tokens INTEGER,
            prompt_template_version TEXT DEFAULT 'v2.5',
            citation_instruction_enabled INTEGER DEFAULT 1,
            grounding_instruction_enabled INTEGER DEFAULT 1,
            fallback_instruction_enabled INTEGER DEFAULT 1,
            llm_model TEXT, llm_backend TEXT DEFAULT 'ollama',
            generation_latency_ms INTEGER,
            generation_start_time TEXT, generation_end_time TEXT,
            temperature REAL DEFAULT 0.1, top_p REAL DEFAULT 0.9,
            top_k_llm INTEGER DEFAULT 40, repeat_penalty REAL DEFAULT 1.1,
            max_output_tokens INTEGER,
            output_tokens_generated INTEGER, tokens_per_second REAL,
            generation_steps INTEGER,
            citations_detected INTEGER DEFAULT 0,
            citation_chunk_ids TEXT DEFAULT '[]',
            citation_positions TEXT DEFAULT '[]',
            answer_length_tokens INTEGER, answer_sentences_count INTEGER,
            answer_sections_count INTEGER DEFAULT 1,
            grounded_sentences_ratio REAL,
            unsupported_claims_detected INTEGER DEFAULT 0,
            validation_triggered INTEGER DEFAULT 1,
            validation_latency_ms INTEGER DEFAULT 0,
            claims_extracted INTEGER DEFAULT 0,
            claims_supported INTEGER DEFAULT 0,
            claims_unsupported INTEGER DEFAULT 0,
            contradictions_detected INTEGER DEFAULT 0,
            confidence_score REAL, hallucination_risk_score REAL,
            fallback_response_triggered INTEGER DEFAULT 0, fallback_reason TEXT,
            session_memory_entries_used INTEGER DEFAULT 0,
            session_memory_tokens INTEGER DEFAULT 0,
            session_memory_latency_ms INTEGER DEFAULT 0,
            user_profile_used INTEGER DEFAULT 0,
            user_preference_match REAL DEFAULT 0.0,
            memory_retrieval_latency_ms INTEGER DEFAULT 0,
            past_queries_retrieved INTEGER DEFAULT 0,
            past_answers_used INTEGER DEFAULT 0,
            query_rewrite_latency_ms INTEGER,
            embedding_latency_ms_perf INTEGER,
            retrieval_latency_ms INTEGER, reranking_latency_ms INTEGER,
            context_assembly_latency_ms INTEGER, llm_generation_latency_ms INTEGER,
            cpu_usage_pct REAL DEFAULT 0.0, gpu_memory_used_mb REAL DEFAULT 0.0,
            ram_usage_pct REAL DEFAULT 0.0, disk_io_mb REAL DEFAULT 0.0,
            retrieval_success INTEGER DEFAULT 0,
            answer_grounded INTEGER DEFAULT 0,
            hallucination_risk TEXT DEFAULT 'low',
            top_source_documents TEXT DEFAULT '[]',
            top_chunks_used TEXT DEFAULT '[]'
        );

        CREATE TABLE IF NOT EXISTS trace_stages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT NOT NULL, stage TEXT NOT NULL,
            latency_ms INTEGER DEFAULT 0, detail TEXT, ts TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_traces_session ON traces(session_id);
        CREATE INDEX IF NOT EXISTS idx_traces_ts ON traces(timestamp_start);
        CREATE INDEX IF NOT EXISTS idx_stages_trace ON trace_stages(trace_id);
        """)

_init()

# ── Helpers ───────────────────────────────────────────────────────────────────
def _j(o): return json.dumps(o, default=str) if o else "[]"
def _tok(t): return max(1, len(str(t)) // 4)
def _hash(t): return hashlib.md5(str(t).encode()).hexdigest()[:12]
def _norm(v): return round(math.sqrt(sum(x*x for x in v)), 4) if v else 0.0
def _sentences(t): return max(1, len([s for s in re.split(r'[.!?]', t) if s.strip()]))
def _std(sc):
    if len(sc) < 2: return 0.0
    m = sum(sc)/len(sc)
    return round(math.sqrt(sum((x-m)**2 for x in sc)/len(sc)), 4)
def _sys():
    try:
        import psutil
        return {"cpu": round(psutil.cpu_percent(0.1), 1),
                "ram": round(psutil.virtual_memory().percent, 1)}
    except: return {"cpu": 0.0, "ram": 0.0}


class TraceLogger:
    def start(self, session_id, raw_query,
              model="llama3.2:3b", embed_model="nomic-embed-text",
              user_id="local") -> Dict:
        t = dict(
            trace_id=str(uuid.uuid4())[:16],
            session_id=session_id, user_id=user_id,
            timestamp_start=datetime.now().isoformat(),
            _t0=time.time(), model_used=model,
            model_version=model, embedding_model_version=embed_model,
            embedding_model=embed_model, llm_model=model,
            raw_query=raw_query, query_token_count=_tok(raw_query),
            _stages=[]
        )
        _root.info(f"TRACE_START | trace={t['trace_id']} | session={session_id} | q='{raw_query[:60]}'")
        _qlog.info(f"QUERY_IN | trace={t['trace_id']} | session={session_id} | '{raw_query}'")
        return t

    def _stage(self, t, stage, ms, detail=""):
        t["_stages"].append({"trace_id": t["trace_id"], "stage": stage,
                              "latency_ms": ms, "detail": detail,
                              "ts": datetime.now().isoformat()})
        _plog.info(f"STAGE={stage:<30} | {ms:>7}ms | {detail}")

    def log_intake(self, t, turn=1, history_summary="", memory_used=0, intent="factual_qa"):
        t.update(normalized_query=t["raw_query"].lower().strip(),
                 detected_intent=intent, conversation_turn_number=turn,
                 previous_context_summary=history_summary[:200],
                 session_memory_used=memory_used)

    def log_rewrite(self, t, rewritten, triggered, latency_ms, entities=None):
        t.update(rewrite_triggered=int(triggered),
                 rewrite_model_used=t.get("model_used","llama3.2:3b"),
                 rewrite_prompt_tokens=_tok(t["raw_query"]),
                 rewrite_output_tokens=_tok(rewritten),
                 rewrite_latency_ms=latency_ms,
                 rewritten_query=rewritten, selected_rewrite=rewritten,
                 entity_extractions=_j(entities or []),
                 query_rewrite_latency_ms=latency_ms)
        self._stage(t, "query_rewrite", latency_ms,
                    f"triggered={triggered} '{rewritten[:50]}'")
        if triggered:
            _qlog.info(f"REWRITE | trace={t['trace_id']} | '{t['raw_query']}' -> '{rewritten}'")

    def log_embedding(self, t, vector, latency_ms, cache_hit=False):
        t.update(embedding_dimension=len(vector),
                 embedding_latency_ms=latency_ms,
                 embedding_vector_hash=_hash(str(vector[:8])),
                 embedding_norm=_norm(vector),
                 embedding_cache_hit=int(cache_hit),
                 embedding_latency_ms_perf=latency_ms)
        self._stage(t, "embedding", latency_ms,
                    f"dim={len(vector)} norm={_norm(vector):.3f} cache={cache_hit}")

    def log_retrieval(self, t, vec_chunks, bm25_chunks, rrf_chunks,
                      vec_ms, bm25_ms, rrf_ms, dupes=0):
        vs = [round(c.get("vector_score", 0), 3) for c in vec_chunks]
        bs = [round(c.get("bm25_score", 0),   3) for c in bm25_chunks]
        rs = [round(c.get("final_score", 0),   3) for c in rrf_chunks]
        ids  = [c.get("chunk_id", f"c{i}") for i, c in enumerate(rrf_chunks)]
        srcs = list({c.get("source","?") for c in rrf_chunks})
        t.update(
            vector_top_k_requested=len(vec_chunks), vector_search_latency_ms=vec_ms,
            vector_results_ids=_j(ids[:len(vec_chunks)]), vector_scores=_j(vs),
            vector_chunk_lengths=_j([len(c.get("text","")) for c in vec_chunks]),
            bm25_top_k_requested=len(bm25_chunks), bm25_latency_ms=bm25_ms,
            bm25_results_ids=_j(ids[:len(bm25_chunks)]), bm25_scores=_j(bs),
            bm25_document_ids=_j(srcs),
            rrf_latency_ms=rrf_ms, rrf_combined_results_ids=_j(ids),
            rrf_scores=_j(rs), rrf_rank_positions=_j(list(range(1, len(rrf_chunks)+1))),
            candidate_chunks_count=len(rrf_chunks),
            candidate_chunk_ids=_j(ids), candidate_chunk_sources=_j(srcs),
            candidate_chunk_lengths=_j([len(c.get("text","")) for c in rrf_chunks]),
            candidate_chunk_token_ests=_j([_tok(c.get("text","")) for c in rrf_chunks]),
            unique_documents_retrieved=len(srcs),
            duplicate_chunks_removed=dupes,
            remaining_candidates_count=len(rrf_chunks),
            retrieval_latency_ms=vec_ms+bm25_ms+rrf_ms)
        self._stage(t, "vector_retrieve", vec_ms,  f"k={len(vec_chunks)} top={vs[0] if vs else 0}")
        self._stage(t, "bm25_retrieve",   bm25_ms, f"k={len(bm25_chunks)} top={bs[0] if bs else 0}")
        self._stage(t, "rrf_fusion",      rrf_ms,  f"merged={len(rrf_chunks)} dupes={dupes}")
        _qlog.info(f"RETRIEVAL | trace={t['trace_id']} | vec={len(vec_chunks)} "
                   f"bm25={len(bm25_chunks)} rrf={len(rrf_chunks)} | "
                   f"top_vec={vs[0] if vs else 0} top_rrf={rs[0] if rs else 0}")

    def log_rerank(self, t, before, after, latency_ms):
        scores  = [round(c.get("final_score",0),3) for c in after]
        dropped = [c.get("chunk_id",f"c{i}") for i, c in enumerate(before) if c not in after]
        gap     = round(scores[0]-scores[1], 3) if len(scores) >= 2 else 0.0
        std     = _std(scores)
        dist    = {"min": min(scores, default=0), "max": max(scores, default=0),
                   "mean": round(sum(scores)/max(len(scores),1), 3)}
        t.update(reranker_model="rule_based+kw_boost",
                 reranker_batch_size=len(before), reranker_latency_ms=latency_ms,
                 reranker_input_pairs_count=len(before),
                 rerank_scores=_j(scores), rerank_score_distribution=_j(dist),
                 score_gap_top1_top2=gap, score_std_dev=std,
                 final_top_k=len(after),
                 selected_chunk_ids=_j([c.get("chunk_id","") for c in after]),
                 selected_chunk_scores=_j(scores),
                 selected_chunk_sources=_j([c.get("source","") for c in after]),
                 selected_chunk_positions=_j(list(range(1, len(after)+1))),
                 dropped_chunk_ids=_j(dropped),
                 drop_reasons=_j(["below_threshold"]*len(dropped)),
                 reranking_latency_ms=latency_ms)
        self._stage(t, "reranking", latency_ms,
                    f"in={len(before)} kept={len(after)} gap={gap} std={std}")
        _qlog.info(f"RERANK | trace={t['trace_id']} | kept={len(after)} "
                   f"dropped={len(dropped)} scores={scores} gap={gap}")

    def log_context(self, t, context, chunks, budget, truncated, latency_ms):
        tok_counts = [_tok(c.get("text","")) for c in chunks]
        t.update(context_token_budget=budget, context_tokens_used=_tok(context),
                 context_truncation_applied=int(truncated),
                 context_chunk_order=_j([c.get("source","") for c in chunks]),
                 context_chunk_token_counts=_j(tok_counts),
                 context_total_tokens=sum(tok_counts),
                 assembled_context_hash=_hash(context),
                 assembled_context_preview=context[:150],
                 context_tokens=_tok(context),
                 context_assembly_latency_ms=latency_ms)
        self._stage(t, "context_assembly", latency_ms,
                    f"tokens={_tok(context)}/{budget} truncated={truncated}")

    def log_prompt(self, t, system_prompt, user_prompt):
        t.update(system_prompt_tokens=_tok(system_prompt),
                 instruction_tokens=_tok("Answer using ONLY DOCUMENT CONTEXT"),
                 user_query_tokens=_tok(t.get("raw_query","")),
                 prompt_total_tokens=_tok(system_prompt)+_tok(user_prompt),
                 citation_instruction_enabled=1,
                 grounding_instruction_enabled=1,
                 fallback_instruction_enabled=1)

    def log_generation(self, t, answer, latency_ms):
        out_tok   = _tok(answer)
        tps       = round(out_tok / max(latency_ms/1000, 0.01), 2)
        cits      = sum(answer.count(f"[{i}]") for i in range(1, 6))
        sents     = _sentences(answer)
        grounded  = sum(1 for s in re.split(r'[.!?]', answer)
                        if s.strip() and any(f"[{i}]" in s for i in range(1,6)))
        gr_ratio  = round(grounded / max(sents,1), 2)
        t.update(generation_latency_ms=latency_ms,
                 generation_start_time=datetime.now().isoformat(),
                 generation_end_time=datetime.now().isoformat(),
                 max_output_tokens=400,
                 output_tokens_generated=out_tok, tokens_per_second=tps,
                 generation_steps=out_tok,
                 citations_detected=cits, answer_length_tokens=out_tok,
                 answer_sentences_count=sents, grounded_sentences_ratio=gr_ratio,
                 llm_generation_latency_ms=latency_ms)
        self._stage(t, "llm_generation", latency_ms,
                    f"tokens={out_tok} tps={tps} citations={cits} grounded={gr_ratio}")
        _qlog.info(f"GENERATION | trace={t['trace_id']} | {latency_ms}ms | "
                   f"tokens={out_tok} tps={tps} citations={cits} grounded={gr_ratio}")

    def log_validation(self, t, confidence=0.8, hallucination_risk=0.1, fallback=False):
        risk = "high" if hallucination_risk > 0.6 else \
               "medium" if hallucination_risk > 0.3 else "low"
        t.update(validation_triggered=1, confidence_score=confidence,
                 hallucination_risk_score=hallucination_risk, hallucination_risk=risk,
                 fallback_response_triggered=int(fallback),
                 answer_grounded=int(confidence > 0.5),
                 claims_extracted=t.get("answer_sentences_count",0),
                 claims_supported=t.get("citations_detected",0),
                 claims_unsupported=max(0, t.get("answer_sentences_count",0)
                                        - t.get("citations_detected",0)))
        if hallucination_risk > 0.5:
            _elog.warning(f"HIGH_HALLUCINATION | trace={t['trace_id']} | risk={hallucination_risk}")

    def log_memory(self, t, entries_used=0, latency_ms=0, past_queries=0, profile_used=False):
        t.update(session_memory_entries_used=entries_used,
                 session_memory_tokens=entries_used*50,
                 session_memory_latency_ms=latency_ms,
                 user_profile_used=int(profile_used),
                 memory_retrieval_latency_ms=latency_ms,
                 past_queries_retrieved=past_queries)
        self._stage(t, "memory_retrieval", latency_ms,
                    f"entries={entries_used} past_q={past_queries}")

    def finish(self, t, answer, sources):
        total = int((time.time()-t["_t0"])*1000)
        stats = _sys()
        t.update(timestamp_end=datetime.now().isoformat(), total_latency_ms=total,
                 cpu_usage_pct=stats["cpu"], ram_usage_pct=stats["ram"],
                 top_source_documents=_j(sources),
                 top_chunks_used=t.get("selected_chunk_ids","[]"),
                 retrieval_success=int(len(sources)>0))

        skip = {"_t0", "_stages"}
        fields = [k for k in t if k not in skip]
        vals   = [t[k] for k in fields]
        try:
            with _db() as conn:
                ph = ",".join("?"*len(fields))
                conn.execute(
                    f"INSERT OR REPLACE INTO traces ({','.join(fields)}) VALUES ({ph})", vals)
                for s in t.get("_stages",[]):
                    conn.execute(
                        "INSERT INTO trace_stages (trace_id,stage,latency_ms,detail,ts) "
                        "VALUES (?,?,?,?,?)",
                        (s["trace_id"],s["stage"],s["latency_ms"],s["detail"],s["ts"]))
        except Exception as e:
            _elog.error(f"Trace write failed: {e}")

        _tlog.info(json.dumps({k:v for k,v in t.items() if not k.startswith("_")}, default=str))
        _qlog.info(
            f"QUERY_OUT | trace={t['trace_id']} | session={t['session_id']} | "
            f"total={total}ms | rewrite={t.get('rewrite_latency_ms',0)}ms | "
            f"embed={t.get('embedding_latency_ms',0)}ms | "
            f"retrieval={t.get('retrieval_latency_ms',0)}ms | "
            f"rerank={t.get('reranker_latency_ms',0)}ms | "
            f"llm={t.get('generation_latency_ms',0)}ms | "
            f"chunks={t.get('final_top_k',0)} | scores={t.get('rerank_scores','[]')} | "
            f"tokens={t.get('output_tokens_generated',0)} | tps={t.get('tokens_per_second',0)} | "
            f"grounded={t.get('grounded_sentences_ratio',0)} | "
            f"risk={t.get('hallucination_risk','low')} | answer_len={len(answer)}")
        _root.info(f"TRACE_END | trace={t['trace_id']} | {total}ms | "
                   f"cpu={stats['cpu']}% ram={stats['ram']}% | sources={sources}")
        return t

    # Legacy shims — keep old call sites working without changes
    def query_in(self, query, session_id):
        _qlog.info(f"QUERY_IN  | session={session_id} | '{query}'")
    def query_out(self, query, rewritten, chunks, answer_len, latency_ms, hops):
        scores = [round(c.get('final_score',0),3) for c in chunks]
        _qlog.info(f"QUERY_OUT | latency={latency_ms}ms | hops={len(hops)} | "
                   f"chunks={len(chunks)} | scores={scores} | answer_len={answer_len}")
        if rewritten.lower() != query.lower():
            _qlog.info(f"REWRITE | '{query}' -> '{rewritten}'")
    def perf(self, stage, ms): _plog.info(f"STAGE={stage:<25} | {ms}ms")
    def chunk_quality(self, chunks, query):
        for i, c in enumerate(chunks, 1):
            _root.debug(f"CHUNK_{i} | score={c.get('final_score',0):.3f} | "
                        f"src={c.get('source','?')} | '{c.get('text','')[:60]}...'")
    def info(self, msg):    _root.info(msg)
    def warning(self, msg): _root.warning(msg)
    def error(self, msg):   _elog.error(msg)
    def debug(self, msg):   _root.debug(msg)
