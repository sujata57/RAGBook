"""
history.py — RAGBook v2.3
==========================
CHANGED in v2.3:
  ✅ SQLite replaces JSON files for chat history storage
  ✅ SQLite replaces JSON files for persona storage
  ✅ Auto-migrates existing JSON files into SQLite on first run
  ✅ All existing functions kept — app.py requires NO changes
  ✅ Compression keeps last 8 messages (unchanged)
  ✅ Cross-session context (unchanged)
  ✅ delete_session() now available for UI delete button

Database location: ./ragbook.db  (single file, replaces chat_history/ folder)

Tables:
  sessions      — one row per session (id, created_at, last_active, turn_count)
  messages      — all chat messages (id, session_id, role, content, metadata JSON)
  personas      — per-session persona data
  global_persona — single-row global interests table
"""

import json, re, sqlite3, logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict
from contextlib import contextmanager

logger = logging.getLogger("RAGBook")

DB_PATH         = "./ragbook.db"
SUMMARIZE_EVERY = 8   # was 5 — less frequent = fewer confusing memory checkpoints in UI

# ── Database connection ───────────────────────────────────────────────────────
@contextmanager
def _get_conn():
    """Thread-safe SQLite connection with WAL mode."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def _init_db():
    """Create all tables if they do not exist."""
    with _get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id   TEXT PRIMARY KEY,
            created_at   TEXT NOT NULL,
            last_active  TEXT NOT NULL,
            turn_count   INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS messages (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id   TEXT NOT NULL,
            role         TEXT NOT NULL,
            content      TEXT NOT NULL,
            is_summary   INTEGER DEFAULT 0,
            metadata     TEXT DEFAULT '{}',
            created_at   TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
        );

        CREATE INDEX IF NOT EXISTS idx_messages_session
            ON messages(session_id);

        CREATE TABLE IF NOT EXISTS personas (
            session_id       TEXT PRIMARY KEY,
            frequent_topics  TEXT DEFAULT '{}',
            query_patterns   TEXT DEFAULT '[]',
            sources_used     TEXT DEFAULT '[]',
            last_active      TEXT
        );

        CREATE TABLE IF NOT EXISTS global_persona (
            id               INTEGER PRIMARY KEY CHECK (id = 1),
            sessions_active  TEXT DEFAULT '[]',
            frequent_topics  TEXT DEFAULT '{}',
            query_patterns   TEXT DEFAULT '[]',
            last_active      TEXT
        );
        """)
    logger.info(f"SQLite DB initialised: {DB_PATH}")

# ── One-time JSON migration ───────────────────────────────────────────────────
def _migrate_json_if_exists():
    """
    Reads old JSON files from chat_history/ and user_personas/ and imports
    them into SQLite. Runs silently if files are absent or already migrated.
    """
    history_dir = Path("./chat_history")
    persona_dir = Path("./user_personas")
    migrated    = 0

    if history_dir.exists():
        for jf in history_dir.glob("*.json"):
            session_id = jf.stem
            try:
                with open(jf, encoding="utf-8") as f:
                    data = json.load(f)
                messages    = data.get("messages", data) if isinstance(data, dict) else data
                created_at  = data.get("created_at",  datetime.now().isoformat()) if isinstance(data, dict) else datetime.now().isoformat()
                last_active = data.get("last_active", datetime.now().isoformat()) if isinstance(data, dict) else datetime.now().isoformat()

                with _get_conn() as conn:
                    if conn.execute("SELECT 1 FROM sessions WHERE session_id=?", (session_id,)).fetchone():
                        continue
                    turn_count = sum(1 for m in messages if m.get("role") == "user")
                    conn.execute("INSERT OR IGNORE INTO sessions VALUES (?,?,?,?)",
                                 (session_id, created_at, last_active, turn_count))
                    for msg in messages:
                        meta = {k: msg.get(k, v) for k, v in
                                {"sources": [], "rewritten_query": "", "hops": [], "timestamp": ""}.items()}
                        conn.execute(
                            "INSERT INTO messages (session_id,role,content,is_summary,metadata,created_at) VALUES (?,?,?,?,?,?)",
                            (session_id, msg.get("role","user"), msg.get("content",""),
                             1 if msg.get("is_summary") else 0,
                             json.dumps(meta), msg.get("timestamp", datetime.now().isoformat()))
                        )
                migrated += 1
            except Exception as e:
                logger.warning(f"JSON migration failed for {jf.name}: {e}")

    if persona_dir.exists():
        for pf in persona_dir.glob("*_persona.json"):
            if pf.stem == "_global_persona":
                continue
            sid = pf.stem.replace("_persona", "")
            try:
                with open(pf) as f: p = json.load(f)
                with _get_conn() as conn:
                    conn.execute(
                        "INSERT OR IGNORE INTO personas (session_id,frequent_topics,query_patterns,sources_used,last_active) VALUES (?,?,?,?,?)",
                        (sid, json.dumps(p.get("frequent_topics",{})),
                         json.dumps(p.get("query_patterns",[])),
                         json.dumps(p.get("sources_used",[])),
                         p.get("last_active", datetime.now().isoformat()))
                    )
            except Exception as e:
                logger.warning(f"Persona migration failed {pf.name}: {e}")

        gf = persona_dir / "_global_persona.json"
        if gf.exists():
            try:
                with open(gf) as f: g = json.load(f)
                with _get_conn() as conn:
                    conn.execute(
                        "INSERT OR IGNORE INTO global_persona (id,sessions_active,frequent_topics,query_patterns,last_active) VALUES (1,?,?,?,?)",
                        (json.dumps(g.get("sessions_active",[])),
                         json.dumps(g.get("frequent_topics",{})),
                         json.dumps(g.get("query_patterns",[])),
                         g.get("last_active", datetime.now().isoformat()))
                    )
            except Exception as e:
                logger.warning(f"Global persona migration failed: {e}")

    if migrated:
        logger.info(f"Migrated {migrated} JSON session(s) into SQLite")

# Initialise on import
_init_db()
_migrate_json_if_exists()

# ── Save / Load ───────────────────────────────────────────────────────────────
def save_chat_history(session_id: str, history: List[Dict]) -> None:
    now        = datetime.now().isoformat()
    turn_count = sum(1 for m in history if m.get("role") == "user")
    with _get_conn() as conn:
        conn.execute(
            """INSERT INTO sessions (session_id, created_at, last_active, turn_count)
               VALUES (?,?,?,?)
               ON CONFLICT(session_id) DO UPDATE SET
                   last_active=excluded.last_active,
                   turn_count=excluded.turn_count""",
            (session_id, now, now, turn_count)
        )
        conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        for msg in history:
            meta = {
                "sources":         msg.get("sources", []),
                "rewritten_query": msg.get("rewritten_query", ""),
                "hops":            msg.get("hops", []),
                "timestamp":       msg.get("timestamp", ""),
            }
            conn.execute(
                "INSERT INTO messages (session_id,role,content,is_summary,metadata,created_at) VALUES (?,?,?,?,?,?)",
                (session_id, msg.get("role","user"), msg.get("content",""),
                 1 if msg.get("is_summary") else 0,
                 json.dumps(meta), msg.get("timestamp", now))
            )

def load_chat_history(session_id: str) -> List[Dict]:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE session_id=? ORDER BY id ASC", (session_id,)
        ).fetchall()
    history = []
    for row in rows:
        meta = json.loads(row["metadata"] or "{}")
        history.append({
            "role":            row["role"],
            "content":         row["content"],
            "is_summary":      bool(row["is_summary"]),
            "sources":         meta.get("sources", []),
            "rewritten_query": meta.get("rewritten_query", ""),
            "hops":            meta.get("hops", []),
            "timestamp":       meta.get("timestamp", row["created_at"]),
        })
    return history

def list_sessions() -> List[str]:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT session_id FROM sessions ORDER BY last_active DESC"
        ).fetchall()
    return [r["session_id"] for r in rows]

def get_session_info(session_id: str) -> Dict:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT last_active, turn_count FROM sessions WHERE session_id=?", (session_id,)
        ).fetchone()
    if row:
        return {"last_active": row["last_active"][:10], "turn_count": row["turn_count"]}
    return {}

def delete_session(session_id: str) -> None:
    """
    Permanently delete a session from BOTH SQLite AND old JSON files.
    Without deleting JSON files, migration re-imports them on next startup.
    """
    # 1. Delete from SQLite
    with _get_conn() as conn:
        conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM personas WHERE session_id=?", (session_id,))
        # Also remove from global_persona sessions list
        row = conn.execute("SELECT sessions_active FROM global_persona WHERE id=1").fetchone()
        if row:
            import json as _j
            sessions = _j.loads(row["sessions_active"] or "[]")
            if session_id in sessions:
                sessions.remove(session_id)
                conn.execute(
                    "UPDATE global_persona SET sessions_active=? WHERE id=1",
                    (_j.dumps(sessions),)
                )

    # 2. Delete old JSON files so migration never re-imports them
    import re as _re
    safe = _re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)[:80]
    history_dir = Path("./chat_history")
    persona_dir = Path("./user_personas")
    for fpath in [
        history_dir / f"{safe}.json",
        persona_dir / f"{safe}_persona.json",
    ]:
        if fpath.exists():
            fpath.unlink()
            logger.info(f"Deleted file: {fpath}")

    logger.info(f"Session permanently deleted: {session_id}")

# ── Auto-Summarization ────────────────────────────────────────────────────────
def should_summarize(history: List[Dict]) -> bool:
    turns = sum(1 for m in history if m.get("role") == "user")
    return turns > 0 and turns % SUMMARIZE_EVERY == 0

def summarize_history(history: List[Dict]) -> Dict:
    from retrieval import call_ollama
    if len(history) < 4:
        return None
    real_msgs  = [m for m in history if not m.get("is_summary")]
    to_sum     = real_msgs[-(SUMMARIZE_EVERY * 2):]
    turns_text = "\n".join(
        f"{'User' if m['role']=='user' else 'AI'}: {m['content'][:300]}"
        for m in to_sum
    )
    prompt = f"""Write a 2-sentence summary of this conversation.
Sentence 1: What document/topic the user was asking about.
Sentence 2: The key facts confirmed (be specific with names and numbers).
No bullet points. No preamble. Just the 2 sentences.

Conversation:
{turns_text}

Summary:"""
    summary_text = call_ollama(prompt, max_tokens=80)
    if "❌" in summary_text or not summary_text.strip():
        return None
    logger.info(f"Memory checkpoint created from {len(to_sum)} messages")
    return {
        "role":            "system",
        "is_summary":      True,
        "content":         f"[Memory Checkpoint — {datetime.now().strftime('%d %b %Y %H:%M')}]: {summary_text.strip()}",
        "timestamp":       datetime.now().strftime("%H:%M · %d %b %Y"),
        "sources":         [],
        "rewritten_query": "",
        "hops":            []
    }

def compress_history_if_needed(session_id: str, history: List[Dict]) -> List[Dict]:
    """
    BUG 2 FIX: Never delete messages. Keep every message on disk.

    Old behaviour: saved only [summaries + last 8 msgs] → messages lost permanently.
    New behaviour: insert a summary checkpoint into the full history, save ALL of it.
    The LLM only sees a short window via get_llm_context(), but the UI shows everything.
    """
    if not should_summarize(history):
        save_chat_history(session_id, history)   # always persist full history
        return history
    summary_msg = summarize_history(history)
    if not summary_msg:
        save_chat_history(session_id, history)
        return history

    # Insert summary BEFORE the most recent batch — but keep every old message
    old_summaries = [m for m in history if m.get("is_summary")]
    real_msgs     = [m for m in history if not m.get("is_summary")]
    split_at      = max(0, len(real_msgs) - SUMMARIZE_EVERY)
    older_msgs    = real_msgs[:split_at]
    recent_msgs   = real_msgs[split_at:]
    full_history  = older_msgs + old_summaries + [summary_msg] + recent_msgs

    save_chat_history(session_id, full_history)  # save FULL history, nothing deleted
    logger.info(f"Checkpoint added. History: {len(history)} -> {len(full_history)} msgs (nothing deleted)")
    return full_history


def get_llm_context(history: List[Dict], max_turns: int = 8) -> List[Dict]:
    """Short context slice for the LLM only — not saved, not shown in full UI."""
    summaries = [m for m in history if m.get("is_summary")][-2:]
    real_msgs = [m for m in history if not m.get("is_summary")][-max_turns:]
    return summaries + real_msgs

# ── User Personalization ──────────────────────────────────────────────────────
STOPWORDS = {"what","is","are","the","and","how","does","about",
             "can","you","tell","me","explain","give","show","with"}

def update_persona(session_id: str, query: str, sources: List[str]) -> None:
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM personas WHERE session_id=?", (session_id,)).fetchone()
        topics   = json.loads(row["frequent_topics"]) if row else {}
        patterns = json.loads(row["query_patterns"])  if row else []
        srcs     = json.loads(row["sources_used"])    if row else []

        for word in query.lower().split():
            if len(word) > 4 and word not in STOPWORDS:
                topics[word] = topics.get(word, 0) + 1
        patterns = (patterns + [query])[-20:]
        for s in sources:
            if s not in srcs: srcs.append(s)

        conn.execute(
            """INSERT INTO personas (session_id,frequent_topics,query_patterns,sources_used,last_active)
               VALUES (?,?,?,?,?)
               ON CONFLICT(session_id) DO UPDATE SET
                   frequent_topics=excluded.frequent_topics,
                   query_patterns=excluded.query_patterns,
                   sources_used=excluded.sources_used,
                   last_active=excluded.last_active""",
            (session_id, json.dumps(topics), json.dumps(patterns),
             json.dumps(srcs), datetime.now().isoformat())
        )

def get_persona(session_id: str) -> Dict:
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM personas WHERE session_id=?", (session_id,)).fetchone()
    if not row: return {}
    return {
        "frequent_topics": json.loads(row["frequent_topics"]),
        "query_patterns":  json.loads(row["query_patterns"]),
        "sources_used":    json.loads(row["sources_used"]),
        "last_active":     row["last_active"],
    }

def update_global_persona(session_id: str, query: str, sources: List[str]) -> None:
    with _get_conn() as conn:
        row      = conn.execute("SELECT * FROM global_persona WHERE id=1").fetchone()
        sessions = json.loads(row["sessions_active"]) if row else []
        topics   = json.loads(row["frequent_topics"]) if row else {}
        patterns = json.loads(row["query_patterns"])  if row else []

        if session_id not in sessions:
            sessions.append(session_id)
        for word in query.lower().split():
            if len(word) > 4 and word not in STOPWORDS:
                topics[word] = topics.get(word, 0) + 1
        patterns = (patterns + [query])[-50:]

        conn.execute(
            """INSERT INTO global_persona (id,sessions_active,frequent_topics,query_patterns,last_active)
               VALUES (1,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET
                   sessions_active=excluded.sessions_active,
                   frequent_topics=excluded.frequent_topics,
                   query_patterns=excluded.query_patterns,
                   last_active=excluded.last_active""",
            (json.dumps(sessions), json.dumps(topics),
             json.dumps(patterns), datetime.now().isoformat())
        )

def get_cross_session_context(session_id: str) -> str:
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM global_persona WHERE id=1").fetchone()
    if not row: return ""
    topics   = json.loads(row["frequent_topics"])
    sessions = json.loads(row["sessions_active"])
    if not topics: return ""
    top_topics = sorted(topics.items(), key=lambda x: x[1], reverse=True)[:5]
    topic_list = ", ".join(t[0] for t in top_topics)
    return f"User has researched across {len(sessions)} session(s). Top interests: {topic_list}."