import streamlit as st
from datetime import datetime

from ingestion import process_and_store_pdf
from retrieval import query_documents, get_summary, run_forgetting_layer
from history import (save_chat_history, load_chat_history, list_sessions,
                     compress_history_if_needed, get_session_info,
                     update_persona, get_persona,
                     update_global_persona, get_cross_session_context,
                     delete_session)

st.set_page_config(page_title="RAGBook", page_icon="🔖", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

:root {
    --bg:        #060608;
    --s1:        #0d0d12;
    --s2:        #12121a;
    --border:    #1c1c28;
    --border2:   #252535;
    --text:      #e2e2f0;
    --muted:     #44445a;
    --muted2:    #666680;
    --acc:       #7c6fff;
    --acc2:      #ff6b6b;
    --acc3:      #00e5b0;
    --acc4:      #ffd166;
    --sans:      'Outfit', sans-serif;
    --mono:      'JetBrains Mono', monospace;
}

*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] { font-family: var(--sans); }

.stApp {
    background: var(--bg);
    background-image:
        radial-gradient(ellipse 70% 50% at -5% 100%, rgba(124,111,255,0.07) 0%, transparent 55%),
        radial-gradient(ellipse 50% 40% at 105% 0%, rgba(0,229,176,0.04) 0%, transparent 50%);
}

/* ─── TOPBAR ─────────────────────────────────────── */
.topbar {
    display: flex; align-items: center;
    justify-content: space-between;
    padding: 20px 0 16px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0;
}
.logo { display: flex; align-items: baseline; gap: 3px; }
.logo-rag {
    font-family: var(--sans); font-size: 1.6rem;
    font-weight: 800; letter-spacing: -1.5px;
    background: linear-gradient(135deg, #7c6fff, #b09fff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.logo-book {
    font-family: var(--sans); font-size: 1.6rem;
    font-weight: 800; letter-spacing: -1.5px; color: var(--text);
}
.logo-meta {
    font-family: var(--mono); font-size: 0.5rem;
    color: var(--muted); letter-spacing: 3px;
    text-transform: uppercase; margin-top: 3px;
}
.session-pill {
    display: flex; align-items: center; gap: 8px;
    background: var(--s1); border: 1px solid var(--border2);
    border-radius: 100px; padding: 6px 16px;
    font-family: var(--mono); font-size: 0.65rem;
    color: var(--text); letter-spacing: 0.5px;
}
.session-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--acc3);
    box-shadow: 0 0 8px var(--acc3);
    animation: pulse 2s infinite;
}
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }

/* ─── TABS ────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important; padding: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    font-family: var(--mono) !important;
    font-size: 0.62rem !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    padding: 14px 28px !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    transition: color 0.15s !important;
}
.stTabs [data-baseweb="tab"]:hover { color: var(--text) !important; }
.stTabs [aria-selected="true"] {
    color: var(--acc) !important;
    border-bottom-color: var(--acc) !important;
    background: transparent !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 28px !important; }

/* ─── CHAT MESSAGES ───────────────────────────────── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 4px 0 !important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: var(--s1) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px 12px 4px 12px !important;
    padding: 16px 20px !important;
    margin-left: 80px !important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background: var(--s2) !important;
    border: 1px solid var(--border) !important;
    border-left: 3px solid var(--acc) !important;
    border-radius: 4px 12px 12px 12px !important;
    padding: 16px 20px !important;
    margin-right: 80px !important;
}
[data-testid="stChatMessage"] [data-testid="chatAvatarIcon-user"],
[data-testid="stChatMessage"] [data-testid="chatAvatarIcon-assistant"] {
    display: none !important;
}

/* ─── BADGES ──────────────────────────────────────── */
.badge-rewrite {
    display: inline-flex; align-items: center; gap: 5px;
    font-family: var(--mono); font-size: 0.6rem;
    background: rgba(255,209,102,0.08); border: 1px solid rgba(255,209,102,0.2);
    color: var(--acc4); padding: 3px 10px; border-radius: 100px; margin: 5px 0 2px;
}
.badge-hop {
    display: inline-flex; align-items: center; gap: 5px;
    font-family: var(--mono); font-size: 0.58rem;
    background: rgba(0,229,176,0.06); border: 1px solid rgba(0,229,176,0.15);
    color: var(--acc3); padding: 3px 10px; border-radius: 100px; margin: 2px 4px 2px 0;
}
.badge-src {
    display: inline-flex; align-items: center; gap: 5px;
    font-family: var(--mono); font-size: 0.6rem;
    background: rgba(124,111,255,0.07); border: 1px solid rgba(124,111,255,0.2);
    color: var(--acc); padding: 3px 10px; border-radius: 100px; margin: 2px 4px 2px 0;
}
.badge-restored {
    display: inline-block;
    font-family: var(--mono); font-size: 0.55rem;
    background: rgba(0,229,176,0.06); border: 1px solid rgba(0,229,176,0.15);
    color: var(--acc3); padding: 3px 12px; border-radius: 100px;
    margin-bottom: 16px; letter-spacing: 1px;
}
.msg-ts {
    font-family: var(--mono); font-size: 0.52rem;
    color: var(--border2); margin-top: 8px;
}

/* ─── BUTTONS ─────────────────────────────────────── */
.stButton > button {
    background: var(--s2) !important; color: var(--muted2) !important;
    border: 1px solid var(--border2) !important; border-radius: 8px !important;
    font-family: var(--mono) !important; font-size: 0.68rem !important;
    letter-spacing: 0.5px !important; padding: 8px 16px !important;
    transition: all 0.15s !important;
}
.stButton > button:hover {
    background: var(--acc) !important; color: #fff !important;
    border-color: var(--acc) !important;
    box-shadow: 0 0 20px rgba(124,111,255,0.3) !important;
}

/* ─── INPUTS ──────────────────────────────────────── */
[data-testid="stTextInput"] input {
    background: var(--s1) !important; border: 1px solid var(--border2) !important;
    border-radius: 8px !important; color: var(--text) !important;
    font-family: var(--sans) !important; font-size: 0.85rem !important;
}
[data-testid="stTextInput"] input:focus { border-color: var(--acc) !important; }
[data-testid="stFileUploader"] {
    background: var(--s1) !important; border: 1px dashed var(--border2) !important;
    border-radius: 10px !important;
}
[data-testid="stChatInput"] textarea {
    background: var(--s1) !important; border: 1px solid var(--border2) !important;
    border-radius: 12px !important; color: var(--text) !important;
    font-family: var(--sans) !important; font-size: 0.9rem !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: var(--acc) !important;
    box-shadow: 0 0 0 3px rgba(124,111,255,0.1) !important;
}
[data-testid="stSelectbox"] > div > div {
    background: var(--s1) !important; border-color: var(--border2) !important;
    color: var(--text) !important; border-radius: 8px !important;
}

/* ─── SECTION LABELS ──────────────────────────────── */
.sec {
    font-family: var(--mono); font-size: 0.55rem;
    letter-spacing: 3px; text-transform: uppercase;
    color: var(--muted); margin-bottom: 18px;
    padding-bottom: 10px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; gap: 10px;
}
.sec::before {
    content: ''; width: 18px; height: 2px;
    background: var(--acc); display: inline-block;
}

/* ─── MEMORY CARDS ────────────────────────────────── */
.mem-card {
    background: var(--s1); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px 16px;
    display: flex; align-items: center; gap: 14px;
    margin-bottom: 8px; transition: border-color 0.15s;
}
.mem-card:hover { border-color: var(--border2); }
.mem-icon {
    width: 36px; height: 36px; border-radius: 8px;
    background: var(--s2); border: 1px solid var(--border);
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem; flex-shrink: 0;
}
.mem-name { font-family: var(--sans); font-size: 0.85rem; font-weight: 600; color: var(--text); }
.mem-desc { font-family: var(--mono); font-size: 0.6rem; color: var(--muted); margin-top: 2px; }
.mem-badge {
    margin-left: auto; font-family: var(--mono);
    font-size: 0.55rem; letter-spacing: 1px;
    background: rgba(0,229,176,0.08); border: 1px solid rgba(0,229,176,0.2);
    color: var(--acc3); padding: 3px 10px; border-radius: 100px;
}

/* ─── STAT CARDS ──────────────────────────────────── */
.stats { display: flex; gap: 12px; margin-bottom: 28px; }
.stat {
    flex: 1; background: var(--s1); border: 1px solid var(--border);
    border-radius: 12px; padding: 18px; text-align: center;
}
.stat-n {
    font-family: var(--sans); font-size: 2.2rem;
    font-weight: 800; letter-spacing: -2px;
    background: linear-gradient(135deg, var(--acc), #b09fff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    line-height: 1;
}
.stat-l {
    font-family: var(--mono); font-size: 0.52rem;
    letter-spacing: 2px; text-transform: uppercase;
    color: var(--muted); margin-top: 5px;
}

/* ─── TOPIC BARS ──────────────────────────────────── */
.topic-row {
    display: flex; align-items: center; gap: 12px;
    padding: 8px 0; border-bottom: 1px solid var(--border);
}
.topic-label { font-family: var(--sans); font-size: 0.82rem; color: var(--text); min-width: 120px; }
.topic-bar-wrap { flex: 1; height: 3px; background: var(--border); border-radius: 2px; }
.topic-bar { height: 100%; border-radius: 2px; background: linear-gradient(90deg, var(--acc), var(--acc3)); }
.topic-count { font-family: var(--mono); font-size: 0.6rem; color: var(--muted); min-width: 24px; text-align: right; }

/* ─── SESSION CARDS ───────────────────────────────── */
.sess-card {
    background: var(--s1); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px 18px;
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 8px; transition: border-color 0.15s;
}
.sess-card:hover { border-color: var(--acc); }
.sess-name { font-family: var(--sans); font-size: 0.9rem; font-weight: 600; color: var(--text); }
.sess-meta { font-family: var(--mono); font-size: 0.58rem; color: var(--muted); margin-top: 3px; }

/* ─── DOC ITEMS ───────────────────────────────────── */
.doc-item {
    background: var(--s1); border: 1px solid var(--border);
    border-radius: 8px; padding: 12px 16px;
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 6px;
}
.doc-name { font-family: var(--sans); font-size: 0.82rem; color: var(--text); }
.doc-strat {
    font-family: var(--mono); font-size: 0.58rem;
    background: rgba(124,111,255,0.08); border: 1px solid rgba(124,111,255,0.2);
    color: var(--acc); padding: 2px 9px; border-radius: 100px;
}

/* ─── WELCOME ─────────────────────────────────────── */
.hero { max-width: 600px; margin: 60px auto; text-align: center; padding: 0 20px; }
.hero-h {
    font-family: var(--sans); font-size: 3.8rem;
    font-weight: 800; letter-spacing: -3px; line-height: 1.05;
    color: var(--text); margin-bottom: 16px;
}
.hero-h .g {
    background: linear-gradient(135deg, #7c6fff, #00e5b0);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub {
    font-family: var(--mono); font-size: 0.72rem;
    color: var(--muted); line-height: 2; margin-bottom: 44px;
    letter-spacing: 0.5px;
}
.steps { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; text-align: left; }
.step-c {
    background: var(--s1); border: 1px solid var(--border);
    border-radius: 12px; padding: 18px; transition: border-color 0.15s;
}
.step-c:hover { border-color: var(--acc); }
.step-n { font-family: var(--mono); font-size: 0.55rem; color: var(--acc); letter-spacing: 2px; margin-bottom: 8px; }
.step-t { font-family: var(--sans); font-size: 0.82rem; color: var(--muted2); line-height: 1.5; }

hr { border-color: var(--border) !important; }
#MainMenu, footer, header { visibility: hidden; }
div[data-testid="stDecoration"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
def auto_strategy(filename: str) -> str:
    n = filename.lower()
    if any(k in n for k in ["paper","research","arxiv","journal","thesis","survey","study"]):
        return "semantic"
    if any(k in n for k in ["report","annual","policy","manual","spec","proposal","guide"]):
        return "structure"
    return "recursive"

# ── Session Init ──────────────────────────────────────────────────────────────
session_id = st.session_state.get("session_id", None)

# FIX: When session_id is set but chat_history is missing or empty,
# always restore from disk. This handles page refresh AND session load.
if session_id:
    history_key = f"chat_history_{session_id}"

    # Use per-session key so switching sessions loads the right history
    if history_key not in st.session_state:
        loaded = load_chat_history(session_id)
        st.session_state[history_key] = loaded if loaded else []
        if loaded:
            st.session_state["_history_just_restored"] = True

    # Always point chat_history at the current session's history
    st.session_state.chat_history = st.session_state[history_key]

# ── Topbar ────────────────────────────────────────────────────────────────────
if session_id:
    pill = f'<div class="session-pill"><div class="session-dot"></div>{session_id}</div>'
else:
    pill = '<div class="session-pill" style="color:var(--muted)">no session</div>'

st.markdown(f"""
<div class="topbar">
    <div>
        <div class="logo">
            <div class="logo-rag">RAG</div>
            <div class="logo-book">Book</div>
        </div>
        <div class="logo-meta">v2 &nbsp;·&nbsp; offline &nbsp;·&nbsp; local ai &nbsp;·&nbsp; hybrid search</div>
    </div>
    {pill}
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
t1, t2, t3, t4, t5, t6 = st.tabs(["💬  CHAT", "📁  DOCUMENTS", "🗂  SESSIONS", "🧠  MEMORY", "📊  PERFORMANCE", "🗄  DATABASE"])

# ══════════════════════════════
# CHAT TAB
# ══════════════════════════════
with t1:
    if not session_id:
        st.markdown("""
        <div class="hero">
            <div class="hero-h">Your docs.<br><span class="g">Answered.</span></div>
            <div class="hero-sub">
                hybrid search · bm25 + vector · query rewriting<br>
                multi-hop reasoning · grounded citations · memory compression<br>
                100% offline — no cloud · no api keys · your data stays yours
            </div>
            <div class="steps">
                <div class="step-c"><div class="step-n">01 ——</div><div class="step-t">Open SESSIONS tab → create a session</div></div>
                <div class="step-c"><div class="step-n">02 ——</div><div class="step-t">Open DOCUMENTS tab → upload your files</div></div>
                <div class="step-c"><div class="step-n">03 ——</div><div class="step-t">Click Ingest — chunking is automatic</div></div>
                <div class="step-c"><div class="step-n">04 ——</div><div class="step-t">Come back here and ask anything</div></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ── Doc count banner ─────────────────────────────────────────────────
        try:
            from ingestion import get_collection
            doc_count = get_collection(session_id).count()
        except Exception:
            doc_count = 0

        if doc_count == 0:
            st.markdown("""
            <div style="background:rgba(255,107,53,0.08);border:1px solid rgba(255,107,53,0.25);
                        border-radius:8px;padding:12px 16px;margin-bottom:16px;text-align:center;">
                <span style="color:#ff6b35;font-size:0.8rem;font-weight:600;">
                ⚠ No documents ingested yet
                </span>
                <span style="color:#666;font-size:0.78rem;">
                 — go to the <b>DOCUMENTS tab</b> to upload and ingest files first
                </span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="font-family:var(--mono);font-size:0.58rem;color:var(--muted);
                        margin-bottom:16px;padding-bottom:10px;border-bottom:1px solid var(--border);">
                ✓ {doc_count} chunks ready &nbsp;·&nbsp; session: {session_id}
            </div>
            """, unsafe_allow_html=True)

        # FIX: Show restored badge if history was loaded from disk
        if st.session_state.pop("_history_just_restored", False):
            msg_count = sum(1 for m in st.session_state.chat_history if not m.get("is_summary"))
            if msg_count > 0:
                st.markdown(
                    f'<div class="badge-restored">↩ {msg_count} messages restored from previous session</div>',
                    unsafe_allow_html=True
                )

        # ── Render chat history ──────────────────────────────────────────────
        for msg in st.session_state.chat_history:
            if msg.get("is_summary"):
                text = msg["content"].split("]: ")[-1] if "]: " in msg["content"] else msg["content"]
                st.info(f"🧠 **Memory Checkpoint** — {text}")
                continue

            with st.chat_message("user" if msg["role"] == "user" else "assistant"):
                st.write(msg["content"])
                extras = ""
                rq   = msg.get("rewritten_query", "")
                orig = msg.get("content", "")
                if rq and rq.strip().lower() != orig.strip().lower() and len(rq) > 5:
                    extras += f'<div><span class="badge-rewrite">⟳ {rq}</span></div>'
                for h in msg.get("hops", []):
                    extras += f'<span class="badge-hop">↪ {h}</span>'
                for s in msg.get("sources", []):
                    extras += f'<span class="badge-src">📄 {s}</span>'
                st.markdown(
                    f'<div style="margin-top:8px">{extras}</div>'
                    f'<div class="msg-ts">{msg.get("timestamp","")}</div>',
                    unsafe_allow_html=True
                )

        # ── Chat input ───────────────────────────────────────────────────────
        if prompt := st.chat_input("Ask anything about your documents..."):
            ts = datetime.now().strftime("%H:%M · %d %b %Y")

            # Add user message
            st.session_state.chat_history.append({
                "role": "user", "content": prompt, "timestamp": ts
            })
            with st.chat_message("user"):
                st.write(prompt)
                st.markdown(f'<div class="msg-ts">{ts}</div>', unsafe_allow_html=True)

            # Get cross-session context for system prompt (NOT for doc context)
            try:
                cross_ctx = get_cross_session_context(session_id)
            except Exception:
                cross_ctx = ""

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    result = query_documents(
                        prompt,
                        session_id,
                        st.session_state.chat_history[:-1],
                        cross_session_ctx=cross_ctx
                    )

                # ── Clean answer ─────────────────────────────────────────
                answer = result["answer"]
                st.write(answer)

                now  = datetime.now().strftime("%H:%M · %d %b %Y")
                rq   = result.get("rewritten_query", "")
                hops = result.get("hops", [])
                srcs = result.get("sources", [])

                extras = ""
                if rq and rq.strip().lower() != prompt.strip().lower() and len(rq) > 5:
                    extras += f'<div><span class="badge-rewrite">rewritten: {rq}</span></div>'
                for h in hops:
                    extras += f'<span class="badge-hop">{h}</span>'
                for s in srcs:
                    extras += f'<span class="badge-src">{s}</span>'
                st.markdown(
                    f'<div style="margin-top:8px">{extras}</div>'
                    f'<div class="msg-ts">{now}</div>',
                    unsafe_allow_html=True
                )

                # ── Debug expander — shows retrieval details ──────────────
                latency = result.get("latency_ms", 0)
                chunks_used = result.get("chunks_used", 0)
                with st.expander("Debug — retrieval details", expanded=False):
                    st.markdown(f"""
                    <div style="font-family:var(--mono);font-size:0.65rem;color:#888;line-height:2;">
                        <b style="color:#7c6fff">Latency:</b> {latency}ms &nbsp;|&nbsp;
                        <b style="color:#7c6fff">Chunks used:</b> {chunks_used} &nbsp;|&nbsp;
                        <b style="color:#7c6fff">Hops:</b> {len(hops)} &nbsp;|&nbsp;
                        <b style="color:#7c6fff">Query rewritten:</b> {'yes' if rq and rq.lower() != prompt.lower() else 'no'}
                    </div>
                    """, unsafe_allow_html=True)
                    if srcs:
                        st.markdown("**Sources retrieved:**")
                        for s in srcs:
                            st.markdown(f"- `{s}`")
                    # Show last 8 lines of queries.log
                    try:
                        with open("./logs/queries.log", encoding="utf-8") as f:
                            lines = f.readlines()[-8:]
                        st.markdown("**Last 8 log lines (queries.log):**")
                        st.code("".join(lines), language=None)
                    except Exception:
                        st.caption("No query log yet.")


            # Save assistant message
            st.session_state.chat_history.append({
                "role":            "assistant",
                "content":         result["answer"],
                "timestamp":       now,
                "sources":         srcs,
                "rewritten_query": rq,
                "hops":            hops,
            })

            # Update persona and compress/save history
            update_persona(session_id, prompt, srcs)
            try:
                update_global_persona(session_id, prompt, srcs)
            except Exception:
                pass  # global persona is optional — don't crash if missing

            st.session_state.chat_history = compress_history_if_needed(
                session_id, st.session_state.chat_history
            )

            # FIX: Save to BOTH per-session key AND disk
            st.session_state[f"chat_history_{session_id}"] = st.session_state.chat_history
            save_chat_history(session_id, st.session_state.chat_history)
            st.rerun()

# ══════════════════════════════
# DOCUMENTS TAB
# ══════════════════════════════
with t2:
    if not session_id:
        st.warning("⚠️ Create a session first in the SESSIONS tab.")
    else:
        from ingestion import get_collection
        try:
            doc_count = get_collection(session_id).count()
        except Exception:
            doc_count = 0

        if doc_count == 0:
            st.markdown("""
            <div style="background:rgba(255,107,53,0.08);border:1px solid rgba(255,107,53,0.25);
                        border-radius:8px;padding:14px 18px;margin-bottom:20px;">
                <span style="color:#ff6b35;font-family:var(--mono);font-size:0.75rem;font-weight:600;">
                ⚠ NO DOCUMENTS INGESTED YET
                </span>
                <div style="color:#888;font-size:0.78rem;margin-top:4px;">
                Upload a PDF or TXT file below, then click <b>Ingest</b>.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background:rgba(0,229,176,0.06);border:1px solid rgba(0,229,176,0.2);
                        border-radius:8px;padding:14px 18px;margin-bottom:20px;">
                <span style="color:#00e5b0;font-family:var(--mono);font-size:0.75rem;font-weight:600;">
                ✓ READY — {doc_count} CHUNKS INGESTED
                </span>
                <div style="color:#888;font-size:0.78rem;margin-top:4px;">
                Switch to the <b>CHAT tab</b> to ask questions. You can upload more below.
                </div>
            </div>
            """, unsafe_allow_html=True)

        col1, col2 = st.columns([3, 2], gap="large")
        with col1:
            st.markdown('<div class="sec">Upload Documents</div>', unsafe_allow_html=True)
            uploaded = st.file_uploader(
                "Files",
                type=["pdf", "txt", "docx", "pptx", "csv"],   # 5 types now
                accept_multiple_files=True,
                label_visibility="collapsed",
                help="Supported: PDF, TXT, Word (docx), PowerPoint (pptx), CSV"
            )
            if uploaded:
                for f in uploaded:
                    strat = auto_strategy(f.name)
                    ext   = f.name.rsplit(".", 1)[-1].upper()
                    st.markdown(f"""
                    <div class="doc-item">
                        <div class="doc-name">
                            <span style="font-size:0.7rem;background:rgba(124,111,255,0.1);
                                  border:1px solid rgba(124,111,255,0.2);border-radius:4px;
                                  padding:1px 6px;margin-right:8px;color:var(--acc);">{ext}</span>
                            {f.name}
                        </div>
                        <div class="doc-strat">{strat}</div>
                    </div>
                    """, unsafe_allow_html=True)
                st.caption("Chunking strategy auto-selected based on filename")
                st.markdown("")

                if st.button("Ingest All Documents", use_container_width=True):
                    files_to_process = []
                    for f in uploaded:
                        ingest_key = f"ingested_{session_id}_{f.name}"
                        if st.session_state.get(ingest_key):
                            st.info(f"Already ingested: {f.name}")
                        else:
                            files_to_process.append((f.name, f.read()))

                    if not files_to_process:
                        st.info("All uploaded files already ingested this session.")
                    else:
                        overall_progress = st.progress(0)
                        status_box       = st.empty()
                        detail_box       = st.empty()
                        all_ok           = True

                        for file_idx, (fname, fbytes) in enumerate(files_to_process):
                            strat      = auto_strategy(fname)
                            file_start = datetime.now()

                            # ── live progress callback ──────────────────────
                            def make_cb(fname, fbytes, file_idx, file_start, status_box, detail_box, overall_progress, files_to_process):
                                def progress_cb(done, total, stage):
                                    elapsed = (datetime.now() - file_start).seconds
                                    pct     = done / max(total, 1)
                                    approx_tokens = len(fbytes) // 16  # rough estimate during processing
                                    stage_labels = {
                                        "extracting": "Extracting text...",
                                        "chunking":   f"Chunking pages... {done}/{total}",
                                        "embedding":  f"Embedding chunks... {done}/{total}",
                                        "storing":    f"Storing in ChromaDB... {done}/{total}",
                                    }
                                    label = stage_labels.get(stage, stage)
                                    status_box.markdown(f"""
                                    <div style="background:rgba(124,111,255,0.06);border:1px solid rgba(124,111,255,0.2);
                                                border-radius:8px;padding:12px 16px;font-family:var(--mono);">
                                        <div style="color:#7c6fff;font-size:0.75rem;font-weight:600;">
                                            Processing {fname}
                                        </div>
                                        <div style="color:#aaa;font-size:0.68rem;margin-top:4px;">
                                            {label} &nbsp;·&nbsp; {elapsed}s elapsed
                                        </div>
                                    </div>
                                    """, unsafe_allow_html=True)
                                    overall_progress.progress(
                                        (file_idx + pct) / len(files_to_process)
                                    )
                                return progress_cb

                            cb = make_cb(fname, fbytes, file_idx, file_start, status_box, detail_box, overall_progress, files_to_process)

                            status_box.markdown(f"""
                            <div style="background:rgba(124,111,255,0.06);border:1px solid rgba(124,111,255,0.2);
                                        border-radius:8px;padding:12px 16px;font-family:var(--mono);">
                                <div style="color:#7c6fff;font-size:0.75rem;font-weight:600;">Starting {fname}...</div>
                            </div>""", unsafe_allow_html=True)

                            result  = process_and_store_pdf(fbytes, fname, session_id,
                                                            strategy=strat, progress_cb=cb)
                            elapsed = (datetime.now() - file_start).seconds

                            if "[OK]" in result or "text chunks" in result:
                                # Parse metrics from result string for display
                                chunks_n = "?"
                                tokens_n = "?"
                                import re as _re
                                m = _re.search(r'(\d+) chunks', result)
                                if m: chunks_n = m.group(1)
                                m = _re.search(r'~(\d+) tokens', result)
                                if m: tokens_n = m.group(1)

                                status_box.markdown(f"""
                                <div style="background:rgba(0,229,176,0.06);border:1px solid rgba(0,229,176,0.2);
                                            border-radius:8px;padding:12px 16px;font-family:var(--mono);">
                                    <div style="color:#00e5b0;font-size:0.75rem;font-weight:600;">
                                        Done: {fname}
                                    </div>
                                    <div style="color:#aaa;font-size:0.65rem;margin-top:6px;display:flex;gap:16px;">
                                        <span>Chunks: <b style="color:#e2e2f0">{chunks_n}</b></span>
                                        <span>Tokens: <b style="color:#e2e2f0">~{tokens_n}</b></span>
                                        <span>Time: <b style="color:#e2e2f0">{elapsed}s</b></span>
                                        <span>Strategy: <b style="color:#e2e2f0">{strat}</b></span>
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                                st.session_state[f"ingested_{session_id}_{fname}"] = True
                            else:
                                status_box.error(f"{fname}: {result}")
                                all_ok = False

                            overall_progress.progress((file_idx + 1) / len(files_to_process))

                        if all_ok:
                            try:
                                new_count = get_collection(session_id).count()
                            except Exception:
                                new_count = "?"
                            detail_box.markdown(f"""
                            <div style="background:rgba(0,229,176,0.08);border:1px solid rgba(0,229,176,0.25);
                                        border-radius:8px;padding:14px 18px;margin-top:12px;">
                                <span style="color:#00e5b0;font-size:0.95rem;font-weight:700;">
                                Ingestion complete — {new_count} total chunks ready
                                </span>
                                <div style="color:#aaa;font-size:0.78rem;margin-top:6px;">
                                Refreshing... Switch to the CHAT tab to start asking questions.
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            # FIX: rerun so CHAT tab immediately shows correct chunk count
                            # Without this, CHAT tab still shows "No documents ingested"
                            # even though ingestion succeeded — because doc_count was
                            # cached at 0 when the page first loaded this render cycle.
                            import time as _time
                            _time.sleep(1)   # brief pause so user sees the success message
                            st.rerun()

        with col2:
            st.markdown('<div class="sec">Actions</div>', unsafe_allow_html=True)
            if st.button("≡  Summarize All Docs", use_container_width=True):
                with st.spinner("Summarizing..."):
                    summary = get_summary(session_id)
                if "chat_history" not in st.session_state:
                    st.session_state.chat_history = []
                entry = {
                    "role": "assistant", "content": summary,
                    "timestamp": datetime.now().strftime("%H:%M · %d %b %Y"),
                    "sources": [], "rewritten_query": "", "hops": []
                }
                st.session_state.chat_history.append(entry)
                st.session_state[f"chat_history_{session_id}"] = st.session_state.chat_history
                save_chat_history(session_id, st.session_state.chat_history)
                st.success("Summary added to chat ✓")
            st.markdown("")
            if st.button("🗑  Forget Stale Chunks", use_container_width=True):
                st.info(run_forgetting_layer(session_id))
            if st.button("✕  Clear Chat History", use_container_width=True):
                st.session_state.chat_history = []
                st.session_state[f"chat_history_{session_id}"] = []
                save_chat_history(session_id, [])
                st.success("Cleared!")
            st.markdown("")
            st.markdown('<div class="sec">Logs</div>', unsafe_allow_html=True)
            if st.button("↳  View Recent Logs", use_container_width=True):
                try:
                    with open("./logs/ragbook.log") as f:
                        st.code("".join(f.readlines()[-15:]), language=None)
                except Exception:
                    st.caption("No logs yet.")

# ══════════════════════════════
# SESSIONS TAB
# ══════════════════════════════
with t3:
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown('<div class="sec">New Session</div>', unsafe_allow_html=True)
        sname = st.text_input(
            "Session Name",
            placeholder="e.g. Research-2026, Thesis-Ch1...",
            label_visibility="collapsed"
        )
        if st.button("＋  Create Session", use_container_width=True):
            if sname.strip():
                new_id = sname.strip()
                st.session_state.session_id   = new_id
                # Start fresh history for new session
                st.session_state[f"chat_history_{new_id}"] = []
                st.session_state.chat_history  = []
                st.success(f"✓ Session '{new_id}' created!")
                st.rerun()
            else:
                st.warning("Enter a name first.")

    with col2:
        st.markdown('<div class="sec">Existing Sessions</div>', unsafe_allow_html=True)
        sessions = list_sessions()
        if sessions:
            for s in sessions[:10]:
                info  = get_session_info(s)
                turns = info.get("turn_count", 0)
                date  = info.get("last_active", "")[:10]
                c1, c2, c3 = st.columns([4, 1, 1])
                with c1:
                    active = "🟢 " if s == session_id else ""
                    st.markdown(f"""
                    <div class="sess-card">
                        <div>
                            <div class="sess-name">{active}{s}</div>
                            <div class="sess-meta">{turns} turns · {date}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                with c2:
                    st.markdown("<div style='margin-top:8px'></div>", unsafe_allow_html=True)
                    if st.button("Load", key=f"l_{s}", use_container_width=True):
                        st.session_state.session_id = s
                        loaded = load_chat_history(s)
                        st.session_state[f"chat_history_{s}"] = loaded if loaded else []
                        st.session_state.chat_history = st.session_state[f"chat_history_{s}"]
                        st.session_state["_history_just_restored"] = bool(loaded)
                        st.rerun()
                with c3:
                    st.markdown("<div style='margin-top:8px'></div>", unsafe_allow_html=True)
                    if st.button("Del", key=f"d_{s}", use_container_width=True):
                        if s == session_id:
                            st.session_state.session_id = None
                            st.session_state.chat_history = []
                        delete_session(s)
                        st.rerun()
        else:
            st.caption("No sessions yet — create one!")

# ══════════════════════════════
# MEMORY TAB
# ══════════════════════════════
with t4:
    if not session_id:
        st.warning("⚠️ Create a session first.")
    else:
        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown('<div class="sec">Memory Stack</div>', unsafe_allow_html=True)
            history = st.session_state.get("chat_history", load_chat_history(session_id))
            u_turns = sum(1 for m in history if m["role"] == "user")
            summs   = sum(1 for m in history if m.get("is_summary"))

            st.markdown(f"""
            <div class="stats">
                <div class="stat"><div class="stat-n">{u_turns}</div><div class="stat-l">Turns</div></div>
                <div class="stat"><div class="stat-n">{summs}</div><div class="stat-l">Checkpoints</div></div>
                <div class="stat"><div class="stat-n">{len(history)}</div><div class="stat-l">Messages</div></div>
            </div>
            """, unsafe_allow_html=True)

            layers = [
                ("📦", "Raw Knowledge Layer",   "Immutable PDFs · versioned in ./raw_docs"),
                ("🔧", "Processed Chunks",      "ChromaDB · rich metadata · entity extraction"),
                ("⚡", "Embedding Layer",       "nomic-embed-text · dense vector representations"),
                ("🔍", "RAG Working Memory",    "Hybrid BM25 + vector · top-k retrieval"),
                ("⚡", "Short-Term Memory",     "Auto-compress every 5 turns"),
                ("💬", "Conversational Memory", f"{u_turns} turns · timestamps on everything"),
                ("👤", "User Personalization",  "Topic & query pattern memory per session"),
                ("🌐", "Cross-Session Memory",  "Global profile across all sessions"),
                ("🗑", "Forgetting Layer",      "30-day stale chunk pruning + duplicate removal"),
            ]
            for icon, name, desc in layers:
                st.markdown(f"""
                <div class="mem-card">
                    <div class="mem-icon">{icon}</div>
                    <div>
                        <div class="mem-name">{name}</div>
                        <div class="mem-desc">{desc}</div>
                    </div>
                    <div class="mem-badge">ACTIVE</div>
                </div>
                """, unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="sec">User Interests</div>', unsafe_allow_html=True)
            persona = get_persona(session_id)
            if persona:
                topics = persona.get("frequent_topics", {})
                top8   = sorted(topics.items(), key=lambda x: x[1], reverse=True)[:8]
                if top8:
                    max_v = top8[0][1] if top8 else 1
                    for k, v in top8:
                        pct = int((v / max_v) * 100)
                        st.markdown(f"""
                        <div class="topic-row">
                            <div class="topic-label">{k}</div>
                            <div class="topic-bar-wrap"><div class="topic-bar" style="width:{pct}%"></div></div>
                            <div class="topic-count">{v}x</div>
                        </div>
                        """, unsafe_allow_html=True)
                    st.markdown("<br>", unsafe_allow_html=True)
                queries = persona.get("query_patterns", [])[-5:]
                if queries:
                    st.markdown('<div class="sec">Recent Queries</div>', unsafe_allow_html=True)
                    for q in reversed(queries):
                        st.markdown(
                            f'<div class="mem-desc" style="padding:8px 0;border-bottom:1px solid var(--border)">↳ {q}</div>',
                            unsafe_allow_html=True
                        )
            else:
                st.caption("No interests tracked yet — start chatting!")

# ══════════════════════════════
# PERFORMANCE TAB
# ══════════════════════════════
with t5:
    st.markdown('<div class="sec">Performance Dashboard</div>', unsafe_allow_html=True)

    # ── Parse queries.log for real metrics ───────────────────────────────────
    import re as _re

    latencies, scores_all, hops_all, answer_lens = [], [], [], []
    query_rows = []

    try:
        with open("./logs/queries.log", encoding="utf-8") as f:
            lines = f.readlines()

        for line in lines:
            # QUERY_OUT | latency=79709ms | hops=1 | chunks=3 | scores=[1.0, 0.5] | answer_len=50
            if "QUERY_OUT" in line:
                lat = _re.search(r"latency=(\d+)ms", line)
                hop = _re.search(r"hops=(\d+)", line)
                sc  = _re.search(r"scores=\[([^\]]+)\]", line)
                al  = _re.search(r"answer_len=(\d+)", line)
                ts  = _re.search(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", line)

                lat_v = int(lat.group(1))   if lat else 0
                hop_v = int(hop.group(1))   if hop else 0
                sc_v  = [float(x) for x in sc.group(1).split(",")] if sc else []
                al_v  = int(al.group(1))    if al else 0
                ts_v  = ts.group(1)[:16]    if ts else ""

                latencies.append(lat_v)
                hops_all.append(hop_v)
                answer_lens.append(al_v)
                if sc_v: scores_all.append(max(sc_v))

                query_rows.append({
                    "time":    ts_v,
                    "latency": lat_v,
                    "hops":    hop_v,
                    "top_score": round(max(sc_v), 3) if sc_v else 0,
                    "answer_len": al_v,
                })
    except FileNotFoundError:
        pass

    has_data = len(latencies) > 0

    # ── Summary stat cards ────────────────────────────────────────────────────
    if has_data:
        avg_lat  = int(sum(latencies) / len(latencies))
        max_lat  = max(latencies)
        min_lat  = min(latencies)
        avg_sc   = round(sum(scores_all) / len(scores_all), 3) if scores_all else 0
        total_q  = len(latencies)
        avg_ans  = int(sum(answer_lens) / len(answer_lens))

        st.markdown(f"""
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:28px;">
            <div class="stat" style="text-align:center;">
                <div class="stat-n">{total_q}</div>
                <div class="stat-l">Total Queries</div>
            </div>
            <div class="stat" style="text-align:center;">
                <div class="stat-n" style="font-size:1.6rem;">{avg_lat//1000}s</div>
                <div class="stat-l">Avg Latency</div>
            </div>
            <div class="stat" style="text-align:center;">
                <div class="stat-n" style="font-size:1.6rem;">{avg_sc}</div>
                <div class="stat-l">Avg Top Score</div>
            </div>
        </div>
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:28px;">
            <div class="stat" style="text-align:center;">
                <div class="stat-n" style="font-size:1.6rem;">{min_lat//1000}s</div>
                <div class="stat-l">Best Latency</div>
            </div>
            <div class="stat" style="text-align:center;">
                <div class="stat-n" style="font-size:1.6rem;">{max_lat//1000}s</div>
                <div class="stat-l">Worst Latency</div>
            </div>
            <div class="stat" style="text-align:center;">
                <div class="stat-n" style="font-size:1.6rem;">{avg_ans}</div>
                <div class="stat-l">Avg Answer (chars)</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2, gap="large")

        # ── Latency bar chart (ASCII-style in HTML) ───────────────────────────
        with col1:
            st.markdown('<div class="sec">Latency Per Query</div>', unsafe_allow_html=True)
            max_l = max(latencies) if latencies else 1
            bars  = ""
            for i, (row, lat) in enumerate(zip(query_rows, latencies)):
                pct   = int((lat / max_l) * 100)
                color = "#ff6b6b" if lat > 60000 else "#ffd166" if lat > 30000 else "#00e5b0"
                bars += f"""
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                    <div style="font-family:var(--mono);font-size:0.58rem;color:var(--muted);min-width:16px;">Q{i+1}</div>
                    <div style="flex:1;height:10px;background:var(--border);border-radius:4px;">
                        <div style="width:{pct}%;height:100%;background:{color};border-radius:4px;"></div>
                    </div>
                    <div style="font-family:var(--mono);font-size:0.6rem;color:{color};min-width:40px;">{lat//1000}s</div>
                </div>"""
            st.markdown(f'<div>{bars}</div>', unsafe_allow_html=True)
            st.markdown("""
            <div style="font-family:var(--mono);font-size:0.55rem;color:var(--muted);margin-top:8px;">
                green &lt;30s &nbsp;·&nbsp; yellow 30-60s &nbsp;·&nbsp; red &gt;60s
            </div>""", unsafe_allow_html=True)

        # ── Retrieval quality scores ──────────────────────────────────────────
        with col2:
            st.markdown('<div class="sec">Retrieval Quality (Top Score)</div>', unsafe_allow_html=True)
            max_s = max(scores_all) if scores_all else 1
            for i, (row, sc) in enumerate(zip(query_rows, scores_all)):
                pct   = int((sc / max_s) * 100)
                color = "#00e5b0" if sc > 0.8 else "#ffd166" if sc > 0.5 else "#ff6b6b"
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                    <div style="font-family:var(--mono);font-size:0.58rem;color:var(--muted);min-width:16px;">Q{i+1}</div>
                    <div style="flex:1;height:10px;background:var(--border);border-radius:4px;">
                        <div style="width:{pct}%;height:100%;background:{color};border-radius:4px;"></div>
                    </div>
                    <div style="font-family:var(--mono);font-size:0.6rem;color:{color};min-width:40px;">{sc:.3f}</div>
                </div>""", unsafe_allow_html=True)
            st.markdown("""
            <div style="font-family:var(--mono);font-size:0.55rem;color:var(--muted);margin-top:8px;">
                green &gt;0.8 (good) &nbsp;·&nbsp; yellow 0.5-0.8 (ok) &nbsp;·&nbsp; red &lt;0.5 (weak)
            </div>""", unsafe_allow_html=True)

        # ── Query history table ───────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="sec">Query Log</div>', unsafe_allow_html=True)
        header = """
        <div style="display:grid;grid-template-columns:140px 1fr 70px 70px 80px;
                    gap:8px;padding:8px 12px;
                    font-family:var(--mono);font-size:0.58rem;
                    color:var(--muted);border-bottom:1px solid var(--border);
                    text-transform:uppercase;letter-spacing:1px;">
            <div>Time</div><div>Query</div><div>Latency</div><div>Score</div><div>Ans Len</div>
        </div>"""
        rows_html = ""

        # Try to get query text from queries.log
        query_texts = []
        try:
            with open("./logs/queries.log", encoding="utf-8") as f:
                for line in f.readlines():
                    if "QUERY_IN" in line:
                        m = _re.search(r"'(.+)'$", line.strip())
                        if m:
                            query_texts.append(m.group(1)[:50])
        except Exception:
            pass

        for i, row in enumerate(query_rows[-15:]):  # last 15 queries
            lat_color = "#ff6b6b" if row["latency"] > 60000 else "#ffd166" if row["latency"] > 30000 else "#00e5b0"
            sc_color  = "#00e5b0" if row["top_score"] > 0.8 else "#ffd166" if row["top_score"] > 0.5 else "#ff6b6b"
            q_text    = query_texts[i] if i < len(query_texts) else "—"
            rows_html += f"""
            <div style="display:grid;grid-template-columns:140px 1fr 70px 70px 80px;
                        gap:8px;padding:8px 12px;
                        font-family:var(--mono);font-size:0.6rem;
                        border-bottom:1px solid var(--border);
                        color:var(--muted2);">
                <div>{row['time']}</div>
                <div style="color:var(--text);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
                     title="{q_text}">{q_text}</div>
                <div style="color:{lat_color};">{row['latency']//1000}s</div>
                <div style="color:{sc_color};">{row['top_score']}</div>
                <div>{row['answer_len']}</div>
            </div>"""

        st.markdown(
            f'<div style="background:var(--s1);border:1px solid var(--border);border-radius:10px;overflow:hidden;">'
            f'{header}{rows_html}</div>',
            unsafe_allow_html=True
        )

        # ── Hardware & System info ────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="sec">System Info</div>', unsafe_allow_html=True)

        try:
            import psutil
            ram_total = round(psutil.virtual_memory().total / (1024**3), 1)
            ram_used  = round(psutil.virtual_memory().used  / (1024**3), 1)
            ram_pct   = psutil.virtual_memory().percent
            cpu_pct   = psutil.cpu_percent(interval=0.3)
            ram_color = "#ff6b6b" if ram_pct > 85 else "#ffd166" if ram_pct > 65 else "#00e5b0"
            cpu_color = "#ff6b6b" if cpu_pct > 85 else "#ffd166" if cpu_pct > 65 else "#00e5b0"
            sys_html  = f"""
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
                <div class="stat">
                    <div style="font-family:var(--mono);font-size:0.58rem;color:var(--muted);margin-bottom:10px;letter-spacing:2px;">RAM USAGE</div>
                    <div style="height:6px;background:var(--border);border-radius:3px;margin-bottom:8px;">
                        <div style="width:{ram_pct}%;height:100%;background:{ram_color};border-radius:3px;"></div>
                    </div>
                    <div style="font-family:var(--mono);font-size:0.7rem;color:{ram_color};">
                        {ram_used} GB / {ram_total} GB &nbsp;({ram_pct}%)
                    </div>
                </div>
                <div class="stat">
                    <div style="font-family:var(--mono);font-size:0.58rem;color:var(--muted);margin-bottom:10px;letter-spacing:2px;">CPU USAGE</div>
                    <div style="height:6px;background:var(--border);border-radius:3px;margin-bottom:8px;">
                        <div style="width:{cpu_pct}%;height:100%;background:{cpu_color};border-radius:3px;"></div>
                    </div>
                    <div style="font-family:var(--mono);font-size:0.7rem;color:{cpu_color};">{cpu_pct}%</div>
                </div>
            </div>"""
        except ImportError:
            sys_html = """
            <div style="font-family:var(--mono);font-size:0.7rem;color:var(--muted);padding:12px;">
                Install psutil for live system stats: <b>pip install psutil</b>
            </div>"""

        st.markdown(sys_html, unsafe_allow_html=True)

        # ── Performance log tail ──────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="sec">Pipeline Stage Timings</div>', unsafe_allow_html=True)
        try:
            with open("./logs/performance.log", encoding="utf-8") as f:
                perf_lines = f.readlines()[-20:]
            st.code("".join(perf_lines), language=None)
        except FileNotFoundError:
            st.caption("No performance log yet — run a query first.")

        if st.button("Refresh Dashboard", use_container_width=False):
            st.rerun()

    else:
        st.markdown("""
        <div style="text-align:center;padding:60px 20px;">
            <div style="font-family:var(--sans);font-size:2rem;font-weight:700;
                        color:var(--muted);margin-bottom:12px;">No data yet</div>
            <div style="font-family:var(--mono);font-size:0.7rem;color:var(--muted);">
                Run some queries in the CHAT tab first,<br>then come back here to see performance metrics.
            </div>
        </div>
        """, unsafe_allow_html=True)
# ══════════════════════════════
# DATABASE VIEWER TAB (t6)
# ══════════════════════════════
with t6:
    st.markdown('<div class="sec">🗄 Database Viewer</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-family:var(--mono);font-size:0.62rem;color:var(--muted);
                margin-bottom:16px;line-height:1.8;">
        Live view of <b>ragbook.db</b> — all 6 tables below.
        No extra tools needed. Refresh to see latest data.
    </div>""", unsafe_allow_html=True)

    import sqlite3 as _sq3
    _DB = "./ragbook.db"

    def _run(sql, params=()):
        try:
            con = _sq3.connect(_DB); con.row_factory = _sq3.Row
            rows = con.execute(sql, params).fetchall(); con.close()
            return [dict(r) for r in rows]
        except Exception as e:
            return []

    db_view = st.radio("Table", ["🗂 Sessions","💬 Messages","🔍 Traces",
                                  "⏱ Trace Stages","🧠 Personas","🌐 Global Persona"],
                        horizontal=True, label_visibility="collapsed")

    st.markdown("---")

    # ── SESSIONS ─────────────────────────────────────────────────────────────
    if db_view == "🗂 Sessions":
        rows = _run("SELECT session_id, created_at, last_active, turn_count FROM sessions ORDER BY last_active DESC")
        if rows:
            hdr = '<div style="display:grid;grid-template-columns:2fr 1.2fr 1.2fr 0.6fr;gap:8px;padding:8px 12px;font-family:var(--mono);font-size:0.58rem;color:var(--muted);letter-spacing:1px;border-bottom:1px solid var(--border);">'\
                  '<div>SESSION ID</div><div>CREATED</div><div>LAST ACTIVE</div><div>TURNS</div></div>'
            body = ""
            for r in rows:
                active_dot = "🟢 " if r["session_id"] == session_id else ""
                body += f"""<div style="display:grid;grid-template-columns:2fr 1.2fr 1.2fr 0.6fr;gap:8px;
                            padding:8px 12px;font-family:var(--mono);font-size:0.65rem;
                            border-bottom:1px solid var(--border);color:var(--text);">
                            <div>{active_dot}{r['session_id']}</div>
                            <div style="color:var(--muted2);">{str(r['created_at'] or '')[:16]}</div>
                            <div style="color:var(--muted2);">{str(r['last_active'] or '')[:16]}</div>
                            <div style="color:#7c6fff;">{r['turn_count']}</div></div>"""
            st.markdown(f'<div style="background:var(--s1);border:1px solid var(--border);border-radius:10px;overflow:hidden;">{hdr}{body}</div>', unsafe_allow_html=True)
            st.caption(f"{len(rows)} session(s) in database")
        else:
            st.caption("No sessions yet.")

    # ── MESSAGES ─────────────────────────────────────────────────────────────
    elif db_view == "💬 Messages":
        sessions_list = _run("SELECT session_id FROM sessions ORDER BY last_active DESC")
        sess_ids = [r["session_id"] for r in sessions_list]
        if sess_ids:
            chosen = st.selectbox("Filter by session", ["(all)"] + sess_ids)
            if chosen == "(all)":
                rows = _run("SELECT * FROM messages ORDER BY id DESC LIMIT 100")
            else:
                rows = _run("SELECT * FROM messages WHERE session_id=? ORDER BY id ASC", (chosen,))
            if rows:
                for r in rows:
                    role = r.get("role","user")
                    col  = {"user":"#7c6fff","assistant":"#00e5b0","system":"#ffd166"}.get(role,"#888")
                    is_sum = r.get("is_summary",0)
                    label  = "🧠 SUMMARY" if is_sum else role.upper()
                    preview= str(r.get("content",""))[:200]
                    ts     = str(r.get("created_at",""))[:16]
                    try:
                        meta = json.loads(r.get("metadata") or "{}")
                        srcs = meta.get("sources",[])
                        src_txt = ", ".join(srcs[:2]) if srcs else "—"
                    except Exception:
                        src_txt = "—"
                    st.markdown(f"""<div style="background:var(--s1);border:1px solid var(--border);
                        border-left:3px solid {col};border-radius:8px;padding:10px 14px;
                        margin-bottom:8px;font-family:var(--mono);font-size:0.65rem;">
                        <div style="color:{col};font-size:0.6rem;letter-spacing:1px;margin-bottom:4px;">
                            {label} &nbsp;·&nbsp; <span style="color:var(--muted)">{ts}</span>
                            &nbsp;·&nbsp; <span style="color:var(--muted)">src: {src_txt}</span>
                        </div>
                        <div style="color:var(--text);line-height:1.5;">{preview}</div>
                    </div>""", unsafe_allow_html=True)
                st.caption(f"{len(rows)} message(s)")
            else:
                st.caption("No messages found.")
        else:
            st.caption("No sessions in database.")

    # ── TRACES ───────────────────────────────────────────────────────────────
    elif db_view == "🔍 Traces":
        rows = _run("""SELECT trace_id, session_id, timestamp_start, total_latency_ms,
                              raw_query, rewritten_query, rewrite_triggered,
                              final_top_k, rerank_scores,
                              output_tokens_generated, tokens_per_second,
                              grounded_sentences_ratio, confidence_score,
                              hallucination_risk, hallucination_risk_score,
                              retrieval_success, top_source_documents,
                              cpu_usage_pct, ram_usage_pct,
                              embedding_latency_ms, retrieval_latency_ms,
                              reranking_latency_ms, context_assembly_latency_ms,
                              llm_generation_latency_ms, query_rewrite_latency_ms,
                              context_token_budget, context_tokens_used,
                              context_truncation_applied, prompt_total_tokens,
                              claims_extracted, claims_supported, claims_unsupported,
                              fallback_response_triggered, citations_detected,
                              answer_sentences_count, score_gap_top1_top2, score_std_dev,
                              candidate_chunks_count, unique_documents_retrieved,
                              duplicate_chunks_removed, embedding_dimension, embedding_norm,
                              embedding_cache_hit, model_used, embedding_model_version,
                              conversation_turn_number, session_memory_entries_used,
                              past_queries_retrieved, system_version
                       FROM traces ORDER BY timestamp_start DESC LIMIT 50""")
        if rows:
            st.caption(f"{len(rows)} trace(s) — most recent first")
            for r in rows:
                risk_col = {"high":"#ff6b6b","medium":"#ffd166","low":"#00e5b0"}.get(
                    str(r.get("hallucination_risk","low")), "#888")
                lat  = r.get("total_latency_ms",0) or 0
                q    = str(r.get("raw_query",""))[:70]
                rw   = str(r.get("rewritten_query",""))[:60]
                ts   = str(r.get("timestamp_start",""))[:16]
                with st.expander(f"🔍 {ts}  ·  {lat//1000}s  ·  {q}"):
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.markdown(f"""<div class="stat">
                        <div style="font-family:var(--mono);font-size:0.55rem;color:var(--muted);letter-spacing:2px;">LATENCY</div>
                        <div style="font-size:1.4rem;font-weight:700;color:#7c6fff;">{lat//1000}s</div>
                        <div style="font-family:var(--mono);font-size:0.58rem;color:var(--muted2);">{lat}ms total</div>
                        </div>""", unsafe_allow_html=True)
                    with c2:
                        gr = r.get("grounded_sentences_ratio",0) or 0
                        st.markdown(f"""<div class="stat">
                        <div style="font-family:var(--mono);font-size:0.55rem;color:var(--muted);letter-spacing:2px;">GROUNDED</div>
                        <div style="font-size:1.4rem;font-weight:700;color:#00e5b0;">{round(gr*100)}%</div>
                        <div style="font-family:var(--mono);font-size:0.58rem;color:var(--muted2);">{r.get('citations_detected',0)} citations</div>
                        </div>""", unsafe_allow_html=True)
                    with c3:
                        st.markdown(f"""<div class="stat">
                        <div style="font-family:var(--mono);font-size:0.55rem;color:var(--muted);letter-spacing:2px;">HALLUC RISK</div>
                        <div style="font-size:1.4rem;font-weight:700;color:{risk_col};">{str(r.get("hallucination_risk","low")).upper()}</div>
                        <div style="font-family:var(--mono);font-size:0.58rem;color:var(--muted2);">score {round((r.get('hallucination_risk_score') or 0),2)}</div>
                        </div>""", unsafe_allow_html=True)

                    st.markdown("**Query**")
                    st.markdown(f"""<div style="font-family:var(--mono);font-size:0.65rem;
                        background:var(--s1);border:1px solid var(--border);border-radius:6px;
                        padding:8px 12px;margin-bottom:8px;">
                        <b>Raw:</b> {q}<br>
                        <b>Rewritten:</b> {rw} &nbsp;
                        <span style="color:{'#00e5b0' if r.get('rewrite_triggered') else '#888'};">
                        ({'rewritten' if r.get('rewrite_triggered') else 'unchanged'})</span>
                    </div>""", unsafe_allow_html=True)

                    st.markdown("**Pipeline Stage Latencies**")
                    stages = {
                        "Rewrite":   r.get("query_rewrite_latency_ms") or 0,
                        "Embed":     r.get("embedding_latency_ms") or 0,
                        "Retrieve":  r.get("retrieval_latency_ms") or 0,
                        "Rerank":    r.get("reranking_latency_ms") or 0,
                        "Context":   r.get("context_assembly_latency_ms") or 0,
                        "LLM Gen":   r.get("llm_generation_latency_ms") or 0,
                    }
                    total_ms = max(sum(stages.values()), 1)
                    bars = ""
                    for sname, sms in stages.items():
                        pct = max(1, int(sms/total_ms*100))
                        col = "#ff6b6b" if sname=="LLM Gen" else "#7c6fff" if sname in ("Retrieve","Rerank") else "#00e5b0"
                        bars += f"""<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;font-family:var(--mono);font-size:0.6rem;">
                            <div style="width:60px;color:var(--muted);text-align:right;">{sname}</div>
                            <div style="flex:1;background:var(--border);border-radius:3px;height:8px;">
                                <div style="width:{pct}%;height:100%;background:{col};border-radius:3px;"></div></div>
                            <div style="width:55px;color:{col};">{sms}ms</div></div>"""
                    st.markdown(bars, unsafe_allow_html=True)

                    st.markdown("**Retrieval & Chunks**")
                    scores_raw = r.get("rerank_scores","[]") or "[]"
                    try: scores = json.loads(scores_raw)
                    except: scores = []
                    srcs_raw = r.get("top_source_documents","[]") or "[]"
                    try: srcs = json.loads(srcs_raw)
                    except: srcs = []
                    st.markdown(f"""<div style="font-family:var(--mono);font-size:0.63rem;
                        background:var(--s1);border:1px solid var(--border);border-radius:6px;
                        padding:8px 12px;line-height:2;">
                        <b>Chunks kept:</b> {r.get('final_top_k',0)} &nbsp;·&nbsp;
                        <b>Candidates:</b> {r.get('candidate_chunks_count',0)} &nbsp;·&nbsp;
                        <b>Unique docs:</b> {r.get('unique_documents_retrieved',0)} &nbsp;·&nbsp;
                        <b>Dupes removed:</b> {r.get('duplicate_chunks_removed',0)}<br>
                        <b>Scores:</b> {scores} &nbsp;·&nbsp;
                        <b>Gap top1-top2:</b> {round((r.get('score_gap_top1_top2') or 0),3)} &nbsp;·&nbsp;
                        <b>Std dev:</b> {round((r.get('score_std_dev') or 0),3)}<br>
                        <b>Sources:</b> {", ".join(srcs) if srcs else "—"}
                    </div>""", unsafe_allow_html=True)

                    st.markdown("**Context & Prompt**")
                    st.markdown(f"""<div style="font-family:var(--mono);font-size:0.63rem;
                        background:var(--s1);border:1px solid var(--border);border-radius:6px;
                        padding:8px 12px;line-height:2;">
                        <b>Token budget:</b> {r.get('context_token_budget',0)} &nbsp;·&nbsp;
                        <b>Used:</b> {r.get('context_tokens_used',0)} &nbsp;·&nbsp;
                        <b>Truncated:</b> {'yes' if r.get('context_truncation_applied') else 'no'}<br>
                        <b>Prompt total tokens:</b> {r.get('prompt_total_tokens',0)} &nbsp;·&nbsp;
                        <b>System tokens:</b> {r.get('system_prompt_tokens',0)}
                    </div>""", unsafe_allow_html=True)

                    st.markdown("**Generation & Validation**")
                    st.markdown(f"""<div style="font-family:var(--mono);font-size:0.63rem;
                        background:var(--s1);border:1px solid var(--border);border-radius:6px;
                        padding:8px 12px;line-height:2;">
                        <b>Output tokens:</b> {r.get('output_tokens_generated',0)} &nbsp;·&nbsp;
                        <b>Tokens/sec:</b> {round((r.get('tokens_per_second') or 0),1)} &nbsp;·&nbsp;
                        <b>Sentences:</b> {r.get('answer_sentences_count',0)}<br>
                        <b>Claims extracted:</b> {r.get('claims_extracted',0)} &nbsp;·&nbsp;
                        <b>Supported:</b> {r.get('claims_supported',0)} &nbsp;·&nbsp;
                        <b>Unsupported:</b> {r.get('claims_unsupported',0)}<br>
                        <b>Confidence:</b> {round((r.get('confidence_score') or 0),2)} &nbsp;·&nbsp;
                        <b>Fallback triggered:</b> {'yes' if r.get('fallback_response_triggered') else 'no'}
                    </div>""", unsafe_allow_html=True)

                    st.markdown("**Embedding & Model Info**")
                    st.markdown(f"""<div style="font-family:var(--mono);font-size:0.63rem;
                        background:var(--s1);border:1px solid var(--border);border-radius:6px;
                        padding:8px 12px;line-height:2;">
                        <b>Model:</b> {r.get('model_used','')} &nbsp;·&nbsp;
                        <b>Embed model:</b> {r.get('embedding_model_version','')} &nbsp;·&nbsp;
                        <b>System:</b> {r.get('system_version','')}<br>
                        <b>Embed dim:</b> {r.get('embedding_dimension',0)} &nbsp;·&nbsp;
                        <b>Norm:</b> {round((r.get('embedding_norm') or 0),3)} &nbsp;·&nbsp;
                        <b>Cache hit:</b> {'yes' if r.get('embedding_cache_hit') else 'no'}<br>
                        <b>Turn #:</b> {r.get('conversation_turn_number',1)} &nbsp;·&nbsp;
                        <b>Memory entries:</b> {r.get('session_memory_entries_used',0)} &nbsp;·&nbsp;
                        <b>CPU:</b> {r.get('cpu_usage_pct',0)}% &nbsp;·&nbsp;
                        <b>RAM:</b> {r.get('ram_usage_pct',0)}%
                    </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""<div style="text-align:center;padding:40px;font-family:var(--mono);
                color:var(--muted);font-size:0.75rem;">No traces yet — run a query in the CHAT tab first.</div>""",
                unsafe_allow_html=True)

    # ── TRACE STAGES ─────────────────────────────────────────────────────────
    elif db_view == "⏱ Trace Stages":
        rows = _run("""SELECT ts.*, tr.raw_query FROM trace_stages ts
                       LEFT JOIN traces tr ON ts.trace_id=tr.trace_id
                       ORDER BY ts.id DESC LIMIT 200""")
        if rows:
            hdr = '<div style="display:grid;grid-template-columns:1.4fr 1.8fr 1.5fr 0.8fr 2fr;gap:6px;padding:8px 12px;font-family:var(--mono);font-size:0.55rem;color:var(--muted);letter-spacing:1px;border-bottom:1px solid var(--border);">'\
                  '<div>TRACE ID</div><div>QUERY</div><div>STAGE</div><div>MS</div><div>DETAIL</div></div>'
            body = ""
            for r in rows:
                ms  = r.get("latency_ms",0) or 0
                col = "#ff6b6b" if ms>10000 else "#ffd166" if ms>3000 else "#00e5b0"
                q   = str(r.get("raw_query",""))[:35]
                body += f"""<div style="display:grid;grid-template-columns:1.4fr 1.8fr 1.5fr 0.8fr 2fr;gap:6px;
                            padding:6px 12px;font-family:var(--mono);font-size:0.6rem;
                            border-bottom:1px solid var(--border);">
                            <div style="color:var(--muted2);">{r['trace_id'][:12]}</div>
                            <div style="color:var(--muted2);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="{q}">{q}</div>
                            <div style="color:var(--text);">{r['stage']}</div>
                            <div style="color:{col};font-weight:600;">{ms}</div>
                            <div style="color:var(--muted2);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
                                 title="{r.get('detail','')}">
                                {str(r.get('detail',''))[:50]}</div></div>"""
            st.markdown(f'<div style="background:var(--s1);border:1px solid var(--border);border-radius:10px;overflow:hidden;">{hdr}{body}</div>', unsafe_allow_html=True)
            st.caption(f"{len(rows)} stage records. Green < 3s · Yellow 3–10s · Red > 10s")
        else:
            st.caption("No trace stages yet — run a query first.")

    # ── PERSONAS ──────────────────────────────────────────────────────────────
    elif db_view == "🧠 Personas":
        rows = _run("SELECT * FROM personas ORDER BY last_active DESC")
        if rows:
            for r in rows:
                try: topics   = json.loads(r.get("frequent_topics") or "{}")
                except: topics = {}
                try: patterns = json.loads(r.get("query_patterns") or "[]")
                except: patterns = []
                try: srcs     = json.loads(r.get("sources_used") or "[]")
                except: srcs  = []
                top5 = sorted(topics.items(), key=lambda x: x[1], reverse=True)[:5]
                with st.expander(f"🧠 {r.get('session_id','')} · {len(patterns)} queries · {str(r.get('last_active',''))[:10]}"):
                    if top5:
                        bar_html = ""
                        max_v = max(v for _,v in top5) or 1
                        for word, count in top5:
                            pct = int(count/max_v*100)
                            bar_html += f"""<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;font-family:var(--mono);font-size:0.62rem;">
                                <div style="width:80px;color:var(--muted);text-align:right;">{word}</div>
                                <div style="flex:1;background:var(--border);border-radius:3px;height:8px;">
                                    <div style="width:{pct}%;height:100%;background:#7c6fff;border-radius:3px;"></div></div>
                                <div style="width:20px;color:#7c6fff;">{count}</div></div>"""
                        st.markdown("**Top topics:**")
                        st.markdown(bar_html, unsafe_allow_html=True)
                    if patterns:
                        st.markdown("**Recent queries:**")
                        for p in patterns[-5:][::-1]:
                            st.markdown(f'<div style="font-family:var(--mono);font-size:0.62rem;color:var(--muted2);padding:2px 0;">↳ {p}</div>', unsafe_allow_html=True)
                    if srcs:
                        st.markdown(f'<div style="font-family:var(--mono);font-size:0.6rem;color:var(--muted);margin-top:6px;">Sources: {", ".join(srcs[:4])}</div>', unsafe_allow_html=True)
        else:
            st.caption("No persona data yet — run some queries first.")

    # ── GLOBAL PERSONA ────────────────────────────────────────────────────────
    elif db_view == "🌐 Global Persona":
        rows = _run("SELECT * FROM global_persona LIMIT 1")
        if rows:
            r = rows[0]
            try: topics   = json.loads(r.get("frequent_topics") or "{}")
            except: topics = {}
            try: sessions = json.loads(r.get("sessions_active") or "[]")
            except: sessions = []
            try: patterns = json.loads(r.get("query_patterns") or "[]")
            except: patterns = []
            top10 = sorted(topics.items(), key=lambda x: x[1], reverse=True)[:10]
            st.markdown(f"""<div style="font-family:var(--mono);font-size:0.62rem;color:var(--muted2);
                margin-bottom:12px;">Active sessions: {len(sessions)} &nbsp;·&nbsp;
                Total queries tracked: {len(patterns)} &nbsp;·&nbsp;
                Last active: {str(r.get('last_active',''))[:16]}</div>""", unsafe_allow_html=True)
            pills = " ".join(f'<span style="display:inline-block;background:rgba(124,111,255,0.15);'
                             f'border:1px solid rgba(124,111,255,0.3);border-radius:4px;'
                             f'padding:2px 8px;margin:2px;font-family:var(--mono);font-size:0.6rem;'
                             f'color:#7c6fff;">{s}</span>' for s in sessions)
            st.markdown(f'<div style="margin-bottom:12px;">{pills}</div>', unsafe_allow_html=True)
            if top10:
                st.markdown("**Global top topics across all sessions:**")
                max_v = max(v for _,v in top10) or 1
                bar_html = ""
                for word, count in top10:
                    pct = int(count/max_v*100)
                    bar_html += f"""<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;font-family:var(--mono);font-size:0.62rem;">
                        <div style="width:90px;color:var(--muted);text-align:right;">{word}</div>
                        <div style="flex:1;background:var(--border);border-radius:3px;height:8px;">
                            <div style="width:{pct}%;height:100%;background:#00e5b0;border-radius:3px;"></div></div>
                        <div style="width:20px;color:#00e5b0;">{count}</div></div>"""
                st.markdown(bar_html, unsafe_allow_html=True)
            if patterns:
                st.markdown("**All queries (newest first):**")
                for p in patterns[-20:][::-1]:
                    st.markdown(f'<div style="font-family:var(--mono);font-size:0.62rem;color:var(--muted2);padding:2px 0;">↳ {p}</div>', unsafe_allow_html=True)
        else:
            st.caption("No global persona data yet.")

    if st.button("🔄 Refresh Database View", use_container_width=False):
        st.rerun()