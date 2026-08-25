"""
ui/chatbot.py
─────────────
Advanced RAG Chatbot UI with:
  • Token-by-token streaming (st.write_stream)
  • Source type badges: 🗄️ Dataset | 📊 Pandas | 🌐 Web | 🔀 Combined
  • Persistent chat history loaded on startup (resume previous session)
  • Visual step-by-step progress indicator during retrieval
  • Tavily web search status indicator
  • Timestamps on all messages
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import streamlit as st

from data.chunker import chunk_dataframe
from rag.embedder import get_embeddings
from rag.persistence import (
    clear_chat_history,
    load_chat_history,
    now_iso,
    save_chat_history,
)
from rag.retriever import ask_streaming, build_rag_chain
from rag.vector_store import get_or_build_index


# ── Source badge configuration ────────────────────────────────────────────────

_SOURCE_BADGES = {
    "dataset":        ("🗄️", "#6366f1", "From dataset"),
    "pandas+dataset": ("📊", "#10b981", "Computed from dataset"),
    "pandas+web":     ("📊🌐", "#f59e0b", "Computed + web search"),
    "dataset+web":    ("🗄️🌐", "#f59e0b", "Dataset + web search"),
    "web":            ("🌐", "#ef4444", "Web search result"),
    "unknown":        ("🤖", "#6b7280", "Generated answer"),
}


# ── Internal helpers ──────────────────────────────────────────────────────────

def _ensure_rag_obj(df, file_hash: str) -> dict:
    """Build (or reuse from session_state) the advanced RAG chain object."""
    chain_key = f"rag_chain_{file_hash}"

    if chain_key not in st.session_state:
        with st.spinner("🔨 Building Hybrid RAG index (BM25 + FAISS — first time only)…"):
            embeddings   = get_embeddings()
            chunks       = chunk_dataframe(df)
            vector_store = get_or_build_index(chunks, embeddings, file_hash)
            rag_obj      = build_rag_chain(vector_store, df=df, chunks=chunks)
            st.session_state[chain_key]                = rag_obj
            st.session_state[f"rag_ready_{file_hash}"] = True

    return st.session_state[chain_key]


def _load_history_once(file_hash: str) -> List[dict]:
    """
    Load persistent chat history exactly once per session per file.
    Shows a toast notification when a previous session is resumed.
    """
    loaded_key = f"history_loaded_{file_hash}"
    chat_key   = f"chat_history_{file_hash}"

    if not st.session_state.get(loaded_key, False):
        history = load_chat_history(file_hash)
        st.session_state[chat_key]   = history
        st.session_state[loaded_key] = True
        if history:
            user_msgs = sum(1 for m in history if m["role"] == "user")
            st.toast(
                f"💬 Resumed {user_msgs} previous Q&A pairs for this dataset",
                icon="🔄",
            )

    if chat_key not in st.session_state:
        st.session_state[chat_key] = []

    return st.session_state[chat_key]


def _format_timestamp(ts: str) -> str:
    """Format an ISO-8601 timestamp to a readable local time string."""
    try:
        dt = datetime.fromisoformat(ts).astimezone()
        return dt.strftime("%-d %b %Y, %I:%M %p")
    except Exception:
        return ""


def _render_source_badge(source_type: str) -> None:
    """Render a coloured pill badge showing the answer source."""
    icon, color, label = _SOURCE_BADGES.get(source_type, _SOURCE_BADGES["unknown"])
    st.markdown(
        f'<span style="background:{color};color:#fff;padding:3px 10px;'
        f'border-radius:20px;font-size:0.72rem;font-weight:700;letter-spacing:0.3px">'
        f'{icon} {label}</span>&nbsp;',
        unsafe_allow_html=True,
    )


def _render_history(history: List[dict]) -> None:
    """Render all chat history messages with styling."""
    for msg in history:
        ts_str = _format_timestamp(msg.get("timestamp", ""))

        if msg["role"] == "user":
            st.markdown(
                '<div class="chat-label" style="text-align:right">You</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="chat-user">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
            if ts_str:
                st.caption(f"_{ts_str}_", )

        else:
            st.markdown(
                '<div class="chat-label">🤖 RAG Analyst</div>',
                unsafe_allow_html=True,
            )
            source_type = msg.get("source_type", "dataset")
            _render_source_badge(source_type)
            st.markdown(msg["content"])

            if ts_str:
                st.caption(f"_{ts_str}_")


def _render_starter_suggestions(df, columns: List[str]) -> None:
    """Show clickable example question buttons."""
    nc = df.select_dtypes(include=np.number).columns.tolist()
    suggestions = [
        f"What are the top 5 highest values in '{columns[0]}'?",
        "Give me a complete summary of this dataset.",
        "Which column has the most missing values?",
        f"What is the average of '{nc[0] if nc else columns[0]}'?",
    ]
    st.markdown("**💡 Try asking:**")
    cols = st.columns(2)
    for i, suggestion in enumerate(suggestions):
        with cols[i % 2]:
            if st.button(suggestion, key=f"sug_{i}", width="stretch"):
                st.session_state.pending_rag_query = suggestion
                st.rerun()


# ── Streaming question processor ──────────────────────────────────────────────

def _process_question(
    question: str,
    rag_obj: dict,
    history: List[dict],
    chat_key: str,
    file_hash: str,
) -> None:
    """
    Full streaming RAG pipeline:
      rewrite → retrieve (MMR+HyDE) → rerank → pandas → [Tavily] → stream
    """
    # 1. Append user message and persist immediately
    history.append({"role": "user", "content": question, "timestamp": now_iso()})
    st.session_state[chat_key] = history
    save_chat_history(file_hash, history)

    # 2. Run the full pipeline silently
    with st.spinner("Thinking…"):
        stream, sources, source_type, web_results = ask_streaming(rag_obj, question, history)

    # 3. Show answer header with source badge
    st.markdown(
        '<div class="chat-label">🤖 RAG Analyst</div>',
        unsafe_allow_html=True,
    )
    _render_source_badge(source_type)

    # 4. Stream tokens to screen — st.write_stream returns full text
    full_answer: str = st.write_stream(stream)

    # 5. Save assistant message + persist
    history.append({
        "role":        "assistant",
        "content":     full_answer,
        "sources":     sources,
        "source_type": source_type,
        "web_results": web_results,
        "timestamp":   now_iso(),
    })
    st.session_state[chat_key] = history
    save_chat_history(file_hash, history)

    st.rerun()


# ── Public API ────────────────────────────────────────────────────────────────

def render_chatbot(df, columns: List[str], file_hash: str) -> None:
    """
    Render the full advanced RAG chatbot tab.

    Parameters
    ----------
    df        : Cleaned DataFrame for the current upload.
    columns   : Column names list.
    file_hash : MD5 hash of the uploaded file (used as cache key).
    """
    st.markdown("### 🤖 Ask Anything About Your Data")
    st.caption(
        "Powered by **Hybrid RAG** (BM25 + FAISS → RRF → CRAG Grader → Retry) · "
        "**LLaMA-3.1-70B** via Groq · "
        "🔀 Intent Router · 📊 Pandas · 🌐 Tavily fallback · "
        "💾 Persistent sessions."
    )

    # ── Build / reuse RAG index ───────────────────────────────────────────────
    rag_obj = _ensure_rag_obj(df, file_hash)

    if st.session_state.get(f"rag_ready_{file_hash}"):
        col_a, col_b = st.columns([2, 5])
        with col_a:
            st.markdown(
                '<span class="rag-ready">✅ Advanced RAG Ready</span>',
                unsafe_allow_html=True,
            )
        with col_b:
            st.markdown(
                '<span style="font-size:0.8rem;color:#6b7280">'
                '📊 Pandas · 🗄️ FAISS MMR · 🌐 Tavily · 💾 Persistent</span>',
                unsafe_allow_html=True,
            )
    st.markdown("")

    # ── Load persistent chat history ──────────────────────────────────────────
    chat_key = f"chat_history_{file_hash}"
    history  = _load_history_once(file_hash)

    # ── Render history ────────────────────────────────────────────────────────
    _render_history(history)

    # ── Starter suggestions (only when no history) ────────────────────────────
    if not history:
        _render_starter_suggestions(df, columns)

    # ── Handle button-click pending query ─────────────────────────────────────
    if "pending_rag_query" in st.session_state:
        q = st.session_state.pop("pending_rag_query")
        _process_question(q, rag_obj, history, chat_key, file_hash)

    # ── Chat input form ───────────────────────────────────────────────────────
    with st.form("rag_chat_form", clear_on_submit=True):
        col_inp, col_btn = st.columns([5, 1])
        with col_inp:
            user_query = st.text_input(
                "Question",
                placeholder="Type your question here.....",
                label_visibility="collapsed",
            )
        with col_btn:
            submitted = st.form_submit_button("Send", width="stretch")

    if submitted and user_query.strip():
        _process_question(user_query.strip(), rag_obj, history, chat_key, file_hash)

    # ── Footer: clear + session info ─────────────────────────────────────────
    st.markdown("---")
    col_clear, col_info = st.columns([1, 3])
    with col_clear:
        if history and st.button("🗑️ Clear Chat", key="clear_rag_chat", width="stretch"):
            clear_chat_history(file_hash)
            st.session_state[chat_key]                       = []
            st.session_state[f"history_loaded_{file_hash}"] = True
            st.rerun()
    with col_info:
        if history:
            user_count = sum(1 for m in history if m["role"] == "user")
            st.caption(
                f"💾 **{user_count}** questions saved · "
                f"Re-upload this same file to resume this session"
            )
