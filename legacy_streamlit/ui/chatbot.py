"""
ui/chatbot.py
─────────────
RAG chat view for the one-file-per-chat model.

  • Renders a chat's messages with ``st.chat_message`` (user bubble right,
    assistant plain streamed text).
  • Streams answers token-by-token with a staged ``st.status`` and a Stop flag.
  • Outlined source pill + collapsible "How I found this" RetrievalTrace panel.
  • Generates a short auto title after the first answer (never overwrites a
    user-renamed title).
  • On LLM error shows an inline Retry button (no empty bubble left in history).

The composer (``st.chat_input``) lives in ``app.py`` so a single instance is
shared by every view; this module renders messages and runs a pending turn.
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

import numpy as np
import streamlit as st

from core.config import GROQ_MODEL
from data.chunker import chunk_dataframe
from rag.embedder import get_embeddings
from rag.persistence import now_iso, save_chat
from rag.retriever import ask_streaming, build_rag_chain
from rag.vector_store import get_or_build_index


# ── Source badge configuration ────────────────────────────────────────────────

_SOURCE_BADGES = {
    "dataset":        ("🗄️", "#6c9bd1", "From dataset"),
    "pandas+dataset": ("📊", "#8fbf8f", "Computed from dataset"),
    "pandas+web":     ("📊🌐", "#d9b36c", "Computed + web search"),
    "dataset+web":    ("🗄️🌐", "#d9b36c", "Dataset + web search"),
    "web":            ("🌐", "#d97757", "Web search result"),
    "unknown":        ("🤖", "#9a9893", "Generated answer"),
}


# ── RAG object ────────────────────────────────────────────────────────────────

def ensure_rag_obj(df, file_hash: str) -> dict:
    """Build (or reuse from session_state) the RAG chain object for *file_hash*."""
    chain_key = f"rag_chain_{file_hash}"
    if chain_key not in st.session_state:
        with st.status("Reading file…", expanded=False) as status:
            try:
                status.update(label="Building BM25 + FAISS index…")
            except Exception:
                pass
            embeddings   = get_embeddings()
            chunks       = chunk_dataframe(df)
            vector_store = get_or_build_index(chunks, embeddings, file_hash)
            rag_obj      = build_rag_chain(vector_store, df=df, chunks=chunks)
            st.session_state[chain_key]                = rag_obj
            st.session_state[f"rag_ready_{file_hash}"] = True
            try:
                status.update(label="Ready")
            except Exception:
                pass
    return st.session_state[chain_key]


# ── Small render helpers ────────────────────────────────────────────────────────

def _format_timestamp(ts: str) -> str:
    try:
        return datetime.fromisoformat(ts).astimezone().strftime("%d %b %Y, %I:%M %p")
    except Exception:
        return ""


def _render_source_badge(source_type: str) -> None:
    icon, color, label = _SOURCE_BADGES.get(source_type, _SOURCE_BADGES["unknown"])
    st.markdown(
        f'<span class="source-pill">'
        f'<span class="dot" style="background:{color}"></span>'
        f'{icon} {label}</span>',
        unsafe_allow_html=True,
    )


def _render_trace(trace: Optional[dict], sources: Optional[List[str]] = None) -> None:
    if not trace:
        return
    bm25   = trace.get("bm25_hits", 0)
    faiss  = trace.get("faiss_hits", 0)
    rrf    = trace.get("rrf_candidates", 0)
    scores = trace.get("rerank_top_scores", []) or []
    qscore = float(trace.get("quality_score", 0.0) or 0.0)
    qsrc   = trace.get("quality_source", "rerank")
    retries = int(trace.get("retries", 0) or 0)

    line = f"BM25 ({bm25}) + FAISS ({faiss}) → RRF ({rrf}) → Rerank (top {len(scores)})"
    if qsrc == "rerank":
        line += f" → Quality {qscore:.2f} {'✓' if qscore >= 0.5 else '✗'}"
    else:
        line += f" → Quality {qscore:.2f} (grader)"
    if retries:
        line += f" → Rewrite #{retries} → Retry"

    with st.expander("How I found this"):
        st.markdown(f'<div class="trace-line">{line}</div>', unsafe_allow_html=True)
        rewritten = trace.get("rewritten_queries", []) or []
        if rewritten:
            st.markdown('<div class="trace-muted" style="font-size:0.8rem;margin-top:6px">'
                        'Rewritten queries:</div>', unsafe_allow_html=True)
            for r in rewritten:
                st.markdown(f'<div class="trace-line trace-muted">• {r}</div>',
                            unsafe_allow_html=True)
        if sources:
            st.markdown('<div class="trace-muted" style="font-size:0.8rem;margin-top:8px">'
                        'Top sources:</div>', unsafe_allow_html=True)
            for i, src in enumerate(sources[:3]):
                score_txt = f' <span class="trace-score">{scores[i]:.3f}</span>' if i < len(scores) else ""
                preview = src[:120].replace("\n", " ")
                st.markdown(f'<div class="trace-line trace-muted">{i + 1}. {preview}…{score_txt}</div>',
                            unsafe_allow_html=True)
        timings = trace.get("timings_ms", {}) or {}
        if timings:
            order = ["bm25", "faiss", "rrf", "rerank", "grade", "rewrite", "total"]
            parts = [f"{k} {timings[k]:.0f}ms" for k in order if k in timings]
            parts += [f"{k} {v:.0f}ms" for k, v in timings.items() if k not in order]
            st.markdown(f'<div class="trace-line trace-muted" style="margin-top:8px">'
                        f'⏱ ' + " · ".join(parts) + '</div>', unsafe_allow_html=True)


def _render_messages(messages: List[dict]) -> None:
    for msg in messages:
        ts_str = _format_timestamp(msg.get("timestamp", ""))
        if msg.get("role") == "user":
            with st.chat_message("user"):
                st.markdown(f'<div class="chat-user">{msg["content"]}</div>',
                            unsafe_allow_html=True)
                if ts_str:
                    st.markdown(f'<div style="text-align:right" class="trace-muted">'
                                f'<span style="font-size:0.7rem">{ts_str}</span></div>',
                                unsafe_allow_html=True)
        elif msg.get("role") == "divider":
            st.markdown(f'<div class="divider-msg">{msg.get("content", "")}</div>',
                        unsafe_allow_html=True)
        else:
            with st.chat_message("assistant"):
                _render_source_badge(msg.get("source_type", "dataset"))
                st.markdown(f'<div class="chat-assistant-plain">{msg["content"]}</div>',
                            unsafe_allow_html=True)
                if ts_str:
                    st.markdown(f'<div class="trace-muted"><span style="font-size:0.7rem">'
                                f'{ts_str}</span></div>', unsafe_allow_html=True)
                _render_trace(msg.get("trace"), msg.get("sources"))


def _render_starter_suggestions(df, columns: List[str]) -> None:
    nc = df.select_dtypes(include=np.number).columns.tolist()
    suggestions = [
        f"What are the top 5 highest values in '{columns[0]}'?",
        "Give me a complete summary of this dataset.",
        "Which column has the most missing values?",
        f"What is the average of '{nc[0] if nc else columns[0]}'?",
    ]
    cols = st.columns(len(suggestions))
    for i, suggestion in enumerate(suggestions):
        with cols[i]:
            if st.button(suggestion, key=f"sug_{i}", use_container_width=True):
                st.session_state.pending_question = suggestion
                st.session_state.page = "Chat"
                st.rerun()


# ── Auto title ──────────────────────────────────────────────────────────────

_TITLE_PROMPT = (
    "Give a 3-6 word title for this conversation. No quotes, no punctuation at "
    "the end. Question: {question} Dataset: {filename}\nTitle:"
)


def _maybe_auto_title(chat: dict, rag_obj: dict) -> None:
    """Set a short auto title after the first answer (once, if still auto)."""
    if not chat.get("title_is_auto", True):
        return
    if chat.get("title", "New chat") != "New chat":
        return
    first_q = next((m["content"] for m in chat["messages"] if m.get("role") == "user"), "")
    filename = (chat.get("dataset") or {}).get("filename", "")
    title = ""
    try:
        from langchain_core.messages import HumanMessage
        resp = rag_obj["llm"].invoke([HumanMessage(content=_TITLE_PROMPT.format(
            question=first_q[:200], filename=filename))])
        title = (resp.content or "").strip().strip('"').strip("'")
        title = " ".join(title.split())
    except Exception:
        title = ""
    if not title or len(title) > 60:
        title = first_q[:40].rstrip() + ("…" if len(first_q) > 40 else "")
    chat["title"] = title or "New chat"
    chat["title_is_auto"] = True
    save_chat(chat)


# ── Turn runner ─────────────────────────────────────────────────────────────

def run_turn(chat: dict, rag_obj: dict, question: str) -> None:
    """Run one full RAG turn for *chat* and stream the answer."""
    messages = chat["messages"]
    messages.append({"role": "user", "content": question, "timestamp": now_iso()})
    save_chat(chat)

    # Show the user message immediately (before retrieval starts).
    with st.chat_message("user"):
        st.markdown(f'<div class="chat-user">{question}</div>', unsafe_allow_html=True)

    # Stop control (best-effort; Streamlit is single-threaded).
    st.session_state.pop("stop_generation", None)

    with st.status("Searching your data…", expanded=False) as status:
        def _stage(label: str) -> None:
            try:
                status.update(label=label)
            except Exception:
                pass
        try:
            stream, sources, source_type, web_results, trace = ask_streaming(
                rag_obj, question, messages, stage_cb=_stage
            )
        except Exception as exc:
            _render_error_turn(chat, question, f"Retrieval failed: {exc}")
            return
        try:
            status.update(label="Generating…")
        except Exception:
            pass

    # Stream the answer (token-by-token) with a Stop control.
    with st.chat_message("assistant"):
        _render_source_badge(source_type)
        if st.button("■ Stop", key=f"stop_{chat['id']}"):
            st.session_state.stop_generation = True

        def _gen():
            try:
                for tok in stream:
                    if st.session_state.get("stop_generation"):
                        break
                    yield tok
            except Exception as exc:  # surface, don't swallow
                st.session_state["_stream_error"] = str(exc)

        full = st.write_stream(_gen())
        err = st.session_state.pop("_stream_error", None)
        if st.session_state.get("stop_generation"):
            full = (full or "") + " …(stopped)"
        if err and not full:
            _render_error_turn(chat, question, f"Generation failed: {err}")
            return
        if err:
            full = (full or "") + f"\n\n⚠️ {err}"
        _render_trace(trace.to_dict(), sources)

    if not full:
        _render_error_turn(chat, question, "The model returned an empty answer.")
        return

    messages.append({
        "role": "assistant", "content": full, "sources": sources,
        "source_type": source_type, "web_results": web_results,
        "trace": trace.to_dict(), "timestamp": now_iso(),
    })
    save_chat(chat)
    _maybe_auto_title(chat, rag_obj)
    save_chat(chat)
    st.rerun()


def _render_error_turn(chat: dict, question: str, message: str) -> None:
    """Render an inline error with a Retry button (no empty bubble saved)."""
    with st.chat_message("assistant"):
        st.markdown(f'<div class="chat-assistant-plain">⚠️ {message}</div>',
                    unsafe_allow_html=True)
        if st.button("🔁 Retry", key=f"retry_{chat['id']}"):
            st.session_state.pending_question = question
            st.rerun()
    # Do not persist a broken assistant message.


# ── Public API ────────────────────────────────────────────────────────────────

def render_chatbot(chat: dict, rag_obj: Optional[dict], df, columns: List[str]) -> None:
    """Render a chat's messages and run any pending question."""
    messages = chat["messages"]

    if rag_obj is None and df is not None:
        rag_obj = ensure_rag_obj(df, (chat.get("dataset") or {}).get("file_hash", ""))

    _render_messages(messages)

    if not messages:
        _render_starter_suggestions(df, columns)

    pending = st.session_state.pop("pending_question", None)
    if pending and rag_obj is not None:
        run_turn(chat, rag_obj, pending.strip())