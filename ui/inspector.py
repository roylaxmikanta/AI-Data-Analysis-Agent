"""
ui/inspector.py
───────────────
Right-side Inspector drawer: Trace / Sources / Dataset tabs for the selected
answer.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st


def render_inspector(chat: dict, df: Optional[pd.DataFrame], msg: Optional[dict]) -> None:
    with st.container():
        st.markdown('<div class="inspector">', unsafe_allow_html=True)
        st.markdown('<div class="insp-title">Inspector</div>', unsafe_allow_html=True)
        t_trace, t_src, t_data = st.tabs(["Trace", "Sources", "Dataset"])

        with t_trace:
            _trace_tab(msg)
        with t_src:
            _sources_tab(msg)
        with t_data:
            _dataset_tab(chat, df)
        st.markdown('</div>', unsafe_allow_html=True)


def _trace_tab(msg: Optional[dict]) -> None:
    trace = (msg or {}).get("trace") or {}
    if not trace:
        st.markdown('<div class="trace-muted">No answer selected yet.</div>',
                    unsafe_allow_html=True)
        return
    bm25 = trace.get("bm25_hits", 0); faiss = trace.get("faiss_hits", 0)
    rrf = trace.get("rrf_candidates", 0); scores = trace.get("rerank_top_scores", []) or []
    q = float(trace.get("quality_score", 0.0) or 0.0); src = trace.get("quality_source", "rerank")
    retries = int(trace.get("retries", 0) or 0); intent = trace.get("intent", "retrieve")
    line = f"BM25 ({bm25}) + FAISS ({faiss}) → RRF ({rrf}) → Rerank (top {len(scores)})"
    line += f" → Quality {q:.2f} {'✓' if q >= 0.5 else '✗'}" if src == "rerank" else f" → Quality {q:.2f} (grader)"
    if retries:
        line += f" → Rewrite #{retries} → Retry"
    st.markdown(f'<div class="trace-line">{line}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="trace-line trace-muted">intent: {intent}</div>',
                unsafe_allow_html=True)
    rw = trace.get("rewritten_queries", []) or []
    if rw:
        st.markdown('<div class="trace-muted" style="font-size:.8rem;margin-top:6px">'
                    'Rewritten queries:</div>', unsafe_allow_html=True)
        for r in rw:
            st.markdown(f'<div class="trace-line trace-muted">• {r}</div>', unsafe_allow_html=True)
    timings = trace.get("timings_ms", {}) or {}
    if timings:
        order = ["bm25", "faiss", "rrf", "rerank", "grade", "rewrite", "total"]
        parts = [f"{k} {timings[k]:.0f}ms" for k in order if k in timings]
        parts += [f"{k} {v:.0f}ms" for k, v in timings.items() if k not in order]
        st.markdown(f'<div class="trace-line trace-muted" style="margin-top:8px">'
                    + " · ".join(parts) + '</div>', unsafe_allow_html=True)


def _sources_tab(msg: Optional[dict]) -> None:
    sources = (msg or {}).get("sources") or []
    scores = ((msg or {}).get("trace") or {}).get("rerank_top_scores", []) or []
    if not sources:
        st.markdown('<div class="trace-muted">No sources for this answer.</div>',
                    unsafe_allow_html=True)
        return
    for i, s in enumerate(sources):
        sc = f"{scores[i]:.3f}" if i < len(scores) else "—"
        with st.expander(f"{i + 1}. [{sc}]"):
            st.markdown(f'<div class="trace-line trace-muted">{s[:400]}</div>',
                        unsafe_allow_html=True)


def _dataset_tab(chat: dict, df: Optional[pd.DataFrame]) -> None:
    ds = chat.get("dataset") or {}
    if df is None or not ds.get("filename"):
        st.markdown('<div class="trace-muted">No dataset in this chat.</div>',
                    unsafe_allow_html=True)
        return
    st.markdown(f'<div class="trace-line"><b>{ds["filename"]}</b> · '
                f'{ds.get("rows", 0)}×{ds.get("cols", 0)}</div>', unsafe_allow_html=True)
    info = pd.DataFrame({
        "Column": df.columns,
        "DType": df.dtypes.astype(str).values,
        "Null": df.isnull().sum().values,
    })
    st.dataframe(info, width="stretch", height=240)