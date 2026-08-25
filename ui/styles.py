"""
ui/styles.py
────────────
Injects the global CSS once per app run.
"""
from __future__ import annotations

import streamlit as st

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Background ─────────────────────────────────────────────────────────── */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}

/* ── Hero header ─────────────────────────────────────────────────────────── */
.hero-header {
    text-align: center;
    padding: 2rem 0 1rem 0;
    background: linear-gradient(90deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.8rem;
    font-weight: 700;
    letter-spacing: -1px;
}
.hero-sub {
    text-align: center;
    color: rgba(255,255,255,0.55);
    font-size: 1.05rem;
    margin-bottom: 2rem;
}

/* ── Metric cards ────────────────────────────────────────────────────────── */
.metric-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    backdrop-filter: blur(12px);
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 32px rgba(102,126,234,0.3);
}
.metric-label {
    color: rgba(255,255,255,0.5);
    font-size: 0.78rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 0.3rem;
}
.metric-value {
    color: #fff;
    font-size: 1.9rem;
    font-weight: 700;
}
.metric-sub {
    color: rgba(255,255,255,0.45);
    font-size: 0.75rem;
}

/* ── Tab styling ─────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(255,255,255,0.04);
    border-radius: 12px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: rgba(255,255,255,0.55);
    font-weight: 500;
    padding: 8px 20px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    color: white !important;
}

/* ── Section headers ─────────────────────────────────────────────────────── */
.section-header {
    color: white;
    font-size: 1.3rem;
    font-weight: 600;
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid rgba(255,255,255,0.1);
}

/* ── Chat bubbles ────────────────────────────────────────────────────────── */
.chat-user {
    background: linear-gradient(135deg, #667eea, #764ba2);
    border-radius: 18px 18px 4px 18px;
    padding: 0.8rem 1.2rem;
    margin: 0.5rem 0;
    color: white;
    max-width: 75%;
    margin-left: auto;
    font-size: 0.95rem;
}
.chat-assistant {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 18px 18px 18px 4px;
    padding: 0.8rem 1.2rem;
    margin: 0.5rem 0;
    color: rgba(255,255,255,0.9);
    max-width: 85%;
    font-size: 0.95rem;
}
.chat-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 0.3rem;
    color: rgba(255,255,255,0.4);
}

/* ── Source chunk badge ──────────────────────────────────────────────────── */
.source-badge {
    display: inline-block;
    background: rgba(102,126,234,0.2);
    border: 1px solid rgba(102,126,234,0.4);
    border-radius: 8px;
    padding: 0.15rem 0.55rem;
    font-size: 0.72rem;
    color: #a5b4fc;
    margin-right: 4px;
    margin-bottom: 4px;
}

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: rgba(15, 12, 41, 0.7);
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* ── Misc ────────────────────────────────────────────────────────────────── */
.uploadedFile        { border-radius: 12px !important; }
::-webkit-scrollbar  { width: 6px; }
::-webkit-scrollbar-track { background: rgba(255,255,255,0.05); }
::-webkit-scrollbar-thumb { background: rgba(102,126,234,0.5); border-radius: 3px; }
.stDataFrame         { border-radius: 12px; overflow: hidden; }

/* ── Buttons ─────────────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.5rem 1.5rem;
    font-weight: 600;
    transition: opacity 0.2s, transform 0.2s;
}
.stButton > button:hover {
    opacity: 0.88;
    transform: translateY(-1px);
}

/* ── RAG status badge ────────────────────────────────────────────────────── */
.rag-ready {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(34,197,94,0.15);
    border: 1px solid rgba(34,197,94,0.4);
    border-radius: 8px;
    padding: 0.3rem 0.8rem;
    font-size: 0.82rem;
    color: #86efac;
    font-weight: 500;
}
.rag-building {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(245,158,11,0.15);
    border: 1px solid rgba(245,158,11,0.4);
    border-radius: 8px;
    padding: 0.3rem 0.8rem;
    font-size: 0.82rem;
    color: #fcd34d;
    font-weight: 500;
}
</style>
"""


def inject_css() -> None:
    """Call once at app startup to inject the global stylesheet."""
    st.markdown(_CSS, unsafe_allow_html=True)
