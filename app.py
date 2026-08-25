"""
app.py
──────
New Streamlit entry point for the RAG-Powered AI Data Analysis Agent.

Run with:
    streamlit run app.py

The original monolith (ai_data_analyst.py) is preserved and can still be
launched with:
    streamlit run ai_data_analyst.py
"""
from __future__ import annotations

import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="AI Data Analysis Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Core imports (config / logging) ──────────────────────────────────────────
from core.config import GROQ_API_KEY, GROQ_MODEL  # noqa: E402 — after set_page_config

# ── UI layer ──────────────────────────────────────────────────────────────────
from ui.styles import inject_css  # noqa: E402
from ui.overview import render_overview  # noqa: E402
from ui.visualizations import render_visualizations  # noqa: E402
from ui.chatbot import render_chatbot  # noqa: E402

# ── Data layer ────────────────────────────────────────────────────────────────
from data.loader import load_dataframe  # noqa: E402

# ── Inject global CSS ─────────────────────────────────────────────────────────
inject_css()

# ════════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📊 AI Data Analyst")
    st.markdown("---")
    st.markdown("**Upload your dataset** to get started.\nSupports CSV and Excel files.")
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["csv", "xlsx"],
        help="Upload a CSV or Excel file to begin analysis",
    )

    st.markdown("---")

    # ── API status ────────────────────────────────────────────────────────────
    if GROQ_API_KEY:
        st.success("✅ Groq API connected")
    else:
        st.error("❌ GROQ_API_KEY not found in .env")

    # ── RAG index status (shown after a file is loaded) ───────────────────────
    if uploaded_file is not None:
        file_hash_preview = st.session_state.get("last_file_hash", "")
        rag_ready = st.session_state.get(f"rag_ready_{file_hash_preview}", False)
        if rag_ready:
            st.success("✅ RAG Index Ready")
        else:
            st.info("⏳ RAG Index will build on first chat")

    st.markdown("---")
    st.markdown(f"**Model:** {GROQ_MODEL}")
    st.markdown("**Embeddings:** all-MiniLM-L6-v2")
    st.markdown("**Retrieval:** BM25 + FAISS → RRF")
    st.markdown("**Powered by:** Groq + LangChain")

# ════════════════════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ════════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="hero-header">📊 AI Data Analysis Agent</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Upload a dataset · Explore insights · Chat with your data via RAG</div>',
    unsafe_allow_html=True,
)

if uploaded_file is None:
    st.info("👈 Upload a CSV or Excel file from the sidebar to begin.")
    st.stop()

# ── Load / cache DataFrame ────────────────────────────────────────────────────
if (
    "processed_data" not in st.session_state
    or st.session_state.get("last_file") != uploaded_file.name
):
    with st.spinner("Processing your dataset…"):
        df, temp_path, file_hash = load_dataframe(uploaded_file)

    if df is None:
        st.error("Failed to load the file. Please check the format and try again.")
        st.stop()

    st.session_state.processed_data  = (temp_path, df.columns.tolist(), df)
    st.session_state.last_file       = uploaded_file.name
    st.session_state.last_file_hash  = file_hash

temp_path, columns, df = st.session_state.processed_data
file_hash = st.session_state.last_file_hash

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(
    ["🗂️ Dataset Overview", "📈 Visualizations", "🤖 RAG Chatbot"]
)

with tab1:
    render_overview(df)

with tab2:
    st.markdown("### 📊 Full Data Profiling & Visualizations")
    st.caption("Comprehensive visual exploration of your dataset — auto-generated from your data.")
    render_visualizations(df)

with tab3:
    render_chatbot(df, columns, file_hash)
