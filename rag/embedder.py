"""
rag/embedder.py
───────────────
Returns a cached HuggingFaceEmbeddings instance.
The model (~90 MB) is downloaded on first run and cached locally by
sentence-transformers / HuggingFace Hub.
"""
from __future__ import annotations

import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings

from core.config import EMBEDDING_MODEL
from core.logger import get_logger

log = get_logger(__name__)


@st.cache_resource(show_spinner=False)
def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Load and cache the HuggingFace embedding model.

    The @st.cache_resource decorator ensures this runs only once per
    Streamlit server lifetime, not on every rerun.
    """
    log.info("Loading embedding model: %s", EMBEDDING_MODEL)
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    log.info("Embedding model loaded successfully.")
    return embeddings
