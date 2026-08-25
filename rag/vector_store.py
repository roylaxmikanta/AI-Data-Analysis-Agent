"""
rag/vector_store.py
───────────────────
Builds, saves, and loads a FAISS vector store from text chunks.

The index is cached in st.session_state keyed by the file's MD5 hash so
re-uploading the same file reuses the existing index without rebuilding.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from core.logger import get_logger

log = get_logger(__name__)

# ── Index persistence directory ──────────────────────────────────────────────
_INDEX_DIR = Path(__file__).resolve().parent.parent / ".faiss_cache"
_INDEX_DIR.mkdir(exist_ok=True)


# ── Public API ────────────────────────────────────────────────────────────────

def get_or_build_index(
    chunks: List[str],
    embeddings: HuggingFaceEmbeddings,
    file_hash: str,
) -> FAISS:
    """
    Return a FAISS vector store for *chunks*.

    Strategy (fastest to slowest):
      1. Already in st.session_state  → return immediately
      2. Serialised index on disk     → load and cache in session_state
      3. Build from scratch           → embed, save, cache

    Parameters
    ----------
    chunks     : Text chunks to embed.
    embeddings : Embedding model.
    file_hash  : Stable identifier for the current dataset (MD5 of raw bytes).
    """
    cache_key = f"faiss_index_{file_hash}"

    # 1. In-memory cache hit
    if cache_key in st.session_state:
        log.debug("FAISS index served from session_state (hash=%s)", file_hash)
        return st.session_state[cache_key]

    # 2. Disk cache hit
    index_path = _INDEX_DIR / file_hash
    if index_path.exists():
        try:
            index = load_index(str(index_path), embeddings)
            st.session_state[cache_key] = index
            log.info("FAISS index loaded from disk (hash=%s)", file_hash)
            return index
        except Exception as exc:
            log.warning("Disk index load failed (%s) — rebuilding: %s", file_hash, exc)

    # 3. Build from scratch
    index = build_faiss_index(chunks, embeddings)
    save_index(index, str(index_path))
    st.session_state[cache_key] = index
    log.info("FAISS index built and cached (hash=%s, chunks=%d)", file_hash, len(chunks))
    return index


def build_faiss_index(
    chunks: List[str],
    embeddings: HuggingFaceEmbeddings,
) -> FAISS:
    """Embed *chunks* and return a FAISS vector store."""
    log.info("Building FAISS index from %d chunks…", len(chunks))
    index = FAISS.from_texts(chunks, embeddings)
    return index


def save_index(index: FAISS, path: str) -> None:
    """Persist the FAISS index to *path*."""
    try:
        index.save_local(path)
        log.info("FAISS index saved to %s", path)
    except Exception as exc:
        log.warning("Could not save FAISS index: %s", exc)


def load_index(path: str, embeddings: HuggingFaceEmbeddings) -> FAISS:
    """Load a previously saved FAISS index from *path*."""
    return FAISS.load_local(
        path,
        embeddings,
        allow_dangerous_deserialization=True,
    )
