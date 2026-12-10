"""
rag/vector_store.py
───────────────────
Builds, saves, and loads a FAISS vector store from text chunks.

The index is cached in a process-wide dict keyed by file hash so re-uploading
the same file reuses the existing index without rebuilding (no Streamlit).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from core.logger import get_logger

log = get_logger(__name__)

# ── Index persistence directory ──────────────────────────────────────────────
_INDEX_DIR = Path(__file__).resolve().parent.parent / ".faiss_cache"
_INDEX_DIR.mkdir(exist_ok=True)

# Process-wide in-memory cache: file_hash -> FAISS
_INDEX_CACHE: Dict[str, FAISS] = {}


# ── Public API ────────────────────────────────────────────────────────────────

def get_or_build_index(
    chunks: List[str],
    embeddings: HuggingFaceEmbeddings,
    file_hash: str,
) -> FAISS:
    """
    Return a FAISS vector store for *chunks*.

    Strategy (fastest to slowest):
      1. In-memory cache hit           → return immediately
      2. Serialised index on disk      → load and cache
      3. Build from scratch            → embed, save, cache
    """
    if file_hash in _INDEX_CACHE:
        log.debug("FAISS index served from memory (hash=%s)", file_hash)
        return _INDEX_CACHE[file_hash]

    index_path = _INDEX_DIR / file_hash
    if index_path.exists():
        try:
            index = load_index(str(index_path), embeddings)
            _INDEX_CACHE[file_hash] = index
            log.info("FAISS index loaded from disk (hash=%s)", file_hash)
            return index
        except Exception as exc:
            log.warning("Disk index load failed (%s) — rebuilding: %s", file_hash, exc)

    index = build_faiss_index(chunks, embeddings)
    save_index(index, str(index_path))
    _INDEX_CACHE[file_hash] = index
    log.info("FAISS index built and cached (hash=%s, chunks=%d)", file_hash, len(chunks))
    return index


def build_faiss_index(chunks: List[str], embeddings: HuggingFaceEmbeddings) -> FAISS:
    """Embed *chunks* and return a FAISS vector store."""
    log.info("Building FAISS index from %d chunks…", len(chunks))
    return FAISS.from_texts(chunks, embeddings)


def save_index(index: FAISS, path: str) -> None:
    """Persist the FAISS index to *path*."""
    try:
        index.save_local(path)
        log.info("FAISS index saved to %s", path)
    except Exception as exc:
        log.warning("Could not save FAISS index: %s", exc)


def load_index(path: str, embeddings: HuggingFaceEmbeddings) -> FAISS:
    """Load a previously saved FAISS index."""
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)


def clear_index_cache() -> None:
    """Drop the in-memory index cache (used by tests)."""
    _INDEX_CACHE.clear()