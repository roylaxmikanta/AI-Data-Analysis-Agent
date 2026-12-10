"""
rag/embedder.py
───────────────
Returns a cached HuggingFaceEmbeddings instance (process-wide cache).
The model (~90 MB) is downloaded on first run and cached by sentence-transformers.
"""
from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from core.config import EMBEDDING_MODEL
from core.logger import get_logger

log = get_logger(__name__)


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load and cache the HuggingFace embedding model (one per process)."""
    log.info("Loading embedding model: %s", EMBEDDING_MODEL)
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    log.info("Embedding model loaded successfully.")
    return embeddings