"""
rag/reranker.py
───────────────
Cross-encoder re-ranking for improved RAG precision.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2  (~80 MB, downloaded once)
  — Scores (query, document) pairs and returns relevance scores.
  — Top-k highest-scoring documents are returned.

Falls back to original order if the model is unavailable (e.g., offline).
"""
from __future__ import annotations

from typing import List, Optional

from core.logger import get_logger

log = get_logger(__name__)

_cross_encoder: Optional[object] = None
_load_attempted: bool = False


def _get_cross_encoder():
    """Lazy-load the cross-encoder model (singleton)."""
    global _cross_encoder, _load_attempted
    if _load_attempted:
        return _cross_encoder
    _load_attempted = True
    try:
        from sentence_transformers import CrossEncoder
        _cross_encoder = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            max_length=512,
        )
        log.info("Cross-encoder reranker loaded successfully")
    except Exception as exc:
        log.warning("Cross-encoder unavailable (skipping rerank): %s", exc)
        _cross_encoder = None
    return _cross_encoder


def rerank_docs(query: str, docs: list, top_k: int = 3) -> list:
    """
    Re-rank *docs* by relevance to *query* using a cross-encoder.

    Parameters
    ----------
    query  : The user's question.
    docs   : List of LangChain Document objects.
    top_k  : Maximum number of documents to return.

    Returns
    -------
    Top-*top_k* documents in descending relevance order.
    Falls back to returning the first *top_k* docs if reranker unavailable.
    """
    if not docs:
        return docs

    encoder = _get_cross_encoder()

    if encoder is None:
        log.debug("Reranker not available, returning first %d docs", top_k)
        return docs[:top_k]

    try:
        # Build (query, passage) pairs — truncate to 512 chars for speed
        pairs = [(query, doc.page_content[:512]) for doc in docs]
        scores = encoder.predict(pairs)

        # Sort by score descending, take top_k
        ranked = sorted(zip(scores, docs), key=lambda x: float(x[0]), reverse=True)
        reranked = [doc for _, doc in ranked[:top_k]]

        log.debug("Reranked %d → %d docs (top score=%.3f)", len(docs), len(reranked), float(ranked[0][0]))
        return reranked

    except Exception as exc:
        log.warning("Reranking failed, using original order: %s", exc)
        return docs[:top_k]
