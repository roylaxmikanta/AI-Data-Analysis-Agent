"""
rag/reranker.py
───────────────
Cross-encoder re-ranking for improved RAG precision.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2  (~80 MB, downloaded once)
  — Scores (query, document) pairs and returns relevance logits.
  — The full chunk is scored (token truncation happens inside the
    CrossEncoder via ``max_length=512``, NOT by slicing characters).
  — Raw logits are converted to a 0–1 score with a sigmoid so the
    quality gate (see core/config.py) can reason about them.

Falls back to the original order if the model is unavailable (e.g. offline).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from core.logger import get_logger

log = get_logger(__name__)

_cross_encoder: Optional[object] = None
_load_attempted: bool = False

# Batch size for CrossEncoder.predict — keeps memory bounded on CPU.
_BATCH_SIZE: int = 16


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


def _sigmoid(x: float) -> float:
    """Numerically-stable logistic sigmoid mapping logits → (0, 1)."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def rerank_with_scores(
    query: str,
    docs: list,
    top_k: int = 3,
) -> List[Tuple[object, float]]:
    """
    Re-rank *docs* by relevance to *query* and return ``(doc, score)`` pairs.

    Parameters
    ----------
    query : The user's question.
    docs  : List of LangChain Document objects.
    top_k : Maximum number of documents to return.

    Returns
    -------
    List of ``(Document, normalised_score)`` tuples in descending score order.
    ``normalised_score`` is a sigmoid-mapped 0–1 value (higher = better).
    Falls back to the first *top_k* docs (score 0.0) if the reranker is
    unavailable.
    """
    if not docs:
        return []

    encoder = _get_cross_encoder()

    if encoder is None:
        log.debug("Reranker not available, returning first %d docs", top_k)
        return [(doc, 0.0) for doc in docs[:top_k]]

    try:
        # Score the FULL chunk — the CrossEncoder truncates by tokens
        # (max_length=512), not by characters.
        pairs = [(query, doc.page_content) for doc in docs]
        raw_scores = encoder.predict(pairs, batch_size=_BATCH_SIZE)

        scored: List[Tuple[object, float]] = []
        for doc, raw in zip(docs, raw_scores):
            logit = float(raw)
            scored.append((doc, _sigmoid(logit)))

        # Sort by normalised score descending, take top_k
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:top_k]

        if top:
            log.debug(
                "Reranked %d → %d docs (top logit=%.3f, top score=%.3f)",
                len(docs), len(top),
                float(raw_scores[docs.index(top[0][0])]) if top[0][0] in docs else 0.0,
                top[0][1],
            )
        return top

    except Exception as exc:
        log.warning("Reranking failed, using original order: %s", exc)
        return [(doc, 0.0) for doc in docs[:top_k]]


def rerank_docs(query: str, docs: list, top_k: int = 3) -> list:
    """
    Thin compatibility wrapper around :func:`rerank_with_scores`.

    Returns only the re-ordered documents (no scores).
    """
    return [doc for doc, _score in rerank_with_scores(query, docs, top_k=top_k)]