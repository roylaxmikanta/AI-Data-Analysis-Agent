"""
rag/rrf.py
──────────
Reciprocal Rank Fusion (RRF) — merges ranked lists from BM25 and FAISS.

RRF Formula:
    score(doc) = Σ  1 / (k + rank_i)
                  i

where rank_i is the 1-based rank of the document in result list i, and k=60
is a smoothing constant (standard default from the original RRF paper).

Why RRF?
  • No score normalisation needed (works with incomparable BM25 vs cosine scores)
  • Robust: top-ranked docs in ANY list float to the top of the fused list
  • Simple and fast — O(N) per list
"""
from __future__ import annotations

from typing import List, Tuple

from core.logger import get_logger

log = get_logger(__name__)

_RRF_K: int = 60   # standard smoothing constant


def _doc_key(doc: object) -> str:
    """Return a unique string key for a LangChain Document."""
    return getattr(doc, "page_content", str(doc))


def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[object, float]]],
    top_k: int = 10,
) -> List[object]:
    """
    Fuse multiple ranked document lists using Reciprocal Rank Fusion.

    Parameters
    ----------
    ranked_lists : List of lists, where each inner list is a sequence of
                   (Document, score) tuples already sorted by relevance
                   (best first).
    top_k        : Maximum number of documents to return.

    Returns
    -------
    List of unique Document objects, sorted by fused RRF score (best first).
    """
    rrf_scores: dict[str, float]  = {}
    doc_map:    dict[str, object] = {}   # content_key → Document

    for ranked in ranked_lists:
        for rank, (doc, _score) in enumerate(ranked):
            key = _doc_key(doc)
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (_RRF_K + rank + 1)

    # Sort by fused score descending
    sorted_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)
    fused = [doc_map[k] for k in sorted_keys[:top_k]]

    log.debug(
        "RRF: %d lists, %d unique docs → top %d",
        len(ranked_lists), len(rrf_scores), len(fused),
    )
    return fused


def round_robin_interleave(
    docs: List[object],
    entities: List[str],
    top_k: int = 6,
) -> List[object]:
    """
    Pre-Rerank Round Robin for comparison queries.

    Distributes the top-N retrieved documents so that each compared entity is
    represented as equally as possible before the cross-encoder reranks them.
    This prevents one entity from dominating the context window.

    Parameters
    ----------
    docs     : Fused document list (RRF output).
    entities : List of entity strings extracted from the comparison query
               (e.g. ["France", "Croatia"] from "France vs Croatia").
    top_k    : Target number of documents to return.

    Returns
    -------
    Balanced list of documents — at most top_k items.
    """
    if not entities or len(entities) < 2:
        return docs[:top_k]

    # Bin each doc by which entity it mentions (first match wins)
    bins: dict[str, list] = {e: [] for e in entities}
    unmatched: list = []

    for doc in docs:
        text = doc.page_content.lower()
        placed = False
        for entity in entities:
            if entity.lower() in text:
                bins[entity].append(doc)
                placed = True
                break
        if not placed:
            unmatched.append(doc)

    # Round-robin interleave
    result: list = []
    while len(result) < top_k:
        added_any = False
        for entity in entities:
            if bins[entity]:
                result.append(bins[entity].pop(0))
                added_any = True
                if len(result) >= top_k:
                    break
        if not added_any:
            break   # all bins exhausted

    # Fill remaining slots from unmatched
    for doc in unmatched:
        if len(result) >= top_k:
            break
        result.append(doc)

    log.debug(
        "Round-robin: entities=%s → %d balanced docs",
        entities, len(result),
    )
    return result


def extract_comparison_entities(question: str) -> List[str]:
    """
    Extract the two (or more) entities being compared from a comparison query.

    Uses simple pattern matching.  Returns [] if extraction fails.
    """
    import re

    # "A vs B", "A versus B"
    m = re.search(r"(.+?)\s+(?:vs\.?|versus)\s+(.+)", question, re.IGNORECASE)
    if m:
        return [m.group(1).strip(), m.group(2).strip()]

    # "compare A and B" / "difference between A and B"
    m = re.search(
        r"(?:compare|between|comparing)\s+(.+?)\s+and\s+(.+)",
        question, re.IGNORECASE,
    )
    if m:
        return [m.group(1).strip(), m.group(2).strip()]

    return []
