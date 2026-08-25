"""
rag/bm25_index.py
─────────────────
BM25 sparse keyword search index over dataset text chunks.

BM25 (Best Match 25) is a bag-of-words retrieval function that ranks documents
based on term frequency and inverse document frequency.  Unlike FAISS (which uses
dense semantic vectors), BM25 excels at exact keyword matching.

Combining BM25 + FAISS via Reciprocal Rank Fusion gives Hybrid Retrieval:
  - BM25 catches keyword-exact matches (e.g. specific column names, values)
  - FAISS catches semantic similarity (e.g. synonyms, rephrased questions)
"""
from __future__ import annotations

from typing import List, Tuple

from core.logger import get_logger

log = get_logger(__name__)


class BM25Index:
    """
    Lightweight BM25 sparse index over a list of LangChain Document objects.

    Parameters
    ----------
    docs : List of LangChain Document objects (from FAISS vector store).
    """

    def __init__(self, docs: list) -> None:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise ImportError(
                "rank-bm25 is required for BM25 retrieval. "
                "Run: pip install rank-bm25"
            )

        self.docs = docs
        tokenized = [self._tokenize(doc.page_content) for doc in docs]
        self._bm25 = BM25Okapi(tokenized)
        log.info("BM25 index built: %d documents", len(docs))

    # ── Public API ────────────────────────────────────────────────────────────

    def search(self, query: str, k: int = 10) -> List[Tuple[object, float]]:
        """
        Search the BM25 index for *query*.

        Returns
        -------
        List of (Document, score) tuples, sorted by BM25 score descending.
        Only documents with score > 0 are returned.
        """
        import numpy as np

        tokens = self._tokenize(query)
        scores = self._bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:k]

        results = [
            (self.docs[i], float(scores[i]))
            for i in top_indices
            if scores[i] > 0
        ]
        log.debug("BM25 search: query=%r → %d results", query[:50], len(results))
        return results

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple whitespace + lowercase tokenizer."""
        return text.lower().split()
