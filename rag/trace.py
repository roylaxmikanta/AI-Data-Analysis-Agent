"""
rag/trace.py
────────────
Retrieval trace — a structured, JSON-safe record of one full pipeline run.

The trace is produced by :func:`rag.retriever.ask_streaming` and surfaced in
the UI inside a collapsible "How I found this" panel.  Every field is chosen
to be JSON-serialisable so it can be stored inside the chat history message.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass
class RetrievalTrace:
    """Diagnostics for a single question → answer pass through the pipeline."""

    # ── Query / intent ──────────────────────────────────────────────────────
    intent: str = ""
    original_query: str = ""
    rewritten_queries: List[str] = field(default_factory=list)

    # ── Retrieval counts ────────────────────────────────────────────────────
    bm25_hits: int = 0
    faiss_hits: int = 0
    rrf_candidates: int = 0
    rerank_top_scores: List[float] = field(default_factory=list)

    # ── Quality gate ────────────────────────────────────────────────────────
    quality_score: float = 0.0
    quality_source: str = "rerank"   # "rerank" | "llm_grader"
    retries: int = 0

    # ── Fallbacks used ──────────────────────────────────────────────────────
    used_pandas: bool = False
    used_web: bool = False

    # ── Per-stage timings (milliseconds) ────────────────────────────────────
    timings_ms: Dict[str, float] = field(default_factory=dict)

    # ── Convenience ─────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        """Return a plain, JSON-safe dict (deep copy of all fields)."""
        return asdict(self)

    @property
    def top_score(self) -> float:
        """Highest rerank score observed (0.0 if none)."""
        return max(self.rerank_top_scores) if self.rerank_top_scores else 0.0

    def summary_line(self) -> str:
        """Compact one-line step summary used by the UI trace panel."""
        parts = [
            f"BM25 ({self.bm25_hits})",
            f"FAISS ({self.faiss_hits})",
            f"RRF ({self.rrf_candidates})",
            f"Rerank (top {len(self.rerank_top_scores)})",
        ]
        line = " + ".join(parts[:2]) + " → " + " → ".join(parts[2:])
        if self.quality_source == "rerank":
            mark = "✓" if self.quality_score >= 0.5 else "✗"
            line += f" → Quality {self.quality_score:.2f} {mark}"
        else:
            line += f" → Quality {self.quality_score:.2f} (grader)"
        if self.retries:
            line += f" → Rewrite #{self.retries} → Retry"
        return line