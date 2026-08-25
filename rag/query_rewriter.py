"""
rag/query_rewriter.py
─────────────────────
Advanced query enhancement for better RAG retrieval quality.

Techniques:
  1. Query Rewriting  — rephrase the question to be retrieval-friendly
  2. HyDE             — Hypothetical Document Embedding:
                        generate a fake answer → embed it → use for retrieval
                        (often finds relevant chunks that direct question misses)
"""
from __future__ import annotations

from typing import List

from core.logger import get_logger

log = get_logger(__name__)

# ── Keywords that suggest web search is needed ────────────────────────────────
# NOTE: Only trigger web search for truly LIVE/EXTERNAL info.
# Sports questions (winner, score, final) should be answered from the dataset.
_WEB_TRIGGER_KEYWORDS = {
    "latest", "recent", "today", "news", "current", "now",
    "this year", "this month", "announce", "confirm", "update",
    "breaking", "just happened",
}

_REWRITE_PROMPT = """Rewrite the following question to make it more precise for \
searching inside a structured tabular dataset (CSV/Excel).
Keep it concise. Return ONLY the rewritten question, no explanation.

Original: {question}
Rewritten:"""

_HYDE_PROMPT = """You are analyzing a dataset with these columns: {columns}
Generate a short realistic data snippet (1-2 sentences like a table row or statistic) \
that would answer this question:
"{question}"
Return ONLY the data snippet, nothing else."""


# ── Public API ────────────────────────────────────────────────────────────────

def rewrite_query(question: str, llm) -> str:
    """
    Rewrite *question* to be more retrieval-friendly.

    Returns original question on any error.
    """
    try:
        from langchain_core.messages import HumanMessage
        resp = llm.invoke([HumanMessage(content=_REWRITE_PROMPT.format(question=question))])
        rewritten = resp.content.strip().strip('"').strip("'")
        if rewritten and rewritten != question and len(rewritten) > 5:
            log.debug("Query rewritten: %r → %r", question[:60], rewritten[:60])
            return rewritten
    except Exception as exc:
        log.debug("Query rewrite failed: %s", exc)
    return question


def generate_hyde(question: str, columns: List[str], llm) -> str:
    """
    Generate a Hypothetical Document for better vector search (HyDE).

    Returns the question itself on any error.
    """
    try:
        from langchain_core.messages import HumanMessage
        cols_preview = ", ".join(str(c) for c in columns[:15])
        prompt = _HYDE_PROMPT.format(columns=cols_preview, question=question)
        resp = llm.invoke([HumanMessage(content=prompt)])
        hyde_doc = resp.content.strip()
        if hyde_doc and len(hyde_doc) > 10:
            log.debug("HyDE generated: %r", hyde_doc[:80])
            return hyde_doc
    except Exception as exc:
        log.debug("HyDE generation failed: %s", exc)
    return question


def needs_web_search(question: str) -> bool:
    """
    Heuristic: does this question likely need live web data?

    Returns True if the question contains web-trigger keywords.
    """
    q_lower = question.lower()
    triggered = any(kw in q_lower for kw in _WEB_TRIGGER_KEYWORDS)
    if triggered:
        log.debug("Web search triggered by keyword match in: %r", question[:60])
    return triggered
