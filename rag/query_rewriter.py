"""
rag/query_rewriter.py
─────────────────────
Advanced query enhancement for better RAG retrieval quality.

Techniques:
  1. Query Rewriting  — rephrase the question to be retrieval-friendly.
                        Schema-aware: the DataFrame's column names and a few
                        sample values per categorical column are injected into
                        the prompt so the LLM can map natural phrasing
                        ("who won") onto real columns ("Winner").
  2. HyDE             — Hypothetical Document Embedding:
                        generate a fake answer → embed it → use for retrieval
                        (often finds relevant chunks that a direct question
                        misses).
  3. Decomposition    — split a complex question into 2–3 sub-questions.

All functions fail safe and return the original question on any error.
"""
from __future__ import annotations

from typing import List, Optional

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

Dataset columns: {columns}
{sample_block}
Use the exact column names and category values above when they are relevant \
(e.g. map "who won" to the "{winner_hint}" column). Keep it concise and \
keyword-rich. Return ONLY the rewritten question, no explanation.

Original: {question}
Rewritten:"""

_HYDE_PROMPT = """You are analyzing a dataset with these columns: {columns}
Generate a short realistic data snippet (1-2 sentences like a table row or statistic) \
that would answer this question:
"{question}"
Return ONLY the data snippet, nothing else."""

_DECOMPOSE_PROMPT = """Break the following question about a tabular dataset into \
2-3 simpler, self-contained sub-questions that together answer it.
Dataset columns: {columns}
Return ONLY the sub-questions, one per line, no numbering, no explanation.

Question: {question}
Sub-questions:"""


# ── Public API ────────────────────────────────────────────────────────────────

def rewrite_query(
    question: str,
    llm,
    columns: Optional[List[str]] = None,
    sample_values: Optional[dict] = None,
) -> str:
    """
    Rewrite *question* to be more retrieval-friendly (schema-aware).

    Parameters
    ----------
    question      : The original question.
    llm           : LangChain-compatible LLM.
    columns       : DataFrame column names (optional).
    sample_values : Mapping of categorical column → 3–5 sample values
                    (optional).

    Returns the rewritten question, or the original on any error.
    """
    try:
        from langchain_core.messages import HumanMessage

        cols = list(columns) if columns else []
        cols_preview = ", ".join(str(c) for c in cols[:20]) or "(unknown)"

        sample_block = _build_sample_block(sample_values)
        winner_hint = _guess_winner_hint(cols)

        prompt = _REWRITE_PROMPT.format(
            columns=cols_preview,
            sample_block=sample_block,
            winner_hint=winner_hint,
            question=question,
        )
        resp = llm.invoke([HumanMessage(content=prompt)])
        rewritten = resp.content.strip().strip('"').strip("'")
        if rewritten and rewritten != question and len(rewritten) > 5:
            log.info("Query rewritten: %r → %r", question[:60], rewritten[:60])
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
            log.info("HyDE generated: %r", hyde_doc[:80])
            return hyde_doc
    except Exception as exc:
        log.debug("HyDE generation failed: %s", exc)
    return question


def decompose_query(question: str, columns: Optional[List[str]], llm) -> List[str]:
    """
    Split *question* into 2–3 simpler sub-questions.

    Returns a list of sub-questions; on any error returns ``[question]``.
    """
    try:
        from langchain_core.messages import HumanMessage
        cols_preview = ", ".join(str(c) for c in (columns or [])[:20]) or "(unknown)"
        prompt = _DECOMPOSE_PROMPT.format(columns=cols_preview, question=question)
        resp = llm.invoke([HumanMessage(content=prompt)])
        lines = [
            ln.strip().lstrip("-*• ").strip()
            for ln in resp.content.splitlines()
            if ln.strip()
        ]
        subs = [ln for ln in lines if len(ln) > 5][:3]
        if subs:
            log.info("Query decomposed into %d sub-questions", len(subs))
            return subs
    except Exception as exc:
        log.debug("Query decomposition failed: %s", exc)
    return [question]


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


# ── Private helpers ───────────────────────────────────────────────────────────

def _build_sample_block(sample_values: Optional[dict]) -> str:
    """Render a compact 'col: v1 | v2 | v3' block for the prompt."""
    if not sample_values:
        return ""
    parts: List[str] = []
    for col, values in list(sample_values.items())[:12]:
        vals = [str(v) for v in list(values)[:5]]
        if vals:
            parts.append(f"{col}: " + " | ".join(vals))
    return "Sample values: " + "; ".join(parts) if parts else ""


def _guess_winner_hint(columns: List[str]) -> str:
    """Best-effort guess of a 'winner'-like column name for the prompt hint."""
    for col in columns:
        if "winner" in str(col).lower():
            return str(col)
    return "winner"