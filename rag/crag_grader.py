"""
rag/crag_grader.py
──────────────────
CRAG (Corrective RAG) Document Grader.

After retrieval, each document is graded for relevance to the user's question.
Documents that are NOT relevant are filtered out.  The overall quality score
is the fraction of documents that passed grading.

Quality score interpretation:
  ≥ 0.5  → "High Quality" → proceed to LLM generation
  < 0.5  → "Low Quality"  → trigger Query Rewrite & Retry loop

The grader uses a fast, structured LLM call with a binary yes/no output.
It falls back to accepting all docs if the LLM call fails, to avoid blocking.
"""
from __future__ import annotations

from typing import List, Tuple

from core.logger import get_logger

log = get_logger(__name__)

# ── Grading prompt ────────────────────────────────────────────────────────────

_GRADE_PROMPT = """You are a relevance grader for a RAG system.

Given a USER QUESTION and a DOCUMENT CHUNK, decide if the chunk contains
information that is useful for answering the question.

USER QUESTION: {question}

DOCUMENT CHUNK:
{chunk}

Respond with EXACTLY one word: "yes" if the chunk is relevant, "no" if not.
Do NOT explain. Output only: yes  OR  no"""

# ── Quality threshold ─────────────────────────────────────────────────────────

QUALITY_THRESHOLD: float = 0.4   # at least 40 % of docs must pass

# ── Public API ────────────────────────────────────────────────────────────────


def grade_documents(
    question: str,
    docs: list,
    llm,
) -> Tuple[list, float]:
    """
    Grade each retrieved document for relevance to *question*.

    Parameters
    ----------
    question : The user's (possibly rewritten) question.
    docs     : List of LangChain Document objects.
    llm      : Instantiated LangChain-compatible LLM (ChatGroq).

    Returns
    -------
    (relevant_docs, quality_score)
      relevant_docs  : Subset of *docs* that passed grading.
      quality_score  : Float 0.0–1.0 (fraction relevant).
                       Returns 1.0 if docs list is empty (nothing to grade).
    """
    if not docs:
        return [], 1.0

    from langchain_core.messages import HumanMessage

    relevant: list = []
    total = len(docs)
    passed = 0

    for doc in docs:
        chunk_preview = doc.page_content[:600]
        prompt = _GRADE_PROMPT.format(question=question, chunk=chunk_preview)

        try:
            resp = llm.invoke([HumanMessage(content=prompt)])
            verdict = resp.content.strip().lower()

            # Accept "yes" responses (tolerate slight model verbosity)
            if verdict.startswith("yes"):
                relevant.append(doc)
                passed += 1
            else:
                log.debug("Grader rejected chunk (first 80 chars): %r", chunk_preview[:80])

        except Exception as exc:
            # Fail open: keep the document if grading call fails
            log.warning("Grader LLM call failed, keeping doc: %s", exc)
            relevant.append(doc)
            passed += 1

    quality_score = passed / total if total > 0 else 1.0
    log.info(
        "CRAG grader: %d/%d docs passed (quality=%.2f) for query %r",
        passed, total, quality_score, question[:50],
    )
    return relevant, quality_score


def is_high_quality(quality_score: float) -> bool:
    """Return True if quality is above the retry threshold."""
    return quality_score >= QUALITY_THRESHOLD
