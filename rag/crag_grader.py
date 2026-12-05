"""
rag/crag_grader.py
──────────────────
CRAG (Corrective RAG) Document Grader.

After retrieval, the retrieved documents are graded for relevance to the
user's question in a SINGLE batched LLM call.  The model returns a JSON
array of 0/1 flags (one per document, in order), e.g. ``[1,0,1,1,0]``.
Documents flagged ``0`` are filtered out.

The overall quality score is the fraction of documents that passed grading.
Quality score interpretation (threshold from core/config.py):
  ≥ QUALITY_THRESHOLD  → "High Quality" → proceed to LLM generation
  < QUALITY_THRESHOLD  → "Low Quality"  → trigger Query Rewrite & Retry loop

This grader is only invoked by the pipeline's 2-stage quality gate when the
cross-encoder scores are borderline (see rag/retriever.py).  On ANY failure
it fails open (keeps all docs) so retrieval is never blocked.
"""
from __future__ import annotations

import json
import re
from typing import List, Tuple

from core.config import QUALITY_THRESHOLD
from core.logger import get_logger

log = get_logger(__name__)

# ── Grading prompt (batched) ──────────────────────────────────────────────────

_GRADE_PROMPT = """You are a relevance grader for a RAG system.

Given a USER QUESTION and a numbered list of DOCUMENT CHUNKS, decide for EACH
chunk whether it contains information useful for answering the question.

USER QUESTION: {question}

DOCUMENT CHUNKS:
{chunks}

Respond with ONLY a JSON array of 0/1 integers — one per chunk, in order.
1 = relevant, 0 = not relevant. Example: [1,0,1,1,0]
Do NOT explain. Output only the JSON array."""

# ── Public API ────────────────────────────────────────────────────────────────


def grade_documents(
    question: str,
    docs: list,
    llm,
) -> Tuple[list, float]:
    """
    Grade all retrieved documents with a single batched LLM call.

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

    Fails open: on any error the full *docs* list is kept with score 1.0.
    """
    if not docs:
        return [], 1.0

    from langchain_core.messages import HumanMessage

    total = len(docs)

    # Build the numbered chunk block (preview each chunk to bound tokens).
    chunk_lines: List[str] = []
    for i, doc in enumerate(docs):
        preview = doc.page_content[:600]
        chunk_lines.append(f"[{i}] {preview}")
    chunks_block = "\n\n".join(chunk_lines)

    prompt = _GRADE_PROMPT.format(question=question, chunks=chunks_block)

    try:
        resp = llm.invoke([HumanMessage(content=prompt)])
        raw = resp.content if hasattr(resp, "content") else str(resp)

        flags = _parse_flags(raw, total)

        if flags is None:
            # Could not parse → fail open.
            log.warning("Grader output unparseable, keeping all %d docs", total)
            return list(docs), 1.0

        relevant: list = []
        passed = 0
        for doc, flag in zip(docs, flags):
            if flag:
                relevant.append(doc)
                passed += 1
            else:
                log.debug("Grader rejected chunk (first 80 chars): %r",
                          doc.page_content[:80])

        # If the model rejected everything, treat as "nothing relevant".
        quality_score = passed / total if total > 0 else 1.0
        log.info(
            "CRAG grader: %d/%d docs passed (quality=%.2f) for query %r",
            passed, total, quality_score, question[:50],
        )
        return relevant, quality_score

    except Exception as exc:
        # Fail open: keep the documents if the grading call fails.
        log.warning("Grader LLM call failed, keeping all docs: %s", exc)
        return list(docs), 1.0


def is_high_quality(quality_score: float) -> bool:
    """Return True if quality is at or above the retry threshold."""
    return quality_score >= QUALITY_THRESHOLD


# ── Private helpers ───────────────────────────────────────────────────────────

def _parse_flags(raw: str, expected: int) -> List[int] | None:
    """
    Parse a JSON-ish array of 0/1 flags from *raw*.

    Tolerates surrounding prose and code fences.  Returns a list of exactly
    *expected* ints, or ``None`` if parsing fails / length mismatches.
    """
    if not raw:
        return None

    text = raw.strip()

    # Strip markdown code fences if present.
    text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
    text = re.sub(r"```$", "", text).strip()

    # Try a direct JSON parse first.
    candidate = text
    match = re.search(r"\[[^\[\]]*\]", text)
    if match:
        candidate = match.group(0)

    try:
        parsed = json.loads(candidate)
    except Exception:
        # Last resort: extract all 0/1 digits from the bracketed region.
        digits = re.findall(r"[01]", candidate)
        parsed = [int(d) for d in digits]

    if not isinstance(parsed, list):
        return None

    flags = [1 if int(v) else 0 for v in parsed]
    if len(flags) != expected:
        log.debug("Grader returned %d flags, expected %d", len(flags), expected)
        return None
    return flags