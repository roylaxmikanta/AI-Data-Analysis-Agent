"""
rag/intent_router.py
─────────────────────
Intent Router — classifies incoming user query to determine pipeline behavior.

Intent categories:
  • "new_query"    — a fresh question about the dataset (default path)
  • "follow_up"    — references previous conversation context ("what about...", "also...")
  • "comparison"   — comparing two or more entities ("X vs Y", "compare A and B")

The intent determines retrieval strategy:
  • comparison → Pre-Rerank Round Robin (balanced docs from each entity)
  • follow_up  → query is enriched with last assistant turn before retrieval
  • new_query  → standard hybrid retrieval path
"""
from __future__ import annotations

import re
from typing import List

from core.logger import get_logger

log = get_logger(__name__)

# ── Regex patterns ────────────────────────────────────────────────────────────

_COMPARISON_PATTERNS = [
    r"\bvs\.?\b",
    r"\bversus\b",
    r"\bcompare\b",
    r"\bcomparison\b",
    r"\bdifference between\b",
    r"\bwhich is (better|higher|lower|more|less|faster|slower)\b",
    r"\bbetween .+ and .+\b",
    r"\b(better|worse|higher|lower) than\b",
]

_FOLLOW_UP_PATTERNS = [
    r"^(what about|how about|and what|also|additionally|furthermore|what else)",
    r"^(can you|could you|please) (also|also show|elaborate|explain more|expand)",
    r"\b(it|this|that|they|those|these|the same|the above)\b",
    r"^(show me more|tell me more|give me more|any more)",
]

_COMPARISON_RE = re.compile("|".join(_COMPARISON_PATTERNS), re.IGNORECASE)
_FOLLOW_UP_RE  = re.compile("|".join(_FOLLOW_UP_PATTERNS), re.IGNORECASE)


# ── Public API ────────────────────────────────────────────────────────────────

def route_intent(
    question: str,
    history: List[dict] | None = None,
) -> str:
    """
    Classify the query intent.

    Parameters
    ----------
    question : The raw user question.
    history  : Prior conversation messages (list of dicts with 'role'/'content').

    Returns
    -------
    str — one of: "new_query", "follow_up", "comparison"
    """
    q = question.strip()

    # 1. Comparison check (highest priority)
    if _COMPARISON_RE.search(q):
        log.debug("Intent: comparison detected for %r", q[:60])
        return "comparison"

    # 2. Follow-up check (only meaningful if there is prior history)
    has_history = bool(history and len(history) >= 2)
    if has_history and _FOLLOW_UP_RE.search(q):
        log.debug("Intent: follow_up detected for %r", q[:60])
        return "follow_up"

    # 3. Short queries with prior context → likely follow-up
    if has_history and len(q.split()) <= 5:
        log.debug("Intent: short query with history → follow_up for %r", q[:60])
        return "follow_up"

    log.debug("Intent: new_query for %r", q[:60])
    return "new_query"


def enrich_follow_up(question: str, history: List[dict]) -> str:
    """
    For follow-up queries, prepend the last assistant turn as context so the
    retrieval query is self-contained.

    Returns the enriched query string.
    """
    if not history:
        return question

    # Find last assistant message
    last_assistant = ""
    for msg in reversed(history):
        if msg.get("role") == "assistant":
            last_assistant = msg.get("content", "")[:300]
            break

    if not last_assistant:
        return question

    enriched = f"Context from previous answer: {last_assistant}\n\nNew question: {question}"
    log.debug("Follow-up query enriched: %r", enriched[:80])
    return enriched
