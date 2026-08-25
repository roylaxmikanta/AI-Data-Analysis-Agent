"""
rag/retriever.py
────────────────
Advanced Hybrid RAG Pipeline:

  User Query
      │
      ▼
  [1. Intent Router]          ─ new_query / follow_up / comparison
      │
      ▼
  [2. Hybrid Retrieval]
      ├─ Keyword Search  → BM25 Sparse Index
      └─ Semantic Search → FAISS Vector Store
      │
      ▼
  [3. Reciprocal Rank Fusion (RRF)]   ─ merges BM25 + FAISS rankings
      │
      ▼
  [4. Is Comparison Query?]
      ├─ Yes → Pre-Rerank Round Robin (balanced docs per entity)
      └─ No  → Top N Candidates
      │
      ▼
  [5. Cross-Encoder Reranker]   ─ ms-marco-MiniLM-L-6-v2
      │
      ▼
  [6. CRAG Document Grader]     ─ LLM grades each doc: relevant / not
      │
      ▼
  [7. Context Quality Check]
      ├─ Low Quality → Query Rewrite & Retry (max 2 retries, back to step 2)
      └─ High Quality → proceed
      │
      ▼
  [8. Pandas Direct Query]      ─ LLM writes + executes pandas expression
      │
      ▼
  [9. Tavily Web Search]        ─ only for live/external keywords
      │
      ▼
  [10. Build Context with Citations]
      │
      ▼
  [11. Groq LLaMA-3.3-70b Streaming]
      │
      ▼
  [12. Streamed Response with Citations]
"""
from __future__ import annotations

import re
from typing import Dict, Generator, List, Optional, Tuple

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from core.config import (
    ENABLE_WEB_SEARCH,
    FAISS_TOP_K,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    TAVILY_API_KEY,
)
from core.logger import get_logger
from rag.bm25_index import BM25Index
from rag.crag_grader import grade_documents, is_high_quality
from rag.intent_router import enrich_follow_up, route_intent
from rag.reranker import rerank_docs
from rag.rrf import extract_comparison_entities, reciprocal_rank_fusion, round_robin_interleave

log = get_logger(__name__)

# ── Pipeline constants ────────────────────────────────────────────────────────
_BM25_K:    int = 10   # BM25 candidates to fetch
_FAISS_K:   int = 10   # FAISS candidates to fetch
_RRF_TOP_K: int = 12   # RRF output size before reranking
_FINAL_K:   int = 5    # docs kept after cross-encoder rerank
_MAX_CHUNK_CHARS: int = 1200
_MAX_RETRIES: int = 2  # max query-rewrite-retry loops

# ── Prompts ───────────────────────────────────────────────────────────────────

_PROMPT_TEMPLATE = """\
You are a precise data analyst. Answer using ONLY the context below.

{context}

RULES (strictly follow):
- Write a clear, natural, complete single-sentence answer (e.g., "Croatia lost the 2018 World Cup final match.").
- NO preamble like "Based on the data..." or "According to the context...".
- Do NOT include any brackets, tags, or citations like [Pandas Result], [Source 1], [1], or 【Pandas Result】 in your answer.
- Keep the response clean, direct, and limited to 1 sentence (or 2 short sentences for complex comparisons).
- If [Pandas Result] is present, use it as your primary answer source.
- If context states "No relevant data found in the dataset or web search", answer EXACTLY: "Answer not found in dataset or web search."

Question: {question}

Answer:"""

_REWRITE_PROMPT = """\
Rewrite the following question to improve retrieval from a structured tabular dataset.
Make it more specific and keyword-rich.
Return ONLY the rewritten question, nothing else.

Original: {question}
Rewritten:"""

_PANDAS_PROMPT = """\
You are a pandas expert. Write a single Python expression to answer the question.

DataFrame info:
  Columns : {columns}
  Dtypes  : {dtypes}
  Shape   : {shape}
  Sample (first 3 rows):
{sample}

Question: "{question}"

Rules:
- Write ONLY a single Python expression (no imports, no assignments, no print)
- The DataFrame variable is `df`
- To find a winner/loser: compare score columns, find the row with highest/lowest value
- Return: CANNOT_ANSWER  if the question truly cannot be answered with pandas

Expression:"""

# ── Web-search triggers (only genuinely live/external info) ───────────────────
_WEB_TRIGGER_KEYWORDS = {
    "latest", "recent", "today", "news", "current",
    "this year", "this month", "announce", "breaking", "just happened",
}


# ── Public API ────────────────────────────────────────────────────────────────

def build_rag_chain(
    vector_store: FAISS,
    df: Optional[pd.DataFrame] = None,
    chunks: Optional[List[str]] = None,
) -> Dict:
    """
    Build the full hybrid RAG pipeline object.

    Parameters
    ----------
    vector_store : FAISS dense index.
    df           : Original DataFrame for pandas direct queries.
    chunks       : Raw text chunks used to build BM25 index.

    Returns
    -------
    dict with keys: retriever, llm, df, bm25
    """
    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model=GROQ_MODEL,
        temperature=LLM_TEMPERATURE,
        max_tokens=min(LLM_MAX_TOKENS, 1024),
        streaming=True,
    )

    # FAISS retriever (basic similarity — RRF handles diversity)
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": _FAISS_K},
    )

    # BM25 sparse index — built over all FAISS-stored documents
    bm25: Optional[BM25Index] = None
    try:
        all_docs = vector_store.docstore._dict.values()   # type: ignore[attr-defined]
        bm25 = BM25Index(list(all_docs))
    except Exception as exc:
        log.warning("BM25 index build failed (will use FAISS-only): %s", exc)

    log.info(
        "Hybrid RAG chain built: model=%s | FAISS k=%d | BM25=%s | df=%s",
        GROQ_MODEL, _FAISS_K,
        "✓" if bm25 else "✗",
        f"{df.shape[0]}×{df.shape[1]}" if df is not None else "None",
    )
    return {"retriever": retriever, "llm": llm, "df": df, "bm25": bm25}


def ask_streaming(
    rag_obj: Dict,
    question: str,
    history: Optional[List[dict]] = None,
) -> Tuple[Generator[str, None, None], List[str], str, List[dict]]:
    """
    Run the full hybrid RAG pipeline and return a streaming generator.

    Pipeline:
      Intent Router → Hybrid Retrieval → RRF → Comparison Branch →
      Cross-Encoder → CRAG Grader → Quality Check/Retry →
      Pandas → Tavily → Context Builder → LLM Stream

    Returns
    -------
    stream       : Generator yielding string tokens
    sources      : List of raw source chunk strings (for citations)
    source_type  : Label: "dataset" | "pandas+dataset" | "web" | etc.
    web_results  : List of Tavily result dicts (may be empty)
    """
    retriever = rag_obj["retriever"]
    llm       = rag_obj["llm"]
    df        = rag_obj.get("df")
    bm25      = rag_obj.get("bm25")
    history   = history or []

    # ── Step 1: Intent routing ────────────────────────────────────────────────
    intent = route_intent(question, history)
    log.info("Intent: %s for query %r", intent, question[:50])

    # Enrich follow-up queries with prior context
    retrieval_query = question
    if intent == "follow_up":
        retrieval_query = enrich_follow_up(question, history)

    # ── Steps 2–7: Hybrid retrieval + CRAG with retry loop ───────────────────
    source_docs = _hybrid_retrieve_with_crag(
        question=question,
        retrieval_query=retrieval_query,
        intent=intent,
        retriever=retriever,
        bm25=bm25,
        llm=llm,
    )
    sources: List[str] = [doc.page_content for doc in source_docs]

    # ── Step 8: Pandas direct query ───────────────────────────────────────────
    pandas_result: Optional[str] = None
    if df is not None:
        pandas_result = _pandas_query(question, df, llm)

    # ── Step 9: Tavily web search fallback ────────────────────────────────────
    web_results: List[dict] = []
    web_context: str = ""
    should_search_web = (
        ENABLE_WEB_SEARCH
        and bool(TAVILY_API_KEY)
        and (not sources)
        and (pandas_result is None)
    )
    if should_search_web:
        log.info("Dataset & pandas yielded no result for %r. Triggering web search fallback…", question[:60])
        web_results, web_context = _tavily_search(question)

    # ── Step 10: Build context with numbered citations ────────────────────────
    context_parts: List[str] = []
    citation_idx = 1

    if pandas_result:
        context_parts.append(f"[Pandas Result]\n{pandas_result}")

    for doc in source_docs:
        text = doc.page_content
        if len(text) > _MAX_CHUNK_CHARS:
            text = text[:_MAX_CHUNK_CHARS] + "…"
        context_parts.append(f"[Source {citation_idx}]\n{text}")
        citation_idx += 1

    if web_context:
        context_parts.append(f"[Source {citation_idx} — Web]\n{web_context}")

    context = (
        "\n\n---\n\n".join(context_parts)
        if context_parts
        else "No relevant data found in the dataset or web search."
    )

    # ── Classify source for badge ─────────────────────────────────────────────
    source_type = _classify_source(
        has_pandas=bool(pandas_result),
        has_docs=bool(sources),
        has_web=bool(web_results),
    )

    # ── Step 11: Build streaming generator ───────────────────────────────────
    prompt_text = _PROMPT_TEMPLATE.format(context=context, question=question)

    _TAG_CLEANER = re.compile(r"[\s]*[\[【](?:Pandas Result|Source\s*\d*|\d+)[\]】]", re.IGNORECASE)

    def _stream() -> Generator[str, None, None]:
        try:
            for chunk in llm.stream([HumanMessage(content=prompt_text)]):
                if hasattr(chunk, "content") and chunk.content:
                    cleaned_token = _TAG_CLEANER.sub("", chunk.content)
                    if cleaned_token:
                        yield cleaned_token
        except Exception as exc:
            log.warning("LLM streaming error (%s), falling back to groq/compound…", exc)
            try:
                fallback_llm = ChatGroq(
                    api_key=GROQ_API_KEY,
                    model="groq/compound",
                    temperature=LLM_TEMPERATURE,
                    max_tokens=min(LLM_MAX_TOKENS, 1024),
                    streaming=True,
                )
                for chunk in fallback_llm.stream([HumanMessage(content=prompt_text)]):
                    if hasattr(chunk, "content") and chunk.content:
                        cleaned_token = _TAG_CLEANER.sub("", chunk.content)
                        if cleaned_token:
                            yield cleaned_token
            except Exception as exc2:
                log.exception("LLM fallback streaming error: %s", exc2)
                yield f"\n\n⚠️ Error during generation: {exc2}"

    log.info(
        "Pipeline complete: intent=%s | docs=%d | pandas=%s | web=%s | source=%s",
        intent, len(source_docs),
        "✓" if pandas_result else "✗",
        "✓" if web_results   else "✗",
        source_type,
    )

    return _stream(), sources, source_type, web_results


# ── Private helpers ───────────────────────────────────────────────────────────

def _hybrid_retrieve_with_crag(
    question: str,
    retrieval_query: str,
    intent: str,
    retriever,
    bm25: Optional[BM25Index],
    llm,
    _retry: int = 0,
) -> list:
    """
    Steps 2–7: Hybrid retrieval → RRF → Comparison branch → Rerank → CRAG → Quality check.
    On low quality: rewrite query and retry (up to _MAX_RETRIES times).
    """
    # ── Step 2: Hybrid retrieval ─────────────────────────────────────────────
    ranked_faiss: List[Tuple] = []
    ranked_bm25:  List[Tuple] = []

    try:
        faiss_docs = retriever.invoke(retrieval_query)
        ranked_faiss = [(doc, 1.0) for doc in faiss_docs]   # FAISS doesn't return scores here
    except Exception as exc:
        log.warning("FAISS retrieval error: %s", exc)

    if bm25 is not None:
        try:
            ranked_bm25 = bm25.search(retrieval_query, k=_BM25_K)
        except Exception as exc:
            log.warning("BM25 retrieval error: %s", exc)

    # ── Step 3: Reciprocal Rank Fusion ───────────────────────────────────────
    all_lists = []
    if ranked_faiss:
        all_lists.append(ranked_faiss)
    if ranked_bm25:
        all_lists.append(ranked_bm25)

    if all_lists:
        fused_docs = reciprocal_rank_fusion(all_lists, top_k=_RRF_TOP_K)
    else:
        fused_docs = [doc for doc, _ in ranked_faiss[:_RRF_TOP_K]]

    # ── Step 4: Comparison query branch ─────────────────────────────────────
    if intent == "comparison":
        entities = extract_comparison_entities(question)
        if entities:
            log.info("Comparison query: entities=%s", entities)
            fused_docs = round_robin_interleave(fused_docs, entities, top_k=_RRF_TOP_K)

    # ── Step 5: Cross-encoder reranker ───────────────────────────────────────
    reranked = rerank_docs(question, fused_docs, top_k=_FINAL_K)

    # ── Step 6: CRAG document grader ─────────────────────────────────────────
    graded_docs, quality_score = grade_documents(question, reranked, llm)

    # ── Step 7: Context quality check + retry ────────────────────────────────
    if not is_high_quality(quality_score) and _retry < _MAX_RETRIES:
        log.info(
            "Low quality context (score=%.2f). Rewriting query and retrying (attempt %d/%d)…",
            quality_score, _retry + 1, _MAX_RETRIES,
        )
        rewritten = _rewrite_query(question, llm)
        return _hybrid_retrieve_with_crag(
            question=rewritten,
            retrieval_query=rewritten,
            intent=intent,
            retriever=retriever,
            bm25=bm25,
            llm=llm,
            _retry=_retry + 1,
        )

    # If quality is low after retries, return empty list so web search fallback triggers
    final_docs = graded_docs if is_high_quality(quality_score) else []
    log.info(
        "Retrieved %d docs after grading (quality=%.2f, retries=%d)",
        len(final_docs), quality_score, _retry,
    )
    return final_docs


def _rewrite_query(question: str, llm) -> str:
    """Rewrite the query for better retrieval when quality is low."""
    try:
        prompt = _REWRITE_PROMPT.format(question=question)
        resp = llm.invoke([HumanMessage(content=prompt)])
        rewritten = resp.content.strip().strip('"').strip("'")
        if rewritten and rewritten != question and len(rewritten) > 5:
            log.info("Query rewritten: %r → %r", question[:60], rewritten[:60])
            return rewritten
    except Exception as exc:
        log.debug("Query rewrite failed: %s", exc)
    return question


def _pandas_query(question: str, df: pd.DataFrame, llm) -> Optional[str]:
    """
    Ask the LLM to generate a pandas expression, execute it safely,
    and return a formatted result string — or None on any failure.
    """
    try:
        import numpy as np

        sample  = df.head(3).to_string(max_cols=12)
        dtypes  = {col: str(dt) for col, dt in df.dtypes.items()}

        prompt = _PANDAS_PROMPT.format(
            columns=list(df.columns),
            dtypes=dtypes,
            shape=df.shape,
            sample=sample,
            question=question,
        )

        resp = llm.invoke([HumanMessage(content=prompt)])
        code: str = resp.content.strip()

        # Strip markdown fences
        code = re.sub(r"^```[a-z]*\n?", "", code, flags=re.MULTILINE)
        code = re.sub(r"```$", "", code).strip()

        if not code or "CANNOT_ANSWER" in code or len(code) > 500:
            return None

        namespace = {"df": df.copy(), "pd": pd, "np": np}
        result = eval(code, namespace)   # noqa: S307

        if result is None:
            return None
        if hasattr(result, "__len__") and len(result) == 0:
            return None

        result_str = result.to_string() if hasattr(result, "to_string") else str(result)

        if len(result_str) > 2000:
            result_str = result_str[:2000] + "\n…(truncated)"

        log.info("Pandas query OK: `%s` → %d chars", code[:80], len(result_str))
        return f"Code: `{code}`\n\n{result_str}"

    except Exception as exc:
        log.debug("Pandas query failed silently: %s", exc)
        return None


def _tavily_search(question: str) -> Tuple[List[dict], str]:
    """Search the web via Tavily. Returns (results, context_string)."""
    try:
        from tavily import TavilyClient   # type: ignore[import]

        client   = TavilyClient(api_key=TAVILY_API_KEY)
        response = client.search(query=question, max_results=3, search_depth="basic")
        results  = response.get("results", [])

        if not results:
            return [], ""

        parts: List[str] = []
        for r in results:
            title   = r.get("title", "Web Result")
            content = r.get("content", "")[:600]
            url     = r.get("url", "")
            parts.append(f"Source: {title}\nURL: {url}\n{content}")

        log.info("Tavily: %d results for %r", len(results), question[:60])
        return results, "\n\n".join(parts)

    except Exception as exc:
        log.warning("Tavily search failed: %s", exc)
        return [], ""


def _classify_source(has_pandas: bool, has_docs: bool, has_web: bool) -> str:
    """Return a human-readable source type label."""
    if has_pandas and has_web:
        return "pandas+web"
    if has_pandas:
        return "pandas+dataset"
    if has_web and has_docs:
        return "dataset+web"
    if has_web:
        return "web"
    if has_docs:
        return "dataset"
    return "unknown"
