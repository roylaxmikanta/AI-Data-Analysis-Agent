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
  [2. Hybrid Retrieval]       ─ BM25 (sparse) + FAISS (dense, with scores)
      │
      ▼
  [3. Reciprocal Rank Fusion] ─ merges every ranked list (original + rewrites)
      │
      ▼
  [4. Comparison branch]      ─ pre-rerank round robin per entity (if comparison)
      │
      ▼
  [5. Cross-Encoder Rerank]   ─ ms-marco-MiniLM-L-6-v2, full chunk, 0–1 scores
      │
      ▼
  [6. Quality Gate (2-stage)]
      ├─ top-1 ≥ RERANK_STRONG          → GOOD (no LLM call)
      ├─ RERANK_WEAK ≤ top-1 < STRONG   → CRAG grader (1 batched LLM call)
      └─ top-1 < RERANK_WEAK            → POOR (no LLM call)
      │
      ▼
  [7. Poor quality?]          ─ schema-aware rewrite / HyDE → retry (≤ MAX_RETRIES)
      │                           original query always stays in the RRF mix
      ▼
  [8. Pandas Direct Query]    ─ LLM writes + safely executes a pandas expression
      │
      ▼
  [9. Tavily Web Search]      ─ live-info keywords OR nothing else worked
      │
      ▼
  [10. Build Context + Citations]
      │
      ▼
  [11. Groq LLM streaming]    ─ model from GROQ_MODEL
      │
      ▼
  [12. Streamed Response + RetrievalTrace]
"""
from __future__ import annotations

import re
import time
from typing import Callable, Dict, Generator, List, Optional, Tuple

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from core.config import (
    ENABLE_WEB_SEARCH,
    FAISS_TOP_K,
    GROQ_API_KEY,
    GROQ_MODEL,
    GROQ_FALLBACK_MODEL,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    MAX_RETRIES,
    RERANK_FLOOR,
    RERANK_STRONG,
    RERANK_WEAK,
    TAVILY_API_KEY,
)
from core.logger import get_logger
from rag.bm25_index import BM25Index
from rag.crag_grader import grade_documents, is_high_quality
from rag.intent_router import enrich_follow_up, route_intent
from rag.query_rewriter import (
    decompose_query,
    generate_hyde,
    needs_web_search,
    rewrite_query,
)
from rag.reranker import rerank_with_scores
from rag.rrf import extract_comparison_entities, reciprocal_rank_fusion, round_robin_interleave
from rag.trace import RetrievalTrace

log = get_logger(__name__)

# ── Pipeline constants ────────────────────────────────────────────────────────
_BM25_K:    int = 10   # BM25 candidates to fetch per query
_RRF_TOP_K: int = 12   # RRF output size before reranking
_FINAL_K:   int = 5    # docs kept after cross-encoder rerank
_MAX_CHUNK_CHARS: int = 1200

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

# Forbidden substrings for the pandas eval sandbox.
_FORBIDDEN_CODE = ("__", "import", "open(", "exec", "eval", "os.", "sys.")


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
    dict with keys: retriever, vector_store, llm, df, bm25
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
        search_kwargs={"k": FAISS_TOP_K},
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
        GROQ_MODEL, FAISS_TOP_K,
        "✓" if bm25 else "✗",
        f"{df.shape[0]}×{df.shape[1]}" if df is not None else "None",
    )
    return {
        "retriever": retriever,
        "vector_store": vector_store,
        "llm": llm,
        "df": df,
        "bm25": bm25,
    }


def ask_streaming(
    rag_obj: Dict,
    question: str,
    history: Optional[List[dict]] = None,
    stage_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[Generator[str, None, None], List[str], str, List[dict], RetrievalTrace]:
    """
    Run the full hybrid RAG pipeline and return a streaming generator.

    Pipeline:
      Intent Router → Hybrid Retrieval → RRF → Comparison Branch →
      Cross-Encoder → 2-Stage Quality Gate → Rewrite/Retry →
      Pandas → Tavily → Context Builder → LLM Stream

    Parameters
    ----------
    stage_cb : optional callback invoked with a human label at each stage
               (used by the UI to update an ``st.status`` widget).

    Returns
    -------
    stream       : Generator yielding string tokens
    sources      : List of raw source chunk strings (for citations)
    source_type  : Label: "dataset" | "pandas+dataset" | "web" | etc.
    web_results  : List of Tavily result dicts (may be empty)
    trace        : RetrievalTrace describing the full run (JSON-safe via to_dict)
    """
    def _stage(label: str) -> None:
        if stage_cb is not None:
            try:
                stage_cb(label)
            except Exception:
                pass

    retriever    = rag_obj["retriever"]
    llm          = rag_obj["llm"]
    df           = rag_obj.get("df")
    bm25         = rag_obj.get("bm25")
    vector_store = rag_obj.get("vector_store")
    history      = history or []

    trace = RetrievalTrace(original_query=question)
    timings: Dict[str, float] = trace.timings_ms
    t_start = time.perf_counter()

    # ── Step 1: Intent routing ────────────────────────────────────────────────
    intent = route_intent(question, history)
    trace.intent = intent
    log.info("Intent: %s for query %r", intent, question[:50])

    # Enrich follow-up queries with prior context
    base_query = question
    if intent == "follow_up":
        base_query = enrich_follow_up(question, history)

    # ── Steps 2–7: Hybrid retrieval + 2-stage quality gate with retry ────────
    _stage("Retrieving…")
    t0 = time.perf_counter()
    source_docs = _hybrid_retrieve_with_crag(
        question=question,
        base_query=base_query,
        intent=intent,
        retriever=retriever,
        vector_store=vector_store,
        bm25=bm25,
        llm=llm,
        df=df,
        trace=trace,
        timings=timings,
        stage_cb=_stage,
    )
    timings["retrieval_total"] = round((time.perf_counter() - t0) * 1000, 1)
    sources: List[str] = [doc.page_content for doc in source_docs]

    # ── Step 8: Pandas direct query ───────────────────────────────────────────
    pandas_result: Optional[str] = None
    if df is not None:
        _stage("Running pandas…")
        pandas_result = _pandas_query(question, df, llm)
    trace.used_pandas = bool(pandas_result)

    # ── Step 9: Tavily web search fallback ────────────────────────────────────
    web_results: List[dict] = []
    web_context: str = ""
    live_info = needs_web_search(question)
    nothing_else = (not sources) and (pandas_result is None)
    should_search_web = (
        ENABLE_WEB_SEARCH
        and bool(TAVILY_API_KEY)
        and (nothing_else or live_info)
    )
    if should_search_web:
        _stage("Searching the web…")
        log.info(
            "Triggering web search for %r (live_info=%s, nothing_else=%s)…",
            question[:60], live_info, nothing_else,
        )
        web_results, web_context = _tavily_search(question)
    trace.used_web = bool(web_results)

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

    timings["total"] = round((time.perf_counter() - t_start) * 1000, 1)

    # ── Step 11: Build streaming generator ───────────────────────────────────
    _stage("Generating…")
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
            log.warning("LLM streaming error (%s), falling back to %s…", exc, GROQ_FALLBACK_MODEL)
            try:
                fallback_llm = ChatGroq(
                    api_key=GROQ_API_KEY,
                    model=GROQ_FALLBACK_MODEL,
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
        "Pipeline complete: intent=%s | docs=%d | pandas=%s | web=%s | source=%s | quality=%.2f (%s) | retries=%d",
        intent, len(source_docs),
        "✓" if pandas_result else "✗",
        "✓" if web_results   else "✗",
        source_type, trace.quality_score, trace.quality_source, trace.retries,
    )

    return _stream(), sources, source_type, web_results, trace


# ── Retrieval + quality gate ──────────────────────────────────────────────────

def _hybrid_retrieve_with_crag(
    question: str,
    base_query: str,
    intent: str,
    retriever,
    vector_store,
    bm25: Optional[BM25Index],
    llm,
    df: Optional[pd.DataFrame],
    trace: RetrievalTrace,
    timings: Dict[str, float],
    stage_cb: Optional[Callable[[str], None]] = None,
) -> list:
    """
    Steps 2–7: Hybrid retrieval → RRF → Comparison branch → Rerank →
    2-stage quality gate.  On poor quality, rewrite the query (schema-aware
    keyword rewrite, then HyDE) and retry up to ``MAX_RETRIES`` times.

    The original query is ALWAYS part of the retrieval mix; rewrites are
    ADDED to it and every ranked list is fused with RRF.

    Returns the best attempt's documents (highest top rerank score), or ``[]``
    if that best score is below ``RERANK_FLOOR`` (which triggers web search).
    """
    columns = list(df.columns) if df is not None else None
    sample_values = _categorical_samples(df)

    def _st(label: str) -> None:
        if stage_cb is not None:
            try:
                stage_cb(label)
            except Exception:
                pass

    # Queries to retrieve with — original always first, rewrites appended.
    active_queries: List[str] = [base_query]
    rewritten_queries: List[str] = []

    best_score: float = -1.0
    best_docs: list = []
    best_graded: list = []
    best_good: bool = False

    attempt = 0
    while True:
        # ── Step 2: Hybrid retrieval across all active queries ───────────────
        t = time.perf_counter()
        all_lists, faiss_n, bm25_n, faiss_ms, bm25_ms = _retrieve_all(
            active_queries, retriever, vector_store, bm25,
        )
        timings["retrieve"] = round((time.perf_counter() - t) * 1000, 1)
        # Keep the max per-stage cost seen across attempts.
        timings["faiss"] = round(max(timings.get("faiss", 0.0), faiss_ms), 1)
        timings["bm25"] = round(max(timings.get("bm25", 0.0), bm25_ms), 1)

        # Record counts from the primary (original) query for the trace.
        trace.bm25_hits = bm25_n
        trace.faiss_hits = faiss_n

        # ── Step 3: Reciprocal Rank Fusion ───────────────────────────────────
        t = time.perf_counter()
        if all_lists:
            fused_docs = reciprocal_rank_fusion(all_lists, top_k=_RRF_TOP_K)
        else:
            fused_docs = []
        timings["rrf"] = round((time.perf_counter() - t) * 1000, 1)
        trace.rrf_candidates = len(fused_docs)

        # ── Step 4: Comparison query branch ─────────────────────────────────
        if intent == "comparison":
            entities = extract_comparison_entities(question)
            if entities:
                log.info("Comparison query: entities=%s", entities)
                fused_docs = round_robin_interleave(fused_docs, entities, top_k=_RRF_TOP_K)

        # ── Step 5: Cross-encoder reranker ───────────────────────────────────
        _st("Reranking…")
        t = time.perf_counter()
        reranked = rerank_with_scores(question, fused_docs, top_k=_FINAL_K)
        timings["rerank"] = round((time.perf_counter() - t) * 1000, 1)
        trace.rerank_top_scores = [round(s, 4) for _d, s in reranked]

        reranked_docs = [doc for doc, _s in reranked]
        top_score = reranked[0][1] if reranked else 0.0

        # ── Step 6: 2-stage quality gate ─────────────────────────────────────
        _st("Checking quality…")
        t = time.perf_counter()
        quality_score, quality_source, graded_docs = _quality_gate(
            question, reranked, llm,
        )
        timings["grade"] = round((time.perf_counter() - t) * 1000, 1)
        trace.quality_score = round(quality_score, 4)
        trace.quality_source = quality_source

        good = is_high_quality(quality_score)

        # Track best attempt by highest top rerank score.
        if top_score > best_score:
            best_score = top_score
            best_docs = reranked_docs
            best_graded = graded_docs
            best_good = good

        # ── Step 7: Retry on poor quality ────────────────────────────────────
        if good:
            break

        if attempt < MAX_RETRIES:
            retry_num = attempt + 1
            t = time.perf_counter()
            rewrite = _make_rewrite(
                retry_num=retry_num,
                question=question,
                columns=columns,
                sample_values=sample_values,
                llm=llm,
            )
            timings["rewrite"] = round(
                timings.get("rewrite", 0.0) + (time.perf_counter() - t) * 1000, 1
            )
            if rewrite and rewrite not in rewritten_queries and rewrite != base_query:
                rewritten_queries.append(rewrite)
                trace.rewritten_queries = list(rewritten_queries)
                # Original stays in the mix; add the rewrite.
                active_queries = [base_query] + rewritten_queries
                attempt += 1
                trace.retries = attempt
                log.info(
                    "Low quality (score=%.2f, top=%.2f). Rewrite #%d=%r → retry %d/%d",
                    quality_score, top_score, retry_num, rewrite[:50],
                    attempt, MAX_RETRIES,
                )
                continue
            # No usable rewrite produced → stop retrying.
            break
        else:
            break

    # ── Decide final docs (never throw away the best attempt) ────────────────
    if best_score < RERANK_FLOOR:
        log.info(
            "Best rerank score %.2f below floor %.2f → no dataset docs (web fallback).",
            best_score, RERANK_FLOOR,
        )
        return []

    final_docs = best_graded if (best_good and best_graded) else best_docs
    log.info(
        "Retrieved %d docs (best top score=%.2f, quality=%.2f, source=%s, retries=%d)",
        len(final_docs), best_score, trace.quality_score, trace.quality_source, trace.retries,
    )
    return final_docs


def _retrieve_all(
    queries: List[str],
    retriever,
    vector_store,
    bm25: Optional[BM25Index],
) -> Tuple[List[List[Tuple]], int, int, float, float]:
    """
    Run BM25 + FAISS for every query in *queries*.

    Returns
    -------
    (all_ranked_lists, primary_faiss_count, primary_bm25_count, faiss_ms, bm25_ms)
    Each ranked list is sorted best-first so RRF can rank it correctly.
    """
    all_lists: List[List[Tuple]] = []
    primary_faiss = 0
    primary_bm25 = 0
    faiss_total_ms = 0.0
    bm25_total_ms = 0.0

    for qi, q in enumerate(queries):
        # ── FAISS (with real distances) ──────────────────────────────────────
        faiss_list: List[Tuple] = []
        tf = time.perf_counter()
        if vector_store is not None:
            try:
                scored = vector_store.similarity_search_with_score(q, k=FAISS_TOP_K)
                # similarity_search_with_score returns ascending distance (best first)
                faiss_list = [(doc, float(dist)) for doc, dist in scored]
            except Exception as exc:
                log.warning("FAISS retrieval error: %s", exc)
        elif retriever is not None:
            try:
                faiss_list = [(doc, 1.0) for doc in retriever.invoke(q)]
            except Exception as exc:
                log.warning("FAISS retriever error: %s", exc)
        faiss_total_ms += (time.perf_counter() - tf) * 1000

        # ── BM25 (already sorted by score desc) ──────────────────────────────
        bm25_list: List[Tuple] = []
        tb = time.perf_counter()
        if bm25 is not None:
            try:
                bm25_list = bm25.search(q, k=_BM25_K)
            except Exception as exc:
                log.warning("BM25 retrieval error: %s", exc)
        bm25_total_ms += (time.perf_counter() - tb) * 1000

        if qi == 0:
            primary_faiss = len(faiss_list)
            primary_bm25 = len(bm25_list)

        if faiss_list:
            all_lists.append(faiss_list)
        if bm25_list:
            all_lists.append(bm25_list)

    return all_lists, primary_faiss, primary_bm25, round(faiss_total_ms, 1), round(bm25_total_ms, 1)


def _quality_gate(
    question: str,
    reranked: List[Tuple],
    llm,
) -> Tuple[float, str, list]:
    """
    Two-stage quality gate.

    Returns ``(quality_score, quality_source, docs_to_use)`` where
    ``quality_source`` is ``"rerank"`` or ``"llm_grader"``.

    * top-1 ≥ RERANK_STRONG          → GOOD, no LLM call  (source="rerank")
    * RERANK_WEAK ≤ top-1 < STRONG   → CRAG grader     (source="llm_grader")
    * top-1 < RERANK_WEAK            → POOR, no LLM call (source="rerank")
    """
    if not reranked:
        return 0.0, "rerank", []

    reranked_docs = [doc for doc, _s in reranked]
    top_score = reranked[0][1]

    if top_score >= RERANK_STRONG:
        # Strong enough — skip the LLM grader entirely.
        return top_score, "rerank", reranked_docs

    if top_score < RERANK_WEAK:
        # Clearly poor — skip the LLM grader, go straight to rewrite.
        return top_score, "rerank", reranked_docs

    # Borderline — spend exactly ONE batched LLM grader call.
    graded, q = grade_documents(question, reranked_docs, llm)
    return q, "llm_grader", graded


def _make_rewrite(
    retry_num: int,
    question: str,
    columns: Optional[List[str]],
    sample_values: Optional[dict],
    llm,
) -> str:
    """
    Produce a rewrite for the given retry number.

    * retry 1 → schema-aware keyword-rich rewrite
    * retry 2 → HyDE (falls back to decomposition, then the original question)
    """
    if retry_num <= 1:
        return rewrite_query(question, llm, columns=columns, sample_values=sample_values)

    # retry 2: HyDE, with decomposition as a fallback.
    hyde = generate_hyde(question, columns or [], llm)
    if hyde and hyde != question:
        return hyde
    subs = decompose_query(question, columns, llm)
    if subs and subs[0] != question:
        return subs[0]
    return question


# ── Schema helpers ────────────────────────────────────────────────────────────

def _categorical_samples(df: Optional[pd.DataFrame], per_col: int = 5) -> dict:
    """Return up to *per_col* sample values for each categorical column."""
    if df is None:
        return {}
    samples: dict = {}
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        try:
            uniq = df[col].dropna().unique()[:per_col]
            samples[str(col)] = [str(v) for v in uniq]
        except Exception:
            continue
    return samples


# ── Pandas direct query ───────────────────────────────────────────────────────

def _pandas_query(question: str, df: pd.DataFrame, llm) -> Optional[str]:
    """
    Ask the LLM to generate a pandas expression, execute it in a restricted
    sandbox, and return a formatted result string — or None on any failure.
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

        # Reject obviously unsafe code before evaluating.
        lowered = code.lower()
        if any(bad in lowered for bad in _FORBIDDEN_CODE):
            log.warning("Pandas query rejected (forbidden token in code): %r", code[:80])
            return None

        # Restricted namespace: no builtins, only df / pd / np.
        namespace = {"__builtins__": {}, "df": df.copy(), "pd": pd, "np": np}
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


# ── Tavily web search ─────────────────────────────────────────────────────────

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


# ── Misc ──────────────────────────────────────────────────────────────────────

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