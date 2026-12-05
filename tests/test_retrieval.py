"""
tests/test_retrieval.py
───────────────────────
Offline pytest suite for the hybrid retrieval pipeline (Part A).

No network, no real LLM, no model downloads:
  • BM25 / RRF run for real (pure Python).
  • The cross-encoder is replaced with a deterministic fake whose logits
    depend on keyword overlap, so rerank ordering is reproducible.
  • The LLM (rewrite / grade / pandas / answer) is a configurable stub.

Run with:  pytest tests/test_retrieval.py -v
"""
from __future__ import annotations

import json
import re
from typing import List

import pandas as pd
import pytest
from langchain_core.documents import Document

import rag.reranker as reranker_mod
from rag.bm25_index import BM25Index
from rag.query_rewriter import needs_web_search
from rag.reranker import rerank_docs, rerank_with_scores
from rag.retriever import ask_streaming
from rag.rrf import reciprocal_rank_fusion
from rag.trace import RetrievalTrace


# ── Test fixtures: data, fake encoder, stub LLM ───────────────────────────────

def _worldcup_df() -> pd.DataFrame:
    """20 rows of World Cup results."""
    rows = [
        (2022, "Argentina", "France", "3-3 (4-2 pens)"),
        (2018, "France", "Croatia", "4-2"),
        (2014, "Germany", "Argentina", "1-0"),
        (2010, "Spain", "Netherlands", "1-0"),
        (2006, "Italy", "France", "1-1 (5-3 pens)"),
        (2002, "Brazil", "Germany", "2-0"),
        (1998, "France", "Brazil", "3-0"),
        (1994, "Brazil", "Italy", "0-0 (3-2 pens)"),
        (1990, "West Germany", "Argentina", "1-0"),
        (1986, "Argentina", "West Germany", "3-2"),
        (1982, "Italy", "West Germany", "3-1"),
        (1978, "Argentina", "Netherlands", "3-1"),
        (1974, "West Germany", "Netherlands", "2-1"),
        (1970, "Brazil", "Italy", "4-1"),
        (1966, "England", "West Germany", "4-2"),
        (1962, "Brazil", "Czechoslovakia", "3-1"),
        (1958, "Brazil", "Sweden", "5-2"),
        (1954, "West Germany", "Hungary", "3-2"),
        (1950, "Uruguay", "Brazil", "2-1"),
        (1938, "Italy", "Hungary", "4-2"),
    ]
    return pd.DataFrame(rows, columns=["Year", "Winner", "RunnerUp", "Score"])


def _make_docs(df: pd.DataFrame) -> List[Document]:
    """One Document per row (row-chunk style), plus a stats chunk."""
    docs: List[Document] = []
    for _, r in df.iterrows():
        docs.append(Document(
            page_content=(
                f"Year: {r.Year} | Winner: {r.Winner} | "
                f"Runner-up: {r.RunnerUp} | Score: {r.Score} | World Cup Final"
            )
        ))
    docs.append(Document(
        page_content=(
            "[Descriptive Statistics] Year: min=1938, max=2022, count=20; "
            "Winner unique=12; RunnerUp unique=11"
        )
    ))
    return docs


class _FakeEncoder:
    """Deterministic stand-in for sentence_transformers.CrossEncoder."""

    def __init__(self, logit_fn):
        self._logit_fn = logit_fn
        self.calls = 0

    def predict(self, pairs, batch_size=16):
        self.calls += 1
        out = []
        for query, doc in pairs:
            q_tokens = set(re.findall(r"\w+", query.lower()))
            d_tokens = set(re.findall(r"\w+", doc.lower()))
            overlap = len(q_tokens & d_tokens)
            out.append(self._logit_fn(overlap))
        return out


class _Resp:
    def __init__(self, content: str):
        self.content = content


class StubLLM:
    """Configurable offline LLM stub.

    Parameters
    ----------
    rewrite_response : text returned for rewrite prompts.
    grade_flags      : list of 0/1 to return for the batched grader, or None
                       to auto-accept everything.
    """

    def __init__(self, rewrite_response: str = "", grade_flags=None):
        self.rewrite_response = rewrite_response
        self.grade_flags = grade_flags
        self.grade_calls = 0
        self.rewrite_calls = 0
        self.invoke_prompts: List[str] = []

    def invoke(self, messages):
        prompt = messages[0].content if hasattr(messages[0], "content") else str(messages[0])
        self.invoke_prompts.append(prompt)
        low = prompt.lower()

        if "relevance grader" in low:
            self.grade_calls += 1
            n = len(re.findall(r"(?m)^\[\d+\]", prompt)) or 5
            flags = self.grade_flags if self.grade_flags is not None else [1] * n
            return _Resp(json.dumps(flags))

        if "rewrite the following question" in low:
            self.rewrite_calls += 1
            return _Resp(self.rewrite_response or "world cup final winner score")

        if "realistic data snippet" in low or "hypothetical document" in low:
            return _Resp("Year: 2018 | Winner: France | Runner-up: Croatia | Score: 4-2")

        if "pandas expert" in low:
            return _Resp("CANNOT_ANSWER")

        if "sub-questions" in low:
            return _Resp("who won the 2018 final\nwhat was the score")

        return _Resp("France won the 2018 World Cup final.")

    def stream(self, messages):
        yield _Resp("France ")
        yield _Resp("won ")
        yield _Resp("the 2018 World Cup final.")


class _FakeVectorStore:
    """Minimal FAISS stand-in exposing similarity_search_with_score."""

    def __init__(self, docs: List[Document]):
        self._docs = docs
        # docstore._dict.values() is used by build_rag_chain; provide it too.
        self.docstore = type("DS", (), {"_dict": {i: d for i, d in enumerate(docs)}})()

    def similarity_search_with_score(self, query, k=6):
        q_tokens = set(re.findall(r"\w+", query.lower()))
        scored = []
        for d in self._docs:
            d_tokens = set(re.findall(r"\w+", d.page_content.lower()))
            overlap = len(q_tokens & d_tokens)
            # distance: lower is better → more overlap = smaller distance
            scored.append((d, float(10 - overlap)))
        scored.sort(key=lambda x: x[1])
        return scored[:k]

    def as_retriever(self, **kwargs):
        return None


@pytest.fixture(autouse=True)
def _install_fake_encoder():
    """Install a deterministic fake cross-encoder for every test."""
    saved = (reranker_mod._cross_encoder, reranker_mod._load_attempted)
    reranker_mod._cross_encoder = _FakeEncoder(lambda overlap: overlap * 2 - 2)
    reranker_mod._load_attempted = True
    yield
    reranker_mod._cross_encoder, reranker_mod._load_attempted = saved


def _make_rag_obj(df: pd.DataFrame, llm: StubLLM) -> dict:
    docs = _make_docs(df)
    return {
        "retriever": None,
        "vector_store": _FakeVectorStore(docs),
        "llm": llm,
        "df": df,
        "bm25": BM25Index(docs),
    }


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_bm25_finds_exact_keyword():
    df = _worldcup_df()
    bm25 = BM25Index(_make_docs(df))
    results = bm25.search("france", k=5)
    assert results, "BM25 returned no hits for a present keyword"
    assert "france" in results[0][0].page_content.lower()
    assert results[0][1] > 0


def test_rrf_merges_both_lists():
    d1, d2, d3 = (Document(page_content=f"doc{i}") for i in (1, 2, 3))
    list_a = [(d1, 1.0), (d2, 0.5)]
    list_b = [(d3, 1.0), (d1, 0.2)]
    fused = reciprocal_rank_fusion([list_a, list_b], top_k=10)
    contents = {d.page_content for d in fused}
    assert contents == {"doc1", "doc2", "doc3"}
    # doc1 appears in both lists → should rank first.
    assert fused[0].page_content == "doc1"


def test_rerank_puts_right_chunk_first():
    docs = [
        Document(page_content="Year: 2010 | Winner: Spain | Runner-up: Netherlands | Score: 1-0"),
        Document(page_content="Year: 2018 | Winner: France | Runner-up: Croatia | Score: 4-2"),
    ]
    scored = rerank_with_scores("who won the 2018 final", docs, top_k=2)
    assert scored[0][0].page_content.startswith("Year: 2018")
    # Normalised score must be in [0, 1].
    assert 0.0 <= scored[0][1] <= 1.0
    # Thin wrapper still works and returns docs only.
    plain = rerank_docs("who won the 2018 final", docs, top_k=1)
    assert plain[0].page_content.startswith("Year: 2018")


def test_good_query_no_rewrite_no_grader():
    df = _worldcup_df()
    llm = StubLLM()
    rag_obj = _make_rag_obj(df, llm)
    stream, sources, source_type, web, trace = ask_streaming(
        rag_obj, "who won the 2018 world cup final"
    )
    list(stream)  # drain
    assert trace.retries == 0, "good query should not rewrite"
    assert trace.quality_source == "rerank", "strong rerank should skip the LLM grader"
    assert llm.grade_calls == 0, "good query must not call the grader"
    assert llm.rewrite_calls == 0, "good query must not rewrite"
    assert sources, "good query should retrieve docs"


def test_nonsense_query_triggers_rewrite_and_retry():
    df = _worldcup_df()
    # Rewrite returns a keyword-rich query that will match on retry.
    llm = StubLLM(rewrite_response="world cup 2018 winner france croatia final score")
    rag_obj = _make_rag_obj(df, llm)
    stream, sources, source_type, web, trace = ask_streaming(
        rag_obj, "zzzqqq wibble frobnicate"
    )
    list(stream)
    assert trace.retries >= 1, "nonsense query should trigger at least one rewrite"
    assert trace.rewritten_queries, "trace should record the rewritten query(ies)"
    assert llm.rewrite_calls >= 1


def test_best_attempt_is_kept_not_discarded():
    df = _worldcup_df()
    # Rewrite is a no-op (returns the same nonsense) → stays poor but above floor.
    llm = StubLLM(rewrite_response="zzzqqq wibble frobnicate")
    rag_obj = _make_rag_obj(df, llm)
    stream, sources, source_type, web, trace = ask_streaming(
        rag_obj, "zzzqqq wibble frobnicate"
    )
    list(stream)
    # 0-overlap logit = -2 → sigmoid ≈ 0.12, above RERANK_FLOOR (0.10).
    assert trace.top_score >= 0.10
    assert sources, "best (poor) attempt must be kept, not thrown away"


def test_below_floor_returns_no_docs():
    df = _worldcup_df()
    # Push logits very negative so the best score falls below RERANK_FLOOR.
    reranker_mod._cross_encoder = _FakeEncoder(lambda overlap: overlap * 2 - 5)
    llm = StubLLM(rewrite_response="zzzqqq wibble frobnicate")
    rag_obj = _make_rag_obj(df, llm)
    stream, sources, source_type, web, trace = ask_streaming(
        rag_obj, "zzzqqq wibble frobnicate"
    )
    list(stream)
    assert trace.top_score < 0.10
    assert sources == [], "below-floor best score should yield no dataset docs"


def test_trace_has_all_fields():
    df = _worldcup_df()
    llm = StubLLM()
    rag_obj = _make_rag_obj(df, llm)
    _stream, _sources, _stype, _web, trace = ask_streaming(
        rag_obj, "who won the 2018 final"
    )
    assert isinstance(trace, RetrievalTrace)
    d = trace.to_dict()
    for field in (
        "intent", "original_query", "rewritten_queries", "bm25_hits",
        "faiss_hits", "rrf_candidates", "rerank_top_scores", "quality_score",
        "quality_source", "retries", "used_pandas", "used_web", "timings_ms",
    ):
        assert field in d, f"trace missing field {field}"
    # JSON-safe
    json.dumps(d)
    # Timings include the required stages.
    for stage in ("bm25", "faiss", "rrf", "rerank", "grade", "total"):
        assert stage in trace.timings_ms, f"missing timing {stage}"


def test_needs_web_search_keyword():
    assert needs_web_search("latest news about the world cup")
    assert not needs_web_search("who won the 2018 world cup final")