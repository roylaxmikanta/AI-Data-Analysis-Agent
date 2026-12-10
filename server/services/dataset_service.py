"""
server/services/dataset_service.py
──────────────────────────────────
Loads a dataset from a cached upload and caches the heavy (df, rag_chain)
objects per file_hash (process-wide, thread-safe).
"""
from __future__ import annotations

import threading
from typing import Optional

import pandas as pd

from core.logger import get_logger
from data.chunker import chunk_dataframe
from data.loader import load_dataframe
from rag.embedder import get_embeddings
from rag.retriever import build_rag_chain
from rag.vector_store import get_or_build_index
from server.services import get_upload_path

log = get_logger(__name__)

_DF_CACHE: dict = {}
_RAG_CACHE: dict = {}
_LOCK = threading.Lock()


def get_df(file_hash: str) -> Optional[pd.DataFrame]:
    """Return the DataFrame for *file_hash* (cached)."""
    if file_hash in _DF_CACHE:
        return _DF_CACHE[file_hash]
    path = get_upload_path(file_hash)
    if not path or not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            df, _t, _h = load_dataframe(f)
    except Exception as exc:
        log.warning("Could not load dataset %s: %s", file_hash, exc)
        return None
    with _LOCK:
        _DF_CACHE[file_hash] = df
    return df


def get_rag(file_hash: str) -> Optional[dict]:
    """Return (and cache) the RAG chain object for *file_hash*."""
    if file_hash in _RAG_CACHE:
        return _RAG_CACHE[file_hash]
    df = get_df(file_hash)
    if df is None:
        return None
    emb = get_embeddings()
    chunks = chunk_dataframe(df)
    store = get_or_build_index(chunks, emb, file_hash)
    rag = build_rag_chain(store, df=df, chunks=chunks)
    with _LOCK:
        _RAG_CACHE[file_hash] = rag
    return rag


def dataset_info(file_hash: str, filename: str) -> Optional[dict]:
    """filename, rows, cols, per-column dtype + null counts, first 50 rows."""
    df = get_df(file_hash)
    if df is None:
        return None
    return {
        "filename": filename,
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "columns": [
            {"name": str(c), "dtype": str(df[c].dtype),
             "nulls": int(df[c].isnull().sum())}
            for c in df.columns
        ],
        "head": df.head(50).astype(str).to_dict(orient="records"),
    }


def overview(file_hash: str) -> Optional[dict]:
    """Numbers shown on the Overview page."""
    df = get_df(file_hash)
    if df is None:
        return None
    num = df.select_dtypes(include="number")
    rows, cols = df.shape
    missing_total = int(df.isnull().sum().sum())
    return {
        "rows": int(rows), "cols": int(cols),
        "numeric_cols": int(num.shape[1]),
        "missing_pct": round(missing_total / (rows * cols) * 100, 2) if rows * cols else 0,
        "missing_total": missing_total,
        "duplicates": int(df.duplicated().sum()),
        "describe": num.describe().round(4).to_dict(),
        "correlations": num.corr().round(3).to_dict() if num.shape[1] >= 2 else {},
        "columns": [{"name": str(c), "dtype": str(df[c].dtype),
                     "non_null": int(df[c].count()),
                     "null": int(df[c].isnull().sum()),
                     "unique": int(df[c].nunique())} for c in df.columns],
    }


def charts(file_hash: str, theme: str) -> Optional[list]:
    """Plotly figure JSON list (reuses ui/visualizations logic)."""
    from server.services.charts import build_charts
    df = get_df(file_hash)
    if df is None:
        return None
    return build_charts(df, theme)


def clear_caches() -> None:
    """Drop caches (tests)."""
    with _LOCK:
        _DF_CACHE.clear()
        _RAG_CACHE.clear()