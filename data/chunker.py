"""
data/chunker.py
───────────────
Converts a DataFrame into a list of text chunks suitable for embedding.

Four chunk types are generated:
  1. Row chunks      — every CHUNK_SIZE rows serialised as "col: val | …"
  2. Stats chunk     — describe() output as text
  3. Column-info chunk — dtypes, null counts, unique counts
  4. Correlation chunk — Pearson correlation matrix as text (numeric cols only)
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from core.config import CHUNK_SIZE
from core.logger import get_logger

log = get_logger(__name__)


# ── Public API ────────────────────────────────────────────────────────────────

def chunk_dataframe(
    df: pd.DataFrame,
    chunk_size: int = CHUNK_SIZE,
) -> List[str]:
    """
    Convert *df* into a flat list of text strings ready for embedding.

    Parameters
    ----------
    df          : The source DataFrame.
    chunk_size  : Number of rows per row-chunk.

    Returns
    -------
    List[str] – one entry per chunk.
    """
    chunks: List[str] = []

    # 1. Row chunks ─────────────────────────────────────────────────────────
    chunks.extend(_row_chunks(df, chunk_size))

    # 2. Stats chunk ────────────────────────────────────────────────────────
    chunks.append(_stats_chunk(df))

    # 3. Column-info chunk ──────────────────────────────────────────────────
    chunks.append(_column_info_chunk(df))

    # 4. Correlation chunk (only if ≥ 2 numeric columns) ────────────────────
    corr_chunk = _correlation_chunk(df)
    if corr_chunk:
        chunks.append(corr_chunk)

    log.info("Generated %d chunks from DataFrame (%d rows × %d cols)", len(chunks), *df.shape)
    return chunks


# ── Chunk builders ────────────────────────────────────────────────────────────

def _row_chunks(df: pd.DataFrame, chunk_size: int) -> List[str]:
    """Serialise every *chunk_size* rows into a single text block."""
    chunks = []
    total = len(df)
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        rows = df.iloc[start:end]
        lines = []
        for _, row in rows.iterrows():
            line = " | ".join(f"{col}: {row[col]}" for col in df.columns)
            lines.append(line)
        header = f"[Rows {start + 1}–{end} of {total}]\n"
        chunks.append(header + "\n".join(lines))
    return chunks


def _stats_chunk(df: pd.DataFrame) -> str:
    """Descriptive statistics as a text block."""
    try:
        stats = df.describe(include="all").T
        lines = ["[Descriptive Statistics]"]
        for col, row in stats.iterrows():
            parts = []
            for stat_name, val in row.items():
                if pd.notna(val):
                    parts.append(f"{stat_name}={val:.4g}" if isinstance(val, float) else f"{stat_name}={val}")
            lines.append(f"{col}: " + ", ".join(parts))
        return "\n".join(lines)
    except Exception as exc:
        log.warning("Could not build stats chunk: %s", exc)
        return "[Descriptive Statistics: unavailable]"


def _column_info_chunk(df: pd.DataFrame) -> str:
    """Column-level metadata: dtype, null count, null %, unique count."""
    lines = ["[Column Information]"]
    for col in df.columns:
        null_n = int(df[col].isnull().sum())
        null_pct = round(null_n / max(len(df), 1) * 100, 2)
        unique_n = int(df[col].nunique(dropna=True))
        dtype = str(df[col].dtype)
        lines.append(
            f"{col}: dtype={dtype}, non_null={len(df) - null_n}, "
            f"null={null_n} ({null_pct}%), unique={unique_n}"
        )
    return "\n".join(lines)


def _correlation_chunk(df: pd.DataFrame) -> str:
    """Pearson correlation matrix for numeric columns."""
    num_df = df.select_dtypes(include=np.number)
    if num_df.shape[1] < 2:
        return ""
    try:
        corr = num_df.corr().round(3)
        lines = ["[Numeric Correlation Matrix (Pearson)]"]
        for col_a in corr.columns:
            parts = []
            for col_b in corr.columns:
                if col_a != col_b:
                    parts.append(f"{col_b}={corr.loc[col_a, col_b]}")
            lines.append(f"{col_a}: " + ", ".join(parts))
        return "\n".join(lines)
    except Exception as exc:
        log.warning("Could not build correlation chunk: %s", exc)
        return ""
