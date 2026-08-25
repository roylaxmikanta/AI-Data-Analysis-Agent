"""
data/loader.py
──────────────
Loads CSV / Excel files into a clean DataFrame and returns metadata.
"""
from __future__ import annotations

import csv
import hashlib
import tempfile
from pathlib import Path
from typing import Optional

import pandas as pd

from core.logger import get_logger

log = get_logger(__name__)


# ── Public API ────────────────────────────────────────────────────────────────

def load_dataframe(
    file,  # UploadedFile from Streamlit
) -> tuple[Optional[pd.DataFrame], Optional[str], Optional[str]]:
    """
    Load a Streamlit UploadedFile into a clean DataFrame.

    Returns
    -------
    df         : cleaned DataFrame (or None on error)
    temp_path  : path to a temp CSV written for DuckDB compatibility
    file_hash  : md5 hex-string, used as cache key for FAISS index
    """
    try:
        name = file.name.lower()
        if name.endswith(".csv"):
            df = pd.read_csv(
                file,
                encoding="utf-8",
                na_values=["NA", "N/A", "missing", ""],
                low_memory=False,
            )
        elif name.endswith(".xlsx") or name.endswith(".xls"):
            df = pd.read_excel(file, na_values=["NA", "N/A", "missing", ""])
        else:
            log.error("Unsupported file format: %s", file.name)
            return None, None, None

        df = _preprocess(df)

        # Write to a temp CSV so DuckDB can read_csv from it
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            temp_path = tmp.name
            df.to_csv(temp_path, index=False, quoting=csv.QUOTE_ALL)

        # Compute a stable hash for the original bytes (cache key)
        file.seek(0)
        raw = file.read()
        file_hash = hashlib.md5(raw).hexdigest()

        log.info(
            "Loaded '%s' → %d rows × %d cols  (hash=%s)",
            file.name, *df.shape, file_hash,
        )
        return df, temp_path, file_hash

    except Exception as exc:
        log.exception("Failed to load file '%s': %s", getattr(file, "name", "?"), exc)
        return None, None, None


# ── Preprocessing ─────────────────────────────────────────────────────────────

def _preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Attempt date detection and numeric coercion on object columns."""
    for col in df.columns:
        if df[col].dtype == object:
            # Date detection
            if any(kw in col.lower() for kw in ("date", "time", "dt", "year")):
                try:
                    df[col] = pd.to_datetime(df[col], errors="coerce")
                    continue
                except Exception:
                    pass
            # Try numeric coercion
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass
    return df
