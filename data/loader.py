"""
data/loader.py
──────────────
Loads CSV / Excel / XML files into a clean DataFrame and returns metadata.

Supported formats:
  • .csv   — utf-8 (falls back to latin-1), delimiter sniffed
  • .xlsx  — openpyxl
  • .xls   — xlrd
  • .xml   — pd.read_xml (must be a flat/tabular table)

User-facing failures raise :class:`DataLoadError` with a friendly message so
the UI can show it verbatim.
"""
from __future__ import annotations

import csv
import hashlib
import io
import tempfile
from typing import Optional

import pandas as pd

from core.config import MAX_UPLOAD_MB
from core.logger import get_logger

log = get_logger(__name__)

# Extensions we accept.
_ALLOWED_EXT = (".csv", ".xlsx", ".xls", ".xml")


class DataLoadError(Exception):
    """Raised for user-facing, recoverable load errors (bad/empty/too big)."""


# ── Public API ────────────────────────────────────────────────────────────────

def load_dataframe(
    file,  # UploadedFile from Streamlit (or any file-like with .name)
) -> tuple[Optional[pd.DataFrame], Optional[str], Optional[str]]:
    """
    Load a Streamlit UploadedFile into a clean DataFrame.

    Returns
    -------
    df         : cleaned DataFrame
    temp_path  : path to a temp CSV written for DuckDB compatibility
    file_hash  : md5 hex-string, used as cache key for FAISS index

    Raises
    ------
    DataLoadError : with a friendly message on empty / too-big / unreadable /
                    non-tabular input.
    """
    name = getattr(file, "name", "") or ""
    lower = name.lower()

    if not lower.endswith(_ALLOWED_EXT):
        raise DataLoadError(
            f"Unsupported file type '{name}'. Use CSV, Excel (.xlsx/.xls) or XML."
        )

    # ── Read raw bytes once (size + hash + parse source) ──────────────────────
    try:
        file.seek(0)
        raw = file.read()
    except Exception:
        raw = b""

    if not raw:
        raise DataLoadError("The file is empty. Please choose a non-empty file.")

    size_mb = len(raw) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        raise DataLoadError(
            f"File is too large ({size_mb:.1f} MB). The limit is {MAX_UPLOAD_MB} MB."
        )

    file_hash = hashlib.md5(raw).hexdigest()
    buf = io.BytesIO(raw)

    try:
        if lower.endswith(".csv"):
            df = _read_csv(buf)
        elif lower.endswith(".xlsx") or lower.endswith(".xls"):
            df = pd.read_excel(buf, na_values=["NA", "N/A", "missing", ""])
        elif lower.endswith(".xml"):
            df = _read_xml(buf)
        else:  # pragma: no cover - guarded above
            raise DataLoadError(f"Unsupported file type '{name}'.")
    except DataLoadError:
        raise
    except Exception as exc:
        log.exception("Failed to parse '%s': %s", name, exc)
        raise DataLoadError(
            f"Could not read '{name}'. The file may be corrupt or not a real "
            f"table."
        ) from exc

    if df is None or df.shape[1] == 0:
        raise DataLoadError("No columns found in the file.")
    if df.shape[0] == 0:
        raise DataLoadError("The file has a header but 0 data rows.")

    df = _preprocess(df)

    # Write to a temp CSV so DuckDB can read_csv from it.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        temp_path = tmp.name
        df.to_csv(temp_path, index=False, quoting=csv.QUOTE_ALL)

    log.info(
        "Loaded '%s' → %d rows × %d cols  (hash=%s)",
        name, *df.shape, file_hash,
    )
    return df, temp_path, file_hash


# ── Format-specific readers ────────────────────────────────────────────────────

def _read_csv(buf: io.BytesIO) -> pd.DataFrame:
    """Read CSV trying utf-8 then latin-1, sniffing the delimiter."""
    raw = buf.read()
    text: Optional[str] = None
    for enc in ("utf-8", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("utf-8", errors="replace")

    # Sniff the delimiter from the first non-empty line.
    sep = ","
    try:
        sample = text[:4096]
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        sep = dialect.delimiter
    except Exception:
        sep = ","

    return pd.read_csv(
        io.StringIO(text),
        sep=sep,
        na_values=["NA", "N/A", "missing", ""],
        low_memory=False,
    )


def _read_xml(buf: io.BytesIO) -> pd.DataFrame:
    """Read XML via pandas; raise a friendly error if not flat/tabular."""
    try:
        df = pd.read_xml(buf)
    except Exception as exc:
        raise DataLoadError(
            "This XML is not a flat table. Try a CSV or Excel file."
        ) from exc
    if df is None or df.shape[1] == 0:
        raise DataLoadError(
            "This XML is not a flat table. Try a CSV or Excel file."
        )
    return df


# ── Preprocessing ─────────────────────────────────────────────────────────────

def _preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Attempt date detection and numeric coercion on object columns."""
    for col in df.columns:
        if df[col].dtype == object:
            if any(kw in str(col).lower() for kw in ("date", "time", "dt", "year")):
                try:
                    df[col] = pd.to_datetime(df[col], errors="coerce")
                    continue
                except Exception:
                    pass
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass
    return df