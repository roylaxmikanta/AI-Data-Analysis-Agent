"""
utils/helpers.py
────────────────
Shared utilities.  Keeps the SQL-runner available for any future
DuckDB-based features while keeping the RAG pipeline independent.
"""
from __future__ import annotations

from typing import Optional, Tuple

import duckdb
import pandas as pd

from core.logger import get_logger

log = get_logger(__name__)


def run_sql(sql: str, csv_path: str) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Execute *sql* against a CSV file via an in-process DuckDB connection.

    Returns
    -------
    (result_df, None)   on success
    (None, error_str)   on failure
    """
    try:
        con = duckdb.connect()
        con.execute(
            f"CREATE OR REPLACE TABLE uploaded_data AS "
            f"SELECT * FROM read_csv('{csv_path}', ignore_errors=true, "
            f"types={{'popularity': 'VARCHAR', 'budget': 'VARCHAR', 'revenue': 'VARCHAR'}})"
        )
        result = con.execute(sql).df()
        con.close()
        log.debug("SQL executed successfully. Rows returned: %d", len(result))
        return result, None
    except Exception as exc:
        log.warning("SQL execution error: %s", exc)
        return None, str(exc)
