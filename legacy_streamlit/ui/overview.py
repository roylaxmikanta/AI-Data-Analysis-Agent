"""
ui/overview.py
──────────────
Renders Tab 1 – Dataset Overview (identical logic to the original monolith).
"""
from __future__ import annotations

import pandas as pd
import streamlit as st


def render_overview(df: pd.DataFrame, theme: str = "dark") -> None:
    """Display key metrics, data preview, descriptive stats, and column info."""
    import numpy as np

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    rows, cols = df.shape
    missing_total = int(df.isnull().sum().sum())
    dup_rows = int(df.duplicated().sum())
    missing_pct = round(missing_total / (rows * cols) * 100, 2) if rows * cols > 0 else 0

    # ── Metric cards ──────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    metrics = [
        (c1, "Rows",       f"{rows:,}",          "records"),
        (c2, "Columns",    f"{cols}",             "features"),
        (c3, "Numeric",    f"{len(numeric_cols)}", "columns"),
        (c4, "Missing",    f"{missing_pct}%",     f"{missing_total} cells"),
        (c5, "Duplicates", f"{dup_rows:,}",       "rows"),
    ]
    for container, label, value, sub in metrics:
        with container:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-sub">{sub}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Data preview ──────────────────────────────────────────────────────────
    st.markdown(
        f'<div class="section-header">👁️ Data Preview &nbsp;<span style="font-size:0.85rem;font-weight:400;color:var(--muted);">({len(df):,} rows × {len(df.columns)} cols)</span></div>',
        unsafe_allow_html=True,
    )
    st.dataframe(df, width="stretch", height=600)

    # ── Descriptive statistics ────────────────────────────────────────────────
    st.markdown('<div class="section-header">📐 Descriptive Statistics</div>', unsafe_allow_html=True)
    st.dataframe(df.describe(include="all").T, width="stretch")

    # ── Column types table ────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🗂️ Column Info</div>', unsafe_allow_html=True)
    info_df = pd.DataFrame({
        "Column":   df.columns,
        "DType":    df.dtypes.values.astype(str),
        "Non-Null": df.count().values,
        "Null":     df.isnull().sum().values,
        "Null%":    (df.isnull().sum().values / len(df) * 100).round(2),
        "Unique":   df.nunique().values,
        "Sample":   [
            str(df[c].dropna().iloc[0]) if df[c].dropna().shape[0] > 0 else "—"
            for c in df.columns
        ],
    })
    st.dataframe(info_df, width="stretch")
