"""
server/services/charts.py
─────────────────────────
Builds Plotly figure JSON (no Streamlit) reusing the colourway from
legacy ui/visualizations.py. Returns a list of {"name", "fig"} dicts.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

COLORWAY = ["#de7b5a", "#6c9bd1", "#8fbf8f", "#d9b36c", "#b58fd6"]


def _fig_json(fig) -> dict:
    """Plain-JSON figure (numpy arrays → lists) safe for the API response."""
    return json.loads(fig.to_json())


def _layout(theme: str) -> dict:
    dark = theme != "light"
    return dict(
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor="#262624" if dark else "#faf9f5",
        plot_bgcolor="#262624" if dark else "#faf9f5",
        font=dict(color="#ececec" if dark else "#1f1e1d", family="Inter"),
        margin=dict(l=20, r=20, t=40, b=20),
    )


def build_charts(df: pd.DataFrame, theme: str = "dark") -> list:
    out: list = []
    num = df.select_dtypes(include=np.number)
    cat = df.select_dtypes(include=["object", "category"])

    # 1. Missing values
    miss = (df.isnull().sum() / len(df) * 100).round(2) if len(df) else df.isnull().sum()
    miss = miss[miss > 0]
    if len(miss):
        f = px.bar(x=miss.index, y=miss.values, color_discrete_sequence=[COLORWAY[0]],
                   labels={"x": "Column", "y": "Missing %"})
        f.update_layout(**_layout(theme))
        out.append({"name": "Missing Values (%)", "fig": _fig_json(f)})

    # 2. Numeric distributions
    for c in num.columns[:6]:
        f = px.histogram(df, x=c, nbins=30, marginal="box",
                         color_discrete_sequence=[COLORWAY[0]])
        f.update_layout(**_layout(theme))
        out.append({"name": f"Distribution: {c}", "fig": _fig_json(f)})

    # 3. Box plots
    if num.shape[1]:
        f = px.box(df, y=num.columns[0], color_discrete_sequence=[COLORWAY[2]])
        f.update_layout(**_layout(theme))
        out.append({"name": f"Box: {num.columns[0]}", "fig": _fig_json(f)})

    # 4. Correlation heatmap
    if num.shape[1] >= 2:
        f = px.imshow(num.corr(), text_auto=True, color_continuous_scale="RdBu",
                      zmin=-1, zmax=1)
        f.update_layout(**_layout(theme))
        out.append({"name": "Correlation Matrix", "fig": _fig_json(f)})

    # 5. Categorical value counts
    if cat.shape[1]:
        vc = df[cat.columns[0]].value_counts().head(15)
        f = px.bar(x=vc.index, y=vc.values, color_discrete_sequence=[COLORWAY[1]],
                   labels={"x": cat.columns[0], "y": "Count"})
        f.update_layout(**_layout(theme))
        out.append({"name": f"Value Counts: {cat.columns[0]}", "fig": _fig_json(f)})

    # 6. Scatter (first two numeric)
    if num.shape[1] >= 2:
        f = px.scatter(df, x=num.columns[0], y=num.columns[1],
                       color=(cat.columns[0] if cat.shape[1] else None),
                       color_discrete_sequence=COLORWAY)
        f.update_layout(**_layout(theme))
        out.append({"name": f"{num.columns[0]} vs {num.columns[1]}", "fig": _fig_json(f)})

    # 7. Treemap (cat vs numeric)
    if cat.shape[1] and num.shape[1]:
        tm = df.groupby(cat.columns[0])[num.columns[0]].sum().reset_index()
        f = px.treemap(tm, path=[cat.columns[0]], values=num.columns[0],
                       color=num.columns[0], color_continuous_scale="Plasma")
        f.update_layout(**_layout(theme))
        out.append({"name": "Treemap", "fig": _fig_json(f)})

    return out