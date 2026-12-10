"""
ui/visualizations.py
─────────────────────
Renders Tab 2 – all 15+ Plotly visualisations (identical logic to the
original monolith's build_visualizations() function).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def render_visualizations(df: pd.DataFrame, theme: str = "dark") -> None:
    """Auto-generate and display all chart types for *df* (theme-aware)."""
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols     = df.select_dtypes(include=["object", "category"]).columns.tolist()

    dark = (theme != "light")
    TEMPLATE   = "plotly_dark" if dark else "plotly_white"
    PLOT_BG    = "#262624" if dark else "#faf9f5"
    PAPER_BG   = "#262624" if dark else "#faf9f5"
    FONT_COLOR = "#ececec" if dark else "#1f1e1d"
    GRID_COLOR = "rgba(236,236,236,0.08)" if dark else "rgba(31,30,29,0.10)"

    # Accent colourway (warm accent first, then calm supporting hues)
    ACCENT   = "#d97757"
    BLUE     = "#6c9bd1"
    GREEN    = "#8fbf8f"
    GOLD     = "#d9b36c"
    PURPLE   = "#b58fd6"
    COLORWAY = [ACCENT, BLUE, GREEN, GOLD, PURPLE]

    layout_defaults = dict(
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PAPER_BG,
        font=dict(color=FONT_COLOR, family="Inter"),
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    )

    # ── 1. Missing values ─────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🔍 Missing Values</div>', unsafe_allow_html=True)
    missing     = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df  = pd.DataFrame({
        "Column":  missing.index,
        "Missing": missing.values,
        "Pct":     missing_pct.values,
    })
    fig_miss = px.bar(
        missing_df, x="Column", y="Pct",
        color="Pct", color_continuous_scale="RdYlGn_r",
        title="Missing Values (%)", labels={"Pct": "Missing %"},
        template=TEMPLATE,
    )
    fig_miss.update_layout(**layout_defaults)
    st.plotly_chart(fig_miss, width="stretch")

    # ── 2. Numeric distributions ──────────────────────────────────────────────
    if numeric_cols:
        st.markdown('<div class="section-header">📈 Numeric Distributions</div>', unsafe_allow_html=True)
        cols_per_row = 2
        for i in range(0, len(numeric_cols), cols_per_row):
            row_cols = st.columns(cols_per_row)
            for j, col in enumerate(numeric_cols[i : i + cols_per_row]):
                with row_cols[j]:
                    fig = px.histogram(
                        df, x=col, nbins=40, marginal="box",
                        color_discrete_sequence=[ACCENT],
                        title=f"Distribution: {col}", template=TEMPLATE,
                    )
                    fig.update_layout(**layout_defaults)
                    st.plotly_chart(fig, width="stretch")

        # ── 3. Box plots ──────────────────────────────────────────────────────
        st.markdown('<div class="section-header">📦 Box Plots</div>', unsafe_allow_html=True)
        fig_box = go.Figure()
        for col in numeric_cols:
            fig_box.add_trace(go.Box(
                y=df[col].dropna(), name=col, boxmean="sd", marker_color=GREEN,
            ))
        fig_box.update_layout(
            title="Box Plots – All Numeric Columns",
            template=TEMPLATE, **layout_defaults,
        )
        st.plotly_chart(fig_box, width="stretch")

        # ── 4. Correlation heatmap ────────────────────────────────────────────
        if len(numeric_cols) >= 2:
            st.markdown('<div class="section-header">🔥 Correlation Heatmap</div>', unsafe_allow_html=True)
            corr = df[numeric_cols].corr()
            fig_corr = go.Figure(data=go.Heatmap(
                z=corr.values, x=corr.columns.tolist(), y=corr.index.tolist(),
                colorscale="Plasma", text=corr.round(2).values,
                texttemplate="%{text}", showscale=True, hoverongaps=False,
            ))
            fig_corr.update_layout(
                title="Pearson Correlation Matrix",
                template=TEMPLATE, **layout_defaults,
            )
            st.plotly_chart(fig_corr, width="stretch")

            # ── 5. Scatter matrix — manual SVG grid (Splom always uses WebGL) ──
            show_cols = numeric_cols[:4]   # limit to 4 cols → 4×4 = 16 cells
            n = len(show_cols)
            st.markdown(
                '<div class="section-header">🔗 Scatter Matrix (pairwise numeric cols)</div>',
                unsafe_allow_html=True,
            )
            if n >= 2:
                try:
                    _df_pair = df[show_cols].dropna()
                    fig_pair = make_subplots(
                        rows=n, cols=n,
                        shared_xaxes=False, shared_yaxes=False,
                        horizontal_spacing=0.04, vertical_spacing=0.04,
                    )
                    for row_i, col_y in enumerate(show_cols):
                        for col_j, col_x in enumerate(show_cols):
                            if row_i == col_j:
                                # Diagonal: histogram of the column
                                fig_pair.add_trace(
                                    go.Histogram(
                                        x=_df_pair[col_x],
                                        marker_color=ACCENT,
                                        opacity=0.75,
                                        showlegend=False,
                                        nbinsx=20,
                                    ),
                                    row=row_i + 1, col=col_j + 1,
                                )
                            else:
                                fig_pair.add_trace(
                                    go.Scatter(
                                        x=_df_pair[col_x],
                                        y=_df_pair[col_y],
                                        mode="markers",
                                        marker=dict(
                                            size=3,
                                            color=BLUE,
                                            opacity=0.55,
                                        ),
                                        showlegend=False,
                                    ),
                                    row=row_i + 1, col=col_j + 1,
                                )
                            # Axis labels only on edges
                            if col_j == 0:
                                fig_pair.update_yaxes(title_text=col_y, row=row_i + 1, col=1)
                            if row_i == n - 1:
                                fig_pair.update_xaxes(title_text=col_x, row=n, col=col_j + 1)

                    fig_pair.update_layout(
                        title="Scatter Matrix (SVG)",
                        height=160 * n,
                        template=TEMPLATE,
                        **layout_defaults,
                    )
                    st.plotly_chart(fig_pair, width="stretch")
                except Exception:
                    pass

            # ── 6. Violin plots ───────────────────────────────────────────────
            st.markdown('<div class="section-header">🎻 Violin Plots</div>', unsafe_allow_html=True)
            for i in range(0, len(numeric_cols), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for j, col in enumerate(numeric_cols[i : i + cols_per_row]):
                    with row_cols[j]:
                        fig_v = px.violin(
                            df, y=col, box=True, points="outliers",
                            color_discrete_sequence=[BLUE],
                            title=f"Violin: {col}", template=TEMPLATE,
                        )
                        fig_v.update_layout(**layout_defaults)
                        st.plotly_chart(fig_v, width="stretch")

    # ── 7. Categorical bar charts ─────────────────────────────────────────────
    if cat_cols:
        st.markdown('<div class="section-header">📊 Categorical Columns</div>', unsafe_allow_html=True)
        for col in cat_cols[:6]:
            vc = df[col].value_counts().head(20).reset_index()
            vc.columns = [col, "Count"]
            fig_bar = px.bar(
                vc, x=col, y="Count", color="Count",
                color_continuous_scale="Viridis",
                title=f"Value Counts: {col}", template=TEMPLATE,
            )
            fig_bar.update_layout(**layout_defaults)
            st.plotly_chart(fig_bar, width="stretch")

            if df[col].nunique() <= 10:
                fig_pie = px.pie(
                    vc, names=col, values="Count",
                    color_discrete_sequence=COLORWAY,
                    title=f"Proportion: {col}", template=TEMPLATE,
                )
                fig_pie.update_layout(**layout_defaults)
                st.plotly_chart(fig_pie, width="stretch")

    # ── 8. Time series ────────────────────────────────────────────────────────
    date_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()
    if date_cols and numeric_cols:
        st.markdown('<div class="section-header">📅 Time Series</div>', unsafe_allow_html=True)
        date_col = date_cols[0]
        for ncol in numeric_cols[:3]:
            fig_ts = px.line(
                df.sort_values(date_col), x=date_col, y=ncol,
                title=f"{ncol} over Time", template=TEMPLATE,
                color_discrete_sequence=[ACCENT],
            )
            fig_ts.update_layout(**layout_defaults)
            st.plotly_chart(fig_ts, width="stretch")

    # ── 9. ECDF (manual SVG — no WebGL needed) ───────────────────────────────
    if numeric_cols:
        st.markdown('<div class="section-header">📉 Cumulative Distribution (ECDF)</div>', unsafe_allow_html=True)
        cols_per_row = 2
        for i in range(0, len(numeric_cols), cols_per_row):
            row_cols = st.columns(cols_per_row)
            for j, col in enumerate(numeric_cols[i : i + cols_per_row]):
                with row_cols[j]:
                    try:
                        _s = df[col].dropna().sort_values().reset_index(drop=True)
                        _y = (np.arange(1, len(_s) + 1)) / len(_s)
                        fig_ecdf = go.Figure(
                            go.Scatter(
                                x=_s, y=_y, mode="lines",
                                line=dict(color=BLUE, width=2),
                                fill="tozeroy",
                                fillcolor="rgba(108,155,209,0.12)",
                                name=col,
                            )
                        )
                        fig_ecdf.update_layout(
                            title=f"ECDF: {col}",
                            xaxis_title=col, yaxis_title="Cumulative Probability",
                            template=TEMPLATE, **layout_defaults,
                        )
                        st.plotly_chart(fig_ecdf, width="stretch")
                    except Exception:
                        pass

    # ── 10. Bubble chart ──────────────────────────────────────────────────────
    if len(numeric_cols) >= 3:
        st.markdown('<div class="section-header">🫧 Bubble Chart</div>', unsafe_allow_html=True)
        x_c, y_c, s_c = numeric_cols[0], numeric_cols[1], numeric_cols[2]
        color_col = cat_cols[0] if cat_cols else None
        fig_bub = px.scatter(
            df.dropna(subset=[x_c, y_c, s_c]),
            x=x_c, y=y_c, size=s_c, color=color_col, size_max=40,
            title=f"Bubble: {x_c} vs {y_c} (size={s_c})", template=TEMPLATE,
            color_discrete_sequence=COLORWAY,
        )
        fig_bub.update_layout(**layout_defaults)
        st.plotly_chart(fig_bub, width="stretch")

    # ── 11. Treemap ───────────────────────────────────────────────────────────
    if cat_cols and numeric_cols:
        st.markdown('<div class="section-header">🌳 Treemap</div>', unsafe_allow_html=True)
        tc = cat_cols[0]
        nc = numeric_cols[0]
        tm_df = df.groupby(tc)[nc].sum().reset_index().rename(columns={nc: "Total"})
        fig_tree = px.treemap(
            tm_df, path=[tc], values="Total",
            title=f"Treemap: {tc} by {nc}", template=TEMPLATE,
            color="Total", color_continuous_scale="Plasma",
        )
        fig_tree.update_layout(**layout_defaults)
        st.plotly_chart(fig_tree, width="stretch")

    # ── 12. Sunburst ──────────────────────────────────────────────────────────
    if len(cat_cols) >= 2 and numeric_cols:
        st.markdown('<div class="section-header">☀️ Sunburst Chart</div>', unsafe_allow_html=True)
        try:
            sb_df = df.groupby([cat_cols[0], cat_cols[1]])[numeric_cols[0]].sum().reset_index()
            fig_sun = px.sunburst(
                sb_df, path=[cat_cols[0], cat_cols[1]], values=numeric_cols[0],
                title=f"Sunburst: {cat_cols[0]} → {cat_cols[1]} by {numeric_cols[0]}",
                template=TEMPLATE, color=numeric_cols[0],
                color_continuous_scale="Plasma",
            )
            fig_sun.update_layout(**layout_defaults)
            st.plotly_chart(fig_sun, width="stretch")
        except Exception:
            pass

    # ── 13. Funnel chart ──────────────────────────────────────────────────────
    if cat_cols:
        st.markdown('<div class="section-header">🔽 Funnel Chart</div>', unsafe_allow_html=True)
        fc = cat_cols[0]
        fv = df[fc].value_counts().head(10).reset_index()
        fv.columns = [fc, "Count"]
        fig_fun = px.funnel(
            fv, x="Count", y=fc,
            title=f"Funnel: Top values in {fc}", template=TEMPLATE,
            color_discrete_sequence=[ACCENT],
        )
        fig_fun.update_layout(**layout_defaults)
        st.plotly_chart(fig_fun, width="stretch")

    # ── 14. Grouped bar chart ─────────────────────────────────────────────────
    if cat_cols and len(numeric_cols) >= 2:
        st.markdown('<div class="section-header">📊 Grouped Bar Chart</div>', unsafe_allow_html=True)
        try:
            grp_df = df.groupby(cat_cols[0])[numeric_cols[:3]].mean().reset_index()
            fig_grp = px.bar(
                grp_df.melt(id_vars=cat_cols[0], value_vars=numeric_cols[:3]),
                x=cat_cols[0], y="value", color="variable", barmode="group",
                title=f"Grouped Avg by {cat_cols[0]}", template=TEMPLATE,
                color_discrete_sequence=COLORWAY,
            )
            fig_grp.update_layout(**layout_defaults)
            st.plotly_chart(fig_grp, width="stretch")
        except Exception:
            pass

    # ── 15. Pivot heatmap ─────────────────────────────────────────────────────
    if cat_cols and numeric_cols:
        st.markdown('<div class="section-header">🟥 Pivot Heatmap (Category × Numeric)</div>', unsafe_allow_html=True)
        try:
            piv = df.pivot_table(
                values=numeric_cols[0], index=cat_cols[0], aggfunc="mean"
            ).reset_index()
            piv_sorted = piv.sort_values(numeric_cols[0], ascending=False).head(20)
            fig_ph = px.bar(
                piv_sorted, x=cat_cols[0], y=numeric_cols[0],
                color=numeric_cols[0], color_continuous_scale="RdBu",
                title=f"Mean {numeric_cols[0]} by {cat_cols[0]}", template=TEMPLATE,
            )
            fig_ph.update_layout(**layout_defaults)
            st.plotly_chart(fig_ph, width="stretch")
        except Exception:
            pass
