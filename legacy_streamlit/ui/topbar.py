"""
ui/topbar.py
────────────
Top bar: app name + dataset-status pill (left), theme toggle + Inspector
buttons (right).
"""
from __future__ import annotations

import streamlit as st

from core.config import APP_NAME
from rag.persistence import load_prefs, save_prefs

_GREY, _GREEN, _AMBER = "#9a9893", "#8fbf8f", "#d9b36c"


def render_topbar(chat: dict, df_present: bool, theme: str) -> None:
    ds = chat.get("dataset") or {}
    if st.session_state.get("indexing"):
        dot, label = _AMBER, "Indexing…"
    elif ds.get("filename"):
        dot = _GREEN
        label = f"{ds['filename']} · {ds.get('rows', 0)} rows · {ds.get('cols', 0)} cols"
    else:
        dot, label = _GREY, "No dataset — upload a CSV or Excel file"

    left, right = st.columns([6, 1])
    with left:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:4px">'
            f'<span class="topbar-title">{APP_NAME}</span>'
            f'<span class="ds-pill"><span class="ds-dot" style="background:{dot}"></span>'
            f'{label}</span></div>',
            unsafe_allow_html=True,
        )
    with right:
        b1, b2 = st.columns(2)
        with b1:
            if st.button("", key="theme_toggle", help="Toggle theme",
                         icon=":material/dark_mode:" if theme == "dark" else ":material/light_mode:"):
                new_theme = "light" if theme == "dark" else "dark"
                st.session_state.theme = new_theme
                p = load_prefs(); p["theme"] = new_theme; save_prefs(p)
                try:
                    st._config.set_option("theme.base", new_theme)
                except Exception:
                    pass
                st.rerun()
        with b2:
            if st.button("Inspector", key="inspector_toggle", icon=":material/notes:"):
                st.session_state.inspector_open = not st.session_state.get("inspector_open", False)
                st.rerun()