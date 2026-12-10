"""
ui/empty_state.py
─────────────────
Centered empty state: glowing sparkle, serif heading, dashed drop-zone
(restyled ``st.file_uploader``). Returns the uploaded file, if any.
"""
from __future__ import annotations

from typing import Optional

import streamlit as st

from ui import icons


def render_empty_state() -> Optional[object]:
    """Render the empty state; return the uploaded file (or None)."""
    st.markdown(
        f'<div class="empty-wrap">'
        f'<div class="empty-spark">{icons.SPARK}</div>'
        f'<div class="empty-title">Ask anything about your data</div>'
        f'<div class="empty-sub">Add a CSV or Excel file to start a chat, '
        f'then ask questions.</div>',
        unsafe_allow_html=True,
    )
    up = st.file_uploader(
        "Upload a file to start a chat",
        type=["csv", "xlsx", "xls", "xml"],
        accept_multiple_files=False,
        label_visibility="hidden",
        key="empty_uploader",
    )
    st.markdown('</div>', unsafe_allow_html=True)
    return up