"""
ui/composer.py
──────────────
The composer: a single ``st.chat_input`` (file attach) pinned to the bottom.
Returns the ChatInputValue (or None). Styling lives in ``ui/styles.py``.
"""
from __future__ import annotations

import streamlit as st


def render_composer(has_dataset: bool):
    """Render the composer; return the submitted value (or None)."""
    placeholder = (
        "Ask anything about your data…"
        if has_dataset
        else "Upload a dataset to start asking questions"
    )
    return st.chat_input(
        placeholder,
        accept_file=True,
        file_type=["csv", "xlsx", "xls", "xml"],
    )