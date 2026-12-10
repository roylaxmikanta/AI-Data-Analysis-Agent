"""
app.py
──────
RAGForge-style entry point (name from APP_NAME). Orchestrates the sidebar,
top bar, empty state / chat / overview / charts views, the Inspector drawer,
the composer, and the rename/delete/replace dialogs.

Run:  streamlit run app.py
"""
from __future__ import annotations

import sys as _sys
import pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent))

import io
import os
from datetime import datetime

import streamlit as st


class _NamedBytesIO(io.BytesIO):
    """BytesIO carrying a ``name`` so the loader can detect the extension."""

    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name


st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

from core.config import APP_NAME, GROQ_MODEL  # noqa: E402
from ui.styles import inject_css  # noqa: E402
from ui.sidebar import render_sidebar  # noqa: E402
from ui.topbar import render_topbar  # noqa: E402
from ui.empty_state import render_empty_state  # noqa: E402
from ui.composer import render_composer  # noqa: E402
from ui.inspector import render_inspector  # noqa: E402
from ui.chatbot import render_chatbot, ensure_rag_obj  # noqa: E402
from ui.overview import render_overview  # noqa: E402
from ui.visualizations import render_visualizations  # noqa: E402
from data.loader import load_dataframe, DataLoadError  # noqa: E402
from rag.persistence import (  # noqa: E402
    create_chat, delete_chat, list_chats, load_chat, load_prefs, migrate_legacy,
    rename_chat, save_chat, save_prefs, save_upload, get_upload_path,
)

# ── Theme (persisted) + CSS ───────────────────────────────────────────────────
prefs = load_prefs()
theme = prefs.get("theme", "dark")
if theme not in ("dark", "light"):
    theme = "dark"
st.session_state.theme = theme
inject_css(theme)
try:
    st._config.set_option("theme.base", theme)
except Exception:
    pass
migrate_legacy()

# ── Session defaults ──────────────────────────────────────────────────────────
st.session_state.setdefault("active_chat_id", "")
st.session_state.setdefault("view", "Chat")
st.session_state.setdefault("pending_question", None)
st.session_state.setdefault("pending_replace", None)
st.session_state.setdefault("inspector_open", False)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _active_chat() -> dict:
    cid = st.session_state.get("active_chat_id", "")
    chat = load_chat(cid) if cid else None
    if chat is None:
        chat = create_chat()
        st.session_state.active_chat_id = chat["id"]
    return chat


def _df_for_chat(chat: dict):
    ds = chat.get("dataset") or {}
    fh = ds.get("file_hash", "")
    if not fh:
        return None, []
    ck = f"df_cache_{fh}"
    if ck in st.session_state:
        return st.session_state[ck][2], st.session_state[ck][1]
    path = get_upload_path(fh)
    if not path or not path.exists():
        return None, []
    try:
        with open(path, "rb") as f:
            df, _t, _h = load_dataframe(f)
        st.session_state[ck] = (None, df.columns.tolist(), df)
        return df, df.columns.tolist()
    except Exception:
        return None, []


def _chat_view(chat: dict, df, columns) -> None:
    fh = (chat.get("dataset") or {}).get("file_hash", "")
    rag = ensure_rag_obj(df, fh) if df is not None else None
    st.session_state.indexing = False
    render_chatbot(chat, rag, df, columns)


def _handle_upload(up, text: str) -> None:
    try:
        raw = up.getvalue()
    except Exception:
        raw = b""
    ext = os.path.splitext(up.name)[1] or ".csv"
    try:
        df, _t, fh = load_dataframe(_NamedBytesIO(raw, up.name))
    except DataLoadError as exc:
        st.error(str(exc)); st.stop(); return
    except Exception as exc:
        st.error(f"Could not read that file: {exc}"); st.stop(); return
    save_upload(fh, raw, ext)
    chat = _active_chat()
    if chat.get("dataset"):
        st.session_state.pending_replace = {"raw": raw, "ext": ext,
                                            "filename": up.name, "text": text}
        st.rerun(); return
    stem = os.path.splitext(up.name)[0]
    chat["dataset"] = {"filename": up.name, "file_hash": fh,
                       "path": str(get_upload_path(fh) or ""),
                       "rows": df.shape[0], "cols": df.shape[1]}
    if chat.get("title", "New chat") == "New chat":
        chat["title"] = stem
    save_chat(chat)
    st.session_state[f"df_cache_{fh}"] = (None, df.columns.tolist(), df)
    st.session_state.view = "Chat"
    if text:
        st.session_state.pending_question = text
    st.rerun()


# ── Dialogs ───────────────────────────────────────────────────────────────────
@st.dialog("Rename chat")
def _rename_dialog():
    cid = st.session_state.get("rename_chat_id", "")
    chat = load_chat(cid) or {}
    new = st.text_input("Title", value=chat.get("title", ""), key=f"rn_{cid}")
    a, b = st.columns(2)
    if a.button("Save", type="primary", key=f"rs_{cid}", use_container_width=True):
        if new and new.strip():
            rename_chat(cid, new.strip()); st.session_state.pop("rename_chat_id", None); st.rerun()
        else:
            st.error("Title cannot be empty.")
    if b.button("Cancel", key=f"rc_{cid}", use_container_width=True):
        st.session_state.pop("rename_chat_id", None); st.rerun()


@st.dialog("Delete chat?")
def _delete_dialog():
    cid = st.session_state.get("delete_chat_id", "")
    chat = load_chat(cid) or {}
    st.write(f"**{chat.get('title', 'This chat')}**")
    st.caption("This cannot be undone.")
    a, b = st.columns(2)
    if a.button("Delete", type="primary", key=f"dy_{cid}", use_container_width=True):
        delete_chat(cid); st.session_state.pop("delete_chat_id", None)
        rem = list_chats()
        st.session_state.active_chat_id = rem[0]["id"] if rem else ""
        st.rerun()
    if b.button("Cancel", key=f"dn_{cid}", use_container_width=True):
        st.session_state.pop("delete_chat_id", None); st.rerun()


@st.dialog("Replace the dataset in this chat?")
def _replace_dialog():
    up = st.session_state.get("pending_replace") or {}
    st.write(f"Attach **{up.get('filename', 'this file')}** to this chat?")
    a, b = st.columns(2)
    if a.button("Replace", type="primary", key="rpy", use_container_width=True):
        _do_attach(True)
    if b.button("Start a new chat with it", key="rpn", use_container_width=True):
        _do_attach(False)


def _do_attach(replace: bool) -> None:
    up = st.session_state.pop("pending_replace", None)
    if not up:
        st.rerun(); return
    try:
        df, _t, fh = load_dataframe(_NamedBytesIO(up["raw"], up["filename"]))
    except DataLoadError as exc:
        st.error(str(exc)); st.rerun(); return
    save_upload(fh, up["raw"], up["ext"])
    if replace:
        chat = _active_chat()
        chat["dataset"] = {"filename": up["filename"], "file_hash": fh,
                           "path": str(get_upload_path(fh) or ""),
                           "rows": df.shape[0], "cols": df.shape[1]}
        chat["messages"].append({"role": "divider",
                                 "content": f"Dataset changed to {up['filename']}",
                                 "timestamp": datetime.now().isoformat()})
        save_chat(chat)
    else:
        chat = create_chat(dataset={"filename": up["filename"], "file_hash": fh,
                                    "path": str(get_upload_path(fh) or ""),
                                    "rows": df.shape[0], "cols": df.shape[1]})
        if chat.get("title", "New chat") == "New chat":
            chat["title"] = os.path.splitext(up["filename"])[0]; save_chat(chat)
        st.session_state[f"df_cache_{fh}"] = (None, df.columns.tolist(), df)
    st.session_state.active_chat_id = chat["id"]
    st.session_state.view = "Chat"
    if up.get("text"):
        st.session_state.pending_question = up["text"]
    st.rerun()


# ════════════════════════════════════════════════════════════════════════════════
# LAYOUT
# ════════════════════════════════════════════════════════════════════════════════
chat = _active_chat()
df, columns = _df_for_chat(chat)
fh = (chat.get("dataset") or {}).get("file_hash", "")
st.session_state.indexing = bool(fh) and f"rag_chain_{fh}" not in st.session_state

render_sidebar(chat, df is not None)
render_topbar(chat, df is not None, theme)

if df is None:
    up = render_empty_state()
    if up is not None:
        _handle_upload(up, "")
else:
    if "view_seg" not in st.session_state:
        st.session_state.view_seg = st.session_state.view
    v = st.segmented_control("View", ["Chat", "Overview", "Charts"], key="view_seg")
    if v:
        st.session_state.view = v
    view = st.session_state.view
    if view == "Overview":
        render_overview(df, theme)
    elif view == "Charts":
        render_visualizations(df, theme=theme)
    else:
        asst = [m for m in chat["messages"] if m.get("role") == "assistant"]
        selected = asst[-1] if asst else None
        if st.session_state.get("inspector_open"):
            left, right = st.columns([3, 1.25])
            with left:
                _chat_view(chat, df, columns)
            with right:
                render_inspector(chat, df, selected)
        else:
            _chat_view(chat, df, columns)

# ── Composer (pinned bottom) ──────────────────────────────────────────────────
composer = render_composer(df is not None)
if composer is not None:
    try:
        text = (composer["text"] or "").strip()
    except Exception:
        text = (getattr(composer, "text", "") or "").strip()
    try:
        files = composer["files"] or []
    except Exception:
        files = getattr(composer, "files", []) or []
    if files:
        _handle_upload(files[0], text)
    elif text:
        if df is not None:
            st.session_state.pending_question = text
            st.session_state.view = "Chat"
            st.rerun()
        else:
            st.toast("Attach a file first to start chatting.", icon="📎")

# ── Queued dialogs ────────────────────────────────────────────────────────────
if st.session_state.get("rename_chat_id"):
    _rename_dialog()
elif st.session_state.get("delete_chat_id"):
    _delete_dialog()
elif st.session_state.get("pending_replace"):
    _replace_dialog()