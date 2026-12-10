"""
ui/sidebar.py
─────────────
Left sidebar: header, New chat, live search, chat list (count badge + hover
menu), pinned footer with knowledge-base status + model.
"""
from __future__ import annotations

import os

import streamlit as st

from core.config import APP_NAME, GROQ_MODEL, USER_NAME
from rag.persistence import create_chat, list_chats, search_chats, toggle_pin
from ui import icons


def _display_title(c: dict) -> str:
    if c.get("title") and c["title"] != "New chat":
        return c["title"]
    fn = c.get("filename") or ""
    if fn:
        return os.path.splitext(fn)[0]
    return "New chat"


def _file_count(c: dict) -> int:
    return 1 if c.get("filename") else 0


def render_sidebar(active_chat: dict, df_present: bool) -> None:
    with st.sidebar:
        # ── Header row ──
        st.markdown(
            f'<div class="title-row"><div class="app-title">'
            f'<span class="ico">{icons.SPARK}</span>'
            f'<span class="wordmark">{APP_NAME}</span></div>'
            f'<div class="title-actions">{icons.PANEL}</div></div>',
            unsafe_allow_html=True,
        )

        # ── New chat ──
        st.markdown('<div class="new-chat">', unsafe_allow_html=True)
        if st.button("New chat", key="new_chat", icon=":material/add:",
                     use_container_width=True):
            fresh = create_chat()
            st.session_state.active_chat_id = fresh["id"]
            st.session_state.view = "Chat"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Search ──
        st.markdown('<div class="side-search">', unsafe_allow_html=True)
        q = st.text_input("Search chats", placeholder="Search chats…",
                          label_visibility="collapsed", key="sidebar_search")
        st.markdown('</div>', unsafe_allow_html=True)

        chats = search_chats(q) if (q or "").strip() else list_chats()
        active_id = st.session_state.get("active_chat_id", "")

        if not chats:
            st.markdown('<div style="color:var(--muted);font-size:.82rem;padding:2px 8px">'
                        + ("No chats found." if (q or "").strip() else "No chats yet.")
                        + '</div>', unsafe_allow_html=True)
        else:
            pinned = [c for c in chats if c["pinned"]]
            rest = [c for c in chats if not c["pinned"]]
            for c in pinned + rest:
                _row(c, active_id)

        # ── Footer ──
        st.markdown('<div style="flex:1"></div>', unsafe_allow_html=True)
        if not df_present:
            kb = "No dataset"
        elif st.session_state.get("indexing"):
            kb = "Indexing…"
        else:
            kb = "Ready"
        initial = (USER_NAME or "t").strip()[:1].upper() or "T"
        st.markdown(
            f'<div class="side-footer"><div class="avatar">{initial}</div>'
            f'<div><div class="kb-line">Knowledge base: {kb}</div>'
            f'<div class="model-line">{GROQ_MODEL}</div></div></div>',
            unsafe_allow_html=True,
        )


def _row(c: dict, active_id: str) -> None:
    is_active = c["id"] == active_id
    cls = "chat-row chat-row-active" if is_active else "chat-row"
    c1, c2 = st.columns([0.82, 0.18])
    with c1:
        st.markdown(f'<div class="{cls}">', unsafe_allow_html=True)
        label = _display_title(c)
        if st.button(label, key=f"open_{c['id']}",
                     icon=":material/push_pin:" if c["pinned"] else None,
                     use_container_width=True):
            st.session_state.active_chat_id = c["id"]
            st.session_state.view = "Chat"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        with st.popover("", icon=":material/more_horiz:", key=f"pop_{c['id']}"):
            if st.button("✏️ Rename", key=f"m_rename_{c['id']}", use_container_width=True):
                st.session_state.rename_chat_id = c["id"]
                st.rerun()
            if st.button("📌 Unpin" if c["pinned"] else "📌 Pin",
                         key=f"m_pin_{c['id']}", use_container_width=True):
                toggle_pin(c["id"])
                st.rerun()
            if st.button("🗑️ Delete", key=f"m_del_{c['id']}", use_container_width=True):
                st.session_state.delete_chat_id = c["id"]
                st.rerun()