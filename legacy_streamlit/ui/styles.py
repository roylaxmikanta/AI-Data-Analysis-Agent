"""
ui/styles.py
────────────
Global CSS. Every colour is a CSS variable; ``inject_css(theme)`` swaps them.
Fonts: Newsreader (headings) · Inter (UI) · JetBrains Mono (model name).
"""
from __future__ import annotations

import streamlit as st

_PALETTES = {
    "dark": dict(page="#262624", sidebar="#1f1e1d", card="#30302e", bd="#3f3e3b",
                 text="#ececec", muted="#9a9893", hover="#34332f", scroll="#4a4945",
                 tint="rgba(222,123,90,0.16)", tint2="rgba(222,123,90,0.24)",
                 shadow="rgba(0,0,0,0.4)"),
    "light": dict(page="#faf9f5", sidebar="#f0eee6", card="#ffffff", bd="#e0ddd3",
                  text="#1f1e1d", muted="#6b6a65", hover="#e8e5db", scroll="#d8d4c8",
                  tint="rgba(222,123,90,0.14)", tint2="rgba(222,123,90,0.22)",
                  shadow="rgba(0,0,0,0.12)"),
}

_FONTS = (
    "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;"
    "700&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600;6..72,700"
    "&family=JetBrains+Mono:wght@400;500&display=swap');"
)


def _root(p: dict) -> str:
    return f"""
:root{{
 --page:{p['page']};--sidebar:{p['sidebar']};--card:{p['card']};--bd:{p['bd']};
 --text:{p['text']};--muted:{p['muted']};--hover:{p['hover']};--scroll:{p['scroll']};
 --accent:#de7b5a;--accent-hov:#c96a4b;--accent-rgb:222,123,90;
 --tint:{p['tint']};--tint2:{p['tint2']};--on-accent:#fff;--shadow:{p['shadow']};
 --serif:'Newsreader',Georgia,serif;--mono:'JetBrains Mono',monospace;
}}"""


def _build(theme: str) -> str:
    p = _PALETTES.get(theme, _PALETTES["dark"])
    return f"""<style>{_FONTS}{_root(p)}
html,body,[class*="css"],.stMarkdown,.stButton>button,.stTextInput input,textarea{{
 font-family:'Inter',sans-serif;color:var(--text);}}
.stApp{{background:var(--page);}}
h1,h2,h3{{font-family:var(--serif);}}

/* ── Sidebar ── */
section[data-testid="stSidebar"]{{background:var(--sidebar);border-right:1px solid var(--bd);width:300px!important;}}
section[data-testid="stSidebar"] .stMarkdown,section[data-testid="stSidebar"] label{{color:var(--text);}}
.app-title{{display:flex;align-items:center;gap:9px;padding:6px 6px 14px;}}
.app-title .ico{{color:var(--accent);display:inline-flex;font-size:22px;line-height:1;}}
.app-title .wordmark{{font-family:var(--serif);font-size:22px;font-weight:700;letter-spacing:-.3px;}}
.title-row{{display:flex;align-items:center;justify-content:space-between;}}
.title-actions .stButton>button{{background:transparent;border:none;color:var(--muted);padding:2px 6px;min-height:0;height:auto;}}

.new-chat .stButton>button{{width:100%;height:44px;background:var(--accent);color:var(--on-accent);
 border:none;border-radius:12px;font-weight:600;font-size:.95rem;justify-content:center;}}
.new-chat .stButton>button:hover{{background:var(--accent-hov);}}

.side-search .stTextInput input{{background:transparent;border:none;border-bottom:1px solid var(--bd);
 border-radius:0;color:var(--text);padding:6px 2px;}}
.side-search .stTextInput input:focus{{border-color:var(--accent);}}

.chat-row .stButton>button{{height:44px;justify-content:flex-start;text-align:left;background:transparent;
 border:none;color:var(--text);border-radius:12px;padding:0 10px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}}
.chat-row .stButton>button:hover{{background:var(--hover);}}
.chat-row-active .stButton>button{{background:var(--card);}}
.chat-badge{{display:inline-flex;align-items:center;gap:3px;background:var(--card);border:1px solid var(--bd);
 color:var(--muted);border-radius:999px;padding:1px 8px;font-size:.72rem;}}
.chat-pin{{color:var(--accent);display:inline-flex;}}
.row-menu [data-testid="stPopover"] button{{background:transparent;border:none;color:var(--muted);opacity:.5;padding:2px 4px;}}
.chat-row:hover .row-menu [data-testid="stPopover"] button,.chat-row-active .row-menu [data-testid="stPopover"] button{{opacity:1;}}

.side-footer{{border-top:1px solid var(--bd);padding-top:12px;display:flex;gap:10px;align-items:center;}}
.avatar{{width:36px;height:36px;border-radius:50%;background:var(--accent);color:var(--on-accent);
 display:flex;align-items:center;justify-content:center;font-weight:600;flex:0 0 auto;}}
.kb-line{{color:var(--accent);font-size:.82rem;font-weight:600;line-height:1.1;}}
.model-line{{font-family:var(--mono);color:var(--muted);font-size:.72rem;}}

/* ── Top bar ── */
.topbar{{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--bd);
 padding:6px 4px 10px;margin-bottom:8px;}}
.topbar-title{{font-family:var(--serif);font-size:20px;font-weight:600;}}
.ds-pill{{display:inline-flex;align-items:center;gap:7px;background:var(--card);border:1px solid var(--bd);
 border-radius:999px;padding:4px 12px;font-size:.78rem;color:var(--muted);margin-left:12px;}}
.ds-dot{{width:8px;height:8px;border-radius:50%;}}
.icon-btn .stButton>button{{background:var(--card);border:1px solid var(--bd);color:var(--text);
 border-radius:12px;min-width:40px;height:40px;}}
.outline-btn .stButton>button{{background:transparent;border:1px solid var(--bd);color:var(--text);border-radius:12px;height:40px;}}

/* ── Empty state ── */
.empty-wrap{{max-width:720px;margin:6vh auto 0;text-align:center;}}
.empty-spark{{font-size:56px;color:var(--accent);line-height:1;
 filter:drop-shadow(0 0 18px rgba(var(--accent-rgb),0.55));}}
.empty-title{{font-family:var(--serif);font-size:48px;font-weight:600;letter-spacing:-1px;margin:14px 0 8px;}}
.empty-sub{{color:var(--muted);font-size:1rem;margin-bottom:26px;}}

/* Drop-zone (restyle st.file_uploader) */
[data-testid="stFileUploaderDropzone"]{{background:transparent!important;border:1.5px dashed var(--bd)!important;
 border-radius:16px!important;padding:26px!important;position:relative;}}
[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderDropzone"] button{{display:none!important;}}
[data-testid="stFileUploaderDropzone"]::before{{content:"📄  Upload a file to start a chat";
 display:block;font-weight:600;color:var(--text);font-size:1rem;margin-bottom:6px;}}
[data-testid="stFileUploaderDropzone"]::after{{content:"click or drag & drop · CSV, XLSX, XML";
 display:block;color:var(--muted);font-size:.85rem;}}

/* ── Segmented (Chat/Overview/Charts) ── */
.seg{{display:inline-flex;background:var(--card);border:1px solid var(--bd);border-radius:999px;padding:3px;gap:2px;}}
.seg .stButton>button{{border:none!important;background:transparent!important;color:var(--muted)!important;
 border-radius:999px!important;padding:4px 16px!important;font-size:.85rem!important;font-weight:500!important;}}
.seg .stButton>button[kind="primary"]{{background:var(--page)!important;color:var(--text)!important;}}

/* ── Composer ── */
[data-testid="stChatInput"]{{background:var(--card);border:1px solid var(--bd);border-radius:28px;padding:10px 14px;max-width:960px;margin:0 auto;}}
[data-testid="stChatInput"] textarea{{color:var(--text);background:transparent;}}
[data-testid="stChatInput"] textarea::placeholder{{color:var(--muted);}}

/* ── Messages ── */
.chat-user{{background:var(--card);border-radius:18px;padding:.7rem 1.1rem;margin:.4rem 0 .4rem auto;
 color:var(--text);max-width:72%;font-size:.95rem;line-height:1.45;}}
.chat-assistant-plain{{color:var(--text);font-size:.97rem;line-height:1.55;padding:.2rem 0;}}
.source-pill{{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--bd);border-radius:999px;
 padding:3px 11px;font-size:.72rem;color:var(--muted);margin-bottom:6px;}}
.source-pill .dot{{width:7px;height:7px;border-radius:50%;}}
.divider-msg{{color:var(--muted);font-size:.78rem;text-align:center;margin:6px 0;}}

/* ── Inspector ── */
.inspector{{background:var(--card);border:1px solid var(--bd);border-left:2px solid var(--accent);
 border-radius:16px;padding:14px;height:100%;}}
.insp-title{{font-family:var(--serif);font-size:1.05rem;font-weight:600;margin-bottom:8px;}}
.trace-line{{font-size:.82rem;color:var(--text);line-height:1.6;}}
.trace-muted{{color:var(--muted);}}
.trace-score{{color:var(--accent);font-weight:600;}}

/* ── Overview cards ── */
.metric-card{{background:var(--card);border:1px solid var(--bd);border-radius:16px;padding:1rem 1.1rem;}}
.metric-label{{color:var(--muted);font-size:.72rem;text-transform:uppercase;letter-spacing:.8px;}}
.metric-value{{color:var(--text);font-size:1.7rem;font-weight:600;margin-top:2px;}}
.metric-sub{{color:var(--muted);font-size:.72rem;}}
.section-header{{color:var(--text);font-size:1.1rem;font-weight:600;margin:1rem 0 .5rem;
 padding-bottom:.35rem;border-bottom:1px solid var(--bd);}}

/* ── Native widgets ── */
[data-testid="stExpander"]{{background:var(--card);border:1px solid var(--bd)!important;border-radius:12px;}}
[data-testid="stPopover"]>div,[data-testid="stDialog"] div[role="dialog"]{{background:var(--card)!important;
 color:var(--text)!important;border:1px solid var(--bd)!important;border-radius:14px!important;box-shadow:0 6px 24px var(--shadow)!important;}}
.stTextInput input,.stTextArea textarea{{background:var(--card)!important;color:var(--text)!important;border-color:var(--bd)!important;}}
.stDataFrame{{border-radius:12px;overflow:hidden;}}
::-webkit-scrollbar{{width:7px;height:7px;}}::-webkit-scrollbar-thumb{{background:var(--scroll);border-radius:4px;}}
.stButton>button{{border-radius:12px;font-weight:500;}}
/* hide Streamlit default header (Deploy/menu) */
header[data-testid="stHeader"]{{background:transparent;}} header[data-testid="stHeader"] #MainMenu{{visibility:hidden;}}
</style>"""


def inject_css(theme: str = "dark") -> None:
    st.markdown(_build(theme), unsafe_allow_html=True)