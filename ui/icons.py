"""
ui/icons.py
───────────
Inline SVG icon strings (stroke = currentColor so CSS controls the colour).
"""
from __future__ import annotations

SPARK = (
    '<svg viewBox="0 0 24 24" width="1em" height="1em" fill="currentColor" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<path d="M12 2c.6 3.9 2.1 5.4 6 6-3.9.6-5.4 2.1-6 6-.6-3.9-2.1-5.4-6-6'
    ' 3.9-.6 5.4-2.1 6-6z"/></svg>'
)

PLUS = (
    '<svg viewBox="0 0 24 24" width="1.2em" height="1.2em" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round">'
    '<path d="M12 5v14M5 12h14"/></svg>'
)

SEARCH = (
    '<svg viewBox="0 0 24 24" width="1.1em" height="1.1em" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round">'
    '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>'
)

MOON = (
    '<svg viewBox="0 0 24 24" width="1.15em" height="1.15em" fill="currentColor">'
    '<path d="M21 12.8A9 9 0 1111.2 3a7 7 0 009.8 9.8z"/></svg>'
)

SUN = (
    '<svg viewBox="0 0 24 24" width="1.15em" height="1.15em" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round">'
    '<circle cx="12" cy="12" r="4.2"/>'
    '<path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4'
    'M19.1 4.9l-1.4 1.4M6.3 17.7l-1.4 1.4"/></svg>'
)

PANEL = (
    '<svg viewBox="0 0 24 24" width="1.1em" height="1.1em" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round">'
    '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/></svg>'
)

CHEVRON = (
    '<svg viewBox="0 0 24 24" width="1.1em" height="1.1em" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round">'
    '<path d="M15 6l-6 6 6 6"/></svg>'
)

DOC = (
    '<svg viewBox="0 0 24 24" width="1em" height="1em" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linejoin="round">'
    '<path d="M6 2h8l4 4v16H6z"/><path d="M14 2v4h4"/></svg>'
)

PIN = (
    '<svg viewBox="0 0 24 24" width="1em" height="1em" fill="currentColor">'
    '<path d="M14 2l-2 7-5 2 1 1 4-1 1 6 1 1 1-7 4-1-1-1-5-1z"/></svg>'
)

MORE = (
    '<svg viewBox="0 0 24 24" width="1.1em" height="1.1em" fill="currentColor">'
    '<circle cx="5" cy="12" r="1.6"/><circle cx="12" cy="12" r="1.6"/>'
    '<circle cx="19" cy="12" r="1.6"/></svg>'
)

LINES = (
    '<svg viewBox="0 0 24 24" width="1.1em" height="1.1em" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round">'
    '<path d="M4 6h16M4 12h16M4 18h10"/></svg>'
)

SEND = (
    '<svg viewBox="0 0 24 24" width="1.2em" height="1.2em" fill="none" '
    'stroke="currentColor" stroke-width="2.4" stroke-linecap="round" '
    'stroke-linejoin="round"><path d="M12 19V5M5 12l7-7 7 7"/></svg>'
)


def icon(name: str) -> str:
    """Return the SVG string for *name* (fallback: empty)."""
    return globals().get(name.upper(), "")