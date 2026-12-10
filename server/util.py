"""Shared helpers: chat id validation (prevents path traversal)."""
from __future__ import annotations

import re

from fastapi import HTTPException

_ID_RE = re.compile(r"^[0-9a-f]{12}$")


def valid_id(chat_id: str) -> str:
    if not _ID_RE.match(chat_id or ""):
        raise HTTPException(status_code=400, detail="Invalid chat id.")
    return chat_id