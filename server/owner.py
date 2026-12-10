"""
server/owner.py
───────────────
Per-visitor isolation for a public deployment.

Every browser gets a random, httpOnly ``cid`` cookie.  Chats are stamped with
that id and only their owner can list / read / modify / delete them.
Chats without an ``owner`` (created before this feature, local use) stay
visible to everyone, so existing local data keeps working.

Also holds a tiny in-memory rate limiter to protect the shared LLM key.
"""
from __future__ import annotations

import re
import threading
import time
import uuid
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from rag.persistence import load_chat
from server.util import valid_id

COOKIE = "cid"
_CID_RE = re.compile(r"^[0-9a-f]{32}$")


def install(app) -> None:
    """Attach the cookie middleware to *app*."""

    @app.middleware("http")
    async def _owner_cookie(request: Request, call_next):
        cid = request.cookies.get(COOKIE, "")
        fresh = not _CID_RE.match(cid)
        if fresh:
            cid = uuid.uuid4().hex
        request.state.owner = cid
        response = await call_next(request)
        if fresh:
            https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
            response.set_cookie(
                COOKIE, cid, max_age=60 * 60 * 24 * 365, httponly=True,
                secure=https, samesite="none" if https else "lax",
            )
        return response


def owner_of(request: Request) -> str:
    return getattr(request.state, "owner", "")


def owned_chat(request: Request, chat_id: str) -> dict:
    """Load a chat the caller is allowed to touch, else 404 (never leak existence)."""
    valid_id(chat_id)
    chat = load_chat(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found.")
    owner = chat.get("owner")
    if owner and owner != owner_of(request):
        raise HTTPException(status_code=404, detail="Chat not found.")
    return chat


# ── Rate limiting ─────────────────────────────────────────────────────────────

_HITS: dict = defaultdict(deque)
_GUARD = threading.Lock()


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "?"


def rate_limit(request: Request, bucket: str, limit: int, window_s: int) -> None:
    """Raise 429 if this IP exceeded *limit* hits of *bucket* in *window_s*."""
    key = (bucket, client_ip(request))
    now = time.monotonic()
    with _GUARD:
        q = _HITS[key]
        while q and now - q[0] > window_s:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(
                status_code=429,
                detail="Too many requests – please wait a few minutes and try again.")
        q.append(now)
