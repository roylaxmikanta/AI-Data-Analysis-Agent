"""Misc routes: config, prefs, health."""
from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel

from core.config import APP_NAME, GROQ_MODEL, MAX_UPLOAD_MB, USER_NAME
from server.owner import owner_of
from server.services import load_prefs, save_prefs

router = APIRouter()


@router.get("/api/health")
def health():
    return {"ok": True}


@router.get("/api/config")
def config():
    return {
        "app_name": APP_NAME,
        "model": GROQ_MODEL,
        "user_name": USER_NAME or "there",
        "retrieval_mode": "Hybrid",
        "max_upload_mb": MAX_UPLOAD_MB,
    }


class Prefs(BaseModel):
    theme: str | None = None
    sidebar_collapsed: bool | None = None
    inspector_open: bool | None = None


@router.get("/api/prefs")
def get_prefs(request: Request):
    p = load_prefs(owner_of(request))
    p.setdefault("theme", "dark")
    p.setdefault("sidebar_collapsed", False)
    p.setdefault("inspector_open", False)
    return p


@router.put("/api/prefs")
def put_prefs(request: Request, p: Prefs):
    owner = owner_of(request)
    cur = load_prefs(owner)
    if p.theme in ("dark", "light"):
        cur["theme"] = p.theme
    if p.sidebar_collapsed is not None:
        cur["sidebar_collapsed"] = p.sidebar_collapsed
    if p.inspector_open is not None:
        cur["inspector_open"] = p.inspector_open
    save_prefs(cur, owner)
    return cur