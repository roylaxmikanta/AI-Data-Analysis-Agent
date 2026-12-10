"""Data routes: dataset schema/preview, overview numbers, charts JSON."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from server.owner import owned_chat, owner_of
from server.services import load_prefs
from server.services.dataset_service import dataset_info, overview, charts

router = APIRouter()


def _ds(request: Request, chat_id: str):
    chat = owned_chat(request, chat_id)
    ds = chat.get("dataset") or {}
    if not ds.get("file_hash"):
        raise HTTPException(status_code=400, detail="No dataset in this chat.")
    return ds


@router.get("/api/chats/{chat_id}/dataset")
def get_dataset(request: Request, chat_id: str):
    ds = _ds(request, chat_id)
    info = dataset_info(ds["file_hash"], ds.get("filename", ""))
    if info is None:
        raise HTTPException(status_code=404, detail="Dataset file missing.")
    return info


@router.get("/api/chats/{chat_id}/overview")
def get_overview(request: Request, chat_id: str):
    ds = _ds(request, chat_id)
    ov = overview(ds["file_hash"])
    if ov is None:
        raise HTTPException(status_code=404, detail="Dataset file missing.")
    return ov


@router.get("/api/chats/{chat_id}/charts")
def get_charts(request: Request, chat_id: str):
    ds = _ds(request, chat_id)
    theme = load_prefs(owner_of(request)).get("theme", "dark")
    figs = charts(ds["file_hash"], theme)
    if figs is None:
        raise HTTPException(status_code=404, detail="Dataset file missing.")
    return {"charts": figs}