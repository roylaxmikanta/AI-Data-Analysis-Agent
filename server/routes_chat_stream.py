"""Streaming routes: upload (SSE progress), messages (SSE), stop."""
from __future__ import annotations

import io
import os

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from core.logger import get_logger
from data.loader import load_dataframe, DataLoadError
from server.owner import owned_chat, rate_limit
from core.config import MAX_UPLOAD_MB
from server.services import get_upload_path, save_chat, save_upload, now_iso
from server.services import cancel
from server.services.answer_service import run_turn
from server.services.dataset_service import get_rag, dataset_info
from server.sse import fmt, ping

log = get_logger(__name__)
router = APIRouter()

_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class _NamedBytesIO(io.BytesIO):
    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name


def _sse(gen) -> StreamingResponse:
    return StreamingResponse(gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.post("/api/chats/{chat_id}/upload")
async def upload(request: Request, chat_id: str, file: UploadFile = File(...),
                 replace: bool = Form(False)):
    chat = owned_chat(request, chat_id)
    rate_limit(request, "upload", limit=15, window_s=600)
    limit = MAX_UPLOAD_MB * 1024 * 1024
    raw = await file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(status_code=413,
                            detail=f"File too large (max {MAX_UPLOAD_MB} MB).")
    ext = os.path.splitext(file.filename or "")[1] or ".csv"

    def gen():
        yield ping()
        yield fmt("stage", {"label": "Reading file…"})
        try:
            df, _t, fh = load_dataframe(_NamedBytesIO(raw, file.filename or "f.csv"))
        except DataLoadError as exc:
            yield fmt("error", {"message": str(exc), "retryable": True}); return
        except Exception as exc:
            yield fmt("error", {"message": f"Could not read file: {exc}", "retryable": True}); return
        if replace is False and chat.get("dataset"):
            yield fmt("error", {"message": "This chat already has a dataset; retry with replace=true.", "retryable": False}); return
        save_upload(fh, raw, ext)
        chat["dataset"] = {"filename": file.filename, "file_hash": fh,
                           "path": str(get_upload_path(fh) or ""),
                           "rows": int(df.shape[0]), "cols": int(df.shape[1])}
        if replace:
            chat["messages"].append({"role": "divider",
                                     "content": f"Dataset changed to {file.filename}",
                                     "timestamp": now_iso()})
        if chat.get("title", "New chat") == "New chat":
            chat["title"] = os.path.splitext(file.filename or "chat")[0]
        save_chat(chat)
        yield fmt("stage", {"label": "Building BM25 + FAISS index…"})
        try:
            get_rag(fh)
        except Exception as exc:
            log.warning("Index build failed: %s", exc)
        yield fmt("stage", {"label": "Ready"})
        yield fmt("done", {"dataset": dataset_info(fh, file.filename)})

    return _sse(gen)


@router.post("/api/chats/{chat_id}/messages")
async def messages(request: Request, chat_id: str, content: str = Form(...)):
    owned_chat(request, chat_id)
    rate_limit(request, "message", limit=30, window_s=600)
    text = (content or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty message.")

    def gen():
        yield ping()
        for ev, data in run_turn(chat_id, text):
            yield fmt(ev, data)

    return _sse(gen)


@router.post("/api/chats/{chat_id}/stop")
def stop(request: Request, chat_id: str):
    owned_chat(request, chat_id)
    cancel.request(chat_id)
    return {"ok": True}