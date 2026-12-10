"""Chat CRUD + search routes (scoped to the calling visitor)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from server.owner import owned_chat, owner_of
from server.services import (create_chat, delete_chat, list_chats, save_chat,
                             search_chats)

router = APIRouter()


@router.get("/api/chats")
def chats(request: Request, q: str | None = None):
    owner = owner_of(request)
    return search_chats(q, owner) if (q or "").strip() else list_chats(owner)


@router.post("/api/chats")
def new_chat(request: Request):
    chat = create_chat(owner=owner_of(request))
    return {"id": chat["id"]}


@router.get("/api/chats/{chat_id}")
def get_chat(request: Request, chat_id: str):
    chat = dict(owned_chat(request, chat_id))
    chat.pop("owner", None)
    return chat


class Patch(BaseModel):
    title: str | None = None
    pinned: bool | None = None


@router.patch("/api/chats/{chat_id}")
def patch_chat(request: Request, chat_id: str, body: Patch):
    chat = owned_chat(request, chat_id)
    if body.title is not None:
        if not body.title.strip():
            raise HTTPException(status_code=400, detail="Title cannot be empty.")
        chat["title"] = body.title.strip()
        chat["title_is_auto"] = False
    if body.pinned is not None:
        chat["pinned"] = body.pinned
    save_chat(chat)
    return {"ok": True, "title": chat["title"], "pinned": chat["pinned"]}


@router.delete("/api/chats/{chat_id}")
def del_chat(request: Request, chat_id: str):
    owned_chat(request, chat_id)
    delete_chat(chat_id)
    return {"ok": True}
