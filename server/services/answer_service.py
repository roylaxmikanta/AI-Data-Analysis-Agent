"""
server/services/answer_service.py
─────────────────────────────────
Wraps rag.retriever.ask_streaming and yields typed SSE events:
  stage / sources / token / trace / title / done / error
Blocking work runs in Starlette's threadpool (sync generator).
"""
from __future__ import annotations

import uuid
from typing import Iterator

from core.logger import get_logger
from rag.retriever import ask_streaming
from server.services import load_chat, save_chat, now_iso
from server.services import cancel
from server.services.dataset_service import get_rag

log = get_logger(__name__)

_TITLE_PROMPT = (
    "Give a 3-6 word title for this conversation. No quotes, no punctuation at "
    "the end. Question: {question} Dataset: {filename}\nTitle:"
)


def run_turn(chat_id: str, question: str) -> Iterator[tuple]:
    """Yield (event, data) tuples for one RAG turn."""
    chat = load_chat(chat_id)
    if chat is None:
        yield ("error", {"message": "Chat not found.", "retryable": False}); return
    ds = chat.get("dataset") or {}
    rag = get_rag(ds.get("file_hash", "")) if ds.get("file_hash") else None
    if rag is None:
        yield ("error", {"message": "Attach a dataset first.", "retryable": False}); return

    cancel.clear(chat_id)
    messages = chat["messages"]
    messages.append({"role": "user", "content": question, "timestamp": now_iso()})
    save_chat(chat)

    yield ("stage", {"label": "Retrieving…"})
    stages: list = []
    try:
        stream, sources, source_type, web_results, trace = ask_streaming(
            rag, question, messages, stage_cb=lambda l: stages.append(l)
        )
    except Exception as exc:
        yield ("error", {"message": f"Retrieval failed: {exc}", "retryable": True}); return

    for s in stages:
        yield ("stage", {"label": s})

    scores = trace.rerank_top_scores or []
    items = [{"text": s[:600], "rerank_score": (scores[i] if i < len(scores) else None),
              "origin": "both"} for i, s in enumerate(sources)]
    yield ("sources", {"source_type": source_type, "items": items,
                       "web_results": web_results})

    parts: list = []
    stopped = False
    try:
        for tok in stream:
            if cancel.is_set(chat_id):
                stopped = True; break
            parts.append(tok)
            yield ("token", {"text": tok})
    except Exception as exc:
        if not parts:
            yield ("error", {"message": f"Generation failed: {exc}", "retryable": True}); return
        parts.append(f"\n\n⚠️ {exc}")

    full = "".join(parts)
    if stopped:
        full += " …(stopped)"
    if not full:
        yield ("error", {"message": "The model returned an empty answer.", "retryable": True}); return

    yield ("trace", trace.to_dict())

    msg = {"role": "assistant", "content": full, "sources": sources,
           "source_type": source_type, "web_results": web_results,
           "trace": trace.to_dict(), "timestamp": now_iso(),
           "id": uuid.uuid4().hex[:12], "stopped": stopped}
    messages.append(msg)
    save_chat(chat)

    if chat.get("title_is_auto", True) and chat.get("title", "New chat") == "New chat":
        title = _auto_title(rag, question, ds.get("filename", ""))
        chat["title"] = title
        save_chat(chat)
        yield ("title", {"title": title})

    yield ("done", {"message_id": msg["id"], "stopped": stopped})


def _auto_title(rag: dict, question: str, filename: str) -> str:
    first_q = question
    try:
        from langchain_core.messages import HumanMessage
        resp = rag["llm"].invoke([HumanMessage(content=_TITLE_PROMPT.format(
            question=first_q[:200], filename=filename))])
        t = (resp.content or "").strip().strip('"').strip("'")
        t = " ".join(t.split())
        if t and len(t) <= 60:
            return t
    except Exception:
        pass
    return first_q[:40].rstrip() + ("…" if len(first_q) > 40 else "")