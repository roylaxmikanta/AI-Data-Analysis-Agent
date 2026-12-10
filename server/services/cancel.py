"""Per-chat cancellation flags (threading.Event)."""
from __future__ import annotations

import threading

_FLAGS: dict = {}
_GUARD = threading.Lock()


def request(chat_id: str) -> None:
    with _GUARD:
        ev = _FLAGS.get(chat_id)
        if ev is None:
            ev = threading.Event()
            _FLAGS[chat_id] = ev
        ev.set()


def clear(chat_id: str) -> None:
    with _GUARD:
        _FLAGS.pop(chat_id, None)


def is_set(chat_id: str) -> bool:
    with _GUARD:
        ev = _FLAGS.get(chat_id)
    return ev.is_set() if ev else False