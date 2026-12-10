"""
rag/persistence.py
──────────────────
One-file-per-chat persistence (chat_id model).

Layout (all local to the project):
  .chats/<chat_id>.json          the whole chat (metadata + messages)
  .uploads/<file_hash>.<ext>     the original uploaded file (shared by hash)
  .app_state/prefs.json          app-wide preferences (e.g. theme)

Chat schema::

  {
    "id": "...", "title": "New chat", "title_is_auto": true, "pinned": false,
    "created": "ISO", "updated": "ISO",
    "dataset": {"filename","file_hash","path","rows","cols"},   # or null
    "messages": [ {role, content, timestamp, source_type,
                   sources, web_results, trace} ]
  }

Writes are atomic (``.tmp`` then ``os.replace``) so a crash cannot corrupt a
chat.  Legacy ``.chat_history/<hash>.json`` files are migrated once on startup.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from core.config import (
    APP_STATE_DIR,
    CHAT_HISTORY_DIR,
    CHATS_DIR,
    UPLOADS_DIR,
)
from core.logger import get_logger

log = get_logger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def now_iso() -> str:
    """Current UTC time as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _chat_path(chat_id: str) -> Path:
    return CHATS_DIR / f"{chat_id}.json"


def _atomic_write(path: Path, data: dict) -> None:
    """Write *data* as JSON atomically (tmp file + os.replace)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception as exc:
        log.warning("Could not write %s: %s", path.name, exc)
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass


def _read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        log.warning("Could not read %s: %s", path.name, exc)
        return None


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def _light(chat: dict) -> dict:
    """Return light metadata (no messages) for list/search results."""
    ds = chat.get("dataset") or {}
    return {
        "id":            chat.get("id", ""),
        "title":         chat.get("title", "New chat"),
        "title_is_auto": chat.get("title_is_auto", True),
        "pinned":        chat.get("pinned", False),
        "created":       chat.get("created", ""),
        "updated":       chat.get("updated", ""),
        "filename":      ds.get("filename", ""),
        "file_hash":     ds.get("file_hash", ""),
        "rows":          ds.get("rows", 0),
        "cols":          ds.get("cols", 0),
        "message_count": len(chat.get("messages", [])),
    }


# ── Public API: chats ─────────────────────────────────────────────────────────

def create_chat(
    dataset: Optional[dict] = None,
    title: str = "New chat",
    title_is_auto: bool = True,
    owner: Optional[str] = None,
) -> dict:
    """Create a brand-new empty chat and persist it. Returns the chat dict."""
    now = now_iso()
    chat = {
        "id":            _new_id(),
        "title":         title or "New chat",
        "title_is_auto": title_is_auto,
        "pinned":        False,
        "created":       now,
        "updated":       now,
        "dataset":       dataset,
        "messages":      [],
    }
    if owner:
        chat["owner"] = owner
    _atomic_write(_chat_path(chat["id"]), chat)
    log.info("Created chat %s", chat["id"])
    return chat


def load_chat(chat_id: str) -> Optional[dict]:
    """Load a full chat by id (None if missing/corrupt)."""
    return _read_json(_chat_path(chat_id))


def save_chat(chat: dict) -> None:
    """Persist *chat* (updates ``updated``)."""
    chat["updated"] = now_iso()
    _atomic_write(_chat_path(chat["id"]), chat)


def _visible(data: dict, owner: Optional[str]) -> bool:
    """owner=None → no filtering; otherwise own chats + legacy ownerless ones."""
    if owner is None:
        return True
    return data.get("owner") in (None, "", owner)


def list_chats(owner: Optional[str] = None) -> List[dict]:
    """Return light metadata for all chats, pinned first then updated desc."""
    chats: List[dict] = []
    for p in CHATS_DIR.glob("*.json"):
        if p.name.endswith(".tmp"):
            continue
        data = _read_json(p)
        if data and data.get("id") and _visible(data, owner):
            chats.append(_light(data))
    chats.sort(key=lambda c: (not c["pinned"], _neg_time(c["updated"])))
    return chats


def _neg_time(iso: str) -> float:
    """Sort key that orders ISO timestamps newest-first (negated epoch)."""
    try:
        return -datetime.fromisoformat(iso).timestamp()
    except Exception:
        return 0.0


def rename_chat(chat_id: str, title: str) -> bool:
    """Rename a chat (sets title_is_auto=false). Returns True on success."""
    chat = load_chat(chat_id)
    if not chat:
        return False
    title = (title or "").strip()
    if not title:
        return False
    chat["title"] = title
    chat["title_is_auto"] = False
    save_chat(chat)
    return True


def toggle_pin(chat_id: str) -> bool:
    """Toggle the pinned flag. Returns the new pinned state (None if missing)."""
    chat = load_chat(chat_id)
    if not chat:
        return None  # type: ignore[return-value]
    chat["pinned"] = not chat.get("pinned", False)
    save_chat(chat)
    return chat["pinned"]


def delete_chat(chat_id: str) -> None:
    """Delete a chat file and its upload if no other chat uses that hash."""
    chat = load_chat(chat_id)
    path = _chat_path(chat_id)
    try:
        if path.exists():
            path.unlink()
    except Exception as exc:
        log.warning("Could not delete chat %s: %s", chat_id, exc)
    if chat:
        fh = (chat.get("dataset") or {}).get("file_hash")
        if fh and not _hash_in_use(fh, exclude=chat_id):
            delete_upload(fh)
    log.info("Deleted chat %s", chat_id)


def search_chats(query: str, owner: Optional[str] = None) -> List[dict]:
    """Case-insensitive search over title + message text. Returns light meta."""
    q = (query or "").strip().lower()
    if not q:
        return list_chats(owner)
    out: List[dict] = []
    for p in CHATS_DIR.glob("*.json"):
        if p.name.endswith(".tmp"):
            continue
        data = _read_json(p)
        if not data or not data.get("id") or not _visible(data, owner):
            continue
        if q in str(data.get("title", "")).lower():
            out.append(_light(data))
            continue
        for m in data.get("messages", []):
            if q in str(m.get("content", "")).lower():
                out.append(_light(data))
                break
    out.sort(key=lambda c: (not c["pinned"], _neg_time(c["updated"])))
    return out


# ── Uploads ───────────────────────────────────────────────────────────────────

def save_upload(file_hash: str, data: bytes, ext: str) -> Optional[Path]:
    """Persist raw uploaded bytes to ``.uploads/<file_hash><ext>``."""
    ext = ext if ext.startswith(".") else f".{ext}"
    path = UPLOADS_DIR / f"{file_hash}{ext.lower()}"
    try:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
        log.debug("Saved upload → %s (%d bytes)", path.name, len(data))
        return path
    except Exception as exc:
        log.warning("Could not save upload: %s", exc)
        return None


def get_upload_path(file_hash: str) -> Optional[Path]:
    """Return the cached upload path for *file_hash*, or None."""
    matches = sorted(UPLOADS_DIR.glob(f"{file_hash}.*"))
    return matches[0] if matches else None


def delete_upload(file_hash: str) -> None:
    """Remove the cached upload for *file_hash* (if any)."""
    for p in UPLOADS_DIR.glob(f"{file_hash}.*"):
        try:
            p.unlink()
        except Exception as exc:
            log.warning("Could not delete upload %s: %s", p.name, exc)


def _hash_in_use(file_hash: str, exclude: Optional[str] = None) -> bool:
    """True if any chat other than *exclude* references *file_hash*."""
    for p in CHATS_DIR.glob("*.json"):
        if p.name.endswith(".tmp"):
            continue
        data = _read_json(p)
        if not data:
            continue
        if exclude and data.get("id") == exclude:
            continue
        if (data.get("dataset") or {}).get("file_hash") == file_hash:
            return True
    return False


# ── Preferences ───────────────────────────────────────────────────────────────

def _prefs_path(owner: Optional[str]) -> Path:
    return APP_STATE_DIR / (f"prefs_{owner}.json" if owner else "prefs.json")


def load_prefs(owner: Optional[str] = None) -> dict:
    """Load preferences (per visitor when *owner* given; default dark theme)."""
    data = _read_json(_prefs_path(owner))
    if not data:
        return {"theme": "dark"}
    data.setdefault("theme", "dark")
    return data


def save_prefs(prefs: dict, owner: Optional[str] = None) -> None:
    """Persist preferences atomically."""
    _atomic_write(_prefs_path(owner), prefs)


# ── Legacy migration ──────────────────────────────────────────────────────────

def migrate_legacy() -> int:
    """
    Convert every legacy ``.chat_history/<hash>.json`` into a chat once.

    The old file is renamed to ``<hash>.json.migrated`` afterwards so the
    migration runs exactly once.  Returns the number of chats migrated.
    """
    if not CHAT_HISTORY_DIR.exists():
        return 0
    migrated = 0
    for p in CHAT_HISTORY_DIR.glob("*.json"):
        if p.name.endswith(".meta.json") or p.name.endswith(".migrated"):
            continue
        file_hash = p.stem
        try:
            history = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            history = []
        if not isinstance(history, list):
            history = []

        meta = _read_json(CHAT_HISTORY_DIR / f"{file_hash}.meta.json") or {}
        title = meta.get("title") or _first_question(history, 40) or "New chat"
        upload = get_upload_path(file_hash)
        dataset = None
        if upload:
            dataset = {
                "filename": meta.get("filename", upload.name),
                "file_hash": file_hash,
                "path": str(upload),
                "rows": meta.get("rows", 0),
                "cols": meta.get("cols", 0),
            }
        now = now_iso()
        chat = {
            "id":            _new_id(),
            "title":         title,
            "title_is_auto": not meta.get("title"),
            "pinned":        False,
            "created":       meta.get("created", now),
            "updated":       meta.get("updated", now),
            "dataset":       dataset,
            "messages":      history,
        }
        _atomic_write(_chat_path(chat["id"]), chat)
        try:
            p.rename(p.with_suffix(".json.migrated"))
        except Exception:
            pass
        migrated += 1
    if migrated:
        log.info("Migrated %d legacy chat(s) → .chats/", migrated)
    return migrated


def _first_question(history: List[dict], limit: int = 40) -> str:
    for m in history:
        if m.get("role") == "user":
            text = " ".join(str(m.get("content", "")).split())
            if text:
                return text[:limit].rstrip() + ("…" if len(text) > limit else "")
    return ""