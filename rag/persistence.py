"""
rag/persistence.py
──────────────────
Persist and load per-dataset chat history.

Each uploaded file's history is stored as a JSON file at:
  .chat_history/<file_hash>.json

History entry format:
  {
    "role"       : "user" | "assistant",
    "content"    : str,
    "sources"    : list[str]       (assistant only),
    "source_type": str             (e.g. "dataset" | "pandas+dataset" | "web"),
    "web_results": list[dict]      (assistant only, may be empty),
    "timestamp"  : str             (ISO-8601 UTC)
  }
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from core.config import CHAT_HISTORY_DIR
from core.logger import get_logger

log = get_logger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def now_iso() -> str:
    """Current UTC time as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _history_path(file_hash: str) -> Path:
    return CHAT_HISTORY_DIR / f"{file_hash}.json"


# ── Public API ────────────────────────────────────────────────────────────────

def save_chat_history(file_hash: str, history: List[dict]) -> None:
    """Persist *history* list to disk for *file_hash*."""
    path = _history_path(file_hash)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, default=str, ensure_ascii=False)
        log.debug("Saved %d messages → %s", len(history), path.name)
    except Exception as exc:
        log.warning("Could not save chat history: %s", exc)


def load_chat_history(file_hash: str) -> List[dict]:
    """
    Load persisted history for *file_hash*.
    Returns an empty list if no history exists or on error.
    """
    path = _history_path(file_hash)
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            history: List[dict] = json.load(f)
        log.info("Resumed %d messages from %s", len(history), path.name)
        return history
    except Exception as exc:
        log.warning("Could not load chat history: %s", exc)
        return []


def clear_chat_history(file_hash: str) -> None:
    """Delete persisted history for *file_hash*."""
    path = _history_path(file_hash)
    if path.exists():
        path.unlink()
        log.info("Cleared chat history for hash=%s", file_hash[:8])


def list_saved_sessions() -> List[dict]:
    """Return metadata for all saved chat histories."""
    sessions = []
    for p in sorted(CHAT_HISTORY_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            history = json.loads(p.read_text(encoding="utf-8"))
            sessions.append({
                "file_hash": p.stem,
                "message_count": len(history),
                "last_modified": datetime.fromtimestamp(p.stat().st_mtime).isoformat(),
            })
        except Exception:
            pass
    return sessions
