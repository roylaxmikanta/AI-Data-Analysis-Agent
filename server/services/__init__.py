"""Service layer: chat store, dataset cache, answer streaming, cancellation, charts."""
import threading

from rag import persistence as _P

# Re-export the chat_id store (single source of truth).
create_chat = _P.create_chat
load_chat = _P.load_chat
save_chat = _P.save_chat
list_chats = _P.list_chats
rename_chat = _P.rename_chat
toggle_pin = _P.toggle_pin
delete_chat = _P.delete_chat
search_chats = _P.search_chats
migrate_legacy = _P.migrate_legacy
save_upload = _P.save_upload
get_upload_path = _P.get_upload_path
delete_upload = _P.delete_upload
load_prefs = _P.load_prefs
save_prefs = _P.save_prefs
now_iso = _P.now_iso

_LOCKS: dict = {}
_LOCKS_GUARD = threading.Lock()


def lock_for(chat_id: str) -> threading.Lock:
    """One lock per chat id (guards concurrent writes)."""
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(chat_id, threading.Lock())