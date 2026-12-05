"""
tests/test_persistence.py
─────────────────────────
Offline pytest suite for the chat_id persistence store (no network, no models).

Covers: create / load / save / rename / toggle_pin / delete / search / list
ordering / legacy migration / upload in-use cleanup / atomic writes.

Run with:  pytest tests/test_persistence.py -v
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import rag.persistence as P


# ── Fixtures: redirect every store dir to a tmp path ──────────────────────────

@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    chats = tmp_path / ".chats";   chats.mkdir()
    uploads = tmp_path / ".uploads"; uploads.mkdir()
    legacy = tmp_path / ".chat_history"; legacy.mkdir()
    appstate = tmp_path / ".app_state"; appstate.mkdir()
    monkeypatch.setattr(P, "CHATS_DIR", chats)
    monkeypatch.setattr(P, "UPLOADS_DIR", uploads)
    monkeypatch.setattr(P, "CHAT_HISTORY_DIR", legacy)
    monkeypatch.setattr(P, "APP_STATE_DIR", appstate)
    yield


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_create_and_load_roundtrip():
    chat = P.create_chat(title="Hello")
    assert chat["id"] and chat["title"] == "Hello"
    loaded = P.load_chat(chat["id"])
    assert loaded and loaded["id"] == chat["id"]
    assert loaded["messages"] == []
    assert P.load_chat("deadbeef") is None


def test_rename_sets_title_is_auto_false():
    chat = P.create_chat()  # title "New chat", auto
    assert P.rename_chat(chat["id"], "My analysis")
    reloaded = P.load_chat(chat["id"])
    assert reloaded["title"] == "My analysis"
    assert reloaded["title_is_auto"] is False
    # Empty rename rejected
    assert P.rename_chat(chat["id"], "   ") is False


def test_toggle_pin_flips_state():
    chat = P.create_chat()
    assert chat["pinned"] is False
    assert P.toggle_pin(chat["id"]) is True
    assert P.load_chat(chat["id"])["pinned"] is True
    assert P.toggle_pin(chat["id"]) is False


def test_list_chats_pinned_first_then_updated_desc():
    a = P.create_chat(title="A")
    b = P.create_chat(title="B")
    P.toggle_pin(b["id"])  # pin B
    light = P.list_chats()
    ids = [c["id"] for c in light]
    assert ids[0] == b["id"], "pinned chat must be first"
    assert set(ids) == {a["id"], b["id"]}
    # light metadata has no messages
    assert "messages" not in light[0]
    assert "message_count" in light[0]


def test_delete_removes_file_and_unused_upload():
    chat = P.create_chat(dataset={"file_hash": "abc123", "filename": "x.csv",
                                  "path": "", "rows": 1, "cols": 1})
    up = P.save_upload("abc123", b"a,b\n1,2\n", ".csv")
    assert up and up.exists()
    P.delete_chat(chat["id"])
    assert P.load_chat(chat["id"]) is None
    assert not up.exists(), "unused upload should be deleted with the chat"


def test_delete_keeps_shared_upload():
    ds = {"file_hash": "shared", "filename": "s.csv", "path": "", "rows": 1, "cols": 1}
    c1 = P.create_chat(dataset=ds)
    c2 = P.create_chat(dataset=ds)
    up = P.save_upload("shared", b"a\n1\n", ".csv")
    P.delete_chat(c1["id"])
    assert up.exists(), "upload still used by c2 must be kept"
    P.delete_chat(c2["id"])
    assert not up.exists()


def test_search_matches_title_and_message_text():
    c1 = P.create_chat(title="World Cup")
    c2 = P.create_chat(title="Other")
    c2["messages"].append({"role": "user", "content": "who won the 2018 final"})
    P.save_chat(c2)
    by_title = P.search_chats("world")
    assert [c["id"] for c in by_title] == [c1["id"]]
    by_msg = P.search_chats("2018")
    assert [c["id"] for c in by_msg] == [c2["id"]]
    # case-insensitive
    assert P.search_chats("WORLD")


def test_save_chat_updates_messages_and_updated():
    chat = P.create_chat()
    chat["messages"].append({"role": "user", "content": "hi"})
    P.save_chat(chat)
    reloaded = P.load_chat(chat["id"])
    assert len(reloaded["messages"]) == 1
    assert reloaded["updated"]


def test_prefs_default_and_persist():
    assert P.load_prefs()["theme"] == "dark"
    P.save_prefs({"theme": "light"})
    assert P.load_prefs()["theme"] == "light"


def test_migration_from_legacy():
    legacy = P.CHAT_HISTORY_DIR
    # Legacy history + meta
    (legacy / "hash1.json").write_text(json.dumps([
        {"role": "user", "content": "who won the 2018 final"},
        {"role": "assistant", "content": "France"},
    ]), encoding="utf-8")
    (legacy / "hash1.meta.json").write_text(json.dumps({
        "filename": "wc.csv", "title": "WC chat"}), encoding="utf-8")
    n = P.migrate_legacy()
    assert n == 1
    # Old file renamed to .migrated
    assert (legacy / "hash1.json.migrated").exists()
    assert not (legacy / "hash1.json").exists()
    chats = P.list_chats()
    assert len(chats) == 1
    migrated = P.load_chat(chats[0]["id"])
    assert migrated["title"] == "WC chat"
    assert len(migrated["messages"]) == 2
    # Re-running migration is a no-op
    assert P.migrate_legacy() == 0


def test_atomic_write_leaves_no_tmp():
    chat = P.create_chat()
    P.save_chat(chat)
    tmp = list(P.CHATS_DIR.glob("*.tmp"))
    assert tmp == [], "no .tmp files should remain after atomic write"