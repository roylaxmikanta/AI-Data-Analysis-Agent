"""
tests/test_api.py
─────────────────
FastAPI TestClient suite (offline, stub LLM / stub ask_streaming).

Covers: health/config, chat CRUD, rename/pin, search, upload csv + bad file,
message SSE (stage → sources → token → trace → done), stop endpoint.
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import rag.persistence as P
import server.routes_chat_stream as rcs
import server.services.answer_service as ans
from server.main import app


# ── Stub RAG / LLM ────────────────────────────────────────────────────────────

class _Resp:
    def __init__(self, c): self.content = c


class _LLM:
    def invoke(self, messages): return _Resp("World Cup Final")


class _Trace:
    rerank_top_scores = [0.91, 0.5]
    def to_dict(self):
        return {"bm25_hits": 10, "faiss_hits": 10, "rrf_candidates": 12,
                "rerank_top_scores": [0.91, 0.5], "quality_score": 0.91,
                "quality_source": "rerank", "retries": 0, "rewritten_queries": [],
                "intent": "retrieve", "timings_ms": {"bm25": 1, "total": 5}}


def _fake_ask(rag, question, messages, stage_cb=None):
    if stage_cb:
        stage_cb("Retrieving…"); stage_cb("Reranking…"); stage_cb("Generating…")
    return (iter(["France ", "won ", "the final."]), ["chunk one", "chunk two"],
            "dataset", [], _Trace())


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    for d in (".chats", ".uploads", ".chat_history", ".app_state"):
        (tmp_path / d).mkdir()
    monkeypatch.setattr(P, "CHATS_DIR", tmp_path / ".chats")
    monkeypatch.setattr(P, "UPLOADS_DIR", tmp_path / ".uploads")
    monkeypatch.setattr(P, "CHAT_HISTORY_DIR", tmp_path / ".chat_history")
    monkeypatch.setattr(P, "APP_STATE_DIR", tmp_path / ".app_state")
    # Stub heavy objects.
    monkeypatch.setattr(rcs, "get_rag", lambda fh: {"llm": _LLM()})
    monkeypatch.setattr(ans, "get_rag", lambda fh: {"llm": _LLM()})
    monkeypatch.setattr(ans, "ask_streaming", _fake_ask)
    yield


@pytest.fixture
def client():
    return TestClient(app)


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_health_and_config(client):
    assert client.get("/api/health").json() == {"ok": True}
    cfg = client.get("/api/config").json()
    assert cfg["retrieval_mode"] == "Hybrid"
    assert "max_upload_mb" in cfg


def test_chat_crud_and_search(client):
    id1 = client.post("/api/chats").json()["id"]
    id2 = client.post("/api/chats").json()["id"]
    assert len(client.get("/api/chats").json()) == 2
    # rename
    r = client.patch(f"/api/chats/{id1}", json={"title": "My WC chat"})
    assert r.json()["ok"]
    # pin
    client.patch(f"/api/chats/{id2}", json={"pinned": True})
    chats = client.get("/api/chats").json()
    assert chats[0]["id"] == id2, "pinned chat first"
    # search by title
    assert [c["id"] for c in client.get("/api/chats?q=world").json()] == []
    assert [c["id"] for c in client.get("/api/chats?q=My").json()] == [id1]


def test_upload_csv_and_bad_file(client):
    cid = client.post("/api/chats").json()["id"]
    csv = b"Year,Winner\n2018,France\n2014,Germany\n"
    r = client.post(f"/api/chats/{cid}/upload",
                    files={"file": ("wc.csv", csv, "text/csv")}, data={"replace": "false"})
    body = r.text
    assert "event: done" in body and "event: stage" in body
    chat = client.get(f"/api/chats/{cid}").json()
    assert chat["dataset"]["filename"] == "wc.csv"
    assert chat["title"] == "wc"
    # bad file
    r2 = client.post(f"/api/chats/{cid}/upload",
                     files={"file": ("bad.csv", b"", "text/csv")}, data={"replace": "true"})
    assert "event: error" in r2.text


def test_message_sse_sequence(client):
    cid = client.post("/api/chats").json()["id"]
    client.post(f"/api/chats/{cid}/upload",
                files={"file": ("wc.csv", b"Year,Winner\n2018,France\n", "text/csv")},
                data={"replace": "false"})
    r = client.post(f"/api/chats/{cid}/messages", data={"content": "who won in 2018"})
    body = r.text
    for ev in ("stage", "sources", "token", "trace", "done"):
        assert f"event: {ev}" in body, f"missing {ev}"
    # user + assistant saved
    chat = client.get(f"/api/chats/{cid}").json()
    roles = [m["role"] for m in chat["messages"]]
    assert roles == ["user", "assistant"]
    assert chat["messages"][1]["content"].startswith("France")


def test_stop_endpoint(client):
    cid = client.post("/api/chats").json()["id"]
    assert client.post(f"/api/chats/{cid}/stop").json() == {"ok": True}


def test_delete_chat(client):
    cid = client.post("/api/chats").json()["id"]
    assert client.delete(f"/api/chats/{cid}").json() == {"ok": True}
    assert client.get(f"/api/chats/{cid}").status_code == 404


def test_invalid_id_rejected(client):
    assert client.get("/api/chats/../../etc").status_code in (400, 404)

def test_visitors_are_isolated():
    """Two browsers (separate cookie jars) must never see each other's chats."""
    a, b = TestClient(app), TestClient(app)
    cid = a.post("/api/chats").json()["id"]
    a.patch(f"/api/chats/{cid}", json={"title": "secret"})
    assert [c["id"] for c in a.get("/api/chats").json()] == [cid]
    assert b.get("/api/chats").json() == []
    assert b.get("/api/chats?q=secret").json() == []
    for call in (b.get, b.delete):
        assert call(f"/api/chats/{cid}").status_code == 404
    assert b.patch(f"/api/chats/{cid}", json={"title": "x"}).status_code == 404
    assert b.get(f"/api/chats/{cid}/dataset").status_code == 404
    assert b.post(f"/api/chats/{cid}/messages", data={"content": "hi"}).status_code == 404
    assert a.get(f"/api/chats/{cid}").json()["title"] == "secret"
    assert "owner" not in a.get(f"/api/chats/{cid}").json()


def test_upload_too_large(client, monkeypatch):
    monkeypatch.setattr(rcs, "MAX_UPLOAD_MB", 0)
    cid = client.post("/api/chats").json()["id"]
    r = client.post(f"/api/chats/{cid}/upload",
                    files={"file": ("a.csv", b"a,b\n1,2\n", "text/csv")},
                    data={"replace": "false"})
    assert r.status_code == 413
