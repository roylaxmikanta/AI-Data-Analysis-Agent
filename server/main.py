"""
server/main.py
──────────────
FastAPI app: routers + static web UI + error handlers.

Run:  uvicorn server.main:app --reload --port 8000
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from core.config import APP_NAME
from core.logger import get_logger
from server import owner
from server.routes_misc import router as misc
from server.routes_chats import router as chats
from server.routes_chat_stream import router as chat_stream
from server.routes_data import router as data
from server.services import migrate_legacy

log = get_logger(__name__)
_WEB_DIR = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(title=APP_NAME, docs_url="/api/docs", redoc_url=None)
owner.install(app)
app.include_router(misc)
app.include_router(chats)
app.include_router(chat_stream)
app.include_router(data)


@app.on_event("startup")
def _startup() -> None:
    migrate_legacy()
    log.info("%s web server ready", APP_NAME)


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    log.exception("Unhandled error on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=500,
                        content={"detail": "Internal error. The server kept running."})


# Static UI last so /api routes take precedence.
app.mount("/", StaticFiles(directory=str(_WEB_DIR), html=True), name="web")