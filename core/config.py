"""
core/config.py
──────────────
Loads environment variables, exports typed constants, and configures logging
with a console handler and a rotating file handler.
"""
from __future__ import annotations

import logging
import logging.handlers
import os
from pathlib import Path

from dotenv import load_dotenv

# ── Locate project root and load .env ────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env")

# ── Groq / LLM ───────────────────────────────────────────────────────────────
GROQ_API_KEY: str      = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL: str        = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODEL: str = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))
LLM_MAX_TOKENS: int    = int(os.getenv("LLM_MAX_TOKENS", "1024"))

# ── App identity ─────────────────────────────────────────────────────────────
APP_NAME: str = os.getenv("APP_NAME", "AI Data Analyst")

# ── RAG ──────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
FAISS_TOP_K: int = int(os.getenv("FAISS_TOP_K", "6"))
CHUNK_SIZE: int  = int(os.getenv("CHUNK_SIZE", "50"))

# ── Retrieval quality gate (2-stage) ─────────────────────────────────────────
# Normalised cross-encoder score thresholds (0–1, after sigmoid).
RERANK_STRONG: float   = float(os.getenv("RERANK_STRONG", "0.60"))
RERANK_WEAK:   float   = float(os.getenv("RERANK_WEAK", "0.25"))
# Fraction of docs the LLM grader must accept for the context to be "good".
QUALITY_THRESHOLD: float = float(os.getenv("QUALITY_THRESHOLD", "0.4"))
# Max query-rewrite → retry loops when quality is poor.
MAX_RETRIES:   int     = int(os.getenv("MAX_RETRIES", "2"))
# Below this best rerank score the pipeline gives up and falls back to web.
RERANK_FLOOR:  float   = float(os.getenv("RERANK_FLOOR", "0.10"))

# ── Tavily / Web Search ───────────────────────────────────────────────────────
TAVILY_API_KEY: str    = os.getenv("TAVILY_API_KEY", "")
ENABLE_WEB_SEARCH: bool = os.getenv("ENABLE_WEB_SEARCH", "true").lower() == "true"

# ── Chat Persistence ──────────────────────────────────────────────────────────
CHAT_HISTORY_DIR: Path = _ROOT / ".chat_history"
CHAT_HISTORY_DIR.mkdir(exist_ok=True)

# New one-file-per-chat store (chat_id = uuid4 hex[:12]).
CHATS_DIR: Path = _ROOT / ".chats"
CHATS_DIR.mkdir(exist_ok=True)

# App-wide preferences (theme, etc.) persisted across refreshes.
APP_STATE_DIR: Path = _ROOT / ".app_state"
APP_STATE_DIR.mkdir(exist_ok=True)

# Raw uploaded files are cached here so past sessions can be reopened.
UPLOADS_DIR: Path = _ROOT / ".uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

# Reject uploads larger than this (megabytes).
MAX_UPLOAD_MB: int = int(os.getenv("MAX_UPLOAD_MB", "50"))

# Optional display name for the sidebar user chip (never hard-code a person).
USER_NAME: str = os.getenv("USER_NAME", "there")

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_DIR: Path  = _ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

_level = getattr(logging, LOG_LEVEL, logging.INFO)

_formatter = logging.Formatter(
    fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

_console_handler = logging.StreamHandler()
_console_handler.setFormatter(_formatter)

_file_handler = logging.handlers.RotatingFileHandler(
    LOG_DIR / "app.log",
    maxBytes=5 * 1024 * 1024,  # 5 MB
    backupCount=3,
    encoding="utf-8",
)
_file_handler.setFormatter(_formatter)

# Configure root logger once
logging.basicConfig(level=_level, handlers=[_console_handler, _file_handler])

APP_NAME: str = os.getenv('APP_NAME', 'AI Data Analyst')
