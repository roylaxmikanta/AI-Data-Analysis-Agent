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
GROQ_MODEL: str        = os.getenv("GROQ_MODEL", "groq/compound")
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))
LLM_MAX_TOKENS: int    = int(os.getenv("LLM_MAX_TOKENS", "1024"))

# ── RAG ──────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
FAISS_TOP_K: int = int(os.getenv("FAISS_TOP_K", "6"))
CHUNK_SIZE: int  = int(os.getenv("CHUNK_SIZE", "50"))

# ── Tavily / Web Search ───────────────────────────────────────────────────────
TAVILY_API_KEY: str    = os.getenv("TAVILY_API_KEY", "")
ENABLE_WEB_SEARCH: bool = os.getenv("ENABLE_WEB_SEARCH", "true").lower() == "true"

# ── Chat Persistence ──────────────────────────────────────────────────────────
CHAT_HISTORY_DIR: Path = _ROOT / ".chat_history"
CHAT_HISTORY_DIR.mkdir(exist_ok=True)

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
