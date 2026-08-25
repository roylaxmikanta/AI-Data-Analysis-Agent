"""
core/logger.py
──────────────
Factory that returns a named logger.  All logging configuration lives in
core/config (which must be imported first to install the handlers).
"""
from __future__ import annotations

import logging

import core.config  # noqa: F401 — ensure handlers are installed


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger with the shared configuration."""
    return logging.getLogger(name)
