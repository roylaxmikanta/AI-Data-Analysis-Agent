"""Server-Sent Events formatting helpers."""
from __future__ import annotations

import json


def fmt(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def ping() -> str:
    return ": ping\n\n"