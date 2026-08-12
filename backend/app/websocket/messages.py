from __future__ import annotations

import time
from typing import Any


def websocket_message(
    event_type: str,
    payload: dict[str, Any] | None = None,
    *,
    request_id: str | None = None,
) -> dict[str, Any]:
    return {
        "type": str(
            event_type
        ),
        "timestamp": time.time(),
        "request_id": request_id,
        "payload": (
            payload
            if payload is not None
            else {}
        ),
    }


def heartbeat_message() -> dict[str, Any]:
    return websocket_message(
        "heartbeat",
        {
            "status": "alive",
        },
    )


def error_message(
    message: str,
    *,
    code: str = "WEBSOCKET_ERROR",
) -> dict[str, Any]:
    return websocket_message(
        "error",
        {
            "code": code,
            "message": str(message),
        },
    )
