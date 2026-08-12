from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class WebSocketBroadcastRequest(
    BaseModel
):
    event_type: str = Field(
        min_length=1,
        max_length=128,
    )

    payload: dict[str, Any]


class WebSocketSettingsRequest(
    BaseModel
):
    dashboard_interval_seconds: float = (
        Field(
            default=1.0,
            ge=0.1,
            le=60.0,
        )
    )

    heartbeat_interval_seconds: float = (
        Field(
            default=15.0,
            ge=1.0,
            le=300.0,
        )
    )
