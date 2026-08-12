from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def utc_datetime(timestamp: float | int | None) -> datetime | None:
    if timestamp is None:
        return None

    try:
        return datetime.fromtimestamp(
            float(timestamp),
            tz=timezone.utc,
        )
    except Exception:
        return None


def iso_text(timestamp: float | int | None) -> str | None:
    value = utc_datetime(timestamp)
    return value.isoformat() if value is not None else None


def duration_text(seconds: float | int | None) -> str | None:
    if seconds is None:
        return None

    total = max(0, int(round(float(seconds))))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)

    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    return f"{minutes:02d}:{secs:02d}"


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)
