from __future__ import annotations

import re
from pathlib import Path


def clean_component(
    value: object,
    *,
    fallback: str = "unknown",
    maximum_length: int = 80,
) -> str:
    text = str(value or "").strip().upper()
    text = re.sub(r"[^A-Z0-9_-]+", "_", text).strip("_-")
    return (text or fallback)[:maximum_length]


def vehicle_directory_name(*, vehicle_id: int, plate: str) -> str:
    return (
        f"vehicle_{max(1, int(vehicle_id)):04d}_"
        f"{clean_component(plate, fallback='UNKNOWN')}"
    )


def event_directory_name(*, event_id: int, event_type: str) -> str:
    return (
        f"event_{max(1, int(event_id)):06d}_"
        f"{clean_component(event_type, fallback='EVENT')}"
    )


def evidence_filename(*, evidence_type: str, extension: str = ".jpg") -> str:
    extension = extension.lower()
    if not extension.startswith("."):
        extension = "." + extension
    return f"{clean_component(evidence_type).lower()}{extension}"


def relative_evidence_path(*, root_directory: Path, absolute_path: Path) -> str:
    return str(
        absolute_path.resolve().relative_to(root_directory.resolve())
    ).replace("\\", "/")
