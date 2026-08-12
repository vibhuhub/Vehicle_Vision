from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.services.recognition_service import recognition_service
from app.source.manager import source_manager


router = APIRouter(prefix="/api/snapshots", tags=["snapshots"])
BASE = (Path(settings.absolute_output_directory) / "snapshots").resolve()
RAW = BASE / "raw"
ANNOTATED = BASE / "annotated"
RAW.mkdir(parents=True, exist_ok=True)
ANNOTATED.mkdir(parents=True, exist_ok=True)


def _save(kind: str) -> dict[str, Any]:
    if kind == "raw":
        packet = source_manager.get_latest_frame(copy_frame=True)
        folder = RAW
    else:
        packet = recognition_service.get_latest_annotated_frame(copy_frame=True)
        folder = ANNOTATED
    if packet is None:
        raise HTTPException(status_code=404, detail=f"No {kind} frame available.")

    filename = f"{kind}_{int(time.time() * 1000)}_frame_{packet.frame_id}.jpg"
    path = folder / filename
    if not cv2.imwrite(str(path), packet.frame):
        raise HTTPException(status_code=500, detail="Could not save snapshot.")
    return {
        "success": True,
        "filename": filename,
        "path": str(path),
        "frame_id": packet.frame_id,
        "source_timestamp": packet.source_timestamp,
    }


@router.post("/raw")
def save_raw_snapshot() -> dict[str, Any]:
    return _save("raw")


@router.post("/annotated")
def save_annotated_snapshot() -> dict[str, Any]:
    return _save("annotated")


@router.get("")
def list_snapshots() -> dict[str, Any]:
    rows = []
    for kind, folder in (("raw", RAW), ("annotated", ANNOTATED)):
        for path in folder.glob("*.jpg"):
            rows.append({
                "kind": kind,
                "filename": path.name,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "modified_at": path.stat().st_mtime,
            })
    rows.sort(key=lambda x: x["modified_at"], reverse=True)
    return {"success": True, "total": len(rows), "snapshots": rows}
