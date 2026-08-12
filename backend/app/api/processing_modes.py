from __future__ import annotations

from typing import Any
from fastapi import APIRouter, HTTPException

from app.schemas.processing_control import ProcessingModeRequest, RecordedSeekRequest
from app.services.recognition_service import recognition_service
from app.source.processing_mode import processing_mode_options


router = APIRouter(prefix="/api/processing", tags=["processing"])


@router.get("/modes")
def get_processing_modes() -> dict[str, Any]:
    return {
        "success": True,
        "options": processing_mode_options(),
        "current": recognition_service.processing_mode_status(),
    }


@router.put("/mode")
def set_processing_mode(request: ProcessingModeRequest) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "processing_mode": recognition_service.set_processing_mode(request.mode),
        }
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/seek")
def seek_recorded(request: RecordedSeekRequest) -> dict[str, Any]:
    try:
        return recognition_service.seek_recorded(
            seconds=request.seconds,
            frame_index=request.frame_index,
            reset_recognition=request.reset_recognition,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/restart-recorded")
def restart_recorded() -> dict[str, Any]:
    try:
        return recognition_service.restart_recorded(reset_recognition=True)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
