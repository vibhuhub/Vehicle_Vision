from __future__ import annotations

from typing import Any
from fastapi import APIRouter, HTTPException, Query, status
from app.roi.roi_manager import roi_manager
from app.roi.roi_models import ROIConfig
from app.services.source_service import source_service


router = APIRouter(prefix="/api/roi", tags=["roi"])


@router.get("/status")
def roi_status() -> dict[str, Any]:
    return {"success": True, **roi_manager.get()}


@router.get("/current")
def get_current_roi(width: int | None = Query(default=None, gt=0), height: int | None = Query(default=None, gt=0)) -> dict[str, Any]:
    try:
        if width and height:
            return {"success": True, "configured": True, "config": roi_manager.scale(width=width, height=height)}
        return {"success": True, **roi_manager.get()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.put("/current")
def save_current_roi(config: ROIConfig) -> dict[str, Any]:
    try:
        return roi_manager.save(config)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/current")
def clear_current_roi() -> dict[str, Any]:
    return roi_manager.clear()


@router.post("/default")
def create_default_roi() -> dict[str, Any]:
    source = source_service.get_status()
    width, height = int(source.get("width") or 0), int(source.get("height") or 0)
    if width <= 0 or height <= 0:
        raise HTTPException(status_code=409, detail="Load a source before creating a default ROI.")
    return roi_manager.save(roi_manager.create_default(width=width, height=height))


@router.post("/reload-processing")
def reload_processing_roi() -> dict[str, Any]:
    try:
        from app.services.recognition_service import recognition_service
        if hasattr(recognition_service, "reload_roi"):
            result = recognition_service.reload_roi()
        elif hasattr(recognition_service, "reload_gate_roi"):
            result = recognition_service.reload_gate_roi()
        else:
            raise RuntimeError("RecognitionService does not expose reload_roi().")
        return {"success": True, "message": "Recognition ROI reloaded.", "processing": result}
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
