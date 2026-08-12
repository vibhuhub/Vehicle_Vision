from __future__ import annotations
from typing import Any

from fastapi import APIRouter

from app.core.state import app_state
from app.repositories.event_repository import event_repository
from app.repositories.vehicle_repository import vehicle_repository


router = APIRouter(prefix="/api/persistent-statistics", tags=["statistics"])


@router.get("")
def persistent_statistics() -> dict[str, Any]:
    return {
        "success": True,
        "live": {
            "current_vehicle_count": app_state.snapshot()["current_vehicle_count"],
            "processing_fps": app_state.snapshot()["processing_fps"],
            "latest_plate": app_state.snapshot()["latest_plate"],
        },
        "vehicles": vehicle_repository.statistics(),
        "events": event_repository.statistics(),
    }
