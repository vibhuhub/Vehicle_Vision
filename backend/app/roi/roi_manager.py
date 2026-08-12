from __future__ import annotations

import threading, time
from typing import Any
from app.roi.roi_models import ROIConfig, ROIPoint, ROIZone
from app.roi.roi_storage import ROIStorage, roi_storage
from app.roi.roi_transform import scale_points
from app.roi.roi_validator import validate_polygon


class ROIManager:
    def __init__(self, storage: ROIStorage | None = None) -> None:
        self._storage = storage or roi_storage
        self._lock = threading.RLock()
        self._last_saved_at: float | None = None
        self._last_error: str | None = None

    def get(self) -> dict[str, Any]:
        with self._lock:
            config = self._storage.load()
            return {
                "configured": config is not None,
                "path": str(self._storage.path),
                "config": config.model_dump() if config else None,
                "last_saved_at": self._last_saved_at,
                "last_error": self._last_error,
            }

    def save(self, config: ROIConfig) -> dict[str, Any]:
        with self._lock:
            try:
                for zone in config.zones:
                    validate_polygon(zone.points, width=config.source_width, height=config.source_height)
                path = self._storage.save(config)
                self._last_saved_at = time.time()
                self._last_error = None
                return {"success": True, "message": "ROI configuration saved.", "path": str(path), "config": config.model_dump()}
            except Exception as exc:
                self._last_error = str(exc)
                raise

    def clear(self) -> dict[str, Any]:
        return {"success": True, "deleted": self._storage.delete(), "message": "ROI configuration cleared."}

    def scale(self, *, width: int, height: int) -> dict[str, Any]:
        config = self._storage.load()
        if config is None:
            raise FileNotFoundError("No ROI configuration exists.")
        zones = [
            z.model_copy(update={"points": scale_points(
                z.points,
                from_width=config.source_width,
                from_height=config.source_height,
                to_width=width,
                to_height=height,
            )})
            for z in config.zones
        ]
        return config.model_copy(update={"source_width": width, "source_height": height, "zones": zones}).model_dump()

    def create_default(self, *, width: int, height: int) -> ROIConfig:
        mx, my = width * 0.12, height * 0.12
        return ROIConfig(source_width=width, source_height=height, zones=[
            ROIZone(id="gate-roi", name="Gate ROI", points=[
                ROIPoint(x=mx, y=my), ROIPoint(x=width-mx, y=my),
                ROIPoint(x=width-mx, y=height-my), ROIPoint(x=mx, y=height-my),
            ])
        ])


roi_manager = ROIManager()
