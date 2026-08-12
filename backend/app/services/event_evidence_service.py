from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.config import settings


class EventEvidenceService:
    def __init__(self, output_directory: str | Path | None = None) -> None:
        self.output_directory = (
            Path(output_directory)
            if output_directory is not None
            else Path(settings.absolute_output_directory) / "events"
        ).resolve()
        self.output_directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_plate(plate: str) -> str:
        return re.sub(r"[^A-Z0-9]+", "", str(plate).upper()) or "UNKNOWN"

    @staticmethod
    def _clip_bbox(bbox: tuple[int, int, int, int] | None, width: int, height: int):
        if bbox is None:
            return None
        x1, y1, x2, y2 = map(int, bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None

    @staticmethod
    def _save(path: Path, image: np.ndarray | None) -> str | None:
        if image is None or image.size == 0:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            return None
        return str(path)

    def save_event(
        self,
        *,
        event_id: int,
        vehicle_id: int,
        plate: str,
        event_type: str,
        annotated_frame: np.ndarray,
        vehicle_bbox: tuple[int, int, int, int] | None = None,
        plate_crop: np.ndarray | None = None,
    ) -> dict[str, Any]:
        folder = (
            self.output_directory
            / f"vehicle_{vehicle_id:04d}_{self._safe_plate(plate)}"
            / f"event_{event_id:06d}_{event_type.upper()}"
        )
        h, w = annotated_frame.shape[:2]
        clipped = self._clip_bbox(vehicle_bbox, w, h)
        vehicle_crop = None
        if clipped is not None:
            x1, y1, x2, y2 = clipped
            vehicle_crop = annotated_frame[y1:y2, x1:x2].copy()

        return {
            "frame_path": self._save(folder / "frame.jpg", annotated_frame),
            "vehicle_crop_path": self._save(folder / "vehicle.jpg", vehicle_crop),
            "plate_crop_path": self._save(folder / "plate.jpg", plate_crop),
        }


event_evidence_service = EventEvidenceService()
