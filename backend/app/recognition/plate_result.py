from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PlateDetection:
    """
    One number plate detected inside a tracked vehicle.

    vehicle_* coordinates are relative to the vehicle crop.

    frame_* coordinates are relative to the complete video frame.
    """

    track_id: int
    vehicle_type: str

    confidence: float

    vehicle_x1: int
    vehicle_y1: int
    vehicle_x2: int
    vehicle_y2: int

    frame_x1: int
    frame_y1: int
    frame_x2: int
    frame_y2: int

    width: int
    height: int
    area: int

    frame_id: int
    source_timestamp: float

    plate_crop: np.ndarray

    def vehicle_box(self) -> tuple[int, int, int, int]:
        return (
            self.vehicle_x1,
            self.vehicle_y1,
            self.vehicle_x2,
            self.vehicle_y2,
        )

    def frame_box(self) -> tuple[int, int, int, int]:
        return (
            self.frame_x1,
            self.frame_y1,
            self.frame_x2,
            self.frame_y2,
        )

    def to_dict(
        self,
        *,
        include_crop: bool = False,
    ) -> dict[str, Any]:
        data = asdict(self)

        if include_crop:
            data["plate_crop_shape"] = (
                list(self.plate_crop.shape)
            )

        data.pop("plate_crop", None)

        return data


@dataclass(frozen=True)
class TrackPlateResult:
    """
    Plate-detection output for one tracked vehicle.
    """

    track_id: int
    vehicle_type: str
    frame_id: int
    source_timestamp: float

    plates: tuple[PlateDetection, ...]

    inference_time_ms: float

    @property
    def plate_count(self) -> int:
        return len(self.plates)

    @property
    def best_plate(self) -> PlateDetection | None:
        if not self.plates:
            return None

        return max(
            self.plates,
            key=lambda plate: plate.confidence,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "vehicle_type": self.vehicle_type,
            "frame_id": self.frame_id,
            "source_timestamp": round(
                self.source_timestamp,
                3,
            ),
            "plate_count": self.plate_count,
            "inference_time_ms": round(
                self.inference_time_ms,
                2,
            ),
            "plates": [
                plate.to_dict()
                for plate in self.plates
            ],
        }