from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class GateEventRecord:
    """
    Persistent representation of one gate event (IN or OUT).
    """

    event_id: int
    vehicle_id: int
    plate: str

    event_type: str  # IN / OUT

    track_id: int
    vehicle_type: str | None

    source_timestamp: float
    event_time_text: str | None

    created_at: float

    frame_id: int | None
    frame_path: str | None
    vehicle_crop_path: str | None
    plate_crop_path: str | None

    @classmethod
    def from_row(
        cls,
        row: Mapping[str, Any],
    ) -> "GateEventRecord":
        return cls(
            event_id=int(row["event_id"]),
            vehicle_id=int(row["vehicle_id"]),
            plate=str(row["plate"]),
            event_type=str(row["event_type"]),
            track_id=int(row["track_id"]),
            vehicle_type=(
                str(row["vehicle_type"])
                if row.get("vehicle_type") is not None
                else None
            ),
            source_timestamp=float(
                row["source_timestamp"]
            ),
            event_time_text=(
                str(row["event_time_text"])
                if row.get("event_time_text") is not None
                else None
            ),
            created_at=float(
                row["created_at"]
            ),
            frame_id=(
                int(row["frame_id"])
                if row.get("frame_id") is not None
                else None
            ),
            frame_path=(
                str(row["frame_path"])
                if row.get("frame_path") is not None
                else None
            ),
            vehicle_crop_path=(
                str(row["vehicle_crop_path"])
                if row.get("vehicle_crop_path") is not None
                else None
            ),
            plate_crop_path=(
                str(row["plate_crop_path"])
                if row.get("plate_crop_path") is not None
                else None
            ),
        )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> "GateEventRecord":
        return cls.from_row(data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateEventCreate:
    """
    Input model used when inserting a gate event.
    """

    event_id: int
    vehicle_id: int
    plate: str

    event_type: str

    track_id: int
    vehicle_type: str | None

    source_timestamp: float
    event_time_text: str | None

    created_at: float

    frame_id: int | None = None
    frame_path: str | None = None
    vehicle_crop_path: str | None = None
    plate_crop_path: str | None = None

    def normalized(self) -> "GateEventCreate":
        plate = "".join(
            c for c in str(self.plate).upper()
            if c.isalnum()
        )

        if not plate:
            raise ValueError("Plate cannot be empty.")

        event_type = str(
            self.event_type
        ).upper()

        if event_type not in {
            "IN",
            "OUT",
        }:
            raise ValueError(
                "event_type must be IN or OUT."
            )

        return GateEventCreate(
            event_id=max(1, int(self.event_id)),
            vehicle_id=max(
                1,
                int(self.vehicle_id),
            ),
            plate=plate,
            event_type=event_type,
            track_id=max(
                0,
                int(self.track_id),
            ),
            vehicle_type=(
                str(self.vehicle_type)
                if self.vehicle_type
                else None
            ),
            source_timestamp=max(
                0.0,
                float(self.source_timestamp),
            ),
            event_time_text=(
                str(self.event_time_text)
                if self.event_time_text
                else None
            ),
            created_at=float(
                self.created_at
            ),
            frame_id=(
                int(self.frame_id)
                if self.frame_id is not None
                else None
            ),
            frame_path=(
                str(self.frame_path)
                if self.frame_path
                else None
            ),
            vehicle_crop_path=(
                str(self.vehicle_crop_path)
                if self.vehicle_crop_path
                else None
            ),
            plate_crop_path=(
                str(self.plate_crop_path)
                if self.plate_crop_path
                else None
            ),
        )

    def to_parameters(self) -> tuple[Any, ...]:
        n = self.normalized()

        return (
            n.event_id,
            n.vehicle_id,
            n.plate,
            n.event_type,
            n.track_id,
            n.vehicle_type,
            n.source_timestamp,
            n.event_time_text,
            n.created_at,
            n.frame_id,
            n.frame_path,
            n.vehicle_crop_path,
            n.plate_crop_path,
        )