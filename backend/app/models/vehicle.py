from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class VehicleRecord:
    """
    Persistent database representation of one recognized vehicle.

    One physical vehicle can receive multiple temporary tracking IDs,
    but all appearances are linked through its validated number plate.
    """

    vehicle_id: int
    plate: str

    vehicle_type: str | None
    current_status: str
    inside: bool

    appearance_count: int
    visit_count: int
    completed_visit_count: int

    first_seen_seconds: float
    last_seen_seconds: float

    last_in_time: float | None
    last_out_time: float | None

    first_seen_at: float
    last_seen_at: float

    latest_vehicle_type: str | None
    current_track_id: int | None

    created_at: float
    updated_at: float

    @classmethod
    def from_row(
        cls,
        row: Mapping[str, Any],
    ) -> "VehicleRecord":
        """
        Build VehicleRecord from sqlite3.Row or a dictionary.
        """

        return cls(
            vehicle_id=int(row["vehicle_id"]),
            plate=str(row["plate"]),
            vehicle_type=(
                str(row["vehicle_type"])
                if row.get("vehicle_type") is not None
                else None
            ),
            current_status=str(
                row["current_status"]
            ),
            inside=bool(
                int(row["inside"])
            ),
            appearance_count=int(
                row["appearance_count"]
            ),
            visit_count=int(
                row["visit_count"]
            ),
            completed_visit_count=int(
                row["completed_visit_count"]
            ),
            first_seen_seconds=float(
                row["first_seen_seconds"]
            ),
            last_seen_seconds=float(
                row["last_seen_seconds"]
            ),
            last_in_time=(
                float(row["last_in_time"])
                if row.get("last_in_time") is not None
                else None
            ),
            last_out_time=(
                float(row["last_out_time"])
                if row.get("last_out_time") is not None
                else None
            ),
            first_seen_at=float(
                row["first_seen_at"]
            ),
            last_seen_at=float(
                row["last_seen_at"]
            ),
            latest_vehicle_type=(
                str(row["latest_vehicle_type"])
                if row.get("latest_vehicle_type") is not None
                else None
            ),
            current_track_id=(
                int(row["current_track_id"])
                if row.get("current_track_id") is not None
                else None
            ),
            created_at=float(
                row["created_at"]
            ),
            updated_at=float(
                row["updated_at"]
            ),
        )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> "VehicleRecord":
        """
        Build VehicleRecord from a JSON-safe dictionary.
        """

        return cls.from_row(data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VehicleAppearanceRecord:
    """
    Persistent database representation of one temporary track appearance.

    Example:

        Vehicle ID 1
        Plate TN12X3196
        Track 10 -> first appearance
        Track 29 -> second appearance

    Both track appearances belong to one VehicleRecord.
    """

    appearance_id: int
    vehicle_id: int
    track_id: int

    vehicle_type: str | None

    first_seen_seconds: float
    last_seen_seconds: float

    first_seen_at: float
    last_seen_at: float

    best_plate_confidence: float
    best_ocr_confidence: float
    best_consensus_confidence: float

    best_plate_crop_path: str | None
    best_vehicle_crop_path: str | None

    created_at: float
    updated_at: float

    @classmethod
    def from_row(
        cls,
        row: Mapping[str, Any],
    ) -> "VehicleAppearanceRecord":
        return cls(
            appearance_id=int(
                row["appearance_id"]
            ),
            vehicle_id=int(
                row["vehicle_id"]
            ),
            track_id=int(
                row["track_id"]
            ),
            vehicle_type=(
                str(row["vehicle_type"])
                if row.get("vehicle_type") is not None
                else None
            ),
            first_seen_seconds=float(
                row["first_seen_seconds"]
            ),
            last_seen_seconds=float(
                row["last_seen_seconds"]
            ),
            first_seen_at=float(
                row["first_seen_at"]
            ),
            last_seen_at=float(
                row["last_seen_at"]
            ),
            best_plate_confidence=float(
                row["best_plate_confidence"]
            ),
            best_ocr_confidence=float(
                row["best_ocr_confidence"]
            ),
            best_consensus_confidence=float(
                row["best_consensus_confidence"]
            ),
            best_plate_crop_path=(
                str(row["best_plate_crop_path"])
                if row.get("best_plate_crop_path")
                is not None
                else None
            ),
            best_vehicle_crop_path=(
                str(row["best_vehicle_crop_path"])
                if row.get("best_vehicle_crop_path")
                is not None
                else None
            ),
            created_at=float(
                row["created_at"]
            ),
            updated_at=float(
                row["updated_at"]
            ),
        )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> "VehicleAppearanceRecord":
        return cls.from_row(data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VehicleCreate:
    """
    Input model used when inserting or upserting one vehicle.
    """

    vehicle_id: int
    plate: str

    vehicle_type: str | None
    current_status: str
    inside: bool

    appearance_count: int
    visit_count: int
    completed_visit_count: int

    first_seen_seconds: float
    last_seen_seconds: float

    last_in_time: float | None
    last_out_time: float | None

    first_seen_at: float
    last_seen_at: float

    latest_vehicle_type: str | None
    current_track_id: int | None

    created_at: float
    updated_at: float

    def normalized(self) -> "VehicleCreate":
        """
        Return a cleaned and validated copy.
        """

        plate = "".join(
            character
            for character in str(
                self.plate or ""
            ).upper()
            if character.isalnum()
        )

        if not plate:
            raise ValueError(
                "Vehicle plate cannot be empty."
            )

        status = str(
            self.current_status or ""
        ).upper()

        if status not in {
            "INSIDE",
            "OUTSIDE",
        }:
            raise ValueError(
                "current_status must be INSIDE or OUTSIDE."
            )

        return VehicleCreate(
            vehicle_id=max(
                1,
                int(self.vehicle_id),
            ),
            plate=plate,
            vehicle_type=(
                str(self.vehicle_type)
                if self.vehicle_type
                else None
            ),
            current_status=status,
            inside=bool(self.inside),
            appearance_count=max(
                0,
                int(self.appearance_count),
            ),
            visit_count=max(
                0,
                int(self.visit_count),
            ),
            completed_visit_count=max(
                0,
                int(
                    self.completed_visit_count
                ),
            ),
            first_seen_seconds=max(
                0.0,
                float(self.first_seen_seconds),
            ),
            last_seen_seconds=max(
                0.0,
                float(self.last_seen_seconds),
            ),
            last_in_time=(
                max(
                    0.0,
                    float(self.last_in_time),
                )
                if self.last_in_time is not None
                else None
            ),
            last_out_time=(
                max(
                    0.0,
                    float(self.last_out_time),
                )
                if self.last_out_time is not None
                else None
            ),
            first_seen_at=float(
                self.first_seen_at
            ),
            last_seen_at=float(
                self.last_seen_at
            ),
            latest_vehicle_type=(
                str(self.latest_vehicle_type)
                if self.latest_vehicle_type
                else None
            ),
            current_track_id=(
                int(self.current_track_id)
                if self.current_track_id
                is not None
                else None
            ),
            created_at=float(
                self.created_at
            ),
            updated_at=float(
                self.updated_at
            ),
        )

    def to_parameters(self) -> tuple[Any, ...]:
        normalized = self.normalized()

        return (
            normalized.vehicle_id,
            normalized.plate,
            normalized.vehicle_type,
            normalized.current_status,
            int(normalized.inside),
            normalized.appearance_count,
            normalized.visit_count,
            normalized.completed_visit_count,
            normalized.first_seen_seconds,
            normalized.last_seen_seconds,
            normalized.last_in_time,
            normalized.last_out_time,
            normalized.first_seen_at,
            normalized.last_seen_at,
            normalized.latest_vehicle_type,
            normalized.current_track_id,
            normalized.created_at,
            normalized.updated_at,
        )


@dataclass(frozen=True)
class VehicleAppearanceCreate:
    """
    Input model used when inserting or upserting one appearance.
    """

    vehicle_id: int
    track_id: int

    vehicle_type: str | None

    first_seen_seconds: float
    last_seen_seconds: float

    first_seen_at: float
    last_seen_at: float

    best_plate_confidence: float = 0.0
    best_ocr_confidence: float = 0.0
    best_consensus_confidence: float = 0.0

    best_plate_crop_path: str | None = None
    best_vehicle_crop_path: str | None = None

    created_at: float = 0.0
    updated_at: float = 0.0

    def normalized(
        self,
    ) -> "VehicleAppearanceCreate":
        return VehicleAppearanceCreate(
            vehicle_id=max(
                1,
                int(self.vehicle_id),
            ),
            track_id=max(
                0,
                int(self.track_id),
            ),
            vehicle_type=(
                str(self.vehicle_type)
                if self.vehicle_type
                else None
            ),
            first_seen_seconds=max(
                0.0,
                float(self.first_seen_seconds),
            ),
            last_seen_seconds=max(
                0.0,
                float(self.last_seen_seconds),
            ),
            first_seen_at=float(
                self.first_seen_at
            ),
            last_seen_at=float(
                self.last_seen_at
            ),
            best_plate_confidence=max(
                0.0,
                min(
                    float(
                        self.best_plate_confidence
                    ),
                    1.0,
                ),
            ),
            best_ocr_confidence=max(
                0.0,
                min(
                    float(
                        self.best_ocr_confidence
                    ),
                    1.0,
                ),
            ),
            best_consensus_confidence=max(
                0.0,
                min(
                    float(
                        self
                        .best_consensus_confidence
                    ),
                    1.0,
                ),
            ),
            best_plate_crop_path=(
                str(self.best_plate_crop_path)
                if self.best_plate_crop_path
                else None
            ),
            best_vehicle_crop_path=(
                str(self.best_vehicle_crop_path)
                if self.best_vehicle_crop_path
                else None
            ),
            created_at=float(
                self.created_at
            ),
            updated_at=float(
                self.updated_at
            ),
        )

    def to_parameters(self) -> tuple[Any, ...]:
        normalized = self.normalized()

        return (
            normalized.vehicle_id,
            normalized.track_id,
            normalized.vehicle_type,
            normalized.first_seen_seconds,
            normalized.last_seen_seconds,
            normalized.first_seen_at,
            normalized.last_seen_at,
            normalized.best_plate_confidence,
            normalized.best_ocr_confidence,
            normalized.best_consensus_confidence,
            normalized.best_plate_crop_path,
            normalized.best_vehicle_crop_path,
            normalized.created_at,
            normalized.updated_at,
        )