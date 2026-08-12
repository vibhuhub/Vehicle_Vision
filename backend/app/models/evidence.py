from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: int
    event_id: int
    vehicle_id: int
    plate: str
    evidence_type: str
    absolute_path: str
    relative_path: str
    filename: str
    media_type: str
    frame_id: int | None
    source_timestamp: float | None
    width: int
    height: int
    size_bytes: int
    created_at: float

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "EvidenceRecord":
        return cls(
            evidence_id=int(row["evidence_id"]),
            event_id=int(row["event_id"]),
            vehicle_id=int(row["vehicle_id"]),
            plate=str(row["plate"]),
            evidence_type=str(row["evidence_type"]),
            absolute_path=str(row["absolute_path"]),
            relative_path=str(row["relative_path"]),
            filename=str(row["filename"]),
            media_type=str(row["media_type"]),
            frame_id=(
                int(row["frame_id"])
                if row.get("frame_id") is not None
                else None
            ),
            source_timestamp=(
                float(row["source_timestamp"])
                if row.get("source_timestamp") is not None
                else None
            ),
            width=int(row["width"]),
            height=int(row["height"]),
            size_bytes=int(row["size_bytes"]),
            created_at=float(row["created_at"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvidenceCreate:
    event_id: int
    vehicle_id: int
    plate: str
    evidence_type: str
    absolute_path: str
    relative_path: str
    filename: str
    media_type: str
    frame_id: int | None
    source_timestamp: float | None
    width: int
    height: int
    size_bytes: int
    created_at: float

    def normalized(self) -> "EvidenceCreate":
        evidence_type = str(self.evidence_type or "").strip().upper()
        if evidence_type not in {
            "RAW_FRAME",
            "ANNOTATED_FRAME",
            "VEHICLE_CROP",
            "PLATE_CROP",
        }:
            raise ValueError("Unsupported evidence_type.")

        plate = "".join(
            character
            for character in str(self.plate or "").upper()
            if character.isalnum()
        ) or "UNKNOWN"

        return EvidenceCreate(
            event_id=max(1, int(self.event_id)),
            vehicle_id=max(1, int(self.vehicle_id)),
            plate=plate,
            evidence_type=evidence_type,
            absolute_path=str(self.absolute_path),
            relative_path=str(self.relative_path),
            filename=str(self.filename),
            media_type=str(self.media_type),
            frame_id=(
                int(self.frame_id)
                if self.frame_id is not None
                else None
            ),
            source_timestamp=(
                max(0.0, float(self.source_timestamp))
                if self.source_timestamp is not None
                else None
            ),
            width=max(0, int(self.width)),
            height=max(0, int(self.height)),
            size_bytes=max(0, int(self.size_bytes)),
            created_at=float(self.created_at),
        )

    def to_parameters(self) -> tuple[Any, ...]:
        item = self.normalized()
        return (
            item.event_id,
            item.vehicle_id,
            item.plate,
            item.evidence_type,
            item.absolute_path,
            item.relative_path,
            item.filename,
            item.media_type,
            item.frame_id,
            item.source_timestamp,
            item.width,
            item.height,
            item.size_bytes,
            item.created_at,
        )
