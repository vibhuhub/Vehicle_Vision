from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import settings
from app.evidence.image_writer import ImageWriter, image_writer
from app.evidence.naming import (
    event_directory_name,
    evidence_filename,
    relative_evidence_path,
    vehicle_directory_name,
)
from app.models.evidence import EvidenceCreate, EvidenceRecord
from app.repositories.evidence_repository import (
    EvidenceRepository,
    evidence_repository,
)
from app.repositories.event_repository import (
    EventRepository,
    event_repository,
)


class EvidenceManager:
    MEDIA_TYPE_BY_EXTENSION = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }

    def __init__(
        self,
        *,
        output_directory: str | Path | None = None,
        writer: ImageWriter | None = None,
        repository: EvidenceRepository | None = None,
        event_repo: EventRepository | None = None,
    ) -> None:
        self.output_directory = (
            Path(output_directory)
            if output_directory is not None
            else Path(settings.absolute_output_directory) / "events"
        ).expanduser().resolve()

        self.output_directory.mkdir(parents=True, exist_ok=True)
        self._writer = writer if writer is not None else image_writer
        self._repository = repository if repository is not None else evidence_repository
        self._event_repository = event_repo if event_repo is not None else event_repository

        self._initialized = False
        self._total_saved = 0
        self._total_errors = 0
        self._last_error: str | None = None

    def initialize(self) -> dict[str, Any]:
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self._repository.initialize()
        self._initialized = True
        self._last_error = None
        return self.status()

    @staticmethod
    def crop_bbox(
        image: np.ndarray,
        bbox: tuple[int, int, int, int] | None,
    ) -> np.ndarray | None:
        if image is None or image.size == 0 or bbox is None:
            return None

        height, width = image.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)
        x1 = max(0, min(x1, width))
        y1 = max(0, min(y1, height))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            return None

        return image[y1:y2, x1:x2].copy()

    def event_directory(
        self,
        *,
        event_id: int,
        vehicle_id: int,
        plate: str,
        event_type: str,
    ) -> Path:
        return (
            self.output_directory
            / vehicle_directory_name(vehicle_id=vehicle_id, plate=plate)
            / event_directory_name(event_id=event_id, event_type=event_type)
        )

    def _save_one(
        self,
        *,
        event_id: int,
        vehicle_id: int,
        plate: str,
        evidence_type: str,
        image: np.ndarray,
        destination: Path,
        frame_id: int | None,
        source_timestamp: float | None,
    ) -> EvidenceRecord:
        metadata = self._writer.write(destination, image)

        record = self._repository.insert(
            EvidenceCreate(
                event_id=event_id,
                vehicle_id=vehicle_id,
                plate=plate,
                evidence_type=evidence_type,
                absolute_path=metadata["path"],
                relative_path=relative_evidence_path(
                    root_directory=self.output_directory,
                    absolute_path=destination,
                ),
                filename=metadata["filename"],
                media_type=self.MEDIA_TYPE_BY_EXTENSION[metadata["extension"]],
                frame_id=frame_id,
                source_timestamp=source_timestamp,
                width=metadata["width"],
                height=metadata["height"],
                size_bytes=metadata["size_bytes"],
                created_at=time.time(),
            )
        )

        self._total_saved += 1
        return record

    def save_event_evidence(
        self,
        *,
        event_id: int,
        vehicle_id: int,
        plate: str,
        event_type: str,
        frame_id: int | None,
        source_timestamp: float | None,
        raw_frame: np.ndarray | None = None,
        annotated_frame: np.ndarray | None = None,
        vehicle_bbox: tuple[int, int, int, int] | None = None,
        vehicle_crop: np.ndarray | None = None,
        plate_crop: np.ndarray | None = None,
        image_extension: str = ".jpg",
    ) -> dict[str, Any]:
        if not self._initialized:
            self.initialize()

        folder = self.event_directory(
            event_id=event_id,
            vehicle_id=vehicle_id,
            plate=plate,
            event_type=event_type,
        )

        records: list[EvidenceRecord] = []

        try:
            if raw_frame is not None:
                records.append(
                    self._save_one(
                        event_id=event_id,
                        vehicle_id=vehicle_id,
                        plate=plate,
                        evidence_type="RAW_FRAME",
                        image=raw_frame,
                        destination=folder / evidence_filename(
                            evidence_type="raw_frame",
                            extension=image_extension,
                        ),
                        frame_id=frame_id,
                        source_timestamp=source_timestamp,
                    )
                )

            if annotated_frame is not None:
                records.append(
                    self._save_one(
                        event_id=event_id,
                        vehicle_id=vehicle_id,
                        plate=plate,
                        evidence_type="ANNOTATED_FRAME",
                        image=annotated_frame,
                        destination=folder / evidence_filename(
                            evidence_type="annotated_frame",
                            extension=image_extension,
                        ),
                        frame_id=frame_id,
                        source_timestamp=source_timestamp,
                    )
                )

            resolved_vehicle_crop = vehicle_crop
            if resolved_vehicle_crop is None and raw_frame is not None:
                resolved_vehicle_crop = self.crop_bbox(raw_frame, vehicle_bbox)

            if resolved_vehicle_crop is not None:
                records.append(
                    self._save_one(
                        event_id=event_id,
                        vehicle_id=vehicle_id,
                        plate=plate,
                        evidence_type="VEHICLE_CROP",
                        image=resolved_vehicle_crop,
                        destination=folder / evidence_filename(
                            evidence_type="vehicle_crop",
                            extension=image_extension,
                        ),
                        frame_id=frame_id,
                        source_timestamp=source_timestamp,
                    )
                )

            if plate_crop is not None:
                records.append(
                    self._save_one(
                        event_id=event_id,
                        vehicle_id=vehicle_id,
                        plate=plate,
                        evidence_type="PLATE_CROP",
                        image=plate_crop,
                        destination=folder / evidence_filename(
                            evidence_type="plate_crop",
                            extension=image_extension,
                        ),
                        frame_id=frame_id,
                        source_timestamp=source_timestamp,
                    )
                )

            by_type = {record.evidence_type: record.absolute_path for record in records}

            self._event_repository.update_evidence_paths(
                event_id=event_id,
                frame_id=frame_id,
                frame_path=(
                    by_type.get("ANNOTATED_FRAME")
                    or by_type.get("RAW_FRAME")
                ),
                vehicle_crop_path=by_type.get("VEHICLE_CROP"),
                plate_crop_path=by_type.get("PLATE_CROP"),
            )

            self._last_error = None

            return {
                "success": True,
                "event_id": event_id,
                "event_directory": str(folder),
                "saved_count": len(records),
                "evidence": [record.to_dict() for record in records],
            }

        except Exception as exc:
            self._total_errors += 1
            self._last_error = str(exc)
            raise RuntimeError(f"Could not save event evidence: {exc}") from exc

    def status(self) -> dict[str, Any]:
        return {
            "initialized": self._initialized,
            "output_directory": str(self.output_directory),
            "directory_exists": self.output_directory.exists(),
            "total_saved": self._total_saved,
            "total_errors": self._total_errors,
            "last_error": self._last_error,
            "repository": self._repository.status(),
        }


evidence_manager = EvidenceManager()
