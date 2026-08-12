from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from app.db.database import Database
from app.evidence.evidence_manager import EvidenceManager
from app.evidence.image_writer import ImageWriter
from app.models.gate_event import GateEventCreate
from app.models.vehicle import VehicleCreate
from app.repositories.event_repository import EventRepository
from app.repositories.evidence_repository import EvidenceRepository
from app.repositories.vehicle_repository import VehicleRepository


def main() -> None:
    temporary_root = Path(
        tempfile.mkdtemp(prefix="vehiclevision_evidence_test_")
    )

    try:
        database_path = temporary_root / "test.db"
        output_directory = temporary_root / "events"

        db = Database(database_path=database_path)
        vehicle_repository = VehicleRepository(db=db)
        event_repository = EventRepository(db=db)
        evidence_repository = EvidenceRepository(db=db)

        vehicle_repository.initialize()
        event_repository.initialize()
        evidence_repository.initialize()

        now = time.time()

        vehicle_repository.upsert_vehicle(
            VehicleCreate(
                vehicle_id=1,
                plate="TN12X3196",
                vehicle_type="car",
                current_status="INSIDE",
                inside=True,
                appearance_count=1,
                visit_count=1,
                completed_visit_count=0,
                first_seen_seconds=79.8,
                last_seen_seconds=79.8,
                last_in_time=79.8,
                last_out_time=None,
                first_seen_at=now,
                last_seen_at=now,
                latest_vehicle_type="car",
                current_track_id=10,
                created_at=now,
                updated_at=now,
            )
        )

        event_repository.upsert_event(
            GateEventCreate(
                event_id=1,
                vehicle_id=1,
                plate="TN12X3196",
                event_type="IN",
                track_id=10,
                vehicle_type="car",
                source_timestamp=79.8,
                event_time_text="01:19",
                created_at=now,
                frame_id=1996,
            )
        )

        manager = EvidenceManager(
            output_directory=output_directory,
            writer=ImageWriter(jpeg_quality=90),
            repository=evidence_repository,
            event_repo=event_repository,
        )
        manager.initialize()

        raw = np.zeros((720, 1280, 3), dtype=np.uint8)
        annotated = raw.copy()
        annotated[100:300, 200:700] = 255
        plate_crop = np.full((100, 300, 3), 180, dtype=np.uint8)

        result = manager.save_event_evidence(
            event_id=1,
            vehicle_id=1,
            plate="TN12X3196",
            event_type="IN",
            frame_id=1996,
            source_timestamp=79.8,
            raw_frame=raw,
            annotated_frame=annotated,
            vehicle_bbox=(200, 100, 700, 300),
            plate_crop=plate_crop,
        )

        assert result["success"] is True
        assert result["saved_count"] == 4

        records = evidence_repository.list_for_event(1)
        assert len(records) == 4

        for record in records:
            assert Path(record.absolute_path).is_file()

        event = event_repository.get_by_id(1)
        assert event is not None
        assert event.frame_path is not None
        assert event.vehicle_crop_path is not None
        assert event.plate_crop_path is not None

        print("Evidence manager test passed.")

    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)


if __name__ == "__main__":
    main()
