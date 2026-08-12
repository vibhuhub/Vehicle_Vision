from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from app.analytics.engine import AnalyticsEngine
from app.db.database import Database
from app.models.gate_event import GateEventCreate
from app.models.vehicle import VehicleCreate
from app.repositories.event_repository import EventRepository
from app.repositories.vehicle_repository import VehicleRepository


def main() -> None:
    temporary_root = Path(
        tempfile.mkdtemp(prefix="vehiclevision_analytics_test_")
    )

    try:
        db = Database(
            database_path=temporary_root / "analytics.db"
        )

        vehicles = VehicleRepository(db=db)
        events = EventRepository(db=db)

        vehicles.initialize()
        events.initialize()

        base_time = 1_800_000_000.0

        vehicles.upsert_vehicle(
            VehicleCreate(
                vehicle_id=1,
                plate="TN12X3196",
                vehicle_type="car",
                current_status="OUTSIDE",
                inside=False,
                appearance_count=2,
                visit_count=1,
                completed_visit_count=1,
                first_seen_seconds=100.0,
                last_seen_seconds=400.0,
                last_in_time=100.0,
                last_out_time=400.0,
                first_seen_at=base_time,
                last_seen_at=base_time + 300,
                latest_vehicle_type="car",
                current_track_id=20,
                created_at=base_time,
                updated_at=base_time + 300,
            )
        )

        vehicles.upsert_vehicle(
            VehicleCreate(
                vehicle_id=2,
                plate="TN73AP2028",
                vehicle_type="truck",
                current_status="INSIDE",
                inside=True,
                appearance_count=1,
                visit_count=1,
                completed_visit_count=0,
                first_seen_seconds=500.0,
                last_seen_seconds=500.0,
                last_in_time=500.0,
                last_out_time=None,
                first_seen_at=base_time + 7200,
                last_seen_at=base_time + 7200,
                latest_vehicle_type="truck",
                current_track_id=36,
                created_at=base_time + 7200,
                updated_at=base_time + 7200,
            )
        )

        event_values = [
            (1, 1, "TN12X3196", "IN", 10, "car", 100.0, base_time),
            (2, 1, "TN12X3196", "OUT", 20, "car", 400.0, base_time + 300),
            (3, 2, "TN73AP2028", "IN", 36, "truck", 500.0, base_time + 7200),
        ]

        for (
            event_id,
            vehicle_id,
            plate,
            event_type,
            track_id,
            vehicle_type,
            source_timestamp,
            created_at,
        ) in event_values:
            events.upsert_event(
                GateEventCreate(
                    event_id=event_id,
                    vehicle_id=vehicle_id,
                    plate=plate,
                    event_type=event_type,
                    track_id=track_id,
                    vehicle_type=vehicle_type,
                    source_timestamp=source_timestamp,
                    event_time_text="00:00",
                    created_at=created_at,
                    frame_id=event_id * 100,
                )
            )

        engine = AnalyticsEngine(
            db=db,
            export_directory=temporary_root / "exports",
        )

        engine.initialize()

        occupancy = engine.occupancy()
        assert occupancy["total_unique_vehicles"] == 2
        assert occupancy["vehicles_inside"] == 1
        assert occupancy["vehicles_outside"] == 1

        traffic = engine.traffic_summary()
        assert traffic["total_events"] == 3
        assert traffic["total_in_events"] == 2
        assert traffic["total_out_events"] == 1

        hourly = engine.hourly_traffic()
        assert len(hourly) == 2

        peak = engine.peak_hours(limit=1)
        assert len(peak) == 1
        assert peak[0]["total_events"] == 2

        stays = engine.stay_durations()
        assert stays["completed_visits"] == 1
        assert stays["average_stay_seconds"] == 300.0

        dashboard = engine.dashboard()
        assert "charts" in dashboard
        assert dashboard["traffic"]["total_events"] == 3

        csv_folder = engine.export_csv()
        assert (csv_folder / "hourly_traffic.csv").is_file()
        assert (csv_folder / "summary.json").is_file()

        excel_path = engine.export_excel()
        assert excel_path.is_file()
        assert excel_path.suffix == ".xlsx"

        print("Analytics engine test passed.")

    finally:
        shutil.rmtree(
            temporary_root,
            ignore_errors=True,
        )


if __name__ == "__main__":
    main()
