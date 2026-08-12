from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2

from app.db.database import database
from app.repositories.event_repository import (
    EventRepository,
)
from app.repositories.vehicle_repository import (
    VehicleRepository,
)
from app.schemas.source import SourceType
from app.services.recognition_service import (
    RecognitionService,
)
from app.source.manager import SourceManager


# ============================================================
# PATHS AND TEST SETTINGS
# ============================================================

BACKEND_DIRECTORY = Path(__file__).resolve().parents[1]

VIDEO_PATH = (
    BACKEND_DIRECTORY
    / "inputs"
    / "tvideo.mp4"
)

# The first confirmed plate appears at approximately 01:19.
# Starting at 01:10 avoids processing the entire beginning of the video.
SEEK_TO_SECONDS = 70.0

# CPU inference and OCR can take time.
TEST_TIMEOUT_SECONDS = 240.0

POLL_INTERVAL_SECONDS = 0.50

# This test removes existing VehicleVision database records so it can
# verify exactly what was inserted during the current run.
CLEAR_DATABASE_BEFORE_TEST = True


# ============================================================
# HELPERS
# ============================================================

def format_video_time(
    seconds: float | None,
) -> str:
    if seconds is None:
        return "--:--"

    total_seconds = max(
        0,
        int(seconds),
    )

    hours = total_seconds // 3600
    minutes = (
        total_seconds % 3600
    ) // 60
    remaining_seconds = (
        total_seconds % 60
    )

    if hours > 0:
        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{remaining_seconds:02d}"
        )

    return (
        f"{minutes:02d}:"
        f"{remaining_seconds:02d}"
    )


def seek_loaded_video(
    source: SourceManager,
    *,
    seconds: float,
) -> None:
    """
    Seek the loaded recorded video before SourceManager starts reading.

    SourceManager intentionally owns VideoCapture. Its public
    get_capture() method is used here only for this controlled test.
    """

    if source.is_live():
        raise RuntimeError(
            "Database persistence seek test requires a recorded video."
        )

    capture = source.get_capture()

    if capture is None or not capture.isOpened():
        raise RuntimeError(
            "VideoCapture is not available for seeking."
        )

    target_seconds = max(
        0.0,
        float(seconds),
    )

    seek_succeeded = capture.set(
        cv2.CAP_PROP_POS_MSEC,
        target_seconds * 1000.0,
    )

    if not seek_succeeded:
        source_status = source.status()

        fps = float(
            source_status.get(
                "fps",
                0.0,
            )
            or 0.0
        )

        if fps <= 0:
            raise RuntimeError(
                "Video seek failed and FPS is unavailable."
            )

        target_frame = int(
            round(
                target_seconds * fps
            )
        )

        seek_succeeded = capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            target_frame,
        )

    if not seek_succeeded:
        raise RuntimeError(
            f"Could not seek video to {target_seconds:.2f} seconds."
        )

    actual_milliseconds = float(
        capture.get(
            cv2.CAP_PROP_POS_MSEC
        )
    )

    actual_frame = int(
        capture.get(
            cv2.CAP_PROP_POS_FRAMES
        )
    )

    print(
        {
            "requested_seconds": target_seconds,
            "actual_seconds": round(
                actual_milliseconds / 1000.0,
                3,
            ),
            "actual_frame": actual_frame,
        }
    )


def compact_service_status(
    service: RecognitionService,
) -> dict[str, Any]:
    status = service.status()

    persistence = status["persistence"]

    return {
        "running": status["running"],
        "paused": status["paused"],
        "thread_alive": status["thread_alive"],
        "last_processed_frame_id": (
            status["last_processed_frame_id"]
        ),
        "total_frames_processed": (
            status["total_frames_processed"]
        ),
        "processing_fps": (
            status["processing_fps"]
        ),
        "last_error": status["last_error"],
        "persistence": {
            "vehicle_upserts": (
                persistence[
                    "total_vehicle_upserts"
                ]
            ),
            "appearance_upserts": (
                persistence[
                    "total_appearance_upserts"
                ]
            ),
            "event_upserts": (
                persistence[
                    "total_event_upserts"
                ]
            ),
            "persisted_event_ids": (
                persistence[
                    "persisted_event_ids"
                ]
            ),
            "errors": (
                persistence["total_errors"]
            ),
            "last_error": (
                persistence["last_error"]
            ),
        },
    }


def wait_for_first_persisted_event(
    *,
    service: RecognitionService,
    vehicle_repository: VehicleRepository,
    event_repository: EventRepository,
    timeout_seconds: float,
) -> None:
    """
    Wait until the first confirmed vehicle, appearance and gate event
    are present in SQLite.
    """

    deadline = (
        time.monotonic()
        + max(
            1.0,
            float(timeout_seconds),
        )
    )

    last_report_time = 0.0

    while time.monotonic() < deadline:
        service_status = service.status()

        if service_status["last_error"]:
            raise RuntimeError(
                "RecognitionService failed: "
                f"{service_status['last_error']}"
            )

        persistence_status = (
            service_status["persistence"]
        )

        if persistence_status["last_error"]:
            raise RuntimeError(
                "Database persistence failed: "
                f"{persistence_status['last_error']}"
            )

        vehicle_count = (
            vehicle_repository.count_all()
        )

        event_count = (
            event_repository.count_all()
        )

        appearance_count = int(
            database.scalar(
                """
                SELECT COUNT(*)
                FROM vehicle_appearances;
                """,
                default=0,
            )
        )

        if (
            vehicle_count >= 1
            and appearance_count >= 1
            and event_count >= 1
        ):
            return

        now = time.monotonic()

        if (
            now - last_report_time
            >= 5.0
        ):
            latest_packet = (
                service
                .get_latest_annotated_frame(
                    copy_frame=False
                )
            )

            print(
                {
                    "video_time": (
                        format_video_time(
                            latest_packet
                            .source_timestamp
                        )
                        if latest_packet is not None
                        else "--:--"
                    ),
                    "vehicles_in_db": (
                        vehicle_count
                    ),
                    "appearances_in_db": (
                        appearance_count
                    ),
                    "events_in_db": event_count,
                    "service_frames": (
                        service_status[
                            "total_frames_processed"
                        ]
                    ),
                }
            )

            last_report_time = now

        source_status = (
            service_status["source"]
        )

        if (
            source_status["finished"]
            and event_count == 0
        ):
            raise RuntimeError(
                "The video finished before any gate event "
                "was persisted."
            )

        time.sleep(
            POLL_INTERVAL_SECONDS
        )

    raise TimeoutError(
        "Timed out waiting for the first persisted vehicle, "
        "appearance and gate event."
    )


# ============================================================
# MAIN TEST
# ============================================================

def main() -> None:
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"Test video not found: {VIDEO_PATH}"
        )

    print("=" * 76)
    print("DATABASE PERSISTENCE TEST")
    print("=" * 76)
    print(f"Video: {VIDEO_PATH}")
    print(
        "Seek position: "
        f"{format_video_time(SEEK_TO_SECONDS)}"
    )
    print(
        "Timeout: "
        f"{TEST_TIMEOUT_SECONDS:.0f} seconds"
    )
    print("=" * 76)

    source = SourceManager()

    vehicle_repository = (
        VehicleRepository(
            db=database
        )
    )

    event_repository = (
        EventRepository(
            db=database
        )
    )

    service = RecognitionService(
        source=source,
        vehicle_repo=vehicle_repository,
        event_repo=event_repository,
        auto_start_source=True,
        use_roi_mask=True,
        draw_roi=True,
        draw_roi_overlay=False,
    )

    try:
        print(
            "\n1. Initializing database..."
        )

        database_status = (
            database.initialize()
        )

        print(database_status)

        if CLEAR_DATABASE_BEFORE_TEST:
            print(
                "\n2. Clearing existing test data..."
            )

            database.clear_all_data()

            assert (
                vehicle_repository.count_all()
                == 0
            )
            assert (
                event_repository.count_all()
                == 0
            )

            print(
                "Database cleared."
            )

        else:
            print(
                "\n2. Keeping existing database data."
            )

        print(
            "\n3. Loading recorded video..."
        )

        source.load(
            SourceType.VIDEO_FILE,
            str(VIDEO_PATH),
        )

        print(
            {
                "loaded": (
                    source.status()["loaded"]
                ),
                "fps": source.status()["fps"],
                "total_frames": (
                    source.status()[
                        "total_frames"
                    ]
                ),
                "duration_seconds": (
                    source.status()[
                        "duration_seconds"
                    ]
                ),
            }
        )

        print(
            "\n4. Seeking near the first plate event..."
        )

        seek_loaded_video(
            source,
            seconds=SEEK_TO_SECONDS,
        )

        print(
            "\n5. Initializing RecognitionService..."
        )

        initialized_status = (
            service.initialize()
        )

        print(
            {
                "initialized": (
                    initialized_status[
                        "initialized"
                    ]
                ),
                "roi": (
                    initialized_status["roi"]
                ),
                "database": (
                    initialized_status[
                        "persistence"
                    ][
                        "vehicle_repository"
                    ][
                        "database"
                    ]
                ),
            }
        )

        assert (
            initialized_status[
                "initialized"
            ]
            is True
        )

        assert (
            initialized_status[
                "roi"
            ][
                "configured"
            ]
            is True
        )

        print(
            "\n6. Starting recognition and persistence..."
        )

        service.start()

        wait_for_first_persisted_event(
            service=service,
            vehicle_repository=(
                vehicle_repository
            ),
            event_repository=(
                event_repository
            ),
            timeout_seconds=(
                TEST_TIMEOUT_SECONDS
            ),
        )

        print(
            "\n7. First database event persisted."
        )

        service.stop(
            stop_source=True
        )

        print(
            "\n8. Reading persisted database records..."
        )

        vehicles = (
            vehicle_repository.list_all(
                limit=100,
                offset=0,
                newest_first=False,
            )
        )

        events = (
            event_repository.list_all(
                limit=100,
                offset=0,
                newest_first=False,
            )
        )

        appearance_rows = (
            database.fetch_all(
                """
                SELECT *
                FROM vehicle_appearances
                ORDER BY appearance_id ASC;
                """
            )
        )

        print(
            "\nPersisted vehicles:"
        )

        for vehicle in vehicles:
            print(
                vehicle.to_dict()
            )

        print(
            "\nPersisted appearances:"
        )

        for appearance in appearance_rows:
            print(appearance)

        print(
            "\nPersisted gate events:"
        )

        for event in events:
            print(
                event.to_dict()
            )

        print(
            "\n9. Verifying expected records..."
        )

        assert len(vehicles) >= 1
        assert len(appearance_rows) >= 1
        assert len(events) >= 1

        first_vehicle = vehicles[0]
        first_event = events[0]

        assert first_vehicle.vehicle_id > 0
        assert bool(first_vehicle.plate)
        assert first_vehicle.appearance_count >= 1

        assert first_event.vehicle_id == (
            first_vehicle.vehicle_id
        )
        assert first_event.plate == (
            first_vehicle.plate
        )
        assert first_event.event_type in {
            "IN",
            "OUT",
        }

        matching_appearance = next(
            (
                row
                for row in appearance_rows
                if int(
                    row["vehicle_id"]
                )
                == first_vehicle.vehicle_id
            ),
            None,
        )

        assert (
            matching_appearance
            is not None
        )

        final_service_status = (
            compact_service_status(
                service
            )
        )

        repository_summary = {
            "vehicles": (
                vehicle_repository
                .statistics()
            ),
            "events": (
                event_repository
                .statistics()
            ),
        }

        print(
            "\nService persistence status:"
        )
        print(final_service_status)

        print(
            "\nRepository summary:"
        )
        print(repository_summary)

        persistence = (
            final_service_status[
                "persistence"
            ]
        )

        assert (
            persistence["errors"] == 0
        )
        assert (
            persistence["last_error"]
            is None
        )
        assert (
            persistence[
                "vehicle_upserts"
            ]
            >= 1
        )
        assert (
            persistence[
                "appearance_upserts"
            ]
            >= 1
        )
        assert (
            persistence[
                "event_upserts"
            ]
            >= 1
        )

        print(
            "\n" + "=" * 76
        )
        print(
            "Database persistence test passed."
        )
        print("=" * 76)

    finally:
        try:
            service.shutdown()
        finally:
            source.shutdown()


if __name__ == "__main__":
    main()