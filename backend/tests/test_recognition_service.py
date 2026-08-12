from __future__ import annotations

import time
from pathlib import Path

import cv2

from app.schemas.source import SourceType
from app.services.recognition_service import RecognitionService
from app.source.manager import SourceManager


BACKEND_DIRECTORY = Path(__file__).resolve().parents[1]

VIDEO_PATH = (
    BACKEND_DIRECTORY
    / "inputs"
    / "tvideo.mp4"
)

OUTPUT_DIRECTORY = (
    BACKEND_DIRECTORY
    / "outputs"
    / "recognition_service_test"
)

ANNOTATED_FRAME_PATH = (
    OUTPUT_DIRECTORY
    / "annotated_frame.jpg"
)


def wait_for_service_frame(
    service: RecognitionService,
    *,
    timeout_seconds: float = 120.0,
):
    """
    Wait for the first annotated frame produced by RecognitionService.
    """

    deadline = time.monotonic() + timeout_seconds

    while time.monotonic() < deadline:
        packet = service.get_latest_annotated_frame(
            copy_frame=True
        )

        if packet is not None:
            return packet

        status = service.status()

        if status["last_error"]:
            raise RuntimeError(
                "Recognition service failed: "
                f"{status['last_error']}"
            )

        time.sleep(0.25)

    raise TimeoutError(
        "Timed out waiting for an annotated frame."
    )


def wait_for_new_frame(
    service: RecognitionService,
    *,
    after_frame_id: int,
    timeout_seconds: float = 60.0,
):
    """
    Wait for an annotated frame newer than after_frame_id.
    """

    packet = service.wait_for_annotated_frame(
        after_frame_id=after_frame_id,
        timeout=timeout_seconds,
        copy_frame=True,
    )

    if packet is None:
        raise TimeoutError(
            "Timed out waiting for a newer annotated frame."
        )

    return packet


def main() -> None:
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"Test video not found: {VIDEO_PATH}"
        )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    source = SourceManager()

    service = RecognitionService(
        source=source,
        auto_start_source=True,
        use_roi_mask=True,
        draw_roi=True,
        draw_roi_overlay=False,
    )

    try:
        print("=" * 72)
        print("RECOGNITION SERVICE TEST")
        print("=" * 72)

        print("\n1. Loading video source...")

        source.load(
            SourceType.VIDEO_FILE,
            str(VIDEO_PATH),
        )

        source_status = source.status()

        print(
            {
                "loaded": source_status["loaded"],
                "source_name": source_status["source_name"],
                "width": source_status["width"],
                "height": source_status["height"],
                "fps": source_status["fps"],
                "total_frames": source_status["total_frames"],
                "duration_seconds": source_status[
                    "duration_seconds"
                ],
            }
        )

        assert source_status["loaded"] is True

        print("\n2. Initializing recognition service...")

        initialized_status = service.initialize()

        print(
            {
                "initialized": initialized_status[
                    "initialized"
                ],
                "roi": initialized_status["roi"],
                "models_loaded": {
                    "vehicle": initialized_status[
                        "recognition_manager"
                    ]["vehicle_tracker"]["loaded"],
                    "plate": initialized_status[
                        "recognition_manager"
                    ]["plate_detector"]["loaded"],
                    "ocr": initialized_status[
                        "recognition_manager"
                    ]["ocr_engine"]["loaded"],
                },
            }
        )

        assert initialized_status["initialized"] is True
        assert initialized_status["roi"]["configured"] is True

        print("\n3. Starting recognition service...")

        service.start()

        first_packet = wait_for_service_frame(
            service,
            timeout_seconds=180.0,
        )

        print("\nFirst annotated frame received:")

        print(first_packet.metadata())

        assert first_packet.frame_id > 0
        assert first_packet.width > 0
        assert first_packet.height > 0
        assert first_packet.frame.size > 0

        if not cv2.imwrite(
            str(ANNOTATED_FRAME_PATH),
            first_packet.frame,
        ):
            raise RuntimeError(
                "Could not save annotated test frame."
            )

        print(
            f"Annotated frame saved: "
            f"{ANNOTATED_FRAME_PATH}"
        )

        print("\n4. Waiting for a newer frame...")

        second_packet = wait_for_new_frame(
            service,
            after_frame_id=first_packet.frame_id,
            timeout_seconds=120.0,
        )

        print(second_packet.metadata())

        assert (
            second_packet.frame_id
            > first_packet.frame_id
        )

        print("\n5. Checking latest result...")

        latest_result = service.get_latest_result()

        if latest_result is None:
            raise AssertionError(
                "Latest recognition result is missing."
            )

        print(
            {
                "frame_id": latest_result.frame_id,
                "source_timestamp": (
                    latest_result.source_timestamp
                ),
                "tracked_vehicle_count": (
                    latest_result.tracked_vehicle_count
                ),
                "recognized_vehicle_count": (
                    latest_result.recognized_vehicle_count
                ),
                "processing_time_ms": (
                    latest_result.total_processing_time_ms
                ),
            }
        )

        print("\n6. Testing pause...")

        service.pause()

        paused_status = service.status()

        print(
            {
                "running": paused_status["running"],
                "paused": paused_status["paused"],
                "thread_alive": paused_status[
                    "thread_alive"
                ],
                "source_paused": paused_status[
                    "source"
                ]["paused"],
            }
        )

        assert paused_status["paused"] is True
        assert paused_status["thread_alive"] is True

        paused_frame_id = (
            paused_status["last_processed_frame_id"]
            or 0
        )

        # One frame may already be in-flight when pause() is called.
        # Allow it to finish, then verify processing remains stopped.
        time.sleep(0.5)

        settled_status = service.status()

        settled_frame_id = (
            settled_status[
                "last_processed_frame_id"
            ]
            or paused_frame_id
        )

        time.sleep(1.5)

        after_pause_status = service.status()

        after_pause_frame_id = (
            after_pause_status[
                "last_processed_frame_id"
            ]
            or settled_frame_id
        )

        assert (
            after_pause_frame_id
            == settled_frame_id
        )

        print("Pause test passed.")

        print("\n7. Testing resume...")

        service.resume()

        resumed_packet = wait_for_new_frame(
            service,
            after_frame_id=settled_frame_id,
            timeout_seconds=120.0,
        )

        resumed_status = service.status()

        print(
            {
                "frame": resumed_packet.metadata(),
                "running": resumed_status["running"],
                "paused": resumed_status["paused"],
                "thread_alive": resumed_status[
                    "thread_alive"
                ],
            }
        )

        assert resumed_status["running"] is True
        assert resumed_status["paused"] is False

        print("Resume test passed.")

        print("\n8. Testing JPEG encoding...")

        jpeg_bytes = (
            service.get_latest_annotated_jpeg(
                quality=85
            )
        )

        if not jpeg_bytes:
            raise AssertionError(
                "Annotated JPEG encoding failed."
            )

        print(
            f"JPEG size: {len(jpeg_bytes)} bytes"
        )

        print("\n9. Testing stop...")

        stopped_status = service.stop(
            stop_source=True
        )

        print(
            {
                "running": stopped_status["running"],
                "paused": stopped_status["paused"],
                "thread_alive": stopped_status[
                    "thread_alive"
                ],
                "source_playing": stopped_status[
                    "source"
                ]["playing"],
            }
        )

        assert stopped_status["running"] is False
        assert stopped_status["thread_alive"] is False

        print("Stop test passed.")

        print("\n10. Final service status:")

        final_status = service.status()

        print(
            {
                "initialized": final_status[
                    "initialized"
                ],
                "total_frames_processed": (
                    final_status[
                        "total_frames_processed"
                    ]
                ),
                "total_errors": final_status[
                    "total_errors"
                ],
                "processing_fps": final_status[
                    "processing_fps"
                ],
                "last_processing_time_ms": (
                    final_status[
                        "last_processing_time_ms"
                    ]
                ),
                "last_error": final_status[
                    "last_error"
                ],
                "latest_annotated_frame": (
                    final_status[
                        "latest_annotated_frame"
                    ]
                ),
            }
        )

        assert final_status["total_frames_processed"] >= 2
        assert final_status["total_errors"] == 0
        assert final_status["last_error"] is None

        print("\n" + "=" * 72)
        print("RecognitionService test passed.")
        print("=" * 72)

    finally:
        try:
            service.shutdown()
        finally:
            source.shutdown()


if __name__ == "__main__":
    main()