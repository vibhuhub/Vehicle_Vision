from __future__ import annotations

import time
from pathlib import Path

from app.schemas.source import SourceType
from app.source.manager import SourceManager


BACKEND_DIRECTORY = Path(__file__).resolve().parents[1]

VIDEO_PATH = (
    BACKEND_DIRECTORY
    / "inputs"
    / "tvideo.mp4"
)


def main() -> None:
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    manager = SourceManager()

    print("Initializing manager...")
    manager.initialize()

    print("\nLoading video...")
    load_status = manager.load(
        SourceType.VIDEO_FILE,
        str(VIDEO_PATH),
    )

    assert load_status["loaded"] is True
    assert load_status["connected"] is True
    assert load_status["live"] is False
    assert load_status["source_name"] == "tvideo.mp4"

    print(load_status)

    print("\nStarting source...")
    start_status = manager.start()

    assert start_status["playing"] is True

    first_packet = manager.wait_for_frame(
        timeout=3.0
    )

    assert first_packet is not None

    print("First frame:")
    print(first_packet.metadata())

    first_frame_id = first_packet.frame_id

    second_packet = manager.wait_for_frame(
        after_frame_id=first_frame_id,
        timeout=3.0,
    )

    assert second_packet is not None
    assert second_packet.frame_id > first_frame_id

    print("Second frame:")
    print(second_packet.metadata())

    print("\nPausing...")
    pause_status = manager.pause()

    assert pause_status["paused"] is True

    paused_frame_id = (
        manager.get_latest_frame().frame_id
    )

    time.sleep(1.0)

    frame_after_pause = manager.get_latest_frame()

    assert frame_after_pause is not None
    assert frame_after_pause.frame_id == paused_frame_id

    print("Pause test passed.")

    print("\nResuming...")
    resume_status = manager.resume()

    assert resume_status["playing"] is True

    resumed_packet = manager.wait_for_frame(
        after_frame_id=paused_frame_id,
        timeout=3.0,
    )

    assert resumed_packet is not None

    print("Resume test passed.")
    print(resumed_packet.metadata())

    print("\nStopping...")
    stop_status = manager.stop()

    assert stop_status["playing"] is False
    assert stop_status["current_frame"] == 0

    print("Stop test passed.")

    print("\nClosing...")
    close_status = manager.close()

    assert close_status["loaded"] is False
    assert close_status["connected"] is False

    print("Close test passed.")

    manager.shutdown()

    print("\nSourceManager test passed.")


if __name__ == "__main__":
    main()