from __future__ import annotations

import time
from pathlib import Path

import cv2

from app.core.state import app_state
from app.source.frame_buffer import LatestFrameBuffer
from app.source.frame_reader import FrameReader


BACKEND_DIRECTORY = Path(__file__).resolve().parents[1]

VIDEO_PATH = (
    BACKEND_DIRECTORY
    / "inputs"
    / "tvideo.mp4"
)


def main() -> None:
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"Test video not found: {VIDEO_PATH}"
        )

    capture = cv2.VideoCapture(
        str(VIDEO_PATH)
    )

    if not capture.isOpened():
        raise RuntimeError(
            f"OpenCV could not open: {VIDEO_PATH}"
        )

    width = int(
        capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    )
    height = int(
        capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )
    fps = float(
        capture.get(cv2.CAP_PROP_FPS)
    )
    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    duration = (
        total_frames / fps
        if fps > 0
        else 0.0
    )

    app_state.set_source_information(
        source_type="video_file",
        source_name=VIDEO_PATH.name,
        source_uri=str(VIDEO_PATH),
        source_uri_masked=str(VIDEO_PATH),
        source_live=False,
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration_seconds=duration,
    )

    frame_buffer = LatestFrameBuffer()

    reader = FrameReader(
        frame_buffer=frame_buffer,
        capture_getter=lambda: capture,
        is_live_getter=lambda: False,
    )

    reader.initialize()
    reader.start()

    print("Reader started.")
    print(reader.status())

    first_packet = frame_buffer.wait_for_frame(
        timeout=3.0
    )

    assert first_packet is not None
    assert first_packet.frame_id >= 1
    assert first_packet.width == width
    assert first_packet.height == height

    print("\nFirst frame received:")
    print(first_packet.metadata())

    first_frame_id = first_packet.frame_id

    second_packet = (
        frame_buffer.wait_for_frame(
            after_frame_id=first_frame_id,
            timeout=3.0,
        )
    )

    assert second_packet is not None
    assert (
        second_packet.frame_id
        > first_packet.frame_id
    )

    print("\nSecond frame received:")
    print(second_packet.metadata())

    print("\nTesting pause...")
    reader.pause()

    paused_frame_id = (
        frame_buffer.latest_frame_id()
    )

    time.sleep(1.0)

    frame_id_after_pause = (
        frame_buffer.latest_frame_id()
    )

    assert (
        paused_frame_id
        == frame_id_after_pause
    )

    print("Pause test passed.")

    print("\nTesting resume...")
    reader.resume()

    resumed_packet = (
        frame_buffer.wait_for_frame(
            after_frame_id=(
                frame_id_after_pause or 0
            ),
            timeout=3.0,
        )
    )

    assert resumed_packet is not None

    print("Resume test passed.")
    print(resumed_packet.metadata())

    print("\nTesting stop...")
    reader.stop(reset_position=True)

    assert not reader.is_running()
    assert (
        app_state.snapshot()[
            "source_current_frame"
        ]
        == 0
    )

    print("Stop test passed.")

    reader.shutdown()
    capture.release()

    print("\nFrameReader test passed.")
    print(reader.status())


if __name__ == "__main__":
    main()