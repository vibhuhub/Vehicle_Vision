from __future__ import annotations

import csv
import time
from pathlib import Path

import cv2

from app.detection.vehicle_tracker import (
    VehicleTracker,
)


BACKEND_DIRECTORY = Path(__file__).resolve().parents[1]

VIDEO_PATH = (
    BACKEND_DIRECTORY
    / "inputs"
    / "tvideo.mp4"
)

OUTPUT_DIRECTORY = (
    BACKEND_DIRECTORY
    / "outputs"
    / "vehicle_tracking"
)

OUTPUT_VIDEO_PATH = (
    OUTPUT_DIRECTORY
    / "vehicle_tracking_test.mp4"
)

OUTPUT_CSV_PATH = (
    OUTPUT_DIRECTORY
    / "vehicle_tracks.csv"
)


# Process every frame for the most stable tracking.
#
# Change to 2 for faster CPU testing, but stable IDs may
# reduce slightly.
PROCESS_EVERY_N_FRAMES = 1

# Save a resized annotated output video.
SAVE_OUTPUT_VIDEO = True

OUTPUT_WIDTH = 1280


def resize_for_output(frame):
    height, width = frame.shape[:2]

    if width <= OUTPUT_WIDTH:
        return frame

    scale = OUTPUT_WIDTH / width

    return cv2.resize(
        frame,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA,
    )


def main() -> None:
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    capture = cv2.VideoCapture(
        str(VIDEO_PATH)
    )

    if not capture.isOpened():
        raise RuntimeError(
            f"OpenCV could not open: {VIDEO_PATH}"
        )

    fps = float(
        capture.get(cv2.CAP_PROP_FPS)
    )

    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if fps <= 0:
        capture.release()

        raise RuntimeError(
            "Could not read the video FPS."
        )

    duration_seconds = total_frames / fps

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    tracker = VehicleTracker(
        confidence_threshold=0.25,
        iou_threshold=0.50,
        image_size=640,
        minimum_box_area=400,

        # At 25 FPS, 50 frames means a vehicle is considered
        # exited after about 2 seconds without observation.
        track_exit_timeout_frames=50,
    )

    output_writer = None

    if SAVE_OUTPUT_VIDEO:
        output_height = int(
            height * OUTPUT_WIDTH / width
        )

        output_fps = (
            fps / PROCESS_EVERY_N_FRAMES
        )

        output_writer = cv2.VideoWriter(
            str(OUTPUT_VIDEO_PATH),
            cv2.VideoWriter_fourcc(*"mp4v"),
            output_fps,
            (OUTPUT_WIDTH, output_height),
        )

        if not output_writer.isOpened():
            output_writer = None

            print(
                "Warning: output video writer "
                "could not be opened."
            )

    print("=" * 72)
    print("BYTETRACK VEHICLE TRACKING TEST")
    print("=" * 72)
    print(f"Video: {VIDEO_PATH.name}")
    print(f"Resolution: {width}x{height}")
    print(f"FPS: {fps:.2f}")
    print(f"Frames: {total_frames}")
    print(
        f"Duration: "
        f"{VehicleTracker.format_timestamp(duration_seconds)}"
    )
    print(
        f"Frame step: {PROCESS_EVERY_N_FRAMES}"
    )
    print("=" * 72)

    processed_frames = 0
    last_reported_unique_tracks = 0

    test_started_at = time.perf_counter()

    try:
        print("\nLoading YOLO and ByteTrack...")
        tracker.initialize()

        print("Tracking video...\n")

        frame_number = 0

        while True:
            success, frame = capture.read()

            if not success or frame is None:
                break

            frame_number += 1

            if (
                frame_number - 1
            ) % PROCESS_EVERY_N_FRAMES != 0:
                continue

            timestamp_seconds = (
                frame_number / fps
            )

            result = tracker.track(
                frame,
                frame_id=frame_number,
                source_timestamp=(
                    timestamp_seconds
                ),
            )

            processed_frames += 1

            unique_tracks = len(
                tracker.get_all_tracks()
            )

            if (
                unique_tracks
                > last_reported_unique_tracks
            ):
                newly_created = (
                    unique_tracks
                    - last_reported_unique_tracks
                )

                print(
                    f"\n"
                    f"{VehicleTracker.format_timestamp(timestamp_seconds)}"
                    f" — {newly_created} new track(s), "
                    f"{unique_tracks} total"
                )

                last_reported_unique_tracks = (
                    unique_tracks
                )

            if output_writer is not None:
                annotated = tracker.draw_tracks(
                    frame,
                    result,
                )

                output_frame = resize_for_output(
                    annotated
                )

                output_writer.write(
                    output_frame
                )

            progress = (
                frame_number
                / max(total_frames, 1)
                * 100.0
            )

            print(
                f"\rProgress: {progress:6.2f}% | "
                f"Time: "
                f"{VehicleTracker.format_timestamp(timestamp_seconds)} | "
                f"Active: "
                f"{result.active_vehicle_count} | "
                f"Unique: {unique_tracks} | "
                f"Inference: "
                f"{result.inference_time_ms:.1f} ms",
                end="",
                flush=True,
            )

        tracker.finalize_all_tracks()

        elapsed = (
            time.perf_counter()
            - test_started_at
        )

        tracks = sorted(
            tracker.get_all_tracks(),
            key=lambda item: (
                item.first_seen_seconds,
                item.track_id,
            ),
        )

        print("\n\n" + "=" * 72)
        print("UNIQUE VEHICLE TRACKS")
        print("=" * 72)

        if not tracks:
            print("No tracks were created.")
        else:
            for history in tracks:
                first_seen = (
                    VehicleTracker.format_timestamp(
                        history.first_seen_seconds
                    )
                )

                last_seen = (
                    VehicleTracker.format_timestamp(
                        history.last_seen_seconds
                    )
                )

                print(
                    f"Track {history.track_id:4d} | "
                    f"{history.class_name.capitalize():10s} | "
                    f"{first_seen} -> {last_seen} | "
                    f"{history.duration_seconds:6.2f} sec | "
                    f"{history.observations:4d} observations | "
                    f"confidence "
                    f"{history.average_confidence:.2f}"
                )

        with OUTPUT_CSV_PATH.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "track_id",
                    "class_name",
                    "first_seen",
                    "last_seen",
                    "first_seen_seconds",
                    "last_seen_seconds",
                    "duration_seconds",
                    "observations",
                    "average_confidence",
                    "maximum_confidence",
                    "exited",
                ],
            )

            writer.writeheader()

            for history in tracks:
                writer.writerow(
                    {
                        "track_id": (
                            history.track_id
                        ),
                        "class_name": (
                            history.class_name
                        ),
                        "first_seen": (
                            VehicleTracker.format_timestamp(
                                history.first_seen_seconds
                            )
                        ),
                        "last_seen": (
                            VehicleTracker.format_timestamp(
                                history.last_seen_seconds
                            )
                        ),
                        "first_seen_seconds": round(
                            history.first_seen_seconds,
                            2,
                        ),
                        "last_seen_seconds": round(
                            history.last_seen_seconds,
                            2,
                        ),
                        "duration_seconds": round(
                            history.duration_seconds,
                            2,
                        ),
                        "observations": (
                            history.observations
                        ),
                        "average_confidence": round(
                            history.average_confidence,
                            4,
                        ),
                        "maximum_confidence": round(
                            history.maximum_confidence,
                            4,
                        ),
                        "exited": history.exited,
                    }
                )

        print("\n" + "=" * 72)
        print("TRACKING STATISTICS")
        print("=" * 72)
        print(
            f"Processed frames: {processed_frames}"
        )
        print(
            f"Unique tracks: {len(tracks)}"
        )
        print(
            f"Completed tracks: "
            f"{len(tracker.get_completed_tracks())}"
        )
        print(
            f"Elapsed processing time: "
            f"{elapsed:.2f} sec"
        )
        print(
            f"Average processing rate: "
            f"{processed_frames / max(elapsed, 0.001):.2f} FPS"
        )
        print(
            f"CSV output: {OUTPUT_CSV_PATH}"
        )

        if output_writer is not None:
            print(
                f"Annotated video: "
                f"{OUTPUT_VIDEO_PATH}"
            )

        print("\nByteTrack test completed.")

    finally:
        capture.release()

        if output_writer is not None:
            output_writer.release()

        tracker.shutdown()


if __name__ == "__main__":
    main()