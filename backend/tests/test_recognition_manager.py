from __future__ import annotations

import csv
import time
from pathlib import Path

import cv2

from app.recognition.recognition_manager import (
    RecognitionManager,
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
    / "recognition_manager_test"
)

OUTPUT_CSV_PATH = (
    OUTPUT_DIRECTORY
    / "recognition_results.csv"
)

# Test only the first 200 seconds initially.
MAX_TEST_SECONDS = 200

# Save an annotated image every 25 processed frames.
SAVE_FRAME_INTERVAL = 25


def format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(seconds))

    minutes = total_seconds // 60
    remaining_seconds = total_seconds % 60

    return (
        f"{minutes:02d}:"
        f"{remaining_seconds:02d}"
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

    if fps <= 0:
        capture.release()

        raise RuntimeError(
            "Could not read source FPS."
        )

    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    maximum_frames = min(
        total_frames,
        int(MAX_TEST_SECONDS * fps),
    )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    manager = RecognitionManager(
        recognition_interval_frames=15,
        maximum_attempts_per_track=5,
        minimum_vehicle_area=20_000,
        completion_ocr_confidence=0.65,
    )

    recognition_rows: list[dict] = []

    frame_number = 0
    test_started_at = time.perf_counter()

    try:
        print("=" * 72)
        print("RECOGNITION MANAGER TEST")
        print("=" * 72)
        print(f"Video: {VIDEO_PATH.name}")
        print(f"FPS: {fps:.2f}")
        print(
            f"Test duration: "
            f"{MAX_TEST_SECONDS} seconds"
        )
        print("=" * 72)

        print("\nLoading recognition pipeline...")
        manager.initialize()

        print("Recognition pipeline ready.\n")

        while frame_number < maximum_frames:
            success, frame = capture.read()

            if not success or frame is None:
                break

            frame_number += 1
            timestamp_seconds = (
                frame_number / fps
            )

            result = manager.process(
                frame,
                frame_id=frame_number,
                source_timestamp=(
                    timestamp_seconds
                ),
            )

            for recognition in result.recognitions:
                print(
                    f"\n"
                    f"{format_timestamp(timestamp_seconds)} | "
                    f"Track {recognition.track_id} | "
                    f"{recognition.vehicle_type} | "
                    f"Plate detected: "
                    f"{recognition.plate_detected} | "
                    f"OCR: "
                    f"{recognition.recognized_text or '<NONE>'} | "
                    f"Valid: "
                    f"{recognition.valid_plate} | "
                    f"Attempt: "
                    f"{recognition.recognition_attempts}"
                )

                recognition_rows.append(
                    recognition.to_dict()
                )

            if (
                frame_number
                % SAVE_FRAME_INTERVAL
                == 0
            ):
                annotated = manager.draw_result(
                    frame,
                    result,
                )

                output_path = (
                    OUTPUT_DIRECTORY
                    / (
                        f"frame_"
                        f"{frame_number:06d}.jpg"
                    )
                )

                cv2.imwrite(
                    str(output_path),
                    annotated,
                )

            progress = (
                frame_number
                / max(maximum_frames, 1)
                * 100.0
            )

            print(
                f"\rProgress: {progress:6.2f}% | "
                f"Time: "
                f"{format_timestamp(timestamp_seconds)} | "
                f"Tracks: "
                f"{result.tracked_vehicle_count} | "
                f"Frame processing: "
                f"{result.total_processing_time_ms:.1f} ms",
                end="",
                flush=True,
            )

        manager.finalize()

        elapsed_seconds = (
            time.perf_counter()
            - test_started_at
        )

        track_states = sorted(
            manager.get_all_track_states(),
            key=lambda item: item.track_id,
        )

        print("\n\n" + "=" * 72)
        print("FINAL TRACK RECOGNITION STATES")
        print("=" * 72)

        for state in track_states:
            print(
                f"Track {state.track_id:4d} | "
                f"{state.vehicle_type:10s} | "
                f"Attempts: {state.attempts:2d} | "
                f"Text: "
                f"{state.best_text or '<NONE>':12s} | "
                f"Valid: {state.valid_plate} | "
                f"OCR confidence: "
                f"{state.best_ocr_confidence:.3f}"
            )

        if recognition_rows:
            fieldnames = list(
                recognition_rows[0].keys()
            )

            with OUTPUT_CSV_PATH.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=fieldnames,
                )

                writer.writeheader()
                writer.writerows(
                    recognition_rows
                )

        print("\n" + "=" * 72)
        print("TEST SUMMARY")
        print("=" * 72)
        print(
            f"Frames processed: {frame_number}"
        )
        print(
            f"Elapsed time: "
            f"{elapsed_seconds:.2f} seconds"
        )
        print(
            f"Average processing speed: "
            f"{frame_number / max(elapsed_seconds, 0.001):.2f} FPS"
        )
        print(
            f"Track states: "
            f"{len(track_states)}"
        )
        print(
            f"Valid recognitions: "
            f"{len(manager.get_valid_recognitions())}"
        )
        print(
            f"Output directory: "
            f"{OUTPUT_DIRECTORY}"
        )
        print(
            f"Manager status: "
            f"{manager.status()}"
        )

        print(
            "\nRecognition Manager test completed."
        )

    finally:
        capture.release()
        manager.shutdown()


if __name__ == "__main__":
    main()