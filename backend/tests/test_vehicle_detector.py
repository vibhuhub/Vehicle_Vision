from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2

from app.detection.vehicle_detector import VehicleDetector


BACKEND_DIRECTORY = Path(__file__).resolve().parents[1]

VIDEO_PATH = (
    BACKEND_DIRECTORY
    / "inputs"
    / "tvideo.mp4"
)

OUTPUT_DIRECTORY = (
    BACKEND_DIRECTORY
    / "outputs"
    / "vehicle_timeline"
)

# Analyze one frame every second.
SAMPLE_INTERVAL_SECONDS = 1.0

# Save annotated images only when vehicles are detected.
SAVE_DETECTION_IMAGES = True


def format_time(seconds: float) -> str:
    total_seconds = max(0, int(seconds))

    minutes = total_seconds // 60
    remaining_seconds = total_seconds % 60

    return f"{minutes:02d}:{remaining_seconds:02d}"


def describe_detections(result) -> str:
    counts = Counter(
        detection.class_name
        for detection in result.detections
    )

    if not counts:
        return "No vehicle"

    parts = []

    for vehicle_type in (
        "car",
        "motorcycle",
        "bus",
        "truck",
    ):
        count = counts.get(vehicle_type, 0)

        if count == 0:
            continue

        display_name = vehicle_type.capitalize()

        if count == 1:
            parts.append(display_name)
        else:
            parts.append(
                f"{count} {display_name}s"
            )

    return ", ".join(parts)


def main() -> None:
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    capture = cv2.VideoCapture(str(VIDEO_PATH))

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

    if fps <= 0:
        capture.release()
        raise RuntimeError(
            "The video FPS could not be read."
        )

    duration_seconds = total_frames / fps
    sample_step_frames = max(
        1,
        int(round(fps * SAMPLE_INTERVAL_SECONDS)),
    )

    detector = VehicleDetector(
        confidence_threshold=0.30,
        image_size=640,
        minimum_box_area=400,
    )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("VEHICLE DETECTION TIMELINE TEST")
    print("=" * 70)
    print(f"Video: {VIDEO_PATH.name}")
    print(f"Resolution: "
          f"{int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"FPS: {fps:.2f}")
    print(f"Frames: {total_frames}")
    print(
        f"Duration: {format_time(duration_seconds)}"
    )
    print(
        f"Sampling: every {SAMPLE_INTERVAL_SECONDS:.1f} second"
    )
    print("=" * 70)

    total_sampled_frames = 0
    total_vehicle_detections = 0
    timeline_events = []

    previous_description: str | None = None

    try:
        print("\nLoading vehicle model...")
        detector.initialize()

        # Warm up using the first valid frame.
        success, warmup_frame = capture.read()

        if not success:
            raise RuntimeError(
                "Could not read the first video frame."
            )

        print("Warming up model...")
        detector.detect(
            warmup_frame,
            frame_id=1,
        )

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            0,
        )

        print("\nScanning video...\n")

        frame_number = 0

        while frame_number < total_frames:
            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number,
            )

            success, frame = capture.read()

            if not success or frame is None:
                break

            timestamp_seconds = frame_number / fps

            result = detector.detect(
                frame,
                frame_id=frame_number,
            )

            total_sampled_frames += 1
            total_vehicle_detections += (
                result.vehicle_count
            )

            description = describe_detections(
                result
            )

            # Print only when the scene's vehicle result changes.
            if description != previous_description:
                timestamp_text = format_time(
                    timestamp_seconds
                )

                print(
                    f"{timestamp_text} — {description}"
                )

                timeline_events.append(
                    {
                        "time": timestamp_text,
                        "seconds": round(
                            timestamp_seconds,
                            2,
                        ),
                        "vehicles": description,
                        "count": result.vehicle_count,
                    }
                )

                previous_description = description

            if (
                SAVE_DETECTION_IMAGES
                and result.vehicle_count > 0
            ):
                annotated = (
                    detector.draw_detections(
                        frame,
                        result,
                    )
                )

                image_name = (
                    f"frame_{frame_number:06d}_"
                    f"{format_time(timestamp_seconds).replace(':', '-')}"
                    f".jpg"
                )

                cv2.imwrite(
                    str(
                        OUTPUT_DIRECTORY
                        / image_name
                    ),
                    annotated,
                )

            progress = (
                frame_number
                / max(total_frames, 1)
                * 100.0
            )

            print(
                f"\rProgress: {progress:6.2f}% | "
                f"Time: {format_time(timestamp_seconds)} | "
                f"Vehicles: {result.vehicle_count}",
                end="",
                flush=True,
            )

            frame_number += sample_step_frames

        print("\n\n" + "=" * 70)
        print("TIMELINE SUMMARY")
        print("=" * 70)

        if not timeline_events:
            print("No timeline events were produced.")
        else:
            for event in timeline_events:
                print(
                    f"{event['time']} — "
                    f"{event['vehicles']}"
                )

        print("\n" + "=" * 70)
        print("TEST STATISTICS")
        print("=" * 70)
        print(
            f"Sampled frames: "
            f"{total_sampled_frames}"
        )
        print(
            f"Total detections across samples: "
            f"{total_vehicle_detections}"
        )
        print(
            f"Timeline changes: "
            f"{len(timeline_events)}"
        )
        print(
            f"Annotated images: "
            f"{OUTPUT_DIRECTORY}"
        )
        print(
            f"Last inference time: "
            f"{detector.status()['last_inference_time_ms']} ms"
        )
        print("\nVehicle timeline test completed.")

    finally:
        capture.release()
        detector.shutdown()


if __name__ == "__main__":
    main()