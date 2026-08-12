from __future__ import annotations

from pathlib import Path

import cv2

from app.detection.vehicle_tracker import (
    VehicleTracker,
)
from app.recognition.plate_detector import (
    PlateDetector,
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
    / "plate_detection"
)

MAX_PLATES_TO_SAVE = 25

# Plate detection is expensive. Run it every fifth frame.
PLATE_DETECTION_INTERVAL = 5

# Avoid very small/far vehicles during this first test.
MINIMUM_VEHICLE_AREA_FOR_PLATE = 20_000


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
            f"Could not open: {VIDEO_PATH}"
        )

    fps = float(
        capture.get(cv2.CAP_PROP_FPS)
    )

    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    tracker = VehicleTracker(
        confidence_threshold=0.25,
        image_size=640,
        minimum_box_area=400,
        track_exit_timeout_frames=50,
    )

    plate_detector = PlateDetector(
        confidence_threshold=0.25,
        image_size=640,
        minimum_plate_area=80,
    )

    saved_plate_count = 0
    frame_number = 0

    try:
        print("Loading vehicle tracker...")
        tracker.initialize()

        print("Loading number-plate detector...")
        plate_detector.initialize()

        print("\nScanning video for plates...\n")

        while True:
            success, frame = capture.read()

            if not success or frame is None:
                break

            frame_number += 1
            timestamp_seconds = (
                frame_number / fps
                if fps > 0
                else 0.0
            )

            tracking_result = tracker.track(
                frame,
                frame_id=frame_number,
                source_timestamp=(
                    timestamp_seconds
                ),
            )

            if (
                frame_number
                % PLATE_DETECTION_INTERVAL
                != 0
            ):
                continue

            eligible_vehicles = [
                vehicle
                for vehicle
                in tracking_result.vehicles
                if vehicle.area
                >= MINIMUM_VEHICLE_AREA_FOR_PLATE
            ]

            if not eligible_vehicles:
                continue

            plate_results = (
                plate_detector.detect_for_tracks(
                    frame,
                    eligible_vehicles,
                )
            )

            annotated = tracker.draw_tracks(
                frame,
                tracking_result,
            )

            annotated = (
                plate_detector.draw_plate_results(
                    annotated,
                    plate_results,
                    copy_frame=False,
                )
            )

            frame_has_plate = False

            for track_result in plate_results:
                for plate_index, plate in enumerate(
                    track_result.plates,
                    start=1,
                ):
                    frame_has_plate = True
                    saved_plate_count += 1

                    timestamp_text = (
                        VehicleTracker.format_timestamp(
                            plate.source_timestamp
                        ).replace(":", "-")
                    )

                    crop_path = (
                        OUTPUT_DIRECTORY
                        / (
                            f"plate_{saved_plate_count:04d}_"
                            f"track_{plate.track_id}_"
                            f"{timestamp_text}_"
                            f"{plate_index}.jpg"
                        )
                    )

                    cv2.imwrite(
                        str(crop_path),
                        plate.plate_crop,
                    )

                    print(
                        f"Plate {saved_plate_count:03d} | "
                        f"Track {plate.track_id} | "
                        f"{plate.vehicle_type} | "
                        f"Time "
                        f"{VehicleTracker.format_timestamp(plate.source_timestamp)} | "
                        f"Confidence "
                        f"{plate.confidence:.2f} | "
                        f"Saved: {crop_path.name}"
                    )

            if frame_has_plate:
                frame_path = (
                    OUTPUT_DIRECTORY
                    / (
                        f"frame_{frame_number:06d}.jpg"
                    )
                )

                cv2.imwrite(
                    str(frame_path),
                    annotated,
                )

            progress = (
                frame_number
                / max(total_frames, 1)
                * 100
            )

            print(
                f"\rProgress: {progress:6.2f}% | "
                f"Frame: {frame_number} | "
                f"Vehicles: "
                f"{tracking_result.active_vehicle_count} | "
                f"Plates saved: {saved_plate_count}",
                end="",
                flush=True,
            )

            if (
                saved_plate_count
                >= MAX_PLATES_TO_SAVE
            ):
                break

        print("\n\nPlate detection test completed.")
        print(
            f"Plate crops saved: "
            f"{saved_plate_count}"
        )
        print(
            f"Output directory: "
            f"{OUTPUT_DIRECTORY}"
        )
        print(
            f"Plate detector status: "
            f"{plate_detector.status()}"
        )

    finally:
        capture.release()
        plate_detector.shutdown()
        tracker.shutdown()


if __name__ == "__main__":
    main()