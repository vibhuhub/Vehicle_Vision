from __future__ import annotations

from app.recognition.recognition_manager import RecognitionManager


def main() -> None:
    manager = RecognitionManager()

    status = manager.status()

    assert status["maximum_attempts_per_track"] == 30
    assert status["maximum_plate_search_attempts"] == 120
    assert status["minimum_retry_seconds"] == 0.20
    assert status["minimum_vehicle_area"] == 8000
    assert status["single_reading_completion_confidence"] == 0.92

    print("Live RecognitionManager configuration test passed.")


if __name__ == "__main__":
    main()
