from __future__ import annotations

from app.recognition.recognition_manager import RecognitionManager


def main() -> None:
    manager = RecognitionManager()
    status = manager.status()

    assert status["maximum_attempts_per_track"] == 30
    assert status["maximum_plate_search_attempts"] == 120
    assert status["maximum_ocr_history_per_track"] == 60
    assert status["exact_vote_margin"] == 0.18
    assert status["minimum_vehicle_area"] == 8000

    print(
        "Phase 1 RecognitionManager configuration test passed."
    )


if __name__ == "__main__":
    main()
