from __future__ import annotations

from app.recognition.recognition_manager import RecognitionManager


def main() -> None:
    manager = RecognitionManager(
        save_attempt_crops=False,
        completion_ocr_confidence=0.65,
    )
    status = manager.status()
    assert "ensemble_ocr" in status
    assert "ocr_engine" in status
    assert status["completion_minimum_best_ocr_confidence"] == 0.65
    print("Recognition v2 Phase 2 integration test passed.")


if __name__ == "__main__":
    main()
