from __future__ import annotations

import cv2
import numpy as np

from app.recognition.image_quality import image_quality_analyzer
from app.recognition.plate_color_classifier import plate_color_classifier


def make_plate(background_bgr: tuple[int, int, int]) -> np.ndarray:
    image = np.full((80, 240, 3), background_bgr, dtype=np.uint8)
    cv2.rectangle(image, (3, 3), (236, 76), (15, 15, 15), 2)
    cv2.putText(
        image,
        "TN12AB1234",
        (18, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    return image


def main() -> None:
    white = make_plate((235, 235, 235))
    green = make_plate((40, 150, 40))
    yellow = make_plate((20, 210, 230))

    quality = image_quality_analyzer.analyze(white)
    assert quality.width == 240
    assert quality.height == 80

    white_result = plate_color_classifier.classify(white)
    green_result = plate_color_classifier.classify(green)
    yellow_result = plate_color_classifier.classify(yellow)

    print("White:", white_result.to_dict())
    print("Green:", green_result.to_dict())
    print("Yellow:", yellow_result.to_dict())

    assert white_result.plate_color == "WHITE"
    assert green_result.plate_color == "GREEN"
    assert green_result.power_type in {"EV", "LIKELY_EV"}
    assert yellow_result.plate_color == "YELLOW"

    print("Recognition v2 Phase 1 test passed.")


if __name__ == "__main__":
    main()
