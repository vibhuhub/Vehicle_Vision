from __future__ import annotations

from pathlib import Path

import cv2

from app.recognition.ensemble_ocr import ensemble_ocr


def main() -> None:
    folder = Path("outputs/recognition_attempts")
    images = sorted(folder.rglob("*.jpg"))

    if not images:
        raise FileNotFoundError(
            "No saved plate crops were found in outputs/recognition_attempts."
        )

    ensemble_ocr.initialize()

    successful = 0
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        result = ensemble_ocr.recognize_image(image)
        print(
            image_path.name,
            "| EasyOCR:", result.easyocr.text or "<NONE>",
            "| PARSeq:", result.parseq.text or "<NONE>",
            "| Final:", result.final_text or "<NONE>",
            "| confidence:", round(result.combined_confidence, 3),
        )
        if result.success:
            successful += 1

    print("Images tested:", len(images))
    print("Valid final plates:", successful)
    print("Final OCR crop audit completed.")


if __name__ == "__main__":
    main()
