from __future__ import annotations

import csv
from pathlib import Path

import cv2

from app.recognition.ocr_engine import OCREngine


BACKEND_DIRECTORY = Path(__file__).resolve().parents[1]

INPUT_DIRECTORY = (
    BACKEND_DIRECTORY
    / "outputs"
    / "plate_detection"
)

OUTPUT_DIRECTORY = (
    BACKEND_DIRECTORY
    / "outputs"
    / "ocr_test"
)

OUTPUT_CSV_PATH = (
    OUTPUT_DIRECTORY
    / "ocr_results.csv"
)

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}


def main() -> None:
    if not INPUT_DIRECTORY.is_dir():
        raise FileNotFoundError(
            "Plate-detection output directory was not found:\n"
            f"{INPUT_DIRECTORY}"
        )

    image_paths = sorted(
        path
        for path in INPUT_DIRECTORY.iterdir()
        if (
            path.is_file()
            and path.suffix.lower()
            in SUPPORTED_EXTENSIONS
            and path.name.lower().startswith("plate_")
        )
    )

    if not image_paths:
        raise RuntimeError(
            "No plate crop images were found in:\n"
            f"{INPUT_DIRECTORY}"
        )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    engine = OCREngine(
        gpu=False,
        minimum_confidence=0.10,
        minimum_text_length=3,
        maximum_text_length=15,
        target_height=96,
    )

    rows: list[dict] = []

    try:
        print("=" * 72)
        print("OCR ENGINE TEST")
        print("=" * 72)
        print(
            f"Input directory: {INPUT_DIRECTORY}"
        )
        print(
            f"Plate crops found: {len(image_paths)}"
        )
        print("=" * 72)

        print("\nLoading EasyOCR...")
        engine.initialize()

        print("OCR model loaded.\n")

        for index, image_path in enumerate(
            image_paths,
            start=1,
        ):
            image = cv2.imread(
                str(image_path)
            )

            if image is None:
                print(
                    f"{index:03d} | Could not read: "
                    f"{image_path.name}"
                )
                continue

            result = engine.recognize_image(
                image
            )

            display_text = (
                result.text
                if result.text
                else "<NO TEXT>"
            )

            print(
                f"{index:03d} | "
                f"{image_path.name} | "
                f"Text: {display_text} | "
                f"Confidence: "
                f"{result.confidence:.3f} | "
                f"Variant: "
                f"{result.preprocessing} | "
                f"Time: "
                f"{result.processing_time_ms:.1f} ms"
            )

            rows.append(
                {
                    "image": image_path.name,
                    "text": result.text,
                    "raw_text": result.raw_text,
                    "confidence": round(
                        result.confidence,
                        4,
                    ),
                    "preprocessing": (
                        result.preprocessing
                    ),
                    "candidate_count": (
                        result.candidate_count
                    ),
                    "processing_time_ms": round(
                        result.processing_time_ms,
                        2,
                    ),
                    "success": result.success,
                }
            )

        with OUTPUT_CSV_PATH.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "image",
                    "text",
                    "raw_text",
                    "confidence",
                    "preprocessing",
                    "candidate_count",
                    "processing_time_ms",
                    "success",
                ],
            )

            writer.writeheader()
            writer.writerows(rows)

        successful_reads = sum(
            1
            for row in rows
            if row["success"]
        )

        print("\n" + "=" * 72)
        print("OCR TEST SUMMARY")
        print("=" * 72)
        print(
            f"Images processed: {len(rows)}"
        )
        print(
            f"Images with OCR text: "
            f"{successful_reads}"
        )
        print(
            f"Images without OCR text: "
            f"{len(rows) - successful_reads}"
        )
        print(
            f"CSV output: {OUTPUT_CSV_PATH}"
        )
        print(
            f"Engine status: {engine.status()}"
        )
        print("\nOCR engine test completed.")

    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()