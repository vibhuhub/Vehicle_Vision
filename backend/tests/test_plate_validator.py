from __future__ import annotations

import csv
from pathlib import Path

from app.recognition.plate_validator import PlateValidator


BACKEND_DIRECTORY = Path(__file__).resolve().parents[1]

OCR_CSV_PATH = (
    BACKEND_DIRECTORY
    / "outputs"
    / "ocr_test"
    / "ocr_results.csv"
)

OUTPUT_CSV_PATH = (
    BACKEND_DIRECTORY
    / "outputs"
    / "ocr_test"
    / "validated_ocr_results.csv"
)


def main() -> None:
    validator = PlateValidator(
        minimum_length=8,
        maximum_length=11,
        minimum_ocr_confidence=0.20,
    )

    manual_tests = [
        ("KL07AB1234", 0.95),
        ("KL07ABI234", 0.90),
        ("TN38CD5678", 0.88),
        ("KA01M1234", 0.82),
        ("22BH1234AA", 0.91),
        ("22026", 0.75),
        ("122022026", 0.50),
        ("E16", 0.74),
        ("L0Z6", 0.71),
        ("1740COZB", 0.28),
    ]

    print("=" * 72)
    print("MANUAL PLATE VALIDATION TEST")
    print("=" * 72)

    for text, confidence in manual_tests:
        result = validator.validate_text(
            text,
            ocr_confidence=confidence,
        )

        print(
            f"{text:15s} | "
            f"Corrected: {result.corrected_text:15s} | "
            f"Valid: {str(result.valid):5s} | "
            f"Pattern: {result.pattern_name or '-':18s} | "
            f"Reason: {result.rejection_reason or '-'}"
        )

    if not OCR_CSV_PATH.is_file():
        print(
            "\nOCR CSV not found. "
            "Manual validation test completed only."
        )
        return

    print("\n" + "=" * 72)
    print("VALIDATING OCR TEST RESULTS")
    print("=" * 72)

    rows: list[dict] = []

    with OCR_CSV_PATH.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            text = row.get("text", "")

            try:
                confidence = float(
                    row.get("confidence", 0.0)
                )
            except ValueError:
                confidence = 0.0

            result = validator.validate_text(
                text,
                ocr_confidence=confidence,
            )

            output_row = {
                **row,
                "corrected_text": (
                    result.corrected_text
                ),
                "valid_plate": result.valid,
                "plate_pattern": (
                    result.pattern_name or ""
                ),
                "rejection_reason": (
                    result.rejection_reason or ""
                ),
            }

            rows.append(output_row)

            print(
                f"{row.get('image', '')} | "
                f"OCR: {text or '<NO TEXT>'} | "
                f"Corrected: "
                f"{result.corrected_text or '<EMPTY>'} | "
                f"Valid: {result.valid} | "
                f"Reason: "
                f"{result.rejection_reason or '-'}"
            )

    fieldnames = list(rows[0].keys()) if rows else []

    if rows:
        with OUTPUT_CSV_PATH.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            writer.writerows(rows)

    valid_count = sum(
        1
        for row in rows
        if str(row["valid_plate"]).lower() == "true"
    )

    print("\n" + "=" * 72)
    print("VALIDATION SUMMARY")
    print("=" * 72)
    print(f"Rows processed: {len(rows)}")
    print(f"Valid plates: {valid_count}")
    print(
        f"Rejected results: "
        f"{len(rows) - valid_count}"
    )
    print(f"Output CSV: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()