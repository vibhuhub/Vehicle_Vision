from __future__ import annotations

import time
from difflib import SequenceMatcher
from typing import Any

from app.recognition.ensemble_ocr_result import (
    EnsembleOCRResult,
    RecognizerResult,
)
from app.recognition.ocr_engine import OCREngine, ocr_engine
from app.recognition.parseq_engine import PARSeqEngine, parseq_engine
from app.recognition.plate_validator import (
    PlateValidator,
    plate_validator,
)


class EnsembleOCREngine:
    """
    Validator-first EasyOCR + PARSeq fusion.

    A high-confidence English word is never preferred over a lower-
    confidence candidate that matches an Indian registration format.
    """

    def __init__(
        self,
        *,
        easyocr_engine: OCREngine | None = None,
        parseq_recognizer: PARSeqEngine | None = None,
        validator: PlateValidator | None = None,
        minimum_similarity: float = 0.68,
        acceptance_confidence: float = 0.52,
    ) -> None:
        self._easyocr = easyocr_engine or ocr_engine
        self._parseq = parseq_recognizer or parseq_engine
        self._validator = validator or plate_validator
        self._minimum_similarity = float(minimum_similarity)
        self._acceptance_confidence = float(acceptance_confidence)
        self._initialized = False
        self._total_processed = 0
        self._total_successful = 0
        self._last_error: str | None = None

    def initialize(self) -> None:
        if self._initialized:
            return
        self._easyocr.initialize()
        self._parseq.initialize()
        self._initialized = True

    def shutdown(self) -> None:
        self._easyocr.shutdown()
        self._parseq.shutdown()
        self._initialized = False

    def recognize_plate(self, plate: Any) -> EnsembleOCRResult:
        return self.recognize_image(
            plate.plate_crop,
            track_id=getattr(plate, "track_id", None),
            frame_id=getattr(plate, "frame_id", None),
            source_timestamp=getattr(plate, "source_timestamp", None),
        )

    def recognize_image(
        self,
        image,
        *,
        track_id: int | None = None,
        frame_id: int | None = None,
        source_timestamp: float | None = None,
    ) -> EnsembleOCRResult:
        if not self._initialized:
            self.initialize()
        started = time.perf_counter()

        easy_raw = self._easyocr.recognize_image(
            image,
            track_id=track_id,
            frame_id=frame_id,
            source_timestamp=source_timestamp,
        )
        parseq_raw = self._parseq.recognize_image(image)

        easy = RecognizerResult(
            engine="easyocr",
            text=easy_raw.text,
            raw_text=easy_raw.raw_text,
            confidence=easy_raw.confidence,
            success=easy_raw.success,
            processing_time_ms=easy_raw.processing_time_ms,
        )
        parseq = RecognizerResult(
            engine="parseq",
            text=parseq_raw.text,
            raw_text=parseq_raw.raw_text,
            confidence=parseq_raw.confidence,
            success=parseq_raw.success,
            processing_time_ms=parseq_raw.processing_time_ms,
        )

        pool: list[tuple[str, float, str]] = []
        for candidate in easy_raw.candidates:
            pool.append(
                (
                    candidate.cleaned_text,
                    candidate.confidence,
                    "easyocr",
                )
            )
        for candidate in getattr(parseq_raw, "candidates", ()):
            pool.append(
                (
                    candidate.text,
                    candidate.confidence,
                    "parseq",
                )
            )

        # Add the selected outputs in case an older engine returns no list.
        if easy.text:
            pool.append((easy.text, easy.confidence, "easyocr"))
        if parseq.text:
            pool.append((parseq.text, parseq.confidence, "parseq"))

        validated = []
        for text, confidence, engine in pool:
            validation = self._validator.validate_text(
                text,
                ocr_confidence=confidence,
            )
            if validation.valid:
                validated.append(
                    (
                        validation.corrected_text,
                        confidence,
                        engine,
                        validation,
                    )
                )

        exact = bool(
            easy.text
            and parseq.text
            and easy.text == parseq.text
        )
        agreement = (
            SequenceMatcher(None, easy.text, parseq.text).ratio()
            if easy.text and parseq.text
            else 0.0
        )

        final_text = ""
        selected_engine = "none"
        valid = False
        validation_reason = None
        selected_confidence = 0.0

        if validated:
            # Group identical corrected registrations and reward support
            # from both recognizers and multiple preprocessing variants.
            groups: dict[str, list[tuple[float, str]]] = {}
            validations = {}
            for text, confidence, engine, validation in validated:
                groups.setdefault(text, []).append((confidence, engine))
                validations[text] = validation

            def score(item):
                text, readings = item
                max_conf = max(value for value, _ in readings)
                engines = {engine for _, engine in readings}
                support = min(len(readings), 4) / 4.0
                dual = 1.0 if len(engines) > 1 else 0.0
                return 0.55 * max_conf + 0.25 * support + 0.20 * dual

            final_text, readings = max(groups.items(), key=score)
            selected_confidence = max(value for value, _ in readings)
            engines = {engine for _, engine in readings}
            selected_engine = (
                "easyocr+parseq"
                if len(engines) > 1
                else next(iter(engines))
            )
            combined = score((final_text, readings))
            valid = combined >= self._acceptance_confidence
            validation_reason = validations[final_text].rejection_reason
        else:
            combined = (
                0.35 * easy.confidence
                + 0.40 * parseq.confidence
                + 0.25 * agreement
            )

        if not valid:
            final_text = ""

        elapsed = (time.perf_counter() - started) * 1000.0
        self._total_processed += 1
        if valid:
            self._total_successful += 1

        return EnsembleOCRResult(
            easyocr=easy,
            parseq=parseq,
            final_text=final_text,
            selected_engine=selected_engine,
            agreement_score=agreement,
            combined_confidence=max(combined, selected_confidence),
            exact_agreement=exact,
            valid=valid,
            validation_reason=validation_reason,
            processing_time_ms=elapsed,
        )

    def status(self) -> dict[str, Any]:
        return {
            "initialized": self._initialized,
            "total_processed": self._total_processed,
            "total_successful": self._total_successful,
            "minimum_similarity": self._minimum_similarity,
            "acceptance_confidence": self._acceptance_confidence,
            "last_error": self._last_error,
            "easyocr": self._easyocr.status(),
            "parseq": self._parseq.status(),
        }


ensemble_ocr = EnsembleOCREngine()
