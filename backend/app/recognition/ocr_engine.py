from __future__ import annotations

import re
import threading
import time
from typing import Any

import numpy as np
import torch

from app.recognition.ocr_result import OCRCandidate, OCRResult
from app.recognition.plate_cropper import PlateCropper, plate_cropper
from app.recognition.plate_result import PlateDetection


PLATE_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


class OCREngine:
    """
    Conservative EasyOCR recognizer for Indian ANPR crops.

    It reads several minimally altered variants, keeps every useful
    candidate, and avoids stopping on short English-looking words.
    """

    def __init__(
        self,
        *,
        languages: tuple[str, ...] = ("en",),
        gpu: bool | None = None,
        minimum_confidence: float = 0.06,
        minimum_text_length: int = 3,
        maximum_text_length: int = 15,
        early_stop_confidence: float = 0.94,
        early_stop_minimum_length: int = 8,
        minimum_candidate_area: int = 12,
        cropper: PlateCropper | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._languages = list(languages)
        self._gpu = torch.cuda.is_available() if gpu is None else bool(gpu)
        self._minimum_confidence = float(minimum_confidence)
        self._minimum_text_length = int(minimum_text_length)
        self._maximum_text_length = int(maximum_text_length)
        self._early_stop_confidence = float(early_stop_confidence)
        self._early_stop_minimum_length = int(early_stop_minimum_length)
        self._minimum_candidate_area = int(minimum_candidate_area)
        self._cropper = cropper or plate_cropper
        self._reader: Any | None = None
        self._loaded = False
        self._total_images_processed = 0
        self._total_successful_reads = 0
        self._total_candidates_created = 0
        self._total_early_stops = 0
        self._last_processing_time_ms = 0.0
        self._last_variant_count = 0
        self._last_error: str | None = None

    def initialize(self) -> None:
        with self._lock:
            if self._loaded and self._reader is not None:
                return
            import bidi
            from bidi.algorithm import get_display
            if not hasattr(bidi, "get_display"):
                bidi.get_display = get_display
            import easyocr
            self._reader = easyocr.Reader(
                self._languages,
                gpu=self._gpu,
                verbose=False,
            )
            self._loaded = True
            self._last_error = None

    def shutdown(self) -> None:
        with self._lock:
            self._reader = None
            self._loaded = False

    def recognize_plate(self, plate: PlateDetection) -> OCRResult:
        return self.recognize_image(
            plate.plate_crop,
            track_id=plate.track_id,
            frame_id=plate.frame_id,
            source_timestamp=plate.source_timestamp,
        )

    def recognize_image(
        self,
        image: np.ndarray,
        *,
        track_id: int | None = None,
        frame_id: int | None = None,
        source_timestamp: float | None = None,
    ) -> OCRResult:
        self._validate_image(image)
        if not self._loaded or self._reader is None:
            self.initialize()

        started = time.perf_counter()
        candidates: list[OCRCandidate] = []
        variants = self.create_preprocessing_variants(image)

        for name, variant in variants:
            candidates.extend(self._read_variant(name, variant))

        candidates = self._deduplicate(candidates)
        best = self._select_best(candidates)
        elapsed = (time.perf_counter() - started) * 1000.0

        self._total_images_processed += 1
        self._total_candidates_created += len(candidates)
        self._last_variant_count = len(variants)
        self._last_processing_time_ms = elapsed

        success = best is not None
        if success:
            self._total_successful_reads += 1

        return OCRResult(
            track_id=track_id,
            frame_id=frame_id,
            source_timestamp=source_timestamp,
            text=best.cleaned_text if best else "",
            raw_text=best.raw_text if best else "",
            confidence=best.confidence if best else 0.0,
            preprocessing=best.preprocessing if best else "",
            candidates=tuple(candidates),
            processing_time_ms=elapsed,
            success=success,
        )

    def create_preprocessing_variants(
        self,
        image: np.ndarray,
    ) -> list[tuple[str, np.ndarray]]:
        return self._cropper.create_ocr_variants(image)

    def _read_variant(
        self,
        name: str,
        image: np.ndarray,
    ) -> list[OCRCandidate]:
        # Two complementary decoder passes. Beam search is particularly
        # useful for tightly spaced registration characters.
        outputs = []
        for decoder in ("beamsearch", "greedy"):
            raw = self._reader.readtext(
                image,
                detail=1,
                paragraph=False,
                allowlist=PLATE_ALLOWLIST,
                decoder=decoder,
                beamWidth=10,
                text_threshold=0.25,
                low_text=0.15,
                link_threshold=0.15,
                canvas_size=2560,
                mag_ratio=1.5,
                contrast_ths=0.05,
                adjust_contrast=0.7,
                width_ths=1.2,
                height_ths=1.2,
                add_margin=0.03,
                batch_size=1,
                workers=0,
            )
            outputs.extend((decoder, item) for item in raw)

        result: list[OCRCandidate] = []
        for decoder, item in outputs:
            if len(item) < 3:
                continue
            box, raw_text, confidence = item
            confidence = float(confidence)
            cleaned = self.clean_text(raw_text)
            if not cleaned:
                continue
            if not (
                self._minimum_text_length
                <= len(cleaned)
                <= self._maximum_text_length
            ):
                continue
            if confidence < self._minimum_confidence:
                continue
            try:
                points = np.asarray(box, dtype=np.float32)
                area = float(
                    (points[:, 0].max() - points[:, 0].min())
                    * (points[:, 1].max() - points[:, 1].min())
                )
            except Exception:
                area = self._minimum_candidate_area
            if area < self._minimum_candidate_area:
                continue
            result.append(
                OCRCandidate(
                    raw_text=str(raw_text),
                    cleaned_text=cleaned,
                    confidence=confidence,
                    preprocessing=f"{name}:{decoder}",
                )
            )
        return result

    @staticmethod
    def clean_text(text: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", str(text or "").upper())

    @staticmethod
    def _plate_likeness(text: str) -> float:
        if not text:
            return 0.0
        has_alpha = any(c.isalpha() for c in text)
        has_digit = any(c.isdigit() for c in text)
        score = 0.0
        if has_alpha and has_digit:
            score += 0.55
        if 8 <= len(text) <= 11:
            score += 0.30
        elif 6 <= len(text) <= 13:
            score += 0.10
        if len(text) >= 2 and text[:2].isalpha():
            score += 0.15
        return min(score, 1.0)

    def _select_best(
        self,
        candidates: list[OCRCandidate],
    ) -> OCRCandidate | None:
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda c: (
                0.60 * c.confidence
                + 0.40 * self._plate_likeness(c.cleaned_text)
            ),
        )

    @staticmethod
    def _deduplicate(
        candidates: list[OCRCandidate],
    ) -> list[OCRCandidate]:
        best: dict[str, OCRCandidate] = {}
        for candidate in candidates:
            previous = best.get(candidate.cleaned_text)
            if previous is None or candidate.confidence > previous.confidence:
                best[candidate.cleaned_text] = candidate
        return sorted(
            best.values(),
            key=lambda c: c.confidence,
            reverse=True,
        )

    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy array.")
        if image.size == 0:
            raise ValueError("image cannot be empty.")
        if image.ndim not in {2, 3}:
            raise ValueError("image must be grayscale or colour.")

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._loaded,
            "backend": "easyocr",
            "languages": self._languages,
            "gpu": self._gpu,
            "allowlist": PLATE_ALLOWLIST,
            "minimum_confidence": self._minimum_confidence,
            "minimum_text_length": self._minimum_text_length,
            "maximum_text_length": self._maximum_text_length,
            "early_stop_confidence": self._early_stop_confidence,
            "early_stop_minimum_length": self._early_stop_minimum_length,
            "minimum_candidate_area": self._minimum_candidate_area,
            "total_images_processed": self._total_images_processed,
            "total_successful_reads": self._total_successful_reads,
            "total_candidates_created": self._total_candidates_created,
            "total_early_stops": self._total_early_stops,
            "last_processing_time_ms": round(
                self._last_processing_time_ms,
                2,
            ),
            "last_variant_count": self._last_variant_count,
            "last_error": self._last_error,
            "cropper": self._cropper.status(),
        }


ocr_engine = OCREngine()
