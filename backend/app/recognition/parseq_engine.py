from __future__ import annotations

import re
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T


@dataclass(frozen=True)
class PARSeqCandidate:
    text: str
    raw_text: str
    confidence: float
    preprocessing: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PARSeqResult:
    text: str
    raw_text: str
    confidence: float
    character_confidences: tuple[float, ...]
    model_name: str
    processing_time_ms: float
    success: bool
    candidates: tuple[PARSeqCandidate, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["confidence"] = round(self.confidence, 4)
        result["processing_time_ms"] = round(
            self.processing_time_ms,
            2,
        )
        return result


class PARSeqEngine:
    """
    Multi-variant PARSeq recognizer with aspect-preserving padding.

    The official model input is 32x128, but the plate is never stretched
    directly to that shape. It is resized with preserved aspect ratio and
    padded, which prevents character-width distortion.
    """

    def __init__(
        self,
        *,
        model_name: str = "parseq",
        device: str | None = None,
        minimum_confidence: float = 0.06,
        minimum_text_length: int = 3,
        maximum_text_length: int = 15,
        trust_repository: bool = True,
        force_reload: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self._model_name = model_name
        self._device = torch.device(
            device
            or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._minimum_confidence = float(minimum_confidence)
        self._minimum_text_length = int(minimum_text_length)
        self._maximum_text_length = int(maximum_text_length)
        self._trust_repository = bool(trust_repository)
        self._force_reload = bool(force_reload)
        self._model: Any | None = None
        self._loaded = False
        self._total_images_processed = 0
        self._total_successful_reads = 0
        self._last_processing_time_ms = 0.0
        self._last_error: str | None = None
        self._to_tensor = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(
                    mean=(0.5, 0.5, 0.5),
                    std=(0.5, 0.5, 0.5),
                ),
            ]
        )

    def initialize(self) -> None:
        with self._lock:
            if self._loaded and self._model is not None:
                return
            self._model = torch.hub.load(
                "baudm/parseq",
                self._model_name,
                pretrained=True,
                trust_repo=self._trust_repository,
                force_reload=self._force_reload,
            ).eval().to(self._device)
            self._loaded = True
            self._last_error = None

    def shutdown(self) -> None:
        self._model = None
        self._loaded = False

    def recognize_plate(self, plate: Any) -> PARSeqResult:
        return self.recognize_image(plate.plate_crop)

    def recognize_image(self, image: np.ndarray) -> PARSeqResult:
        self._validate_image(image)
        if not self._loaded or self._model is None:
            self.initialize()
        started = time.perf_counter()
        candidates: list[PARSeqCandidate] = []

        for name, prepared in self._variants(image):
            tensor = self._to_tensor(
                Image.fromarray(
                    cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)
                )
            ).unsqueeze(0).to(self._device)

            with torch.inference_mode():
                logits = self._model(tensor)
                probabilities = logits.softmax(-1)
                labels, confidences = self._model.tokenizer.decode(
                    probabilities
                )

            raw = str(labels[0]) if labels else ""
            text = self.clean_text(raw)
            char_conf = self._flatten_confidences(confidences)
            confidence = (
                sum(char_conf) / len(char_conf)
                if char_conf else 0.0
            )
            if (
                text
                and self._minimum_text_length
                <= len(text)
                <= self._maximum_text_length
                and confidence >= self._minimum_confidence
            ):
                candidates.append(
                    PARSeqCandidate(
                        text=text,
                        raw_text=raw,
                        confidence=confidence,
                        preprocessing=name,
                    )
                )

        candidates = self._deduplicate(candidates)
        best = self._best(candidates)
        elapsed = (time.perf_counter() - started) * 1000.0
        self._total_images_processed += 1
        if best:
            self._total_successful_reads += 1
        self._last_processing_time_ms = elapsed

        return PARSeqResult(
            text=best.text if best else "",
            raw_text=best.raw_text if best else "",
            confidence=best.confidence if best else 0.0,
            character_confidences=(),
            model_name=self._model_name,
            processing_time_ms=elapsed,
            success=best is not None,
            candidates=tuple(candidates),
        )

    def _variants(
        self,
        image: np.ndarray,
    ) -> list[tuple[str, np.ndarray]]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        sharp = cv2.addWeighted(
            clahe,
            1.5,
            cv2.GaussianBlur(clahe, (0, 0), 1.0),
            -0.5,
            0,
        )
        variants = [
            ("raw", image),
            ("clahe", cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)),
            ("sharp", cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)),
        ]
        return [
            (name, self._letterbox(value))
            for name, value in variants
        ]

    @staticmethod
    def _letterbox(image: np.ndarray) -> np.ndarray:
        target_w, target_h = 128, 32
        h, w = image.shape[:2]
        scale = min(target_w / max(w, 1), target_h / max(h, 1))
        resized = cv2.resize(
            image,
            (
                max(1, int(round(w * scale))),
                max(1, int(round(h * scale))),
            ),
            interpolation=cv2.INTER_CUBIC,
        )
        canvas = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
        y = (target_h - resized.shape[0]) // 2
        x = (target_w - resized.shape[1]) // 2
        canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        return canvas

    @staticmethod
    def clean_text(text: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", str(text or "").upper())

    @staticmethod
    def _flatten_confidences(values: Any) -> tuple[float, ...]:
        try:
            first = values[0]
        except Exception:
            first = values
        if isinstance(first, torch.Tensor):
            data = first.detach().cpu().flatten().tolist()
        elif isinstance(first, np.ndarray):
            data = first.flatten().tolist()
        elif isinstance(first, (list, tuple)):
            data = list(first)
        else:
            data = [first] if first is not None else []
        return tuple(max(0.0, min(float(v), 1.0)) for v in data)

    @staticmethod
    def _deduplicate(
        values: list[PARSeqCandidate],
    ) -> list[PARSeqCandidate]:
        result: dict[str, PARSeqCandidate] = {}
        for value in values:
            previous = result.get(value.text)
            if previous is None or value.confidence > previous.confidence:
                result[value.text] = value
        return list(result.values())

    @staticmethod
    def _plate_likeness(text: str) -> float:
        score = 0.0
        if any(c.isalpha() for c in text) and any(c.isdigit() for c in text):
            score += 0.6
        if 8 <= len(text) <= 11:
            score += 0.3
        if len(text) >= 2 and text[:2].isalpha():
            score += 0.1
        return score

    def _best(
        self,
        values: list[PARSeqCandidate],
    ) -> PARSeqCandidate | None:
        if not values:
            return None
        return max(
            values,
            key=lambda v: (
                0.65 * v.confidence
                + 0.35 * self._plate_likeness(v.text)
            ),
        )

    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("A non-empty NumPy image is required.")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("PARSeq input must be a BGR colour image.")

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._loaded,
            "model_name": self._model_name,
            "device": str(self._device),
            "minimum_confidence": self._minimum_confidence,
            "minimum_text_length": self._minimum_text_length,
            "maximum_text_length": self._maximum_text_length,
            "total_images_processed": self._total_images_processed,
            "total_successful_reads": self._total_successful_reads,
            "last_processing_time_ms": round(
                self._last_processing_time_ms,
                2,
            ),
            "last_error": self._last_error,
        }


parseq_engine = PARSeqEngine()
