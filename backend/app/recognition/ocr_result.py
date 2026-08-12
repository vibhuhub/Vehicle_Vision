from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class OCRCandidate:
    """
    One OCR candidate returned from one preprocessing variant.
    """

    raw_text: str
    cleaned_text: str
    confidence: float
    preprocessing: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OCRResult:
    """
    Complete OCR result for one detected plate crop.
    """

    track_id: int | None
    frame_id: int | None
    source_timestamp: float | None

    text: str
    raw_text: str
    confidence: float

    preprocessing: str
    candidates: tuple[OCRCandidate, ...]

    processing_time_ms: float
    success: bool

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "frame_id": self.frame_id,
            "source_timestamp": self.source_timestamp,
            "text": self.text,
            "raw_text": self.raw_text,
            "confidence": round(self.confidence, 4),
            "preprocessing": self.preprocessing,
            "candidate_count": self.candidate_count,
            "candidates": [
                candidate.to_dict()
                for candidate in self.candidates
            ],
            "processing_time_ms": round(
                self.processing_time_ms,
                2,
            ),
            "success": self.success,
        }