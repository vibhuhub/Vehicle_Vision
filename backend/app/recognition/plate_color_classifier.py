from __future__ import annotations

import cv2
import numpy as np

from app.recognition.image_quality import (
    ImageQualityAnalyzer,
    image_quality_analyzer,
)
from app.recognition.plate_color_result import PlateColorResult


class PlateColorClassifier:
    """
    Estimate plate background colour and EV likelihood.

    Blur alone does not invalidate colour classification because dominant
    background colour can remain reliable on a blurred plate. The classifier
    rejects only unusable dimensions, extreme darkness/overexposure, or a
    lack of enough analysable pixels.
    """

    def __init__(
        self,
        *,
        quality_analyzer: ImageQualityAnalyzer | None = None,
        border_crop_ratio: float = 0.10,
        green_ev_threshold: float = 0.42,
        likely_ev_threshold: float = 0.25,
        minimum_analyzable_pixels: int = 80,
    ) -> None:
        self._quality_analyzer = quality_analyzer or image_quality_analyzer
        self._border_crop_ratio = max(0.0, min(float(border_crop_ratio), 0.30))
        self._green_ev_threshold = self._fraction(
            green_ev_threshold,
            "green_ev_threshold",
        )
        self._likely_ev_threshold = self._fraction(
            likely_ev_threshold,
            "likely_ev_threshold",
        )
        self._minimum_analyzable_pixels = max(
            1,
            int(minimum_analyzable_pixels),
        )

    def classify(self, image: np.ndarray) -> PlateColorResult:
        self._validate_image(image)

        quality = self._quality_analyzer.analyze(image)
        height, width = image.shape[:2]

        if width < 20 or height < 8:
            return self._unknown("Plate crop is too small.")

        crop = self._inner_crop(image)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        hue = hsv[:, :, 0]
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]

        # Remove nearly black pixels, because borders and shadows otherwise
        # dominate the histogram. White plate pixels remain included.
        analyzable = value >= 20
        total = int(np.count_nonzero(analyzable))

        if total < self._minimum_analyzable_pixels:
            return self._unknown("Not enough analysable plate pixels.")

        mean_value = float(np.mean(value[analyzable]))
        if mean_value < 25:
            return self._unknown("Plate crop is too dark.")
        if mean_value > 252 and float(np.mean(saturation[analyzable])) < 3:
            # Fully white synthetic images are still valid white plates, so
            # do not reject them only for brightness.
            pass

        green_mask = (
            (hue >= 35)
            & (hue <= 95)
            & (saturation >= 45)
            & (value >= 30)
            & analyzable
        )
        yellow_mask = (
            (hue >= 15)
            & (hue <= 35)
            & (saturation >= 45)
            & (value >= 50)
            & analyzable
        )
        white_mask = (
            (saturation <= 50)
            & (value >= 135)
            & analyzable
        )
        black_mask = (
            (value <= 70)
            & analyzable
        )
        red_mask = (
            ((hue <= 10) | (hue >= 170))
            & (saturation >= 55)
            & (value >= 45)
            & analyzable
        )
        blue_mask = (
            (hue >= 95)
            & (hue <= 135)
            & (saturation >= 45)
            & (value >= 40)
            & analyzable
        )

        ratios = {
            "GREEN": float(np.count_nonzero(green_mask)) / total,
            "YELLOW": float(np.count_nonzero(yellow_mask)) / total,
            "WHITE": float(np.count_nonzero(white_mask)) / total,
            "BLACK": float(np.count_nonzero(black_mask)) / total,
            "RED": float(np.count_nonzero(red_mask)) / total,
            "BLUE": float(np.count_nonzero(blue_mask)) / total,
        }

        plate_color = max(ratios, key=ratios.get)
        color_confidence = float(ratios[plate_color])

        if color_confidence < 0.14:
            plate_color = "UNKNOWN"

        green_ratio = ratios["GREEN"]

        if green_ratio >= self._green_ev_threshold:
            power_type = "EV"
            ev_confidence = min(1.0, 0.65 + green_ratio * 0.35)
        elif green_ratio >= self._likely_ev_threshold:
            power_type = "LIKELY_EV"
            ev_confidence = min(0.79, 0.40 + green_ratio * 0.50)
        elif plate_color in {"WHITE", "YELLOW", "BLACK"}:
            power_type = "NON_EV"
            ev_confidence = max(0.0, 1.0 - green_ratio)
        else:
            power_type = "UNKNOWN"
            ev_confidence = 0.0

        return PlateColorResult(
            plate_color=plate_color,
            color_confidence=color_confidence,
            green_ratio=green_ratio,
            yellow_ratio=ratios["YELLOW"],
            white_ratio=ratios["WHITE"],
            black_ratio=ratios["BLACK"],
            dominant_hue=float(np.median(hue[analyzable])),
            dominant_saturation=float(np.median(saturation[analyzable])),
            dominant_value=float(np.median(value[analyzable])),
            power_type=power_type,
            ev_confidence=ev_confidence,
            success=plate_color != "UNKNOWN",
            rejection_reason=None,
        )

    def _inner_crop(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        margin_x = int(round(width * self._border_crop_ratio))
        margin_y = int(round(height * self._border_crop_ratio))

        x1 = min(margin_x, max(0, width - 1))
        y1 = min(margin_y, max(0, height - 1))
        x2 = max(x1 + 1, width - margin_x)
        y2 = max(y1 + 1, height - margin_y)

        return image[y1:y2, x1:x2].copy()

    @staticmethod
    def _unknown(reason: str) -> PlateColorResult:
        return PlateColorResult(
            plate_color="UNKNOWN",
            color_confidence=0.0,
            green_ratio=0.0,
            yellow_ratio=0.0,
            white_ratio=0.0,
            black_ratio=0.0,
            dominant_hue=None,
            dominant_saturation=None,
            dominant_value=None,
            power_type="UNKNOWN",
            ev_confidence=0.0,
            success=False,
            rejection_reason=reason,
        )

    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy array.")
        if image.size == 0:
            raise ValueError("image cannot be empty.")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must be a BGR colour image.")

    @staticmethod
    def _fraction(value: float, name: str) -> float:
        resolved = float(value)
        if not 0.0 <= resolved <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")
        return resolved


plate_color_classifier = PlateColorClassifier()
