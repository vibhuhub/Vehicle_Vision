from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from app.core.config import settings
from app.core.state import app_state
from app.detection.vehicle_tracker import TrackedVehicle
from app.recognition.plate_cropper import (
    PlateCropper,
    plate_cropper,
)
from app.recognition.plate_result import (
    PlateDetection,
    TrackPlateResult,
)


class PlateDetector:
    """
    Detect number plates inside tracked-vehicle regions.

    Main improvements:
    - larger inference resolution for small plates
    - configurable padding around the vehicle box
    - aspect-ratio filtering
    - relative plate-size filtering
    - conservative plate-position filtering
    - duplicate-candidate suppression
    - candidate quality scoring
    - candidates returned best-first

    This component only detects and crops plates.
    OCR and validation remain separate.
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,

        # Slightly reduced so small/distant plates can still be found.
        confidence_threshold: float = 0.20,

        iou_threshold: float = 0.45,

        # Increased from 640 for small CCTV plates.
        image_size: int = 960,

        minimum_plate_area: int = 60,

        # Reject excessively large false detections.
        maximum_plate_area_ratio: float = 0.18,

        # Typical single-line Indian plates are horizontally wide.
        minimum_aspect_ratio: float = 1.40,
        maximum_aspect_ratio: float = 8.50,

        # Relative width and height inside the vehicle crop.
        minimum_relative_width: float = 0.06,
        maximum_relative_width: float = 0.90,
        minimum_relative_height: float = 0.025,
        maximum_relative_height: float = 0.45,

        # Most front/rear plates appear in the lower part of a vehicle.
        # These are intentionally conservative to avoid rejecting tilted
        # or partially visible vehicles.
        minimum_vertical_center_ratio: float = 0.30,
        maximum_vertical_center_ratio: float = 0.98,

        # Padding around the tracked vehicle before plate inference.
        vehicle_padding_ratio: float = 0.06,

        # Padding must not expose too much unrelated scene content.
        maximum_vehicle_padding_pixels: int = 60,

        # Duplicate plate candidates with high overlap are suppressed.
        duplicate_iou_threshold: float = 0.65,

        # Maximum candidates returned for one tracked vehicle.
        maximum_candidates_per_vehicle: int = 3,

        cropper: PlateCropper | None = None,
        device: str | None = None,
    ) -> None:
        self._lock = threading.RLock()

        configured_path = (
            Path(model_path)
            if model_path is not None
            else settings.absolute_plate_model_path
        )

        self._model_path = configured_path.resolve()

        self._confidence_threshold = (
            self._validate_fraction(
                confidence_threshold,
                "confidence_threshold",
            )
        )

        self._iou_threshold = (
            self._validate_fraction(
                iou_threshold,
                "iou_threshold",
            )
        )

        self._image_size = max(
            320,
            int(image_size),
        )

        self._minimum_plate_area = max(
            1,
            int(minimum_plate_area),
        )

        self._maximum_plate_area_ratio = (
            self._validate_fraction(
                maximum_plate_area_ratio,
                "maximum_plate_area_ratio",
            )
        )

        self._minimum_aspect_ratio = max(
            0.1,
            float(minimum_aspect_ratio),
        )

        self._maximum_aspect_ratio = max(
            self._minimum_aspect_ratio,
            float(maximum_aspect_ratio),
        )

        self._minimum_relative_width = (
            self._validate_fraction(
                minimum_relative_width,
                "minimum_relative_width",
            )
        )

        self._maximum_relative_width = (
            self._validate_fraction(
                maximum_relative_width,
                "maximum_relative_width",
            )
        )

        self._minimum_relative_height = (
            self._validate_fraction(
                minimum_relative_height,
                "minimum_relative_height",
            )
        )

        self._maximum_relative_height = (
            self._validate_fraction(
                maximum_relative_height,
                "maximum_relative_height",
            )
        )

        self._minimum_vertical_center_ratio = (
            self._validate_fraction(
                minimum_vertical_center_ratio,
                "minimum_vertical_center_ratio",
            )
        )

        self._maximum_vertical_center_ratio = (
            self._validate_fraction(
                maximum_vertical_center_ratio,
                "maximum_vertical_center_ratio",
            )
        )

        if (
            self._maximum_relative_width
            < self._minimum_relative_width
        ):
            raise ValueError(
                "maximum_relative_width must be greater than or "
                "equal to minimum_relative_width."
            )

        if (
            self._maximum_relative_height
            < self._minimum_relative_height
        ):
            raise ValueError(
                "maximum_relative_height must be greater than or "
                "equal to minimum_relative_height."
            )

        if (
            self._maximum_vertical_center_ratio
            < self._minimum_vertical_center_ratio
        ):
            raise ValueError(
                "maximum_vertical_center_ratio must be greater "
                "than or equal to minimum_vertical_center_ratio."
            )

        self._vehicle_padding_ratio = max(
            0.0,
            float(vehicle_padding_ratio),
        )

        self._maximum_vehicle_padding_pixels = max(
            0,
            int(maximum_vehicle_padding_pixels),
        )

        self._duplicate_iou_threshold = (
            self._validate_fraction(
                duplicate_iou_threshold,
                "duplicate_iou_threshold",
            )
        )

        self._maximum_candidates_per_vehicle = max(
            1,
            int(maximum_candidates_per_vehicle),
        )

        self._cropper = (
            cropper
            if cropper is not None
            else plate_cropper
        )

        self._device = (
            device
            if device is not None
            else self._select_device()
        )

        self._model: YOLO | None = None
        self._loaded = False

        self._total_vehicle_crops = 0
        self._total_raw_detections = 0
        self._total_plate_detections = 0

        self._rejected_by_confidence = 0
        self._rejected_by_area = 0
        self._rejected_by_aspect_ratio = 0
        self._rejected_by_relative_size = 0
        self._rejected_by_position = 0
        self._rejected_as_duplicate = 0
        self._rejected_by_cropper = 0

        self._last_inference_time_ms = 0.0
        self._last_error: str | None = None

    # ========================================================
    # Lifecycle
    # ========================================================

    def initialize(self) -> None:
        with self._lock:
            if (
                self._loaded
                and self._model is not None
            ):
                return

            if not self._model_path.is_file():
                raise FileNotFoundError(
                    "Plate model not found:\n"
                    f"{self._model_path}"
                )

            try:
                self._model = YOLO(
                    str(self._model_path)
                )

                self._loaded = True
                self._last_error = None

                with app_state._lock:
                    app_state.plate_model_loaded = True

                app_state.update_status_message(
                    "Number-plate model loaded"
                )

            except Exception as exc:
                self._model = None
                self._loaded = False
                self._last_error = str(exc)

                with app_state._lock:
                    app_state.plate_model_loaded = False

                raise RuntimeError(
                    "Could not load plate model: "
                    f"{exc}"
                ) from exc

    def reset_statistics(self) -> None:
        with self._lock:
            self._total_vehicle_crops = 0
            self._total_raw_detections = 0
            self._total_plate_detections = 0

            self._rejected_by_confidence = 0
            self._rejected_by_area = 0
            self._rejected_by_aspect_ratio = 0
            self._rejected_by_relative_size = 0
            self._rejected_by_position = 0
            self._rejected_as_duplicate = 0
            self._rejected_by_cropper = 0

            self._last_inference_time_ms = 0.0
            self._last_error = None

    def shutdown(self) -> None:
        with self._lock:
            self._model = None
            self._loaded = False

            with app_state._lock:
                app_state.plate_model_loaded = False

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            app_state.update_status_message(
                "Plate detector shut down"
            )

    # ========================================================
    # Detection
    # ========================================================

    def detect_for_vehicle(
        self,
        frame: np.ndarray,
        vehicle: TrackedVehicle,
    ) -> TrackPlateResult:
        self._validate_frame(frame)

        with self._lock:
            if (
                not self._loaded
                or self._model is None
            ):
                raise RuntimeError(
                    "Plate detector is not initialized."
                )

            frame_height, frame_width = frame.shape[:2]

            vehicle_box = self._prepare_vehicle_box(
                vehicle=vehicle,
                frame_width=frame_width,
                frame_height=frame_height,
            )

            if vehicle_box is None:
                return self._empty_result(vehicle)

            (
                vehicle_x1,
                vehicle_y1,
                vehicle_x2,
                vehicle_y2,
            ) = vehicle_box

            vehicle_crop = frame[
                vehicle_y1:vehicle_y2,
                vehicle_x1:vehicle_x2,
            ]

            if vehicle_crop.size == 0:
                return self._empty_result(vehicle)

            started_at = time.perf_counter()

            try:
                results = self._model.predict(
                    source=vehicle_crop,
                    conf=self._confidence_threshold,
                    iou=self._iou_threshold,
                    imgsz=self._image_size,
                    device=self._device,
                    verbose=False,
                    max_det=10,
                )

            except Exception as exc:
                self._last_error = str(exc)

                raise RuntimeError(
                    "Plate detection failed: "
                    f"{exc}"
                ) from exc

            inference_time_ms = (
                time.perf_counter()
                - started_at
            ) * 1000.0

            plates = self._parse_results(
                results=results,
                vehicle_crop=vehicle_crop,
                vehicle=vehicle,
                vehicle_origin=(
                    vehicle_x1,
                    vehicle_y1,
                ),
            )

            self._total_vehicle_crops += 1
            self._total_plate_detections += len(
                plates
            )

            self._last_inference_time_ms = (
                inference_time_ms
            )

            self._last_error = None

            return TrackPlateResult(
                track_id=vehicle.track_id,
                vehicle_type=vehicle.class_name,
                frame_id=vehicle.frame_id,
                source_timestamp=(
                    vehicle.source_timestamp
                ),
                plates=tuple(plates),
                inference_time_ms=round(
                    inference_time_ms,
                    2,
                ),
            )

    def detect_for_tracks(
        self,
        frame: np.ndarray,
        vehicles: (
            tuple[TrackedVehicle, ...]
            | list[TrackedVehicle]
        ),
    ) -> list[TrackPlateResult]:
        results: list[TrackPlateResult] = []

        for vehicle in vehicles:
            results.append(
                self.detect_for_vehicle(
                    frame,
                    vehicle,
                )
            )

        return results

    def _prepare_vehicle_box(
        self,
        *,
        vehicle: TrackedVehicle,
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int, int, int] | None:
        """
        Add conservative padding around the tracked vehicle box.

        Padding helps when ByteTrack or YOLO cuts off the bumper edge,
        but is capped so unrelated scene content does not dominate.
        """

        original_width = max(
            0,
            vehicle.x2 - vehicle.x1,
        )

        original_height = max(
            0,
            vehicle.y2 - vehicle.y1,
        )

        if (
            original_width <= 0
            or original_height <= 0
        ):
            return None

        padding_x = min(
            self._maximum_vehicle_padding_pixels,
            int(
                round(
                    original_width
                    * self._vehicle_padding_ratio
                )
            ),
        )

        padding_y = min(
            self._maximum_vehicle_padding_pixels,
            int(
                round(
                    original_height
                    * self._vehicle_padding_ratio
                )
            ),
        )

        x1 = max(
            0,
            int(vehicle.x1) - padding_x,
        )

        y1 = max(
            0,
            int(vehicle.y1) - padding_y,
        )

        x2 = min(
            frame_width,
            int(vehicle.x2) + padding_x,
        )

        y2 = min(
            frame_height,
            int(vehicle.y2) + padding_y,
        )

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    def _parse_results(
        self,
        *,
        results: list[Any],
        vehicle_crop: np.ndarray,
        vehicle: TrackedVehicle,
        vehicle_origin: tuple[int, int],
    ) -> list[PlateDetection]:
        if not results:
            return []

        boxes = results[0].boxes

        if boxes is None or len(boxes) == 0:
            return []

        coordinates = (
            boxes.xyxy.detach()
            .cpu()
            .numpy()
        )

        confidences = (
            boxes.conf.detach()
            .cpu()
            .numpy()
        )

        crop_height, crop_width = (
            vehicle_crop.shape[:2]
        )

        crop_area = max(
            crop_width * crop_height,
            1,
        )

        origin_x, origin_y = vehicle_origin

        candidates: list[
            tuple[float, PlateDetection]
        ] = []

        self._total_raw_detections += len(
            coordinates
        )

        for box, confidence in zip(
            coordinates,
            confidences,
        ):
            confidence_value = float(
                confidence
            )

            if (
                confidence_value
                < self._confidence_threshold
            ):
                self._rejected_by_confidence += 1
                continue

            x1, y1, x2, y2 = box.tolist()

            x1 = max(
                0,
                min(
                    int(round(x1)),
                    crop_width - 1,
                ),
            )

            y1 = max(
                0,
                min(
                    int(round(y1)),
                    crop_height - 1,
                ),
            )

            x2 = max(
                0,
                min(
                    int(round(x2)),
                    crop_width,
                ),
            )

            y2 = max(
                0,
                min(
                    int(round(y2)),
                    crop_height,
                ),
            )

            if x2 <= x1 or y2 <= y1:
                self._rejected_by_area += 1
                continue

            width = x2 - x1
            height = y2 - y1
            area = width * height

            if area < self._minimum_plate_area:
                self._rejected_by_area += 1
                continue

            plate_area_ratio = area / crop_area

            if (
                plate_area_ratio
                > self._maximum_plate_area_ratio
            ):
                self._rejected_by_area += 1
                continue

            aspect_ratio = (
                width / max(height, 1)
            )

            if not (
                self._minimum_aspect_ratio
                <= aspect_ratio
                <= self._maximum_aspect_ratio
            ):
                self._rejected_by_aspect_ratio += 1
                continue

            relative_width = (
                width / max(crop_width, 1)
            )

            relative_height = (
                height / max(crop_height, 1)
            )

            if not (
                self._minimum_relative_width
                <= relative_width
                <= self._maximum_relative_width
                and self._minimum_relative_height
                <= relative_height
                <= self._maximum_relative_height
            ):
                self._rejected_by_relative_size += 1
                continue

            center_y = (
                y1 + y2
            ) / 2.0

            vertical_center_ratio = (
                center_y / max(crop_height, 1)
            )

            if not (
                self._minimum_vertical_center_ratio
                <= vertical_center_ratio
                <= self._maximum_vertical_center_ratio
            ):
                self._rejected_by_position += 1
                continue

            crop = self._cropper.crop(
                vehicle_crop,
                (x1, y1, x2, y2),
            )

            if crop is None:
                self._rejected_by_cropper += 1
                continue

            frame_x1 = origin_x + x1
            frame_y1 = origin_y + y1
            frame_x2 = origin_x + x2
            frame_y2 = origin_y + y2

            plate = PlateDetection(
                track_id=vehicle.track_id,
                vehicle_type=vehicle.class_name,
                confidence=round(
                    confidence_value,
                    4,
                ),
                vehicle_x1=x1,
                vehicle_y1=y1,
                vehicle_x2=x2,
                vehicle_y2=y2,
                frame_x1=frame_x1,
                frame_y1=frame_y1,
                frame_x2=frame_x2,
                frame_y2=frame_y2,
                width=width,
                height=height,
                area=area,
                frame_id=vehicle.frame_id,
                source_timestamp=(
                    vehicle.source_timestamp
                ),
                plate_crop=crop,
            )

            quality_score = (
                self._calculate_candidate_score(
                    confidence=confidence_value,
                    aspect_ratio=aspect_ratio,
                    relative_width=relative_width,
                    relative_height=relative_height,
                    vertical_center_ratio=(
                        vertical_center_ratio
                    ),
                    crop=crop,
                )
            )

            candidates.append(
                (quality_score, plate)
            )

        candidates.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        deduplicated = (
            self._suppress_duplicate_candidates(
                candidates
            )
        )

        return [
            plate
            for _, plate in deduplicated[
                :self._maximum_candidates_per_vehicle
            ]
        ]

    def _calculate_candidate_score(
        self,
        *,
        confidence: float,
        aspect_ratio: float,
        relative_width: float,
        relative_height: float,
        vertical_center_ratio: float,
        crop: np.ndarray,
    ) -> float:
        """
        Rank accepted plate candidates.

        This does not determine OCR validity. It only places the most
        promising crop first, which makes TrackPlateResult.best_plate
        more reliable.
        """

        # Most single-line plates are approximately 2.0–6.0 times
        # wider than high. A broad target avoids overfitting.
        target_aspect_ratio = 4.0

        aspect_score = max(
            0.0,
            1.0
            - abs(
                aspect_ratio
                - target_aspect_ratio
            )
            / target_aspect_ratio,
        )

        # Prefer a useful size without always selecting a huge false box.
        width_score = min(
            relative_width / 0.40,
            1.0,
        )

        height_score = min(
            relative_height / 0.18,
            1.0,
        )

        # Slight preference for the lower-middle region.
        position_score = max(
            0.0,
            1.0
            - abs(
                vertical_center_ratio - 0.72
            )
            / 0.72,
        )

        sharpness = self._calculate_sharpness(
            crop
        )

        # Laplacian values can be very large, so normalize softly.
        sharpness_score = min(
            sharpness / 250.0,
            1.0,
        )

        return (
            confidence * 0.48
            + aspect_score * 0.14
            + width_score * 0.10
            + height_score * 0.08
            + position_score * 0.08
            + sharpness_score * 0.12
        )

    def _suppress_duplicate_candidates(
        self,
        candidates: list[
            tuple[float, PlateDetection]
        ],
    ) -> list[
        tuple[float, PlateDetection]
    ]:
        """
        Keep the highest-quality candidate when detections overlap.
        """

        kept: list[
            tuple[float, PlateDetection]
        ] = []

        for score, candidate in candidates:
            duplicate = False

            candidate_box = (
                candidate.vehicle_x1,
                candidate.vehicle_y1,
                candidate.vehicle_x2,
                candidate.vehicle_y2,
            )

            for _, existing in kept:
                existing_box = (
                    existing.vehicle_x1,
                    existing.vehicle_y1,
                    existing.vehicle_x2,
                    existing.vehicle_y2,
                )

                if (
                    self._box_iou(
                        candidate_box,
                        existing_box,
                    )
                    >= self._duplicate_iou_threshold
                ):
                    duplicate = True
                    self._rejected_as_duplicate += 1
                    break

            if not duplicate:
                kept.append(
                    (score, candidate)
                )

        return kept

    def _empty_result(
        self,
        vehicle: TrackedVehicle,
    ) -> TrackPlateResult:
        return TrackPlateResult(
            track_id=vehicle.track_id,
            vehicle_type=vehicle.class_name,
            frame_id=vehicle.frame_id,
            source_timestamp=(
                vehicle.source_timestamp
            ),
            plates=(),
            inference_time_ms=0.0,
        )

    # ========================================================
    # Drawing
    # ========================================================

    def draw_plate_results(
        self,
        frame: np.ndarray,
        results: list[TrackPlateResult],
        *,
        copy_frame: bool = True,
    ) -> np.ndarray:
        output = (
            frame.copy()
            if copy_frame
            else frame
        )

        for track_result in results:
            for plate_index, plate in enumerate(
                track_result.plates,
                start=1,
            ):
                cv2.rectangle(
                    output,
                    (
                        plate.frame_x1,
                        plate.frame_y1,
                    ),
                    (
                        plate.frame_x2,
                        plate.frame_y2,
                    ),
                    (255, 255, 255),
                    2,
                )

                label = (
                    f"PLATE {plate_index} | "
                    f"ID {plate.track_id} | "
                    f"{plate.confidence:.2f} | "
                    f"{plate.width}x{plate.height}"
                )

                text_size, baseline = (
                    cv2.getTextSize(
                        label,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        1,
                    )
                )

                text_width, text_height = (
                    text_size
                )

                label_top = max(
                    0,
                    plate.frame_y1
                    - text_height
                    - baseline
                    - 8,
                )

                label_right = min(
                    output.shape[1] - 1,
                    plate.frame_x1
                    + text_width
                    + 10,
                )

                cv2.rectangle(
                    output,
                    (
                        plate.frame_x1,
                        label_top,
                    ),
                    (
                        label_right,
                        plate.frame_y1,
                    ),
                    (20, 20, 20),
                    -1,
                )

                cv2.putText(
                    output,
                    label,
                    (
                        plate.frame_x1 + 4,
                        max(
                            text_height + 2,
                            plate.frame_y1 - 5,
                        ),
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (245, 245, 245),
                    1,
                    cv2.LINE_AA,
                )

        return output

    # ========================================================
    # Status
    # ========================================================

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "loaded": self._loaded,
                "model_path": str(
                    self._model_path
                ),
                "device": self._device,
                "confidence_threshold": (
                    self._confidence_threshold
                ),
                "iou_threshold": (
                    self._iou_threshold
                ),
                "image_size": (
                    self._image_size
                ),
                "minimum_plate_area": (
                    self._minimum_plate_area
                ),
                "maximum_plate_area_ratio": (
                    self._maximum_plate_area_ratio
                ),
                "aspect_ratio_range": [
                    self._minimum_aspect_ratio,
                    self._maximum_aspect_ratio,
                ],
                "relative_width_range": [
                    self._minimum_relative_width,
                    self._maximum_relative_width,
                ],
                "relative_height_range": [
                    self._minimum_relative_height,
                    self._maximum_relative_height,
                ],
                "vertical_center_range": [
                    self._minimum_vertical_center_ratio,
                    self._maximum_vertical_center_ratio,
                ],
                "vehicle_padding_ratio": (
                    self._vehicle_padding_ratio
                ),
                "maximum_vehicle_padding_pixels": (
                    self._maximum_vehicle_padding_pixels
                ),
                "duplicate_iou_threshold": (
                    self._duplicate_iou_threshold
                ),
                "maximum_candidates_per_vehicle": (
                    self._maximum_candidates_per_vehicle
                ),
                "total_vehicle_crops": (
                    self._total_vehicle_crops
                ),
                "total_raw_detections": (
                    self._total_raw_detections
                ),
                "total_plate_detections": (
                    self._total_plate_detections
                ),
                "rejected_by_confidence": (
                    self._rejected_by_confidence
                ),
                "rejected_by_area": (
                    self._rejected_by_area
                ),
                "rejected_by_aspect_ratio": (
                    self._rejected_by_aspect_ratio
                ),
                "rejected_by_relative_size": (
                    self._rejected_by_relative_size
                ),
                "rejected_by_position": (
                    self._rejected_by_position
                ),
                "rejected_as_duplicate": (
                    self._rejected_as_duplicate
                ),
                "rejected_by_cropper": (
                    self._rejected_by_cropper
                ),
                "last_inference_time_ms": round(
                    self._last_inference_time_ms,
                    2,
                ),
                "last_error": self._last_error,
            }

    # ========================================================
    # Utility
    # ========================================================

    @staticmethod
    def _calculate_sharpness(
        image: np.ndarray,
    ) -> float:
        if image.size == 0:
            return 0.0

        if image.ndim == 3:
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY,
            )
        else:
            gray = image

        return float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F,
            ).var()
        )

    @staticmethod
    def _box_iou(
        box_a: tuple[int, int, int, int],
        box_b: tuple[int, int, int, int],
    ) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        intersection_x1 = max(
            ax1,
            bx1,
        )

        intersection_y1 = max(
            ay1,
            by1,
        )

        intersection_x2 = min(
            ax2,
            bx2,
        )

        intersection_y2 = min(
            ay2,
            by2,
        )

        intersection_width = max(
            0,
            intersection_x2
            - intersection_x1,
        )

        intersection_height = max(
            0,
            intersection_y2
            - intersection_y1,
        )

        intersection_area = (
            intersection_width
            * intersection_height
        )

        area_a = max(
            0,
            ax2 - ax1,
        ) * max(
            0,
            ay2 - ay1,
        )

        area_b = max(
            0,
            bx2 - bx1,
        ) * max(
            0,
            by2 - by1,
        )

        union_area = (
            area_a
            + area_b
            - intersection_area
        )

        if union_area <= 0:
            return 0.0

        return (
            intersection_area
            / union_area
        )

    @staticmethod
    def _select_device() -> str:
        return (
            "0"
            if torch.cuda.is_available()
            else "cpu"
        )

    @staticmethod
    def _validate_fraction(
        value: float,
        field_name: str,
    ) -> float:
        converted = float(value)

        if not 0.0 <= converted <= 1.0:
            raise ValueError(
                f"{field_name} must be "
                "between 0 and 1."
            )

        return converted

    @staticmethod
    def _validate_frame(
        frame: np.ndarray,
    ) -> None:
        if not isinstance(
            frame,
            np.ndarray,
        ):
            raise TypeError(
                "Frame must be a NumPy array."
            )

        if frame.size == 0:
            raise ValueError(
                "Frame cannot be empty."
            )

        if frame.ndim != 3:
            raise ValueError(
                "Expected a BGR colour frame."
            )


plate_detector = PlateDetector()