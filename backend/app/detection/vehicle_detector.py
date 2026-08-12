from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from app.core.config import settings
from app.core.state import app_state


# COCO pretrained vehicle classes.
COCO_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass(frozen=True)
class VehicleDetection:
    """
    One detected vehicle.

    Coordinates use the original input-frame dimensions.
    """

    x1: int
    y1: int
    x2: int
    y2: int

    class_id: int
    class_name: str
    confidence: float

    area: int
    center_x: int
    center_y: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def bounding_box(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2


@dataclass(frozen=True)
class VehicleDetectionResult:
    """
    Complete vehicle-detection result for one frame.
    """

    frame_id: int | None
    detections: tuple[VehicleDetection, ...]

    inference_time_ms: float
    device: str
    input_width: int
    input_height: int

    @property
    def vehicle_count(self) -> int:
        return len(self.detections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "vehicle_count": self.vehicle_count,
            "detections": [
                detection.to_dict()
                for detection in self.detections
            ],
            "inference_time_ms": self.inference_time_ms,
            "device": self.device,
            "input_width": self.input_width,
            "input_height": self.input_height,
        }


class VehicleDetector:
    """
    YOLO-based vehicle detector.

    Responsibilities:
    - load the pretrained model once
    - detect vehicle classes
    - convert Ultralytics output into project dataclasses
    - filter invalid or very small detections
    - optionally draw detections for testing

    This module does not perform tracking or plate recognition.
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.50,
        image_size: int = 640,
        minimum_box_area: int = 400,
        device: str | None = None,
    ) -> None:
        self._lock = threading.RLock()

        configured_path = (
            Path(model_path)
            if model_path is not None
            else settings.absolute_vehicle_model_path
        )

        self._model_path = configured_path.resolve()

        self._confidence_threshold = self._validate_fraction(
            confidence_threshold,
            "confidence_threshold",
        )
        self._iou_threshold = self._validate_fraction(
            iou_threshold,
            "iou_threshold",
        )

        if image_size <= 0:
            raise ValueError("image_size must be greater than zero.")

        if minimum_box_area < 0:
            raise ValueError(
                "minimum_box_area cannot be negative."
            )

        self._image_size = int(image_size)
        self._minimum_box_area = int(minimum_box_area)

        self._device = (
            device
            if device is not None
            else self._select_device()
        )

        self._model: YOLO | None = None
        self._loaded = False

        self._total_frames_processed = 0
        self._total_detections = 0
        self._last_inference_time_ms = 0.0
        self._last_error: str | None = None

    # ========================================================
    # Lifecycle
    # ========================================================

    def initialize(self) -> None:
        """
        Load the YOLO model into memory.

        Calling initialize more than once is safe.
        """

        with self._lock:
            if self._loaded and self._model is not None:
                return

            if not self._model_path.is_file():
                raise FileNotFoundError(
                    "Vehicle model was not found:\n"
                    f"{self._model_path}\n\n"
                    "Expected file:\n"
                    "ai_models/yolo11n.pt"
                )

            try:
                self._model = YOLO(str(self._model_path))
                self._loaded = True
                self._last_error = None

                with app_state._lock:
                    app_state.vehicle_model_loaded = True

                app_state.update_status_message(
                    "Vehicle detection model loaded"
                )

            except Exception as exc:
                self._model = None
                self._loaded = False
                self._last_error = str(exc)

                with app_state._lock:
                    app_state.vehicle_model_loaded = False

                raise RuntimeError(
                    f"Could not load vehicle model: {exc}"
                ) from exc

    def shutdown(self) -> None:
        """
        Release the model reference.

        Torch manages the underlying memory. CUDA cache is cleared
        when CUDA is available.
        """

        with self._lock:
            self._model = None
            self._loaded = False

            with app_state._lock:
                app_state.vehicle_model_loaded = False

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            app_state.update_status_message(
                "Vehicle detector shut down"
            )

    # ========================================================
    # Detection
    # ========================================================

    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_id: int | None = None,
    ) -> VehicleDetectionResult:
        """
        Detect vehicles in one OpenCV BGR frame.
        """

        self._validate_frame(frame)

        with self._lock:
            if not self._loaded or self._model is None:
                raise RuntimeError(
                    "Vehicle detector is not initialized."
                )

            input_height, input_width = frame.shape[:2]

            inference_started_at = time.perf_counter()

            try:
                results = self._model.predict(
                    source=frame,
                    classes=list(COCO_VEHICLE_CLASSES.keys()),
                    conf=self._confidence_threshold,
                    iou=self._iou_threshold,
                    imgsz=self._image_size,
                    device=self._device,
                    verbose=False,
                )

            except Exception as exc:
                self._last_error = str(exc)
                raise RuntimeError(
                    f"Vehicle detection failed: {exc}"
                ) from exc

            inference_time_ms = (
                time.perf_counter() - inference_started_at
            ) * 1000.0

            detections = self._parse_results(
                results=results,
                frame_width=input_width,
                frame_height=input_height,
            )

            self._total_frames_processed += 1
            self._total_detections += len(detections)
            self._last_inference_time_ms = inference_time_ms
            self._last_error = None

            return VehicleDetectionResult(
                frame_id=frame_id,
                detections=tuple(detections),
                inference_time_ms=round(
                    inference_time_ms,
                    2,
                ),
                device=self._device,
                input_width=input_width,
                input_height=input_height,
            )

    def _parse_results(
        self,
        *,
        results: list[Any],
        frame_width: int,
        frame_height: int,
    ) -> list[VehicleDetection]:
        detections: list[VehicleDetection] = []

        if not results:
            return detections

        result = results[0]
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            return detections

        coordinates = boxes.xyxy.detach().cpu().numpy()
        class_ids = boxes.cls.detach().cpu().numpy().astype(int)
        confidences = boxes.conf.detach().cpu().numpy()

        for coordinates_item, class_id, confidence in zip(
            coordinates,
            class_ids,
            confidences,
        ):
            if class_id not in COCO_VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = coordinates_item.tolist()

            x1 = max(0, min(int(round(x1)), frame_width - 1))
            y1 = max(0, min(int(round(y1)), frame_height - 1))
            x2 = max(0, min(int(round(x2)), frame_width))
            y2 = max(0, min(int(round(y2)), frame_height))

            if x2 <= x1 or y2 <= y1:
                continue

            width = x2 - x1
            height = y2 - y1
            area = width * height

            if area < self._minimum_box_area:
                continue

            detections.append(
                VehicleDetection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    class_id=int(class_id),
                    class_name=COCO_VEHICLE_CLASSES[
                        int(class_id)
                    ],
                    confidence=round(
                        float(confidence),
                        4,
                    ),
                    area=area,
                    center_x=x1 + width // 2,
                    center_y=y1 + height // 2,
                )
            )

        return detections

    # ========================================================
    # Drawing
    # ========================================================

    def draw_detections(
        self,
        frame: np.ndarray,
        result: VehicleDetectionResult,
        *,
        copy_frame: bool = True,
    ) -> np.ndarray:
        """
        Draw vehicle boxes and labels for testing.

        Later, the overlay renderer will become its own module.
        """

        self._validate_frame(frame)

        output = frame.copy() if copy_frame else frame

        for detection in result.detections:
            cv2.rectangle(
                output,
                (detection.x1, detection.y1),
                (detection.x2, detection.y2),
                (255, 255, 255),
                2,
            )

            label = (
                f"{detection.class_name.upper()} "
                f"{detection.confidence:.2f}"
            )

            text_size, baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                2,
            )

            label_width, label_height = text_size

            label_top = max(
                0,
                detection.y1 - label_height - baseline - 8,
            )

            cv2.rectangle(
                output,
                (detection.x1, label_top),
                (
                    detection.x1 + label_width + 12,
                    detection.y1,
                ),
                (25, 25, 25),
                -1,
            )

            cv2.putText(
                output,
                label,
                (
                    detection.x1 + 6,
                    detection.y1 - 6,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (245, 245, 245),
                2,
                cv2.LINE_AA,
            )

        summary = (
            f"Vehicles: {result.vehicle_count} | "
            f"Inference: {result.inference_time_ms:.1f} ms | "
            f"Device: {result.device}"
        )

        cv2.putText(
            output,
            summary,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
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
                "model_path": str(self._model_path),
                "device": self._device,
                "confidence_threshold": (
                    self._confidence_threshold
                ),
                "iou_threshold": self._iou_threshold,
                "image_size": self._image_size,
                "minimum_box_area": (
                    self._minimum_box_area
                ),
                "vehicle_classes": (
                    COCO_VEHICLE_CLASSES.copy()
                ),
                "total_frames_processed": (
                    self._total_frames_processed
                ),
                "total_detections": (
                    self._total_detections
                ),
                "last_inference_time_ms": (
                    round(
                        self._last_inference_time_ms,
                        2,
                    )
                ),
                "last_error": self._last_error,
            }

    # ========================================================
    # Utility
    # ========================================================

    @staticmethod
    def _select_device() -> str:
        if torch.cuda.is_available():
            return "0"

        return "cpu"

    @staticmethod
    def _validate_fraction(
        value: float,
        field_name: str,
    ) -> float:
        value = float(value)

        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"{field_name} must be between 0 and 1."
            )

        return value

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        if not isinstance(frame, np.ndarray):
            raise TypeError(
                "Frame must be a NumPy array."
            )

        if frame.size == 0:
            raise ValueError(
                "Frame cannot be empty."
            )

        if frame.ndim != 3:
            raise ValueError(
                "Vehicle detector expects a BGR color frame."
            )


vehicle_detector = VehicleDetector()