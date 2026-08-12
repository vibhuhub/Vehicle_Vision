from __future__ import annotations

import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from app.core.config import settings
from app.core.state import app_state


COCO_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass(frozen=True)
class TrackedVehicle:
    """
    One vehicle detected in the current frame.

    This object remains compatible with PlateDetector and
    RecognitionManager.
    """

    track_id: int

    x1: int
    y1: int
    x2: int
    y2: int

    class_id: int
    class_name: str
    confidence: float

    center_x: int
    center_y: int
    area: int

    frame_id: int
    source_timestamp: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VehicleTrackHistory:
    """
    Complete history for one ByteTrack identity.

    A track represents one continuous vehicle appearance.
    If the same vehicle exits and returns later, ByteTrack may
    correctly create a different track ID.
    """

    track_id: int

    first_seen_frame: int
    last_seen_frame: int

    first_seen_seconds: float
    last_seen_seconds: float

    observations: int = 0

    class_votes: Counter[str] = field(
        default_factory=Counter
    )

    maximum_confidence: float = 0.0
    confidence_sum: float = 0.0

    last_box: tuple[int, int, int, int] | None = None
    largest_box_area: int = 0

    # Track-quality state
    confirmed: bool = False
    static_suspect: bool = False

    active: bool = True
    exited: bool = False

    # Recent bottom-centre points are more useful than ordinary
    # centres for vehicle motion on the road.
    bottom_center_history: deque[tuple[int, int]] = field(
        default_factory=lambda: deque(maxlen=75)
    )

    area_history: deque[int] = field(
        default_factory=lambda: deque(maxlen=75)
    )

    @property
    def class_name(self) -> str:
        if not self.class_votes:
            return "vehicle"

        return self.class_votes.most_common(1)[0][0]

    @property
    def average_confidence(self) -> float:
        if self.observations <= 0:
            return 0.0

        return self.confidence_sum / self.observations

    @property
    def duration_seconds(self) -> float:
        return max(
            0.0,
            self.last_seen_seconds
            - self.first_seen_seconds,
        )

    @property
    def current_bottom_center(
        self,
    ) -> tuple[int, int] | None:
        if not self.bottom_center_history:
            return None

        return self.bottom_center_history[-1]

    @property
    def total_recent_displacement(self) -> float:
        """
        Straight-line displacement across the current history window.
        """

        if len(self.bottom_center_history) < 2:
            return 0.0

        first_x, first_y = self.bottom_center_history[0]
        last_x, last_y = self.bottom_center_history[-1]

        return float(
            np.hypot(
                last_x - first_x,
                last_y - first_y,
            )
        )

    @property
    def recent_path_distance(self) -> float:
        """
        Accumulated movement across consecutive recent observations.
        """

        if len(self.bottom_center_history) < 2:
            return 0.0

        points = list(self.bottom_center_history)

        distance = 0.0

        for previous, current in zip(
            points,
            points[1:],
        ):
            distance += float(
                np.hypot(
                    current[0] - previous[0],
                    current[1] - previous[1],
                )
            )

        return distance

    @property
    def recent_area_change_ratio(self) -> float:
        """
        Ratio between the largest and smallest recent areas.

        An approaching vehicle normally grows significantly.
        A fixed board normally has almost no area change.
        """

        if not self.area_history:
            return 1.0

        minimum_area = max(
            min(self.area_history),
            1,
        )

        maximum_area = max(self.area_history)

        return maximum_area / minimum_area

    def update(
        self,
        vehicle: TrackedVehicle,
        *,
        confirmation_observations: int,
        static_minimum_observations: int,
        static_minimum_duration_seconds: float,
        static_maximum_displacement_pixels: float,
        static_maximum_path_distance_pixels: float,
        static_maximum_area_change_ratio: float,
    ) -> None:
        self.last_seen_frame = vehicle.frame_id
        self.last_seen_seconds = (
            vehicle.source_timestamp
        )

        self.observations += 1

        self.class_votes[
            vehicle.class_name
        ] += 1

        self.maximum_confidence = max(
            self.maximum_confidence,
            vehicle.confidence,
        )

        self.confidence_sum += (
            vehicle.confidence
        )

        self.last_box = (
            vehicle.x1,
            vehicle.y1,
            vehicle.x2,
            vehicle.y2,
        )

        self.largest_box_area = max(
            self.largest_box_area,
            vehicle.area,
        )

        bottom_center = (
            vehicle.center_x,
            vehicle.y2,
        )

        self.bottom_center_history.append(
            bottom_center
        )

        self.area_history.append(
            vehicle.area
        )

        if (
            self.observations
            >= confirmation_observations
        ):
            self.confirmed = True

        enough_static_evidence = (
            self.observations
            >= static_minimum_observations
            and self.duration_seconds
            >= static_minimum_duration_seconds
            and len(self.bottom_center_history)
            >= static_minimum_observations
        )

        if enough_static_evidence:
            almost_no_displacement = (
                self.total_recent_displacement
                <= static_maximum_displacement_pixels
            )

            almost_no_path_movement = (
                self.recent_path_distance
                <= static_maximum_path_distance_pixels
            )

            almost_no_scale_change = (
                self.recent_area_change_ratio
                <= static_maximum_area_change_ratio
            )

            self.static_suspect = (
                almost_no_displacement
                and almost_no_path_movement
                and almost_no_scale_change
            )
        else:
            self.static_suspect = False

        self.active = True
        self.exited = False

    def mark_exited(self) -> None:
        self.active = False
        self.exited = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "first_seen_frame": (
                self.first_seen_frame
            ),
            "last_seen_frame": (
                self.last_seen_frame
            ),
            "first_seen_seconds": round(
                self.first_seen_seconds,
                2,
            ),
            "last_seen_seconds": round(
                self.last_seen_seconds,
                2,
            ),
            "duration_seconds": round(
                self.duration_seconds,
                2,
            ),
            "observations": self.observations,
            "confirmed": self.confirmed,
            "static_suspect": (
                self.static_suspect
            ),
            "average_confidence": round(
                self.average_confidence,
                4,
            ),
            "maximum_confidence": round(
                self.maximum_confidence,
                4,
            ),
            "largest_box_area": (
                self.largest_box_area
            ),
            "recent_displacement_pixels": round(
                self.total_recent_displacement,
                2,
            ),
            "recent_path_distance_pixels": round(
                self.recent_path_distance,
                2,
            ),
            "recent_area_change_ratio": round(
                self.recent_area_change_ratio,
                3,
            ),
            "last_box": self.last_box,
            "active": self.active,
            "exited": self.exited,
        }


@dataclass(frozen=True)
class VehicleTrackingResult:
    """
    Vehicle-tracking output for one frame.
    """

    frame_id: int
    source_timestamp: float

    vehicles: tuple[TrackedVehicle, ...]

    inference_time_ms: float
    device: str

    @property
    def active_vehicle_count(self) -> int:
        """
        Vehicles returned in the current frame.
        """

        return len(self.vehicles)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "source_timestamp": round(
                self.source_timestamp,
                3,
            ),
            "active_vehicle_count": (
                self.active_vehicle_count
            ),
            "inference_time_ms": round(
                self.inference_time_ms,
                2,
            ),
            "device": self.device,
            "vehicles": [
                vehicle.to_dict()
                for vehicle in self.vehicles
            ],
        }


class VehicleTracker:
    """
    YOLO vehicle detection with ByteTrack.

    Responsibilities:
    - load the YOLO vehicle model once
    - run ByteTrack with persistent IDs
    - maintain track histories
    - confirm stable tracks
    - identify conservative static false-track candidates
    - preserve IDs through brief missed detections
    - expose active and completed track histories

    This module does not perform:
    - gate ROI configuration
    - number-plate detection
    - OCR
    - database lookup
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,

        # Uses the custom configuration when it exists.
        # Otherwise, it safely falls back to Ultralytics'
        # built-in bytetrack.yaml.
        tracker_config: str | Path = (
            "config/bytetrack_vehicle.yaml"
        ),

        # Increased from 0.25 to remove weak false detections.
        confidence_threshold: float = 0.40,

        iou_threshold: float = 0.50,
        image_size: int = 640,

        # Small enough to retain distant real vehicles.
        minimum_box_area: int = 400,

        # Approximately 3.6 seconds at 25 FPS.
        track_exit_timeout_frames: int = 90,

        # A track becomes confirmed after repeated observations.
        confirmation_observations: int = 5,

        # Static-object analysis is intentionally conservative.
        static_minimum_observations: int = 50,
        static_minimum_duration_seconds: float = 2.0,
        static_maximum_displacement_pixels: float = 8.0,
        static_maximum_path_distance_pixels: float = 30.0,
        static_maximum_area_change_ratio: float = 1.08,

        # False static tracks remain in history but can optionally
        # be suppressed from the current result.
        suppress_static_tracks: bool = False,

        # When True, unconfirmed tracks are omitted from the current
        # VehicleTrackingResult. Keep False until the visual test
        # confirms the settings.
        suppress_unconfirmed_tracks: bool = False,

        device: str | None = None,
    ) -> None:
        self._lock = threading.RLock()

        configured_model_path = (
            Path(model_path)
            if model_path is not None
            else settings.absolute_vehicle_model_path
        )

        self._model_path = (
            configured_model_path.resolve()
        )

        self._tracker_config = (
            self._resolve_tracker_config(
                tracker_config
            )
        )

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

        self._minimum_box_area = max(
            1,
            int(minimum_box_area),
        )

        self._track_exit_timeout_frames = max(
            1,
            int(track_exit_timeout_frames),
        )

        self._confirmation_observations = max(
            1,
            int(confirmation_observations),
        )

        self._static_minimum_observations = max(
            2,
            int(static_minimum_observations),
        )

        self._static_minimum_duration_seconds = max(
            0.0,
            float(
                static_minimum_duration_seconds
            ),
        )

        self._static_maximum_displacement_pixels = max(
            0.0,
            float(
                static_maximum_displacement_pixels
            ),
        )

        self._static_maximum_path_distance_pixels = max(
            0.0,
            float(
                static_maximum_path_distance_pixels
            ),
        )

        self._static_maximum_area_change_ratio = max(
            1.0,
            float(
                static_maximum_area_change_ratio
            ),
        )

        self._suppress_static_tracks = bool(
            suppress_static_tracks
        )

        self._suppress_unconfirmed_tracks = bool(
            suppress_unconfirmed_tracks
        )

        self._device = (
            device
            if device is not None
            else self._select_device()
        )

        self._model: YOLO | None = None
        self._loaded = False

        self._track_histories: dict[
            int,
            VehicleTrackHistory,
        ] = {}

        self._active_track_ids: set[int] = set()
        self._completed_track_ids: set[int] = set()

        self._total_frames_processed = 0
        self._total_tracking_observations = 0

        self._total_confirmed_tracks = 0
        self._total_static_suspects = 0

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
                    "Vehicle model not found: "
                    f"{self._model_path}"
                )

            try:
                self._model = YOLO(
                    str(self._model_path)
                )

                self._loaded = True
                self._last_error = None

                with app_state._lock:
                    app_state.vehicle_model_loaded = (
                        True
                    )

                app_state.update_status_message(
                    "Vehicle tracking model loaded"
                )

            except Exception as exc:
                self._model = None
                self._loaded = False
                self._last_error = str(exc)

                with app_state._lock:
                    app_state.vehicle_model_loaded = (
                        False
                    )

                raise RuntimeError(
                    "Could not load tracking model: "
                    f"{exc}"
                ) from exc

    def reset(self) -> None:
        """
        Reset ByteTrack and all accumulated track history.

        Reloading the YOLO model clears the tracker state attached
        to the Ultralytics predictor.
        """

        with self._lock:
            self._track_histories.clear()
            self._active_track_ids.clear()
            self._completed_track_ids.clear()

            self._total_frames_processed = 0
            self._total_tracking_observations = 0

            self._total_confirmed_tracks = 0
            self._total_static_suspects = 0

            self._last_inference_time_ms = 0.0
            self._last_error = None

            if self._loaded:
                self._model = YOLO(
                    str(self._model_path)
                )

    def shutdown(self) -> None:
        with self._lock:
            self._model = None
            self._loaded = False

            with app_state._lock:
                app_state.vehicle_model_loaded = (
                    False
                )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            app_state.update_status_message(
                "Vehicle tracker shut down"
            )

    # ========================================================
    # Main tracking
    # ========================================================

    def track(
        self,
        frame: np.ndarray,
        *,
        frame_id: int,
        source_timestamp: float,
    ) -> VehicleTrackingResult:
        self._validate_frame(frame)

        with self._lock:
            if (
                not self._loaded
                or self._model is None
            ):
                raise RuntimeError(
                    "Vehicle tracker is not initialized."
                )

            frame_height, frame_width = (
                frame.shape[:2]
            )

            started_at = time.perf_counter()

            try:
                results = self._model.track(
                    source=frame,
                    persist=True,
                    tracker=self._tracker_config,
                    classes=list(
                        COCO_VEHICLE_CLASSES.keys()
                    ),
                    conf=(
                        self._confidence_threshold
                    ),
                    iou=self._iou_threshold,
                    imgsz=self._image_size,
                    device=self._device,
                    verbose=False,
                )

            except Exception as exc:
                self._last_error = str(exc)

                raise RuntimeError(
                    "Vehicle tracking failed: "
                    f"{exc}"
                ) from exc

            inference_time_ms = (
                time.perf_counter()
                - started_at
            ) * 1000.0

            raw_vehicles = (
                self._parse_tracking_result(
                    results=results,
                    frame_id=frame_id,
                    source_timestamp=(
                        source_timestamp
                    ),
                    frame_width=frame_width,
                    frame_height=frame_height,
                )
            )

            current_track_ids = {
                vehicle.track_id
                for vehicle in raw_vehicles
            }

            self._update_histories(
                raw_vehicles
            )

            self._update_exited_tracks(
                current_frame_id=frame_id,
                current_track_ids=(
                    current_track_ids
                ),
            )

            self._active_track_ids = {
                track_id
                for track_id, history
                in self._track_histories.items()
                if history.active
            }

            output_vehicles = (
                self._filter_output_vehicles(
                    raw_vehicles
                )
            )

            self._total_frames_processed += 1

            self._total_tracking_observations += len(
                raw_vehicles
            )

            self._total_confirmed_tracks = sum(
                1
                for history
                in self._track_histories.values()
                if history.confirmed
            )

            self._total_static_suspects = sum(
                1
                for history
                in self._track_histories.values()
                if history.static_suspect
            )

            self._last_inference_time_ms = (
                inference_time_ms
            )

            self._last_error = None

            return VehicleTrackingResult(
                frame_id=frame_id,
                source_timestamp=(
                    source_timestamp
                ),
                vehicles=tuple(
                    output_vehicles
                ),
                inference_time_ms=round(
                    inference_time_ms,
                    2,
                ),
                device=self._device,
            )

    def _parse_tracking_result(
        self,
        *,
        results: list[Any],
        frame_id: int,
        source_timestamp: float,
        frame_width: int,
        frame_height: int,
    ) -> list[TrackedVehicle]:
        vehicles: list[TrackedVehicle] = []

        if not results:
            return vehicles

        result = results[0]
        boxes = result.boxes

        if (
            boxes is None
            or len(boxes) == 0
            or boxes.id is None
        ):
            return vehicles

        coordinates = (
            boxes.xyxy.detach()
            .cpu()
            .numpy()
        )

        class_ids = (
            boxes.cls.detach()
            .cpu()
            .numpy()
            .astype(int)
        )

        confidences = (
            boxes.conf.detach()
            .cpu()
            .numpy()
        )

        track_ids = (
            boxes.id.detach()
            .cpu()
            .numpy()
            .astype(int)
        )

        for (
            coordinates_item,
            class_id,
            confidence,
            track_id,
        ) in zip(
            coordinates,
            class_ids,
            confidences,
            track_ids,
        ):
            if (
                class_id
                not in COCO_VEHICLE_CLASSES
            ):
                continue

            confidence_value = float(
                confidence
            )

            if (
                confidence_value
                < self._confidence_threshold
            ):
                continue

            x1, y1, x2, y2 = (
                coordinates_item.tolist()
            )

            x1 = max(
                0,
                min(
                    int(round(x1)),
                    frame_width - 1,
                ),
            )

            y1 = max(
                0,
                min(
                    int(round(y1)),
                    frame_height - 1,
                ),
            )

            x2 = max(
                0,
                min(
                    int(round(x2)),
                    frame_width,
                ),
            )

            y2 = max(
                0,
                min(
                    int(round(y2)),
                    frame_height,
                ),
            )

            if x2 <= x1 or y2 <= y1:
                continue

            width = x2 - x1
            height = y2 - y1
            area = width * height

            if area < self._minimum_box_area:
                continue

            vehicles.append(
                TrackedVehicle(
                    track_id=int(track_id),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    class_id=int(class_id),
                    class_name=(
                        COCO_VEHICLE_CLASSES[
                            int(class_id)
                        ]
                    ),
                    confidence=round(
                        confidence_value,
                        4,
                    ),
                    center_x=(
                        x1 + width // 2
                    ),
                    center_y=(
                        y1 + height // 2
                    ),
                    area=area,
                    frame_id=frame_id,
                    source_timestamp=(
                        source_timestamp
                    ),
                )
            )

        return vehicles

    def _filter_output_vehicles(
        self,
        vehicles: list[TrackedVehicle],
    ) -> list[TrackedVehicle]:
        filtered: list[TrackedVehicle] = []

        for vehicle in vehicles:
            history = self._track_histories.get(
                vehicle.track_id
            )

            if history is None:
                continue

            if (
                self._suppress_unconfirmed_tracks
                and not history.confirmed
            ):
                continue

            if (
                self._suppress_static_tracks
                and history.static_suspect
            ):
                continue

            filtered.append(vehicle)

        return filtered

    # ========================================================
    # Track histories
    # ========================================================

    def _update_histories(
        self,
        vehicles: list[TrackedVehicle],
    ) -> None:
        for vehicle in vehicles:
            history = self._track_histories.get(
                vehicle.track_id
            )

            if history is None:
                history = VehicleTrackHistory(
                    track_id=vehicle.track_id,
                    first_seen_frame=(
                        vehicle.frame_id
                    ),
                    last_seen_frame=(
                        vehicle.frame_id
                    ),
                    first_seen_seconds=(
                        vehicle.source_timestamp
                    ),
                    last_seen_seconds=(
                        vehicle.source_timestamp
                    ),
                )

                self._track_histories[
                    vehicle.track_id
                ] = history

            history.update(
                vehicle,
                confirmation_observations=(
                    self._confirmation_observations
                ),
                static_minimum_observations=(
                    self._static_minimum_observations
                ),
                static_minimum_duration_seconds=(
                    self
                    ._static_minimum_duration_seconds
                ),
                static_maximum_displacement_pixels=(
                    self
                    ._static_maximum_displacement_pixels
                ),
                static_maximum_path_distance_pixels=(
                    self
                    ._static_maximum_path_distance_pixels
                ),
                static_maximum_area_change_ratio=(
                    self
                    ._static_maximum_area_change_ratio
                ),
            )

            self._completed_track_ids.discard(
                vehicle.track_id
            )

    def _update_exited_tracks(
        self,
        *,
        current_frame_id: int,
        current_track_ids: set[int],
    ) -> None:
        for track_id, history in (
            self._track_histories.items()
        ):
            if track_id in current_track_ids:
                continue

            frames_missing = (
                current_frame_id
                - history.last_seen_frame
            )

            if (
                history.active
                and frames_missing
                >= self._track_exit_timeout_frames
            ):
                history.mark_exited()

                self._completed_track_ids.add(
                    track_id
                )

    def finalize_all_tracks(self) -> None:
        """
        Mark all remaining active tracks as exited.
        """

        with self._lock:
            for track_id, history in (
                self._track_histories.items()
            ):
                if history.active:
                    history.mark_exited()

                    self._completed_track_ids.add(
                        track_id
                    )

            self._active_track_ids.clear()

    # ========================================================
    # Drawing
    # ========================================================

    def draw_tracks(
        self,
        frame: np.ndarray,
        result: VehicleTrackingResult,
        *,
        copy_frame: bool = True,
    ) -> np.ndarray:
        output = (
            frame.copy()
            if copy_frame
            else frame
        )

        for vehicle in result.vehicles:
            history = self._track_histories.get(
                vehicle.track_id
            )

            confirmed = (
                history.confirmed
                if history is not None
                else False
            )

            static_suspect = (
                history.static_suspect
                if history is not None
                else False
            )

            cv2.rectangle(
                output,
                (vehicle.x1, vehicle.y1),
                (vehicle.x2, vehicle.y2),
                (255, 255, 255),
                2,
            )

            state_label = (
                "STATIC?"
                if static_suspect
                else (
                    "CONFIRMED"
                    if confirmed
                    else "NEW"
                )
            )

            label = (
                f"ID {vehicle.track_id} | "
                f"{vehicle.class_name.upper()} | "
                f"{vehicle.confidence:.2f} | "
                f"{state_label}"
            )

            text_size, baseline = (
                cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    2,
                )
            )

            text_width, text_height = (
                text_size
            )

            label_top = max(
                0,
                vehicle.y1
                - text_height
                - baseline
                - 8,
            )

            label_right = min(
                output.shape[1] - 1,
                vehicle.x1
                + text_width
                + 12,
            )

            cv2.rectangle(
                output,
                (vehicle.x1, label_top),
                (
                    label_right,
                    vehicle.y1,
                ),
                (20, 20, 20),
                -1,
            )

            cv2.putText(
                output,
                label,
                (
                    vehicle.x1 + 6,
                    max(
                        text_height + 2,
                        vehicle.y1 - 6,
                    ),
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (245, 245, 245),
                2,
                cv2.LINE_AA,
            )

        confirmed_tracks = sum(
            1
            for history
            in self._track_histories.values()
            if history.confirmed
        )

        static_suspects = sum(
            1
            for history
            in self._track_histories.values()
            if history.static_suspect
        )

        summary = (
            f"Current: "
            f"{result.active_vehicle_count} | "
            f"Active histories: "
            f"{len(self._active_track_ids)} | "
            f"Unique appearances: "
            f"{len(self._track_histories)} | "
            f"Confirmed: "
            f"{confirmed_tracks} | "
            f"Static?: "
            f"{static_suspects} | "
            f"{result.inference_time_ms:.1f} ms"
        )

        cv2.putText(
            output,
            summary,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return output

    # ========================================================
    # Public track access
    # ========================================================

    def get_track(
        self,
        track_id: int,
    ) -> VehicleTrackHistory | None:
        with self._lock:
            return self._track_histories.get(
                int(track_id)
            )

    def is_track_confirmed(
        self,
        track_id: int,
    ) -> bool:
        with self._lock:
            history = self._track_histories.get(
                int(track_id)
            )

            return bool(
                history is not None
                and history.confirmed
            )

    def is_track_static_suspect(
        self,
        track_id: int,
    ) -> bool:
        with self._lock:
            history = self._track_histories.get(
                int(track_id)
            )

            return bool(
                history is not None
                and history.static_suspect
            )

    def get_all_tracks(
        self,
    ) -> list[VehicleTrackHistory]:
        with self._lock:
            return list(
                self._track_histories.values()
            )

    def get_active_tracks(
        self,
    ) -> list[VehicleTrackHistory]:
        with self._lock:
            return [
                history
                for history
                in self._track_histories.values()
                if history.active
            ]

    def get_confirmed_tracks(
        self,
    ) -> list[VehicleTrackHistory]:
        with self._lock:
            return [
                history
                for history
                in self._track_histories.values()
                if history.confirmed
            ]

    def get_static_suspect_tracks(
        self,
    ) -> list[VehicleTrackHistory]:
        with self._lock:
            return [
                history
                for history
                in self._track_histories.values()
                if history.static_suspect
            ]

    def get_completed_tracks(
        self,
    ) -> list[VehicleTrackHistory]:
        with self._lock:
            return [
                history
                for history
                in self._track_histories.values()
                if history.exited
            ]

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "loaded": self._loaded,
                "model_path": str(
                    self._model_path
                ),
                "tracker_config": (
                    self._tracker_config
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
                "minimum_box_area": (
                    self._minimum_box_area
                ),
                "track_exit_timeout_frames": (
                    self
                    ._track_exit_timeout_frames
                ),
                "confirmation_observations": (
                    self
                    ._confirmation_observations
                ),
                "suppress_unconfirmed_tracks": (
                    self
                    ._suppress_unconfirmed_tracks
                ),
                "suppress_static_tracks": (
                    self
                    ._suppress_static_tracks
                ),
                "static_minimum_observations": (
                    self
                    ._static_minimum_observations
                ),
                "static_minimum_duration_seconds": (
                    self
                    ._static_minimum_duration_seconds
                ),
                "total_frames_processed": (
                    self._total_frames_processed
                ),
                "total_tracking_observations": (
                    self
                    ._total_tracking_observations
                ),
                "unique_appearances": len(
                    self._track_histories
                ),
                "active_tracks": len(
                    self._active_track_ids
                ),
                "confirmed_tracks": (
                    self._total_confirmed_tracks
                ),
                "static_suspect_tracks": (
                    self._total_static_suspects
                ),
                "completed_tracks": len(
                    self._completed_track_ids
                ),
                "last_inference_time_ms": round(
                    self
                    ._last_inference_time_ms,
                    2,
                ),
                "last_error": self._last_error,
            }

    # ========================================================
    # Utility
    # ========================================================

    @staticmethod
    def format_timestamp(
        seconds: float,
    ) -> str:
        total_seconds = max(
            0,
            int(seconds),
        )

        minutes = total_seconds // 60
        remaining_seconds = (
            total_seconds % 60
        )

        return (
            f"{minutes:02d}:"
            f"{remaining_seconds:02d}"
        )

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
                "Tracker expects a BGR "
                "colour frame."
            )

    @staticmethod
    def _resolve_tracker_config(
        tracker_config: str | Path,
    ) -> str:
        """
        Resolve a custom ByteTrack configuration.

        When config/bytetrack_vehicle.yaml does not yet exist,
        the tracker safely uses Ultralytics' built-in
        bytetrack.yaml.
        """

        configured = Path(
            tracker_config
        )

        if configured.is_absolute():
            if configured.is_file():
                return str(
                    configured.resolve()
                )

            return "bytetrack.yaml"

        backend_directory = (
            Path(__file__)
            .resolve()
            .parents[2]
        )

        backend_candidate = (
            backend_directory
            / configured
        )

        if backend_candidate.is_file():
            return str(
                backend_candidate.resolve()
            )

        current_candidate = (
            Path.cwd()
            / configured
        )

        if current_candidate.is_file():
            return str(
                current_candidate.resolve()
            )

        return "bytetrack.yaml"


vehicle_tracker = VehicleTracker()