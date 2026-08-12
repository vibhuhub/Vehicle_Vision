from __future__ import annotations

import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from app.core.state import app_state
from app.detection.vehicle_tracker import TrackedVehicle, VehicleTracker, VehicleTrackingResult
from app.recognition.ensemble_ocr import EnsembleOCREngine
from app.recognition.ensemble_ocr_result import EnsembleOCRResult
from app.recognition.image_quality import (
    ImageQualityAnalyzer,
    ImageQualityResult,
    image_quality_analyzer,
)
from app.recognition.ocr_engine import OCREngine
from app.recognition.ocr_result import OCRResult
from app.recognition.plate_color_classifier import (
    PlateColorClassifier,
    plate_color_classifier,
)
from app.recognition.plate_color_result import PlateColorResult
from app.recognition.plate_detector import PlateDetector
from app.recognition.plate_result import PlateDetection
from app.recognition.plate_validator import PlateValidationResult, PlateValidator
from app.recognition.vehicle_identity_manager import (
    VehicleGateEvent,
    VehicleIdentity,
    VehicleIdentityManager,
    VehicleIdentityUpdate,
)


@dataclass(frozen=True)
class TrackOCRReading:
    text: str
    raw_text: str
    confidence: float
    preprocessing: str
    plate_confidence: float
    plate_quality_score: float
    valid_individual_reading: bool
    corrected_text: str
    frame_id: int
    source_timestamp: float
    selected_engine: str = "easyocr"
    agreement_score: float = 0.0
    easyocr_text: str = ""
    easyocr_confidence: float = 0.0
    parseq_text: str = ""
    parseq_confidence: float = 0.0

    @property
    def evidence_weight(self) -> float:
        """Confidence-weighted evidence used by temporal consensus."""
        validation_bonus = (
            1.0
            if self.valid_individual_reading
            else 0.55
        )
        dual_engine_bonus = (
            1.0
            if self.selected_engine == "easyocr+parseq"
            else 0.88
        )
        score = (
            0.42 * max(0.0, min(self.confidence, 1.0))
            + 0.18 * max(0.0, min(self.plate_confidence, 1.0))
            + 0.18 * max(0.0, min(self.plate_quality_score, 1.0))
            + 0.22 * max(0.0, min(self.agreement_score, 1.0))
        )
        return max(
            0.0,
            min(
                score
                * validation_bonus
                * dual_engine_bonus,
                1.0,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["evidence_weight"] = round(
            self.evidence_weight,
            4,
        )
        return result


@dataclass(frozen=True)
class VehicleRecognition:
    track_id: int
    vehicle_type: str
    vehicle_confidence: float
    vehicle_box: tuple[int, int, int, int]
    plate_detected: bool
    plate_box: tuple[int, int, int, int] | None
    plate_detection_confidence: float
    raw_ocr_text: str
    recognized_text: str
    ocr_confidence: float
    easyocr_text: str
    easyocr_confidence: float
    parseq_text: str
    parseq_confidence: float
    ocr_selected_engine: str
    ocr_agreement_score: float
    combined_ocr_confidence: float
    plate_quality_score: float
    plate_blur_score: float
    plate_color: str
    plate_color_confidence: float
    power_type: str
    ev_confidence: float
    consensus_text: str
    consensus_votes: int
    consensus_confidence: float
    valid_plate: bool
    plate_pattern: str | None
    state_code: str | None
    district_code: str | None
    rejection_reason: str | None
    vehicle_id: int | None
    vehicle_status: str | None
    appearance_count: int
    gate_event_type: str | None
    gate_event_time: float | None
    gate_event_time_text: str | None
    in_time: float | None
    out_time: float | None
    frame_id: int
    source_timestamp: float
    recognition_attempts: int
    recognition_complete: bool
    processing_time_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrackRecognitionState:
    track_id: int
    vehicle_type: str
    first_seen_frame: int
    last_seen_frame: int
    first_seen_seconds: float
    last_seen_seconds: float
    attempts: int = 0
    plate_search_attempts: int = 0
    last_attempt_frame: int = -1
    last_attempt_seconds: float = -1.0
    largest_vehicle_area: int = 0
    last_attempt_vehicle_area: int = 0
    best_plate_confidence: float = 0.0
    best_plate_quality_score: float = 0.0
    best_ocr_confidence: float = 0.0
    best_raw_text: str = ""
    best_text: str = ""
    easyocr_text: str = ""
    easyocr_confidence: float = 0.0
    parseq_text: str = ""
    parseq_confidence: float = 0.0
    ocr_selected_engine: str = "none"
    ocr_agreement_score: float = 0.0
    combined_ocr_confidence: float = 0.0
    plate_blur_score: float = 0.0
    plate_color: str = "UNKNOWN"
    plate_color_confidence: float = 0.0
    power_type: str = "UNKNOWN"
    ev_confidence: float = 0.0
    consensus_text: str = ""
    consensus_votes: int = 0
    consensus_confidence: float = 0.0
    valid_plate: bool = False
    plate_pattern: str | None = None
    state_code: str | None = None
    district_code: str | None = None
    rejection_reason: str | None = None
    best_plate_box: tuple[int, int, int, int] | None = None
    best_plate_crop: np.ndarray | None = None
    ocr_readings: list[TrackOCRReading] = field(default_factory=list)
    recognition_complete: bool = False
    identity_registered: bool = False
    vehicle_id: int | None = None
    vehicle_status: str | None = None
    appearance_count: int = 0
    gate_event_type: str | None = None
    gate_event_time: float | None = None
    gate_event_time_text: str | None = None
    in_time: float | None = None
    out_time: float | None = None
    last_updated_at: float = field(default_factory=time.time)

    def update_seen(self, vehicle: TrackedVehicle) -> None:
        self.vehicle_type = vehicle.class_name
        self.last_seen_frame = vehicle.frame_id
        self.last_seen_seconds = vehicle.source_timestamp
        self.largest_vehicle_area = max(self.largest_vehicle_area, vehicle.area)
        self.last_updated_at = time.time()

    @property
    def successful_ocr_readings(self) -> int:
        return sum(1 for reading in self.ocr_readings if reading.text)

    def to_dict(self, *, include_crop: bool = False, include_readings: bool = True) -> dict[str, Any]:
        result: dict[str, Any] = {
            "track_id": self.track_id,
            "vehicle_type": self.vehicle_type,
            "first_seen_frame": self.first_seen_frame,
            "last_seen_frame": self.last_seen_frame,
            "first_seen_seconds": round(self.first_seen_seconds, 3),
            "last_seen_seconds": round(self.last_seen_seconds, 3),
            "attempts": self.attempts,
            "plate_search_attempts": self.plate_search_attempts,
            "last_attempt_seconds": round(self.last_attempt_seconds, 3),
            "successful_ocr_readings": self.successful_ocr_readings,
            "last_attempt_frame": self.last_attempt_frame,
            "largest_vehicle_area": self.largest_vehicle_area,
            "last_attempt_vehicle_area": self.last_attempt_vehicle_area,
            "best_plate_confidence": round(self.best_plate_confidence, 4),
            "best_plate_quality_score": round(self.best_plate_quality_score, 4),
            "best_ocr_confidence": round(self.best_ocr_confidence, 4),
            "best_raw_text": self.best_raw_text,
            "best_text": self.best_text,
            "easyocr_text": self.easyocr_text,
            "easyocr_confidence": round(self.easyocr_confidence, 4),
            "parseq_text": self.parseq_text,
            "parseq_confidence": round(self.parseq_confidence, 4),
            "ocr_selected_engine": self.ocr_selected_engine,
            "ocr_agreement_score": round(self.ocr_agreement_score, 4),
            "combined_ocr_confidence": round(self.combined_ocr_confidence, 4),
            "plate_blur_score": round(self.plate_blur_score, 4),
            "plate_color": self.plate_color,
            "plate_color_confidence": round(self.plate_color_confidence, 4),
            "power_type": self.power_type,
            "ev_confidence": round(self.ev_confidence, 4),
            "consensus_text": self.consensus_text,
            "consensus_votes": self.consensus_votes,
            "consensus_confidence": round(self.consensus_confidence, 4),
            "valid_plate": self.valid_plate,
            "plate_pattern": self.plate_pattern,
            "state_code": self.state_code,
            "district_code": self.district_code,
            "rejection_reason": self.rejection_reason,
            "best_plate_box": self.best_plate_box,
            "recognition_complete": self.recognition_complete,
            "identity_registered": self.identity_registered,
            "vehicle_id": self.vehicle_id,
            "vehicle_status": self.vehicle_status,
            "appearance_count": self.appearance_count,
            "gate_event_type": self.gate_event_type,
            "gate_event_time": self.gate_event_time,
            "gate_event_time_text": self.gate_event_time_text,
            "in_time": self.in_time,
            "out_time": self.out_time,
            "last_updated_at": self.last_updated_at,
        }
        if include_readings:
            result["ocr_readings"] = [reading.to_dict() for reading in self.ocr_readings]
        if include_crop:
            result["best_plate_crop_shape"] = list(self.best_plate_crop.shape) if self.best_plate_crop is not None else None
        return result


@dataclass(frozen=True)
class RecognitionFrameResult:
    frame_id: int
    source_timestamp: float
    tracking_result: VehicleTrackingResult
    recognitions: tuple[VehicleRecognition, ...]
    total_processing_time_ms: float

    @property
    def tracked_vehicle_count(self) -> int:
        return len(self.tracking_result.vehicles)

    @property
    def recognized_vehicle_count(self) -> int:
        return len(self.recognitions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "source_timestamp": round(self.source_timestamp, 3),
            "tracked_vehicle_count": self.tracked_vehicle_count,
            "recognized_vehicle_count": self.recognized_vehicle_count,
            "total_processing_time_ms": round(self.total_processing_time_ms, 2),
            "tracking": self.tracking_result.to_dict(),
            "recognitions": [recognition.to_dict() for recognition in self.recognitions],
        }


class RecognitionManager:
    def __init__(
        self,
        *,
        vehicle_tracker: VehicleTracker | None = None,
        plate_detector: PlateDetector | None = None,
        ocr_engine: OCREngine | None = None,
        ensemble_ocr: EnsembleOCREngine | None = None,
        image_quality_analyzer_instance: ImageQualityAnalyzer | None = None,
        plate_color_classifier_instance: PlateColorClassifier | None = None,
        plate_validator: PlateValidator | None = None,
        identity_manager: VehicleIdentityManager | None = None,
        recognition_interval_frames: int = 8,
        maximum_attempts_per_track: int = 30,
        minimum_vehicle_area: int = 8_000,
        vehicle_growth_retry_ratio: float = 1.15,
        require_confirmed_tracks: bool = True,
        reject_static_suspect_tracks: bool = True,
        fuzzy_similarity_threshold: float = 0.78,
        minimum_consensus_votes: int = 2,
        completion_consensus_confidence: float = 0.60,
        completion_minimum_best_ocr_confidence: float = 0.35,
        completion_ocr_confidence: float | None = None,
        single_reading_completion_confidence: float = 0.92,
        minimum_retry_seconds: float = 0.20,
        maximum_plate_search_attempts: int = 120,
        maximum_ocr_history_per_track: int = 60,
        exact_vote_margin: float = 0.18,
        save_attempt_crops: bool = True,
        attempt_crop_directory: str | Path | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._vehicle_tracker = vehicle_tracker or VehicleTracker(
            tracker_config="config/bytetrack_vehicle.yaml",
            confidence_threshold=0.40,
            iou_threshold=0.50,
            image_size=640,
            minimum_box_area=400,
            track_exit_timeout_frames=90,
            confirmation_observations=5,
            suppress_unconfirmed_tracks=False,
            suppress_static_tracks=False,
        )
        self._plate_detector = plate_detector or PlateDetector(
            confidence_threshold=0.20,
            iou_threshold=0.45,
            image_size=960,
            minimum_plate_area=60,
            minimum_aspect_ratio=1.40,
            maximum_aspect_ratio=8.50,
            minimum_relative_width=0.06,
            maximum_relative_width=0.90,
            minimum_relative_height=0.025,
            maximum_relative_height=0.45,
            minimum_vertical_center_ratio=0.30,
            maximum_vertical_center_ratio=0.98,
            vehicle_padding_ratio=0.06,
            maximum_vehicle_padding_pixels=60,
            duplicate_iou_threshold=0.65,
            maximum_candidates_per_vehicle=3,
        )
        self._ocr_engine = ocr_engine or OCREngine(
            gpu=False,
            minimum_confidence=0.10,
            minimum_text_length=3,
            maximum_text_length=15,
            early_stop_confidence=0.88,
            early_stop_minimum_length=8,
            minimum_candidate_area=20,
        )
        self._plate_validator = plate_validator or PlateValidator(
            minimum_length=8,
            maximum_length=11,
            minimum_ocr_confidence=0.20,
            allow_legacy_state_codes=True,
            reject_numeric_only=True,
            reject_alpha_only=True,
            enable_position_correction=True,
            maximum_corrections=4,
        )
        self._ensemble_ocr = ensemble_ocr or EnsembleOCREngine(
            easyocr_engine=self._ocr_engine,
            validator=self._plate_validator,
        )
        self._image_quality_analyzer = (
            image_quality_analyzer_instance
            or image_quality_analyzer
        )
        self._plate_color_classifier = (
            plate_color_classifier_instance
            or plate_color_classifier
        )
        self._identity_manager = identity_manager or VehicleIdentityManager(minimum_event_gap_seconds=2.0)
        self._recognition_interval_frames = max(1, int(recognition_interval_frames))
        self._maximum_attempts_per_track = max(1, int(maximum_attempts_per_track))
        self._minimum_vehicle_area = max(0, int(minimum_vehicle_area))
        self._vehicle_growth_retry_ratio = max(1.0, float(vehicle_growth_retry_ratio))
        self._require_confirmed_tracks = bool(require_confirmed_tracks)
        self._reject_static_suspect_tracks = bool(reject_static_suspect_tracks)
        self._fuzzy_similarity_threshold = self._validate_fraction(fuzzy_similarity_threshold, "fuzzy_similarity_threshold")
        self._minimum_consensus_votes = max(2, int(minimum_consensus_votes))
        self._completion_consensus_confidence = self._validate_fraction(completion_consensus_confidence, "completion_consensus_confidence")
        resolved_completion_ocr_confidence = (
            completion_minimum_best_ocr_confidence
            if completion_ocr_confidence is None
            else completion_ocr_confidence
        )
        self._completion_minimum_best_ocr_confidence = self._validate_fraction(
            resolved_completion_ocr_confidence,
            "completion_ocr_confidence",
        )
        self._single_reading_completion_confidence = self._validate_fraction(
            single_reading_completion_confidence,
            "single_reading_completion_confidence",
        )
        self._minimum_retry_seconds = max(0.0, float(minimum_retry_seconds))
        self._maximum_plate_search_attempts = max(
            self._maximum_attempts_per_track,
            int(maximum_plate_search_attempts),
        )
        self._maximum_ocr_history_per_track = max(
            6,
            int(maximum_ocr_history_per_track),
        )
        self._exact_vote_margin = self._validate_fraction(
            exact_vote_margin,
            "exact_vote_margin",
        )
        self._save_attempt_crops = bool(save_attempt_crops)
        backend_directory = Path(__file__).resolve().parents[2]
        self._attempt_crop_directory = Path(attempt_crop_directory) if attempt_crop_directory is not None else backend_directory / "outputs" / "recognition_attempts"
        self._track_states: dict[int, TrackRecognitionState] = {}
        self._initialized = False
        self._total_frames_processed = 0
        self._total_recognition_attempts = 0
        self._total_plate_detections = 0
        self._total_successful_ocr_reads = 0
        self._total_valid_consensus_results = 0
        self._total_identity_updates = 0
        self._total_gate_events = 0
        self._last_processing_time_ms = 0.0
        self._last_error: str | None = None

    def initialize(self) -> None:
        with self._lock:
            if self._initialized:
                return
            try:
                app_state.update_status_message("Loading vehicle tracker")
                self._vehicle_tracker.initialize()
                app_state.update_status_message("Loading plate detector")
                self._plate_detector.initialize()
                app_state.update_status_message("Loading EasyOCR + PARSeq ensemble")
                self._ensemble_ocr.initialize()
                if self._save_attempt_crops:
                    self._attempt_crop_directory.mkdir(parents=True, exist_ok=True)
                self._initialized = True
                self._last_error = None
                app_state.update_status_message("Recognition manager ready")
            except Exception as exc:
                self._last_error = str(exc)
                self.shutdown()
                raise RuntimeError(f"Could not initialize recognition manager: {exc}") from exc

    def restore_identity_state(
        self,
        *,
        vehicles: list[Any],
        events: list[Any],
        appearances_by_vehicle: dict[int, list[Any]],
    ) -> None:
        """Restore persistent vehicle/event identity state after startup or reset."""

        with self._lock:
            self._identity_manager.restore_from_records(
                vehicles=vehicles,
                events=events,
                appearances_by_vehicle=appearances_by_vehicle,
            )
            identity_status = self._identity_manager.status()
            self._total_identity_updates = int(identity_status["unique_vehicles"])
            self._total_gate_events = int(identity_status["total_events"])

    def reset(self) -> None:
        with self._lock:
            self._vehicle_tracker.reset()
            if hasattr(self._plate_detector, "reset_statistics"):
                self._plate_detector.reset_statistics()
            if hasattr(self._ocr_engine, "reset_statistics"):
                self._ocr_engine.reset_statistics()
            parseq_component = getattr(self._ensemble_ocr, "_parseq", None)
            if parseq_component is not None and hasattr(parseq_component, "reset_statistics"):
                parseq_component.reset_statistics()
            self._identity_manager.reset()
            self._track_states.clear()
            self._total_frames_processed = 0
            self._total_recognition_attempts = 0
            self._total_plate_detections = 0
            self._total_successful_ocr_reads = 0
            self._total_valid_consensus_results = 0
            self._total_identity_updates = 0
            self._total_gate_events = 0
            self._last_processing_time_ms = 0.0
            self._last_error = None
            app_state.reset_latest_result()
            app_state.reset_statistics()
            app_state.update_status_message("Recognition manager reset")

    def shutdown(self) -> None:
        with self._lock:
            for component in (self._ensemble_ocr, self._plate_detector, self._vehicle_tracker):
                try:
                    component.shutdown()
                except Exception:
                    pass
            self._initialized = False
            app_state.update_status_message("Recognition manager shut down")

    def process(
        self,
        frame: np.ndarray,
        *,
        frame_id: int,
        source_timestamp: float,
        vehicle_filter: Callable[[TrackedVehicle], bool] | None = None,
    ) -> RecognitionFrameResult:
        self._validate_frame(frame)
        with self._lock:
            if not self._initialized:
                raise RuntimeError("Recognition manager is not initialized.")
            started_at = time.perf_counter()
            try:
                tracking_result = self._vehicle_tracker.track(frame, frame_id=frame_id, source_timestamp=source_timestamp)
                eligible_vehicles = tuple(
                    vehicle
                    for vehicle in tracking_result.vehicles
                    if vehicle_filter is None or vehicle_filter(vehicle)
                )
                app_state.increment_detected_vehicle_count(len(eligible_vehicles))
                self._update_visible_identity_tracks(eligible_vehicles)
                recognitions: list[VehicleRecognition] = []
                for vehicle in eligible_vehicles:
                    state = self._get_or_create_state(vehicle)
                    state.update_seen(vehicle)
                    if not self._should_attempt_recognition(vehicle, state):
                        continue
                    recognitions.append(self._recognize_vehicle(frame, vehicle, state))
                self._mark_exited_identity_tracks_inactive()
                processing_time_ms = (time.perf_counter() - started_at) * 1000.0
                self._total_frames_processed += 1
                self._last_processing_time_ms = processing_time_ms
                self._last_error = None
                return RecognitionFrameResult(
                    frame_id=frame_id,
                    source_timestamp=source_timestamp,
                    tracking_result=tracking_result,
                    recognitions=tuple(recognitions),
                    total_processing_time_ms=round(processing_time_ms, 2),
                )
            except Exception as exc:
                self._last_error = str(exc)
                raise RuntimeError(f"Recognition processing failed: {exc}") from exc

    def _update_visible_identity_tracks(self, vehicles: tuple[TrackedVehicle, ...]) -> None:
        for vehicle in vehicles:
            identity = self._identity_manager.update_track_seen(
                track_id=vehicle.track_id,
                source_timestamp=vehicle.source_timestamp,
                vehicle_type=vehicle.class_name,
            )
            if identity is None:
                continue
            state = self._track_states.get(vehicle.track_id)
            if state is not None:
                self._apply_identity_to_state(state, identity, event=None)

    def _mark_exited_identity_tracks_inactive(self) -> None:
        for history in self._vehicle_tracker.get_completed_tracks():
            self._identity_manager.mark_track_inactive(history.track_id)

    def _register_final_identity(self, *, state: TrackRecognitionState, vehicle: TrackedVehicle) -> VehicleIdentityUpdate | None:
        if not state.valid_plate or not state.best_text:
            return None
        if state.identity_registered:
            identity = self._identity_manager.get_by_track_id(vehicle.track_id)
            if identity is not None:
                self._apply_identity_to_state(
                    state,
                    identity,
                    event=self._identity_manager.get_event_by_track_id(vehicle.track_id),
                )
            return None
        update = self._identity_manager.update(
            track_id=vehicle.track_id,
            plate=state.best_text,
            source_timestamp=state.first_seen_seconds,
            vehicle_type=vehicle.class_name,
        )
        state.identity_registered = True
        self._apply_identity_to_state(state, update.identity, event=update.event)
        self._total_identity_updates += 1
        if update.event_created:
            self._total_gate_events += 1
        return update

    @staticmethod
    def _apply_identity_to_state(state: TrackRecognitionState, identity: VehicleIdentity, event: VehicleGateEvent | None) -> None:
        state.vehicle_id = identity.vehicle_id
        state.vehicle_status = identity.current_status
        state.appearance_count = identity.appearance_count
        state.in_time = identity.last_in_time
        state.out_time = identity.last_out_time
        if event is not None:
            state.gate_event_type = event.event_type
            state.gate_event_time = event.source_timestamp
            state.gate_event_time_text = event.event_time_text
        state.last_updated_at = time.time()

    def _get_or_create_state(self, vehicle: TrackedVehicle) -> TrackRecognitionState:
        state = self._track_states.get(vehicle.track_id)
        if state is None:
            state = TrackRecognitionState(
                track_id=vehicle.track_id,
                vehicle_type=vehicle.class_name,
                first_seen_frame=vehicle.frame_id,
                last_seen_frame=vehicle.frame_id,
                first_seen_seconds=vehicle.source_timestamp,
                last_seen_seconds=vehicle.source_timestamp,
                largest_vehicle_area=vehicle.area,
            )
            self._track_states[vehicle.track_id] = state
        return state

    def _should_attempt_recognition(
        self,
        vehicle: TrackedVehicle,
        state: TrackRecognitionState,
    ) -> bool:
        """
        Decide when to sample a live track.

        Plate-search failures do not consume the OCR-attempt budget. This is
        important for live cameras because a vehicle may enter the ROI before
        its plate is large or front-facing enough to read.
        """
        if state.recognition_complete:
            return False

        if state.attempts >= self._maximum_attempts_per_track:
            return False

        if state.plate_search_attempts >= self._maximum_plate_search_attempts:
            return False

        if vehicle.area < self._minimum_vehicle_area:
            return False

        track_history = self._vehicle_tracker.get_track(vehicle.track_id)
        if track_history is None:
            return False

        if self._require_confirmed_tracks and not track_history.confirmed:
            return False

        if (
            self._reject_static_suspect_tracks
            and track_history.static_suspect
        ):
            return False

        if state.last_attempt_frame < 0:
            return True

        frames_since_last_attempt = (
            vehicle.frame_id - state.last_attempt_frame
        )
        seconds_since_last_attempt = (
            vehicle.source_timestamp - state.last_attempt_seconds
            if state.last_attempt_seconds >= 0.0
            else float("inf")
        )

        regular_interval_reached = (
            frames_since_last_attempt
            >= self._recognition_interval_frames
            and seconds_since_last_attempt
            >= self._minimum_retry_seconds
        )

        previous_attempt_area = max(
            state.last_attempt_vehicle_area,
            1,
        )
        vehicle_grew = (
            vehicle.area
            >= previous_attempt_area
            * self._vehicle_growth_retry_ratio
            and seconds_since_last_attempt
            >= self._minimum_retry_seconds
        )

        return regular_interval_reached or vehicle_grew

    def _recognize_vehicle(self, frame: np.ndarray, vehicle: TrackedVehicle, state: TrackRecognitionState) -> VehicleRecognition:
        attempt_started_at = time.perf_counter()

        # Plate search and OCR use separate budgets. A live vehicle can enter
        # the ROI before its plate is sufficiently large or front-facing.
        state.plate_search_attempts += 1
        state.last_attempt_frame = vehicle.frame_id
        state.last_attempt_seconds = vehicle.source_timestamp
        state.last_attempt_vehicle_area = vehicle.area

        track_plate_result = self._plate_detector.detect_for_vehicle(frame, vehicle)
        best_plate = track_plate_result.best_plate

        if best_plate is None:
            state.rejection_reason = "No plate detected"
            return self._build_recognition(
                vehicle=vehicle,
                state=state,
                plate=None,
                ocr_result=None,
                validation_result=None,
                ensemble_result=None,
                quality_result=None,
                color_result=None,
                processing_started_at=attempt_started_at,
                attempt_rejection_reason="No plate detected",
            )

        state.attempts += 1
        self._total_recognition_attempts += 1
        self._total_plate_detections += 1
        quality_result = self._image_quality_analyzer.analyze(best_plate.plate_crop)
        color_result = self._plate_color_classifier.classify(best_plate.plate_crop)
        plate_quality_score = quality_result.overall_score
        self._save_attempt_crop(plate=best_plate, state=state)

        ensemble_result = self._ensemble_ocr.recognize_plate(best_plate)
        ocr_result = self._ensemble_to_ocr_result(
            ensemble_result,
            plate=best_plate,
        )

        if ocr_result.success:
            self._total_successful_ocr_reads += 1

        validation_result = self._plate_validator.validate_ocr_result(ocr_result)

        self._record_ocr_reading(
            state=state,
            plate=best_plate,
            plate_quality_score=plate_quality_score,
            ocr_result=ocr_result,
            validation_result=validation_result,
            ensemble_result=ensemble_result,
        )

        self._update_best_plate_candidate(
            state=state,
            plate=best_plate,
            plate_quality_score=plate_quality_score,
            ocr_result=ocr_result,
            validation_result=validation_result,
            ensemble_result=ensemble_result,
            quality_result=quality_result,
            color_result=color_result,
        )

        self._update_consensus(state)
        identity_update = (
            self._register_final_identity(state=state, vehicle=vehicle)
            if state.recognition_complete
            else None
        )

        return self._build_recognition(
            vehicle=vehicle,
            state=state,
            plate=best_plate,
            ocr_result=ocr_result,
            validation_result=validation_result,
            ensemble_result=ensemble_result,
            quality_result=quality_result,
            color_result=color_result,
            processing_started_at=attempt_started_at,
            attempt_rejection_reason=validation_result.rejection_reason,
            identity_update=identity_update,
        )

    def _ensemble_to_ocr_result(
        self,
        ensemble_result: EnsembleOCRResult,
        *,
        plate: PlateDetection,
    ) -> OCRResult:
        """Adapt the dual-recognizer output to the existing temporal-consensus model."""

        if ensemble_result.final_text:
            text = ensemble_result.final_text
            raw_text = ensemble_result.final_text
            confidence = ensemble_result.combined_confidence
            preprocessing = ensemble_result.selected_engine
        else:
            easy = ensemble_result.easyocr
            parseq = ensemble_result.parseq
            selected = parseq if parseq.confidence >= easy.confidence else easy
            text = selected.text
            raw_text = selected.raw_text
            confidence = selected.confidence
            preprocessing = selected.engine

        return OCRResult(
            track_id=plate.track_id,
            frame_id=plate.frame_id,
            source_timestamp=plate.source_timestamp,
            text=text,
            raw_text=raw_text,
            confidence=confidence,
            preprocessing=preprocessing,
            candidates=(),
            processing_time_ms=ensemble_result.processing_time_ms,
            success=bool(text),
        )

    def _record_ocr_reading(
        self,
        *,
        state: TrackRecognitionState,
        plate: PlateDetection,
        plate_quality_score: float,
        ocr_result: OCRResult,
        validation_result: PlateValidationResult,
        ensemble_result: EnsembleOCRResult,
    ) -> None:
        if not ocr_result.text:
            return

        state.ocr_readings.append(
            TrackOCRReading(
                text=ocr_result.text,
                raw_text=ocr_result.raw_text,
                confidence=ocr_result.confidence,
                preprocessing=ocr_result.preprocessing,
                plate_confidence=plate.confidence,
                plate_quality_score=plate_quality_score,
                valid_individual_reading=validation_result.valid,
                corrected_text=validation_result.corrected_text,
                frame_id=plate.frame_id,
                source_timestamp=plate.source_timestamp,
                selected_engine=ensemble_result.selected_engine,
                agreement_score=ensemble_result.agreement_score,
                easyocr_text=ensemble_result.easyocr.text,
                easyocr_confidence=ensemble_result.easyocr.confidence,
                parseq_text=ensemble_result.parseq.text,
                parseq_confidence=ensemble_result.parseq.confidence,
            )
        )

        if (
            len(state.ocr_readings)
            > self._maximum_ocr_history_per_track
        ):
            state.ocr_readings = state.ocr_readings[
                -self._maximum_ocr_history_per_track:
            ]

    def _update_best_plate_candidate(
        self,
        *,
        state: TrackRecognitionState,
        plate: PlateDetection,
        plate_quality_score: float,
        ocr_result: OCRResult,
        validation_result: PlateValidationResult,
        ensemble_result: EnsembleOCRResult,
        quality_result: ImageQualityResult,
        color_result: PlateColorResult,
    ) -> None:
        candidate_score = (
            plate.confidence * 0.20
            + plate_quality_score * 0.20
            + ocr_result.confidence * 0.25
            + ensemble_result.agreement_score * 0.15
            + ensemble_result.combined_confidence * 0.20
        )
        existing_score = (
            state.best_plate_confidence * 0.20
            + state.best_plate_quality_score * 0.20
            + state.best_ocr_confidence * 0.25
            + state.ocr_agreement_score * 0.15
            + state.combined_ocr_confidence * 0.20
        )

        if candidate_score <= existing_score:
            return

        state.best_plate_confidence = plate.confidence
        state.best_plate_quality_score = plate_quality_score
        state.best_ocr_confidence = ocr_result.confidence
        state.best_raw_text = ocr_result.raw_text

        # Invalid words and partial OCR remain diagnostic data only.
        # Public best_text changes only after Indian plate validation.
        if validation_result.valid:
            state.best_text = validation_result.corrected_text

        state.easyocr_text = ensemble_result.easyocr.text
        state.easyocr_confidence = ensemble_result.easyocr.confidence
        state.parseq_text = ensemble_result.parseq.text
        state.parseq_confidence = ensemble_result.parseq.confidence
        state.ocr_selected_engine = ensemble_result.selected_engine
        state.ocr_agreement_score = ensemble_result.agreement_score
        state.combined_ocr_confidence = ensemble_result.combined_confidence
        state.plate_blur_score = quality_result.blur_score
        state.plate_color = color_result.plate_color
        state.plate_color_confidence = color_result.color_confidence
        state.power_type = color_result.power_type
        state.ev_confidence = color_result.ev_confidence
        state.rejection_reason = validation_result.rejection_reason
        state.best_plate_box = plate.frame_box()
        state.best_plate_crop = plate.plate_crop.copy()
        state.last_updated_at = time.time()

    def _update_consensus(
        self,
        state: TrackRecognitionState,
    ) -> None:
        """
        Finalize one stable registration for recorded and live sources.

        Priority:
        1. confidence-weighted exact validated voting;
        2. strict one-frame EasyOCR + PARSeq exact agreement;
        3. validated character-level temporal consensus.
        """
        usable_readings = [
            reading
            for reading in state.ocr_readings
            if 8 <= len(
                self._plate_validator.clean_text(
                    reading.corrected_text
                    or reading.text
                )
            ) <= 11
        ]

        if not usable_readings:
            state.valid_plate = False
            state.recognition_complete = False
            return

        validated_readings = [
            reading
            for reading in usable_readings
            if reading.valid_individual_reading
            and reading.corrected_text
        ]

        weighted_votes: dict[str, float] = defaultdict(float)
        vote_counts: Counter[str] = Counter()
        exact_groups: dict[
            str,
            list[TrackOCRReading],
        ] = defaultdict(list)

        for reading in validated_readings:
            normalized = self._plate_validator.clean_text(
                reading.corrected_text
            )
            if not normalized:
                continue

            weighted_votes[normalized] += (
                reading.evidence_weight
            )
            vote_counts[normalized] += 1
            exact_groups[normalized].append(reading)

        if weighted_votes:
            ranked = sorted(
                weighted_votes.items(),
                key=lambda item: item[1],
                reverse=True,
            )
            exact_text, exact_weight = ranked[0]
            runner_up_weight = (
                ranked[1][1]
                if len(ranked) > 1
                else 0.0
            )
            exact_group = exact_groups[exact_text]
            exact_count = vote_counts[exact_text]
            exact_confidence = (
                self._calculate_consensus_confidence(
                    exact_group,
                    exact_text,
                )
            )
            strongest = max(
                reading.confidence
                for reading in exact_group
            )
            winner_margin = (
                exact_weight - runner_up_weight
            )

            if (
                exact_count
                >= self._minimum_consensus_votes
                and exact_confidence
                >= self._completion_consensus_confidence
                and strongest
                >= self._completion_minimum_best_ocr_confidence
                and (
                    runner_up_weight == 0.0
                    or winner_margin
                    >= self._exact_vote_margin
                )
            ):
                validation = (
                    self._plate_validator.validate_text(
                        exact_text,
                        ocr_confidence=max(
                            exact_confidence,
                            strongest,
                        ),
                    )
                )
                if validation.valid:
                    self._finalize_consensus_state(
                        state,
                        validation,
                        votes=exact_count,
                        confidence=exact_confidence,
                    )
                    return

        if len(usable_readings) == 1:
            if self._complete_from_strong_individual_reading(
                state,
                usable_readings[0],
            ):
                return

            state.valid_plate = False
            state.recognition_complete = False
            state.rejection_reason = (
                "Waiting for another stable OCR observation"
            )
            return

        similar_groups = self._group_similar_readings(
            usable_readings
        )
        if not similar_groups:
            state.valid_plate = False
            state.recognition_complete = False
            return

        best_group = max(
            similar_groups,
            key=self._group_score,
        )
        consensus_text = self._build_character_consensus(
            best_group
        )
        if not consensus_text:
            state.valid_plate = False
            state.recognition_complete = False
            return

        consensus_votes = len(best_group)
        consensus_confidence = (
            self._calculate_consensus_confidence(
                best_group,
                consensus_text,
            )
        )
        strongest_ocr_confidence = max(
            (
                reading.confidence
                for reading in best_group
            ),
            default=0.0,
        )

        validation_confidence = max(
            consensus_confidence,
            strongest_ocr_confidence,
        )
        consensus_validation = (
            self._plate_validator.validate_text(
                consensus_text,
                ocr_confidence=validation_confidence,
            )
        )

        if not consensus_validation.valid:
            alternative = (
                self._best_validated_text_in_group(
                    best_group
                )
            )
            if alternative:
                alternative_validation = (
                    self._plate_validator.validate_text(
                        alternative,
                        ocr_confidence=validation_confidence,
                    )
                )
                if alternative_validation.valid:
                    consensus_text = alternative
                    consensus_validation = (
                        alternative_validation
                    )

        state.consensus_text = (
            consensus_validation.corrected_text
            if consensus_validation.valid
            else consensus_text
        )
        state.consensus_votes = consensus_votes
        state.consensus_confidence = (
            consensus_confidence
        )

        if (
            not consensus_validation.valid
            or consensus_votes < max(
                3,
                self._minimum_consensus_votes,
            )
            or consensus_confidence
            < self._completion_consensus_confidence
            or strongest_ocr_confidence
            < self._completion_minimum_best_ocr_confidence
        ):
            state.valid_plate = False
            state.recognition_complete = False
            state.rejection_reason = (
                consensus_validation.rejection_reason
                if not consensus_validation.valid
                else "Waiting for stable temporal consensus"
            )
            return

        self._finalize_consensus_state(
            state,
            consensus_validation,
            votes=consensus_votes,
            confidence=consensus_confidence,
        )

    def _finalize_consensus_state(
        self,
        state: TrackRecognitionState,
        validation: PlateValidationResult,
        *,
        votes: int,
        confidence: float,
    ) -> None:
        """
        Commit a validated temporal-consensus plate to the track state.

        _update_consensus() calls this method once its vote/confidence
        requirements have been satisfied. Keeping finalization in one helper
        ensures the exact-vote and character-consensus paths update the same
        fields and counters.
        """
        if not validation.valid:
            state.valid_plate = False
            state.recognition_complete = False
            state.rejection_reason = validation.rejection_reason
            return

        resolved_text = self._plate_validator.clean_text(
            validation.corrected_text or ""
        )
        if not resolved_text:
            state.valid_plate = False
            state.recognition_complete = False
            state.rejection_reason = "Validated plate text is empty"
            return

        was_already_valid = state.valid_plate

        state.best_text = resolved_text
        state.consensus_text = resolved_text
        state.consensus_votes = max(1, int(votes))
        state.consensus_confidence = max(
            0.0,
            min(float(confidence), 1.0),
        )
        state.valid_plate = True
        state.plate_pattern = validation.pattern_name
        state.state_code = validation.state_code
        state.district_code = validation.district_code
        state.rejection_reason = None
        state.recognition_complete = True
        state.last_updated_at = time.time()

        if not was_already_valid:
            self._total_valid_consensus_results += 1
            app_state.increment_recognized_plate_count()

    def _complete_from_strong_individual_reading(
        self,
        state: TrackRecognitionState,
        reading: TrackOCRReading,
    ) -> bool:
        if not reading.valid_individual_reading:
            return False

        dual_exact_agreement = (
            reading.selected_engine == "easyocr+parseq"
            and reading.agreement_score >= 0.98
            and bool(reading.easyocr_text)
            and reading.easyocr_text == reading.parseq_text
        )

        if not dual_exact_agreement:
            return False

        if reading.confidence < self._single_reading_completion_confidence:
            return False

        resolved_text = self._plate_validator.clean_text(
            reading.corrected_text or reading.text
        )

        validation = self._plate_validator.validate_text(
            resolved_text,
            ocr_confidence=reading.confidence,
        )

        if not validation.valid:
            return False

        was_already_valid = state.valid_plate

        state.best_text = validation.corrected_text
        state.consensus_text = validation.corrected_text
        state.consensus_votes = 1
        state.consensus_confidence = reading.confidence
        state.best_ocr_confidence = max(
            state.best_ocr_confidence,
            reading.confidence,
        )
        state.valid_plate = True
        state.plate_pattern = validation.pattern_name
        state.state_code = validation.state_code
        state.district_code = validation.district_code
        state.rejection_reason = None
        state.recognition_complete = True

        if not was_already_valid:
            self._total_valid_consensus_results += 1
            app_state.increment_recognized_plate_count()

        return True

    def _group_similar_readings(self, readings: list[TrackOCRReading]) -> list[list[TrackOCRReading]]:
        groups: list[list[TrackOCRReading]] = []
        ordered = sorted(readings, key=lambda reading: (reading.confidence, reading.plate_quality_score), reverse=True)
        for reading in ordered:
            placed = False
            for group in groups:
                representative = group[0].corrected_text or group[0].text
                current_text = reading.corrected_text or reading.text
                if self._text_similarity(current_text, representative) >= self._fuzzy_similarity_threshold:
                    group.append(reading)
                    placed = True
                    break
            if not placed:
                groups.append([reading])
        return groups

    def _group_score(
        self,
        readings: list[TrackOCRReading],
    ) -> float:
        if not readings:
            return 0.0

        return sum(
            reading.evidence_weight
            for reading in readings
        ) + len(readings) * 0.35

    def _build_character_consensus(self, readings: list[TrackOCRReading]) -> str:
        cleaned_readings: list[tuple[str, float]] = []
        for reading in readings:
            text = self._plate_validator.clean_text(reading.corrected_text or reading.text)
            if not 8 <= len(text) <= 11:
                continue
            weight = max(0.05, reading.confidence * 0.60 + reading.plate_confidence * 0.20 + reading.plate_quality_score * 0.20)
            cleaned_readings.append((text, weight))
        if not cleaned_readings:
            return ""
        length_votes: defaultdict[int, float] = defaultdict(float)
        for text, weight in cleaned_readings:
            length_votes[len(text)] += weight
        preferred_length = max(length_votes, key=length_votes.get)
        aligned_readings: list[tuple[str, float]] = []
        for text, weight in cleaned_readings:
            if len(text) > preferred_length:
                text = text[-preferred_length:]
            aligned_readings.append((text.rjust(preferred_length, "_"), weight))
        consensus_characters: list[str] = []
        for position in range(preferred_length):
            character_weights: defaultdict[str, float] = defaultdict(float)
            for text, weight in aligned_readings:
                character = text[position]
                if character != "_":
                    character_weights[character] += weight
            if character_weights:
                consensus_characters.append(max(character_weights, key=character_weights.get))
        return "".join(consensus_characters)

    def _calculate_consensus_confidence(self, readings: list[TrackOCRReading], consensus_text: str) -> float:
        if not readings or not consensus_text:
            return 0.0
        weighted_similarity_sum = 0.0
        total_weight = 0.0
        for reading in readings:
            similarity = self._text_similarity(reading.corrected_text or reading.text, consensus_text)
            weight = max(reading.confidence, 0.05)
            weighted_similarity_sum += similarity * weight
            total_weight += weight
        if total_weight <= 0:
            return 0.0
        agreement_score = weighted_similarity_sum / total_weight
        vote_strength = min(len(readings) / float(self._minimum_consensus_votes), 1.0)
        confidence_score = sum(reading.confidence for reading in readings) / len(readings)
        return max(0.0, min(agreement_score * 0.55 + vote_strength * 0.25 + confidence_score * 0.20, 1.0))

    def _best_validated_text_in_group(self, readings: list[TrackOCRReading]) -> str:
        validated = [reading for reading in readings if reading.valid_individual_reading and reading.corrected_text]
        if not validated:
            return ""
        exact_counts = Counter(reading.corrected_text for reading in validated)
        most_common_text, most_common_count = exact_counts.most_common(1)[0]
        if most_common_count >= 2:
            return most_common_text
        return max(validated, key=lambda reading: (reading.confidence, reading.plate_quality_score)).corrected_text

    @staticmethod
    def _text_similarity(text_a: str, text_b: str) -> float:
        if not text_a or not text_b:
            return 0.0
        return SequenceMatcher(None, text_a, text_b).ratio()

    def _build_recognition(
        self,
        *,
        vehicle: TrackedVehicle,
        state: TrackRecognitionState,
        plate: PlateDetection | None,
        ocr_result: OCRResult | None,
        validation_result: PlateValidationResult | None,
        ensemble_result: EnsembleOCRResult | None,
        quality_result: ImageQualityResult | None,
        color_result: PlateColorResult | None,
        processing_started_at: float,
        attempt_rejection_reason: str | None,
        identity_update: VehicleIdentityUpdate | None = None,
    ) -> VehicleRecognition:
        processing_time_ms = (time.perf_counter() - processing_started_at) * 1000.0
        if validation_result is not None:
            recognized_text = validation_result.corrected_text
            if not recognized_text and ocr_result is not None:
                recognized_text = ocr_result.text
        else:
            recognized_text = ""
        if identity_update is not None:
            identity = identity_update.identity
            event = identity_update.event
        else:
            identity = self._identity_manager.get_by_track_id(vehicle.track_id)
            event = self._identity_manager.get_event_by_track_id(vehicle.track_id)
        vehicle_id = identity.vehicle_id if identity is not None else state.vehicle_id
        vehicle_status = identity.current_status if identity is not None else state.vehicle_status
        appearance_count = identity.appearance_count if identity is not None else state.appearance_count
        in_time = identity.last_in_time if identity is not None else state.in_time
        out_time = identity.last_out_time if identity is not None else state.out_time
        gate_event_type = event.event_type if event is not None else state.gate_event_type
        gate_event_time = event.source_timestamp if event is not None else state.gate_event_time
        gate_event_time_text = event.event_time_text if event is not None else state.gate_event_time_text
        return VehicleRecognition(
            track_id=vehicle.track_id,
            vehicle_type=vehicle.class_name,
            vehicle_confidence=vehicle.confidence,
            vehicle_box=(vehicle.x1, vehicle.y1, vehicle.x2, vehicle.y2),
            plate_detected=plate is not None,
            plate_box=plate.frame_box() if plate is not None else None,
            plate_detection_confidence=plate.confidence if plate is not None else 0.0,
            raw_ocr_text=ocr_result.raw_text if ocr_result is not None else "",
            recognized_text=recognized_text,
            ocr_confidence=ocr_result.confidence if ocr_result is not None else 0.0,
            easyocr_text=(ensemble_result.easyocr.text if ensemble_result is not None else state.easyocr_text),
            easyocr_confidence=(ensemble_result.easyocr.confidence if ensemble_result is not None else state.easyocr_confidence),
            parseq_text=(ensemble_result.parseq.text if ensemble_result is not None else state.parseq_text),
            parseq_confidence=(ensemble_result.parseq.confidence if ensemble_result is not None else state.parseq_confidence),
            ocr_selected_engine=(ensemble_result.selected_engine if ensemble_result is not None else state.ocr_selected_engine),
            ocr_agreement_score=(ensemble_result.agreement_score if ensemble_result is not None else state.ocr_agreement_score),
            combined_ocr_confidence=(ensemble_result.combined_confidence if ensemble_result is not None else state.combined_ocr_confidence),
            plate_quality_score=(quality_result.overall_score if quality_result is not None else state.best_plate_quality_score),
            plate_blur_score=(quality_result.blur_score if quality_result is not None else state.plate_blur_score),
            plate_color=(color_result.plate_color if color_result is not None else state.plate_color),
            plate_color_confidence=(color_result.color_confidence if color_result is not None else state.plate_color_confidence),
            power_type=(color_result.power_type if color_result is not None else state.power_type),
            ev_confidence=(color_result.ev_confidence if color_result is not None else state.ev_confidence),
            consensus_text=state.consensus_text,
            consensus_votes=state.consensus_votes,
            consensus_confidence=state.consensus_confidence,
            valid_plate=state.valid_plate,
            plate_pattern=state.plate_pattern,
            state_code=state.state_code,
            district_code=state.district_code,
            rejection_reason=None if state.valid_plate else (attempt_rejection_reason or state.rejection_reason),
            vehicle_id=vehicle_id,
            vehicle_status=vehicle_status,
            appearance_count=appearance_count,
            gate_event_type=gate_event_type,
            gate_event_time=gate_event_time,
            gate_event_time_text=gate_event_time_text,
            in_time=in_time,
            out_time=out_time,
            frame_id=vehicle.frame_id,
            source_timestamp=vehicle.source_timestamp,
            recognition_attempts=state.attempts,
            recognition_complete=state.recognition_complete,
            processing_time_ms=round(processing_time_ms, 2),
        )

    def draw_result(self, frame: np.ndarray, result: RecognitionFrameResult, *, copy_frame: bool = True) -> np.ndarray:
        output = frame.copy() if copy_frame else frame
        output = self._vehicle_tracker.draw_tracks(output, result.tracking_result, copy_frame=False)
        attempt_by_track = {recognition.track_id: recognition for recognition in result.recognitions}
        for vehicle in result.tracking_result.vehicles:
            state = self._track_states.get(vehicle.track_id)
            attempt = attempt_by_track.get(vehicle.track_id)
            plate_box = None
            if attempt is not None and attempt.plate_box is not None:
                plate_box = attempt.plate_box
            elif state is not None and state.best_plate_box is not None:
                plate_box = state.best_plate_box
            if plate_box is not None:
                px1, py1, px2, py2 = plate_box
                cv2.rectangle(output, (px1, py1), (px2, py2), (255, 255, 255), 2)
            if state is None:
                continue
            if state.valid_plate:
                identity_text = (
                    f" | VEH {state.vehicle_id}"
                    if state.vehicle_id is not None
                    else ""
                )
                event_text = (
                    f" | {state.gate_event_type}"
                    if state.gate_event_type
                    else ""
                )
                color_text = (
                    state.plate_color
                    if state.plate_color
                    else "UNKNOWN"
                )
                power_text = (
                    state.power_type
                    if state.power_type
                    else "UNKNOWN"
                )
                color_confidence = max(
                    0.0,
                    min(
                        float(state.plate_color_confidence),
                        1.0,
                    ),
                )
                display_text = (
                    f"{state.best_text} | {color_text} | "
                    f"{power_text} | COLOR {color_confidence * 100:.0f}% "
                    f"| FINAL{identity_text}{event_text}"
                )
            elif state.consensus_text:
                display_text = f"{state.consensus_text} | CONSENSUS {state.consensus_votes} | Attempts {state.attempts}"
            elif state.best_text:
                display_text = f"{state.best_text} | UNCONFIRMED | Attempts {state.attempts}"
            else:
                display_text = f"OCR attempts: {state.attempts}"
            text_y = min(output.shape[0] - 10, vehicle.y2 + 24)
            cv2.putText(output, display_text, (vehicle.x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
        identity_status = self._identity_manager.status()
        summary = (
            f"Current vehicles: {result.tracked_vehicle_count} | "
            f"Unique vehicles: {identity_status['unique_vehicles']} | "
            f"Inside: {identity_status['vehicles_inside']} | "
            f"IN events: {identity_status['total_in_events']} | "
            f"OUT events: {identity_status['total_out_events']} | "
            f"{result.total_processing_time_ms:.1f} ms"
        )
        cv2.putText(output, summary, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
        return output

    @staticmethod
    def _calculate_plate_quality_score(crop: np.ndarray) -> float:
        if not isinstance(crop, np.ndarray) or crop.size == 0:
            return 0.0
        height, width = crop.shape[:2]
        if height <= 0 or width <= 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(np.std(gray))
        brightness = float(np.mean(gray))
        aspect_ratio = width / max(height, 1)
        sharpness_score = min(sharpness / 300.0, 1.0)
        contrast_score = min(contrast / 70.0, 1.0)
        brightness_score = max(0.0, 1.0 - abs(brightness - 145.0) / 145.0)
        aspect_score = max(0.0, 1.0 - abs(aspect_ratio - 4.0) / 4.0)
        size_score = min(height / 96.0, 1.0)
        return float(sharpness_score * 0.35 + contrast_score * 0.20 + brightness_score * 0.15 + aspect_score * 0.15 + size_score * 0.15)

    def _save_attempt_crop(self, *, plate: PlateDetection, state: TrackRecognitionState) -> None:
        if not self._save_attempt_crops:
            return
        track_directory = self._attempt_crop_directory / f"track_{state.track_id}"
        track_directory.mkdir(parents=True, exist_ok=True)
        seconds = max(0, int(plate.source_timestamp))
        minutes = seconds // 60
        remaining_seconds = seconds % 60
        filename = (
            f"attempt_{state.attempts:02d}_"
            f"frame_{plate.frame_id:06d}_"
            f"{minutes:02d}-{remaining_seconds:02d}_"
            f"conf_{plate.confidence:.2f}.jpg"
        )
        cv2.imwrite(str(track_directory / filename), plate.plate_crop)

    def get_track_state(self, track_id: int) -> TrackRecognitionState | None:
        with self._lock:
            return self._track_states.get(int(track_id))

    def get_all_track_states(self) -> list[TrackRecognitionState]:
        with self._lock:
            return list(self._track_states.values())

    def get_valid_recognitions(self) -> list[TrackRecognitionState]:
        with self._lock:
            return [state for state in self._track_states.values() if state.valid_plate]

    def get_pending_recognitions(self) -> list[TrackRecognitionState]:
        with self._lock:
            return [state for state in self._track_states.values() if not state.recognition_complete]

    def get_vehicle_identity(self, *, plate: str | None = None, track_id: int | None = None) -> VehicleIdentity | None:
        with self._lock:
            if plate is not None:
                return self._identity_manager.get_by_plate(plate)
            if track_id is not None:
                return self._identity_manager.get_by_track_id(track_id)
            return None

    def get_all_vehicle_identities(self) -> list[VehicleIdentity]:
        with self._lock:
            return self._identity_manager.get_all()

    def get_gate_events(self) -> list[VehicleGateEvent]:
        with self._lock:
            return self._identity_manager.get_events()

    def get_in_events(self) -> list[VehicleGateEvent]:
        with self._lock:
            return self._identity_manager.get_in_events()

    def get_out_events(self) -> list[VehicleGateEvent]:
        with self._lock:
            return self._identity_manager.get_out_events()

    def get_inside_vehicles(self) -> list[VehicleIdentity]:
        with self._lock:
            return self._identity_manager.get_inside_vehicles()

    def finalize(self) -> None:
        with self._lock:
            self._vehicle_tracker.finalize_all_tracks()
            for history in self._vehicle_tracker.get_completed_tracks():
                self._identity_manager.mark_track_inactive(history.track_id)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "initialized": self._initialized,
                "total_frames_processed": self._total_frames_processed,
                "tracked_recognition_states": len(self._track_states),
                "total_recognition_attempts": self._total_recognition_attempts,
                "total_plate_detections": self._total_plate_detections,
                "total_successful_ocr_reads": self._total_successful_ocr_reads,
                "total_valid_consensus_results": self._total_valid_consensus_results,
                "total_identity_updates": self._total_identity_updates,
                "total_gate_events": self._total_gate_events,
                "recognition_interval_frames": self._recognition_interval_frames,
                "maximum_attempts_per_track": self._maximum_attempts_per_track,
                "minimum_vehicle_area": self._minimum_vehicle_area,
                "vehicle_growth_retry_ratio": self._vehicle_growth_retry_ratio,
                "require_confirmed_tracks": self._require_confirmed_tracks,
                "reject_static_suspect_tracks": self._reject_static_suspect_tracks,
                "fuzzy_similarity_threshold": self._fuzzy_similarity_threshold,
                "minimum_consensus_votes": self._minimum_consensus_votes,
                "completion_consensus_confidence": self._completion_consensus_confidence,
                "completion_minimum_best_ocr_confidence": self._completion_minimum_best_ocr_confidence,
                "single_reading_completion_confidence": self._single_reading_completion_confidence,
                "minimum_retry_seconds": self._minimum_retry_seconds,
                "maximum_plate_search_attempts": self._maximum_plate_search_attempts,
                "maximum_ocr_history_per_track": self._maximum_ocr_history_per_track,
                "exact_vote_margin": self._exact_vote_margin,
                "save_attempt_crops": self._save_attempt_crops,
                "attempt_crop_directory": str(self._attempt_crop_directory),
                "last_processing_time_ms": round(self._last_processing_time_ms, 2),
                "last_error": self._last_error,
                "vehicle_tracker": self._vehicle_tracker.status(),
                "plate_detector": self._plate_detector.status(),
                "ocr_engine": self._ocr_engine.status(),
                "ensemble_ocr": self._ensemble_ocr.status(),
                "plate_validator": self._plate_validator.status(),
                "vehicle_identity_manager": self._identity_manager.status(),
            }

    @staticmethod
    def _validate_fraction(value: float, field_name: str) -> float:
        converted = float(value)
        if not 0.0 <= converted <= 1.0:
            raise ValueError(f"{field_name} must be between 0 and 1.")
        return converted

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        if not isinstance(frame, np.ndarray):
            raise TypeError("Frame must be a NumPy array.")
        if frame.size == 0:
            raise ValueError("Frame cannot be empty.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR frame.")


recognition_manager = RecognitionManager()