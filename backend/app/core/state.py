from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class RecognitionResult:
    """Latest public recognition result stored as JSON-safe metadata."""

    plate: str | None = None
    owner: str | None = None
    access: str = "UNKNOWN"

    vehicle_id: int | None = None
    vehicle_type: str | None = None
    vehicle_status: str | None = None
    appearance_count: int = 0
    track_id: int | None = None

    vehicle_confidence: float = 0.0
    plate_confidence: float = 0.0
    ocr_confidence: float = 0.0

    # Plate-colour and EV metadata produced by RecognitionManager.
    plate_color: str = "UNKNOWN"
    plate_color_confidence: float = 0.0
    power_type: str = "UNKNOWN"
    ev_confidence: float = 0.0

    consensus_text: str | None = None
    consensus_votes: int = 0
    consensus_confidence: float = 0.0
    valid_plate: bool = False
    recognition_complete: bool = False

    gate_event_type: str | None = None
    gate_event_time: float | None = None
    gate_event_time_text: str | None = None
    in_time: float | None = None
    out_time: float | None = None

    frame_id: int | None = None
    source_timestamp: float | None = None
    timestamp: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ApplicationState:
    """
    Shared, thread-safe and JSON-safe VehicleVision runtime state.

    NumPy frames are intentionally kept in RecognitionService rather
    than here so snapshot() can be returned directly through FastAPI.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()

        self.started_at = time.time()
        self.backend_running = False
        self.status_message = "Backend starting"

        # Source state
        self.source_type: str | None = None
        self.source_name: str | None = None
        self.source_uri: str | None = None
        self.source_uri_masked: str | None = None

        self.source_loaded = False
        self.source_connected = False
        self.source_live = False
        self.source_reconnecting = False

        self.source_width = 0
        self.source_height = 0
        self.source_fps = 0.0
        self.source_total_frames = 0
        self.source_current_frame = 0
        self.source_duration_seconds = 0.0

        self.source_playing = False
        self.source_paused = False
        self.source_finished = False
        self.last_frame_time: float | None = None
        self.reconnect_attempts = 0

        # AI model state
        self.vehicle_model_loaded = False
        self.plate_model_loaded = False
        self.ocr_model_loaded = False

        # General processing state
        self.processing_active = False
        self.processing_paused = False
        self.processing_fps = 0.0
        self.detected_vehicle_count = 0
        self.recognized_plate_count = 0

        # RecognitionService lifecycle
        self.recognition_initialized = False
        self.recognition_running = False
        self.recognition_paused = False
        self.recognition_thread_alive = False
        self.recognition_shutdown_requested = False

        self.last_processed_frame_id: int | None = None
        self.last_processed_source_timestamp: float | None = None
        self.latest_processing_time_ms = 0.0
        self.total_recognition_frames = 0
        self.total_recognition_errors = 0
        self.last_recognition_error: str | None = None

        # Recognition summary
        self.current_vehicle_count = 0
        self.unique_vehicle_count = 0
        self.vehicles_inside = 0
        self.total_in_events = 0
        self.total_out_events = 0
        self.total_gate_events = 0

        self.latest_plate: str | None = None
        self.latest_vehicle_id: int | None = None
        self.latest_gate_event: dict[str, Any] | None = None

        # Stream metadata only; frames stay in RecognitionService
        self.raw_frame_available = False
        self.annotated_frame_available = False
        self.latest_raw_frame_id: int | None = None
        self.latest_annotated_frame_id: int | None = None
        self.latest_raw_frame_updated_at: float | None = None
        self.latest_annotated_frame_updated_at: float | None = None

        # Temporary per-frame/tracking result. This may be SEARCHING,
        # incomplete, or invalid.
        self.latest_attempt = RecognitionResult()

        # Last completed and validated recognition. Temporary frames must
        # never overwrite this object.
        self.latest_final_recognition = RecognitionResult()

    # Backend lifecycle
    def mark_backend_started(self) -> None:
        with self._lock:
            self.backend_running = True
            self.status_message = "Backend running"

    def mark_backend_stopped(self) -> None:
        with self._lock:
            self.backend_running = False
            self.processing_active = False
            self.processing_paused = False
            self.recognition_running = False
            self.recognition_paused = False
            self.recognition_thread_alive = False
            self.source_playing = False
            self.source_paused = False
            self.status_message = "Backend stopped"

    # General status
    def update_status_message(self, message: str) -> None:
        with self._lock:
            self.status_message = str(message)

    def update_processing_fps(self, fps: float) -> None:
        with self._lock:
            self.processing_fps = max(0.0, float(fps))

    # Source state
    def set_source_information(
        self,
        *,
        source_type: str,
        source_name: str,
        source_uri: str,
        source_uri_masked: str,
        source_live: bool,
        width: int,
        height: int,
        fps: float,
        total_frames: int,
        duration_seconds: float,
    ) -> None:
        with self._lock:
            self.source_type = source_type
            self.source_name = source_name
            self.source_uri = source_uri
            self.source_uri_masked = source_uri_masked
            self.source_loaded = True
            self.source_connected = True
            self.source_live = bool(source_live)
            self.source_reconnecting = False
            self.source_width = max(0, int(width))
            self.source_height = max(0, int(height))
            self.source_fps = max(0.0, float(fps))
            self.source_total_frames = max(0, int(total_frames))
            self.source_current_frame = 0
            self.source_duration_seconds = max(0.0, float(duration_seconds))
            self.source_playing = False
            self.source_paused = False
            self.source_finished = False
            self.last_frame_time = None
            self.reconnect_attempts = 0
            self.raw_frame_available = False
            self.latest_raw_frame_id = None
            self.latest_raw_frame_updated_at = None

    def mark_source_started(self) -> None:
        with self._lock:
            self.source_playing = True
            self.source_paused = False
            self.source_finished = False

    def mark_source_paused(self) -> None:
        with self._lock:
            self.source_playing = False
            self.source_paused = True

    def mark_source_resumed(self) -> None:
        with self._lock:
            self.source_playing = True
            self.source_paused = False
            self.source_finished = False

    def mark_source_stopped(self) -> None:
        with self._lock:
            self.source_playing = False
            self.source_paused = False
            self.source_finished = False
            self.source_current_frame = 0
            self.raw_frame_available = False
            self.latest_raw_frame_id = None
            self.latest_raw_frame_updated_at = None

    def mark_source_finished(self) -> None:
        with self._lock:
            self.source_playing = False
            self.source_paused = False
            self.source_finished = True

    def mark_source_disconnected(self) -> None:
        with self._lock:
            self.source_connected = False
            self.source_playing = False

    def mark_source_reconnecting(self) -> None:
        with self._lock:
            self.source_reconnecting = True
            self.reconnect_attempts += 1

    def mark_source_reconnected(self) -> None:
        with self._lock:
            self.source_connected = True
            self.source_reconnecting = False

    def update_source_frame(self, frame_number: int) -> None:
        with self._lock:
            resolved = max(0, int(frame_number))
            now = time.time()
            self.source_current_frame = resolved
            self.last_frame_time = now
            self.raw_frame_available = True
            self.latest_raw_frame_id = resolved
            self.latest_raw_frame_updated_at = now

    def clear_source(self) -> None:
        with self._lock:
            self.source_type = None
            self.source_name = None
            self.source_uri = None
            self.source_uri_masked = None
            self.source_loaded = False
            self.source_connected = False
            self.source_live = False
            self.source_reconnecting = False
            self.source_width = 0
            self.source_height = 0
            self.source_fps = 0.0
            self.source_total_frames = 0
            self.source_current_frame = 0
            self.source_duration_seconds = 0.0
            self.source_playing = False
            self.source_paused = False
            self.source_finished = False
            self.last_frame_time = None
            self.reconnect_attempts = 0
            self.raw_frame_available = False
            self.latest_raw_frame_id = None
            self.latest_raw_frame_updated_at = None

    # General processing state
    def mark_processing_started(self) -> None:
        with self._lock:
            self.processing_active = True
            self.processing_paused = False

    def mark_processing_paused(self) -> None:
        with self._lock:
            self.processing_paused = True

    def mark_processing_resumed(self) -> None:
        with self._lock:
            self.processing_active = True
            self.processing_paused = False

    def mark_processing_stopped(self) -> None:
        with self._lock:
            self.processing_active = False
            self.processing_paused = False
            self.processing_fps = 0.0

    # RecognitionService lifecycle
    def mark_recognition_initialized(self) -> None:
        with self._lock:
            self.recognition_initialized = True
            self.recognition_shutdown_requested = False
            self.last_recognition_error = None

    def mark_recognition_uninitialized(self) -> None:
        with self._lock:
            self.recognition_initialized = False
            self.recognition_running = False
            self.recognition_paused = False
            self.recognition_thread_alive = False

    def mark_recognition_started(self) -> None:
        with self._lock:
            self.recognition_initialized = True
            self.recognition_running = True
            self.recognition_paused = False
            self.recognition_shutdown_requested = False
            self.processing_active = True
            self.processing_paused = False

    def mark_recognition_paused(self) -> None:
        with self._lock:
            self.recognition_paused = True
            self.processing_paused = True

    def mark_recognition_resumed(self) -> None:
        with self._lock:
            self.recognition_running = True
            self.recognition_paused = False
            self.processing_active = True
            self.processing_paused = False

    def mark_recognition_stopped(self) -> None:
        with self._lock:
            self.recognition_running = False
            self.recognition_paused = False
            self.recognition_thread_alive = False
            self.processing_active = False
            self.processing_paused = False
            self.processing_fps = 0.0

    def mark_recognition_shutdown_requested(self) -> None:
        with self._lock:
            self.recognition_shutdown_requested = True

    def update_recognition_thread_state(self, *, alive: bool) -> None:
        with self._lock:
            self.recognition_thread_alive = bool(alive)

    def update_recognition_runtime(
        self,
        *,
        frame_id: int,
        source_timestamp: float,
        processing_time_ms: float,
        processing_fps: float,
    ) -> None:
        with self._lock:
            self.last_processed_frame_id = max(0, int(frame_id))
            self.last_processed_source_timestamp = max(0.0, float(source_timestamp))
            self.latest_processing_time_ms = max(0.0, float(processing_time_ms))
            self.processing_fps = max(0.0, float(processing_fps))
            self.total_recognition_frames += 1
            self.last_recognition_error = None

    def record_recognition_error(self, error: str) -> None:
        with self._lock:
            self.total_recognition_errors += 1
            self.last_recognition_error = str(error)

    # Recognition summary
    def update_recognition_summary(
        self,
        *,
        current_vehicle_count: int,
        unique_vehicle_count: int,
        vehicles_inside: int,
        total_in_events: int,
        total_out_events: int,
        latest_plate: str | None = None,
        latest_vehicle_id: int | None = None,
    ) -> None:
        with self._lock:
            self.current_vehicle_count = max(0, int(current_vehicle_count))
            self.unique_vehicle_count = max(0, int(unique_vehicle_count))
            self.vehicles_inside = max(0, int(vehicles_inside))
            self.total_in_events = max(0, int(total_in_events))
            self.total_out_events = max(0, int(total_out_events))
            self.total_gate_events = self.total_in_events + self.total_out_events
            if latest_plate:
                self.latest_plate = str(latest_plate)
            if latest_vehicle_id is not None:
                self.latest_vehicle_id = int(latest_vehicle_id)

    def update_latest_gate_event(self, event: dict[str, Any] | None) -> None:
        with self._lock:
            self.latest_gate_event = dict(event) if event is not None else None

    def mark_annotated_frame_available(
        self,
        *,
        frame_id: int,
        updated_at: float | None = None,
    ) -> None:
        with self._lock:
            self.annotated_frame_available = True
            self.latest_annotated_frame_id = max(0, int(frame_id))
            self.latest_annotated_frame_updated_at = (
                time.time() if updated_at is None else float(updated_at)
            )

    def clear_annotated_frame_status(self) -> None:
        with self._lock:
            self.annotated_frame_available = False
            self.latest_annotated_frame_id = None
            self.latest_annotated_frame_updated_at = None

    def reset_recognition_runtime(self) -> None:
        with self._lock:
            self.recognition_running = False
            self.recognition_paused = False
            self.recognition_thread_alive = False
            self.recognition_shutdown_requested = False
            self.last_processed_frame_id = None
            self.last_processed_source_timestamp = None
            self.latest_processing_time_ms = 0.0
            self.total_recognition_frames = 0
            self.total_recognition_errors = 0
            self.last_recognition_error = None
            self.current_vehicle_count = 0
            self.unique_vehicle_count = 0
            self.vehicles_inside = 0
            self.total_in_events = 0
            self.total_out_events = 0
            self.total_gate_events = 0
            self.latest_plate = None
            self.latest_vehicle_id = None
            self.latest_gate_event = None
            self.annotated_frame_available = False
            self.latest_annotated_frame_id = None
            self.latest_annotated_frame_updated_at = None
            self.processing_active = False
            self.processing_paused = False
            self.processing_fps = 0.0
            self.latest_attempt = RecognitionResult()
            self.latest_final_recognition = RecognitionResult()

    # Statistics
    def increment_detected_vehicle_count(self, amount: int = 1) -> None:
        with self._lock:
            self.detected_vehicle_count += max(0, int(amount))

    def increment_recognized_plate_count(self, amount: int = 1) -> None:
        with self._lock:
            self.recognized_plate_count += max(0, int(amount))

    def reset_statistics(self) -> None:
        with self._lock:
            self.detected_vehicle_count = 0
            self.recognized_plate_count = 0

    # Latest recognition
    def update_latest_attempt(
        self,
        result: RecognitionResult,
    ) -> None:
        """Store the newest temporary tracking/OCR result."""
        with self._lock:
            if result.timestamp is None:
                result.timestamp = time.time()
            self.latest_attempt = result

    def update_latest_final_recognition(
        self,
        result: RecognitionResult,
    ) -> bool:
        """
        Store a public recognition only when it is validated and complete.

        Returns True when the finalized state was updated.
        """
        with self._lock:
            if not (
                result.valid_plate
                and result.recognition_complete
                and result.plate
            ):
                return False

            if result.timestamp is None:
                result.timestamp = time.time()

            self.latest_final_recognition = result
            self.latest_plate = result.plate

            if result.vehicle_id is not None:
                self.latest_vehicle_id = result.vehicle_id

            return True

    def update_latest_result(
        self,
        result: RecognitionResult,
    ) -> None:
        """
        Backward-compatible state update.

        Every result becomes latest_attempt; only completed validated
        results can replace latest_final_recognition.
        """
        self.update_latest_attempt(result)
        self.update_latest_final_recognition(result)

    def reset_latest_result(self) -> None:
        """
        Clear only the temporary attempt.

        The last finalized recognition remains visible when processing
        pauses or stops.
        """
        with self._lock:
            self.latest_attempt = RecognitionResult()

    def reset_all_latest_results(self) -> None:
        """Clear both temporary and finalized recognition state."""
        with self._lock:
            self.latest_attempt = RecognitionResult()
            self.latest_final_recognition = RecognitionResult()
            self.latest_plate = None
            self.latest_vehicle_id = None

    # Utility
    def get_uptime_seconds(self) -> float:
        return round(time.time() - self.started_at, 2)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend_running": self.backend_running,
                "status_message": self.status_message,
                "uptime_seconds": self.get_uptime_seconds(),
                "source_type": self.source_type,
                "source_name": self.source_name,
                "source_uri_masked": self.source_uri_masked,
                "source_loaded": self.source_loaded,
                "source_connected": self.source_connected,
                "source_live": self.source_live,
                "source_reconnecting": self.source_reconnecting,
                "source_width": self.source_width,
                "source_height": self.source_height,
                "source_fps": self.source_fps,
                "source_total_frames": self.source_total_frames,
                "source_current_frame": self.source_current_frame,
                "source_duration_seconds": self.source_duration_seconds,
                "source_playing": self.source_playing,
                "source_paused": self.source_paused,
                "source_finished": self.source_finished,
                "last_frame_time": self.last_frame_time,
                "reconnect_attempts": self.reconnect_attempts,
                "vehicle_model_loaded": self.vehicle_model_loaded,
                "plate_model_loaded": self.plate_model_loaded,
                "ocr_model_loaded": self.ocr_model_loaded,
                "processing_active": self.processing_active,
                "processing_paused": self.processing_paused,
                "processing_fps": self.processing_fps,
                "recognition_initialized": self.recognition_initialized,
                "recognition_running": self.recognition_running,
                "recognition_paused": self.recognition_paused,
                "recognition_thread_alive": self.recognition_thread_alive,
                "recognition_shutdown_requested": self.recognition_shutdown_requested,
                "last_processed_frame_id": self.last_processed_frame_id,
                "last_processed_source_timestamp": self.last_processed_source_timestamp,
                "latest_processing_time_ms": self.latest_processing_time_ms,
                "total_recognition_frames": self.total_recognition_frames,
                "total_recognition_errors": self.total_recognition_errors,
                "last_recognition_error": self.last_recognition_error,
                "current_vehicle_count": self.current_vehicle_count,
                "unique_vehicle_count": self.unique_vehicle_count,
                "vehicles_inside": self.vehicles_inside,
                "total_in_events": self.total_in_events,
                "total_out_events": self.total_out_events,
                "total_gate_events": self.total_gate_events,
                "latest_plate": self.latest_plate,
                "latest_vehicle_id": self.latest_vehicle_id,
                "latest_gate_event": (
                    dict(self.latest_gate_event)
                    if self.latest_gate_event is not None
                    else None
                ),
                "raw_frame_available": self.raw_frame_available,
                "annotated_frame_available": self.annotated_frame_available,
                "latest_raw_frame_id": self.latest_raw_frame_id,
                "latest_annotated_frame_id": self.latest_annotated_frame_id,
                "latest_raw_frame_updated_at": self.latest_raw_frame_updated_at,
                "latest_annotated_frame_updated_at": self.latest_annotated_frame_updated_at,
                "detected_vehicle_count": self.detected_vehicle_count,
                "recognized_plate_count": self.recognized_plate_count,
                # Backward-compatible public field used by the dashboard.
                "latest_result": (
                    self.latest_final_recognition.to_dict()
                ),
                "latest_attempt": self.latest_attempt.to_dict(),
                "latest_final_recognition": (
                    self.latest_final_recognition.to_dict()
                ),
            }


app_state = ApplicationState()