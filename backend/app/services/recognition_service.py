from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.evidence.evidence_manager import evidence_manager
from app.core.state import (
    RecognitionResult,
    app_state,
)
from app.recognition.recognition_manager import (
    RecognitionFrameResult,
    RecognitionManager,
)
from app.repositories.event_repository import (
    EventRepository,
    event_repository,
)
from app.repositories.vehicle_repository import (
    VehicleRepository,
    vehicle_repository,
)
from app.source.frame_buffer import FramePacket
from app.source.manager import (
    SourceManager,
    source_manager,
)
from app.source.processing_mode import (
    ProcessingMode,
    coerce_processing_mode,
    processing_mode_for_source,
)
from app.source.sequential_video_reader import (
    SequentialVideoReader,
)
from app.vision.gate_roi import GateROI


@dataclass(frozen=True)
class ProcessedFramePacket:
    """
    Immutable snapshot of one frame produced by RecognitionService.
    """

    frame: np.ndarray
    frame_id: int
    source_timestamp: float
    updated_at: float
    width: int
    height: int

    def age_seconds(self) -> float:
        return max(
            0.0,
            time.time() - self.updated_at,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "source_timestamp": round(
                self.source_timestamp,
                3,
            ),
            "updated_at": self.updated_at,
            "age_seconds": round(
                self.age_seconds(),
                3,
            ),
            "width": self.width,
            "height": self.height,
        }


class RecognitionService:
    """
    Background recognition worker for VehicleVision.

    Responsibilities:
    - consume new FramePacket objects from SourceManager
    - optionally apply the configured Gate ROI
    - run RecognitionManager
    - store latest raw and annotated frames
    - expose latest recognition result and runtime status
    - update ApplicationState for FastAPI and the frontend

    This service does not open VideoCapture directly. SourceManager owns
    the media source and FrameReader.
    """

    def __init__(
        self,
        *,
        source: SourceManager | None = None,
        recognition_manager: RecognitionManager | None = None,
        vehicle_repo: VehicleRepository | None = None,
        event_repo: EventRepository | None = None,
        sequential_reader: SequentialVideoReader | None = None,
        processing_mode: ProcessingMode | str | None = None,
        roi_path: str | Path | None = None,
        use_roi_mask: bool = True,
        draw_roi: bool = True,
        draw_roi_overlay: bool = False,
        frame_wait_timeout_seconds: float = 0.50,
        auto_start_source: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._condition = threading.Condition(
            self._lock
        )

        self._source = (
            source
            if source is not None
            else source_manager
        )

        self._recognition_manager = (
            recognition_manager
            if recognition_manager is not None
            else RecognitionManager()
        )

        self._vehicle_repository = (
            vehicle_repo
            if vehicle_repo is not None
            else vehicle_repository
        )

        self._event_repository = (
            event_repo
            if event_repo is not None
            else event_repository
        )

        self._sequential_reader = (
            sequential_reader
            if sequential_reader is not None
            else SequentialVideoReader()
        )

        self._processing_mode_override = (
            coerce_processing_mode(processing_mode)
            if processing_mode is not None
            else None
        )

        self._active_processing_mode: (
            ProcessingMode | None
        ) = None

        backend_directory = (
            Path(__file__)
            .resolve()
            .parents[2]
        )

        self._roi_path = (
            Path(roi_path)
            if roi_path is not None
            else (
                backend_directory
                / "config"
                / "gate_roi.json"
            )
        )

        self._use_roi_mask = bool(
            use_roi_mask
        )
        self._draw_roi = bool(
            draw_roi
        )
        self._draw_roi_overlay = bool(
            draw_roi_overlay
        )

        self._frame_wait_timeout_seconds = max(
            0.05,
            float(frame_wait_timeout_seconds),
        )

        self._auto_start_source = bool(
            auto_start_source
        )

        self._gate_roi: GateROI | None = None

        self._thread: threading.Thread | None = None

        self._initialized = False
        self._running = False
        self._paused = False
        self._shutdown_requested = False

        self._latest_raw_frame: (
            ProcessedFramePacket | None
        ) = None
        self._latest_annotated_frame: (
            ProcessedFramePacket | None
        ) = None

        self._latest_result: (
            RecognitionFrameResult | None
        ) = None

        self._last_processed_frame_id: int | None = None
        self._recorded_video_path: Path | None = None

        self._total_frames_processed = 0
        self._total_errors = 0

        self._last_processing_time_ms = 0.0
        self._processing_fps = 0.0
        self._last_error: str | None = None

        # Database-persistence statistics.
        self._persisted_event_ids: set[int] = set()
        self._total_vehicle_upserts = 0
        self._total_appearance_upserts = 0
        self._total_event_upserts = 0
        self._total_persistence_errors = 0
        self._last_persistence_error: str | None = None

        # Dashboard counters are session-scoped. Historical database records
        # remain untouched, but every new Start begins at 0 / 0 / 0.
        self._session_plate_inside: dict[str, bool] = {}
        self._session_seen_plate_tracks: set[tuple[str, int]] = set()
        self._session_total_in_events = 0
        self._session_total_out_events = 0

        self._fps_window_started_at = (
            time.perf_counter()
        )
        self._fps_window_frames = 0

    # ========================================================
    # Lifecycle
    # ========================================================

    def initialize(self) -> dict[str, Any]:
        """
        Initialize source manager, ROI and AI models.

        This method does not start source playback or the worker thread.
        """

        with self._lock:
            if self._initialized:
                return self.status()

            self._source.initialize()

            self._resolve_processing_mode_locked()
            self._reload_roi_locked()

            app_state.update_status_message(
                "Initializing VehicleVision database"
            )

            self._vehicle_repository.initialize()
            self._event_repository.initialize()

            app_state.update_status_message(
                "Loading recognition models"
            )

            self._recognition_manager.initialize()
            self._restore_persistent_identity_state_locked()

            self._initialized = True
            self._shutdown_requested = False
            self._last_error = None

            app_state.mark_recognition_initialized()
            app_state.update_status_message(
                "Recognition service initialized"
            )

            return self.status()

    def start(self) -> dict[str, Any]:
        """
        Start the recognition worker.

        When auto_start_source is enabled, loaded source playback starts
        automatically if it is not already playing.
        """

        if not self._initialized:
            self.initialize()

        with self._condition:
            if not self._source.is_loaded():
                raise RuntimeError(
                    "Load a valid media source before "
                    "starting recognition."
                )

            if (
                self._thread is not None
                and self._thread.is_alive()
            ):
                self._running = True
                self._paused = False

                app_state.mark_recognition_resumed()
                self._condition.notify_all()

                return self.status()

            source_status = self._source.status()

            self._resolve_processing_mode_locked()

            if (
                self._active_processing_mode
                is ProcessingMode.RECORDED_SEQUENTIAL
            ):
                self._prepare_sequential_reader_locked()

                app_state.mark_source_started()

            elif self._auto_start_source:
                if source_status["paused"]:
                    self._source.resume()

                elif not source_status["playing"]:
                    self._source.start()

            # A new processing run gets fresh dashboard IN/OUT counters.
            # This does not delete or modify any database history.
            self._reset_session_gate_counters_locked()

            self._running = True
            self._paused = False
            self._shutdown_requested = False

            self._fps_window_started_at = (
                time.perf_counter()
            )
            self._fps_window_frames = 0
            self._processing_fps = 0.0

            self._thread = threading.Thread(
                target=self._worker_loop,
                name="vehiclevision-recognition",
                daemon=True,
            )

            self._thread.start()

            app_state.mark_recognition_started()
            app_state.update_recognition_thread_state(
                alive=True
            )
            app_state.update_status_message(
                "Recognition processing started"
            )

            return self.status()

    def pause(self) -> dict[str, Any]:
        """
        Pause recognition and source playback.
        """

        with self._condition:
            self._ensure_worker_started()

            self._paused = True

            source_status = self._source.status()

            if (
                self._active_processing_mode
                is ProcessingMode.RECORDED_SEQUENTIAL
            ):
                if self._sequential_reader.is_opened():
                    self._sequential_reader.pause()

                app_state.mark_source_paused()

            elif source_status["playing"]:
                self._source.pause()

            app_state.mark_recognition_paused()
            app_state.update_status_message(
                "Recognition processing paused"
            )

            self._condition.notify_all()

            return self.status()

    def resume(self) -> dict[str, Any]:
        """
        Resume recognition and source playback.
        """

        with self._condition:
            self._ensure_worker_started()

            self._paused = False
            self._running = True

            source_status = self._source.status()

            if (
                self._active_processing_mode
                is ProcessingMode.RECORDED_SEQUENTIAL
            ):
                if not self._sequential_reader.is_opened():
                    self._prepare_sequential_reader_locked()
                else:
                    self._sequential_reader.resume()

                app_state.mark_source_resumed()

            elif source_status["paused"]:
                self._source.resume()

            elif (
                self._auto_start_source
                and not source_status["playing"]
            ):
                self._source.start()

            app_state.mark_recognition_resumed()
            app_state.update_status_message(
                "Recognition processing resumed"
            )

            self._condition.notify_all()

            return self.status()

    def stop(
        self,
        *,
        stop_source: bool = True,
        join_timeout_seconds: float = 5.0,
    ) -> dict[str, Any]:
        """
        Stop the recognition worker.

        The AI models remain loaded so processing can be started again.
        """

        thread: threading.Thread | None

        with self._condition:
            self._running = False
            self._paused = False

            thread = self._thread

            self._condition.notify_all()

        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(
                timeout=max(
                    0.1,
                    float(join_timeout_seconds),
                )
            )

        with self._condition:
            if (
                self._active_processing_mode
                is ProcessingMode.RECORDED_SEQUENTIAL
            ):
                if self._sequential_reader.is_opened():
                    self._sequential_reader.stop()

                if stop_source:
                    app_state.mark_source_stopped()

            elif stop_source and self._source.is_loaded():
                source_status = self._source.status()

                if (
                    source_status["playing"]
                    or source_status["paused"]
                ):
                    self._source.stop()

            self._thread = None
            self._processing_fps = 0.0

            app_state.mark_recognition_stopped()
            app_state.update_recognition_thread_state(
                alive=False
            )
            app_state.update_status_message(
                "Recognition processing stopped"
            )

            return self.status()

    def reset(self) -> dict[str, Any]:
        """
        Reset tracking, OCR consensus, identities, events and frame state.

        The source remains loaded. If processing was running, it resumes
        from the source's reset position.
        """

        with self._condition:
            was_running = self._running
            was_paused = self._paused

        if was_running:
            self.stop(
                stop_source=True
            )

        with self._condition:
            self._recognition_manager.reset()
            self._restore_persistent_identity_state_locked()

            self._latest_raw_frame = None
            self._latest_annotated_frame = None
            self._latest_result = None

            self._last_processed_frame_id = None

            self._total_frames_processed = 0
            self._total_errors = 0

            self._last_processing_time_ms = 0.0
            self._processing_fps = 0.0
            self._last_error = None

            self._total_vehicle_upserts = 0
            self._total_appearance_upserts = 0
            self._total_event_upserts = 0
            self._total_persistence_errors = 0
            self._last_persistence_error = None

            self._fps_window_started_at = (
                time.perf_counter()
            )
            self._fps_window_frames = 0

            self._reload_roi_locked()

            app_state.reset_recognition_runtime()
            app_state.reset_statistics()
            app_state.reset_latest_result()
            app_state.clear_annotated_frame_status()

            app_state.update_status_message(
                "Recognition service reset"
            )

        if was_running:
            self.start()

            if was_paused:
                self.pause()

        return self.status()

    def shutdown(self) -> None:
        """
        Permanently stop the worker and release AI models.
        """

        app_state.mark_recognition_shutdown_requested()

        with self._condition:
            self._shutdown_requested = True

        try:
            self.stop(
                stop_source=False
            )
        except Exception:
            pass

        with self._condition:
            try:
                self._sequential_reader.close()
            except Exception:
                pass

            self._recognition_manager.shutdown()

            self._initialized = False
            self._running = False
            self._paused = False
            self._thread = None

            self._latest_raw_frame = None
            self._latest_annotated_frame = None
            self._latest_result = None

            app_state.mark_recognition_uninitialized()
            app_state.clear_annotated_frame_status()
            app_state.update_status_message(
                "Recognition service shut down"
            )

    # ========================================================
    # Worker
    # ========================================================

    def _worker_loop(self) -> None:
        app_state.update_recognition_thread_state(
            alive=True
        )

        try:
            while True:
                with self._condition:
                    while (
                        self._running
                        and self._paused
                        and not self._shutdown_requested
                    ):
                        self._condition.wait(
                            timeout=0.25
                        )

                    if (
                        not self._running
                        or self._shutdown_requested
                    ):
                        break

                    after_frame_id = (
                        self._last_processed_frame_id
                    )

                    active_mode = (
                        self._active_processing_mode
                    )

                if (
                    active_mode
                    is ProcessingMode.RECORDED_SEQUENTIAL
                ):
                    packet = (
                        self._sequential_reader.read_next(
                            copy_frame=True,
                            wait_while_paused=True,
                        )
                    )

                    if packet is None:
                        if self._sequential_reader.is_finished():
                            app_state.mark_source_finished()
                            app_state.update_status_message(
                                "Recorded video processing finished"
                            )
                            break

                        continue

                else:
                    packet = self._source.wait_for_frame(
                        after_frame_id=after_frame_id,
                        timeout=(
                            self._frame_wait_timeout_seconds
                        ),
                        copy_frame=True,
                    )

                    if packet is None:
                        continue

                self._process_packet(
                    packet
                )

        except Exception as exc:
            self._record_error(exc)

        finally:
            with self._condition:
                self._running = False
                self._paused = False

            app_state.mark_recognition_stopped()
            app_state.update_recognition_thread_state(
                alive=False
            )

    def _process_packet(
        self,
        packet: FramePacket,
    ) -> None:
        started_at = time.perf_counter()

        raw_frame = packet.frame.copy()

        if (
            self._active_processing_mode
            is ProcessingMode.RECORDED_SEQUENTIAL
        ):
            app_state.update_source_frame(
                packet.frame_id
            )

        with self._lock:
            gate_roi = self._gate_roi

        vehicle_filter = None

        if (
            self._use_roi_mask
            and gate_roi is not None
            and gate_roi.configured
        ):
            frame_height, frame_width = raw_frame.shape[:2]

            def vehicle_filter(vehicle) -> bool:
                return gate_roi.contains_box_bottom_center(
                    (vehicle.x1, vehicle.y1, vehicle.x2, vehicle.y2),
                    frame_width=frame_width,
                    frame_height=frame_height,
                )

        # Detection, plate cropping and OCR always use the original frame.
        # The ROI only decides which tracked vehicles are eligible.
        result = (
            self._recognition_manager.process(
                raw_frame,
                frame_id=packet.frame_id,
                source_timestamp=(
                    packet.source_timestamp
                ),
                vehicle_filter=vehicle_filter,
            )
        )

        annotated = (
            self._recognition_manager.draw_result(
                raw_frame,
                result,
            )
        )

        if (
            self._draw_roi
            and gate_roi is not None
            and gate_roi.configured
        ):
            annotated = gate_roi.draw(
                annotated,
                show_overlay=(
                    self._draw_roi_overlay
                ),
            )

        processing_time_ms = (
            time.perf_counter()
            - started_at
        ) * 1000.0

        now = time.time()

        raw_packet = ProcessedFramePacket(
            frame=raw_frame,
            frame_id=packet.frame_id,
            source_timestamp=(
                packet.source_timestamp
            ),
            updated_at=now,
            width=packet.width,
            height=packet.height,
        )

        annotated_packet = ProcessedFramePacket(
            frame=annotated,
            frame_id=packet.frame_id,
            source_timestamp=(
                packet.source_timestamp
            ),
            updated_at=now,
            width=int(
                annotated.shape[1]
            ),
            height=int(
                annotated.shape[0]
            ),
        )

        with self._condition:
            self._latest_raw_frame = raw_packet
            self._latest_annotated_frame = (
                annotated_packet
            )
            self._latest_result = result

            self._last_processed_frame_id = (
                packet.frame_id
            )

            self._total_frames_processed += 1
            self._last_processing_time_ms = (
                processing_time_ms
            )
            self._last_error = None

            self._update_fps_locked()

            self._condition.notify_all()

        self._update_application_state(
            result=result,
            frame_id=packet.frame_id,
            source_timestamp=(
                packet.source_timestamp
            ),
            processing_time_ms=(
                processing_time_ms
            ),
        )

        # Database failures are isolated from the live vision loop.
        # Recognition continues even if one persistence operation fails.
        self._persist_recognition_result(
            result=result,
            frame_id=packet.frame_id,
            raw_frame=raw_frame,
            annotated_frame=annotated,
        )

    # ========================================================
    # Database persistence
    # ========================================================

    def _persist_recognition_result(
        self,
        *,
        result: RecognitionFrameResult,
        frame_id: int,
        raw_frame: np.ndarray,
        annotated_frame: np.ndarray,
    ) -> None:
        """
        Persist finalized vehicles, appearances and new gate events.

        Persistence happens only after a plate has reached final valid
        consensus. The same event ID is never inserted repeatedly during
        one service run. Repository upserts also make this safe across
        backend restarts.
        """

        try:
            processed_vehicle_ids: set[int] = set()

            for recognition in result.recognitions:
                if (
                    not recognition.valid_plate
                    or recognition.vehicle_id is None
                ):
                    continue

                identity = (
                    self._recognition_manager
                    .get_vehicle_identity(
                        track_id=recognition.track_id
                    )
                )

                if identity is None:
                    continue

                if identity.vehicle_id not in processed_vehicle_ids:
                    self._vehicle_repository.upsert_vehicle_from_identity(
                        identity
                    )
                    processed_vehicle_ids.add(
                        identity.vehicle_id
                    )
                    self._total_vehicle_upserts += 1

                track_state = (
                    self._recognition_manager
                    .get_track_state(
                        recognition.track_id
                    )
                )

                if track_state is not None:
                    self._vehicle_repository.upsert_appearance_from_state(
                        vehicle_id=identity.vehicle_id,
                        track_state=track_state,
                        vehicle_type=recognition.vehicle_type,
                    )
                    self._total_appearance_upserts += 1

            # Persist each newly-created IN/OUT event exactly once per
            # service run. Upsert protects against duplicate restarts.
            for event in (
                self._recognition_manager
                .get_gate_events()
            ):
                if event.event_id in self._persisted_event_ids:
                    continue

                identity = (
                    self._recognition_manager
                    .get_vehicle_identity(
                        plate=event.plate
                    )
                )

                if identity is not None:
                    self._vehicle_repository.upsert_vehicle_from_identity(
                        identity
                    )
                    self._total_vehicle_upserts += 1

                self._event_repository.upsert_event_from_identity_event(
                    event,
                    frame_id=frame_id,
                )

                recognition = next(
                    (item for item in result.recognitions if item.track_id == event.track_id),
                    None,
                )

                if recognition is not None:
                    track_state = self._recognition_manager.get_track_state(
                        recognition.track_id
                    )
                    try:
                        evidence_manager.save_event_evidence(
                            event_id=event.event_id,
                            vehicle_id=event.vehicle_id,
                            plate=event.plate,
                            event_type=event.event_type,
                            frame_id=frame_id,
                            source_timestamp=event.source_timestamp,
                            raw_frame=raw_frame,
                            annotated_frame=annotated_frame,
                            vehicle_bbox=recognition.vehicle_box,
                            plate_crop=(
                                track_state.best_plate_crop.copy()
                                if track_state is not None
                                and track_state.best_plate_crop is not None
                                else None
                            ),
                        )
                    except Exception as evidence_error:
                        # An image-write problem must not undo a valid event.
                        self._total_persistence_errors += 1
                        self._last_persistence_error = (
                            f"Evidence persistence error: {evidence_error}"
                        )
                        app_state.record_recognition_error(
                            self._last_persistence_error
                        )

                self._persisted_event_ids.add(
                    event.event_id
                )
                self._total_event_upserts += 1

            self._last_persistence_error = None

        except Exception as exc:
            self._total_persistence_errors += 1
            self._last_persistence_error = str(exc)

            app_state.record_recognition_error(
                f"Database persistence error: {exc}"
            )

    # ========================================================
    # Session-scoped dashboard gate counters
    # ========================================================

    def _reset_session_gate_counters_locked(self) -> None:
        """Reset only live Dashboard counters; keep SQLite history intact."""
        self._session_plate_inside.clear()
        self._session_seen_plate_tracks.clear()
        self._session_total_in_events = 0
        self._session_total_out_events = 0

        app_state.update_recognition_summary(
            current_vehicle_count=0,
            unique_vehicle_count=0,
            vehicles_inside=0,
            total_in_events=0,
            total_out_events=0,
        )

    def _update_session_gate_counters(
        self,
        result: RecognitionFrameResult,
    ) -> tuple[int, int, int, int]:
        """
        Count finalized appearances for the current processing run only.

        First finalized appearance of a plate => IN.
        Next distinct track for the same plate => OUT.
        Further distinct appearances alternate IN / OUT.
        """
        with self._lock:
            for recognition in result.recognitions:
                if (
                    not recognition.valid_plate
                    or not recognition.recognition_complete
                ):
                    continue

                plate = str(
                    recognition.consensus_text
                    or recognition.recognized_text
                    or ""
                ).strip().upper()

                if not plate:
                    continue

                track_id = int(recognition.track_id)
                key = (plate, track_id)

                if key in self._session_seen_plate_tracks:
                    continue

                self._session_seen_plate_tracks.add(key)

                currently_inside = bool(
                    self._session_plate_inside.get(plate, False)
                )

                if currently_inside:
                    self._session_total_out_events += 1
                    self._session_plate_inside[plate] = False
                else:
                    self._session_total_in_events += 1
                    self._session_plate_inside[plate] = True

            vehicles_inside = sum(
                1
                for inside in self._session_plate_inside.values()
                if inside
            )

            return (
                len(self._session_plate_inside),
                vehicles_inside,
                self._session_total_in_events,
                self._session_total_out_events,
            )

    # ========================================================
    # Application state integration
    # ========================================================

    def _update_application_state(
        self,
        *,
        result: RecognitionFrameResult,
        frame_id: int,
        source_timestamp: float,
        processing_time_ms: float,
    ) -> None:
        manager_status = (
            self._recognition_manager.status()
        )

        identity_status = manager_status[
            "vehicle_identity_manager"
        ]

        (
            session_unique_vehicles,
            session_vehicles_inside,
            session_total_in,
            session_total_out,
        ) = self._update_session_gate_counters(result)

        latest_attempt = (
            result.recognitions[-1]
            if result.recognitions
            else None
        )

        final_recognition = next(
            (
                recognition
                for recognition in reversed(result.recognitions)
                if (
                    recognition.valid_plate
                    and recognition.recognition_complete
                    and (
                        recognition.consensus_text
                        or recognition.recognized_text
                    )
                )
            ),
            None,
        )

        def to_public_result(recognition) -> RecognitionResult:
            return RecognitionResult(
                plate=(
                    recognition.consensus_text
                    or recognition.recognized_text
                    or None
                ),
                vehicle_id=recognition.vehicle_id,
                vehicle_type=recognition.vehicle_type,
                vehicle_status=recognition.vehicle_status,
                appearance_count=recognition.appearance_count,
                track_id=recognition.track_id,
                vehicle_confidence=recognition.vehicle_confidence,
                plate_confidence=recognition.plate_detection_confidence,
                ocr_confidence=recognition.ocr_confidence,
                plate_color=recognition.plate_color,
                plate_color_confidence=recognition.plate_color_confidence,
                power_type=recognition.power_type,
                ev_confidence=recognition.ev_confidence,
                consensus_text=recognition.consensus_text or None,
                consensus_votes=recognition.consensus_votes,
                consensus_confidence=recognition.consensus_confidence,
                valid_plate=recognition.valid_plate,
                recognition_complete=recognition.recognition_complete,
                gate_event_type=recognition.gate_event_type,
                gate_event_time=recognition.gate_event_time,
                gate_event_time_text=recognition.gate_event_time_text,
                in_time=recognition.in_time,
                out_time=recognition.out_time,
                frame_id=frame_id,
                source_timestamp=source_timestamp,
            )

        if latest_attempt is not None:
            app_state.update_latest_attempt(
                to_public_result(latest_attempt)
            )

        if final_recognition is not None:
            app_state.update_latest_final_recognition(
                to_public_result(final_recognition)
            )

        gate_events = (
            self._recognition_manager
            .get_gate_events()
        )

        latest_gate_event = (
            gate_events[-1]
            if gate_events
            else None
        )

        app_state.update_recognition_runtime(
            frame_id=frame_id,
            source_timestamp=(
                source_timestamp
            ),
            processing_time_ms=(
                processing_time_ms
            ),
            processing_fps=(
                self._processing_fps
            ),
        )

        app_state.update_recognition_summary(
            current_vehicle_count=(
                result.tracked_vehicle_count
            ),
            unique_vehicle_count=session_unique_vehicles,
            vehicles_inside=session_vehicles_inside,
            total_in_events=session_total_in,
            total_out_events=session_total_out,
            latest_plate=(
                (
                    final_recognition.consensus_text
                    or final_recognition.recognized_text
                )
                if final_recognition is not None
                else None
            ),
            latest_vehicle_id=(
                final_recognition.vehicle_id
                if final_recognition is not None
                else None
            ),
        )

        app_state.update_latest_gate_event(
            latest_gate_event.to_dict()
            if latest_gate_event is not None
            else None
        )

        app_state.mark_annotated_frame_available(
            frame_id=frame_id,
            updated_at=time.time(),
        )

    # ========================================================
    # Processing mode and recorded-video controls
    # ========================================================

    def processing_mode(self) -> ProcessingMode | None:
        with self._lock:
            return self._active_processing_mode

    def set_processing_mode(
        self,
        mode: ProcessingMode | str | None,
    ) -> dict[str, Any]:
        """
        Set an explicit processing-mode override.

        Pass None to restore automatic source-based selection.
        The mode cannot be changed while recognition is running.
        """

        with self._condition:
            if self._running:
                raise RuntimeError(
                    "Stop recognition before changing "
                    "the processing mode."
                )

            self._processing_mode_override = (
                coerce_processing_mode(mode)
                if mode is not None
                else None
            )

            self._resolve_processing_mode_locked()

            return self.processing_mode_status()

    def processing_mode_status(
        self,
    ) -> dict[str, Any]:
        with self._lock:
            mode = self._active_processing_mode

            return {
                "automatic": (
                    self._processing_mode_override
                    is None
                ),
                "override": (
                    self._processing_mode_override.value
                    if self._processing_mode_override
                    is not None
                    else None
                ),
                "active": (
                    mode.value
                    if mode is not None
                    else None
                ),
                "sequential_reader": (
                    self._sequential_reader.status()
                ),
            }

    def seek_recorded(
        self,
        *,
        seconds: float | None = None,
        frame_index: int | None = None,
        reset_recognition: bool = True,
    ) -> dict[str, Any]:
        """
        Seek an active recorded-video source.

        Tracking and OCR state are reset by default because jumping in
        the timeline invalidates prior track continuity.
        """

        with self._condition:
            if (
                self._active_processing_mode
                is not ProcessingMode.RECORDED_SEQUENTIAL
            ):
                raise RuntimeError(
                    "Seek is only available in "
                    "RECORDED_SEQUENTIAL mode."
                )

            if self._running and not self._paused:
                raise RuntimeError(
                    "Pause recognition before seeking."
                )

            if not self._sequential_reader.is_opened():
                self._prepare_sequential_reader_locked()

            status = self._sequential_reader.seek(
                seconds=seconds,
                frame_index=frame_index,
            )

            if reset_recognition:
                self._recognition_manager.reset()
                self._restore_persistent_identity_state_locked()
                self._latest_result = None
                self._latest_raw_frame = None
                self._latest_annotated_frame = None
                self._last_processed_frame_id = None
                app_state.reset_latest_result()
                app_state.clear_annotated_frame_status()

            app_state.update_source_frame(
                int(status["current_frame_index"])
            )

            self._condition.notify_all()

            return {
                "success": True,
                "processing_mode": (
                    self.processing_mode_status()
                ),
                "reader": status,
            }

    def restart_recorded(
        self,
        *,
        reset_recognition: bool = True,
    ) -> dict[str, Any]:
        return self.seek_recorded(
            seconds=0.0,
            reset_recognition=(
                reset_recognition
            ),
        )

    def _resolve_processing_mode_locked(
        self,
    ) -> ProcessingMode:
        if (
            self._processing_mode_override
            is not None
        ):
            resolved = (
                self._processing_mode_override
            )

        else:
            source_status = self._source.status()

            resolved = processing_mode_for_source(
                source_status.get(
                    "source_type"
                )
            )

        self._active_processing_mode = (
            resolved
        )

        return resolved

    def _prepare_sequential_reader_locked(
        self,
    ) -> None:
        source_status = self._source.status()

        if source_status.get("live"):
            raise RuntimeError(
                "Live sources cannot use "
                "RECORDED_SEQUENTIAL mode."
            )

        # ApplicationState keeps the full local source path internally.
        source_path_value = app_state.source_uri

        if not source_path_value:
            source_path_value = source_status.get(
                "source_uri_masked"
            )

        if not source_path_value:
            raise RuntimeError(
                "Recorded-video path is unavailable."
            )

        source_path = Path(
            str(source_path_value)
        ).expanduser().resolve()

        current_status = (
            self._sequential_reader.status()
        )

        same_open_file = bool(
            current_status["opened"]
            and current_status["video_path"]
            and Path(
                current_status["video_path"]
            ).resolve()
            == source_path
        )

        if not same_open_file:
            # Recognition uses its own independent reader for recorded files.
            # Always begin a newly loaded recording from frame 0.  Do NOT copy
            # SourceManager.current_frame here: the frontend/raw preview may
            # already have advanced that separate reader (even to EOF) before
            # recognition is started.
            self._sequential_reader.open(
                source_path
            )

        else:
            # Starting processing again after a completed recording must rewind
            # the sequential recognition reader instead of immediately hitting
            # EOF and stopping the worker.
            if bool(current_status.get("finished")):
                self._sequential_reader.seek(
                    frame_index=0,
                )

            # A previous pause/stop can leave the reader paused.  start() means
            # processing should be able to read frames immediately.
            refreshed_status = self._sequential_reader.status()
            if bool(refreshed_status.get("paused")):
                self._sequential_reader.resume()

        self._recorded_video_path = (
            source_path
        )

    def _restore_persistent_identity_state_locked(self) -> None:
        """Hydrate identity/event state from SQLite and continue IDs safely."""

        vehicles = self._vehicle_repository.list_all(
            limit=10000,
            offset=0,
            newest_first=False,
        )
        events = self._event_repository.list_all(
            limit=10000,
            offset=0,
            newest_first=False,
        )
        appearances_by_vehicle = {
            int(vehicle.vehicle_id): self._vehicle_repository.list_appearances(
                int(vehicle.vehicle_id),
                newest_first=False,
            )
            for vehicle in vehicles
        }

        self._recognition_manager.restore_identity_state(
            vehicles=vehicles,
            events=events,
            appearances_by_vehicle=appearances_by_vehicle,
        )
        self._persisted_event_ids = {
            int(event.event_id)
            for event in events
        }

        latest_event = events[-1].to_dict() if events else None
        app_state.update_recognition_summary(
            current_vehicle_count=0,
            unique_vehicle_count=len(vehicles),
            vehicles_inside=sum(1 for vehicle in vehicles if vehicle.inside),
            total_in_events=sum(1 for event in events if event.event_type == "IN"),
            total_out_events=sum(1 for event in events if event.event_type == "OUT"),
            latest_plate=(latest_event or {}).get("plate"),
            latest_vehicle_id=(latest_event or {}).get("vehicle_id"),
        )
        app_state.update_latest_gate_event(latest_event)

    # ========================================================
    # ROI
    # ========================================================

    def reload_roi(self) -> dict[str, Any]:
        with self._lock:
            self._reload_roi_locked()

            return self.roi_status()

    def _reload_roi_locked(self) -> None:
        if self._roi_path.is_file():
            self._gate_roi = GateROI.load(
                self._roi_path
            )
        else:
            self._gate_roi = None

    def roi_status(self) -> dict[str, Any]:
        with self._lock:
            roi = self._gate_roi

            return {
                "path": str(
                    self._roi_path
                ),
                "file_exists": (
                    self._roi_path.is_file()
                ),
                "configured": (
                    roi is not None
                    and roi.configured
                ),
                "point_count": (
                    len(roi.points)
                    if roi is not None
                    else 0
                ),
                "source_width": (
                    roi.source_width
                    if roi is not None
                    else 0
                ),
                "source_height": (
                    roi.source_height
                    if roi is not None
                    else 0
                ),
                "use_roi_mask": (
                    self._use_roi_mask
                ),
                "draw_roi": self._draw_roi,
                "draw_roi_overlay": (
                    self._draw_roi_overlay
                ),
            }

    # ========================================================
    # Frame access
    # ========================================================

    def get_latest_raw_frame(
        self,
        *,
        copy_frame: bool = True,
    ) -> ProcessedFramePacket | None:
        with self._lock:
            return self._clone_processed_packet(
                self._latest_raw_frame,
                copy_frame=copy_frame,
            )

    def get_latest_annotated_frame(
        self,
        *,
        copy_frame: bool = True,
    ) -> ProcessedFramePacket | None:
        with self._lock:
            return self._clone_processed_packet(
                self._latest_annotated_frame,
                copy_frame=copy_frame,
            )

    def wait_for_annotated_frame(
        self,
        *,
        after_frame_id: int | None = None,
        timeout: float | None = None,
        copy_frame: bool = True,
    ) -> ProcessedFramePacket | None:
        deadline = (
            None
            if timeout is None
            else time.monotonic()
            + max(0.0, float(timeout))
        )

        with self._condition:
            while True:
                packet = (
                    self._latest_annotated_frame
                )

                if (
                    packet is not None
                    and (
                        after_frame_id is None
                        or packet.frame_id
                        > after_frame_id
                    )
                ):
                    return (
                        self._clone_processed_packet(
                            packet,
                            copy_frame=copy_frame,
                        )
                    )

                if (
                    not self._running
                    and packet is None
                ):
                    return None

                if deadline is None:
                    self._condition.wait()
                    continue

                remaining = (
                    deadline
                    - time.monotonic()
                )

                if remaining <= 0:
                    return None

                self._condition.wait(
                    timeout=remaining
                )

    def get_latest_result(
        self,
    ) -> RecognitionFrameResult | None:
        with self._lock:
            return self._latest_result

    @staticmethod
    def _clone_processed_packet(
        packet: ProcessedFramePacket | None,
        *,
        copy_frame: bool,
    ) -> ProcessedFramePacket | None:
        if packet is None:
            return None

        return ProcessedFramePacket(
            frame=(
                packet.frame.copy()
                if copy_frame
                else packet.frame
            ),
            frame_id=packet.frame_id,
            source_timestamp=(
                packet.source_timestamp
            ),
            updated_at=packet.updated_at,
            width=packet.width,
            height=packet.height,
        )

    # ========================================================
    # Encoded frame helpers
    # ========================================================

    def get_latest_annotated_jpeg(
        self,
        *,
        quality: int = 85,
    ) -> bytes | None:
        packet = self.get_latest_annotated_frame(
            copy_frame=False
        )

        if packet is None:
            return None

        resolved_quality = max(
            1,
            min(
                int(quality),
                100,
            ),
        )

        success, encoded = cv2.imencode(
            ".jpg",
            packet.frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                resolved_quality,
            ],
        )

        if not success:
            return None

        return encoded.tobytes()

    # ========================================================
    # Status
    # ========================================================

    def status(self) -> dict[str, Any]:
        with self._lock:
            thread_alive = (
                self._thread is not None
                and self._thread.is_alive()
            )

            return {
                "initialized": self._initialized,
                "running": self._running,
                "paused": self._paused,
                "shutdown_requested": (
                    self._shutdown_requested
                ),
                "thread_alive": thread_alive,

                "last_processed_frame_id": (
                    self._last_processed_frame_id
                ),
                "total_frames_processed": (
                    self._total_frames_processed
                ),
                "total_errors": (
                    self._total_errors
                ),
                "processing_fps": round(
                    self._processing_fps,
                    3,
                ),
                "last_processing_time_ms": round(
                    self._last_processing_time_ms,
                    2,
                ),
                "last_error": self._last_error,

                "latest_raw_frame": (
                    self._latest_raw_frame.metadata()
                    if self._latest_raw_frame
                    is not None
                    else None
                ),
                "latest_annotated_frame": (
                    self
                    ._latest_annotated_frame
                    .metadata()
                    if self._latest_annotated_frame
                    is not None
                    else None
                ),
                "latest_result_available": (
                    self._latest_result is not None
                ),

                "processing_mode": (
                    self.processing_mode_status()
                ),
                "roi": self.roi_status(),

                "persistence": {
                    "total_vehicle_upserts": (
                        self._total_vehicle_upserts
                    ),
                    "total_appearance_upserts": (
                        self._total_appearance_upserts
                    ),
                    "total_event_upserts": (
                        self._total_event_upserts
                    ),
                    "persisted_event_ids": sorted(
                        self._persisted_event_ids
                    ),
                    "total_errors": (
                        self._total_persistence_errors
                    ),
                    "last_error": (
                        self._last_persistence_error
                    ),
                    "vehicle_repository": (
                        self._vehicle_repository.statistics()
                    ),
                    "event_repository": (
                        self._event_repository.statistics()
                    ),
                },

                "source": self._source.status(),
                "recognition_manager": (
                    self
                    ._recognition_manager
                    .status()
                ),
            }

    # ========================================================
    # Internal helpers
    # ========================================================

    def _update_fps_locked(self) -> None:
        self._fps_window_frames += 1

        elapsed = (
            time.perf_counter()
            - self._fps_window_started_at
        )

        if elapsed < 1.0:
            return

        self._processing_fps = (
            self._fps_window_frames
            / elapsed
        )

        self._fps_window_frames = 0
        self._fps_window_started_at = (
            time.perf_counter()
        )

    def _record_error(
        self,
        exc: Exception,
    ) -> None:
        message = str(exc)

        with self._lock:
            self._total_errors += 1
            self._last_error = message

        app_state.record_recognition_error(
            message
        )
        app_state.update_status_message(
            f"Recognition error: {message}"
        )

    def _ensure_worker_started(self) -> None:
        if (
            self._thread is None
            or not self._thread.is_alive()
        ):
            raise RuntimeError(
                "Recognition worker is not running."
            )


recognition_service = RecognitionService()