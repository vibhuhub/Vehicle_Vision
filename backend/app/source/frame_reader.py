from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import cv2

from app.core.state import app_state
from app.source.frame_buffer import LatestFrameBuffer


class FrameReader:
    """
    Continuously reads frames from an OpenCV VideoCapture object.

    Responsibilities:
    - run frame acquisition in a background thread
    - respect start, pause, resume and stop
    - write the latest frame into LatestFrameBuffer
    - update shared application state
    - maintain approximate reader FPS
    - handle end-of-video
    - prepare for future live-source reconnection

    This class does not perform:
    - vehicle detection
    - tracking
    - plate detection
    - OCR
    - drawing
    - video streaming
    """

    def __init__(
        self,
        *,
        frame_buffer: LatestFrameBuffer,
        capture_getter: Callable[[], cv2.VideoCapture | None],
        is_live_getter: Callable[[], bool],
        reconnect_callback: Callable[[], bool] | None = None,
    ) -> None:
        self._frame_buffer = frame_buffer
        self._capture_getter = capture_getter
        self._is_live_getter = is_live_getter
        self._reconnect_callback = reconnect_callback

        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)

        self._thread: threading.Thread | None = None

        self._shutdown_requested = False
        self._running = False
        self._paused = False

        self._frame_id = 0

        self._reader_fps = 0.0
        self._fps_window_started_at = time.perf_counter()
        self._fps_window_frames = 0

        self._last_error: str | None = None

        self._max_reconnect_attempts = 10
        self._reconnect_delay_seconds = 2.0

    # ========================================================
    # Thread lifecycle
    # ========================================================

    def initialize(self) -> None:
        """
        Prepare the reader for use.

        This does not begin frame reading.
        """

        with self._condition:
            self._shutdown_requested = False
            self._running = False
            self._paused = False

            self._frame_id = 0

            self._reader_fps = 0.0
            self._fps_window_started_at = time.perf_counter()
            self._fps_window_frames = 0

            self._last_error = None

            if self._frame_buffer.status()["closed"]:
                self._frame_buffer.reopen()
            else:
                self._frame_buffer.clear()

    def start(self) -> None:
        """
        Start or resume frame reading.

        The background thread is created only once.
        """

        capture = self._capture_getter()

        if capture is None or not capture.isOpened():
            raise RuntimeError(
                "Cannot start frame reader because no valid source is open."
            )

        with self._condition:
            self._shutdown_requested = False
            self._running = True
            self._paused = False

            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run,
                    name="vehicle-vision-frame-reader",
                    daemon=True,
                )
                self._thread.start()

            self._condition.notify_all()

        app_state.mark_source_started()
        app_state.update_status_message("Frame reader started")

    def pause(self) -> None:
        """
        Pause reading without terminating the worker thread.
        """

        with self._condition:
            if not self._running:
                raise RuntimeError("Frame reader is not running.")

            self._paused = True
            self._condition.notify_all()

        app_state.mark_source_paused()
        app_state.update_status_message("Frame reader paused")

    def resume(self) -> None:
        """
        Resume reading after pause.
        """

        capture = self._capture_getter()

        if capture is None or not capture.isOpened():
            raise RuntimeError(
                "Cannot resume because the media source is not open."
            )

        with self._condition:
            self._running = True
            self._paused = False
            self._condition.notify_all()

        app_state.mark_source_resumed()
        app_state.update_status_message("Frame reader resumed")

    def stop(self, *, reset_position: bool = True) -> None:
        """
        Stop frame reading while keeping the worker thread available.

        For recorded video, reset_position returns playback to frame zero.
        For live sources, seeking is ignored.
        """

        with self._condition:
            self._running = False
            self._paused = False
            self._condition.notify_all()

        capture = self._capture_getter()

        if (
            reset_position
            and not self._is_live_getter()
            and capture is not None
            and capture.isOpened()
        ):
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self._frame_id = 0
        self._frame_buffer.clear()

        app_state.mark_source_stopped()
        app_state.update_status_message("Frame reader stopped")

    def shutdown(self, timeout: float = 5.0) -> None:
        """
        Permanently stop the worker thread.

        Called during backend shutdown or service replacement.
        """

        with self._condition:
            self._shutdown_requested = True
            self._running = False
            self._paused = False
            self._condition.notify_all()

        thread = self._thread

        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=timeout)

        with self._condition:
            self._thread = None

        self._frame_buffer.clear()

        app_state.mark_processing_stopped()
        app_state.update_status_message("Frame reader shut down")

    # ========================================================
    # Reader loop
    # ========================================================

    def _run(self) -> None:
        """
        Background thread loop.
        """

        while True:
            with self._condition:
                while (
                    not self._shutdown_requested
                    and (
                        not self._running
                        or self._paused
                    )
                ):
                    self._condition.wait(timeout=0.5)

                if self._shutdown_requested:
                    break

            capture = self._capture_getter()

            if capture is None or not capture.isOpened():
                if self._handle_source_failure(
                    "Media source is not open."
                ):
                    continue

                self._stop_after_failure()
                continue

            frame_started_at = time.perf_counter()

            success, frame = capture.read()

            if not success or frame is None:
                if self._is_live_getter():
                    if self._handle_source_failure(
                        "Unable to read frame from live source."
                    ):
                        continue

                    self._stop_after_failure()
                    continue

                self._handle_end_of_recorded_video()
                continue

            self._frame_id += 1

            source_fps = float(
                capture.get(cv2.CAP_PROP_FPS)
            )

            if source_fps < 0:
                source_fps = 0.0

            source_timestamp = self._calculate_source_timestamp(
                capture=capture,
                source_fps=source_fps,
            )

            packet = self._frame_buffer.write(
                frame,
                frame_id=self._frame_id,
                source_timestamp=source_timestamp,
                source_fps=source_fps,
                captured_at=time.time(),
            )

            source_frame_position = int(
                capture.get(cv2.CAP_PROP_POS_FRAMES)
            )

            if source_frame_position <= 0:
                source_frame_position = packet.frame_id

            app_state.update_source_frame(
                source_frame_position
            )

            self._update_reader_fps()

            self._last_error = None

            if not self._is_live_getter():
                self._pace_recorded_video(
                    frame_started_at=frame_started_at,
                    source_fps=source_fps,
                )

    # ========================================================
    # Timing
    # ========================================================

    def _calculate_source_timestamp(
        self,
        *,
        capture: cv2.VideoCapture,
        source_fps: float,
    ) -> float:
        """
        Determine timestamp within the source.

        For recorded videos, CAP_PROP_POS_MSEC is preferred.
        For live sources, the backend capture time is used.
        """

        if self._is_live_getter():
            return time.time()

        position_milliseconds = float(
            capture.get(cv2.CAP_PROP_POS_MSEC)
        )

        if position_milliseconds > 0:
            return position_milliseconds / 1000.0

        if source_fps > 0:
            return self._frame_id / source_fps

        return 0.0

    def _pace_recorded_video(
        self,
        *,
        frame_started_at: float,
        source_fps: float,
    ) -> None:
        """
        Keep recorded video reading close to its original playback FPS.

        Without pacing, OpenCV could consume the whole file immediately.
        """

        if source_fps <= 0:
            return

        target_frame_duration = 1.0 / source_fps

        processing_time = (
            time.perf_counter() - frame_started_at
        )

        sleep_time = (
            target_frame_duration - processing_time
        )

        if sleep_time > 0:
            time.sleep(sleep_time)

    def _update_reader_fps(self) -> None:
        self._fps_window_frames += 1

        elapsed = (
            time.perf_counter()
            - self._fps_window_started_at
        )

        if elapsed < 1.0:
            return

        self._reader_fps = (
            self._fps_window_frames / elapsed
        )

        self._fps_window_frames = 0
        self._fps_window_started_at = (
            time.perf_counter()
        )

    # ========================================================
    # End-of-video and reconnect handling
    # ========================================================

    def _handle_end_of_recorded_video(self) -> None:
        with self._condition:
            self._running = False
            self._paused = False

        app_state.mark_source_finished()
        app_state.update_status_message(
            "Recorded video finished"
        )

    def _handle_source_failure(
        self,
        message: str,
    ) -> bool:
        """
        Try reconnecting a live source.

        Returns True when the reader should retry.
        """

        self._last_error = message
        app_state.mark_source_disconnected()
        app_state.update_status_message(message)

        if not self._is_live_getter():
            return False

        if self._reconnect_callback is None:
            return False

        snapshot = app_state.snapshot()

        if (
            snapshot["reconnect_attempts"]
            >= self._max_reconnect_attempts
        ):
            app_state.update_status_message(
                "Maximum reconnect attempts reached"
            )
            return False

        app_state.mark_source_reconnecting()

        time.sleep(self._reconnect_delay_seconds)

        try:
            reconnected = bool(
                self._reconnect_callback()
            )
        except Exception as exc:
            self._last_error = str(exc)
            return True

        if reconnected:
            app_state.mark_source_reconnected()
            app_state.update_status_message(
                "Live source reconnected"
            )

        return True

    def _stop_after_failure(self) -> None:
        with self._condition:
            self._running = False
            self._paused = False

        app_state.mark_source_disconnected()

    # ========================================================
    # Public status
    # ========================================================

    def is_running(self) -> bool:
        with self._lock:
            return (
                self._running
                and not self._paused
                and not self._shutdown_requested
            )

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def status(self) -> dict[str, Any]:
        with self._lock:
            thread_alive = (
                self._thread is not None
                and self._thread.is_alive()
            )

            return {
                "thread_alive": thread_alive,
                "running": self._running,
                "paused": self._paused,
                "shutdown_requested": (
                    self._shutdown_requested
                ),
                "frame_id": self._frame_id,
                "reader_fps": round(
                    self._reader_fps,
                    2,
                ),
                "last_error": self._last_error,
                "live_source": (
                    self._is_live_getter()
                ),
                "buffer": self._frame_buffer.status(),
            }