from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import cv2

from app.source.frame_buffer import FramePacket


class SequentialVideoReader:
    """
    Sequential frame reader for recorded video files.

    Unlike the live FrameReader/LatestFrameBuffer pipeline, this reader
    advances only when read_next() is called. Therefore, no recorded
    frames are intentionally skipped.

    Intended use:
    - uploaded videos
    - existing local video files
    - offline processing
    - reliable ByteTrack continuity
    - multi-frame OCR consensus
    """

    def __init__(
        self,
        *,
        default_fps: float = 25.0,
    ) -> None:
        self._lock = threading.RLock()
        self._condition = threading.Condition(
            self._lock
        )

        self._default_fps = max(
            1.0,
            float(default_fps),
        )

        self._capture: cv2.VideoCapture | None = None
        self._video_path: Path | None = None

        self._opened = False
        self._paused = False
        self._finished = False
        self._stopped = True

        self._width = 0
        self._height = 0
        self._fps = self._default_fps
        self._total_frames = 0
        self._duration_seconds = 0.0

        self._current_frame_index = 0
        self._last_frame_id = 0
        self._last_source_timestamp = 0.0
        self._last_read_at: float | None = None

        self._total_frames_read = 0
        self._total_read_errors = 0
        self._last_error: str | None = None

    # ========================================================
    # Lifecycle
    # ========================================================

    def open(
        self,
        video_path: str | Path,
    ) -> dict[str, Any]:
        """
        Open a recorded video file.

        Any previously-opened video is released first.
        """

        path = Path(
            video_path
        ).expanduser().resolve()

        if not path.is_file():
            raise FileNotFoundError(
                f"Recorded video not found: {path}"
            )

        with self._condition:
            self._release_capture_locked()

            capture = cv2.VideoCapture(
                str(path)
            )

            if not capture.isOpened():
                capture.release()

                raise RuntimeError(
                    f"OpenCV could not open recorded video: {path}"
                )

            width = int(
                capture.get(
                    cv2.CAP_PROP_FRAME_WIDTH
                )
            )

            height = int(
                capture.get(
                    cv2.CAP_PROP_FRAME_HEIGHT
                )
            )

            fps = float(
                capture.get(
                    cv2.CAP_PROP_FPS
                )
            )

            if fps <= 0:
                fps = self._default_fps

            total_frames = int(
                capture.get(
                    cv2.CAP_PROP_FRAME_COUNT
                )
            )

            duration_seconds = (
                total_frames / fps
                if total_frames > 0
                and fps > 0
                else 0.0
            )

            self._capture = capture
            self._video_path = path

            self._opened = True
            self._paused = False
            self._finished = False
            self._stopped = False

            self._width = max(
                0,
                width,
            )
            self._height = max(
                0,
                height,
            )
            self._fps = max(
                1.0,
                fps,
            )
            self._total_frames = max(
                0,
                total_frames,
            )
            self._duration_seconds = max(
                0.0,
                duration_seconds,
            )

            self._current_frame_index = int(
                capture.get(
                    cv2.CAP_PROP_POS_FRAMES
                )
            )
            self._last_frame_id = 0
            self._last_source_timestamp = 0.0
            self._last_read_at = None

            self._total_frames_read = 0
            self._total_read_errors = 0
            self._last_error = None

            self._condition.notify_all()

            return self.status()

    def stop(self) -> dict[str, Any]:
        """
        Stop reading and release the current VideoCapture.
        """

        with self._condition:
            self._stopped = True
            self._paused = False
            self._finished = False

            self._release_capture_locked()

            self._condition.notify_all()

            return self.status()

    def close(self) -> None:
        self.stop()

    # ========================================================
    # Sequential reading
    # ========================================================

    def read_next(
        self,
        *,
        copy_frame: bool = True,
        wait_while_paused: bool = True,
        pause_wait_timeout: float = 0.25,
    ) -> FramePacket | None:
        """
        Read exactly one next frame.

        Returns None when:
        - the video has finished
        - the reader has been stopped
        - the reader is paused and wait_while_paused=False

        When paused and wait_while_paused=True, this method waits until
        resume(), seek(), restart(), or stop() changes the state.
        """

        with self._condition:
            self._ensure_open_locked()

            while self._paused and not self._stopped:
                if not wait_while_paused:
                    return None

                self._condition.wait(
                    timeout=max(
                        0.05,
                        float(
                            pause_wait_timeout
                        ),
                    )
                )

            if self._stopped:
                return None

            if self._finished:
                return None

            capture = self._capture

            if capture is None:
                return None

            try:
                success, frame = capture.read()

            except Exception as exc:
                self._total_read_errors += 1
                self._last_error = str(exc)

                raise RuntimeError(
                    "Recorded-video frame read failed: "
                    f"{exc}"
                ) from exc

            if not success or frame is None:
                self._finished = True
                self._paused = False
                self._last_error = None

                self._condition.notify_all()

                return None

            # OpenCV returns the position of the next frame after read().
            next_position = int(
                capture.get(
                    cv2.CAP_PROP_POS_FRAMES
                )
            )

            frame_id = max(
                1,
                next_position,
            )

            source_timestamp = float(
                capture.get(
                    cv2.CAP_PROP_POS_MSEC
                )
            ) / 1000.0

            if source_timestamp <= 0:
                source_timestamp = (
                    (frame_id - 1)
                    / max(
                        self._fps,
                        1.0,
                    )
                )

            self._current_frame_index = (
                next_position
            )
            self._last_frame_id = frame_id
            self._last_source_timestamp = max(
                0.0,
                source_timestamp,
            )
            self._last_read_at = time.time()

            self._total_frames_read += 1
            self._last_error = None

            height, width = frame.shape[:2]

            packet_frame = (
                frame.copy()
                if copy_frame
                else frame
            )

            return FramePacket(
                   frame=packet_frame,
                   frame_id=frame_id,
                   source_timestamp=self._last_source_timestamp,
                   source_fps=self._fps,
                   captured_at=self._last_read_at,
                   width=int(width),
                   height=int(height),
                 )

    # ========================================================
    # Playback control
    # ========================================================

    def pause(self) -> dict[str, Any]:
        with self._condition:
            self._ensure_open_locked()

            if self._finished:
                return self.status()

            self._paused = True
            self._condition.notify_all()

            return self.status()

    def resume(self) -> dict[str, Any]:
        with self._condition:
            self._ensure_open_locked()

            if self._finished:
                raise RuntimeError(
                    "Recorded video has finished. "
                    "Call restart() or seek() before resume()."
                )

            self._paused = False
            self._stopped = False

            self._condition.notify_all()

            return self.status()

    def restart(self) -> dict[str, Any]:
        """
        Seek to the first frame and clear finished/paused state.
        """

        return self.seek(
            seconds=0.0
        )

    def seek(
        self,
        *,
        seconds: float | None = None,
        frame_index: int | None = None,
    ) -> dict[str, Any]:
        """
        Seek to a recorded-video position.

        Provide either seconds or frame_index, not both.
        """

        if (
            seconds is None
            and frame_index is None
        ):
            raise ValueError(
                "Provide seconds or frame_index."
            )

        if (
            seconds is not None
            and frame_index is not None
        ):
            raise ValueError(
                "Provide only one of seconds or frame_index."
            )

        with self._condition:
            self._ensure_open_locked()

            capture = self._capture

            if capture is None:
                raise RuntimeError(
                    "Recorded-video capture is unavailable."
                )

            if seconds is not None:
                target_seconds = max(
                    0.0,
                    float(seconds),
                )

                if (
                    self._duration_seconds > 0
                ):
                    target_seconds = min(
                        target_seconds,
                        self._duration_seconds,
                    )

                success = capture.set(
                    cv2.CAP_PROP_POS_MSEC,
                    target_seconds * 1000.0,
                )

                if not success:
                    target_frame = int(
                        round(
                            target_seconds
                            * self._fps
                        )
                    )

                    success = capture.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        target_frame,
                    )

            else:
                target_frame = max(
                    0,
                    int(frame_index or 0),
                )

                if self._total_frames > 0:
                    target_frame = min(
                        target_frame,
                        self._total_frames,
                    )

                success = capture.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    target_frame,
                )

            if not success:
                raise RuntimeError(
                    "OpenCV could not seek the recorded video."
                )

            self._current_frame_index = int(
                capture.get(
                    cv2.CAP_PROP_POS_FRAMES
                )
            )

            self._last_frame_id = (
                self._current_frame_index
            )

            self._last_source_timestamp = float(
                capture.get(
                    cv2.CAP_PROP_POS_MSEC
                )
            ) / 1000.0

            if (
                self._last_source_timestamp <= 0
                and self._fps > 0
            ):
                self._last_source_timestamp = (
                    self._current_frame_index
                    / self._fps
                )

            self._paused = False
            self._finished = False
            self._stopped = False
            self._last_error = None

            self._condition.notify_all()

            return self.status()

    # ========================================================
    # State helpers
    # ========================================================

    def is_opened(self) -> bool:
        with self._lock:
            return bool(
                self._opened
                and self._capture is not None
                and self._capture.isOpened()
            )

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def is_finished(self) -> bool:
        with self._lock:
            return self._finished

    def current_time_seconds(self) -> float:
        with self._lock:
            return max(
                0.0,
                self._last_source_timestamp,
            )

    def current_frame_index(self) -> int:
        with self._lock:
            return max(
                0,
                self._current_frame_index,
            )

    # ========================================================
    # Status
    # ========================================================

    def status(self) -> dict[str, Any]:
        with self._lock:
            progress_ratio = 0.0

            if self._total_frames > 0:
                progress_ratio = min(
                    max(
                        self._current_frame_index
                        / self._total_frames,
                        0.0,
                    ),
                    1.0,
                )

            return {
                "opened": self._opened,
                "capture_opened": (
                    self._capture is not None
                    and self._capture.isOpened()
                ),
                "video_path": (
                    str(self._video_path)
                    if self._video_path is not None
                    else None
                ),
                "video_name": (
                    self._video_path.name
                    if self._video_path is not None
                    else None
                ),
                "paused": self._paused,
                "finished": self._finished,
                "stopped": self._stopped,
                "width": self._width,
                "height": self._height,
                "fps": self._fps,
                "total_frames": self._total_frames,
                "duration_seconds": (
                    self._duration_seconds
                ),
                "current_frame_index": (
                    self._current_frame_index
                ),
                "last_frame_id": (
                    self._last_frame_id
                ),
                "current_time_seconds": (
                    self._last_source_timestamp
                ),
                "progress_ratio": round(
                    progress_ratio,
                    6,
                ),
                "progress_percent": round(
                    progress_ratio * 100.0,
                    3,
                ),
                "total_frames_read": (
                    self._total_frames_read
                ),
                "total_read_errors": (
                    self._total_read_errors
                ),
                "last_read_at": (
                    self._last_read_at
                ),
                "last_error": self._last_error,
            }

    # ========================================================
    # Internal helpers
    # ========================================================

    def _ensure_open_locked(self) -> None:
        if (
            not self._opened
            or self._capture is None
            or not self._capture.isOpened()
        ):
            raise RuntimeError(
                "Open a recorded video before using "
                "SequentialVideoReader."
            )

    def _release_capture_locked(self) -> None:
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass

        self._capture = None
        self._opened = False


sequential_video_reader = (
    SequentialVideoReader()
)