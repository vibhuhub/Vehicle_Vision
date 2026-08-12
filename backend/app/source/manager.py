from __future__ import annotations

import multiprocessing as mp
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import cv2

from app.core.state import app_state
from app.schemas.source import SourceType
from app.source.frame_buffer import (
    LatestFrameBuffer,
    latest_frame_buffer,
)
from app.source.frame_reader import FrameReader


def _network_capture_worker(
    source: str,
    open_timeout_ms: int,
    read_timeout_ms: int,
    command_queue: mp.Queue,
    frame_queue: mp.Queue,
    status_queue: mp.Queue,
) -> None:
    """
    Child-process worker for RTSP/HTTP capture.

    OpenCV/FFmpeg can block inside native code while opening a network
    stream. Running the capture in a child process allows the parent
    process to terminate it if the connection attempt exceeds the timeout.
    """

    if source.lower().startswith(("rtsp://", "rtsps://")):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp"
            f"|timeout;{open_timeout_ms * 1000}"
        )

    capture: cv2.VideoCapture | None = None

    try:
        params: list[int] = []

        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params.extend(
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    int(open_timeout_ms),
                ]
            )

        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params.extend(
                [
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    int(read_timeout_ms),
                ]
            )

        try:
            if params:
                capture = cv2.VideoCapture(
                    source,
                    cv2.CAP_FFMPEG,
                    params,
                )
            else:
                capture = cv2.VideoCapture(
                    source,
                    cv2.CAP_FFMPEG,
                )
        except (TypeError, cv2.error):
            capture = cv2.VideoCapture(
                source,
                cv2.CAP_FFMPEG,
            )

        if capture is None or not capture.isOpened():
            status_queue.put(
                {
                    "opened": False,
                    "error": "OpenCV/FFmpeg could not open the live stream.",
                }
            )
            return

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)

        status_queue.put(
            {
                "opened": True,
                "width": max(0, width),
                "height": max(0, height),
                "fps": max(0.0, fps),
            }
        )

        while True:
            try:
                command = command_queue.get_nowait()
                if command == "stop":
                    break
            except queue.Empty:
                pass

            success, frame = capture.read()

            if not success or frame is None or frame.size == 0:
                status_queue.put(
                    {
                        "opened": False,
                        "error": "Unable to read a frame from the live stream.",
                    }
                )
                break

            # Keep only the latest frame so a slow consumer does not build
            # an ever-growing backlog.
            try:
                while True:
                    frame_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                frame_queue.put_nowait(frame)
            except queue.Full:
                pass

    except BaseException as exc:
        try:
            status_queue.put(
                {
                    "opened": False,
                    "error": str(exc),
                }
            )
        except Exception:
            pass

    finally:
        if capture is not None:
            capture.release()


class ProcessLiveCapture:
    """
    VideoCapture-compatible wrapper for RTSP and HTTP streams.

    The actual cv2.VideoCapture object runs in a separate process. This
    prevents FastAPI from hanging forever when OpenCV blocks inside native
    FFmpeg code.
    """

    def __init__(
        self,
        source: str,
        *,
        open_timeout_seconds: float = 12.0,
        read_timeout_seconds: float = 12.0,
    ) -> None:
        self._source = source
        self._open_timeout_seconds = max(1.0, float(open_timeout_seconds))
        self._read_timeout_seconds = max(1.0, float(read_timeout_seconds))

        context = mp.get_context("spawn")

        self._command_queue: mp.Queue = context.Queue(maxsize=4)
        self._frame_queue: mp.Queue = context.Queue(maxsize=2)
        self._status_queue: mp.Queue = context.Queue(maxsize=8)

        self._process = context.Process(
            target=_network_capture_worker,
            args=(
                source,
                int(self._open_timeout_seconds * 1000),
                int(self._read_timeout_seconds * 1000),
                self._command_queue,
                self._frame_queue,
                self._status_queue,
            ),
            name="vehiclevision-network-capture",
            daemon=True,
        )

        self._opened = False
        self._released = False
        self._width = 0
        self._height = 0
        self._fps = 0.0
        self._last_error: str | None = None
        self._frame_position = 0

        self._process.start()
        self._wait_until_opened()

    def _wait_until_opened(self) -> None:
        deadline = time.monotonic() + self._open_timeout_seconds

        while time.monotonic() < deadline:
            if not self._process.is_alive():
                break

            try:
                status = self._status_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if bool(status.get("opened")):
                self._opened = True
                self._width = int(status.get("width") or 0)
                self._height = int(status.get("height") or 0)
                self._fps = float(status.get("fps") or 0.0)
                return

            self._last_error = str(
                status.get("error")
                or "Could not open live source."
            )
            break

        self.release()

        raise RuntimeError(
            self._last_error
            or (
                "Timed out while opening the live stream "
                f"after {self._open_timeout_seconds:.0f} seconds."
            )
        )

    def isOpened(self) -> bool:
        return (
            self._opened
            and not self._released
            and self._process.is_alive()
        )

    def read(self):
        if not self.isOpened():
            return False, None

        deadline = time.monotonic() + self._read_timeout_seconds

        while time.monotonic() < deadline:
            self._drain_status()

            if not self.isOpened():
                return False, None

            try:
                frame = self._frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if frame is None:
                continue

            self._frame_position += 1
            return True, frame

        self._last_error = (
            "Timed out waiting for the next live-stream frame."
        )
        return False, None

    def _drain_status(self) -> None:
        while True:
            try:
                status = self._status_queue.get_nowait()
            except queue.Empty:
                return

            if not bool(status.get("opened")):
                self._last_error = str(
                    status.get("error")
                    or "Live stream disconnected."
                )
                self._opened = False

    def get(self, property_id: int) -> float:
        if property_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)

        if property_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)

        if property_id == cv2.CAP_PROP_FPS:
            return float(self._fps)

        if property_id == cv2.CAP_PROP_FRAME_COUNT:
            return 0.0

        if property_id == cv2.CAP_PROP_POS_FRAMES:
            return float(self._frame_position)

        if property_id == cv2.CAP_PROP_POS_MSEC:
            return 0.0

        return 0.0

    def set(self, property_id: int, value: float) -> bool:
        del property_id, value
        return False

    def release(self) -> None:
        if self._released:
            return

        self._released = True
        self._opened = False

        try:
            self._command_queue.put_nowait("stop")
        except Exception:
            pass

        if self._process.is_alive():
            self._process.join(timeout=1.5)

        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=2.0)

        for resource in (
            self._command_queue,
            self._frame_queue,
            self._status_queue,
        ):
            try:
                resource.close()
            except Exception:
                pass

    @property
    def last_error(self) -> str | None:
        return self._last_error


class SourceManager:
    """
    Central controller for recorded video, USB, RTSP and HTTP sources.
    """

    LIVE_OPEN_TIMEOUT_SECONDS = 12.0
    LIVE_READ_TIMEOUT_SECONDS = 12.0

    def __init__(
        self,
        frame_buffer: LatestFrameBuffer | None = None,
    ) -> None:
        self._lock = threading.RLock()

        # OpenCV VideoCapture for file/USB, ProcessLiveCapture for RTSP/HTTP.
        self._capture: Any | None = None

        self._source_type: SourceType | None = None
        self._source_value: str | int | None = None

        self._frame_buffer = (
            frame_buffer
            if frame_buffer is not None
            else latest_frame_buffer
        )

        self._reader = FrameReader(
            frame_buffer=self._frame_buffer,
            capture_getter=self.get_capture,
            is_live_getter=self.is_live,
            reconnect_callback=self._reconnect_for_reader,
        )

        self._initialized = False

    # ========================================================
    # Lifecycle
    # ========================================================

    def initialize(self) -> None:
        with self._lock:
            if self._initialized:
                return

            self._reader.initialize()
            self._initialized = True
            app_state.update_status_message(
                "Source manager initialized"
            )

    def shutdown(self) -> None:
        with self._lock:
            self._reader.shutdown()
            self._release_capture()

            self._source_type = None
            self._source_value = None
            self._initialized = False

            app_state.clear_source()
            app_state.update_status_message(
                "Source manager shut down"
            )

    # ========================================================
    # Source loading
    # ========================================================

    def load(
        self,
        source_type: SourceType,
        source: str | int,
    ) -> dict[str, Any]:
        if not self._initialized:
            self.initialize()

        with self._lock:
            self.close()

            if source_type == SourceType.VIDEO_FILE:
                self._load_video_file(str(source))

            elif source_type == SourceType.USB_CAMERA:
                self._load_usb_camera(source)

            elif source_type == SourceType.RTSP:
                self._load_rtsp_stream(str(source))

            elif source_type == SourceType.HTTP_STREAM:
                self._load_http_stream(str(source))

            else:
                raise ValueError(
                    f"Unsupported source type: {source_type}"
                )

            return self.status()

    def _load_video_file(self, source: str) -> None:
        path = Path(source).expanduser()

        if not path.is_absolute():
            path = Path.cwd() / path

        path = path.resolve()

        if not path.is_file():
            raise FileNotFoundError(
                f"Video file not found: {path}"
            )

        capture = cv2.VideoCapture(str(path))

        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                f"OpenCV could not open video: {path}"
            )

        self._capture = capture
        self._source_type = SourceType.VIDEO_FILE
        self._source_value = str(path)

        metadata = self._read_capture_metadata(
            capture=capture,
            live=False,
        )

        app_state.set_source_information(
            source_type=SourceType.VIDEO_FILE.value,
            source_name=path.name,
            source_uri=str(path),
            source_uri_masked=str(path),
            source_live=False,
            width=metadata["width"],
            height=metadata["height"],
            fps=metadata["fps"],
            total_frames=metadata["total_frames"],
            duration_seconds=metadata["duration_seconds"],
        )

        self._reader.initialize()
        app_state.update_status_message(
            f"Video loaded: {path.name}"
        )

    def _load_usb_camera(
        self,
        source: str | int,
    ) -> None:
        try:
            camera_index = int(source)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "USB camera source must be a camera index, "
                "for example 0 or 1."
            ) from exc

        capture = cv2.VideoCapture(
            camera_index,
            cv2.CAP_DSHOW,
        )

        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                f"Could not open USB camera index {camera_index}."
            )

        self._capture = capture
        self._source_type = SourceType.USB_CAMERA
        self._source_value = camera_index

        metadata = self._read_capture_metadata(
            capture=capture,
            live=True,
        )

        app_state.set_source_information(
            source_type=SourceType.USB_CAMERA.value,
            source_name=f"USB Camera {camera_index}",
            source_uri=str(camera_index),
            source_uri_masked=str(camera_index),
            source_live=True,
            width=metadata["width"],
            height=metadata["height"],
            fps=metadata["fps"],
            total_frames=0,
            duration_seconds=0.0,
        )

        self._reader.initialize()
        app_state.update_status_message(
            f"USB camera opened: {camera_index}"
        )

    def _load_rtsp_stream(self, source: str) -> None:
        if not source.lower().startswith(
            ("rtsp://", "rtsps://")
        ):
            raise ValueError(
                "RTSP source must begin with rtsp:// or rtsps://"
            )

        app_state.update_status_message(
            "Connecting to RTSP stream..."
        )

        capture = self._open_live_stream(source)

        self._capture = capture
        self._source_type = SourceType.RTSP
        self._source_value = source

        metadata = self._read_capture_metadata(
            capture=capture,
            live=True,
        )

        app_state.set_source_information(
            source_type=SourceType.RTSP.value,
            source_name=self._source_display_name(source),
            source_uri=source,
            source_uri_masked=self._mask_uri(source),
            source_live=True,
            width=metadata["width"],
            height=metadata["height"],
            fps=metadata["fps"],
            total_frames=0,
            duration_seconds=0.0,
        )

        self._reader.initialize()
        app_state.update_status_message(
            "RTSP source connected"
        )

    def _load_http_stream(self, source: str) -> None:
        if not source.lower().startswith(
            ("http://", "https://")
        ):
            raise ValueError(
                "HTTP stream must begin with http:// or https://"
            )

        app_state.update_status_message(
            "Connecting to HTTP stream..."
        )

        capture = self._open_live_stream(source)

        self._capture = capture
        self._source_type = SourceType.HTTP_STREAM
        self._source_value = source

        metadata = self._read_capture_metadata(
            capture=capture,
            live=True,
        )

        app_state.set_source_information(
            source_type=SourceType.HTTP_STREAM.value,
            source_name=self._source_display_name(source),
            source_uri=source,
            source_uri_masked=self._mask_uri(source),
            source_live=True,
            width=metadata["width"],
            height=metadata["height"],
            fps=metadata["fps"],
            total_frames=0,
            duration_seconds=0.0,
        )

        self._reader.initialize()
        app_state.update_status_message(
            "HTTP stream connected"
        )

    # ========================================================
    # Source controls
    # ========================================================

    def start(self) -> dict[str, Any]:
        self._ensure_source_loaded()
        self._reader.start()

        app_state.mark_processing_started()
        app_state.update_status_message(
            "Source playback started"
        )

        return self.status()

    def pause(self) -> dict[str, Any]:
        self._ensure_source_loaded()
        self._reader.pause()

        app_state.mark_processing_paused()
        app_state.update_status_message(
            "Source playback paused"
        )

        return self.status()

    def resume(self) -> dict[str, Any]:
        self._ensure_source_loaded()
        self._reader.resume()

        app_state.mark_processing_resumed()
        app_state.update_status_message(
            "Source playback resumed"
        )

        return self.status()

    def stop(self) -> dict[str, Any]:
        self._ensure_source_loaded()

        self._reader.stop(
            reset_position=not self.is_live()
        )

        app_state.mark_processing_stopped()
        app_state.update_status_message(
            "Source playback stopped"
        )

        return self.status()

    def close(self) -> dict[str, Any]:
        with self._lock:
            if self._initialized:
                reader_status = self._reader.status()

                if (
                    reader_status["running"]
                    or reader_status["paused"]
                ):
                    self._reader.stop(
                        reset_position=False
                    )

            self._release_capture()

            self._source_type = None
            self._source_value = None
            self._frame_buffer.clear()

            app_state.clear_source()
            app_state.mark_processing_stopped()
            app_state.update_status_message(
                "Source closed"
            )

            return self.status()

    # ========================================================
    # Reconnection
    # ========================================================

    def reconnect(self) -> dict[str, Any]:
        if not self.is_live():
            raise RuntimeError(
                "Reconnect is only available for live sources."
            )

        if not self._reconnect_for_reader():
            raise RuntimeError(
                "Could not reconnect the live source."
            )

        return self.status()

    def _reconnect_for_reader(self) -> bool:
        with self._lock:
            if not self.is_live():
                return False

            source_type = self._source_type
            source_value = self._source_value

            if source_type is None or source_value is None:
                return False

            self._release_capture()

            try:
                if source_type == SourceType.USB_CAMERA:
                    capture = cv2.VideoCapture(
                        int(source_value),
                        cv2.CAP_DSHOW,
                    )
                elif source_type in {
                    SourceType.RTSP,
                    SourceType.HTTP_STREAM,
                }:
                    capture = self._open_live_stream(
                        str(source_value)
                    )
                else:
                    return False

                if not capture.isOpened():
                    capture.release()
                    return False

                self._capture = capture

                app_state.mark_source_reconnected()
                app_state.update_status_message(
                    "Live source reconnected"
                )
                return True

            except Exception as exc:
                app_state.update_status_message(
                    f"Reconnect failed: {exc}"
                )
                return False

    # ========================================================
    # Frame access
    # ========================================================

    def get_latest_frame(
        self,
        *,
        copy_frame: bool = True,
    ):
        return self._frame_buffer.read(
            copy_frame=copy_frame
        )

    def wait_for_frame(
        self,
        *,
        after_frame_id: int | None = None,
        timeout: float | None = None,
        copy_frame: bool = True,
    ):
        return self._frame_buffer.wait_for_frame(
            after_frame_id=after_frame_id,
            timeout=timeout,
            copy_frame=copy_frame,
        )

    # ========================================================
    # Capture access
    # ========================================================

    def get_capture(self) -> Any | None:
        return self._capture

    def is_live(self) -> bool:
        return self._source_type in {
            SourceType.USB_CAMERA,
            SourceType.RTSP,
            SourceType.HTTP_STREAM,
        }

    def is_loaded(self) -> bool:
        capture = self._capture
        return (
            capture is not None
            and bool(capture.isOpened())
        )

    # ========================================================
    # Metadata and status
    # ========================================================

    def status(self) -> dict[str, Any]:
        state = app_state.snapshot()

        return {
            "manager_initialized": self._initialized,
            "source_type": state["source_type"],
            "source_name": state["source_name"],
            "source_uri_masked": state["source_uri_masked"],
            "loaded": state["source_loaded"],
            "connected": state["source_connected"],
            "live": state["source_live"],
            "width": state["source_width"],
            "height": state["source_height"],
            "fps": state["source_fps"],
            "total_frames": state["source_total_frames"],
            "current_frame": state["source_current_frame"],
            "duration_seconds": state["source_duration_seconds"],
            "playing": state["source_playing"],
            "paused": state["source_paused"],
            "finished": state["source_finished"],
            "reconnecting": state["source_reconnecting"],
            "reconnect_attempts": state["reconnect_attempts"],
            "status_message": state["status_message"],
            "reader": self._reader.status(),
            "buffer": self._frame_buffer.status(),
        }

    def _read_capture_metadata(
        self,
        *,
        capture: Any,
        live: bool,
    ) -> dict[str, Any]:
        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )
        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )
        fps = float(
            capture.get(cv2.CAP_PROP_FPS)
        )

        if fps <= 0:
            fps = 0.0

        if live:
            total_frames = 0
            duration_seconds = 0.0
        else:
            total_frames = int(
                capture.get(cv2.CAP_PROP_FRAME_COUNT)
            )
            duration_seconds = (
                total_frames / fps
                if fps > 0 and total_frames > 0
                else 0.0
            )

        return {
            "width": max(0, width),
            "height": max(0, height),
            "fps": max(0.0, fps),
            "total_frames": max(0, total_frames),
            "duration_seconds": round(
                max(0.0, duration_seconds),
                2,
            ),
        }

    # ========================================================
    # Internal helpers
    # ========================================================

    def _ensure_source_loaded(self) -> None:
        if not self.is_loaded():
            raise RuntimeError(
                "No valid media source is loaded."
            )

    def _release_capture(self) -> None:
        capture = self._capture

        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass

        self._capture = None

    def _open_live_stream(
        self,
        source: str,
    ) -> ProcessLiveCapture:
        return ProcessLiveCapture(
            source,
            open_timeout_seconds=self.LIVE_OPEN_TIMEOUT_SECONDS,
            read_timeout_seconds=self.LIVE_READ_TIMEOUT_SECONDS,
        )

    def _mask_uri(self, source: str) -> str:
        if "://" not in source:
            return source

        try:
            parts = urlsplit(source)

            if parts.username is None:
                return source

            hostname = parts.hostname or ""
            port = (
                f":{parts.port}"
                if parts.port is not None
                else ""
            )

            masked_netloc = (
                f"{parts.username}:******@{hostname}{port}"
            )

            return urlunsplit(
                (
                    parts.scheme,
                    masked_netloc,
                    parts.path,
                    parts.query,
                    parts.fragment,
                )
            )
        except Exception:
            return "masked-live-source"

    def _source_display_name(
        self,
        source: str,
    ) -> str:
        try:
            parts = urlsplit(source)
            if parts.hostname:
                return parts.hostname
        except Exception:
            pass

        return "Live Stream"


source_manager = SourceManager()
