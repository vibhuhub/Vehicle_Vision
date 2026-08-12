from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FramePacket:
    """
    Immutable snapshot of one frame and its metadata.

    frame:
        OpenCV-compatible BGR NumPy image.

    frame_id:
        Sequential frame number produced by the reader.

    source_timestamp:
        Position in the recorded video, in seconds.
        For live CCTV, this may be based on capture time.

    captured_at:
        Unix timestamp showing when the backend received the frame.

    source_fps:
        FPS reported by the source.

    width / height:
        Frame dimensions.
    """

    frame: np.ndarray
    frame_id: int
    source_timestamp: float
    captured_at: float
    source_fps: float
    width: int
    height: int

    def age_seconds(self) -> float:
        """
        Return how old this frame is relative to the current time.
        """

        return max(0.0, time.time() - self.captured_at)

    def metadata(self) -> dict[str, Any]:
        """
        Return public metadata without exposing the NumPy frame.
        """

        return {
            "frame_id": self.frame_id,
            "source_timestamp": round(
                self.source_timestamp,
                3,
            ),
            "captured_at": self.captured_at,
            "age_seconds": round(
                self.age_seconds(),
                3,
            ),
            "source_fps": self.source_fps,
            "width": self.width,
            "height": self.height,
        }


class LatestFrameBuffer:
    """
    Thread-safe storage containing only the latest available frame.

    A new frame replaces the previous frame immediately. This means:

    - no growing queue
    - no delayed processing backlog
    - AI workers always receive the newest frame
    - suitable for recorded video and live CCTV

    Multiple consumers may read the same latest frame independently.
    """

    def __init__(
        self,
        copy_on_write: bool = True,
        copy_on_read: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)

        self._packet: FramePacket | None = None

        self._copy_on_write = copy_on_write
        self._copy_on_read = copy_on_read

        self._total_frames_written = 0
        self._last_write_time: float | None = None

        self._closed = False

    # ========================================================
    # Frame writing
    # ========================================================

    def write(
        self,
        frame: np.ndarray,
        *,
        frame_id: int,
        source_timestamp: float = 0.0,
        source_fps: float = 0.0,
        captured_at: float | None = None,
    ) -> FramePacket:
        """
        Store a new latest frame.

        The previous frame is replaced immediately.
        """

        if not isinstance(frame, np.ndarray):
            raise TypeError(
                "Frame must be a NumPy array."
            )

        if frame.size == 0:
            raise ValueError(
                "Cannot write an empty frame."
            )

        if frame.ndim not in {2, 3}:
            raise ValueError(
                "Frame must be a 2D or 3D NumPy array."
            )

        if captured_at is None:
            captured_at = time.time()

        height, width = frame.shape[:2]

        stored_frame = (
            frame.copy()
            if self._copy_on_write
            else frame
        )

        packet = FramePacket(
            frame=stored_frame,
            frame_id=max(0, int(frame_id)),
            source_timestamp=max(
                0.0,
                float(source_timestamp),
            ),
            captured_at=float(captured_at),
            source_fps=max(
                0.0,
                float(source_fps),
            ),
            width=int(width),
            height=int(height),
        )

        with self._condition:
            if self._closed:
                raise RuntimeError(
                    "Cannot write to a closed frame buffer."
                )

            self._packet = packet
            self._total_frames_written += 1
            self._last_write_time = time.time()

            # Wake readers waiting for a newer frame.
            self._condition.notify_all()

        return packet

    # ========================================================
    # Frame reading
    # ========================================================

    def read(
        self,
        *,
        copy_frame: bool | None = None,
    ) -> FramePacket | None:
        """
        Return the latest frame immediately.

        Returns None when no frame has been written.
        """

        if copy_frame is None:
            copy_frame = self._copy_on_read

        with self._lock:
            packet = self._packet

            if packet is None:
                return None

            return self._clone_packet(
                packet,
                copy_frame=copy_frame,
            )

    def wait_for_frame(
        self,
        *,
        after_frame_id: int | None = None,
        timeout: float | None = None,
        copy_frame: bool | None = None,
    ) -> FramePacket | None:
        """
        Wait until a frame becomes available.

        If after_frame_id is supplied, wait until a newer frame arrives.

        Example:
            current = buffer.read()
            next_frame = buffer.wait_for_frame(
                after_frame_id=current.frame_id,
                timeout=1.0,
            )

        Returns None if:
        - timeout expires
        - buffer is closed
        - no frame becomes available
        """

        if copy_frame is None:
            copy_frame = self._copy_on_read

        deadline = (
            None
            if timeout is None
            else time.monotonic() + timeout
        )

        with self._condition:
            while True:
                if self._closed:
                    return None

                packet = self._packet

                frame_available = packet is not None

                newer_frame_available = (
                    packet is not None
                    and (
                        after_frame_id is None
                        or packet.frame_id > after_frame_id
                    )
                )

                if frame_available and newer_frame_available:
                    return self._clone_packet(
                        packet,
                        copy_frame=copy_frame,
                    )

                if deadline is None:
                    self._condition.wait()
                    continue

                remaining = deadline - time.monotonic()

                if remaining <= 0:
                    return None

                self._condition.wait(
                    timeout=remaining
                )

    def _clone_packet(
        self,
        packet: FramePacket,
        *,
        copy_frame: bool,
    ) -> FramePacket:
        """
        Return a safe packet copy.

        Metadata is immutable, but the NumPy frame can be modified.
        """

        frame = (
            packet.frame.copy()
            if copy_frame
            else packet.frame
        )

        return FramePacket(
            frame=frame,
            frame_id=packet.frame_id,
            source_timestamp=packet.source_timestamp,
            captured_at=packet.captured_at,
            source_fps=packet.source_fps,
            width=packet.width,
            height=packet.height,
        )

    # ========================================================
    # Buffer lifecycle
    # ========================================================

    def clear(self) -> None:
        """
        Remove the currently stored frame.

        The buffer remains available for future writes.
        """

        with self._condition:
            self._packet = None
            self._condition.notify_all()

    def close(self) -> None:
        """
        Close the buffer and wake all waiting consumers.
        """

        with self._condition:
            self._closed = True
            self._packet = None
            self._condition.notify_all()

    def reopen(self) -> None:
        """
        Reopen a previously closed buffer.
        """

        with self._condition:
            self._closed = False
            self._packet = None
            self._condition.notify_all()

    # ========================================================
    # Status
    # ========================================================

    def has_frame(self) -> bool:
        with self._lock:
            return self._packet is not None

    def latest_frame_id(self) -> int | None:
        with self._lock:
            if self._packet is None:
                return None

            return self._packet.frame_id

    def latest_metadata(self) -> dict[str, Any] | None:
        with self._lock:
            if self._packet is None:
                return None

            return self._packet.metadata()

    def status(self) -> dict[str, Any]:
        """
        Return buffer runtime information.
        """

        with self._lock:
            packet = self._packet

            return {
                "closed": self._closed,
                "has_frame": packet is not None,
                "latest_frame_id": (
                    packet.frame_id
                    if packet is not None
                    else None
                ),
                "latest_frame_age_seconds": (
                    round(packet.age_seconds(), 3)
                    if packet is not None
                    else None
                ),
                "total_frames_written": (
                    self._total_frames_written
                ),
                "last_write_time": (
                    self._last_write_time
                ),
                "copy_on_write": self._copy_on_write,
                "copy_on_read": self._copy_on_read,
            }


# Global latest-frame buffer for the first source.
#
# Later, multi-camera support can use:
#
# frame_buffers = {
#     "gate_camera": LatestFrameBuffer(),
#     "parking_camera": LatestFrameBuffer(),
# }
latest_frame_buffer = LatestFrameBuffer(
    copy_on_write=True,
    copy_on_read=True,
)