from __future__ import annotations

import multiprocessing as mp
import os
import queue
import time
from typing import Any

import cv2


def _probe_worker(
    source: int | str,
    api_preference: int,
    status_queue: mp.Queue,
) -> None:
    capture: cv2.VideoCapture | None = None

    try:
        if isinstance(source, str) and source.lower().startswith(
            ("rtsp://", "rtsps://")
        ):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|timeout;8000000"
            )

        capture = cv2.VideoCapture(
            source,
            api_preference,
        )

        if not capture.isOpened():
            status_queue.put(
                {
                    "success": False,
                    "error": "OpenCV could not open source.",
                }
            )
            return

        success, frame = capture.read()

        if (
            not success
            or frame is None
            or frame.size == 0
        ):
            status_queue.put(
                {
                    "success": False,
                    "error": "Source opened, but no valid frame was received.",
                }
            )
            return

        height, width = frame.shape[:2]
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)

        status_queue.put(
            {
                "success": True,
                "width": int(width),
                "height": int(height),
                "fps": round(fps, 3),
            }
        )

    except BaseException as exc:
        status_queue.put(
            {
                "success": False,
                "error": str(exc),
            }
        )

    finally:
        if capture is not None:
            capture.release()


def probe_capture(
    source: int | str,
    *,
    timeout_seconds: float = 8.0,
    api_preference: int = cv2.CAP_ANY,
) -> dict[str, Any]:
    """
    Probe a source in a child process so a blocked OpenCV call cannot hang
    the FastAPI request indefinitely.
    """

    started_at = time.perf_counter()
    context = mp.get_context("spawn")
    status_queue: mp.Queue = context.Queue(maxsize=2)

    process = context.Process(
        target=_probe_worker,
        args=(
            source,
            api_preference,
            status_queue,
        ),
        name="vehiclevision-source-probe",
        daemon=True,
    )

    process.start()
    process.join(timeout=max(1.0, float(timeout_seconds)))

    if process.is_alive():
        process.terminate()
        process.join(timeout=2.0)

        raise RuntimeError(
            f"Source probe timed out after {float(timeout_seconds):.1f} seconds."
        )

    try:
        result = status_queue.get_nowait()
    except queue.Empty as exc:
        raise RuntimeError(
            "Source probe ended without returning a result."
        ) from exc
    finally:
        try:
            status_queue.close()
        except Exception:
            pass

    if not bool(result.get("success")):
        raise RuntimeError(
            str(
                result.get("error")
                or "Source probe failed."
            )
        )

    result["probe_time_ms"] = round(
        (time.perf_counter() - started_at) * 1000.0,
        2,
    )

    return result
