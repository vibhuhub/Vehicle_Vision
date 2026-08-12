from __future__ import annotations

import time
from collections.abc import Generator
from typing import Any

import cv2
from fastapi import APIRouter, HTTPException, Query, Response, status
from fastapi.responses import StreamingResponse

from app.services.recognition_service import recognition_service
from app.source.manager import source_manager


router = APIRouter(
    prefix="/api/video",
    tags=["video"],
)


MJPEG_BOUNDARY = "frame"


def _encode_jpeg(
    frame,
    *,
    quality: int,
) -> bytes:
    resolved_quality = max(
        1,
        min(
            int(quality),
            100,
        ),
    )

    success, encoded = cv2.imencode(
        ".jpg",
        frame,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            resolved_quality,
        ],
    )

    if not success:
        raise RuntimeError(
            "OpenCV could not encode the frame as JPEG."
        )

    return encoded.tobytes()


def _mjpeg_part(
    jpeg_bytes: bytes,
) -> bytes:
    return (
        f"--{MJPEG_BOUNDARY}\r\n"
        "Content-Type: image/jpeg\r\n"
        f"Content-Length: {len(jpeg_bytes)}\r\n"
        "\r\n"
    ).encode("utf-8") + jpeg_bytes + b"\r\n"


def _raw_stream_generator(
    *,
    quality: int,
) -> Generator[bytes, None, None]:
    """
    Stream raw frames directly from SourceManager.
    """

    last_frame_id: int | None = None

    while True:
        packet = source_manager.wait_for_frame(
            after_frame_id=last_frame_id,
            timeout=1.0,
            copy_frame=True,
        )

        if packet is None:
            source_status = source_manager.status()

            if not source_status["loaded"]:
                break

            time.sleep(0.05)
            continue

        last_frame_id = packet.frame_id

        try:
            jpeg_bytes = _encode_jpeg(
                packet.frame,
                quality=quality,
            )
        except RuntimeError:
            continue

        yield _mjpeg_part(
            jpeg_bytes
        )


def _annotated_stream_generator(
    *,
    quality: int,
) -> Generator[bytes, None, None]:
    """
    Stream frames produced by RecognitionService.
    """

    last_frame_id: int | None = None

    while True:
        packet = (
            recognition_service
            .wait_for_annotated_frame(
                after_frame_id=last_frame_id,
                timeout=1.0,
                copy_frame=True,
            )
        )

        if packet is None:
            service_status = (
                recognition_service.status()
            )

            if (
                not service_status["running"]
                and not service_status[
                    "latest_annotated_frame"
                ]
            ):
                break

            time.sleep(0.05)
            continue

        last_frame_id = packet.frame_id

        try:
            jpeg_bytes = _encode_jpeg(
                packet.frame,
                quality=quality,
            )
        except RuntimeError:
            continue

        yield _mjpeg_part(
            jpeg_bytes
        )


@router.get(
    "/status",
    summary="Get video-stream status",
)
def get_video_status() -> dict[str, Any]:
    source_status = source_manager.status()
    recognition_status = (
        recognition_service.status()
    )

    return {
        "success": True,
        "raw_stream_ready": bool(
            source_status["loaded"]
            and (
                source_status["playing"]
                or source_status["paused"]
            )
        ),
        "annotated_stream_ready": bool(
            recognition_status[
                "latest_annotated_frame"
            ]
        ),
        "source": {
            "loaded": source_status["loaded"],
            "playing": source_status["playing"],
            "paused": source_status["paused"],
            "source_name": source_status[
                "source_name"
            ],
            "width": source_status["width"],
            "height": source_status["height"],
            "fps": source_status["fps"],
        },
        "recognition": {
            "initialized": recognition_status[
                "initialized"
            ],
            "running": recognition_status[
                "running"
            ],
            "paused": recognition_status[
                "paused"
            ],
            "processing_fps": (
                recognition_status[
                    "processing_fps"
                ]
            ),
            "latest_annotated_frame": (
                recognition_status[
                    "latest_annotated_frame"
                ]
            ),
        },
        "endpoints": {
            "raw_stream": "/api/video/raw",
            "annotated_stream": (
                "/api/video/annotated"
            ),
            "raw_snapshot": (
                "/api/video/raw/snapshot"
            ),
            "annotated_snapshot": (
                "/api/video/annotated/snapshot"
            ),
        },
    }


@router.get(
    "/raw",
    summary="Stream raw source video",
)
def stream_raw_video(
    quality: int = Query(
        default=80,
        ge=1,
        le=100,
    ),
) -> StreamingResponse:
    if not source_manager.is_loaded():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "success": False,
                "error": "SOURCE_NOT_LOADED",
                "message": (
                    "Load a source before opening "
                    "the raw video stream."
                ),
            },
        )

    return StreamingResponse(
        _raw_stream_generator(
            quality=quality
        ),
        media_type=(
            "multipart/x-mixed-replace;"
            f" boundary={MJPEG_BOUNDARY}"
        ),
        headers={
            "Cache-Control": (
                "no-store, no-cache, "
                "must-revalidate, max-age=0"
            ),
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@router.get(
    "/annotated",
    summary="Stream annotated recognition video",
)
def stream_annotated_video(
    quality: int = Query(
        default=80,
        ge=1,
        le=100,
    ),
) -> StreamingResponse:
    service_status = (
        recognition_service.status()
    )

    if not service_status["initialized"]:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "success": False,
                "error": (
                    "RECOGNITION_NOT_INITIALIZED"
                ),
                "message": (
                    "Initialize recognition before "
                    "opening the annotated stream."
                ),
            },
        )

    return StreamingResponse(
        _annotated_stream_generator(
            quality=quality
        ),
        media_type=(
            "multipart/x-mixed-replace;"
            f" boundary={MJPEG_BOUNDARY}"
        ),
        headers={
            "Cache-Control": (
                "no-store, no-cache, "
                "must-revalidate, max-age=0"
            ),
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@router.get(
    "/raw/snapshot",
    summary="Get latest raw frame as JPEG",
)
def get_raw_snapshot(
    quality: int = Query(
        default=90,
        ge=1,
        le=100,
    ),
) -> Response:
    packet = source_manager.get_latest_frame(
        copy_frame=True
    )

    if packet is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "success": False,
                "error": "RAW_FRAME_NOT_AVAILABLE",
                "message": (
                    "No raw frame is currently available."
                ),
            },
        )

    jpeg_bytes = _encode_jpeg(
        packet.frame,
        quality=quality,
    )

    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store",
            "X-Frame-ID": str(
                packet.frame_id
            ),
            "X-Source-Timestamp": str(
                packet.source_timestamp
            ),
        },
    )


@router.get(
    "/annotated/snapshot",
    summary="Get latest annotated frame as JPEG",
)
def get_annotated_snapshot(
    quality: int = Query(
        default=90,
        ge=1,
        le=100,
    ),
) -> Response:
    packet = (
        recognition_service
        .get_latest_annotated_frame(
            copy_frame=True
        )
    )

    if packet is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "success": False,
                "error": (
                    "ANNOTATED_FRAME_NOT_AVAILABLE"
                ),
                "message": (
                    "Start recognition and wait for "
                    "the first processed frame."
                ),
            },
        )

    jpeg_bytes = _encode_jpeg(
        packet.frame,
        quality=quality,
    )

    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store",
            "X-Frame-ID": str(
                packet.frame_id
            ),
            "X-Source-Timestamp": str(
                packet.source_timestamp
            ),
        },
    )