from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, status

from app.services.recognition_service import (
    recognition_service,
)


router = APIRouter(
    prefix="/api/processing",
    tags=["processing"],
)


def _success_response(
    *,
    message: str,
    service_status: dict[str, Any],
) -> dict[str, Any]:
    """
    Return one consistent API response shape.
    """

    return {
        "success": True,
        "message": message,
        "processing": service_status,
    }


def _raise_http_error(
    exc: Exception,
) -> None:
    """
    Convert service-layer errors into clean FastAPI responses.
    """

    if isinstance(exc, RuntimeError):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "success": False,
                "error": "PROCESSING_STATE_ERROR",
                "message": str(exc),
            },
        ) from exc

    if isinstance(exc, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "success": False,
                "error": "INVALID_PROCESSING_REQUEST",
                "message": str(exc),
            },
        ) from exc

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail={
            "success": False,
            "error": "PROCESSING_INTERNAL_ERROR",
            "message": str(exc),
        },
    ) from exc


@router.get(
    "/status",
    summary="Get recognition processing status",
)
def get_processing_status() -> dict[str, Any]:
    """
    Return RecognitionService, source, ROI and model status.
    """

    try:
        return _success_response(
            message="Processing status retrieved",
            service_status=(
                recognition_service.status()
            ),
        )

    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/initialize",
    summary="Initialize recognition models",
)
def initialize_processing() -> dict[str, Any]:
    """
    Load vehicle detection, plate detection and OCR models.

    This does not start source playback or frame processing.
    """

    try:
        service_status = (
            recognition_service.initialize()
        )

        return _success_response(
            message=(
                "Recognition service initialized"
            ),
            service_status=service_status,
        )

    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/start",
    summary="Start recognition processing",
)
def start_processing() -> dict[str, Any]:
    """
    Start the background recognition worker.

    A valid media source must already be loaded.
    """

    try:
        service_status = (
            recognition_service.start()
        )

        return _success_response(
            message=(
                "Recognition processing started"
            ),
            service_status=service_status,
        )

    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/pause",
    summary="Pause recognition processing",
)
def pause_processing() -> dict[str, Any]:
    """
    Pause recognition and source playback.
    """

    try:
        service_status = (
            recognition_service.pause()
        )

        return _success_response(
            message=(
                "Recognition processing paused"
            ),
            service_status=service_status,
        )

    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/resume",
    summary="Resume recognition processing",
)
def resume_processing() -> dict[str, Any]:
    """
    Resume recognition and source playback.
    """

    try:
        service_status = (
            recognition_service.resume()
        )

        return _success_response(
            message=(
                "Recognition processing resumed"
            ),
            service_status=service_status,
        )

    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/stop",
    summary="Stop recognition processing",
)
def stop_processing() -> dict[str, Any]:
    """
    Stop recognition and source playback.

    The AI models stay loaded so processing can be started again.
    """

    try:
        service_status = (
            recognition_service.stop(
                stop_source=True
            )
        )

        return _success_response(
            message=(
                "Recognition processing stopped"
            ),
            service_status=service_status,
        )

    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/reset",
    summary="Reset recognition processing",
)
def reset_processing() -> dict[str, Any]:
    """
    Reset tracks, OCR consensus, identities, gate events and frames.
    """

    try:
        service_status = (
            recognition_service.reset()
        )

        return _success_response(
            message=(
                "Recognition processing reset"
            ),
            service_status=service_status,
        )

    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/reload-roi",
    summary="Reload gate ROI configuration",
)
def reload_processing_roi() -> dict[str, Any]:
    """
    Reload config/gate_roi.json without restarting the backend.
    """

    try:
        roi_status = (
            recognition_service.reload_roi()
        )

        return {
            "success": True,
            "message": (
                "Gate ROI configuration reloaded"
            ),
            "roi": roi_status,
        }

    except Exception as exc:
        _raise_http_error(exc)