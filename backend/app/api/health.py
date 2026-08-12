from fastapi import APIRouter

from app.core.config import settings
from app.core.state import app_state


router = APIRouter(
    prefix="/health",
    tags=["Health"],
)


@router.get("")
def get_health() -> dict:
    """
    Return the complete backend runtime status.

    This endpoint is intended for:
    - frontend health checks
    - debugging
    - monitoring
    - deployment readiness checks
    """

    state = app_state.snapshot()

    return {
        "status": (
            "healthy"
            if state["backend_running"]
            else "starting"
        ),
        "service": settings.app_name,
        "version": settings.app_version,
        **state,
    }


@router.get("/ready")
def get_readiness() -> dict:
    """
    Return a compact readiness response.

    The backend itself can be ready even when no video,
    CCTV stream, or AI model has been loaded yet.
    """

    state = app_state.snapshot()

    return {
        "ready": state["backend_running"],
        "backend_running": state["backend_running"],
        "source_loaded": state["source_loaded"],
        "source_connected": state["source_connected"],
        "source_live": state["source_live"],
        "vehicle_model_loaded": (
            state["vehicle_model_loaded"]
        ),
        "plate_model_loaded": (
            state["plate_model_loaded"]
        ),
        "ocr_model_loaded": (
            state["ocr_model_loaded"]
        ),
        "processing_active": (
            state["processing_active"]
        ),
    }


@router.get("/live")
def get_liveness() -> dict:
    """
    Lightweight liveness endpoint.

    This only verifies that the FastAPI process is responding.
    """

    return {
        "alive": True,
        "service": settings.app_name,
        "version": settings.app_version,
    }