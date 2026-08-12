from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, status

from app.core.state import app_state
from app.repositories.event_repository import event_repository
from app.repositories.vehicle_repository import vehicle_repository
from app.services.recognition_service import recognition_service
from app.source.manager import source_manager


router = APIRouter(prefix="/api/statistics", tags=["statistics"])


def _safe_status() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    try:
        return app_state.snapshot(), source_manager.status(), recognition_service.status()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "success": False,
                "error": "STATISTICS_READ_ERROR",
                "message": str(exc),
            },
        ) from exc


def _persistent_summary() -> dict[str, Any]:
    vehicle_stats = vehicle_repository.statistics()
    event_stats = event_repository.statistics()
    return {
        "unique_vehicles": int(vehicle_stats["total_vehicles"]),
        "vehicles_inside": int(vehicle_stats["vehicles_inside"]),
        "total_in_events": int(event_stats["total_in_events"]),
        "total_out_events": int(event_stats["total_out_events"]),
        "total_gate_events": int(event_stats["total_events"]),
        "latest_gate_event": event_stats["latest_event"],
    }


@router.get("")
def get_statistics() -> dict[str, Any]:
    state, source_status, recognition_status = _safe_status()
    persistent = _persistent_summary()

    return {
        "success": True,
        "overview": {
            "current_vehicles": state["current_vehicle_count"],
            "unique_vehicles": persistent["unique_vehicles"],
            "vehicles_inside": persistent["vehicles_inside"],
            "total_in_events": persistent["total_in_events"],
            "total_out_events": persistent["total_out_events"],
            "total_gate_events": persistent["total_gate_events"],
            "detected_vehicle_count": state["detected_vehicle_count"],
            "recognized_plate_count": state["recognized_plate_count"],
        },
        "performance": {
            "processing_fps": state["processing_fps"],
            "latest_processing_time_ms": state["latest_processing_time_ms"],
            "total_recognition_frames": state["total_recognition_frames"],
            "total_recognition_errors": state["total_recognition_errors"],
            "last_recognition_error": state["last_recognition_error"],
        },
        "latest": {
            "plate": state["latest_plate"],
            "vehicle_id": state["latest_vehicle_id"],
            "gate_event": persistent["latest_gate_event"] or state["latest_gate_event"],
            "recognition_result": state["latest_result"],
            "processed_frame_id": state["last_processed_frame_id"],
            "source_timestamp": state["last_processed_source_timestamp"],
        },
        "source": source_status,
        "recognition": recognition_status,
        "backend": {
            "running": state["backend_running"],
            "status_message": state["status_message"],
            "uptime_seconds": state["uptime_seconds"],
        },
    }


@router.get("/overview")
def get_statistics_overview() -> dict[str, Any]:
    state = app_state.snapshot()
    persistent = _persistent_summary()

    # Dashboard counters are SESSION-scoped.
    #
    # Do not fall back to SQLite history when recognition pauses, finishes,
    # or the worker stops. Historical totals belong to Events/Analytics,
    # while these cards must keep the current processing-session values.
    vehicles_inside = int(state["vehicles_inside"])
    total_in_events = int(state["total_in_events"])
    total_out_events = int(state["total_out_events"])

    return {
        "success": True,
        "current_vehicles": state["current_vehicle_count"],
        "unique_vehicles": int(
            state["unique_vehicle_count"]
        ),
        "vehicles_inside": vehicles_inside,
        "total_in_events": total_in_events,
        "total_out_events": total_out_events,
        "total_gate_events": (
            total_in_events + total_out_events
        ),
        "processing_fps": round(
            float(state["processing_fps"] or 0.0),
            2,
        ),
        "latest_plate": state["latest_plate"],
        "latest_vehicle_id": state["latest_vehicle_id"],
        "latest_gate_event": state["latest_gate_event"],
    }


@router.get("/performance")
def get_performance_statistics() -> dict[str, Any]:
    state = app_state.snapshot()
    return {
        "success": True,
        "processing_active": state["processing_active"],
        "processing_paused": state["processing_paused"],
        "processing_fps": round(float(state["processing_fps"] or 0.0), 2),
        "latest_processing_time_ms": state["latest_processing_time_ms"],
        "last_processed_frame_id": state["last_processed_frame_id"],
        "last_processed_source_timestamp": state["last_processed_source_timestamp"],
        "total_recognition_frames": state["total_recognition_frames"],
        "total_recognition_errors": state["total_recognition_errors"],
        "last_recognition_error": state["last_recognition_error"],
    }


@router.get("/latest")
def get_latest_statistics() -> dict[str, Any]:
    state = app_state.snapshot()
    latest_event = event_repository.latest()

    final_result = dict(
        state["latest_final_recognition"]
    )
    latest_attempt = dict(
        state["latest_attempt"]
    )

    return {
        "success": True,
        "latest_plate": state["latest_plate"],
        "latest_vehicle_id": state["latest_vehicle_id"],
        "latest_gate_event": (
            latest_event.to_dict()
            if latest_event is not None
            else state["latest_gate_event"]
        ),
        # Backward-compatible dashboard field: always the last completed,
        # validated registration.
        "latest_result": final_result,
        "latest_final_recognition": final_result,
        # Diagnostic/live-progress object. It may be incomplete.
        "latest_attempt": latest_attempt,
        "plate_color": final_result.get(
            "plate_color",
            "UNKNOWN",
        ),
        "plate_color_confidence": final_result.get(
            "plate_color_confidence",
            0.0,
        ),
        "power_type": final_result.get(
            "power_type",
            "UNKNOWN",
        ),
        "ev_confidence": final_result.get(
            "ev_confidence",
            0.0,
        ),
        "latest_raw_frame_id": state["latest_raw_frame_id"],
        "latest_annotated_frame_id": state[
            "latest_annotated_frame_id"
        ],
    }


@router.get("/health")
def get_statistics_health(include_details: bool = Query(default=False)) -> dict[str, Any]:
    state, source_status, recognition_status = _safe_status()
    healthy = bool(state["backend_running"] and recognition_status["last_error"] is None)
    response: dict[str, Any] = {
        "success": True,
        "healthy": healthy,
        "backend_running": state["backend_running"],
        "source_loaded": source_status["loaded"],
        "recognition_initialized": recognition_status["initialized"],
        "recognition_running": recognition_status["running"],
        "last_error": recognition_status["last_error"],
    }
    if include_details:
        response["details"] = {"source": source_status, "recognition": recognition_status}
    return response
