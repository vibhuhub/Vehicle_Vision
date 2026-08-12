from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, status

from app.live_sources.live_source_manager import (
    ReconnectPolicy,
    live_source_manager,
)
from app.schemas.live_sources import (
    LiveReconnectRequest,
    NetworkSourceRequest,
    USBSourceRequest,
)


router = APIRouter(
    prefix="/api/live-sources",
    tags=["live-sources"],
)


@router.get("/status")
def live_source_status() -> dict[str, Any]:
    return {
        "success": True,
        "status": live_source_manager.status(),
    }


@router.post("/usb/load")
def load_usb_source(request: USBSourceRequest) -> dict[str, Any]:
    try:
        return live_source_manager.load_usb(
            camera_index=request.camera_index,
            backend=request.backend,
            probe_before_load=request.probe_before_load,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.post("/rtsp/load")
def load_rtsp_source(request: NetworkSourceRequest) -> dict[str, Any]:
    try:
        return live_source_manager.load_rtsp(
            url=request.url,
            username=request.username,
            password=request.password,
            probe_before_load=request.probe_before_load,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.post("/http/load")
def load_http_source(request: NetworkSourceRequest) -> dict[str, Any]:
    try:
        return live_source_manager.load_http(
            url=request.url,
            username=request.username,
            password=request.password,
            probe_before_load=request.probe_before_load,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.post("/usb/probe")
def probe_usb_source(request: USBSourceRequest) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "probe": live_source_manager.probe_usb(
                camera_index=request.camera_index,
                backend=request.backend,
            ),
        }
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.post("/network/probe")
def probe_network_source(request: NetworkSourceRequest) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "probe": live_source_manager.probe_network(
                url=request.url,
                username=request.username,
                password=request.password,
            ),
        }
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.post("/disconnect")
def disconnect_live_source() -> dict[str, Any]:
    try:
        return live_source_manager.disconnect()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.put("/reconnect-policy")
def set_reconnect_policy(
    request: LiveReconnectRequest,
) -> dict[str, Any]:
    return live_source_manager.set_reconnect_policy(
        ReconnectPolicy(
            enabled=request.enabled,
            maximum_attempts=request.maximum_attempts,
            initial_delay_seconds=request.initial_delay_seconds,
            maximum_delay_seconds=request.maximum_delay_seconds,
            backoff_multiplier=request.backoff_multiplier,
        )
    )


@router.post("/reconnect")
def reconnect_live_source() -> dict[str, Any]:
    try:
        return live_source_manager.reconnect()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
