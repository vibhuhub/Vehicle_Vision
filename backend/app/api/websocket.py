from __future__ import annotations

from typing import Any

from fastapi import (
    APIRouter,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
    status,
)

from app.schemas.websocket import (
    WebSocketBroadcastRequest,
    WebSocketSettingsRequest,
)
from app.websocket.manager import (
    websocket_manager,
)
from app.websocket.messages import (
    error_message,
    websocket_message,
)


router = APIRouter(
    prefix="/api/websocket",
    tags=["websocket"],
)


@router.get("/status")
async def websocket_status() -> dict[
    str,
    Any,
]:
    return {
        "success": True,
        "status": (
            await websocket_manager
            .status()
        ),
    }


@router.put("/settings")
async def configure_websocket(
    request: WebSocketSettingsRequest,
) -> dict[str, Any]:
    return {
        "success": True,
        "settings": (
            websocket_manager.configure(
                dashboard_interval_seconds=(
                    request
                    .dashboard_interval_seconds
                ),
                heartbeat_interval_seconds=(
                    request
                    .heartbeat_interval_seconds
                ),
            )
        ),
    }


@router.post("/broadcast")
async def manual_broadcast(
    request: WebSocketBroadcastRequest,
) -> dict[str, Any]:
    try:
        result = (
            await websocket_manager
            .broadcast(
                request.event_type,
                request.payload,
            )
        )

        return {
            "success": True,
            "broadcast": result,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=(
                status
                .HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail=str(exc),
        ) from exc


@router.websocket("/dashboard")
async def dashboard_websocket(
    websocket: WebSocket,
) -> None:
    await websocket_manager.connect(
        websocket
    )

    try:
        await websocket_manager.send_to(
            websocket,
            websocket_message(
                "dashboard",
                websocket_manager
                .build_dashboard_snapshot(),
            ),
        )

        while True:
            message = (
                await websocket
                .receive_json()
            )

            await websocket_manager.touch(
                websocket
            )

            action = str(
                message.get(
                    "action",
                    "",
                )
            ).strip().lower()

            if action == "ping":
                await (
                    websocket_manager
                    .send_to(
                        websocket,
                        websocket_message(
                            "pong",
                            {},
                        ),
                    )
                )

            elif action == "subscribe":
                channel = str(
                    message.get(
                        "channel",
                        "",
                    )
                )

                result = (
                    await websocket_manager
                    .subscribe(
                        websocket,
                        channel,
                    )
                )

                await websocket_manager.send_to(
                    websocket,
                    websocket_message(
                        "subscriptions",
                        result,
                    ),
                )

            elif action == "unsubscribe":
                channel = str(
                    message.get(
                        "channel",
                        "",
                    )
                )

                result = (
                    await websocket_manager
                    .unsubscribe(
                        websocket,
                        channel,
                    )
                )

                await websocket_manager.send_to(
                    websocket,
                    websocket_message(
                        "subscriptions",
                        result,
                    ),
                )

            elif action == "snapshot":
                await websocket_manager.send_to(
                    websocket,
                    websocket_message(
                        "dashboard",
                        websocket_manager
                        .build_dashboard_snapshot(),
                    ),
                )

            else:
                await websocket_manager.send_to(
                    websocket,
                    error_message(
                        "Unsupported WebSocket action.",
                        code=(
                            "UNSUPPORTED_ACTION"
                        ),
                    ),
                )

    except WebSocketDisconnect:
        pass

    finally:
        await websocket_manager.disconnect(
            websocket
        )
