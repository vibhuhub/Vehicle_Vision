from __future__ import annotations

import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.state import app_state
from app.services.event_broadcast_service import event_broadcast_service
from app.services.recognition_service import recognition_service


router = APIRouter(tags=["websocket"])


@router.websocket("/api/ws/dashboard")
async def dashboard_websocket(websocket: WebSocket) -> None:
    await event_broadcast_service.connect(websocket)
    try:
        while True:
            await websocket.send_json({
                "type": "dashboard",
                "state": app_state.snapshot(),
                "recognition": recognition_service.status(),
            })
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        pass
    finally:
        await event_broadcast_service.disconnect(websocket)
