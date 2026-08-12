from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import (
    asdict,
    dataclass,
)
from typing import Any, Awaitable, Callable

from fastapi import WebSocket

from app.websocket.messages import (
    heartbeat_message,
    websocket_message,
)
from app.websocket.providers import (
    ProviderRegistry,
)


@dataclass
class ConnectedClient:
    client_id: str
    connected_at: float
    last_seen_at: float
    subscriptions: set[str]


class WebSocketManager:
    """
    Async WebSocket connection and broadcast manager.

    Supports:
    - connection tracking
    - subscriptions
    - dashboard snapshots
    - heartbeat
    - event broadcasts
    - provider-based live status
    - dead-client cleanup
    """

    DEFAULT_SUBSCRIPTIONS = {
        "dashboard",
        "recognition",
        "vehicles",
        "events",
        "statistics",
        "processing",
        "source",
        "system",
    }

    def __init__(
        self,
        *,
        dashboard_interval_seconds: float = 1.0,
        heartbeat_interval_seconds: float = 15.0,
    ) -> None:
        self._lock = asyncio.Lock()

        self._clients: dict[
            WebSocket,
            ConnectedClient,
        ] = {}

        self._providers = (
            ProviderRegistry()
        )

        self._dashboard_interval_seconds = max(
            0.1,
            float(
                dashboard_interval_seconds
            ),
        )

        self._heartbeat_interval_seconds = max(
            1.0,
            float(
                heartbeat_interval_seconds
            ),
        )

        self._total_connections = 0
        self._total_disconnections = 0
        self._total_messages_sent = 0
        self._total_broadcasts = 0
        self._total_errors = 0
        self._last_error: str | None = None

        self._shutdown_requested = False

    async def connect(
        self,
        websocket: WebSocket,
        *,
        subscriptions: set[str] | None = None,
    ) -> str:
        await websocket.accept()

        client_id = uuid.uuid4().hex

        now = time.time()

        client = ConnectedClient(
            client_id=client_id,
            connected_at=now,
            last_seen_at=now,
            subscriptions=set(
                subscriptions
                or self.DEFAULT_SUBSCRIPTIONS
            ),
        )

        async with self._lock:
            self._clients[
                websocket
            ] = client

            self._total_connections += 1

        await self.send_to(
            websocket,
            websocket_message(
                "connected",
                {
                    "client_id": (
                        client_id
                    ),
                    "subscriptions": (
                        sorted(
                            client
                            .subscriptions
                        )
                    ),
                },
            ),
        )

        return client_id

    async def disconnect(
        self,
        websocket: WebSocket,
    ) -> None:
        async with self._lock:
            removed = self._clients.pop(
                websocket,
                None,
            )

            if removed is not None:
                self._total_disconnections += 1

    async def touch(
        self,
        websocket: WebSocket,
    ) -> None:
        async with self._lock:
            client = self._clients.get(
                websocket
            )

            if client is not None:
                client.last_seen_at = (
                    time.time()
                )

    async def set_subscriptions(
        self,
        websocket: WebSocket,
        subscriptions: set[str],
    ) -> dict[str, Any]:
        normalized = {
            str(item).strip().lower()
            for item in subscriptions
            if str(item).strip()
        }

        async with self._lock:
            client = self._clients.get(
                websocket
            )

            if client is None:
                raise RuntimeError(
                    "WebSocket client is not "
                    "connected."
                )

            client.subscriptions = (
                normalized
            )

            return {
                "client_id": client.client_id,
                "subscriptions": sorted(
                    client.subscriptions
                ),
            }

    async def subscribe(
        self,
        websocket: WebSocket,
        channel: str,
    ) -> dict[str, Any]:
        normalized = str(
            channel
        ).strip().lower()

        async with self._lock:
            client = self._clients.get(
                websocket
            )

            if client is None:
                raise RuntimeError(
                    "WebSocket client is not "
                    "connected."
                )

            client.subscriptions.add(
                normalized
            )

            return {
                "client_id": client.client_id,
                "subscriptions": sorted(
                    client.subscriptions
                ),
            }

    async def unsubscribe(
        self,
        websocket: WebSocket,
        channel: str,
    ) -> dict[str, Any]:
        normalized = str(
            channel
        ).strip().lower()

        async with self._lock:
            client = self._clients.get(
                websocket
            )

            if client is None:
                raise RuntimeError(
                    "WebSocket client is not "
                    "connected."
                )

            client.subscriptions.discard(
                normalized
            )

            return {
                "client_id": client.client_id,
                "subscriptions": sorted(
                    client.subscriptions
                ),
            }

    async def send_to(
        self,
        websocket: WebSocket,
        message: dict[str, Any],
    ) -> bool:
        try:
            await websocket.send_json(
                message
            )

            self._total_messages_sent += 1
            self._last_error = None

            await self.touch(
                websocket
            )

            return True

        except Exception as exc:
            self._total_errors += 1
            self._last_error = str(exc)

            await self.disconnect(
                websocket
            )

            return False

    async def broadcast(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        channel: str | None = None,
    ) -> dict[str, Any]:
        message = websocket_message(
            event_type,
            payload,
        )

        async with self._lock:
            clients = list(
                self._clients.items()
            )

        sent = 0
        skipped = 0

        for websocket, client in clients:
            if (
                channel is not None
                and channel.lower()
                not in client.subscriptions
            ):
                skipped += 1
                continue

            if await self.send_to(
                websocket,
                message,
            ):
                sent += 1

        self._total_broadcasts += 1

        return {
            "event_type": (
                event_type
            ),
            "channel": channel,
            "sent": sent,
            "skipped": skipped,
            "connected_clients": (
                await self.client_count()
            ),
        }

    async def broadcast_dashboard(
        self,
    ) -> dict[str, Any]:
        return await self.broadcast(
            "dashboard",
            self.build_dashboard_snapshot(),
            channel="dashboard",
        )

    async def broadcast_recognition(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return await self.broadcast(
            "recognition",
            payload,
            channel="recognition",
        )

    async def broadcast_vehicle(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return await self.broadcast(
            "vehicle",
            payload,
            channel="vehicles",
        )

    async def broadcast_event(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return await self.broadcast(
            "gate_event",
            payload,
            channel="events",
        )

    async def broadcast_statistics(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return await self.broadcast(
            "statistics",
            payload,
            channel="statistics",
        )

    async def broadcast_processing(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return await self.broadcast(
            "processing",
            payload,
            channel="processing",
        )

    async def broadcast_source(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return await self.broadcast(
            "source",
            payload,
            channel="source",
        )

    async def heartbeat(
        self,
    ) -> dict[str, Any]:
        async with self._lock:
            clients = list(
                self._clients
            )

        sent = 0

        for websocket in clients:
            if await self.send_to(
                websocket,
                heartbeat_message(),
            ):
                sent += 1

        return {
            "sent": sent,
            "connected_clients": (
                await self.client_count()
            ),
        }

    def register_provider(
        self,
        name: str,
        provider: Callable[
            [],
            dict[str, Any],
        ],
    ) -> None:
        self._providers.register(
            name,
            provider,
        )

    def unregister_provider(
        self,
        name: str,
    ) -> None:
        self._providers.unregister(
            name
        )

    def build_dashboard_snapshot(
        self,
    ) -> dict[str, Any]:
        return {
            "generated_at": time.time(),
            "providers": (
                self._providers.snapshot()
            ),
        }

    async def client_count(
        self,
    ) -> int:
        async with self._lock:
            return len(
                self._clients
            )

    async def connected_clients(
        self,
    ) -> list[dict[str, Any]]:
        async with self._lock:
            return [
                {
                    **asdict(client),
                    "subscriptions": sorted(
                        client.subscriptions
                    ),
                }
                for client in (
                    self._clients.values()
                )
            ]

    async def status(
        self,
    ) -> dict[str, Any]:
        return {
            "connected_clients": (
                await self.client_count()
            ),
            "clients": (
                await self
                .connected_clients()
            ),
            "provider_names": (
                self._providers.names()
            ),
            "dashboard_interval_seconds": (
                self
                ._dashboard_interval_seconds
            ),
            "heartbeat_interval_seconds": (
                self
                ._heartbeat_interval_seconds
            ),
            "total_connections": (
                self._total_connections
            ),
            "total_disconnections": (
                self._total_disconnections
            ),
            "total_messages_sent": (
                self._total_messages_sent
            ),
            "total_broadcasts": (
                self._total_broadcasts
            ),
            "total_errors": (
                self._total_errors
            ),
            "last_error": (
                self._last_error
            ),
            "shutdown_requested": (
                self._shutdown_requested
            ),
        }

    def configure(
        self,
        *,
        dashboard_interval_seconds: float,
        heartbeat_interval_seconds: float,
    ) -> dict[str, Any]:
        self._dashboard_interval_seconds = (
            max(
                0.1,
                float(
                    dashboard_interval_seconds
                ),
            )
        )

        self._heartbeat_interval_seconds = (
            max(
                1.0,
                float(
                    heartbeat_interval_seconds
                ),
            )
        )

        return {
            "dashboard_interval_seconds": (
                self
                ._dashboard_interval_seconds
            ),
            "heartbeat_interval_seconds": (
                self
                ._heartbeat_interval_seconds
            ),
        }

    async def dashboard_loop(
        self,
    ) -> None:
        self._shutdown_requested = False

        while not self._shutdown_requested:
            await self.broadcast_dashboard()

            await asyncio.sleep(
                self
                ._dashboard_interval_seconds
            )

    async def heartbeat_loop(
        self,
    ) -> None:
        self._shutdown_requested = False

        while not self._shutdown_requested:
            await self.heartbeat()

            await asyncio.sleep(
                self
                ._heartbeat_interval_seconds
            )

    def request_shutdown(
        self,
    ) -> None:
        self._shutdown_requested = True


websocket_manager = WebSocketManager()
