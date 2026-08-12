from __future__ import annotations

import asyncio
from typing import Any

from app.websocket.manager import (
    WebSocketManager,
)


class FakeWebSocket:
    def __init__(self) -> None:
        self.accepted = False
        self.messages: list[
            dict[str, Any]
        ] = []
        self.fail_sends = False

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(
        self,
        message: dict[str, Any],
    ) -> None:
        if self.fail_sends:
            raise RuntimeError(
                "Fake send failure."
            )

        self.messages.append(
            message
        )


async def run_test() -> None:
    manager = WebSocketManager(
        dashboard_interval_seconds=0.1,
        heartbeat_interval_seconds=1.0,
    )

    manager.register_provider(
        "test",
        lambda: {
            "value": 123,
        },
    )

    first = FakeWebSocket()
    second = FakeWebSocket()

    first_id = await manager.connect(
        first
    )

    second_id = await manager.connect(
        second,
        subscriptions={
            "events",
        },
    )

    assert first.accepted
    assert second.accepted
    assert first_id != second_id

    assert (
        await manager.client_count()
    ) == 2

    event_result = (
        await manager.broadcast_event(
            {
                "event_id": 1,
                "event_type": "IN",
            }
        )
    )

    assert event_result["sent"] == 2

    dashboard_result = (
        await manager
        .broadcast_dashboard()
    )

    assert dashboard_result["sent"] == 1
    assert dashboard_result["skipped"] == 1

    snapshot = (
        manager
        .build_dashboard_snapshot()
    )

    assert (
        snapshot["providers"][
            "test"
        ][
            "value"
        ]
        == 123
    )

    subscriptions = (
        await manager.subscribe(
            second,
            "dashboard",
        )
    )

    assert (
        "dashboard"
        in subscriptions[
            "subscriptions"
        ]
    )

    dashboard_result = (
        await manager
        .broadcast_dashboard()
    )

    assert dashboard_result["sent"] == 2

    heartbeat = (
        await manager.heartbeat()
    )

    assert heartbeat["sent"] == 2

    await manager.disconnect(
        first
    )

    assert (
        await manager.client_count()
    ) == 1

    second.fail_sends = True

    result = await manager.broadcast(
        "test",
        {
            "message": "remove failed client",
        },
    )

    assert result["sent"] == 0
    assert (
        await manager.client_count()
    ) == 0

    status = await manager.status()

    assert status["total_connections"] == 2
    assert status["total_disconnections"] == 2
    assert status["total_errors"] == 1

    print(
        "WebSocket manager test passed."
    )


def main() -> None:
    asyncio.run(
        run_test()
    )


if __name__ == "__main__":
    main()
