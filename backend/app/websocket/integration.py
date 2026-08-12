from __future__ import annotations

from typing import Any

from app.websocket.manager import (
    WebSocketManager,
)


def register_default_providers(
    manager: WebSocketManager,
) -> list[str]:
    """
    Register providers lazily.

    Imports occur inside each provider, which avoids circular imports
    during FastAPI startup.
    """

    def application_state_provider(
    ) -> dict[str, Any]:
        from app.core.state import (
            app_state,
        )

        return app_state.snapshot()

    def recognition_provider(
    ) -> dict[str, Any]:
        from app.services.recognition_service import (
            recognition_service,
        )

        return recognition_service.status()

    def source_provider(
    ) -> dict[str, Any]:
        from app.services.source_service import (
            source_service,
        )

        return source_service.status()

    def vehicles_provider(
    ) -> dict[str, Any]:
        from app.repositories.vehicle_repository import (
            vehicle_repository,
        )

        return (
            vehicle_repository
            .statistics()
        )

    def events_provider(
    ) -> dict[str, Any]:
        from app.repositories.event_repository import (
            event_repository,
        )

        return (
            event_repository
            .statistics()
        )

    manager.register_provider(
        "application",
        application_state_provider,
    )

    manager.register_provider(
        "recognition",
        recognition_provider,
    )

    manager.register_provider(
        "source",
        source_provider,
    )

    manager.register_provider(
        "vehicles",
        vehicles_provider,
    )

    manager.register_provider(
        "events",
        events_provider,
    )

    return [
        "application",
        "recognition",
        "source",
        "vehicles",
        "events",
    ]
