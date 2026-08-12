from __future__ import annotations

from typing import Any, Callable


StatusProvider = Callable[
    [],
    dict[str, Any],
]


class ProviderRegistry:
    """
    Stores lazy status providers.

    Providers are called only when a dashboard snapshot is built, so
    importing this package does not require every backend service to be
    initialized.
    """

    def __init__(self) -> None:
        self._providers: dict[
            str,
            StatusProvider,
        ] = {}

    def register(
        self,
        name: str,
        provider: StatusProvider,
    ) -> None:
        self._providers[
            str(name)
        ] = provider

    def unregister(
        self,
        name: str,
    ) -> None:
        self._providers.pop(
            str(name),
            None,
        )

    def snapshot(
        self,
    ) -> dict[str, Any]:
        result: dict[
            str,
            Any,
        ] = {}

        for name, provider in list(
            self._providers.items()
        ):
            try:
                result[name] = (
                    provider()
                )
            except Exception as exc:
                result[name] = {
                    "error": str(exc),
                }

        return result

    def names(
        self,
    ) -> list[str]:
        return sorted(
            self._providers
        )
