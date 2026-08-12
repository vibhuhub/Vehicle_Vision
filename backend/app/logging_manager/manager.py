from __future__ import annotations

import logging
import logging.handlers
import threading
from pathlib import Path
from typing import Any

from app.logging_manager.filters import (
    ContextFilter,
    MaximumLevelFilter,
)
from app.logging_manager.formatters import (
    JsonLogFormatter,
    text_formatter,
)


class LoggingManager:
    """
    Central rotating-log configuration for VehicleVision.

    Log channels:
    - backend
    - api
    - source
    - recognition
    - database
    - websocket
    - errors

    Each channel writes to its own rotating text file. A combined JSONL
    stream is also available for structured log analysis.
    """

    LOGGER_NAMES = {
        "backend": "vehiclevision.backend",
        "api": "vehiclevision.api",
        "source": "vehiclevision.source",
        "recognition": "vehiclevision.recognition",
        "database": "vehiclevision.database",
        "websocket": "vehiclevision.websocket",
        "errors": "vehiclevision.errors",
    }

    def __init__(
        self,
        *,
        log_directory: str | Path | None = None,
        level: str = "INFO",
        maximum_file_bytes: int = (
            10 * 1024 * 1024
        ),
        backup_count: int = 5,
        console_enabled: bool = True,
        json_enabled: bool = True,
    ) -> None:
        backend_directory = (
            Path(__file__)
            .resolve()
            .parents[2]
        )

        self.log_directory = (
            Path(log_directory)
            if log_directory is not None
            else backend_directory / "logs"
        ).expanduser().resolve()

        self.level = self._normalize_level(
            level
        )

        self.maximum_file_bytes = max(
            1024,
            int(maximum_file_bytes),
        )

        self.backup_count = max(
            0,
            int(backup_count),
        )

        self.console_enabled = bool(
            console_enabled
        )

        self.json_enabled = bool(
            json_enabled
        )

        self._lock = (
            threading.RLock()
        )

        self._initialized = False
        self._configured_logger_names: set[
            str
        ] = set()

        self._last_error: str | None = None

    @staticmethod
    def _normalize_level(
        value: str | int,
    ) -> int:
        if isinstance(value, int):
            return value

        normalized = str(
            value or "INFO"
        ).strip().upper()

        level = logging.getLevelName(
            normalized
        )

        if not isinstance(level, int):
            raise ValueError(
                f"Unsupported log level: {value}"
            )

        return level

    def initialize(
        self,
    ) -> dict[str, Any]:
        with self._lock:
            try:
                self.log_directory.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                self._configure_channels_locked()
                self._initialized = True
                self._last_error = None

                self.get_logger(
                    "backend"
                ).info(
                    "Logging manager initialized."
                )

                return self.status()

            except Exception as exc:
                self._last_error = str(exc)

                raise RuntimeError(
                    "Could not initialize logging: "
                    f"{exc}"
                ) from exc

    def _configure_channels_locked(
        self,
    ) -> None:
        context_filter = (
            ContextFilter()
        )

        formatter = text_formatter()

        for channel, logger_name in (
            self.LOGGER_NAMES.items()
        ):
            logger = logging.getLogger(
                logger_name
            )

            logger.setLevel(
                self.level
            )

            logger.propagate = False

            self._remove_managed_handlers(
                logger
            )

            file_handler = (
                logging.handlers
                .RotatingFileHandler(
                    self.log_directory
                    / f"{channel}.log",
                    maxBytes=(
                        self.maximum_file_bytes
                    ),
                    backupCount=(
                        self.backup_count
                    ),
                    encoding="utf-8",
                    delay=True,
                )
            )

            file_handler.setLevel(
                self.level
            )

            file_handler.setFormatter(
                formatter
            )

            file_handler.addFilter(
                context_filter
            )

            file_handler._vehiclevision_managed = True  # type: ignore[attr-defined]

            logger.addHandler(
                file_handler
            )

            if self.console_enabled:
                console_handler = (
                    logging.StreamHandler()
                )

                console_handler.setLevel(
                    self.level
                )

                console_handler.setFormatter(
                    formatter
                )

                console_handler.addFilter(
                    context_filter
                )

                console_handler._vehiclevision_managed = True  # type: ignore[attr-defined]

                logger.addHandler(
                    console_handler
                )

            if (
                self.json_enabled
                and channel != "errors"
            ):
                json_handler = (
                    logging.handlers
                    .RotatingFileHandler(
                        self.log_directory
                        / "combined.jsonl",
                        maxBytes=(
                            self.maximum_file_bytes
                        ),
                        backupCount=(
                            self.backup_count
                        ),
                        encoding="utf-8",
                        delay=True,
                    )
                )

                json_handler.setLevel(
                    self.level
                )

                json_handler.setFormatter(
                    JsonLogFormatter()
                )

                json_handler.addFilter(
                    context_filter
                )

                json_handler._vehiclevision_managed = True  # type: ignore[attr-defined]

                logger.addHandler(
                    json_handler
                )

            if channel == "errors":
                for source_name in (
                    self.LOGGER_NAMES.values()
                ):
                    if (
                        source_name
                        == logger_name
                    ):
                        continue

                    source_logger = (
                        logging.getLogger(
                            source_name
                        )
                    )

                    error_handler = (
                        logging.handlers
                        .RotatingFileHandler(
                            self.log_directory
                            / "errors.log",
                            maxBytes=(
                                self.maximum_file_bytes
                            ),
                            backupCount=(
                                self.backup_count
                            ),
                            encoding="utf-8",
                            delay=True,
                        )
                    )

                    error_handler.setLevel(
                        logging.ERROR
                    )

                    error_handler.setFormatter(
                        formatter
                    )

                    error_handler.addFilter(
                        context_filter
                    )

                    error_handler._vehiclevision_managed = True  # type: ignore[attr-defined]

                    source_logger.addHandler(
                        error_handler
                    )

            self._configured_logger_names.add(
                logger_name
            )

    @staticmethod
    def _remove_managed_handlers(
        logger: logging.Logger,
    ) -> None:
        for handler in list(
            logger.handlers
        ):
            if getattr(
                handler,
                "_vehiclevision_managed",
                False,
            ):
                logger.removeHandler(
                    handler
                )

                try:
                    handler.close()
                except Exception:
                    pass

    def get_logger(
        self,
        channel: str,
    ) -> logging.Logger:
        if not self._initialized:
            self.initialize()

        normalized = str(
            channel
        ).strip().lower()

        logger_name = (
            self.LOGGER_NAMES.get(
                normalized,
                normalized,
            )
        )

        return logging.getLogger(
            logger_name
        )

    def configure(
        self,
        *,
        level: str | int | None = None,
        maximum_file_bytes: int | None = None,
        backup_count: int | None = None,
        console_enabled: bool | None = None,
        json_enabled: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if level is not None:
                self.level = (
                    self._normalize_level(
                        level
                    )
                )

            if maximum_file_bytes is not None:
                self.maximum_file_bytes = (
                    max(
                        1024,
                        int(
                            maximum_file_bytes
                        ),
                    )
                )

            if backup_count is not None:
                self.backup_count = max(
                    0,
                    int(
                        backup_count
                    ),
                )

            if console_enabled is not None:
                self.console_enabled = bool(
                    console_enabled
                )

            if json_enabled is not None:
                self.json_enabled = bool(
                    json_enabled
                )

            self._configure_channels_locked()

            return self.status()

    def set_logger_level(
        self,
        logger_name: str,
        level: str | int,
    ) -> dict[str, Any]:
        normalized_level = (
            self._normalize_level(
                level
            )
        )

        logger = logging.getLogger(
            logger_name
            or "vehiclevision.backend"
        )

        logger.setLevel(
            normalized_level
        )

        for handler in logger.handlers:
            handler.setLevel(
                normalized_level
            )

        return {
            "logger_name": (
                logger.name
            ),
            "level": (
                logging.getLevelName(
                    normalized_level
                )
            ),
        }

    def list_log_files(
        self,
    ) -> list[dict[str, Any]]:
        self.log_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        rows: list[
            dict[str, Any]
        ] = []

        for path in sorted(
            self.log_directory.iterdir(),
            key=lambda item: (
                item.stat().st_mtime
                if item.exists()
                else 0.0
            ),
            reverse=True,
        ):
            if not path.is_file():
                continue

            rows.append(
                {
                    "filename": path.name,
                    "path": str(path),
                    "size_bytes": (
                        path.stat().st_size
                    ),
                    "modified_at": (
                        path.stat().st_mtime
                    ),
                }
            )

        return rows

    def resolve_log_file(
        self,
        filename: str,
    ) -> Path:
        safe_name = Path(
            filename
        ).name

        path = (
            self.log_directory
            / safe_name
        ).resolve()

        if (
            path.parent
            != self.log_directory
        ):
            raise ValueError(
                "Invalid log filename."
            )

        if not path.is_file():
            raise FileNotFoundError(
                safe_name
            )

        return path

    def tail(
        self,
        filename: str,
        *,
        lines: int = 200,
    ) -> list[str]:
        path = self.resolve_log_file(
            filename
        )

        count = max(
            1,
            min(
                int(lines),
                5000,
            ),
        )

        with path.open(
            "r",
            encoding="utf-8",
            errors="replace",
        ) as handle:
            content = handle.readlines()

        return [
            line.rstrip(
                "\r\n"
            )
            for line in content[-count:]
        ]

    def clear_log_file(
        self,
        filename: str,
    ) -> dict[str, Any]:
        path = self.resolve_log_file(
            filename
        )

        previous_size = (
            path.stat().st_size
        )

        path.write_text(
            "",
            encoding="utf-8",
        )

        return {
            "filename": path.name,
            "cleared_bytes": (
                previous_size
            ),
        }

    def shutdown(
        self,
    ) -> None:
        with self._lock:
            for logger_name in list(
                self._configured_logger_names
            ):
                logger = logging.getLogger(
                    logger_name
                )

                self._remove_managed_handlers(
                    logger
                )

            self._configured_logger_names.clear()
            self._initialized = False

    def status(
        self,
    ) -> dict[str, Any]:
        return {
            "initialized": (
                self._initialized
            ),
            "log_directory": str(
                self.log_directory
            ),
            "directory_exists": (
                self.log_directory.exists()
            ),
            "level": (
                logging.getLevelName(
                    self.level
                )
            ),
            "maximum_file_bytes": (
                self.maximum_file_bytes
            ),
            "backup_count": (
                self.backup_count
            ),
            "console_enabled": (
                self.console_enabled
            ),
            "json_enabled": (
                self.json_enabled
            ),
            "channels": dict(
                self.LOGGER_NAMES
            ),
            "files": (
                self.list_log_files()
            ),
            "last_error": (
                self._last_error
            ),
        }


logging_manager = LoggingManager()
