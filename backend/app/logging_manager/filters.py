from __future__ import annotations

import logging

from app.logging_manager.context import (
    get_log_source,
    get_request_id,
)


class ContextFilter(
    logging.Filter
):
    def filter(
        self,
        record: logging.LogRecord,
    ) -> bool:
        record.request_id = (
            get_request_id()
        )

        record.log_source = (
            get_log_source()
        )

        return True


class MaximumLevelFilter(
    logging.Filter
):
    def __init__(
        self,
        maximum_level: int,
    ) -> None:
        super().__init__()

        self.maximum_level = int(
            maximum_level
        )

    def filter(
        self,
        record: logging.LogRecord,
    ) -> bool:
        return (
            record.levelno
            <= self.maximum_level
        )
