from __future__ import annotations

import json
import logging
from datetime import (
    datetime,
    timezone,
)
from typing import Any


class JsonLogFormatter(
    logging.Formatter
):
    def format(
        self,
        record: logging.LogRecord,
    ) -> str:
        payload: dict[str, Any] = {
            "timestamp": (
                datetime.now(
                    timezone.utc
                ).isoformat()
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": (
                record.getMessage()
            ),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "process": record.process,
            "thread": record.threadName,
            "request_id": getattr(
                record,
                "request_id",
                "-",
            ),
            "source": getattr(
                record,
                "log_source",
                "-",
            ),
        }

        if record.exc_info:
            payload["exception"] = (
                self.formatException(
                    record.exc_info
                )
            )

        return json.dumps(
            payload,
            ensure_ascii=False,
        )


def text_formatter() -> logging.Formatter:
    return logging.Formatter(
        (
            "%(asctime)s | %(levelname)-8s | "
            "%(name)s | request=%(request_id)s | "
            "source=%(log_source)s | %(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
    )
