from __future__ import annotations

import time
from typing import Callable

from fastapi import Request, Response
from starlette.middleware.base import (
    BaseHTTPMiddleware,
)

from app.logging_manager.context import (
    new_request_id,
    reset_log_source,
    reset_request_id,
    set_log_source,
    set_request_id,
)
from app.logging_manager.manager import (
    logging_manager,
)


class RequestLoggingMiddleware(
    BaseHTTPMiddleware
):
    async def dispatch(
        self,
        request: Request,
        call_next: Callable,
    ) -> Response:
        request_id = (
            request.headers.get(
                "X-Request-ID"
            )
            or new_request_id()
        )

        request_token = set_request_id(
            request_id
        )

        source_token = set_log_source(
            "http"
        )

        logger = (
            logging_manager
            .get_logger("api")
        )

        started_at = (
            time.perf_counter()
        )

        logger.info(
            "%s %s started",
            request.method,
            request.url.path,
        )

        try:
            response = await call_next(
                request
            )

            elapsed_ms = (
                time.perf_counter()
                - started_at
            ) * 1000.0

            logger.info(
                "%s %s completed status=%s duration_ms=%.2f",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
            )

            response.headers[
                "X-Request-ID"
            ] = request_id

            return response

        except Exception:
            elapsed_ms = (
                time.perf_counter()
                - started_at
            ) * 1000.0

            logger.exception(
                "%s %s failed duration_ms=%.2f",
                request.method,
                request.url.path,
                elapsed_ms,
            )

            raise

        finally:
            reset_request_id(
                request_token
            )

            reset_log_source(
                source_token
            )
