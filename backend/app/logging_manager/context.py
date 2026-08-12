from __future__ import annotations

import contextvars
import uuid
from contextlib import contextmanager
from typing import Iterator


_request_id_var: contextvars.ContextVar[str] = (
    contextvars.ContextVar(
        "vehiclevision_request_id",
        default="-",
    )
)

_source_var: contextvars.ContextVar[str] = (
    contextvars.ContextVar(
        "vehiclevision_log_source",
        default="-",
    )
)


def get_request_id() -> str:
    return _request_id_var.get()


def get_log_source() -> str:
    return _source_var.get()


def new_request_id() -> str:
    return uuid.uuid4().hex


def set_request_id(
    request_id: str | None,
) -> contextvars.Token:
    return _request_id_var.set(
        str(request_id or "-")
    )


def set_log_source(
    source: str | None,
) -> contextvars.Token:
    return _source_var.set(
        str(source or "-")
    )


def reset_request_id(
    token: contextvars.Token,
) -> None:
    _request_id_var.reset(token)


def reset_log_source(
    token: contextvars.Token,
) -> None:
    _source_var.reset(token)


@contextmanager
def logging_context(
    *,
    request_id: str | None = None,
    source: str | None = None,
) -> Iterator[None]:
    request_token = set_request_id(
        request_id
    )

    source_token = set_log_source(
        source
    )

    try:
        yield

    finally:
        reset_request_id(
            request_token
        )

        reset_log_source(
            source_token
        )
