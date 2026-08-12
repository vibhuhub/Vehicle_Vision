from __future__ import annotations

from pydantic import (
    BaseModel,
    Field,
)


class LoggingLevelRequest(
    BaseModel
):
    logger_name: str = Field(
        default="",
        max_length=256,
    )

    level: str = Field(
        min_length=1,
        max_length=16,
    )


class LoggingSettingsRequest(
    BaseModel
):
    level: str = Field(
        default="INFO",
        max_length=16,
    )

    maximum_file_bytes: int = Field(
        default=10 * 1024 * 1024,
        ge=1024,
        le=1024 * 1024 * 1024,
    )

    backup_count: int = Field(
        default=5,
        ge=0,
        le=100,
    )

    console_enabled: bool = True

    json_enabled: bool = True
