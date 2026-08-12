from __future__ import annotations

from pydantic import (
    BaseModel,
    Field,
)


class LoadUploadedVideoRequest(
    BaseModel
):
    filename: str = Field(
        min_length=1,
        max_length=255,
    )


class RenameUploadedVideoRequest(
    BaseModel
):
    filename: str = Field(
        min_length=1,
        max_length=255,
    )

    new_filename: str = Field(
        min_length=1,
        max_length=255,
    )
