from __future__ import annotations
from pydantic import BaseModel, Field


class UploadLoadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)


class UploadRenameRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    new_name: str = Field(min_length=1, max_length=255)
