from __future__ import annotations
from pydantic import BaseModel, Field


class ProcessingModeRequest(BaseModel):
    mode: str | None = None


class RecordedSeekRequest(BaseModel):
    seconds: float | None = Field(default=None, ge=0)
    frame_index: int | None = Field(default=None, ge=0)
    reset_recognition: bool = True
