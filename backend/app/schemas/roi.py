from __future__ import annotations
from pydantic import BaseModel, Field


class ROIRequest(BaseModel):
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    points: list[tuple[int, int]] = Field(min_length=3)
