from __future__ import annotations

from pydantic import BaseModel, Field


class AnalyticsRangeRequest(BaseModel):
    start_timestamp: float | None = Field(default=None, ge=0)
    end_timestamp: float | None = Field(default=None, ge=0)


class AnalyticsExportRequest(BaseModel):
    format: str = Field(default="csv", pattern="^(csv|xlsx)$")
    start_timestamp: float | None = Field(default=None, ge=0)
    end_timestamp: float | None = Field(default=None, ge=0)
