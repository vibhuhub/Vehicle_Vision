from __future__ import annotations

from pydantic import BaseModel, Field


class USBSourceRequest(BaseModel):
    camera_index: int = Field(default=0, ge=0, le=32)
    backend: str = Field(default="AUTO", max_length=32)
    probe_before_load: bool = True


class NetworkSourceRequest(BaseModel):
    url: str = Field(min_length=4, max_length=2048)
    username: str | None = Field(default=None, max_length=256)
    password: str | None = Field(default=None, max_length=256)
    probe_before_load: bool = False


class LiveReconnectRequest(BaseModel):
    enabled: bool = True
    maximum_attempts: int = Field(default=0, ge=0, le=100000)
    initial_delay_seconds: float = Field(default=1.0, ge=0.1, le=60.0)
    maximum_delay_seconds: float = Field(default=15.0, ge=0.1, le=300.0)
    backoff_multiplier: float = Field(default=1.8, ge=1.0, le=10.0)
