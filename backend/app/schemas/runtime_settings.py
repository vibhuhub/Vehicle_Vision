from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RuntimeSettingsUpdateRequest(BaseModel):
    settings: dict[str, Any]


class RuntimeSettingsPatchRequest(BaseModel):
    category: str = Field(min_length=1, max_length=64)
    values: dict[str, Any]


class RuntimeSettingsImportRequest(BaseModel):
    settings: dict[str, Any]
    replace: bool = False
