from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ROIPoint(BaseModel):
    x: float = Field(ge=0.0)
    y: float = Field(ge=0.0)


class ROIZone(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=120)
    kind: str = Field(default="DETECTION_ZONE", min_length=1, max_length=80)
    enabled: bool = True
    color: str = "#22c55e"
    opacity: float = Field(default=0.18, ge=0.0, le=1.0)
    line_width: int = Field(default=3, ge=1, le=12)
    points: list[ROIPoint] = Field(min_length=3)

    @field_validator("color")
    @classmethod
    def validate_color(cls, value: str) -> str:
        value = value.strip()
        if len(value) != 7 or not value.startswith("#"):
            raise ValueError("Color must use #RRGGBB format.")
        int(value[1:], 16)
        return value.lower()


class ROIConfig(BaseModel):
    version: int = 2
    configured: bool = True
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    use_roi_mask: bool = True
    draw_roi: bool = True
    draw_roi_overlay: bool = False
    active_zone_id: str = "gate-roi"
    zones: list[ROIZone] = Field(min_length=1)

    def active_zone(self) -> ROIZone:
        for zone in self.zones:
            if zone.id == self.active_zone_id:
                return zone
        return self.zones[0]
