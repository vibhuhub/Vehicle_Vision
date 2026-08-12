from __future__ import annotations

import json, os, tempfile
from pathlib import Path
from app.roi.roi_models import ROIConfig


class ROIStorage:
    def __init__(self, path: str | Path = "config/gate_roi.json") -> None:
        self.path = Path(path).resolve()

    def load(self) -> ROIConfig | None:
        if not self.path.is_file():
            return None
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if "zones" not in raw and "points" in raw:
            raw = {
                "version": 2,
                "configured": bool(raw.get("configured", True)),
                "source_width": int(raw.get("source_width", 1920)),
                "source_height": int(raw.get("source_height", 1080)),
                "use_roi_mask": bool(raw.get("use_roi_mask", True)),
                "draw_roi": bool(raw.get("draw_roi", True)),
                "draw_roi_overlay": bool(raw.get("draw_roi_overlay", False)),
                "active_zone_id": "gate-roi",
                "zones": [{
                    "id": "gate-roi", "name": "Gate ROI", "kind": "DETECTION_ZONE",
                    "enabled": True, "color": "#22c55e", "opacity": 0.18,
                    "line_width": 3, "points": raw["points"],
                }],
            }
        return ROIConfig.model_validate(raw)

    def save(self, config: ROIConfig) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        active = config.active_zone()
        data = config.model_dump()
        data["points"] = [{"x": int(round(p.x)), "y": int(round(p.y))} for p in active.points]
        data["point_count"] = len(active.points)

        fd, temp_name = tempfile.mkstemp(prefix="gate_roi_", suffix=".json", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, self.path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
        return self.path

    def delete(self) -> bool:
        if not self.path.is_file():
            return False
        self.path.unlink()
        return True


roi_storage = ROIStorage()
