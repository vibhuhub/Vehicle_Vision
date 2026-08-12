from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any


DEFAULT_RUNTIME_SETTINGS: dict[str, Any] = {
    "vehicle_confidence": 0.40,
    "vehicle_iou": 0.50,
    "plate_confidence": 0.20,
    "ocr_minimum_confidence": 0.10,
    "recognition_interval_frames": 10,
    "maximum_attempts_per_track": 12,
    "minimum_consensus_votes": 2,
    "minimum_vehicle_area": 20000,
    "roi_enabled": True,
    "save_evidence": True,
    "jpeg_stream_quality": 80,
}


class RuntimeSettingsService:
    def __init__(self, path: str | Path = "config/runtime_settings.json") -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        if not self.path.exists():
            self.reset()

    def get(self) -> dict[str, Any]:
        with self._lock:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
            return {**DEFAULT_RUNTIME_SETTINGS, **data}

    def update(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            current = self.get()
            allowed = set(DEFAULT_RUNTIME_SETTINGS)
            unknown = set(updates) - allowed
            if unknown:
                raise ValueError(f"Unsupported settings: {sorted(unknown)}")
            current.update(updates)
            self.path.write_text(json.dumps(current, indent=2), encoding="utf-8")
            return current

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self.path.write_text(
                json.dumps(DEFAULT_RUNTIME_SETTINGS, indent=2),
                encoding="utf-8",
            )
            return dict(DEFAULT_RUNTIME_SETTINGS)


runtime_settings_service = RuntimeSettingsService()
