from __future__ import annotations

import json
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from app.runtime_settings.defaults import default_runtime_settings
from app.runtime_settings.validators import validate_runtime_settings


class RuntimeSettingsManager:
    def __init__(
        self,
        *,
        settings_path: str | Path | None = None,
    ) -> None:
        backend_directory = Path(__file__).resolve().parents[2]

        self.settings_path = (
            Path(settings_path)
            if settings_path is not None
            else backend_directory / "config" / "runtime_settings.json"
        ).expanduser().resolve()

        self.settings_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._settings = default_runtime_settings()
        self._callbacks: list[Callable[[dict[str, Any]], None]] = []

        self._initialized = False
        self._last_loaded_at: float | None = None
        self._last_saved_at: float | None = None
        self._last_error: str | None = None

    def initialize(self) -> dict[str, Any]:
        with self._lock:
            if self.settings_path.is_file():
                self._settings = self._load_file()
            else:
                self._settings = default_runtime_settings()
                self._save_locked()

            self._initialized = True
            self._last_error = None
            return self.status()

    def _load_file(self) -> dict[str, Any]:
        try:
            raw = json.loads(
                self.settings_path.read_text(encoding="utf-8")
            )
            validated = validate_runtime_settings(raw)
            self._last_loaded_at = time.time()
            return validated
        except Exception as exc:
            self._last_error = str(exc)
            raise RuntimeError(
                f"Could not load runtime settings: {exc}"
            ) from exc

    def _save_locked(self) -> None:
        validated = validate_runtime_settings(self._settings)
        temporary = self.settings_path.with_suffix(
            self.settings_path.suffix + ".tmp"
        )

        temporary.write_text(
            json.dumps(validated, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(self.settings_path)

        self._settings = validated
        self._last_saved_at = time.time()
        self._last_error = None

    def get_all(self) -> dict[str, Any]:
        with self._lock:
            if not self._initialized:
                self.initialize()
            return deepcopy(self._settings)

    def get_category(self, category: str) -> dict[str, Any]:
        with self._lock:
            settings = self.get_all()
            if category not in settings:
                raise KeyError(category)
            return deepcopy(settings[category])

    def replace(self, settings: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._settings = validate_runtime_settings(settings)
            self._save_locked()
            self._notify_callbacks_locked()
            return self.get_all()

    def update(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            current = self.get_all()

            for category, values in updates.items():
                if category not in current:
                    raise ValueError(f"Unsupported category: {category}")
                if not isinstance(values, dict):
                    raise ValueError(f"{category} must be an object.")
                current[category].update(values)

            self._settings = validate_runtime_settings(current)
            self._save_locked()
            self._notify_callbacks_locked()
            return self.get_all()

    def patch_category(
        self,
        category: str,
        values: dict[str, Any],
    ) -> dict[str, Any]:
        result = self.update({category: values})
        return deepcopy(result[category])

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._settings = default_runtime_settings()
            self._save_locked()
            self._notify_callbacks_locked()
            return self.get_all()

    def reload(self) -> dict[str, Any]:
        with self._lock:
            self._settings = self._load_file()
            self._notify_callbacks_locked()
            return self.get_all()

    def export_to_file(
        self,
        destination: str | Path,
    ) -> Path:
        with self._lock:
            path = Path(destination).expanduser().resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(self.get_all(), indent=2, sort_keys=True),
                encoding="utf-8",
            )
            return path

    def import_settings(
        self,
        settings: dict[str, Any],
        *,
        replace: bool = False,
    ) -> dict[str, Any]:
        if replace:
            return self.replace(settings)
        return self.update(settings)

    def register_callback(
        self,
        callback: Callable[[dict[str, Any]], None],
    ) -> None:
        with self._lock:
            if callback not in self._callbacks:
                self._callbacks.append(callback)

    def unregister_callback(
        self,
        callback: Callable[[dict[str, Any]], None],
    ) -> None:
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)

    def _notify_callbacks_locked(self) -> None:
        snapshot = deepcopy(self._settings)

        for callback in list(self._callbacks):
            try:
                callback(snapshot)
            except Exception:
                continue

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "initialized": self._initialized,
                "settings_path": str(self.settings_path),
                "file_exists": self.settings_path.is_file(),
                "categories": sorted(self._settings),
                "callback_count": len(self._callbacks),
                "last_loaded_at": self._last_loaded_at,
                "last_saved_at": self._last_saved_at,
                "last_error": self._last_error,
            }


runtime_settings_manager = RuntimeSettingsManager()
