from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from app.runtime_settings.settings_manager import RuntimeSettingsManager


def main() -> None:
    temporary_root = Path(
        tempfile.mkdtemp(prefix="vehiclevision_runtime_settings_test_")
    )

    try:
        settings_path = temporary_root / "runtime_settings.json"
        manager = RuntimeSettingsManager(settings_path=settings_path)

        status = manager.initialize()
        assert status["initialized"] is True
        assert settings_path.is_file()

        original = manager.get_all()
        assert original["detection"]["vehicle_confidence"] == 0.40

        updated = manager.patch_category(
            "detection",
            {
                "vehicle_confidence": 0.55,
                "minimum_vehicle_area": 25000,
            },
        )

        assert updated["vehicle_confidence"] == 0.55
        assert updated["minimum_vehicle_area"] == 25000

        manager.update(
            {
                "evidence": {
                    "enabled": False,
                },
                "playback": {
                    "default_speed": 1.5,
                },
            }
        )

        reloaded_manager = RuntimeSettingsManager(settings_path=settings_path)
        reloaded_manager.initialize()

        reloaded = reloaded_manager.get_all()
        assert reloaded["evidence"]["enabled"] is False
        assert reloaded["playback"]["default_speed"] == 1.5

        exported_path = manager.export_to_file(
            temporary_root / "exported.json"
        )
        assert exported_path.is_file()

        exported = json.loads(exported_path.read_text(encoding="utf-8"))
        assert exported["detection"]["vehicle_confidence"] == 0.55

        reset = manager.reset()
        assert reset["detection"]["vehicle_confidence"] == 0.40
        assert reset["evidence"]["enabled"] is True

        callback_values = []

        def callback(settings):
            callback_values.append(
                settings["streaming"]["jpeg_quality"]
            )

        manager.register_callback(callback)
        manager.patch_category(
            "streaming",
            {"jpeg_quality": 85},
        )

        assert callback_values[-1] == 85

        print("Runtime settings manager test passed.")

    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)


if __name__ == "__main__":
    main()
