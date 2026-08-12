from __future__ import annotations

from app.services.export_service import export_service
from app.services.runtime_settings_service import runtime_settings_service
from app.services.upload_service import upload_service
from app.source.processing_mode import processing_mode_for_source


def main() -> None:
    assert processing_mode_for_source("VIDEO_FILE").value == "RECORDED_SEQUENTIAL"
    assert processing_mode_for_source("RTSP_STREAM").value == "LIVE_LATEST"
    assert upload_service.upload_directory.exists()
    assert "vehicle_confidence" in runtime_settings_service.get()
    assert export_service.output_directory.exists()
    print("Remaining backend smoke test passed.")


if __name__ == "__main__":
    main()
