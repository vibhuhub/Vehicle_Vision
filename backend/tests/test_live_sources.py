from __future__ import annotations

from app.live_sources.live_source_manager import (
    LiveSourceManager,
    ReconnectPolicy,
)
from app.live_sources.validators import (
    build_authenticated_url,
    mask_live_url,
    validate_live_url,
)


class FakeSourceService:
    def __init__(self) -> None:
        self.loaded = None
        self.disconnected = False

    def initialize(self):
        return {"initialized": True}

    def load(self, source_type, source_value):
        self.loaded = {
            "source_type": str(source_type),
            "source_value": source_value,
        }
        return {"loaded": True, **self.loaded}

    def shutdown(self):
        self.disconnected = True
        return {"shutdown": True}

    def status(self):
        return {"loaded": self.loaded is not None}


def main() -> None:
    validated = validate_live_url(
        "rtsp://192.168.1.250:554/live"
    )
    assert validated.startswith("rtsp://")

    authenticated = build_authenticated_url(
        validated,
        username="admin",
        password="pass word",
    )
    masked = mask_live_url(authenticated)

    assert "***@" in masked
    assert "pass%20word" not in masked

    service = FakeSourceService()
    manager = LiveSourceManager(service=service)
    manager.initialize()

    rtsp_result = manager.load_rtsp(
        url="rtsp://192.168.1.250:554/live",
        username="admin",
        password="password",
        probe_before_load=False,
    )
    assert rtsp_result["success"]
    assert rtsp_result["processing_mode"] == "LIVE_LATEST"
    assert service.loaded is not None

    http_result = manager.load_http(
        url="http://192.168.1.250/mjpeg",
        probe_before_load=False,
    )
    assert http_result["success"]

    policy = manager.set_reconnect_policy(
        ReconnectPolicy(
            enabled=True,
            maximum_attempts=3,
            initial_delay_seconds=0.1,
            maximum_delay_seconds=1.0,
            backoff_multiplier=1.5,
        )
    )
    assert policy["reconnect_policy"]["maximum_attempts"] == 3

    disconnected = manager.disconnect()
    assert disconnected["success"]
    assert service.disconnected

    print("Live source manager test passed.")


if __name__ == "__main__":
    main()
