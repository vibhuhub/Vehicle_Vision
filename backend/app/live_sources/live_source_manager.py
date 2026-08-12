from __future__ import annotations

import platform
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

import cv2

from app.live_sources.probe import probe_capture
from app.live_sources.validators import (
    build_authenticated_url,
    mask_live_url,
    validate_live_url,
    validate_usb_index,
)
from app.schemas.source import SourceType
from app.services.source_service import source_service


def _resolve_source_type(*candidate_names: str) -> SourceType:
    """
    Resolve a SourceType member without assuming one exact enum name.

    This keeps the live-source package compatible with VehicleVision
    projects that use names such as RTSP, RTSP_STREAM, USB, CAMERA,
    HTTP, or HTTP_STREAM.
    """

    for name in candidate_names:
        if hasattr(SourceType, name):
            return getattr(SourceType, name)

    available = ", ".join(member.name for member in SourceType)

    raise RuntimeError(
        "Could not resolve SourceType. Tried: "
        f"{candidate_names}. Available members: {available}"
    )


USB_SOURCE_TYPE = _resolve_source_type(
    "USB_CAMERA",
    "USB",
    "CAMERA",
    "WEBCAM",
)

RTSP_SOURCE_TYPE = _resolve_source_type(
    "RTSP_STREAM",
    "RTSP",
    "CCTV_RTSP",
)

HTTP_SOURCE_TYPE = _resolve_source_type(
    "HTTP_STREAM",
    "HTTP",
    "MJPEG",
    "MJPEG_STREAM",
)


@dataclass
class ReconnectPolicy:
    enabled: bool = True
    maximum_attempts: int = 0
    initial_delay_seconds: float = 1.0
    maximum_delay_seconds: float = 15.0
    backoff_multiplier: float = 1.8

    def normalized(self) -> "ReconnectPolicy":
        return ReconnectPolicy(
            enabled=bool(self.enabled),
            maximum_attempts=max(0, int(self.maximum_attempts)),
            initial_delay_seconds=max(0.1, float(self.initial_delay_seconds)),
            maximum_delay_seconds=max(0.1, float(self.maximum_delay_seconds)),
            backoff_multiplier=max(1.0, float(self.backoff_multiplier)),
        )


class LiveSourceManager:
    BACKEND_MAP = {
        "AUTO": cv2.CAP_ANY,
        "DSHOW": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
        "MSMF": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
        "V4L2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY),
        "FFMPEG": getattr(cv2, "CAP_FFMPEG", cv2.CAP_ANY),
        "GSTREAMER": getattr(cv2, "CAP_GSTREAMER", cv2.CAP_ANY),
    }

    def __init__(self, *, service: Any | None = None) -> None:
        self._service = service if service is not None else source_service
        self._lock = threading.RLock()

        self._active_kind: str | None = None
        self._active_value: int | str | None = None
        self._masked_value: str | None = None
        self._usb_backend_name = "AUTO"

        self._reconnect_policy = ReconnectPolicy()
        self._last_probe: dict[str, Any] | None = None
        self._last_loaded_at: float | None = None
        self._last_error: str | None = None

    def initialize(self) -> dict[str, Any]:
        if hasattr(self._service, "initialize"):
            self._service.initialize()
        return self.status()

    def _load_source(self, source_type: SourceType, source_value: int | str) -> Any:
        if hasattr(self._service, "load"):
            return self._service.load(source_type, source_value)

        if hasattr(self._service, "load_source"):
            return self._service.load_source(
                source_type=source_type,
                source_value=source_value,
            )

        raise RuntimeError("SourceService does not expose load() or load_source().")

    def disconnect(self) -> dict[str, Any]:
        with self._lock:
            try:
                if hasattr(self._service, "shutdown"):
                    result = self._service.shutdown()
                elif hasattr(self._service, "unload"):
                    result = self._service.unload()
                elif hasattr(self._service, "stop"):
                    result = self._service.stop()
                else:
                    result = None

                self._active_kind = None
                self._active_value = None
                self._masked_value = None
                self._last_error = None

                return {
                    "success": True,
                    "message": "Live source disconnected.",
                    "source": result,
                }

            except Exception as exc:
                self._last_error = str(exc)
                raise RuntimeError(f"Could not disconnect live source: {exc}") from exc

    def load_usb(
        self,
        *,
        camera_index: int = 0,
        backend: str = "AUTO",
        probe_before_load: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            index = validate_usb_index(camera_index)
            backend_name = str(backend or "AUTO").strip().upper()

            if backend_name not in self.BACKEND_MAP:
                raise ValueError(f"Unsupported OpenCV camera backend: {backend_name}")

            probe = (
                probe_capture(
                    index,
                    api_preference=self.BACKEND_MAP[backend_name],
                )
                if probe_before_load
                else None
            )

            try:
                result = self._load_source(USB_SOURCE_TYPE, index)
                self._active_kind = "USB_CAMERA"
                self._active_value = index
                self._masked_value = str(index)
                self._usb_backend_name = backend_name
                self._last_probe = probe
                self._last_loaded_at = time.time()
                self._last_error = None

                return {
                    "success": True,
                    "message": "USB camera loaded.",
                    "source_type": "USB_CAMERA",
                    "camera_index": index,
                    "backend": backend_name,
                    "probe": probe,
                    "source": result,
                    "processing_mode": "LIVE_LATEST",
                }

            except Exception as exc:
                self._last_error = str(exc)
                raise RuntimeError(f"Could not load USB camera: {exc}") from exc

    def load_rtsp(
        self,
        *,
        url: str,
        username: str | None = None,
        password: str | None = None,
        probe_before_load: bool = False,
    ) -> dict[str, Any]:
        return self._load_network(
            source_kind="RTSP_STREAM",
            source_type=RTSP_SOURCE_TYPE,
            url=url,
            username=username,
            password=password,
            allowed_schemes={"rtsp", "rtsps"},
            probe_before_load=probe_before_load,
        )

    def load_http(
        self,
        *,
        url: str,
        username: str | None = None,
        password: str | None = None,
        probe_before_load: bool = False,
    ) -> dict[str, Any]:
        return self._load_network(
            source_kind="HTTP_STREAM",
            source_type=HTTP_SOURCE_TYPE,
            url=url,
            username=username,
            password=password,
            allowed_schemes={"http", "https"},
            probe_before_load=probe_before_load,
        )

    def _load_network(
        self,
        *,
        source_kind: str,
        source_type: SourceType,
        url: str,
        username: str | None,
        password: str | None,
        allowed_schemes: set[str],
        probe_before_load: bool,
    ) -> dict[str, Any]:
        with self._lock:
            validated = validate_live_url(url, allowed_schemes=allowed_schemes)
            authenticated = build_authenticated_url(
                validated,
                username=username,
                password=password,
            )

            probe = (
                probe_capture(
                    authenticated,
                    api_preference=getattr(cv2, "CAP_FFMPEG", cv2.CAP_ANY),
                )
                if probe_before_load
                else None
            )

            try:
                result = self._load_source(source_type, authenticated)
                self._active_kind = source_kind
                self._active_value = authenticated
                self._masked_value = mask_live_url(authenticated)
                self._last_probe = probe
                self._last_loaded_at = time.time()
                self._last_error = None

                return {
                    "success": True,
                    "message": f"{source_kind} loaded.",
                    "source_type": source_kind,
                    "source_uri_masked": self._masked_value,
                    "probe": probe,
                    "source": result,
                    "processing_mode": "LIVE_LATEST",
                }

            except Exception as exc:
                self._last_error = str(exc)
                raise RuntimeError(f"Could not load {source_kind}: {exc}") from exc

    def probe_usb(self, *, camera_index: int, backend: str = "AUTO") -> dict[str, Any]:
        backend_name = str(backend or "AUTO").strip().upper()
        if backend_name not in self.BACKEND_MAP:
            raise ValueError("Unsupported camera backend.")

        return probe_capture(
            validate_usb_index(camera_index),
            api_preference=self.BACKEND_MAP[backend_name],
        )

    def probe_network(
        self,
        *,
        url: str,
        username: str | None = None,
        password: str | None = None,
    ) -> dict[str, Any]:
        authenticated = build_authenticated_url(
            validate_live_url(url),
            username=username,
            password=password,
        )

        result = probe_capture(
            authenticated,
            api_preference=getattr(cv2, "CAP_FFMPEG", cv2.CAP_ANY),
        )
        result["source_uri_masked"] = mask_live_url(authenticated)
        return result

    def set_reconnect_policy(self, policy: ReconnectPolicy) -> dict[str, Any]:
        with self._lock:
            self._reconnect_policy = policy.normalized()
            return {
                "success": True,
                "reconnect_policy": asdict(self._reconnect_policy),
            }

    def reconnect(self) -> dict[str, Any]:
        with self._lock:
            kind = self._active_kind
            value = self._active_value
            backend = self._usb_backend_name
            policy = self._reconnect_policy.normalized()

        if not policy.enabled:
            raise RuntimeError("Automatic reconnection is disabled.")
        if kind is None or value is None:
            raise RuntimeError("No live source is available for reconnection.")

        attempt = 0
        delay = policy.initial_delay_seconds
        last_error: str | None = None

        while True:
            attempt += 1

            if policy.maximum_attempts > 0 and attempt > policy.maximum_attempts:
                raise RuntimeError(
                    f"Reconnect attempts exhausted. Last error: {last_error}"
                )

            try:
                if kind == "USB_CAMERA":
                    result = self.load_usb(
                        camera_index=int(value),
                        backend=backend,
                        probe_before_load=False,
                    )
                elif kind == "RTSP_STREAM":
                    result = self.load_rtsp(
                        url=str(value),
                        probe_before_load=False,
                    )
                else:
                    result = self.load_http(
                        url=str(value),
                        probe_before_load=False,
                    )

                result["reconnect_attempt"] = attempt
                return result

            except Exception as exc:
                last_error = str(exc)
                time.sleep(delay)
                delay = min(
                    policy.maximum_delay_seconds,
                    delay * policy.backoff_multiplier,
                )

    def status(self) -> dict[str, Any]:
        with self._lock:
            service_status = (
                self._service.status()
                if hasattr(self._service, "status")
                else {}
            )

            return {
                "active_source_type": self._active_kind,
                "active_source_masked": self._masked_value,
                "usb_camera_index": (
                    self._active_value
                    if self._active_kind == "USB_CAMERA"
                    else None
                ),
                "usb_backend": self._usb_backend_name,
                "processing_mode": (
                    "LIVE_LATEST"
                    if self._active_kind is not None
                    else None
                ),
                "last_probe": self._last_probe,
                "last_loaded_at": self._last_loaded_at,
                "last_error": self._last_error,
                "reconnect_policy": asdict(self._reconnect_policy),
                "platform": platform.system(),
                "source_service": service_status,
            }


live_source_manager = LiveSourceManager()