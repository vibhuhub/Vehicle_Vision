from __future__ import annotations

import re
from urllib.parse import quote, unquote, urlparse, urlunparse


SUPPORTED_LIVE_SCHEMES = {"rtsp", "rtsps", "http", "https"}


def validate_usb_index(camera_index: int) -> int:
    value = int(camera_index)
    if value < 0 or value > 32:
        raise ValueError("USB camera index must be between 0 and 32.")
    return value


def validate_live_url(
    url: str,
    *,
    allowed_schemes: set[str] | None = None,
) -> str:
    value = str(url or "").strip()
    if not value:
        raise ValueError("Live source URL cannot be empty.")

    parsed = urlparse(value)
    schemes = allowed_schemes or SUPPORTED_LIVE_SCHEMES

    if parsed.scheme.lower() not in schemes:
        raise ValueError(f"Unsupported URL scheme. Allowed: {sorted(schemes)}")
    if not parsed.hostname:
        raise ValueError("Live source URL must contain a hostname or IP address.")
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ValueError("URL port must be between 1 and 65535.")

    return value


def build_authenticated_url(
    url: str,
    *,
    username: str | None = None,
    password: str | None = None,
) -> str:
    validated = validate_live_url(url)
    parsed = urlparse(validated)

    if not username:
        return validated

    hostname = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port is not None else ""
    netloc = (
        f"{quote(str(username), safe='')}:"
        f"{quote(str(password or ''), safe='')}@"
        f"{hostname}{port}"
    )

    return urlunparse(
        (
            parsed.scheme,
            netloc,
            parsed.path,
            parsed.params,
            parsed.query,
            parsed.fragment,
        )
    )


def mask_live_url(url: str | None) -> str | None:
    if not url:
        return None

    try:
        parsed = urlparse(str(url))
        if not parsed.hostname:
            return str(url)

        hostname = parsed.hostname
        port = f":{parsed.port}" if parsed.port is not None else ""

        netloc = (
            f"{unquote(parsed.username)}:***@{hostname}{port}"
            if parsed.username
            else f"{hostname}{port}"
        )

        return urlunparse(
            (
                parsed.scheme,
                netloc,
                parsed.path,
                parsed.params,
                parsed.query,
                parsed.fragment,
            )
        )
    except Exception:
        return "***"


def normalize_source_kind(value: str) -> str:
    normalized = re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        str(value or ""),
    ).strip("_").upper()

    aliases = {
        "USB": "USB_CAMERA",
        "CAMERA": "USB_CAMERA",
        "WEBCAM": "USB_CAMERA",
        "USB_CAMERA": "USB_CAMERA",
        "RTSP": "RTSP_STREAM",
        "RTSP_CAMERA": "RTSP_STREAM",
        "RTSP_STREAM": "RTSP_STREAM",
        "HTTP": "HTTP_STREAM",
        "HTTPS": "HTTP_STREAM",
        "HTTP_CAMERA": "HTTP_STREAM",
        "MJPEG": "HTTP_STREAM",
        "MJPEG_STREAM": "HTTP_STREAM",
        "HTTP_STREAM": "HTTP_STREAM",
    }

    if normalized not in aliases:
        raise ValueError(
            "Unsupported live source type. Use USB_CAMERA, RTSP_STREAM, or HTTP_STREAM."
        )

    return aliases[normalized]
