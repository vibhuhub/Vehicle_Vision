from __future__ import annotations

from enum import Enum
from typing import Any


class ProcessingMode(str, Enum):
    """
    Frame-processing strategy used by RecognitionService.

    LIVE_LATEST:
        Used for USB cameras and live CCTV streams. Recognition always
        consumes the newest available frame so the dashboard remains
        close to real time. Older frames may be skipped when inference
        is slower than the source FPS.

    RECORDED_SEQUENTIAL:
        Used for uploaded or existing recorded-video files. Frames are
        processed in sequence without intentional skipping, which
        preserves tracking continuity and multi-frame OCR consensus.
    """

    LIVE_LATEST = "LIVE_LATEST"
    RECORDED_SEQUENTIAL = "RECORDED_SEQUENTIAL"


# Convenient module-level aliases.
LIVE_LATEST = ProcessingMode.LIVE_LATEST
RECORDED_SEQUENTIAL = ProcessingMode.RECORDED_SEQUENTIAL


# Source names are normalized before comparison, so this remains
# compatible with string values and most Enum-based SourceType classes.
_LIVE_SOURCE_TYPES = frozenset(
    {
        "USB_CAMERA",
        "CAMERA",
        "WEBCAM",
        "RTSP",
        "RTSP_STREAM",
        "HTTP",
        "HTTP_STREAM",
        "HTTPS",
        "MJPEG",
        "MJPEG_STREAM",
        "CCTV",
        "IP_CAMERA",
        "LIVE",
    }
)

_RECORDED_SOURCE_TYPES = frozenset(
    {
        "VIDEO",
        "VIDEO_FILE",
        "RECORDED_VIDEO",
        "RECORDED_VIDEO_FILE",
        "UPLOADED_VIDEO",
        "UPLOAD",
        "FILE",
        "LOCAL_FILE",
    }
)


def normalize_source_type(
    source_type: Any,
) -> str:
    """
    Convert a SourceType enum or string into a comparable uppercase name.

    Examples:
        SourceType.VIDEO_FILE -> "VIDEO_FILE"
        "rtsp_stream"         -> "RTSP_STREAM"
        "video-file"          -> "VIDEO_FILE"
    """

    if source_type is None:
        return ""

    # Enum members commonly expose .value and .name.
    value = getattr(
        source_type,
        "value",
        source_type,
    )

    text = str(value).strip()

    # Handle strings such as "SourceType.VIDEO_FILE".
    if "." in text:
        text = text.rsplit(
            ".",
            1,
        )[-1]

    return (
        text
        .replace("-", "_")
        .replace(" ", "_")
        .upper()
    )


def processing_mode_for_source(
    source_type: Any,
    *,
    default: ProcessingMode = ProcessingMode.LIVE_LATEST,
) -> ProcessingMode:
    """
    Automatically choose the correct processing mode for a source.

    Recorded files use sequential processing.
    USB, RTSP, HTTP and other live streams use latest-frame processing.
    """

    normalized = normalize_source_type(
        source_type
    )

    if normalized in _RECORDED_SOURCE_TYPES:
        return (
            ProcessingMode
            .RECORDED_SEQUENTIAL
        )

    if normalized in _LIVE_SOURCE_TYPES:
        return ProcessingMode.LIVE_LATEST

    return ProcessingMode(default)


def is_live_processing_mode(
    mode: ProcessingMode | str,
) -> bool:
    """
    Return True when the mode is LIVE_LATEST.
    """

    return coerce_processing_mode(
        mode
    ) is ProcessingMode.LIVE_LATEST


def is_sequential_processing_mode(
    mode: ProcessingMode | str,
) -> bool:
    """
    Return True when the mode is RECORDED_SEQUENTIAL.
    """

    return coerce_processing_mode(
        mode
    ) is ProcessingMode.RECORDED_SEQUENTIAL


def coerce_processing_mode(
    mode: ProcessingMode | str,
) -> ProcessingMode:
    """
    Convert a ProcessingMode or string into a valid ProcessingMode.

    Accepted examples:
        ProcessingMode.LIVE_LATEST
        "LIVE_LATEST"
        "live-latest"
        "recorded_sequential"
    """

    if isinstance(
        mode,
        ProcessingMode,
    ):
        return mode

    normalized = normalize_source_type(
        mode
    )

    try:
        return ProcessingMode(
            normalized
        )

    except ValueError as exc:
        supported = ", ".join(
            item.value
            for item in ProcessingMode
        )

        raise ValueError(
            "Unsupported processing mode "
            f"{mode!r}. Supported values: "
            f"{supported}."
        ) from exc


def processing_mode_description(
    mode: ProcessingMode | str,
) -> str:
    """
    Return a frontend-friendly explanation of the selected mode.
    """

    resolved = coerce_processing_mode(
        mode
    )

    if (
        resolved
        is ProcessingMode.LIVE_LATEST
    ):
        return (
            "Processes the newest available frame for low-latency "
            "USB, RTSP, HTTP and live CCTV monitoring."
        )

    return (
        "Processes recorded-video frames sequentially without "
        "intentional skipping for reliable tracking and OCR consensus."
    )


def processing_mode_options() -> list[dict[str, Any]]:
    """
    Return JSON-safe mode metadata for a settings or source API.
    """

    return [
        {
            "value": (
                ProcessingMode
                .LIVE_LATEST
                .value
            ),
            "label": "Live — latest frame",
            "description": (
                processing_mode_description(
                    ProcessingMode
                    .LIVE_LATEST
                )
            ),
            "recommended_sources": [
                "USB camera",
                "RTSP CCTV",
                "HTTP/MJPEG CCTV",
            ],
        },
        {
            "value": (
                ProcessingMode
                .RECORDED_SEQUENTIAL
                .value
            ),
            "label": "Recorded — sequential",
            "description": (
                processing_mode_description(
                    ProcessingMode
                    .RECORDED_SEQUENTIAL
                )
            ),
            "recommended_sources": [
                "Uploaded video",
                "Existing video file",
            ],
        },
    ]
