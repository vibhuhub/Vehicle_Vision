from enum import Enum

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    VIDEO_FILE = "video_file"
    USB_CAMERA = "usb_camera"
    RTSP = "rtsp"
    HTTP_STREAM = "http_stream"


class SourceLoadRequest(BaseModel):
    source_type: SourceType = SourceType.VIDEO_FILE
    source: str = Field(
        ...,
        min_length=1,
        description=(
            "Local video path, camera index, RTSP URL, "
            "or HTTP stream URL."
        ),
    )


class SourceInfoResponse(BaseModel):
    source_type: SourceType | None = None
    source_name: str | None = None
    source_uri_masked: str | None = None

    loaded: bool = False
    connected: bool = False
    live: bool = False

    width: int = 0
    height: int = 0
    fps: float = 0.0
    total_frames: int = 0
    current_frame: int = 0
    duration_seconds: float = 0.0

    playing: bool = False
    paused: bool = False
    finished: bool = False

    reconnect_attempts: int = 0
    status_message: str = "No source loaded"


class SourceActionResponse(BaseModel):
    success: bool
    message: str
    source: SourceInfoResponse