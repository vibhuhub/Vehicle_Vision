from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import BinaryIO

import cv2


ALLOWED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".m4v",
    ".webm",
}

DEFAULT_MAX_UPLOAD_BYTES = (
    10
    * 1024
    * 1024
    * 1024
)


def sanitize_filename(
    filename: str,
) -> str:
    original = Path(
        filename or "video.mp4"
    )

    suffix = original.suffix.lower()

    stem = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        original.stem,
    ).strip("._-")

    if not stem:
        stem = "video"

    return f"{stem}{suffix}"


def validate_video_extension(
    filename: str,
) -> str:
    suffix = Path(
        filename
    ).suffix.lower()

    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(
            sorted(
                ALLOWED_VIDEO_EXTENSIONS
            )
        )

        raise ValueError(
            f"Unsupported video extension "
            f"{suffix!r}. Allowed: {allowed}."
        )

    return suffix


def stream_to_file(
    source: BinaryIO,
    destination: Path,
    *,
    maximum_bytes: int,
) -> int:
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    total_bytes = 0

    with destination.open("wb") as output:
        while True:
            chunk = source.read(
                1024 * 1024
            )

            if not chunk:
                break

            total_bytes += len(chunk)

            if total_bytes > maximum_bytes:
                raise ValueError(
                    "Uploaded file exceeds the "
                    f"{maximum_bytes} byte limit."
                )

            output.write(chunk)

    return total_bytes


def inspect_video(
    path: str | Path,
) -> dict:
    video_path = Path(
        path
    ).resolve()

    if not video_path.is_file():
        raise FileNotFoundError(
            video_path
        )

    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():
        capture.release()

        raise ValueError(
            "File is not a readable video."
        )

    width = int(
        capture.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        capture.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    fps = float(
        capture.get(
            cv2.CAP_PROP_FPS
        )
        or 0.0
    )

    total_frames = int(
        capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
        or 0
    )

    fourcc_value = int(
        capture.get(
            cv2.CAP_PROP_FOURCC
        )
        or 0
    )

    capture.release()

    codec = "".join(
        chr(
            (
                fourcc_value
                >> (8 * index)
            )
            & 0xFF
        )
        for index in range(4)
    ).strip("\x00")

    duration_seconds = (
        total_frames / fps
        if fps > 0
        and total_frames > 0
        else 0.0
    )

    return {
        "width": width,
        "height": height,
        "fps": round(
            fps,
            3,
        ),
        "total_frames": (
            total_frames
        ),
        "duration_seconds": round(
            duration_seconds,
            3,
        ),
        "codec": codec,
    }


def file_sha256(
    path: str | Path,
) -> str:
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()
