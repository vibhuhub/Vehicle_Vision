from __future__ import annotations

import hashlib
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO

import cv2

from app.core.config import settings


class UploadService:
    ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
    DEFAULT_MAX_SIZE_BYTES = 10 * 1024 * 1024 * 1024

    def __init__(self, upload_directory: str | Path | None = None) -> None:
        base_input = Path(settings.absolute_input_directory)
        self.upload_directory = (
            Path(upload_directory)
            if upload_directory is not None
            else base_input / "uploads"
        ).resolve()
        self.upload_directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_name(name: str) -> str:
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._")
        suffix = Path(name).suffix.lower()
        return f"{stem or 'video'}{suffix}"

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _validate_extension(self, filename: str) -> str:
        suffix = Path(filename).suffix.lower()
        if suffix not in self.ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported video extension {suffix!r}. "
                f"Allowed: {sorted(self.ALLOWED_EXTENSIONS)}"
            )
        return suffix

    def inspect_video(self, path: str | Path) -> dict[str, Any]:
        resolved = Path(path).resolve()
        capture = cv2.VideoCapture(str(resolved))
        if not capture.isOpened():
            capture.release()
            raise ValueError("Uploaded file is not a readable video.")

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC) or 0)
        capture.release()

        codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
        duration = total_frames / fps if fps > 0 and total_frames > 0 else 0.0

        return {
            "filename": resolved.name,
            "path": str(resolved),
            "size_bytes": resolved.stat().st_size,
            "size_mb": round(resolved.stat().st_size / (1024 * 1024), 3),
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "total_frames": total_frames,
            "duration_seconds": round(duration, 3),
            "codec": codec,
            "sha256": self._sha256(resolved),
            "modified_at": resolved.stat().st_mtime,
        }

    def save_upload(
        self,
        file_object: BinaryIO,
        original_filename: str,
        *,
        max_size_bytes: int | None = None,
    ) -> dict[str, Any]:
        suffix = self._validate_extension(original_filename)
        limit = max_size_bytes or self.DEFAULT_MAX_SIZE_BYTES
        safe_original = self._safe_name(original_filename)
        final_name = f"{uuid.uuid4().hex[:12]}_{safe_original}"
        destination = self.upload_directory / final_name
        temporary = destination.with_suffix(destination.suffix + ".part")

        total = 0
        try:
            with temporary.open("wb") as out:
                while True:
                    chunk = file_object.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > limit:
                        raise ValueError(
                            f"Upload exceeds maximum size of {limit} bytes."
                        )
                    out.write(chunk)
            temporary.replace(destination)
            metadata = self.inspect_video(destination)
            metadata["original_filename"] = original_filename
            metadata["uploaded_at"] = time.time()
            return metadata
        except Exception:
            temporary.unlink(missing_ok=True)
            destination.unlink(missing_ok=True)
            raise

    def list_uploads(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for path in sorted(
            self.upload_directory.iterdir(),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            if path.is_file() and path.suffix.lower() in self.ALLOWED_EXTENSIONS:
                try:
                    items.append(self.inspect_video(path))
                except Exception as exc:
                    items.append({
                        "filename": path.name,
                        "path": str(path),
                        "size_bytes": path.stat().st_size,
                        "invalid": True,
                        "error": str(exc),
                    })
        return items

    def get_upload(self, filename: str) -> dict[str, Any]:
        path = self.resolve_upload(filename)
        return self.inspect_video(path)

    def resolve_upload(self, filename: str) -> Path:
        candidate = (self.upload_directory / Path(filename).name).resolve()
        if candidate.parent != self.upload_directory:
            raise ValueError("Invalid upload filename.")
        if not candidate.is_file():
            raise FileNotFoundError(filename)
        return candidate

    def delete_upload(self, filename: str) -> bool:
        path = self.resolve_upload(filename)
        path.unlink()
        return True

    def rename_upload(self, filename: str, new_name: str) -> dict[str, Any]:
        source = self.resolve_upload(filename)
        self._validate_extension(new_name)
        destination = (self.upload_directory / self._safe_name(new_name)).resolve()
        if destination.parent != self.upload_directory:
            raise ValueError("Invalid destination filename.")
        if destination.exists():
            raise FileExistsError(destination.name)
        source.rename(destination)
        return self.inspect_video(destination)


upload_service = UploadService()
