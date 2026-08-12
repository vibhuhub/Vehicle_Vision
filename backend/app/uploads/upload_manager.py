from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO

from app.core.config import settings
from app.schemas.source import SourceType
from app.uploads.validators import (
    DEFAULT_MAX_UPLOAD_BYTES,
    file_sha256,
    inspect_video,
    sanitize_filename,
    stream_to_file,
    validate_video_extension,
)


class UploadManager:
    """
    Manages uploaded recorded-video files.

    Features:
    - validated streaming uploads
    - duplicate detection by SHA-256
    - video metadata extraction
    - listing, lookup, rename and delete
    - loading an upload through SourceService
    """

    METADATA_FILENAME = (
        ".upload_index.json"
    )

    def __init__(
        self,
        *,
        upload_directory: (
            str | Path | None
        ) = None,
        maximum_upload_bytes: int = (
            DEFAULT_MAX_UPLOAD_BYTES
        ),
    ) -> None:
        self.upload_directory = (
            Path(upload_directory)
            if upload_directory
            is not None
            else (
                Path(
                    settings
                    .absolute_input_directory
                )
                / "uploads"
            )
        ).expanduser().resolve()

        self.maximum_upload_bytes = max(
            1,
            int(
                maximum_upload_bytes
            ),
        )

        self.upload_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._metadata_path = (
            self.upload_directory
            / self.METADATA_FILENAME
        )

        self._last_error: str | None = (
            None
        )

    def initialize(
        self,
    ) -> dict[str, Any]:
        self.upload_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not self._metadata_path.exists():
            self._write_index({})

        self._synchronize_index()

        return self.status()

    def _read_index(
        self,
    ) -> dict[str, dict[str, Any]]:
        if not self._metadata_path.exists():
            return {}

        try:
            value = json.loads(
                self._metadata_path.read_text(
                    encoding="utf-8"
                )
            )

            return (
                value
                if isinstance(
                    value,
                    dict,
                )
                else {}
            )

        except Exception:
            return {}

    def _write_index(
        self,
        value: dict[str, Any],
    ) -> None:
        temporary = (
            self._metadata_path
            .with_suffix(".tmp")
        )

        temporary.write_text(
            json.dumps(
                value,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

        temporary.replace(
            self._metadata_path
        )

    def _resolve_filename(
        self,
        filename: str,
        *,
        must_exist: bool = True,
    ) -> Path:
        safe_name = Path(
            filename
        ).name

        candidate = (
            self.upload_directory
            / safe_name
        ).resolve()

        if (
            candidate.parent
            != self.upload_directory
        ):
            raise ValueError(
                "Invalid upload filename."
            )

        if (
            must_exist
            and not candidate.is_file()
        ):
            raise FileNotFoundError(
                safe_name
            )

        return candidate

    def _metadata_for_file(
        self,
        path: Path,
        *,
        original_filename: (
            str | None
        ) = None,
        uploaded_at: (
            float | None
        ) = None,
    ) -> dict[str, Any]:
        metadata = inspect_video(
            path
        )

        stat = path.stat()

        metadata.update(
            {
                "filename": path.name,
                "original_filename": (
                    original_filename
                    or path.name
                ),
                "path": str(path),
                "size_bytes": (
                    stat.st_size
                ),
                "size_mb": round(
                    stat.st_size
                    / (1024 * 1024),
                    3,
                ),
                "sha256": file_sha256(
                    path
                ),
                "uploaded_at": (
                    uploaded_at
                    or stat.st_mtime
                ),
                "modified_at": (
                    stat.st_mtime
                ),
                "processing_mode": (
                    "RECORDED_SEQUENTIAL"
                ),
            }
        )

        return metadata

    def _synchronize_index(
        self,
    ) -> None:
        index = self._read_index()
        synchronized: dict[
            str,
            dict[str, Any],
        ] = {}

        for path in (
            self.upload_directory
            .iterdir()
        ):
            if (
                not path.is_file()
                or path.name
                == self.METADATA_FILENAME
                or path.suffix.lower()
                == ".part"
            ):
                continue

            try:
                validate_video_extension(
                    path.name
                )

                previous = index.get(
                    path.name,
                    {},
                )

                synchronized[
                    path.name
                ] = (
                    self._metadata_for_file(
                        path,
                        original_filename=(
                            previous.get(
                                "original_filename"
                            )
                        ),
                        uploaded_at=(
                            previous.get(
                                "uploaded_at"
                            )
                        ),
                    )
                )

            except Exception:
                continue

        self._write_index(
            synchronized
        )

    def _find_duplicate(
        self,
        sha256_value: str,
    ) -> dict[str, Any] | None:
        for metadata in (
            self._read_index()
            .values()
        ):
            if (
                metadata.get(
                    "sha256"
                )
                == sha256_value
            ):
                return metadata

        return None

    def save_upload(
        self,
        file_object: BinaryIO,
        original_filename: str,
        *,
        reject_duplicates: bool = True,
    ) -> dict[str, Any]:
        validate_video_extension(
            original_filename
        )

        safe_original = (
            sanitize_filename(
                original_filename
            )
        )

        stored_filename = (
            f"{uuid.uuid4().hex[:12]}_"
            f"{safe_original}"
        )

        destination = (
            self.upload_directory
            / stored_filename
        )

        temporary = (
            destination
            .with_suffix(
                destination.suffix
                + ".part"
            )
        )

        try:
            stream_to_file(
                file_object,
                temporary,
                maximum_bytes=(
                    self.maximum_upload_bytes
                ),
            )

            uploaded_hash = (
                file_sha256(
                    temporary
                )
            )

            duplicate = (
                self._find_duplicate(
                    uploaded_hash
                )
            )

            if (
                reject_duplicates
                and duplicate
                is not None
            ):
                temporary.unlink(
                    missing_ok=True
                )

                return {
                    "success": True,
                    "duplicate": True,
                    "upload": duplicate,
                }

            temporary.replace(
                destination
            )

            metadata = (
                self._metadata_for_file(
                    destination,
                    original_filename=(
                        original_filename
                    ),
                    uploaded_at=time.time(),
                )
            )

            index = self._read_index()

            index[
                destination.name
            ] = metadata

            self._write_index(
                index
            )

            self._last_error = None

            return {
                "success": True,
                "duplicate": False,
                "upload": metadata,
            }

        except Exception as exc:
            temporary.unlink(
                missing_ok=True
            )

            destination.unlink(
                missing_ok=True
            )

            self._last_error = str(exc)

            raise RuntimeError(
                "Could not save uploaded "
                f"video: {exc}"
            ) from exc

    def list_uploads(
        self,
    ) -> list[dict[str, Any]]:
        self._synchronize_index()

        return sorted(
            self._read_index().values(),
            key=lambda item: float(
                item.get(
                    "uploaded_at",
                    0.0,
                )
            ),
            reverse=True,
        )

    def get_upload(
        self,
        filename: str,
    ) -> dict[str, Any]:
        path = self._resolve_filename(
            filename
        )

        index = self._read_index()

        metadata = index.get(
            path.name
        )

        if metadata is None:
            metadata = (
                self._metadata_for_file(
                    path
                )
            )

            index[path.name] = (
                metadata
            )

            self._write_index(
                index
            )

        return metadata

    def delete_upload(
        self,
        filename: str,
    ) -> dict[str, Any]:
        path = self._resolve_filename(
            filename
        )

        metadata = self.get_upload(
            path.name
        )

        path.unlink()

        index = self._read_index()
        index.pop(
            path.name,
            None,
        )

        self._write_index(
            index
        )

        return {
            "success": True,
            "deleted": metadata,
        }

    def rename_upload(
        self,
        filename: str,
        new_filename: str,
    ) -> dict[str, Any]:
        source = self._resolve_filename(
            filename
        )

        validate_video_extension(
            new_filename
        )

        destination = (
            self._resolve_filename(
                sanitize_filename(
                    new_filename
                ),
                must_exist=False,
            )
        )

        if destination.exists():
            raise FileExistsError(
                destination.name
            )

        source.rename(
            destination
        )

        old_metadata = self.get_upload(
            destination.name
        ) if False else None

        index = self._read_index()
        previous = index.pop(
            source.name,
            {},
        )

        metadata = (
            self._metadata_for_file(
                destination,
                original_filename=(
                    previous.get(
                        "original_filename"
                    )
                    or new_filename
                ),
                uploaded_at=(
                    previous.get(
                        "uploaded_at"
                    )
                ),
            )
        )

        index[
            destination.name
        ] = metadata

        self._write_index(
            index
        )

        return {
            "success": True,
            "upload": metadata,
        }

    def load_into_source(
        self,
        filename: str,
        *,
        source_service: Any,
    ) -> dict[str, Any]:
        """
        Load an uploaded video into the existing SourceService.

        The adapter supports the common SourceService APIs already used
        throughout VehicleVision.
        """

        path = self._resolve_filename(
            filename
        )

        result: Any

        if hasattr(
            source_service,
            "load",
        ):
            result = source_service.load(
                SourceType.VIDEO_FILE,
                str(path),
            )

        elif hasattr(
            source_service,
            "load_source",
        ):
            result = (
                source_service
                .load_source(
                    source_type=(
                        SourceType
                        .VIDEO_FILE
                    ),
                    source_value=(
                        str(path)
                    ),
                )
            )

        elif hasattr(
            source_service,
            "load_video",
        ):
            result = (
                source_service
                .load_video(
                    str(path)
                )
            )

        else:
            raise RuntimeError(
                "SourceService does not "
                "expose a supported load "
                "method."
            )

        return {
            "success": True,
            "message": (
                "Uploaded video loaded "
                "as the active source."
            ),
            "upload": self.get_upload(
                path.name
            ),
            "source": result,
            "processing_mode": (
                "RECORDED_SEQUENTIAL"
            ),
        }

    def status(
        self,
    ) -> dict[str, Any]:
        uploads = self.list_uploads()

        return {
            "initialized": (
                self.upload_directory
                .exists()
            ),
            "upload_directory": str(
                self.upload_directory
            ),
            "maximum_upload_bytes": (
                self.maximum_upload_bytes
            ),
            "total_uploads": len(
                uploads
            ),
            "total_size_bytes": sum(
                int(
                    item.get(
                        "size_bytes",
                        0,
                    )
                )
                for item in uploads
            ),
            "last_error": (
                self._last_error
            ),
        }


upload_manager = UploadManager()
