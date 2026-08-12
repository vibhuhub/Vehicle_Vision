from __future__ import annotations

from typing import Any

from app.schemas.source import SourceType
from app.source.manager import source_manager


class MediaSourceService:
    """
    Thin application-service layer around SourceManager.

    FastAPI endpoints use this service instead of directly controlling:
    - OpenCV VideoCapture
    - FrameReader
    - LatestFrameBuffer

    This keeps API code separated from source-management internals.
    """

    def initialize(self) -> None:
        source_manager.initialize()

    def load(
        self,
        source_type: SourceType,
        source: str,
    ) -> dict[str, Any]:
        return source_manager.load(
            source_type=source_type,
            source=source,
        )

    def start(self) -> dict[str, Any]:
        return source_manager.start()

    def pause(self) -> dict[str, Any]:
        return source_manager.pause()

    def resume(self) -> dict[str, Any]:
        return source_manager.resume()

    def stop(self) -> dict[str, Any]:
        return source_manager.stop()

    def close(self) -> dict[str, Any]:
        return source_manager.close()

    def reconnect(self) -> dict[str, Any]:
        return source_manager.reconnect()

    def get_status(self) -> dict[str, Any]:
        return source_manager.status()

    def get_latest_frame(
        self,
        *,
        copy_frame: bool = True,
    ):
        return source_manager.get_latest_frame(
            copy_frame=copy_frame,
        )

    def wait_for_frame(
        self,
        *,
        after_frame_id: int | None = None,
        timeout: float | None = None,
        copy_frame: bool = True,
    ):
        return source_manager.wait_for_frame(
            after_frame_id=after_frame_id,
            timeout=timeout,
            copy_frame=copy_frame,
        )

    def shutdown(self) -> None:
        source_manager.shutdown()


source_service = MediaSourceService()