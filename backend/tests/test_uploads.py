from __future__ import annotations

import shutil
import tempfile
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np

from app.uploads.upload_manager import (
    UploadManager,
)


class FakeSourceService:
    def __init__(self) -> None:
        self.loaded = None

    def load(
        self,
        source_type,
        source_value,
    ):
        self.loaded = {
            "source_type": str(
                source_type
            ),
            "source_value": (
                source_value
            ),
        }

        return {
            "loaded": True,
            **self.loaded,
        }


def create_test_video(
    path: Path,
) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(
            *"mp4v"
        ),
        10.0,
        (
            320,
            240,
        ),
    )

    if not writer.isOpened():
        raise RuntimeError(
            "Could not create test video."
        )

    for index in range(20):
        frame = np.full(
            (
                240,
                320,
                3,
            ),
            index * 10,
            dtype=np.uint8,
        )

        writer.write(
            frame
        )

    writer.release()


def main() -> None:
    temporary_root = Path(
        tempfile.mkdtemp(
            prefix=(
                "vehiclevision_upload_test_"
            )
        )
    )

    try:
        source_video = (
            temporary_root
            / "source.mp4"
        )

        upload_directory = (
            temporary_root
            / "uploads"
        )

        create_test_video(
            source_video
        )

        manager = UploadManager(
            upload_directory=(
                upload_directory
            ),
            maximum_upload_bytes=(
                100 * 1024 * 1024
            ),
        )

        manager.initialize()

        with source_video.open(
            "rb"
        ) as handle:
            first = manager.save_upload(
                handle,
                "test vehicle.mp4",
            )

        assert first["success"] is True
        assert (
            first["duplicate"]
            is False
        )

        stored_name = (
            first["upload"][
                "filename"
            ]
        )

        assert (
            upload_directory
            / stored_name
        ).is_file()

        with source_video.open(
            "rb"
        ) as handle:
            duplicate = (
                manager.save_upload(
                    handle,
                    "same.mp4",
                )
            )

        assert (
            duplicate["duplicate"]
            is True
        )

        uploads = (
            manager.list_uploads()
        )

        assert len(uploads) == 1

        renamed = (
            manager.rename_upload(
                stored_name,
                "renamed_video.mp4",
            )
        )

        renamed_name = (
            renamed["upload"][
                "filename"
            ]
        )

        assert renamed_name == (
            "renamed_video.mp4"
        )

        fake_source = (
            FakeSourceService()
        )

        loaded = (
            manager.load_into_source(
                renamed_name,
                source_service=(
                    fake_source
                ),
            )
        )

        assert loaded["success"] is True
        assert (
            loaded[
                "processing_mode"
            ]
            == "RECORDED_SEQUENTIAL"
        )

        assert (
            fake_source.loaded
            is not None
        )

        deleted = (
            manager.delete_upload(
                renamed_name
            )
        )

        assert deleted["success"] is True
        assert manager.list_uploads() == []

        print(
            "Upload manager test passed."
        )

    finally:
        shutil.rmtree(
            temporary_root,
            ignore_errors=True,
        )


if __name__ == "__main__":
    main()
