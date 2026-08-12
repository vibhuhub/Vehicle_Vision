from __future__ import annotations

from typing import Any

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    Query,
    UploadFile,
    status,
)

from app.schemas.uploads import (
    LoadUploadedVideoRequest,
    RenameUploadedVideoRequest,
)
from app.services.source_service import (
    source_service,
)
from app.uploads.upload_manager import (
    upload_manager,
)


router = APIRouter(
    prefix="/api/uploads",
    tags=["uploads"],
)


@router.get(
    "/status",
)
def upload_status() -> dict[str, Any]:
    return {
        "success": True,
        "status": (
            upload_manager.status()
        ),
    }


@router.post(
    "/video",
    status_code=(
        status.HTTP_201_CREATED
    ),
)
def upload_video(
    file: UploadFile = File(...),
    reject_duplicates: bool = Query(
        default=True,
    ),
) -> dict[str, Any]:
    try:
        return (
            upload_manager.save_upload(
                file.file,
                file.filename
                or "video.mp4",
                reject_duplicates=(
                    reject_duplicates
                ),
            )
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail=str(exc),
        ) from exc


@router.get("")
def list_uploads() -> dict[str, Any]:
    uploads = (
        upload_manager
        .list_uploads()
    )

    return {
        "success": True,
        "total": len(uploads),
        "uploads": uploads,
    }


@router.get(
    "/{filename}",
)
def get_upload(
    filename: str,
) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "upload": (
                upload_manager
                .get_upload(filename)
            ),
        }

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=(
                "Uploaded video not found."
            ),
        ) from exc


@router.post(
    "/load",
)
def load_uploaded_video(
    request: (
        LoadUploadedVideoRequest
    ),
) -> dict[str, Any]:
    try:
        return (
            upload_manager
            .load_into_source(
                request.filename,
                source_service=(
                    source_service
                ),
            )
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=(
                "Uploaded video not found."
            ),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_409_CONFLICT
            ),
            detail=str(exc),
        ) from exc


@router.post(
    "/rename",
)
def rename_uploaded_video(
    request: (
        RenameUploadedVideoRequest
    ),
) -> dict[str, Any]:
    try:
        return (
            upload_manager
            .rename_upload(
                request.filename,
                request.new_filename,
            )
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=(
                "Uploaded video not found."
            ),
        ) from exc

    except (
        ValueError,
        FileExistsError,
    ) as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail=str(exc),
        ) from exc


@router.delete(
    "/{filename}",
)
def delete_upload(
    filename: str,
) -> dict[str, Any]:
    try:
        return (
            upload_manager
            .delete_upload(filename)
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=(
                "Uploaded video not found."
            ),
        ) from exc
