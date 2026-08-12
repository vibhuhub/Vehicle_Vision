from __future__ import annotations

from typing import Any

from fastapi import (
    APIRouter,
    HTTPException,
    Query,
    status,
)
from fastapi.responses import (
    FileResponse,
)

from app.logging_manager.manager import (
    logging_manager,
)
from app.schemas.logging import (
    LoggingLevelRequest,
    LoggingSettingsRequest,
)


router = APIRouter(
    prefix="/api/logs",
    tags=["logs"],
)


@router.get("/status")
def logging_status() -> dict[
    str,
    Any,
]:
    return {
        "success": True,
        "status": (
            logging_manager.status()
        ),
    }


@router.get("")
def list_log_files() -> dict[
    str,
    Any,
]:
    files = (
        logging_manager
        .list_log_files()
    )

    return {
        "success": True,
        "total": len(files),
        "files": files,
    }


@router.get("/{filename}/tail")
def tail_log_file(
    filename: str,
    lines: int = Query(
        default=200,
        ge=1,
        le=5000,
    ),
) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "filename": filename,
            "lines": (
                logging_manager
                .tail(
                    filename,
                    lines=lines,
                )
            ),
        }

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail="Log file not found.",
        ) from exc


@router.get("/{filename}/download")
def download_log_file(
    filename: str,
) -> FileResponse:
    try:
        path = (
            logging_manager
            .resolve_log_file(
                filename
            )
        )

        return FileResponse(
            path=path,
            media_type=(
                "application/json"
                if path.suffix.lower()
                == ".jsonl"
                else "text/plain"
            ),
            filename=path.name,
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail="Log file not found.",
        ) from exc


@router.delete("/{filename}")
def clear_log_file(
    filename: str,
) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "result": (
                logging_manager
                .clear_log_file(
                    filename
                )
            ),
        }

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail="Log file not found.",
        ) from exc


@router.put("/settings/global")
def update_logging_settings(
    request: LoggingSettingsRequest,
) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "status": (
                logging_manager
                .configure(
                    level=request.level,
                    maximum_file_bytes=(
                        request
                        .maximum_file_bytes
                    ),
                    backup_count=(
                        request
                        .backup_count
                    ),
                    console_enabled=(
                        request
                        .console_enabled
                    ),
                    json_enabled=(
                        request
                        .json_enabled
                    ),
                )
            ),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail=str(exc),
        ) from exc


@router.put("/settings/level")
def update_logger_level(
    request: LoggingLevelRequest,
) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "result": (
                logging_manager
                .set_logger_level(
                    request.logger_name,
                    request.level,
                )
            ),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail=str(exc),
        ) from exc
