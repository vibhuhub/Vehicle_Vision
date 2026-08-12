from fastapi import APIRouter, HTTPException

from app.schemas.source import (
    SourceActionResponse,
    SourceInfoResponse,
    SourceLoadRequest,
)
from app.services.source_service import source_service


router = APIRouter(
    prefix="/source",
    tags=["Media Source"],
)


@router.post(
    "/load",
    response_model=SourceActionResponse,
)
def load_source(
    request: SourceLoadRequest,
) -> SourceActionResponse:
    try:
        source = source_service.load(
            source_type=request.source_type,
            source=request.source,
        )

        return SourceActionResponse(
            success=True,
            message="Source loaded successfully.",
            source=SourceInfoResponse(**source),
        )

    except NotImplementedError as exc:
        raise HTTPException(
            status_code=501,
            detail=str(exc),
        ) from exc

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.get(
    "/info",
    response_model=SourceInfoResponse,
)
def get_source_info() -> SourceInfoResponse:
    return SourceInfoResponse(
        **source_service.get_status()
    )


@router.get(
    "/status",
    response_model=SourceInfoResponse,
)
def get_source_status() -> SourceInfoResponse:
    return SourceInfoResponse(
        **source_service.get_status()
    )


@router.post(
    "/start",
    response_model=SourceActionResponse,
)
def start_source() -> SourceActionResponse:
    try:
        source = source_service.start()

        return SourceActionResponse(
            success=True,
            message="Source started.",
            source=SourceInfoResponse(**source),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.post(
    "/pause",
    response_model=SourceActionResponse,
)
def pause_source() -> SourceActionResponse:
    try:
        source = source_service.pause()

        return SourceActionResponse(
            success=True,
            message="Source paused.",
            source=SourceInfoResponse(**source),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.post(
    "/resume",
    response_model=SourceActionResponse,
)
def resume_source() -> SourceActionResponse:
    try:
        source = source_service.resume()

        return SourceActionResponse(
            success=True,
            message="Source resumed.",
            source=SourceInfoResponse(**source),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.post(
    "/stop",
    response_model=SourceActionResponse,
)
def stop_source() -> SourceActionResponse:
    try:
        source = source_service.stop()

        return SourceActionResponse(
            success=True,
            message="Source stopped.",
            source=SourceInfoResponse(**source),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.post(
    "/close",
    response_model=SourceActionResponse,
)
def close_source() -> SourceActionResponse:
    source_service.close()

    return SourceActionResponse(
        success=True,
        message="Source closed.",
        source=SourceInfoResponse(
            **source_service.get_status()
        ),
    )


@router.post(
    "/reconnect",
    response_model=SourceActionResponse,
)
def reconnect_source() -> SourceActionResponse:
    try:
        source = source_service.reconnect()

        return SourceActionResponse(
            success=True,
            message="Source reconnected.",
            source=SourceInfoResponse(**source),
        )

    except NotImplementedError as exc:
        raise HTTPException(
            status_code=501,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc