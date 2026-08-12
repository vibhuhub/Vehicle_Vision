from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import FileResponse

from app.evidence.cleanup import remove_event_directory
from app.evidence.evidence_manager import evidence_manager
from app.repositories.evidence_repository import evidence_repository


router = APIRouter(prefix="/api/evidence", tags=["evidence"])


def _get_record_or_404(evidence_id: int):
    record = evidence_repository.get_by_id(evidence_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evidence record not found.",
        )
    return record


@router.get("/status")
def evidence_status() -> dict[str, Any]:
    return {"success": True, "status": evidence_manager.status()}


@router.get("")
def list_evidence(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    records = evidence_repository.list_all(limit=limit, offset=offset)
    return {
        "success": True,
        "total": evidence_repository.count_all(),
        "limit": limit,
        "offset": offset,
        "evidence": [record.to_dict() for record in records],
    }


@router.get("/event/{event_id}")
def evidence_for_event(event_id: int) -> dict[str, Any]:
    records = evidence_repository.list_for_event(event_id)
    return {
        "success": True,
        "event_id": event_id,
        "total": len(records),
        "evidence": [record.to_dict() for record in records],
    }


@router.get("/vehicle/{vehicle_id}")
def evidence_for_vehicle(
    vehicle_id: int,
    limit: int = Query(default=100, ge=1, le=1000),
) -> dict[str, Any]:
    records = evidence_repository.list_for_vehicle(vehicle_id, limit=limit)
    return {
        "success": True,
        "vehicle_id": vehicle_id,
        "total": len(records),
        "evidence": [record.to_dict() for record in records],
    }


@router.get("/{evidence_id}")
def get_evidence(evidence_id: int) -> dict[str, Any]:
    return {
        "success": True,
        "evidence": _get_record_or_404(evidence_id).to_dict(),
    }


@router.get("/{evidence_id}/download")
def download_evidence(evidence_id: int) -> FileResponse:
    record = _get_record_or_404(evidence_id)
    path = Path(record.absolute_path)

    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evidence file is missing from disk.",
        )

    return FileResponse(
        path=path,
        media_type=record.media_type,
        filename=record.filename,
    )


@router.delete("/{evidence_id}")
def delete_evidence(evidence_id: int) -> dict[str, Any]:
    record = _get_record_or_404(evidence_id)
    path = Path(record.absolute_path)

    if path.exists():
        path.unlink()

    evidence_repository.delete(evidence_id)
    return {"success": True, "message": "Evidence deleted."}


@router.delete("/event/{event_id}/all")
def delete_event_evidence(event_id: int) -> dict[str, Any]:
    records = evidence_repository.list_for_event(event_id)
    directory = Path(records[0].absolute_path).parent if records else None
    deleted_records = evidence_repository.delete_for_event(event_id)

    directory_deleted = False
    if directory is not None and directory.exists():
        directory_deleted = remove_event_directory(directory)

    return {
        "success": True,
        "event_id": event_id,
        "deleted_records": deleted_records,
        "directory_deleted": directory_deleted,
    }
