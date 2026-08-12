from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from app.repositories.event_repository import event_repository


router = APIRouter(prefix="/api/events", tags=["events"])


def _clean_plate(value: str | None) -> str | None:
    if not value:
        return None
    return "".join(ch for ch in value.upper() if ch.isalnum())


@router.get("")
def get_events(
    event_type: str | None = Query(default=None),
    plate: str | None = Query(default=None),
    vehicle_id: int | None = Query(default=None, ge=1),
    vehicle_type: str | None = Query(default=None),
    track_id: int | None = Query(default=None, ge=0),
    start_time: float | None = Query(default=None, ge=0.0),
    end_time: float | None = Query(default=None, ge=0.0),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    newest_first: bool = Query(default=True),
) -> dict[str, Any]:
    normalized_type = event_type.strip().upper() if event_type else None
    if normalized_type not in {None, "IN", "OUT"}:
        raise HTTPException(status_code=400, detail="event_type must be IN or OUT.")
    if start_time is not None and end_time is not None and start_time > end_time:
        raise HTTPException(status_code=400, detail="start_time cannot be greater than end_time.")

    records = event_repository.list_all(limit=10000, offset=0, newest_first=newest_first)
    normalized_plate = _clean_plate(plate)
    normalized_vehicle_type = (vehicle_type or "").strip().lower()

    filtered = []
    for record in records:
        if normalized_type and record.event_type != normalized_type:
            continue
        if normalized_plate and normalized_plate not in record.plate.upper():
            continue
        if vehicle_id is not None and record.vehicle_id != vehicle_id:
            continue
        if normalized_vehicle_type and (record.vehicle_type or "").lower() != normalized_vehicle_type:
            continue
        if track_id is not None and record.track_id != track_id:
            continue
        if start_time is not None and record.source_timestamp < start_time:
            continue
        if end_time is not None and record.source_timestamp > end_time:
            continue
        filtered.append(record)

    total = len(filtered)
    return {
        "success": True,
        "total": total,
        "offset": offset,
        "limit": limit,
        "newest_first": newest_first,
        "events": [record.to_dict() for record in filtered[offset:offset + limit]],
    }


@router.get("/in")
def get_in_events(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    newest_first: bool = Query(default=True),
) -> dict[str, Any]:
    records = event_repository.list_by_type("IN", limit=limit, offset=offset, newest_first=newest_first)
    return {"success": True, "event_type": "IN", "total": event_repository.count_in(), "offset": offset, "limit": limit, "events": [r.to_dict() for r in records]}


@router.get("/out")
def get_out_events(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    newest_first: bool = Query(default=True),
) -> dict[str, Any]:
    records = event_repository.list_by_type("OUT", limit=limit, offset=offset, newest_first=newest_first)
    return {"success": True, "event_type": "OUT", "total": event_repository.count_out(), "offset": offset, "limit": limit, "events": [r.to_dict() for r in records]}


@router.get("/latest")
def get_latest_event() -> dict[str, Any]:
    record = event_repository.latest()
    return {
        "success": True,
        "event": record.to_dict() if record is not None else None,
        "message": None if record is not None else "No gate events are available.",
    }


@router.get("/{event_id}")
def get_event_by_id(event_id: int) -> dict[str, Any]:
    if event_id <= 0:
        raise HTTPException(status_code=400, detail="event_id must be greater than zero.")
    record = event_repository.get_by_id(event_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Event ID {event_id} was not found.")
    return {"success": True, "event": record.to_dict()}
