from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, status

from app.repositories.event_repository import event_repository
from app.repositories.vehicle_repository import vehicle_repository


router = APIRouter(prefix="/api/vehicles", tags=["vehicles"])


def _record_to_dict(record: Any, *, include_events: bool) -> dict[str, Any]:
    result = record.to_dict()
    if include_events:
        result["events"] = [
            event.to_dict()
            for event in event_repository.list_by_vehicle(
                record.vehicle_id,
                limit=1000,
                newest_first=False,
            )
        ]
    return result


@router.get("")
def get_vehicles(
    include_events: bool = Query(default=False),
    inside: bool | None = Query(default=None),
    vehicle_type: str | None = Query(default=None),
    plate: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    # Query a sufficiently large persistent page and apply optional filters.
    records = vehicle_repository.list_all(limit=10000, offset=0)
    normalized_plate = "".join(ch for ch in (plate or "").upper() if ch.isalnum())
    normalized_type = (vehicle_type or "").strip().lower()

    filtered = []
    for record in records:
        if inside is not None and bool(record.inside) is not inside:
            continue
        if normalized_plate and normalized_plate not in record.plate.upper():
            continue
        latest_type = (record.latest_vehicle_type or record.vehicle_type or "").lower()
        if normalized_type and latest_type != normalized_type:
            continue
        filtered.append(record)

    total = len(filtered)
    page = filtered[offset:offset + limit]
    return {
        "success": True,
        "total": total,
        "offset": offset,
        "limit": limit,
        "vehicles": [
            _record_to_dict(record, include_events=include_events)
            for record in page
        ],
    }


@router.get("/inside")
def get_inside_vehicles(
    include_events: bool = Query(default=False),
) -> dict[str, Any]:
    records = vehicle_repository.list_inside(limit=1000, offset=0)
    return {
        "success": True,
        "total": len(records),
        "vehicles": [
            _record_to_dict(record, include_events=include_events)
            for record in records
        ],
    }


@router.get("/outside")
def get_outside_vehicles(
    include_events: bool = Query(default=False),
) -> dict[str, Any]:
    records = vehicle_repository.list_outside(limit=1000, offset=0)
    return {
        "success": True,
        "total": len(records),
        "vehicles": [
            _record_to_dict(record, include_events=include_events)
            for record in records
        ],
    }


@router.get("/by-plate/{plate}")
def get_vehicle_by_plate(
    plate: str,
    include_events: bool = Query(default=True),
) -> dict[str, Any]:
    cleaned = "".join(ch for ch in plate.upper() if ch.isalnum())
    if not cleaned:
        raise HTTPException(status_code=400, detail="A valid plate is required.")
    record = vehicle_repository.get_by_plate(cleaned)
    if record is None:
        raise HTTPException(status_code=404, detail=f"No vehicle found for plate {cleaned}.")
    return {"success": True, "vehicle": _record_to_dict(record, include_events=include_events)}


@router.get("/{vehicle_id}")
def get_vehicle_by_id(
    vehicle_id: int,
    include_events: bool = Query(default=True),
) -> dict[str, Any]:
    if vehicle_id <= 0:
        raise HTTPException(status_code=400, detail="vehicle_id must be greater than zero.")
    record = vehicle_repository.get_by_id(vehicle_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Vehicle ID {vehicle_id} was not found.")
    return {"success": True, "vehicle": _record_to_dict(record, include_events=include_events)}
