from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import FileResponse

from app.services.export_service import export_service


router = APIRouter(prefix="/api/exports", tags=["exports"])


@router.get("/vehicles.csv")
def vehicles_csv():
    return FileResponse(export_service.vehicles_csv(), media_type="text/csv", filename="vehicles.csv")


@router.get("/events.csv")
def events_csv():
    return FileResponse(export_service.events_csv(), media_type="text/csv", filename="events.csv")


@router.get("/vehicles.json")
def vehicles_json():
    return FileResponse(export_service.vehicles_json(), media_type="application/json", filename="vehicles.json")


@router.get("/events.json")
def events_json():
    return FileResponse(export_service.events_json(), media_type="application/json", filename="events.json")
