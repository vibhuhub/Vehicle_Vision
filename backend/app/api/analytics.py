from __future__ import annotations

from typing import Any

from fastapi import (
    APIRouter,
    HTTPException,
    Query,
    status,
)
from fastapi.responses import FileResponse

from app.analytics.engine import analytics_engine


router = APIRouter(
    prefix="/api/analytics",
    tags=["analytics"],
)


@router.get("/status")
def analytics_status() -> dict[str, Any]:
    return {
        "success": True,
        "status": analytics_engine.status(),
    }


@router.get("/dashboard")
def analytics_dashboard(
    start_timestamp: float | None = Query(default=None, ge=0),
    end_timestamp: float | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "analytics": analytics_engine.dashboard(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
            ),
        }
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.get("/occupancy")
def occupancy_analytics() -> dict[str, Any]:
    return {
        "success": True,
        "occupancy": analytics_engine.occupancy(),
    }


@router.get("/traffic/summary")
def traffic_summary(
    start_timestamp: float | None = Query(default=None, ge=0),
    end_timestamp: float | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    return {
        "success": True,
        "traffic": analytics_engine.traffic_summary(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        ),
    }


@router.get("/traffic/hourly")
def hourly_traffic(
    start_timestamp: float | None = Query(default=None, ge=0),
    end_timestamp: float | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    rows = analytics_engine.hourly_traffic(
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
    )
    return {
        "success": True,
        "total": len(rows),
        "rows": rows,
    }


@router.get("/traffic/daily")
def daily_traffic(
    start_timestamp: float | None = Query(default=None, ge=0),
    end_timestamp: float | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    rows = analytics_engine.daily_traffic(
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
    )
    return {
        "success": True,
        "total": len(rows),
        "rows": rows,
    }


@router.get("/traffic/monthly")
def monthly_traffic(
    start_timestamp: float | None = Query(default=None, ge=0),
    end_timestamp: float | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    rows = analytics_engine.monthly_traffic(
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
    )
    return {
        "success": True,
        "total": len(rows),
        "rows": rows,
    }


@router.get("/peak-hours")
def peak_hours(
    start_timestamp: float | None = Query(default=None, ge=0),
    end_timestamp: float | None = Query(default=None, ge=0),
    limit: int = Query(default=5, ge=1, le=100),
) -> dict[str, Any]:
    rows = analytics_engine.peak_hours(
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
        limit=limit,
    )
    return {
        "success": True,
        "total": len(rows),
        "rows": rows,
    }


@router.get("/stay-durations")
def stay_durations(
    start_timestamp: float | None = Query(default=None, ge=0),
    end_timestamp: float | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    return {
        "success": True,
        "stay_durations": analytics_engine.stay_durations(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        ),
    }


@router.get("/recognition")
def recognition_analytics(
    start_timestamp: float | None = Query(default=None, ge=0),
    end_timestamp: float | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    return {
        "success": True,
        "recognition": analytics_engine.recognition_metrics(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        ),
    }


@router.get("/export/csv")
def export_csv(
    start_timestamp: float | None = Query(default=None, ge=0),
    end_timestamp: float | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    folder = analytics_engine.export_csv(
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
    )
    return {
        "success": True,
        "format": "csv",
        "directory": str(folder),
        "files": sorted(
            path.name
            for path in folder.iterdir()
            if path.is_file()
        ),
    }


@router.get("/export/excel")
def export_excel(
    start_timestamp: float | None = Query(default=None, ge=0),
    end_timestamp: float | None = Query(default=None, ge=0),
) -> FileResponse:
    try:
        path = analytics_engine.export_excel(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )
        return FileResponse(
            path=path,
            media_type=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            ),
            filename=path.name,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
