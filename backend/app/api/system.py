from __future__ import annotations

import shutil
from typing import Any

import psutil
from fastapi import APIRouter

from app.core.state import app_state
from app.db.database import database
from app.services.recognition_service import recognition_service
from app.source.manager import source_manager


router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/status")
def system_status() -> dict[str, Any]:
    disk = shutil.disk_usage(".")
    return {
        "success": True,
        "backend": app_state.snapshot(),
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "memory": dict(psutil.virtual_memory()._asdict()),
        "disk": {
            "total": disk.total,
            "used": disk.used,
            "free": disk.free,
        },
        "database": database.status(),
        "source": source_manager.status(),
        "recognition": recognition_service.status(),
    }
