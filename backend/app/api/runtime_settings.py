from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, status

from app.runtime_settings.settings_manager import runtime_settings_manager
from app.schemas.runtime_settings import (
    RuntimeSettingsImportRequest,
    RuntimeSettingsPatchRequest,
    RuntimeSettingsUpdateRequest,
)


router = APIRouter(
    prefix="/api/runtime-settings",
    tags=["runtime-settings"],
)


@router.get("/status")
def runtime_settings_status() -> dict[str, Any]:
    return {
        "success": True,
        "status": runtime_settings_manager.status(),
    }


@router.get("")
def get_runtime_settings() -> dict[str, Any]:
    return {
        "success": True,
        "settings": runtime_settings_manager.get_all(),
    }


@router.get("/{category}")
def get_runtime_settings_category(
    category: str,
) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "category": category,
            "settings": runtime_settings_manager.get_category(category),
        }
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Runtime settings category not found.",
        ) from exc


@router.put("")
def replace_runtime_settings(
    request: RuntimeSettingsUpdateRequest,
) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "settings": runtime_settings_manager.replace(request.settings),
        }
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.patch("")
def patch_runtime_settings(
    request: RuntimeSettingsUpdateRequest,
) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "settings": runtime_settings_manager.update(request.settings),
        }
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.patch("/category")
def patch_runtime_settings_category(
    request: RuntimeSettingsPatchRequest,
) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "category": request.category,
            "settings": runtime_settings_manager.patch_category(
                request.category,
                request.values,
            ),
        }
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post("/reload")
def reload_runtime_settings() -> dict[str, Any]:
    try:
        return {
            "success": True,
            "settings": runtime_settings_manager.reload(),
        }
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.post("/reset")
def reset_runtime_settings() -> dict[str, Any]:
    return {
        "success": True,
        "settings": runtime_settings_manager.reset(),
    }


@router.post("/import")
def import_runtime_settings(
    request: RuntimeSettingsImportRequest,
) -> dict[str, Any]:
    try:
        return {
            "success": True,
            "settings": runtime_settings_manager.import_settings(
                request.settings,
                replace=request.replace,
            ),
        }
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
