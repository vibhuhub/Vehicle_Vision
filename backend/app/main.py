from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# ============================================================
# Existing API routers
# ============================================================

from app.api.health import router as health_router
from app.api.source import router as source_router
from app.api.processing import router as processing_router
from app.api.video import router as video_router
from app.api.statistics import router as statistics_router
from app.api.vehicles import router as vehicles_router
from app.api.events import router as events_router

# ============================================================
# Package routers
# ============================================================

from app.api.evidence import router as evidence_router
from app.api.uploads import router as uploads_router
from app.api.live_sources import router as live_sources_router
from app.api.runtime_settings import router as runtime_settings_router
from app.api.websocket import router as websocket_router
from app.api.logs import router as logs_router
from app.api.analytics import router as analytics_router
from app.api.roi import router as roi_router

# ============================================================
# Core configuration and state
# ============================================================

from app.core.config import settings
from app.core.state import app_state

# ============================================================
# Existing services
# ============================================================

from app.services.source_service import source_service
from app.services.recognition_service import recognition_service

# ============================================================
# Database and repositories
# ============================================================

from app.db.database import database
from app.repositories.vehicle_repository import vehicle_repository
from app.repositories.event_repository import event_repository
from app.repositories.evidence_repository import evidence_repository

# ============================================================
# Package managers
# ============================================================

from app.evidence.evidence_manager import evidence_manager
from app.uploads.upload_manager import upload_manager
from app.live_sources.live_source_manager import live_source_manager
from app.runtime_settings.settings_manager import runtime_settings_manager
from app.websocket.manager import websocket_manager
from app.websocket.integration import register_default_providers
from app.logging_manager.manager import logging_manager
from app.logging_manager.middleware import RequestLoggingMiddleware
from app.analytics.engine import analytics_engine


async def _cancel_task(
    task: asyncio.Task[Any] | None,
) -> None:
    """
    Cancel and await a background task safely.
    """

    if task is None:
        return

    if not task.done():
        task.cancel()

    with suppress(asyncio.CancelledError):
        await task


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    VehicleVision application startup and shutdown lifecycle.

    Startup order:
    1. Create required directories.
    2. Initialize logging.
    3. Initialize SQLite and repositories.
    4. Initialize runtime settings and operational managers.
    5. Initialize source and recognition services.
    7. Register WebSocket providers.
    8. Start WebSocket dashboard and heartbeat background tasks.

    Shutdown order:
    1. Stop WebSocket loops.
    2. Stop recognition processing.
    3. Release the active source.
    4. Mark application state as stopped.
    5. Close logging handlers.
    """

    dashboard_task: asyncio.Task[Any] | None = None
    heartbeat_task: asyncio.Task[Any] | None = None

    # --------------------------------------------------------
    # Create required directories
    # --------------------------------------------------------

    settings.absolute_input_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    settings.absolute_output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    settings.absolute_database_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    settings.absolute_vehicle_model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    settings.absolute_plate_model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Logging must start first
    # --------------------------------------------------------

    logging_manager.initialize()
    logger = logging_manager.get_logger("backend")

    logger.info("VehicleVision backend startup started.")

    try:
        # ----------------------------------------------------
        # Database and repositories
        # ----------------------------------------------------

        database.initialize()
        vehicle_repository.initialize()
        event_repository.initialize()
        evidence_repository.initialize()

        logger.info("Database and repositories initialized.")

        # ----------------------------------------------------
        # Runtime and operational managers
        # ----------------------------------------------------

        runtime_settings_manager.initialize()
        upload_manager.initialize()
        evidence_manager.initialize()
        analytics_engine.initialize()

        logger.info("Runtime managers initialized.")

        # ----------------------------------------------------
        # Source and recognition services
        # ----------------------------------------------------

        source_service.initialize()

        # LiveSourceManager is an adapter around SourceService.
        # Calling initialize here prepares its shared service without
        # loading a physical source automatically.
        live_source_manager.initialize()

        # RecognitionService may load models during initialize().
        # Keep it initialized but not running until requested by API.
        recognition_service.initialize()

        logger.info("Source and recognition services initialized.")

        # ----------------------------------------------------
        # Application state
        # ----------------------------------------------------

        app_state.mark_backend_started()

        # ----------------------------------------------------
        # WebSocket providers and background tasks
        # ----------------------------------------------------

        registered_providers = register_default_providers(
            websocket_manager
        )

        logger.info(
            "WebSocket providers registered: %s",
            registered_providers,
        )

        dashboard_task = asyncio.create_task(
            websocket_manager.dashboard_loop(),
            name="vehiclevision-websocket-dashboard",
        )

        heartbeat_task = asyncio.create_task(
            websocket_manager.heartbeat_loop(),
            name="vehiclevision-websocket-heartbeat",
        )

        app.state.websocket_dashboard_task = dashboard_task
        app.state.websocket_heartbeat_task = heartbeat_task

        logger.info("VehicleVision backend startup completed.")

        yield

    except Exception:
        logger.exception(
            "VehicleVision backend startup failed."
        )
        raise

    finally:
        logger.info("VehicleVision backend shutdown started.")

        # ----------------------------------------------------
        # Stop WebSocket background loops
        # ----------------------------------------------------

        websocket_manager.request_shutdown()

        await _cancel_task(dashboard_task)
        await _cancel_task(heartbeat_task)

        # ----------------------------------------------------
        # Stop recognition service
        # ----------------------------------------------------

        try:
            recognition_service.shutdown()
        except Exception:
            logger.exception(
                "RecognitionService shutdown failed."
            )

        # ----------------------------------------------------
        # Release active source and reader threads/processes
        # ----------------------------------------------------

        try:
            source_service.shutdown()
        except Exception:
            logger.exception(
                "SourceService shutdown failed."
            )

        # ----------------------------------------------------
        # Mark backend stopped
        # ----------------------------------------------------

        app_state.mark_backend_stopped()

        logger.info("VehicleVision backend shutdown completed.")

        logging_manager.shutdown()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=settings.app_description,
    debug=settings.debug,
    lifespan=lifespan,
)


# ============================================================
# MIDDLEWARE
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        settings.frontend_url,
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    RequestLoggingMiddleware,
)


# ============================================================
# EXISTING ROUTERS
# ============================================================

# These routers define paths such as /health and /source, so the
# configured global API prefix is added here.

app.include_router(
    health_router,
    prefix=settings.api_prefix,
)

app.include_router(
    source_router,
    prefix=settings.api_prefix,
)

# These routers already define complete /api/... paths.

app.include_router(processing_router)
app.include_router(video_router)
app.include_router(statistics_router)
app.include_router(vehicles_router)
app.include_router(events_router)


# ============================================================
# PACKAGE ROUTERS
# ============================================================

# Every package router below already defines its own /api/... prefix.

app.include_router(evidence_router)
app.include_router(uploads_router)
app.include_router(live_sources_router)
app.include_router(runtime_settings_router)
app.include_router(websocket_router)
app.include_router(logs_router)
app.include_router(analytics_router)
app.include_router(roi_router)


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get(
    "/",
    tags=["Root"],
)
def root() -> dict[str, Any]:
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "documentation": "/docs",
        "openapi": "/openapi.json",
        "health": f"{settings.api_prefix}/health",
        "source_api": f"{settings.api_prefix}/source",
        "processing_api": "/api/processing",
        "video_api": "/api/video",
        "statistics_api": "/api/statistics",
        "vehicles_api": "/api/vehicles",
        "events_api": "/api/events",
        "evidence_api": "/api/evidence",
        "uploads_api": "/api/uploads",
        "live_sources_api": "/api/live-sources",
        "runtime_settings_api": "/api/runtime-settings",
        "websocket_status_api": "/api/websocket/status",
        "websocket_dashboard": "/api/websocket/dashboard",
        "logs_api": "/api/logs",
        "analytics_api": "/api/analytics",
        "roi_api": "/api/roi",
    }