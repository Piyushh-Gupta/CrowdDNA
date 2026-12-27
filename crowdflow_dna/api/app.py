"""CrowdDNA FastAPI core application factory and configuration.

This module provides the application factory create_app() which configures
the FastAPI application, registers API routes, sets up OpenAPI metadata,
and establishes universal error handling returning standardized ErrorResponse models.
"""

from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from http import HTTPStatus
import logging
import os
from pathlib import Path
import time
from typing import Any, List, Union

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from crowdflow_dna.api.access import AccessBoundary, origins
from crowdflow_dna.api.jobs.manager import stop_offline_jobs
from crowdflow_dna.api.routes.admin import router as admin_router
from crowdflow_dna.api.routes.alerts import router as alerts_router
from crowdflow_dna.api.routes.assistant import router as assistant_router
from crowdflow_dna.api.routes.cameras import router as cameras_router
from crowdflow_dna.api.routes.cross_camera import router as cross_camera_router
from crowdflow_dna.api.routes.inference import router as inference_router
from crowdflow_dna.api.routes.investigation import router as investigation_router
from crowdflow_dna.api.routes.investigation_annotations import router as investigation_annotations_router
from crowdflow_dna.api.routes.live import router as live_router, stop_live_sessions
from crowdflow_dna.api.routes.security import router as security_router
from crowdflow_dna.api.routes.generated_reports import router as generated_reports_router
from crowdflow_dna.api.routes.operations import router as operations_router
from crowdflow_dna.api.routes.predictive import router as predictive_router
from crowdflow_dna.api.routes.queues import router as queues_router
from crowdflow_dna.api.routes.simulation import router as simulation_router
from crowdflow_dna.api.routes.system import router as system_router
from crowdflow_dna.api.routes.venues import router as venues_router
from crowdflow_dna.api.schemas.common import ErrorDetail, ErrorResponse
from crowdflow_dna.api.security import security_store
from crowdflow_dna.errors import (
    CrowdFlowError,
    InvalidVideoFormatError,
    ModelInferenceError,
    UploadSizeExceededError,
    VideoCorruptionError,
)
from crowdflow_dna.simulation.service import make_simulation_service

logger = logging.getLogger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    """Register universal exception handlers on the FastAPI application.

    Ensures that all client and server errors return standardized
    ErrorResponse JSON payloads with appropriate HTTP status codes.

    Args:
        app: The FastAPI application instance.
    """

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        """Handle standard HTTP exceptions with unified ErrorResponse format."""
        try:
            phrase = HTTPStatus(exc.status_code).phrase
        except ValueError:
            phrase = "HTTP Error"

        detail_val: Union[str, List[ErrorDetail]]
        if isinstance(exc.detail, list):
            detail_val = [
                ErrorDetail(
                    loc=d.get("loc"),
                    msg=str(d.get("msg", d)),
                    type=d.get("type"),
                )
                if isinstance(d, dict)
                else ErrorDetail(msg=str(d))
                for d in exc.detail
            ]
        else:
            detail_val = str(exc.detail) if exc.detail is not None else phrase

        payload = ErrorResponse(
            detail=detail_val,
            error=phrase,
            status_code=exc.status_code,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=payload.model_dump(),
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def request_validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Handle FastAPI request parameter and body validation failures."""
        details: List[ErrorDetail] = []
        for err in exc.errors():
            details.append(
                ErrorDetail(
                    loc=list(err.get("loc", [])),
                    msg=str(err.get("msg", "Validation error")),
                    type=str(err.get("type", "value_error")),
                )
            )

        payload = ErrorResponse(
            detail=details,
            error="Validation Error",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=payload.model_dump(),
        )

    @app.exception_handler(ValidationError)
    async def pydantic_validation_exception_handler(
        request: Request, exc: ValidationError
    ) -> JSONResponse:
        """Handle Pydantic internal model validation failures."""
        details: List[ErrorDetail] = [
            ErrorDetail(
                loc=list(err.get("loc", [])),
                msg=str(err.get("msg", "Validation error")),
                type=str(err.get("type", "value_error")),
            )
            for err in exc.errors()
        ]
        payload = ErrorResponse(
            detail=details,
            error="Validation Error",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=payload.model_dump(),
        )

    @app.exception_handler(CrowdFlowError)
    async def crowdflow_domain_exception_handler(
        request: Request, exc: CrowdFlowError
    ) -> JSONResponse:
        """Map CrowdFlow domain exceptions to appropriate HTTP error responses."""
        if isinstance(exc, UploadSizeExceededError):
            status_code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
        elif isinstance(exc, (InvalidVideoFormatError, VideoCorruptionError)):
            status_code = status.HTTP_400_BAD_REQUEST
        elif isinstance(exc, ModelInferenceError):
            status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        else:
            status_code = status.HTTP_400_BAD_REQUEST

        try:
            phrase = HTTPStatus(status_code).phrase
        except ValueError:
            phrase = "CrowdFlow Error"

        payload = ErrorResponse(
            detail=str(exc) or phrase,
            error=phrase,
            status_code=status_code,
        )
        return JSONResponse(
            status_code=status_code,
            content=payload.model_dump(),
        )

    @app.exception_handler(Exception)
    async def generic_unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        """Catch-all handler for unhandled internal server exceptions."""
        logger.error("Unhandled server exception type=%s", type(exc).__name__)
        payload = ErrorResponse(
            detail="Internal server error",
            error="Internal Server Error",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )


def create_app(
    title: str = "CrowdDNA API",
    version: str = "1.0.0",
    description: str = (
        "CrowdDNA Real-Time Pedestrian Dynamics and Risk Prediction REST API. "
        "Provides high-performance crowd risk estimation, telemetry ingestion, "
        "and operational health monitoring."
    ),
    **kwargs: Any,
) -> FastAPI:
    """Create and configure a new CrowdDNA FastAPI application instance.

    Initializes application metadata, registers system and operational routers,
    initializes lightweight application state without eager ML model loading,
    and binds global exception handlers returning standardized ErrorResponse models.

    Args:
        title: API title for documentation and OpenAPI schema.
        version: API semantic version string.
        description: API description summary.
        **kwargs: Additional keyword arguments forwarded to the FastAPI constructor.

    Returns:
        Configured FastAPI application instance.
    """
    openapi_tags = [
        {
            "name": "System",
            "description": "System health, readiness, liveness probes, and engine version metadata.",
        },
        {
            "name": "Inference",
            "description": "Asynchronous video inference job submission, polling, and lifecycle management.",
        },
    ]

    app = FastAPI(
        title=title,
        version=version,
        description=description,
        openapi_tags=openapi_tags,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        **kwargs,
    )

    app.add_middleware(AccessBoundary)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins(),
        allow_credentials=True,
        allow_methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Content-Type", "X-CrowdDNA-CSRF", "Idempotency-Key"],
    )

    # Lightweight application state initialization (no eager model loading)
    app.state.model_loaded = False
    app.state.device = None
    app.state.started_at = time.time()

    # Register routers
    app.include_router(system_router)
    app.include_router(inference_router)
    app.include_router(cameras_router)
    app.include_router(cross_camera_router)
    app.include_router(live_router)
    app.include_router(security_router)
    app.include_router(admin_router)
    app.include_router(assistant_router)
    app.include_router(operations_router)
    app.include_router(generated_reports_router)
    app.include_router(venues_router)
    app.include_router(alerts_router)
    app.include_router(predictive_router)
    app.include_router(queues_router)
    app.include_router(investigation_router)
    app.include_router(investigation_annotations_router)
    app.include_router(simulation_router)
    application_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def live_lifespan(application: FastAPI) -> AsyncIterator[Mapping[str, Any] | None]:
        async with application_lifespan(application) as state, AsyncExitStack() as cleanup:
            cleanup.push_async_callback(run_in_threadpool, stop_offline_jobs)
            cleanup.push_async_callback(run_in_threadpool, stop_live_sessions)
            await run_in_threadpool(lambda: security_store().cameras.reconcile_interrupted_sessions())
            simulation = await run_in_threadpool(make_simulation_service)
            application.state.simulation_service = simulation
            cleanup.push_async_callback(run_in_threadpool, simulation.stop)
            yield state

    app.router.lifespan_context = live_lifespan

    # Register universal exception handlers
    register_exception_handlers(app)

    # Mount compiled frontend static distribution if explicitly enabled (e.g. run_app.py)
    if os.environ.get("CROWDDNA_SERVE_STATIC") == "1":
        dist_dir = Path("frontend/dist").resolve()
        index_file = dist_dir / "index.html"
        if dist_dir.is_dir() and index_file.is_file():
            from fastapi.staticfiles import StaticFiles

            assets_dir = dist_dir / "assets"
            if assets_dir.is_dir():
                app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend_assets")

            @app.get("/{full_path:path}", include_in_schema=False)
            async def serve_spa_frontend(full_path: str) -> FileResponse:
                """Serve frontend single-page application routes."""
                target = (dist_dir / full_path).resolve()
                if not target.is_relative_to(dist_dir):
                    raise HTTPException(status_code=404, detail="Frontend asset not found.")
                if full_path and target.is_file():
                    return FileResponse(str(target))
                return FileResponse(str(index_file))

    return app


# Module-level default application instance for ASGI servers
app = create_app()
