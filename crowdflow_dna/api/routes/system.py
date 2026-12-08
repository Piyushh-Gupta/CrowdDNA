"""System status and diagnostic endpoints for CrowdDNA API.

Provides health checks, Kubernetes-style liveness and readiness probes,
and version metadata. The readiness probe inspects system capability
and device availability without eagerly loading heavy ML models.
"""

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any, Dict, List

from fastapi import APIRouter, Request, status
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from crowdflow_dna.api.access import actor, token_for
from crowdflow_dna.api.security import security_store
from crowdflow_dna.api.schemas.common import (
    CheckpointInfo,
    DeviceDiagnosticsDTO,
    ErrorResponse,
    HealthStatus,
    LiveStatus,
    ReadyStatus,
    SampleVideoInfo,
    SystemDiagnosticsResponse,
    VersionInfo,
)

logger = logging.getLogger(__name__)
_stream_slots = BoundedSemaphore(8)

router = APIRouter(
    tags=["System"],
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "model": ErrorResponse,
            "description": "Bad request error response.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": ErrorResponse,
            "description": "Internal server error response.",
        },
    },
)


def _check_model_loaded(request: Request) -> bool:
    """Check whether ML models are loaded in memory without eager loading.

    Inspects application state attributes to determine if inference models
    have already been instantiated, avoiding expensive imports or disk I/O.

    Args:
        request: The incoming FastAPI request.

    Returns:
        True if an ML model is loaded in memory, False otherwise.
    """
    app_state = getattr(request.app, "state", None)
    if app_state is None:
        return False

    if getattr(app_state, "model_loaded", None) is not None:
        return bool(app_state.model_loaded)

    if getattr(app_state, "model", None) is not None:
        return True

    pipeline = getattr(app_state, "pipeline", None)
    if pipeline is not None:
        if getattr(pipeline, "inference_runtime", None) is not None:
            return True
        if getattr(pipeline, "has_model", False):
            return True

    return False


def _resolve_device(request: Request) -> str:
    """Resolve compute hardware device string safely.

    Checks application state, environment overrides, and the safe device
    probe without triggering full model instantiation.

    Args:
        request: The incoming FastAPI request.

    Returns:
        Device identifier string (e.g., 'cpu' or 'cuda').
    """
    app_state = getattr(request.app, "state", None)
    if app_state is not None and getattr(app_state, "device", None) is not None:
        return str(app_state.device)

    env_device = os.environ.get("CROWDDNA_DEVICE")
    if env_device:
        cleaned = env_device.strip()
        if not cleaned.lower().startswith("cuda"):
            return cleaned
        try:
            from crowdflow_dna.device import get_safe_device

            return str(get_safe_device(requested=cleaned))
        except Exception as exc:
            logger.debug("Device resolution fallback to cpu: %s", exc)
            return "cpu"

    try:
        from crowdflow_dna.device import get_safe_device

        return str(get_safe_device())
    except Exception as exc:
        logger.debug("Device resolution fallback to cpu: %s", exc)
        return "cpu"


@router.get(
    "/health",
    response_model=HealthStatus,
    status_code=status.HTTP_200_OK,
    summary="Application health check",
    description="Returns high-level health status, current timestamp, and API version.",
)
async def get_health() -> HealthStatus:
    """Return application health status and UTC timestamp.

    Returns:
        HealthStatus containing status, current UTC timestamp, and version.
    """
    return HealthStatus(
        status="healthy",
        timestamp=datetime.now(timezone.utc).isoformat(),
        version="1.0.0",
    )


@router.get(
    "/health/live",
    response_model=LiveStatus,
    status_code=status.HTTP_200_OK,
    summary="Liveness probe",
    description="Returns process liveness indicator for orchestrators.",
)
async def get_health_live() -> LiveStatus:
    """Return process liveness confirmation.

    Returns:
        LiveStatus indicating the process is alive.
    """
    return LiveStatus(status="alive")


@router.get(
    "/health/ready",
    response_model=ReadyStatus,
    status_code=status.HTTP_200_OK,
    summary="Readiness probe",
    description="Checks service readiness, model load status, and device without eager model loading.",
)
async def get_health_ready(request: Request) -> ReadyStatus:
    """Return readiness status, model load flag, and hardware device.

    Args:
        request: The incoming FastAPI request.

    Returns:
        ReadyStatus with readiness, model_loaded flag, and device string.
    """
    model_loaded = _check_model_loaded(request)
    device = _resolve_device(request)
    return ReadyStatus(
        status="ready",
        model_loaded=model_loaded,
        device=device,
    )


@router.get(
    "/version",
    response_model=VersionInfo,
    status_code=status.HTTP_200_OK,
    summary="Version metadata",
    description="Returns the API specification version and CrowdFlow DNA engine version.",
)
async def get_version() -> VersionInfo:
    """Return API and engine version metadata.

    Returns:
        VersionInfo with api_version and engine_version.
    """
    try:
        import crowdflow_dna

        engine_version = getattr(crowdflow_dna, "__version__", "1.0.0")
    except Exception:
        engine_version = "1.0.0"

    return VersionInfo(
        api_version="1.0.0",
        engine_version=engine_version,
    )


@router.get(
    "/api/v1/stream",
    include_in_schema=False,
    summary="Real-time Server-Sent Events stream",
)
async def realtime_stream(request: Request) -> StreamingResponse:
    """Stream telemetry events and periodic heartbeats to connected clients."""
    import asyncio
    import json

    token = token_for(request)

    async def event_generator():
        if not _stream_slots.acquire(blocking=False):
            yield 'data: {"type":"unavailable","payload":{"reason":"subscriber limit"}}\n\n'
            return
        try:
            yield f"data: {json.dumps({'type': 'connection', 'payload': {'status': 'connected'}})}\n\n"
            while True:
                await asyncio.sleep(15)
                if await run_in_threadpool(security_store().identity, token) is None:
                    return
                yield f"data: {json.dumps({'type': 'heartbeat', 'payload': {'timestamp': datetime.now(timezone.utc).isoformat()}})}\n\n"
        finally:
            _stream_slots.release()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def discover_local_samples(base_dir: Path = Path("data/raw")) -> Dict[str, Path]:
    """Discover safe local MP4/AVI sample videos under data/raw without traversal."""
    found: Dict[str, Path] = {}
    if not base_dir.is_dir():
        return found
    for ext in ("*.mp4", "*.avi"):
        for candidate in sorted(base_dir.rglob(ext)):
            if candidate.is_file():
                found[candidate.stem] = candidate
    return found


@router.get(
    "/system/diagnostics",
    response_model=SystemDiagnosticsResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect actual compute device, model checkpoints, and local sample availability",
)
async def get_system_diagnostics(request: Request) -> SystemDiagnosticsResponse:
    """Return factual local workstation diagnostics without eager ML library loading."""
    from crowdflow_dna import config as cfg

    try:
        from crowdflow_dna.device import get_device_diagnostics

        raw_diag = get_device_diagnostics(
            requested=os.environ.get("CROWDDNA_DEVICE")
        )
    except Exception as exc:
        import sys

        raw_diag = {
            "python_version": sys.version.split()[0],
            "torch_version": "unavailable",
            "cuda_build": None,
            "cuda_available": False,
            "gpu_name": None,
            "compute_capability": None,
            "requested_device": "auto",
            "selected_device": _resolve_device(request),
            "reason": f"Device diagnostics fallback ({type(exc).__name__}).",
        }

    checkpoint_specs = [
        ("yolov8s", "YOLOv8s Pedestrian Detector (Primary)", Path("yolov8s.pt"), "Primary high-resolution 2D person detection (BoT-SORT input)"),
        ("yolov8n", "YOLOv8n Pedestrian Detector (Fallback)", Path("yolov8n.pt"), "Lightweight fallback 2D person detector"),
        (
            "csrnet_onnx",
            "CSRNet Density Estimator (ONNX)",
            Path("models/density/csrnet_shanghaitech.onnx"),
            "Continuous crowd density regression (accelerated CPU/ONNX)",
        ),
        (
            "csrnet_pth",
            "CSRNet Density Estimator (PyTorch)",
            Path("models/density/csrnet_shanghaitech.pth"),
            "Continuous crowd density regression (PyTorch weights)",
        ),
        (
            "m2_rf",
            "Random Forest Scene Risk Classifier (M2 Baseline)",
            Path("models/crowddna_rf_v1.joblib"),
            "Heuristic scene-level risk tiering",
        ),
    ]
    checkpoints: List[CheckpointInfo] = []
    for cp_id, cp_name, cp_path, role in checkpoint_specs:
        exists = cp_path.is_file()
        size_mb = round(cp_path.stat().st_size / (1024 * 1024), 2) if exists else None
        checkpoints.append(
            CheckpointInfo(
                id=cp_id,
                name=cp_name,
                path=cp_path.as_posix(),
                exists=exists,
                size_mb=size_mb,
                role=role,
            )
        )

    samples: List[SampleVideoInfo] = []
    for sample_id, sample_path in sorted(discover_local_samples().items()):
        samples.append(
            SampleVideoInfo(
                id=sample_id,
                filename=sample_path.name,
                relative_path=sample_path.as_posix(),
                size_mb=round(sample_path.stat().st_size / (1024 * 1024), 2),
            )
        )

    identity = actor(request)
    owned = await run_in_threadpool(security_store().visible, identity, "job")
    jobs_dir = Path(os.environ.get("CROWDDNA_JOBS_DIR", "data/jobs"))
    persisted_count = sum((jobs_dir / job_id / "job.json").is_file() for job_id in owned)

    return SystemDiagnosticsResponse(
        device=DeviceDiagnosticsDTO(**raw_diag),
        checkpoints=checkpoints,
        samples=samples,
        persisted_job_count=persisted_count,
        max_file_size_mb=int(cfg.MAX_FILE_SIZE_MB),
        frame_sample_rate=int(cfg.FRAME_SAMPLE_RATE),
        confidence_threshold=float(cfg.CONFIDENCE_THRESHOLD),
        detector_model=Path(str(getattr(cfg, "DETECTOR_MODEL_PATH", "yolov8s.pt"))).name,
        detector_imgsz=int(getattr(cfg, "DETECTOR_IMGSZ", 1600)),
        tracker_type=str(getattr(cfg, "TRACKER_TYPE", "botsort")),
    )


@router.get(
    "/system/validation",
    status_code=status.HTTP_200_OK,
    summary="Inspect stored M6 scientific validation manifest and per-indicator evidence levels",
)
async def get_system_validation_summary() -> Dict[str, Any]:
    """Return stored M6 scientific validation results, calibration audits, and human gate status."""
    from crowdflow_dna.indicators.validation_registry import (
        DEFAULT_MANIFEST_PATH,
        load_validation_records,
    )

    records = {iid: rec.to_dict() for iid, rec in load_validation_records().items()}
    if DEFAULT_MANIFEST_PATH.is_file():
        import json

        manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
        return {
            "manifest_available": True,
            "schema_version": manifest.get("schema_version", "m6.validation_summary.v1"),
            "reproducibility": manifest.get("reproducibility", {}),
            "human_behavioural_validation_gate": manifest.get("human_behavioural_validation_gate", {}),
            "controlled_heldout_metrics": manifest.get("controlled_heldout_metrics", {}),
            "controlled_heldout_selected": manifest.get("controlled_heldout_selected", {}),
            "frozen_selected_thresholds": manifest.get("frozen_selected_thresholds", {}),
            "radial_divergence_audit": manifest.get("radial_divergence_audit", {}),
            "trajectory_reference_summary": manifest.get("trajectory_reference_summary", {}),
            "perception_perturbation_summary": manifest.get("perception_perturbation_summary", {}),
            "spatial_calibration_pets2009": manifest.get("spatial_calibration_pets2009", {}),
            "indicator_validation_records": records,
        }
    return {
        "manifest_available": False,
        "schema_version": "m6.validation_summary.default",
        "human_behavioural_validation_gate": {"status": "PENDING_INDEPENDENT_HUMAN_ANNOTATIONS"},
        "indicator_validation_records": records,
    }
