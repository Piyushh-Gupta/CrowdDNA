"""Administrator system-health aggregation reusing existing CrowdDNA runtime services."""

from __future__ import annotations

from datetime import datetime
import importlib.metadata
import importlib.util
import os
from pathlib import Path, PureWindowsPath
import shutil
import sqlite3
import sys
import time
from typing import Any

from fastapi import Request

from crowdflow_dna.api.access import actor
from crowdflow_dna.api.jobs.manager import get_job_manager
from crowdflow_dna.api.routes import live as routes_live
from crowdflow_dna.api.routes.cameras import build_camera_view
from crowdflow_dna.api.routes.system import _check_model_loaded, _resolve_device
from crowdflow_dna.api.schemas.inference import JobResponse, JobStatusEnum
from crowdflow_dna.api.security import Identity, SecurityStore, redact_sensitive_text, security_store
from crowdflow_dna.api.storage import artifact_roots, retention_inventory, storage_status
from crowdflow_dna.live.admission import inference_admission
from crowdflow_dna.live.scheduler import inference_scheduler
from crowdflow_dna.live.session import probe_runtime_resources
from crowdflow_dna.live.sources import Source, available_sources

_TRACKED_PACKAGES: tuple[str, ...] = (
    "fastapi",
    "starlette",
    "torch",
    "ultralytics",
    "onnxruntime",
    "pysocialforce",
    "psutil",
)
_CORE_PACKAGES = frozenset({"fastapi", "starlette", "torch", "ultralytics"})
_ACTIVE_LIVE_STATES = frozenset({"connecting", "streaming", "reconnecting", "paused", "stopping"})


def _dir_accessible(path: Path) -> bool:
    """Return whether path (or its nearest existing ancestor) is a readable/writable directory."""
    try:
        if path.exists():
            return path.is_dir() and os.access(path, os.R_OK | os.W_OK)
        ancestor = next((item for item in path.parents if item.exists()), Path.cwd())
        return ancestor.is_dir() and os.access(ancestor, os.R_OK | os.W_OK)
    except OSError:
        return False


def _safe_model_path(raw_path: Path) -> str:
    """Return a relative or basename-only path without leaking sensitive host prefixes."""
    raw_text = str(raw_path)
    if "\\" in raw_text or ":" in raw_text:
        return PureWindowsPath(raw_text).name
    if raw_path.is_absolute() or raw_path.drive or ".." in raw_path.parts:
        return raw_path.name
    return raw_path.as_posix()


def _probe_dependencies() -> list[dict[str, Any]]:
    """Inspect Python and runtime dependencies without eagerly importing heavy libraries."""
    results: list[dict[str, Any]] = [
        {
            "name": "python",
            "status": "available",
            "version": sys.version.split()[0],
            "detail": sys.implementation.name,
        }
    ]
    for pkg in _TRACKED_PACKAGES:
        if pkg in sys.modules:
            mod = sys.modules[pkg]
            if mod is None:
                results.append(
                    {
                        "name": pkg,
                        "status": "unavailable",
                        "version": None,
                        "detail": "Package unavailable in runtime",
                    }
                )
                continue
            version = getattr(mod, "__version__", None)
            if version is None:
                try:
                    version = importlib.metadata.version(pkg)
                except importlib.metadata.PackageNotFoundError:
                    version = None
            results.append(
                {
                    "name": pkg,
                    "status": "available",
                    "version": str(version) if version is not None else None,
                    "detail": "Loaded",
                }
            )
            continue

        try:
            spec = importlib.util.find_spec(pkg)
        except (ValueError, ImportError):
            spec = None
        if spec is None:
            results.append(
                {
                    "name": pkg,
                    "status": "unavailable",
                    "version": None,
                    "detail": "Package not installed",
                }
            )
            continue

        try:
            version = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            version = None
        results.append(
            {
                "name": pkg,
                "status": "available",
                "version": str(version) if version is not None else None,
                "detail": "Installed",
            }
        )
    return results


def _probe_models(request: Request) -> tuple[list[dict[str, Any]], bool]:
    """Inspect expected model checkpoints and optional CROWDDNA_MODEL_PATH override."""
    specs: list[tuple[str, str, Path, str]] = [
        ("yolov8s", "YOLOv8s Pedestrian Detector (Primary)", Path("yolov8s.pt"), "Primary high-resolution 2D person detection (BoT-SORT input)"),
        ("yolov8n", "YOLOv8n Pedestrian Detector (Fallback)", Path("yolov8n.pt"), "Lightweight fallback 2D person detector"),
        ("csrnet_onnx", "CSRNet Density Estimator (ONNX)", Path("models/density/csrnet_shanghaitech.onnx"), "Continuous crowd density regression (accelerated CPU/ONNX)"),
        ("csrnet_pth", "CSRNet Density Estimator (PyTorch)", Path("models/density/csrnet_shanghaitech.pth"), "Continuous crowd density regression (PyTorch weights)"),
        ("m2_rf", "Random Forest Scene Risk Classifier (M2 Baseline)", Path("models/crowddna_rf_v1.joblib"), "Heuristic scene-level risk tiering"),
    ]
    override = os.environ.get("CROWDDNA_MODEL_PATH", "").strip()
    if override and override.lower() != "rules":
        specs.append(
            (
                "configured_model",
                "Configured Risk/Inference Override (CROWDDNA_MODEL_PATH)",
                Path(override),
                "Explicitly configured model path override",
            )
        )

    models: list[dict[str, Any]] = []
    for model_id, name, path, role in specs:
        try:
            available = path.is_file()
            size_mb = round(path.stat().st_size / (1024 * 1024), 2) if available else None
        except OSError:
            available = False
            size_mb = None
        models.append(
            {
                "id": model_id,
                "name": name,
                "path": _safe_model_path(path),
                "available": available,
                "size_mb": size_mb,
                "role": role,
            }
        )
    return models, _check_model_loaded(request)


def _probe_resources(torch_available: bool) -> dict[str, Any]:
    """Collect factual CPU, RAM, and GPU/VRAM telemetry without fabricating missing fields."""
    runtime = probe_runtime_resources()

    ram_available_mib: float | None = None
    try:
        import psutil

        ram_available_mib = round(float(psutil.virtual_memory().available) / 2**20, 2)
    except (ImportError, OSError):
        ram_available_mib = None

    cuda_available = False
    gpu_name: str | None = None
    if torch_available:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                gpu_name = str(torch.cuda.get_device_name(0))
        except Exception:
            cuda_available = False
            gpu_name = None

    return {
        "resource_scope": "shared_process_and_system",
        "system_cpu_pct": runtime.get("system_cpu_pct"),
        "process_rss_mib": runtime.get("process_rss_mib"),
        "ram_total_mib": runtime.get("system_ram_total_mib"),
        "ram_available_mib": ram_available_mib,
        "gpu_name": gpu_name,
        "process_vram_allocated_mib": runtime.get("process_vram_allocated_mib") if cuda_available else None,
        "process_vram_reserved_mib": runtime.get("process_vram_reserved_mib") if cuda_available else None,
        "gpu_utilization_pct": runtime.get("gpu_utilization_pct") if cuda_available else None,
        "cuda_available": cuda_available,
    }


def _probe_storage(store: SecurityStore) -> dict[str, Any]:
    """Inspect managed artifact storage, disk capacity, directory access, and retention inventory."""
    roots = artifact_roots()
    jobs_root = roots["job"]
    live_root = roots["live"]
    floorplan_root = store.floorplan_root

    try:
        status_info = storage_status()
        used_bytes: int | None = int(status_info["used_bytes"])
        quota_bytes = int(status_info["quota_bytes"])
        available_bytes: int | None = int(status_info["available_bytes"])
        minimum_free_bytes = int(status_info["minimum_free_bytes"])
    except OSError:
        used_bytes = None
        quota_bytes = int(os.getenv("CROWDDNA_STORAGE_QUOTA_MIB", "20480")) * 1024**2
        available_bytes = None
        minimum_free_bytes = int(os.getenv("CROWDDNA_STORAGE_MIN_FREE_MIB", "512")) * 1024**2

    disk_total_bytes: int | None = None
    disk_free_bytes: int | None = None
    try:
        existing_root = next((p for p in (jobs_root, *jobs_root.parents) if p.exists()), Path.cwd())
        usage = shutil.disk_usage(existing_root)
        disk_total_bytes = int(usage.total)
        disk_free_bytes = int(usage.free)
    except OSError:
        pass

    utilization_pct = round((used_bytes / quota_bytes) * 100.0, 2) if (used_bytes is not None and quota_bytes > 0) else None
    try:
        candidates = retention_inventory()
    except OSError:
        candidates = []

    return {
        "used_bytes": used_bytes,
        "quota_bytes": quota_bytes,
        "available_bytes": available_bytes,
        "minimum_free_bytes": minimum_free_bytes,
        "disk_total_bytes": disk_total_bytes,
        "disk_free_bytes": disk_free_bytes,
        "utilization_pct": utilization_pct,
        "jobs_dir_accessible": _dir_accessible(jobs_root),
        "live_dir_accessible": _dir_accessible(live_root),
        "floorplan_dir_accessible": _dir_accessible(floorplan_root),
        "retention_candidates": candidates,
    }


def _probe_recordings(storage_info: dict[str, Any]) -> dict[str, Any]:
    """Summarize active live recordings and persisted disk recordings."""
    active_recordings = 0
    completed_recordings = 0
    total_dropped_frames = 0
    quota_exhausted_warnings = 0
    active_ids: set[str] = set()

    with routes_live._lock:
        sessions_snapshot = [session.snapshot(include_frame=False) for session in routes_live._sessions.values()]

    for snap in sessions_snapshot:
        sid = str(snap.get("id") or "")
        if sid:
            active_ids.add(sid)
        rec = snap.get("recording") or {}
        if snap.get("state") in _ACTIVE_LIVE_STATES and rec.get("enabled"):
            active_recordings += 1
        total_dropped_frames += int(rec.get("dropped") or 0)
        if rec.get("limited_reason"):
            quota_exhausted_warnings += 1

    live_root = artifact_roots()["live"]
    if live_root.is_dir():
        import json

        for session_file in live_root.glob("*/session.json"):
            sid = session_file.parent.name
            if sid in active_ids:
                continue
            try:
                loaded = json.loads(session_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(loaded, dict):
                continue
            completed_recordings += 1
            rec = loaded.get("recording") or {}
            total_dropped_frames += int(rec.get("dropped") or 0)
            if rec.get("limited_reason"):
                quota_exhausted_warnings += 1

    if (
        storage_info["used_bytes"] >= storage_info["quota_bytes"]
        or storage_info["available_bytes"] < storage_info["minimum_free_bytes"]
    ):
        quota_exhausted_warnings += 1

    if quota_exhausted_warnings > 0:
        status = "degraded"
    elif active_recordings > 0:
        status = "active"
    else:
        status = "idle"

    return {
        "status": status,
        "active_recordings": active_recordings,
        "completed_recordings": completed_recordings,
        "total_dropped_frames": total_dropped_frames,
        "quota_exhausted_warnings": quota_exhausted_warnings,
    }


def _probe_simulation(
    request: Request, store: SecurityStore, solver_installed: bool
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Read simulation worker state and simulation_runs table counts without spawning workers."""
    counts = {"queued": 0, "running": 0, "completed": 0, "failed": 0}
    active_run_id: str | None = None
    failed_errors: list[dict[str, Any]] = []

    try:
        with store._connect() as connection:
            for row_status, row_count in connection.execute(
                "SELECT status, COUNT(*) FROM simulation_runs GROUP BY status"
            ).fetchall():
                key = str(row_status)
                if key in counts:
                    counts[key] = int(row_count or 0)
            running_row = connection.execute(
                "SELECT id FROM simulation_runs WHERE status = 'running' LIMIT 1"
            ).fetchone()
            if running_row is not None:
                active_run_id = str(running_row[0])
            failed_rows = connection.execute(
                """
                SELECT id, error, finished_at, created_at
                FROM simulation_runs
                WHERE status = 'failed'
                ORDER BY COALESCE(finished_at, created_at) DESC
                LIMIT 10
                """
            ).fetchall()
            for run_id, err_text, finished_at, created_at in failed_rows:
                failed_errors.append(
                    {
                        "category": "simulation",
                        "severity": "warning",
                        "source_id": str(run_id),
                        "message": redact_sensitive_text(err_text or "Simulation run failed.") or "Simulation run failed.",
                        "timestamp": float(finished_at if finished_at is not None else created_at),
                        "action_hint": "Inspect simulation parameters or solver availability.",
                    }
                )
    except (sqlite3.Error, OSError):
        pass

    sim_service = getattr(request.app.state, "simulation_service", None)
    worker_attached = sim_service is not None
    if sim_service is not None:
        lease = getattr(sim_service, "_lease", None)
        stop_event = getattr(sim_service, "_stop", None)
        worker_available = bool(lease is not None and not (stop_event is not None and stop_event.is_set()))
        svc_active = getattr(sim_service, "_active", None)
        if svc_active is not None:
            active_run_id = str(svc_active)
    else:
        worker_available = False

    if not solver_installed or (worker_attached and not worker_available):
        sim_status = "unavailable"
    elif counts["running"] > 0 or active_run_id is not None:
        sim_status = "running"
    elif counts["queued"] > 0:
        sim_status = "queued"
    elif worker_available:
        sim_status = "idle"
    else:
        sim_status = "unavailable"

    payload = {
        "status": sim_status,
        "worker_available": worker_available,
        "solver_installed": solver_installed,
        "active_run_id": active_run_id,
        "queued": counts["queued"],
        "running": counts["running"],
        "completed": counts["completed"],
        "failed": counts["failed"],
    }
    return payload, failed_errors, worker_attached


def _probe_offline_jobs() -> tuple[dict[str, Any], list[JobResponse]]:
    """Summarize offline job manager queue counts and up to 20 non-terminal jobs."""
    manager = get_job_manager()
    q = manager.queue_status()
    all_jobs = manager.list_jobs(summary=True)
    active_jobs = [
        {
            "job_id": job.job_id,
            "status": job.status.value,
            "source_filename": job.source_filename,
            "progress_pct": getattr(job, "progress_pct", None),
            "created_at": job.created_at.isoformat(),
        }
        for job in all_jobs
        if job.status in (JobStatusEnum.QUEUED, JobStatusEnum.RUNNING)
    ][:20]

    worker_alive = not getattr(getattr(manager, "_executor", None), "_shutdown", False)
    pending = int(q.get("queued", 0))
    processing = int(q.get("running", 0))
    if not worker_alive:
        status = "unavailable"
    elif pending > 0 or processing > 0:
        status = "active"
    else:
        status = "idle"

    payload = {
        "status": status,
        "worker_alive": worker_alive,
        "pending": pending,
        "processing": processing,
        "completed": int(q.get("completed", 0)),
        "failed": int(q.get("failed", 0)),
        "cancelled": int(q.get("cancelled", 0)),
        "capacity": int(q.get("capacity", 8)),
        "active_jobs": active_jobs,
    }
    return payload, all_jobs


def _probe_live_inference() -> dict[str, Any]:
    """Summarize live inference admission and fair scheduler telemetry."""
    adm = inference_admission.snapshot()
    sched = inference_scheduler.snapshot()
    active_sessions = int(adm.get("active_live_sessions", 0))
    if adm.get("config_error"):
        status = "degraded"
    elif active_sessions > 0:
        status = "active"
    else:
        status = "idle"
    return {
        "status": status,
        "active_sessions": active_sessions,
        "max_live": int(adm.get("configured_max_live_sessions", 1)),
        "experimental_ceiling": int(adm.get("experimental_limit", 2)),
        "scheduler_queued": int(sched.get("queue_depth", 0)),
        "scheduler_turns": int(sched.get("turns_completed", 0)),
        "rejected_live": int(adm.get("rejected_live", 0)),
        "rejected_offline": int(adm.get("rejected_offline", 0)),
        "last_rejection_reason": adm.get("last_rejection_reason"),
    }


def _probe_cameras(store: SecurityStore, actor_username: str) -> tuple[list[dict[str, Any]], str | None]:
    """Return enriched views for all registered cameras across the database."""
    sources_error: str | None = None
    sources: dict[str, Source] = {}
    try:
        sources = available_sources()
    except ValueError as exc:
        sources_error = redact_sensitive_text(str(exc))

    admin_identity = Identity(actor_username, "admin", 0)
    try:
        raw_cameras = store.cameras.list_cameras(admin_identity)
    except (sqlite3.Error, OSError):
        return [], sources_error

    cameras: list[dict[str, Any]] = []
    for cam in raw_cameras:
        view = build_camera_view(cam, sources)
        diag = view.get("diagnostics") or {}
        last_error = view.get("last_error")
        cameras.append(
            {
                "id": view["id"],
                "display_name": view["display_name"],
                "owner_username": view["owner_username"],
                "enabled": bool(view["enabled"]),
                "state": view["status"],
                "source_kind": view["source_kind"],
                "source_id": view["source_id"],
                "enrolled_source_present": bool(view["source_available"]),
                "fresh": bool(diag.get("fresh", False)),
                "age_ms": diag.get("age_ms"),
                "source_fps": diag.get("source_fps"),
                "analyzed_fps": diag.get("analyzed_fps"),
                "dropped_frames": int(diag.get("dropped_frames") or 0),
                "recording_enabled": bool(diag.get("recording_enabled", False)),
                "last_observed_at": diag.get("last_observed_at"),
                "last_error": redact_sensitive_text(str(last_error)) if last_error else None,
            }
        )
    return cameras, sources_error


def _recent_audit_errors(store: SecurityStore) -> list[dict[str, Any]]:
    """Collect recent security/authentication error audit entries."""
    errors: list[dict[str, Any]] = []
    try:
        with store._connect() as connection:
            rows = connection.execute(
                """
                SELECT recorded_at, actor, event, target
                FROM audit
                WHERE event = 'login_denied' OR event LIKE '%failed%' OR event LIKE '%error%'
                ORDER BY recorded_at DESC, id DESC
                LIMIT 10
                """
            ).fetchall()
    except (sqlite3.Error, OSError):
        return errors

    for recorded_at, actor_val, event_val, target_val in rows:
        target_clean = redact_sensitive_text(str(target_val)) if target_val else None
        msg = f"Audit event '{event_val}'"
        if target_clean:
            msg = f"{msg}: {target_clean}"
        errors.append(
            {
                "category": "security",
                "severity": "warning",
                "source_id": str(actor_val or "anonymous"),
                "message": msg,
                "timestamp": float(recorded_at),
                "action_hint": "Inspect audit logs for authentication or operation failures.",
            }
        )
    return errors


def _job_timestamp(job: JobResponse) -> float | None:
    stamp: datetime | None = job.completed_at or job.started_at or job.created_at
    return stamp.timestamp() if stamp is not None else None


def collect_admin_overview(request: Request) -> dict[str, Any]:
    """Collect comprehensive, factual system health and operational diagnostics for admins."""
    now = time.time()
    store = security_store()
    caller = actor(request)

    try:
        import crowdflow_dna

        engine_version = str(getattr(crowdflow_dna, "__version__", "1.0.0"))
    except Exception:
        engine_version = "1.0.0"

    started_at = getattr(request.app.state, "started_at", None)
    uptime_s = round(max(0.0, now - float(started_at)), 2) if started_at is not None else None
    http_metrics_fn = getattr(request.state, "http_metrics", None)
    http_metrics = http_metrics_fn() if callable(http_metrics_fn) else {}
    req_count = int(http_metrics.get("requests", 0))
    req_errors = int(http_metrics.get("errors", 0))
    raw_mean_ms = http_metrics.get("mean_response_start_ms")
    mean_ms = float(raw_mean_ms) if raw_mean_ms is not None and req_count > 0 else None

    with routes_live._lock:
        active_ws = int(routes_live._active_ws_total)

    application_info = {
        "api_version": str(getattr(request.app, "version", "1.0.0")),
        "engine_version": engine_version,
        "uptime_s": uptime_s,
        "started_at": float(started_at) if started_at is not None else None,
        "requests": req_count,
        "request_errors": req_errors,
        "mean_response_ms": mean_ms,
        "active_ws_connections": active_ws,
        "selected_device": _resolve_device(request),
    }

    database_info = store.database_health()
    storage_info = _probe_storage(store)
    dependencies_info = _probe_dependencies()
    dep_status = {item["name"]: item["status"] for item in dependencies_info}

    resources_info = _probe_resources(torch_available=dep_status.get("torch") == "available")
    models_info, deployed_model_loaded = _probe_models(request)

    offline_info, all_jobs = _probe_offline_jobs()
    live_info = _probe_live_inference()
    recordings_info = _probe_recordings(storage_info)
    simulation_info, sim_errors, sim_worker_attached = _probe_simulation(
        request, store, solver_installed=dep_status.get("pysocialforce") == "available"
    )

    cameras_info, sources_error = _probe_cameras(store, caller.username)

    critical_reasons: list[str] = []
    degraded_reasons: list[str] = []
    errors: list[dict[str, Any]] = []

    if database_info["status"] == "unavailable":
        critical_reasons.append("Database is unavailable.")
        errors.append(
            {
                "category": "database",
                "severity": "critical",
                "source_id": "sqlite",
                "message": database_info.get("error") or "SQLite database probe failed.",
                "timestamp": now,
                "action_hint": "Verify CROWDDNA_SECURITY_DB path, permissions, and disk integrity.",
            }
        )
    elif database_info["status"] == "degraded":
        degraded_reasons.append("Database integrity check reported degraded status.")
        errors.append(
            {
                "category": "database",
                "severity": "warning",
                "source_id": "sqlite",
                "message": database_info.get("error") or "SQLite quick_check reported anomalies.",
                "timestamp": now,
                "action_hint": "Run a database WAL checkpoint or inspect SQLite integrity.",
            }
        )

    if storage_info["used_bytes"] is None or storage_info["available_bytes"] is None:
        degraded_reasons.append("Managed storage usage or disk probe is unavailable.")
        errors.append(
            {
                "category": "storage",
                "severity": "warning",
                "source_id": "storage_probe",
                "message": "Storage usage telemetry could not be measured from disk.",
                "timestamp": now,
                "action_hint": "Verify storage root paths and OS disk permissions.",
            }
        )
    elif storage_info["quota_bytes"] > 0 and storage_info["used_bytes"] >= storage_info["quota_bytes"]:
        critical_reasons.append("Managed storage quota exhausted.")
        errors.append(
            {
                "category": "storage",
                "severity": "critical",
                "source_id": "quota",
                "message": "Managed artifact usage has reached or exceeded the configured storage quota.",
                "timestamp": now,
                "action_hint": "Prune expired jobs/recordings or increase CROWDDNA_STORAGE_QUOTA_MIB.",
            }
        )
    if storage_info["available_bytes"] is not None and storage_info["available_bytes"] < storage_info["minimum_free_bytes"]:
        critical_reasons.append("Disk free space is below the minimum reserve.")
        errors.append(
            {
                "category": "storage",
                "severity": "critical",
                "source_id": "disk",
                "message": "Available disk space is below CROWDDNA_STORAGE_MIN_FREE_MIB.",
                "timestamp": now,
                "action_hint": "Free host disk space before starting new inference jobs or recordings.",
            }
        )
    for dir_key, dir_label in (
        ("jobs_dir_accessible", "jobs"),
        ("live_dir_accessible", "live recordings"),
        ("floorplan_dir_accessible", "floorplans"),
    ):
        if not storage_info[dir_key]:
            critical_reasons.append(f"Storage directory for {dir_label} is inaccessible.")
            errors.append(
                {
                    "category": "storage",
                    "severity": "critical",
                    "source_id": dir_label,
                    "message": f"Configured directory for {dir_label} is not readable/writable.",
                    "timestamp": now,
                    "action_hint": "Verify storage directory path and filesystem permissions.",
                }
            )

    model_map = {m["id"]: m for m in models_info}
    if "configured_model" in model_map:
        if not model_map["configured_model"]["available"]:
            degraded_reasons.append("Configured model override (CROWDDNA_MODEL_PATH) is missing.")
            errors.append(
                {
                    "category": "model",
                    "severity": "warning",
                    "source_id": "configured_model",
                    "message": f"Configured model checkpoint '{model_map['configured_model']['path']}' was not found.",
                    "timestamp": now,
                    "action_hint": "Verify CROWDDNA_MODEL_PATH points to an existing checkpoint file.",
                }
            )
    elif not model_map["yolov8s"]["available"]:
        degraded_reasons.append("Primary detector checkpoint (yolov8s.pt) is missing.")
        errors.append(
            {
                "category": "model",
                "severity": "warning",
                "source_id": "yolov8s",
                "message": "Primary detector checkpoint yolov8s.pt is missing.",
                "timestamp": now,
                "action_hint": "Place yolov8s.pt in the application root or configure CROWDDNA_MODEL_PATH.",
            }
        )

    for dep in dependencies_info:
        if dep["status"] == "unavailable":
            scope = "Core" if dep["name"] in _CORE_PACKAGES else "Optional"
            degraded_reasons.append(f"{scope} dependency '{dep['name']}' is unavailable.")

    if not offline_info["worker_alive"]:
        degraded_reasons.append("Offline job worker pool is not running.")
    if offline_info["failed"] > 0:
        degraded_reasons.append(f"{offline_info['failed']} offline inference job(s) failed.")
        for job in all_jobs:
            if job.status == JobStatusEnum.FAILED:
                errors.append(
                    {
                        "category": "offline_job",
                        "severity": "warning",
                        "source_id": job.job_id,
                        "message": redact_sensitive_text(job.error or "Offline job failed.") or "Offline job failed.",
                        "timestamp": _job_timestamp(job),
                        "action_hint": "Inspect input video compatibility and retry offline inference.",
                    }
                )

    if live_info["status"] == "degraded":
        degraded_reasons.append("Live inference admission configuration is degraded.")

    if recordings_info["quota_exhausted_warnings"] > 0:
        degraded_reasons.append("Recording quota or size limit warnings detected.")

    if sim_worker_attached and not simulation_info["worker_available"]:
        degraded_reasons.append("Simulation worker lease is unavailable.")
    if simulation_info["failed"] > 0:
        degraded_reasons.append(f"{simulation_info['failed']} simulation run(s) failed.")
        errors.extend(sim_errors)

    if sources_error:
        degraded_reasons.append("Enrolled live-source configuration is invalid.")
        errors.append(
            {
                "category": "camera_sources",
                "severity": "warning",
                "source_id": "CROWDDNA_LIVE_SOURCES",
                "message": sources_error,
                "timestamp": now,
                "action_hint": "Fix CROWDDNA_LIVE_SOURCES configuration syntax and endpoints.",
            }
        )

    failed_or_stale_cams = [cam for cam in cameras_info if cam["state"] in {"failed", "stale"}]
    if failed_or_stale_cams:
        degraded_reasons.append(f"{len(failed_or_stale_cams)} camera(s) in failed or stale state.")
        for cam in failed_or_stale_cams:
            errors.append(
                {
                    "category": "camera",
                    "severity": "critical" if cam["state"] == "failed" else "warning",
                    "source_id": cam["id"],
                    "message": cam["last_error"] or f"Camera '{cam['display_name']}' is {cam['state']}.",
                    "timestamp": cam["last_observed_at"],
                    "action_hint": "Test camera connectivity or stop/restart the monitoring session.",
                }
            )

    if req_count >= 10 and (req_errors / req_count) > 0.25:
        degraded_reasons.append("High HTTP error ratio detected on API requests.")
        errors.append(
            {
                "category": "http",
                "severity": "warning",
                "source_id": "api",
                "message": f"API error ratio is {req_errors}/{req_count} ({round((req_errors / req_count) * 100.0, 1)}%).",
                "timestamp": now,
                "action_hint": "Review recent authentication denials and failing API endpoints.",
            }
        )

    errors.extend(_recent_audit_errors(store))
    errors.sort(key=lambda item: float(item["timestamp"]) if item.get("timestamp") is not None else 0.0, reverse=True)

    all_reasons = critical_reasons + degraded_reasons
    if critical_reasons:
        overall_status = "critical"
    elif degraded_reasons:
        overall_status = "degraded"
    else:
        overall_status = "healthy"

    return {
        "checked_at": now,
        "overall_status": overall_status,
        "degraded_reasons": all_reasons,
        "application": application_info,
        "database": database_info,
        "storage": storage_info,
        "resources": resources_info,
        "dependencies": dependencies_info,
        "models": models_info,
        "deployed_model_loaded": deployed_model_loaded,
        "workers": {
            "offline_jobs": offline_info,
            "live_inference": live_info,
            "recordings": recordings_info,
            "simulation": simulation_info,
        },
        "cameras": cameras_info,
        "errors": errors[:50],
    }
