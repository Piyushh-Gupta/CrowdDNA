"""Authorized REST API routes for M9.12 predictive occupancy forecasting, anomaly detection, and evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request

from crowdflow_dna.api.access import actor
from crowdflow_dna.api.routes.inference import _completed_job
from crowdflow_dna.api.routes.live import _iter_observations_jsonl, _recording, _require_local, session_if_present
from crowdflow_dna.api.security import Identity, security_store
from crowdflow_dna.predictive import (
    PREDICTIVE_DISCLAIMER,
    PredictiveAnalysisResponse,
    PredictiveEvaluationReport,
    detect_temporal_anomalies,
    extract_features_from_job,
    extract_features_from_live_rows,
    forecast_short_horizon,
    run_predictive_benchmark,
)

router = APIRouter(prefix="/api/predictive", tags=["Predictive intelligence"])

_EVAL_CACHE_PATH = Path("data/m912/m912_predictive_eval.json")


def _summarize_history(points: list[Any], calibrated: bool) -> dict[str, float | int | None]:
    if not points:
        return {
            "count_observations": 0,
            "mean_occupancy": None,
            "peak_occupancy": None,
            "min_occupancy": None,
            "latest_occupancy": None,
            "latest_rate_of_change_per_s": None,
            "span_s": None,
            "mean_stagnant_ratio": None,
            "physical_calibrated": 1 if calibrated else 0,
        }
    occ_vals = [float(p.occupancy) for p in points]
    stag_vals = [float(p.stagnant_ratio) for p in points if p.stagnant_ratio is not None]
    last_rate = next(
        (float(p.rate_of_change_per_s) for p in reversed(points) if p.rate_of_change_per_s is not None),
        None,
    )
    span = round(max(0.0, float(points[-1].timestamp_s) - float(points[0].timestamp_s)), 3)
    return {
        "count_observations": len(points),
        "mean_occupancy": round(statistics.fmean(occ_vals), 3),
        "peak_occupancy": round(max(occ_vals), 3),
        "min_occupancy": round(min(occ_vals), 3),
        "latest_occupancy": round(occ_vals[-1], 3),
        "latest_rate_of_change_per_s": round(last_rate, 4) if last_rate is not None else None,
        "span_s": span,
        "mean_stagnant_ratio": round(statistics.fmean(stag_vals), 4) if stag_vals else None,
        "physical_calibrated": 1 if calibrated else 0,
    }


def _live_rows_for_session(session_id: UUID, identity: Identity) -> tuple[list[dict[str, Any]], bool, str | None]:
    store = security_store()
    if not store.permits(identity, "live", str(session_id)):
        raise HTTPException(404, "Live session not found.")
    sess = session_if_present(str(session_id))
    calibrated = False
    camera_id = None
    rows: list[dict[str, Any]] = []
    if sess is not None:
        snap = sess.snapshot(include_frame=False)
        calibrated = bool(snap.get("metadata", {}).get("calibration") == "PHYSICAL")
        camera_id = snap.get("camera_id")
    rec_root = _recording(session_id)
    obs_path = rec_root / "observations.jsonl"
    sess_path = rec_root / "session.json"
    if sess_path.is_file():
        try:
            meta = json.loads(sess_path.read_text(encoding="utf-8"))
            calibrated = calibrated or bool(meta.get("metadata", {}).get("calibration") == "PHYSICAL")
            camera_id = camera_id or meta.get("camera_id")
        except (ValueError, OSError):
            pass
    if obs_path.is_file():
        rows = list(_iter_observations_jsonl(obs_path))
    elif sess is None:
        raise HTTPException(404, "Completed live recording not found.")
    return rows, calibrated, camera_id


@router.get("/analyze", response_model=PredictiveAnalysisResponse)
def analyze_predictive_timeline(
    request: Request,
    job_id: UUID | None = Query(default=None),
    session_id: UUID | None = Query(default=None),
    camera_id: UUID | None = Query(default=None),
    zone_id: str | None = Query(default=None, max_length=64),
    horizon_s: float = Query(default=15.0, ge=5.0, le=30.0),
    step_s: float = Query(default=5.0, ge=1.0, le=10.0),
    z_threshold: float = Query(default=2.8, ge=1.5, le=6.0),
    persistence_s: float = Query(default=1.5, ge=0.0, le=60.0),
) -> PredictiveAnalysisResponse:
    """Run causal short-horizon statistical trend extrapolation and anomaly analysis for a job, session, or camera."""
    _require_local(request)
    identity = actor(request)
    provided = sum(1 for item in (job_id, session_id, camera_id) if item is not None)
    if provided != 1:
        raise HTTPException(422, "Specify exactly one of job_id, session_id, or camera_id.")

    store = security_store()
    if job_id is not None:
        job_str = str(job_id)
        if not store.permits(identity, "job", job_str):
            raise HTTPException(404, "Job not found.")
        record = _completed_job(job_str)
        if record.result is None:
            raise HTTPException(409, "Job has no completed timeline yet.")
        calibrated = bool(record.result.calibration and record.result.calibration.is_calibrated)
        fps = float(record.result.metadata.fps or 25.0) if record.result.metadata else 25.0
        features, gaps, dropped = extract_features_from_job(
            record.result.timeline,
            fps=fps,
            zone_id=zone_id,
            calibrated=calibrated,
        )
        source_kind = "job"
        artifact_id = job_str
        resolved_cam = None
    else:
        resolved_cam = str(camera_id) if camera_id else None
        target_sid = session_id
        if camera_id is not None:
            cam = store.cameras.get_camera(identity, str(camera_id))
            if cam is None:
                raise HTTPException(404, "Camera not found.")
            last_sid = cam.get("last_session_id")
            if not last_sid:
                return PredictiveAnalysisResponse(
                    source_kind="live",
                    artifact_id=str(camera_id),
                    camera_id=str(camera_id),
                    zone_id=zone_id,
                    calibrated=False,
                    experimental_notice=PREDICTIVE_DISCLAIMER,
                    contiguous_observations=0,
                    gap_count=0,
                    stale_or_invalid_dropped=0,
                    historical_summary=_summarize_history([], False),
                    history=[],
                    forecast=forecast_short_horizon([], horizon_s=horizon_s, step_s=step_s, scope_kind="zone" if zone_id else "scene", scope_id=zone_id),
                    anomalies=[],
                    disclosures=[PREDICTIVE_DISCLAIMER, "Camera has no recorded monitoring session yet."],
                )
            target_sid = UUID(str(last_sid))
        assert target_sid is not None
        rows, calibrated, sess_cam = _live_rows_for_session(target_sid, identity)
        resolved_cam = resolved_cam or sess_cam
        features, gaps, dropped = extract_features_from_live_rows(
            rows,
            zone_id=zone_id,
            calibrated=calibrated,
        )
        source_kind = "live"
        artifact_id = str(target_sid)

    forecast = forecast_short_horizon(
        features,
        horizon_s=horizon_s,
        step_s=step_s,
        scope_kind="zone" if zone_id else "scene",
        scope_id=zone_id,
    )
    anomalies = detect_temporal_anomalies(
        features,
        artifact_id=artifact_id,
        z_threshold=z_threshold,
        persistence_s=persistence_s,
        calibrated=calibrated,
    )
    disclosures = [
        PREDICTIVE_DISCLAIMER,
        (
            "Spatial calibration is active for this stream; physical density/speed values reflect configured ground-plane transforms."
            if calibrated
            else "Spatial calibration is unavailable; predictions and anomalies operate solely on image-space occupancy and movement proxies."
        ),
    ]
    return PredictiveAnalysisResponse(
        source_kind=source_kind,  # type: ignore[arg-type]
        artifact_id=artifact_id,
        camera_id=resolved_cam,
        zone_id=zone_id,
        calibrated=calibrated,
        experimental_notice=PREDICTIVE_DISCLAIMER,
        contiguous_observations=forecast.contiguous_points,
        gap_count=gaps,
        stale_or_invalid_dropped=dropped,
        historical_summary=_summarize_history(features, calibrated),
        history=features,
        forecast=forecast,
        anomalies=anomalies,
        disclosures=disclosures,
    )


@router.get("/evaluation", response_model=PredictiveEvaluationReport)
def get_predictive_evaluation(request: Request) -> PredictiveEvaluationReport:
    """Return the reproducible MOT20 & PETS2009 chronological baseline benchmark report."""
    _require_local(request)
    _ = actor(request)
    if _EVAL_CACHE_PATH.is_file():
        try:
            payload = json.loads(_EVAL_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and math.isfinite(float(payload.get("generated_at", 0.0))):
                return PredictiveEvaluationReport.model_validate(payload)
        except (ValueError, OSError):
            pass
    return run_predictive_benchmark(workspace_root=Path.cwd(), output_path=_EVAL_CACHE_PATH)


@router.post("/evaluation/run", response_model=PredictiveEvaluationReport)
def rerun_predictive_evaluation(request: Request) -> PredictiveEvaluationReport:
    """Regenerate the deterministic MOT20 & PETS2009 chronological predictive benchmark report."""
    _require_local(request)
    identity = actor(request)
    if identity.role not in {"admin", "operator"}:
        raise HTTPException(403, "Operator access required.")
    return run_predictive_benchmark(workspace_root=Path.cwd(), output_path=_EVAL_CACHE_PATH)
