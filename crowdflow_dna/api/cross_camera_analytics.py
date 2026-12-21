"""Authorized cross-camera event normalization, temporal correlation, coverage, and CSV export."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal
from uuid import NAMESPACE_URL, uuid5

from crowdflow_dna.api.cross_camera_models import (
    AvailableCameraSummary,
    CameraAvailabilityMetrics,
    CameraLastTestSummary,
    ClockProvenance,
    CorrelationMember,
    CorrelationRuleId,
    CrossCameraCorrelationGroup,
    CrossCameraCorrelationResponse,
    CrossCameraCoverageResponse,
    CrossCameraEventItem,
    CrossCameraTimelineResponse,
    EventCategory,
    EventSeverity,
    FreshnessBasis,
    ObservationGapInterval,
)
from crowdflow_dna.api.jobs.manager import get_job_manager
from crowdflow_dna.api.routes.live import active_camera_sessions_snapshot, camera_session_snapshot
from crowdflow_dna.api.security import Identity, security_store

_ACTIVE_STATES = {"connecting", "streaming", "reconnecting", "paused", "stopping"}
_TERMINAL_STATES = {"completed", "stopped", "failed"}
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_URL_SECRET_RE = re.compile(r"(?:rtsp|https?)://\S+", re.IGNORECASE)
_MAX_INCIDENT_SCAN = 1000
_MAX_RECORDING_EVENT_SCAN = 200


def _live_root() -> Path:
    return Path(os.environ.get("CROWDDNA_LIVE_RECORDING_ROOT", "data/live"))


def _redact_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = _URL_SECRET_RE.sub("[redacted-source]", str(value))
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", cleaned).strip()
    return cleaned or None


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _normalize_monitoring_source(source_kind: str | None) -> str:
    if source_kind == "webcam":
        return "local"
    if source_kind in {"rtsp", "http", "replay"}:
        return source_kind
    return "camera"


def _live_drilldown(
    artifact_id: str,
    *,
    camera_id: str | None,
    camera_deleted: bool,
    source_kind: str | None,
) -> dict[str, str | None]:
    src = _normalize_monitoring_source(source_kind)
    return {
        "monitoring_url": f"/monitoring?source={src}&session={artifact_id}",
        "wall_url": f"/wall?camera={camera_id}" if camera_id and not camera_deleted else "/wall",
        "report_url": f"/reports?session={artifact_id}",
        "analytics_url": f"/analytics?session={artifact_id}",
    }


def _job_drilldown(job_id: str) -> dict[str, str | None]:
    return {
        "monitoring_url": f"/monitoring?job_id={job_id}",
        "wall_url": None,
        "report_url": f"/reports?job_id={job_id}",
        "analytics_url": f"/analytics?job_id={job_id}",
    }


def _derive_camera_status(cam: dict[str, Any]) -> str:
    if not cam["enabled"]:
        return "disabled"
    active_session, snap = camera_session_snapshot(cam["id"], cam.get("last_session_id"))
    obs = snap.get("observation") if snap else None
    sess_state = snap.get("state") if snap else None
    if active_session is not None and snap is not None and sess_state in _ACTIVE_STATES:
        if sess_state == "streaming":
            return "streaming" if bool(obs and obs.get("fresh") is True) else "stale"
        if sess_state in {"connecting", "reconnecting", "paused"}:
            return str(sess_state)
        return "unmonitored"
    if snap is not None and sess_state == "failed":
        return "failed"
    if cam.get("last_session_id") or snap is not None:
        return "unmonitored"
    return "registered"


def _merge_session_records(
    identity: Identity,
    *,
    cameras_by_id: dict[str, dict[str, Any]],
    visible_live: set[str],
    camera_ids: Sequence[str] | None,
    start_at: float | None,
    end_at: float | None,
) -> dict[str, dict[str, Any]]:
    store = security_store()
    persisted = store.cameras.list_session_history(
        identity, camera_ids=camera_ids, start_at=start_at, end_at=end_at
    )
    merged: dict[str, dict[str, Any]] = {}
    for row in persisted:
        sid = row["session_id"]
        if sid not in visible_live:
            continue
        merged[sid] = dict(row)

    allowed_cams = set(camera_ids) if camera_ids is not None else None
    now = time.time()

    for active in active_camera_sessions_snapshot(identity):
        sid = active["session_id"]
        cam_id = active.get("camera_id")
        if allowed_cams is not None and cam_id not in allowed_cams:
            continue
        s_start = float(active["started_at"])
        snap = active.get("snapshot") or {}
        obs = snap.get("observation") or {}
        state = str(active.get("final_state", snap.get("state", "ready")))
        if state == "streaming" and obs and obs.get("fresh") is False:
            state = "stale"
        s_end = active.get("ended_at") or (now if state not in _TERMINAL_STATES else active.get("last_observed_at") or s_start)
        if end_at is not None and s_start > end_at:
            continue
        if start_at is not None and float(s_end) < start_at:
            continue
        prior = merged.get(sid, {})
        merged[sid] = {
            **prior,
            **active,
            "final_state": state,
            "ended_at": active.get("ended_at") or prior.get("ended_at"),
            "is_active": state not in _TERMINAL_STATES,
        }

    # Include pre-M9.9D or unassigned disk recordings owned by identity if not yet in merged.
    session_cam_map = store.cameras.session_camera_map(identity)
    root = _live_root()
    if root.is_dir():
        for session_file in sorted(root.glob("*/session.json")):
            if session_file.parent.is_symlink() or session_file.is_symlink():
                continue
            sid = session_file.parent.name
            if sid not in visible_live or sid in merged:
                continue
            try:
                data = json.loads(session_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            cam_id = data.get("camera_id") or (session_cam_map.get(sid) or {}).get("camera_id")
            if allowed_cams is not None and cam_id not in allowed_cams:
                continue
            s_start = _finite_float(data.get("created_at")) or 0.0
            try:
                s_end = float(session_file.stat().st_mtime)
            except OSError:
                s_end = s_start
            if end_at is not None and s_start > end_at:
                continue
            if start_at is not None and s_end < start_at:
                continue
            cfg = data.get("config") or {}
            meta = data.get("metadata") or {}
            metrics = data.get("metrics") or {}
            src = data.get("source") or {}
            merged[sid] = {
                "session_id": sid,
                "camera_id": cam_id,
                "source_id": src.get("id", "unknown"),
                "source_kind": src.get("kind", "unknown"),
                "started_at": s_start,
                "ended_at": s_end,
                "last_observed_at": (data.get("observation") or {}).get("captured_at") or s_end,
                "final_state": data.get("state", "stopped"),
                "timestamp_origin": meta.get("timestamp_origin", "frame_receipt"),
                "source_fps": meta.get("source_fps"),
                "configured_interval": int(cfg.get("interval", 3)),
                "stale_after_s": float(cfg.get("stale_after_s", 1.0)),
                "gap_reset_s": float(cfg.get("gap_reset_s", 2.0)),
                "recording_enabled": bool((data.get("recording") or {}).get("enabled", cfg.get("recording", False))),
                "captured_frames": int(metrics.get("captured_frames", 0)),
                "analyzed_frames": int(metrics.get("analyzed_frames", 0)),
                "dropped_frames": int(metrics.get("dropped_frames", 0)),
                "overwritten_before_analysis": int(metrics.get("overwritten_before_analysis", 0)),
                "expired_before_analysis": int(metrics.get("expired_before_analysis", 0)),
                "fresh_observations": None,
                "total_observations": None,
                "reconnect_count": 0,
                "gap_count": 0,
                "max_gap_s": None,
                "last_error": None,
                "events": data.get("events") or [],
                "is_active": False,
            }

    for sid, rec in merged.items():
        if not rec.get("is_active") and not rec.get("events"):
            session_file = root / sid / "session.json"
            if session_file.is_file() and not session_file.parent.is_symlink() and not session_file.is_symlink():
                try:
                    data = json.loads(session_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    data = {}
                disk_events = data.get("events")
                if isinstance(disk_events, list) and disk_events:
                    rec["events"] = disk_events
        cam_id = rec.get("camera_id")
        if cam_id is None and sid in session_cam_map:
            cam_id = session_cam_map[sid]["camera_id"]
            rec["camera_id"] = cam_id
        if cam_id and cam_id in cameras_by_id:
            cam = cameras_by_id[cam_id]
            rec["camera_name"] = cam["display_name"]
            rec["camera_deleted"] = False
            rec["location"] = cam["location"]
            rec["tags"] = cam["tags"]
        elif cam_id:
            rec["camera_name"] = "(Deleted camera)"
            rec["camera_deleted"] = True
            rec["location"] = ""
            rec["tags"] = []
        else:
            rec["camera_name"] = None
            rec["camera_deleted"] = False
            rec["location"] = ""
            rec["tags"] = []
    return merged


def _scan_recording_observations(
    session_id: str,
    *,
    gap_reset_s: float,
    window_start: float | None = None,
    window_end: float | None = None,
) -> dict[str, Any] | None:
    obs_path = _live_root() / session_id / "observations.jsonl"
    if obs_path.parent.is_symlink() or obs_path.is_symlink() or not obs_path.is_file():
        return None
    total = 0
    fresh = 0
    count_sum = 0
    count_n = 0
    peak_count: int | None = None
    latest_fresh_count: int | None = None
    latest_fresh_at: float | None = None
    last_observed_at: float | None = None
    prev_ts: float | None = None
    prev_wall: float | None = None
    gaps: list[ObservationGapInterval] = []
    events: list[dict[str, Any]] = []

    try:
        with obs_path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                captured_at = _finite_float(row.get("captured_at"))
                if captured_at is not None:
                    last_observed_at = max(last_observed_at, captured_at) if last_observed_at is not None else captured_at
                in_window = True
                if captured_at is not None and window_start is not None and captured_at < window_start:
                    in_window = False
                if captured_at is not None and window_end is not None and captured_at > window_end:
                    in_window = False

                ts = _finite_float(row.get("timestamp_s"))
                obs_gap = _finite_float(row.get("observed_interval_s"))
                if in_window:
                    total += 1
                    is_fresh = bool(row.get("fresh"))
                    if is_fresh:
                        fresh += 1
                    est = row.get("estimated_count")
                    if est is not None and not isinstance(est, bool):
                        try:
                            est_int = int(est)
                        except (TypeError, ValueError):
                            est_int = None
                        if est_int is not None and est_int >= 0:
                            count_sum += est_int
                            count_n += 1
                            peak_count = max(peak_count, est_int) if peak_count is not None else est_int
                            if is_fresh and (
                                latest_fresh_at is None
                                or (captured_at is not None and captured_at >= latest_fresh_at)
                            ):
                                latest_fresh_count = est_int
                                latest_fresh_at = captured_at

                    gap_dur: float | None = None
                    if obs_gap is not None and obs_gap > gap_reset_s:
                        gap_dur = obs_gap
                    elif prev_ts is not None and ts is not None and ts - prev_ts > gap_reset_s:
                        gap_dur = ts - prev_ts
                    elif prev_wall is not None and captured_at is not None and captured_at - prev_wall > gap_reset_s:
                        gap_dur = captured_at - prev_wall
                    if gap_dur is not None and captured_at is not None:
                        start_u = prev_wall if prev_wall is not None else max(0.0, captured_at - gap_dur)
                        gaps.append(
                            ObservationGapInterval(
                                start_at_unix=start_u,
                                end_at_unix=captured_at,
                                duration_s=round(gap_dur, 3),
                                session_id=session_id,
                                reason="observed_interval_exceeded",
                            )
                        )
                prev_ts = ts if ts is not None else prev_ts
                prev_wall = captured_at if captured_at is not None else prev_wall

                row_events = row.get("events")
                if isinstance(row_events, list) and len(events) < _MAX_RECORDING_EVENT_SCAN:
                    for ev in row_events:
                        if isinstance(ev, dict) and len(events) < _MAX_RECORDING_EVENT_SCAN:
                            events.append(ev)
    except OSError:
        return None

    return {
        "total": total,
        "fresh": fresh,
        "count_sum": count_sum,
        "count_n": count_n,
        "peak_count": peak_count,
        "latest_fresh_count": latest_fresh_count,
        "latest_fresh_at": latest_fresh_at,
        "last_observed_at": last_observed_at,
        "gaps": gaps,
        "events": events,
    }


def _map_operational_incident(inc_type: str) -> tuple[EventCategory, EventSeverity]:
    if inc_type in {"Restricted entry", "Restricted presence"}:
        return "zone_alert", "critical"
    if inc_type == "Capacity exceeded":
        return "zone_alert", "warning"
    if inc_type in {"Entry", "Exit"}:
        return "zone_alert", "info"
    if inc_type in {"A → B", "B → A"}:
        return "line_crossing", "info"
    return "bookmark", "info"


def _fetch_all_operational_incidents(identity: Identity) -> list[dict[str, Any]]:
    ops = security_store().operations
    is_admin = identity.role == "admin"
    collected: list[dict[str, Any]] = []
    before = 4_102_444_800.0
    before_key: str | None = None
    while len(collected) < _MAX_INCIDENT_SCAN:
        batch = ops.incidents(identity.username, is_admin, before, 200, before_key)
        if not batch:
            break
        collected.extend(batch)
        if len(batch) < 200:
            break
        last = batch[-1]
        before = float(last["created_at"])
        before_key = f"{last['kind']}/{last['artifact']}/{last['id']}"
    return collected[:_MAX_INCIDENT_SCAN]


def _collect_events_and_context(
    identity: Identity,
    *,
    camera_ids: Sequence[str] | None = None,
    start_at: float | None = None,
    end_at: float | None = None,
    include_offline: bool = True,
) -> tuple[
    list[tuple[CrossCameraEventItem, float]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    store = security_store()
    cameras = store.cameras.list_cameras(identity)
    cameras_by_id = {cam["id"]: cam for cam in cameras}
    visible_live = store.visible(identity, "live")
    visible_jobs = store.visible(identity, "job")
    allowed_cams = set(camera_ids) if camera_ids is not None else None

    sessions = _merge_session_records(
        identity,
        cameras_by_id=cameras_by_id,
        visible_live=visible_live,
        camera_ids=camera_ids,
        start_at=start_at,
        end_at=end_at,
    )
    session_cam_map = store.cameras.session_camera_map(identity)

    recording_cache: dict[str, dict[str, Any] | None] = {}
    for sid, rec in sessions.items():
        recording_cache[sid] = _scan_recording_observations(
            sid,
            gap_reset_s=float(rec.get("gap_reset_s", 2.0)),
            window_start=start_at,
            window_end=end_at,
        )

    events_by_id: dict[str, tuple[CrossCameraEventItem, float]] = {}

    def _add_event(item: CrossCameraEventItem, sort_ts: float) -> None:
        if item.event_id not in events_by_id:
            events_by_id[item.event_id] = (item, sort_ts)

    # 1. Operational incidents (zone alerts, line crossings, bookmarks across live & offline jobs)
    job_created_lookup: dict[str, float] = {}
    jobs = get_job_manager().list_jobs(summary=False, visible=visible_jobs)
    for job in jobs:
        job_created_lookup[job.job_id] = job.created_at.timestamp()

    for inc in _fetch_all_operational_incidents(identity):
        kind = inc["kind"]
        artifact = inc["artifact"]
        if kind == "live":
            if artifact not in visible_live:
                continue
            sess = sessions.get(artifact)
            cam_info = session_cam_map.get(artifact)
            cam_id = (sess or cam_info or {}).get("camera_id")
            if allowed_cams is not None and cam_id not in allowed_cams:
                continue
            if cam_id and cam_id in cameras_by_id:
                cam_name: str | None = cameras_by_id[cam_id]["display_name"]
                cam_deleted = False
                src_kind_val = cameras_by_id[cam_id]["source_kind"]
            elif cam_id:
                cam_name = "(Deleted camera)"
                cam_deleted = True
                src_kind_val = (sess or cam_info or {}).get("source_kind", "unknown")
            else:
                cam_name = None
                cam_deleted = False
                src_kind_val = (sess or {}).get("source_kind", "unknown")

            source_kind: Literal["camera_live", "live_unassigned", "offline_job"] = (
                "camera_live" if cam_id else "live_unassigned"
            )
            ts_origin = (sess or {}).get("timestamp_origin", "frame_receipt")
            clock_prov: ClockProvenance = (
                "session_aligned_replay"
                if ts_origin == "nominal_file_grid"
                else "checkpoint_ingest_time"
            )
            occurred_at = _finite_float(inc.get("created_at"))
            sort_ts = occurred_at or 0.0
            session_state = (sess or {}).get("final_state")
            drilldown = _live_drilldown(
                artifact,
                camera_id=cam_id,
                camera_deleted=cam_deleted,
                source_kind=src_kind_val,
            )
        else:
            if not include_offline or allowed_cams is not None:
                continue
            if artifact not in visible_jobs:
                continue
            source_kind = "offline_job"
            cam_id = None
            cam_name = None
            cam_deleted = False
            clock_prov = "source_media_clock"
            occurred_at = None
            sort_ts = job_created_lookup.get(artifact) or _finite_float(inc.get("created_at")) or 0.0
            session_state = None
            drilldown = _job_drilldown(artifact)

        category, severity = _map_operational_incident(str(inc.get("type", "")))
        shape_name = _redact_text(str(inc.get("shape") or "Scene")) or "Scene"
        inc_type = str(inc.get("type", "Incident"))
        summary = f"{inc_type} on {shape_name}"
        if inc.get("track") is not None:
            summary += f" (track #{inc['track']})"
        note_text = _redact_text(inc.get("note"))
        inc_id = str(inc["id"])
        evidence_url = (
            f"/api/operations/{kind}/{artifact}/incidents/{inc_id}/evidence"
            if inc.get("evidence_sha256")
            else None
        )
        _add_event(
            CrossCameraEventItem(
                event_id=f"ops:{kind}:{artifact}:{inc_id}",
                category=category,
                severity=severity,
                event_type=inc_type,
                source_kind=source_kind,
                camera_id=cam_id,
                camera_name=cam_name,
                camera_deleted=cam_deleted,
                artifact_kind=kind,
                artifact_id=artifact,
                session_state=session_state,
                occurred_at_unix=occurred_at,
                clock_provenance=clock_prov,
                stream_time_s=_finite_float(inc.get("time")),
                frame=int(inc["frame"]) if inc.get("frame") is not None else None,
                epoch=int(inc["epoch"]) if inc.get("epoch") is not None else None,
                revision=int(inc["revision"]) if inc.get("revision") is not None else None,
                experimental=False,
                summary=summary,
                note=note_text,
                incident_path=f"/api/operations/{kind}/{artifact}/incidents/{inc_id}",
                drilldown=drilldown,
                evidence_url=evidence_url,
            ),
            sort_ts,
        )

    # 2. Live session lifecycle and experimental indicator events
    for sid, sess in sessions.items():
        cam_id = sess.get("camera_id")
        cam_name = sess.get("camera_name")
        cam_deleted = bool(sess.get("camera_deleted", False))
        src_kind_val = sess.get("source_kind", "unknown")
        ts_origin = sess.get("timestamp_origin", "frame_receipt")
        source_kind_ev: Literal["camera_live", "live_unassigned"] = (
            "camera_live" if cam_id else "live_unassigned"
        )
        drilldown = _live_drilldown(
            sid,
            camera_id=cam_id,
            camera_deleted=cam_deleted,
            source_kind=src_kind_val,
        )
        combined_events: list[dict[str, Any]] = []
        if isinstance(sess.get("events"), list):
            combined_events.extend(sess["events"])
        rec_scan = recording_cache.get(sid)
        if rec_scan and isinstance(rec_scan.get("events"), list):
            combined_events.extend(rec_scan["events"])

        for idx, ev in enumerate(combined_events):
            if not isinstance(ev, dict):
                continue
            ev_type = ev.get("type")
            if ev_type == "session":
                state = str(ev.get("state", "unknown"))
                at_unix = _finite_float(ev.get("at"))
                sev: EventSeverity = (
                    "critical"
                    if state == "failed"
                    else "warning" if state in {"reconnecting", "paused", "stale"} else "info"
                )
                detail = _redact_text(ev.get("detail"))
                summary = detail or f"Live stream transitioned to {state}"
                eid = f"sess:{sid}:{state}:{round(at_unix, 3) if at_unix is not None else idx}"
                _add_event(
                    CrossCameraEventItem(
                        event_id=eid,
                        category="session_lifecycle",
                        severity=sev,
                        event_type=f"session_{state}",
                        source_kind=source_kind_ev,
                        camera_id=cam_id,
                        camera_name=cam_name,
                        camera_deleted=cam_deleted,
                        artifact_kind="live",
                        artifact_id=sid,
                        session_state=state,
                        occurred_at_unix=at_unix,
                        clock_provenance="wall_clock_receipt",
                        experimental=False,
                        summary=summary,
                        drilldown=drilldown,
                    ),
                    at_unix or float(sess.get("started_at", 0.0)),
                )
            elif ev_type == "experimental_crowd_observation":
                indicator = ev.get("indicator") if isinstance(ev.get("indicator"), dict) else {}
                ind_id = str(indicator.get("indicator_id") or indicator.get("name") or "IND_EXPERIMENTAL")
                ind_name = str(indicator.get("name") or ind_id)
                ind_state = str(indicator.get("state") or "ELEVATED")
                ind_expl = _redact_text(indicator.get("explanation")) or "Experimental indicator threshold exceeded."
                sev = "critical" if ind_state == "CRITICAL" else "warning" if ind_state == "HIGH" else "info"
                captured_at = _finite_float(ev.get("captured_at"))
                stream_t = _finite_float(ev.get("timestamp_s"))
                clock_prov = (
                    "session_aligned_replay"
                    if ts_origin == "nominal_file_grid"
                    else "wall_clock_receipt"
                )
                eid = f"ind:{sid}:{ind_id}:{round(stream_t, 3) if stream_t is not None else idx}"
                _add_event(
                    CrossCameraEventItem(
                        event_id=eid,
                        category="experimental_indicator",
                        severity=sev,
                        event_type=ind_id,
                        source_kind=source_kind_ev,
                        camera_id=cam_id,
                        camera_name=cam_name,
                        camera_deleted=cam_deleted,
                        artifact_kind="live",
                        artifact_id=sid,
                        session_state=sess.get("final_state"),
                        occurred_at_unix=captured_at,
                        clock_provenance=clock_prov,
                        stream_time_s=stream_t,
                        experimental=True,
                        summary=f"{ind_name} ({ind_state}): {ind_expl}",
                        drilldown=drilldown,
                    ),
                    captured_at or float(sess.get("started_at", 0.0)),
                )

        if sess.get("final_state") == "stale":
            stale_at = _finite_float(sess.get("last_observed_at"))
            if stale_at is not None:
                stale_at += float(sess.get("stale_after_s", 1.0))
            else:
                stale_at = time.time()
            _add_event(
                CrossCameraEventItem(
                    event_id=f"sess:{sid}:stale",
                    category="session_lifecycle",
                    severity="warning",
                    event_type="session_stale",
                    source_kind=source_kind_ev,
                    camera_id=cam_id,
                    camera_name=cam_name,
                    camera_deleted=cam_deleted,
                    artifact_kind="live",
                    artifact_id=sid,
                    session_state="stale",
                    occurred_at_unix=stale_at,
                    clock_provenance="wall_clock_receipt",
                    experimental=False,
                    summary="Live observation buffer exceeded stale freshness threshold.",
                    drilldown=drilldown,
                ),
                stale_at,
            )

    # 3. Offline job experimental indicators
    if include_offline and allowed_cams is None:
        for job in jobs:
            if not job.result or not job.result.active_indicators:
                continue
            job_ts = job.created_at.timestamp()
            drilldown = _job_drilldown(job.job_id)
            safe_file = Path(job.source_filename.replace("\\", "/")).name if job.source_filename else "video"
            for idx, ind in enumerate(job.result.active_indicators):
                sev = "critical" if ind.state == "CRITICAL" else "warning" if ind.state == "HIGH" else "info"
                expl = _redact_text(ind.explanation) or "Experimental offline indicator triggered."
                _add_event(
                    CrossCameraEventItem(
                        event_id=f"jobind:{job.job_id}:{ind.indicator_id}:{idx}",
                        category="experimental_indicator",
                        severity=sev,
                        event_type=ind.indicator_id,
                        source_kind="offline_job",
                        camera_id=None,
                        camera_name=None,
                        camera_deleted=False,
                        artifact_kind="job",
                        artifact_id=job.job_id,
                        session_state=None,
                        occurred_at_unix=None,
                        clock_provenance="source_media_clock",
                        stream_time_s=_finite_float(ind.timestamp_s),
                        experimental=True,
                        summary=f"{ind.name} ({ind.state}) in {safe_file}: {expl}",
                        drilldown=drilldown,
                    ),
                    job_ts,
                )

    # 4. Camera connectivity probe events
    for cam in cameras:
        cam_id = cam["id"]
        if allowed_cams is not None and cam_id not in allowed_cams:
            continue
        test_at = _finite_float(cam.get("last_test_at"))
        if test_at is None:
            continue
        ok = bool(cam.get("last_test_ok"))
        summary = _redact_text(cam.get("last_test_summary")) or (
            "Connection test succeeded." if ok else "Connection test failed."
        )
        session_ref = cam.get("last_session_id")
        src_kind_val = cam.get("source_kind", "unknown")
        drilldown = {
            "monitoring_url": (
                f"/monitoring?source={_normalize_monitoring_source(src_kind_val)}&session={session_ref}"
                if session_ref
                else f"/monitoring?source={_normalize_monitoring_source(src_kind_val)}"
            ),
            "wall_url": f"/wall?camera={cam_id}",
            "report_url": f"/reports?session={session_ref}" if session_ref else None,
            "analytics_url": f"/analytics?kind=live&artifact={session_ref}" if session_ref else None,
        }
        _add_event(
            CrossCameraEventItem(
                event_id=f"conn:{cam_id}:{round(test_at, 3)}",
                category="connectivity",
                severity="info" if ok else "warning",
                event_type="connection_test_ok" if ok else "connection_test_failed",
                source_kind="camera_live",
                camera_id=cam_id,
                camera_name=cam["display_name"],
                camera_deleted=False,
                artifact_kind="live",
                artifact_id=session_ref or cam_id,
                session_state=None,
                occurred_at_unix=test_at,
                clock_provenance="wall_clock_receipt",
                experimental=False,
                summary=summary,
                drilldown=drilldown,
            ),
            test_at,
        )

    # Filter by time window
    filtered: list[tuple[CrossCameraEventItem, float]] = []
    for item, sort_ts in events_by_id.values():
        ts_check = item.occurred_at_unix if item.occurred_at_unix is not None else sort_ts
        if start_at is not None and ts_check < start_at:
            continue
        if end_at is not None and ts_check > end_at:
            continue
        filtered.append((item, sort_ts))

    filtered.sort(
        key=lambda pair: (
            1 if pair[0].occurred_at_unix is not None else 0,
            pair[0].occurred_at_unix if pair[0].occurred_at_unix is not None else pair[1],
            pair[0].event_id,
        ),
        reverse=True,
    )
    return filtered, cameras, sessions, recording_cache


def collect_cross_camera_events(
    identity: Identity,
    *,
    camera_ids: Sequence[str] | None = None,
    categories: Sequence[EventCategory] | None = None,
    severities: Sequence[EventSeverity] | None = None,
    source_kinds: Sequence[str] | None = None,
    search: str | None = None,
    start_at: float | None = None,
    end_at: float | None = None,
    include_offline: bool = True,
    limit: int = 200,
    offset: int = 0,
) -> CrossCameraTimelineResponse:
    """Collect, normalize, authorize, and paginate cross-camera timeline events."""
    pairs, cameras, sessions, _ = _collect_events_and_context(
        identity,
        camera_ids=camera_ids,
        start_at=start_at,
        end_at=end_at,
        include_offline=include_offline,
    )
    cameras_by_id = {cam["id"]: cam for cam in cameras}
    cat_set = set(categories) if categories else None
    sev_set = set(severities) if severities else None
    sk_set = {s.strip().lower() for s in source_kinds if s.strip()} if source_kinds else None
    needle = search.strip().lower() if search and search.strip() else None

    events: list[CrossCameraEventItem] = []
    for item, _ in pairs:
        if cat_set is not None and item.category not in cat_set:
            continue
        if sev_set is not None and item.severity not in sev_set:
            continue
        cam_meta = cameras_by_id.get(item.camera_id or "")
        sess_meta = sessions.get(item.artifact_id) if item.artifact_kind == "live" else None
        stream_kind = (
            (cam_meta or sess_meta or {}).get("source_kind")
            or ("offline_job" if item.artifact_kind == "job" else "")
        )
        if sk_set is not None and item.source_kind.lower() not in sk_set and str(stream_kind).lower() not in sk_set:
            continue
        if needle is not None:
            haystack = " ".join(
                str(part)
                for part in (
                    item.summary,
                    item.note or "",
                    item.event_type,
                    item.camera_name or "",
                    item.artifact_id,
                    (cam_meta or {}).get("location", ""),
                    " ".join((cam_meta or {}).get("tags") or []),
                )
            ).lower()
            if needle not in haystack:
                continue
        events.append(item)
    available = [
        AvailableCameraSummary(
            id=cam["id"],
            display_name=cam["display_name"],
            location=cam["location"],
            tags=cam["tags"],
            status=_derive_camera_status(cam),
        )
        for cam in cameras
    ]
    notes = [
        "wall_clock_receipt / checkpoint_ingest_time events reflect local workstation receipt clocks.",
        "session_aligned_replay events originate from replay files aligned to session start.",
        "source_media_clock events belong to offline video jobs without verified wall-clock capture times.",
    ]
    return CrossCameraTimelineResponse(
        events=events[offset : offset + limit],
        total=len(events),
        available_cameras=available,
        clock_provenance_notes=notes,
    )


def _cluster_sliding_window(
    candidates: list[tuple[CrossCameraEventItem, dict[str, Any]]],
    *,
    window_s: float,
    rule_id: CorrelationRuleId,
    rule_name: str,
    shared_location: str | None = None,
    shared_tag: str | None = None,
) -> list[CrossCameraCorrelationGroup]:
    ordered = sorted(
        candidates,
        key=lambda pair: (
            float(pair[0].occurred_at_unix or 0.0),
            pair[0].camera_id or "",
            pair[0].event_id,
        ),
    )
    groups: list[CrossCameraCorrelationGroup] = []
    idx = 0
    n = len(ordered)
    while idx < n:
        anchor_ts = float(ordered[idx][0].occurred_at_unix or 0.0)
        end_idx = idx
        while end_idx + 1 < n and float(ordered[end_idx + 1][0].occurred_at_unix or 0.0) - anchor_ts <= window_s:
            end_idx += 1

        slice_items = ordered[idx : end_idx + 1]
        distinct_cams = list(dict.fromkeys(ev.camera_id for ev, _ in slice_items if ev.camera_id))
        if len(distinct_cams) >= 2:
            members: list[CorrelationMember] = []
            cam_names: list[str] = []
            seen_names: set[str] = set()
            prov_counts: Counter[str] = Counter()
            all_tags_sets: list[set[str]] = []
            locs: set[str] = set()

            for ev, cam_meta in slice_items:
                if ev.camera_id is None or ev.occurred_at_unix is None:
                    continue
                cname = ev.camera_name or "(Deleted camera)"
                if cname not in seen_names:
                    seen_names.add(cname)
                    cam_names.append(cname)
                prov_counts[ev.clock_provenance] += 1
                if not ev.camera_deleted:
                    loc_val = str(cam_meta.get("location") or "").strip()
                    if loc_val:
                        locs.add(loc_val)
                    tags_val = {str(t).strip() for t in (cam_meta.get("tags") or []) if str(t).strip()}
                    all_tags_sets.append(tags_val)
                members.append(
                    CorrelationMember(
                        event_id=ev.event_id,
                        camera_id=ev.camera_id,
                        camera_name=cname,
                        camera_deleted=ev.camera_deleted,
                        category=ev.category,
                        severity=ev.severity,
                        event_type=ev.event_type,
                        artifact_id=ev.artifact_id,
                        occurred_at_unix=ev.occurred_at_unix,
                        clock_provenance=ev.clock_provenance,
                        stream_time_s=ev.stream_time_s,
                        experimental=ev.experimental,
                        summary=ev.summary,
                        drilldown=ev.drilldown,
                    )
                )

            w_start = min(m.occurred_at_unix for m in members)
            w_end = max(m.occurred_at_unix for m in members)
            resolved_loc = shared_location or (next(iter(locs)) if len(locs) == 1 else None)
            if shared_tag:
                resolved_tags = [shared_tag]
            elif all_tags_sets:
                resolved_tags = sorted(set.intersection(*all_tags_sets))
            else:
                resolved_tags = []

            corr_seed = f"{rule_id}:{'|'.join(m.event_id for m in members)}"
            corr_id = str(uuid5(NAMESPACE_URL, f"crowddna:corr:{corr_seed}"))
            prov_summary = {
                "counts": dict(sorted(prov_counts.items())),
                "includes_replay_aligned": prov_counts.get("session_aligned_replay", 0) > 0,
            }
            evidence_note = (
                f"Observed {len(members)} events across {len(distinct_cams)} cameras within "
                f"{round(w_end - w_start, 2)}s (window <= {window_s:.0f}s). "
                "Temporal co-occurrence only; no cross-camera person re-identification (Re-ID) is performed."
            )
            groups.append(
                CrossCameraCorrelationGroup(
                    correlation_id=corr_id,
                    rule_id=rule_id,
                    rule_name=rule_name,
                    classification="correlated_temporal_evidence",
                    window_start_unix=w_start,
                    window_end_unix=w_end,
                    span_s=round(max(0.0, w_end - w_start), 3),
                    camera_ids=distinct_cams,
                    camera_names=cam_names,
                    shared_location=resolved_loc,
                    shared_tags=resolved_tags,
                    evidence_note=evidence_note,
                    clock_provenance_summary=prov_summary,
                    members=members,
                )
            )
            idx = end_idx + 1
        else:
            idx += 1
    return groups


def correlate_cross_camera_events(
    identity: Identity,
    *,
    camera_ids: Sequence[str] | None = None,
    window_s: float = 30.0,
    start_at: float | None = None,
    end_at: float | None = None,
    include_offline: bool = True,
) -> CrossCameraCorrelationResponse:
    """Apply deterministic temporal correlation rules R1-R3 over live wall-clock events."""
    pairs, cameras, _, _ = _collect_events_and_context(
        identity,
        camera_ids=camera_ids,
        start_at=start_at,
        end_at=end_at,
        include_offline=include_offline,
    )
    cameras_by_id = {cam["id"]: cam for cam in cameras}
    all_events = [item for item, _ in pairs]

    excluded_offline_count = sum(1 for ev in all_events if ev.artifact_kind == "job")
    stale_excluded_count = sum(
        1
        for ev in all_events
        if ev.artifact_kind == "live" and (ev.occurred_at_unix is None or ev.session_state == "stale")
    )

    eligible: list[tuple[CrossCameraEventItem, dict[str, Any]]] = [
        (ev, cameras_by_id.get(ev.camera_id or "", {}))
        for ev in all_events
        if ev.artifact_kind == "live"
        and ev.occurred_at_unix is not None
        and ev.camera_id is not None
        and ev.session_state != "stale"
    ]

    # R1: Multi-camera temporal co-occurrence of warning/critical alerts or indicators
    r1_candidates = [
        pair
        for pair in eligible
        if pair[0].category in {"zone_alert", "experimental_indicator"}
        and pair[0].severity in {"critical", "warning"}
    ]
    r1_groups = _cluster_sliding_window(
        r1_candidates,
        window_s=window_s,
        rule_id="R1_multi_camera_temporal_window",
        rule_name="Multi-Camera Temporal Alert Co-occurrence",
    )

    # R2: Shared location or tag cluster within window_s
    r2_groups: list[CrossCameraCorrelationGroup] = []
    seen_r2_signatures: set[tuple[str, ...]] = set()
    r2_candidates = [
        pair
        for pair in eligible
        if not pair[0].camera_deleted
        and pair[0].severity in {"critical", "warning"}
        and pair[0].category
        in {"zone_alert", "line_crossing", "experimental_indicator", "session_lifecycle", "connectivity"}
    ]
    by_location: dict[str, list[tuple[CrossCameraEventItem, dict[str, Any]]]] = {}
    by_tag: dict[str, list[tuple[CrossCameraEventItem, dict[str, Any]]]] = {}
    for ev, cam_meta in r2_candidates:
        loc = str(cam_meta.get("location") or "").strip()
        if loc:
            by_location.setdefault(loc.lower(), []).append((ev, cam_meta))
        for tag in cam_meta.get("tags") or []:
            cleaned_tag = str(tag).strip()
            if cleaned_tag:
                by_tag.setdefault(cleaned_tag.lower(), []).append((ev, cam_meta))

    for _, bucket in sorted(by_location.items()):
        loc_label = str(bucket[0][1].get("location") or "").strip() or None
        for grp in _cluster_sliding_window(
            bucket,
            window_s=window_s,
            rule_id="R2_location_or_tag_cluster",
            rule_name="Shared Location or Tag Cluster",
            shared_location=loc_label,
        ):
            sig = tuple(m.event_id for m in grp.members)
            if sig not in seen_r2_signatures:
                seen_r2_signatures.add(sig)
                r2_groups.append(grp)

    for tag_key, bucket in sorted(by_tag.items()):
        tag_label = next(
            (
                str(t).strip()
                for _, cam_meta in bucket
                for t in (cam_meta.get("tags") or [])
                if str(t).strip().lower() == tag_key
            ),
            tag_key,
        )
        for grp in _cluster_sliding_window(
            bucket,
            window_s=window_s,
            rule_id="R2_location_or_tag_cluster",
            rule_name="Shared Location or Tag Cluster",
            shared_tag=tag_label,
        ):
            sig = tuple(m.event_id for m in grp.members)
            if sig not in seen_r2_signatures:
                seen_r2_signatures.add(sig)
                r2_groups.append(grp)

    # R3: Concurrent stream degradation / connectivity loss
    r3_candidates = [
        pair
        for pair in eligible
        if (
            pair[0].category == "session_lifecycle"
            and pair[0].event_type in {"session_failed", "session_reconnecting", "session_paused"}
        )
        or (pair[0].category == "connectivity" and pair[0].event_type == "connection_test_failed")
    ]
    r3_groups = _cluster_sliding_window(
        r3_candidates,
        window_s=window_s,
        rule_id="R3_concurrent_stream_degradation",
        rule_name="Concurrent Stream Degradation or Connectivity Loss",
    )

    groups = r1_groups + r2_groups + r3_groups
    groups.sort(key=lambda g: (-g.window_end_unix, g.rule_id, g.correlation_id))

    return CrossCameraCorrelationResponse(
        window_s=window_s,
        groups=groups,
        excluded_offline_count=excluded_offline_count,
        stale_excluded_count=stale_excluded_count,
        clock_provenance_summary=(
            "Correlations evaluate live wall-clock/receipt and session-aligned replay events only; "
            "offline jobs (source_media_clock) and stale/unverified buffers are excluded."
        ),
        limitations=[
            "Correlations represent temporal co-occurrence evidence only, never confirmed shared physical incidents.",
            "CrowdDNA does not perform cross-camera person re-identification (Re-ID).",
            "Offline video uploads use source_media_clock without verified wall-clock alignment and are excluded.",
            "Stale or unverified observation buffers are excluded from temporal correlation.",
        ],
    )


def _merge_intervals_duration(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    total = 0.0
    cur_start, cur_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += max(0.0, cur_end - cur_start)
            cur_start, cur_end = start, end
    total += max(0.0, cur_end - cur_start)
    return total


def compute_cross_camera_coverage(
    identity: Identity,
    *,
    camera_ids: Sequence[str] | None = None,
    start_at: float | None = None,
    end_at: float | None = None,
) -> CrossCameraCoverageResponse:
    """Compute strictly per-camera temporal monitoring availability, yield, freshness, and gaps."""
    now = time.time()
    w_end = end_at if end_at is not None else now
    w_start = start_at if start_at is not None else max(0.0, w_end - 86400.0)
    w_dur = max(0.0, w_end - w_start)

    pairs, cameras, sessions, recording_cache = _collect_events_and_context(
        identity,
        camera_ids=camera_ids,
        start_at=w_start,
        end_at=w_end,
        include_offline=False,
    )
    allowed_cams = set(camera_ids) if camera_ids is not None else None
    cameras_by_id = {cam["id"]: cam for cam in cameras}

    sessions_by_cam: dict[str, list[dict[str, Any]]] = {}
    for sess in sessions.values():
        cam_id = sess.get("camera_id")
        if not cam_id:
            continue
        if allowed_cams is not None and cam_id not in allowed_cams:
            continue
        sessions_by_cam.setdefault(cam_id, []).append(sess)

    events_by_cam: dict[str, list[CrossCameraEventItem]] = {}
    for item, _ in pairs:
        if item.camera_id:
            events_by_cam.setdefault(item.camera_id, []).append(item)

    target_cam_ids = list(
        dict.fromkeys(
            [cam["id"] for cam in cameras if allowed_cams is None or cam["id"] in allowed_cams]
            + sorted(cid for cid in sessions_by_cam if cid not in cameras_by_id)
        )
    )

    metrics_list: list[CameraAvailabilityMetrics] = []
    for cam_id in target_cam_ids:
        cam = cameras_by_id.get(cam_id)
        cam_deleted = cam is None
        cam_sessions = sessions_by_cam.get(cam_id, [])
        cam_sessions.sort(key=lambda s: float(s.get("started_at", 0.0)))

        intervals: list[tuple[float, float]] = []
        captured = analyzed = dropped = overwritten = expired = 0
        rec_total = rec_fresh = 0
        sess_total_obs = sess_fresh_obs = 0
        has_sess_fresh = False
        gap_intervals: list[ObservationGapInterval] = []
        extra_gap_count = 0
        max_gap: float | None = None
        failed_sessions = 0
        reconnect_events = 0
        count_sum = 0
        count_n = 0
        peak_count: int | None = None
        latest_fresh_count: int | None = None
        latest_fresh_at: float | None = None
        last_obs_at = _finite_float(cam.get("last_observed_at")) if cam else None
        source_fps_vals: list[float] = []

        cam_w_start = w_start
        if cam is not None:
            cam_created = _finite_float(cam.get("created_at"))
            if cam_created is not None and cam_created > cam_w_start:
                earliest_sess = min((float(s["started_at"]) for s in cam_sessions), default=cam_created)
                cam_w_start = min(w_end, max(w_start, min(cam_created, earliest_sess)))
        cam_w_dur = max(0.0, w_end - cam_w_start)

        for sess in cam_sessions:
            sid = sess["session_id"]
            s_start = float(sess["started_at"])
            s_state = str(sess.get("final_state", "stopped"))
            is_active = bool(sess.get("is_active"))
            s_end_raw = sess.get("ended_at")
            if s_end_raw is not None:
                s_end = float(s_end_raw)
            elif is_active:
                s_end = w_end
            else:
                s_end = float(sess.get("last_observed_at") or s_start)

            clamped_start = max(cam_w_start, s_start)
            clamped_end = min(w_end, s_end)
            if clamped_end > clamped_start:
                intervals.append((clamped_start, clamped_end))

            captured += int(sess.get("captured_frames", 0))
            analyzed += int(sess.get("analyzed_frames", 0))
            dropped += int(sess.get("dropped_frames", 0))
            overwritten += int(sess.get("overwritten_before_analysis", 0))
            expired += int(sess.get("expired_before_analysis", 0))
            if s_state == "failed":
                failed_sessions += 1
            reconnect_events += int(sess.get("reconnect_count", 0))
            s_fps = _finite_float(sess.get("source_fps"))
            if s_fps is not None and s_fps > 0:
                source_fps_vals.append(s_fps)

            s_obs_at = _finite_float(sess.get("last_observed_at"))
            if s_obs_at is not None:
                last_obs_at = max(last_obs_at, s_obs_at) if last_obs_at is not None else s_obs_at

            s_max_gap = _finite_float(sess.get("max_gap_s"))
            if s_max_gap is not None:
                max_gap = max(max_gap, s_max_gap) if max_gap is not None else s_max_gap
            extra_gap_count += int(sess.get("gap_count", 0))

            if isinstance(sess.get("gaps"), list):
                for g in sess["gaps"]:
                    if isinstance(g, dict):
                        gs = _finite_float(g.get("start_at_unix"))
                        ge = _finite_float(g.get("end_at_unix"))
                        gd = _finite_float(g.get("duration_s"))
                        if gs is not None and ge is not None and gd is not None and ge >= w_start and gs <= w_end:
                            gap_intervals.append(
                                ObservationGapInterval(
                                    start_at_unix=gs,
                                    end_at_unix=ge,
                                    duration_s=gd,
                                    session_id=sid,
                                    reason=str(g.get("reason", "gap_reset")),
                                )
                            )

            rec_scan = recording_cache.get(sid)
            if rec_scan is not None and rec_scan["total"] > 0:
                rec_total += int(rec_scan["total"])
                rec_fresh += int(rec_scan["fresh"])
                if rec_scan["count_n"] > 0:
                    count_sum += int(rec_scan["count_sum"])
                    count_n += int(rec_scan["count_n"])
                    r_peak = rec_scan["peak_count"]
                    if r_peak is not None:
                        peak_count = max(peak_count, r_peak) if peak_count is not None else r_peak
                if rec_scan["latest_fresh_count"] is not None:
                    r_at = rec_scan["latest_fresh_at"] or s_end
                    if latest_fresh_at is None or r_at >= latest_fresh_at:
                        latest_fresh_count = rec_scan["latest_fresh_count"]
                        latest_fresh_at = r_at
                if not sess.get("gaps") and rec_scan["gaps"]:
                    gap_intervals.extend(rec_scan["gaps"])
            else:
                t_obs = sess.get("total_observations")
                f_obs = sess.get("fresh_observations")
                if t_obs is not None and int(t_obs) > 0 and f_obs is not None:
                    sess_total_obs += int(t_obs)
                    sess_fresh_obs += int(f_obs)
                    has_sess_fresh = True
                obs_counts = sess.get("observed_counts")
                if isinstance(obs_counts, list) and obs_counts:
                    count_sum += sum(int(c) for c in obs_counts)
                    count_n += len(obs_counts)
                    s_peak = max(int(c) for c in obs_counts)
                    peak_count = max(peak_count, s_peak) if peak_count is not None else s_peak
                elif sess.get("peak_observed_count") is not None:
                    s_peak = int(sess["peak_observed_count"])
                    peak_count = max(peak_count, s_peak) if peak_count is not None else s_peak
                    if sess.get("mean_observed_count") is not None:
                        count_sum += int(round(float(sess["mean_observed_count"])))
                        count_n += 1
                if sess.get("latest_fresh_count") is not None:
                    s_at = s_obs_at or s_end
                    if latest_fresh_at is None or s_at >= latest_fresh_at:
                        latest_fresh_count = int(sess["latest_fresh_count"])
                        latest_fresh_at = s_at

        monitored_span = min(cam_w_dur, _merge_intervals_duration(intervals))
        downtime = max(0.0, cam_w_dur - monitored_span)
        avail_pct = round(min(100.0, max(0.0, (monitored_span / cam_w_dur) * 100.0)), 2) if cam_w_dur > 0 else 0.0
        yield_pct = round(min(100.0, (analyzed / captured) * 100.0), 2) if captured > 0 else None
        resolved_source_fps = round(source_fps_vals[-1], 2) if source_fps_vals else None
        avg_analyzed_fps = round(analyzed / monitored_span, 2) if monitored_span > 0 and analyzed > 0 else None

        freshness_pct: float | None = None
        freshness_basis: FreshnessBasis = "unavailable_unrecorded"
        if rec_total > 0:
            freshness_pct = round((rec_fresh / rec_total) * 100.0, 2)
            freshness_basis = "recorded_frame_level"
        elif has_sess_fresh and sess_total_obs > 0:
            freshness_pct = round((sess_fresh_obs / sess_total_obs) * 100.0, 2)
            freshness_basis = "session_counters"

        gap_intervals.sort(key=lambda g: g.start_at_unix)
        obs_gap_count = max(len(gap_intervals), extra_gap_count)
        if gap_intervals:
            g_max = max(g.duration_s for g in gap_intervals)
            max_gap = max(max_gap, g_max) if max_gap is not None else g_max
            total_gap = round(sum(g.duration_s for g in gap_intervals), 3)
        elif max_gap is not None:
            total_gap = round(max_gap, 3)
        else:
            total_gap = 0.0

        sev_counts: dict[Literal["critical", "warning", "info"], int] = {
            "critical": 0,
            "warning": 0,
            "info": 0,
        }
        for ev in events_by_cam.get(cam_id, []):
            sev_counts[ev.severity] += 1

        last_test = None
        if cam and cam.get("last_test_at") is not None:
            last_test = CameraLastTestSummary(
                at=float(cam["last_test_at"]),
                ok=bool(cam.get("last_test_ok")),
                summary=_redact_text(cam.get("last_test_summary")) or "",
                latency_ms=_finite_float(cam.get("last_test_latency_ms")),
            )

        src_kind_val = (
            cam["source_kind"]
            if cam
            else (cam_sessions[-1].get("source_kind", "unknown") if cam_sessions else "unknown")
        )
        latest_sid = (
            (cam.get("last_session_id") if cam else None)
            or (cam_sessions[-1]["session_id"] if cam_sessions else None)
        )
        drilldown = {
            "monitoring_url": (
                f"/monitoring?source={_normalize_monitoring_source(src_kind_val)}&session={latest_sid}"
                if latest_sid
                else f"/monitoring?source={_normalize_monitoring_source(src_kind_val)}"
            ),
            "wall_url": f"/wall?camera={cam_id}" if not cam_deleted else "/wall",
            "report_url": f"/reports?session={latest_sid}" if latest_sid else None,
            "analytics_url": f"/analytics?session={latest_sid}" if latest_sid else None,
        }

        metrics_list.append(
            CameraAvailabilityMetrics(
                camera_id=cam_id,
                camera_name="(Deleted camera)" if cam_deleted else cam["display_name"],
                camera_deleted=cam_deleted,
                location="" if cam_deleted else cam["location"],
                tags=[] if cam_deleted else cam["tags"],
                source_kind=src_kind_val,
                status="deleted" if cam_deleted else _derive_camera_status(cam),
                availability_pct=avail_pct,
                monitored_span_s=round(monitored_span, 3),
                downtime_or_unmonitored_s=round(downtime, 3),
                freshness_pct=freshness_pct,
                freshness_basis=freshness_basis,
                captured_frames=captured,
                analyzed_frames=analyzed,
                dropped_frames=dropped,
                overwritten_before_analysis=overwritten,
                expired_before_analysis=expired,
                yield_pct=yield_pct,
                source_fps=resolved_source_fps,
                avg_analyzed_fps=avg_analyzed_fps,
                observation_gaps=obs_gap_count,
                max_gap_s=round(max_gap, 3) if max_gap is not None else None,
                total_gap_s=total_gap,
                gaps=gap_intervals,
                session_count=len(cam_sessions),
                failed_sessions=failed_sessions,
                reconnect_events=reconnect_events,
                event_counts_by_severity=sev_counts,
                latest_fresh_count=latest_fresh_count,
                peak_observed_count=peak_count,
                mean_observed_count=round(count_sum / count_n, 2) if count_n > 0 else None,
                last_observed_at=last_obs_at,
                last_test=last_test,
                drilldown=drilldown,
            )
        )

    return CrossCameraCoverageResponse(
        coverage_basis="observed_monitoring_availability",
        label="Observed Monitoring Availability (Temporal)",
        window_start=w_start,
        window_end=w_end,
        window_duration_s=round(w_dur, 3),
        scientific_disclosures=[
            "Availability measures temporal monitoring uptime per camera, not spatial ground-plane coverage.",
            "Per-camera counts are reported independently; CrowdDNA does not sum multi-camera counts into global unique occupancy because overlapping fields of view cannot be deduplicated without Re-ID.",
            "Unrecorded sessions fall back to session_counters or unavailable_unrecorded when frame-level logs are absent.",
        ],
        cameras=metrics_list,
    )


def _safe_csv_cell(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    if text and (text[0] in _FORMULA_PREFIXES or text.lstrip()[:1] in _FORMULA_PREFIXES):
        return "'" + text
    return text


def _write_csv_rows(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(headers)
    for row in rows:
        writer.writerow([_safe_csv_cell(cell) for cell in row])
    return buffer.getvalue()


def export_cross_camera_csv(
    identity: Identity,
    *,
    scope: Literal["events", "correlations", "coverage", "combined"] = "events",
    camera_ids: Sequence[str] | None = None,
    categories: Sequence[EventCategory] | None = None,
    severities: Sequence[EventSeverity] | None = None,
    source_kinds: Sequence[str] | None = None,
    search: str | None = None,
    start_at: float | None = None,
    end_at: float | None = None,
    window_s: float = 30.0,
    include_offline: bool = True,
) -> str:
    """Render formula-injection-safe CSV exports for events, correlations, coverage, or combined."""
    if scope == "combined":
        cov = compute_cross_camera_coverage(
            identity, camera_ids=camera_ids, start_at=start_at, end_at=end_at
        )
        corr = correlate_cross_camera_events(
            identity,
            camera_ids=camera_ids,
            window_s=window_s,
            start_at=start_at,
            end_at=end_at,
            include_offline=include_offline,
        )
        timeline = collect_cross_camera_events(
            identity,
            camera_ids=camera_ids,
            categories=categories,
            severities=severities,
            source_kinds=source_kinds,
            search=search,
            start_at=start_at,
            end_at=end_at,
            include_offline=include_offline,
            limit=1000,
            offset=0,
        )
        headers = [
            "record_type",
            "camera_id",
            "camera_name",
            "location",
            "tags",
            "occurred_at_unix",
            "clock_provenance",
            "category_or_rule",
            "severity_or_status",
            "classification_or_basis",
            "availability_pct",
            "freshness_pct",
            "analyzed_frames",
            "dropped_frames",
            "observation_gaps",
            "summary_or_note",
            "monitoring_url",
            "report_url",
        ]
        combined_rows: list[list[Any]] = []
        for cam in cov.cameras:
            combined_rows.append(
                [
                    "coverage",
                    cam.camera_id,
                    cam.camera_name,
                    cam.location,
                    ";".join(cam.tags),
                    cov.window_end,
                    cov.coverage_basis,
                    cam.source_kind,
                    cam.status,
                    cam.freshness_basis,
                    cam.availability_pct,
                    cam.freshness_pct,
                    cam.analyzed_frames,
                    cam.dropped_frames,
                    cam.observation_gaps,
                    (
                        f"window={cov.window_duration_s}s monitored={cam.monitored_span_s}s "
                        f"downtime={cam.downtime_or_unmonitored_s}s"
                    ),
                    cam.drilldown.get("monitoring_url"),
                    cam.drilldown.get("report_url"),
                ]
            )
        for grp in corr.groups:
            combined_rows.append(
                [
                    "correlation",
                    ";".join(grp.camera_ids),
                    ";".join(grp.camera_names),
                    grp.shared_location or "",
                    ";".join(grp.shared_tags),
                    grp.window_end_unix,
                    "wall_clock_receipt",
                    grp.rule_id,
                    f"span={grp.span_s}s",
                    grp.classification,
                    None,
                    None,
                    None,
                    None,
                    None,
                    grp.evidence_note,
                    None,
                    None,
                ]
            )
        for ev in timeline.events:
            combined_rows.append(
                [
                    "event",
                    ev.camera_id,
                    ev.camera_name,
                    "",
                    "",
                    ev.occurred_at_unix,
                    ev.clock_provenance,
                    ev.category,
                    ev.severity,
                    ev.event_type,
                    None,
                    None,
                    ev.frame,
                    None,
                    None,
                    ev.note or ev.summary,
                    ev.drilldown.get("monitoring_url"),
                    ev.drilldown.get("report_url"),
                ]
            )
        return _write_csv_rows(headers, combined_rows)

    if scope == "coverage":
        cov = compute_cross_camera_coverage(
            identity, camera_ids=camera_ids, start_at=start_at, end_at=end_at
        )
        headers = [
            "coverage_basis",
            "window_start",
            "window_end",
            "camera_id",
            "camera_name",
            "camera_deleted",
            "location",
            "tags",
            "source_kind",
            "status",
            "availability_pct",
            "monitored_span_s",
            "downtime_or_unmonitored_s",
            "freshness_pct",
            "freshness_basis",
            "captured_frames",
            "analyzed_frames",
            "dropped_frames",
            "yield_pct",
            "observation_gaps",
            "max_gap_s",
            "total_gap_s",
            "session_count",
            "failed_sessions",
            "reconnect_events",
            "latest_fresh_count",
            "peak_observed_count",
            "mean_observed_count",
            "last_observed_at",
        ]
        rows = [
            [
                cov.coverage_basis,
                cov.window_start,
                cov.window_end,
                cam.camera_id,
                cam.camera_name,
                cam.camera_deleted,
                cam.location,
                ";".join(cam.tags),
                cam.source_kind,
                cam.status,
                cam.availability_pct,
                cam.monitored_span_s,
                cam.downtime_or_unmonitored_s,
                cam.freshness_pct,
                cam.freshness_basis,
                cam.captured_frames,
                cam.analyzed_frames,
                cam.dropped_frames,
                cam.yield_pct,
                cam.observation_gaps,
                cam.max_gap_s,
                cam.total_gap_s,
                cam.session_count,
                cam.failed_sessions,
                cam.reconnect_events,
                cam.latest_fresh_count,
                cam.peak_observed_count,
                cam.mean_observed_count,
                cam.last_observed_at,
            ]
            for cam in cov.cameras
        ]
        return _write_csv_rows(headers, rows)

    if scope == "correlations":
        corr = correlate_cross_camera_events(
            identity,
            camera_ids=camera_ids,
            window_s=window_s,
            start_at=start_at,
            end_at=end_at,
            include_offline=include_offline,
        )
        headers = [
            "correlation_id",
            "rule_id",
            "rule_name",
            "classification",
            "window_start_unix",
            "window_end_unix",
            "span_s",
            "camera_ids",
            "camera_names",
            "shared_location",
            "shared_tags",
            "member_count",
            "evidence_note",
        ]
        rows = [
            [
                grp.correlation_id,
                grp.rule_id,
                grp.rule_name,
                grp.classification,
                grp.window_start_unix,
                grp.window_end_unix,
                grp.span_s,
                ";".join(grp.camera_ids),
                ";".join(grp.camera_names),
                grp.shared_location,
                ";".join(grp.shared_tags),
                len(grp.members),
                grp.evidence_note,
            ]
            for grp in corr.groups
        ]
        return _write_csv_rows(headers, rows)

    timeline = collect_cross_camera_events(
        identity,
        camera_ids=camera_ids,
        categories=categories,
        severities=severities,
        source_kinds=source_kinds,
        search=search,
        start_at=start_at,
        end_at=end_at,
        include_offline=include_offline,
        limit=1000,
        offset=0,
    )
    cameras_by_id = {cam["id"]: cam for cam in security_store().cameras.list_cameras(identity)}
    headers = [
        "event_id",
        "occurred_at_unix",
        "clock_provenance",
        "category",
        "severity",
        "event_type",
        "source_kind",
        "camera_id",
        "camera_name",
        "camera_location",
        "camera_tags",
        "camera_deleted",
        "artifact_kind",
        "artifact_id",
        "session_state",
        "stream_time_s",
        "frame",
        "epoch",
        "revision",
        "experimental",
        "summary",
        "note",
        "monitoring_url",
        "report_url",
    ]
    rows = []
    for ev in timeline.events:
        cam_meta = cameras_by_id.get(ev.camera_id or "") if not ev.camera_deleted else None
        rows.append(
            [
                ev.event_id,
                ev.occurred_at_unix,
                ev.clock_provenance,
                ev.category,
                ev.severity,
                ev.event_type,
                ev.source_kind,
                ev.camera_id,
                ev.camera_name,
                (cam_meta or {}).get("location", ""),
                ";".join((cam_meta or {}).get("tags") or []),
                ev.camera_deleted,
                ev.artifact_kind,
                ev.artifact_id,
                ev.session_state,
                ev.stream_time_s,
                ev.frame,
                ev.epoch,
                ev.revision,
                ev.experimental,
                ev.summary,
                ev.note,
                ev.drilldown.get("monitoring_url"),
                ev.drilldown.get("report_url"),
            ]
        )
    return _write_csv_rows(headers, rows)
