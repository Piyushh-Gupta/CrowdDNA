"""Authorized persistent camera CRUD, connection testing, monitoring controls and diagnostics."""

from __future__ import annotations

import threading
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response

from crowdflow_dna.api.access import actor
from crowdflow_dna.api.routes.live import (
    _require_local,
    camera_session_snapshot,
    start_session_for_camera,
)
from crowdflow_dna.api.security import Identity, security_store
from crowdflow_dna.live.admission import inference_admission
from crowdflow_dna.live.camera_registry import (
    CameraConflictError,
    CameraCreate,
    CameraSessionConfig,
    CameraUpdate,
)
from crowdflow_dna.live.connection_test import ConnectionTestBusyError, test_enrolled_source
from crowdflow_dna.live.scheduler import inference_scheduler
from crowdflow_dna.live.session import LiveSession, probe_runtime_resources
from crowdflow_dna.live.sources import Source, available_sources

router = APIRouter(prefix="/api/cameras", tags=["Camera management"])

_ACTIVE_STATES = {"connecting", "streaming", "reconnecting", "paused", "stopping"}
_camera_control_lock = threading.RLock()


def _sources_map() -> dict[str, Source]:
    try:
        return available_sources()
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from None


def _require_admin(request: Request) -> Identity:
    identity = actor(request)
    if identity.role != "admin":
        raise HTTPException(403, "Administrator access required.")
    return identity


def _require_operator_or_admin(request: Request) -> Identity:
    identity = actor(request)
    if identity.role not in {"admin", "operator"}:
        raise HTTPException(403, "Operator access required.")
    return identity


def _resolve_camera_or_404(identity: Identity, camera_id: UUID) -> dict[str, Any]:
    record = security_store().cameras.get_camera(identity, str(camera_id))
    if record is None:
        raise HTTPException(404, "Camera not found.")
    return record


def _derive_status(
    cam: dict[str, Any],
    active_session: LiveSession | None,
    snap: dict[str, Any] | None,
) -> tuple[str, str | None, dict[str, Any] | None]:
    obs = snap.get("observation") if snap else None
    sess_state = snap.get("state") if snap else None
    last_error = cam.get("last_error")
    if snap and sess_state == "failed":
        events = snap.get("events") or []
        if events and events[-1].get("detail"):
            last_error = str(events[-1]["detail"])

    if not cam["enabled"]:
        return "disabled", last_error, obs

    if active_session is not None and snap is not None and sess_state in _ACTIVE_STATES:
        if sess_state == "streaming":
            is_fresh = bool(obs and obs.get("fresh") is True)
            return ("streaming" if is_fresh else "stale"), None, obs
        if sess_state in {"connecting", "reconnecting", "paused"}:
            return sess_state, None, obs
        return "unmonitored", None, obs

    if snap is not None and sess_state == "failed":
        return "failed", last_error, obs
    if cam.get("last_session_id") or snap is not None:
        return "unmonitored", last_error, obs
    return "registered", last_error, obs


def build_camera_view(cam: dict[str, Any], sources: dict[str, Source]) -> dict[str, Any]:
    """Build an authorized camera inventory, status, and diagnostics payload."""
    active_session, snap = camera_session_snapshot(cam["id"], cam.get("last_session_id"))
    status, last_error, obs = _derive_status(cam, active_session, snap)
    source = sources.get(cam["source_id"])
    source_kind = source.kind if source is not None else cam["source_kind"]
    meta = snap.get("metadata") if snap else {}
    metrics = snap.get("metrics") if snap else {}
    rec = snap.get("recording") if snap else {}

    observed_at = (obs.get("captured_at") if obs else None) or cam.get("last_observed_at")
    if active_session is not None and obs is not None and obs.get("captured_at"):
        # Persist recent observed timestamp asynchronously if newer without rewriting config version
        last_saved = cam.get("last_observed_at")
        if last_saved is None or float(obs["captured_at"]) - float(last_saved) >= 2.0:
            security_store().cameras.record_session_state(
                cam["id"], session_id=active_session.id, observed_at=float(obs["captured_at"]), clear_error=True,
            )
    elif snap is not None and snap.get("state") == "failed" and last_error and cam.get("last_error") != last_error:
        security_store().cameras.record_session_state(cam["id"], session_id=snap.get("id"), error=last_error)

    connectivity_status = (
        "reachable" if cam.get("last_test_ok") is True else
        "unreachable" if cam.get("last_test_ok") is False else
        "unverified"
    )
    active_session_id = active_session.id if active_session is not None else None
    latest_session_id = (snap.get("id") if snap else None) or cam.get("last_session_id")
    session_state = snap.get("state") if snap else None
    exports_ready = bool(rec.get("exports_ready")) if rec else False

    diagnostics = {
        "session_id": active_session_id or latest_session_id,
        "active_session_id": active_session_id,
        "session_state": session_state,
        "source_fps": meta.get("source_fps") if meta else (source.fps if source else None),
        "analyzed_fps": metrics.get("analyzed_fps"),
        "receipt_fps": metrics.get("receipt_fps"),
        "fresh": bool(obs.get("fresh")) if obs else False,
        "age_ms": obs.get("age_ms") if obs else None,
        "latency_ms": obs.get("latency_ms") if obs else None,
        "inference_ms": metrics.get("inference_ms"),
        "scheduler_wait_ms": metrics.get("scheduler_wait_ms"),
        "captured_frames": metrics.get("captured_frames") or 0,
        "analyzed_frames": metrics.get("analyzed_frames") or 0,
        "dropped_frames": metrics.get("dropped_frames") or 0,
        "overwritten_before_analysis": metrics.get("overwritten_before_analysis") or 0,
        "expired_before_analysis": metrics.get("expired_before_analysis") or 0,
        "last_observed_at": observed_at,
        "last_error": last_error,
        "recording_enabled": bool(rec.get("enabled", cam["config"].get("recording", False))) if rec else bool(cam["config"].get("recording", False)),
        "recording_exports_ready": exports_ready,
    }

    return {
        "id": cam["id"],
        "version": cam["version"],
        "display_name": cam["display_name"],
        "source_id": cam["source_id"],
        "source_kind": source_kind,
        "source_available": source is not None,
        "location": cam["location"],
        "tags": cam["tags"],
        "description": cam["description"],
        "enabled": cam["enabled"],
        "status": status,
        "connectivity_status": connectivity_status,
        "config": cam["config"],
        "owner_username": cam["owner_username"],
        "created_by": cam["created_by"],
        "updated_by": cam["updated_by"],
        "created_at": cam["created_at"],
        "updated_at": cam["updated_at"],
        "last_session_id": latest_session_id,
        "last_observed_at": observed_at,
        "last_error": last_error,
        "last_test": (
            {
                "at": cam["last_test_at"],
                "ok": cam["last_test_ok"],
                "summary": cam["last_test_summary"],
                "latency_ms": cam["last_test_latency_ms"],
            }
            if cam.get("last_test_at") is not None else None
        ),
        "diagnostics": diagnostics,
    }


_camera_view = build_camera_view


def _inventory_summary(views: list[dict[str, Any]]) -> dict[str, int]:
    active_set = {"connecting", "streaming", "stale", "paused", "reconnecting"}
    return {
        "total": len(views),
        "enabled": sum(1 for v in views if v["enabled"]),
        "disabled": sum(1 for v in views if not v["enabled"]),
        "active_monitoring": sum(1 for v in views if v["status"] in active_set),
        "streaming": sum(1 for v in views if v["status"] == "streaming"),
        "stale": sum(1 for v in views if v["status"] == "stale"),
        "failed": sum(1 for v in views if v["status"] == "failed"),
        "registered": sum(1 for v in views if v["status"] == "registered"),
        "unmonitored": sum(1 for v in views if v["status"] == "unmonitored"),
    }


@router.get("/sources")
def list_enrolled_sources(request: Request) -> list[dict[str, Any]]:
    """List enrolled live/replay source options without ever exposing raw URLs or credentials."""
    _require_local(request)
    actor(request)
    return [
        {
            "id": src.id,
            "kind": src.kind,
            "width": src.width,
            "height": src.height,
            "fps": src.fps,
        }
        for src in _sources_map().values()
    ]


@router.get("")
def list_cameras(
    request: Request,
    search: str | None = Query(default=None, max_length=120),
    status: str | None = Query(default=None, max_length=32),
    kind: str | None = Query(default=None, max_length=24),
    tag: str | None = Query(default=None, max_length=40),
    enabled: bool | None = Query(default=None),
    venue_id: UUID | None = Query(default=None),
    floor_id: UUID | None = Query(default=None),
    event_id: UUID | None = Query(default=None),
) -> dict[str, Any]:
    """List authorized registered cameras, lifecycle status, summary counts and shared capacity."""
    _require_local(request)
    identity = actor(request)
    sec_store = security_store()
    allowed_venue_cameras: set[str] | None = None
    if venue_id is not None or floor_id is not None or event_id is not None:
        from crowdflow_dna.venues.store import VenueNotFoundError

        try:
            allowed_venue_cameras = sec_store.venues.resolve_camera_filter_ids(
                identity,
                venue_id=str(venue_id) if venue_id is not None else None,
                floor_id=str(floor_id) if floor_id is not None else None,
                event_id=str(event_id) if event_id is not None else None,
            )
        except VenueNotFoundError as exc:
            raise HTTPException(404, str(exc)) from None

    store = sec_store.cameras
    sources = _sources_map()
    all_views = [build_camera_view(cam, sources) for cam in store.list_cameras(identity)]

    filtered = all_views
    if allowed_venue_cameras is not None:
        filtered = [v for v in filtered if v["id"] in allowed_venue_cameras]
    if search and search.strip():
        needle = search.strip().lower()
        filtered = [
            v for v in filtered
            if needle in v["display_name"].lower()
            or needle in v["source_id"].lower()
            or needle in v["location"].lower()
            or needle in v["description"].lower()
            or any(needle in t.lower() for t in v["tags"])
        ]
    if status:
        filtered = [v for v in filtered if v["status"] == status]
    if kind:
        filtered = [v for v in filtered if v["source_kind"] == kind]
    if tag:
        needle_tag = tag.strip().lower()
        filtered = [v for v in filtered if any(t.lower() == needle_tag for t in v["tags"])]
    if enabled is not None:
        filtered = [v for v in filtered if v["enabled"] is enabled]

    include_host = identity.role in {"admin", "operator"}
    return {
        "schema_version": store.schema_version(),
        "cameras": filtered,
        "summary": _inventory_summary(all_views),
        "admission": inference_admission.snapshot() if include_host else None,
        "scheduler": inference_scheduler.snapshot() if include_host else None,
        "resources": probe_runtime_resources() if include_host else None,
    }


@router.post("", status_code=201)
def create_camera(payload: CameraCreate, request: Request) -> dict[str, Any]:
    """Register a persistent camera backed by an enrolled live/replay source (admin only)."""
    _require_local(request)
    identity = _require_admin(request)
    sources = _sources_map()
    source = sources.get(payload.source_id)
    if source is None:
        raise HTTPException(422, "Select an enrolled live or replay source.")
    try:
        record = security_store().cameras.create_camera(payload, identity, source_kind=source.kind)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    return _camera_view(record, sources)


@router.get("/{camera_id}")
def get_camera(camera_id: UUID, request: Request) -> dict[str, Any]:
    """Read persisted metadata, configuration and derived diagnostics for a permitted camera."""
    _require_local(request)
    identity = actor(request)
    record = _resolve_camera_or_404(identity, camera_id)
    return _camera_view(record, _sources_map())


@router.patch("/{camera_id}")
def update_camera(camera_id: UUID, payload: CameraUpdate, request: Request) -> dict[str, Any]:
    """Update persistent camera metadata or settings with active-session and version protection."""
    _require_local(request)
    identity = _require_admin(request)
    with _camera_control_lock:
        existing = _resolve_camera_or_404(identity, camera_id)
        sources = _sources_map()
        new_kind: str | None = None
        if payload.source_id is not None:
            src = sources.get(payload.source_id)
            if src is None:
                raise HTTPException(422, "Select an enrolled live or replay source.")
            new_kind = src.kind
        active_sess, snap = camera_session_snapshot(existing["id"], existing.get("last_session_id"))
        is_active = bool(active_sess is not None and snap and snap.get("state") in _ACTIVE_STATES)
        try:
            updated = security_store().cameras.update_camera(
                existing["id"], payload, identity, source_kind=new_kind, active_session=is_active,
            )
        except CameraConflictError as exc:
            raise HTTPException(409, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        if updated is None:
            raise HTTPException(404, "Camera not found.")
        return _camera_view(updated, sources)


@router.delete("/{camera_id}", status_code=204, response_class=Response)
def delete_camera(camera_id: UUID, request: Request) -> Response:
    """Remove a camera registry entry when inactive while preserving historical recordings."""
    _require_local(request)
    identity = _require_admin(request)
    with _camera_control_lock:
        existing = _resolve_camera_or_404(identity, camera_id)
        active_sess, snap = camera_session_snapshot(existing["id"], existing.get("last_session_id"))
        is_active = bool(active_sess is not None and snap and snap.get("state") in _ACTIVE_STATES)
        try:
            deleted = security_store().cameras.delete_camera(existing["id"], identity, active_session=is_active)
        except CameraConflictError as exc:
            raise HTTPException(409, str(exc)) from None
        if not deleted:
            raise HTTPException(404, "Camera not found.")
        return Response(status_code=204)


@router.post("/{camera_id}/test")
def test_camera_connection(camera_id: UUID, request: Request) -> dict[str, Any]:
    """Run a bounded non-destructive connection test without touching inference admission slots."""
    _require_local(request)
    identity = _require_operator_or_admin(request)
    record = _resolve_camera_or_404(identity, camera_id)
    if not record["enabled"]:
        raise HTTPException(409, "Enable the camera before testing its connection.")
    source = _sources_map().get(record["source_id"])
    if source is None:
        raise HTTPException(422, "Configured enrolled source is currently unavailable.")
    try:
        probe = test_enrolled_source(source)
    except ConnectionTestBusyError as exc:
        raise HTTPException(429, str(exc)) from None
    security_store().cameras.record_test_result(
        record["id"],
        ok=bool(probe["ok"]),
        summary=str(probe["detail"]),
        latency_ms=probe["latency_ms"],
        source_kind=source.kind,
        actor=identity.username,
    )
    return {**probe, "camera_id": record["id"]}


@router.get("/{camera_id}/diagnostics")
def camera_diagnostics(camera_id: UUID, request: Request) -> dict[str, Any]:
    """Return detailed per-camera diagnostics alongside shared host telemetry."""
    _require_local(request)
    identity = actor(request)
    record = _resolve_camera_or_404(identity, camera_id)
    view = _camera_view(record, _sources_map())
    include_host = identity.role in {"admin", "operator"}
    return {
        "camera": view,
        "admission": inference_admission.snapshot() if include_host else None,
        "scheduler": inference_scheduler.snapshot() if include_host else None,
        "resources": probe_runtime_resources() if include_host else None,
    }


@router.post("/{camera_id}/{action}")
def control_camera(camera_id: UUID, action: str, request: Request) -> dict[str, Any]:
    """Start, stop, pause, resume, or reconnect monitoring for a permitted camera."""
    _require_local(request)
    identity = _require_operator_or_admin(request)
    if action not in {"start", "stop", "pause", "resume", "reconnect"}:
        raise HTTPException(404, "Unknown camera monitoring action.")

    with _camera_control_lock:
        record = _resolve_camera_or_404(identity, camera_id)
        sources = _sources_map()
        active_sess, snap = camera_session_snapshot(record["id"], record.get("last_session_id"))

        if action == "start":
            if not record["enabled"]:
                raise HTTPException(409, "Enable the camera before starting monitoring.")
            if active_sess is not None and snap and snap.get("state") in _ACTIVE_STATES:
                raise HTTPException(409, "Camera already has an active monitoring session.")
            if record["source_id"] not in sources:
                raise HTTPException(422, "Configured enrolled source is currently unavailable.")
            try:
                session_cfg = CameraSessionConfig.model_validate(record["config"]).to_session_config(record["source_id"])
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
            started = start_session_for_camera(
                session_cfg,
                owner_username=record["owner_username"],
                actor_username=identity.username,
                camera_id=record["id"],
            )
            store = security_store()
            store.cameras.record_session_state(record["id"], session_id=started.id, clear_error=True)
            store.audit("camera_session_started", identity.username, f"{record['id']}:{started.id}")
            refreshed = _resolve_camera_or_404(identity, camera_id)
            return _camera_view(refreshed, sources)

        if active_sess is None or not snap or snap.get("state") not in _ACTIVE_STATES:
            raise HTTPException(409, "Camera has no active monitoring session.")
        op = {
            "stop": active_sess.stop,
            "pause": active_sess.pause,
            "resume": active_sess.resume,
            "reconnect": active_sess.reconnect,
        }[action]
        try:
            op()
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        security_store().audit(f"camera_session_{action}", identity.username, f"{record['id']}:{active_sess.id}")
        refreshed = _resolve_camera_or_404(identity, camera_id)
        return _camera_view(refreshed, sources)
