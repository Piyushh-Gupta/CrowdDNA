"""Authorized venue, floor, floorplan revision, operational event, and isolated monitoring routes."""

from __future__ import annotations

import threading
from typing import Any
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from crowdflow_dna.api.access import actor
from crowdflow_dna.api.routes.cameras import build_camera_view
from crowdflow_dna.api.routes.live import (
    _require_local,
    active_camera_sessions_snapshot,
    camera_session_snapshot,
    session_if_present,
)
from crowdflow_dna.api.security import Identity, security_store
from crowdflow_dna.live.sources import Source, available_sources
from crowdflow_dna.venues.media import MAX_FLOORPLAN_BYTES, FloorplanMediaError
from crowdflow_dna.venues.schemas import (
    FOV_DISCLAIMER,
    VENUE_MONITORING_NOTICE,
    CameraAssignmentCreate,
    EventSessionBind,
    FloorCreate,
    FloorplanAnnotationsUpdate,
    FloorUpdate,
    OperationalEventCreate,
    OperationalEventTransition,
    OperationalEventUpdate,
    VenueCreate,
    VenueUpdate,
    normalize_text,
)
from crowdflow_dna.venues.store import ACTIVE_SESSION_STATES, VenueConflictError, VenueNotFoundError

router = APIRouter(prefix="/api/venues", tags=["Venue management"])
_venue_control_lock = threading.RLock()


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


def _sources_map() -> dict[str, Source]:
    try:
        return available_sources()
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from None


def _live_runtime_refs(
    identity: Identity,
    *,
    camera_ids: list[str] | None = None,
    session_ids: list[str] | None = None,
) -> tuple[dict[str, str], set[str]]:
    session_states: dict[str, str] = {}
    active_camera_ids: set[str] = set()
    for item in active_camera_sessions_snapshot(identity):
        snap = item.get("snapshot") or {}
        sid = str(snap.get("id") or item.get("session_id") or "")
        state = str(snap.get("state") or "")
        cam_id = item.get("camera_id")
        if sid and state:
            session_states[sid] = state
        if cam_id and state in ACTIVE_SESSION_STATES:
            active_camera_ids.add(str(cam_id))

    for cam_id in camera_ids or ():
        sess, snap = camera_session_snapshot(cam_id)
        if sess is not None and snap is not None:
            state = str(snap.get("state") or "")
            session_states[sess.id] = state
            if state in ACTIVE_SESSION_STATES:
                active_camera_ids.add(cam_id)

    for sid in session_ids or ():
        sess = session_if_present(sid)
        if sess is not None:
            snap = sess.snapshot(include_frame=False)
            state = str(snap.get("state") or "")
            session_states[sess.id] = state
            if sess.camera_id and state in ACTIVE_SESSION_STATES:
                active_camera_ids.add(sess.camera_id)

    return session_states, active_camera_ids


# ------------------------------------------------------------------
# Venues CRUD
# ------------------------------------------------------------------


@router.get("")
def list_venues(request: Request) -> dict[str, Any]:
    """List venues visible to the authenticated actor."""
    _require_local(request)
    identity = actor(request)
    store = security_store().venues
    return {
        "schema_version": store.schema_version(),
        "venues": store.list_venues(identity),
    }


@router.post("", status_code=201)
def create_venue(payload: VenueCreate, request: Request) -> dict[str, Any]:
    """Create a persistent venue (administrator only)."""
    _require_local(request)
    identity = _require_admin(request)
    try:
        return security_store().venues.create_venue(payload, identity)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get("/{venue_id}")
def get_venue(venue_id: UUID, request: Request) -> dict[str, Any]:
    """Read an owner-scoped venue including its floors, events, and active camera assignments."""
    _require_local(request)
    identity = actor(request)
    venue = security_store().venues.get_venue(identity, str(venue_id))
    if venue is None:
        raise HTTPException(404, "Venue not found.")
    return venue


@router.patch("/{venue_id}")
def update_venue(venue_id: UUID, payload: VenueUpdate, request: Request) -> dict[str, Any]:
    """Update venue metadata with optimistic version concurrency (administrator only)."""
    _require_local(request)
    identity = _require_admin(request)
    with _venue_control_lock:
        try:
            updated = security_store().venues.update_venue(str(venue_id), payload, identity)
        except VenueConflictError as exc:
            raise HTTPException(409, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        if updated is None:
            raise HTTPException(404, "Venue not found.")
        return updated


@router.delete("/{venue_id}", status_code=204, response_class=Response)
def delete_venue(venue_id: UUID, request: Request) -> Response:
    """Safely delete an inactive venue and clean up unreferenced floorplan media post-commit."""
    _require_local(request)
    identity = _require_admin(request)
    with _venue_control_lock:
        store = security_store().venues
        existing = store.get_venue(identity, str(venue_id))
        if existing is None:
            raise HTTPException(404, "Venue not found.")
        cam_ids = [a["camera_id"] for a in existing.get("assignments", [])]
        sess_ids = [
            s["session_id"]
            for ev in existing.get("events", [])
            for s in ev.get("bound_sessions", [])
        ]
        session_states, active_camera_ids = _live_runtime_refs(
            identity, camera_ids=cam_ids, session_ids=sess_ids,
        )
        try:
            deleted = store.delete_venue(
                str(venue_id),
                identity,
                session_states=session_states,
                active_camera_ids=active_camera_ids,
            )
        except VenueConflictError as exc:
            raise HTTPException(409, str(exc)) from None
        if not deleted:
            raise HTTPException(404, "Venue not found.")
        return Response(status_code=204)


# ------------------------------------------------------------------
# Floors CRUD
# ------------------------------------------------------------------


@router.get("/{venue_id}/floors")
def list_floors(venue_id: UUID, request: Request) -> list[dict[str, Any]]:
    """List floors for an accessible venue."""
    _require_local(request)
    identity = actor(request)
    try:
        return security_store().venues.list_floors(identity, str(venue_id))
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None


@router.post("/{venue_id}/floors", status_code=201)
def create_floor(venue_id: UUID, payload: FloorCreate, request: Request) -> dict[str, Any]:
    """Create a floor under a venue (administrator only)."""
    _require_local(request)
    identity = _require_admin(request)
    try:
        return security_store().venues.create_floor(str(venue_id), payload, identity)
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get("/{venue_id}/floors/{floor_id}")
def get_floor(venue_id: UUID, floor_id: UUID, request: Request) -> dict[str, Any]:
    """Read a floor, its active floorplan revision, and active camera assignments."""
    _require_local(request)
    identity = actor(request)
    try:
        return security_store().venues.get_floor(identity, str(venue_id), str(floor_id))
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None


@router.patch("/{venue_id}/floors/{floor_id}")
def update_floor(
    venue_id: UUID,
    floor_id: UUID,
    payload: FloorUpdate,
    request: Request,
) -> dict[str, Any]:
    """Update floor metadata with optimistic version concurrency (administrator only)."""
    _require_local(request)
    identity = _require_admin(request)
    with _venue_control_lock:
        try:
            return security_store().venues.update_floor(str(venue_id), str(floor_id), payload, identity)
        except VenueNotFoundError as exc:
            raise HTTPException(404, str(exc)) from None
        except VenueConflictError as exc:
            raise HTTPException(409, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None


@router.delete("/{venue_id}/floors/{floor_id}", status_code=204, response_class=Response)
def delete_floor(venue_id: UUID, floor_id: UUID, request: Request) -> Response:
    """Safely delete an inactive floor and clean up unreferenced floorplan media post-commit."""
    _require_local(request)
    identity = _require_admin(request)
    with _venue_control_lock:
        store = security_store().venues
        try:
            floor = store.get_floor(identity, str(venue_id), str(floor_id))
            events = store.list_events(identity, str(venue_id), floor_id=str(floor_id))
        except VenueNotFoundError as exc:
            raise HTTPException(404, str(exc)) from None
        cam_ids = [a["camera_id"] for a in floor.get("assignments", [])]
        sess_ids = [s["session_id"] for ev in events for s in ev.get("bound_sessions", [])]
        session_states, active_camera_ids = _live_runtime_refs(
            identity, camera_ids=cam_ids, session_ids=sess_ids,
        )
        try:
            deleted = store.delete_floor(
                str(venue_id),
                str(floor_id),
                identity,
                session_states=session_states,
                active_camera_ids=active_camera_ids,
            )
        except VenueConflictError as exc:
            raise HTTPException(409, str(exc)) from None
        if not deleted:
            raise HTTPException(404, "Floor not found.")
        return Response(status_code=204)


# ------------------------------------------------------------------
# Floorplan Upload, Image Serving, Revisions & Annotations
# ------------------------------------------------------------------


@router.post("/{venue_id}/floors/{floor_id}/floorplan", status_code=201)
async def upload_floorplan(
    venue_id: UUID,
    floor_id: UUID,
    request: Request,
    file: UploadFile = File(...),
    expected_revision_id: str | None = Form(default=None),
    note: str = Form(default=""),
) -> dict[str, Any]:
    """Validate, re-encode, store a floorplan image, and append an immutable revision."""
    _require_local(request)
    identity = _require_admin(request)
    expected_rev = expected_revision_id or request.query_params.get("expected_revision_id") or None
    try:
        normalized_note = normalize_text(note, max_length=300)
    except ValueError as exc:
        await file.close()
        raise HTTPException(422, str(exc)) from None
    try:
        raw_bytes = await file.read(MAX_FLOORPLAN_BYTES + 1)
    finally:
        await file.close()

    if len(raw_bytes) > MAX_FLOORPLAN_BYTES:
        raise HTTPException(413, "Floorplan file exceeds the 10 MiB limit.")

    def _persist() -> dict[str, Any]:
        with _venue_control_lock:
            return security_store().venues.upload_floorplan(
                str(venue_id),
                str(floor_id),
                raw_bytes,
                identity,
                content_type=file.content_type,
                original_filename=file.filename,
                expected_revision_id=expected_rev,
                note=normalized_note,
            )

    try:
        return await run_in_threadpool(_persist)
    except FloorplanMediaError as exc:
        raise HTTPException(exc.status_code, exc.detail) from None
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None
    except VenueConflictError as exc:
        raise HTTPException(409, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get("/{venue_id}/floors/{floor_id}/floorplan")
def get_floorplan(venue_id: UUID, floor_id: UUID, request: Request) -> dict[str, Any]:
    """Return active floorplan revision and immutable revision history."""
    _require_local(request)
    identity = actor(request)
    try:
        return security_store().venues.get_floorplan(identity, str(venue_id), str(floor_id))
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None


@router.get("/{venue_id}/floors/{floor_id}/floorplan/image")
def get_floorplan_image(
    venue_id: UUID,
    floor_id: UUID,
    request: Request,
    revision_id: UUID | None = Query(default=None),
) -> FileResponse:
    """Serve sanitized floorplan image bytes with nosniff and private no-store headers."""
    _require_local(request)
    identity = actor(request)
    try:
        path, media_type = security_store().venues.resolve_floorplan_image(
            identity,
            str(venue_id),
            str(floor_id),
            revision_id=str(revision_id) if revision_id is not None else None,
        )
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None
    except FloorplanMediaError as exc:
        raise HTTPException(exc.status_code, exc.detail) from None
    return FileResponse(
        str(path),
        media_type=media_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, no-store",
        },
    )


@router.put("/{venue_id}/floors/{floor_id}/floorplan/annotations")
def save_floorplan_annotations(
    venue_id: UUID,
    floor_id: UUID,
    payload: FloorplanAnnotationsUpdate,
    request: Request,
) -> dict[str, Any]:
    """Append an immutable floorplan revision updating zones and schematic camera markers."""
    _require_local(request)
    identity = _require_admin(request)
    with _venue_control_lock:
        try:
            return security_store().venues.save_floorplan_annotations(
                str(venue_id),
                str(floor_id),
                payload,
                identity,
            )
        except VenueNotFoundError as exc:
            raise HTTPException(404, str(exc)) from None
        except VenueConflictError as exc:
            raise HTTPException(409, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None


@router.get("/{venue_id}/floors/{floor_id}/floorplan/revisions")
def list_floorplan_revisions(venue_id: UUID, floor_id: UUID, request: Request) -> list[dict[str, Any]]:
    """List immutable floorplan revisions for a floor newest first."""
    _require_local(request)
    identity = actor(request)
    try:
        return security_store().venues.list_floorplan_revisions(identity, str(venue_id), str(floor_id))
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None


@router.get("/{venue_id}/floors/{floor_id}/floorplan/revisions/{revision_id}")
def get_floorplan_revision(
    venue_id: UUID,
    floor_id: UUID,
    revision_id: UUID,
    request: Request,
) -> dict[str, Any]:
    """Read a specific immutable floorplan revision."""
    _require_local(request)
    identity = actor(request)
    try:
        return security_store().venues.get_floorplan_revision(
            identity,
            str(venue_id),
            str(floor_id),
            str(revision_id),
        )
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None


# ------------------------------------------------------------------
# Camera Assignments (Historical Preservation)
# ------------------------------------------------------------------


@router.get("/{venue_id}/cameras")
def list_venue_cameras(
    venue_id: UUID,
    request: Request,
    floor_id: UUID | None = Query(default=None),
    include_historical: bool = Query(default=False),
) -> list[dict[str, Any]]:
    """List active (and optionally historical) camera assignments for a venue."""
    _require_local(request)
    identity = actor(request)
    try:
        return security_store().venues.list_assignments(
            identity,
            str(venue_id),
            floor_id=str(floor_id) if floor_id is not None else None,
            include_historical=include_historical,
        )
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None


@router.get("/{venue_id}/floors/{floor_id}/cameras")
def list_floor_cameras(
    venue_id: UUID,
    floor_id: UUID,
    request: Request,
    include_historical: bool = Query(default=False),
) -> list[dict[str, Any]]:
    """List active (and optionally historical) camera assignments for a floor."""
    _require_local(request)
    identity = actor(request)
    try:
        return security_store().venues.list_assignments(
            identity,
            str(venue_id),
            floor_id=str(floor_id),
            include_historical=include_historical,
        )
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None


@router.post("/{venue_id}/floors/{floor_id}/cameras", status_code=201)
def assign_camera_to_floor(
    venue_id: UUID,
    floor_id: UUID,
    payload: CameraAssignmentCreate,
    request: Request,
) -> dict[str, Any]:
    """Assign a registered camera to a venue floor (administrator only)."""
    _require_local(request)
    identity = _require_admin(request)
    with _venue_control_lock:
        try:
            return security_store().venues.assign_camera(
                str(venue_id),
                str(floor_id),
                payload,
                identity,
            )
        except VenueNotFoundError as exc:
            raise HTTPException(404, str(exc)) from None
        except VenueConflictError as exc:
            raise HTTPException(409, str(exc)) from None


@router.delete("/{venue_id}/floors/{floor_id}/cameras/{target_id}")
def unassign_camera_from_floor(
    venue_id: UUID,
    floor_id: UUID,
    target_id: UUID,
    request: Request,
) -> dict[str, Any]:
    """Soft-unassign a camera (active=0) while preserving historical assignment provenance (administrator only)."""
    _require_local(request)
    identity = _require_admin(request)
    with _venue_control_lock:
        try:
            return security_store().venues.unassign_camera(
                str(venue_id),
                str(floor_id),
                str(target_id),
                identity,
            )
        except VenueNotFoundError as exc:
            raise HTTPException(404, str(exc)) from None


# ------------------------------------------------------------------
# Operational Events, Transitions, & Session Binding
# ------------------------------------------------------------------


@router.get("/{venue_id}/events")
def list_events(
    venue_id: UUID,
    request: Request,
    status: str | None = Query(default=None, max_length=24),
    floor_id: UUID | None = Query(default=None),
) -> list[dict[str, Any]]:
    """List operational events in an accessible venue."""
    _require_local(request)
    identity = actor(request)
    try:
        return security_store().venues.list_events(
            identity,
            str(venue_id),
            status=status,
            floor_id=str(floor_id) if floor_id is not None else None,
        )
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None


@router.post("/{venue_id}/events", status_code=201)
def create_event(
    venue_id: UUID,
    payload: OperationalEventCreate,
    request: Request,
) -> dict[str, Any]:
    """Create a planned operational event for a venue (administrator only)."""
    _require_local(request)
    identity = _require_admin(request)
    try:
        return security_store().venues.create_event(str(venue_id), payload, identity)
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get("/{venue_id}/events/{event_id}")
def get_event(venue_id: UUID, event_id: UUID, request: Request) -> dict[str, Any]:
    """Read an operational event and its bound live sessions."""
    _require_local(request)
    identity = actor(request)
    try:
        return security_store().venues.get_event(identity, str(venue_id), str(event_id))
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None


@router.patch("/{venue_id}/events/{event_id}")
def update_event(
    venue_id: UUID,
    event_id: UUID,
    payload: OperationalEventUpdate,
    request: Request,
) -> dict[str, Any]:
    """Update operational event metadata with version concurrency (administrator only)."""
    _require_local(request)
    identity = _require_admin(request)
    with _venue_control_lock:
        try:
            return security_store().venues.update_event(str(venue_id), str(event_id), payload, identity)
        except VenueNotFoundError as exc:
            raise HTTPException(404, str(exc)) from None
        except VenueConflictError as exc:
            raise HTTPException(409, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None


@router.post("/{venue_id}/events/{event_id}/transition")
def transition_event(
    venue_id: UUID,
    event_id: UUID,
    payload: OperationalEventTransition,
    request: Request,
) -> dict[str, Any]:
    """Transition an operational event (operators: active/completed; admins: also cancelled)."""
    _require_local(request)
    identity = _require_operator_or_admin(request)
    if payload.status == "cancelled" and identity.role != "admin":
        raise HTTPException(403, "Administrator access required.")
    with _venue_control_lock:
        try:
            return security_store().venues.transition_event(
                identity,
                str(venue_id),
                str(event_id),
                payload,
            )
        except VenueNotFoundError as exc:
            raise HTTPException(404, str(exc)) from None
        except VenueConflictError as exc:
            raise HTTPException(409, str(exc)) from None


@router.post("/{venue_id}/events/{event_id}/sessions")
def bind_event_session(
    venue_id: UUID,
    event_id: UUID,
    payload: EventSessionBind,
    request: Request,
) -> dict[str, Any]:
    """Bind an authorized live session to an operational event (operator or administrator)."""
    _require_local(request)
    identity = _require_operator_or_admin(request)
    store = security_store()
    sid_str = str(payload.session_id)
    live_sess = session_if_present(payload.session_id)
    if live_sess is None and not store.permits(identity, "live", sid_str):
        raise HTTPException(404, "Live session not found.")
    if live_sess is not None and not store.permits(identity, "live", sid_str):
        raise HTTPException(404, "Live session not found.")

    resolved_cam_id = str(payload.camera_id) if payload.camera_id is not None else (live_sess.camera_id if live_sess else None)
    if resolved_cam_id is not None:
        cam = store.cameras.get_camera(identity, resolved_cam_id)
        if cam is None:
            raise HTTPException(404, "Camera not found.")

    with _venue_control_lock:
        try:
            return store.venues.bind_event_session(
                identity,
                str(venue_id),
                str(event_id),
                session_id=sid_str,
                camera_id=resolved_cam_id,
            )
        except VenueNotFoundError as exc:
            raise HTTPException(404, str(exc)) from None
        except VenueConflictError as exc:
            raise HTTPException(409, str(exc)) from None


@router.delete("/{venue_id}/events/{event_id}/sessions/{session_id}", status_code=204, response_class=Response)
def unbind_event_session(
    venue_id: UUID,
    event_id: UUID,
    session_id: UUID,
    request: Request,
) -> Response:
    """Unbind a live session from an operational event (operator or administrator)."""
    _require_local(request)
    identity = _require_operator_or_admin(request)
    with _venue_control_lock:
        try:
            removed = security_store().venues.unbind_event_session(
                identity,
                str(venue_id),
                str(event_id),
                str(session_id),
            )
        except VenueNotFoundError as exc:
            raise HTTPException(404, str(exc)) from None
        if not removed:
            raise HTTPException(404, "Session binding not found.")
        return Response(status_code=204)


@router.delete("/{venue_id}/events/{event_id}", status_code=204, response_class=Response)
def delete_event(venue_id: UUID, event_id: UUID, request: Request) -> Response:
    """Safely delete a non-active event with no bound active live sessions (administrator only)."""
    _require_local(request)
    identity = _require_admin(request)
    with _venue_control_lock:
        store = security_store().venues
        try:
            existing = store.get_event(identity, str(venue_id), str(event_id))
        except VenueNotFoundError as exc:
            raise HTTPException(404, str(exc)) from None
        sess_ids = [s["session_id"] for s in existing.get("bound_sessions", [])]
        session_states, active_camera_ids = _live_runtime_refs(identity, session_ids=sess_ids)
        try:
            deleted = store.delete_event(
                str(venue_id),
                str(event_id),
                identity,
                session_states=session_states,
                active_camera_ids=active_camera_ids,
            )
        except VenueConflictError as exc:
            raise HTTPException(409, str(exc)) from None
        if not deleted:
            raise HTTPException(404, "Operational event not found.")
        return Response(status_code=204)


# ------------------------------------------------------------------
# Isolated Per-Camera Venue Monitoring View
# ------------------------------------------------------------------


@router.get("/{venue_id}/monitoring")
def venue_monitoring(
    venue_id: UUID,
    request: Request,
    floor_id: UUID | None = Query(default=None),
    event_id: UUID | None = Query(default=None),
) -> dict[str, Any]:
    """Return isolated per-camera monitoring telemetry without cross-camera occupancy summation."""
    _require_local(request)
    identity = actor(request)
    sec_store = security_store()
    try:
        ctx = sec_store.venues.monitoring_context(
            identity,
            str(venue_id),
            floor_id=str(floor_id) if floor_id is not None else None,
            event_id=str(event_id) if event_id is not None else None,
        )
    except VenueNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None

    sources = _sources_map()
    camera_entries: list[dict[str, Any]] = []
    calibrated_count = 0
    uncalibrated_count = 0
    deleted_count = 0
    active_monitoring_count = 0

    for assignment in ctx["assignments"]:
        cam_id = assignment["camera_id"]
        if assignment["camera_deleted"]:
            deleted_count += 1
            camera_entries.append(
                {
                    "assignment_id": assignment["id"],
                    "floor_id": assignment["floor_id"],
                    "event_id": assignment["event_id"],
                    "camera_id": cam_id,
                    "camera_name": assignment["camera_name_snapshot"],
                    "camera_deleted": True,
                    "label": assignment["label"],
                    "camera": None,
                    "calibration": {
                        "calibrated": False,
                        "frame": "camera_deleted",
                        "ground_control": None,
                    },
                    "latest_observation": None,
                }
            )
            continue

        cam_record = sec_store.cameras.get_camera(identity, cam_id)
        if cam_record is None:
            continue
        view = build_camera_view(cam_record, sources)
        _, snap = camera_session_snapshot(cam_id, cam_record.get("last_session_id"))
        obs = snap.get("observation") if snap else None
        ground_control = cam_record["config"].get("calibration")
        if ground_control is not None:
            calibrated_count += 1
        else:
            uncalibrated_count += 1
        if view["status"] in {"connecting", "streaming", "stale", "paused", "reconnecting"}:
            active_monitoring_count += 1

        camera_entries.append(
            {
                "assignment_id": assignment["id"],
                "floor_id": assignment["floor_id"],
                "event_id": assignment["event_id"],
                "camera_id": cam_id,
                "camera_name": view["display_name"],
                "camera_deleted": False,
                "label": assignment["label"],
                "camera": view,
                "calibration": {
                    "calibrated": ground_control is not None,
                    "frame": "per_camera_ground_plane" if ground_control is not None else "uncalibrated_image_pixels",
                    "ground_control": ground_control,
                },
                "latest_observation": obs,
            }
        )

    events_with_state: list[dict[str, Any]] = []
    for ev in ctx["events"]:
        enriched_sessions: list[dict[str, Any]] = []
        for binding in ev.get("bound_sessions", []):
            sess = session_if_present(binding["session_id"])
            snap = sess.snapshot(include_frame=False) if sess is not None else None
            enriched_sessions.append(
                {
                    **binding,
                    "state": snap.get("state") if snap else "inactive_or_archived",
                }
            )
        events_with_state.append({**ev, "bound_sessions": enriched_sessions})

    active_events = [ev for ev in events_with_state if ev["status"] == "active"]
    return {
        "venue": ctx["venue"],
        "notice": VENUE_MONITORING_NOTICE,
        "fov_disclaimer": FOV_DISCLAIMER,
        "aggregation_policy": "per_camera_isolated",
        "summation_prohibited": True,
        "floors": ctx["floors"],
        "events": events_with_state,
        "active_events": active_events,
        "cameras": camera_entries,
        "summary": {
            "total_floors": len(ctx["floors"]),
            "assigned_cameras": len(camera_entries),
            "deleted_cameras": deleted_count,
            "calibrated_cameras": calibrated_count,
            "uncalibrated_cameras": uncalibrated_count,
            "active_monitoring_cameras": active_monitoring_count,
            "active_events": len(active_events),
        },
    }
