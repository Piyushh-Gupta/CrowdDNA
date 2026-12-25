"""Authenticated queue enrollment, revision history, and evidence exports."""

from collections.abc import Iterator
import csv
import io
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from crowdflow_dna.api.access import actor
from crowdflow_dna.api.passage_intelligence import _safe_csv_cell
from crowdflow_dna.api.routes.live import _recording, _require_local, session_if_present
from crowdflow_dna.api.security import Identity, security_store
from crowdflow_dna.queueing.schemas import QueueDefinition, QueueSession, QueueSessionReport, QueueUpdate, QueueWrite
from crowdflow_dna.queueing.store import QueueConflictError, QueueNotFoundError, QueueStore

router = APIRouter(prefix="/api/queues", tags=["Queue intelligence"])
_TERMINAL_STATES = {"completed", "stopped", "failed"}
_CSV_CONTEXT = (
    "queue_id", "queue_name", "queue_revision", "session_id", "camera_id", "source_id", "venue_id", "floor_id", "event_id",
    "clock", "measurement_status", "session_status", "started_at", "updated_at",
)
_CSV_EVIDENCE = (
    "timestamp_s", "media_us", "epoch", "source_frame_index", "geometry_revision", "gate_revision", "valid",
    "gap_before", "occupancy", "estimated_queue_length", "arrivals", "services", "exits", "arrival_rate_per_min",
    "service_rate_per_min", "throughput_per_min", "connected_span_s", "growth_per_min", "observed_wait_count",
    "observed_wait_mean_s", "censored_wait_count", "active_wait_count", "estimated_wait_s", "id", "kind", "track_id",
    "wait_s", "reason",
)


def _scope(request: Request) -> Iterator[tuple[Identity, QueueStore]]:
    _require_local(request)
    try:
        yield actor(request), security_store().queues
    except QueueNotFoundError as error:
        raise HTTPException(404, str(error)) from None
    except QueueConflictError as error:
        raise HTTPException(409, str(error)) from None


Scope = Annotated[tuple[Identity, QueueStore], Depends(_scope)]


def _require_writer(identity: Identity) -> None:
    if identity.role not in {"admin", "operator"}:
        raise HTTPException(403, "Operator access required.")


def _media_ready(session_id: UUID) -> bool:
    try:
        root = _recording(session_id)
        manifest, video, observations = (root / name for name in ("session.json", "recording.mp4", "observations.jsonl"))
        if not manifest.is_file() or manifest.resolve() != manifest:
            return False
        if video.is_file() and video.resolve() == video:
            return True
        if not observations.is_file() or observations.resolve() != observations:
            return False
        first_frame = next(root.glob("[0-9]" * 8 + ".jpg"), None)
        return first_frame is not None and first_frame.is_file() and first_frame.resolve() == first_frame
    except (HTTPException, OSError, RuntimeError):
        return False


def _with_session_state(result: QueueSession) -> None:
    session = session_if_present(result.session_id)
    state = session.snapshot(include_frame=False)["state"] if session is not None else None
    result.runtime_state = state
    if result.status == "active" and (state is None or state in _TERMINAL_STATES):
        result.status = "interrupted"
    if result.status != "active":
        result.recording_available = _media_ready(result.session_id)


def _session_report(
    scope: tuple[Identity, QueueStore], queue_id: UUID, session_id: UUID, revision: int | None,
) -> QueueSessionReport:
    identity, store = scope
    report = store.session(identity, str(queue_id), str(session_id), revision=revision)
    if report is None:
        raise QueueNotFoundError("Queue session or revision not found.")
    _with_session_state(report)
    return report


def _report_csv(report: QueueSessionReport) -> str:
    definition = report.definition
    context = {
        "queue_id": definition.id, "queue_name": definition.name, "queue_revision": definition.revision,
        "session_id": report.session_id, "camera_id": definition.camera_id, "source_id": definition.source_id,
        "venue_id": definition.venue_id,
        "floor_id": definition.floor_id, "event_id": definition.event_id, "clock": report.clock,
        "measurement_status": report.measurement_status, "session_status": report.status,
        "started_at": report.started_at, "updated_at": report.updated_at,
    }
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, ("record_type", *_CSV_CONTEXT, *_CSV_EVIDENCE), extrasaction="ignore")
    writer.writeheader()
    for kind, rows in (("summary", [report.summary]), ("sample", report.series), ("event", report.events)):
        for item in rows:
            cells = {**item, **context, "record_type": kind}
            writer.writerow({key: _safe_csv_cell(value) if isinstance(value, str) else value for key, value in cells.items()})
    return buffer.getvalue()


def _attachment(report: QueueSessionReport, extension: str) -> dict[str, str]:
    filename = f"queue-{report.definition.id}-{report.session_id}-r{report.revision}.{extension}"
    return {"Content-Disposition": f'attachment; filename="{filename}"'}


@router.get("")
def list_queues(
    scope: Scope,
    camera_id: UUID | None = None,
    include_retired: bool = False,
    limit: Annotated[int, Query(ge=1, le=100)] = 100,
    offset: Annotated[int, Query(ge=0, le=400)] = 0,
) -> dict[str, list[QueueDefinition]]:
    """List accessible queues for one camera or a bounded portion of the inventory."""
    identity, store = scope
    return {"queues": store.list_definitions(
        identity, camera_id=str(camera_id) if camera_id is not None else None,
        include_retired=include_retired, limit=limit, offset=offset,
    )}


@router.post("", status_code=201)
def create_queue(change: QueueWrite, scope: Scope) -> QueueDefinition:
    """Enroll a queue for subsequent sessions on a permitted camera."""
    identity, store = scope
    _require_writer(identity)
    return store.create(identity, change)


@router.get("/{queue_id}")
def get_queue(queue_id: UUID, scope: Scope) -> QueueDefinition:
    """Return the authorized latest queue revision."""
    identity, store = scope
    definition = store.get(identity, str(queue_id))
    if definition is None:
        raise QueueNotFoundError("Queue not found.")
    return definition


@router.put("/{queue_id}")
def update_queue(queue_id: UUID, change: QueueUpdate, scope: Scope) -> QueueDefinition:
    """Publish a configuration revision without replacing any historical geometry."""
    identity, store = scope
    _require_writer(identity)
    return store.revise(identity, str(queue_id), change)


@router.delete("/{queue_id}", status_code=204, response_class=Response)
def retire_queue(queue_id: UUID, expected_revision: Annotated[int, Query(ge=1)], scope: Scope) -> Response:
    """Stop future monitoring of a queue while retaining its authorized history."""
    identity, store = scope
    _require_writer(identity)
    store.retire(identity, str(queue_id), expected_revision)
    return Response(status_code=204)


@router.get("/{queue_id}/revisions")
def list_queue_revisions(queue_id: UUID, scope: Scope) -> dict[str, list[QueueDefinition]]:
    """List the exact normalized shape definitions retained for this queue."""
    identity, store = scope
    return {"revisions": store.revisions(identity, str(queue_id))}


@router.get("/{queue_id}/sessions")
def list_queue_sessions(queue_id: UUID, scope: Scope) -> dict[str, list[QueueSession]]:
    """List bounded authorized evidence sessions for the queue."""
    identity, store = scope
    sessions = store.sessions(identity, str(queue_id))
    for session in sessions:
        _with_session_state(session)
    return {"sessions": sessions}


@router.get("/{queue_id}/sessions/{session_id}.csv")
def export_queue_csv(
    queue_id: UUID, session_id: UUID, scope: Scope, revision: Annotated[int | None, Query(ge=1)] = None,
) -> Response:
    """Download bounded queue evidence and its camera and revision identifiers as CSV."""
    report = _session_report(scope, queue_id, session_id, revision)
    return Response(_report_csv(report), media_type="text/csv", headers=_attachment(report, "csv"))


@router.get("/{queue_id}/sessions/{session_id}.json")
def export_queue_json(
    queue_id: UUID, session_id: UUID, scope: Scope, revision: Annotated[int | None, Query(ge=1)] = None,
) -> Response:
    """Download the bounded measured report with its frozen geometry."""
    report = _session_report(scope, queue_id, session_id, revision)
    return Response(report.model_dump_json(), media_type="application/json", headers=_attachment(report, "json"))


@router.get("/{queue_id}/sessions/{session_id}")
def get_queue_session(
    queue_id: UUID, session_id: UUID, scope: Scope, revision: Annotated[int | None, Query(ge=1)] = None,
) -> QueueSessionReport:
    """Read queue measurements with the exact definition pinned to the session."""
    return _session_report(scope, queue_id, session_id, revision)
