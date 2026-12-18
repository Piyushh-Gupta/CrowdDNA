"""Authenticated geometry, measurements, notes and evidence for existing artifacts."""

import io
from collections import OrderedDict
from pathlib import Path
from sqlite3 import IntegrityError
from threading import Lock
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from crowdflow_dna.api.access import actor
from crowdflow_dna.api.jobs.manager import get_job_manager
from crowdflow_dna.api.operational_models import (
    ArtifactKind,
    Bookmark,
    Checkpoint,
    GeometryChange,
    Incident,
    NoteChange,
    PassageGateChange,
    SceneLayoutChange,
    Shape,
)
from crowdflow_dna.api.operational_runner import (
    analyze_offline,
    heatmaps_from_job,
    heatmaps_from_recording,
)
from crowdflow_dna.api.operational_store import OperationalConflict
from crowdflow_dna.api.passage_intelligence import (
    evaluate_passage_intelligence,
    filter_passage_tracks,
    job_passage_observations,
    passage_to_csv,
    recording_passage_observations,
)
from crowdflow_dna.api.routes.inference import _completed_job, _resolved_mot_rows
from crowdflow_dna.api.routes.live import _recording, _require_local, session_if_present
from crowdflow_dna.api.schemas.inference import JobStatusEnum
from crowdflow_dna.api.security import Identity, security_store
from crowdflow_dna.api.spatial_archive import (
    WINDOW_US,
    ArchiveUnavailable,
    encode_window,
    media_index,
    recording_frames,
    signature,
    upload_frames,
)
from crowdflow_dna.api.storage import artifact_id

router = APIRouter(prefix="/api/operations", tags=["Operations"])


def _scope(kind: ArtifactKind, artifact: str, request: Request) -> tuple[str, str, Identity]:
    identity = actor(request)
    try:
        canonical = artifact_id(kind, artifact)
    except ValueError:
        raise HTTPException(404, "Artifact not found.") from None
    if not security_store().permits(identity, kind, canonical):
        raise HTTPException(404, "Artifact not found.")
    return kind, canonical, identity


@router.get("/incidents")
def incidents(request: Request, before: float = Query(default=4_102_444_800, gt=0),
              limit: int = Query(default=100, ge=1, le=200),
              before_key: str | None = Query(default=None, pattern=r"^(job|live)/[0-9a-f-]{36}/[0-9a-f-]{36}$"),
              ) -> list[dict]:
    """List recent incidents for visible artifacts."""
    identity = actor(request)
    return security_store().operations.incidents(identity.username, identity.role == "admin", before, limit, before_key)


@router.get("/{kind}/{artifact}")
def snapshot(history: bool = False, scope: tuple[str, str, Identity] = Depends(_scope)) -> dict:
    """Load saved geometry, or the complete operational archive on demand."""
    return security_store().operations.snapshot(*scope[:2], history=history)


@router.get("/{kind}/{artifact}/telemetry")
def telemetry(scope: tuple[str, str, Identity] = Depends(_scope)) -> dict:
    """Return revision measurements and independent, authoritative artifact heatmaps."""
    kind, artifact, _ = scope
    store = security_store().operations
    active = store.latest(kind, artifact)
    result = {"active": active, **store.telemetry(kind, artifact, active["revision"])} if active else {}
    heatmaps = store.heatmaps(kind, artifact)
    if heatmaps is None:
        if kind == "job":
            manager = get_job_manager()
            job = manager.get_job(artifact)
            if job and job.status == JobStatusEnum.COMPLETED and job.result and job.result.timeline:
                tracks = _resolved_mot_rows(job, manager)
                if tracks:
                    try:
                        heatmaps = heatmaps_from_job(job.result, tracks)
                    except OperationalConflict:
                        pass
        else:
            heatmaps = heatmaps_from_recording(_recording(UUID(artifact)))
        if heatmaps is not None:
            try:
                store.save_heatmaps(kind, artifact, heatmaps)
            except IntegrityError:
                raise HTTPException(404, "Artifact not found.") from None
    if heatmaps is not None:
        result["heatmaps"] = heatmaps
    return result


@router.get("/{kind}/{artifact}/spatial")
def spatial_window(
    request: Request,
    start_us: int = Query(default=0, ge=0, le=2_000_000_000),
    scope: tuple[str, str, Identity] = Depends(_scope),
) -> Response:
    """Read a bounded spatial window on the exact media clock for an owned archive."""
    kind, artifact, identity = scope
    start, end = start_us, start_us + WINDOW_US
    try:
        if kind == "job":
            manager = get_job_manager()
            job = _completed_job(artifact, manager)
            result = job.result
            storage = manager._storage_dir
            if result is None or not result.source_video_path or storage is None:
                raise ArchiveUnavailable("Retained source video is unavailable.")
            path = Path(result.source_video_path).absolute()
            if path.parent != storage.resolve() / artifact or path.name.lower() not in {"source.mp4", "source.avi"}:
                raise ArchiveUnavailable("Retained source video is unavailable.")
            stamp = signature(path)
            media = media_index(path, stamp, upload=True)
            scene, frames = upload_frames(UUID(artifact), media, result, _resolved_mot_rows(job, manager), start, end)
        else:
            _require_local(request)
            root = _recording(UUID(artifact))
            path = root / "recording.mp4"
            stamp = signature(path)
            media = media_index(path, stamp, upload=False)
            scene, frames = recording_frames(UUID(artifact), media, root, start, end)
        payload = encode_window(scene, frames, start, end)
        if not security_store().permits(identity, kind, artifact) or signature(path) != stamp:
            raise HTTPException(404, "Artifact not found.")
    except ArchiveUnavailable as exc:
        raise HTTPException(409, str(exc)) from None
    except (OSError, KeyError, TypeError, ValueError):
        raise HTTPException(409, "Retained spatial evidence could not be verified.") from None
    return Response(payload, media_type="application/json", headers={"Cache-Control": "private, no-store"})


@router.put("/{kind}/{artifact}/geometry")
def revise(change: GeometryChange, scope: tuple[str, str, Identity] = Depends(_scope)) -> dict:
    """Save an audited geometry revision without overwriting historical settings."""
    try:
        store = security_store().operations
        if scope[0] == "live":
            return store.revise(*scope[:2], scope[2].username, change)
        manager = get_job_manager()
        job = _completed_job(scope[1], manager)
        if job.result is None or not job.result.timeline or job.result.metadata is None:
            raise OperationalConflict("Complete analyzed observations are required for this job.")
        saved = store.revise(*scope[:2], scope[2].username, change)
        if saved["shapes"]:
            analyze_offline(store, scope[1], saved, job.result, _resolved_mot_rows(job, manager))
        return saved
    except OperationalConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except IntegrityError:
        raise HTTPException(404, "Artifact not found.") from None


@router.get("/{kind}/{artifact}/scene-layout")
def scene_layout(scope: tuple[str, str, Identity] = Depends(_scope)) -> dict | None:
    """Read the artifact's saved visual layout."""
    return security_store().operations.scene_layout(*scope[:2])


@router.put("/{kind}/{artifact}/scene-layout")
def save_scene_layout(change: SceneLayoutChange, scope: tuple[str, str, Identity] = Depends(_scope)) -> dict:
    """Save visual geometry independently of authoritative measurement geometry."""
    try:
        return security_store().operations.save_scene_layout(*scope[:2], change)
    except OperationalConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except IntegrityError:
        raise HTTPException(404, "Artifact not found.") from None


@router.put("/{kind}/{artifact}/bookmarks", status_code=204)
def bookmark(payload: Bookmark, scope: tuple[str, str, Identity] = Depends(_scope)) -> Response:
    """Save an operator frame reference without accepting client-generated counts."""
    kind, artifact, identity = scope
    store = security_store().operations
    try:
        active = store.latest(kind, artifact)
        if active is None and payload.expected_revision is None:
            active = store.revise(kind, artifact, identity.username, GeometryChange(expected_revision=None, shapes=[]))
        if active is None or payload.expected_revision not in (None, active["revision"]):
            raise OperationalConflict("Geometry changed. Refresh the observation before bookmarking.")
        item = Incident(id=payload.id, type="Bookmark", time=payload.time, frame=payload.frame, epoch=payload.epoch)
        store.checkpoint(kind, artifact, identity.username, Checkpoint(
            revision=active["revision"], run_id=payload.id, serial=1, first_time=item.time, last_time=item.time,
            clock="source" if kind == "job" else "session", metrics=[], incidents=[item],
        ), bookmark=True)
    except OperationalConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except IntegrityError:
        raise HTTPException(404, "Artifact not found.") from None
    return Response(status_code=204)


@router.put("/{kind}/{artifact}/incidents/{incident}", status_code=204)
def note(incident: UUID, payload: NoteChange, scope: tuple[str, str, Identity] = Depends(_scope)) -> Response:
    """Save an investigation note without altering the original observation."""
    if not security_store().operations.change_incident(*scope[:2], str(incident), scope[2].username, note=payload.note):
        raise HTTPException(404, "Incident not found.")
    return Response(status_code=204)


@router.delete("/{kind}/{artifact}/incidents/{incident}", status_code=204)
def delete_incident(incident: UUID, scope: tuple[str, str, Identity] = Depends(_scope)) -> Response:
    """Delete the incident content and prevent retry-driven reappearance."""
    if not security_store().operations.change_incident(*scope[:2], str(incident), scope[2].username, delete=True):
        raise HTTPException(404, "Incident not found.")
    return Response(status_code=204)


def _normalize_jpeg(payload: bytes) -> bytes:
    if not payload or len(payload) > 60_000:
        raise HTTPException(413, "Evidence exceeds the image limit.")
    try:
        with Image.open(io.BytesIO(payload), formats=["JPEG"]) as image:
            if image.width > 640 or image.height > 480:
                raise HTTPException(422, "Evidence dimensions exceed the image limit.")
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="JPEG", quality=75)
            return buffer.getvalue()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(422, "Evidence must be a valid JPEG.") from None


@router.put("/{kind}/{artifact}/incidents/{incident}/evidence", status_code=204)
async def attach_evidence(
    incident: UUID, request: Request, scope: tuple[str, str, Identity] = Depends(_scope),
) -> Response:
    """Validate and store a bounded JPEG without retaining its embedded metadata."""
    if request.headers.get("content-type") != "image/jpeg":
        raise HTTPException(415, "Evidence must be a JPEG.")
    image = await run_in_threadpool(_normalize_jpeg, await request.body())
    try:
        saved = await run_in_threadpool(security_store().operations.change_incident, *scope[:2],
                                        str(incident), scope[2].username, evidence=image)
    except OperationalConflict as exc:
        raise HTTPException(409, str(exc)) from None
    if not saved:
        raise HTTPException(404, "Incident not found.")
    return Response(status_code=204)


@router.get("/{kind}/{artifact}/incidents/{incident}/evidence")
def evidence(incident: UUID, scope: tuple[str, str, Identity] = Depends(_scope)) -> Response:
    """Read retained incident evidence using the artifact's access boundary."""
    image = security_store().operations.evidence(*scope[:2], str(incident))
    if image is None:
        raise HTTPException(404, "Evidence not found.")
    return Response(image, media_type="image/jpeg")


_PASSAGE_CACHE_LIMIT = 12
_passage_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_passage_cache_lock = Lock()


def invalidate_passage_cache(kind: str, artifact: str) -> None:
    """Evict cached passage reports when an artifact is deleted or purged."""
    with _passage_cache_lock:
        for key in [k for k in _passage_cache if k[0] == kind and k[1] == artifact]:
            del _passage_cache[key]


def _safe_sig(path: Path | None) -> tuple[int, int, int] | None:
    if path is None:
        return None
    try:
        return signature(path)
    except (ArchiveUnavailable, OSError):
        return None


def _passage_report(
    kind: str,
    artifact: str,
    request: Request,
    *,
    requested_revision: int | None = None,
    requested_gate_revision: int | None = None,
    gate_unconfigured: bool = False,
    retrospective: bool = False,
    zone_id: str | None = None,
    direction: str | None = None,
    trip_status: str | None = None,
    track_id: int | None = None,
    limit: int | None = 200,
    offset: int = 0,
) -> dict:
    if requested_gate_revision is not None and gate_unconfigured:
        raise HTTPException(422, "Cannot combine gate_revision with gate_unconfigured.")
    store = security_store().operations
    if requested_revision is not None:
        active = store.revision(kind, artifact, requested_revision)
        if active is None:
            raise HTTPException(404, "Geometry revision not found.")
    else:
        active = store.latest(kind, artifact)
    shapes = [Shape.model_validate(item) for item in active["shapes"]] if active else []
    revision = active["revision"] if active else None
    if gate_unconfigured:
        gates = None
    elif requested_gate_revision is not None:
        if revision is None:
            raise HTTPException(404, "Gate revision not found.")
        gate_hist = store.passage_gate_history(kind, artifact, revision)
        gates = next((row for row in gate_hist if row.get("gate_revision") == requested_gate_revision), None)
        if gates is None:
            raise HTTPException(404, "Gate revision not found.")
    else:
        gates = store.passage_gates(kind, artifact, revision) if revision is not None else None
    gate_revision = gates.get("gate_revision") if gates else None

    try:
        if kind == "job":
            manager = get_job_manager()
            job = _completed_job(artifact, manager)
            result = job.result
            if result is None or not result.timeline:
                raise HTTPException(409, "Completed analyzed observations are required.")
            storage = manager._storage_dir
            source_path: Path | None = None
            if result.source_video_path and storage is not None:
                candidate = Path(result.source_video_path).absolute()
                if candidate.parent == storage.resolve() / artifact and candidate.name.lower() in {"source.mp4", "source.avi"}:
                    source_path = candidate
            mot_path = storage.resolve() / artifact / "predictions_mot.txt" if storage is not None else None
            content_sig = (_safe_sig(source_path), _safe_sig(mot_path), len(result.timeline))
            cache_key = (kind, artifact, revision, gate_revision, gate_unconfigured, retrospective, content_sig)
            with _passage_cache_lock:
                report = _passage_cache.get(cache_key)
                if report is not None:
                    _passage_cache.move_to_end(cache_key)
            if report is None:
                media = None
                if source_path is not None:
                    try:
                        media = media_index(source_path, signature(source_path), upload=True)
                    except (ArchiveUnavailable, OSError, KeyError, TypeError, ValueError):
                        media = None
                frames, clock = job_passage_observations(
                    result,
                    _resolved_mot_rows(job, manager),
                    media,
                    artifact=UUID(artifact),
                )
                report = evaluate_passage_intelligence(
                    shapes=shapes,
                    gates=gates,
                    frames=frames,
                    revision=revision,
                    clock=clock,
                    evaluation_mode="retrospective",
                    total_recording_observations=len(frames),
                    max_tracks=None,
                )
                with _passage_cache_lock:
                    _passage_cache[cache_key] = report
                    _passage_cache.move_to_end(cache_key)
                    while len(_passage_cache) > _PASSAGE_CACHE_LIMIT:
                        _passage_cache.popitem(last=False)
        else:
            _require_local(request)
            root = _recording(UUID(artifact))
            session_file = root / "session.json"
            obs_file = root / "observations.jsonl"
            active_session = session_if_present(artifact)
            disk_ready = session_file.is_file() and obs_file.is_file()
            live_state = active_session.snapshot(include_frame=False).get("state") if active_session else None
            if (
                requested_revision is None
                and requested_gate_revision is None
                and not gate_unconfigured
                and not retrospective
                and active_session is not None
                and (
                    live_state in {"ready", "connecting", "streaming", "reconnecting", "paused", "stopping"}
                    or not disk_ready
                )
            ):
                if active_session.operational_analysis is not None:
                    report = active_session.operational_analysis.passage_report()
                else:
                    report = evaluate_passage_intelligence(
                        shapes=shapes,
                        gates=gates,
                        frames=[],
                        revision=revision,
                        clock="session_receipt",
                        evaluation_mode="live_incremental",
                        total_recording_observations=0,
                    )
            else:
                if not disk_ready:
                    raise HTTPException(404, "Recording is unavailable.")
                recording_mp4 = root / "recording.mp4"
                content_sig = (_safe_sig(session_file), _safe_sig(obs_file), _safe_sig(recording_mp4))
                cache_key = (kind, artifact, revision, gate_revision, gate_unconfigured, retrospective, content_sig)
                with _passage_cache_lock:
                    report = _passage_cache.get(cache_key)
                    if report is not None:
                        _passage_cache.move_to_end(cache_key)
                if report is None:
                    media = None
                    if recording_mp4.is_file():
                        try:
                            media = media_index(recording_mp4, signature(recording_mp4), upload=False)
                        except (ArchiveUnavailable, OSError, KeyError, TypeError, ValueError):
                            media = None
                    frames, clock = recording_passage_observations(root, media, artifact=UUID(artifact))
                    total_recording_obs = len(frames)
                    has_rev_provenance = any(
                        f.geometry_revision is not None or f.gate_revision is not None for f in frames
                    )
                    eval_mode = "retrospective"
                    if retrospective:
                        eval_mode = "retrospective"
                    elif has_rev_provenance and revision is not None:
                        matched_frames = [
                            f for f in frames
                            if (f.geometry_revision, f.gate_revision) == (revision, gate_revision)
                        ]
                        has_later_rev = any(
                            (f.geometry_revision or 0, f.gate_revision or 0) > (revision, gate_revision or 0)
                            for f in frames
                            if f.geometry_revision is not None
                        )
                        change_time = max(
                            float(active["created_at"]) if active else 0.0,
                            float(gates["updated_at"]) if gates else 0.0,
                        )
                        is_post_stop_edit = (
                            not has_later_rev
                            and not matched_frames
                            and not gate_unconfigured
                            and change_time >= obs_file.stat().st_mtime
                        )
                        if is_post_stop_edit:
                            eval_mode = "retrospective"
                        else:
                            frames = matched_frames
                            eval_mode = "historical_window"
                    report = evaluate_passage_intelligence(
                        shapes=shapes,
                        gates=gates,
                        frames=frames,
                        revision=revision,
                        clock=clock,
                        evaluation_mode=eval_mode,
                        total_recording_observations=total_recording_obs,
                        max_tracks=None,
                    )
                    if report.get("summary") is not None:
                        report["summary"]["gate_revision"] = gate_revision
                    with _passage_cache_lock:
                        _passage_cache[cache_key] = report
                        _passage_cache.move_to_end(cache_key)
                        while len(_passage_cache) > _PASSAGE_CACHE_LIMIT:
                            _passage_cache.popitem(last=False)
    except OperationalConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except (OSError, KeyError, TypeError, ValueError):
        raise HTTPException(409, "Passage intelligence could not be evaluated.") from None

    return filter_passage_tracks(
        report,
        zone_id=zone_id,
        direction=direction,
        trip_status=trip_status,
        track_id=track_id,
        limit=limit,
        offset=offset,
    )


@router.get("/{kind}/{artifact}/passage")
def passage(
    request: Request,
    revision: int | None = Query(default=None, ge=1),
    gate_revision: int | None = Query(default=None, ge=1),
    gate_unconfigured: bool = Query(default=False),
    retrospective: bool = Query(default=False),
    zone_id: str | None = Query(default=None),
    direction: Literal["A → B", "B → A", "mixed", "none"] | None = Query(default=None),
    trip_status: Literal["complete", "partial", "ambiguous", "unavailable"] | None = Query(default=None),
    track_id: int | None = Query(default=None, ge=0),
    limit: int = Query(default=200, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
    scope: tuple[str, str, Identity] = Depends(_scope),
) -> dict:
    """Evaluate authoritative passage KPIs, time series, and track journeys for an owned artifact."""
    kind, artifact, _ = scope
    return _passage_report(
        kind,
        artifact,
        request,
        requested_revision=revision,
        requested_gate_revision=gate_revision,
        gate_unconfigured=gate_unconfigured,
        retrospective=retrospective,
        zone_id=zone_id,
        direction=direction,
        trip_status=trip_status,
        track_id=track_id,
        limit=limit,
        offset=offset,
    )


@router.get("/{kind}/{artifact}/passage-gates")
def read_passage_gates(
    history: bool = False,
    revision: int | None = Query(default=None, ge=1),
    scope: tuple[str, str, Identity] = Depends(_scope),
) -> dict:
    """Read active or historical immutable passage gate role assignments."""
    kind, artifact, _ = scope
    store = security_store().operations
    active = store.passage_gates(kind, artifact, revision)
    if history:
        return {"active": active, "history": store.passage_gate_history(kind, artifact, revision)}
    return active or {"revision": revision, "gate_revision": None, "entry_ids": [], "midpoint_ids": [], "exit_ids": []}


@router.put("/{kind}/{artifact}/passage-gates")
def save_passage_gates(
    change: PassageGateChange,
    request: Request,
    scope: tuple[str, str, Identity] = Depends(_scope),
) -> dict:
    """Append an immutable entry, midpoint, and exit gate configuration for the active revision."""
    kind, artifact, identity = scope
    if kind == "live":
        _require_local(request)
    try:
        return security_store().operations.save_passage_gates(kind, artifact, identity.username, change)
    except OperationalConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get("/{kind}/{artifact}/passage.csv")
def export_passage_csv(
    request: Request,
    revision: int | None = Query(default=None, ge=1),
    gate_revision: int | None = Query(default=None, ge=1),
    gate_unconfigured: bool = Query(default=False),
    retrospective: bool = Query(default=False),
    zone_id: str | None = Query(default=None),
    direction: Literal["A → B", "B → A", "mixed", "none"] | None = Query(default=None),
    trip_status: Literal["complete", "partial", "ambiguous", "unavailable"] | None = Query(default=None),
    track_id: int | None = Query(default=None, ge=0),
    scope: tuple[str, str, Identity] = Depends(_scope),
) -> Response:
    """Export all filtered authoritative track passage rows and provenance metadata as CSV."""
    kind, artifact, _ = scope
    report = _passage_report(
        kind,
        artifact,
        request,
        requested_revision=revision,
        requested_gate_revision=gate_revision,
        gate_unconfigured=gate_unconfigured,
        retrospective=retrospective,
        zone_id=zone_id,
        direction=direction,
        trip_status=trip_status,
        track_id=track_id,
        limit=None,
        offset=0,
    )
    csv_body = passage_to_csv(report, kind=kind, artifact=artifact)
    return Response(
        csv_body,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="crowddna-{kind}-{artifact}-passage.csv"',
            "Cache-Control": "private, no-store",
        },
    )

