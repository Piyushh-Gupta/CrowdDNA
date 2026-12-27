"""Authorized historical inventory, observations, and source-time evidence adapters."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
import heapq
from itertools import islice
import json
import math
from pathlib import Path
from subprocess import CalledProcessError
from typing import Any, Literal, TypedDict
from uuid import UUID

from fastapi import HTTPException

from crowdflow_dna.api.jobs.manager import get_job_manager
from crowdflow_dna.api.routes.live import _recording, _root as _recordings_root
from crowdflow_dna.api.security import Identity, security_store
from crowdflow_dna.api.spatial_archive import (
    ArchiveUnavailable,
    MAX_BYTES,
    media_index,
    recording_frames,
    recording_index,
    retained,
    signature,
    upload_frames,
)
from crowdflow_dna.predictive import detect_temporal_anomalies, extract_features_from_job, extract_features_from_live_rows
from crowdflow_dna.predictive.features import normalize_occupancy_basis

ArtifactKind = Literal["job", "live"]
MAX_TIMELINE = 240
MAX_EVENTS = 160
MAX_RECORDED_BYTES = 128 * 1024 * 1024
# Live recording admission allows at most 16 retained recordings.
MAX_LEGACY_RECORDINGS = 16
_READ_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError)
_HISTORY = """
    SELECT o.artifact, h.camera_id, h.started_at, h.ended_at, h.final_state, h.recording_enabled,
           e.venue_id, e.floor_id, e.event_id,
           CASE WHEN c.owner_username = o.username OR ? THEN c.display_name END,
           coalesce(o.username,h.owner_username), o.username IS NULL
    FROM ownership o
    LEFT JOIN camera_session_history h ON h.session_id=o.artifact
    LEFT JOIN cameras c ON c.id=h.camera_id
    LEFT JOIN operational_event_sessions e ON e.rowid=(
        SELECT min(b.rowid) FROM operational_event_sessions b WHERE b.session_id=o.artifact
        GROUP BY b.session_id HAVING count(*)=1
    )
    WHERE o.kind='live' AND (? OR o.username=?)
"""
_EXPIRED = """
    SELECT h.session_id,h.camera_id,h.started_at,h.ended_at,h.final_state,h.recording_enabled,
           NULL,NULL,NULL,NULL,h.owner_username,1
    FROM camera_session_history h WHERE (? OR h.owner_username=?)
    AND EXISTS (SELECT 1 FROM audit a WHERE a.target=h.session_id AND a.event='recording_deleted')
    AND NOT EXISTS (SELECT 1 FROM ownership o WHERE o.kind='live' AND o.artifact=h.session_id)
"""


@dataclass(frozen=True)
class Filters:
    """Bounded inventory and event query parameters."""

    kind: ArtifactKind | None = None
    camera_id: str | None = None
    venue_id: str | None = None
    floor_id: str | None = None
    event_id: str | None = None
    severity: str | None = None
    from_ts: float | None = None
    to_ts: float | None = None
    search: str = ""
    limit: int = 30
    offset: int = 0


def _number(value: Any) -> float | None:
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _identifier(value: Any) -> str | None:
    try:
        return str(UUID(str(value)))
    except (TypeError, ValueError):
        return None


def _recording_root(artifact_id: str) -> Path | None:
    try:
        return _recording(UUID(artifact_id))
    except (HTTPException, OSError, RuntimeError):
        return None


def _manifest(root: Path | None, artifact_id: str) -> dict[str, Any] | None:
    if root is None:
        return None
    path = root / "session.json"
    try:
        if path.stat().st_size > 1024 * 1024:
            return None
        parsed = json.loads(retained(path).read_bytes())
        return parsed if isinstance(parsed, dict) and parsed.get("id") == artifact_id else None
    except _READ_ERRORS:
        return None


def _media_for_live(artifact_id: str, expected: bool | None) -> tuple[str, Path | None, dict[str, Any] | None]:
    root = _recording_root(artifact_id)
    manifest = _manifest(root, artifact_id)
    if root is None:
        return "unavailable", None, None
    if manifest is None:
        if (root / "session.json").exists():
            return "corrupt", None, None
        return ("missing" if expected else "unavailable"), None, None
    path = root / "recording.mp4"
    if path.is_file() and path.resolve() == path:
        return "ready", path, manifest
    observations = root / "observations.jsonl"
    # Building a new export can change presentation timestamps. Investigation
    # only opens a video once that export is actually retained and verifiable.
    if observations.is_file() and observations.resolve() == observations:
        return "unavailable", None, manifest
    return "missing", None, manifest


def _job_path(job: Any) -> Path | None:
    storage = get_job_manager()._storage_dir
    if not job.result or not job.result.source_video_path or storage is None:
        return None
    path = Path(job.result.source_video_path).absolute()
    if path.parent != storage.resolve() / job.job_id or path.name.lower() not in {"source.mp4", "source.avi"}:
        return None
    return path


def _job_metadata(job: Any) -> dict[str, Any]:
    path = _job_path(job)
    state = "unavailable" if path is None else "ready" if path.is_file() and path.resolve() == path else "missing"
    return {
        "kind": "job", "id": job.job_id, "title": (job.source_filename or "Uploaded video")[:180],
        "status": job.status.value, "created_at": job.created_at.timestamp(),
        "ended_at": job.completed_at.timestamp() if job.completed_at else None,
        "camera_id": None, "venue_id": None, "floor_id": None, "event_id": None, "media_state": state,
    }


def _live_metadata(row: Any) -> dict[str, Any]:
    artifact, camera, started, ended, status, expected, venue, floor, event, name, _, deleted = row
    state, _, manifest = ("expired", None, None) if deleted else _media_for_live(artifact, expected)
    manifest = manifest or {}
    return {
        "kind": "live", "id": artifact, "title": f"{name} recording" if name else "Live recording",
        "status": status or manifest.get("state", "unknown"),
        "created_at": started if started is not None else _number(manifest.get("created_at")), "ended_at": ended,
        "camera_id": camera or _identifier(manifest.get("camera_id")), "camera_name": name,
        "venue_id": venue, "floor_id": floor, "event_id": event, "media_state": state,
    }


def _expired_live(db: Any, identity: Identity, artifact_id: str) -> tuple[Any, ...] | None:
    return db.execute(
        _EXPIRED + " AND h.session_id=?", (identity.role == "admin", identity.username, artifact_id),
    ).fetchone()


def artifact_metadata(identity: Identity, kind: ArtifactKind, artifact_id: str) -> dict[str, Any]:
    """Read metadata for an owned artifact or an explicitly removed recording tombstone."""
    artifact_id = str(artifact_id)
    store = security_store()
    if kind == "job" and store.permits(identity, kind, artifact_id):
        job = get_job_manager().get_job(artifact_id)
        if job is not None:
            return _job_metadata(job)
    if kind == "live":
        admin = identity.role == "admin"
        with store._connect() as db:
            row = db.execute(_HISTORY + " AND o.artifact=?", (admin, admin, identity.username, artifact_id)).fetchone()
            if row is None:
                row = _expired_live(db, identity, artifact_id)
        if row is not None:
            return _live_metadata(row)
    raise HTTPException(404, "Historical artifact not found.")


def _page(key: str, rows: list[dict[str, Any]], filters: Filters) -> dict[str, Any]:
    return {key: rows[:filters.limit], "limit": filters.limit, "offset": filters.offset,
            "has_more": len(rows) > filters.limit}


def _time_matches(date: float | None, filters: Filters) -> bool:
    if filters.from_ts is None and filters.to_ts is None:
        return True
    return date is not None and (filters.from_ts is None or date >= filters.from_ts) and (
        filters.to_ts is None or date <= filters.to_ts
    )


def _legacy_recording_ids() -> tuple[str, ...]:
    # Consult the manifest only after the normal ownership query returns the ID.
    paths = _recordings_root().glob("*/session.json")
    return tuple(islice((identifier for path in paths if (identifier := _identifier(path.parent.name))),
                        MAX_LEGACY_RECORDINGS))


def list_artifacts(identity: Identity, filters: Filters) -> dict[str, Any]:
    """Search historical archive metadata with indexed live filters and bounded pages."""
    admin = identity.role == "admin"
    store = security_store()
    scopes = (filters.camera_id, filters.venue_id, filters.floor_id, filters.event_id)
    # Each source contributes at most a merged page plus the requested offset.
    needed = filters.offset + filters.limit + 1
    artifacts: list[dict[str, Any]] = []
    if filters.kind != "job":
        shared_clauses, shared_args = [], [admin, admin, identity.username]
        for field, value in zip(("e.venue_id", "e.floor_id", "e.event_id"), scopes[1:], strict=True):
            if value is not None:
                shared_clauses.append(f"{field}=?")
                shared_args.append(value)
        if filters.search:
            shared_clauses.append("instr(lower(o.artifact || ' live recording ' || "
                                  "coalesce(CASE WHEN c.owner_username=o.username OR ? THEN c.display_name END,'')), ?) > 0")
            shared_args.extend([admin, filters.search])
        if filters.severity:
            shared_clauses.append("EXISTS (SELECT 1 FROM alert_incidents a WHERE a.deleted=0 AND a.session_id=o.artifact "
                                  "AND a.severity=? AND (? OR a.owner_username=? OR a.assigned_to=?))")
            shared_args.extend([filters.severity, admin, identity.username, identity.username])
        clauses, args = shared_clauses.copy(), shared_args.copy()
        for clause, value in (("h.camera_id=?", filters.camera_id), ("h.started_at>=?", filters.from_ts),
                              ("h.started_at<=?", filters.to_ts)):
            if value is not None:
                clauses.append(clause)
                args.append(value)
        suffix = " AND " + " AND ".join(clauses) if clauses else ""
        with store._connect() as db:
            rows = db.execute(_HISTORY + suffix + " ORDER BY h.started_at DESC,o.artifact DESC LIMIT ?", (*args, needed))
            owned_live = {row[0]: _live_metadata(row) for row in rows}
            legacy_ids = _legacy_recording_ids()
            if legacy_ids:
                placeholders = ",".join("?" for _ in legacy_ids)
                legacy_where = " AND ".join([*shared_clauses, "h.session_id IS NULL", f"o.artifact IN ({placeholders})"])
                legacy = db.execute(_HISTORY + " AND " + legacy_where, (*shared_args, *legacy_ids))
                for row in legacy:
                    record = owned_live.get(row[0]) or _live_metadata(row)
                    if _time_matches(record["created_at"], filters) and (
                        filters.camera_id is None or record["camera_id"] == filters.camera_id
                    ):
                        owned_live[row[0]] = record
            artifacts.extend(owned_live.values())
            if not any(scopes[1:]) and filters.severity is None:
                deleted_args = [admin, identity.username]
                deleted_clauses = []
                restrictions = (("h.camera_id=?", filters.camera_id), ("h.started_at>=?", filters.from_ts),
                                ("h.started_at<=?", filters.to_ts),
                                ("instr(lower(h.session_id || ' live recording expired'),?)>0", filters.search or None))
                for condition, value in restrictions:
                    if value is not None:
                        deleted_clauses.append(condition)
                        deleted_args.append(value)
                if deleted_clauses:
                    deleted_filter = " AND " + " AND ".join(deleted_clauses)
                else:
                    deleted_filter = ""
                deleted_rows = db.execute(_EXPIRED + deleted_filter + " ORDER BY h.started_at DESC,h.session_id DESC LIMIT ?",
                                          (*deleted_args, needed))
                artifacts.extend(_live_metadata(row) for row in deleted_rows)
    if filters.kind != "live" and not any(scopes):
        # JobManager already bounds retained jobs. Avoid loading full per-frame results.
        owned = store.visible(identity, "job")
        jobs = get_job_manager().list_jobs(summary=True, visible=owned)
        if filters.severity:
            with store._connect() as db:
                eligible = {row[0] for row in db.execute(
                    "SELECT DISTINCT job_id FROM alert_incidents WHERE severity=? AND deleted=0 "
                    "AND (? OR owner_username=? OR assigned_to=?)",
                    (filters.severity, admin, identity.username, identity.username),
                )}
            jobs = [job for job in jobs if job.job_id in eligible]
        artifacts.extend(
            _job_metadata(job) for job in jobs if _time_matches(job.created_at.timestamp(), filters)
            and filters.search in f"{job.job_id} {job.source_filename or ''} uploaded video".lower()
        )
    artifacts.sort(key=lambda item: (item["created_at"] or 0, item["id"]), reverse=True)
    return _page("artifacts", artifacts[filters.offset:], filters)


class TimelinePoint(TypedDict):
    """Observation coordinates on source time and, where verified, media time."""

    source_time_s: float
    media_time_s: float | None
    source_frame_index: int | None
    epoch: int | None
    occupancy: float | None
    occupancy_basis: str | None
    counting_mode: str | None
    source_clock: str
    basis_transition: str | None
    valid: bool
    gap_before: bool
    geometry_revision: int | None
    gate_revision: int | None


_MODE_BASIS_ALIASES = {
    "hybrid": "density_assisted",
    "discrete_tracking": "active_tracks",
}


def _normalize_occupancy_basis(row: Mapping[str, Any], counting_mode: str | None = None) -> str | None:
    """Resolve and normalize the measurement basis for one observation row."""
    raw = normalize_occupancy_basis(row.get("occupancy_basis"))
    if raw is not None:
        return _MODE_BASIS_ALIASES.get(raw, raw)
    est_method = str(row.get("estimation_method") or "").strip().upper()
    if row.get("density_assisted_count") is not None:
        if est_method == "STANDALONE_DENSITY":
            return "standalone_density"
        if (
            est_method == "DISCRETE_TRACK"
            and row.get("active_tracks") is not None
            and row.get("density_assisted_count") == row.get("active_tracks")
        ):
            return "active_tracks"
        return "density_assisted"
    if row.get("estimated_count") is not None:
        if est_method == "STANDALONE_DENSITY" or counting_mode == "standalone_density":
            return "standalone_density"
        if counting_mode == "hybrid":
            return "density_assisted"
        return "session_mode_count"
    if row.get("active_tracks") is not None:
        return "active_tracks"
    if row.get("pedestrian_count") is not None:
        return "raw_detections"
    return None


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _count(*values: Any) -> float | None:
    return next((n for value in values if (n := _number(value)) is not None and n >= 0), None)


def _fixed_step(config: Any) -> int | None:
    if isinstance(config, dict) and config.get("sampling") == "fixed":
        step = _int(config.get("interval"))
        if step is not None and 1 <= step <= 30:
            return step
    return None


def _recording_rows(root: Path, start_s: float, sampling_step: int | None = None) -> Iterator[dict[str, Any]]:
    path = root / "observations.jsonl"
    position = 0
    stamp = signature(path)
    if stamp[0] > MAX_RECORDED_BYTES:
        raise ArchiveUnavailable("Observation evidence exceeds the local read limit.")
    try:
        index = recording_index(path, stamp)
        offset = bisect_left(index, start_s, key=lambda entry: entry[2])
        if offset == len(index):
            return
        if offset:
            position = index[offset - 1][0]
    except _READ_ERRORS:
        # Legacy archives can still show preserved source-time observations.
        # The verified media map is withheld for these rows.
        pass
    prior = -1.0
    with retained(path).open("rb") as stream:
        stream.seek(position)
        while line := stream.readline(MAX_BYTES):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ArchiveUnavailable("Retained observation is not a record.")
            seconds = _number(row.get("timestamp_s"))
            if seconds is None or seconds <= prior:
                raise ArchiveUnavailable("Retained observation timestamps are inconsistent.")
            prior = seconds
            if row.get("sampling_step") is None and sampling_step is not None:
                row["sampling_step"] = sampling_step
            yield row


def _job_rows(job: Any) -> Iterator[dict[str, Any]]:
    if not job or not job.result:
        return
    job_mode = getattr(job, "counting_mode", None)
    for entry in job.result.timeline:
        seconds = _number(entry.timestamp_s)
        if seconds is not None:
            est_method = getattr(entry, "estimation_method", None)
            if est_method in {"DENSITY_ASSISTED_HYBRID", "STANDALONE_DENSITY"} and entry.density_assisted_count is not None:
                basis: str | None = "density_assisted"
            elif entry.density_assisted_count is not None:
                if (
                    est_method == "DISCRETE_TRACK"
                    and entry.active_tracks is not None
                    and entry.density_assisted_count == entry.active_tracks
                ):
                    basis = "active_tracks"
                else:
                    basis = "density_assisted"
            elif entry.active_tracks is not None:
                basis = "active_tracks"
            elif entry.pedestrian_count is not None:
                basis = "raw_detections"
            else:
                basis = None
            yield {
                "timestamp_s": seconds, "source_frame_index": entry.source_frame_index,
                "observation": entry.frame_index + 1, "epoch": 0,
                "sampling_step": getattr(job.result.metadata, "sample_rate", None),
                "estimated_count": _count(entry.density_assisted_count, entry.active_tracks, entry.pedestrian_count),
                "occupancy_basis": basis,
                "counting_mode": job_mode,
                "valid": entry.status not in {"DETECTOR_ERROR", "UNAVAILABLE"},
            }


def _timeline(
    rows: Iterator[dict[str, Any]],
    start_s: float,
    limit: int,
    *,
    counting_mode: str | None = None,
    source_clock: str = "unavailable",
) -> list[TimelinePoint]:
    points: list[TimelinePoint] = []
    previous: dict[str, Any] | None = None
    previous_basis: str | None = None
    for row in rows:
        stamp = _number(row.get("timestamp_s"))
        if stamp is None or stamp < 0:
            previous = None
            previous_basis = None
            continue
        valid = row.get("valid") is True and row.get("fresh") is not False
        value = _count(
            row.get("estimated_count"),
            row.get("density_assisted_count"),
            row.get("active_tracks"),
            row.get("pedestrian_count"),
        )
        effective_valid = valid and value is not None
        row_mode = row.get("counting_mode") if isinstance(row.get("counting_mode"), str) else counting_mode
        basis = _normalize_occupancy_basis(row, counting_mode=row_mode) if effective_valid else None
        if stamp >= start_s:
            elapsed = stamp - previous["timestamp_s"] if previous else 0
            ordinal, epoch = _int(row.get("source_frame_index")), _int(row.get("epoch"))
            geometry, gate = _int(row.get("geometry_revision")), _int(row.get("gate_revision"))
            prev_ordinal = _int(previous.get("source_frame_index")) if previous else None
            prev_sequence = _int(previous.get("observation")) if previous else None
            sequence = _int(row.get("observation"))
            step = _int(row.get("sampling_step"))
            prev_step = _int(previous.get("sampling_step")) if previous else None
            basis_changed = previous_basis is not None and basis is not None and basis != previous_basis
            basis_transition = f"{previous_basis}->{basis}" if basis_changed else None
            gap = (
                previous is None
                or not effective_valid
                or previous.get("valid") is not True
                or previous.get("fresh") is False
                or previous_basis is None
                or basis_changed
                or not 0 < elapsed <= 2.0
                or epoch != previous.get("epoch")
                or geometry != previous.get("geometry_revision")
                or gate != previous.get("gate_revision")
                or (prev_step is not None and step is not None and prev_step != step)
                or (prev_sequence is not None and sequence is not None and sequence - prev_sequence != 1)
                or (prev_ordinal is not None and ordinal is not None and (
                    ordinal <= prev_ordinal or (step and ordinal - prev_ordinal != step)
                ))
            )
            points.append({
                "source_time_s": stamp,
                "media_time_s": None,
                "source_frame_index": ordinal,
                "epoch": epoch,
                "occupancy": value if effective_valid else None,
                "occupancy_basis": basis,
                "counting_mode": row_mode,
                "source_clock": source_clock,
                "basis_transition": basis_transition,
                "valid": effective_valid,
                "gap_before": bool(gap),
                "geometry_revision": geometry,
                "gate_revision": gate,
            })
            if len(points) > limit:
                break
        previous = row
        previous_basis = basis
    return points


def _no_media(_: float) -> None:
    return None


def _media_map(
    kind: ArtifactKind, artifact_id: str, path: Path | None, root: Path | None, job: Any,
) -> tuple[Callable[[float], float | None], str, str | None]:
    if path is None:
        return _no_media, "unavailable", None

    try:
        stamp = signature(path)
        media = media_index(path, stamp, upload=kind == "job")
        if kind == "job" and job is not None and job.result is not None:
            upload_frames(UUID(artifact_id), media, job.result, [], 0, 0)
            decoded: dict[float, float | None] = {}
            for row in job.result.timeline:
                if row.timestamp_s is not None and row.source_frame_index is not None:
                    ordinal = row.source_frame_index
                    pts_index = media.ingest_ordinals[ordinal - 1] if media.ingest_ordinals else ordinal
                    decoded[row.timestamp_s] = (
                        None if row.timestamp_s in decoded else media.ticks[pts_index - 1] / 1_000_000
                    )
            lookup = decoded.get
        elif kind == "live" and root is not None:
            source = root / "observations.jsonl"
            source_stamp = signature(source)
            recording_frames(UUID(artifact_id), media, root, 0, 0)
            index = recording_index(source, source_stamp)

            def lookup(seconds: float) -> float | None:
                position = bisect_left(index, seconds, key=lambda entry: entry[2])
                if position < len(index) and index[position][2] == seconds:
                    return media.ticks[position] / 1_000_000
                return None

            if signature(source) != source_stamp:
                raise ArchiveUnavailable("Recording changed during verification.")
        else:
            return _no_media, "unavailable", None
        if signature(path) != stamp:
            raise ArchiveUnavailable("Media changed during verification.")
        return lookup, "verified", None
    except _READ_ERRORS as error:
        cause = error.__cause__
        try:
            empty = path.stat().st_size == 0
        except OSError:
            return _no_media, "unavailable", "missing"
        # Unverifiable clocks or disabled tooling do not prove corruption.
        failure = "corrupt" if isinstance(cause, CalledProcessError) or empty else None
        return _no_media, "unavailable", failure


def _event(
    event_id: str, kind: str, title: str, artifact_kind: ArtifactKind, artifact_id: str, *,
    occurred_at: float | None = None, source_time_s: float | None = None, severity: str = "info",
    classification: str = "operational_measurement", details: dict[str, Any] | None = None,
    incident_id: str | None = None, queue_id: str | None = None, queue_revision: int | None = None,
) -> dict[str, Any]:
    return {"id": event_id, "kind": kind, "title": title, "severity": severity, "artifact_kind": artifact_kind,
            "artifact_id": artifact_id, "occurred_at": occurred_at, "source_time_s": source_time_s,
            "media_time_s": None, "evidence_classification": classification, "details": details or {},
            "incident_id": incident_id, "queue_id": queue_id, "queue_revision": queue_revision}


_EVENTS_SQL = """
    SELECT a.id, 'incident', a.title, o.kind, o.artifact, coalesce(a.captured_at,a.created_at),
           CASE
             WHEN a.source_kind='rule_trigger' AND (
                 a.occurrence_count=1 OR (a.metric_kind='queue_occupancy'
                     AND a.dedup_key=a.rule_id || ':' || a.session_id || ':'
                         || json_extract(a.evidence_details,'$.queue_id') || ':'
                         || json_extract(a.evidence_details,'$.queue_revision') || ':'
                         || json_extract(a.evidence_details,'$.tracking_epoch'))
             ) THEN a.timestamp_s
             WHEN a.source_kind='ops_geometry' AND projected_origin.origin='server'
                 AND projected.deleted=0 AND json_extract(projected.observation,'$.type')!='Bookmark'
             THEN json_extract(projected.observation,'$.time')
           END, a.severity,
           CASE WHEN a.source_kind='ops_geometry' AND projected_origin.origin='operator' THEN 'operator_bookmark'
                WHEN a.source_kind='ops_geometry' AND coalesce(projected_origin.origin,'legacy_browser')='legacy_browser'
                THEN 'legacy_browser' ELSE a.evidence_classification END,
           a.evidence_details, a.id,
           CASE WHEN a.source_kind='ops_geometry' THEN h.camera_id ELSE a.camera_id END,
           CASE WHEN a.source_kind='ops_geometry' THEN e.venue_id ELSE a.venue_id END,
           CASE WHEN a.source_kind='ops_geometry' THEN e.floor_id ELSE a.floor_id END,
           CASE WHEN a.source_kind='ops_geometry' THEN e.event_id ELSE a.event_id END, a.summary
    FROM alert_incidents a JOIN ownership o
      ON o.kind=CASE WHEN coalesce(a.ops_kind,'')!='' THEN a.ops_kind WHEN a.job_id IS NOT NULL THEN 'job' ELSE 'live' END
      AND o.artifact=coalesce(a.ops_artifact,a.job_id,a.session_id)
    LEFT JOIN camera_session_history h ON h.session_id=o.artifact AND o.kind='live'
    LEFT JOIN operational_event_sessions e ON o.kind='live' AND e.rowid=(
        SELECT min(b.rowid) FROM operational_event_sessions b WHERE b.session_id=o.artifact
        GROUP BY b.session_id HAVING count(*)=1)
    LEFT JOIN ops_incidents projected ON projected.kind=a.ops_kind AND projected.artifact=a.ops_artifact
        AND projected.id=a.ops_incident_id AND projected.run_id=a.ops_run_id
    LEFT JOIN ops_run_origin projected_origin ON projected_origin.kind=projected.kind
        AND projected_origin.artifact=projected.artifact AND projected_origin.run_id=projected.run_id
    WHERE a.deleted=0 AND (? OR (o.username=? AND (a.owner_username=? OR a.assigned_to=?)))
    UNION ALL
    SELECT i.id, 'operation', json_extract(i.observation,'$.type'), i.kind, i.artifact, i.created_at,
           CASE WHEN p.origin='server' AND json_extract(i.observation,'$.type')!='Bookmark'
                THEN json_extract(i.observation,'$.time') END, 'info',
           CASE p.origin WHEN 'operator' THEN 'operator_bookmark' WHEN 'server' THEN 'operational_measurement'
                ELSE 'legacy_browser' END,
           i.observation, NULL, h.camera_id, e.venue_id,e.floor_id,e.event_id,i.note
    FROM ops_incidents i JOIN ownership o USING(kind,artifact)
    LEFT JOIN camera_session_history h ON h.session_id=i.artifact AND i.kind='live'
    LEFT JOIN operational_event_sessions e ON i.kind='live' AND e.rowid=(SELECT min(b.rowid) FROM operational_event_sessions b
        WHERE b.session_id=i.artifact GROUP BY b.session_id HAVING count(*)=1)
    LEFT JOIN ops_run_origin p USING(kind,artifact,run_id)
    WHERE i.deleted=0 AND (? OR o.username=?) AND NOT EXISTS(
        SELECT 1 FROM alert_incidents a WHERE a.ops_kind=i.kind AND a.ops_artifact=i.artifact
        AND a.ops_incident_id=i.id AND a.deleted=0
        AND (? OR a.owner_username=? OR a.assigned_to=?)
    )
"""


_EVENT_SEARCH_COVERAGE: dict[str, Any] = {
    "exhaustive": False,
    "included_sources": [
        {
            "source": "alert_incidents",
            "label": "Persisted alert incidents",
            "description": "Indexed rule triggers, correlated evidence, and operator-confirmed incidents.",
        },
        {
            "source": "ops_incidents",
            "label": "Operational geometry & bookmark events",
            "description": "Retained server-verified operations and operator bookmarks.",
        },
        {
            "source": "queue_measurements",
            "label": "Retained queue measurement events",
            "description": "Bounded queue passage and wait observations linked to historical queue revisions.",
        },
    ],
    "excluded_sources": [
        {
            "source": "retrospective_anomalies",
            "label": "Unindexed retrospective anomalies",
            "description": (
                "Experimental temporal anomalies are computed on demand from bounded windows when opening an "
                "individual artifact and are not indexed for global event search."
            ),
        },
        {
            "source": "synthetic_simulations",
            "label": "Synthetic PySocialForce simulations",
            "description": "Synthetic simulation runs are isolated from operational historical evidence.",
        },
    ],
    "disclosure": (
        "Global event search covers indexed alert incidents, operational geometry events, and retained queue "
        "measurement events. Experimental retrospective anomalies are computed only when opening an individual "
        "artifact, and synthetic simulations are excluded."
    ),
}


def _event_sort_key(event: Mapping[str, Any]) -> tuple[float, float, str]:
    occurred = _number(event.get("occurred_at"))
    source_time = _number(event.get("source_time_s"))
    return (
        occurred if occurred is not None else -1.0,
        source_time if source_time is not None else -1.0,
        str(event.get("id") or ""),
    )


def _incident_events(
    identity: Identity,
    filters: Filters,
    artifact_id: str | None = None,
    *,
    limit: int | None = None,
    offset: int | None = None,
) -> list[dict[str, Any]]:
    admin, owner = identity.role == "admin", identity.username
    args: list[Any] = [admin, owner, owner, owner, admin, owner, admin, owner, owner]
    conditions = ["classification != 'synthetic_simulation'"]
    columns = ("artifact_kind", "camera_id", "venue_id", "floor_id", "event_id", "severity", "artifact_id")
    values = (*[getattr(filters, field) for field in ("kind", *columns[1:-1])], artifact_id)
    for column, value in zip(columns, values, strict=True):
        if value is not None:
            conditions.append(f"{column}=?")
            args.append(value)
    for condition, value in (("occurred_at>=?", filters.from_ts), ("occurred_at<=?", filters.to_ts)):
        if value is not None:
            conditions.append(condition)
            args.append(value)
    if filters.search:
        conditions.append(
            "instr(lower(coalesce(title,'') || ' ' || coalesce(summary,'') || ' ' || artifact_id "
            "|| ' ' || coalesce(json_extract(details,'$.queue_id'),'')),?)>0"
        )
        args.append(filters.search)
    where = " WHERE " + " AND ".join(conditions)
    effective_limit = filters.limit + 1 if limit is None else limit
    effective_offset = filters.offset if offset is None else offset
    with security_store()._connect() as db:
        rows = db.execute(
            "WITH evidence(id,kind,title,artifact_kind,artifact_id,occurred_at,source_time_s,severity,classification,details,"
            "incident_id,camera_id,venue_id,floor_id,event_id,summary) AS (" + _EVENTS_SQL + ") SELECT * FROM evidence"
            + where + " ORDER BY occurred_at DESC, source_time_s DESC, id DESC LIMIT ? OFFSET ?",
            (*args, effective_limit, effective_offset),
        ).fetchall()
    events = []
    for row in rows:
        event_id, kind, title, artifact_kind, artifact, wall, stamp, severity, classification, data, incident_id = row[:11]
        summary = row[15]
        parsed = json.loads(data or "{}")
        parsed = parsed if isinstance(parsed, dict) else {}
        events.append(_event(event_id, kind, title or "Archived event", artifact_kind, artifact,
                             occurred_at=wall, source_time_s=_number(stamp), severity=severity, classification=classification,
                             details={"summary": summary or ""}, incident_id=incident_id,
                             queue_id=_identifier(parsed.get("queue_id")), queue_revision=_int(parsed.get("queue_revision"))))
    return events


def _collect_incident_dedup(
    db: Any, identity: Identity, session_ids: set[str],
) -> tuple[set[str], set[tuple[str, str, int, float | None, str]]]:
    if not session_ids:
        return set(), set()
    admin, owner = identity.role == "admin", identity.username
    ordered_sessions = sorted(session_ids)
    placeholders = ",".join("?" for _ in ordered_sessions)
    rows = db.execute(
        f"""
        SELECT a.id, a.ops_incident_id, a.session_id, a.timestamp_s, a.evidence_details
        FROM alert_incidents a
        JOIN ownership o ON o.kind=CASE WHEN coalesce(a.ops_kind,'')!='' THEN a.ops_kind
                                        WHEN a.job_id IS NOT NULL THEN 'job' ELSE 'live' END
          AND o.artifact=coalesce(a.ops_artifact,a.job_id,a.session_id)
        WHERE a.deleted=0 AND o.kind='live' AND o.artifact IN ({placeholders})
          AND (? OR (o.username=? AND (a.owner_username=? OR a.assigned_to=?)))
        UNION ALL
        SELECT i.id, NULL, i.artifact, json_extract(i.observation,'$.time'), i.observation
        FROM ops_incidents i
        JOIN ownership o USING(kind, artifact)
        WHERE i.deleted=0 AND i.kind='live' AND i.artifact IN ({placeholders})
          AND (? OR o.username=?)
        """,
        (*ordered_sessions, admin, owner, owner, owner, *ordered_sessions, admin, owner),
    ).fetchall()
    seen_ids: set[str] = set()
    seen_signatures: set[tuple[str, str, int, float | None, str]] = set()
    for row_id, ops_id, session_id, stamp, raw_json in rows:
        if isinstance(row_id, str) and row_id:
            seen_ids.add(row_id)
        if isinstance(ops_id, str) and ops_id:
            seen_ids.add(ops_id)
        try:
            parsed = json.loads(raw_json or "{}")
        except ValueError:
            continue
        if not isinstance(parsed, dict):
            continue
        for key in ("queue_event_id", "event_id", "ops_incident_id"):
            linked = parsed.get(key)
            if isinstance(linked, str) and linked:
                seen_ids.add(linked)
        q_id = _identifier(parsed.get("queue_id"))
        q_rev = _int(parsed.get("queue_revision"))
        ev_kind = parsed.get("queue_event_kind") or parsed.get("event_kind")
        if session_id and q_id and q_rev is not None and isinstance(ev_kind, str) and ev_kind:
            seen_signatures.add((session_id, q_id, q_rev, _number(stamp), ev_kind))
    return seen_ids, seen_signatures


def _queue_event_record(
    *,
    raw_event: Mapping[str, Any],
    queue_id: str,
    revision: int,
    session_id: str,
    occurred_at: float | None,
    queue_name: str,
    clock: Any,
    measurement_status: Any,
    camera_id: str | None = None,
    camera_name: str | None = None,
    venue_id: str | None = None,
    floor_id: str | None = None,
    event_id: str | None = None,
) -> dict[str, Any] | None:
    raw_event_id = raw_event.get("id")
    raw_event_kind = raw_event.get("kind")
    if not isinstance(raw_event_id, str) or not raw_event_id or not isinstance(raw_event_kind, str) or not raw_event_kind:
        return None
    label = raw_event_kind.replace("_", " ").capitalize()
    title = f"{queue_name} · {label}" if queue_name else label
    details: dict[str, Any] = {
        "queue_name": queue_name or None,
        "event_kind": raw_event_kind,
        "wait_s": _number(raw_event.get("wait_s")),
        "reason": raw_event.get("reason"),
        "track_id": _int(raw_event.get("track_id")),
        "epoch": _int(raw_event.get("epoch")),
        "source_frame_index": _int(raw_event.get("source_frame_index")),
        "geometry_revision": _int(raw_event.get("geometry_revision")),
        "gate_revision": _int(raw_event.get("gate_revision")),
        "clock": clock if isinstance(clock, str) else None,
        "measurement_status": measurement_status if isinstance(measurement_status, str) else None,
    }
    if camera_id is not None:
        details["camera_id"] = camera_id
    if camera_name is not None:
        details["camera_name"] = camera_name
    if venue_id is not None:
        details["venue_id"] = venue_id
    if floor_id is not None:
        details["floor_id"] = floor_id
    if event_id is not None:
        details["event_id"] = event_id
    return _event(
        raw_event_id,
        "queue",
        title,
        "live",
        session_id,
        occurred_at=occurred_at,
        source_time_s=_number(raw_event.get("timestamp_s")),
        severity="info",
        classification="queue_measurement",
        details=details,
        queue_id=queue_id,
        queue_revision=revision,
    )


def _queue_measurement_events(identity: Identity, filters: Filters, *, needed: int) -> list[dict[str, Any]]:
    if filters.kind == "job" or (filters.severity is not None and filters.severity != "info") or needed <= 0:
        return []
    admin, owner = identity.role == "admin", identity.username
    args: list[Any] = [admin, admin, owner, owner]
    conditions: list[str] = []
    filter_pairs = (
        ("coalesce(h.camera_id, q.camera_id)=?", filters.camera_id),
        ("coalesce(json_extract(r.body,'$.venue_id'), e.venue_id)=?", filters.venue_id),
        ("coalesce(json_extract(r.body,'$.floor_id'), e.floor_id)=?", filters.floor_id),
        ("coalesce(json_extract(r.body,'$.event_id'), e.event_id)=?", filters.event_id),
        ("coalesce(m.updated_at, m.started_at)>=?", filters.from_ts),
        ("coalesce(m.updated_at, m.started_at)<=?", filters.to_ts),
    )
    for clause, value in filter_pairs:
        if value is not None:
            conditions.append(clause)
            args.append(value)
    where = (" AND " + " AND ".join(conditions)) if conditions else ""
    with security_store()._connect() as db:
        rows = db.execute(
            """
            SELECT m.queue_id, m.revision, m.session_id, m.started_at, m.updated_at,
                   r.body, m.body,
                   coalesce(h.camera_id, q.camera_id),
                   coalesce(json_extract(r.body, '$.venue_id'), e.venue_id),
                   coalesce(json_extract(r.body, '$.floor_id'), e.floor_id),
                   coalesce(json_extract(r.body, '$.event_id'), e.event_id),
                   CASE WHEN c.owner_username = o.username OR ? THEN c.display_name END
            FROM queue_measurements m
            JOIN queue_revisions r ON r.queue_id = m.queue_id AND r.revision = m.revision
            JOIN queue_definitions q ON q.id = m.queue_id
            LEFT JOIN cameras c ON c.id = q.camera_id
            LEFT JOIN queue_retired_cameras archived ON archived.camera_id = q.camera_id
            JOIN ownership o ON o.kind = 'live' AND o.artifact = m.session_id
            LEFT JOIN camera_session_history h ON h.session_id = m.session_id
            LEFT JOIN operational_event_sessions e ON e.rowid = (
                SELECT min(b.rowid) FROM operational_event_sessions b WHERE b.session_id = m.session_id
                GROUP BY b.session_id HAVING count(*) = 1
            )
            WHERE (? OR (coalesce(c.owner_username, archived.owner_username) = ? AND o.username = ?))
            """ + where + " ORDER BY coalesce(m.updated_at, m.started_at) DESC, m.queue_id DESC, m.revision DESC LIMIT 128",
            args,
        ).fetchall()
        if not rows:
            return []
        seen_ids, seen_signatures = _collect_incident_dedup(db, identity, {row[2] for row in rows})

    seen_queue_events: set[tuple[str, str, int, str]] = set()

    def _iter_events() -> Iterator[dict[str, Any]]:
        for (queue_id, revision, session_id, started_at, updated_at, rev_body, meas_body,
             camera_id, venue_id, floor_id, event_id, camera_name) in rows:
            try:
                raw_definition = json.loads(rev_body or "{}")
                raw_measurement = json.loads(meas_body or "{}")
            except ValueError:
                continue
            if not isinstance(raw_definition, dict) or not isinstance(raw_measurement, dict):
                continue
            raw_events = raw_measurement.get("events")
            if not isinstance(raw_events, list):
                continue
            queue_name = str(raw_definition.get("name") or "").strip()
            occurred_at = _number(updated_at)
            if occurred_at is None:
                occurred_at = _number(started_at)
            clock = raw_measurement.get("clock")
            measurement_status = raw_measurement.get("measurement_status")
            for raw_event in reversed(raw_events[-MAX_EVENTS:]):
                if not isinstance(raw_event, dict):
                    continue
                built = _queue_event_record(
                    raw_event=raw_event,
                    queue_id=queue_id,
                    revision=int(revision),
                    session_id=session_id,
                    occurred_at=occurred_at,
                    queue_name=queue_name,
                    clock=clock,
                    measurement_status=measurement_status,
                    camera_id=camera_id,
                    camera_name=camera_name,
                    venue_id=venue_id,
                    floor_id=floor_id,
                    event_id=event_id,
                )
                if built is None:
                    continue
                ev_id = built["id"]
                sig = (session_id, queue_id, int(revision), built["source_time_s"], str(raw_event.get("kind")))
                dedup_key = (session_id, queue_id, int(revision), ev_id)
                if ev_id in seen_ids or sig in seen_signatures or dedup_key in seen_queue_events:
                    continue
                seen_queue_events.add(dedup_key)
                search_term = filters.search.strip().lower()
                if search_term:
                    haystack = " ".join(
                        part for part in (
                            built["title"],
                            str(raw_event.get("kind") or ""),
                            queue_name,
                            str(raw_event.get("reason") or ""),
                            str(camera_name or ""),
                            session_id,
                            queue_id,
                        ) if part
                    ).lower()
                    if search_term not in haystack:
                        continue
                yield built

    return heapq.nlargest(needed, _iter_events(), key=_event_sort_key)


def list_events(identity: Identity, filters: Filters) -> dict[str, Any]:
    """Search retained incidents, operational events, and queue measurement events with coverage disclosure."""
    needed = filters.offset + filters.limit + 1
    incident_rows = _incident_events(identity, filters, limit=needed, offset=0)
    queue_rows = _queue_measurement_events(identity, filters, needed=needed)
    merged = sorted([*incident_rows, *queue_rows], key=_event_sort_key, reverse=True)
    result = _page("events", merged[filters.offset:], filters)
    result["search_coverage"] = _EVENT_SEARCH_COVERAGE
    return result


def _referenced_geometry(kind: ArtifactKind, artifact_id: str, points: list[TimelinePoint]) -> tuple[list, list]:
    store = security_store().operations
    revisions, gates = [], []
    revisions_needed = {pt["geometry_revision"] for pt in points if pt["geometry_revision"]}
    for revision in sorted(revisions_needed):
        data = store.revision(kind, artifact_id, revision)
        revisions.append(data or {"revision": revision, "shapes": [], "unavailable": True})
    gate_keys = {(pt["geometry_revision"], pt["gate_revision"]) for pt in points
                 if pt["geometry_revision"] and pt["gate_revision"]}
    if gate_keys:
        with security_store()._connect() as db:
            for geometry_revision, gate_revision in sorted(gate_keys):
                hit = db.execute("""SELECT created_at,author,gates FROM ops_passage_gate_history
                                    WHERE kind=? AND artifact=? AND revision=? AND gate_revision=?""",
                                 (kind, artifact_id, geometry_revision, gate_revision)).fetchone()
                gates.append({"revision": geometry_revision, "gate_revision": gate_revision,
                              "gates": json.loads(hit[2]) if hit else None, "unavailable": hit is None})
    return revisions, gates


def _queue_evidence(identity: Identity, artifact_id: str) -> tuple[list, list]:
    store = security_store()
    with store._connect() as db:
        candidates = db.execute("SELECT queue_id,revision FROM queue_measurements WHERE session_id=? ORDER BY queue_id,revision",
                                (artifact_id,)).fetchall()
        seen_ids, seen_signatures = _collect_incident_dedup(db, identity, {artifact_id}) if candidates else (set(), set())
    reports, events = [], []
    for queue_id, revision in candidates:
        report = store.queues.session(identity, queue_id, artifact_id, revision=revision)
        if report is None:
            continue
        reports.append({
            "queue_id": queue_id,
            "revision": revision,
            "session_id": artifact_id,
            "clock": report.clock,
            "measurement_status": report.measurement_status,
            "definition": report.definition.model_dump(mode="json"),
        })
        occurred_at = _number(report.updated_at)
        if occurred_at is None:
            occurred_at = _number(report.started_at)
        for event in report.events[-MAX_EVENTS:]:
            built = _queue_event_record(
                raw_event=event,
                queue_id=queue_id,
                revision=revision,
                session_id=artifact_id,
                occurred_at=occurred_at,
                queue_name=report.definition.name,
                clock=report.clock,
                measurement_status=report.measurement_status,
            )
            if built is None:
                continue
            sig = (artifact_id, queue_id, int(revision), built["source_time_s"], str(event.get("kind")))
            if built["id"] in seen_ids or sig in seen_signatures:
                continue
            events.append(built)
    return reports, events


def _anomalies(
    kind: ArtifactKind, artifact_id: str, source: Any, start_s: float, sampling_step: int | None,
) -> list[dict[str, Any]]:
    if source is None:
        return []
    try:
        if kind == "job":
            meta = source.metadata
            entries = (row for row in source.timeline if row.timestamp_s is not None and row.timestamp_s >= max(0, start_s - 10))
            features, _, _ = extract_features_from_job(list(islice(entries, 480)), fps=meta.fps if meta else 25,
                                                       sampling_step=meta.sample_rate if meta else None)
        else:
            keys = {"timestamp_s", "observation", "source_frame_index", "epoch", "geometry_revision", "sampling_step",
                    "valid", "fresh", "estimated_count", "active_tracks", "pedestrian_count", "observed_interval_s",
                    "window", "occupancy_basis", "density_mode", "estimation_method"}
            source_rows = _recording_rows(source, max(0, start_s - 10), sampling_step)
            rows = [{key: value for key, value in row.items() if key in keys} for row in islice(source_rows, 480)]
            features, _, _ = extract_features_from_live_rows(rows)
        findings = detect_temporal_anomalies(features, artifact_id=artifact_id)
    except _READ_ERRORS:
        return []
    return [_event(a.anomaly_id, "anomaly", a.kind.replace("_", " ").capitalize(), kind, artifact_id,
                   source_time_s=a.peak_timestamp_s, severity=a.severity, classification="experimental_indicator",
                   details={"summary": a.explanation, "metric_unit": a.metric_unit, "observed_value": a.observed_value})
            for a in findings[-40:] if a.peak_timestamp_s >= start_s]


def _build_comparison(
    *,
    kind: ArtifactKind,
    artifact: Mapping[str, Any],
    source_id: str | None,
    counting_mode: str | None,
    source_clock: str,
    points: list[TimelinePoint],
    observed_bases: list[str],
    basis_transitions: list[dict[str, Any]],
) -> dict[str, Any]:
    known_modes = {"discrete_tracking", "hybrid", "standalone_density"}
    valid_points = [pt for pt in points if pt["valid"]]
    withheld_reason: str | None = None
    if not valid_points:
        withheld_reason = "Comparison withheld: no valid observations are available in this window."
    elif len(observed_bases) > 1 or basis_transitions:
        bases_str = ", ".join(observed_bases) if observed_bases else "multiple bases"
        withheld_reason = f"Comparison withheld: window mixes multiple occupancy measurement bases ({bases_str})."
    elif "raw_detections" in observed_bases:
        withheld_reason = (
            "Comparison withheld: raw_detections counts are untracked detections and cannot be compared as estimated occupancy."
        )
    elif counting_mode not in known_modes:
        withheld_reason = "Comparison withheld: counting mode provenance is missing or unrecognized."
    elif kind != "job" and not (artifact.get("camera_id") and source_id):
        withheld_reason = "Comparison withheld: live session lacks verified camera and source provenance."
    if withheld_reason is not None:
        return {
            "available": False,
            "withheld_reason": withheld_reason,
            "counting_mode": counting_mode,
            "source_clock": source_clock,
            "occupancy_basis": observed_bases[0] if len(observed_bases) == 1 else None,
            "observed_bases": observed_bases,
            "basis_transitions": basis_transitions,
            "compatibility_key": None,
        }
    basis = observed_bases[0]
    return {
        "available": True,
        "withheld_reason": None,
        "value_kind": "estimated_occupancy",
        "unit": "people",
        "scope_kind": "scene",
        "counting_mode": counting_mode,
        "source_clock": source_clock,
        "coverage": "retained_observation_window",
        "occupancy_basis": basis,
        "observed_bases": observed_bases,
        "basis_transitions": basis_transitions,
        "compatibility_key": f"{kind}:{artifact.get('camera_id') or 'uploaded'}:{source_id or 'upload'}:{counting_mode}:{basis}",
    }


def artifact_detail(
    identity: Identity, kind: ArtifactKind, artifact_id: str, *, start_s: float = 0, limit: int = 120,
) -> dict[str, Any]:
    """Resolve bounded retained observations and exact evidence for one authorized archive."""
    artifact_id = str(artifact_id)
    artifact = artifact_metadata(identity, kind, artifact_id)
    limit = min(MAX_TIMELINE, max(1, limit))
    points: list[TimelinePoint] = []
    state = artifact["media_state"]
    manifest, job, root, path, counting_mode = None, None, None, None, None
    sampling_step = None
    source_clock = "upload_analysis_time" if kind == "job" else "unavailable"
    limitations = []
    if state != "expired":
        if kind == "job":
            job = get_job_manager().get_job(artifact_id)
            if job is not None:
                path, counting_mode = _job_path(job), job.counting_mode
                points = _timeline(_job_rows(job), start_s, limit, counting_mode=counting_mode, source_clock=source_clock)
        else:
            root = _recording_root(artifact_id)
            _, path, manifest = _media_for_live(artifact_id, None)
            if manifest:
                config = manifest.get("config") or {}
                counting_mode = config.get("counting_mode") if isinstance(config, dict) else None
                sampling_step = _fixed_step(config)
                metadata = manifest.get("metadata") or {}
                origin = metadata.get("timestamp_origin") if isinstance(metadata, dict) else None
                source_clock = {"nominal_file_grid": "session_source_aligned", "frame_receipt": "session_receipt"}.get(
                    origin, "retained_session_time",
                )
            if root and manifest and (root / "observations.jsonl").is_file():
                try:
                    points = _timeline(
                        _recording_rows(root, start_s, sampling_step),
                        start_s,
                        limit,
                        counting_mode=counting_mode,
                        source_clock=source_clock,
                    )
                except _READ_ERRORS:
                    limitations.append("Retained observations are unreadable or lack a consistent source clock.")

    lookup, mapping_state, media_failure = _media_map(kind, artifact_id, path if state == "ready" else None, root, job)
    state = media_failure or state
    url = None
    if state == "ready":
        url = f"/jobs/{artifact_id}/video/source" if kind == "job" else f"/api/live/sessions/{artifact_id}/export/mp4"
    if mapping_state != "verified":
        limitations.append("Exact media synchronization is unavailable. Source-time points cannot seek playback.")
    more = len(points) > limit
    next_start_s = points[limit]["source_time_s"] if more else None
    points = points[:limit]
    for point in points:
        point["media_time_s"] = lookup(point["source_time_s"])
    geometry, gates = _referenced_geometry(kind, artifact_id, points)
    events = _incident_events(identity, Filters(kind=kind, limit=MAX_EVENTS), artifact_id, limit=MAX_EVENTS, offset=0) if state != "expired" else []
    reports, queue_events = _queue_evidence(identity, artifact_id) if kind == "live" and state != "expired" else ([], [])
    if kind == "live" and not manifest:
        root = None
    if job is not None or root is not None:
        limitations.append("Experimental anomalies are computed retrospectively from a bounded source window.")
    events.extend(queue_events)
    events.extend(_anomalies(kind, artifact_id, job.result if job is not None else root, start_s, sampling_step))
    events = sorted(events, key=_event_sort_key, reverse=True)[:MAX_EVENTS]
    for event in events:
        if event["source_time_s"] is not None:
            event["media_time_s"] = lookup(event["source_time_s"])
    if state != "expired" and not security_store().permits(identity, kind, artifact_id):
        raise HTTPException(404, "Historical artifact not found.")
    artifact["media_state"] = state
    query_field = "job_id" if kind == "job" else "session_id"
    observed_bases = sorted({pt["occupancy_basis"] for pt in points if pt["valid"] and pt["occupancy_basis"]})
    basis_transitions = [
        {
            "source_time_s": pt["source_time_s"],
            "source_frame_index": pt["source_frame_index"],
            "from_basis": pt["basis_transition"].split("->", 1)[0],
            "to_basis": pt["basis_transition"].split("->", 1)[1],
        }
        for pt in points if pt.get("basis_transition")
    ]
    if len(observed_bases) > 1 or basis_transitions:
        limitations.append("Occupancy measurement basis changed within this window; cross-basis comparisons are withheld.")
    source_id = (manifest or {}).get("source", {})
    source_id = source_id.get("id") if isinstance(source_id, dict) else None
    comparison = _build_comparison(
        kind=kind,
        artifact=artifact,
        source_id=source_id,
        counting_mode=counting_mode,
        source_clock=source_clock,
        points=points,
        observed_bases=observed_bases,
        basis_transitions=basis_transitions,
    )
    measurement_provenance = {
        "source_clock": source_clock,
        "counting_mode": counting_mode,
        "observed_bases": observed_bases,
        "basis_transitions": basis_transitions,
        "mixed_basis": len(observed_bases) > 1 or bool(basis_transitions),
    }
    return {
        "artifact": artifact,
        "media": {"state": state, "url": url, "mapping_state": mapping_state},
        "source_clock": source_clock,
        "counting_mode": counting_mode,
        "measurement_provenance": measurement_provenance,
        "timeline": points,
        "geometry_revisions": geometry,
        "gate_revisions": gates,
        "events": events,
        "linked_evidence": {
            "queue_reports": reports,
            "predictive_url": f"/api/predictive/analyze?{query_field}={artifact_id}" if points else None,
            "operational_url": f"/api/operations/{kind}/{artifact_id}" if points else None,
            "measurement_summary": {
                "source_clock": source_clock,
                "counting_mode": counting_mode,
                "observed_bases": observed_bases,
                "basis_transitions": basis_transitions,
            },
        },
        "comparison": comparison,
        "limitations": limitations,
        "has_more": more,
        "next_start_s": next_start_s,
    }
