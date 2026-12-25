"""Loopback live session control, bounded snapshots and recording access."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import shutil
from sqlite3 import Error as DatabaseError
import subprocess
import threading
import time
from collections.abc import Callable
from collections import deque
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from crowdflow_dna.alerts.evaluator import alert_evaluator
from crowdflow_dna.api.access import actor, token_for
from crowdflow_dna.api.operational_exports import evidence_images, operational_csv, operational_snapshot, with_operations
from crowdflow_dna.api.operational_runner import LiveOperationalAnalysis
from crowdflow_dna.api.security import Identity, security_store
from crowdflow_dna.api.storage import StorageLimitError, check_storage
from crowdflow_dna.intelligence.engine import analyze_live_recording
from crowdflow_dna.intelligence.pdf_report import render_diagnostic_pdf
from crowdflow_dna.intelligence.schemas import CombinedDiagnosticReport
from crowdflow_dna.live.admission import inference_admission
from crowdflow_dna.live.recording import Recorder
from crowdflow_dna.live.scheduler import inference_scheduler
from crowdflow_dna.live.schemas import SessionConfig
from crowdflow_dna.live.session import LiveSession, probe_runtime_resources
from crowdflow_dna.live.sources import Source, available_sources
from crowdflow_dna.predictive import detect_temporal_anomalies, extract_features_from_live_rows
from crowdflow_dna.queueing.runtime import LiveQueueAnalysis

router = APIRouter(prefix="/api/live", tags=["Live monitoring"])
_sessions: dict[str, LiveSession] = {}
_lock = threading.RLock()
_active_ws_per_session: dict[str, int] = {}
_active_ws_total = 0
_ACTIVE_STATES = frozenset({"connecting", "streaming", "reconnecting", "paused", "stopping"})
_video_export = threading.Lock()
logger = logging.getLogger(__name__)


def _acquire_ws(sid: str) -> bool:
    global _active_ws_total
    with _lock:
        per_session = _active_ws_per_session.get(sid, 0)
        global_cap = 4 * inference_admission.max_live
        if per_session >= 4 or _active_ws_total >= global_cap:
            return False
        _active_ws_per_session[sid] = per_session + 1
        _active_ws_total += 1
        return True


def _release_ws(sid: str) -> None:
    global _active_ws_total
    with _lock:
        per_session = _active_ws_per_session.get(sid, 0)
        if per_session <= 1:
            _active_ws_per_session.pop(sid, None)
        else:
            _active_ws_per_session[sid] = per_session - 1
        _active_ws_total = max(0, _active_ws_total - 1)


def _is_local(peer: str | None, host: str, origin: str | None) -> bool:
    try:
        if not peer or not ipaddress.ip_address(peer).is_loopback:
            return False
        if urlsplit(f"//{host}").hostname not in {"localhost", "127.0.0.1", "::1"}:
            return False
        if origin is None:
            return True
        parsed = urlsplit(origin)
        return parsed.scheme in {"http", "https"} and (
            parsed.netloc == host or parsed.hostname in {"localhost", "127.0.0.1", "::1"}
            and parsed.port in {5173, 8000}
        )
    except ValueError:
        return False


def _require_local(request: Request) -> None:
    if not _is_local(request.client.host if request.client else None, request.headers.get("host", ""),
                     request.headers.get("origin")):
        raise HTTPException(403, "Live monitoring is restricted to the local workstation.")


def _source(source_id: str) -> Source:
    try:
        item = available_sources().get(source_id)
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from None
    if item is None:
        raise HTTPException(422, "Select an enrolled live source.")
    return item


def _root() -> Path:
    return Path(os.environ.get("CROWDDNA_LIVE_RECORDING_ROOT", "data/live"))


def _recording(session_id: UUID) -> Path:
    root = _root().resolve()
    path = root / str(session_id)
    if path.resolve() != path:
        raise HTTPException(404, "Recording is unavailable.")
    return path


def session_if_present(session_id: UUID | str) -> LiveSession | None:
    """Return an active or recently stopped live session without raising 404."""
    with _lock:
        return _sessions.get(str(session_id))


def _session(session_id: UUID) -> LiveSession:
    with _lock:
        item = _sessions.get(str(session_id))
    if item is None:
        raise HTTPException(404, "Live session not found.")
    return item


@router.get("/sources")
def list_sources(request: Request) -> list[dict[str, str]]:
    """List enrolled source IDs and kinds without exposing input credentials."""
    _require_local(request)
    try:
        return [source.public() for source in available_sources().values()]
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from None


@router.get("/diagnostics")
def live_diagnostics(request: Request) -> dict[str, Any]:
    """Return authorized aggregate admission, scheduler, hardware, and visible per-session diagnostics."""
    _require_local(request)
    identity = actor(request)
    if identity.role == "viewer":
        raise HTTPException(403, "Operator access required.")

    visible = security_store().visible(identity, "live")
    with _lock:
        sessions_copy = [(key, value) for key, value in _sessions.items() if key in visible]
        active_ws_total = _active_ws_total

    session_rows: list[dict[str, Any]] = []
    for _, item in sessions_copy:
        snap = item.snapshot(include_frame=False)
        metrics = snap.get("metrics") or {}
        obs = snap.get("observation") or {}
        meta = snap.get("metadata") or {}
        rec = snap.get("recording") or {}
        session_rows.append(
            {
                "id": snap["id"],
                "state": snap["state"],
                "created_at": snap["created_at"],
                "source": snap["source"],
                "counting_mode": snap["config"]["counting_mode"],
                "sampling": snap["config"]["sampling"],
                "source_fps": meta.get("source_fps"),
                "analyzed_fps": metrics.get("analyzed_fps"),
                "receipt_fps": metrics.get("receipt_fps"),
                "captured_frames": metrics.get("captured_frames"),
                "analyzed_frames": metrics.get("analyzed_frames"),
                "dropped_frames": metrics.get("dropped_frames"),
                "overwritten_before_analysis": metrics.get("overwritten_before_analysis"),
                "expired_before_analysis": metrics.get("expired_before_analysis"),
                "fresh": bool(obs.get("fresh")) if obs else False,
                "age_ms": obs.get("age_ms") if obs else None,
                "latency_ms": obs.get("latency_ms") if obs else None,
                "inference_ms": metrics.get("inference_ms"),
                "scheduler_wait_ms": metrics.get("scheduler_wait_ms"),
                "resource_scope": metrics.get("resource_scope", "shared_process_and_system"),
                "rss_mib": metrics.get("rss_mib"),
                "process_rss_mib": metrics.get("process_rss_mib", metrics.get("rss_mib")),
                "cpu_pct": metrics.get("cpu_pct"),
                "system_cpu_pct": metrics.get("system_cpu_pct", metrics.get("cpu_pct")),
                "vram_mib": metrics.get("vram_mib"),
                "process_vram_allocated_mib": metrics.get("process_vram_allocated_mib", metrics.get("vram_mib")),
                "vram_reserved_mib": metrics.get("vram_reserved_mib"),
                "process_vram_reserved_mib": metrics.get("process_vram_reserved_mib", metrics.get("vram_reserved_mib")),
                "gpu_utilization_pct": metrics.get("gpu_utilization_pct"),
                "recording_enabled": rec.get("enabled", False),
                "recording_dropped": rec.get("dropped", 0),
            }
        )
    session_rows.sort(key=lambda row: row["created_at"], reverse=True)

    return {
        "admission": inference_admission.snapshot(),
        "scheduler": inference_scheduler.snapshot(),
        "resources": probe_runtime_resources(),
        "active_ws_connections": active_ws_total,
        "sessions": session_rows,
    }


def _normalize_disk_session(path: Path) -> dict[str, Any]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("Invalid session summary.")
    loaded.setdefault("id", path.parent.name)
    loaded.setdefault("source", {"id": loaded.get("source_id") or path.parent.name[:8], "kind": loaded.get("source_kind") or "live"})
    loaded.setdefault("config", {"counting_mode": "discrete_tracking", "stale_after_s": 1.0})
    loaded.setdefault("metadata", {})
    loaded.setdefault("metrics", {})
    loaded.setdefault(
        "recording",
        {
            "enabled": True,
            "exports_ready": (path.parent / "observations.jsonl").is_file(),
            "dropped": 0,
            "limited_reason": None,
        },
    )
    return loaded


@router.get("/sessions")
def list_sessions(request: Request) -> list[dict[str, Any]]:
    """List recent live sessions and completed recordings retained on disk."""
    _require_local(request)
    visible = security_store().visible(actor(request), "live")
    with _lock:
        results = {key: value.snapshot(include_frame=False) for key, value in _sessions.items() if key in visible}
    for item in sorted(_root().glob("*/session.json")):
        if item.parent.name in visible and item.parent.name not in results and not item.parent.is_symlink():
            try:
                results[item.parent.name] = _normalize_disk_session(item)
            except (ValueError, OSError):
                continue
    ordered = sorted(results.values(), key=lambda record: record["created_at"], reverse=True)
    return [{**record, "observation": None, "events": []} for record in ordered]


def _allocate_session_locked(
    settings: SessionConfig,
    source: Source,
    *,
    owner_username: str,
    actor_username: str,
    camera_id: str | None = None,
    session_history_sink: Callable[[dict[str, Any]], None] | None = None,
) -> LiveSession:
    if len(_sessions) >= 16:
        removable = next(
            (key for key, item in _sessions.items()
             if item.snapshot(include_frame=False)["state"] in {"completed", "stopped", "failed"}),
            None,
        )
        if removable is None:
            raise HTTPException(429, "Live session limit reached.")
        del _sessions[removable]
    reserved = sum(
        item.settings.recording and not item.recording_root.exists() for item in _sessions.values()
    )
    if settings.recording and sum(1 for p in _root().glob("*") if p.is_dir()) + reserved >= 16:
        raise HTTPException(409, "Local recording limit reached.")
    if settings.recording:
        try:
            check_storage((reserved + 1) * 256 * 1024**2)
        except StorageLimitError as error:
            raise HTTPException(507, str(error)) from None
    experimental_alerts_enabled = settings.sampling == "fixed" and settings.experimental_notifications

    def _alert_sink(row: dict[str, Any], _counters: dict[str, Any]) -> None:
        try:
            observations = item.retain_predictive_observation(row)
            store_ref = security_store()
            rules = store_ref.alerts.list_enabled_rules()
            rules = [
                rule for rule in rules if rule.get("metric_kind") != "queue_occupancy"
                or (rule.get("camera_id") == camera_id and rule.get("owner_username") == owner_username)
            ]
            if not experimental_alerts_enabled:
                rules = [
                    rule for rule in rules if rule.get("metric_kind") not in {"predictive_anomaly", "queue_occupancy"}
                ]
            if not rules:
                return
            venue_ids, floor_ids, event_ids = store_ref.alerts.camera_context(camera_id, item.id)
            region_occ: dict[str, int] = {}
            queue_metrics: dict[str, dict[str, Any]] = {}
            if item.operational_analysis is not None:
                active_run = item.operational_analysis.active
                if active_run is not None:
                    region_occ = {
                        str(shape_id): int(state.metric.occupancy)
                        for shape_id, state in active_run.evaluator.states.items()
                    }
                queue = item.operational_analysis.queue_analysis
                if queue is not None and experimental_alerts_enabled:
                    queue_metrics = queue.alert_evidence(epoch=row.get("epoch"), ordinal=row.get("source_frame_index"))
            calibrated = bool(item._metadata.get("calibration") == "PHYSICAL")
            eval_row = row
            if any(
                r.get("metric_kind") == "predictive_anomaly" and not (r.get("zone_id") or r.get("zone_name"))
                for r in rules
            ):
                features, _, _ = extract_features_from_live_rows(observations, calibrated=calibrated)
                first = next((i for i in reversed(range(len(features))) if features[i].gap_before), 0)
                segment = features[first:]
                if len(segment) >= 8 and not segment[-1].continuity_ended:
                    anoms = detect_temporal_anomalies(
                        segment, artifact_id=item.id, persistence_s=1.0, calibrated=calibrated,
                    )
                    active_anom = next((a for a in anoms if a.end_timestamp_s == segment[-1].timestamp_s), None)
                    eval_row = {
                        **row,
                        "predictive_state": ("CRITICAL" if active_anom.severity == "critical" else "HIGH")
                        if active_anom is not None
                        else "NORMAL",
                        "predictive_kind": active_anom.kind if active_anom is not None else None,
                        "predictive_explanation": active_anom.explanation if active_anom is not None else None,
                    }
                else:
                    eval_row = {**row, "predictive_state": "INSUFFICIENT_DATA"}
            triggers = alert_evaluator.evaluate_observation(
                rules=rules,
                observation=eval_row,
                camera_id=camera_id,
                session_id=item.id,
                calibrated=calibrated,
                venue_ids=venue_ids,
                floor_ids=floor_ids,
                event_ids=event_ids,
                region_occupancies=region_occ,
                queue_metrics=queue_metrics,
                geometry_revision=row.get("geometry_revision"),
            )
            for trig in triggers:
                store_ref.alerts.record_triggered_alert(trig, owner_username=owner_username)
        except Exception as exc:
            logger.warning("live_alert_evaluation_failed type=%s", type(exc).__name__)

    item = LiveSession(
        settings,
        source,
        _root(),
        observation_sink=_alert_sink,
        camera_id=camera_id,
        session_history_sink=session_history_sink,
    )
    store = security_store()
    store.claim("live", item.id, owner_username)
    item.operational_analysis = LiveOperationalAnalysis(store.operations, item.id)
    if camera_id is not None:
        try:
            definitions = store.queues.active_for_camera(camera_id)
            if definitions:
                item.operational_analysis.queue_analysis = LiveQueueAnalysis(store.queues, item.id, definitions)
        except DatabaseError:
            logger.warning("queue_definitions_unavailable camera=%s", camera_id)
    store.audit("live_session_created", actor_username, item.id)
    _sessions[item.id] = item
    return item


@router.post("/sessions", status_code=201)
def create_session(settings: SessionConfig, request: Request) -> dict[str, Any]:
    """Create a stopped session for an enrolled input."""
    _require_local(request)
    source = _source(settings.source_id)
    identity = actor(request)
    with _lock:
        item = _allocate_session_locked(
            settings, source, owner_username=identity.username, actor_username=identity.username,
        )
    return item.snapshot(include_frame=False)


def start_session_for_camera(
    settings: SessionConfig,
    *,
    owner_username: str,
    actor_username: str,
    camera_id: str,
) -> LiveSession:
    """Create and immediately start a bounded live session bound to a persistent camera."""
    source = _source(settings.source_id)

    def _history_sink(payload: dict[str, Any]) -> None:
        if not payload.get("camera_id"):
            return
        try:
            security_store().cameras.upsert_session_history(
                session_id=str(payload["session_id"]),
                camera_id=str(payload["camera_id"]),
                source_id=str(payload["source_id"]),
                source_kind=str(payload["source_kind"]),
                owner_username=owner_username,
                started_at=float(payload["started_at"]),
                ended_at=payload.get("ended_at"),
                last_observed_at=payload.get("last_observed_at"),
                final_state=str(payload["final_state"]),
                timestamp_origin=str(payload.get("timestamp_origin", "frame_receipt")),
                source_fps=payload.get("source_fps"),
                configured_interval=int(payload.get("configured_interval", 3)),
                stale_after_s=float(payload.get("stale_after_s", 1.0)),
                gap_reset_s=float(payload.get("gap_reset_s", 2.0)),
                recording_enabled=bool(payload.get("recording_enabled", False)),
                captured_frames=int(payload.get("captured_frames", 0)),
                analyzed_frames=int(payload.get("analyzed_frames", 0)),
                dropped_frames=int(payload.get("dropped_frames", 0)),
                overwritten_before_analysis=int(payload.get("overwritten_before_analysis", 0)),
                expired_before_analysis=int(payload.get("expired_before_analysis", 0)),
                fresh_observations=payload.get("fresh_observations"),
                total_observations=payload.get("total_observations"),
                reconnect_count=int(payload.get("reconnect_count", 0)),
                gap_count=int(payload.get("gap_count", 0)),
                max_gap_s=payload.get("max_gap_s"),
                last_error=payload.get("last_error"),
                events_json=payload.get("events", []),
            )
        except Exception as exc:
            logger.warning("session_history_upsert_failed type=%s", type(exc).__name__)

    with _lock:
        if camera_id and any(
            s.camera_id == camera_id
            and s.snapshot(include_frame=False)["state"] in _ACTIVE_STATES
            for s in _sessions.values()
        ):
            raise HTTPException(409, "Camera already has an active monitoring session.")
        item = _allocate_session_locked(
            settings,
            source,
            owner_username=owner_username,
            actor_username=actor_username,
            camera_id=camera_id,
            session_history_sink=_history_sink,
        )
        try:
            item.start()
        except ValueError as exc:
            _sessions.pop(item.id, None)
            security_store().remove_artifact("live", item.id, actor_username, "live_session_start_rejected")
            raise HTTPException(409, str(exc)) from None
        return item


def active_camera_sessions_snapshot(identity: Identity) -> list[dict[str, Any]]:
    """Return read-only snapshots of visible in-memory live sessions without lock contention."""
    visible = security_store().visible(identity, "live")
    with _lock:
        items = [item for sid, item in _sessions.items() if sid in visible]
    results: list[dict[str, Any]] = []
    for item in items:
        snap = item.snapshot(include_frame=False)
        history = item.history_payload()
        results.append({**history, "snapshot": snap})
    return results


def camera_session_snapshot(camera_id: str, last_session_id: str | None = None) -> tuple[LiveSession | None, dict[str, Any] | None]:
    """Return active LiveSession (if any) and latest snapshot on memory or disk for camera_id."""
    with _lock:
        matches: list[tuple[LiveSession, dict[str, Any]]] = []
        for item in _sessions.values():
            if item.camera_id == camera_id or (last_session_id and item.id == last_session_id):
                matches.append((item, item.snapshot(include_frame=False)))
    if matches:
        for item, snap in matches:
            if snap["state"] in _ACTIVE_STATES:
                return item, snap
        _, latest = max(matches, key=lambda pair: pair[1]["created_at"])
        return None, latest
    if last_session_id:
        try:
            path = _recording(UUID(last_session_id)) / "session.json"
            if path.is_file():
                return None, _normalize_disk_session(path)
        except (ValueError, OSError, HTTPException):
            return None, None
    return None, None


@router.get("/sessions/{session_id}")
def get_session(session_id: UUID, request: Request) -> dict[str, Any]:
    """Read session state or the persistent recording summary."""
    _require_local(request)
    with _lock:
        item = _sessions.get(str(session_id))
    if item is not None:
        return item.snapshot(include_frame=False)
    path = _recording(session_id) / "session.json"
    if not path.is_file():
        raise HTTPException(404, "Live session not found.")
    try:
        return _normalize_disk_session(path)
    except (ValueError, OSError):
        raise HTTPException(409, "Live session summary is unreadable.") from None


@router.patch("/sessions/{session_id}")
def configure(session_id: UUID, settings: SessionConfig, request: Request) -> dict[str, Any]:
    """Configure a ready session."""
    _require_local(request)
    item = _session(session_id)
    try:
        with _lock:
            if settings.recording and not item.settings.recording:
                raise ValueError("Create a recording-enabled session to reserve storage.")
            item.update(settings, _source(settings.source_id))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    return item.snapshot(include_frame=False)


@router.delete("/sessions/{session_id}", status_code=204, response_class=Response)
def forget_session(session_id: UUID, request: Request) -> Response:
    """Release a ready or terminal in-memory session without deleting recordings."""
    _require_local(request)
    with _lock:
        item = _session(session_id)
        if item.snapshot(include_frame=False)["state"] not in {"ready", "stopped", "completed", "failed"}:
            raise HTTPException(409, "Stop the session before removing it.")
        del _sessions[str(session_id)]
    return Response(status_code=204)


def live_slot_reserved() -> bool:
    """Return whether a live worker currently owns or is releasing inference."""
    return inference_admission.live_active()


@router.post("/sessions/{session_id}/{action}")
def control(session_id: UUID, action: str, request: Request) -> dict[str, Any]:
    """Start, stop or reconnect a session."""
    _require_local(request)
    item = _session(session_id)
    operation = {"start": item.start, "stop": item.stop, "reconnect": item.reconnect,
                 "pause": item.pause, "resume": item.resume}.get(action)
    if operation is None:
        raise HTTPException(404, "Unknown live session action.")
    try:
        operation()
        if action in {"stop", "pause", "reconnect"}:
            alert_evaluator.invalidate_scope(f"{item.camera_id or item.id}:")
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    return item.snapshot(include_frame=False)


@router.websocket("/sessions/{session_id}/ws")
async def snapshots(socket: WebSocket, session_id: UUID) -> None:
    """Publish one replaceable frame and periodic freshness updates."""
    if not _is_local(socket.client.host if socket.client else None, socket.headers.get("host", ""),
                     socket.headers.get("origin")):
        await socket.close(code=1008)
        return
    sid = str(session_id)
    with _lock:
        item = _sessions.get(sid)
    if item is None or not _acquire_ws(sid):
        await socket.close(code=1013)
        return
    notify = asyncio.Event()
    loop = asyncio.get_running_loop()
    item.subscribe(loop, notify)
    recv_task: asyncio.Task[Any] | None = None
    try:
        await socket.accept()
        version = -1
        token = token_for(socket)
        next_session_check = time.monotonic() + 1
        recv_task = asyncio.create_task(socket.receive())
        while True:
            now = time.monotonic()
            if now >= next_session_check:
                if await run_in_threadpool(security_store().identity, token) is None:
                    await socket.close(code=1008)
                    return
                next_session_check = now + 1
            notify.clear()
            summary = item.snapshot(include_frame=False)
            if summary["version"] != version:
                packet = item.snapshot()
                packet["type"] = "snapshot"
                version = packet["version"]
            else:
                observation = summary["observation"]
                packet = {
                    "type": "heartbeat", "version": version, "state": summary["state"],
                    "age_ms": observation["age_ms"] if observation else None,
                    "fresh": observation["fresh"] if observation else False,
                }
            await asyncio.wait_for(socket.send_json(packet), timeout=1.0)
            if item.snapshot(include_frame=False)["version"] != version:
                continue
            wait_task = asyncio.create_task(notify.wait())
            done, _ = await asyncio.wait(
                {recv_task, wait_task},
                timeout=0.15,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if wait_task not in done:
                wait_task.cancel()
                try:
                    await wait_task
                except asyncio.CancelledError:
                    pass
            if recv_task in done:
                incoming = recv_task.result()
                if incoming["type"] == "websocket.disconnect":
                    return
                await socket.close(code=1008)
                return
    except (WebSocketDisconnect, asyncio.TimeoutError, RuntimeError, OSError):
        return
    finally:
        item.unsubscribe(loop, notify)
        if recv_task is not None and not recv_task.done():
            recv_task.cancel()
            try:
                await recv_task
            except (asyncio.CancelledError, WebSocketDisconnect, RuntimeError, OSError):
                pass
        _release_ws(sid)


def _iter_observations_jsonl(path: Path, *, include_invalid: bool = False) -> Iterator[dict[str, Any]]:
    """Yield parsed rows and optionally mark malformed records as continuity breaks."""
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                yield parsed
            elif include_invalid:
                yield {"valid": False}


def _stream_record(path: Path, operations: dict[str, Any]) -> Iterator[str]:
    yield '{"session":'
    yield (path.parent / "session.json").read_text(encoding="utf-8")
    yield ',"observations":['
    first = True
    for row in _iter_observations_jsonl(path):
        yield ("" if first else ",") + json.dumps(row, ensure_ascii=False)
        first = False
    yield "]"
    if operations:
        yield ',"operational_review":'
        yield json.dumps(operations)
    yield "}"


def _stream_operational_csv(path: Path, operations: dict[str, Any]) -> Iterator[str]:
    with path.open(encoding="utf-8", newline="") as stream:
        yield from operational_csv(stream, operations, "observation")


@router.get("/sessions/{session_id}/export/{extension}")
def export_recording(session_id: UUID, extension: str, request: Request) -> Any:
    """Export timestamped measurements, MOT observations or the analyzed-frame video."""
    _require_local(request)
    root = _recording(session_id)
    if not (root / "session.json").is_file():
        raise HTTPException(404, "Completed recording not found.")
    payload = root / "observations.jsonl"
    if extension == "json" and payload.is_file():
        return StreamingResponse(
            _stream_record(payload, operational_snapshot("live", str(session_id))), media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{session_id}.json"'},
        )
    if extension == "mp4":
        if not _video_export.acquire(blocking=False):
            raise HTTPException(409, "Another recording export is in progress.")
        try:
            if not (root / "recording.mp4").is_file():
                check_storage(128 * 1024**2)
            path = Recorder.video(root)
        except StorageLimitError as error:
            raise HTTPException(507, str(error)) from None
        except (OSError, ValueError, subprocess.SubprocessError):
            raise HTTPException(422, "Analyzed video could not be exported.") from None
        finally:
            _video_export.release()
        return FileResponse(path, filename=f"{session_id}.mp4", media_type="video/mp4")
    if extension == "pdf" and payload.is_file():
        session_meta = json.loads((root / "session.json").read_text(encoding="utf-8"))
        rows = list(_iter_observations_jsonl(payload))
        report = with_operations(analyze_live_recording(session_meta, rows), "live", str(session_id))
        pdf_bytes = render_diagnostic_pdf(report, rows, live_jpg_dir=root, operational_images=evidence_images(report, "live"))
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{session_id}-report.pdf"'},
        )
    paths = {"csv": ("measurements.csv", "text/csv"), "mot": ("tracks.txt", "text/plain")}
    if extension in paths:
        name, mime = paths[extension]
        if (root / name).is_file():
            operations = operational_snapshot("live", str(session_id)) if extension == "csv" else {}
            if operations:
                return StreamingResponse(_stream_operational_csv(root / name, operations), media_type=mime,
                                         headers={"Content-Disposition": f'attachment; filename="{session_id}-{name}"'})
            return FileResponse(root / name, filename=f"{session_id}-{name}", media_type=mime)
    raise HTTPException(404, "Recording export not available.")


@router.get("/sessions/{session_id}/report", response_model=CombinedDiagnosticReport)
def recording_report(session_id: UUID, request: Request) -> CombinedDiagnosticReport:
    """Return a structured M9.5 intelligence report for a persisted live recording."""
    _require_local(request)
    root = _recording(session_id)
    session_file = root / "session.json"
    obs_file = root / "observations.jsonl"
    if not session_file.is_file() or not obs_file.is_file():
        raise HTTPException(404, "Completed recording not found.")
    session_meta = json.loads(session_file.read_text(encoding="utf-8"))
    rows = list(_iter_observations_jsonl(obs_file))
    return with_operations(analyze_live_recording(session_meta, rows), "live", str(session_id))


@router.get("/sessions/{session_id}/chart")
def recording_chart(session_id: UUID, request: Request) -> dict[str, Any]:
    """Return the most recent recorded measurements for history and charts."""
    _require_local(request)
    root = _recording(session_id)
    if not (root / "session.json").is_file():
        raise HTTPException(404, "Completed recording not found.")
    obs_file = root / "observations.jsonl"
    if not obs_file.is_file():
        return {"observations": []}
    rows = deque(_iter_observations_jsonl(obs_file), maxlen=180)
    return {"observations": list(rows)}


@router.delete("/sessions/{session_id}/recording", status_code=204, response_class=Response)
def delete_recording(session_id: UUID, request: Request) -> Response:
    """Delete an owned, stopped recording and its generated exports."""
    _require_local(request)
    with _lock, _video_export:
        active = _sessions.get(str(session_id))
        if active is not None and active.snapshot(include_frame=False)["state"] not in {"completed", "failed", "stopped"}:
            raise HTTPException(409, "Stop the session before deleting its recording.")
        path = _recording(session_id)
        if not (path / "session.json").is_file():
            raise HTTPException(404, "Recording is unavailable.")
        try:
            shutil.rmtree(path)
        except OSError:
            raise HTTPException(409, "The recording could not be removed.") from None
        _sessions.pop(str(session_id), None)
    from crowdflow_dna.api.routes.operations import invalidate_passage_cache
    from crowdflow_dna.api.spatial_archive import invalidate_media_cache

    invalidate_passage_cache("live", str(session_id))
    invalidate_media_cache(path)
    security_store().remove_artifact("live", str(session_id), actor(request).username, "recording_deleted")
    return Response(status_code=204)


def stop_live_sessions() -> None:
    """Terminate all active live sessions concurrently during local API shutdown."""
    with _lock:
        sessions = list(_sessions.values())
    for session in sessions:
        session.stop(wait=0)
    for session in sessions:
        session.stop(wait=5)
