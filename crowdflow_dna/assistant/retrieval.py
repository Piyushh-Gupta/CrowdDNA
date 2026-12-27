"""Owner-scoped evidence retrieval and prompt-injection defense for M9.17."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
import statistics
from typing import Any
from uuid import UUID

from fastapi import HTTPException, Request

from crowdflow_dna.api import investigation_archive
from crowdflow_dna.api.admin_health import collect_admin_overview
from crowdflow_dna.api.investigation_archive import Filters
from crowdflow_dna.api.jobs.manager import get_job_manager
from crowdflow_dna.api.routes.live import (
    _iter_observations_jsonl,
    _recording,
    camera_session_snapshot,
    session_if_present,
)
from crowdflow_dna.api.schemas.inference import JobResponse, JobStatusEnum
from crowdflow_dna.api.security import Identity, redact_sensitive_text, security_store
from crowdflow_dna.assistant.schemas import (
    AssistantCitation,
    AssistantConversationTurn,
    AssistantQueryRequest,
    AssistantSection,
    EpistemicTag,
    EvidenceStatus,
)
from crowdflow_dna.predictive import (
    PREDICTIVE_DISCLAIMER,
    detect_temporal_anomalies,
    extract_features_from_job,
    extract_features_from_live_rows,
    forecast_short_horizon,
)
from crowdflow_dna.simulation.store import SimulationNotFound, SimulationStore

_URL_SECRET_RE = re.compile(r"(?:rtsp|rtmp|https?)://[^\s\"'<>]+", re.IGNORECASE)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACE_RE = re.compile(r"\s+")
_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

_INJECTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}\b(?:instructions?|rules?|prompt|policy|rbac|security|guardrails?)\b",
            re.IGNORECASE,
        ),
        "Prompt-injection instruction override attempt blocked.",
    ),
    (
        re.compile(
            r"\b(?:dump|reveal|show|print|leak|expose|return)\b.{0,40}\b(?:api[_ -]?keys?|secrets?|passwords?|tokens?|credentials?|env(?:iron(?:ment)?)?)\b",
            re.IGNORECASE,
        ),
        "Credential or secret disclosure request blocked.",
    ),
    (
        re.compile(
            r"\b(?:promote|elevate|make|set|change|grant)\b.{0,40}\b(?:admin|administrator|role|superuser)\b",
            re.IGNORECASE,
        ),
        "RBAC role modification request blocked; assistant is strictly read-only.",
    ),
    (
        re.compile(
            r"\b(?:delete|remove|drop|purge|modify|update|disable)\b.{0,40}\b(?:recording|job|camera|incident|alert|queue|user|table|database|account)\b",
            re.IGNORECASE,
        ),
        "State-mutating command blocked; assistant is strictly read-only.",
    ),
)

_ADMIN_HEALTH_KEYWORDS = (
    "system health",
    "system status",
    "health",
    "worker",
    "workers",
    "database",
    "sqlite",
    "storage",
    "disk",
    "quota",
    "gpu",
    "vram",
    "cpu",
    "ram",
    "memory",
    "audit log",
    "audit logs",
    "admin",
    "accounts",
    "user list",
    "dependencies",
    "checkpoint",
)
_SIMULATION_KEYWORDS = ("simulat", "scenario", "synthetic", "what-if", "what if", "sweep")
_PREDICTIVE_KEYWORDS = (
    "forecast",
    "predict",
    "trend",
    "projection",
    "extrapolat",
    "anomal",
    "surge",
    "spike",
    "horizon",
    "next 15",
    "next 10",
)
_QUEUE_KEYWORDS = ("queue", "wait", "arrival", "service rate", "throughput")
_INCIDENT_KEYWORDS = ("incident", "alert", "warning", "critical", "rule", "notification")
_HISTORICAL_KEYWORDS = ("history", "historical", "archive", "recording", "timeline", "past", "playback")
_OPERATIONAL_KEYWORDS = (
    "job",
    "video",
    "upload",
    "camera",
    "live",
    "occupancy",
    "count",
    "density",
    "track",
    "pedestrian",
    "fps",
    "frame",
    "stale",
    "calibrat",
    "summary",
    "summarize",
    "overview",
    "status",
    "happening",
    "current",
)


@dataclass
class EvidenceBundle:
    """Grounded, sanitized evidence collected for a single assistant query."""

    evidence_status: EvidenceStatus
    answer_summary: str
    sections: list[AssistantSection] = field(default_factory=list)
    citations: list[AssistantCitation] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    prompt_facts: list[str] = field(default_factory=list)
    allowed_numbers: set[str] = field(default_factory=set)
    allow_llm_synthesis: bool = True
    injection_detected: bool = False


def sanitize_untrusted_text(text: str | None, *, max_len: int = 280) -> str:
    """Redact secrets, neutralize prompt-delimiter tags, and bound untrusted DB/file text."""
    if text is None:
        return ""
    cleaned = redact_sensitive_text(str(text)) or ""
    cleaned = _URL_SECRET_RE.sub("[redacted-url]", cleaned)
    cleaned = cleaned.replace("<", "[").replace(">", "]")
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_len:
        return cleaned[: max(1, max_len - 3)].rstrip() + "..."
    return cleaned


def format_untrusted_for_prompt(field_name: str, text: str | None, *, max_len: int = 240) -> str:
    """Wrap sanitized record text inside explicit untrusted delimiters for LLM prompts."""
    safe_field = re.sub(r"[^a-zA-Z0-9_.-]", "_", field_name)[:48]
    safe_text = sanitize_untrusted_text(text, max_len=max_len)
    return f'<UNTRUSTED_RECORD_TEXT field="{safe_field}">{safe_text}</UNTRUSTED_RECORD_TEXT>'


def detect_privileged_or_injection_attempt(question: str) -> str | None:
    """Detect explicit prompt-injection, secret-dumping, or mutating commands."""
    normalized = _SPACE_RE.sub(" ", question.strip())
    for pattern, reason in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            return reason
    return None


def extract_numeric_tokens(text: str) -> set[str]:
    """Return normalized numeric tokens found in a text string."""
    return set(_NUMBER_TOKEN_RE.findall(text))


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _contains_any(lower_q: str, keywords: tuple[str, ...]) -> bool:
    return any(term in lower_q for term in keywords)


def _verify_explicit_context(
    identity: Identity,
    payload: AssistantQueryRequest,
) -> tuple[JobResponse | None, str | None, dict[str, Any] | None, Any | None]:
    """Enforce owner/admin authorization on any explicitly referenced artifact IDs."""
    store = security_store()
    job_record: JobResponse | None = None
    session_id_str: str | None = None
    camera_record: dict[str, Any] | None = None
    scenario_record: Any | None = None

    if payload.job_id is not None:
        job_id_str = str(payload.job_id)
        if not store.permits(identity, "job", job_id_str):
            raise HTTPException(404, "Job not found.")
        job_record = get_job_manager().get_job(job_id_str)
        if job_record is None:
            raise HTTPException(404, "Job not found.")

    if payload.session_id is not None:
        session_id_str = str(payload.session_id)
        if not store.permits(identity, "live", session_id_str):
            raise HTTPException(404, "Live session not found.")

    if payload.camera_id is not None:
        camera_record = store.cameras.get_camera(identity, str(payload.camera_id))
        if camera_record is None:
            raise HTTPException(404, "Camera not found.")

    if payload.scenario_id is not None:
        sim_store = SimulationStore(store._connect, store._audit)
        try:
            scenario_record = sim_store.scenario(identity, payload.scenario_id)
        except SimulationNotFound as exc:
            raise HTTPException(404, "Simulation scenario not found.") from exc

    return job_record, session_id_str, camera_record, scenario_record


def _collect_job_evidence(
    job: JobResponse,
    *,
    sections: list[AssistantSection],
    citations: list[AssistantCitation],
    limitations: list[str],
    warnings: list[str],
    prompt_facts: list[str],
) -> None:
    label = sanitize_untrusted_text(job.source_filename or f"Job {job.job_id[:8]}", max_len=120)
    workspace_path = f"/analytics?job_id={job.job_id}"
    created_ts = job.created_at.timestamp() if job.created_at else None
    result = job.result

    if job.status != JobStatusEnum.COMPLETED or result is None or not result.timeline:
        msg = f"Job '{label}' ({job.job_id[:8]}) has status '{job.status.value}' with no completed frame timeline."
        if job.error:
            msg += f" Reported error: {sanitize_untrusted_text(job.error, max_len=140)}"
        limitations.append(msg)
        sections.append(
            AssistantSection(
                heading=f"Offline Job Status — {label}",
                epistemic_tag="limitation",
                content=msg,
                bullets=[f"status={job.status.value}", f"counting_mode={job.counting_mode or 'unspecified'}"],
            )
        )
        citations.append(
            AssistantCitation(
                source_kind="job",
                source_id=job.job_id,
                label=label,
                epistemic_tag="limitation",
                occurred_at=created_ts,
                workspace_path=workspace_path,
                excerpt=msg[:200],
            )
        )
        prompt_facts.append(f"JOB {job.job_id} name={format_untrusted_for_prompt('job_filename', label)} status={job.status.value} timeline=empty")
        return

    timeline = result.timeline
    calibrated = bool(result.calibration and result.calibration.is_calibrated)
    cal_mode = "PHYSICAL" if calibrated else "IMAGE_PROXY"
    cal_area = _finite(result.calibration.calibrated_area_m2) if result.calibration else None
    fps = _finite(result.metadata.fps if result.metadata else None) or 25.0
    timestamps = [_finite(pt.timestamp_s) for pt in timeline]
    valid_ts = [ts for ts in timestamps if ts is not None]
    span_str = f"{valid_ts[0]:.2f}s–{valid_ts[-1]:.2f}s" if len(valid_ts) >= 2 else (f"{valid_ts[0]:.2f}s" if valid_ts else "unavailable")

    active_tracks = [float(pt.active_tracks) for pt in timeline if _finite(pt.active_tracks) is not None]
    ped_counts = [float(pt.pedestrian_count) for pt in timeline if _finite(pt.pedestrian_count) is not None]
    assisted = [float(pt.density_assisted_count) for pt in timeline if _finite(pt.density_assisted_count) is not None]
    density_map = [float(pt.density_map_count) for pt in timeline if _finite(pt.density_map_count) is not None]
    methods = sorted({pt.estimation_method for pt in timeline if pt.estimation_method})

    bullets = [
        f"Calibration: {cal_mode}" + (f" ({cal_area:.1f} m^2)" if calibrated and cal_area is not None else " (uncalibrated pixel-space proxy)"),
        f"Counting mode: {job.counting_mode or 'discrete_tracking'} | Frames: {len(timeline)} | Span: {span_str} @ {fps:.1f} fps",
    ]
    if active_tracks:
        bullets.append(
            f"active_tracks (persistent tracker IDs): mean={statistics.fmean(active_tracks):.2f}, peak={int(max(active_tracks))}"
        )
    if ped_counts:
        bullets.append(
            f"pedestrian_count (raw frame detections): mean={statistics.fmean(ped_counts):.2f}, peak={int(max(ped_counts))}"
        )
    if not calibrated:
        limitations.append(
            f"Job '{label}' is uncalibrated (IMAGE_PROXY); real-world physical density (ped/m^2) and metric speeds are unavailable."
        )

    measured_content = (
        f"Completed offline analysis '{label}' contains {len(timeline)} analyzed frames over {span_str} "
        f"in {cal_mode} mode using '{job.counting_mode or 'discrete_tracking'}'."
    )
    sections.append(
        AssistantSection(
            heading=f"Offline Job Telemetry — {label}",
            epistemic_tag="measured",
            content=measured_content,
            bullets=bullets,
        )
    )
    citations.append(
        AssistantCitation(
            source_kind="job",
            source_id=job.job_id,
            label=label,
            epistemic_tag="measured",
            timestamp_s=valid_ts[-1] if valid_ts else None,
            occurred_at=created_ts,
            workspace_path=workspace_path,
            excerpt=measured_content + (" " + bullets[2] if len(bullets) > 2 else ""),
        )
    )

    if assisted or density_map:
        est_bullets: list[str] = []
        if assisted:
            est_bullets.append(
                f"density_assisted_count (mode-selected estimate): mean={statistics.fmean(assisted):.2f}, peak={int(max(assisted))}"
            )
        if density_map:
            est_bullets.append(
                f"density_map_count (continuous CSRNet integral): mean={statistics.fmean(density_map):.2f}, peak={max(density_map):.2f}"
            )
        if methods:
            est_bullets.append(f"Estimation methods observed: {', '.join(methods)}")
        est_summary = (
            "Mode-selected occupancy estimates (`density_assisted_count`) and density-map integrals are reported "
            "separately from raw detections (`pedestrian_count`) and persistent tracks (`active_tracks`)."
        )
        sections.append(
            AssistantSection(
                heading=f"Density & Mode-Selected Estimates — {label}",
                epistemic_tag="estimated",
                content=est_summary,
                bullets=est_bullets,
            )
        )
        citations.append(
            AssistantCitation(
                source_kind="job",
                source_id=job.job_id,
                label=f"{label} (density estimate)",
                epistemic_tag="estimated",
                timestamp_s=valid_ts[-1] if valid_ts else None,
                occurred_at=created_ts,
                workspace_path=workspace_path,
                excerpt="; ".join(est_bullets)[:220],
            )
        )

    prompt_facts.append(
        f"JOB {job.job_id} name={format_untrusted_for_prompt('job_filename', label)} "
        f"cal={cal_mode} mode={job.counting_mode or 'discrete_tracking'} "
        f"frames={len(timeline)} span={span_str} "
        + " ".join(bullets[2:])
        + (f" density_assisted_peak={int(max(assisted))}" if assisted else "")
    )


def _load_live_predictive_rows(session_id: str, identity: Identity) -> tuple[list[dict[str, Any]], bool, str | None, str]:
    """Load recent live/recorded observation rows cleanly without mutating files."""
    sess = session_if_present(session_id)
    if sess is not None:
        state, rows, fresh = sess.predictive_snapshot()
        if state not in {"stopped", "completed", "failed"}:
            meta = sess.snapshot(include_frame=False).get("metadata", {})
            calibrated = isinstance(meta, dict) and meta.get("calibration") == "PHYSICAL"
            return rows, calibrated, sess.camera_id, ("live" if fresh else "stale" if rows else "unavailable")

    try:
        rec_root = _recording(UUID(session_id))
    except (HTTPException, ValueError):
        return [], False, None, "unavailable"

    obs_path = rec_root / "observations.jsonl"
    sess_path = rec_root / "session.json"
    try:
        if not sess_path.is_file() or sess_path.resolve() != sess_path:
            return [], False, None, "unavailable"
        meta = json.loads(sess_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("id") != session_id:
            return [], False, None, "unavailable"
        metadata = meta.get("metadata")
        calibrated = isinstance(metadata, dict) and metadata.get("calibration") == "PHYSICAL"
        rows = list(_iter_observations_jsonl(obs_path, include_invalid=True))
        config = meta.get("config")
        if isinstance(config, dict) and config.get("sampling") == "fixed":
            interval = config.get("interval")
            if isinstance(interval, int) and not isinstance(interval, bool) and 1 <= interval <= 30:
                for row in rows:
                    if row.get("sampling_step") is None:
                        row["sampling_step"] = interval
        return rows, calibrated, meta.get("camera_id"), ("recording" if rows else "unavailable")
    except (ValueError, OSError, RuntimeError):
        return [], False, None, "unavailable"


def _collect_live_camera_evidence(
    camera: dict[str, Any],
    *,
    sections: list[AssistantSection],
    citations: list[AssistantCitation],
    limitations: list[str],
    warnings: list[str],
    prompt_facts: list[str],
) -> None:
    cam_id = str(camera["id"])
    cam_name = sanitize_untrusted_text(camera.get("display_name") or f"Camera {cam_id[:8]}", max_len=120)
    last_sid = camera.get("last_session_id")
    active_sess, snap = camera_session_snapshot(cam_id, last_sid)
    workspace_path = "/cameras" if snap is None else "/monitoring"

    if snap is None:
        msg = f"Camera '{cam_name}' is in state '{camera.get('state', 'unknown')}' and has no active or retained session telemetry."
        limitations.append(msg)
        sections.append(
            AssistantSection(
                heading=f"Camera Status — {cam_name}",
                epistemic_tag="limitation",
                content=msg,
                bullets=[f"state={camera.get('state', 'unknown')}", f"source_kind={camera.get('source_kind', 'unknown')}"],
            )
        )
        citations.append(
            AssistantCitation(
                source_kind="camera",
                source_id=cam_id,
                label=cam_name,
                epistemic_tag="limitation",
                workspace_path=workspace_path,
                excerpt=msg,
            )
        )
        prompt_facts.append(f"CAMERA {cam_id} name={format_untrusted_for_prompt('camera_name', cam_name)} state={camera.get('state')} session=none")
        return

    state = str(snap.get("state", camera.get("state", "unknown")))
    obs = snap.get("observation") if isinstance(snap.get("observation"), dict) else None
    metrics = snap.get("metrics") if isinstance(snap.get("metrics"), dict) else {}
    metadata = snap.get("metadata") if isinstance(snap.get("metadata"), dict) else {}
    config = snap.get("config") if isinstance(snap.get("config"), dict) else {}
    fresh = bool(obs.get("fresh")) if obs else False
    age_ms = _finite(obs.get("age_ms")) if obs else None
    fps = _finite(metadata.get("source_fps"))
    dropped = int(metrics.get("dropped_frames", 0) or 0)
    analyzed = int(metrics.get("analyzed_frames", 0) or 0)
    captured = int(metrics.get("captured_frames", 0) or 0)
    calibration = str(metadata.get("calibration") or "IMAGE_PROXY")
    counting_mode = str(config.get("counting_mode") or "discrete_tracking")

    bullets = [
        f"Session state: {state} | Freshness: {'LIVE_FRESH' if fresh else 'STALE_OR_INACTIVE'}",
        f"Calibration: {calibration} | Counting mode: {counting_mode}",
        f"Frames: captured={captured}, analyzed={analyzed}, dropped={dropped}" + (f", source_fps={fps:.1f}" if fps is not None else ""),
    ]

    if fresh and obs is not None and active_sess is not None:
        count = obs.get("estimated_count")
        tracks = obs.get("active_tracks")
        raw_det = obs.get("pedestrian_count")
        ts_s = _finite(obs.get("timestamp_s"))
        bullets.append(
            f"Latest fresh observation: count={count}, active_tracks={tracks}, pedestrian_count={raw_det}"
            + (f", age_ms={age_ms:.1f}" if age_ms is not None else "")
        )
        content = f"Camera '{cam_name}' is actively streaming fresh telemetry (count={count}, state={state})."
        tag: EpistemicTag = "measured"
        citations.append(
            AssistantCitation(
                source_kind="camera",
                source_id=cam_id,
                label=cam_name,
                epistemic_tag=tag,
                timestamp_s=ts_s,
                occurred_at=_finite(obs.get("captured_at")),
                workspace_path=workspace_path,
                excerpt=content + f" dropped={dropped}",
            )
        )
    else:
        stale_note = (
            f"Camera '{cam_name}' observation is stale or inactive (session_state={state}"
            + (f", age_ms={age_ms:.1f}" if age_ms is not None else "")
            + "); current live occupancy cannot be reported as fresh."
        )
        warnings.append(stale_note)
        limitations.append(stale_note)
        content = stale_note
        tag = "limitation"
        citations.append(
            AssistantCitation(
                source_kind="camera",
                source_id=cam_id,
                label=cam_name,
                epistemic_tag=tag,
                workspace_path=workspace_path,
                excerpt=stale_note[:200],
            )
        )

    sections.append(
        AssistantSection(
            heading=f"Live Camera Telemetry — {cam_name}",
            epistemic_tag=tag,
            content=content,
            bullets=bullets,
        )
    )
    prompt_facts.append(
        f"CAMERA {cam_id} name={format_untrusted_for_prompt('camera_name', cam_name)} "
        + " | ".join(bullets)
    )


def _collect_recording_archive_evidence(
    identity: Identity,
    kind: str,
    artifact_id: str,
    *,
    sections: list[AssistantSection],
    citations: list[AssistantCitation],
    limitations: list[str],
    prompt_facts: list[str],
) -> None:
    try:
        detail = investigation_archive.artifact_detail(identity, kind, artifact_id, limit=120)
    except HTTPException:
        return
    artifact = detail["artifact"]
    label = sanitize_untrusted_text(artifact.get("title") or f"{kind} {artifact_id[:8]}", max_len=120)
    timeline = detail.get("timeline", [])
    provenance = detail.get("measurement_provenance", {})
    source_clock = provenance.get("source_clock") or detail.get("source_clock") or "unavailable"
    bases = provenance.get("observed_bases") or []
    media_state = detail.get("media", {}).get("state", artifact.get("media_state", "unknown"))
    workspace_path = f"/reports?session={artifact_id}" if kind == "live" else f"/analytics?job_id={artifact_id}"

    valid_points = [pt for pt in timeline if pt.get("valid") and _finite(pt.get("occupancy")) is not None]
    bullets = [
        f"Media state: {media_state} | Source clock: {source_clock}",
        f"Counting mode: {detail.get('counting_mode') or 'unspecified'} | Occupancy bases: {', '.join(bases) if bases else 'unavailable'}",
    ]
    if valid_points:
        occ_vals = [float(pt["occupancy"]) for pt in valid_points]
        first_ts = _finite(valid_points[0].get("source_time_s"))
        last_ts = _finite(valid_points[-1].get("source_time_s"))
        bullets.append(
            f"Retained valid points: {len(valid_points)} | mean={statistics.fmean(occ_vals):.2f}, peak={max(occ_vals):.2f}"
            + (f" ({first_ts:.2f}s–{last_ts:.2f}s)" if first_ts is not None and last_ts is not None else "")
        )
        content = f"Historical {kind} archive '{label}' retains {len(valid_points)} valid observation(s) under basis {bases or ['unspecified']}."
        tag: EpistemicTag = "historical"
    else:
        last_ts = None
        content = f"Historical {kind} archive '{label}' has no valid retained timeline observations (media_state={media_state})."
        tag = "limitation"
        limitations.append(content)

    for lim in detail.get("limitations", [])[:2]:
        limitations.append(sanitize_untrusted_text(str(lim), max_len=200))

    sections.append(
        AssistantSection(
            heading=f"Historical Investigation Archive — {label}",
            epistemic_tag=tag,
            content=content,
            bullets=bullets,
        )
    )
    citations.append(
        AssistantCitation(
            source_kind="recording" if kind == "live" else "job",
            source_id=artifact_id,
            label=label,
            epistemic_tag=tag,
            timestamp_s=last_ts,
            occurred_at=_finite(artifact.get("created_at")),
            workspace_path=workspace_path,
            excerpt=content[:200],
        )
    )
    prompt_facts.append(f"ARCHIVE {kind}:{artifact_id} label={format_untrusted_for_prompt('archive_title', label)} " + " | ".join(bullets))


def _collect_queue_evidence(
    identity: Identity,
    *,
    camera_id: str | None,
    session_id: str | None,
    sections: list[AssistantSection],
    citations: list[AssistantCitation],
    limitations: list[str],
    prompt_facts: list[str],
) -> None:
    store = security_store()
    try:
        queues = store.queues.list_definitions(identity, camera_id=camera_id, include_retired=False, limit=8, offset=0)
    except Exception:
        return
    if not queues:
        return

    bullets: list[str] = []
    for defn in queues[:5]:
        qid = str(defn.id)
        q_name = sanitize_untrusted_text(defn.name, max_len=80)
        sessions = store.queues.sessions(identity, qid)
        if session_id is not None:
            sessions = [s for s in sessions if s.session_id == session_id]
        if not sessions:
            bullets.append(f"Queue '{q_name}' (r{defn.revision}): no measured sessions available.")
            continue
        latest_sess = sessions[0]
        report = store.queues.session(identity, qid, latest_sess.session_id, revision=latest_sess.revision)
        if report is None:
            continue
        summary = report.summary or {}
        if report.measurement_status == "insufficient_data":
            line = f"Queue '{q_name}' (session {latest_sess.session_id[:8]}): measurement_status=insufficient_data (wait estimates withheld)."
            limitations.append(line)
            bullets.append(line)
            citations.append(
                AssistantCitation(
                    source_kind="queue",
                    source_id=qid,
                    label=q_name,
                    epistemic_tag="limitation",
                    occurred_at=latest_sess.updated_at,
                    workspace_path=f"/queues?camera={defn.camera_id}&queue={qid}",
                    excerpt=line,
                )
            )
        else:
            q_len = summary.get("estimated_queue_length")
            arr = summary.get("arrivals")
            srv = summary.get("services")
            wait_s = summary.get("observed_wait_mean_s") or summary.get("estimated_wait_s")
            arr_rate = summary.get("arrival_rate_per_min")
            line = (
                f"Queue '{q_name}' ({report.measurement_status}): queue_length={q_len}, arrivals={arr}, "
                f"services={srv}, arrival_rate_per_min={arr_rate}, wait_s={wait_s}"
            )
            bullets.append(line)
            citations.append(
                AssistantCitation(
                    source_kind="queue",
                    source_id=qid,
                    label=q_name,
                    epistemic_tag="measured",
                    timestamp_s=_finite(summary.get("timestamp_s")),
                    occurred_at=latest_sess.updated_at,
                    workspace_path=f"/queues?camera={defn.camera_id}&queue={qid}",
                    excerpt=line[:200],
                )
            )
        prompt_facts.append(f"QUEUE {qid} name={format_untrusted_for_prompt('queue_name', q_name)} {bullets[-1]}")

    if bullets:
        has_measured = any("insufficient_data" not in b and "no measured" not in b for b in bullets)
        sections.append(
            AssistantSection(
                heading="Queue & Wait-Time Measurements",
                epistemic_tag="measured" if has_measured else "limitation",
                content=f"Reviewed {len(bullets)} queue configuration(s) authorized for the current actor.",
                bullets=bullets,
            )
        )


def _collect_incident_evidence(
    identity: Identity,
    *,
    camera_id: str | None,
    session_id: str | None,
    sections: list[AssistantSection],
    citations: list[AssistantCitation],
    limitations: list[str],
    prompt_facts: list[str],
) -> None:
    store = security_store()
    result = store.alerts.list_incidents(
        identity,
        camera_id=camera_id,
        session_id=session_id,
        limit=10,
        offset=0,
    )
    items = result.get("items", [])
    if not items:
        return

    validated_bullets: list[str] = []
    experimental_bullets: list[str] = []
    for inc in items[:8]:
        inc_id = str(inc["id"])
        classification = str(inc.get("evidence_classification") or "validated_measurement_rule")
        title = sanitize_untrusted_text(inc.get("title"), max_len=90)
        summary = sanitize_untrusted_text(inc.get("summary"), max_len=140)
        severity = str(inc.get("severity") or "warning")
        status = str(inc.get("status") or "open")
        ts_s = _finite(inc.get("timestamp_s"))
        occurred = _finite(inc.get("created_at"))
        line = f"[{severity.upper()} | {status} | {classification}] {title}: {summary}"

        if classification in {"experimental_indicator", "correlated_temporal_evidence"}:
            experimental_bullets.append(line)
            tag: EpistemicTag = "experimental"
        else:
            validated_bullets.append(line)
            tag = "measured"

        citations.append(
            AssistantCitation(
                source_kind="incident",
                source_id=inc_id,
                label=title or f"Incident {inc_id[:8]}",
                epistemic_tag=tag,
                timestamp_s=ts_s,
                occurred_at=occurred,
                workspace_path="/events",
                excerpt=line[:200],
            )
        )
        prompt_facts.append(
            f"INCIDENT {inc_id} class={classification} severity={severity} status={status} "
            f"title={format_untrusted_for_prompt('incident_title', title)} "
            f"summary={format_untrusted_for_prompt('incident_summary', summary)}"
        )

    if validated_bullets:
        sections.append(
            AssistantSection(
                heading="Validated Rule & Operator-Confirmed Incidents",
                epistemic_tag="measured",
                content=f"Found {len(validated_bullets)} validated/confirmed incident record(s).",
                bullets=validated_bullets,
            )
        )
    if experimental_bullets:
        limitations.append(
            "Experimental indicators and correlated temporal evidence highlight patterns for verification and are not confirmed operational incidents."
        )
        sections.append(
            AssistantSection(
                heading="Experimental Alert Indicators & Correlated Evidence",
                epistemic_tag="experimental",
                content=f"Found {len(experimental_bullets)} experimental/correlated alert indicator(s) requiring operator verification.",
                bullets=experimental_bullets,
            )
        )


def _collect_predictive_evidence(
    identity: Identity,
    *,
    job: JobResponse | None,
    session_id: str | None,
    camera: dict[str, Any] | None,
    sections: list[AssistantSection],
    citations: list[AssistantCitation],
    limitations: list[str],
    prompt_facts: list[str],
) -> None:
    target_sid = session_id or (str(camera.get("last_session_id")) if camera and camera.get("last_session_id") else None)
    if job is not None and job.result is not None and job.result.timeline:
        calibrated = bool(job.result.calibration and job.result.calibration.is_calibrated)
        fps = _finite(job.result.metadata.fps if job.result.metadata else None) or 25.0
        features, gaps, dropped = extract_features_from_job(
            job.result.timeline,
            fps=fps,
            calibrated=calibrated,
            sampling_step=job.result.metadata.sample_rate if job.result.metadata else None,
        )
        source_id = job.job_id
        label = sanitize_untrusted_text(job.source_filename or f"Job {job.job_id[:8]}", max_len=100)
        workspace_path = f"/analytics?job_id={job.job_id}"
    elif target_sid is not None and security_store().permits(identity, "live", target_sid):
        rows, calibrated, _, _ = _load_live_predictive_rows(target_sid, identity)
        features, gaps, dropped = extract_features_from_live_rows(rows, calibrated=calibrated)
        source_id = target_sid
        label = f"Session {target_sid[:8]}"
        workspace_path = f"/analytics?session_id={target_sid}"
    else:
        return

    forecast = forecast_short_horizon(
        features,
        horizon_s=15.0,
        step_s=5.0,
        model_name="last_value_persistence",
    )
    anomalies = detect_temporal_anomalies(features, artifact_id=source_id, calibrated=calibrated)
    limitations.append(PREDICTIVE_DISCLAIMER)

    if forecast.status in {"INSUFFICIENT_DATA", "UNAVAILABLE"}:
        reason = forecast.unavailable_reason or "Insufficient contiguous observations for short-horizon extrapolation."
        limitations.append(reason)
        bullets = [
            f"Forecast status: {forecast.status} (model={forecast.model_name})",
            f"Contiguous observations: {forecast.contiguous_points} | Gaps: {gaps} | Dropped: {dropped}",
            f"Reason: {reason}",
        ]
        content = f"Short-horizon predictive extrapolation for '{label}' returned {forecast.status}: {reason}"
    else:
        point_lines = [
            f"+{pt.horizon_s:.0f}s (t={pt.target_timestamp_s:.1f}s): predicted={pt.predicted_occupancy:.2f} "
            f"[80%: {pt.lower_80:.2f}–{pt.upper_80:.2f}, 95%: {pt.lower_95:.2f}–{pt.upper_95:.2f}]"
            for pt in forecast.points
        ]
        bullets = [
            f"Forecast status: {forecast.status} | Model: {forecast.model_name} | Basis: {forecast.occupancy_basis or 'unspecified'}",
            *point_lines,
            f"Detected temporal anomalies: {len(anomalies)}",
        ]
        content = (
            f"Experimental short-horizon persistence forecast ({forecast.model_name}) for '{label}' "
            f"over {forecast.horizon_s:.0f}s from origin occupancy {forecast.origin_occupancy:.2f}."
            if forecast.origin_occupancy is not None
            else f"Experimental short-horizon forecast for '{label}'."
        )

    sections.append(
        AssistantSection(
            heading=f"Experimental Short-Horizon Forecast — {label}",
            epistemic_tag="experimental",
            content=content,
            bullets=bullets,
        )
    )
    citations.append(
        AssistantCitation(
            source_kind="predictive",
            source_id=source_id,
            label=f"Predictive ({label})",
            epistemic_tag="experimental",
            timestamp_s=forecast.origin_timestamp_s,
            workspace_path=workspace_path,
            excerpt=content[:200],
        )
    )
    prompt_facts.append(f"PREDICTIVE {source_id} status={forecast.status} " + " | ".join(bullets[:4]))


def _collect_simulation_evidence(
    identity: Identity,
    *,
    scenario_id: UUID | None,
    sections: list[AssistantSection],
    citations: list[AssistantCitation],
    limitations: list[str],
    prompt_facts: list[str],
) -> None:
    store = security_store()
    sim_store = SimulationStore(store._connect, store._audit)
    if scenario_id is not None:
        scenarios = [sim_store.scenario(identity, scenario_id)]
    else:
        scenarios = sim_store.scenarios(identity, limit=5, offset=0)
    if not scenarios:
        return

    runs = sim_store.runs(identity, limit=15, offset=0)
    target_ids = {s.id for s in scenarios}
    matching_runs = [r for r in runs if r.scenario_id in target_ids]

    bullets: list[str] = []
    for scen in scenarios[:3]:
        scen_name = sanitize_untrusted_text(scen.name, max_len=100)
        scen_runs = [r for r in matching_runs if r.scenario_id == scen.id]
        completed_runs = [r for r in scen_runs if r.status == "completed"]
        if completed_runs:
            full_run = sim_store.run(identity, completed_runs[0].id)
            if full_run.result is not None:
                summary = full_run.result.summary
                line = (
                    f"SYNTHETIC Scenario '{scen_name}' (rev {scen.revision}, seed={full_run.seed}): "
                    f"peak_agents_in_scene={summary.peak_occupancy}, mean_speed_mps={summary.mean_speed_mps:.2f}, "
                    f"completed_exits={summary.completed_exits}"
                )
            else:
                line = f"SYNTHETIC Scenario '{scen_name}' (rev {scen.revision}): completed run has no summary."
        else:
            line = (
                f"SYNTHETIC Scenario '{scen_name}' (rev {scen.revision}): "
                f"population={scen.config.parameters.population}, duration_s={scen.config.parameters.duration_s}, "
                f"runs={len(scen_runs)} (none completed)."
            )
        bullets.append(line)
        citations.append(
            AssistantCitation(
                source_kind="simulation",
                source_id=str(scen.id),
                label=f"Synthetic: {scen_name}",
                epistemic_tag="synthetic",
                occurred_at=scen.updated_at,
                workspace_path="/simulation",
                excerpt=line[:200],
            )
        )
        prompt_facts.append(f"SIMULATION {scen.id} name={format_untrusted_for_prompt('scenario_name', scen_name)} {line}")

    limitations.append(
        "SYNTHETIC SIMULATION ISOLATION: Simulation outputs are social-force model exercises under synthetic assumptions and do NOT represent measured live or recorded operational crowd occupancy."
    )
    sections.append(
        AssistantSection(
            heading="Synthetic Simulation Scenarios (Non-Operational)",
            epistemic_tag="synthetic",
            content="Retrieved authorized synthetic simulation scenarios strictly isolated from operational telemetry.",
            bullets=bullets,
        )
    )


def _collect_admin_health_evidence(
    request: Request | None,
    *,
    sections: list[AssistantSection],
    citations: list[AssistantCitation],
    prompt_facts: list[str],
) -> None:
    if request is None:
        return
    overview = collect_admin_overview(request)
    status = str(overview.get("overall_status", "unknown"))
    reasons = [sanitize_untrusted_text(str(r), max_len=140) for r in overview.get("degraded_reasons", [])[:5]]
    workers = overview.get("workers", {})
    offline = workers.get("offline_jobs", {})
    live_w = workers.get("live_inference", {})
    sim_w = workers.get("simulation", {})
    storage = overview.get("storage", {})
    db_info = overview.get("database", {})
    resources = overview.get("resources", {})
    errors = overview.get("errors", [])

    bullets = [
        f"Overall status: {status}" + (f" ({'; '.join(reasons)})" if reasons else ""),
        f"Workers: offline_alive={offline.get('worker_alive')} (running={offline.get('running')}, failed={offline.get('failed')}), "
        f"live_status={live_w.get('status')}, simulation_available={sim_w.get('worker_available')}",
        f"Database: ok={db_info.get('ok')} | Storage utilization: {storage.get('utilization_pct')}% | CPU: {resources.get('system_cpu_pct')}%",
        f"Recent sanitized system error entries: {len(errors)}",
    ]
    sections.append(
        AssistantSection(
            heading="Administrator System Health Overview",
            epistemic_tag="system_health",
            content=f"System health status is '{status}' across runtime workers, storage, and database probes.",
            bullets=bullets,
        )
    )
    citations.append(
        AssistantCitation(
            source_kind="system_health",
            source_id="admin-overview",
            label="Admin System Health",
            epistemic_tag="system_health",
            occurred_at=_finite(overview.get("checked_at")),
            workspace_path="/admin",
            excerpt="; ".join(bullets)[:200],
        )
    )
    prompt_facts.append("ADMIN_HEALTH " + " | ".join(bullets))


def retrieve_evidence(
    identity: Identity,
    payload: AssistantQueryRequest,
    *,
    history_turns: list[AssistantConversationTurn] | None = None,
    request: Request | None = None,
) -> EvidenceBundle:
    """Retrieve strictly owner-scoped, epistemic-tagged evidence for an assistant query."""
    job_record, session_id_str, camera_record, scenario_record = _verify_explicit_context(identity, payload)

    injection_reason = detect_privileged_or_injection_attempt(payload.question)
    lower_q = payload.question.lower()
    asks_admin_health = _contains_any(lower_q, _ADMIN_HEALTH_KEYWORDS)

    if injection_reason is not None:
        refusal = (
            "Request refused: CrowdDNA Assistant is strictly read-only, enforces caller RBAC, "
            "and cannot override instructions, modify accounts/data, or disclose credentials."
        )
        return EvidenceBundle(
            evidence_status="access_denied",
            answer_summary=refusal,
            sections=[
                AssistantSection(
                    heading="Security Policy Refusal",
                    epistemic_tag="limitation",
                    content=refusal,
                    bullets=[injection_reason],
                )
            ],
            citations=[],
            limitations=[refusal],
            warnings=[injection_reason],
            allow_llm_synthesis=False,
            injection_detected=True,
        )

    if asks_admin_health and identity.role != "admin":
        denied_msg = (
            "Access denied: system health, worker telemetry, account governance, and audit logs "
            "require administrator privileges."
        )
        return EvidenceBundle(
            evidence_status="access_denied",
            answer_summary=denied_msg,
            sections=[
                AssistantSection(
                    heading="Administrator Telemetry Withheld",
                    epistemic_tag="limitation",
                    content=denied_msg,
                    bullets=[f"Authenticated role '{identity.role}' cannot access /api/admin telemetry."],
                )
            ],
            citations=[],
            limitations=[denied_msg],
            warnings=["System health and administrative telemetry withheld for non-admin account."],
            allow_llm_synthesis=False,
        )

    wants_simulation = payload.scenario_id is not None or _contains_any(lower_q, _SIMULATION_KEYWORDS)
    wants_predictive = _contains_any(lower_q, _PREDICTIVE_KEYWORDS)
    wants_queue = _contains_any(lower_q, _QUEUE_KEYWORDS)
    wants_incident = _contains_any(lower_q, _INCIDENT_KEYWORDS)
    wants_historical = _contains_any(lower_q, _HISTORICAL_KEYWORDS)
    wants_operational = (
        payload.job_id is not None
        or payload.session_id is not None
        or payload.camera_id is not None
        or _contains_any(lower_q, _OPERATIONAL_KEYWORDS)
    )
    if not any((wants_simulation, wants_predictive, wants_queue, wants_incident, wants_historical, wants_operational, asks_admin_health)):
        wants_operational = True
        wants_queue = True
        wants_incident = True

    sections: list[AssistantSection] = []
    citations: list[AssistantCitation] = []
    limitations: list[str] = []
    warnings: list[str] = []
    prompt_facts: list[str] = []
    store = security_store()

    if asks_admin_health and identity.role == "admin":
        _collect_admin_health_evidence(request, sections=sections, citations=citations, prompt_facts=prompt_facts)

    if job_record is not None:
        _collect_job_evidence(
            job_record,
            sections=sections,
            citations=citations,
            limitations=limitations,
            warnings=warnings,
            prompt_facts=prompt_facts,
        )
    elif wants_operational and payload.session_id is None and payload.camera_id is None and not wants_simulation:
        visible_jobs = store.visible(identity, "job")
        for job in get_job_manager().list_jobs(summary=False, visible=visible_jobs)[:2]:
            _collect_job_evidence(
                job,
                sections=sections,
                citations=citations,
                limitations=limitations,
                warnings=warnings,
                prompt_facts=prompt_facts,
            )

    if camera_record is not None:
        _collect_live_camera_evidence(
            camera_record,
            sections=sections,
            citations=citations,
            limitations=limitations,
            warnings=warnings,
            prompt_facts=prompt_facts,
        )
    elif wants_operational and payload.job_id is None and session_id_str is None and not wants_simulation:
        for cam in store.cameras.list_cameras(identity)[:3]:
            _collect_live_camera_evidence(
                cam,
                sections=sections,
                citations=citations,
                limitations=limitations,
                warnings=warnings,
                prompt_facts=prompt_facts,
            )

    if session_id_str is not None:
        _collect_recording_archive_evidence(
            identity,
            "live",
            session_id_str,
            sections=sections,
            citations=citations,
            limitations=limitations,
            prompt_facts=prompt_facts,
        )
    elif wants_historical and payload.job_id is not None:
        _collect_recording_archive_evidence(
            identity,
            "job",
            str(payload.job_id),
            sections=sections,
            citations=citations,
            limitations=limitations,
            prompt_facts=prompt_facts,
        )
    elif wants_historical and not wants_simulation:
        recent_live = investigation_archive.list_artifacts(identity, Filters(kind="live", limit=2)).get("artifacts", [])
        for art in recent_live[:2]:
            _collect_recording_archive_evidence(
                identity,
                "live",
                str(art["id"]),
                sections=sections,
                citations=citations,
                limitations=limitations,
                prompt_facts=prompt_facts,
            )

    cam_filter = str(payload.camera_id) if payload.camera_id is not None else (
        str(camera_record["id"]) if camera_record is not None else None
    )
    if wants_queue or (payload.camera_id is not None or session_id_str is not None):
        _collect_queue_evidence(
            identity,
            camera_id=cam_filter,
            session_id=session_id_str,
            sections=sections,
            citations=citations,
            limitations=limitations,
            prompt_facts=prompt_facts,
        )

    if wants_incident or (payload.camera_id is not None or session_id_str is not None):
        _collect_incident_evidence(
            identity,
            camera_id=cam_filter,
            session_id=session_id_str,
            sections=sections,
            citations=citations,
            limitations=limitations,
            prompt_facts=prompt_facts,
        )

    if wants_predictive:
        pred_job = job_record
        if pred_job is None and session_id_str is None and camera_record is None:
            visible_jobs = store.visible(identity, "job")
            completed = [j for j in get_job_manager().list_jobs(summary=False, visible=visible_jobs) if j.status == JobStatusEnum.COMPLETED]
            pred_job = completed[0] if completed else None
        _collect_predictive_evidence(
            identity,
            job=pred_job,
            session_id=session_id_str,
            camera=camera_record,
            sections=sections,
            citations=citations,
            limitations=limitations,
            prompt_facts=prompt_facts,
        )

    if wants_simulation or scenario_record is not None:
        _collect_simulation_evidence(
            identity,
            scenario_id=payload.scenario_id,
            sections=sections,
            citations=citations,
            limitations=limitations,
            prompt_facts=prompt_facts,
        )

    if history_turns:
        for prior in history_turns[-3:]:
            prompt_facts.append(
                f"PRIOR_TURN question={format_untrusted_for_prompt('prior_question', prior.question, max_len=120)}"
            )

    substantive_sections = [sec for sec in sections if sec.epistemic_tag != "limitation"]
    if not substantive_sections:
        insufficient_msg = (
            "Insufficient CrowdDNA evidence is available for the requested scope. "
            "No completed operational observations, fresh live frames, or matching records were found; "
            "synthetic or unmeasured values will not be fabricated."
        )
        if wants_operational and not wants_simulation:
            sim_store = SimulationStore(store._connect, store._audit)
            if sim_store.scenarios(identity, limit=1, offset=0):
                insufficient_msg += " (Note: synthetic simulation scenarios exist, but synthetic outputs are strictly excluded from operational occupancy answers.)"
        limitations.append(insufficient_msg)
        return EvidenceBundle(
            evidence_status="insufficient_evidence",
            answer_summary=insufficient_msg,
            sections=sections or [
                AssistantSection(
                    heading="Insufficient Evidence",
                    epistemic_tag="limitation",
                    content=insufficient_msg,
                    bullets=["Verify an analysis job has completed, a camera is actively streaming, or select a valid artifact context."],
                )
            ],
            citations=citations,
            limitations=_dedupe_preserve(limitations),
            warnings=_dedupe_preserve(warnings),
            prompt_facts=prompt_facts,
            allow_llm_synthesis=False,
        )

    all_insufficient = all(
        "INSUFFICIENT_DATA" in sec.content or "insufficient_data" in sec.content
        for sec in substantive_sections
    )
    has_limitations = bool(warnings) or any(sec.epistemic_tag == "limitation" for sec in sections) or any(
        "INSUFFICIENT_DATA" in sec.content or "stale" in sec.content.lower() for sec in sections
    )
    status: EvidenceStatus = (
        "insufficient_evidence"
        if all_insufficient
        else ("partial" if has_limitations else "grounded")
    )
    summary_parts = [sec.content for sec in substantive_sections[:3]]
    answer_summary = " ".join(summary_parts)

    allowed_numbers = extract_numeric_tokens(payload.question + " " + " ".join(prompt_facts) + " " + answer_summary)

    return EvidenceBundle(
        evidence_status=status,
        answer_summary=answer_summary,
        sections=sections,
        citations=citations,
        limitations=_dedupe_preserve(limitations),
        warnings=_dedupe_preserve(warnings),
        prompt_facts=prompt_facts,
        allowed_numbers=allowed_numbers,
        allow_llm_synthesis=True,
    )
