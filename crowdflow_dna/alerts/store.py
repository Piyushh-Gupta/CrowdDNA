"""Transactional SQLite store for M9.11 alert rules, unified incidents, audit trail, and notifications."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
import csv
import io
import json
import math
import re
import sqlite3
import statistics
import time
from typing import TYPE_CHECKING, Any, Literal
from uuid import NAMESPACE_URL, uuid4, uuid5

from crowdflow_dna.alerts.schemas import (
    EXPERIMENTAL_ALERT_NOTICE,
    QUEUE_ALERT_NOTICE,
    TERMINAL_INCIDENT_STATUSES,
    AlertAnalyticsSummary,
    AlertRuleCreate,
    AlertRuleUpdate,
    CorrelatedPromotionRequest,
    IncidentAssignRequest,
    IncidentCreateRequest,
    IncidentNoteRequest,
    IncidentTransitionRequest,
    NotificationPreferencesUpdate,
    normalize_alert_text,
)

if TYPE_CHECKING:
    from crowdflow_dna.api.security import Identity

ALERT_SCHEMA_VERSION = 1

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_URL_SECRET_RE = re.compile(r"(?:rtsp|https?)://\S+", re.IGNORECASE)
_SEVERITY_ORDER = {"info": 0, "warning": 1, "critical": 2}
_DEFAULT_ENABLED_CLASSIFICATIONS = [
    "validated_measurement_rule",
    "correlated_temporal_evidence",
    "operator_confirmed_incident",
]

ALERT_SCHEMA = """
CREATE TABLE IF NOT EXISTS alert_rules (
    id TEXT PRIMARY KEY,
    version INTEGER NOT NULL DEFAULT 1,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    scope_kind TEXT NOT NULL,
    camera_id TEXT,
    venue_id TEXT,
    floor_id TEXT,
    event_id TEXT,
    zone_id TEXT,
    zone_name TEXT NOT NULL DEFAULT '',
    metric_kind TEXT NOT NULL,
    operator TEXT NOT NULL,
    threshold_value REAL,
    threshold_states TEXT NOT NULL DEFAULT '[]',
    indicator_id TEXT,
    severity TEXT NOT NULL DEFAULT 'warning',
    persistence_s REAL NOT NULL DEFAULT 2.0,
    hysteresis_delta REAL NOT NULL DEFAULT 1.0,
    cooldown_s REAL NOT NULL DEFAULT 30.0,
    dedup_window_s REAL NOT NULL DEFAULT 60.0,
    requires_calibration INTEGER NOT NULL DEFAULT 0,
    owner_username TEXT NOT NULL REFERENCES users(username),
    created_by TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS alert_rules_owner_idx ON alert_rules(owner_username, updated_at DESC);
CREATE INDEX IF NOT EXISTS alert_rules_enabled_idx ON alert_rules(enabled, scope_kind);
CREATE TABLE IF NOT EXISTS queue_alert_links (
    rule_id TEXT PRIMARY KEY REFERENCES alert_rules(id) ON DELETE CASCADE,
    queue_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alert_incidents (
    id TEXT PRIMARY KEY,
    source_kind TEXT NOT NULL,
    ops_kind TEXT,
    ops_artifact TEXT,
    ops_incident_id TEXT,
    ops_run_id TEXT,
    rule_id TEXT REFERENCES alert_rules(id) ON DELETE SET NULL,
    rule_version INTEGER,
    correlated_group_id TEXT,
    dedup_key TEXT,
    occurrence_count INTEGER NOT NULL DEFAULT 1,
    evidence_classification TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    severity TEXT NOT NULL DEFAULT 'warning',
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    resolution_reason TEXT NOT NULL DEFAULT '',
    owner_username TEXT NOT NULL REFERENCES users(username),
    assigned_to TEXT REFERENCES users(username),
    camera_id TEXT,
    session_id TEXT,
    job_id TEXT,
    venue_id TEXT,
    floor_id TEXT,
    event_id TEXT,
    zone_id TEXT,
    zone_name TEXT,
    geometry_revision INTEGER,
    frame_index INTEGER,
    timestamp_s REAL,
    captured_at REAL,
    calibrated INTEGER,
    metric_kind TEXT,
    metric_value REAL,
    observed_state TEXT,
    evidence_details TEXT NOT NULL DEFAULT '{}',
    acknowledged_at REAL,
    resolved_at REAL,
    first_response_s REAL,
    resolution_s REAL,
    created_by TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_seen_at REAL NOT NULL,
    deleted INTEGER NOT NULL DEFAULT 0,
    UNIQUE(ops_kind, ops_artifact, ops_incident_id)
);
CREATE INDEX IF NOT EXISTS alert_incidents_status_idx ON alert_incidents(deleted, status, severity, created_at DESC);
CREATE INDEX IF NOT EXISTS alert_incidents_owner_idx ON alert_incidents(owner_username, deleted, created_at DESC);
CREATE INDEX IF NOT EXISTS alert_incidents_dedup_idx ON alert_incidents(dedup_key, status, last_seen_at DESC);

CREATE TABLE IF NOT EXISTS incident_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_id TEXT NOT NULL REFERENCES alert_incidents(id) ON DELETE CASCADE,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT,
    note TEXT NOT NULL DEFAULT '',
    metadata TEXT NOT NULL DEFAULT '{}',
    recorded_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS incident_audit_inc_idx ON incident_audit_log(incident_id, recorded_at ASC, id ASC);

CREATE TABLE IF NOT EXISTS notification_preferences (
    username TEXT PRIMARY KEY REFERENCES users(username) ON DELETE CASCADE,
    min_severity TEXT NOT NULL DEFAULT 'warning',
    enabled_classifications TEXT NOT NULL DEFAULT '["validated_measurement_rule","correlated_temporal_evidence","operator_confirmed_incident"]',
    include_experimental INTEGER NOT NULL DEFAULT 0,
    muted_camera_ids TEXT NOT NULL DEFAULT '[]',
    muted_venue_ids TEXT NOT NULL DEFAULT '[]',
    quiet_hours_enabled INTEGER NOT NULL DEFAULT 0,
    desktop_badge_enabled INTEGER NOT NULL DEFAULT 1,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS in_app_notifications (
    id TEXT PRIMARY KEY,
    recipient_username TEXT NOT NULL REFERENCES users(username) ON DELETE CASCADE,
    incident_id TEXT NOT NULL REFERENCES alert_incidents(id) ON DELETE CASCADE,
    severity TEXT NOT NULL,
    evidence_classification TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    read INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    read_at REAL
);
CREATE INDEX IF NOT EXISTS notifications_user_idx ON in_app_notifications(recipient_username, read, created_at DESC);
"""


class AlertConflictError(ValueError):
    """Raised on optimistic version conflicts, duplicate promotions, or invalid transitions."""


class AlertNotFoundError(LookupError):
    """Raised when an alert rule, incident, or notification does not exist or is unauthorized."""


def redact_locators(text: str | None) -> str:
    """Redact stream URLs/credentials and control characters from alert text."""
    if not text:
        return ""
    cleaned = _URL_SECRET_RE.sub("[redacted-source]", str(text))
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", cleaned).strip()


def safe_csv_cell(value: Any) -> str:
    """Protect spreadsheet consumers from formula injection."""
    if value is None:
        return ""
    text = redact_locators(str(value)) if isinstance(value, str) else str(value)
    if text and (text[0] in _FORMULA_PREFIXES or text.lstrip()[:1] in _FORMULA_PREFIXES):
        return "'" + text
    return text


def _write_csv_rows(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(headers)
    for row in rows:
        writer.writerow([safe_csv_cell(cell) for cell in row])
    return buffer.getvalue()


def _quantile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(sorted_vals[lo], 3)
    frac = idx - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 3)


def _map_ops_incident(inc_type: str) -> tuple[str, str]:
    if inc_type in {"Restricted entry", "Restricted presence"}:
        return "critical", "validated_measurement_rule"
    if inc_type == "Capacity exceeded":
        return "warning", "validated_measurement_rule"
    if inc_type in {"Entry", "Exit", "A → B", "B → A"}:
        return "info", "validated_measurement_rule"
    return "info", "validated_measurement_rule"


class AlertStore:
    """Transactional persistent store for alert rules, unified incidents, and notifications."""

    _RULE_COLS = (
        "id, version, name, description, enabled, scope_kind, camera_id, venue_id, floor_id, "
        "event_id, zone_id, zone_name, metric_kind, operator, threshold_value, threshold_states, "
        "indicator_id, severity, persistence_s, hysteresis_delta, cooldown_s, dedup_window_s, "
        "requires_calibration, owner_username, created_by, updated_by, created_at, updated_at, "
        "(SELECT queue_id FROM queue_alert_links WHERE rule_id=alert_rules.id)"
    )
    _INCIDENT_COLS = (
        "id, source_kind, ops_kind, ops_artifact, ops_incident_id, ops_run_id, rule_id, rule_version, "
        "correlated_group_id, dedup_key, occurrence_count, evidence_classification, status, severity, "
        "title, summary, resolution_reason, owner_username, assigned_to, camera_id, session_id, job_id, "
        "venue_id, floor_id, event_id, zone_id, zone_name, geometry_revision, frame_index, timestamp_s, "
        "captured_at, calibrated, metric_kind, metric_value, observed_state, evidence_details, "
        "acknowledged_at, resolved_at, first_response_s, resolution_s, created_by, updated_by, "
        "created_at, updated_at, last_seen_at, deleted"
    )

    def __init__(self, connect: Callable[[], AbstractContextManager[sqlite3.Connection]]) -> None:
        self._connect = connect

    @staticmethod
    def _audit_security(db: sqlite3.Connection, event: str, actor: str | None, target: str | None) -> None:
        db.execute(
            "INSERT INTO audit(recorded_at, actor, event, target) VALUES(?, ?, ?, ?)",
            (int(time.time()), actor, event, target),
        )

    @staticmethod
    def _row_to_rule(row: tuple[Any, ...]) -> dict[str, Any]:
        (
            rid, version, name, desc, enabled, scope_kind, camera_id, venue_id, floor_id, event_id,
            zone_id, zone_name, metric_kind, operator, threshold_value, threshold_states, indicator_id,
            severity, persistence_s, hysteresis_delta, cooldown_s, dedup_window_s, requires_calibration,
            owner_username, created_by, updated_by, created_at, updated_at, queue_id,
        ) = row
        try:
            parsed_states = json.loads(threshold_states) if threshold_states else []
        except ValueError:
            parsed_states = []
        return {
            "id": rid,
            "version": int(version),
            "name": name,
            "description": desc,
            "enabled": bool(enabled),
            "scope_kind": scope_kind,
            "camera_id": camera_id,
            "venue_id": venue_id,
            "floor_id": floor_id,
            "event_id": event_id,
            "zone_id": zone_id,
            "zone_name": zone_name,
            "queue_id": queue_id,
            "metric_kind": metric_kind,
            "operator": operator,
            "threshold_value": threshold_value,
            "threshold_states": parsed_states if isinstance(parsed_states, list) else [],
            "indicator_id": indicator_id,
            "severity": severity,
            "persistence_s": float(persistence_s),
            "hysteresis_delta": float(hysteresis_delta),
            "cooldown_s": float(cooldown_s),
            "dedup_window_s": float(dedup_window_s),
            "requires_calibration": bool(requires_calibration),
            "experimental_notice": (
                QUEUE_ALERT_NOTICE if metric_kind == "queue_occupancy" else EXPERIMENTAL_ALERT_NOTICE
                if metric_kind in {"experimental_indicator", "predictive_anomaly"}
                else None
            ),
            "owner_username": owner_username,
            "created_by": created_by,
            "updated_by": updated_by,
            "created_at": float(created_at),
            "updated_at": float(updated_at),
        }

    @staticmethod
    def _incident_drilldown(row_dict: dict[str, Any]) -> dict[str, str | None]:
        session_id = row_dict.get("session_id")
        job_id = row_dict.get("job_id")
        camera_id = row_dict.get("camera_id")
        venue_id = row_dict.get("venue_id")
        ops_kind = row_dict.get("ops_kind")
        ops_artifact = row_dict.get("ops_artifact")
        ops_inc_id = row_dict.get("ops_incident_id")
        ops_evidence_url: str | None = None
        if ops_kind and ops_artifact and ops_inc_id:
            ops_evidence_url = f"/api/operations/{ops_kind}/{ops_artifact}/incidents/{ops_inc_id}/evidence"
        if session_id:
            monitoring_url = f"/monitoring?session={session_id}"
            analytics_url = f"/analytics?session={session_id}"
            report_url = f"/reports?session={session_id}"
        elif job_id:
            monitoring_url = f"/monitoring?job_id={job_id}"
            analytics_url = f"/analytics?job_id={job_id}"
            report_url = f"/reports?job_id={job_id}"
        else:
            monitoring_url = f"/wall?camera={camera_id}" if camera_id else None
            analytics_url = None
            report_url = None
        return {
            "monitoring_url": monitoring_url,
            "analytics_url": analytics_url,
            "report_url": report_url,
            "wall_url": f"/wall?camera={camera_id}" if camera_id else None,
            "venue_url": f"/venues?venue={venue_id}" if venue_id else None,
            "ops_evidence_url": ops_evidence_url,
        }

    @classmethod
    def _row_to_incident(
        cls,
        row: tuple[Any, ...],
        *,
        camera_name: str | None = None,
        venue_name: str | None = None,
    ) -> dict[str, Any]:
        (
            iid, source_kind, ops_kind, ops_artifact, ops_incident_id, ops_run_id, rule_id, rule_version,
            correlated_group_id, dedup_key, occurrence_count, evidence_classification, status, severity,
            title, summary, resolution_reason, owner_username, assigned_to, camera_id, session_id, job_id,
            venue_id, floor_id, event_id, zone_id, zone_name, geometry_revision, frame_index, timestamp_s,
            captured_at, calibrated, metric_kind, metric_value, observed_state, evidence_details,
            acknowledged_at, resolved_at, first_response_s, resolution_s, created_by, updated_by,
            created_at, updated_at, last_seen_at, _deleted,
        ) = row
        try:
            parsed_details = json.loads(evidence_details) if evidence_details else {}
        except ValueError:
            parsed_details = {}
        payload: dict[str, Any] = {
            "id": iid,
            "source_kind": source_kind,
            "ops_kind": ops_kind,
            "ops_artifact": ops_artifact,
            "ops_incident_id": ops_incident_id,
            "ops_run_id": ops_run_id,
            "rule_id": rule_id,
            "rule_version": rule_version,
            "correlated_group_id": correlated_group_id,
            "dedup_key": dedup_key,
            "occurrence_count": int(occurrence_count),
            "evidence_classification": evidence_classification,
            "status": status,
            "severity": severity,
            "title": redact_locators(title),
            "summary": redact_locators(summary),
            "resolution_reason": redact_locators(resolution_reason),
            "owner_username": owner_username,
            "assigned_to": assigned_to,
            "camera_id": camera_id,
            "camera_name": camera_name,
            "session_id": session_id,
            "job_id": job_id,
            "venue_id": venue_id,
            "venue_name": venue_name,
            "floor_id": floor_id,
            "event_id": event_id,
            "zone_id": zone_id,
            "zone_name": zone_name,
            "geometry_revision": geometry_revision,
            "frame_index": frame_index,
            "timestamp_s": timestamp_s,
            "captured_at": captured_at,
            "calibrated": None if calibrated is None else bool(calibrated),
            "metric_kind": metric_kind,
            "metric_value": metric_value,
            "observed_state": observed_state,
            "evidence_details": parsed_details if isinstance(parsed_details, dict) else {},
            "acknowledged_at": acknowledged_at,
            "resolved_at": resolved_at,
            "first_response_s": first_response_s,
            "resolution_s": resolution_s,
            "created_by": created_by,
            "updated_by": updated_by,
            "created_at": float(created_at),
            "updated_at": float(updated_at),
            "last_seen_at": float(last_seen_at),
            "experimental_notice": (
                QUEUE_ALERT_NOTICE if metric_kind == "queue_occupancy" else EXPERIMENTAL_ALERT_NOTICE
                if evidence_classification == "experimental_indicator"
                else None
            ),
        }
        payload["drilldown"] = cls._incident_drilldown(payload)
        return payload

    def _can_access_scope(
        self,
        db: sqlite3.Connection,
        identity: Identity,
        *,
        camera_id: str | None,
        venue_id: str | None,
        floor_id: str | None,
        event_id: str | None,
        session_id: str | None = None,
        job_id: str | None = None,
    ) -> None:
        is_admin = identity.role == "admin"
        if camera_id is not None:
            cam = db.execute("SELECT owner_username FROM cameras WHERE id=?", (camera_id,)).fetchone()
            if cam is None or (not is_admin and cam[0] != identity.username):
                raise AlertNotFoundError("Camera not found or inaccessible.")
        if venue_id is not None:
            ven = db.execute("SELECT owner_username FROM venues WHERE id=?", (venue_id,)).fetchone()
            if ven is None or (not is_admin and ven[0] != identity.username):
                raise AlertNotFoundError("Venue not found or inaccessible.")
        if floor_id is not None:
            fl = db.execute("SELECT venue_id FROM floors WHERE id=?", (floor_id,)).fetchone()
            if fl is None or (venue_id is not None and fl[0] != venue_id):
                raise AlertNotFoundError("Floor not found in target venue.")
            if not is_admin:
                ven = db.execute("SELECT owner_username FROM venues WHERE id=?", (fl[0],)).fetchone()
                if ven is None or ven[0] != identity.username:
                    raise AlertNotFoundError("Floor inaccessible.")
        if event_id is not None:
            ev = db.execute("SELECT venue_id, owner_username FROM operational_events WHERE id=?", (event_id,)).fetchone()
            if ev is None or (venue_id is not None and ev[0] != venue_id):
                raise AlertNotFoundError("Operational event not found in target venue.")
            if not is_admin and ev[1] != identity.username:
                raise AlertNotFoundError("Operational event inaccessible.")
        if session_id is not None:
            own = db.execute("SELECT username FROM ownership WHERE kind='live' AND artifact=?", (session_id,)).fetchone()
            if own is None or (not is_admin and own[0] != identity.username):
                raise AlertNotFoundError("Live session not found or inaccessible.")
        if job_id is not None:
            own = db.execute("SELECT username FROM ownership WHERE kind='job' AND artifact=?", (job_id,)).fetchone()
            if own is None or (not is_admin and own[0] != identity.username):
                raise AlertNotFoundError("Offline job not found or inaccessible.")

    def list_rules(
        self,
        identity: Identity,
        *,
        camera_id: str | None = None,
        venue_id: str | None = None,
        enabled: bool | None = None,
    ) -> list[dict[str, Any]]:
        """List persistent alert rules visible to the authenticated user."""
        clauses = ["1=1"]
        params: list[Any] = []
        if identity.role != "admin":
            clauses.append("owner_username=?")
            params.append(identity.username)
        if camera_id is not None:
            clauses.append("camera_id=?")
            params.append(camera_id)
        if venue_id is not None:
            clauses.append("venue_id=?")
            params.append(venue_id)
        if enabled is not None:
            clauses.append("enabled=?")
            params.append(1 if enabled else 0)
        with self._connect() as db:
            rows = db.execute(
                f"SELECT {self._RULE_COLS} FROM alert_rules WHERE {' AND '.join(clauses)} "
                "ORDER BY enabled DESC, updated_at DESC",
                params,
            ).fetchall()
        return [self._row_to_rule(row) for row in rows]

    def list_enabled_rules(self) -> list[dict[str, Any]]:
        """Return all enabled rules for backend live-session evaluation."""
        with self._connect() as db:
            rows = db.execute(
                f"SELECT {self._RULE_COLS} FROM alert_rules WHERE enabled=1 ORDER BY updated_at DESC"
            ).fetchall()
        return [self._row_to_rule(row) for row in rows]

    def camera_context(self, camera_id: str | None, session_id: str | None = None) -> tuple[set[str], set[str], set[str]]:
        """Resolve active venue, floor, and operational event IDs linked to a camera or session."""
        venue_ids: set[str] = set()
        floor_ids: set[str] = set()
        event_ids: set[str] = set()
        if not camera_id and not session_id:
            return venue_ids, floor_ids, event_ids
        with self._connect() as db:
            if camera_id:
                for row in db.execute(
                    "SELECT venue_id, floor_id, event_id FROM venue_camera_assignments WHERE camera_id=? AND active=1",
                    (camera_id,),
                ):
                    if row[0]:
                        venue_ids.add(str(row[0]))
                    if row[1]:
                        floor_ids.add(str(row[1]))
                    if row[2]:
                        event_ids.add(str(row[2]))
            if session_id:
                for row in db.execute(
                    "SELECT venue_id, floor_id, event_id FROM operational_event_sessions WHERE session_id=?",
                    (session_id,),
                ):
                    if row[0]:
                        venue_ids.add(str(row[0]))
                    if row[1]:
                        floor_ids.add(str(row[1]))
                    if row[2]:
                        event_ids.add(str(row[2]))
        return venue_ids, floor_ids, event_ids

    def get_rule(self, identity: Identity, rule_id: str) -> dict[str, Any]:
        """Return a single alert rule if owned by the actor or if actor is admin."""
        with self._connect() as db:
            row = db.execute(f"SELECT {self._RULE_COLS} FROM alert_rules WHERE id=?", (rule_id,)).fetchone()
            if row is None:
                raise AlertNotFoundError("Alert rule not found.")
            rule = self._row_to_rule(row)
            if identity.role != "admin" and rule["owner_username"] != identity.username:
                raise AlertNotFoundError("Alert rule not found.")
            return rule

    @staticmethod
    def _queue_rule_owner(
        db: sqlite3.Connection, identity: Identity, queue_id: str, camera_id: str,
    ) -> str:
        row = db.execute(
            """SELECT c.owner_username, q.retired FROM queue_definitions q
               JOIN cameras c ON c.id=q.camera_id WHERE q.id=? AND c.id=?""",
            (queue_id, camera_id),
        ).fetchone()
        if row is None or (identity.role != "admin" and identity.username != row[0]):
            raise AlertNotFoundError("Queue not found on that camera.")
        if row[1]:
            raise AlertConflictError("This queue is retired.")
        return str(row[0])

    def create_rule(self, identity: Identity, payload: AlertRuleCreate) -> dict[str, Any]:
        """Create a validated persistent alert rule within authorized scope."""
        owner = payload.owner_username if (identity.role == "admin" and payload.owner_username) else identity.username
        now = time.time()
        rid = str(uuid4())
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if payload.queue_id is not None:
                owner = self._queue_rule_owner(db, identity, str(payload.queue_id), str(payload.camera_id))
                if payload.owner_username is not None and payload.owner_username != owner:
                    raise AlertConflictError("Queue rules belong to the current camera owner.")
            if not db.execute("SELECT 1 FROM users WHERE username=?", (owner,)).fetchone():
                raise AlertConflictError("Target rule owner account does not exist.")
            self._can_access_scope(
                db,
                identity,
                camera_id=str(payload.camera_id) if payload.camera_id else None,
                venue_id=str(payload.venue_id) if payload.venue_id else None,
                floor_id=str(payload.floor_id) if payload.floor_id else None,
                event_id=str(payload.event_id) if payload.event_id else None,
            )
            db.execute(
                """
                INSERT INTO alert_rules(
                    id, version, name, description, enabled, scope_kind, camera_id, venue_id, floor_id,
                    event_id, zone_id, zone_name, metric_kind, operator, threshold_value, threshold_states,
                    indicator_id, severity, persistence_s, hysteresis_delta, cooldown_s, dedup_window_s,
                    requires_calibration, owner_username, created_by, updated_by, created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    rid, 1, payload.name, payload.description, 1 if payload.enabled else 0, payload.scope_kind,
                    str(payload.camera_id) if payload.camera_id else None,
                    str(payload.venue_id) if payload.venue_id else None,
                    str(payload.floor_id) if payload.floor_id else None,
                    str(payload.event_id) if payload.event_id else None,
                    str(payload.zone_id) if payload.zone_id else None,
                    payload.zone_name,
                    payload.metric_kind,
                    payload.operator,
                    payload.threshold_value,
                    json.dumps(payload.threshold_states),
                    payload.indicator_id,
                    payload.severity,
                    float(payload.persistence_s),
                    float(payload.hysteresis_delta),
                    float(payload.cooldown_s),
                    float(payload.dedup_window_s),
                    1 if payload.requires_calibration else 0,
                    owner,
                    identity.username,
                    identity.username,
                    now,
                    now,
                ),
            )
            if payload.queue_id is not None:
                db.execute("INSERT INTO queue_alert_links(rule_id, queue_id) VALUES (?, ?)", (rid, str(payload.queue_id)))
            self._audit_security(db, "alert_rule_created", identity.username, rid)
            row = db.execute(f"SELECT {self._RULE_COLS} FROM alert_rules WHERE id=?", (rid,)).fetchone()
        assert row is not None
        return self._row_to_rule(row)

    def update_rule(self, identity: Identity, rule_id: str, payload: AlertRuleUpdate) -> dict[str, Any]:
        """Update an existing alert rule with version concurrency and schema validation."""
        now = time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(f"SELECT {self._RULE_COLS} FROM alert_rules WHERE id=?", (rule_id,)).fetchone()
            if row is None:
                raise AlertNotFoundError("Alert rule not found.")
            current = self._row_to_rule(row)
            if identity.role != "admin" and current["owner_username"] != identity.username:
                raise AlertNotFoundError("Alert rule not found.")
            if payload.expected_version is not None and payload.expected_version != current["version"]:
                raise AlertConflictError("Alert rule changed in another view. Reload before saving.")

            metric_kind = current["metric_kind"]
            if metric_kind == "queue_occupancy":
                owner = self._queue_rule_owner(db, identity, current["queue_id"], current["camera_id"])
                if owner != current["owner_username"]:
                    raise AlertNotFoundError("Queue rule belongs to a previous camera owner.")
            operator = payload.operator if payload.operator is not None else current["operator"]
            threshold_value = (
                payload.threshold_value if payload.threshold_value is not None else current["threshold_value"]
            )
            threshold_states = (
                payload.threshold_states if payload.threshold_states is not None else current["threshold_states"]
            )
            if metric_kind == "queue_occupancy" and (
                payload.requires_calibration is True or (threshold_value is not None and threshold_value < 0)
            ):
                raise AlertConflictError("Queue occupancy thresholds must be non-negative tracked-person counts.")
            if metric_kind in {"experimental_indicator", "predictive_anomaly"}:
                if operator != "state_in":
                    raise AlertConflictError("Experimental or predictive indicator rules must use operator 'state_in'.")
                threshold_value = None
            else:
                if operator == "state_in":
                    raise AlertConflictError("Numeric metric rules require a numeric comparison operator.")
                if threshold_value is None or not math.isfinite(float(threshold_value)):
                    raise AlertConflictError("Numeric metric rules require a finite threshold_value.")

            new_version = current["version"] + 1
            db.execute(
                """
                UPDATE alert_rules SET
                    version=?, name=?, description=?, enabled=?, severity=?, operator=?,
                    threshold_value=?, threshold_states=?, persistence_s=?, hysteresis_delta=?,
                    cooldown_s=?, dedup_window_s=?, requires_calibration=?, updated_by=?, updated_at=?
                WHERE id=?
                """,
                (
                    new_version,
                    payload.name if payload.name is not None else current["name"],
                    payload.description if payload.description is not None else current["description"],
                    1 if (payload.enabled if payload.enabled is not None else current["enabled"]) else 0,
                    payload.severity if payload.severity is not None else current["severity"],
                    operator,
                    threshold_value,
                    json.dumps(threshold_states),
                    float(payload.persistence_s if payload.persistence_s is not None else current["persistence_s"]),
                    float(
                        payload.hysteresis_delta
                        if payload.hysteresis_delta is not None
                        else current["hysteresis_delta"]
                    ),
                    float(payload.cooldown_s if payload.cooldown_s is not None else current["cooldown_s"]),
                    float(
                        payload.dedup_window_s if payload.dedup_window_s is not None else current["dedup_window_s"]
                    ),
                    1
                    if (
                        payload.requires_calibration
                        if payload.requires_calibration is not None
                        else current["requires_calibration"]
                    )
                    else 0,
                    identity.username,
                    now,
                    rule_id,
                ),
            )
            self._audit_security(db, "alert_rule_updated", identity.username, rule_id)
            updated = db.execute(f"SELECT {self._RULE_COLS} FROM alert_rules WHERE id=?", (rule_id,)).fetchone()
        assert updated is not None
        return self._row_to_rule(updated)

    def delete_rule(self, identity: Identity, rule_id: str) -> None:
        """Delete an authorized alert rule while preserving historical incidents."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT owner_username FROM alert_rules WHERE id=?", (rule_id,)).fetchone()
            if row is None or (identity.role != "admin" and row[0] != identity.username):
                raise AlertNotFoundError("Alert rule not found.")
            db.execute("DELETE FROM alert_rules WHERE id=?", (rule_id,))
            self._audit_security(db, "alert_rule_deleted", identity.username, rule_id)

    def _get_prefs_locked(self, db: sqlite3.Connection, username: str) -> dict[str, Any]:
        row = db.execute(
            """
            SELECT min_severity, enabled_classifications, include_experimental,
                   muted_camera_ids, muted_venue_ids, quiet_hours_enabled, desktop_badge_enabled, updated_at
            FROM notification_preferences WHERE username=?
            """,
            (username,),
        ).fetchone()
        if row is None:
            return {
                "username": username,
                "min_severity": "warning",
                "enabled_classifications": list(_DEFAULT_ENABLED_CLASSIFICATIONS),
                "include_experimental": False,
                "muted_camera_ids": [],
                "muted_venue_ids": [],
                "quiet_hours_enabled": False,
                "desktop_badge_enabled": True,
                "updated_at": None,
            }
        return {
            "username": username,
            "min_severity": row[0],
            "enabled_classifications": json.loads(row[1]),
            "include_experimental": bool(row[2]),
            "muted_camera_ids": json.loads(row[3]),
            "muted_venue_ids": json.loads(row[4]),
            "quiet_hours_enabled": bool(row[5]),
            "desktop_badge_enabled": bool(row[6]),
            "updated_at": float(row[7]),
        }

    def get_preferences(self, identity: Identity) -> dict[str, Any]:
        """Return notification preferences for the signed-in user."""
        with self._connect() as db:
            return self._get_prefs_locked(db, identity.username)

    def update_preferences(self, identity: Identity, payload: NotificationPreferencesUpdate) -> dict[str, Any]:
        """Persist per-user notification filtering preferences."""
        now = time.time()
        classifications = list(dict.fromkeys(payload.enabled_classifications))
        muted_cams = [str(cid) for cid in payload.muted_camera_ids]
        muted_vens = [str(vid) for vid in payload.muted_venue_ids]
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """
                INSERT INTO notification_preferences(
                    username, min_severity, enabled_classifications, include_experimental,
                    muted_camera_ids, muted_venue_ids, quiet_hours_enabled, desktop_badge_enabled, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?)
                ON CONFLICT(username) DO UPDATE SET
                    min_severity=excluded.min_severity,
                    enabled_classifications=excluded.enabled_classifications,
                    include_experimental=excluded.include_experimental,
                    muted_camera_ids=excluded.muted_camera_ids,
                    muted_venue_ids=excluded.muted_venue_ids,
                    quiet_hours_enabled=excluded.quiet_hours_enabled,
                    desktop_badge_enabled=excluded.desktop_badge_enabled,
                    updated_at=excluded.updated_at
                """,
                (
                    identity.username,
                    payload.min_severity,
                    json.dumps(classifications),
                    1 if payload.include_experimental else 0,
                    json.dumps(muted_cams),
                    json.dumps(muted_vens),
                    1 if payload.quiet_hours_enabled else 0,
                    1 if payload.desktop_badge_enabled else 0,
                    now,
                ),
            )
            self._audit_security(db, "notification_preferences_updated", identity.username, identity.username)
            return self._get_prefs_locked(db, identity.username)

    def _fanout_notifications(self, db: sqlite3.Connection, incident: dict[str, Any]) -> None:
        admins = [r[0] for r in db.execute("SELECT username FROM users WHERE role='admin'")]
        recipients = list(dict.fromkeys([incident["owner_username"], *admins]))
        sev = str(incident["severity"])
        ev_class = str(incident["evidence_classification"])
        cam_id = incident.get("camera_id")
        venue_id = incident.get("venue_id")
        now = time.time()
        for recipient in recipients:
            if not db.execute("SELECT 1 FROM users WHERE username=?", (recipient,)).fetchone():
                continue
            prefs = self._get_prefs_locked(db, recipient)
            if _SEVERITY_ORDER.get(sev, 1) < _SEVERITY_ORDER.get(prefs["min_severity"], 1):
                continue
            if ev_class not in prefs["enabled_classifications"]:
                continue
            if ev_class == "experimental_indicator" and not prefs["include_experimental"]:
                continue
            if cam_id and cam_id in prefs["muted_camera_ids"]:
                continue
            if venue_id and venue_id in prefs["muted_venue_ids"]:
                continue
            if prefs["quiet_hours_enabled"] and sev != "critical":
                continue
            db.execute(
                """
                INSERT INTO in_app_notifications(
                    id, recipient_username, incident_id, severity, evidence_classification,
                    title, summary, read, created_at
                ) VALUES (?,?,?,?,?,?,?,0,?)
                """,
                (
                    str(uuid4()),
                    recipient,
                    incident["id"],
                    sev,
                    ev_class,
                    redact_locators(incident["title"])[:140],
                    redact_locators(incident["summary"])[:320],
                    now,
                ),
            )

    def list_notifications(
        self,
        identity: Identity,
        *,
        unread_only: bool = False,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List authorized in-app notifications scoped strictly to the signed-in user."""
        with self._connect() as db:
            clauses = ["n.recipient_username=?"]
            params: list[Any] = [identity.username]
            if unread_only:
                clauses.append("n.read=0")
            rows = db.execute(
                f"""
                SELECT n.id, n.incident_id, n.severity, n.evidence_classification, n.title,
                       n.summary, n.read, n.created_at, n.read_at, i.status, i.camera_id, i.venue_id
                FROM in_app_notifications n
                JOIN alert_incidents i ON i.id = n.incident_id
                WHERE {' AND '.join(clauses)} AND i.deleted=0
                ORDER BY n.read ASC, n.created_at DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()
            unread_count = int(
                db.execute(
                    """
                    SELECT count(*) FROM in_app_notifications n
                    JOIN alert_incidents i ON i.id = n.incident_id
                    WHERE n.recipient_username=? AND n.read=0 AND i.deleted=0
                    """,
                    (identity.username,),
                ).fetchone()[0]
            )
        items = [
            {
                "id": r[0],
                "incident_id": r[1],
                "severity": r[2],
                "evidence_classification": r[3],
                "title": r[4],
                "summary": r[5],
                "read": bool(r[6]),
                "created_at": float(r[7]),
                "read_at": r[8],
                "incident_status": r[9],
                "camera_id": r[10],
                "venue_id": r[11],
                "experimental_notice": (
                    EXPERIMENTAL_ALERT_NOTICE if r[3] == "experimental_indicator" else None
                ),
            }
            for r in rows
        ]
        return {"unread_count": unread_count, "items": items}

    def mark_notification_read(self, identity: Identity, notification_id: str | None = None) -> int:
        """Mark one notification or all notifications for the current user as read."""
        now = time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if notification_id is not None:
                res = db.execute(
                    "UPDATE in_app_notifications SET read=1, read_at=? WHERE id=? AND recipient_username=? AND read=0",
                    (now, notification_id, identity.username),
                )
                return res.rowcount
            res = db.execute(
                "UPDATE in_app_notifications SET read=1, read_at=? WHERE recipient_username=? AND read=0",
                (now, identity.username),
            )
            return res.rowcount

    def _sync_ops_incidents_locked(self, db: sqlite3.Connection, identity: Identity) -> None:
        is_admin = identity.role == "admin"
        rows = db.execute(
            """
            SELECT i.kind, i.artifact, i.id, i.run_id, r.revision, i.observation,
                   i.created_at, i.note, i.note_author, i.note_at, o.username,
                   (SELECT json_extract(value, '$.name') FROM json_each(g.shapes)
                    WHERE json_extract(value, '$.id') = json_extract(i.observation, '$.shape_id'))
            FROM ops_incidents i
            JOIN ops_runs r USING(kind, artifact, run_id)
            JOIN ops_revisions g USING(kind, artifact, revision)
            JOIN ownership o USING(kind, artifact)
            WHERE i.deleted=0 AND (o.username=? OR ?)
            ORDER BY i.created_at DESC
            LIMIT 400
            """,
            (identity.username, 1 if is_admin else 0),
        ).fetchall()
        for row in rows:
            (
                kind, artifact, ops_inc_id, run_id, revision, obs_json, created_at,
                ops_note, ops_note_author, ops_note_at, owner_username, shape_name,
            ) = row
            try:
                obs = json.loads(obs_json)
            except ValueError:
                obs = {}
            inc_type = str(obs.get("type") or "Operational event")
            sev, ev_class = _map_ops_incident(inc_type)
            zone_id = str(obs.get("shape_id")) if obs.get("shape_id") else None
            zone_label = str(shape_name or "Geometry zone")
            title = f"{inc_type}: {zone_label}"
            summary = f"{kind.capitalize()} observation in {zone_label} at frame {obs.get('frame', '—')}."
            stable_id = str(uuid5(NAMESPACE_URL, f"crowddna:ops-incident:{kind}:{artifact}:{ops_inc_id}"))
            camera_id: str | None = None
            venue_id: str | None = None
            floor_id: str | None = None
            event_id: str | None = None
            if kind == "live":
                cam_row = db.execute(
                    "SELECT camera_id FROM camera_session_history WHERE session_id=?", (artifact,)
                ).fetchone()
                if cam_row and cam_row[0]:
                    camera_id = str(cam_row[0])
                    assign_row = db.execute(
                        "SELECT venue_id, floor_id, event_id FROM venue_camera_assignments "
                        "WHERE camera_id=? AND active=1 ORDER BY assigned_at DESC LIMIT 1",
                        (camera_id,),
                    ).fetchone()
                    if assign_row:
                        venue_id, floor_id, event_id = assign_row[0], assign_row[1], assign_row[2]
                ev_row = db.execute(
                    "SELECT venue_id, floor_id, event_id FROM operational_event_sessions "
                    "WHERE session_id=? ORDER BY bound_at DESC LIMIT 1",
                    (artifact,),
                ).fetchone()
                if ev_row:
                    venue_id = venue_id or ev_row[0]
                    floor_id = floor_id or ev_row[1]
                    event_id = event_id or ev_row[2]

            existing = db.execute(
                "SELECT id, summary FROM alert_incidents WHERE ops_kind=? AND ops_artifact=? AND ops_incident_id=?",
                (kind, artifact, ops_inc_id),
            ).fetchone()
            obs_details = {
                "ops_type": inc_type,
                "track": obs.get("track"),
                "epoch": obs.get("epoch"),
                "note": ops_note or "",
                "note_author": ops_note_author,
                "note_at": ops_note_at,
            }
            if existing is None:
                db.execute(
                    """
                    INSERT INTO alert_incidents(
                        id, source_kind, ops_kind, ops_artifact, ops_incident_id, ops_run_id,
                        evidence_classification, status, severity, title, summary, owner_username,
                        camera_id, session_id, job_id, venue_id, floor_id, event_id, zone_id, zone_name,
                        geometry_revision, frame_index, timestamp_s, captured_at, evidence_details,
                        created_by, updated_by, created_at, updated_at, last_seen_at, deleted
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)
                    """,
                    (
                        stable_id, "ops_geometry", kind, artifact, ops_inc_id, run_id,
                        ev_class, "open", sev, title[:140], summary[:400], owner_username,
                        camera_id, artifact if kind == "live" else None, artifact if kind == "job" else None,
                        venue_id, floor_id, event_id, zone_id, zone_label[:64], revision,
                        obs.get("frame"), obs.get("time"), float(created_at), json.dumps(obs_details),
                        owner_username, owner_username, float(created_at), float(ops_note_at or created_at),
                        float(created_at),
                    ),
                )
            elif ops_note:
                db.execute(
                    "UPDATE alert_incidents SET evidence_details=? WHERE id=?",
                    (json.dumps(obs_details), existing[0]),
                )

    def _hydrate_names(self, db: sqlite3.Connection, rows: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
        cam_names = {
            r[0]: r[1] for r in db.execute("SELECT id, display_name FROM cameras")
        }
        venue_names = {
            r[0]: r[1] for r in db.execute("SELECT id, name FROM venues")
        }
        return [
            self._row_to_incident(
                row,
                camera_name=cam_names.get(row[19]) if row[19] else None,
                venue_name=venue_names.get(row[22]) if row[22] else None,
            )
            for row in rows
        ]

    def record_triggered_alert(self, trigger: dict[str, Any], *, owner_username: str) -> dict[str, Any]:
        """Persist or deduplicate a triggered alert rule event and fan out authorized notifications."""
        now = time.time()
        captured_at = float(trigger.get("captured_at") or now)
        dedup_key = str(trigger["dedup_key"])
        dedup_window_s = float(trigger.get("dedup_window_s", 60.0))
        title = normalize_alert_text(f"{trigger['rule_name']}", max_length=140)
        metric_kind = str(trigger["metric_kind"])
        if metric_kind == "experimental_indicator":
            summary = normalize_alert_text(
                f"Experimental indicator {trigger.get('observed_state')} triggered rule '{trigger['rule_name']}'.",
                max_length=400,
            )
        else:
            summary = normalize_alert_text(
                f"{metric_kind}={trigger.get('metric_value')} ({trigger.get('operator')} {trigger.get('threshold_value')}).",
                max_length=400,
            )

        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                f"""
                SELECT {self._INCIDENT_COLS} FROM alert_incidents
                WHERE deleted=0 AND dedup_key=? AND status NOT IN ('resolved', 'dismissed')
                  AND last_seen_at >= ?
                ORDER BY last_seen_at DESC LIMIT 1
                """,
                (dedup_key, captured_at - dedup_window_s),
            ).fetchone()
            if existing is not None:
                inc_id = existing[0]
                new_occ = int(existing[10]) + 1
                db.execute(
                    """
                    UPDATE alert_incidents SET
                        occurrence_count=?, metric_value=?, observed_state=?,
                        frame_index=?, timestamp_s=?, captured_at=?, last_seen_at=?, updated_at=?
                    WHERE id=?
                    """,
                    (
                        new_occ, trigger.get("metric_value"), trigger.get("observed_state"),
                        trigger.get("frame_index"), trigger.get("timestamp_s"), captured_at,
                        max(float(existing[44]), captured_at), now, inc_id,
                    ),
                )
                db.execute(
                    """
                    INSERT INTO incident_audit_log(incident_id, action, actor, note, metadata, recorded_at)
                    VALUES (?,?,?,?,?,?)
                    """,
                    (
                        inc_id, "deduplicated_occurrence", "system",
                        f"Matched active rule dedup window (occurrence #{new_occ}).",
                        json.dumps({"metric_value": trigger.get("metric_value"), "observed_state": trigger.get("observed_state")}),
                        now,
                    ),
                )
                updated_row = db.execute(f"SELECT {self._INCIDENT_COLS} FROM alert_incidents WHERE id=?", (inc_id,)).fetchone()
                assert updated_row is not None
                return self._hydrate_names(db, [updated_row])[0]

            inc_id = str(uuid4())
            details = {
                **(trigger.get("details") or {}),
                "operator": trigger.get("operator"),
                "threshold_value": trigger.get("threshold_value"),
                "threshold_states": trigger.get("threshold_states") or [],
            }
            db.execute(
                """
                INSERT INTO alert_incidents(
                    id, source_kind, rule_id, rule_version, dedup_key, occurrence_count,
                    evidence_classification, status, severity, title, summary, owner_username,
                    camera_id, session_id, venue_id, floor_id, event_id, zone_id, zone_name,
                    geometry_revision, frame_index, timestamp_s, captured_at, calibrated,
                    metric_kind, metric_value, observed_state, evidence_details,
                    created_by, updated_by, created_at, updated_at, last_seen_at, deleted
                ) VALUES (?,?,?,?,?,1,?,'open',?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)
                """,
                (
                    inc_id, "rule_trigger", trigger["rule_id"], trigger.get("rule_version"), dedup_key,
                    trigger["evidence_classification"], trigger["severity"], title, summary, owner_username,
                    trigger.get("camera_id"), trigger.get("session_id"), trigger.get("venue_id"),
                    trigger.get("floor_id"), trigger.get("event_id"), trigger.get("zone_id"),
                    trigger.get("zone_name"), trigger.get("geometry_revision"), trigger.get("frame_index"),
                    trigger.get("timestamp_s"), captured_at,
                    1 if trigger.get("calibrated") else 0, metric_kind, trigger.get("metric_value"),
                    trigger.get("observed_state"), json.dumps(details),
                    "system", "system", now, now, captured_at,
                ),
            )
            db.execute(
                """
                INSERT INTO incident_audit_log(incident_id, action, actor, to_status, note, metadata, recorded_at)
                VALUES (?,?,?,?,?,?,?)
                """,
                (inc_id, "triggered", "system", "open", summary, json.dumps(details), now),
            )
            created_row = db.execute(f"SELECT {self._INCIDENT_COLS} FROM alert_incidents WHERE id=?", (inc_id,)).fetchone()
            assert created_row is not None
            hydrated = self._hydrate_names(db, [created_row])[0]
            self._fanout_notifications(db, hydrated)
            return hydrated

    def list_incidents(
        self,
        identity: Identity,
        *,
        status: list[str] | None = None,
        severity: list[str] | None = None,
        classification: list[str] | None = None,
        camera_id: str | None = None,
        venue_id: str | None = None,
        session_id: str | None = None,
        search: str | None = None,
        sort: Literal["newest", "oldest", "severity", "occurrences"] = "newest",
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List unified visible incidents (rule alerts, manual, correlated, and ops_incidents)."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._sync_ops_incidents_locked(db, identity)
            clauses = ["deleted=0"]
            params: list[Any] = []
            if identity.role != "admin":
                clauses.append("(owner_username=? OR assigned_to=?)")
                params.extend([identity.username, identity.username])
            if status:
                placeholders = ",".join("?" for _ in status)
                clauses.append(f"status IN ({placeholders})")
                params.extend(status)
            if severity:
                placeholders = ",".join("?" for _ in severity)
                clauses.append(f"severity IN ({placeholders})")
                params.extend(severity)
            if classification:
                placeholders = ",".join("?" for _ in classification)
                clauses.append(f"evidence_classification IN ({placeholders})")
                params.extend(classification)
            if camera_id:
                clauses.append("camera_id=?")
                params.append(camera_id)
            if venue_id:
                clauses.append("venue_id=?")
                params.append(venue_id)
            if session_id:
                clauses.append("session_id=?")
                params.append(session_id)
            if search and search.strip():
                needle = f"%{search.strip().lower()}%"
                clauses.append("(lower(title) LIKE ? OR lower(summary) LIKE ? OR lower(coalesce(zone_name,'')) LIKE ?)")
                params.extend([needle, needle, needle])

            where_sql = " AND ".join(clauses)
            total = int(
                db.execute(f"SELECT count(*) FROM alert_incidents WHERE {where_sql}", params).fetchone()[0]
            )
            order_sql = {
                "newest": "created_at DESC, id DESC",
                "oldest": "created_at ASC, id ASC",
                "severity": "CASE severity WHEN 'critical' THEN 0 WHEN 'warning' THEN 1 ELSE 2 END ASC, created_at DESC",
                "occurrences": "occurrence_count DESC, last_seen_at DESC",
            }.get(sort, "created_at DESC, id DESC")
            rows = db.execute(
                f"SELECT {self._INCIDENT_COLS} FROM alert_incidents WHERE {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
            items = self._hydrate_names(db, rows)
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "disclosures": [
                EXPERIMENTAL_ALERT_NOTICE,
                "Correlated temporal evidence highlights concurrent camera events for operator verification and does not confirm a shared incident or cross-camera identity.",
            ],
            "items": items,
        }

    def _load_visible_incident(self, db: sqlite3.Connection, identity: Identity, incident_id: str) -> tuple[Any, ...]:
        row = db.execute(
            f"SELECT {self._INCIDENT_COLS} FROM alert_incidents WHERE id=? AND deleted=0", (incident_id,)
        ).fetchone()
        if row is None:
            raise AlertNotFoundError("Incident not found.")
        owner_username, assigned_to = row[17], row[18]
        if identity.role != "admin" and owner_username != identity.username and assigned_to != identity.username:
            raise AlertNotFoundError("Incident not found.")
        return row

    def get_incident(self, identity: Identity, incident_id: str) -> dict[str, Any]:
        """Retrieve a single incident with full evidence drill-down and audit history."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._sync_ops_incidents_locked(db, identity)
            row = self._load_visible_incident(db, identity, incident_id)
            item = self._hydrate_names(db, [row])[0]
            trail = db.execute(
                """
                SELECT id, action, actor, from_status, to_status, note, metadata, recorded_at
                FROM incident_audit_log WHERE incident_id=? ORDER BY recorded_at ASC, id ASC
                """,
                (incident_id,),
            ).fetchall()
            item["audit_trail"] = [
                {
                    "id": r[0],
                    "action": r[1],
                    "actor": r[2],
                    "from_status": r[3],
                    "to_status": r[4],
                    "note": redact_locators(r[5]),
                    "metadata": json.loads(r[6]) if r[6] else {},
                    "recorded_at": float(r[7]),
                }
                for r in trail
            ]
        return item

    def create_manual_incident(self, identity: Identity, payload: IncidentCreateRequest) -> dict[str, Any]:
        """Create an operator-confirmed incident with explicit provenance and audit logging."""
        now = time.time()
        inc_id = str(uuid4())
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._can_access_scope(
                db,
                identity,
                camera_id=str(payload.camera_id) if payload.camera_id else None,
                venue_id=str(payload.venue_id) if payload.venue_id else None,
                floor_id=str(payload.floor_id) if payload.floor_id else None,
                event_id=str(payload.event_id) if payload.event_id else None,
                session_id=str(payload.session_id) if payload.session_id else None,
                job_id=str(payload.job_id) if payload.job_id else None,
            )
            details = {"operator_note": redact_locators(payload.note)}
            db.execute(
                """
                INSERT INTO alert_incidents(
                    id, source_kind, evidence_classification, status, severity, title, summary,
                    owner_username, camera_id, session_id, job_id, venue_id, floor_id, event_id,
                    zone_id, geometry_revision, frame_index, timestamp_s, captured_at, evidence_details,
                    created_by, updated_by, created_at, updated_at, last_seen_at, deleted
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)
                """,
                (
                    inc_id, "manual", "operator_confirmed_incident", "open", payload.severity,
                    redact_locators(payload.title), redact_locators(payload.description),
                    identity.username,
                    str(payload.camera_id) if payload.camera_id else None,
                    str(payload.session_id) if payload.session_id else None,
                    str(payload.job_id) if payload.job_id else None,
                    str(payload.venue_id) if payload.venue_id else None,
                    str(payload.floor_id) if payload.floor_id else None,
                    str(payload.event_id) if payload.event_id else None,
                    str(payload.zone_id) if payload.zone_id else None,
                    payload.geometry_revision,
                    payload.frame_index,
                    payload.timestamp_s,
                    now,
                    json.dumps(details),
                    identity.username,
                    identity.username,
                    now,
                    now,
                    now,
                ),
            )
            db.execute(
                """
                INSERT INTO incident_audit_log(incident_id, action, actor, to_status, note, recorded_at)
                VALUES (?,?,?,?,?,?)
                """,
                (
                    inc_id,
                    "created_manual_incident",
                    identity.username,
                    "open",
                    redact_locators(payload.note or payload.description),
                    now,
                ),
            )
            self._audit_security(db, "alert_incident_created", identity.username, inc_id)
            row = db.execute(f"SELECT {self._INCIDENT_COLS} FROM alert_incidents WHERE id=?", (inc_id,)).fetchone()
            assert row is not None
            hydrated = self._hydrate_names(db, [row])[0]
            self._fanout_notifications(db, hydrated)
        return self.get_incident(identity, inc_id)

    def promote_correlated_group(self, identity: Identity, payload: CorrelatedPromotionRequest) -> dict[str, Any]:
        """Promote an M9.9D correlated temporal group into an investigated alert incident."""
        now = time.time()
        inc_id = str(uuid4())
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT id FROM alert_incidents WHERE deleted=0 AND correlated_group_id=? AND status NOT IN ('dismissed')",
                (payload.correlated_group_id,),
            ).fetchone()
            if existing is not None:
                raise AlertConflictError("This correlated temporal group has already been promoted.")
            cam_ids = [str(cid) for cid in payload.camera_ids]
            for cid in cam_ids:
                self._can_access_scope(db, identity, camera_id=cid, venue_id=None, floor_id=None, event_id=None)
            self._can_access_scope(
                db,
                identity,
                camera_id=None,
                venue_id=str(payload.venue_id) if payload.venue_id else None,
                floor_id=str(payload.floor_id) if payload.floor_id else None,
                event_id=str(payload.event_id) if payload.event_id else None,
            )
            details = {
                "correlated_group_id": payload.correlated_group_id,
                "camera_ids": cam_ids,
                "provenance_note": "Promoted from M9.9D temporal correlation; requires human verification.",
            }
            summary = redact_locators(
                payload.summary
                or f"Correlated temporal group {payload.correlated_group_id} across {len(cam_ids) or 1} camera(s)."
            )
            db.execute(
                """
                INSERT INTO alert_incidents(
                    id, source_kind, correlated_group_id, evidence_classification, status, severity,
                    title, summary, owner_username, camera_id, venue_id, floor_id, event_id,
                    evidence_details, created_by, updated_by, created_at, updated_at, last_seen_at, deleted
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)
                """,
                (
                    inc_id,
                    "correlated_promotion",
                    payload.correlated_group_id,
                    "correlated_temporal_evidence",
                    "open",
                    payload.severity,
                    redact_locators(payload.title),
                    summary,
                    identity.username,
                    cam_ids[0] if cam_ids else None,
                    str(payload.venue_id) if payload.venue_id else None,
                    str(payload.floor_id) if payload.floor_id else None,
                    str(payload.event_id) if payload.event_id else None,
                    json.dumps(details),
                    identity.username,
                    identity.username,
                    now,
                    now,
                    now,
                ),
            )
            db.execute(
                """
                INSERT INTO incident_audit_log(incident_id, action, actor, to_status, note, metadata, recorded_at)
                VALUES (?,?,?,?,?,?,?)
                """,
                (
                    inc_id,
                    "promoted_correlated_group",
                    identity.username,
                    "open",
                    redact_locators(payload.note or summary),
                    json.dumps(details),
                    now,
                ),
            )
            self._audit_security(db, "alert_correlation_promoted", identity.username, inc_id)
            row = db.execute(f"SELECT {self._INCIDENT_COLS} FROM alert_incidents WHERE id=?", (inc_id,)).fetchone()
            assert row is not None
            hydrated = self._hydrate_names(db, [row])[0]
            self._fanout_notifications(db, hydrated)
        return self.get_incident(identity, inc_id)

    def transition_incident(
        self,
        identity: Identity,
        incident_id: str,
        payload: IncidentTransitionRequest,
    ) -> dict[str, Any]:
        """Transition an incident through open -> acknowledged -> investigating -> resolved/dismissed."""
        now = time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._sync_ops_incidents_locked(db, identity)
            row = self._load_visible_incident(db, identity, incident_id)
            current_status = str(row[12])
            target_status = str(payload.target_status)
            if current_status == target_status:
                raise AlertConflictError(f"Incident is already '{target_status}'.")
            if current_status in TERMINAL_INCIDENT_STATUSES and target_status != "open":
                raise AlertConflictError("Terminal incidents must be reopened to 'open' before further lifecycle transitions.")

            created_at = float(row[42])
            ack_at = row[36]
            res_at = row[37]
            first_resp = row[38]
            res_dur = row[39]
            reason = str(row[16] or "")

            if target_status in {"acknowledged", "investigating"}:
                if ack_at is None:
                    ack_at = now
                    first_resp = round(max(0.0, now - created_at), 3)
            elif target_status in TERMINAL_INCIDENT_STATUSES:
                if ack_at is None:
                    ack_at = now
                    first_resp = round(max(0.0, now - created_at), 3)
                res_at = now
                res_dur = round(max(0.0, now - created_at), 3)
                reason = redact_locators(payload.resolution_reason)
            elif target_status == "open":
                res_at = None
                res_dur = None

            db.execute(
                """
                UPDATE alert_incidents SET
                    status=?, resolution_reason=?, acknowledged_at=?, resolved_at=?,
                    first_response_s=?, resolution_s=?, updated_by=?, updated_at=?
                WHERE id=?
                """,
                (target_status, reason, ack_at, res_at, first_resp, res_dur, identity.username, now, incident_id),
            )
            db.execute(
                """
                INSERT INTO incident_audit_log(incident_id, action, actor, from_status, to_status, note, recorded_at)
                VALUES (?,?,?,?,?,?,?)
                """,
                (
                    incident_id,
                    "status_transition",
                    identity.username,
                    current_status,
                    target_status,
                    redact_locators(payload.note or payload.resolution_reason),
                    now,
                ),
            )
            self._audit_security(db, f"alert_incident_{target_status}", identity.username, incident_id)
        return self.get_incident(identity, incident_id)

    def assign_incident(self, identity: Identity, incident_id: str, payload: IncidentAssignRequest) -> dict[str, Any]:
        """Assign or unassign an authorized incident to an existing local user account."""
        now = time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._sync_ops_incidents_locked(db, identity)
            _ = self._load_visible_incident(db, identity, incident_id)
            if payload.assigned_to is not None:
                user_exists = db.execute("SELECT 1 FROM users WHERE username=?", (payload.assigned_to,)).fetchone()
                if not user_exists:
                    raise AlertNotFoundError("Assignee account does not exist.")
            db.execute(
                "UPDATE alert_incidents SET assigned_to=?, updated_by=?, updated_at=? WHERE id=?",
                (payload.assigned_to, identity.username, now, incident_id),
            )
            db.execute(
                """
                INSERT INTO incident_audit_log(incident_id, action, actor, note, metadata, recorded_at)
                VALUES (?,?,?,?,?,?)
                """,
                (
                    incident_id,
                    "assigned",
                    identity.username,
                    redact_locators(payload.note or f"Assigned to {payload.assigned_to or 'unassigned'}."),
                    json.dumps({"assigned_to": payload.assigned_to}),
                    now,
                ),
            )
            self._audit_security(db, "alert_incident_assigned", identity.username, incident_id)
        return self.get_incident(identity, incident_id)

    def add_note(self, identity: Identity, incident_id: str, payload: IncidentNoteRequest) -> dict[str, Any]:
        """Append an investigation note to incident audit history and sync back to ops_incidents when linked."""
        now = time.time()
        clean_note = redact_locators(payload.note)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._sync_ops_incidents_locked(db, identity)
            row = self._load_visible_incident(db, identity, incident_id)
            ops_kind, ops_artifact, ops_inc_id = row[2], row[3], row[4]
            db.execute(
                "UPDATE alert_incidents SET updated_by=?, updated_at=? WHERE id=?",
                (identity.username, now, incident_id),
            )
            if ops_kind and ops_artifact and ops_inc_id:
                db.execute(
                    "UPDATE ops_incidents SET note=?, note_author=?, note_at=? "
                    "WHERE kind=? AND artifact=? AND id=? AND deleted=0",
                    (clean_note, identity.username, now, ops_kind, ops_artifact, ops_inc_id),
                )
            db.execute(
                """
                INSERT INTO incident_audit_log(incident_id, action, actor, note, recorded_at)
                VALUES (?,?,?,?,?)
                """,
                (incident_id, "note_added", identity.username, clean_note, now),
            )
            self._audit_security(db, "alert_incident_note", identity.username, incident_id)
        return self.get_incident(identity, incident_id)

    def analytics(
        self,
        identity: Identity,
        *,
        camera_id: str | None = None,
        venue_id: str | None = None,
    ) -> AlertAnalyticsSummary:
        """Compute authorized incident counts and logged response-time statistics without fabricated zeros."""
        listed = self.list_incidents(identity, camera_id=camera_id, venue_id=venue_id, limit=1000, offset=0)
        items = listed["items"]
        status_counts = Counter(item["status"] for item in items)
        sev_counts = Counter(item["severity"] for item in items)
        class_counts = Counter(item["evidence_classification"] for item in items)

        ack_vals = sorted(
            float(item["first_response_s"])
            for item in items
            if item.get("first_response_s") is not None and math.isfinite(float(item["first_response_s"]))
        )
        res_vals = sorted(
            float(item["resolution_s"])
            for item in items
            if item.get("resolution_s") is not None and math.isfinite(float(item["resolution_s"]))
        )
        return AlertAnalyticsSummary(
            total_incidents=len(items),
            open_count=status_counts.get("open", 0),
            acknowledged_count=status_counts.get("acknowledged", 0),
            investigating_count=status_counts.get("investigating", 0),
            resolved_count=status_counts.get("resolved", 0),
            dismissed_count=status_counts.get("dismissed", 0),
            by_severity={"critical": sev_counts.get("critical", 0), "warning": sev_counts.get("warning", 0), "info": sev_counts.get("info", 0)},
            by_classification=dict(class_counts),
            response_sample_count=len(ack_vals),
            resolved_sample_count=len(res_vals),
            mean_ack_s=round(statistics.fmean(ack_vals), 3) if ack_vals else None,
            median_ack_s=round(statistics.median(ack_vals), 3) if ack_vals else None,
            p95_ack_s=_quantile(ack_vals, 0.95),
            mean_resolve_s=round(statistics.fmean(res_vals), 3) if res_vals else None,
            median_resolve_s=round(statistics.median(res_vals), 3) if res_vals else None,
            disclosures=[
                EXPERIMENTAL_ALERT_NOTICE,
                "Response-time metrics reflect logged workflow timestamps and omit incidents without recorded acknowledgement or resolution.",
            ],
        )

    def export_incidents(
        self,
        identity: Identity,
        *,
        export_format: Literal["csv", "json"] = "csv",
        status: list[str] | None = None,
        severity: list[str] | None = None,
        classification: list[str] | None = None,
        camera_id: str | None = None,
        venue_id: str | None = None,
        search: str | None = None,
    ) -> tuple[str, str]:
        """Export authorized incidents in CSV or JSON with locator redaction, formula defense, and audit logging."""
        listed = self.list_incidents(
            identity,
            status=status,
            severity=severity,
            classification=classification,
            camera_id=camera_id,
            venue_id=venue_id,
            search=search,
            limit=1000,
            offset=0,
        )
        with self._connect() as db:
            self._audit_security(db, "alert_incidents_exported", identity.username, export_format)
        if export_format == "json":
            return (
                json.dumps(
                    {
                        "exported_at": time.time(),
                        "total": len(listed["items"]),
                        "disclosures": listed["disclosures"],
                        "items": listed["items"],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                "application/json; charset=utf-8",
            )

        headers = [
            "id",
            "status",
            "severity",
            "evidence_classification",
            "source_kind",
            "title",
            "summary",
            "camera_id",
            "camera_name",
            "venue_id",
            "venue_name",
            "zone_name",
            "geometry_revision",
            "occurrence_count",
            "assigned_to",
            "resolution_reason",
            "first_response_s",
            "resolution_s",
            "created_at",
            "last_seen_at",
        ]
        rows = [
            [
                item["id"],
                item["status"],
                item["severity"],
                item["evidence_classification"],
                item["source_kind"],
                item["title"],
                item["summary"],
                item["camera_id"],
                item["camera_name"],
                item["venue_id"],
                item["venue_name"],
                item["zone_name"],
                item["geometry_revision"],
                item["occurrence_count"],
                item["assigned_to"],
                item["resolution_reason"],
                item["first_response_s"],
                item["resolution_s"],
                item["created_at"],
                item["last_seen_at"],
            ]
            for item in listed["items"]
        ]
        return _write_csv_rows(headers, rows), "text/csv; charset=utf-8"
