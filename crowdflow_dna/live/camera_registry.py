"""Persistent, versioned SQLite camera registry and validated configuration contracts."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from crowdflow_dna.live.schemas import GroundControl, SessionConfig

if TYPE_CHECKING:
    from crowdflow_dna.api.security import Identity

CAMERA_REGISTRY_SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS registry_schema_versions (
    component TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS cameras (
    id TEXT PRIMARY KEY,
    version INTEGER NOT NULL DEFAULT 1,
    display_name TEXT NOT NULL,
    source_id TEXT NOT NULL,
    source_kind TEXT NOT NULL DEFAULT 'unknown',
    location TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '[]',
    description TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    config TEXT NOT NULL,
    owner_username TEXT NOT NULL REFERENCES users(username),
    created_by TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_session_id TEXT,
    last_observed_at REAL,
    last_error TEXT,
    last_test_at REAL,
    last_test_ok INTEGER,
    last_test_summary TEXT,
    last_test_latency_ms REAL
);
CREATE INDEX IF NOT EXISTS cameras_owner_idx ON cameras(owner_username, updated_at DESC);
CREATE TABLE IF NOT EXISTS camera_session_history (
    session_id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    owner_username TEXT NOT NULL REFERENCES users(username),
    started_at REAL NOT NULL,
    ended_at REAL,
    last_observed_at REAL,
    final_state TEXT NOT NULL,
    timestamp_origin TEXT NOT NULL DEFAULT 'frame_receipt',
    source_fps REAL,
    configured_interval INTEGER NOT NULL DEFAULT 3,
    stale_after_s REAL NOT NULL DEFAULT 1.0,
    gap_reset_s REAL NOT NULL DEFAULT 2.0,
    recording_enabled INTEGER NOT NULL DEFAULT 0,
    captured_frames INTEGER NOT NULL DEFAULT 0,
    analyzed_frames INTEGER NOT NULL DEFAULT 0,
    dropped_frames INTEGER NOT NULL DEFAULT 0,
    overwritten_before_analysis INTEGER NOT NULL DEFAULT 0,
    expired_before_analysis INTEGER NOT NULL DEFAULT 0,
    fresh_observations INTEGER,
    total_observations INTEGER,
    reconnect_count INTEGER NOT NULL DEFAULT 0,
    gap_count INTEGER NOT NULL DEFAULT 0,
    max_gap_s REAL,
    last_error TEXT,
    events_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS camera_session_history_camera_idx
    ON camera_session_history(camera_id, started_at DESC);
CREATE INDEX IF NOT EXISTS camera_session_history_owner_idx
    ON camera_session_history(owner_username, started_at DESC);
"""


class CameraConflictError(ValueError):
    """Raised on version mismatch or conflicting changes to an active camera."""


def _normalize_text(value: str) -> str:
    if any(ord(ch) < 32 and ch not in "\t " for ch in value):
        raise ValueError("Text fields cannot contain control characters.")
    return value.strip()


def _normalize_tags(raw: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw:
        tag = _normalize_text(item)
        if not tag:
            continue
        if len(tag) > 40:
            raise ValueError("Tags must be 40 characters or shorter.")
        key = tag.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(tag)
    return cleaned


class CameraSessionConfig(BaseModel):
    """Persistent per-camera inference and recording configuration matching SessionConfig."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    counting_mode: Literal["discrete_tracking", "hybrid", "standalone_density"] = "discrete_tracking"
    sampling: Literal["fixed", "adaptive"] = "fixed"
    interval: int = Field(default=3, ge=1, le=30)
    stale_after_s: float = Field(default=1.0, ge=0.25, le=10)
    gap_reset_s: float = Field(default=2.0, ge=1, le=15)
    timeout_s: float = Field(default=8.0, ge=1, le=30)
    retries: int = Field(default=3, ge=0, le=10)
    replay_loop: bool = False
    recording: bool = False
    record_seconds: int = Field(default=60, ge=1, le=1800)
    experimental_notifications: bool = False
    persistence_s: float = Field(default=1.0, ge=0, le=30)
    hysteresis_s: float = Field(default=1.0, ge=0, le=30)
    cooldown_s: float = Field(default=15.0, ge=0, le=300)
    calibration: GroundControl | None = None

    @model_validator(mode="after")
    def _validate_via_session_contract(self) -> CameraSessionConfig:
        SessionConfig(source_id="__validate__", **self.model_dump())
        return self

    def to_session_config(self, source_id: str) -> SessionConfig:
        """Instantiate an immutable SessionConfig bound to an enrolled source_id."""
        return SessionConfig(source_id=source_id, **self.model_dump())


class CameraCreate(BaseModel):
    """Administrator payload for registering a persistent camera."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    display_name: str = Field(min_length=1, max_length=120)
    source_id: str = Field(min_length=1, max_length=240)
    location: str = Field(default="", max_length=160)
    tags: list[str] = Field(default_factory=list, max_length=16)
    description: str = Field(default="", max_length=500)
    enabled: bool = True
    owner_username: str | None = Field(default=None, min_length=3, max_length=64)
    config: CameraSessionConfig = Field(default_factory=CameraSessionConfig)

    @model_validator(mode="after")
    def _normalize_fields(self) -> CameraCreate:
        self.display_name = _normalize_text(self.display_name)
        if not self.display_name:
            raise ValueError("Display name is required.")
        self.source_id = _normalize_text(self.source_id)
        self.location = _normalize_text(self.location)
        self.description = _normalize_text(self.description)
        self.tags = _normalize_tags(self.tags)
        return self


class CameraUpdate(BaseModel):
    """Administrator partial/versioned update for a registered camera."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    expected_version: int | None = Field(default=None, ge=1)
    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    source_id: str | None = Field(default=None, min_length=1, max_length=240)
    location: str | None = Field(default=None, max_length=160)
    tags: list[str] | None = Field(default=None, max_length=16)
    description: str | None = Field(default=None, max_length=500)
    enabled: bool | None = None
    owner_username: str | None = Field(default=None, min_length=3, max_length=64)
    config: CameraSessionConfig | None = None

    @model_validator(mode="after")
    def _normalize_fields(self) -> CameraUpdate:
        if self.display_name is not None:
            self.display_name = _normalize_text(self.display_name)
            if not self.display_name:
                raise ValueError("Display name cannot be blank.")
        if self.source_id is not None:
            self.source_id = _normalize_text(self.source_id)
        if self.location is not None:
            self.location = _normalize_text(self.location)
        if self.description is not None:
            self.description = _normalize_text(self.description)
        if self.tags is not None:
            self.tags = _normalize_tags(self.tags)
        return self


class CameraRegistryStore:
    """Transactional persistent camera inventory backed by SQLite."""

    _COLUMNS = (
        "id, version, display_name, source_id, source_kind, location, tags, description, "
        "enabled, config, owner_username, created_by, updated_by, created_at, updated_at, "
        "last_session_id, last_observed_at, last_error, last_test_at, last_test_ok, "
        "last_test_summary, last_test_latency_ms"
    )

    def __init__(self, connect: Callable[[], AbstractContextManager[sqlite3.Connection]]) -> None:
        self._connect = connect

    @staticmethod
    def _audit(connection: sqlite3.Connection, event: str, actor: str | None, target: str | None = None) -> None:
        connection.execute(
            "INSERT INTO audit(recorded_at, actor, event, target) VALUES(?, ?, ?, ?)",
            (int(time.time()), actor, event, target),
        )
        connection.execute("DELETE FROM audit WHERE id <= (SELECT MAX(id) - 10000 FROM audit)")

    @staticmethod
    def _decode(row: sqlite3.Row | tuple[Any, ...]) -> dict[str, Any]:
        (
            cam_id, version, display_name, source_id, source_kind, location, tags_json, description,
            enabled, config_json, owner_username, created_by, updated_by, created_at, updated_at,
            last_session_id, last_observed_at, last_error, last_test_at, last_test_ok,
            last_test_summary, last_test_latency_ms,
        ) = row
        return {
            "id": cam_id,
            "version": int(version),
            "display_name": display_name,
            "source_id": source_id,
            "source_kind": source_kind,
            "location": location,
            "tags": json.loads(tags_json),
            "description": description,
            "enabled": bool(enabled),
            "config": json.loads(config_json),
            "owner_username": owner_username,
            "created_by": created_by,
            "updated_by": updated_by,
            "created_at": float(created_at),
            "updated_at": float(updated_at),
            "last_session_id": last_session_id,
            "last_observed_at": float(last_observed_at) if last_observed_at is not None else None,
            "last_error": last_error,
            "last_test_at": float(last_test_at) if last_test_at is not None else None,
            "last_test_ok": bool(last_test_ok) if last_test_ok is not None else None,
            "last_test_summary": last_test_summary,
            "last_test_latency_ms": float(last_test_latency_ms) if last_test_latency_ms is not None else None,
        }

    def schema_version(self) -> int:
        """Return persisted schema version for camera_registry."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT schema_version FROM registry_schema_versions WHERE component='camera_registry'"
            ).fetchone()
            return int(row[0]) if row else CAMERA_REGISTRY_SCHEMA_VERSION

    def list_cameras(self, identity: Identity) -> list[dict[str, Any]]:
        """List registered cameras visible to identity."""
        with self._connect() as connection:
            if identity.role == "admin":
                rows = connection.execute(
                    f"SELECT {self._COLUMNS} FROM cameras ORDER BY created_at DESC"
                ).fetchall()
            else:
                rows = connection.execute(
                    f"SELECT {self._COLUMNS} FROM cameras WHERE owner_username=? ORDER BY created_at DESC",
                    (identity.username,),
                ).fetchall()
            return [self._decode(row) for row in rows]

    def get_camera(self, identity: Identity, camera_id: str) -> dict[str, Any] | None:
        """Return a registered camera if visible to identity, otherwise None."""
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT {self._COLUMNS} FROM cameras WHERE id=?",
                (camera_id,),
            ).fetchone()
            if row is None:
                return None
            record = self._decode(row)
            if identity.role != "admin" and record["owner_username"] != identity.username:
                return None
            return record

    def create_camera(
        self, payload: CameraCreate, actor: Identity, *, source_kind: str,
    ) -> dict[str, Any]:
        """Persist a newly registered camera and write an audit event."""
        cam_id = str(uuid4())
        now = time.time()
        owner = payload.owner_username or actor.username
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not connection.execute("SELECT 1 FROM users WHERE username=?", (owner,)).fetchone():
                raise ValueError("Unknown camera owner account.")
            connection.execute(
                f"""INSERT INTO cameras ({self._COLUMNS})
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    cam_id, 1, payload.display_name, payload.source_id, source_kind, payload.location,
                    json.dumps(payload.tags), payload.description, int(payload.enabled),
                    json.dumps(payload.config.model_dump(mode="json")), owner, actor.username, actor.username,
                    now, now, None, None, None, None, None, None, None,
                ),
            )
            self._audit(connection, "camera_registered", actor.username, cam_id)
            row = connection.execute(f"SELECT {self._COLUMNS} FROM cameras WHERE id=?", (cam_id,)).fetchone()
            assert row is not None
            return self._decode(row)

    def update_camera(
        self,
        camera_id: str,
        payload: CameraUpdate,
        actor: Identity,
        *,
        source_kind: str | None = None,
        active_session: bool = False,
    ) -> dict[str, Any] | None:
        """Update camera metadata or configuration with version concurrency and active-session protection."""
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(f"SELECT {self._COLUMNS} FROM cameras WHERE id=?", (camera_id,)).fetchone()
            if row is None:
                return None
            current = self._decode(row)
            if payload.expected_version is not None and payload.expected_version != current["version"]:
                raise CameraConflictError("Camera configuration version conflict; reload and retry.")

            new_owner = payload.owner_username if payload.owner_username is not None else current["owner_username"]
            if new_owner != current["owner_username"]:
                if not connection.execute("SELECT 1 FROM users WHERE username=?", (new_owner,)).fetchone():
                    raise ValueError("Unknown camera owner account.")

            new_source = payload.source_id if payload.source_id is not None else current["source_id"]
            new_enabled = payload.enabled if payload.enabled is not None else current["enabled"]
            new_cfg = (
                payload.config.model_dump(mode="json") if payload.config is not None else current["config"]
            )
            if active_session and (
                new_source != current["source_id"]
                or not new_enabled
                or new_owner != current["owner_username"]
                or new_cfg != current["config"]
            ):
                raise CameraConflictError(
                    "Stop the active monitoring session before changing source, disabling, reassigning owner, or altering inference settings."
                )

            new_version = current["version"] + 1
            connection.execute(
                """UPDATE cameras
                   SET version=?, display_name=?, source_id=?, source_kind=?, location=?, tags=?,
                       description=?, enabled=?, config=?, owner_username=?, updated_by=?, updated_at=?
                   WHERE id=?""",
                (
                    new_version,
                    payload.display_name if payload.display_name is not None else current["display_name"],
                    new_source,
                    source_kind if source_kind is not None else current["source_kind"],
                    payload.location if payload.location is not None else current["location"],
                    json.dumps(payload.tags if payload.tags is not None else current["tags"]),
                    payload.description if payload.description is not None else current["description"],
                    int(new_enabled),
                    json.dumps(new_cfg),
                    new_owner,
                    actor.username,
                    now,
                    camera_id,
                ),
            )
            self._audit(connection, "camera_updated", actor.username, camera_id)
            updated = connection.execute(f"SELECT {self._COLUMNS} FROM cameras WHERE id=?", (camera_id,)).fetchone()
            assert updated is not None
            return self._decode(updated)

    def delete_camera(self, camera_id: str, actor: Identity, *, active_session: bool) -> bool:
        """Delete a registered camera while preserving historical recordings and ownership."""
        if active_session:
            raise CameraConflictError("Stop the active monitoring session before deleting this camera.")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute("DELETE FROM cameras WHERE id=?", (camera_id,))
            if cursor.rowcount == 0:
                return False
            self._audit(connection, "camera_deleted", actor.username, camera_id)
            return True

    def record_session_state(
        self,
        camera_id: str,
        *,
        session_id: str | None = None,
        observed_at: float | None = None,
        error: str | None = None,
        clear_error: bool = False,
    ) -> None:
        """Associate the latest session ID and last observation metadata cleanly."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT last_session_id, last_observed_at, last_error FROM cameras WHERE id=?",
                (camera_id,),
            ).fetchone()
            if row is None:
                return
            next_session = session_id if session_id is not None else row[0]
            next_observed = max(float(observed_at), float(row[1])) if observed_at is not None and row[1] is not None else (
                float(observed_at) if observed_at is not None else row[1]
            )
            next_error = None if clear_error else (error if error is not None else row[2])
            connection.execute(
                "UPDATE cameras SET last_session_id=?, last_observed_at=?, last_error=? WHERE id=?",
                (next_session, next_observed, next_error, camera_id),
            )

    def record_test_result(
        self,
        camera_id: str,
        *,
        ok: bool,
        summary: str,
        latency_ms: float | None,
        source_kind: str | None = None,
        actor: str | None = None,
    ) -> None:
        """Persist redacted connection-test status and timestamp."""
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if source_kind is not None:
                connection.execute(
                    """UPDATE cameras
                       SET last_test_at=?, last_test_ok=?, last_test_summary=?, last_test_latency_ms=?, source_kind=?
                       WHERE id=?""",
                    (now, int(ok), summary[:240], latency_ms, source_kind, camera_id),
                )
            else:
                connection.execute(
                    """UPDATE cameras
                       SET last_test_at=?, last_test_ok=?, last_test_summary=?, last_test_latency_ms=?
                       WHERE id=?""",
                    (now, int(ok), summary[:240], latency_ms, camera_id),
                )
            if actor:
                self._audit(connection, "camera_connection_tested", actor, camera_id)

    def reconcile_interrupted_sessions(self) -> int:
        """Mark interrupted active-state session history rows as failed on clean startup."""
        detail = "Monitoring interrupted before clean shutdown."
        active_states = ("connecting", "streaming", "reconnecting", "paused", "stopping")
        placeholders = ", ".join("?" for _ in active_states)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                f"""SELECT session_id, started_at, last_observed_at, last_error, events_json
                    FROM camera_session_history
                    WHERE final_state IN ({placeholders}) AND ended_at IS NULL""",
                active_states,
            ).fetchall()
            if not rows:
                return 0
            for session_id, started_at, last_observed_at, last_error, events_json in rows:
                resolved_ended_at = (
                    float(last_observed_at) if last_observed_at is not None else float(started_at)
                )
                resolved_error = last_error if last_error is not None else detail
                try:
                    events = json.loads(events_json) if events_json else []
                    if not isinstance(events, list):
                        events = []
                except ValueError:
                    events = []
                events.append(
                    {
                        "type": "session",
                        "state": "failed",
                        "at": resolved_ended_at,
                        "detail": detail,
                    }
                )
                bounded_events = json.dumps(events[-100:], ensure_ascii=False)
                safe_error = str(resolved_error)[:500]
                connection.execute(
                    """UPDATE camera_session_history
                       SET final_state = 'failed',
                           ended_at = ?,
                           last_error = ?,
                           events_json = ?
                       WHERE session_id = ?""",
                    (resolved_ended_at, safe_error, bounded_events, session_id),
                )
                connection.execute(
                    """UPDATE cameras
                       SET last_error = ?
                       WHERE last_session_id = ? AND last_error IS NULL""",
                    (safe_error, session_id),
                )
            return len(rows)

    _HISTORY_COLUMNS = (
        "session_id, camera_id, source_id, source_kind, owner_username, started_at, ended_at, "
        "last_observed_at, final_state, timestamp_origin, source_fps, configured_interval, "
        "stale_after_s, gap_reset_s, recording_enabled, captured_frames, analyzed_frames, "
        "dropped_frames, overwritten_before_analysis, expired_before_analysis, "
        "fresh_observations, total_observations, reconnect_count, gap_count, max_gap_s, "
        "last_error, events_json"
    )

    @staticmethod
    def _decode_history(row: sqlite3.Row | tuple[Any, ...]) -> dict[str, Any]:
        (
            session_id, camera_id, source_id, source_kind, owner_username, started_at, ended_at,
            last_observed_at, final_state, timestamp_origin, source_fps, configured_interval,
            stale_after_s, gap_reset_s, recording_enabled, captured_frames, analyzed_frames,
            dropped_frames, overwritten_before_analysis, expired_before_analysis,
            fresh_observations, total_observations, reconnect_count, gap_count, max_gap_s,
            last_error, events_json,
        ) = row
        try:
            events = json.loads(events_json) if events_json else []
            if not isinstance(events, list):
                events = []
        except ValueError:
            events = []
        return {
            "session_id": session_id,
            "camera_id": camera_id,
            "source_id": source_id,
            "source_kind": source_kind,
            "owner_username": owner_username,
            "started_at": float(started_at),
            "ended_at": float(ended_at) if ended_at is not None else None,
            "last_observed_at": float(last_observed_at) if last_observed_at is not None else None,
            "final_state": final_state,
            "timestamp_origin": timestamp_origin,
            "source_fps": float(source_fps) if source_fps is not None else None,
            "configured_interval": int(configured_interval),
            "stale_after_s": float(stale_after_s),
            "gap_reset_s": float(gap_reset_s),
            "recording_enabled": bool(recording_enabled),
            "captured_frames": int(captured_frames),
            "analyzed_frames": int(analyzed_frames),
            "dropped_frames": int(dropped_frames),
            "overwritten_before_analysis": int(overwritten_before_analysis),
            "expired_before_analysis": int(expired_before_analysis),
            "fresh_observations": int(fresh_observations) if fresh_observations is not None else None,
            "total_observations": int(total_observations) if total_observations is not None else None,
            "reconnect_count": int(reconnect_count),
            "gap_count": int(gap_count),
            "max_gap_s": float(max_gap_s) if max_gap_s is not None else None,
            "last_error": last_error,
            "events": events,
            "events_json": events_json,
        }

    def upsert_session_history(
        self,
        *,
        session_id: str,
        camera_id: str,
        source_id: str,
        source_kind: str,
        owner_username: str,
        started_at: float,
        final_state: str,
        ended_at: float | None = None,
        last_observed_at: float | None = None,
        timestamp_origin: str = "frame_receipt",
        source_fps: float | None = None,
        configured_interval: int = 3,
        stale_after_s: float = 1.0,
        gap_reset_s: float = 2.0,
        recording_enabled: bool = False,
        captured_frames: int = 0,
        analyzed_frames: int = 0,
        dropped_frames: int = 0,
        overwritten_before_analysis: int = 0,
        expired_before_analysis: int = 0,
        fresh_observations: int | None = None,
        total_observations: int | None = None,
        reconnect_count: int = 0,
        gap_count: int = 0,
        max_gap_s: float | None = None,
        last_error: str | None = None,
        events_json: str | list[dict[str, Any]] = "[]",
    ) -> None:
        """Persist or update bounded session coverage and lifecycle history for a camera."""
        encoded_events = (
            events_json
            if isinstance(events_json, str)
            else json.dumps(events_json, ensure_ascii=False)
        )
        safe_error = str(last_error)[:500] if last_error is not None else None
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                f"""INSERT INTO camera_session_history ({self._HISTORY_COLUMNS})
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        ended_at = COALESCE(excluded.ended_at, camera_session_history.ended_at),
                        last_observed_at = CASE
                            WHEN excluded.last_observed_at IS NOT NULL AND camera_session_history.last_observed_at IS NOT NULL
                                THEN MAX(excluded.last_observed_at, camera_session_history.last_observed_at)
                            ELSE COALESCE(excluded.last_observed_at, camera_session_history.last_observed_at)
                        END,
                        final_state = CASE
                            WHEN camera_session_history.final_state IN ('completed', 'stopped', 'failed')
                                AND excluded.final_state NOT IN ('completed', 'stopped', 'failed')
                                THEN camera_session_history.final_state
                            ELSE excluded.final_state
                        END,
                        timestamp_origin = excluded.timestamp_origin,
                        source_fps = COALESCE(excluded.source_fps, camera_session_history.source_fps),
                        configured_interval = excluded.configured_interval,
                        stale_after_s = excluded.stale_after_s,
                        gap_reset_s = excluded.gap_reset_s,
                        recording_enabled = excluded.recording_enabled,
                        captured_frames = MAX(excluded.captured_frames, camera_session_history.captured_frames),
                        analyzed_frames = MAX(excluded.analyzed_frames, camera_session_history.analyzed_frames),
                        dropped_frames = MAX(excluded.dropped_frames, camera_session_history.dropped_frames),
                        overwritten_before_analysis = MAX(
                            excluded.overwritten_before_analysis,
                            camera_session_history.overwritten_before_analysis
                        ),
                        expired_before_analysis = MAX(
                            excluded.expired_before_analysis,
                            camera_session_history.expired_before_analysis
                        ),
                        fresh_observations = CASE
                            WHEN excluded.fresh_observations IS NOT NULL AND camera_session_history.fresh_observations IS NOT NULL
                                THEN MAX(excluded.fresh_observations, camera_session_history.fresh_observations)
                            ELSE COALESCE(excluded.fresh_observations, camera_session_history.fresh_observations)
                        END,
                        total_observations = CASE
                            WHEN excluded.total_observations IS NOT NULL AND camera_session_history.total_observations IS NOT NULL
                                THEN MAX(excluded.total_observations, camera_session_history.total_observations)
                            ELSE COALESCE(excluded.total_observations, camera_session_history.total_observations)
                        END,
                        reconnect_count = MAX(excluded.reconnect_count, camera_session_history.reconnect_count),
                        gap_count = MAX(excluded.gap_count, camera_session_history.gap_count),
                        max_gap_s = CASE
                            WHEN excluded.max_gap_s IS NOT NULL AND camera_session_history.max_gap_s IS NOT NULL
                                THEN MAX(excluded.max_gap_s, camera_session_history.max_gap_s)
                            ELSE COALESCE(excluded.max_gap_s, camera_session_history.max_gap_s)
                        END,
                        last_error = COALESCE(excluded.last_error, camera_session_history.last_error),
                        events_json = excluded.events_json""",
                (
                    session_id,
                    camera_id,
                    source_id,
                    source_kind,
                    owner_username,
                    float(started_at),
                    float(ended_at) if ended_at is not None else None,
                    float(last_observed_at) if last_observed_at is not None else None,
                    final_state,
                    timestamp_origin,
                    float(source_fps) if source_fps is not None else None,
                    int(configured_interval),
                    float(stale_after_s),
                    float(gap_reset_s),
                    int(bool(recording_enabled)),
                    int(captured_frames),
                    int(analyzed_frames),
                    int(dropped_frames),
                    int(overwritten_before_analysis),
                    int(expired_before_analysis),
                    int(fresh_observations) if fresh_observations is not None else None,
                    int(total_observations) if total_observations is not None else None,
                    int(reconnect_count),
                    int(gap_count),
                    float(max_gap_s) if max_gap_s is not None else None,
                    safe_error,
                    encoded_events,
                ),
            )

    def list_session_history(
        self,
        identity: Identity,
        camera_ids: Sequence[str] | None = None,
        start_at: float | None = None,
        end_at: float | None = None,
    ) -> list[dict[str, Any]]:
        """List persisted camera session history records visible to identity."""
        clauses: list[str] = []
        params: list[Any] = []
        if identity.role != "admin":
            clauses.append("owner_username = ?")
            params.append(identity.username)
        if camera_ids is not None:
            unique_ids = list(dict.fromkeys(camera_ids))
            if not unique_ids:
                return []
            placeholders = ", ".join("?" for _ in unique_ids)
            clauses.append(f"camera_id IN ({placeholders})")
            params.extend(unique_ids)
        if end_at is not None:
            clauses.append("started_at <= ?")
            params.append(float(end_at))
        if start_at is not None:
            clauses.append("COALESCE(ended_at, last_observed_at, started_at) >= ?")
            params.append(float(start_at))

        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT {self._HISTORY_COLUMNS} FROM camera_session_history{where_sql} ORDER BY started_at DESC",
                params,
            ).fetchall()
        return [self._decode_history(row) for row in rows]

    def session_camera_map(self, identity: Identity) -> dict[str, dict[str, Any]]:
        """Map visible session IDs to camera metadata, labeling deleted cameras transparently."""
        with self._connect() as connection:
            if identity.role == "admin":
                hist_rows = connection.execute(
                    """SELECT h.session_id, h.camera_id, h.source_id, h.source_kind,
                              c.display_name, c.location, c.tags, c.owner_username
                       FROM camera_session_history h
                       LEFT JOIN cameras c ON c.id = h.camera_id"""
                ).fetchall()
                cam_rows = connection.execute(
                    """SELECT last_session_id, id, source_id, source_kind, display_name, location, tags, owner_username
                       FROM cameras WHERE last_session_id IS NOT NULL"""
                ).fetchall()
            else:
                hist_rows = connection.execute(
                    """SELECT h.session_id, h.camera_id, h.source_id, h.source_kind,
                              c.display_name, c.location, c.tags, c.owner_username
                       FROM camera_session_history h
                       LEFT JOIN cameras c ON c.id = h.camera_id
                       WHERE h.owner_username = ?""",
                    (identity.username,),
                ).fetchall()
                cam_rows = connection.execute(
                    """SELECT last_session_id, id, source_id, source_kind, display_name, location, tags, owner_username
                       FROM cameras WHERE last_session_id IS NOT NULL AND owner_username = ?""",
                    (identity.username,),
                ).fetchall()

        mapping: dict[str, dict[str, Any]] = {}
        for session_id, camera_id, source_id, source_kind, display_name, location, tags_json, _ in hist_rows:
            deleted = display_name is None
            mapping[session_id] = {
                "camera_id": camera_id,
                "camera_name": "(Deleted camera)" if deleted else display_name,
                "camera_deleted": deleted,
                "location": "" if deleted else (location or ""),
                "tags": [] if deleted else (json.loads(tags_json) if tags_json else []),
                "source_id": source_id,
                "source_kind": source_kind,
            }
        for session_id, camera_id, source_id, source_kind, display_name, location, tags_json, _ in cam_rows:
            if session_id and session_id not in mapping:
                mapping[session_id] = {
                    "camera_id": camera_id,
                    "camera_name": display_name,
                    "camera_deleted": False,
                    "location": location or "",
                    "tags": json.loads(tags_json) if tags_json else [],
                    "source_id": source_id,
                    "source_kind": source_kind,
                }
        return mapping
