"""Transactional SQLite store for venues, floors, immutable floorplan revisions, events, and camera assignments."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from crowdflow_dna.venues.media import FloorplanMediaStorage
from crowdflow_dna.venues.schemas import (
    FOV_DISCLAIMER,
    VENUE_MONITORING_NOTICE,
    CameraAssignmentCreate,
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

if TYPE_CHECKING:
    from crowdflow_dna.api.security import Identity

VENUE_REGISTRY_SCHEMA_VERSION = 1

ACTIVE_SESSION_STATES = frozenset({"connecting", "streaming", "reconnecting", "paused", "stopping"})

VENUE_SCHEMA = """
CREATE TABLE IF NOT EXISTS venues (
    id TEXT PRIMARY KEY,
    version INTEGER NOT NULL DEFAULT 1,
    name TEXT NOT NULL,
    venue_type TEXT NOT NULL DEFAULT 'other',
    address TEXT NOT NULL DEFAULT '',
    timezone TEXT NOT NULL DEFAULT 'UTC',
    description TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '[]',
    owner_username TEXT NOT NULL REFERENCES users(username),
    created_by TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS venues_owner_idx ON venues(owner_username, updated_at DESC);

CREATE TABLE IF NOT EXISTS floors (
    id TEXT PRIMARY KEY,
    venue_id TEXT NOT NULL REFERENCES venues(id) ON DELETE CASCADE,
    version INTEGER NOT NULL DEFAULT 1,
    name TEXT NOT NULL,
    level_order INTEGER NOT NULL DEFAULT 0,
    description TEXT NOT NULL DEFAULT '',
    active_revision_id TEXT,
    created_by TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS floors_venue_idx ON floors(venue_id, level_order ASC, created_at ASC);

CREATE TABLE IF NOT EXISTS floorplan_images (
    id TEXT PRIMARY KEY,
    floor_id TEXT NOT NULL REFERENCES floors(id) ON DELETE CASCADE,
    storage_filename TEXT NOT NULL,
    media_type TEXT NOT NULL,
    width_px INTEGER NOT NULL,
    height_px INTEGER NOT NULL,
    byte_size INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    original_filename TEXT NOT NULL DEFAULT '',
    uploaded_by TEXT NOT NULL,
    uploaded_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS floorplan_images_floor_idx ON floorplan_images(floor_id, uploaded_at DESC);

CREATE TABLE IF NOT EXISTS floorplan_revisions (
    id TEXT PRIMARY KEY,
    floor_id TEXT NOT NULL REFERENCES floors(id) ON DELETE CASCADE,
    revision_number INTEGER NOT NULL,
    image_id TEXT REFERENCES floorplan_images(id) ON DELETE SET NULL,
    annotations_json TEXT NOT NULL DEFAULT '{}',
    parent_revision_id TEXT,
    change_kind TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_by TEXT NOT NULL,
    created_at REAL NOT NULL,
    UNIQUE(floor_id, revision_number)
);
CREATE INDEX IF NOT EXISTS floorplan_revisions_floor_idx
    ON floorplan_revisions(floor_id, revision_number DESC);

CREATE TABLE IF NOT EXISTS operational_events (
    id TEXT PRIMARY KEY,
    venue_id TEXT NOT NULL REFERENCES venues(id) ON DELETE CASCADE,
    floor_id TEXT REFERENCES floors(id) ON DELETE SET NULL,
    version INTEGER NOT NULL DEFAULT 1,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'planned',
    starts_at REAL,
    ends_at REAL,
    activated_at REAL,
    completed_at REAL,
    expected_attendance INTEGER,
    owner_username TEXT NOT NULL REFERENCES users(username),
    created_by TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS operational_events_venue_idx ON operational_events(venue_id, created_at DESC);
CREATE INDEX IF NOT EXISTS operational_events_status_idx ON operational_events(venue_id, status);

CREATE TABLE IF NOT EXISTS venue_camera_assignments (
    id TEXT PRIMARY KEY,
    venue_id TEXT NOT NULL REFERENCES venues(id) ON DELETE CASCADE,
    floor_id TEXT NOT NULL REFERENCES floors(id) ON DELETE CASCADE,
    camera_id TEXT NOT NULL,
    camera_name_snapshot TEXT NOT NULL DEFAULT '',
    event_id TEXT REFERENCES operational_events(id) ON DELETE SET NULL,
    label TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    active INTEGER NOT NULL DEFAULT 1,
    assigned_by TEXT NOT NULL,
    assigned_at REAL NOT NULL,
    unassigned_by TEXT,
    unassigned_at REAL
);
CREATE INDEX IF NOT EXISTS venue_camera_assign_floor_idx
    ON venue_camera_assignments(floor_id, active, assigned_at DESC);
CREATE INDEX IF NOT EXISTS venue_camera_assign_cam_idx
    ON venue_camera_assignments(camera_id, active);

CREATE TABLE IF NOT EXISTS operational_event_sessions (
    event_id TEXT NOT NULL REFERENCES operational_events(id) ON DELETE CASCADE,
    session_id TEXT NOT NULL,
    venue_id TEXT NOT NULL REFERENCES venues(id) ON DELETE CASCADE,
    floor_id TEXT REFERENCES floors(id) ON DELETE SET NULL,
    camera_id TEXT,
    bound_by TEXT NOT NULL,
    bound_at REAL NOT NULL,
    PRIMARY KEY (event_id, session_id)
);
CREATE INDEX IF NOT EXISTS operational_event_sessions_venue_idx
    ON operational_event_sessions(venue_id, event_id);
"""


class VenueConflictError(ValueError):
    """Raised on version/revision conflict, active event/session block, or duplicate active assignment."""


class VenueNotFoundError(LookupError):
    """Raised when a requested venue, floor, revision, event, or assignment is missing or unauthorized."""


def _default_annotations() -> dict[str, Any]:
    return {
        "zones": [],
        "camera_markers": [],
        "counting_lines": [],
        "scale_reference": "",
        "fov_disclaimer": FOV_DISCLAIMER,
    }


def _normalize_annotations_payload(raw_json: str, existing_camera_ids: set[str] | None = None) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_json) if raw_json else {}
    except ValueError:
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    zones = parsed.get("zones") if isinstance(parsed.get("zones"), list) else []
    raw_markers = parsed.get("camera_markers") if isinstance(parsed.get("camera_markers"), list) else []
    counting_lines = parsed.get("counting_lines") if isinstance(parsed.get("counting_lines"), list) else []
    markers: list[dict[str, Any]] = []
    for item in raw_markers:
        if not isinstance(item, dict):
            continue
        marker = dict(item)
        marker["fov_disclaimer"] = FOV_DISCLAIMER
        if isinstance(marker.get("fov"), dict):
            fov = dict(marker["fov"])
            fov["disclaimer"] = FOV_DISCLAIMER
            marker["fov"] = fov
        if existing_camera_ids is not None:
            marker["camera_deleted"] = str(marker.get("camera_id", "")) not in existing_camera_ids
        markers.append(marker)
    return {
        "zones": zones,
        "camera_markers": markers,
        "counting_lines": counting_lines,
        "scale_reference": str(parsed.get("scale_reference") or ""),
        "fov_disclaimer": FOV_DISCLAIMER,
    }


class VenueStore:
    """Transactional persistent store for venues, floors, floorplans, events, and camera assignments."""

    _VENUE_COLS = (
        "id, version, name, venue_type, address, timezone, description, tags, "
        "owner_username, created_by, updated_by, created_at, updated_at"
    )
    _FLOOR_COLS = (
        "id, venue_id, version, name, level_order, description, active_revision_id, "
        "created_by, updated_by, created_at, updated_at"
    )
    _EVENT_COLS = (
        "id, venue_id, floor_id, version, name, description, status, starts_at, ends_at, "
        "activated_at, completed_at, expected_attendance, owner_username, created_by, "
        "updated_by, created_at, updated_at"
    )

    def __init__(
        self,
        connect: Callable[[], AbstractContextManager[sqlite3.Connection]],
        *,
        floorplan_root: Path,
    ) -> None:
        self._connect = connect
        self._media = FloorplanMediaStorage(floorplan_root)

    @property
    def media(self) -> FloorplanMediaStorage:
        """Access the hardened floorplan image storage handler."""
        return self._media

    @staticmethod
    def _audit(connection: sqlite3.Connection, event: str, actor: str | None, target: str | None = None) -> None:
        connection.execute(
            "INSERT INTO audit(recorded_at, actor, event, target) VALUES(?, ?, ?, ?)",
            (int(time.time()), actor, event, target),
        )
        connection.execute("DELETE FROM audit WHERE id <= (SELECT MAX(id) - 10000 FROM audit)")

    @staticmethod
    def _decode_venue(row: sqlite3.Row | tuple[Any, ...]) -> dict[str, Any]:
        (
            venue_id, version, name, venue_type, address, timezone, description, tags_json,
            owner_username, created_by, updated_by, created_at, updated_at,
        ) = row
        return {
            "id": venue_id,
            "version": int(version),
            "name": name,
            "venue_type": venue_type,
            "address": address,
            "timezone": timezone,
            "description": description,
            "tags": json.loads(tags_json),
            "owner_username": owner_username,
            "created_by": created_by,
            "updated_by": updated_by,
            "created_at": float(created_at),
            "updated_at": float(updated_at),
        }

    @staticmethod
    def _decode_floor(row: sqlite3.Row | tuple[Any, ...]) -> dict[str, Any]:
        (
            floor_id, venue_id, version, name, level_order, description, active_revision_id,
            created_by, updated_by, created_at, updated_at,
        ) = row
        return {
            "id": floor_id,
            "venue_id": venue_id,
            "version": int(version),
            "name": name,
            "level_order": int(level_order),
            "description": description,
            "active_revision_id": active_revision_id,
            "created_by": created_by,
            "updated_by": updated_by,
            "created_at": float(created_at),
            "updated_at": float(updated_at),
        }

    @staticmethod
    def _decode_event(row: sqlite3.Row | tuple[Any, ...]) -> dict[str, Any]:
        (
            event_id, venue_id, floor_id, version, name, description, status, starts_at, ends_at,
            activated_at, completed_at, expected_attendance, owner_username, created_by,
            updated_by, created_at, updated_at,
        ) = row
        return {
            "id": event_id,
            "venue_id": venue_id,
            "floor_id": floor_id,
            "version": int(version),
            "name": name,
            "description": description,
            "status": status,
            "starts_at": float(starts_at) if starts_at is not None else None,
            "ends_at": float(ends_at) if ends_at is not None else None,
            "activated_at": float(activated_at) if activated_at is not None else None,
            "completed_at": float(completed_at) if completed_at is not None else None,
            "expected_attendance": int(expected_attendance) if expected_attendance is not None else None,
            "owner_username": owner_username,
            "created_by": created_by,
            "updated_by": updated_by,
            "created_at": float(created_at),
            "updated_at": float(updated_at),
        }

    @staticmethod
    def _visible_venue_row(
        connection: sqlite3.Connection,
        identity: Identity,
        venue_id: str,
    ) -> tuple[Any, ...] | None:
        row = connection.execute(
            f"SELECT {VenueStore._VENUE_COLS} FROM venues WHERE id=?",
            (venue_id,),
        ).fetchone()
        if row is None:
            return None
        if identity.role != "admin" and row[8] != identity.username:
            return None
        return row

    def _require_venue(
        self,
        connection: sqlite3.Connection,
        identity: Identity,
        venue_id: str,
    ) -> dict[str, Any]:
        row = self._visible_venue_row(connection, identity, venue_id)
        if row is None:
            raise VenueNotFoundError("Venue not found.")
        return self._decode_venue(row)

    def _require_floor(
        self,
        connection: sqlite3.Connection,
        identity: Identity,
        venue_id: str,
        floor_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        venue = self._require_venue(connection, identity, venue_id)
        row = connection.execute(
            f"SELECT {self._FLOOR_COLS} FROM floors WHERE id=? AND venue_id=?",
            (floor_id, venue_id),
        ).fetchone()
        if row is None:
            raise VenueNotFoundError("Floor not found.")
        return venue, self._decode_floor(row)

    def _require_event(
        self,
        connection: sqlite3.Connection,
        identity: Identity,
        venue_id: str,
        event_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        venue = self._require_venue(connection, identity, venue_id)
        row = connection.execute(
            f"SELECT {self._EVENT_COLS} FROM operational_events WHERE id=? AND venue_id=?",
            (event_id, venue_id),
        ).fetchone()
        if row is None:
            raise VenueNotFoundError("Operational event not found.")
        return venue, self._decode_event(row)

    @staticmethod
    def _existing_camera_ids(connection: sqlite3.Connection) -> set[str]:
        return {row[0] for row in connection.execute("SELECT id FROM cameras").fetchall()}

    def _hydrate_revision(
        self,
        connection: sqlite3.Connection,
        rev_row: tuple[Any, ...],
        *,
        venue_id: str,
        existing_cameras: set[str] | None = None,
    ) -> dict[str, Any]:
        (
            rev_id, floor_id, revision_number, image_id, annotations_json,
            parent_revision_id, change_kind, note, created_by, created_at,
        ) = rev_row
        cam_ids = existing_cameras if existing_cameras is not None else self._existing_camera_ids(connection)
        image_meta: dict[str, Any] | None = None
        if image_id:
            img_row = connection.execute(
                """SELECT id, storage_filename, media_type, width_px, height_px, byte_size,
                          sha256, original_filename, uploaded_by, uploaded_at
                   FROM floorplan_images WHERE id=?""",
                (image_id,),
            ).fetchone()
            if img_row is not None:
                image_meta = {
                    "id": img_row[0],
                    "media_type": img_row[2],
                    "width_px": int(img_row[3]),
                    "height_px": int(img_row[4]),
                    "byte_size": int(img_row[5]),
                    "sha256": img_row[6],
                    "original_filename": img_row[7],
                    "uploaded_by": img_row[8],
                    "uploaded_at": float(img_row[9]),
                    "image_url": f"/api/venues/{venue_id}/floors/{floor_id}/floorplan/image?revision_id={rev_id}",
                }
        return {
            "id": rev_id,
            "floor_id": floor_id,
            "revision_number": int(revision_number),
            "image_id": image_id,
            "image": image_meta,
            "annotations": _normalize_annotations_payload(annotations_json, cam_ids),
            "parent_revision_id": parent_revision_id,
            "change_kind": change_kind,
            "note": note,
            "created_by": created_by,
            "created_at": float(created_at),
            "fov_disclaimer": FOV_DISCLAIMER,
        }

    def _hydrate_assignments(
        self,
        connection: sqlite3.Connection,
        *,
        venue_id: str,
        identity: Identity | None = None,
        floor_id: str | None = None,
        include_historical: bool = False,
    ) -> list[dict[str, Any]]:
        clauses = ["a.venue_id = ?"]
        params: list[Any] = [venue_id]
        if floor_id is not None:
            clauses.append("a.floor_id = ?")
            params.append(floor_id)
        if not include_historical:
            clauses.append("a.active = 1")
        where = " AND ".join(clauses)
        rows = connection.execute(
            f"""SELECT a.id, a.venue_id, a.floor_id, a.camera_id, a.camera_name_snapshot,
                       a.event_id, a.label, a.notes, a.active, a.assigned_by, a.assigned_at,
                       a.unassigned_by, a.unassigned_at,
                       c.id AS live_cam_id, c.display_name, c.source_id, c.source_kind,
                       c.enabled, c.owner_username, c.last_session_id
                FROM venue_camera_assignments a
                LEFT JOIN cameras c ON c.id = a.camera_id
                WHERE {where}
                ORDER BY a.active DESC, a.assigned_at DESC""",
            params,
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            cam_deleted = row[13] is None
            cam_owner = row[18] if not cam_deleted else None
            can_view_camera_meta = identity is not None and (
                identity.role == "admin" or (cam_owner is not None and cam_owner == identity.username)
            )
            results.append(
                {
                    "id": row[0],
                    "venue_id": row[1],
                    "floor_id": row[2],
                    "camera_id": row[3],
                    "camera_name": row[14] if not cam_deleted else row[4],
                    "camera_name_snapshot": row[4],
                    "camera_deleted": cam_deleted,
                    "source_id": row[15] if (not cam_deleted and can_view_camera_meta) else None,
                    "source_kind": row[16] if (not cam_deleted and can_view_camera_meta) else None,
                    "camera_enabled": bool(row[17]) if not cam_deleted else False,
                    "camera_owner": cam_owner,
                    "last_session_id": row[19] if (not cam_deleted and can_view_camera_meta) else None,
                    "event_id": row[5],
                    "label": row[6],
                    "notes": row[7],
                    "active": bool(row[8]),
                    "assigned_by": row[9],
                    "assigned_at": float(row[10]),
                    "unassigned_by": row[11],
                    "unassigned_at": float(row[12]) if row[12] is not None else None,
                }
            )
        return results

    def _bound_sessions_for_event(self, connection: sqlite3.Connection, event_id: str) -> list[dict[str, Any]]:
        rows = connection.execute(
            """SELECT session_id, venue_id, floor_id, camera_id, bound_by, bound_at
               FROM operational_event_sessions
               WHERE event_id=?
               ORDER BY bound_at DESC""",
            (event_id,),
        ).fetchall()
        return [
            {
                "session_id": row[0],
                "venue_id": row[1],
                "floor_id": row[2],
                "camera_id": row[3],
                "bound_by": row[4],
                "bound_at": float(row[5]),
            }
            for row in rows
        ]

    @staticmethod
    def _has_active_sessions_for_scope(
        connection: sqlite3.Connection,
        *,
        bound_session_ids: set[str],
        assigned_camera_ids: set[str],
        session_states: Mapping[str, str] | None = None,
        active_camera_ids: set[str] | None = None,
    ) -> bool:
        live_states = session_states or {}
        if active_camera_ids and (assigned_camera_ids & active_camera_ids):
            return True
        for sid in bound_session_ids:
            if live_states.get(sid) in ACTIVE_SESSION_STATES:
                return True

        if assigned_camera_ids:
            placeholders = ", ".join("?" for _ in assigned_camera_ids)
            cam_rows = connection.execute(
                f"SELECT last_session_id FROM cameras WHERE id IN ({placeholders}) AND last_session_id IS NOT NULL",
                tuple(assigned_camera_ids),
            ).fetchall()
            for (last_sid,) in cam_rows:
                if live_states.get(last_sid) in ACTIVE_SESSION_STATES:
                    return True
                bound_session_ids.add(last_sid)

        if bound_session_ids:
            placeholders = ", ".join("?" for _ in bound_session_ids)
            hist_rows = connection.execute(
                f"""SELECT session_id, final_state
                    FROM camera_session_history
                    WHERE session_id IN ({placeholders}) AND ended_at IS NULL""",
                tuple(bound_session_ids),
            ).fetchall()
            for sid, final_state in hist_rows:
                if sid in live_states:
                    if live_states[sid] in ACTIVE_SESSION_STATES:
                        return True
                elif final_state in ACTIVE_SESSION_STATES:
                    return True

        if assigned_camera_ids:
            placeholders = ", ".join("?" for _ in assigned_camera_ids)
            cam_hist = connection.execute(
                f"""SELECT session_id, final_state
                    FROM camera_session_history
                    WHERE camera_id IN ({placeholders}) AND ended_at IS NULL""",
                tuple(assigned_camera_ids),
            ).fetchall()
            for sid, final_state in cam_hist:
                if sid in live_states:
                    if live_states[sid] in ACTIVE_SESSION_STATES:
                        return True
                elif final_state in ACTIVE_SESSION_STATES:
                    return True
        return False

    def schema_version(self) -> int:
        """Return persisted schema version for venue_registry."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT schema_version FROM registry_schema_versions WHERE component='venue_registry'"
            ).fetchone()
            return int(row[0]) if row else VENUE_REGISTRY_SCHEMA_VERSION

    # ------------------------------------------------------------------
    # Venues CRUD
    # ------------------------------------------------------------------

    def list_venues(self, identity: Identity) -> list[dict[str, Any]]:
        """List venues visible to the authenticated identity."""
        with self._connect() as connection:
            if identity.role == "admin":
                rows = connection.execute(
                    f"SELECT {self._VENUE_COLS} FROM venues ORDER BY created_at DESC"
                ).fetchall()
            else:
                rows = connection.execute(
                    f"SELECT {self._VENUE_COLS} FROM venues WHERE owner_username=? ORDER BY created_at DESC",
                    (identity.username,),
                ).fetchall()
            venues: list[dict[str, Any]] = []
            for row in rows:
                venue = self._decode_venue(row)
                vid = venue["id"]
                venue["floor_count"] = int(
                    connection.execute("SELECT COUNT(*) FROM floors WHERE venue_id=?", (vid,)).fetchone()[0]
                )
                venue["active_camera_count"] = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM venue_camera_assignments WHERE venue_id=? AND active=1",
                        (vid,),
                    ).fetchone()[0]
                )
                venue["active_event_count"] = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM operational_events WHERE venue_id=? AND status='active'",
                        (vid,),
                    ).fetchone()[0]
                )
                venues.append(venue)
            return venues

    def create_venue(self, payload: VenueCreate, actor: Identity) -> dict[str, Any]:
        """Create a persistent venue and write an audit event."""
        venue_id = str(uuid4())
        now = time.time()
        owner = payload.owner_username or actor.username
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not connection.execute("SELECT 1 FROM users WHERE username=?", (owner,)).fetchone():
                raise ValueError("Unknown venue owner account.")
            connection.execute(
                f"""INSERT INTO venues ({self._VENUE_COLS})
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    venue_id, 1, payload.name, payload.venue_type, payload.address,
                    payload.timezone, payload.description, json.dumps(payload.tags),
                    owner, actor.username, actor.username, now, now,
                ),
            )
            self._audit(connection, "venue_created", actor.username, venue_id)
            row = connection.execute(f"SELECT {self._VENUE_COLS} FROM venues WHERE id=?", (venue_id,)).fetchone()
            assert row is not None
            venue = self._decode_venue(row)
            venue["floors"] = []
            venue["events"] = []
            venue["assignments"] = []
            return venue

    def get_venue(self, identity: Identity, venue_id: str) -> dict[str, Any] | None:
        """Read a single venue with its floors, events, and active camera assignments if visible."""
        with self._connect() as connection:
            row = self._visible_venue_row(connection, identity, venue_id)
            if row is None:
                return None
            venue = self._decode_venue(row)
            floor_rows = connection.execute(
                f"SELECT {self._FLOOR_COLS} FROM floors WHERE venue_id=? ORDER BY level_order ASC, created_at ASC",
                (venue_id,),
            ).fetchall()
            venue["floors"] = [self._decode_floor(fr) for fr in floor_rows]
            event_rows = connection.execute(
                f"SELECT {self._EVENT_COLS} FROM operational_events WHERE venue_id=? ORDER BY created_at DESC",
                (venue_id,),
            ).fetchall()
            events: list[dict[str, Any]] = []
            for er in event_rows:
                ev = self._decode_event(er)
                ev["bound_sessions"] = self._bound_sessions_for_event(connection, ev["id"])
                events.append(ev)
            venue["events"] = events
            venue["assignments"] = self._hydrate_assignments(
                connection, venue_id=venue_id, identity=identity, include_historical=False,
            )
            return venue

    def update_venue(self, venue_id: str, payload: VenueUpdate, actor: Identity) -> dict[str, Any] | None:
        """Update venue metadata with optimistic version concurrency protection."""
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(f"SELECT {self._VENUE_COLS} FROM venues WHERE id=?", (venue_id,)).fetchone()
            if row is None:
                return None
            current = self._decode_venue(row)
            if payload.expected_version is not None and payload.expected_version != current["version"]:
                raise VenueConflictError("Venue version conflict; reload and retry.")
            new_owner = payload.owner_username if payload.owner_username is not None else current["owner_username"]
            if new_owner != current["owner_username"]:
                if not connection.execute("SELECT 1 FROM users WHERE username=?", (new_owner,)).fetchone():
                    raise ValueError("Unknown venue owner account.")
            new_version = current["version"] + 1
            connection.execute(
                """UPDATE venues
                   SET version=?, name=?, venue_type=?, address=?, timezone=?, description=?,
                       tags=?, owner_username=?, updated_by=?, updated_at=?
                   WHERE id=?""",
                (
                    new_version,
                    payload.name if payload.name is not None else current["name"],
                    payload.venue_type if payload.venue_type is not None else current["venue_type"],
                    payload.address if payload.address is not None else current["address"],
                    payload.timezone if payload.timezone is not None else current["timezone"],
                    payload.description if payload.description is not None else current["description"],
                    json.dumps(payload.tags if payload.tags is not None else current["tags"]),
                    new_owner,
                    actor.username,
                    now,
                    venue_id,
                ),
            )
            self._audit(connection, "venue_updated", actor.username, venue_id)
            updated = connection.execute(f"SELECT {self._VENUE_COLS} FROM venues WHERE id=?", (venue_id,)).fetchone()
            assert updated is not None
            return self._decode_venue(updated)

    def delete_venue(
        self,
        venue_id: str,
        actor: Identity,
        *,
        session_states: Mapping[str, str] | None = None,
        active_camera_ids: set[str] | None = None,
    ) -> bool:
        """Delete a venue if it has no active events or bound active live sessions, cleaning media post-commit."""
        filenames_to_check: list[str] = []
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not connection.execute("SELECT 1 FROM venues WHERE id=?", (venue_id,)).fetchone():
                return False
            active_events = connection.execute(
                "SELECT 1 FROM operational_events WHERE venue_id=? AND status='active' LIMIT 1",
                (venue_id,),
            ).fetchone()
            if active_events is not None:
                raise VenueConflictError("Complete active operational events before deleting this venue.")

            bound_sids = {
                row[0]
                for row in connection.execute(
                    "SELECT session_id FROM operational_event_sessions WHERE venue_id=?",
                    (venue_id,),
                ).fetchall()
            }
            assigned_cids = {
                row[0]
                for row in connection.execute(
                    "SELECT camera_id FROM venue_camera_assignments WHERE venue_id=? AND active=1",
                    (venue_id,),
                ).fetchall()
            }
            if self._has_active_sessions_for_scope(
                connection,
                bound_session_ids=bound_sids,
                assigned_camera_ids=assigned_cids,
                session_states=session_states,
                active_camera_ids=active_camera_ids,
            ):
                raise VenueConflictError("Stop bound active live sessions before deleting this venue.")

            filenames_to_check = [
                row[0]
                for row in connection.execute(
                    """SELECT fi.storage_filename
                       FROM floorplan_images fi
                       JOIN floors f ON f.id = fi.floor_id
                       WHERE f.venue_id=?""",
                    (venue_id,),
                ).fetchall()
            ]
            connection.execute("DELETE FROM venues WHERE id=?", (venue_id,))
            self._audit(connection, "venue_deleted", actor.username, venue_id)

        self._cleanup_unreferenced_files(filenames_to_check)
        return True

    def _cleanup_unreferenced_files(self, candidate_filenames: list[str]) -> None:
        if not candidate_filenames:
            return
        with self._connect() as connection:
            unreferenced: list[str] = []
            for name in set(candidate_filenames):
                still_used = connection.execute(
                    "SELECT 1 FROM floorplan_images WHERE storage_filename=? LIMIT 1",
                    (name,),
                ).fetchone()
                if still_used is None:
                    unreferenced.append(name)
        if unreferenced:
            self._media.delete_files(unreferenced)

    # ------------------------------------------------------------------
    # Floors CRUD
    # ------------------------------------------------------------------

    def list_floors(self, identity: Identity, venue_id: str) -> list[dict[str, Any]]:
        """List floors in a visible venue ordered by level_order."""
        with self._connect() as connection:
            self._require_venue(connection, identity, venue_id)
            rows = connection.execute(
                f"SELECT {self._FLOOR_COLS} FROM floors WHERE venue_id=? ORDER BY level_order ASC, created_at ASC",
                (venue_id,),
            ).fetchall()
            return [self._decode_floor(row) for row in rows]

    def create_floor(self, venue_id: str, payload: FloorCreate, actor: Identity) -> dict[str, Any]:
        """Add a new floor level to an existing venue."""
        floor_id = str(uuid4())
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not connection.execute("SELECT 1 FROM venues WHERE id=?", (venue_id,)).fetchone():
                raise VenueNotFoundError("Venue not found.")
            connection.execute(
                f"""INSERT INTO floors ({self._FLOOR_COLS})
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    floor_id, venue_id, 1, payload.name, payload.level_order, payload.description,
                    None, actor.username, actor.username, now, now,
                ),
            )
            self._audit(connection, "venue_floor_created", actor.username, f"{venue_id}:{floor_id}")
            row = connection.execute(f"SELECT {self._FLOOR_COLS} FROM floors WHERE id=?", (floor_id,)).fetchone()
            assert row is not None
            return self._decode_floor(row)

    def get_floor(self, identity: Identity, venue_id: str, floor_id: str) -> dict[str, Any]:
        """Read floor metadata, active floorplan revision, and active camera assignments."""
        with self._connect() as connection:
            _, floor = self._require_floor(connection, identity, venue_id, floor_id)
            existing_cams = self._existing_camera_ids(connection)
            active_rev: dict[str, Any] | None = None
            if floor["active_revision_id"]:
                rev_row = connection.execute(
                    """SELECT id, floor_id, revision_number, image_id, annotations_json,
                              parent_revision_id, change_kind, note, created_by, created_at
                       FROM floorplan_revisions WHERE id=? AND floor_id=?""",
                    (floor["active_revision_id"], floor_id),
                ).fetchone()
                if rev_row is not None:
                    active_rev = self._hydrate_revision(
                        connection, rev_row, venue_id=venue_id, existing_cameras=existing_cams,
                    )
            floor["active_revision"] = active_rev
            floor["assignments"] = self._hydrate_assignments(
                connection, venue_id=venue_id, identity=identity, floor_id=floor_id, include_historical=False,
            )
            return floor

    def update_floor(
        self,
        venue_id: str,
        floor_id: str,
        payload: FloorUpdate,
        actor: Identity,
    ) -> dict[str, Any]:
        """Update floor metadata with optimistic version concurrency."""
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                f"SELECT {self._FLOOR_COLS} FROM floors WHERE id=? AND venue_id=?",
                (floor_id, venue_id),
            ).fetchone()
            if row is None:
                raise VenueNotFoundError("Floor not found.")
            current = self._decode_floor(row)
            if payload.expected_version is not None and payload.expected_version != current["version"]:
                raise VenueConflictError("Floor version conflict; reload and retry.")
            new_version = current["version"] + 1
            connection.execute(
                """UPDATE floors
                   SET version=?, name=?, level_order=?, description=?, updated_by=?, updated_at=?
                   WHERE id=? AND venue_id=?""",
                (
                    new_version,
                    payload.name if payload.name is not None else current["name"],
                    payload.level_order if payload.level_order is not None else current["level_order"],
                    payload.description if payload.description is not None else current["description"],
                    actor.username,
                    now,
                    floor_id,
                    venue_id,
                ),
            )
            self._audit(connection, "venue_floor_updated", actor.username, f"{venue_id}:{floor_id}")
            updated = connection.execute(f"SELECT {self._FLOOR_COLS} FROM floors WHERE id=?", (floor_id,)).fetchone()
            assert updated is not None
            return self._decode_floor(updated)

    def delete_floor(
        self,
        venue_id: str,
        floor_id: str,
        actor: Identity,
        *,
        session_states: Mapping[str, str] | None = None,
        active_camera_ids: set[str] | None = None,
    ) -> bool:
        """Delete a floor if it has no active events or bound active live sessions, cleaning media post-commit."""
        filenames_to_check: list[str] = []
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT 1 FROM floors WHERE id=? AND venue_id=?",
                (floor_id, venue_id),
            ).fetchone()
            if row is None:
                return False

            active_event = connection.execute(
                "SELECT 1 FROM operational_events WHERE venue_id=? AND floor_id=? AND status='active' LIMIT 1",
                (venue_id, floor_id),
            ).fetchone()
            if active_event is not None:
                raise VenueConflictError("Complete active operational events on this floor before deleting it.")

            bound_sids = {
                r[0]
                for r in connection.execute(
                    """SELECT s.session_id
                       FROM operational_event_sessions s
                       LEFT JOIN operational_events e ON e.id = s.event_id
                       WHERE s.floor_id=? OR e.floor_id=?""",
                    (floor_id, floor_id),
                ).fetchall()
            }
            assigned_cids = {
                r[0]
                for r in connection.execute(
                    "SELECT camera_id FROM venue_camera_assignments WHERE floor_id=? AND active=1",
                    (floor_id,),
                ).fetchall()
            }
            if self._has_active_sessions_for_scope(
                connection,
                bound_session_ids=bound_sids,
                assigned_camera_ids=assigned_cids,
                session_states=session_states,
                active_camera_ids=active_camera_ids,
            ):
                raise VenueConflictError("Stop bound active live sessions before deleting this floor.")

            filenames_to_check = [
                r[0]
                for r in connection.execute(
                    "SELECT storage_filename FROM floorplan_images WHERE floor_id=?",
                    (floor_id,),
                ).fetchall()
            ]
            connection.execute("DELETE FROM floors WHERE id=? AND venue_id=?", (floor_id, venue_id))
            self._audit(connection, "venue_floor_deleted", actor.username, f"{venue_id}:{floor_id}")

        self._cleanup_unreferenced_files(filenames_to_check)
        return True

    # ------------------------------------------------------------------
    # Floorplan Images & Immutable Revisions
    # ------------------------------------------------------------------

    def upload_floorplan(
        self,
        venue_id: str,
        floor_id: str,
        raw_bytes: bytes,
        actor: Identity,
        *,
        content_type: str | None = None,
        original_filename: str | None = None,
        expected_revision_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Validate, re-encode, persist a floorplan image, and append an immutable revision."""
        normalized_note = normalize_text(note, max_length=300)
        with self._connect() as connection:
            floor_row = connection.execute(
                "SELECT active_revision_id FROM floors WHERE id=? AND venue_id=?",
                (floor_id, venue_id),
            ).fetchone()
            if floor_row is None:
                raise VenueNotFoundError("Floor not found.")
            if expected_revision_id is not None and expected_revision_id != floor_row[0]:
                raise VenueConflictError("Floorplan revision conflict; reload before uploading.")

        saved = self._media.save(
            raw_bytes,
            content_type=content_type,
            original_filename=original_filename,
        )
        now = time.time()
        rev_id = str(uuid4())
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                floor_row = connection.execute(
                    "SELECT active_revision_id FROM floors WHERE id=? AND venue_id=?",
                    (floor_id, venue_id),
                ).fetchone()
                if floor_row is None:
                    raise VenueNotFoundError("Floor not found.")
                parent_rev_id = floor_row[0]
                if expected_revision_id is not None and expected_revision_id != parent_rev_id:
                    raise VenueConflictError("Floorplan revision conflict; reload before uploading.")

                max_row = connection.execute(
                    "SELECT COALESCE(MAX(revision_number), 0) FROM floorplan_revisions WHERE floor_id=?",
                    (floor_id,),
                ).fetchone()
                next_rev_num = int(max_row[0]) + 1

                annotations = _default_annotations()
                if parent_rev_id:
                    prev_row = connection.execute(
                        "SELECT annotations_json FROM floorplan_revisions WHERE id=? AND floor_id=?",
                        (parent_rev_id, floor_id),
                    ).fetchone()
                    if prev_row is not None:
                        annotations = _normalize_annotations_payload(prev_row[0])

                connection.execute(
                    """INSERT INTO floorplan_images
                       (id, floor_id, storage_filename, media_type, width_px, height_px,
                        byte_size, sha256, original_filename, uploaded_by, uploaded_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        saved.image_id, floor_id, saved.storage_filename, saved.media_type,
                        saved.width_px, saved.height_px, saved.byte_size, saved.sha256,
                        saved.original_filename, actor.username, now,
                    ),
                )
                connection.execute(
                    """INSERT INTO floorplan_revisions
                       (id, floor_id, revision_number, image_id, annotations_json,
                        parent_revision_id, change_kind, note, created_by, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        rev_id, floor_id, next_rev_num, saved.image_id,
                        json.dumps(annotations), parent_rev_id, "image_upload",
                        normalized_note, actor.username, now,
                    ),
                )
                connection.execute(
                    "UPDATE floors SET active_revision_id=?, updated_by=?, updated_at=? WHERE id=?",
                    (rev_id, actor.username, now, floor_id),
                )
                self._audit(connection, "venue_floorplan_uploaded", actor.username, f"{floor_id}:{rev_id}")
                rev_row = connection.execute(
                    """SELECT id, floor_id, revision_number, image_id, annotations_json,
                              parent_revision_id, change_kind, note, created_by, created_at
                       FROM floorplan_revisions WHERE id=?""",
                    (rev_id,),
                ).fetchone()
                assert rev_row is not None
                return self._hydrate_revision(connection, rev_row, venue_id=venue_id)
        except Exception:
            self._media.delete_files([saved.storage_filename])
            raise

    def save_floorplan_annotations(
        self,
        venue_id: str,
        floor_id: str,
        payload: FloorplanAnnotationsUpdate,
        actor: Identity,
    ) -> dict[str, Any]:
        """Append an immutable floorplan revision updating zones, camera markers, and notes."""
        now = time.time()
        rev_id = str(uuid4())
        annotations_dict = {
            "zones": [z.model_dump(mode="json") for z in payload.zones],
            "camera_markers": [m.model_dump(mode="json") for m in payload.camera_markers],
            "counting_lines": [line.model_dump(mode="json") for line in payload.counting_lines],
            "scale_reference": payload.scale_reference,
            "fov_disclaimer": FOV_DISCLAIMER,
        }
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            floor_row = connection.execute(
                "SELECT active_revision_id FROM floors WHERE id=? AND venue_id=?",
                (floor_id, venue_id),
            ).fetchone()
            if floor_row is None:
                raise VenueNotFoundError("Floor not found.")
            parent_rev_id = floor_row[0]
            if payload.expected_revision_id is not None and payload.expected_revision_id != parent_rev_id:
                raise VenueConflictError("Floorplan revision conflict; reload before saving annotations.")

            current_image_id: str | None = None
            if parent_rev_id:
                prev_row = connection.execute(
                    "SELECT image_id FROM floorplan_revisions WHERE id=? AND floor_id=?",
                    (parent_rev_id, floor_id),
                ).fetchone()
                if prev_row is not None:
                    current_image_id = prev_row[0]

            max_row = connection.execute(
                "SELECT COALESCE(MAX(revision_number), 0) FROM floorplan_revisions WHERE floor_id=?",
                (floor_id,),
            ).fetchone()
            next_rev_num = int(max_row[0]) + 1

            connection.execute(
                """INSERT INTO floorplan_revisions
                   (id, floor_id, revision_number, image_id, annotations_json,
                    parent_revision_id, change_kind, note, created_by, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    rev_id, floor_id, next_rev_num, current_image_id,
                    json.dumps(annotations_dict), parent_rev_id, "annotations_update",
                    payload.note, actor.username, now,
                ),
            )
            connection.execute(
                "UPDATE floors SET active_revision_id=?, updated_by=?, updated_at=? WHERE id=?",
                (rev_id, actor.username, now, floor_id),
            )
            self._audit(connection, "venue_floorplan_annotations_saved", actor.username, f"{floor_id}:{rev_id}")
            rev_row = connection.execute(
                """SELECT id, floor_id, revision_number, image_id, annotations_json,
                          parent_revision_id, change_kind, note, created_by, created_at
                   FROM floorplan_revisions WHERE id=?""",
                (rev_id,),
            ).fetchone()
            assert rev_row is not None
            return self._hydrate_revision(connection, rev_row, venue_id=venue_id)

    def get_floorplan(self, identity: Identity, venue_id: str, floor_id: str) -> dict[str, Any]:
        """Return active floorplan revision and revision history for a visible floor."""
        with self._connect() as connection:
            _, floor = self._require_floor(connection, identity, venue_id, floor_id)
            existing_cams = self._existing_camera_ids(connection)
            rev_rows = connection.execute(
                """SELECT id, floor_id, revision_number, image_id, annotations_json,
                          parent_revision_id, change_kind, note, created_by, created_at
                   FROM floorplan_revisions
                   WHERE floor_id=?
                   ORDER BY revision_number DESC""",
                (floor_id,),
            ).fetchall()
            revisions = [
                self._hydrate_revision(connection, r, venue_id=venue_id, existing_cameras=existing_cams)
                for r in rev_rows
            ]
            active_revision = next((r for r in revisions if r["id"] == floor["active_revision_id"]), None)
            return {
                "venue_id": venue_id,
                "floor_id": floor_id,
                "active_revision_id": floor["active_revision_id"],
                "active_revision": active_revision,
                "revisions": revisions,
                "fov_disclaimer": FOV_DISCLAIMER,
            }

    def list_floorplan_revisions(self, identity: Identity, venue_id: str, floor_id: str) -> list[dict[str, Any]]:
        """List all immutable revisions for a floor ordered newest first."""
        return self.get_floorplan(identity, venue_id, floor_id)["revisions"]

    def get_floorplan_revision(
        self,
        identity: Identity,
        venue_id: str,
        floor_id: str,
        revision_id: str,
    ) -> dict[str, Any]:
        """Read one specific immutable floorplan revision."""
        with self._connect() as connection:
            self._require_floor(connection, identity, venue_id, floor_id)
            rev_row = connection.execute(
                """SELECT id, floor_id, revision_number, image_id, annotations_json,
                          parent_revision_id, change_kind, note, created_by, created_at
                   FROM floorplan_revisions WHERE id=? AND floor_id=?""",
                (revision_id, floor_id),
            ).fetchone()
            if rev_row is None:
                raise VenueNotFoundError("Floorplan revision not found.")
            return self._hydrate_revision(connection, rev_row, venue_id=venue_id)

    def resolve_floorplan_image(
        self,
        identity: Identity,
        venue_id: str,
        floor_id: str,
        *,
        revision_id: str | None = None,
    ) -> tuple[Path, str]:
        """Resolve a floorplan image path on disk and its validated MIME type."""
        with self._connect() as connection:
            _, floor = self._require_floor(connection, identity, venue_id, floor_id)
            target_rev_id = revision_id or floor["active_revision_id"]
            if not target_rev_id:
                raise VenueNotFoundError("Floorplan image not found.")
            rev_row = connection.execute(
                "SELECT image_id FROM floorplan_revisions WHERE id=? AND floor_id=?",
                (target_rev_id, floor_id),
            ).fetchone()
            if rev_row is None or not rev_row[0]:
                raise VenueNotFoundError("Floorplan image not found.")
            img_row = connection.execute(
                "SELECT storage_filename, media_type FROM floorplan_images WHERE id=? AND floor_id=?",
                (rev_row[0], floor_id),
            ).fetchone()
            if img_row is None:
                raise VenueNotFoundError("Floorplan image not found.")
            storage_filename, media_type = img_row[0], img_row[1]
        return self._media.resolve_path(storage_filename), media_type

    # ------------------------------------------------------------------
    # Camera Assignments (Historical Preservation)
    # ------------------------------------------------------------------

    def list_assignments(
        self,
        identity: Identity,
        venue_id: str,
        *,
        floor_id: str | None = None,
        include_historical: bool = False,
    ) -> list[dict[str, Any]]:
        """List camera assignments for a venue or floor, hydrating deleted-camera status."""
        with self._connect() as connection:
            if floor_id is not None:
                self._require_floor(connection, identity, venue_id, floor_id)
            else:
                self._require_venue(connection, identity, venue_id)
            return self._hydrate_assignments(
                connection,
                venue_id=venue_id,
                identity=identity,
                floor_id=floor_id,
                include_historical=include_historical,
            )

    def assign_camera(
        self,
        venue_id: str,
        floor_id: str,
        payload: CameraAssignmentCreate,
        actor: Identity,
    ) -> dict[str, Any]:
        """Assign an existing registered camera to a venue floor (active = 1)."""
        assignment_id = str(uuid4())
        camera_id = str(payload.camera_id)
        event_id = str(payload.event_id) if payload.event_id is not None else None
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not connection.execute(
                "SELECT 1 FROM floors WHERE id=? AND venue_id=?",
                (floor_id, venue_id),
            ).fetchone():
                raise VenueNotFoundError("Floor not found.")

            cam_row = connection.execute(
                "SELECT id, display_name FROM cameras WHERE id=?",
                (camera_id,),
            ).fetchone()
            if cam_row is None:
                raise VenueNotFoundError("Camera not found.")

            if event_id is not None:
                ev_row = connection.execute(
                    "SELECT floor_id FROM operational_events WHERE id=? AND venue_id=?",
                    (event_id, venue_id),
                ).fetchone()
                if ev_row is None:
                    raise VenueNotFoundError("Operational event not found.")
                if ev_row[0] is not None and ev_row[0] != floor_id:
                    raise VenueConflictError("Operational event belongs to a different floor.")

            existing_active = connection.execute(
                "SELECT floor_id FROM venue_camera_assignments WHERE camera_id=? AND active=1 LIMIT 1",
                (camera_id,),
            ).fetchone()
            if existing_active is not None:
                raise VenueConflictError("Camera already has an active floor assignment; unassign it first.")

            connection.execute(
                """INSERT INTO venue_camera_assignments
                   (id, venue_id, floor_id, camera_id, camera_name_snapshot, event_id,
                    label, notes, active, assigned_by, assigned_at, unassigned_by, unassigned_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, NULL, NULL)""",
                (
                    assignment_id, venue_id, floor_id, camera_id, cam_row[1], event_id,
                    payload.label, payload.notes, actor.username, now,
                ),
            )
            self._audit(
                connection,
                "venue_camera_assigned",
                actor.username,
                f"{venue_id}:{floor_id}:{camera_id}",
            )
            items = self._hydrate_assignments(
                connection, venue_id=venue_id, identity=actor, floor_id=floor_id, include_historical=False,
            )
            created = next(item for item in items if item["id"] == assignment_id)
            return created

    def unassign_camera(
        self,
        venue_id: str,
        floor_id: str,
        target_id: str,
        actor: Identity,
    ) -> dict[str, Any]:
        """Soft-unassign a camera assignment (active = 0), preserving historical provenance."""
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not connection.execute(
                "SELECT 1 FROM floors WHERE id=? AND venue_id=?",
                (floor_id, venue_id),
            ).fetchone():
                raise VenueNotFoundError("Floor not found.")

            row = connection.execute(
                """SELECT id, camera_id FROM venue_camera_assignments
                   WHERE venue_id=? AND floor_id=? AND active=1 AND (id=? OR camera_id=?)
                   LIMIT 1""",
                (venue_id, floor_id, target_id, target_id),
            ).fetchone()
            if row is None:
                raise VenueNotFoundError("Active camera assignment not found.")
            assignment_id, camera_id = row[0], row[1]
            connection.execute(
                """UPDATE venue_camera_assignments
                   SET active=0, unassigned_by=?, unassigned_at=?
                   WHERE id=?""",
                (actor.username, now, assignment_id),
            )
            self._audit(
                connection,
                "venue_camera_unassigned",
                actor.username,
                f"{venue_id}:{floor_id}:{camera_id}",
            )
            items = self._hydrate_assignments(
                connection, venue_id=venue_id, identity=actor, floor_id=floor_id, include_historical=True,
            )
            return next(item for item in items if item["id"] == assignment_id)

    # ------------------------------------------------------------------
    # Operational Events, Transitions, & Session Bindings
    # ------------------------------------------------------------------

    def list_events(
        self,
        identity: Identity,
        venue_id: str,
        *,
        status: str | None = None,
        floor_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List operational events in a visible venue."""
        with self._connect() as connection:
            self._require_venue(connection, identity, venue_id)
            clauses = ["venue_id=?"]
            params: list[Any] = [venue_id]
            if status is not None:
                clauses.append("status=?")
                params.append(status)
            if floor_id is not None:
                clauses.append("floor_id=?")
                params.append(floor_id)
            rows = connection.execute(
                f"SELECT {self._EVENT_COLS} FROM operational_events WHERE {' AND '.join(clauses)} ORDER BY created_at DESC",
                params,
            ).fetchall()
            events: list[dict[str, Any]] = []
            for row in rows:
                ev = self._decode_event(row)
                ev["bound_sessions"] = self._bound_sessions_for_event(connection, ev["id"])
                events.append(ev)
            return events

    def create_event(self, venue_id: str, payload: OperationalEventCreate, actor: Identity) -> dict[str, Any]:
        """Create a planned operational event for a venue (optionally scoped to a floor)."""
        event_id = str(uuid4())
        floor_id = str(payload.floor_id) if payload.floor_id is not None else None
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            venue_row = connection.execute(
                "SELECT owner_username FROM venues WHERE id=?",
                (venue_id,),
            ).fetchone()
            if venue_row is None:
                raise VenueNotFoundError("Venue not found.")
            if floor_id is not None:
                if not connection.execute(
                    "SELECT 1 FROM floors WHERE id=? AND venue_id=?",
                    (floor_id, venue_id),
                ).fetchone():
                    raise VenueNotFoundError("Floor not found.")
            connection.execute(
                f"""INSERT INTO operational_events ({self._EVENT_COLS})
                    VALUES (?, ?, ?, 1, ?, ?, 'planned', ?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?)""",
                (
                    event_id, venue_id, floor_id, payload.name, payload.description,
                    payload.starts_at, payload.ends_at, payload.expected_attendance,
                    venue_row[0], actor.username, actor.username, now, now,
                ),
            )
            self._audit(connection, "venue_event_created", actor.username, f"{venue_id}:{event_id}")
            row = connection.execute(
                f"SELECT {self._EVENT_COLS} FROM operational_events WHERE id=?",
                (event_id,),
            ).fetchone()
            assert row is not None
            ev = self._decode_event(row)
            ev["bound_sessions"] = []
            return ev

    def get_event(self, identity: Identity, venue_id: str, event_id: str) -> dict[str, Any]:
        """Read a single operational event with bound sessions."""
        with self._connect() as connection:
            _, ev = self._require_event(connection, identity, venue_id, event_id)
            ev["bound_sessions"] = self._bound_sessions_for_event(connection, event_id)
            return ev

    def update_event(
        self,
        venue_id: str,
        event_id: str,
        payload: OperationalEventUpdate,
        actor: Identity,
    ) -> dict[str, Any]:
        """Update operational event metadata with optimistic version concurrency."""
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                f"SELECT {self._EVENT_COLS} FROM operational_events WHERE id=? AND venue_id=?",
                (event_id, venue_id),
            ).fetchone()
            if row is None:
                raise VenueNotFoundError("Operational event not found.")
            current = self._decode_event(row)
            if payload.expected_version is not None and payload.expected_version != current["version"]:
                raise VenueConflictError("Operational event version conflict; reload and retry.")

            next_floor = (
                str(payload.floor_id)
                if payload.floor_id is not None
                else (None if "floor_id" in payload.model_fields_set else current["floor_id"])
            )
            if next_floor is not None:
                if not connection.execute(
                    "SELECT 1 FROM floors WHERE id=? AND venue_id=?",
                    (next_floor, venue_id),
                ).fetchone():
                    raise VenueNotFoundError("Floor not found.")

            next_starts = payload.starts_at if payload.starts_at is not None else current["starts_at"]
            next_ends = payload.ends_at if payload.ends_at is not None else current["ends_at"]
            if next_starts is not None and next_ends is not None and next_ends < next_starts:
                raise ValueError("ends_at must be greater than or equal to starts_at.")

            new_version = current["version"] + 1
            connection.execute(
                """UPDATE operational_events
                   SET version=?, name=?, floor_id=?, description=?, starts_at=?, ends_at=?,
                       expected_attendance=?, updated_by=?, updated_at=?
                   WHERE id=? AND venue_id=?""",
                (
                    new_version,
                    payload.name if payload.name is not None else current["name"],
                    next_floor,
                    payload.description if payload.description is not None else current["description"],
                    next_starts,
                    next_ends,
                    (
                        payload.expected_attendance
                        if payload.expected_attendance is not None
                        else current["expected_attendance"]
                    ),
                    actor.username,
                    now,
                    event_id,
                    venue_id,
                ),
            )
            self._audit(connection, "venue_event_updated", actor.username, f"{venue_id}:{event_id}")
            updated = connection.execute(
                f"SELECT {self._EVENT_COLS} FROM operational_events WHERE id=?",
                (event_id,),
            ).fetchone()
            assert updated is not None
            ev = self._decode_event(updated)
            ev["bound_sessions"] = self._bound_sessions_for_event(connection, event_id)
            return ev

    def transition_event(
        self,
        identity: Identity,
        venue_id: str,
        event_id: str,
        payload: OperationalEventTransition,
    ) -> dict[str, Any]:
        """Transition an operational event between planned -> active -> completed (or planned -> cancelled)."""
        now = time.time()
        allowed_transitions: dict[str, set[str]] = {
            "planned": {"active", "cancelled"},
            "active": {"completed"},
            "completed": set(),
            "cancelled": set(),
        }
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            _, current = self._require_event(connection, identity, venue_id, event_id)
            if payload.expected_version is not None and payload.expected_version != current["version"]:
                raise VenueConflictError("Operational event version conflict; reload and retry.")
            if payload.status not in allowed_transitions.get(current["status"], set()):
                raise VenueConflictError(
                    f"Cannot transition operational event from '{current['status']}' to '{payload.status}'."
                )

            activated_at = now if payload.status == "active" else current["activated_at"]
            completed_at = now if payload.status == "completed" else current["completed_at"]
            new_version = current["version"] + 1
            connection.execute(
                """UPDATE operational_events
                   SET version=?, status=?, activated_at=?, completed_at=?, updated_by=?, updated_at=?
                   WHERE id=? AND venue_id=?""",
                (
                    new_version, payload.status, activated_at, completed_at,
                    identity.username, now, event_id, venue_id,
                ),
            )
            self._audit(
                connection,
                f"venue_event_{payload.status}",
                identity.username,
                f"{venue_id}:{event_id}",
            )
            updated = connection.execute(
                f"SELECT {self._EVENT_COLS} FROM operational_events WHERE id=?",
                (event_id,),
            ).fetchone()
            assert updated is not None
            ev = self._decode_event(updated)
            ev["bound_sessions"] = self._bound_sessions_for_event(connection, event_id)
            return ev

    def bind_event_session(
        self,
        identity: Identity,
        venue_id: str,
        event_id: str,
        *,
        session_id: str,
        camera_id: str | None = None,
    ) -> dict[str, Any]:
        """Bind an authorized live session to an operational event."""
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            _, ev = self._require_event(connection, identity, venue_id, event_id)
            if ev["status"] in {"completed", "cancelled"}:
                raise VenueConflictError("Cannot bind live sessions to a completed or cancelled event.")
            connection.execute(
                """INSERT OR REPLACE INTO operational_event_sessions
                   (event_id, session_id, venue_id, floor_id, camera_id, bound_by, bound_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (event_id, session_id, venue_id, ev["floor_id"], camera_id, identity.username, now),
            )
            self._audit(
                connection,
                "venue_event_session_bound",
                identity.username,
                f"{event_id}:{session_id}",
            )
            ev["bound_sessions"] = self._bound_sessions_for_event(connection, event_id)
            return ev

    def unbind_event_session(
        self,
        identity: Identity,
        venue_id: str,
        event_id: str,
        session_id: str,
    ) -> bool:
        """Remove a live session binding from an operational event."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._require_event(connection, identity, venue_id, event_id)
            cursor = connection.execute(
                "DELETE FROM operational_event_sessions WHERE event_id=? AND session_id=?",
                (event_id, session_id),
            )
            if cursor.rowcount == 0:
                return False
            self._audit(
                connection,
                "venue_event_session_unbound",
                identity.username,
                f"{event_id}:{session_id}",
            )
            return True

    def delete_event(
        self,
        venue_id: str,
        event_id: str,
        actor: Identity,
        *,
        session_states: Mapping[str, str] | None = None,
        active_camera_ids: set[str] | None = None,
    ) -> bool:
        """Delete an operational event unless it is active or has bound active live sessions."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status FROM operational_events WHERE id=? AND venue_id=?",
                (event_id, venue_id),
            ).fetchone()
            if row is None:
                return False
            if row[0] == "active":
                raise VenueConflictError("Complete the active operational event before deleting it.")
            bound_sids = {
                r[0]
                for r in connection.execute(
                    "SELECT session_id FROM operational_event_sessions WHERE event_id=?",
                    (event_id,),
                ).fetchall()
            }
            assigned_cids = {
                r[0]
                for r in connection.execute(
                    "SELECT camera_id FROM venue_camera_assignments WHERE event_id=? AND active=1",
                    (event_id,),
                ).fetchall()
            }
            if self._has_active_sessions_for_scope(
                connection,
                bound_session_ids=bound_sids,
                assigned_camera_ids=assigned_cids,
                session_states=session_states,
                active_camera_ids=active_camera_ids,
            ):
                raise VenueConflictError("Stop bound active live sessions before deleting this event.")
            connection.execute("DELETE FROM operational_events WHERE id=? AND venue_id=?", (event_id, venue_id))
            self._audit(connection, "venue_event_deleted", actor.username, f"{venue_id}:{event_id}")
            return True

    # ------------------------------------------------------------------
    # Camera Filtering & Monitoring Context
    # ------------------------------------------------------------------

    def resolve_camera_filter_ids(
        self,
        identity: Identity,
        *,
        venue_id: str | None = None,
        floor_id: str | None = None,
        event_id: str | None = None,
    ) -> set[str]:
        """Validate entity visibility and return matching active camera IDs for GET /api/cameras."""
        with self._connect() as connection:
            if venue_id is not None:
                self._require_venue(connection, identity, venue_id)

            if floor_id is not None:
                if venue_id is not None:
                    self._require_floor(connection, identity, venue_id, floor_id)
                else:
                    row = connection.execute(
                        "SELECT venue_id FROM floors WHERE id=?",
                        (floor_id,),
                    ).fetchone()
                    if row is None:
                        raise VenueNotFoundError("Floor not found.")
                    self._require_venue(connection, identity, row[0])

            if event_id is not None:
                if venue_id is not None:
                    _, ev = self._require_event(connection, identity, venue_id, event_id)
                else:
                    row = connection.execute(
                        "SELECT venue_id, floor_id FROM operational_events WHERE id=?",
                        (event_id,),
                    ).fetchone()
                    if row is None:
                        raise VenueNotFoundError("Operational event not found.")
                    self._require_venue(connection, identity, row[0])
                    ev = {"venue_id": row[0], "floor_id": row[1]}
                if floor_id is not None and ev["floor_id"] is not None and ev["floor_id"] != floor_id:
                    raise VenueNotFoundError("Operational event does not belong to the specified floor.")

            sets: list[set[str]] = []
            if venue_id is not None or floor_id is not None:
                clauses = ["active = 1"]
                params: list[Any] = []
                if venue_id is not None:
                    clauses.append("venue_id = ?")
                    params.append(venue_id)
                if floor_id is not None:
                    clauses.append("floor_id = ?")
                    params.append(floor_id)
                cam_rows = connection.execute(
                    f"SELECT DISTINCT camera_id FROM venue_camera_assignments WHERE {' AND '.join(clauses)}",
                    params,
                ).fetchall()
                sets.append({r[0] for r in cam_rows})

            if event_id is not None:
                event_cams: set[str] = set()
                assign_rows = connection.execute(
                    "SELECT DISTINCT camera_id FROM venue_camera_assignments WHERE event_id=? AND active=1",
                    (event_id,),
                ).fetchall()
                event_cams.update(r[0] for r in assign_rows)
                session_rows = connection.execute(
                    """SELECT DISTINCT camera_id FROM operational_event_sessions
                       WHERE event_id=? AND camera_id IS NOT NULL""",
                    (event_id,),
                ).fetchall()
                event_cams.update(r[0] for r in session_rows)
                sets.append(event_cams)

            if not sets:
                return set()
            result = sets[0]
            for extra in sets[1:]:
                result &= extra
            return result

    def monitoring_context(
        self,
        identity: Identity,
        venue_id: str,
        *,
        floor_id: str | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        """Load isolated per-venue/floor/event monitoring metadata without cross-camera summation."""
        with self._connect() as connection:
            venue = self._require_venue(connection, identity, venue_id)
            if floor_id is not None:
                self._require_floor(connection, identity, venue_id, floor_id)
            if event_id is not None:
                _, ev = self._require_event(connection, identity, venue_id, event_id)
                if floor_id is not None and ev["floor_id"] is not None and ev["floor_id"] != floor_id:
                    raise VenueNotFoundError("Operational event does not belong to the specified floor.")

            existing_cams = self._existing_camera_ids(connection)
            floor_clauses = ["venue_id=?"]
            floor_params: list[Any] = [venue_id]
            if floor_id is not None:
                floor_clauses.append("id=?")
                floor_params.append(floor_id)
            floor_rows = connection.execute(
                f"SELECT {self._FLOOR_COLS} FROM floors WHERE {' AND '.join(floor_clauses)} "
                "ORDER BY level_order ASC, created_at ASC",
                floor_params,
            ).fetchall()
            floors: list[dict[str, Any]] = []
            for fr in floor_rows:
                fl = self._decode_floor(fr)
                active_rev = None
                if fl["active_revision_id"]:
                    rev_row = connection.execute(
                        """SELECT id, floor_id, revision_number, image_id, annotations_json,
                                  parent_revision_id, change_kind, note, created_by, created_at
                           FROM floorplan_revisions WHERE id=?""",
                        (fl["active_revision_id"],),
                    ).fetchone()
                    if rev_row is not None:
                        active_rev = self._hydrate_revision(
                            connection, rev_row, venue_id=venue_id, existing_cameras=existing_cams,
                        )
                fl["active_revision"] = active_rev
                floors.append(fl)

            ev_clauses = ["venue_id=?"]
            ev_params: list[Any] = [venue_id]
            if event_id is not None:
                ev_clauses.append("id=?")
                ev_params.append(event_id)
            elif floor_id is not None:
                ev_clauses.append("(floor_id=? OR floor_id IS NULL)")
                ev_params.append(floor_id)
            event_rows = connection.execute(
                f"SELECT {self._EVENT_COLS} FROM operational_events WHERE {' AND '.join(ev_clauses)} "
                "ORDER BY created_at DESC",
                ev_params,
            ).fetchall()
            events: list[dict[str, Any]] = []
            for er in event_rows:
                ev = self._decode_event(er)
                ev["bound_sessions"] = self._bound_sessions_for_event(connection, ev["id"])
                events.append(ev)

            assignments = self._hydrate_assignments(
                connection, venue_id=venue_id, identity=identity, floor_id=floor_id, include_historical=False,
            )
            if event_id is not None:
                bound_cids = {
                    s["camera_id"] for ev in events for s in ev["bound_sessions"] if s.get("camera_id")
                }
                assignments = [
                    a for a in assignments if a["event_id"] == event_id or a["camera_id"] in bound_cids
                ]

            return {
                "venue": venue,
                "floors": floors,
                "events": events,
                "assignments": assignments,
                "notice": VENUE_MONITORING_NOTICE,
                "fov_disclaimer": FOV_DISCLAIMER,
            }
