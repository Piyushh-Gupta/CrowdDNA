"""Queue revision and bounded measurement persistence in the ownership database."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
import json
import math
import sqlite3
import time
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from crowdflow_dna.queueing.schemas import (
    MAX_QUEUE_EVENTS,
    MAX_QUEUE_SAMPLES,
    QueueDefinition,
    QueueEvidenceStatus,
    QueueSession,
    QueueSessionReport,
    QueueUpdate,
    QueueWrite,
)

if TYPE_CHECKING:
    from crowdflow_dna.api.security import Identity

QUEUE_SCHEMA_VERSION = 1
MAX_ACTIVE_QUEUES_PER_CAMERA = 4
MAX_QUEUES_PER_CAMERA = 40
MAX_QUEUES = 400
MAX_QUEUE_REVISIONS = 64
MAX_RUNS_PER_QUEUE = 16
MAX_QUEUE_RUNS = 128
MAX_SNAPSHOT_BYTES = 768 * 1024
ACTIVE_WRITE_BUSY_MS = 25

QUEUE_SCHEMA = """
CREATE TABLE IF NOT EXISTS queue_definitions (
    id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    retired INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS queue_camera_idx ON queue_definitions(camera_id, retired);

CREATE TABLE IF NOT EXISTS queue_retired_cameras (
    camera_id TEXT PRIMARY KEY,
    owner_username TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS queue_preserve_camera_owner BEFORE DELETE ON cameras
WHEN EXISTS (SELECT 1 FROM queue_definitions WHERE camera_id = OLD.id)
BEGIN
    INSERT OR REPLACE INTO queue_retired_cameras(camera_id, owner_username) VALUES (OLD.id, OLD.owner_username);
END;

CREATE TABLE IF NOT EXISTS queue_revisions (
    queue_id TEXT NOT NULL REFERENCES queue_definitions(id),
    revision INTEGER NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (queue_id, revision)
);

CREATE TABLE IF NOT EXISTS queue_measurements (
    queue_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    started_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    sample_time REAL NOT NULL,
    finished INTEGER NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (queue_id, revision, session_id),
    FOREIGN KEY (queue_id, revision) REFERENCES queue_revisions(queue_id, revision)
);
CREATE INDEX IF NOT EXISTS queue_measurement_history_idx ON queue_measurements(queue_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS queue_measurement_recent_idx ON queue_measurements(updated_at DESC);
CREATE INDEX IF NOT EXISTS queue_measurement_session_idx ON queue_measurements(session_id);
"""

_CURRENT = """
    SELECT r.body FROM queue_definitions q
    JOIN queue_revisions r ON r.queue_id = q.id AND r.revision = q.revision
    JOIN cameras c ON c.id = q.camera_id
"""

_SESSION_PERMITS = "(? = 'admin' OR (coalesce(c.owner_username, archived.owner_username) = ? AND o.username = ?))"


class QueueNotFoundError(LookupError):
    """A queue or its linked camera or venue is unavailable to the caller."""


class QueueConflictError(ValueError):
    """A queue edit conflicts with immutable provenance or a retention limit."""


class QueueStore:
    """Keep configuration revisions separate from bounded measured results."""

    def __init__(
        self,
        connect: Callable[[], AbstractContextManager[sqlite3.Connection]],
        audit: Callable[[sqlite3.Connection, str, str | None, str | None], None],
    ) -> None:
        self._connect = connect
        self._audit = audit

    @staticmethod
    def _camera_source(connection: sqlite3.Connection, identity: Identity, camera_id: str) -> str | None:
        row = connection.execute(
            "SELECT source_id FROM cameras WHERE id=? AND (?='admin' OR owner_username=?)",
            (camera_id, identity.role, identity.username),
        ).fetchone()
        return row[0] if row is not None else None

    @staticmethod
    def _validate_context(connection: sqlite3.Connection, identity: Identity, change: QueueWrite) -> None:
        if change.venue_id is None:
            return
        venue_id = str(change.venue_id)
        floor_id = str(change.floor_id) if change.floor_id is not None else None
        authorized = connection.execute(
            "SELECT 1 FROM venues WHERE id=? AND (?='admin' OR owner_username=?)",
            (venue_id, identity.role, identity.username),
        ).fetchone()
        if authorized is None:
            raise QueueNotFoundError("Venue not found.")
        if floor_id is not None and connection.execute(
            "SELECT 1 FROM floors WHERE id=? AND venue_id=?", (floor_id, venue_id),
        ).fetchone() is None:
            raise QueueNotFoundError("Floor not found in the venue.")
        if change.event_id is not None:
            event = connection.execute(
                "SELECT floor_id FROM operational_events WHERE id=? AND venue_id=?",
                (str(change.event_id), venue_id),
            ).fetchone()
            if event is None or (floor_id is not None and event[0] not in {None, floor_id}):
                raise QueueNotFoundError("Event not found in the selected venue and floor.")
            floor_id = floor_id or event[0]
        if connection.execute(
            """
            SELECT 1 FROM venue_camera_assignments
            WHERE camera_id=? AND venue_id=? AND active=1 AND (? IS NULL OR floor_id=?)
            LIMIT 1
            """,
            (str(change.camera_id), venue_id, floor_id, floor_id),
        ).fetchone() is None:
            raise QueueConflictError("The camera has no active assignment in the selected venue and floor.")

    @staticmethod
    def _definition(connection: sqlite3.Connection, identity: Identity, queue_id: str) -> QueueDefinition | None:
        row = connection.execute(
            _CURRENT + " WHERE q.id=? AND (?='admin' OR c.owner_username=?)",
            (queue_id, identity.role, identity.username),
        ).fetchone()
        return QueueDefinition.model_validate_json(row[0]) if row else None

    @staticmethod
    def _insert_revision(connection: sqlite3.Connection, definition: QueueDefinition) -> None:
        connection.execute(
            "INSERT INTO queue_revisions(queue_id, revision, body) VALUES (?, ?, ?)",
            (str(definition.id), definition.revision, definition.model_dump_json()),
        )

    def get(self, identity: Identity, queue_id: str) -> QueueDefinition | None:
        """Return an authorized queue's current revision, including a retirement marker."""
        with self._connect() as connection:
            return self._definition(connection, identity, queue_id)

    def list_definitions(
        self, identity: Identity, *, camera_id: str | None, include_retired: bool, limit: int, offset: int,
    ) -> list[QueueDefinition]:
        """List bounded camera-visible definitions without exposing other owners' records."""
        with self._connect() as connection:
            if camera_id is not None and self._camera_source(connection, identity, camera_id) is None:
                raise QueueNotFoundError("Camera not found.")
            rows = connection.execute(
                _CURRENT + """
                WHERE (?='admin' OR c.owner_username=?) AND (? IS NULL OR q.camera_id=?)
                  AND (? OR q.retired=0)
                ORDER BY q.camera_id, q.id LIMIT ? OFFSET ?
                """,
                (identity.role, identity.username, camera_id, camera_id, include_retired, limit, offset),
            ).fetchall()
        return [QueueDefinition.model_validate_json(row[0]) for row in rows]

    def create(self, identity: Identity, change: QueueWrite) -> QueueDefinition:
        """Validate links and save the initial queue revision atomically."""
        camera_id = str(change.camera_id)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            source_id = self._camera_source(connection, identity, camera_id)
            if source_id is None:
                raise QueueNotFoundError("Camera not found.")
            self._validate_context(connection, identity, change)
            total, active = connection.execute(
                "SELECT count(*), sum(1-retired) FROM queue_definitions WHERE camera_id=?", (camera_id,),
            ).fetchone()
            all_defs = connection.execute("SELECT count(*) FROM queue_definitions").fetchone()[0]
            if total >= MAX_QUEUES_PER_CAMERA or all_defs >= MAX_QUEUES or (active or 0) >= MAX_ACTIVE_QUEUES_PER_CAMERA:
                raise QueueConflictError("Queue definition limit reached.")
            definition = QueueDefinition(
                **change.model_dump(), id=uuid4(), revision=1, source_id=source_id,
                created_at=time.time(), created_by=identity.username,
            )
            connection.execute(
                "INSERT INTO queue_definitions(id, camera_id, revision) VALUES (?, ?, ?)",
                (str(definition.id), camera_id, definition.revision),
            )
            self._insert_revision(connection, definition)
            self._audit(connection, "queue_definition_created", identity.username, str(definition.id))
        return definition

    def revise(self, identity: Identity, queue_id: str, change: QueueUpdate) -> QueueDefinition:
        """Replace a queue configuration for future sessions without rewriting earlier geometry."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = self._definition(connection, identity, queue_id)
            if current is None:
                raise QueueNotFoundError("Queue not found.")
            if current.retired or current.revision != change.expected_revision:
                raise QueueConflictError("Queue revision changed or was retired.")
            if change.camera_id != current.camera_id:
                raise QueueConflictError("A queue revision cannot change its camera.")
            if current.revision >= MAX_QUEUE_REVISIONS - 1:
                raise QueueConflictError("Queue revision limit reached.")
            self._validate_context(connection, identity, change)
            source_id = self._camera_source(connection, identity, str(current.camera_id))
            definition = QueueDefinition(
                **change.model_dump(exclude={"expected_revision"}),
                id=current.id, revision=current.revision + 1, source_id=source_id,
                created_at=time.time(), created_by=identity.username,
            )
            self._insert_revision(connection, definition)
            connection.execute("UPDATE queue_definitions SET revision=? WHERE id=?", (definition.revision, queue_id))
            self._audit(connection, "queue_definition_revised", identity.username, queue_id)
        return definition

    def retire(self, identity: Identity, queue_id: str, expected_revision: int) -> None:
        """Retire a queue while retaining its measured sessions and frozen geometry."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = self._definition(connection, identity, queue_id)
            if current is None:
                raise QueueNotFoundError("Queue not found.")
            if current.revision != expected_revision or current.retired:
                raise QueueConflictError("Queue revision changed or was retired.")
            definition = current.model_copy(update={
                "retired": True, "revision": current.revision + 1, "created_at": time.time(),
                "created_by": identity.username,
            })
            self._insert_revision(connection, definition)
            connection.execute(
                "UPDATE queue_definitions SET revision=?, retired=1 WHERE id=?", (definition.revision, queue_id),
            )
            self._audit(connection, "queue_definition_retired", identity.username, queue_id)

    def revisions(self, identity: Identity, queue_id: str) -> list[QueueDefinition]:
        """Read the retained immutable queue revisions from newest to oldest."""
        with self._connect() as connection:
            if self._definition(connection, identity, queue_id) is None:
                raise QueueNotFoundError("Queue not found.")
            rows = connection.execute(
                "SELECT body FROM queue_revisions WHERE queue_id=? ORDER BY revision DESC", (queue_id,),
            ).fetchall()
        return [QueueDefinition.model_validate_json(row[0]) for row in rows]

    def active_for_camera(self, camera_id: str) -> list[QueueDefinition]:
        """Load active immutable revisions at allocation of an authorized camera session."""
        with self._connect() as connection:
            rows = connection.execute(
                _CURRENT + """
                WHERE q.camera_id=? AND q.retired=0 AND json_extract(r.body, '$.source_id')=c.source_id
                ORDER BY q.id LIMIT ?
                """,
                (camera_id, MAX_ACTIVE_QUEUES_PER_CAMERA),
            ).fetchall()
        return [QueueDefinition.model_validate_json(row[0]) for row in rows]

    def save_session(
        self,
        definition: QueueDefinition,
        session_id: str,
        *,
        summary: dict[str, Any],
        series: list[dict[str, Any]],
        events: list[dict[str, Any]],
        clock: str = "source_time",
        measurement_status: QueueEvidenceStatus = "insufficient_data",
        limits: dict[str, int | float | bool] | None = None,
        finished: bool = False,
    ) -> bool:
        """Save monotonic bounded evidence against the exact revision pinned to a live session."""
        payload = json.dumps({
            "summary": summary, "series": series[-MAX_QUEUE_SAMPLES:], "events": events[-MAX_QUEUE_EVENTS:],
            "clock": clock, "measurement_status": measurement_status, "limits": limits or {},
        }, separators=(",", ":"), allow_nan=False)
        if len(payload.encode("utf-8")) > MAX_SNAPSHOT_BYTES:
            raise ValueError("Queue measurement snapshot exceeds its storage budget.")
        queue_id = str(definition.id)
        now = time.time()
        sample_time = summary.get("timestamp_s")
        if not isinstance(sample_time, (float, int)) or not math.isfinite(sample_time):
            sample_time = -1.0
        with self._connect() as connection:
            if not finished:
                connection.execute(f"PRAGMA busy_timeout={ACTIVE_WRITE_BUSY_MS}")
            connection.execute("BEGIN IMMEDIATE")
            provenance = connection.execute(
                """
                SELECT h.started_at FROM queue_revisions r
                JOIN queue_definitions q ON q.id = r.queue_id
                JOIN cameras c ON c.id = q.camera_id
                JOIN ownership o ON o.kind = 'live' AND o.artifact = ?
                LEFT JOIN camera_session_history h ON h.session_id = o.artifact
                WHERE r.queue_id = ? AND r.revision = ? AND r.body = ? AND q.camera_id = ?
                  AND o.username = c.owner_username AND (h.camera_id IS NULL OR h.camera_id = q.camera_id)
                  AND json_extract(r.body, '$.source_id') = c.source_id
                """,
                (session_id, queue_id, definition.revision, definition.model_dump_json(), str(definition.camera_id)),
            ).fetchone()
            if provenance is None or definition.retired:
                return False
            saved = connection.execute(
                """
                INSERT INTO queue_measurements(
                    queue_id, revision, session_id, started_at, updated_at, sample_time, finished, body
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(queue_id, revision, session_id) DO UPDATE SET
                    updated_at = excluded.updated_at, sample_time = excluded.sample_time,
                    finished = excluded.finished, body = excluded.body
                WHERE queue_measurements.finished = 0 AND excluded.sample_time >= queue_measurements.sample_time
                """,
                (queue_id, definition.revision, session_id, provenance[0] or now, now, sample_time, finished, payload),
            )
            if saved.rowcount == 0:
                return False
            connection.execute(
                """
                DELETE FROM queue_measurements WHERE rowid IN (
                    SELECT rowid FROM queue_measurements WHERE queue_id=?
                    ORDER BY updated_at DESC, rowid DESC LIMIT -1 OFFSET ?
                )
                """,
                (queue_id, MAX_RUNS_PER_QUEUE),
            )
            connection.execute(
                """
                DELETE FROM queue_measurements WHERE rowid IN (
                    SELECT rowid FROM queue_measurements ORDER BY updated_at DESC, rowid DESC LIMIT -1 OFFSET ?
                )
                """,
                (MAX_QUEUE_RUNS,),
            )
        return True

    @staticmethod
    def _session(row: tuple[Any, ...]) -> QueueSession:
        return QueueSession(
            session_id=row[0], revision=row[1], started_at=row[2], updated_at=row[3],
            status="finished" if row[4] else "active",
        )

    def sessions(self, identity: Identity, queue_id: str) -> list[QueueSession]:
        """List measured sessions visible through both camera and live artifact ownership."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT m.session_id, m.revision, m.started_at, m.updated_at, m.finished
                FROM queue_measurements m
                JOIN queue_definitions q ON q.id = m.queue_id
                LEFT JOIN cameras c ON c.id = q.camera_id
                LEFT JOIN queue_retired_cameras archived ON archived.camera_id = q.camera_id
                JOIN ownership o ON o.kind = 'live' AND o.artifact = m.session_id
                WHERE q.id=? AND
                """ + _SESSION_PERMITS + " ORDER BY m.started_at DESC, m.revision DESC LIMIT ?",
                (queue_id, identity.role, identity.username, identity.username, MAX_RUNS_PER_QUEUE),
            ).fetchall()
            if not rows and self._definition(connection, identity, queue_id) is None:
                raise QueueNotFoundError("Queue not found.")
        return [self._session(row) for row in rows]

    def session(
        self, identity: Identity, queue_id: str, session_id: str, *, revision: int | None,
    ) -> QueueSessionReport | None:
        """Return one authorized report with immutable geometry recorded for that exact session."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT m.session_id, m.revision, m.started_at, m.updated_at, m.finished, r.body, m.body
                FROM queue_measurements m
                JOIN queue_revisions r ON r.queue_id = m.queue_id AND r.revision = m.revision
                JOIN queue_definitions q ON q.id = m.queue_id
                LEFT JOIN cameras c ON c.id = q.camera_id
                LEFT JOIN queue_retired_cameras archived ON archived.camera_id = q.camera_id
                JOIN ownership o ON o.kind = 'live' AND o.artifact = m.session_id
                WHERE q.id=? AND m.session_id=? AND (? IS NULL OR m.revision=?) AND
                """ + _SESSION_PERMITS + " ORDER BY m.revision DESC LIMIT 1",
                (queue_id, session_id, revision, revision, identity.role, identity.username, identity.username),
            ).fetchone()
        if row is None:
            return None
        return QueueSessionReport(
            **self._session(row).model_dump(), definition=QueueDefinition.model_validate_json(row[5]),
            **json.loads(row[6]),
        )
