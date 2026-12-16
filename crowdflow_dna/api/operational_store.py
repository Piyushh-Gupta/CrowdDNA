"""Transactional operational history alongside the existing artifact ownership data."""

import json
import sqlite3
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from hashlib import sha256
from time import time
from typing import Any

from crowdflow_dna.api.operational_models import (
    Checkpoint,
    GeometryChange,
    PassageGateChange,
    SceneLayoutChange,
)

MAX_OPERATIONAL_INCIDENTS = 5000

SCHEMA = """
CREATE TABLE IF NOT EXISTS ops_revisions (
    kind TEXT NOT NULL, artifact TEXT NOT NULL, revision INTEGER NOT NULL,
    created_at REAL NOT NULL, author TEXT NOT NULL, shapes TEXT NOT NULL,
    PRIMARY KEY (kind, artifact, revision),
    FOREIGN KEY (kind, artifact) REFERENCES ownership ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS ops_runs (
    kind TEXT NOT NULL, artifact TEXT NOT NULL, run_id TEXT NOT NULL,
    revision INTEGER NOT NULL, serial INTEGER NOT NULL, author TEXT NOT NULL,
    first_time REAL NOT NULL, last_time REAL NOT NULL, clock TEXT NOT NULL, metrics TEXT NOT NULL,
    PRIMARY KEY (kind, artifact, run_id),
    FOREIGN KEY (kind, artifact, revision) REFERENCES ops_revisions ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS ops_incidents (
    kind TEXT NOT NULL, artifact TEXT NOT NULL, id TEXT NOT NULL, run_id TEXT NOT NULL,
    observation TEXT NOT NULL, created_at REAL NOT NULL, note TEXT NOT NULL DEFAULT '',
    note_author TEXT, note_at REAL, evidence BLOB, digest TEXT, deleted INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (kind, artifact, id),
    FOREIGN KEY (kind, artifact, run_id) REFERENCES ops_runs ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS ops_incident_recent ON ops_incidents(created_at DESC);
CREATE TABLE IF NOT EXISTS ops_run_origin (
    kind TEXT NOT NULL, artifact TEXT NOT NULL, run_id TEXT NOT NULL,
    origin TEXT NOT NULL, observations INTEGER NOT NULL, omitted INTEGER NOT NULL, finished INTEGER NOT NULL,
    PRIMARY KEY (kind, artifact, run_id),
    FOREIGN KEY (kind, artifact, run_id) REFERENCES ops_runs ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS ops_run_grids (
    kind TEXT NOT NULL, artifact TEXT NOT NULL, run_id TEXT NOT NULL, grids TEXT NOT NULL,
    PRIMARY KEY (kind, artifact, run_id),
    FOREIGN KEY (kind, artifact, run_id) REFERENCES ops_runs ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS ops_artifact_heatmaps (
    kind TEXT NOT NULL, artifact TEXT NOT NULL, grids TEXT NOT NULL,
    PRIMARY KEY (kind, artifact),
    FOREIGN KEY (kind, artifact) REFERENCES ownership ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS ops_scene_layouts (
    kind TEXT NOT NULL, artifact TEXT NOT NULL, revision INTEGER NOT NULL, layout TEXT NOT NULL,
    PRIMARY KEY (kind, artifact),
    FOREIGN KEY (kind, artifact) REFERENCES ownership ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS ops_passage_gates (
    kind TEXT NOT NULL, artifact TEXT NOT NULL, revision INTEGER NOT NULL,
    updated_at REAL NOT NULL, author TEXT NOT NULL, gates TEXT NOT NULL,
    PRIMARY KEY (kind, artifact, revision),
    FOREIGN KEY (kind, artifact, revision) REFERENCES ops_revisions ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS ops_passage_gate_history (
    kind TEXT NOT NULL, artifact TEXT NOT NULL, revision INTEGER NOT NULL, gate_revision INTEGER NOT NULL,
    created_at REAL NOT NULL, author TEXT NOT NULL, gates TEXT NOT NULL,
    PRIMARY KEY (kind, artifact, revision, gate_revision),
    FOREIGN KEY (kind, artifact, revision) REFERENCES ops_revisions ON DELETE CASCADE
);
"""


class OperationalConflict(ValueError):
    """A changed revision, conflicting run, or bounded archive limit."""


@dataclass(frozen=True)
class ServerProgress:
    """Coverage and retention statistics from the authoritative evaluator."""

    observations: int
    omitted: int
    finished: bool = False
    grids: dict[str, list[float] | list[int]] | None = None


class OperationalStore:
    """Store revisions, run checkpoints, and incident evidence per owned artifact."""

    def __init__(self, connect: Callable[[], AbstractContextManager[sqlite3.Connection]]) -> None:
        self.connect = connect

    @staticmethod
    def _latest(db: sqlite3.Connection, kind: str, artifact: str) -> tuple[Any, ...] | None:
        return db.execute(
            "SELECT revision,created_at,author,shapes FROM ops_revisions WHERE kind=? AND artifact=? "
            "ORDER BY revision DESC LIMIT 1", (kind, artifact),
        ).fetchone()

    def revise(self, kind: str, artifact: str, author: str, change: GeometryChange) -> dict[str, Any]:
        """Create an immutable revision or accept an identical retried save."""
        shapes = [row.model_dump(mode="json") for row in change.shapes]
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            latest = self._latest(db, kind, artifact)
            if latest and json.loads(latest[3]) == shapes:
                return self._revision(latest)
            if (latest[0] if latest else None) != change.expected_revision:
                raise OperationalConflict("Geometry changed in another view. Reload before editing.")
            number = latest[0] + 1 if latest else 1
            if number > 120:
                raise OperationalConflict("This artifact has reached its geometry revision limit.")
            created = time()
            db.execute("INSERT INTO ops_revisions VALUES (?,?,?,?,?,?)",
                       (kind, artifact, number, created, author, json.dumps(shapes)))
            return {"revision": number, "created_at": created, "author": author, "shapes": shapes}

    @staticmethod
    def _revision(row: tuple[Any, ...]) -> dict[str, Any]:
        return {"revision": row[0], "created_at": row[1], "author": row[2], "shapes": json.loads(row[3])}

    def latest(self, kind: str, artifact: str) -> dict[str, Any] | None:
        """Read only the active geometry revision."""
        with self.connect() as db:
            row = self._latest(db, kind, artifact)
            return self._revision(row) if row else None

    def revision(self, kind: str, artifact: str, revision: int) -> dict[str, Any] | None:
        """Read one explicit immutable geometry revision by number."""
        with self.connect() as db:
            row = db.execute(
                "SELECT revision,created_at,author,shapes FROM ops_revisions WHERE kind=? AND artifact=? AND revision=?",
                (kind, artifact, revision),
            ).fetchone()
            return self._revision(row) if row else None

    @staticmethod
    def _scene_layout(db: sqlite3.Connection, kind: str, artifact: str) -> dict[str, Any] | None:
        row = db.execute(
            "SELECT revision,layout FROM ops_scene_layouts WHERE kind=? AND artifact=?", (kind, artifact),
        ).fetchone()
        return {"revision": row[0], **json.loads(row[1])} if row else None

    def scene_layout(self, kind: str, artifact: str) -> dict[str, Any] | None:
        """Load the currently saved schematic presentation."""
        with self.connect() as db:
            return self._scene_layout(db, kind, artifact)

    def save_scene_layout(self, kind: str, artifact: str, change: SceneLayoutChange) -> dict[str, Any]:
        """Replace the bounded presentation without altering operational geometry."""
        layout = change.model_dump(mode="json", exclude={"expected_revision"})
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = self._scene_layout(db, kind, artifact)
            previous = current["revision"] if current else None
            if current == {"revision": previous, **layout}:
                return current
            if previous != change.expected_revision:
                raise OperationalConflict("Scene layout changed in another view. Reload before editing.")
            revision = (previous or 0) + 1
            db.execute(
                "INSERT INTO ops_scene_layouts VALUES (?,?,?,?) ON CONFLICT(kind,artifact) "
                "DO UPDATE SET revision=excluded.revision, layout=excluded.layout",
                (kind, artifact, revision, json.dumps(layout)),
            )
            return {"revision": revision, **layout}

    @staticmethod
    def _ensure_gate_history(db: sqlite3.Connection, kind: str, artifact: str, revision: int) -> list[tuple[Any, ...]]:
        rows = db.execute(
            "SELECT gate_revision, created_at, author, gates FROM ops_passage_gate_history "
            "WHERE kind=? AND artifact=? AND revision=? ORDER BY gate_revision ASC",
            (kind, artifact, revision),
        ).fetchall()
        if not rows:
            legacy = db.execute(
                "SELECT updated_at, author, gates FROM ops_passage_gates "
                "WHERE kind=? AND artifact=? AND revision=?",
                (kind, artifact, revision),
            ).fetchone()
            if legacy is not None:
                db.execute(
                    "INSERT INTO ops_passage_gate_history VALUES (?,?,?,?,?,?,?)",
                    (kind, artifact, revision, 1, legacy[0], legacy[1], legacy[2]),
                )
                rows = [(1, legacy[0], legacy[1], legacy[2])]
        return rows

    @staticmethod
    def _gate_entry(revision: int, row: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "revision": revision,
            "gate_revision": row[0],
            "updated_at": row[1],
            "author": row[2],
            **json.loads(row[3]),
        }

    def passage_gates(self, kind: str, artifact: str, revision: int | None = None) -> dict[str, Any] | None:
        """Load the latest immutable entry, midpoint, and exit gate configuration for a revision."""
        with self.connect() as db:
            target = revision
            if target is None:
                latest = self._latest(db, kind, artifact)
                if latest is None:
                    return None
                target = latest[0]
            rows = self._ensure_gate_history(db, kind, artifact, target)
            return self._gate_entry(target, rows[-1]) if rows else None

    def passage_gate_history(self, kind: str, artifact: str, revision: int | None = None) -> list[dict[str, Any]]:
        """List all immutable gate configurations recorded for a geometry revision."""
        with self.connect() as db:
            target = revision
            if target is None:
                latest = self._latest(db, kind, artifact)
                if latest is None:
                    return []
                target = latest[0]
            return [self._gate_entry(target, row) for row in self._ensure_gate_history(db, kind, artifact, target)]

    def save_passage_gates(self, kind: str, artifact: str, author: str, change: PassageGateChange) -> dict[str, Any]:
        """Append an immutable entry, midpoint, and exit gate configuration to a geometry revision."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            latest = self._latest(db, kind, artifact)
            if latest is None:
                raise OperationalConflict("Save geometry shapes before configuring passage gates.")
            if latest[0] != change.expected_revision:
                raise OperationalConflict("Geometry revision changed. Reload before configuring passage gates.")
            shape_ids = {row["id"] for row in json.loads(latest[3])}
            payload = {
                "entry_ids": [str(item) for item in change.entry_ids],
                "midpoint_ids": [str(item) for item in change.midpoint_ids],
                "exit_ids": [str(item) for item in change.exit_ids],
            }
            assigned = {item for group in payload.values() for item in group}
            if not assigned.issubset(shape_ids):
                raise ValueError("All passage gate identifiers must belong to the active geometry revision.")

            history = self._ensure_gate_history(db, kind, artifact, latest[0])
            current_gate_rev = history[-1][0] if history else None
            if history and json.loads(history[-1][3]) == payload:
                return self._gate_entry(latest[0], history[-1])
            if change.expected_gate_revision is not None and current_gate_rev != change.expected_gate_revision:
                raise OperationalConflict("Gate configuration changed in another view. Reload before editing.")
            next_gate_rev = (current_gate_rev or 0) + 1
            if next_gate_rev > 120:
                raise OperationalConflict("This revision has reached its gate configuration history limit.")

            updated = time()
            encoded = json.dumps(payload)
            db.execute(
                "INSERT INTO ops_passage_gate_history VALUES (?,?,?,?,?,?,?)",
                (kind, artifact, latest[0], next_gate_rev, updated, author, encoded),
            )
            db.execute(
                "INSERT INTO ops_passage_gates VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(kind,artifact,revision) DO UPDATE "
                "SET updated_at=excluded.updated_at, author=excluded.author, gates=excluded.gates",
                (kind, artifact, latest[0], updated, author, encoded),
            )
            return {"revision": latest[0], "gate_revision": next_gate_rev, "updated_at": updated, "author": author, **payload}

    def checkpoint(
        self, kind: str, artifact: str, author: str, update: Checkpoint, *,
        server: ServerProgress | None = None, bookmark: bool = False,
    ) -> int:
        """Commit observations and cumulative metrics together, ignoring duplicate retries."""
        run = str(update.run_id)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT revision,serial,author,first_time,last_time,clock FROM ops_runs "
                "WHERE kind=? AND artifact=? AND run_id=?", (kind, artifact, run),
            ).fetchone()
            origin = "server" if server is not None else "operator" if bookmark else "legacy_browser"
            prior_origin = db.execute(
                "SELECT origin,omitted FROM ops_run_origin WHERE kind=? AND artifact=? AND run_id=?",
                (kind, artifact, run),
            ).fetchone()
            if previous:
                if (prior_origin[0] if prior_origin else "legacy_browser") != origin:
                    raise OperationalConflict("Run provenance does not match the saved checkpoint.")
                if (previous[0], previous[2], previous[3], previous[5]) != (
                    update.revision, author, update.first_time, update.clock,
                ):
                    raise OperationalConflict("Run provenance does not match the saved checkpoint.")
                if update.serial <= previous[1]:
                    return prior_origin[1] if prior_origin else 0
                if update.last_time < previous[4]:
                    raise OperationalConflict("Run source time moved backwards.")
            elif server is None and db.execute(
                "SELECT count(*) FROM ops_runs WHERE kind=? AND artifact=?", (kind, artifact),
            ).fetchone()[0] >= 240:
                raise OperationalConflict("This artifact has reached its review run limit.")
            revision = db.execute(
                "SELECT shapes FROM ops_revisions WHERE kind=? AND artifact=? AND revision=?",
                (kind, artifact, update.revision),
            ).fetchone()
            if revision is None:
                raise OperationalConflict("Geometry revision is unavailable.")
            ids = {row["id"] for row in json.loads(revision[0])}
            if any(str(row.shape_id) not in ids for row in update.metrics) or any(
                (row.shape_id is None) != (row.type == "Bookmark")
                or row.shape_id is not None and str(row.shape_id) not in ids for row in update.incidents
            ):
                raise OperationalConflict("Observation does not belong to the geometry revision.")
            metrics = json.dumps([row.model_dump(mode="json") for row in update.metrics])
            db.execute(
                """INSERT INTO ops_runs VALUES (?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(kind,artifact,run_id) DO UPDATE
                   SET serial=excluded.serial,last_time=excluded.last_time,metrics=excluded.metrics""",
                (kind, artifact, run, update.revision, update.serial, author,
                 update.first_time, update.last_time, update.clock, metrics),
            )
            count = db.execute(
                "SELECT count(*) FROM ops_incidents WHERE kind=? AND artifact=?", (kind, artifact),
            ).fetchone()[0]
            new_ids = {str(item.id) for item in update.incidents}
            if count + len(new_ids) > MAX_OPERATIONAL_INCIDENTS:
                existing = {row[0] for row in db.execute(
                    "SELECT id FROM ops_incidents WHERE kind=? AND artifact=?", (kind, artifact),
                )}
            else:
                existing = set()
            if server is None and count + len(new_ids - existing) > MAX_OPERATIONAL_INCIDENTS:
                raise OperationalConflict("This artifact has reached its incident history limit.")
            retained = [item for item in update.incidents if str(item.id) not in existing][:max(0, MAX_OPERATIONAL_INCIDENTS - count)]
            db.executemany(
                """INSERT OR IGNORE INTO ops_incidents
                   (kind,artifact,id,run_id,observation,created_at) VALUES (?,?,?,?,?,?)""",
                [(kind, artifact, str(item.id), run, item.model_dump_json(), time()) for item in retained],
            )
            omitted = (server.omitted if server else 0) + max(0, len(new_ids - existing) - len(retained))
            db.execute(
                """INSERT INTO ops_run_origin VALUES (?,?,?,?,?,?,?)
                   ON CONFLICT(kind,artifact,run_id) DO UPDATE
                   SET observations=excluded.observations,omitted=excluded.omitted,finished=excluded.finished""",
                (kind, artifact, run, origin, server.observations if server else 0, omitted,
                 server.finished if server else True),
            )
            if server and server.grids:
                db.execute(
                    "INSERT INTO ops_run_grids VALUES (?,?,?,?) "
                    "ON CONFLICT(kind,artifact,run_id) DO UPDATE SET grids=excluded.grids",
                    (kind, artifact, run, json.dumps(server.grids)),
                )
            return omitted

    @staticmethod
    def _incident(row: tuple[Any, ...]) -> dict[str, Any]:
        kind, artifact, run, revision, data, created, note, author, edited, digest, name, origin = row
        item = json.loads(data)
        return {**item, "kind": kind, "artifact": artifact, "run_id": run, "revision": revision,
                "created_at": created, "note": note, "note_author": author, "note_at": edited,
                "shape": name or "Frame evidence", "evidence_sha256": digest, "origin": origin}

    @staticmethod
    def _incident_query() -> str:
        return """SELECT i.kind,i.artifact,i.run_id,r.revision,i.observation,i.created_at,
                         i.note,i.note_author,i.note_at,i.digest,
                         (SELECT json_extract(value,'$.name') FROM json_each(g.shapes)
                          WHERE json_extract(value,'$.id')=json_extract(i.observation,'$.shape_id')),
                         coalesce(p.origin,'legacy_browser')
                  FROM ops_incidents i JOIN ops_runs r USING(kind,artifact,run_id)
                  JOIN ops_revisions g USING(kind,artifact,revision)
                  JOIN ownership o USING(kind,artifact)
                  LEFT JOIN ops_run_origin p USING(kind,artifact,run_id) WHERE i.deleted=0"""

    @staticmethod
    def _run(row: tuple[Any, ...]) -> dict[str, Any]:
        return {"run_id": row[0], "revision": row[1], "author": row[2], "first_time": row[3],
                "last_time": row[4], "clock": row[5], "metrics": json.loads(row[6]),
                "origin": row[7], "observations": row[8], "omitted_incidents": row[9], "finished": row[10]}

    @staticmethod
    def _run_query() -> str:
        return """SELECT run_id,revision,author,first_time,last_time,clock,metrics,
                         coalesce(origin,'legacy_browser'),observations,omitted,finished
                  FROM ops_runs LEFT JOIN ops_run_origin USING(kind,artifact,run_id)
                  WHERE kind=? AND artifact=?"""

    def telemetry(self, kind: str, artifact: str, revision: int) -> dict[str, Any]:
        """Serve current persisted server metrics and a bounded recent event view."""
        with self.connect() as db:
            db.execute("BEGIN")
            row = db.execute(self._run_query() + " AND revision=? AND origin='server'",
                             (kind, artifact, revision)).fetchone()
            if not row:
                return {}
            events = db.execute(
                self._incident_query() + " AND i.kind=? AND i.artifact=? AND i.run_id=? "
                "ORDER BY i.created_at DESC LIMIT 12", (kind, artifact, row[0]),
            )
            alerts = db.execute(
                self._incident_query() + " AND i.kind=? AND i.artifact=? AND i.run_id=? "
                "AND json_extract(i.observation,'$.type') "
                "IN ('Capacity exceeded','Restricted entry','Restricted presence') "
                "ORDER BY i.created_at DESC, i.id DESC LIMIT 6", (kind, artifact, row[0]),
            )
            grid = db.execute("SELECT grids FROM ops_run_grids WHERE kind=? AND artifact=? AND run_id=?",
                              (kind, artifact, row[0])).fetchone()
            return {"run": self._run(row), "incidents": [self._incident(event) for event in events],
                    "alerts": [self._incident(event) for event in alerts],
                    "grids": json.loads(grid[0]) if grid else {}}

    def incidents(
        self, username: str, admin: bool, before: float, limit: int, before_key: str | None = None,
    ) -> list[dict[str, Any]]:
        """List only incidents accessible to the current account."""
        query = self._incident_query() + " AND (o.username=? OR ?)"
        parameters: tuple[Any, ...] = (username, admin, before)
        if before_key is None:
            query += " AND i.created_at < ?"
        else:
            query += " AND (i.created_at < ? OR (i.created_at = ? AND (i.kind,i.artifact,i.id) < (?,?,?)))"
            parameters += (before, *before_key.split("/"))
        with self.connect() as db:
            rows = db.execute(
                query + " ORDER BY i.created_at DESC, i.kind DESC, i.artifact DESC, i.id DESC LIMIT ?",
                (*parameters, limit),
            )
            return [self._incident(row) for row in rows]

    def heatmaps(self, kind: str, artifact: str) -> dict[str, list[int] | list[float]] | None:
        """Read the authoritative artifact-wide grids independently of geometry."""
        with self.connect() as db:
            row = db.execute(
                "SELECT grids FROM ops_artifact_heatmaps WHERE kind=? AND artifact=?", (kind, artifact),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_heatmaps(self, kind: str, artifact: str, grids: dict[str, list[int] | list[float]]) -> None:
        """Replace the artifact's bounded heatmap snapshot."""
        with self.connect() as db:
            db.execute(
                "INSERT INTO ops_artifact_heatmaps VALUES (?,?,?) "
                "ON CONFLICT (kind, artifact) DO UPDATE SET grids=excluded.grids",
                (kind, artifact, json.dumps(grids)),
            )

    def snapshot(self, kind: str, artifact: str, *, history: bool = True) -> dict[str, Any]:
        """Read the active revision or an internally consistent export snapshot."""
        with self.connect() as db:
            db.execute("BEGIN")
            latest = self._latest(db, kind, artifact)
            if latest is None:
                return {}
            active = self._revision(latest)
            if not history:
                return {"active": active}
            revisions = [self._revision(row) for row in db.execute(
                "SELECT revision,created_at,author,shapes FROM ops_revisions WHERE kind=? AND artifact=? ORDER BY revision",
                (kind, artifact),
            )]
            gate_revisions = [
                self._gate_entry(row[0], row[1:])
                for row in db.execute(
                    "SELECT revision,gate_revision,created_at,author,gates FROM ops_passage_gate_history "
                    "WHERE kind=? AND artifact=? ORDER BY revision ASC, gate_revision ASC",
                    (kind, artifact),
                )
            ]
            runs = [self._run(row) for row in db.execute(
                self._run_query() + " ORDER BY ops_runs.rowid", (kind, artifact),
            )]
            incidents = [self._incident(row) for row in db.execute(
                self._incident_query() + " AND i.kind=? AND i.artifact=? ORDER BY i.created_at", (kind, artifact),
            )]
        return {
            "active": active,
            "revisions": revisions,
            "gate_revisions": gate_revisions,
            "runs": runs,
            "incidents": incidents,
        }

    def change_incident(
        self, kind: str, artifact: str, incident: str, author: str, *,
        note: str | None = None, evidence: bytes | None = None, delete: bool = False,
    ) -> bool:
        """Update a note, attach bounded evidence, or remove incident content."""
        scope = (kind, artifact, incident)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if delete:
                query = "SET deleted=1,note='',note_author=NULL,note_at=NULL,evidence=NULL,digest=NULL"
                values: tuple[Any, ...] = ()
            elif evidence is not None:
                count = db.execute(
                    "SELECT count(*) FROM ops_incidents WHERE evidence IS NOT NULL AND (kind,artifact,id) != (?,?,?)",
                    scope,
                ).fetchone()[0]
                if count >= 1024:
                    raise OperationalConflict("Operational evidence storage is full.")
                query, values = "SET evidence=?,digest=?", (evidence, sha256(evidence).hexdigest())
            else:
                query, values = "SET note=?,note_author=?,note_at=?", (note, author, time())
            return db.execute(
                f"UPDATE ops_incidents {query} WHERE kind=? AND artifact=? AND id=? AND deleted=0",
                (*values, *scope),
            ).rowcount == 1

    def evidence(self, kind: str, artifact: str, incident: str) -> bytes | None:
        """Read the evidence bytes for a single retained incident."""
        with self.connect() as db:
            row = db.execute("SELECT evidence FROM ops_incidents WHERE kind=? AND artifact=? AND id=? AND deleted=0",
                             (kind, artifact, incident)).fetchone()
            return row[0] if row else None
