"""Owner-scoped persistence for independent synthetic scenarios and run snapshots."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
import sqlite3
import time
from typing import TYPE_CHECKING, Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, model_validator

from crowdflow_dna.simulation.schemas import SimulationConfig, SimulationResult

if TYPE_CHECKING:
    from crowdflow_dna.api.security import Identity

SimulationStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
SweepParameter = Literal["population", "duration_s", "arrival_rate_per_s", "desired_speed_mps", "service_time_s"]
SweepValue = StrictInt | StrictFloat
MAX_RESULT_BYTES = 2 * 1024 * 1024
_SCENARIO_OWNER_LIMIT = 20
_SCENARIO_TOTAL_LIMIT = 128
_RUN_OWNER_LIMIT = 24
_RUN_TOTAL_LIMIT = 96
_ACTIVE_OWNER_LIMIT = 4
_ACTIVE_TOTAL_LIMIT = 6
_FIXED_KIND = "synthetic_simulation"
_BUSY = ("queued", "running")

SIMULATION_SCHEMA = """
CREATE TABLE IF NOT EXISTS simulation_scenarios (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES users(username), revision INTEGER NOT NULL,
    name TEXT NOT NULL, config TEXT NOT NULL, layout_ref TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS simulation_scenarios_owner_idx ON simulation_scenarios(owner, updated_at DESC);
CREATE TABLE IF NOT EXISTS simulation_runs (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES users(username), scenario_id TEXT NOT NULL,
    scenario_name TEXT NOT NULL, scenario_revision INTEGER NOT NULL, config TEXT NOT NULL, layout_ref TEXT,
    sweep TEXT, status TEXT NOT NULL CHECK(status IN ('queued','running','completed','failed','cancelled')),
    created_at REAL NOT NULL, started_at REAL, finished_at REAL, error TEXT, result TEXT
);
CREATE INDEX IF NOT EXISTS simulation_runs_owner_idx ON simulation_runs(owner, created_at DESC);
CREATE INDEX IF NOT EXISTS simulation_runs_schedule_idx ON simulation_runs(status, created_at, id);
CREATE UNIQUE INDEX IF NOT EXISTS simulation_runs_one_worker_idx ON simulation_runs(status) WHERE status='running';
"""


class SimulationNotFound(LookupError):
    """The resource does not exist or is outside the caller's scope."""


class SimulationConflict(ValueError):
    """The requested transition or revision no longer applies."""


class SimulationCapacity(SimulationConflict):
    """The bounded simulation queue or scenario inventory has no room."""


class LayoutReference(BaseModel):
    """A pinned floorplan reference without inferred simulation geometry."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    venue_id: UUID
    floor_id: UUID
    revision_id: UUID


class ScenarioCreate(BaseModel):
    """Definition of an explicitly synthetic, separately owned scenario."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=100)
    config: SimulationConfig
    layout_ref: LayoutReference | None = None


class ScenarioUpdate(ScenarioCreate):
    """Optimistic replacement while preserving previously submitted runs."""

    expected_revision: Annotated[int, Field(ge=1)]


class Scenario(ScenarioCreate):
    """A saved named configuration at its current revision."""

    id: UUID
    revision: int
    created_at: float
    updated_at: float
    artifact_kind: Literal["synthetic_simulation"] = _FIXED_KIND


class RunRequest(BaseModel):
    """Freeze a scenario revision with an optional deterministic seed override."""

    model_config = ConfigDict(extra="forbid")
    scenario_id: UUID
    expected_revision: Annotated[int, Field(ge=1)]
    seed: Annotated[int, Field(ge=0, le=4_294_967_295)] | None = None


class SweepRequest(RunRequest):
    """A small one-variable controlled comparison with one shared seed."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    parameter: SweepParameter
    values: list[SweepValue] = Field(min_length=2, max_length=4)

    @model_validator(mode="after")
    def distinct_values(self) -> SweepRequest:
        """Reject repeated controls, including equivalent numeric spellings."""
        if len(set(self.values)) != len(self.values):
            raise ValueError("Sweep values must be distinct.")
        return self


class SweepMetadata(BaseModel):
    """The sole varied parameter and its value in a sweep member."""

    id: UUID
    parameter: SweepParameter
    value: SweepValue


class SimulationRun(BaseModel):
    """An immutable input snapshot with a separately progressing run status."""

    id: UUID
    scenario_id: UUID
    scenario_name: str
    scenario_revision: int
    config: SimulationConfig
    layout_ref: LayoutReference | None
    seed: int
    sweep: SweepMetadata | None
    status: SimulationStatus
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    result: SimulationResult | None = None
    artifact_kind: Literal["synthetic_simulation"] = _FIXED_KIND


_SCENARIO_COLUMNS = "id, revision, name, config, layout_ref, created_at, updated_at"
_RUN_COLUMNS = (
    "id, scenario_id, scenario_name, scenario_revision, config, layout_ref, sweep, status,"
    " created_at, started_at, finished_at, error"
)
_VISIBLE = " AND (?='admin' OR owner=?)"


def _scenario(row: tuple) -> Scenario:
    return Scenario(
        id=row[0], revision=row[1], name=row[2], config=SimulationConfig.model_validate_json(row[3]),
        layout_ref=LayoutReference.model_validate_json(row[4]) if row[4] else None,
        created_at=row[5], updated_at=row[6],
    )


def _run(row: tuple) -> SimulationRun:
    config = SimulationConfig.model_validate_json(row[4])
    return SimulationRun(
        id=row[0], scenario_id=row[1], scenario_name=row[2], scenario_revision=row[3], config=config,
        layout_ref=LayoutReference.model_validate_json(row[5]) if row[5] else None,
        seed=config.parameters.seed, sweep=SweepMetadata.model_validate_json(row[6]) if row[6] else None,
        status=row[7], created_at=row[8], started_at=row[9], finished_at=row[10], error=row[11],
        result=SimulationResult.model_validate_json(row[12]) if row[12] else None,
    )


def _layout_json(layout: LayoutReference | None) -> str | None:
    return layout.model_dump_json() if layout is not None else None


class SimulationStore:
    """Keep synthetic data isolated from operational artifact namespaces."""

    def __init__(
        self,
        connect: Callable[[], AbstractContextManager[sqlite3.Connection]],
        audit: Callable[[sqlite3.Connection, str, str | None, str | None], None],
    ) -> None:
        self._connect = connect
        self._audit = audit

    @contextmanager
    def _worker_connection(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as db:
            db.execute("PRAGMA busy_timeout=250")
            yield db

    def scenarios(self, identity: Identity, limit: int, offset: int) -> list[Scenario]:
        """List a bounded page of visible scenario configurations."""
        with self._connect() as db:
            rows = db.execute(
                f"SELECT {_SCENARIO_COLUMNS} FROM simulation_scenarios WHERE 1=1"
                + _VISIBLE + " ORDER BY updated_at DESC,id DESC LIMIT ? OFFSET ?",
                (identity.role, identity.username, limit, offset),
            ).fetchall()
        return [_scenario(row) for row in rows]

    @staticmethod
    def _scenario_row(db: sqlite3.Connection, identity: Identity, scenario_id: UUID) -> tuple:
        row = db.execute(
            f"SELECT {_SCENARIO_COLUMNS},owner FROM simulation_scenarios WHERE id=?" + _VISIBLE,
            (str(scenario_id), identity.role, identity.username),
        ).fetchone()
        if row is None:
            raise SimulationNotFound("Simulation scenario not found.")
        return row

    def scenario(self, identity: Identity, scenario_id: UUID) -> Scenario:
        """Read the current revision of one authorized scenario."""
        with self._connect() as db:
            return _scenario(self._scenario_row(db, identity, scenario_id))

    @staticmethod
    def _require_layout(db: sqlite3.Connection, identity: Identity, ref: LayoutReference | None) -> None:
        if ref is None:
            return
        row = db.execute(
            """SELECT 1 FROM floorplan_revisions r JOIN floors f ON f.id=r.floor_id
               JOIN venues v ON v.id=f.venue_id
               WHERE r.id=? AND f.id=? AND v.id=? AND (?='admin' OR v.owner_username=?)""",
            (str(ref.revision_id), str(ref.floor_id), str(ref.venue_id), identity.role, identity.username),
        ).fetchone()
        if row is None:
            raise SimulationNotFound("Referenced floorplan revision not found.")

    def create_scenario(self, identity: Identity, payload: ScenarioCreate) -> Scenario:
        """Save a layout and hold any referenced floorplan revision fixed."""
        now = time.time()
        saved = Scenario(**payload.model_dump(), id=uuid4(), revision=1, created_at=now, updated_at=now)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_layout(db, identity, payload.layout_ref)
            total, owned = db.execute(
                "SELECT count(*),sum(owner=?) FROM simulation_scenarios", (identity.username,),
            ).fetchone()
            if total >= _SCENARIO_TOTAL_LIMIT or (owned or 0) >= _SCENARIO_OWNER_LIMIT:
                raise SimulationCapacity("Simulation scenario inventory is full.")
            db.execute(
                """INSERT INTO simulation_scenarios(id,owner,revision,name,config,layout_ref,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (str(saved.id), identity.username, saved.revision, saved.name, saved.config.model_dump_json(),
                 _layout_json(saved.layout_ref), now, now),
            )
            self._audit(db, "simulation_scenario_created", identity.username, str(saved.id))
        return saved

    def update_scenario(self, identity: Identity, scenario_id: UUID, payload: ScenarioUpdate) -> Scenario:
        """Update only the requested revision after rechecking layout authorization."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            original = _scenario(self._scenario_row(db, identity, scenario_id))
            if original.revision != payload.expected_revision:
                raise SimulationConflict("Simulation scenario revision changed.")
            self._require_layout(db, identity, payload.layout_ref)
            saved = Scenario(
                **payload.model_dump(exclude={"expected_revision"}), id=original.id, revision=original.revision + 1,
                created_at=original.created_at, updated_at=time.time(),
            )
            db.execute(
                "UPDATE simulation_scenarios SET name=?,revision=?,config=?,layout_ref=?,updated_at=? WHERE id=?",
                (saved.name, saved.revision, saved.config.model_dump_json(), _layout_json(saved.layout_ref),
                 saved.updated_at, str(saved.id)),
            )
            self._audit(db, "simulation_scenario_updated", identity.username, str(saved.id))
        return saved

    def delete_scenario(self, identity: Identity, scenario_id: UUID, expected_revision: int) -> None:
        """Remove an editable scenario while retaining its existing run snapshots."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._scenario_row(db, identity, scenario_id)
            if row[1] != expected_revision:
                raise SimulationConflict("Simulation scenario revision changed.")
            db.execute("DELETE FROM simulation_scenarios WHERE id=?", (str(scenario_id),))
            self._audit(db, "simulation_scenario_removed", identity.username, str(scenario_id))

    def enqueue(self, identity: Identity, payload: RunRequest, *, sweep: SweepRequest | None = None) -> list[SimulationRun]:
        """Freeze all accepted inputs in one transaction or queue no work."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._scenario_row(db, identity, payload.scenario_id)
            scenario, owner = _scenario(row), row[-1]
            if scenario.revision != payload.expected_revision:
                raise SimulationConflict("Simulation scenario revision changed.")
            self._require_layout(db, identity, scenario.layout_ref)
            sweep_id = uuid4() if sweep is not None else None
            values: list[SweepValue | None] = list(sweep.values) if sweep is not None else [None]
            total, owned = db.execute(
                "SELECT count(*),sum(owner=?) FROM simulation_runs WHERE status IN (?,?)",
                (owner, *_BUSY),
            ).fetchone()
            if total + len(values) > _ACTIVE_TOTAL_LIMIT or (owned or 0) + len(values) > _ACTIVE_OWNER_LIMIT:
                raise SimulationCapacity("Simulation run queue is full.")
            now = time.time()
            runs = []
            for value in values:
                config_fields = scenario.config.model_dump()
                parameters = config_fields["parameters"]
                if payload.seed is not None:
                    parameters["seed"] = payload.seed
                member = None
                if sweep is not None and sweep_id is not None and value is not None:
                    parameters[sweep.parameter] = value
                    member = SweepMetadata(id=sweep_id, parameter=sweep.parameter, value=value)
                config = SimulationConfig.model_validate(config_fields)
                run = SimulationRun(
                    id=uuid4(), scenario_id=scenario.id, scenario_name=scenario.name,
                    scenario_revision=scenario.revision, config=config, layout_ref=scenario.layout_ref,
                    seed=config.parameters.seed, sweep=member, status="queued", created_at=now,
                )
                db.execute(
                    """INSERT INTO simulation_runs
                       (id,owner,scenario_id,scenario_name,scenario_revision,config,layout_ref,sweep,status,created_at)
                       VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    (str(run.id), owner, str(run.scenario_id), run.scenario_name, run.scenario_revision,
                     config.model_dump_json(), _layout_json(run.layout_ref),
                     member.model_dump_json() if member is not None else None, run.status, now),
                )
                self._audit(db, "simulation_run_queued", identity.username, str(run.id))
                runs.append(run)
            self._trim_runs(db, owner)
        return runs

    @staticmethod
    def _trim_runs(db: sqlite3.Connection, owner: str) -> None:
        for clause, bounds, keep in (("owner=? AND ", (owner,), _RUN_OWNER_LIMIT), ("", (), _RUN_TOTAL_LIMIT)):
            count = db.execute(f"SELECT count(*) FROM simulation_runs WHERE {clause}1=1", bounds).fetchone()[0]
            if count > keep:
                db.execute(
                    "DELETE FROM simulation_runs WHERE id IN (SELECT id FROM simulation_runs WHERE "
                    + clause + " status NOT IN (?,?) ORDER BY created_at,id LIMIT ?)",
                    (*bounds, *_BUSY, count - keep),
                )

    def runs(self, identity: Identity, limit: int, offset: int) -> list[SimulationRun]:
        """List statuses and frozen inputs without fetching trajectory payloads."""
        with self._connect() as db:
            rows = db.execute(
                f"SELECT {_RUN_COLUMNS},NULL FROM simulation_runs WHERE 1=1" + _VISIBLE
                + " ORDER BY created_at DESC,id DESC LIMIT ? OFFSET ?",
                (identity.role, identity.username, limit, offset),
            ).fetchall()
        return [_run(row) for row in rows]

    @staticmethod
    def _run_row(db: sqlite3.Connection, identity: Identity, run_id: UUID, *, full: bool = False) -> tuple:
        result_column = "result" if full else "NULL"
        row = db.execute(
            f"SELECT {_RUN_COLUMNS},{result_column} FROM simulation_runs WHERE id=?" + _VISIBLE,
            (str(run_id), identity.role, identity.username),
        ).fetchone()
        if row is None:
            raise SimulationNotFound("Simulation run not found.")
        return row

    def run(self, identity: Identity, run_id: UUID) -> SimulationRun:
        """Return the complete retained result for one authorized run."""
        with self._connect() as db:
            return _run(self._run_row(db, identity, run_id, full=True))

    def cancel(self, identity: Identity, run_id: UUID) -> SimulationRun:
        """Cancel queued or active work even when its result is about to publish."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            original = _run(self._run_row(db, identity, run_id))
            if original.status == "cancelled":
                return original
            if original.status not in _BUSY:
                raise SimulationConflict("Only queued or running simulations can be cancelled.")
            now = time.time()
            db.execute(
                "UPDATE simulation_runs SET status='cancelled',finished_at=? WHERE id=?", (now, str(run_id)),
            )
            self._audit(db, "simulation_run_cancelled", identity.username, str(run_id))
            return original.model_copy(update={"status": "cancelled", "finished_at": now})

    def delete_run(self, identity: Identity, run_id: UUID) -> None:
        """Remove exactly one completed, failed, or cancelled run and its data."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            run = _run(self._run_row(db, identity, run_id))
            if run.status in _BUSY:
                raise SimulationConflict("Cancel the simulation run before removing it.")
            db.execute("DELETE FROM simulation_runs WHERE id=?", (str(run_id),))
            self._audit(db, "simulation_run_removed", identity.username, str(run_id))

    def claim_next(self) -> SimulationRun | None:
        """Move the oldest queued run into the single persistent active slot."""
        with self._worker_connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM simulation_runs WHERE status='running'").fetchone():
                return None
            row = db.execute(
                f"SELECT {_RUN_COLUMNS},NULL FROM simulation_runs WHERE status='queued' ORDER BY created_at,id LIMIT 1",
            ).fetchone()
            if row is None:
                return None
            run, started = _run(row), time.time()
            db.execute(
                "UPDATE simulation_runs SET status='running',started_at=? WHERE id=?", (started, str(run.id)),
            )
        return run.model_copy(update={"status": "running", "started_at": started})

    def is_running(self, run_id: UUID) -> bool:
        """Check whether a worker still holds the run's active slot."""
        with self._worker_connection() as db:
            row = db.execute("SELECT status FROM simulation_runs WHERE id=?", (str(run_id),)).fetchone()
        return row is not None and row[0] == "running"

    def finish(self, run_id: UUID, result: SimulationResult | None, error: str | None = None) -> None:
        """Publish the bounded result only while the worker owns the active slot."""
        encoded = result.model_dump_json() if result is not None else None
        if encoded is not None and len(encoded.encode("utf-8")) > MAX_RESULT_BYTES:
            encoded, error = None, "Simulation result exceeded its storage limit."
        with self._worker_connection() as db:
            db.execute(
                "UPDATE simulation_runs SET status=?,finished_at=?,error=?,result=? WHERE id=? AND status='running'",
                ("completed" if encoded is not None else "failed", time.time(), error, encoded, str(run_id)),
            )

    def interrupt(self, *, restarting: bool, failure: str | None = None) -> None:
        """Terminate stale persisted states after shutdown or server restart."""
        status = "failed" if restarting or failure is not None else "cancelled"
        message = failure or ("Simulation was interrupted by a server restart." if restarting else "Simulation service stopped.")
        with self._worker_connection() as db:
            db.execute(
                "UPDATE simulation_runs SET status=?,finished_at=?,error=? WHERE status IN (?,?)",
                (status, time.time(), message, *_BUSY),
            )
