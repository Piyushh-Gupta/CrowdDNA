"""Owner-scoped synthetic scenarios, run history, and reproducible exports."""

from __future__ import annotations

from collections.abc import Iterator
import csv
import io
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import ValidationError

from crowdflow_dna.api.access import actor
from crowdflow_dna.api.routes.live import _require_local
from crowdflow_dna.api.security import Identity
from crowdflow_dna.simulation.service import SimulationService, SimulationUnavailable
from crowdflow_dna.simulation.store import (
    RunRequest,
    Scenario,
    ScenarioCreate,
    ScenarioUpdate,
    SimulationCapacity,
    SimulationConflict,
    SimulationNotFound,
    SimulationRun,
    SweepRequest,
)

router = APIRouter(prefix="/api/simulation", tags=["Synthetic simulation"])


def _scope(request: Request) -> Iterator[tuple[Identity, SimulationService]]:
    _require_local(request)
    identity = actor(request)
    service = getattr(request.app.state, "simulation_service", None)
    if service is None:
        raise HTTPException(503, "The local simulation service is unavailable.")
    try:
        yield identity, service
    except SimulationNotFound as exc:
        raise HTTPException(404, str(exc)) from None
    except SimulationCapacity as exc:
        raise HTTPException(429, str(exc)) from None
    except SimulationConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except SimulationUnavailable as exc:
        raise HTTPException(503, str(exc)) from None
    except ValidationError:
        raise HTTPException(422, "A simulation parameter is outside the accepted range.") from None


Scope = Annotated[tuple[Identity, SimulationService], Depends(_scope)]
PageLimit = Annotated[int, Query(ge=1, le=128)]
PageOffset = Annotated[int, Query(ge=0, le=128)]
Revision = Annotated[int, Query(ge=1)]


def _write(request_scope: tuple[Identity, SimulationService]) -> tuple[Identity, SimulationService]:
    if request_scope[0].role not in ("operator", "admin"):
        raise HTTPException(403, "Only operators and administrators can change simulations.")
    return request_scope


@router.get("/scenarios")
def scenarios(scope: Scope, limit: PageLimit = 100, offset: PageOffset = 0) -> dict[str, list[Scenario]]:
    """List a bounded page of authorized scenarios."""
    identity, service = scope
    return {"items": service.store.scenarios(identity, limit, offset)}


@router.get("/scenarios/{scenario_id}")
def scenario(scope: Scope, scenario_id: UUID) -> Scenario:
    """Read the authorized scenario and its current configuration revision."""
    identity, service = scope
    return service.store.scenario(identity, scenario_id)


@router.post("/scenarios", status_code=201)
def create_scenario(scope: Scope, payload: ScenarioCreate) -> Scenario:
    """Create a synthetic scenario with explicit geometry and assumptions."""
    identity, service = _write(scope)
    return service.store.create_scenario(identity, payload)


@router.put("/scenarios/{scenario_id}")
def update_scenario(scope: Scope, scenario_id: UUID, payload: ScenarioUpdate) -> Scenario:
    """Save a configuration revision without changing existing run snapshots."""
    identity, service = _write(scope)
    return service.store.update_scenario(identity, scenario_id, payload)


@router.delete("/scenarios/{scenario_id}", status_code=204)
def delete_scenario(scope: Scope, scenario_id: UUID, expected_revision: Revision) -> Response:
    """Remove a scenario definition while preserving its run evidence."""
    identity, service = _write(scope)
    service.store.delete_scenario(identity, scenario_id, expected_revision)
    return Response(status_code=204)


@router.get("/runs")
def runs(scope: Scope, limit: PageLimit = 100, offset: PageOffset = 0) -> dict[str, list[SimulationRun]]:
    """List simulation run status without fetching full trajectory data."""
    identity, service = scope
    return {"items": service.store.runs(identity, limit, offset)}


@router.get("/runs/{run_id}")
def run(scope: Scope, run_id: UUID) -> SimulationRun:
    """Fetch one authorized run and its retained synthetic trajectories."""
    identity, service = scope
    return service.store.run(identity, run_id)


@router.post("/runs", status_code=202)
def start_run(scope: Scope, payload: RunRequest) -> SimulationRun:
    """Schedule a seeded run from an exact scenario revision."""
    identity, service = _write(scope)
    return service.submit(identity, payload)[0]


@router.post("/sweeps", status_code=202)
def start_sweep(scope: Scope, payload: SweepRequest) -> dict[str, list[SimulationRun]]:
    """Schedule a bounded one-variable series with a shared seed and layout."""
    identity, service = _write(scope)
    return {"items": service.submit(identity, payload, sweep=payload)}


@router.post("/runs/{run_id}/cancel")
def cancel_run(scope: Scope, run_id: UUID) -> SimulationRun:
    """Cancel an owned queued or running simulation."""
    identity, service = _write(scope)
    return service.cancel(identity, run_id)


@router.delete("/runs/{run_id}", status_code=204)
def delete_run(scope: Scope, run_id: UUID) -> Response:
    """Remove a terminal owned synthetic run and its data."""
    identity, service = _write(scope)
    service.store.delete_run(identity, run_id)
    return Response(status_code=204)


def _csv(snapshot: SimulationRun) -> str:
    stream = io.StringIO(newline="")
    output = csv.writer(stream)
    output.writerow(("artifact_kind", "record", "key", "value", "time_s", "agent_id", "x_m", "y_m"))
    kind = snapshot.artifact_kind
    result = snapshot.result
    assert result is not None
    name = snapshot.scenario_name
    if name.lstrip().startswith(("=", "+", "-", "@")) or name.startswith(("\t", "\r", "\n")):
        name = "'" + name
    metadata = {
        "run_id": snapshot.id, "scenario_id": snapshot.scenario_id, "scenario_name": name,
        "scenario_revision": snapshot.scenario_revision, "seed": snapshot.seed,
        "config_json": snapshot.config.model_dump_json(), "engine": result.engine,
        "layout_reference_json": snapshot.layout_ref.model_dump_json() if snapshot.layout_ref else None,
        "sweep_json": snapshot.sweep.model_dump_json() if snapshot.sweep else None,
    }
    for label, value in metadata.items():
        output.writerow((kind, "metadata", label, value, "", "", "", ""))
    for assumption in result.assumptions:
        output.writerow((kind, "metadata", "assumption", assumption, "", "", "", ""))
    for metric, value in result.summary.model_dump().items():
        output.writerow((kind, "summary", metric, value, "", "", "", ""))
    for frame in result.frames:
        for metric, value in frame.model_dump(exclude={"time_s", "agents"}).items():
            output.writerow((kind, "frame", metric, value, frame.time_s, "", "", ""))
        for agent in frame.agents:
            output.writerow((kind, "trajectory", "", "", frame.time_s, agent.id, agent.x_m, agent.y_m))
    return stream.getvalue()


@router.get("/runs/{run_id}/export.{extension}")
def export_run(scope: Scope, run_id: UUID, extension: Literal["csv", "json"]) -> Response:
    """Download one completed synthetic run with reproducibility metadata."""
    identity, service = scope
    snapshot = service.store.run(identity, run_id)
    if snapshot.status != "completed" or snapshot.result is None:
        raise HTTPException(409, "Only completed simulations can be exported.")
    is_csv = extension == "csv"
    return Response(
        content=_csv(snapshot) if is_csv else snapshot.model_dump_json(),
        media_type="text/csv" if is_csv else "application/json",
        headers={"Content-Disposition": f'attachment; filename="synthetic-simulation-{run_id}.{extension}"',
                 "Cache-Control": "private, no-store"},
    )
