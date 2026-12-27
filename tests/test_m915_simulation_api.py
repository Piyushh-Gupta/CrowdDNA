"""Synthetic simulation access, revision freezing and owned worker lifecycle."""

from collections.abc import Iterator
import csv
import io
from pathlib import Path
import sqlite3
import time
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.security import Identity, SecurityStore, security_store
from crowdflow_dna.simulation import service as simulation_service
from crowdflow_dna.simulation.store import RunRequest, ScenarioCreate, SimulationStore
from crowdflow_dna.venues.schemas import FloorCreate, VenueCreate

_ROOT = "/api/simulation"
_PASSWORD = "SimulationTestingPass!123"
_ADMIN = Identity("sim-admin", "admin", 0)
_OWNER = Identity("sim-owner", "operator", 0)


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SecurityStore:
    """Create isolated local accounts and storage without touching collected evidence."""
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security.sqlite3"))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "recordings"))
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("CROWDDNA_FLOORPLAN_DIR", str(tmp_path / "floorplans"))
    store = security_store()
    store.create_user(_ADMIN.username, "admin", _PASSWORD, bootstrap=True)
    for name, role in [(_OWNER.username, "operator"), ("sim-other", "operator"), ("sim-viewer", "viewer")]:
        store.create_user(name, role, _PASSWORD, actor=_ADMIN.username)
    return store


@pytest.fixture
def simulation_api(database: SecurityStore) -> Iterator[TestClient]:
    """Open the application and its managed simulation lifecycle."""
    with TestClient(create_app(), base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        yield client


def _login(client: TestClient, name: str) -> dict[str, str]:
    response = client.post("/api/auth/login", json={"username": name, "password": _PASSWORD})
    assert response.status_code == 200, response.text
    return {"X-CrowdDNA-CSRF": response.json()["csrf"]}


def _scenario() -> dict[str, Any]:
    return {"name": "=Synthetic example", "config": {
        "layout": {"width_m": 8, "height_m": 6, "entrances": [[0.5, 3]], "exits": [[7.5, 3]]},
        "parameters": {"population": 2, "duration_s": 5, "seed": 4_294_967_295},
    }}


def _upload_floorplan(database: SecurityStore, venue_id: str, floor_id: str, previous: str | None = None) -> str:
    picture = io.BytesIO()
    Image.new("RGB", (128, 128), "white" if previous is None else "black").save(picture, format="PNG")
    response = database.venues.upload_floorplan(
        venue_id, floor_id, picture.getvalue(), _ADMIN, content_type="image/png",
        original_filename="synthetic-reference.png", expected_revision_id=previous, note="Synthetic test reference",
    )
    return response["id"]


def _wait_for_status(client: TestClient, run_id: str, statuses: set[str], *, seconds: float = 50) -> dict[str, Any]:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        response = client.get(f"{_ROOT}/runs/{run_id}")
        assert response.status_code == 200, response.text
        value = response.json()
        if value["status"] in statuses:
            return value
        time.sleep(0.1)
    pytest.fail(f"Simulation did not transition to {sorted(statuses)} in {seconds:g} seconds.")


def test_real_seeded_runs_keep_revision_and_export_isolation(simulation_api: TestClient, database: SecurityStore) -> None:
    """Run the real spawned solver twice while retaining immutable input snapshots."""
    client = simulation_api
    assert client.get(f"{_ROOT}/scenarios").status_code == 401
    headers = _login(client, _OWNER.username)
    payload = _scenario()
    assert client.post(f"{_ROOT}/scenarios", json=payload).status_code == 403
    venue_id = database.venues.create_venue(VenueCreate(name="Sim hall", owner_username=_OWNER.username), _ADMIN)["id"]
    floor_id = database.venues.create_floor(venue_id, FloorCreate(name="Walkway"), _ADMIN)["id"]
    revision_id = _upload_floorplan(database, venue_id, floor_id)
    layout_ref = {"venue_id": venue_id, "floor_id": floor_id, "revision_id": revision_id}
    assert client.post(f"{_ROOT}/scenarios", headers=headers, json={**payload, "layout_ref": {
        **layout_ref, "revision_id": floor_id,
    }}).status_code == 404
    saved = client.post(f"{_ROOT}/scenarios", headers=headers, json={**payload, "layout_ref": layout_ref})
    assert saved.status_code == 201, saved.text
    scenario = saved.json()
    request = {"scenario_id": scenario["id"], "expected_revision": 1}
    run_ids = []
    for _ in range(2):
        queued = client.post(f"{_ROOT}/runs", headers=headers, json=request)
        assert queued.status_code == 202, queued.text
        run_ids.append(queued.json()["id"])
    later_revision = _upload_floorplan(database, venue_id, floor_id, revision_id)
    scenario_path = f"{_ROOT}/scenarios/{scenario['id']}"
    updated = client.put(scenario_path, headers=headers, json={
        **payload, "name": "Later scenario", "layout_ref": {**layout_ref, "revision_id": later_revision},
        "expected_revision": 1,
    })
    assert updated.status_code == 200, updated.text
    assert client.post(f"{_ROOT}/runs", headers=headers, json=request).status_code == 409
    completed = [_wait_for_status(client, key, {"completed", "failed"}) for key in run_ids]
    for result in completed:
        assert result["status"] == "completed", result["error"]
        assert result["artifact_kind"] == result["result"]["evidence_kind"] == "synthetic_simulation"
        assert result["layout_ref"] == layout_ref and result["scenario_revision"] == 1
        assert result["config"] == scenario["config"]
        assert result["result"]["frames"][-1]["time_s"] == 5
    assert completed[0]["result"] == completed[1]["result"]
    assert client.delete(f"{scenario_path}?expected_revision=2", headers=headers).status_code == 204
    endpoint = f"{_ROOT}/runs/{run_ids[0]}"
    exported = client.get(endpoint + "/export.json")
    assert exported.json() == completed[0]
    rows = list(csv.DictReader(io.StringIO(client.get(endpoint + "/export.csv").text)))
    assert rows and {row["artifact_kind"] for row in rows} == {"synthetic_simulation"}
    assert any(row["key"] == "scenario_name" and row["value"].startswith("'=") for row in rows)
    assert any(row["record"] == "trajectory" for row in rows)
    assert client.get("/api/investigation/artifacts").json()["artifacts"] == []
    assert client.get(f"/api/investigation/job/{run_ids[0]}").status_code == 404
    reader = _login(client, "sim-other")
    assert client.get(endpoint).status_code == 404
    assert client.get(endpoint + "/export.json").status_code == 404
    assert client.delete(endpoint, headers=reader).status_code == 404
    viewer = _login(client, "sim-viewer")
    assert client.post(f"{_ROOT}/scenarios", headers=viewer, json=payload).status_code == 403
    owner = _login(client, _OWNER.username)
    assert client.delete(endpoint, headers=owner).status_code == 204
    assert client.get(endpoint).status_code == 404


def _blocked_solver(config: str, output: Path, timeout: float) -> None:
    time.sleep(10)


def test_sweep_cancellation_and_hard_deadline(simulation_api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancel the active owned process, then kill an unresponsive worker at its deadline."""
    client = simulation_api
    headers = _login(client, _OWNER.username)
    monkeypatch.setattr(simulation_service, "_solve_in_child", _blocked_solver)
    client.app.state.simulation_service._timeout = 3
    saved = client.post(f"{_ROOT}/scenarios", headers=headers, json=_scenario())
    assert saved.status_code == 201, saved.text
    payload = {"scenario_id": saved.json()["id"], "expected_revision": 1, "parameter": "desired_speed_mps"}
    assert client.post(f"{_ROOT}/sweeps", headers=headers, json={**payload, "values": [1, 1.0]}).status_code == 422
    assert client.post(f"{_ROOT}/sweeps", headers=headers, json={**payload, "values": [1, 3]}).status_code == 422
    assert client.get(f"{_ROOT}/runs").json()["items"] == []
    sweep = client.post(f"{_ROOT}/sweeps", headers=headers, json={**payload, "values": [1, 1.6]})
    assert sweep.status_code == 202, sweep.text
    first, second = sweep.json()["items"]
    assert first["sweep"]["id"] == second["sweep"]["id"] and first["seed"] == second["seed"]
    assert [item["config"]["parameters"]["desired_speed_mps"] for item in (first, second)] == [1, 1.6]
    keys = {item["id"] for item in (first, second)}
    deadline = time.monotonic() + 2
    active = None
    while time.monotonic() < deadline and active is None:
        active = next((run for run in client.get(f"{_ROOT}/runs").json()["items"] if run["status"] == "running"), None)
        if active is None:
            time.sleep(0.05)
    assert active is not None
    active_path = f"{_ROOT}/runs/{active['id']}"
    assert client.delete(active_path, headers=headers).status_code == 409
    cancelled = client.post(active_path + "/cancel", headers=headers)
    assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancelled"
    timeout_key, = keys - {active["id"]}
    failed = _wait_for_status(client, timeout_key, {"failed"}, seconds=8)
    assert failed["error"] == "Simulation exceeded its runtime limit."
    assert failed["result"] is None
    assert client.get(active_path + "/export.csv").status_code == 409
    assert client.get(active_path).json()["status"] == "cancelled"


def test_startup_reconciles_interrupted_queue_and_secondary_service(database: SecurityStore) -> None:
    """Keep one scheduling owner and recover stale persisted runs on restart."""
    store = SimulationStore(database._connect, database._audit)
    saved = store.create_scenario(_OWNER, ScenarioCreate.model_validate(_scenario()))
    run, = store.enqueue(_OWNER, RunRequest(scenario_id=saved.id, expected_revision=1))
    assert store.claim_next() is not None
    service = simulation_service.make_simulation_service()
    secondary = simulation_service.make_simulation_service()
    try:
        assert store.run(_OWNER, run.id).status == "failed"
        with pytest.raises(simulation_service.SimulationUnavailable):
            secondary.submit(_OWNER, RunRequest(scenario_id=saved.id, expected_revision=1))
    finally:
        secondary.stop()
        service.stop()


def test_scheduler_retries_reconciles_and_preserves_metadata_cancel(
    simulation_api: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exhaust publication retries without trapping remaining rows as active forever."""
    client = simulation_api
    headers = _login(client, _OWNER.username)
    service = client.app.state.simulation_service
    calls = []

    def unavailable(*args: Any) -> None:
        calls.append(args[0])
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(service.store, "finish", unavailable)
    monkeypatch.setattr(service, "_execute", lambda run: (None, "Synthetic storage test"))
    saved = client.post(f"{_ROOT}/scenarios", headers=headers, json=_scenario())
    assert saved.status_code == 201, saved.text
    payload = {"scenario_id": saved.json()["id"], "expected_revision": 1}
    accepted = client.post(f"{_ROOT}/sweeps", headers=headers, json={
        **payload, "parameter": "population", "values": [1, 2],
    })
    assert accepted.status_code == 202, accepted.text
    for run in accepted.json()["items"]:
        failed = _wait_for_status(client, run["id"], {"failed"}, seconds=3)
        assert failed["error"] == "The local simulation worker stopped."
    assert len(calls) == 3 and len(set(calls)) == 1
    assert client.post(f"{_ROOT}/runs", headers=headers, json=payload).status_code == 503

    stranded, = service.store.enqueue(_OWNER, RunRequest.model_validate(payload))
    cancelled = client.post(f"{_ROOT}/runs/{stranded.id}/cancel", headers=headers)
    assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancelled"
