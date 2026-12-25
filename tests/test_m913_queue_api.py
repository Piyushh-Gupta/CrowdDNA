"""Authenticated queue configuration, revision retention, and evidence isolation."""

from collections.abc import Iterator
import csv
import io
from pathlib import Path
import sqlite3
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.security import Identity, SecurityStore, security_store
from crowdflow_dna.live.camera_registry import CameraCreate, CameraUpdate
from crowdflow_dna.queueing.schemas import MAX_QUEUE_EVENTS, MAX_QUEUE_SAMPLES, QueueDefinition
from crowdflow_dna.venues.schemas import CameraAssignmentCreate, FloorCreate, OperationalEventCreate, VenueCreate

_ADMIN = Identity("queue-admin", "admin", 0)
_OWNER = Identity("queue-owner", "operator", 0)
_PASSWORD = "QueueTestingPass!123"


@pytest.fixture()
def queue_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, SecurityStore, str]]:
    """Set up isolated account, camera, and recording state without starting a feed."""
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security.sqlite3"))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "recordings"))
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(tmp_path / "jobs"))
    store = security_store()
    store.create_user(_ADMIN.username, "admin", _PASSWORD, bootstrap=True)
    for username, role in [(_OWNER.username, "operator"), ("another-owner", "operator"), ("queue-reader", "viewer")]:
        store.create_user(username, role, _PASSWORD, actor=_ADMIN.username)
    camera = _camera(store, _OWNER.username)
    app = create_app()
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        yield client, store, camera


def _camera(store: SecurityStore, owner: str) -> str:
    return store.cameras.create_camera(
        CameraCreate(display_name="Queue camera", source_id="queue-fixture", owner_username=owner),
        _ADMIN, source_kind="replay",
    )["id"]


def _login(client: TestClient, username: str) -> dict[str, str]:
    result = client.post("/api/auth/login", json={"username": username, "password": _PASSWORD})
    assert result.status_code == 200, result.text
    return {"X-CrowdDNA-CSRF": result.json()["csrf"]}


def _geometry(camera_id: str) -> dict[str, Any]:
    return {
        "name": "=Queue formula boundary", "camera_id": camera_id,
        "region": {"kind": "zone", "id": str(uuid4()), "name": "Queue", "points": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]},
        "entry_gate": {"kind": "line", "id": str(uuid4()), "name": "Entry", "points": [[0.2, 0.2], [0.2, 0.8]]},
        "exit_gate": {"kind": "line", "id": str(uuid4()), "name": "Exit", "points": [[0.8, 0.2], [0.8, 0.8]]},
    }


def test_queue_geometry_links_roles_and_revision_lifecycle(queue_api: tuple[TestClient, SecurityStore, str]) -> None:
    """Queue revisions enforce geometry, CSRF, camera ownership and linked floor contexts."""
    client, store, camera_id = queue_api
    payload = _geometry(camera_id)
    assert client.get("/api/queues").status_code == 401
    headers = _login(client, _OWNER.username)
    assert client.post("/api/queues", json=payload).status_code == 403
    assert client.post("/api/queues", headers=headers, json={**payload, "exit_gate": payload["entry_gate"]}).status_code == 422

    venue = store.venues.create_venue(VenueCreate(name="Hall", owner_username=_OWNER.username), _ADMIN)["id"]
    floor = store.venues.create_floor(venue, FloorCreate(name="Lower"), _ADMIN)["id"]
    upstairs = store.venues.create_floor(venue, FloorCreate(name="Upper"), _ADMIN)["id"]
    event = store.venues.create_event(venue, OperationalEventCreate(name="Doors", floor_id=floor), _ADMIN)["id"]
    linked = {**payload, "venue_id": venue, "floor_id": floor, "event_id": event}
    assert client.post("/api/queues", headers=headers, json=linked).status_code == 409
    store.venues.assign_camera(venue, floor, CameraAssignmentCreate(camera_id=camera_id), _ADMIN)
    assert client.post("/api/queues", headers=headers, json={**linked, "floor_id": upstairs}).status_code == 404

    created = client.post("/api/queues", headers=headers, json=linked)
    assert created.status_code == 201, created.text
    queue_id = created.json()["id"]
    path = f"/api/queues/{queue_id}"
    assert client.get(f"/api/queues?camera_id={camera_id}").json()["queues"] == [created.json()]
    replacement = {**linked, "expected_revision": 1, "name": "Afternoon queue", "exit_direction": "reverse"}
    revised = client.put(path, headers=headers, json=replacement)
    assert revised.status_code == 200, revised.text
    assert revised.json()["revision"] == 2
    assert client.put(path, headers=headers, json=replacement).status_code == 409
    assert client.delete(f"{path}?expected_revision=1", headers=headers).status_code == 409
    assert client.delete(f"{path}?expected_revision=2", headers=headers).status_code == 204
    assert store.queues.active_for_camera(camera_id) == []
    assert client.get(f"/api/queues?camera_id={camera_id}").json()["queues"] == []
    revisions = client.get(f"{path}/revisions").json()["revisions"]
    assert [item["revision"] for item in revisions] == [3, 2, 1]
    assert revisions[0]["retired"] and revisions[-1] == created.json()

    _login(client, "another-owner")
    assert client.get(path).status_code == 404
    assert client.get(f"{path}/revisions").status_code == 404
    assert client.get(f"/api/queues?camera_id={camera_id}").status_code == 404

    headers = _login(client, _ADMIN.username)
    reader_geo = _geometry(_camera(store, "queue-reader"))
    visible = client.post("/api/queues", headers=headers, json=reader_geo)
    assert visible.status_code == 201, visible.text
    headers = _login(client, "queue-reader")
    assert client.get(f"/api/queues/{visible.json()['id']}").status_code == 200
    assert client.post("/api/queues", headers=headers, json=reader_geo).status_code == 403


def test_queue_session_exports_pin_owner_geometry_and_limits(queue_api: tuple[TestClient, SecurityStore, str]) -> None:
    """Runs retain exact geometry after revision, survive reconnect, and cap exported evidence."""
    client, store, camera_id = queue_api
    headers = _login(client, _OWNER.username)
    payload = _geometry(camera_id)
    created = client.post("/api/queues", headers=headers, json=payload)
    assert created.status_code == 201, created.text
    pinned = QueueDefinition.model_validate(created.json())
    session_id = str(uuid4())
    store.claim("live", session_id, _OWNER.username)
    started = {"timestamp_s": 700.0, "occupancy": 4, "growth_per_min": -3.5}
    series = [{"timestamp_s": float(i), "valid": True} for i in range(MAX_QUEUE_SAMPLES + 1)]
    events = [{"timestamp_s": float(i), "kind": "wait_observed"} for i in range(MAX_QUEUE_EVENTS + 1)]
    assert store.queues.save_session(
        pinned, session_id, summary=started, series=series, events=events,
        limits={"events_truncated": True}, clock="session_source_aligned", measurement_status="observed", finished=True,
    )
    unavailable = str(uuid4())
    assert not store.queues.save_session(pinned, unavailable, summary={}, series=[], events=[])
    assert not store.queues.save_session(pinned, session_id, summary={}, series=[], events=[])

    path = f"/api/queues/{pinned.id}"
    result = client.put(path, headers=headers, json={**payload, "expected_revision": 1, "name": "Later geometry"})
    assert result.status_code == 200, result.text
    reopened = SecurityStore(store.path)
    assert reopened.queues.get(_OWNER, str(pinned.id)).revision == 2
    history = f"{path}/sessions/{session_id}"
    result = client.get(history)
    assert result.status_code == 200, result.text
    report = result.json()
    assert report["definition"] == created.json()
    assert report["summary"] == started and report["limits"]["events_truncated"] is True
    assert report["status"] == "finished" and report["recording_available"] is False
    assert len(report["series"]) == MAX_QUEUE_SAMPLES and report["series"][0]["timestamp_s"] == 1
    assert len(report["events"]) == MAX_QUEUE_EVENTS and report["events"][0]["timestamp_s"] == 1
    assert client.get(f"{history}?revision=2").status_code == 404
    assert client.get(f"{path}/sessions").json()["sessions"][0]["revision"] == 1

    exported_json = client.get(f"{history}.json")
    assert exported_json.status_code == 200 and exported_json.headers["content-disposition"].startswith("attachment")
    assert exported_json.json() == report
    exported_csv = client.get(f"{history}.csv")
    assert exported_csv.status_code == 200 and exported_csv.headers["content-disposition"].startswith("attachment")
    row = next(csv.DictReader(io.StringIO(exported_csv.text)))
    assert row["queue_name"] == "'=Queue formula boundary" and row["growth_per_min"] == "-3.5"
    assert row["queue_revision"] == "1" and row["session_id"] == session_id

    _login(client, "another-owner")
    assert client.get(f"{history}.csv").status_code == 404
    assert client.get(f"{history}.json").status_code == 404
    foreign_session = str(uuid4())
    store.claim("live", foreign_session, "another-owner")
    assert not store.queues.save_session(pinned, foreign_session, summary=started, series=[], events=[], finished=True)
    headers = _login(client, _OWNER.username)
    assert client.get(f"{path}/sessions/{foreign_session}").status_code == 404
    assert len(client.get(f"{path}/sessions").json()["sessions"]) == 1

    assert store.cameras.delete_camera(camera_id, _ADMIN, active_session=False)
    assert client.get(path).status_code == 404
    assert client.put(path, headers=headers, json={**payload, "expected_revision": 2}).status_code == 404
    assert client.get(history).json() == report
    assert len(client.get(f"{path}/sessions").json()["sessions"]) == 1
    _login(client, "another-owner")
    assert client.get(history).status_code == 404
    assert client.get(f"{path}/sessions").status_code == 404
    assert store.permits(_OWNER, "live", session_id)
    store.remove_artifact("live", session_id, _OWNER.username, "recording_deleted")
    with sqlite3.connect(store.path) as connection:
        assert not connection.execute("SELECT 1 FROM queue_measurements WHERE session_id=?", (session_id,)).fetchone()
        assert connection.execute("SELECT count(*) FROM queue_revisions WHERE queue_id=?", (str(pinned.id),)).fetchone()[0] == 2


def test_retired_camera_context_preserves_reassignment_isolation(queue_api: tuple[TestClient, SecurityStore, str]) -> None:
    """Reassignment and camera removal keep evidence under the same dual authorization contract."""
    client, store, camera_id = queue_api
    headers = _login(client, _OWNER.username)
    result = client.post("/api/queues", headers=headers, json=_geometry(camera_id))
    assert result.status_code == 201, result.text
    pinned = QueueDefinition.model_validate(result.json())
    original_run, transferred_run = str(uuid4()), str(uuid4())
    store.claim("live", original_run, _OWNER.username)
    assert store.queues.save_session(pinned, original_run, summary={}, series=[], events=[], finished=True)
    reassigned = store.cameras.update_camera(
        camera_id, CameraUpdate(owner_username="another-owner"), _ADMIN, source_kind="replay", active_session=False,
    )
    assert reassigned is not None and reassigned["owner_username"] == "another-owner"
    store.claim("live", transferred_run, "another-owner")
    assert store.queues.save_session(pinned, transferred_run, summary={}, series=[], events=[], finished=True)
    path = f"/api/queues/{pinned.id}/sessions"
    assert client.get(f"{path}/{original_run}").status_code == 404
    _login(client, "another-owner")
    assert client.get(f"{path}/{original_run}").status_code == 404
    assert client.get(f"{path}/{transferred_run}").status_code == 200

    assert store.cameras.delete_camera(camera_id, _ADMIN, active_session=False)
    assert client.get(f"{path}/{original_run}").status_code == 404
    assert client.get(f"{path}/{transferred_run}").status_code == 200
    _login(client, _OWNER.username)
    assert client.get(f"{path}/{original_run}").status_code == 404
    assert client.get(f"{path}/{transferred_run}").status_code == 404
    _login(client, _ADMIN.username)
    assert len(client.get(path).json()["sessions"]) == 2


def test_queue_replacement_source_requires_a_new_geometry_revision(
    queue_api: tuple[TestClient, SecurityStore, str],
) -> None:
    """A camera source change must not redeploy previous geometry or rewrite evidence."""
    client, store, camera_id = queue_api
    headers = _login(client, _OWNER.username)
    payload = _geometry(camera_id)
    assert client.post("/api/queues", headers=headers, json={**payload, "source_id": "spoofed"}).status_code == 422
    result = client.post("/api/queues", headers=headers, json=payload)
    assert result.status_code == 201, result.text
    pinned = QueueDefinition.model_validate(result.json())
    assert pinned.source_id == "queue-fixture"
    assert store.queues.active_for_camera(camera_id) == [pinned]
    session_id = str(uuid4())
    store.claim("live", session_id, _OWNER.username)
    assert store.queues.save_session(pinned, session_id, summary={}, series=[], events=[], finished=True)

    replaced = store.cameras.update_camera(
        camera_id, CameraUpdate(source_id="replacement-source"), _ADMIN, source_kind="replay", active_session=False,
    )
    assert replaced is not None and replaced["source_id"] == "replacement-source"
    assert store.queues.active_for_camera(camera_id) == []
    stale_session = str(uuid4())
    store.claim("live", stale_session, _OWNER.username)
    assert not store.queues.save_session(pinned, stale_session, summary={}, series=[], events=[])
    path = f"/api/queues/{pinned.id}"
    assert client.get(path).json()["source_id"] == "queue-fixture"
    reviewed = client.put(path, headers=headers, json={**payload, "expected_revision": 1})
    assert reviewed.status_code == 200, reviewed.text
    assert reviewed.json()["revision"] == 2 and reviewed.json()["source_id"] == "replacement-source"
    assert [queue.revision for queue in store.queues.active_for_camera(camera_id)] == [2]
    assert client.get(f"{path}/sessions/{session_id}").json()["definition"]["source_id"] == "queue-fixture"
