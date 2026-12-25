"""Verify camera-session queue measurement, alerts and historical provenance together."""

from collections.abc import Iterator
from pathlib import Path
from threading import Event
import time
from typing import Any
from uuid import UUID

from fastapi.testclient import TestClient
import pytest

from crowdflow_dna.alerts.evaluator import alert_evaluator
from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.passage_intelligence import PassageObservation
from crowdflow_dna.api.routes import live
from crowdflow_dna.api.security import security_store
from crowdflow_dna.live.schemas import SessionConfig
from crowdflow_dna.queueing.runtime import LiveQueueAnalysis
from crowdflow_dna.queueing.schemas import QueueDefinition


@pytest.fixture()
def queue_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Build isolated API state with one enrolled replay alias and two roles."""
    replays = tmp_path / "replays"
    replays.mkdir()
    (replays / "queue.mp4").touch()
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security.sqlite3"))
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(replays))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "recordings"))
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(live, "_sessions", {})
    store = security_store()
    store.create_user("queue-admin", "admin", "QueueIntegration123!", bootstrap=True)
    store.create_user("queue-successor", "operator", "QueueIntegration123!", actor="queue-admin")
    with TestClient(create_app(), base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        yield client


def _login(client: TestClient, username: str) -> dict[str, str]:
    response = client.post("/api/auth/login", json={"username": username, "password": "QueueIntegration123!"})
    assert response.status_code == 200, response.text
    return {"X-CrowdDNA-CSRF": response.json()["csrf"]}


def _shape(key: int, kind: str, points: list[tuple[float, float]]) -> dict[str, Any]:
    return {"id": str(UUID(int=key)), "name": f"Shape {key}", "kind": kind, "points": points}


def _definition(camera: str) -> dict[str, Any]:
    return {
        "name": "Original queue", "camera_id": camera,
        "region": _shape(1, "zone", [(.2, .1), (.8, .1), (.8, .9), (.2, .9)]),
        "entry_gate": _shape(2, "line", [(.2, .7), (.2, .3)]),
        "service_gate": _shape(3, "line", [(.6, .7), (.6, .3)]),
        "exit_gate": _shape(4, "line", [(.8, .7), (.8, .3)]),
    }


def test_queue_live_pipeline_pins_geometry_and_scopes_experimental_alert(queue_client: TestClient) -> None:
    """The same admitted frames drive alerts and the historical report independently of preview delivery."""
    client = queue_client
    headers = _login(client, "queue-admin")
    source = next(row["id"] for row in client.get("/api/live/sources").json() if row["kind"] == "replay")

    def create_camera(name: str) -> str:
        response = client.post("/api/cameras", headers=headers, json={"display_name": name, "source_id": source})
        assert response.status_code == 201, response.text
        return response.json()["id"]

    camera = create_camera("Queue camera")
    other_camera = create_camera("Unrelated camera")
    definition = _definition(camera)
    result = client.post("/api/queues", headers=headers, json=definition)
    assert result.status_code == 201, result.text
    queue_id = result.json()["id"]
    rule_payload = {
        "name": "Visible queue threshold", "metric_kind": "queue_occupancy", "queue_id": queue_id,
        "camera_id": other_camera, "operator": "gte", "threshold_value": 1,
        "persistence_s": 0, "cooldown_s": 0,
    }
    assert client.post("/api/alerts/rules", headers=headers, json=rule_payload).status_code == 404
    rule = client.post("/api/alerts/rules", headers=headers, json={**rule_payload, "camera_id": camera})
    assert rule.status_code == 201, rule.text
    rule_id = rule.json()["id"]
    assert rule.json()["queue_id"] == queue_id
    assert "Real-world queue accuracy" in rule.json()["experimental_notice"]

    def allocate(opted_in: bool, owner: str = "queue-admin") -> live.LiveSession:
        with live._lock:
            return live._allocate_session_locked(
                SessionConfig(source_id=source, interval=1, recording=False, experimental_notifications=opted_in),
                live._source(source), owner_username=owner, actor_username="queue-admin", camera_id=camera,
            )

    def analyze(session: live.LiveSession) -> dict[str, Any]:
        analysis = session.operational_analysis
        assert analysis is not None and session._observation_sink is not None
        analysis.set_clock_name("session_source_aligned")
        captured = time.time() - 10
        for i, x in enumerate([.12, .26, .40, .65, .86], start=1):
            analysis.observe(
                frame=i, ordinal=i, epoch=1, time=float(i - 1), step=1, fps=1,
                tracks=[{"track_id": 7, "x": 100 * x - 2, "y": 46, "w": 4, "h": 4}],
                width=100, height=100, valid=True,
            )
            session._observation_sink({
                "observation": i, "source_frame_index": i, "epoch": 1, "timestamp_s": i - 1,
                "captured_at": captured + i, "valid": True, "fresh": True,
            }, {})
        analysis.finish()
        path = f"/api/queues/{queue_id}/sessions/{session.id}"
        response = client.get(path)
        assert response.status_code == 200, response.text
        return response.json()

    try:
        configured = allocate(True)
        default = allocate(False)
        revised = client.put(f"/api/queues/{queue_id}", headers=headers, json={
            **definition, "name": "Next-session queue", "expected_revision": 1,
        })
        assert revised.status_code == 200, revised.text
        assert revised.json()["revision"] == 2

        assert analyze(default)["summary"]["arrivals"] == 1
        assert client.get("/api/alerts/incidents").json()["total"] == 0
        report = analyze(configured)
        assert report["definition"]["name"] == "Original queue"
        assert report["definition"]["revision"] == 1
        assert report["summary"]["observed_wait_mean_s"] == 2.0
        assert report["summary"]["services"] == report["summary"]["exits"] == 1
        assert report["status"] == "finished" and report["recording_available"] is False
        assert report["clock"] == "session_source_aligned"
        assert client.get(f"/api/queues/{queue_id}/sessions/{configured.id}?revision=2").status_code == 404
        export = client.get(f"/api/queues/{queue_id}/sessions/{configured.id}.csv")
        assert export.status_code == 200 and "wait_observed" in export.text

        incidents = client.get("/api/alerts/incidents").json()["items"]
        assert len(incidents) == 1
        event = incidents[0]
        assert event["session_id"] == configured.id and event["rule_id"] == rule_id
        assert event["experimental_notice"] == rule.json()["experimental_notice"]
        assert event["evidence_classification"] == "experimental_indicator"
        assert event["evidence_details"]["queue_id"] == queue_id
        assert event["evidence_details"]["queue_revision"] == 1

        transfer = client.patch(f"/api/cameras/{camera}", headers=headers, json={"owner_username": "queue-successor"})
        assert transfer.status_code == 200, transfer.text
        assert client.patch(f"/api/alerts/rules/{rule_id}", headers=headers, json={"threshold_value": 0}).status_code == 404
        assert analyze(allocate(True, "queue-successor"))["definition"]["revision"] == 2
        assert client.get("/api/alerts/incidents").json()["total"] == 1
    finally:
        alert_evaluator.clear_rule(rule_id)


def test_queue_checkpoints_coalesce_while_storage_is_busy() -> None:
    """A blocked persistence worker cannot stall admitted observations or build a queue of snapshots."""
    entered, release, second = Event(), Event(), Event()
    saved: list[tuple[float, bool]] = []

    class Store:
        def save_session(self, _: QueueDefinition, session_id: str, **report: Any) -> None:
            if not saved:
                entered.set()
                release.wait(timeout=5)
            saved.append((report["summary"]["timestamp_s"], report["finished"]))
            if len(saved) == 2:
                second.set()

    definition = QueueDefinition.model_validate({
        **_definition(str(UUID(int=30))), "id": str(UUID(int=40)), "revision": 1,
        "source_id": "queue.mp4", "created_at": 0, "created_by": "queue-admin",
    })
    wall = [0.0]
    analysis = LiveQueueAnalysis(Store(), str(UUID(int=50)), [definition], monotonic_clock=lambda: wall[0])

    def observe(index: int) -> None:
        wall[0] += 2
        analysis.observe(PassageObservation(index + 1, 1, float(index), None, 1, 1.5, {7: (.5, .5)}))

    try:
        observe(0)
        assert entered.wait(timeout=2)
        observe(1)
        observe(2)
        assert analysis.alert_evidence(epoch=1, ordinal=3)[str(definition.id)]["occupancy"] == 1
        assert not analysis.alert_evidence(epoch=1, ordinal=2)
        assert not saved
        release.set()
        assert second.wait(timeout=2)
    finally:
        release.set()
        analysis.finish()
    assert saved == [(0.0, False), (2.0, False), (2.0, True)]
