"""Historical inventory access, exact playback clocks, and pinned geometry."""

from collections.abc import Iterator
import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.operational_models import Checkpoint, GeometryChange, Incident, Shape
from crowdflow_dna.api.operational_store import ServerProgress
from crowdflow_dna.api.security import Identity, security_store
from crowdflow_dna.venues.schemas import FloorCreate, OperationalEventCreate, VenueCreate

_PASSWORD = "InvestigationFixture1!"


@pytest.fixture()
def archive_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, Path]]:
    """Open isolated ownership state and use the normal authenticated routes."""
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security.sqlite3"))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "recordings"))
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(tmp_path / "jobs"))
    store = security_store()
    store.create_user("archive-admin", "admin", _PASSWORD, bootstrap=True)
    for username in ("archive-owner", "other-owner"):
        store.create_user(username, "operator", _PASSWORD, actor="archive-admin")
    with TestClient(create_app(), base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        yield client, tmp_path / "recordings"


def _login(client: TestClient, username: str) -> None:
    response = client.post("/api/auth/login", json={"username": username, "password": _PASSWORD})
    assert response.status_code == 200, response.text


def _archived(root: Path, video: bool) -> str:
    artifact = str(uuid4())
    security_store().claim("live", artifact, "archive-owner")
    directory = root / artifact
    directory.mkdir(parents=True)
    manifest = {"id": artifact, "camera_id": str(uuid4()), "state": "completed", "created_at": 1700000000,
                "source": {"id": "replay:control"}, "config": {"sampling": "fixed", "interval": 1,
                                                                  "counting_mode": "discrete_tracking"},
                "metadata": {"width": 32, "height": 32}, "recording": {"exports_ready": True}}
    (directory / "session.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = [{"observation": i + 1, "source_frame_index": i + 1, "epoch": 1, "timestamp_s": 12.0 + i * 0.25,
             "tracks": [], "estimated_count": i, "valid": i != 2, "geometry_revision": 1}
            for i in range(6)]
    (directory / "observations.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    if video:
        writer = cv2.VideoWriter(str(directory / "recording.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 4, (32, 32))
        assert writer.isOpened()
        try:
            for _ in rows:
                writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
        finally:
            writer.release()
    return artifact


def test_recording_history_uses_exact_clock_and_observed_geometry(archive_client: tuple[TestClient, Path]) -> None:
    """A retained recording has independent source/media clocks and immutable observed revision."""
    client, root = archive_client
    artifact = _archived(root, video=True)
    store = security_store()
    store.operations.revise("live", artifact, "archive-owner", GeometryChange(expected_revision=None, shapes=[]))
    store.operations.revise("live", artifact, "archive-owner", GeometryChange(expected_revision=1, shapes=[]))
    _login(client, "archive-owner")
    listing = client.get("/api/investigation/artifacts?kind=live&limit=1")
    assert listing.status_code == 200, listing.text
    assert listing.json()["artifacts"][0]["id"] == artifact
    assert client.get("/api/investigation/events").json()["events"] == []

    path = f"/api/investigation/live/{artifact}"
    response = client.get(path + "?limit=2")
    assert response.status_code == 200, response.text
    detail = response.json()
    assert detail["media"]["mapping_state"] == "verified"
    assert detail["timeline"][0]["source_time_s"] == 12.0 and detail["timeline"][0]["media_time_s"] == 0.0
    assert detail["timeline"][1]["source_time_s"] == 12.25 and detail["timeline"][1]["media_time_s"] == 0.25
    assert [rev["revision"] for rev in detail["geometry_revisions"]] == [1]
    assert detail["next_start_s"] == 12.5 and detail["has_more"]
    following = client.get(path + "?start_s=12.5&limit=2").json()["timeline"]
    assert following[0]["valid"] is False and following[0]["occupancy"] is None
    assert following[1]["gap_before"]

    _login(client, "other-owner")
    assert client.get(path).status_code == 404
    assert client.get("/api/investigation/artifacts?kind=live").json()["artifacts"] == []


def test_observations_remain_available_without_seek_proof(archive_client: tuple[TestClient, Path]) -> None:
    """A missing or corrupt video never supplies a guessed media offset."""
    client, root = archive_client
    artifact = _archived(root, video=False)
    _login(client, "archive-owner")
    path = f"/api/investigation/live/{artifact}"
    status = client.get(path).json()
    assert status["media"] == {"state": "unavailable", "mapping_state": "unavailable", "url": None}
    assert len(status["timeline"]) == 6 and all(item["media_time_s"] is None for item in status["timeline"])
    (root / artifact / "recording.mp4").touch()
    assert client.get(path).json()["media"]["state"] == "corrupt"
    (root / artifact / "recording.mp4").unlink()
    (root / artifact / "observations.jsonl").unlink()
    assert client.get(path).json()["media"]["state"] == "missing"


def test_materialized_events_use_historical_binding_and_authoritative_anchors(
    archive_client: tuple[TestClient, Path],
) -> None:
    """Alert projections cannot replace archived placement or confer proof on browser markers."""
    client, root = archive_client
    artifact = _archived(root, video=True)
    store = security_store()
    owner = Identity("archive-owner", "operator", 0)
    venue = store.venues.create_venue(VenueCreate(name="Archived venue"), owner)["id"]
    floor = store.venues.create_floor(venue, FloorCreate(name="Archived floor"), owner)["id"]
    event = store.venues.create_event(venue, OperationalEventCreate(name="Recorded event", floor_id=floor), owner)["id"]
    store.venues.bind_event_session(owner, venue, event, session_id=artifact)
    current_venue, current_floor, current_event = (str(uuid4()) for _ in range(3))
    shape = Shape(id=uuid4(), name="Archived zone", kind="zone", points=[(0, 0), (1, 0), (1, 1), (0, 1)])
    store.operations.revise("live", artifact, owner.username, GeometryChange(expected_revision=None, shapes=[shape]))

    for origin, incident in (
        ("server", Incident(id=uuid4(), shape_id=shape.id, type="Entry", time=12.25, frame=2, epoch=1)),
        ("legacy", Incident(id=uuid4(), shape_id=shape.id, type="Exit", time=12.25, frame=2, epoch=1)),
        ("operator", Incident(id=uuid4(), type="Bookmark", time=12.25, frame=2, epoch=1)),
    ):
        checkpoint = Checkpoint(revision=1, run_id=uuid4(), serial=1, first_time=12, last_time=13, clock="session",
                                metrics=[], incidents=[incident])
        store.operations.checkpoint("live", artifact, owner.username, checkpoint,
                                    server=ServerProgress(6, 0, True) if origin == "server" else None,
                                    bookmark=origin == "operator")

    _login(client, owner.username)
    path = f"/api/investigation/live/{artifact}"
    raw = client.get(path).json()["events"]
    assert {row["title"]: row["media_time_s"] for row in raw} == {"Entry": 0.25, "Exit": None, "Bookmark": None}
    store.alerts.list_incidents(owner)
    with store._connect() as db:
        db.execute("UPDATE alert_incidents SET venue_id=?, floor_id=?, event_id=? WHERE ops_artifact=?",
                   (current_venue, current_floor, current_event, artifact))

    inventory = "/api/investigation/events"
    for key, old, new in (("venue_id", venue, current_venue), ("floor_id", floor, current_floor),
                          ("event_id", event, current_event)):
        assert len(client.get(inventory, params={key: old}).json()["events"]) == 3
        assert client.get(inventory, params={key: new}).json()["events"] == []
    detail = client.get(path).json()["events"]
    assert len(detail) == 3 and all(row["kind"] == "incident" for row in detail)
    assert {row["title"].split(":")[0]: row["media_time_s"] for row in detail} == {
        "Entry": 0.25, "Exit": None, "Bookmark": None,
    }
    assert {row["evidence_classification"] for row in detail} >= {"legacy_browser", "operator_bookmark"}


def test_alert_seek_requires_trusted_origin_and_unambiguous_session(archive_client: tuple[TestClient, Path]) -> None:
    """Numeric alerts seek through proven timestamps and cross-session deduplication fails closed."""
    client, root = archive_client
    artifact = _archived(root, video=True)
    rule_id, queue_id = str(uuid4()), str(uuid4())
    details = json.dumps({"queue_id": queue_id, "queue_revision": 1, "tracking_epoch": 1})
    records = (
        ("Numeric", "rule_trigger", 1, "validated_measurement_rule", "estimated_count", "numeric"),
        ("Deduplicated", "rule_trigger", 2, "validated_measurement_rule", "estimated_count", "cross-session"),
        ("Manual", "manual", 1, "experimental_indicator", "estimated_count", "manual"),
        ("Queue bound", "rule_trigger", 2, "experimental_indicator", "queue_occupancy", f"{rule_id}:{artifact}:{queue_id}:1:1"),
        ("Queue wrong session", "rule_trigger", 2, "experimental_indicator", "queue_occupancy", f"{rule_id}:{uuid4()}:{queue_id}:1:1"),
    )
    with security_store()._connect() as db:
        db.execute("""INSERT INTO alert_rules(id, name, scope_kind, metric_kind, operator, owner_username,
                                             created_by, updated_by, created_at, updated_at)
                      VALUES (?, 'Queue setup', 'camera', 'queue_occupancy', 'gte', 'archive-owner',
                              'archive-owner', 'archive-owner', 1, 1)""", (rule_id,))
        db.executemany("""INSERT INTO alert_incidents(id, title, source_kind, occurrence_count, evidence_classification,
                    metric_kind, dedup_key, rule_id, session_id, evidence_details, timestamp_s, captured_at,
                    owner_username, created_by, updated_by, created_at, updated_at, last_seen_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 12.25, 1700000000,
                            'archive-owner', 'system', 'system', 1700000000, 1700000000, 1700000000)""",
                       [(str(uuid4()), *record, rule_id, artifact, details) for record in records])
    _login(client, "archive-owner")
    detail = client.get(f"/api/investigation/live/{artifact}")
    assert detail.status_code == 200, detail.text
    evidence = {row["title"]: (row["source_time_s"], row["media_time_s"]) for row in detail.json()["events"]}
    assert evidence == {"Numeric": (12.25, 0.25), "Queue bound": (12.25, 0.25), "Deduplicated": (None, None),
                        "Queue wrong session": (None, None), "Manual": (None, None)}


def test_legacy_inventory_uses_retained_manifest_before_pagination(archive_client: tuple[TestClient, Path]) -> None:
    """Legacy recordings get their date and camera filters from their authorized manifest."""
    client, root = archive_client
    older = _archived(root, video=False)
    newer = _archived(root, video=False)
    path = root / newer / "session.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["created_at"] = 1700000100
    path.write_text(json.dumps(manifest), encoding="utf-8")
    _login(client, "archive-owner")
    inventory = "/api/investigation/artifacts"
    for offset, expected in enumerate((newer, older)):
        rows = client.get(inventory, params={"kind": "live", "limit": 1, "offset": offset}).json()["artifacts"]
        assert [row["id"] for row in rows] == [expected]
    filtered = client.get(inventory, params={"kind": "live", "from_ts": 1700000050, "camera_id": manifest["camera_id"]})
    assert filtered.status_code == 200, filtered.text
    assert [row["id"] for row in filtered.json()["artifacts"]] == [newer]
    _login(client, "other-owner")
    assert client.get(inventory, params={"kind": "live", "camera_id": manifest["camera_id"]}).json()["artifacts"] == []
