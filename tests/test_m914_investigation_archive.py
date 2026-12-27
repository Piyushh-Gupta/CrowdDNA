"""Historical inventory access, exact playback clocks, and pinned geometry."""

from collections.abc import Iterator
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.operational_models import Checkpoint, GeometryChange, Incident, Shape
from crowdflow_dna.api.operational_store import ServerProgress
from crowdflow_dna.api.security import Identity, security_store
from crowdflow_dna.live.camera_registry import CameraCreate
from crowdflow_dna.queueing.schemas import QueueUpdate, QueueWrite
from crowdflow_dna.simulation.schemas import SimulationConfig, SimulationLayout
from crowdflow_dna.simulation.store import RunRequest, ScenarioCreate, SimulationStore
from crowdflow_dna.venues.schemas import CameraAssignmentCreate, FloorCreate, OperationalEventCreate, VenueCreate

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


def test_occupancy_basis_transition_marks_continuity_break_and_withholds_comparison(
    archive_client: tuple[TestClient, Path],
) -> None:
    """Mid-stream basis changes set gap_before=True, expose provenance, and block cross-basis comparison."""
    client, root = archive_client
    mixed = _archived(root, video=False)
    mixed_rows = [
        {"observation": 1, "source_frame_index": 1, "epoch": 1, "timestamp_s": 12.0, "tracks": [],
         "active_tracks": 4, "valid": True, "geometry_revision": 1},
        {"observation": 2, "source_frame_index": 2, "epoch": 1, "timestamp_s": 12.25, "tracks": [],
         "occupancy_basis": "  ACTIVE_TRACKS ", "active_tracks": 5, "valid": True, "geometry_revision": 1},
        {"observation": 3, "source_frame_index": 3, "epoch": 1, "timestamp_s": 12.5, "tracks": [],
         "occupancy_basis": "density_assisted", "estimated_count": 11, "valid": True, "geometry_revision": 1},
        {"observation": 4, "source_frame_index": 4, "epoch": 1, "timestamp_s": 12.75, "tracks": [],
         "occupancy_basis": "density_assisted", "estimated_count": 12, "valid": True, "geometry_revision": 1},
    ]
    (root / mixed / "observations.jsonl").write_text("\n".join(map(json.dumps, mixed_rows)), encoding="utf-8")

    raw_only = _archived(root, video=False)
    raw_rows = [
        {"observation": i + 1, "source_frame_index": i + 1, "epoch": 1, "timestamp_s": 12.0 + i * 0.25,
         "tracks": [], "pedestrian_count": 3 + i, "valid": True, "geometry_revision": 1}
        for i in range(3)
    ]
    (root / raw_only / "observations.jsonl").write_text("\n".join(map(json.dumps, raw_rows)), encoding="utf-8")

    clean = _archived(root, video=False)
    _login(client, "archive-owner")

    mixed_detail = client.get(f"/api/investigation/live/{mixed}").json()
    timeline = mixed_detail["timeline"]
    assert timeline[0]["occupancy_basis"] == "active_tracks"
    assert timeline[1]["occupancy_basis"] == "active_tracks" and timeline[1]["gap_before"] is False
    assert timeline[2]["occupancy_basis"] == "density_assisted"
    assert timeline[2]["gap_before"] is True
    assert timeline[2]["basis_transition"] == "active_tracks->density_assisted"
    assert timeline[3]["gap_before"] is False
    assert mixed_detail["counting_mode"] == "discrete_tracking"
    assert mixed_detail["measurement_provenance"]["mixed_basis"] is True
    assert mixed_detail["measurement_provenance"]["observed_bases"] == ["active_tracks", "density_assisted"]
    assert len(mixed_detail["measurement_provenance"]["basis_transitions"]) == 1
    assert mixed_detail["linked_evidence"]["measurement_summary"]["observed_bases"] == ["active_tracks", "density_assisted"]
    assert mixed_detail["comparison"]["available"] is False
    assert "multiple occupancy measurement bases" in mixed_detail["comparison"]["withheld_reason"]

    # Boundary transition across start_s must also mark gap_before=True on the first returned row.
    paged = client.get(f"/api/investigation/live/{mixed}?start_s=12.5").json()["timeline"]
    assert paged[0]["gap_before"] is True
    assert paged[0]["basis_transition"] == "active_tracks->density_assisted"

    raw_detail = client.get(f"/api/investigation/live/{raw_only}").json()
    assert raw_detail["comparison"]["available"] is False
    assert "raw_detections" in raw_detail["comparison"]["withheld_reason"]

    clean_detail = client.get(f"/api/investigation/live/{clean}").json()
    assert clean_detail["comparison"]["available"] is True
    assert clean_detail["comparison"]["occupancy_basis"] == "session_mode_count"


def test_global_event_discovery_queue_measurements_rbac_dedup_pagination_and_coverage(
    archive_client: tuple[TestClient, Path],
) -> None:
    """Global events expose retained queue events with RBAC, dedup, pagination, and coverage disclosure."""
    client, root = archive_client
    store = security_store()
    admin = Identity("archive-admin", "admin", 0)
    owner = Identity("archive-owner", "operator", 0)
    other = Identity("other-owner", "operator", 0)

    owner_cam = store.cameras.create_camera(
        CameraCreate(display_name="Owner Gate Cam", source_id="replay:control", owner_username="archive-owner"),
        admin, source_kind="replay",
    )["id"]
    other_cam = store.cameras.create_camera(
        CameraCreate(display_name="Other Gate Cam", source_id="replay:other", owner_username="other-owner"),
        admin, source_kind="replay",
    )["id"]
    venue = store.venues.create_venue(VenueCreate(name="Main Hall", owner_username="archive-owner"), admin)["id"]
    floor = store.venues.create_floor(venue, FloorCreate(name="Ground"), admin)["id"]
    op_event = store.venues.create_event(venue, OperationalEventCreate(name="Ingress", floor_id=floor), admin)["id"]
    store.venues.assign_camera(venue, floor, CameraAssignmentCreate(camera_id=owner_cam), admin)

    def _make_live(owner_user: str, camera_id: str, source_id: str, *, with_video: bool) -> str:
        session_id = _archived(root, video=with_video)
        with store._connect() as db:
            db.execute("UPDATE ownership SET username=? WHERE kind='live' AND artifact=?", (owner_user, session_id))
            db.execute(
                """INSERT INTO camera_session_history(
                    session_id, camera_id, source_id, source_kind, owner_username, started_at, ended_at, final_state,
                    recording_enabled
                ) VALUES (?, ?, ?, 'replay', ?, 1700000000, 1700000060, 'completed', ?)""",
                (session_id, camera_id, source_id, owner_user, 1 if with_video else 0),
            )
        manifest_path = root / session_id / "session.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["camera_id"] = camera_id
        manifest["source"] = {"id": source_id}
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return session_id

    owner_session = _make_live("archive-owner", owner_cam, "replay:control", with_video=True)
    other_session = _make_live("other-owner", other_cam, "replay:other", with_video=False)
    store.venues.bind_event_session(owner, venue, op_event, session_id=owner_session)

    def _queue_write(camera_id: str, name: str, **extra: Any) -> QueueWrite:
        return QueueWrite(
            name=name, camera_id=camera_id, **extra,
            region={"kind": "zone", "id": str(uuid4()), "name": "Q", "points": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]},
            entry_gate={"kind": "line", "id": str(uuid4()), "name": "In", "points": [[0.1, 0.1], [0.1, 0.9]]},
            exit_gate={"kind": "line", "id": str(uuid4()), "name": "Out", "points": [[0.9, 0.1], [0.9, 0.9]]},
        )

    q_owner_v1 = store.queues.create(owner, _queue_write(
        owner_cam, "North Turnstile", venue_id=venue, floor_id=floor, event_id=op_event,
    ))
    q_owner_v2 = store.queues.revise(owner, str(q_owner_v1.id), QueueUpdate(
        **_queue_write(owner_cam, "Renamed Later").model_dump(), expected_revision=1,
    ))
    assert q_owner_v2.revision == 2

    ev_keep_1 = str(uuid4())
    ev_keep_2 = str(uuid4())
    ev_dedup = str(uuid4())
    store.queues.save_session(
        q_owner_v1, owner_session,
        summary={"timestamp_s": 12.5, "arrivals": 3}, series=[],
        events=[
            {"id": ev_keep_1, "kind": "wait_observed", "timestamp_s": 12.25, "epoch": 1, "source_frame_index": 2,
             "track_id": 7, "geometry_revision": 1, "gate_revision": 1, "wait_s": 4.5, "reason": None},
            {"id": ev_keep_2, "kind": "wait_censored", "timestamp_s": 12.5, "epoch": 1, "source_frame_index": 3,
             "track_id": 8, "geometry_revision": 1, "gate_revision": 1, "wait_s": None, "reason": "left_before_service"},
            {"id": ev_dedup, "kind": "wait_observed", "timestamp_s": 12.75, "epoch": 1, "source_frame_index": 4,
             "track_id": 9, "geometry_revision": 1, "gate_revision": 1, "wait_s": 2.0, "reason": None},
        ],
        clock="session_source_aligned", measurement_status="observed", finished=True,
    )

    q_other = store.queues.create(other, _queue_write(other_cam, "Other Private Queue"))
    ev_other = str(uuid4())
    store.queues.save_session(
        q_other, other_session,
        summary={"timestamp_s": 12.25, "arrivals": 1}, series=[],
        events=[
            {"id": ev_other, "kind": "wait_observed", "timestamp_s": 12.25, "epoch": 1, "source_frame_index": 2,
             "track_id": 1, "geometry_revision": 1, "gate_revision": 1, "wait_s": 1.2, "reason": None},
        ],
        clock="session_source_aligned", measurement_status="observed", finished=True,
    )

    # Add a synthetic simulation run that must NEVER surface in investigation event search.
    sim_store = SimulationStore(store._connect, store._audit)
    sim_scenario = sim_store.create_scenario(owner, ScenarioCreate(
        name="Synthetic Panic Scenario",
        config=SimulationConfig(
            layout=SimulationLayout(width_m=10, height_m=8, entrances=((1, 4),), exits=((9, 4),)),
        ),
    ))
    sim_store.enqueue(owner, RunRequest(scenario_id=sim_scenario.id, expected_revision=1))

    # Add an alert incident referencing ev_dedup so ev_dedup is deduplicated from queue rows.
    with store._connect() as db:
        db.execute(
            """INSERT INTO alert_incidents(
                id, title, source_kind, occurrence_count, evidence_classification, metric_kind, session_id,
                camera_id, venue_id, floor_id, event_id, severity, evidence_details, timestamp_s, captured_at,
                owner_username, created_by, updated_by, created_at, updated_at, last_seen_at
            ) VALUES (?, 'Queue alert for ev_dedup', 'rule_trigger', 1, 'validated_measurement_rule', 'queue_occupancy',
                      ?, ?, ?, ?, ?, 'warning', ?, 12.75, 1700000200, 'archive-owner', 'system', 'system',
                      1700000200, 1700000200, 1700000200)""",
            (
                str(uuid4()), owner_session, owner_cam, venue, floor, op_event,
                json.dumps({"queue_id": str(q_owner_v1.id), "queue_revision": 1, "queue_event_id": ev_dedup}),
            ),
        )

    _login(client, "archive-owner")
    resp = client.get("/api/investigation/events")
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    coverage = payload["search_coverage"]
    assert coverage["exhaustive"] is False
    assert {item["source"] for item in coverage["included_sources"]} == {
        "alert_incidents", "ops_incidents", "queue_measurements",
    }
    assert {item["source"] for item in coverage["excluded_sources"]} == {
        "retrospective_anomalies", "synthetic_simulations",
    }

    events = payload["events"]
    assert [ev["id"] for ev in events].count(ev_dedup) == 0
    queue_items = [ev for ev in events if ev["kind"] == "queue"]
    assert {ev["id"] for ev in queue_items} == {ev_keep_1, ev_keep_2}
    assert all(ev["evidence_classification"] == "queue_measurement" for ev in queue_items)
    assert all(ev["queue_id"] == str(q_owner_v1.id) and ev["queue_revision"] == 1 for ev in queue_items)
    assert all("North Turnstile" in ev["title"] for ev in queue_items)
    assert all(ev["media_time_s"] is None for ev in events)
    assert all("Synthetic" not in ev["title"] for ev in events)

    # Filters: kind, camera, venue/floor/event, severity, search, and pagination.
    assert client.get("/api/investigation/events", params={"kind": "job"}).json()["events"] == []
    assert len(client.get("/api/investigation/events", params={"kind": "live"}).json()["events"]) == 3
    assert len(client.get("/api/investigation/events", params={"camera_id": owner_cam}).json()["events"]) == 3
    assert len(client.get("/api/investigation/events", params={"venue_id": venue, "floor_id": floor, "event_id": op_event}).json()["events"]) == 3
    assert [ev["kind"] for ev in client.get("/api/investigation/events", params={"severity": "info"}).json()["events"]] == ["queue", "queue"]
    assert [ev["kind"] for ev in client.get("/api/investigation/events", params={"severity": "warning"}).json()["events"]] == ["incident"]
    assert len(client.get("/api/investigation/events", params={"search": "left_before_service"}).json()["events"]) == 1

    page_0 = client.get("/api/investigation/events", params={"limit": 2, "offset": 0}).json()
    page_1 = client.get("/api/investigation/events", params={"limit": 2, "offset": 2}).json()
    assert len(page_0["events"]) == 2 and page_0["has_more"] is True
    assert len(page_1["events"]) == 1 and page_1["has_more"] is False
    assert [ev["id"] for ev in [*page_0["events"], *page_1["events"]]] == [ev["id"] for ev in events]

    # Opening artifact_detail resolves verified media_time_s for the retained queue events.
    detail = client.get(f"/api/investigation/live/{owner_session}").json()
    detail_queue = {ev["id"]: ev for ev in detail["events"] if ev["kind"] == "queue"}
    assert detail_queue[ev_keep_1]["media_time_s"] == 0.25
    assert detail_queue[ev_keep_2]["media_time_s"] == 0.5

    # Other owner isolation: sees only own queue event and receives 404 on owner's artifact.
    _login(client, "other-owner")
    other_events = client.get("/api/investigation/events").json()["events"]
    assert [ev["id"] for ev in other_events] == [ev_other]
    assert client.get(f"/api/investigation/live/{owner_session}").status_code == 404

    # Admin sees both owners' retained queue events.
    _login(client, "archive-admin")
    admin_ids = {ev["id"] for ev in client.get("/api/investigation/events").json()["events"]}
    assert {ev_keep_1, ev_keep_2, ev_other}.issubset(admin_ids)
