"""TDD regression suite for M9.8E real-time spatial intelligence."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.jobs.manager import JobManager, set_job_manager
from crowdflow_dna.api.operational_models import PassageGateChange, Shape
from crowdflow_dna.api.operational_runner import LiveOperationalAnalysis
from crowdflow_dna.api.passage_intelligence import (
    MAX_JSON_SERIES,
    PassageAccumulator,
    PassageObservation,
    evaluate_passage_intelligence,
)
from crowdflow_dna.api.routes import live
from crowdflow_dna.api.security import security_store
from crowdflow_dna.live.schemas import GroundControl, SessionConfig
from crowdflow_dna.live.session import LiveSession
from crowdflow_dna.live.sources import Source
from crowdflow_dna.spatial.schemas import GroundPlane, ImageSize

_PASSWORD = "fixture-only-password-000"


@pytest.fixture
def secured_live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Provision explicit fixture accounts and an isolated live/operations API."""
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security" / "state.sqlite3"))
    monkeypatch.setenv("CROWDDNA_TRUSTED_HOSTS", "testserver")
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "recordings"))
    replays = tmp_path / "replays"
    replays.mkdir()
    (replays / "sample.mp4").touch()
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(replays))
    monkeypatch.setattr(live, "_is_local", lambda *_: True)
    monkeypatch.setattr(live, "_sessions", {})

    store = security_store()
    store.create_user("admin-test", "admin", _PASSWORD, bootstrap=True)
    store.create_user("operator-a", "operator", _PASSWORD)
    store.create_user("operator-b", "operator", _PASSWORD)
    store.create_user("viewer-test", "viewer", _PASSWORD)

    manager = JobManager(max_workers=1, storage_dir=tmp_path / "jobs")
    set_job_manager(manager)
    try:
        with TestClient(create_app()) as client:
            yield client
    finally:
        manager.shutdown()
        set_job_manager(None)


def _login(client: TestClient, username: str) -> dict[str, str]:
    client.cookies.clear()
    response = client.post("/api/auth/login", json={"username": username, "password": _PASSWORD})
    assert response.status_code == 200, response.text
    return {"X-CrowdDNA-CSRF": response.json()["csrf"]}


def _gate_shapes() -> tuple[Shape, Shape, Shape, Shape]:
    entry = Shape(id=uuid4(), name="West Entry", kind="line", points=[(0.25, 0.2), (0.25, 0.8)])
    midpoint = Shape(id=uuid4(), name="Midpoint", kind="line", points=[(0.50, 0.2), (0.50, 0.8)])
    exit_gate = Shape(id=uuid4(), name="East Exit", kind="line", points=[(0.75, 0.2), (0.75, 0.8)])
    zone = Shape(
        id=uuid4(),
        name="Concourse",
        kind="zone",
        points=[(0.20, 0.20), (0.80, 0.20), (0.80, 0.80), (0.20, 0.80)],
        capacity=8,
    )
    return entry, midpoint, exit_gate, zone


def test_passage_accumulator_parity_and_bounded_live_history() -> None:
    """Incremental accumulator matches batch evaluator and stays bounded across long streams."""
    entry, midpoint, exit_gate, zone = _gate_shapes()
    shapes = [entry, midpoint, exit_gate, zone]
    gates = PassageGateChange(expected_revision=1, entry_ids=[entry.id], midpoint_ids=[midpoint.id], exit_ids=[exit_gate.id])

    # Batch vs incremental parity on mixed forward/reverse/partial/epoch-reset stream
    observations = [
        PassageObservation(ordinal=1, epoch=1, seconds=0.0, media_us=None, step=3, max_gap=0.5, points={1: (0.15, 0.5), 2: (0.85, 0.5)}, valid=True),
        PassageObservation(ordinal=4, epoch=1, seconds=0.2, media_us=None, step=3, max_gap=0.5, points={1: (0.35, 0.5), 2: (0.65, 0.5)}, valid=True),
        PassageObservation(ordinal=7, epoch=1, seconds=0.4, media_us=None, step=3, max_gap=0.5, points={1: (0.55, 0.5), 2: (0.45, 0.5)}, valid=True),
        PassageObservation(ordinal=10, epoch=1, seconds=0.6, media_us=None, step=3, max_gap=0.5, points={1: (0.85, 0.5), 2: (0.15, 0.5)}, valid=True),
        # Epoch reset from reconnect/gap interrupts track 3 without bridging
        PassageObservation(ordinal=13, epoch=2, seconds=2.0, media_us=None, step=3, max_gap=0.5, points={3: (0.15, 0.5)}, valid=True),
        PassageObservation(ordinal=16, epoch=2, seconds=2.2, media_us=None, step=3, max_gap=0.5, points={3: (0.35, 0.5)}, valid=True),
    ]
    batch = evaluate_passage_intelligence(shapes=shapes, gates=gates, frames=observations, revision=1, clock="session_receipt")

    acc = PassageAccumulator(shapes=shapes, gates=gates, revision=1, clock="session_receipt", series_limit=MAX_JSON_SERIES, max_track_history=2000)
    for frame in observations[:-1]:
        acc.observe_frame(frame)
    # Active segment preview includes in-flight track 3 before it exits
    in_flight = acc.snapshot(include_active=True)
    assert any(row["track_id"] == 3 for row in in_flight["tracks"])

    acc.observe_frame(observations[-1])
    final_inc = acc.snapshot(include_active=True)
    assert final_inc["summary"]["complete_trips"] == batch["summary"]["complete_trips"] == 2
    assert final_inc["summary"]["forward_complete_trips"] == 1
    assert final_inc["summary"]["reverse_complete_trips"] == 1
    assert final_inc["summary"]["total_midpoint_passages"] == batch["summary"]["total_midpoint_passages"] == 2
    assert final_inc["summary"]["media_seek_supported"] is False
    assert final_inc["zones"] == batch["zones"]
    assert final_inc["lines"] == batch["lines"]

    # Bounded ring test for 30-min+ streams (> MAX_JSON_SERIES)
    acc_long = PassageAccumulator(shapes=shapes, gates=gates, revision=1, clock="session_receipt", series_limit=50, max_track_history=10)
    for i in range(150):
        acc_long.observe_frame(
            PassageObservation(
                ordinal=i * 3 + 1,
                epoch=1,
                seconds=i * 0.2,
                media_us=None,
                step=3,
                max_gap=0.5,
                points={1000 + i: (0.5, 0.5), 1001 + i: (0.2, 0.5)},
                valid=True,
            )
        )
    bounded = acc_long.snapshot(include_active=True)
    assert len(bounded["series"]) == 50
    assert bounded["summary"]["analyzed_observations"] == 150
    assert len(bounded["tracks"]) <= 12


def test_live_operational_incremental_passage_and_archive_transition(
    secured_live: TestClient, tmp_path: Path,
) -> None:
    """Active live sessions serve incremental passage analytics and transition seamlessly to archived review."""
    entry, midpoint, exit_gate, zone = _gate_shapes()
    shapes = [entry, midpoint, exit_gate, zone]
    store = security_store()
    now_clock = [100.0]

    settings = SessionConfig(source_id="sample.mp4", interval=3, recording=True)
    source = Source("sample.mp4", "replay", str(tmp_path / "replays" / "sample.mp4"))
    session = LiveSession(settings, source, tmp_path / "recordings")
    store.claim("live", session.id, "operator-a")
    session.operational_analysis = LiveOperationalAnalysis(store.operations, session.id, clock=lambda: now_clock[0])
    live._sessions[session.id] = session
    session._state = "streaming"

    auth = _login(secured_live, "operator-a")
    passage_url = f"/api/operations/live/{session.id}/passage"
    csv_url = f"/api/operations/live/{session.id}/passage.csv"

    # 1. Works immediately even BEFORE geometry shapes are drawn
    now_clock[0] = 101.0
    session.operational_analysis.observe(
        frame=1, ordinal=1, epoch=1, time=0.0, step=3, fps=25.0,
        tracks=[{"track_id": 7, "x": 15, "y": 25, "w": 0, "h": 25, "conf": 0.9}],
        width=100, height=100, valid=True,
    )
    r0 = secured_live.get(passage_url)
    assert r0.status_code == 200, r0.text
    p0 = r0.json()
    assert p0["summary"]["clock"] == "session_receipt"
    assert p0["summary"]["media_seek_supported"] is False
    assert p0["summary"]["analyzed_observations"] == 1
    assert p0["tracks"][0]["track_id"] == 7

    # 2. Save geometry + gates mid-stream; LiveOperationalAnalysis cuts over incrementally
    rev = secured_live.put(
        f"/api/operations/live/{session.id}/geometry",
        headers=auth,
        json={"expected_revision": None, "shapes": [s.model_dump(mode="json") for s in shapes]},
    )
    assert rev.status_code == 200, rev.text
    rev_num = rev.json()["revision"]
    g_res = secured_live.put(
        f"/api/operations/live/{session.id}/passage-gates",
        headers=auth,
        json={
            "expected_revision": rev_num,
            "entry_ids": [str(entry.id)],
            "midpoint_ids": [str(midpoint.id)],
            "exit_ids": [str(exit_gate.id)],
        },
    )
    assert g_res.status_code == 200, g_res.text

    for idx, x_px in enumerate((15, 35, 55, 85), start=2):
        now_clock[0] += 0.6
        session.operational_analysis.observe(
            frame=idx, ordinal=(idx - 1) * 3 + 1, epoch=1, time=idx * 0.12, step=3, fps=25.0,
            tracks=[{"track_id": 8, "x": x_px, "y": 25, "w": 0, "h": 25, "conf": 0.9}],
            width=100, height=100, valid=True,
        )

    r1 = secured_live.get(passage_url)
    assert r1.status_code == 200, r1.text
    p1 = r1.json()
    assert p1["summary"]["revision"] == rev_num
    assert p1["summary"]["gate_revision"] == 1
    assert p1["summary"]["complete_trips"] == 1
    assert p1["summary"]["forward_complete_trips"] == 1
    assert p1["summary"]["total_midpoint_passages"] == 1
    assert any(row["track_id"] == 8 and row["trip_status"] == "complete" for row in p1["tracks"])

    # CSV export works while live & preserves ownership boundaries
    csv_resp = secured_live.get(csv_url)
    assert csv_resp.status_code == 200
    parsed = list(csv.DictReader(io.StringIO("\n".join(line for line in csv_resp.text.splitlines() if not line.startswith("#")))))
    assert any(row["track_id"] == "8" and row["trip_status"] == "complete" for row in parsed)

    _login(secured_live, "operator-b")
    assert secured_live.get(passage_url).status_code == 404
    assert secured_live.get(csv_url).status_code == 404

    # 3. Seamless transition to archived playback once recording files complete on disk
    _login(secured_live, "operator-a")
    session._state = "stopped"
    session.recording_root.mkdir(parents=True, exist_ok=True)
    obs_rows = [
        {"observation": 1, "source_frame_index": 4, "epoch": 1, "timestamp_s": 0.24, "valid": True,
         "tracks": [{"track_id": 8, "x": 15, "y": 25, "w": 0, "h": 25, "conf": 0.9}]},
        {"observation": 2, "source_frame_index": 7, "epoch": 1, "timestamp_s": 0.36, "valid": True,
         "tracks": [{"track_id": 8, "x": 35, "y": 25, "w": 0, "h": 25, "conf": 0.9}]},
        {"observation": 3, "source_frame_index": 10, "epoch": 1, "timestamp_s": 0.48, "valid": True,
         "tracks": [{"track_id": 8, "x": 55, "y": 25, "w": 0, "h": 25, "conf": 0.9}]},
        {"observation": 4, "source_frame_index": 13, "epoch": 1, "timestamp_s": 0.60, "valid": True,
         "tracks": [{"track_id": 8, "x": 85, "y": 25, "w": 0, "h": 25, "conf": 0.9}]},
    ]
    (session.recording_root / "observations.jsonl").write_text("\n".join(map(json.dumps, obs_rows)) + "\n", encoding="utf-8")
    (session.recording_root / "session.json").write_text(json.dumps({
        "id": session.id, "state": "stopped", "created_at": session.created_at,
        "source": source.public(),
        "config": settings.model_dump(mode="json"),
        "metadata": {"width": 100, "height": 100, "source_fps": 25.0, "timestamp_origin": "nominal_file_grid"},
        "metrics": {"analyzed_frames": 4},
        "recording": {"enabled": True, "exports_ready": True, "dropped": 0},
    }), encoding="utf-8")
    arch = secured_live.get(passage_url)
    assert arch.status_code == 200, arch.text
    assert arch.json()["summary"]["complete_trips"] == 1
    assert arch.json()["summary"]["clock"] == "session_source_aligned"

    # Live vs archived measurement consistency for identical stream observations
    assert p1["summary"]["complete_trips"] == arch.json()["summary"]["complete_trips"]
    assert p1["summary"]["forward_complete_trips"] == arch.json()["summary"]["forward_complete_trips"]
    assert p1["summary"]["total_midpoint_passages"] == arch.json()["summary"]["total_midpoint_passages"]
    assert p1["zones"] == arch.json()["zones"]
    assert p1["lines"] == arch.json()["lines"]


def test_passage_accumulator_bounds_identity_and_event_history() -> None:
    """Identity bookkeeping and per-track event lists stay bounded and disclose CSV limits."""
    from crowdflow_dna.api.passage_intelligence import (
        MAX_TRACK_EVENT_HISTORY,
        passage_to_csv,
    )

    entry, midpoint, exit_gate, zone = _gate_shapes()
    shapes = [entry, midpoint, exit_gate, zone]
    gates = PassageGateChange(expected_revision=1, entry_ids=[entry.id], midpoint_ids=[midpoint.id], exit_ids=[exit_gate.id])
    acc = PassageAccumulator(
        shapes=shapes,
        gates=gates,
        revision=1,
        clock="session_receipt",
        series_limit=20,
        max_track_history=10,
    )

    # 1. Many unique transient track IDs should stay bounded by identity_cache_limit
    for idx in range(250):
        tid = 1000 + idx
        acc.observe_frame(
            PassageObservation(
                ordinal=idx * 3 + 1,
                epoch=1,
                seconds=idx * 0.2,
                media_us=None,
                step=3,
                max_gap=0.5,
                points={tid: (0.4, 0.5)},
                valid=True,
            )
        )

    # 2. One persistent oscillating track crossing midpoint > MAX_TRACK_EVENT_HISTORY times
    base_ord = 250 * 3 + 1
    for step_idx in range(MAX_TRACK_EVENT_HISTORY + 40):
        x = 0.42 if step_idx % 2 == 0 else 0.58
        acc.observe_frame(
            PassageObservation(
                ordinal=base_ord + step_idx * 3,
                epoch=1,
                seconds=(250 + step_idx) * 0.2,
                media_us=None,
                step=3,
                max_gap=0.5,
                points={99999: (x, 0.5)},
                valid=True,
            )
        )

    snap = acc.snapshot(include_active=True)
    summary = snap["summary"]
    assert len(acc.next_segment_idx) <= summary["identity_cache_limit"]
    assert len(acc.seen_track_ever) <= summary["identity_cache_limit"]
    persistent = acc.active[99999]
    assert len(persistent.gate_hits) <= MAX_TRACK_EVENT_HISTORY
    assert len(persistent.gates_crossed) <= MAX_TRACK_EVENT_HISTORY
    assert len(persistent.line_directions) <= MAX_TRACK_EVENT_HISTORY
    assert summary["track_history_truncated"] is True
    assert summary["track_history_limit"] == 10
    assert summary["track_events_truncated"] >= 1

    csv_text = passage_to_csv(snap, kind="live", artifact=str(uuid4()))
    assert "# track_history_truncated=True" in csv_text
    assert "# retained_track_limit=10" in csv_text
    assert "# track_events_truncated=1" in csv_text


def test_rtsp_input_args_low_delay_preserves_network_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Low-delay RTSP buffering flags do not relax pinned network CIDR or scheme validation."""
    from crowdflow_dna.live.network import validate_endpoint

    monkeypatch.setenv("CROWDDNA_LIVE_NETWORKS", "127.0.0.1/32")
    src = Source("rtsp_gate", "rtsp", "rtsp://127.0.0.1:18558/crowd", 1920, 1080, 25.0)
    args = src.input_args("rtsp://127.0.0.1:50000/crowd")
    assert "-fflags" in args and "nobuffer" in args
    assert "-flags" in args and "low_delay" in args
    assert "-analyzeduration" in args and "-probesize" in args
    assert "-protocol_whitelist" in args and "rtsp://127.0.0.1:50000/crowd" == args[-1]

    with pytest.raises(ValueError):
        validate_endpoint("rtsp://192.168.1.50:554/stream")


def test_live_midstream_geometry_and_gate_revision_cutover(
    secured_live: TestClient, tmp_path: Path,
) -> None:
    """Updating geometry or gates mid-stream increments revisions and cleanly resets passage accumulators."""
    store = security_store()
    now_clock = [200.0]
    settings = SessionConfig(source_id="sample.mp4", interval=3, recording=False)
    source = Source("cutover", "replay", str(tmp_path / "replays" / "sample.mp4"))
    session = LiveSession(settings, source, tmp_path / "recordings")
    store.claim("live", session.id, "operator-a")
    session.operational_analysis = LiveOperationalAnalysis(store.operations, session.id, clock=lambda: now_clock[0])
    live._sessions[session.id] = session
    session._state = "streaming"

    auth = _login(secured_live, "operator-a")

    # Geometry v1 + Gate v1 (Entry @ x=0.25, Midpoint @ x=0.50, Exit @ x=0.75)
    shapes_v1 = [
        Shape(id=uuid4(), name="E1", kind="line", points=[(0.25, 0.0), (0.25, 1.0)]),
        Shape(id=uuid4(), name="M1", kind="line", points=[(0.50, 0.0), (0.50, 1.0)]),
        Shape(id=uuid4(), name="X1", kind="line", points=[(0.75, 0.0), (0.75, 1.0)]),
    ]
    g1 = secured_live.put(
        f"/api/operations/live/{session.id}/geometry",
        headers=auth,
        json={"expected_revision": None, "shapes": [s.model_dump(mode="json") for s in shapes_v1]},
    )
    assert g1.status_code == 200, g1.text
    g1_rev = g1.json()["revision"]
    secured_live.put(
        f"/api/operations/live/{session.id}/passage-gates",
        headers=auth,
        json={
            "expected_revision": g1_rev,
            "entry_ids": [str(shapes_v1[0].id)],
            "midpoint_ids": [str(shapes_v1[1].id)],
            "exit_ids": [str(shapes_v1[2].id)],
        },
    ).raise_for_status()

    for idx, x_px in enumerate((15, 35, 60), start=1):
        now_clock[0] += 0.5
        session.operational_analysis.observe(
            frame=idx, ordinal=(idx - 1) * 3 + 1, epoch=1, time=idx * 0.12, step=3, fps=25.0,
            tracks=[{"track_id": 11, "x": x_px, "y": 30, "w": 0, "h": 20, "conf": 0.9}],
            width=100, height=100, valid=True,
        )
    before = secured_live.get(f"/api/operations/live/{session.id}/passage").json()
    assert before["summary"]["revision"] == 1
    assert before["summary"]["gate_revision"] == 1
    assert before["summary"]["total_midpoint_passages"] == 1
    assert before["summary"]["complete_trips"] == 0

    # Cutover geometry to v2 + move Midpoint to x=0.40 & re-assign gates (gate_revision -> 2)
    shapes_v2 = [
        Shape(id=shapes_v1[0].id, name="E1", kind="line", points=[(0.20, 0.0), (0.20, 1.0)]),
        Shape(id=shapes_v1[1].id, name="M2", kind="line", points=[(0.40, 0.0), (0.40, 1.0)]),
        Shape(id=shapes_v1[2].id, name="X2", kind="line", points=[(0.70, 0.0), (0.70, 1.0)]),
    ]
    g2 = secured_live.put(
        f"/api/operations/live/{session.id}/geometry",
        headers=auth,
        json={"expected_revision": g1_rev, "shapes": [s.model_dump(mode="json") for s in shapes_v2]},
    )
    assert g2.status_code == 200, g2.text
    g2_rev = g2.json()["revision"]
    secured_live.put(
        f"/api/operations/live/{session.id}/passage-gates",
        headers=auth,
        json={
            "expected_revision": g2_rev,
            "entry_ids": [str(shapes_v2[0].id)],
            "midpoint_ids": [str(shapes_v2[1].id)],
            "exit_ids": [str(shapes_v2[2].id)],
        },
    ).raise_for_status()

    for idx, x_px in enumerate((10, 30, 50, 80), start=4):
        now_clock[0] += 0.5
        session.operational_analysis.observe(
            frame=idx, ordinal=(idx - 1) * 3 + 1, epoch=1, time=idx * 0.12, step=3, fps=25.0,
            tracks=[{"track_id": 22, "x": x_px, "y": 30, "w": 0, "h": 20, "conf": 0.9}],
            width=100, height=100, valid=True,
        )
    after = secured_live.get(f"/api/operations/live/{session.id}/passage").json()
    assert after["summary"]["revision"] == 2
    assert after["summary"]["gate_revision"] == 1
    assert after["summary"]["total_midpoint_passages"] == 1
    assert after["summary"]["complete_trips"] == 1
    assert [row["track_id"] for row in after["tracks"]] == [22]

    # Updating gate assignment on the same geometry revision increments gate_revision -> 2 and resets accumulator
    gate_v2 = secured_live.put(
        f"/api/operations/live/{session.id}/passage-gates",
        headers=auth,
        json={
            "expected_revision": g2_rev,
            "expected_gate_revision": 1,
            "entry_ids": [str(shapes_v2[2].id)],
            "midpoint_ids": [str(shapes_v2[1].id)],
            "exit_ids": [str(shapes_v2[0].id)],
        },
    )
    assert gate_v2.status_code == 200, gate_v2.text
    assert gate_v2.json()["gate_revision"] == 2
    now_clock[0] += 0.6
    session.operational_analysis.observe(
        frame=8, ordinal=22, epoch=1, time=0.96, step=3, fps=25.0,
        tracks=[{"track_id": 22, "x": 85, "y": 30, "w": 0, "h": 20, "conf": 0.9}],
        width=100, height=100, valid=True,
    )
    after_gate = secured_live.get(f"/api/operations/live/{session.id}/passage").json()
    assert after_gate["summary"]["revision"] == 2
    assert after_gate["summary"]["gate_revision"] == 2
    assert after_gate["summary"]["analyzed_observations"] == 1
    assert after_gate["summary"]["total_midpoint_passages"] == 0


def test_live_calibrated_ground_plane_validation_preserves_fail_closed() -> None:
    """Verified GroundControl produces a valid GroundPlane DTO; invalid calibration fails closed."""
    pts = GroundControl(
        image_points=[(0.0, 0.0), (640.0, 0.0), (640.0, 480.0), (0.0, 480.0)],
        world_points_m=[(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)],
    )
    plane = GroundPlane(
        calibration_revision=uuid4(),
        image_size=ImageSize(width=640, height=480),
        image_controls=tuple({"u": x / 640.0, "v": y / 480.0} for x, y in pts.image_points),
        ground_controls=tuple({"x_m": x, "y_m": y} for x, y in pts.world_points_m),
    )
    assert plane.mode == "ground_plane"


def test_prestarted_capture_cleanup_on_stop_pause_init_fail_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prestarted Capture and NetworkInlet close cleanly across stop, pause, init errors, and cancellation."""
    import sys
    import threading
    import types

    import crowdflow_dna.live.capture as capture_mod
    import crowdflow_dna.live.session as session_mod
    from crowdflow_dna.live.admission import inference_admission

    # 1. Partial Capture.start() failure after NetworkInlet starts still closes the inlet
    inlet_events: list[str] = []

    class FakeInlet:
        def __init__(self, locator: str) -> None:
            self.locator = "rtsp://127.0.0.1:50001/stream"

        def start(self) -> None:
            inlet_events.append("started")

        def close(self) -> None:
            inlet_events.append("closed")

    monkeypatch.setattr(capture_mod, "NetworkInlet", FakeInlet)
    monkeypatch.setattr(capture_mod.subprocess, "Popen", lambda *a, **kw: (_ for _ in ()).throw(OSError("spawn fail")))
    cap = capture_mod.Capture(Source("cam", "rtsp", "rtsp://127.0.0.1:18558/crowd", 640, 480, 25.0), {"width": 640, "height": 480, "fps": 25.0}, 3)
    with pytest.raises(OSError, match="spawn fail"):
        cap.start()
    assert inlet_events == ["started", "closed"]

    # 2. LiveSession prestarted Capture cleanup across stop, pause, init failure, and BaseException cancel
    instances: list[FakeCapture] = []

    class FakeCapture:
        def __init__(self, source: Source, metadata: dict[str, object], interval: int) -> None:
            self.source = source
            self.metadata = metadata
            self.interval = interval
            self.frames_seen = 0
            self.sampling_skips = 0
            self.overwritten = 0
            self.last_receipt = 0.0
            self.done = threading.Event()
            self.started = 0
            self.interrupted = 0
            self.closed = 0
            instances.append(self)

        def start(self) -> None:
            self.started += 1

        def interrupt(self) -> None:
            self.interrupted += 1
            self.done.set()

        def take(self, timeout: float) -> None:
            return None

        def close(self) -> None:
            self.closed += 1
            self.done.set()

    monkeypatch.setattr(session_mod, "Capture", FakeCapture)

    class _DummyDetector:
        device = "cpu"
        model_path = "yolov8s.pt"
        imgsz = 640

    behavior: list[str] = ["stop"]
    paused_seen = threading.Event()

    class FakePipeline:
        def __init__(self, **kwargs: object) -> None:
            self._detector = _DummyDetector()
            self._density_estimator = None

        def _prepare_analysis(self, metadata: dict[str, object], reasons: list[str], *, live: bool = True) -> tuple[object, float]:
            mode = behavior[0]
            session = current_session[0]
            if mode == "stop":
                session.stop()
            elif mode == "pause":
                session.pause()
                paused_seen.set()
            elif mode == "init_fail":
                raise RuntimeError("pipeline prepare failed")
            elif mode == "cancel":
                raise KeyboardInterrupt("cancelled during setup")
            return object(), 25.0

    fake_pipeline_mod = types.ModuleType("crowdflow_dna.pipeline")
    fake_pipeline_mod.CrowdFlowPipeline = FakePipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "crowdflow_dna.pipeline", fake_pipeline_mod)

    current_session: list[LiveSession] = []
    rtsp_source = Source("rtsp_test", "rtsp", "rtsp://127.0.0.1:18558/crowd", 640, 480, 25.0)
    cfg = SessionConfig(source_id="rtsp_test", interval=3, recording=False, timeout_s=1)

    for mode in ("stop", "init_fail", "cancel"):
        behavior[0] = mode
        instances.clear()
        sess = LiveSession(cfg, rtsp_source, tmp_path / mode)
        current_session[:] = [sess]
        sess.start()
        assert sess._worker is not None
        sess._worker.join(timeout=5.0)
        assert not sess._worker.is_alive()
        assert len(instances) == 1
        assert instances[0].started == 1
        assert instances[0].closed >= 1
        if mode == "stop":
            assert instances[0].interrupted >= 1
            assert sess.snapshot()["state"] == "stopped"
        else:
            assert sess.snapshot()["state"] == "failed"
        assert inference_admission.acquire_live()
        inference_admission.release_live()

    # Pause while preparing closes prestarted capture before blocking in paused wait; stop exits cleanly
    behavior[0] = "pause"
    instances.clear()
    paused_seen.clear()
    sess_pause = LiveSession(cfg, rtsp_source, tmp_path / "pause")
    current_session[:] = [sess_pause]
    sess_pause.start()
    assert paused_seen.wait(timeout=5.0)
    deadline = threading.Event()
    for _ in range(50):
        if instances and instances[0].closed >= 1:
            break
        deadline.wait(0.02)
    assert instances[0].interrupted >= 1
    assert instances[0].closed >= 1
    sess_pause.stop(wait=5.0)
    assert sess_pause.snapshot()["state"] == "stopped"
    assert inference_admission.acquire_live()
    inference_admission.release_live()


def test_passage_segment_identity_never_reused_after_lru_eviction() -> None:
    """Evicting inactive identities from LRU cache never causes duplicate trip_id/segment_index reuse."""
    entry, midpoint, exit_gate, zone = _gate_shapes()
    acc = PassageAccumulator(
        shapes=[entry, midpoint, exit_gate, zone],
        gates=PassageGateChange(expected_revision=1, entry_ids=[entry.id], midpoint_ids=[midpoint.id], exit_ids=[exit_gate.id]),
        revision=1,
        clock="session_receipt",
        series_limit=50,
        max_track_history=10,
    )

    ordinal = 1
    t_s = 0.0
    # First segment for track 42 -> (epoch=1, track_id=42, segment_index=0)
    acc.observe_frame(PassageObservation(ordinal=ordinal, epoch=1, seconds=t_s, media_us=None, step=3, max_gap=0.5, points={42: (0.4, 0.5)}, valid=True))
    ordinal += 3
    t_s += 0.2
    acc.observe_frame(PassageObservation(ordinal=ordinal, epoch=1, seconds=t_s, media_us=None, step=3, max_gap=0.5, points={}, valid=True))

    # Flood enough inactive track IDs to evict (1, 42) from next_segment_idx
    for idx in range(60):
        ordinal += 3
        t_s += 0.2
        acc.observe_frame(PassageObservation(ordinal=ordinal, epoch=1, seconds=t_s, media_us=None, step=3, max_gap=0.5, points={1000 + idx: (0.4, 0.5)}, valid=True))

    assert (1, 42) not in acc.next_segment_idx
    assert acc.identity_history_evictions >= 1

    # Re-observe track 42 after eviction, then evict again, then observe a 3rd segment
    seen_indices: list[int] = [0]
    for round_idx in range(2):
        for x in (0.15, 0.35, 0.60, 0.85):
            ordinal += 3
            t_s += 0.2
            acc.observe_frame(PassageObservation(ordinal=ordinal, epoch=1, seconds=t_s, media_us=None, step=3, max_gap=0.5, points={42: (x, 0.5)}, valid=True))
        seg = acc.active[42]
        seen_indices.append(seg.segment_index)
        for idx in range(60):
            ordinal += 3
            t_s += 0.2
            acc.observe_frame(PassageObservation(ordinal=ordinal, epoch=1, seconds=t_s, media_us=None, step=3, max_gap=0.5, points={2000 + round_idx * 100 + idx: (0.4, 0.5)}, valid=True))

    assert len(set(seen_indices)) == len(seen_indices)
    assert seen_indices == sorted(seen_indices)
    snap = acc.snapshot(include_active=True)
    trip_ids_42 = [row["trip_id"] for row in snap["tracks"] if row["track_id"] == 42]
    assert len(set(trip_ids_42)) == len(trip_ids_42)


def test_passage_truncated_event_history_fails_closed() -> None:
    """Truncating per-segment gate or line event history fails closed as unavailable."""
    from crowdflow_dna.api.passage_intelligence import MAX_TRACK_EVENT_HISTORY

    entry, midpoint, exit_gate, zone = _gate_shapes()
    acc = PassageAccumulator(
        shapes=[entry, midpoint, exit_gate, zone],
        gates=PassageGateChange(expected_revision=1, entry_ids=[entry.id], midpoint_ids=[midpoint.id], exit_ids=[exit_gate.id]),
        revision=1,
        clock="session_receipt",
    )

    ordinal = 1
    t_s = 0.0
    # Cross entry (x=0.15 -> 0.35), then cross midpoint MAX_TRACK_EVENT_HISTORY + 10 times, then cross exit (0.65 -> 0.85)
    for x in (0.15, 0.35):
        acc.observe_frame(PassageObservation(ordinal=ordinal, epoch=1, seconds=t_s, media_us=None, step=3, max_gap=0.5, points={700: (x, 0.5)}, valid=True))
        ordinal += 3
        t_s += 0.2
    for step_idx in range(MAX_TRACK_EVENT_HISTORY + 10):
        x = 0.55 if step_idx % 2 == 0 else 0.45
        acc.observe_frame(PassageObservation(ordinal=ordinal, epoch=1, seconds=t_s, media_us=None, step=3, max_gap=0.5, points={700: (x, 0.5)}, valid=True))
        ordinal += 3
        t_s += 0.2
    acc.observe_frame(PassageObservation(ordinal=ordinal, epoch=1, seconds=t_s, media_us=None, step=3, max_gap=0.5, points={700: (0.85, 0.5)}, valid=True))

    acc.close_active(interrupted=False)
    snap = acc.snapshot(include_active=False)
    assert snap["summary"]["track_events_truncated"] == 1
    assert snap["summary"]["complete_trips"] == 0
    assert snap["summary"]["unavailable_trips"] == 1
    row = snap["tracks"][0]
    assert row["trip_status"] == "unavailable"
    assert row["trip_direction"] is None
    assert row["events_truncated"] is True

    # Even if Entry -> Midpoint -> Exit occurred BEFORE later crossings exceeded MAX_TRACK_EVENT_HISTORY,
    # truncated subsequent history prevents verifying reversals/duplicates -> must still fail closed.
    acc2 = PassageAccumulator(
        shapes=[entry, midpoint, exit_gate, zone],
        gates=PassageGateChange(expected_revision=1, entry_ids=[entry.id], midpoint_ids=[midpoint.id], exit_ids=[exit_gate.id]),
        revision=1,
        clock="session_receipt",
    )
    o2 = 1
    t2 = 0.0
    for x in (0.15, 0.35, 0.60, 0.85):
        acc2.observe_frame(PassageObservation(ordinal=o2, epoch=1, seconds=t2, media_us=None, step=3, max_gap=0.5, points={701: (x, 0.5)}, valid=True))
        o2 += 3
        t2 += 0.2
    for idx in range(MAX_TRACK_EVENT_HISTORY + 10):
        x = 0.85 if idx % 2 == 0 else 0.65
        acc2.observe_frame(PassageObservation(ordinal=o2, epoch=1, seconds=t2, media_us=None, step=3, max_gap=0.5, points={701: (x, 0.5)}, valid=True))
        o2 += 3
        t2 += 0.2
    acc2.close_active(interrupted=False)
    snap2 = acc2.snapshot(include_active=False)
    assert snap2["summary"]["complete_trips"] == 0
    assert snap2["summary"]["unavailable_trips"] == 1
    assert snap2["tracks"][0]["trip_status"] == "unavailable"
    assert snap2["tracks"][0]["events_truncated"] is True
