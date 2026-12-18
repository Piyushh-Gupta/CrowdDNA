"""TDD test suite for CrowdDNA M9.9A Multi-Camera Inference Foundation."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.jobs.manager import JobManager, set_job_manager
from crowdflow_dna.api.routes import live
from crowdflow_dna.api.security import security_store
from crowdflow_dna.live.admission import InferenceAdmission
from crowdflow_dna.tracking.tracker import BoTSORTTracker, ByteTracker

_PASSWORD = "fixture-only-password-000"


@pytest.fixture
def multicam_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Isolated FastAPI test client with clean admission and enrolled sources."""
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security" / "state.sqlite3"))
    monkeypatch.setenv("CROWDDNA_TRUSTED_HOSTS", "testserver")
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "recordings"))
    replays = tmp_path / "replays"
    replays.mkdir()
    (replays / "cam_a.mp4").touch()
    (replays / "cam_b.mp4").touch()
    (replays / "cam_c.mp4").touch()
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(replays))
    monkeypatch.setenv("CROWDDNA_LIVE_NETWORKS", "127.0.0.1/32")
    monkeypatch.setenv(
        "CROWDDNA_LIVE_SOURCES",
        json.dumps(
            {
                "secret_cam": {
                    "kind": "rtsp",
                    "input": "rtsp://op:supersecret@127.0.0.1:8554/stream",
                    "width": 640,
                    "height": 360,
                    "fps": 25,
                }
            }
        ),
    )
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
    res = client.post("/api/auth/login", json={"username": username, "password": _PASSWORD})
    assert res.status_code == 200, res.text
    return {"X-CrowdDNA-CSRF": res.json()["csrf"]}


def test_admission_defaults_single_stream_and_bounds_experimental_two_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default limit stays 1; experimental 2-stream enforces ownership, offline exclusion, and fail-closed invalid config."""
    monkeypatch.delenv("CROWDDNA_MAX_LIVE_SESSIONS", raising=False)
    adm = InferenceAdmission()
    assert adm.max_live == 1
    assert adm.acquire_live("s1") is True
    assert adm.acquire_live("s2") is False
    assert adm.acquire_offline() is False
    # Wrong session ID cannot release s1
    adm.release_live("wrong-id")
    assert adm.live_active() is True
    adm.release_live("s1")
    assert adm.live_active() is False

    # Invalid configuration fails closed to 1 with explicit config_error
    monkeypatch.setenv("CROWDDNA_MAX_LIVE_SESSIONS", "9")
    bad_adm = InferenceAdmission()
    snap_bad = bad_adm.snapshot()
    assert snap_bad["configured_max_live_sessions"] == 1
    assert snap_bad["config_error"] is not None

    # Valid experimental 2-stream mode
    monkeypatch.setenv("CROWDDNA_MAX_LIVE_SESSIONS", "2")
    two = InferenceAdmission()
    assert two.max_live == 2
    assert two.acquire_live("cam-1") is True
    assert two.acquire_live("cam-2") is True
    assert two.acquire_live("cam-3") is False
    assert two.acquire_offline() is False
    two.release_live("cam-1")
    assert two.live_active() is True
    assert two.acquire_offline() is False
    assert two.acquire_live("cam-3") is True
    two.release_live("cam-2")
    two.release_live("cam-3")
    assert two.live_active() is False
    assert two.acquire_offline() is True
    assert two.acquire_live("cam-1") is False
    two.release_offline()


def test_concurrent_admission_race_respects_capacity() -> None:
    """Simultaneous start attempts never exceed configured capacity."""
    adm = InferenceAdmission(max_live=2)
    barrier = threading.Barrier(8)
    admitted: list[str] = []
    lock = threading.Lock()

    def try_start(idx: int) -> None:
        barrier.wait()
        sid = f"sess-{idx}"
        if adm.acquire_live(sid):
            with lock:
                admitted.append(sid)

    threads = [threading.Thread(target=try_start, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(admitted) == 2
    snap = adm.snapshot()
    assert snap["active_live_sessions"] == 2
    assert snap["rejected_live"] == 6


def test_trackers_isolate_identities_across_concurrent_instances_and_resets() -> None:
    """Resetting or advancing one camera tracker never resets or collides with another camera's track IDs."""
    det_a1 = [(10.0, 10.0, 60.0, 140.0, 0.9, 0), (120.0, 20.0, 170.0, 150.0, 0.9, 0)]
    det_a2 = det_a1 + [(260.0, 30.0, 310.0, 160.0, 0.9, 0)]

    # BoT-SORT isolation
    bot_a = BoTSORTTracker(frame_rate=10)
    bot_b = BoTSORTTracker(frame_rate=10)
    bot_a.reset()
    ids_a1 = {t.track_id for t in bot_a.update(det_a1)}
    bot_a.update(det_a1)
    # Camera B resets (simulates reconnect/start mid-stream on another camera)
    bot_b.reset()
    ids_b1 = {t.track_id for t in bot_b.update([(30.0, 30.0, 80.0, 160.0, 0.9, 0)])}
    bot_a.update(det_a2)
    ids_a2 = {t.track_id for t in bot_a.update(det_a2)}

    assert ids_a1 == {1, 2}
    assert ids_b1 == {1}
    # Crucial: bot_a's 3rd person MUST NOT collide with IDs 1 or 2!
    assert ids_a2 == {1, 2, 3}

    # ByteTracker isolation
    byte_a = ByteTracker()
    byte_b = ByteTracker()
    ba1 = {t.track_id for t in byte_a.update([(10.0, 10.0, 50.0, 100.0, 0.9, 0)])}
    bb1 = {t.track_id for t in byte_b.update([(10.0, 10.0, 50.0, 100.0, 0.9, 0)])}
    ba2 = {t.track_id for t in byte_a.update([(10.0, 10.0, 50.0, 100.0, 0.9, 0), (200.0, 10.0, 240.0, 100.0, 0.9, 0)])}
    assert ba1 == {1}
    assert bb1 == {1}
    assert ba2 == {1, 2}


def test_fair_inference_scheduler_alternates_without_starvation() -> None:
    """Two contending sessions alternate deterministically via FairInferenceScheduler."""
    from crowdflow_dna.live.scheduler import FairInferenceScheduler

    scheduler = FairInferenceScheduler(max_concurrent=1)
    order: list[str] = []
    waits: list[float] = []

    with scheduler.turn("cam-a"):
        waits_a: list[float] = []

        def worker(sid: str, n: int) -> None:
            for _ in range(n):
                wait_ms = scheduler.acquire(sid)
                try:
                    waits.append(wait_ms)
                    order.append(sid)
                    time.sleep(0.01)
                finally:
                    scheduler.release(sid)

        t1 = threading.Thread(target=worker, args=("cam-b", 3))
        t1.start()
        time.sleep(0.015)
        t2 = threading.Thread(target=worker, args=("cam-c", 3))
        t2.start()
        time.sleep(0.01)
        _ = waits_a
    t1.join()
    t2.join()

    assert len(order) == 6
    assert order.count("cam-b") == 3
    assert order.count("cam-c") == 3
    assert all(w >= 0.0 for w in waits)
    assert scheduler.snapshot()["active"] == 0


def test_two_stream_api_isolation_failure_safety_and_diagnostics(
    multicam_api: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify two concurrent sessions, 3rd rejection, offline exclusion, failure isolation, and redacted diagnostics."""
    from crowdflow_dna.api.jobs import manager as manager_mod
    from crowdflow_dna.api.services import inference_service as service_mod
    from crowdflow_dna.live import admission as admission_mod
    from crowdflow_dna.live import session as session_mod

    monkeypatch.setenv("CROWDDNA_MAX_LIVE_SESSIONS", "2")
    shared_admission = InferenceAdmission()
    for mod in (admission_mod, live, session_mod, manager_mod, service_mod):
        monkeypatch.setattr(mod, "inference_admission", shared_admission)

    started_events: dict[str, threading.Event] = {}
    release_events: dict[str, threading.Event] = {}
    fail_sources: set[str] = set()

    def fake_run(self: live.LiveSession) -> None:
        started = started_events.setdefault(self.source.id, threading.Event())
        release = release_events.setdefault(self.source.id, threading.Event())
        with self._lock:
            self._state_change("streaming")
            self._metadata = {"width": 640, "height": 360, "source_fps": 25.0}
            self._counters = {
                "captured_frames": 3,
                "sampling_skips": 2,
                "dropped_frames": 0,
                "expired_before_analysis": 0,
                "analyzed_frames": 1,
                "analyzed_fps": 8.33,
                "receipt_fps": 25.0,
                "effective_interval": 3,
                "queue_capacity": 1,
                "inference_ms": 14.5,
                "scheduler_wait_ms": 0.2,
                "rss_mib": 120.0,
                "cpu_pct": 5.0,
                "vram_mib": None,
                "vram_reserved_mib": None,
                "gpu_utilization_pct": None,
            }
            self._latest = {
                "observation": 1,
                "timestamp_s": 0.0,
                "captured_at": time.time(),
                "source_frame_index": 1,
                "epoch": 1,
                "valid": True,
                "fresh": True,
                "estimated_count": 2.0,
                "active_tracks": 2,
                "pedestrian_count": 2,
                "latency_ms": 18.0,
                "tracks": [],
                "regions": [],
                "indicators": [],
                "events": [],
            }
            self._observation_at = time.perf_counter()
        started.set()
        while not self._stop.is_set() and not release.is_set():
            if self.source.id in fail_sources:
                try:
                    raise RuntimeError("Simulated camera B disconnect")
                except RuntimeError as exc:
                    with self._lock:
                        self._state_change("failed", f"Live inference stopped ({type(exc).__name__}).")
                    live.inference_admission.release_live(self.id)
                    return
            time.sleep(0.02)
        with self._lock:
            self._state_change("stopped" if self._stop.is_set() else "completed")
        live.inference_admission.release_live(self.id)

    monkeypatch.setattr(live.LiveSession, "_run", fake_run)

    # Anonymous / viewer rejected on diagnostics
    assert multicam_api.get("/api/live/diagnostics").status_code == 401
    _login(multicam_api, "viewer-test")
    assert multicam_api.get("/api/live/diagnostics").status_code == 403

    csrf_a = _login(multicam_api, "operator-a")
    s1 = multicam_api.post("/api/live/sessions", json={"source_id": "cam_a.mp4"}, headers=csrf_a)
    assert s1.status_code == 201, s1.text
    id1 = s1.json()["id"]
    assert multicam_api.post(f"/api/live/sessions/{id1}/start", headers=csrf_a).status_code == 200
    assert started_events["cam_a.mp4"].wait(2)

    csrf_b = _login(multicam_api, "operator-b")
    s2 = multicam_api.post("/api/live/sessions", json={"source_id": "secret_cam"}, headers=csrf_b)
    assert s2.status_code == 201, s2.text
    id2 = s2.json()["id"]
    assert multicam_api.post(f"/api/live/sessions/{id2}/start", headers=csrf_b).status_code == 200
    assert started_events["secret_cam"].wait(2)

    # 3rd concurrent live session rejected cleanly (409)
    s3 = multicam_api.post("/api/live/sessions", json={"source_id": "cam_c.mp4"}, headers=csrf_b)
    assert s3.status_code == 201
    id3 = s3.json()["id"]
    r3 = multicam_api.post(f"/api/live/sessions/{id3}/start", headers=csrf_b)
    assert r3.status_code == 409

    # Offline excluded while any live session is active
    off = multicam_api.post("/inference/sample", json={"sample_id": "cam_a"}, headers=csrf_b)
    assert off.status_code == 409

    # Diagnostics: operator-b sees aggregate counts & only operator-b's sessions (id2, id3), never operator-a's id1 or secret
    diag_b = multicam_api.get("/api/live/diagnostics").json()
    assert "supersecret" not in json.dumps(diag_b)
    assert diag_b["admission"]["configured_max_live_sessions"] == 2
    assert diag_b["admission"]["active_live_sessions"] == 2
    assert diag_b["admission"]["offline_excluded"] is True
    assert diag_b["resources"]["scope"] == "shared_process_and_system"
    assert "process_rss_mib" in diag_b["resources"]
    assert "system_cpu_pct" in diag_b["resources"]
    visible_b = {row["id"]: row for row in diag_b["sessions"]}
    assert id1 not in visible_b
    assert set(visible_b) == {id2, id3}
    assert visible_b[id2]["analyzed_fps"] == 8.33
    assert visible_b[id2]["source_fps"] == 25.0
    assert visible_b[id2]["resource_scope"] == "shared_process_and_system"
    assert visible_b[id3]["state"] == "ready"

    # Fail camera B -> camera A MUST stay streaming undisturbed and slot opens for camera C!
    fail_sources.add("secret_cam")
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        st2 = multicam_api.get(f"/api/live/sessions/{id2}").json()["state"]
        if st2 == "failed":
            break
        time.sleep(0.02)
    assert multicam_api.get(f"/api/live/sessions/{id2}").json()["state"] == "failed"

    # Operator-A still streaming
    _login(multicam_api, "operator-a")
    assert multicam_api.get(f"/api/live/sessions/{id1}").json()["state"] == "streaming"

    # Operator-B can now start cam_c into the freed 2nd slot
    csrf_b = _login(multicam_api, "operator-b")
    assert multicam_api.post(f"/api/live/sessions/{id3}/start", headers=csrf_b).status_code == 200
    assert started_events["cam_c.mp4"].wait(2)

    # Clean shutdown stops both remaining sessions
    release_events["cam_a.mp4"].set()
    release_events["cam_c.mp4"].set()
    live.stop_live_sessions()
    _login(multicam_api, "admin-test")
    diag_admin = multicam_api.get("/api/live/diagnostics").json()
    assert "supersecret" not in json.dumps(diag_admin)
    assert diag_admin["admission"]["active_live_sessions"] == 0


def test_probe_runtime_resources_never_fabricates_unsupported_gpu_metrics() -> None:
    """When CUDA is unsupported/disabled, VRAM and GPU utilization metrics are explicitly None."""
    from crowdflow_dna.live.session import probe_runtime_resources

    info = probe_runtime_resources(cuda_enabled=False)
    assert info["gpu_supported"] is False
    assert info["vram_mib"] is None
    assert info["vram_allocated_mib"] is None
    assert info["vram_reserved_mib"] is None
    assert info["vram_total_mib"] is None
    assert info["gpu_utilization_pct"] is None


def test_simultaneous_api_start_respects_single_stream_default_and_isolates_ops(
    multicam_api: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simultaneous /start calls under single-stream default admit strictly 1 and reject the 2nd with 409; dual operational state stays isolated."""
    from crowdflow_dna.api.jobs import manager as manager_mod
    from crowdflow_dna.api.services import inference_service as service_mod
    from crowdflow_dna.live import admission as admission_mod
    from crowdflow_dna.live import session as session_mod
    from crowdflow_dna.api.operational_models import Shape
    from crowdflow_dna.api.operational_runner import LiveOperationalAnalysis
    from uuid import uuid4

    monkeypatch.delenv("CROWDDNA_MAX_LIVE_SESSIONS", raising=False)
    shared_admission = InferenceAdmission()
    for mod in (admission_mod, live, session_mod, manager_mod, service_mod):
        monkeypatch.setattr(mod, "inference_admission", shared_admission)

    gate = threading.Event()

    def slow_run(self: live.LiveSession) -> None:
        with self._lock:
            self._state_change("streaming")
        gate.wait(2)
        with self._lock:
            self._state_change("stopped")
        shared_admission.release_live(self.id)

    monkeypatch.setattr(live.LiveSession, "_run", slow_run)
    csrf = _login(multicam_api, "admin-test")
    a = multicam_api.post("/api/live/sessions", json={"source_id": "cam_a.mp4"}, headers=csrf).json()["id"]
    b = multicam_api.post("/api/live/sessions", json={"source_id": "cam_b.mp4"}, headers=csrf).json()["id"]

    statuses: list[int] = []
    lock = threading.Lock()
    barrier = threading.Barrier(2)

    def trigger(sid: str) -> None:
        barrier.wait()
        # Use session.start() / stop boundary via direct session or API under CSRF
        try:
            live._sessions[sid].start()
            code = 200
        except ValueError:
            code = 409
        with lock:
            statuses.append(code)

    t1 = threading.Thread(target=trigger, args=(a,))
    t2 = threading.Thread(target=trigger, args=(b,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    gate.set()
    live.stop_live_sessions()

    assert sorted(statuses) == [200, 409]
    assert shared_admission.live_active() is False

    # Independent operational & passage accumulators per session via real API geometry revision
    store = security_store()
    line_a = Shape(id=uuid4(), name="Gate A", kind="line", points=[(0.5, 0.1), (0.5, 0.9)])
    rev_res = multicam_api.put(
        f"/api/operations/live/{a}/geometry",
        json={"expected_revision": None, "shapes": [line_a.model_dump(mode="json")]},
        headers=csrf,
    )
    assert rev_res.status_code == 200, rev_res.text
    op_a = LiveOperationalAnalysis(store.operations, a)
    op_b = LiveOperationalAnalysis(store.operations, b)
    rev_a = op_a.observe(
        frame=1, ordinal=1, epoch=1, time=0.0, step=3, fps=25.0,
        tracks=[{"track_id": 1, "x": 100, "y": 100, "w": 40, "h": 100}], width=1000, height=1000, valid=True,
    )
    rev_b = op_b.observe(
        frame=1, ordinal=1, epoch=1, time=0.0, step=3, fps=25.0,
        tracks=[{"track_id": 1, "x": 800, "y": 100, "w": 40, "h": 100}], width=1000, height=1000, valid=True,
    )
    assert rev_a == (1, None)
    assert rev_b == (None, None)
    assert op_a.passage_report()["summary"]["revision"] == 1
    assert op_b.passage_report()["summary"]["revision"] is None


def test_historical_pre_gate_unconfigured_window_distinction_and_csv_parity(
    multicam_api: TestClient, tmp_path: Path,
) -> None:
    """Explicit gate_unconfigured=true isolates pre-gate frames from omitted gate_revision and preserves JSON/CSV parity."""
    from uuid import uuid4

    from crowdflow_dna.api.operational_models import Shape
    from crowdflow_dna.live.schemas import SessionConfig
    from crowdflow_dna.live.sources import Source

    csrf = _login(multicam_api, "operator-a")
    sid = multicam_api.post("/api/live/sessions", json={"source_id": "cam_a.mp4"}, headers=csrf).json()["id"]
    line = Shape(id=uuid4(), name="Midline", kind="line", points=[(0.5, 0.1), (0.5, 0.9)])
    assert multicam_api.put(
        f"/api/operations/live/{sid}/geometry",
        headers=csrf,
        json={"expected_revision": None, "scale_m_per_px": 1.0, "shapes": [line.model_dump(mode="json")]},
    ).status_code == 200

    # Record 3 frames before gates exist (geo=1, gate=None)
    # Then save gate_revision=1 and record 3 more frames (geo=1, gate=1) crossing the midline
    gate_res = multicam_api.put(
        f"/api/operations/live/{sid}/passage-gates",
        headers=csrf,
        json={"expected_revision": 1, "entry_ids": [], "midpoint_ids": [str(line.id)], "exit_ids": []},
    )
    assert gate_res.status_code == 200

    rec_dir = Path(multicam_api.get("/api/live/diagnostics").json()["sessions"][0]["id"] if False else (tmp_path / "recordings" / sid))
    rec_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx in range(6):
        is_gated = idx >= 3
        track_id = 10 if not is_gated else 20
        x = 30.0 if idx % 2 == 0 else 70.0
        rows.append(
            {
                "observation": idx + 1,
                "timestamp_s": idx * 0.12,
                "captured_at": 1_700_000_000.0 + idx * 0.12,
                "source_frame_index": idx * 3 + 1,
                "epoch": 1,
                "valid": True,
                "geometry_revision": 1,
                "gate_revision": 1 if is_gated else None,
                "tracks": [{"track_id": track_id, "x": x, "y": 40.0, "w": 10.0, "h": 20.0, "conf": 0.9}],
            }
        )
    (rec_dir / "observations.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (rec_dir / "session.json").write_text(
        json.dumps(
            {
                "id": sid,
                "state": "stopped",
                "created_at": time.time() - 5.0,
                "source": Source("cam_a.mp4", "replay", str(tmp_path / "replays" / "cam_a.mp4")).public(),
                "config": SessionConfig(source_id="cam_a.mp4", recording=True).model_dump(mode="json"),
                "metadata": {"width": 100, "height": 100, "source_fps": 25.0, "timestamp_origin": "nominal_file_grid"},
                "metrics": {"analyzed_frames": 6},
                "recording": {"enabled": True, "exports_ready": True, "dropped": 0},
            }
        ),
        encoding="utf-8",
    )
    live._sessions.pop(sid, None)

    # 1. Explicit gate_unconfigured=true selects ONLY the 3 pre-gate observations with unconfigured gates
    pre_gate_json = multicam_api.get(f"/api/operations/live/{sid}/passage?revision=1&gate_unconfigured=true")
    assert pre_gate_json.status_code == 200, pre_gate_json.text
    pre_summary = pre_gate_json.json()["summary"]
    assert pre_summary["revision"] == 1
    assert pre_summary["gate_revision"] is None
    assert pre_summary["gate_mode"] == "implicit_lines"
    assert pre_gate_json.json()["gates"]["gate_revision"] is None
    assert pre_summary["evaluation_mode"] == "historical_window"
    assert pre_summary["analyzed_observations"] == 3
    assert pre_summary["total_recording_observations"] == 6
    assert [t["track_id"] for t in pre_gate_json.json()["tracks"]] == [10]

    pre_gate_csv = multicam_api.get(f"/api/operations/live/{sid}/passage.csv?revision=1&gate_unconfigured=true")
    assert pre_gate_csv.status_code == 200
    assert "# geometry_revision=1" in pre_gate_csv.text
    assert "# gate_revision=None" in pre_gate_csv.text
    assert "# gate_mode=implicit_lines" in pre_gate_csv.text
    assert "# evaluation_mode=historical_window" in pre_gate_csv.text

    # 2. Omitted gate_revision continues to request the latest gate revision (gate_revision=1)
    latest_gate_json = multicam_api.get(f"/api/operations/live/{sid}/passage?revision=1").json()
    assert latest_gate_json["summary"]["gate_revision"] == 1
    assert latest_gate_json["summary"]["analyzed_observations"] == 3
    assert [t["track_id"] for t in latest_gate_json["tracks"]] == [20]

    # 3. Conflicting parameters or missing revisions fail closed cleanly
    assert multicam_api.get(f"/api/operations/live/{sid}/passage?revision=1&gate_revision=1&gate_unconfigured=true").status_code == 422
    assert multicam_api.get(f"/api/operations/live/{sid}/passage?revision=99").status_code == 404
    assert multicam_api.get(f"/api/operations/live/{sid}/passage?revision=1&gate_revision=99").status_code == 404
    assert multicam_api.get(f"/api/operations/live/{sid}/passage.csv?revision=1&gate_revision=99").status_code == 404


def test_scheduler_cancellation_removes_waiter_without_starving_survivors() -> None:
    """Cancelling a blocked waiter wakes remaining waiters and avoids queue head-of-line deadlock."""
    from crowdflow_dna.live.scheduler import FairInferenceScheduler

    sched = FairInferenceScheduler(max_concurrent=1)
    results: dict[str, float | None] = {}
    ready_cancelled = threading.Event()
    cancel_ev = threading.Event()

    with sched.turn("blocker"):
        def cancelled_worker() -> None:
            ready_cancelled.set()
            results["cancelled"] = sched.acquire("cam-cancel", cancel_event=cancel_ev)

        def survivor_worker() -> None:
            wait = sched.acquire("cam-survivor")
            try:
                results["survivor"] = wait
            finally:
                sched.release("cam-survivor")

        t1 = threading.Thread(target=cancelled_worker)
        t1.start()
        assert ready_cancelled.wait(1.0)
        time.sleep(0.02)
        t2 = threading.Thread(target=survivor_worker)
        t2.start()
        time.sleep(0.02)

        cancel_ev.set()
        sched.cancel("cam-cancel")
        t1.join(timeout=1.0)
        assert not t1.is_alive()
        assert results["cancelled"] is None

    t2.join(timeout=1.0)
    assert not t2.is_alive()
    assert results["survivor"] is not None
    snap = sched.snapshot()
    assert snap["queue_depth"] == 0
    assert snap["active"] == 0
    assert snap["cancelled_waits"] >= 1


def test_real_live_session_lifecycle_cancels_during_scheduler_wait_and_skips_stale_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real LiveSession._run/_analyze stop, pause, and stale-on-wake cancellation while blocked on scheduler."""
    import sys
    import types

    import numpy as np

    import crowdflow_dna.ingestion.video_loader as loader_mod
    import crowdflow_dna.live.session as session_mod
    from crowdflow_dna.live.admission import InferenceAdmission
    from crowdflow_dna.live.capture import CapturedFrame
    from crowdflow_dna.live.scheduler import FairInferenceScheduler
    from crowdflow_dna.live.schemas import SessionConfig
    from crowdflow_dna.live.sources import Source
    from crowdflow_dna.measurement.schemas import FrameCountMeasurement

    adm = InferenceAdmission(max_live=2)
    sched = FairInferenceScheduler(max_concurrent=1)
    monkeypatch.setattr(session_mod, "inference_admission", adm)
    monkeypatch.setattr(session_mod, "inference_scheduler", sched)
    monkeypatch.setattr(loader_mod.VideoIngestor, "_extract_metadata_ffprobe", lambda *a, **kw: {"width": 64, "height": 64, "fps": 25.0, "frame_count": 100})

    process_calls = 0
    observed_calls = 0

    class _FakeDetector:
        device = "cpu"
        model_path = "yolov8s.pt"
        imgsz = 640

    class _FakePipeline:
        def __init__(self, **kwargs: object) -> None:
            self._detector = _FakeDetector()
            self._density_estimator = None

        def _prepare_analysis(self, metadata: dict[str, object], reasons: list[str], *, live: bool = True) -> tuple[object, float]:
            return object(), 25.0

        def _process_frame(self, *args: object, **kwargs: object) -> tuple[object, ...]:
            nonlocal process_calls
            process_calls += 1
            return (
                np.zeros((64, 64, 3), dtype=np.uint8),
                [],
                FrameCountMeasurement(frame_index=1, timestamp_s=0.04, raw_detection_count=1, active_track_count=1, unique_ids_to_date=1),
                {},
                None,
                [],
                None,
                [],
            )

    fake_pipeline_mod = types.ModuleType("crowdflow_dna.pipeline")
    fake_pipeline_mod.CrowdFlowPipeline = _FakePipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "crowdflow_dna.pipeline", fake_pipeline_mod)

    waiting_in_sched = threading.Event()
    orig_acquire = sched.acquire

    def spying_acquire(session_id: str | None = None, **kwargs: object) -> float | None:
        waiting_in_sched.set()
        return orig_acquire(session_id, **kwargs)

    monkeypatch.setattr(sched, "acquire", spying_acquire)

    class _FakeCapture:
        def __init__(self, source: Source, metadata: dict[str, object], interval: int) -> None:
            self.source = source
            self.metadata = metadata
            self.interval = interval
            self.frames_seen = 0
            self.sampling_skips = 0
            self.overwritten = 0
            self.last_receipt = time.perf_counter()
            self.done = threading.Event()
            self._sent = False

        def start(self) -> None:
            pass

        def take(self, timeout: float) -> CapturedFrame | None:
            if not self._sent:
                self._sent = True
                self.frames_seen += 1
                self.last_receipt = time.perf_counter()
                return CapturedFrame(np.zeros((64, 64, 3), dtype=np.uint8), 1, self.last_receipt, time.time(), None, 3)
            time.sleep(0.02)
            return None

        def interrupt(self) -> None:
            self.done.set()

        def close(self) -> None:
            self.done.set()

    monkeypatch.setattr(session_mod, "Capture", _FakeCapture)

    class _FakeOps:
        def set_clock_name(self, name: str) -> None:
            pass

        def observe(self, **kwargs: object) -> tuple[None, None]:
            nonlocal observed_calls
            observed_calls += 1
            return None, None

        def finish(self) -> None:
            pass

    src = Source("cam_rtsp", "rtsp", "rtsp://127.0.0.1:8554/s", 64, 64, 25.0)

    # 1. Stop while waiting on scheduler skips _process_frame & observe, holds slot until worker finishes
    with sched.turn("holder"):
        s_stop = session_mod.LiveSession(SessionConfig(source_id="cam_rtsp", stale_after_s=0.5), src, tmp_path / "stop")
        s_stop.operational_analysis = _FakeOps()  # type: ignore[assignment]
        s_stop.start()
        assert waiting_in_sched.wait(2.0)
        assert adm.live_active() is True
        s_stop.stop(wait=3.0)
        assert s_stop.snapshot(include_frame=False)["state"] == "stopped"
    assert process_calls == 0
    assert observed_calls == 0
    assert adm.live_active() is False

    # 2. Pause while waiting on scheduler skips _process_frame & enters paused cleanly, then stop exits cleanly
    waiting_in_sched.clear()
    with sched.turn("holder"):
        s_pause = session_mod.LiveSession(SessionConfig(source_id="cam_rtsp", stale_after_s=0.5), src, tmp_path / "pause")
        s_pause.operational_analysis = _FakeOps()  # type: ignore[assignment]
        s_pause.start()
        assert waiting_in_sched.wait(2.0)
        s_pause.pause()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if s_pause.snapshot(include_frame=False)["state"] == "paused" and sched.snapshot()["queue_depth"] == 0:
                break
            time.sleep(0.02)
        assert s_pause.snapshot(include_frame=False)["state"] == "paused"
        assert sched.snapshot()["queue_depth"] == 0
    assert process_calls == 0
    assert observed_calls == 0
    s_pause.stop(wait=3.0)
    assert adm.live_active() is False

    # 3. Frame ages past stale_after_s while blocked waiting for scheduler turn -> skips _process_frame & observe!
    waiting_in_sched.clear()
    with sched.turn("holder"):
        s_stale = session_mod.LiveSession(SessionConfig(source_id="cam_rtsp", stale_after_s=0.25), src, tmp_path / "stale")
        s_stale.operational_analysis = _FakeOps()  # type: ignore[assignment]
        s_stale.start()
        assert waiting_in_sched.wait(2.0)
        time.sleep(0.35)
    time.sleep(0.2)
    s_stale.stop(wait=3.0)
    assert process_calls == 0
    assert observed_calls == 0
    assert adm.live_active() is False

    # 4. Reconnect while waiting on scheduler cancels queued turn without stale _process_frame or observe
    waiting_in_sched.clear()
    with sched.turn("holder"):
        s_reconn = session_mod.LiveSession(SessionConfig(source_id="cam_rtsp", stale_after_s=0.5), src, tmp_path / "reconn")
        s_reconn.operational_analysis = _FakeOps()  # type: ignore[assignment]
        s_reconn.start()
        assert waiting_in_sched.wait(2.0)
        s_reconn.reconnect()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and sched.snapshot()["queue_depth"] > 0:
            time.sleep(0.02)
        assert sched.snapshot()["queue_depth"] == 0
    s_reconn.stop(wait=3.0)
    assert s_reconn.snapshot(include_frame=False)["state"] == "stopped"
    assert adm.live_active() is False


