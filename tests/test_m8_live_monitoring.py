"""Live capture, admission, notification and recording regression tests."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.routes import live
from crowdflow_dna.live.admission import inference_admission
from crowdflow_dna.live.capture import Capture
from crowdflow_dna.live.events import ObservationEvents
from crowdflow_dna.live.recording import Recorder
from crowdflow_dna.live.schemas import SessionConfig
from crowdflow_dna.live.session import LiveSession
from crowdflow_dna.live.sources import Source, available_sources
from crowdflow_dna.measurement.engine import MeasurementEngine


def test_app_lifespan_stops_live_sessions_and_preserves_caller_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compose live cleanup with a caller-provided lifespan and its request state."""
    phases: list[str] = []

    @asynccontextmanager
    async def lifespan(_application: FastAPI) -> AsyncIterator[dict[str, bool]]:
        phases.append("startup")
        try:
            yield {"ready": True}
        finally:
            phases.append("shutdown")

    monkeypatch.setattr("crowdflow_dna.api.app.stop_live_sessions", lambda: phases.append("stop live"))
    application = create_app(lifespan=lifespan)

    @application.get("/lifespan-test-state")
    def get_state(request: Request) -> dict[str, bool]:
        return {"ready": request.state.ready}

    with TestClient(application) as client:
        assert client.get("/lifespan-test-state").json() == {"ready": True}
        assert phases == ["startup"]
    assert phases == ["startup", "stop live", "shutdown"]


def test_sources_hide_credentials_and_exclude_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only public aliases appear and local replay paths stay inside the enrollment root."""
    root = tmp_path / "replays"
    root.mkdir()
    (root / "sample.mp4").touch()
    outside = tmp_path / "outside.mp4"
    outside.touch()
    try:
        (root / "escape.mp4").symlink_to(outside)
    except OSError:
        pass
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(root))
    monkeypatch.setenv("CROWDDNA_LIVE_SOURCES", json.dumps({
        "gate": {"kind": "rtsp", "input": "rtsp://user:secret@camera.local/primary"}
    }))
    sources = available_sources()
    assert set(sources) == {"sample.mp4", "gate"}
    assert sources["gate"].public() == {"id": "gate", "kind": "rtsp"}
    assert "secret" not in repr(sources["gate"])


@pytest.mark.parametrize("host,origin,allowed", [
    ("localhost:8000", None, True),
    ("127.0.0.1:8000", "http://localhost:5173", True),
    ("attacker.example:8000", None, False),
    ("localhost:8000", "https://attacker.example", False),
])
def test_live_host_and_origin(host: str, origin: str | None, allowed: bool) -> None:
    """Enforce the local peer, authority, and browser origin."""
    assert live._is_local("127.0.0.1", host, origin) is allowed
    assert not live._is_local("192.0.2.1", host, origin)


def test_capture_close_unblocks_a_blocked_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shutdown kills the subprocess before joining its stdout reader."""
    blocked = threading.Event()
    killed = threading.Event()

    class Pipe:
        def readinto(self, buffer: bytearray) -> int:
            blocked.set()
            assert killed.wait(2)
            return 0

        def close(self) -> None:
            assert killed.is_set()

    class Process:
        stdout = Pipe()

        def poll(self) -> int | None:
            return 1 if killed.is_set() else None

        def kill(self) -> None:
            killed.set()

        def wait(self, timeout: int) -> int:
            assert killed.wait(timeout)
            return 1

    monkeypatch.setattr("crowdflow_dna.live.capture.subprocess.Popen", lambda *a, **kw: Process())
    capture = Capture(Source("fixture", "replay", "fixture.mp4"), {"width": 2, "height": 2, "fps": 25}, 1)
    capture.start()
    assert blocked.wait(1)
    capture.close()
    assert capture.done.is_set()
    assert capture._reader is not None and not capture._reader.is_alive()


def test_capture_queue_retains_latest_selected_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stalled consumer never increases the frame queue past one."""
    import io
    from types import SimpleNamespace

    mock = SimpleNamespace(
        stdout=io.BytesIO(b"".join(bytes([n]) * 12 for n in range(10))),
        poll=lambda: 0,
        wait=lambda timeout: 0,
    )
    monkeypatch.setattr("crowdflow_dna.live.capture.subprocess.Popen", lambda *a, **kw: mock)
    capture = Capture(Source("fixture", "replay", "fixture.mp4"), {"width": 2, "height": 2, "fps": 25}, 2)
    capture.start()
    assert capture.done.wait(1)
    latest = capture.take(0.05)
    assert latest is not None and latest.index == 9 and latest.bgr[0, 0, 0] == 8
    assert (capture.frames_seen, capture.sampling_skips, capture.overwritten) == (10, 5, 4)
    capture.close()


def test_events_require_fresh_contiguous_evidence_and_deduplicate() -> None:
    """Missing states interrupt persistence and sustained elevation emits once."""
    events = ObservationEvents(persistence_s=1, clear_s=1, cooldown_s=5)
    high = {
        "region_id": "scene", "indicator_id": "IND_OCCUPANCY", "state": "HIGH",
        "evidence_quality": "COMPLETE", "metadata": {"evidence_level": "REFERENCE_MEASUREMENT_EVALUATED"},
    }
    unavailable = {**high, "evidence_quality": "UNAVAILABLE"}
    assert events.update([high], 0, 100, 20) == []
    assert events.update([unavailable], 0.5, 100.5, 20) == []
    assert events.update([high], 1, 101, 20) == []
    result = events.update([high], 2, 102, 20)
    assert result[0]["type"] == "experimental_crowd_observation"
    assert result[0]["captured_at"] == 102
    assert not events.update([high], 3, 103, 20)
    assert not events.update([unavailable], 3.1, 103.1, 20)
    assert not events.update([high], 4, 104, 20)
    assert not events.update([high], 5, 105, 20)


def test_notifications_require_eligible_evidence_and_fixed_opt_in() -> None:
    """Adaptive policies and implementation-only evidence cannot emit notifications."""
    from pydantic import ValidationError

    default = SessionConfig(source_id="fixture")
    assert default.sampling == "fixed" and not default.experimental_notifications
    with pytest.raises(ValidationError, match="require fixed sampling"):
        SessionConfig(source_id="fixture", sampling="adaptive", experimental_notifications=True)
    events = ObservationEvents(persistence_s=0, clear_s=0, cooldown_s=0)
    assert not events.update([{
        "region_id": "scene", "indicator_id": "test", "state": "CRITICAL", "evidence_quality": "COMPLETE",
        "metadata": {"evidence_level": "IMPLEMENTATION_VERIFIED"},
    }], 1, 101, 20)


def test_live_count_history_prunes_expired_ids_without_recounting_retained_ids() -> None:
    """Retired tracks keep their contribution while the per-frame state stays bounded."""
    from types import SimpleNamespace

    from crowdflow_dna.measurement.counter import PedestrianCounter

    counter = PedestrianCounter()
    flags = {"detections": [], "counting_mode": "discrete_tracking"}
    for index in range(1000):
        tracks = [SimpleNamespace(track_id=1), SimpleNamespace(track_id=index + 2)]
        result = counter.count_frame(index, tracks=tracks, **flags)
        assert result.unique_ids_to_date == index + 2
        counter.prune_live_history({1})
        assert not counter.get_history()
        assert counter._all_seen_track_ids == {1}


@pytest.fixture
def local_api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Inject capture-free workers into the loopback API."""
    monkeypatch.setattr(live, "_is_local", lambda *a: True)
    monkeypatch.setattr(live, "_sessions", {})
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "records"))
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(tmp_path))
    (tmp_path / "sample.mp4").touch()

    def start_fake(session: LiveSession) -> None:
        session._state_change("streaming")
        session._stop.wait(5)

    monkeypatch.setattr(LiveSession, "_analyze", start_fake)
    with TestClient(create_app()) as client:
        yield client


def test_session_api_enrolls_and_admits_only_one_worker(local_api: TestClient) -> None:
    """Verify the control contract, WebSocket snapshot and offline contention."""
    assert local_api.post("/api/live/sessions", json={"source_id": "http://127.0.0.1/raw"}).status_code == 422
    data = {"source_id": "sample.mp4", "interval": 3}
    first = local_api.post("/api/live/sessions", json=data).json()["id"]
    second = local_api.post("/api/live/sessions", json=data).json()["id"]
    assert local_api.patch(f"/api/live/sessions/{second}", json={**data, "interval": 4}).status_code == 200
    assert local_api.post(f"/api/live/sessions/{first}/start").status_code == 200
    assert local_api.post(f"/api/live/sessions/{second}/start").status_code == 409
    assert local_api.post("/inference", files={"file": ("sample.mp4", b"video")}).status_code == 409
    with local_api.websocket_connect(f"/api/live/sessions/{first}/ws") as ws:
        snapshot = ws.receive_json()
        assert snapshot["type"] == "snapshot" and snapshot["id"] == first
    assert local_api.post(f"/api/live/sessions/{first}/reconnect").status_code == 200
    assert local_api.post(f"/api/live/sessions/{first}/stop").status_code == 200
    live._sessions[first].stop(wait=2)
    assert local_api.get(f"/api/live/sessions/{first}").json()["state"] == "stopped"
    assert local_api.delete(f"/api/live/sessions/{first}").status_code == 204
    assert not inference_admission.live_active()


def test_failed_session_releases_inference_admission(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A model or capture failure cannot reserve the GPU for later jobs."""
    def fail(session: LiveSession) -> None:
        raise RuntimeError("input with secret credentials")

    monkeypatch.setattr(LiveSession, "_analyze", fail)
    source = Source("sample", "replay", "fixture")
    session = LiveSession(SessionConfig(source_id="sample"), source, tmp_path)
    session.start()
    assert session._worker is not None
    session._worker.join(2)
    snapshot = session.snapshot()
    assert snapshot["state"] == "failed"
    assert "secret credentials" not in json.dumps(snapshot)
    assert not inference_admission.live_active()


def test_subscriber_limit_releases_connection_on_disconnect(local_api: TestClient) -> None:
    """Reject the fifth simultaneous WebSocket and admit it after a disconnect."""
    session_id = local_api.post("/api/live/sessions", json={"source_id": "sample.mp4"}).json()["id"]
    path = f"/api/live/sessions/{session_id}/ws"
    with ExitStack() as stack:
        for _ in range(4):
            socket = stack.enter_context(local_api.websocket_connect(path))
            assert socket.receive_json()["type"] == "snapshot"
        with pytest.raises(WebSocketDisconnect) as rejection:
            with local_api.websocket_connect(path):
                pass
        assert rejection.value.code == 1013
    with local_api.websocket_connect(path) as socket:
        assert socket.receive_json()["id"] == session_id


def test_live_window_uses_elapsed_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Slow samples scale velocity and expire observations outside elapsed time."""
    engine = MeasurementEngine(fps=10, window_duration_s=3)
    velocities = []
    original = engine.region_manager.measure_regions

    def measure(*args, **kwargs):
        velocities.append(kwargs["fps"])
        return original(*args, **kwargs)

    monkeypatch.setattr(engine.region_manager, "measure_regions", measure)
    for frame, seconds in enumerate((0.0, 0.3, 3.2)):
        engine.process_frame(frame, [], [], timestamp_s=seconds, observation_interval_s=0.3)
    assert velocities == [pytest.approx(10 / 3)] * 3
    assert [row.timestamp_s for row in engine._window_frame_counts] == [0.3, 3.2]


def test_snapshot_expires_even_when_inference_is_blocked(tmp_path: Path) -> None:
    """Clients receive an explicit stale state without a new model result."""
    session = LiveSession(SessionConfig(source_id="sample", stale_after_s=0.25),
                          Source("sample", "replay", "fixture"), tmp_path)
    session._state_change("streaming")
    session._latest = {"jpeg": "encoded", "valid": True}
    session._observation_at = time.perf_counter() - 0.5
    result = session.snapshot(include_frame=False)["observation"]
    assert result is not None and result["fresh"] is False and "jpeg" not in result


def test_recorder_preserves_source_times_and_epoch_track_ids(tmp_path: Path) -> None:
    """The recording sidecar retains frame gaps and identities across reconnects."""
    root = tmp_path / "recording"
    recorder = Recorder(root, seconds=10)
    for ordinal, epoch, timestamp in [(1, 1, 1.25), (3, 2, 4.75)]:
        recorder.add({
            "observation": ordinal, "source_frame_index": ordinal * 3,
            "timestamp_s": timestamp, "source_timestamp_s": 0.1,
            "epoch": epoch, "captured_at": 100 + timestamp,
            "tracks": [{"track_id": 1, "x": 2, "y": 3, "w": 4, "h": 5, "conf": .9}],
        }, b"jpeg")
    recorder.stop()
    rows = [json.loads(line) for line in (root / "observations.jsonl").read_text().splitlines()]
    assert [row["timestamp_s"] for row in rows] == [1.25, 4.75]
    assert [row["source_frame_index"] for row in rows] == [3, 9]
    assert [row.split(",")[:2] for row in (root / "tracks.txt").read_text().splitlines()] == [
        ["1", "1000000001"], ["3", "2000000001"],
    ]
