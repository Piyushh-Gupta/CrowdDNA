"""Regression checks for authoritative measurements and coverage provenance."""

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from crowdflow_dna.api.jobs.progress import progress_observer
from crowdflow_dna.api.operational_measurement import OperationalEvaluator
from crowdflow_dna.api.operational_models import Checkpoint, GeometryChange, Incident, Shape
from crowdflow_dna.api.operational_runner import LiveOperationalAnalysis, analyze_offline, heatmaps_from_recording
from crowdflow_dna.api.operational_store import ServerProgress
from crowdflow_dna.api.schemas.inference import InferenceResultDTO, TimelineEntryDTO, VideoMetadataDTO
from crowdflow_dna.api.security import SecurityStore


def _line() -> Shape:
    return Shape(id=uuid4(), name="Finite gate", kind="line", points=[(0.5, 0.25), (0.5, 0.75)])


def test_finite_geometry_repeated_crossings_and_unknown_gaps() -> None:
    line = _line()
    engine = OperationalEvaluator([line], uuid4())
    values = [(0.7, 0.5), (0.5, 0.5), (0.49, 0.5), (0.3, 0.5), (0.501, 0.5), (0.7, 0.5),
              (0.501, 0.85), (0.49, 0.85), (0.3, 0.5), (0.7, 0.5), (0.3, 0.5)]
    events = []
    for i, point in enumerate(values):
        # Skip one selected observation, then reconnect with an otherwise identical track ID.
        ordinal = i + 1 if i < 9 else i + 2
        events.extend(engine.observe(frame=i + 1, ordinal=ordinal, epoch=int(i == 10), time=i / 10,
                                     step=1, max_gap=0.175, points={1: point}))
    assert [(event.type, event.frame) for event in events] == [("A → B", 3), ("B → A", 6)]


def test_zone_dwell_and_capacity_ignore_missing_tracks() -> None:
    zone = Shape(id=uuid4(), name="Zone", kind="zone", points=[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)], capacity=1)
    engine = OperationalEvaluator([zone], uuid4())
    observations = [{1: (0.1, 0.5)}, {1: (0.3, 0.5), 2: (0.4, 0.5)},
                    {1: (0.3, 0.5), 2: (0.4, 0.5)}, {}, {2: (0.4, 0.5)},
                    {2: (0.5, 0.5)}]
    events = [event for i, points in enumerate(observations) for event in engine.observe(
        frame=i + 1, ordinal=i + 1, epoch=0, time=i / 10, step=1, max_gap=0.18, points=points,
    )]
    assert [event.type for event in events] == ["Entry", "Capacity exceeded"]
    assert engine.metrics[0].person_seconds == pytest.approx(0.3)
    assert sum(engine.dwell) == pytest.approx(0.4)


def test_live_revision_and_epoch_provenance_without_subscribers(tmp_path: Path) -> None:
    security = SecurityStore(tmp_path / "state.sqlite3")
    security.create_user("test-operator", "operator", "test-password-1234")
    artifact = str(uuid4())
    security.claim("live", artifact, "test-operator")
    store = security.operations
    line = _line()
    store.revise("live", artifact, "test-operator", GeometryChange(expected_revision=None, shapes=[line]))
    now = 0.0
    consumer = LiveOperationalAnalysis(store, artifact, lambda: now)

    def feed(frame: int, epoch: int, x: float, *, ordinal: int | None = None) -> None:
        consumer.observe(frame=frame, ordinal=ordinal or frame, epoch=epoch, time=frame * 0.1, step=1, fps=10,
                         tracks=[{"track_id": 1, "x": x, "y": 25, "w": 0, "h": 25, "conf": 0.8}],
                         width=100, height=100, valid=True)

    feed(1, 0, 70)
    feed(2, 0, 30)
    feed(2, 0, 30)
    feed(3, 1, 70)
    feed(4, 1, 30, ordinal=7)
    store.revise("live", artifact, "test-operator", GeometryChange(expected_revision=1, shapes=[line.model_copy(update={"name": "Revised"})]))
    now = 1.0
    feed(5, 1, 70)
    feed(6, 1, 30)
    consumer.finish()
    persisted = SecurityStore(security.path).operations.snapshot("live", artifact)
    assert [(row["revision"], row["origin"], row["observations"], row["finished"]) for row in persisted["runs"]] == [
        (1, "server", 4, 1), (2, "server", 2, 1),
    ]
    assert [(item["shape"], item["frame"]) for item in persisted["incidents"]] == [("Finite gate", 2), ("Revised", 6)]


def test_offline_uses_complete_timeline_and_is_idempotent(tmp_path: Path) -> None:
    security = SecurityStore(tmp_path / "state.sqlite3")
    security.create_user("test-operator", "operator", "test-password-1234")
    security.claim("job", "fixture-job", "test-operator")
    store = security.operations
    revision = store.revise("job", "fixture-job", "test-operator", GeometryChange(expected_revision=None, shapes=[_line()]))
    timeline = [TimelineEntryDTO(frame_index=i, source_frame_index=i + 1, timestamp_s=i / 10) for i in range(5)]
    tracks = [{"frame": i, "track_id": 1, "x": x, "y": 25, "w": 0, "h": 25}
              for i, x in [(1, 70), (2, 30), (4, 70), (5, 30)]]
    result = InferenceResultDTO(timeline=timeline, metadata=VideoMetadataDTO(
        width=100, height=100, fps=10, frame_count=5, duration_seconds=0.5, sample_rate=1,
    ))
    for _ in range(2):
        analyze_offline(store, "fixture-job", revision, result, tracks)
    state = store.telemetry("job", "fixture-job", revision["revision"])
    assert state["run"]["observations"] == 5
    assert state["run"]["metrics"][0]["forward"] == 2
    assert state["run"]["metrics"][0]["reverse"] == 0
    assert {row["frame"] for row in state["incidents"]} == {2, 5}


def test_retention_preserves_aggregate_and_reports_omissions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("crowdflow_dna.api.operational_store.MAX_OPERATIONAL_INCIDENTS", 1)
    security = SecurityStore(tmp_path / "state.sqlite3")
    security.create_user("test-operator", "operator", "test-password-1234")
    security.claim("job", "fixture-job", "test-operator")
    store = security.operations
    revision = store.revise("job", "fixture-job", "test-operator", GeometryChange(expected_revision=None, shapes=[_line()]))
    result = InferenceResultDTO(
        timeline=[TimelineEntryDTO(frame_index=i, source_frame_index=i + 1, timestamp_s=i / 10) for i in range(4)],
        metadata=VideoMetadataDTO(width=100, height=100, fps=10, frame_count=4, duration_seconds=0.4, sample_rate=1),
    )
    tracks = [{"frame": i, "track_id": 1, "x": x, "y": 25, "w": 0, "h": 25}
              for i, x in enumerate((70, 30, 70, 30), 1)]
    analyze_offline(store, "fixture-job", revision, result, tracks)
    state = store.telemetry("job", "fixture-job", revision["revision"])
    assert len(state["incidents"]) == 1
    assert state["run"]["omitted_incidents"] == 2
    assert state["run"]["metrics"][0]["forward"] == 2
    assert state["run"]["metrics"][0]["reverse"] == 1


def test_recent_alerts_survive_high_volume_ordinary_incidents(tmp_path: Path) -> None:
    """Keep a bounded alert view independent of entries in the recent incident buffer."""
    security = SecurityStore(tmp_path / "state.sqlite3")
    owner, artifact = "test-operator", str(uuid4())
    security.create_user(owner, "operator", "test-password-1234")
    security.claim("live", artifact, owner)
    store = security.operations
    zone = Shape(id=uuid4(), name="Capacity zone", kind="zone", capacity=1,
                 points=[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8)])
    store.revise("live", artifact, owner, GeometryChange(expected_revision=None, shapes=[zone]))
    alert = Incident(id=uuid4(), shape_id=zone.id, type="Capacity exceeded", time=0, frame=1)
    entries = [Incident(id=uuid4(), shape_id=zone.id, type="Entry", time=1, frame=2, track=i)
               for i in range(25)]
    checkpoint = Checkpoint(revision=1, run_id=uuid4(), serial=1, first_time=0, last_time=1,
                            clock="session", metrics=[], incidents=[alert, *entries])
    store.checkpoint("live", artifact, owner, checkpoint, server=ServerProgress(observations=2, omitted=0))
    window = store.telemetry("live", artifact, 1)
    assert len(window["incidents"]) == 12
    assert [row["id"] for row in window["alerts"]] == [str(alert.id)]


def test_live_heatmaps_continue_through_geometry_edits_and_break_continuity(tmp_path: Path) -> None:
    """Persist totals without geometry and skip dwell across capture gaps and epoch changes."""
    security = SecurityStore(tmp_path / "state.sqlite3")
    owner, artifact = "test-operator", str(uuid4())
    security.create_user(owner, "operator", "test-password-1234")
    security.claim("live", artifact, owner)
    store = security.operations
    now = 0.0
    run = LiveOperationalAnalysis(store, artifact, lambda: now)
    track = {"track_id": 1, "x": 20, "y": 20, "w": 10, "h": 10}

    def feed(frame: int, ordinal: int, epoch: int, *, step: int = 1, valid: bool = True) -> None:
        run.observe(frame=frame, ordinal=ordinal, epoch=epoch, time=frame / 10, step=step, fps=10,
                    tracks=[track], width=100, height=100, valid=valid)

    feed(1, 1, 0)
    feed(2, 2, 0)
    assert store.latest("live", artifact) is None
    assert sum(store.heatmaps("live", artifact)["concentration"]) == 1
    store.revise("live", artifact, owner, GeometryChange(expected_revision=None, shapes=[_line()]))
    now = 1.0
    feed(3, 3, 0)
    feed(3, 3, 0)
    feed(4, 5, 0)
    feed(5, 6, 1)
    feed(6, 8, 1, step=2)
    feed(7, 10, 1, step=2, valid=False)
    feed(8, 12, 1, step=2)
    run.finish()
    saved = SecurityStore(security.path).operations.heatmaps("live", artifact)
    assert sum(saved["concentration"]) == 7
    assert sum(saved["dwell"]) == pytest.approx(0.2)


def test_upload_preview_heatmaps_include_throttled_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build provisional grids from analyzed frames even when intermediate JPEGs are skipped."""
    ticks = iter((0.0, 0.05, 0.1, 0.3))
    monkeypatch.setattr("crowdflow_dna.api.jobs.progress.monotonic", lambda: next(ticks))
    previews = []
    observe = progress_observer(previews.append)
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    track = {"track_id": 1, "x": 10, "y": 10, "w": 4, "h": 4}
    for frame in range(1, 5):
        observe(image, frame, frame / 10, 1, 10, 1, 1, [track], [])
    assert [preview["sequence"] for preview in previews] == [1, 4]
    assert sum(previews[0]["heatmaps"]["concentration"]) == 1
    assert sum(previews[-1]["heatmaps"]["concentration"]) == 4
    assert sum(previews[-1]["heatmaps"]["dwell"]) == pytest.approx(0.3)


def test_legacy_recording_heatmaps_require_full_cadence_and_rows(tmp_path: Path) -> None:
    """Use complete stored tracking evidence and decline a recording with missing observations."""
    summary = {
        "metrics": {"analyzed_frames": 2}, "config": {"interval": 1, "sampling": "fixed"},
        "metadata": {"width": 32, "height": 32, "source_fps": 10},
        "recording": {"exports_ready": True, "dropped": 0},
    }
    (tmp_path / "session.json").write_text(json.dumps(summary), encoding="utf-8")
    rows = [{
        "observation": index, "source_frame_index": index, "timestamp_s": index / 10,
        "epoch": 0, "valid": True, "tracks": [{"track_id": 1, "x": 5, "y": 5, "w": 3, "h": 3}],
    } for index in (1, 2)]
    log = tmp_path / "observations.jsonl"
    log.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    grids = heatmaps_from_recording(tmp_path)
    assert sum(grids["concentration"]) == 2
    assert sum(grids["dwell"]) == pytest.approx(0.1)
    log.write_text(json.dumps(rows[0]), encoding="utf-8")
    assert heatmaps_from_recording(tmp_path) is None
