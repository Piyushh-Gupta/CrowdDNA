"""TDD regression suite for M9.8D spatial passage intelligence."""

from __future__ import annotations

import csv
import io
import json
import time
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.jobs.manager import JobManager, get_job_manager, set_job_manager
from crowdflow_dna.api.operational_measurement import OperationalEvaluator
from crowdflow_dna.api.operational_models import (
    GeometryChange,
    PassageGateChange,
    Shape,
)
from crowdflow_dna.api.passage_intelligence import (
    PassageObservation,
    evaluate_passage_intelligence,
    passage_to_csv,
)
from crowdflow_dna.api.routes import live, operations
from crowdflow_dna.api.schemas.inference import (
    InferenceResultDTO,
    TimelineEntryDTO,
    VideoMetadataDTO,
)
from crowdflow_dna.api.security import SecurityStore, security_store
from crowdflow_dna.api.spatial_archive import MediaIndex
from crowdflow_dna.spatial.schemas import ImageSize

_PASSWORD = "fixture-only-password-000"


@pytest.fixture
def secured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Provision explicit fixture accounts and an isolated API."""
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
    entry = Shape(id=uuid4(), name="Entry Gate", kind="line", points=[(0.25, 0.2), (0.25, 0.8)])
    midpoint = Shape(id=uuid4(), name="Midpoint Gate", kind="line", points=[(0.50, 0.2), (0.50, 0.8)])
    exit_gate = Shape(id=uuid4(), name="Exit Gate", kind="line", points=[(0.75, 0.2), (0.75, 0.8)])
    concourse = Shape(
        id=uuid4(),
        name="=Concourse",
        kind="zone",
        points=[(0.20, 0.20), (0.80, 0.20), (0.80, 0.80), (0.20, 0.80)],
        capacity=5,
    )
    return entry, midpoint, exit_gate, concourse


def test_passage_complete_vs_partial_trips_and_evaluator_parity() -> None:
    """Complete trips require sequential configured gates inside unbroken epochs."""
    entry, midpoint, exit_gate, concourse = _gate_shapes()
    shapes = [entry, midpoint, exit_gate, concourse]
    gates = PassageGateChange(
        expected_revision=1,
        entry_ids=[entry.id],
        midpoint_ids=[midpoint.id],
        exit_ids=[exit_gate.id],
    )

    # Track 1: x crosses 0.15 -> 0.35 -> 0.55 -> 0.85 (Entry -> Midpoint -> Exit: valid forward complete trip)
    # Track 2: x crosses 0.85 -> 0.65 -> 0.45 -> 0.15 (Exit -> Midpoint -> Entry: valid reverse complete trip)
    # Track 3: x crosses 0.15 -> 0.35 -> 0.55 then vanishes (partial: entry -> midpoint)
    # Track 4: single sample at x=0.50 on frame 4 (observed_samples < 2 -> unavailable)
    # Track 5: crosses Midpoint then reverses across Midpoint then hits Exit (mixed directions -> ambiguous)
    positions: list[dict[int, tuple[float, float]]] = [
        {1: (0.15, 0.50), 2: (0.85, 0.50), 3: (0.15, 0.45), 5: (0.40, 0.60)},
        {1: (0.35, 0.50), 2: (0.65, 0.50), 3: (0.35, 0.45), 5: (0.60, 0.60)},
        {1: (0.55, 0.50), 2: (0.45, 0.50), 3: (0.55, 0.45), 5: (0.40, 0.60)},
        {1: (0.85, 0.50), 2: (0.15, 0.50), 4: (0.50, 0.50), 5: (0.85, 0.60)},
    ]

    evaluator = OperationalEvaluator(shapes, uuid4())
    observations: list[PassageObservation] = []
    for index, pts in enumerate(positions):
        stamp = index * 0.5
        evaluator.observe(frame=index + 1, ordinal=index + 1, epoch=0, time=stamp, step=1, max_gap=0.8, points=pts)
        observations.append(
            PassageObservation(
                ordinal=index + 1,
                epoch=0,
                seconds=stamp,
                media_us=round(stamp * 1_000_000),
                step=1,
                max_gap=0.8,
                points=pts,
                valid=True,
            )
        )

    report = evaluate_passage_intelligence(
        shapes=shapes,
        gates=gates,
        frames=observations,
        revision=1,
        clock="media_pts",
    )

    summary = report["summary"]
    assert summary["gate_mode"] == "configured"
    assert summary["complete_trip_evidence"] == "available"
    assert summary["media_seek_supported"] is True
    assert summary["complete_trips"] == 2
    assert summary["forward_complete_trips"] == 1
    assert summary["reverse_complete_trips"] == 1
    assert summary["ambiguous_trips"] == 1
    assert summary["partial_trips"] == 1
    assert summary["unavailable_trips"] == 1
    assert summary["total_midpoint_passages"] == 6
    assert summary["forward_passages"] == 2
    assert summary["reverse_passages"] == 4
    assert summary["directional_balance"] == pytest.approx((2 - 4) / 6, abs=1e-4)
    assert summary["peak_occupancy"] == 4
    assert summary["mean_occupancy"] == pytest.approx(4.0)
    assert summary["observed_duration_s"] == pytest.approx(1.5)
    assert summary["passage_rate_per_min"] == pytest.approx(6 / (1.5 / 60))
    assert summary["valid_coverage_pct"] == pytest.approx(100.0)

    # Parity check against authoritative OperationalEvaluator counters
    mid_metric = next(row for row in evaluator.metrics if row.shape_id == midpoint.id)
    assert summary["forward_passages"] == mid_metric.forward
    assert summary["reverse_passages"] == mid_metric.reverse
    zone_metric = next(row for row in evaluator.metrics if row.shape_id == concourse.id)
    zone_summary = next(row for row in report["zones"] if row["id"] == str(concourse.id))
    assert zone_summary["entries"] == zone_metric.entries
    assert zone_summary["exits"] == zone_metric.exits
    assert zone_summary["person_seconds"] == pytest.approx(zone_metric.person_seconds)

    by_track = {(row["track_id"], row["segment_index"]): row for row in report["tracks"]}
    assert by_track[(1, 0)]["trip_status"] == "complete"
    assert by_track[(1, 0)]["trip_direction"] == "forward"
    assert by_track[(1, 0)]["direction"] == "B → A"
    assert by_track[(1, 0)]["entry_time_s"] == pytest.approx(0.5)
    assert by_track[(1, 0)]["midpoint_time_s"] == pytest.approx(1.0)
    assert by_track[(1, 0)]["exit_time_s"] == pytest.approx(1.5)
    assert by_track[(2, 0)]["trip_status"] == "complete"
    assert by_track[(2, 0)]["trip_direction"] == "reverse"
    assert by_track[(2, 0)]["direction"] == "A → B"
    assert by_track[(2, 0)]["exit_time_s"] == pytest.approx(0.5)
    assert by_track[(2, 0)]["midpoint_time_s"] == pytest.approx(1.0)
    assert by_track[(2, 0)]["entry_time_s"] == pytest.approx(1.5)
    assert by_track[(3, 0)]["trip_status"] == "partial"
    assert by_track[(3, 0)]["exit_time_s"] is None
    assert by_track[(4, 0)]["trip_status"] == "unavailable"
    assert by_track[(5, 0)]["trip_status"] == "ambiguous"
    assert by_track[(5, 0)]["trip_direction"] is None


def test_passage_never_bridges_gaps_invalid_frames_or_epoch_resets() -> None:
    """Never merge observations across gaps, invalid frames, or epoch switches into complete trips."""
    entry, midpoint, exit_gate, _ = _gate_shapes()
    shapes = [entry, midpoint, exit_gate]
    gates = PassageGateChange(
        expected_revision=1,
        entry_ids=[entry.id],
        midpoint_ids=[midpoint.id],
        exit_ids=[exit_gate.id],
    )
    observations = [
        PassageObservation(ordinal=1, epoch=0, seconds=0.0, media_us=0, step=1, max_gap=0.4, points={1: (0.15, 0.5)}, valid=True),
        PassageObservation(ordinal=2, epoch=0, seconds=0.2, media_us=200_000, step=1, max_gap=0.4, points={1: (0.35, 0.5)}, valid=True),
        # Invalid observation interrupts continuity
        PassageObservation(ordinal=3, epoch=0, seconds=0.4, media_us=400_000, step=1, max_gap=0.4, points={1: (0.45, 0.5)}, valid=False),
        PassageObservation(ordinal=4, epoch=0, seconds=0.6, media_us=600_000, step=1, max_gap=0.4, points={1: (0.60, 0.5)}, valid=True),
        # Gap > max_gap + epoch change resets track 1 again before crossing exit
        PassageObservation(ordinal=5, epoch=1, seconds=2.0, media_us=2_000_000, step=1, max_gap=0.4, points={1: (0.65, 0.5)}, valid=True),
        PassageObservation(ordinal=6, epoch=1, seconds=2.2, media_us=2_200_000, step=1, max_gap=0.4, points={1: (0.85, 0.5)}, valid=True),
    ]

    report = evaluate_passage_intelligence(shapes=shapes, gates=gates, frames=observations, revision=1, clock="session_source_aligned")
    assert report["summary"]["complete_trips"] == 0
    assert report["summary"]["partial_trips"] == 2
    assert report["summary"]["unavailable_trips"] == 1
    assert report["series"][2]["valid"] is False
    assert report["series"][2]["occupancy"] is None
    assert all(row["trip_status"] in {"partial", "unavailable"} and row["gap_interrupted"] for row in report["tracks"])


def test_implicit_line_fallback_never_fabricates_complete_trips() -> None:
    """Single-role/implicit lines can count midpoint crossings but trip evidence remains unavailable."""
    midpoint = Shape(id=uuid4(), name="Bridge line", kind="line", points=[(0.5, 0.2), (0.5, 0.8)])
    observations = [
        PassageObservation(ordinal=1, epoch=0, seconds=0.0, media_us=0, step=1, max_gap=0.5, points={7: (0.7, 0.5)}, valid=True),
        PassageObservation(ordinal=2, epoch=0, seconds=0.2, media_us=200_000, step=1, max_gap=0.5, points={7: (0.3, 0.5)}, valid=True),
    ]
    report = evaluate_passage_intelligence(shapes=[midpoint], gates=None, frames=observations, revision=1, clock="media_pts")
    assert report["summary"]["gate_mode"] == "implicit_lines"
    assert report["summary"]["complete_trip_evidence"] == "unavailable"
    assert report["summary"]["total_midpoint_passages"] == 1
    assert report["summary"]["forward_passages"] == 1
    assert report["summary"]["complete_trips"] == 0
    assert report["summary"]["unavailable_trips"] == 1


def test_filter_before_pagination_and_immutable_gate_history(
    secured: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Filtering precedes pagination/truncation, CSV exports all rows, and gate history is append-only."""
    from crowdflow_dna.api.passage_intelligence import filter_passage_tracks, job_passage_observations

    entry, midpoint, exit_gate, _ = _gate_shapes()
    shapes = [entry, midpoint, exit_gate]
    gates = PassageGateChange(expected_revision=1, entry_ids=[entry.id], midpoint_ids=[], exit_ids=[exit_gate.id])
    # 10 partial tracks first, then track 99 traverses Entry -> Exit last
    obs: list[PassageObservation] = [
        PassageObservation(
            ordinal=1, epoch=0, seconds=0.0, media_us=0, step=1, max_gap=0.8,
            points={i: (0.15, 0.5) for i in range(1, 11)} | {99: (0.15, 0.5)}, valid=True,
        ),
        PassageObservation(
            ordinal=2, epoch=0, seconds=0.4, media_us=400_000, step=1, max_gap=0.8,
            points={i: (0.30, 0.5) for i in range(1, 11)} | {99: (0.85, 0.5)}, valid=True,
        ),
    ]
    report = evaluate_passage_intelligence(shapes=shapes, gates=gates, frames=obs, revision=1, clock="media_pts")
    paged_filtered = filter_passage_tracks(report, trip_status="complete", limit=3, offset=0)
    assert [row["track_id"] for row in paged_filtered["tracks"]] == [99]
    assert paged_filtered["total_matching"] == 1
    assert paged_filtered["total_tracks"] == 11

    # Reused M9.8B upload_frames mapping omits ambiguous duplicate-mapped VFR ordinals and missing timestamps
    media = MediaIndex(ImageSize(width=100, height=100), (0, 44_000, 91_000, 151_000), (1, 2, 2, 3, 4))
    res = InferenceResultDTO(
        metadata=VideoMetadataDTO(width=100, height=100, fps=25, frame_count=4, sample_rate=1),
        timeline=[TimelineEntryDTO(frame_index=i, source_frame_index=i + 1, timestamp_s=s)
                  for i, s in enumerate((0.0, 0.04, 0.08, None, 0.16))],
    )
    vfr_obs, vfr_clock = job_passage_observations(res, [], media)
    assert vfr_clock == "media_pts"
    assert [(o.ordinal, o.media_us) for o in vfr_obs] == [(1, 0), (4, 151_000)]

    # Verify append-only gate configuration history via API
    manager = get_job_manager()
    clip = tmp_path / "gatehist.mp4"
    clip.touch()
    job = manager.submit_job(str(clip), owner="operator-a", task_fn=lambda *_, **__: InferenceResultDTO(
        timeline=[TimelineEntryDTO(frame_index=0, source_frame_index=1, timestamp_s=0.0)],
        metadata=VideoMetadataDTO(width=100, height=100, fps=10, frame_count=1, duration_seconds=0.1, sample_rate=1),
    ))
    for _ in range(100):
        if manager.get_job(job.job_id).status.value == "completed":
            break
        time.sleep(0.01)
    store = security_store()
    store.claim("job", job.job_id, "operator-a")
    auth = _login(secured, "operator-a")
    rev = store.operations.revise("job", job.job_id, "operator-a", GeometryChange(expected_revision=None, shapes=shapes))
    g1 = secured.put(
        f"/api/operations/job/{job.job_id}/passage-gates",
        headers=auth,
        json={"expected_revision": rev["revision"], "entry_ids": [str(entry.id)], "midpoint_ids": [], "exit_ids": [str(exit_gate.id)]},
    )
    assert g1.status_code == 200
    assert g1.json()["gate_revision"] == 1
    g2 = secured.put(
        f"/api/operations/job/{job.job_id}/passage-gates",
        headers=auth,
        json={
            "expected_revision": rev["revision"],
            "expected_gate_revision": 1,
            "entry_ids": [str(entry.id)],
            "midpoint_ids": [str(midpoint.id)],
            "exit_ids": [str(exit_gate.id)],
        },
    )
    assert g2.status_code == 200
    assert g2.json()["gate_revision"] == 2
    assert secured.put(
        f"/api/operations/job/{job.job_id}/passage-gates",
        headers=auth,
        json={
            "expected_revision": rev["revision"],
            "expected_gate_revision": 1,
            "entry_ids": [],
            "midpoint_ids": [str(midpoint.id)],
            "exit_ids": [],
        },
    ).status_code == 409
    hist = secured.get(f"/api/operations/job/{job.job_id}/passage-gates", params={"history": True})
    assert hist.status_code == 200
    assert [row["gate_revision"] for row in hist.json()["history"]] == [1, 2]


def test_passage_api_routes_gates_filtering_csv_security_and_deletion(
    secured: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Protect passage gates/exports via ownership, role, CSRF, CSV sanitization, and cascade deletion."""
    manager = get_job_manager()
    entry, midpoint, exit_gate, concourse = _gate_shapes()
    shapes = [entry, midpoint, exit_gate, concourse]

    result = InferenceResultDTO(
        timeline=[
            TimelineEntryDTO(frame_index=0, source_frame_index=1, timestamp_s=0.0),
            TimelineEntryDTO(frame_index=1, source_frame_index=2, timestamp_s=0.5),
            TimelineEntryDTO(frame_index=2, source_frame_index=3, timestamp_s=1.0),
            TimelineEntryDTO(frame_index=3, source_frame_index=4, timestamp_s=1.5),
        ],
        metadata=VideoMetadataDTO(width=100, height=100, fps=2.0, frame_count=4, duration_seconds=2.0, sample_rate=1),
    )
    clip = tmp_path / "concourse.mp4"
    clip.touch()
    job = manager.submit_job(str(clip), owner="operator-a", task_fn=lambda *_, **__: result)
    for _ in range(100):
        if manager.get_job(job.job_id).status.value == "completed":
            break
        time.sleep(0.01)
    else:
        pytest.fail("Job fixture did not complete.")

    mot_rows = [
        {"frame": 1, "track_id": 1, "x": 15, "y": 25, "w": 0, "h": 25},
        {"frame": 2, "track_id": 1, "x": 35, "y": 25, "w": 0, "h": 25},
        {"frame": 3, "track_id": 1, "x": 55, "y": 25, "w": 0, "h": 25},
        {"frame": 4, "track_id": 1, "x": 85, "y": 25, "w": 0, "h": 25},
        {"frame": 1, "track_id": 2, "x": 15, "y": 40, "w": 0, "h": 25},
        {"frame": 2, "track_id": 2, "x": 35, "y": 40, "w": 0, "h": 25},
    ]
    job_dir = Path(manager._storage_dir) / job.job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    mot_lines = [
        f"{r['frame']},{r['track_id']},{r['x']},{r['y']},{r['w']},{r['h']},0.9,1,-1,-1"
        for r in mot_rows
    ]
    (job_dir / "predictions_mot.txt").write_text("\n".join(mot_lines) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        operations,
        "media_index",
        lambda *_args, **_kwargs: MediaIndex(ImageSize(width=100, height=100), (0, 500_000, 1_000_000, 1_500_000)),
    )

    store = security_store()
    store.claim("job", job.job_id, "operator-a")
    revision = store.operations.revise(
        "job",
        job.job_id,
        "operator-a",
        GeometryChange(expected_revision=None, shapes=shapes),
    )

    passage_url = f"/api/operations/job/{job.job_id}/passage"
    gates_url = f"/api/operations/job/{job.job_id}/passage-gates"
    csv_url = f"/api/operations/job/{job.job_id}/passage.csv"

    assert secured.get(passage_url).status_code == 401
    _login(secured, "operator-b")
    assert secured.get(passage_url).status_code == 404
    assert secured.get(csv_url).status_code == 404

    viewer_job = str(uuid4())
    store.claim("job", viewer_job, "viewer-test")
    viewer_headers = _login(secured, "viewer-test")
    assert secured.put(
        f"/api/operations/job/{viewer_job}/passage-gates",
        headers=viewer_headers,
        json={"expected_revision": 1, "entry_ids": [], "midpoint_ids": [], "exit_ids": []},
    ).status_code == 403

    auth = _login(secured, "operator-a")
    gate_payload = {
        "expected_revision": revision["revision"],
        "entry_ids": [str(entry.id)],
        "midpoint_ids": [str(midpoint.id)],
        "exit_ids": [str(exit_gate.id)],
    }
    # CSRF required
    assert secured.put(gates_url, json=gate_payload).status_code == 403
    # Overlapping roles rejected
    assert secured.put(
        gates_url,
        headers=auth,
        json={**gate_payload, "exit_ids": [str(entry.id)]},
    ).status_code == 422
    # Stale revision rejected
    assert secured.put(gates_url, headers=auth, json={**gate_payload, "expected_revision": 99}).status_code == 409

    saved = secured.put(gates_url, headers=auth, json=gate_payload)
    assert saved.status_code == 200, saved.text
    assert saved.json()["entry_ids"] == [str(entry.id)]

    # Read unfiltered report
    full = secured.get(passage_url)
    assert full.status_code == 200, full.text
    payload = full.json()
    assert payload["summary"]["complete_trips"] == 1
    assert payload["summary"]["partial_trips"] == 1
    assert [row["track_id"] for row in payload["tracks"]] == [1, 2]

    # Filter by trip_status and track_id
    only_complete = secured.get(passage_url, params={"trip_status": "complete"})
    assert only_complete.status_code == 200
    assert [row["track_id"] for row in only_complete.json()["tracks"]] == [1]

    by_zone = secured.get(passage_url, params={"zone_id": str(concourse.id), "direction": "B → A"})
    assert by_zone.status_code == 200
    assert [row["track_id"] for row in by_zone.json()["tracks"]] == [1, 2]

    by_zone_complete = secured.get(
        passage_url,
        params={"zone_id": str(concourse.id), "direction": "B → A", "trip_status": "complete"},
    )
    assert by_zone_complete.status_code == 200
    assert [row["track_id"] for row in by_zone_complete.json()["tracks"]] == [1]

    by_track = secured.get(passage_url, params={"track_id": 2})
    assert by_track.status_code == 200
    assert [row["track_id"] for row in by_track.json()["tracks"]] == [2]

    # CSV export parity + formula neutralization
    exported = secured.get(csv_url)
    assert exported.status_code == 200
    assert exported.headers["content-type"].startswith("text/csv")
    lines = [line for line in exported.text.splitlines() if line and not line.startswith("#")]
    parsed = list(csv.DictReader(io.StringIO("\n".join(lines))))
    assert len(parsed) == 2
    assert parsed[0]["trip_status"] == "complete"
    assert "'=Concourse" in parsed[0]["zones_visited"]

    # Historical revision preserves old gates; new revision starts clean
    rev2 = secured.put(
        f"/api/operations/job/{job.job_id}/geometry",
        headers=auth,
        json={
            "expected_revision": revision["revision"],
            "shapes": [midpoint.model_dump(mode="json")],
        },
    )
    assert rev2.status_code == 200
    rev2_report = secured.get(passage_url).json()
    assert rev2_report["summary"]["gate_mode"] == "implicit_lines"
    assert SecurityStore(store.path).operations.passage_gates("job", job.job_id, 1)["entry_ids"] == [str(entry.id)]

    # Archived live recording works + cascade delete clears passage tables
    recording = str(uuid4())
    rec_root = tmp_path / "recordings" / recording
    rec_root.mkdir(parents=True)
    (rec_root / "recording.mp4").touch()
    (rec_root / "session.json").write_text(json.dumps({
        "config": {"interval": 1, "sampling": "fixed"},
        "metadata": {"width": 100, "height": 100, "source_fps": 10.0, "timestamp_origin": "nominal_file_grid"},
        "recording": {"exports_ready": True},
    }))
    (rec_root / "observations.jsonl").write_text("\n".join(map(json.dumps, [
        {"observation": 1, "source_frame_index": 1, "epoch": 0, "timestamp_s": 0.0, "valid": True,
         "tracks": [{"track_id": 5, "x": 70, "y": 25, "w": 0, "h": 25}]},
        {"observation": 2, "source_frame_index": 2, "epoch": 0, "timestamp_s": 0.1, "valid": True,
         "tracks": [{"track_id": 5, "x": 30, "y": 25, "w": 0, "h": 25}]},
    ])) + "\n")
    store.claim("live", recording, "operator-a")
    rec_rev = store.operations.revise(
        "live", recording, "operator-a", GeometryChange(expected_revision=None, shapes=[midpoint]),
    )
    rec_passage = secured.get(f"/api/operations/live/{recording}/passage")
    assert rec_passage.status_code == 200
    assert rec_passage.json()["summary"]["total_midpoint_passages"] == 1

    assert secured.delete(f"/api/live/sessions/{recording}/recording", headers=auth).status_code == 204
    assert secured.get(f"/api/operations/live/{recording}/passage").status_code == 404
    assert SecurityStore(store.path).operations.passage_gates("live", recording, rec_rev["revision"]) is None


def test_passage_csv_serializer_neutralizes_formula_prefixes() -> None:
    """CSV helper escapes spreadsheet formula tokens across all string cells."""
    text = passage_to_csv(
        {
            "summary": {
                "revision": 1,
                "clock": "media_pts",
                "gate_mode": "configured",
                "complete_trips": 0,
                "partial_trips": 1,
                "total_midpoint_passages": 1,
                "observed_duration_s": 1.0,
                "valid_coverage_pct": 100.0,
            },
            "tracks": [
                {
                    "epoch": 0,
                    "track_id": 1,
                    "segment_index": 0,
                    "trip_status": "partial",
                    "direction": "+cmd",
                    "entry_time_s": None,
                    "midpoint_time_s": 0.5,
                    "exit_time_s": None,
                    "first_time_s": 0.0,
                    "last_time_s": 1.0,
                    "duration_s": 1.0,
                    "observed_samples": 3,
                    "gap_interrupted": False,
                    "zones_visited": ["@zone"],
                    "gates_crossed": ["-gate"],
                }
            ],
        },
        kind="job",
        artifact="fixture-job",
    )
    assert "'+cmd" in text
    assert "'@zone" in text
    assert "'-gate" in text


def test_adversarial_bidirectional_directionality_and_same_timestamp_gates() -> None:
    """Reject ambiguous same-timestamp crossings and contradicted loop-arounds while accepting valid bidirectional order."""
    # 1. Shape list ordered Exit BEFORE Entry; spatial intersection fractions still establish order independently.
    entry = Shape(id=uuid4(), name="Entry", kind="line", points=[(0.25, 0.2), (0.25, 0.8)])
    mid = Shape(id=uuid4(), name="Midpoint", kind="line", points=[(0.50, 0.2), (0.50, 0.8)])
    exit_gate = Shape(id=uuid4(), name="Exit", kind="line", points=[(0.75, 0.2), (0.75, 0.8)])
    shapes_reversed = [exit_gate, mid, entry]
    gates = PassageGateChange(expected_revision=1, entry_ids=[entry.id], midpoint_ids=[mid.id], exit_ids=[exit_gate.id])

    obs_step = [
        PassageObservation(
            ordinal=1, epoch=0, seconds=0.0, media_us=0, step=1, max_gap=0.8,
            points={
                1: (0.15, 0.50),  # Forward 1-step jump: Entry -> Mid -> Exit at t=0.4 (s: 0.14, 0.50, 0.86)
                2: (0.85, 0.50),  # Reverse 1-step jump: Exit -> Mid -> Entry at t=0.4 (s: 0.14, 0.50, 0.86)
                3: (0.70, 0.50),  # Loop-around outside lines: crosses Exit Eastward (+x), loops above, crosses Entry Eastward (+x)
                4: (0.85, 0.50),  # Reverse partial: crosses Exit -> Mid only
            },
            valid=True,
        ),
        PassageObservation(
            ordinal=2, epoch=0, seconds=0.4, media_us=400_000, step=1, max_gap=0.8,
            points={
                1: (0.85, 0.50),
                2: (0.15, 0.50),
                3: (0.85, 0.50),  # Crosses Exit outward ("B → A")
                4: (0.65, 0.50),  # Crosses Exit ("A → B")
            },
            valid=True,
        ),
        PassageObservation(
            ordinal=3, epoch=0, seconds=0.8, media_us=800_000, step=1, max_gap=0.8,
            points={
                3: (0.15, 0.05),  # Loops above y=0.2..0.8 lines cleanly without crossing Midpoint!
                4: (0.45, 0.50),  # Crosses Midpoint ("A → B") then ends -> reverse partial
            },
            valid=True,
        ),
        PassageObservation(
            ordinal=4, epoch=0, seconds=1.2, media_us=1_200_000, step=1, max_gap=0.8,
            points={3: (0.15, 0.50)},
            valid=True,
        ),
        PassageObservation(
            ordinal=5, epoch=0, seconds=1.6, media_us=1_600_000, step=1, max_gap=0.8,
            points={3: (0.35, 0.50)},  # Crosses Entry inward ("B → A"): contradicts Exit->Entry corridor direction
            valid=True,
        ),
    ]
    r1 = evaluate_passage_intelligence(shapes=shapes_reversed, gates=gates, frames=obs_step, revision=1, clock="media_pts")
    tracks1 = {row["track_id"]: row for row in r1["tracks"]}
    assert tracks1[1]["trip_status"] == "complete" and tracks1[1]["trip_direction"] == "forward"
    assert tracks1[2]["trip_status"] == "complete" and tracks1[2]["trip_direction"] == "reverse"
    assert tracks1[3]["trip_status"] == "ambiguous"
    assert tracks1[4]["trip_status"] == "partial"

    # 2. Same-timestamp tie on X-intersecting diagonal lines (exact same intersection point s=0.5 -> ambiguous!)
    diag_entry = Shape(id=uuid4(), name="Diag Entry", kind="line", points=[(0.2, 0.2), (0.8, 0.8)])
    diag_exit = Shape(id=uuid4(), name="Diag Exit", kind="line", points=[(0.2, 0.8), (0.8, 0.2)])
    diag_gates = PassageGateChange(expected_revision=1, entry_ids=[diag_entry.id], midpoint_ids=[], exit_ids=[diag_exit.id])
    obs_x = [
        PassageObservation(ordinal=1, epoch=0, seconds=0.0, media_us=0, step=1, max_gap=0.8, points={10: (0.1, 0.5)}, valid=True),
        PassageObservation(ordinal=2, epoch=0, seconds=0.4, media_us=400_000, step=1, max_gap=0.8, points={10: (0.9, 0.5)}, valid=True),
    ]
    rx = evaluate_passage_intelligence(shapes=[diag_entry, diag_exit], gates=diag_gates, frames=obs_x, revision=1, clock="media_pts")
    assert rx["tracks"][0]["trip_status"] == "ambiguous"
    assert rx["summary"]["complete_trips"] == 0

    # 3. Same-timestamp overlapping zones (Entry Zone + Exit Zone entered on exact same frame -> ambiguous!)
    z_entry = Shape(id=uuid4(), name="Zone Entry", kind="zone", points=[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)])
    z_exit = Shape(id=uuid4(), name="Zone Exit", kind="zone", points=[(0.3, 0.3), (0.7, 0.3), (0.7, 0.7), (0.3, 0.7)])
    z_gates = PassageGateChange(expected_revision=1, entry_ids=[z_entry.id], midpoint_ids=[], exit_ids=[z_exit.id])
    obs_zone_tie = [
        PassageObservation(ordinal=1, epoch=0, seconds=0.0, media_us=0, step=1, max_gap=0.8, points={11: (0.1, 0.5)}, valid=True),
        PassageObservation(ordinal=2, epoch=0, seconds=0.4, media_us=400_000, step=1, max_gap=0.8, points={11: (0.5, 0.5)}, valid=True),
    ]
    rz = evaluate_passage_intelligence(shapes=[z_entry, z_exit], gates=z_gates, frames=obs_zone_tie, revision=1, clock="media_pts")
    assert rz["tracks"][0]["trip_status"] == "ambiguous"
    assert rz["summary"]["complete_trips"] == 0


def test_downsampled_series_preserves_time_bucket_semantics_and_discontinuities() -> None:
    """Oversized series downsample into honest time buckets without forging single-frame identity or hiding gaps."""
    from crowdflow_dna.api.passage_intelligence import MAX_JSON_SERIES

    midpoint = Shape(id=uuid4(), name="Corridor Midpoint", kind="line", points=[(0.5, 0.2), (0.5, 0.8)])
    total_frames = MAX_JSON_SERIES + 300
    observations: list[PassageObservation] = []
    for idx in range(total_frames):
        ordinal = idx + 1
        epoch = 0 if idx < 900 else 1
        # Time jump at idx=900 marks epoch discontinuity
        stamp = round(idx * 0.2 + (5.0 if idx >= 900 else 0.0), 4)
        valid = not (600 <= idx <= 602)
        # Alternating track crossings and occupancy spikes (2 tracks normally, 5 on idx % 10 == 0)
        x_pos = 0.7 if (idx % 20) < 10 else 0.3
        pts: dict[int, tuple[float, float]] = {1: (x_pos, 0.5), 2: (0.2, 0.5)}
        if idx % 10 == 0:
            pts |= {3: (0.2, 0.4), 4: (0.2, 0.6), 5: (0.2, 0.7)}
        observations.append(
            PassageObservation(
                ordinal=ordinal,
                epoch=epoch,
                seconds=stamp,
                media_us=round(stamp * 1_000_000),
                step=1,
                max_gap=0.35,
                points=pts if valid else {},
                valid=valid,
            )
        )

    report = evaluate_passage_intelligence(shapes=[midpoint], gates=None, frames=observations, revision=1, clock="media_pts")
    summary = report["summary"]
    series = report["series"]

    assert summary["series_downsampled"] is True
    assert summary["total_series_observations"] == total_frames
    assert summary["media_seek_supported"] is True
    assert len(series) <= MAX_JSON_SERIES
    assert any(not pt["valid"] for pt in series)
    assert any(pt["valid"] and pt["epoch"] == 1 and not pt["contiguous"] for pt in series)

    # Conservation of passage counts and time-bucket honesty
    assert sum(int(pt["midpoint_passages"]) for pt in series) == summary["total_midpoint_passages"]
    assert sum(int(pt["a_to_b"]) for pt in series) == summary["forward_passages"]
    assert sum(int(pt["b_to_a"]) for pt in series) == summary["reverse_passages"]
    assert series[-1]["cumulative_passages"] == summary["total_midpoint_passages"]

    agg_valid = [pt for pt in series if pt.get("aggregated") and pt["valid"]]
    assert agg_valid, "Expected aggregated valid buckets"
    for pt in agg_valid:
        assert pt["ordinal"] is None
        assert pt["media_us"] is None
        assert pt["bucket_start_s"] <= pt["seconds"] <= pt["bucket_end_s"]
        assert pt["bucket_start_ordinal"] <= pt["bucket_end_ordinal"]
        assert pt["sample_count"] >= pt["valid_sample_count"] >= 1
        assert pt["min_occupancy"] <= pt["mean_occupancy"] <= pt["peak_occupancy"]
        assert pt["occupancy"] == pt["mean_occupancy"]
