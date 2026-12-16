"""M9.8F regression suite for revision-aware live-to-archive parity, extreme-gap charts, and cache invalidation."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID, uuid4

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
)
from crowdflow_dna.api.routes import live
from crowdflow_dna.api.security import security_store
from crowdflow_dna.live.schemas import SessionConfig
from crowdflow_dna.live.sources import Source
from crowdflow_dna.live.session import LiveSession

_PASSWORD = "fixture-only-password-000"


@pytest.fixture
def secured_live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Spin up an isolated authenticated app for live/archive integration tests."""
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


def test_extreme_gap_chart_aggregation_preserves_unsupported_intervals() -> None:
    """Extreme fragmentation (> MAX_JSON_SERIES runs) never merges unsupported gaps into continuous buckets."""
    line = Shape(id=uuid4(), name="Midline", kind="line", points=[(0.5, 0.0), (0.5, 1.0)])
    gates = PassageGateChange(expected_revision=1, entry_ids=[], midpoint_ids=[line.id], exit_ids=[])
    acc = PassageAccumulator(shapes=[line], gates=gates, revision=1, clock="source")

    ordinal = 1
    seconds = 0.0
    epoch = 1
    expected_valid = 0
    expected_crossings = 0
    total_rows = 3000  # 1,500+ alternating runs (> MAX_JSON_SERIES=1200)

    for idx in range(total_rows):
        if idx % 3 == 2:
            # Explicit unsupported gap frame
            acc.observe_frame(
                PassageObservation(
                    ordinal=ordinal, epoch=epoch, seconds=seconds, media_us=None,
                    step=1, max_gap=0.5, points={}, valid=False,
                )
            )
        else:
            if idx % 9 == 0 and idx > 0:
                epoch += 1
            x = 0.4 if (idx % 2 == 0) else 0.6
            if idx % 3 == 1 and idx > 0:
                # Cross midline when moving from idx-1 (valid) -> idx (valid) within same epoch
                if epoch == (1 + (idx - 1) // 9 if idx - 1 > 0 else 1):
                    prev_x = 0.4 if ((idx - 1) % 2 == 0) else 0.6
                    if prev_x != x:
                        expected_crossings += 1
            expected_valid += 1
            acc.observe_frame(
                PassageObservation(
                    ordinal=ordinal, epoch=epoch, seconds=seconds, media_us=None,
                    step=1, max_gap=0.5, points={1: (x, 0.5)}, valid=True,
                )
            )
        ordinal += 1
        seconds += 0.1

    acc.close_active(interrupted=False)
    snap = acc.snapshot(include_active=False)
    series = snap["series"]

    assert snap["summary"]["series_downsampled"] is True
    assert len(series) <= MAX_JSON_SERIES
    assert sum(pt.get("sample_count", 1) for pt in series) == total_rows
    assert sum(pt.get("valid_sample_count", 1 if pt["valid"] else 0) for pt in series) == expected_valid
    assert sum(pt["midpoint_passages"] for pt in series) == snap["summary"]["total_midpoint_passages"]

    for i, pt in enumerate(series):
        if pt["valid"]:
            assert pt.get("valid_sample_count") == pt.get("sample_count")
            assert pt["occupancy"] is not None
        else:
            assert pt.get("valid_sample_count") == 0
            assert pt["occupancy"] is None
            assert pt["midpoint_passages"] == 0
        # Never claim continuous transitions immediately after an invalid bucket
        if i > 0 and not series[i - 1]["valid"] and pt["valid"]:
            assert pt["contiguous"] is False
        # Homogeneous buckets must actually span only one epoch and one revision pair
        if pt.get("homogeneous", True) and pt["valid"]:
            assert len(pt.get("epochs", [pt["epoch"]])) <= 1
            assert len(pt.get("geometry_revisions", [])) <= 1
            assert len(pt.get("gate_revisions", [])) <= 1

    # Pathological mixed-epoch + mixed-revision fragmentation (> 1,200 alternating epoch/revision changes)
    # Must never stamp a single epoch/revision or claim homogeneous=True or contiguous=True on mixed buckets
    acc_mixed = PassageAccumulator(shapes=[line], gates=gates, revision=2, clock="source")
    for idx in range(1800):
        acc_mixed.observe_frame(
            PassageObservation(
                ordinal=idx + 1,
                epoch=idx + 1,  # new epoch every single observation (> MAX_JSON_SERIES=1200)
                seconds=idx * 0.2,
                media_us=None,
                step=1,
                max_gap=0.5,
                points={1: (0.4 if idx % 2 == 0 else 0.6, 0.5)},
                valid=True,
                geometry_revision=1 if idx < 900 else 2,
                gate_revision=1 if idx < 1350 else 2,
            )
        )
    acc_mixed.close_active(interrupted=False)
    mixed_series = acc_mixed.snapshot(include_active=False)["series"]
    assert len(mixed_series) <= MAX_JSON_SERIES
    mixed_epoch_buckets = [pt for pt in mixed_series if len(pt.get("epochs", [])) > 1]
    assert mixed_epoch_buckets, "Pathological compression should produce mixed-epoch buckets rather than silently overflowing"
    for pt in mixed_epoch_buckets:
        assert pt["homogeneous"] is False
        assert pt["mixed_epochs"] is True
        assert pt["epoch"] is None
        assert pt["contiguous"] is False
    mixed_rev_buckets = [pt for pt in mixed_series if len(pt.get("geometry_revisions", [])) > 1 or len(pt.get("gate_revisions", [])) > 1]
    for pt in mixed_rev_buckets:
        assert pt["homogeneous"] is False
        assert pt["mixed_revisions"] is True
        assert pt["contiguous"] is False
        if len(pt.get("geometry_revisions", [])) > 1:
            assert pt["geometry_revision"] is None
        if len(pt.get("gate_revisions", [])) > 1:
            assert pt["gate_revision"] is None


def test_full_revision_aware_live_to_archive_parity_multiple_cutovers(
    secured_live: TestClient, tmp_path: Path,
) -> None:
    """Multiple live geometry and gate cutovers match their exact archived windows and support post-stop edits."""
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

    def make_shapes(mid_x: float) -> list[Shape]:
        return [
            Shape(id=uuid4(), name="Entry", kind="line", points=[(0.2, 0.0), (0.2, 1.0)]),
            Shape(id=uuid4(), name="Midpoint", kind="line", points=[(mid_x, 0.0), (mid_x, 1.0)]),
            Shape(id=uuid4(), name="Exit", kind="line", points=[(0.8, 0.0), (0.8, 1.0)]),
        ]

    recorded_rows: list[dict[str, object]] = []

    def emit(frame_idx: int, x_px: int, tid: int, ts_s: float) -> None:
        now_clock[0] += 0.6
        res = session.operational_analysis.observe(
            frame=frame_idx, ordinal=(frame_idx - 1) * 3 + 1, epoch=1, time=ts_s, step=3, fps=25.0,
            tracks=[{"track_id": tid, "x": x_px, "y": 50, "w": 0, "h": 20, "conf": 0.9}],
            width=100, height=100, valid=True,
        )
        geo_rev, gate_rev = res if isinstance(res, tuple) else (None, None)
        recorded_rows.append(
            {
                "observation": frame_idx,
                "source_frame_index": (frame_idx - 1) * 3 + 1,
                "epoch": 1,
                "timestamp_s": ts_s,
                "captured_at": 1000.0 + ts_s,
                "valid": True,
                "geometry_revision": geo_rev,
                "gate_revision": gate_rev,
                "tracks": [{"frame": (frame_idx - 1) * 3 + 1, "track_id": tid, "x": x_px, "y": 50, "w": 0, "h": 20, "conf": 0.9}],
            }
        )

    # Phase 1: Geometry rev 1, Gate rev 1 -> forward complete trip (track 10)
    s1 = make_shapes(0.50)
    g1 = secured_live.put(
        f"/api/operations/live/{session.id}/geometry",
        headers=auth,
        json={"expected_revision": None, "shapes": [s.model_dump(mode="json") for s in s1]},
    ).json()["revision"]
    secured_live.put(
        f"/api/operations/live/{session.id}/passage-gates",
        headers=auth,
        json={"expected_revision": g1, "entry_ids": [str(s1[0].id)], "midpoint_ids": [str(s1[1].id)], "exit_ids": [str(s1[2].id)]},
    ).raise_for_status()
    for i, x_px in enumerate((10, 30, 60, 90), start=1):
        emit(i, x_px, 10, i * 0.12)
    live_rev1 = secured_live.get(f"/api/operations/live/{session.id}/passage").json()
    assert live_rev1["summary"]["revision"] == 1
    assert live_rev1["summary"]["forward_complete_trips"] == 1

    # Phase 2: Mid-stream cutover -> Geometry rev 2, Gate rev 1 -> partial track 20 (crosses midpoint only)
    s2 = make_shapes(0.45)
    g2 = secured_live.put(
        f"/api/operations/live/{session.id}/geometry",
        headers=auth,
        json={"expected_revision": g1, "shapes": [s.model_dump(mode="json") for s in s2]},
    ).json()["revision"]
    secured_live.put(
        f"/api/operations/live/{session.id}/passage-gates",
        headers=auth,
        json={"expected_revision": g2, "entry_ids": [str(s2[0].id)], "midpoint_ids": [str(s2[1].id)], "exit_ids": [str(s2[2].id)]},
    ).raise_for_status()
    for i, x_px in enumerate((30, 60, 70), start=5):
        emit(i, x_px, 20, i * 0.12)
    live_rev2_g1 = secured_live.get(f"/api/operations/live/{session.id}/passage").json()
    assert live_rev2_g1["summary"]["revision"] == 2
    assert live_rev2_g1["summary"]["gate_revision"] == 1
    assert live_rev2_g1["summary"]["complete_trips"] == 0
    assert live_rev2_g1["summary"]["total_midpoint_passages"] == 1

    # Phase 3: Mid-stream cutover -> Gate rev 2 (reversed entry/exit) on Geometry rev 2 -> forward trip under rev 2 gate 2 (track 30 going 90->70->30->10)
    secured_live.put(
        f"/api/operations/live/{session.id}/passage-gates",
        headers=auth,
        json={
            "expected_revision": g2,
            "expected_gate_revision": 1,
            "entry_ids": [str(s2[2].id)],
            "midpoint_ids": [str(s2[1].id)],
            "exit_ids": [str(s2[0].id)],
        },
    ).raise_for_status()
    for i, x_px in enumerate((90, 70, 30, 10), start=8):
        emit(i, x_px, 30, i * 0.12)
    live_final = secured_live.get(f"/api/operations/live/{session.id}/passage").json()
    assert live_final["summary"]["revision"] == 2
    assert live_final["summary"]["gate_revision"] == 2
    assert live_final["summary"]["forward_complete_trips"] == 1
    assert live_final["summary"]["analyzed_observations"] == 4

    # Transition to stopped on-disk archive with all 11 rows recorded
    session._state = "stopped"
    session.recording_root.mkdir(parents=True, exist_ok=True)
    (session.recording_root / "observations.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recorded_rows) + "\n", encoding="utf-8",
    )
    (session.recording_root / "session.json").write_text(
        json.dumps(
            {
                "id": session.id,
                "state": "stopped",
                "created_at": session.created_at,
                "source": source.public(),
                "config": settings.model_dump(mode="json"),
                "metadata": {"width": 100, "height": 100, "source_fps": 25.0, "timestamp_origin": "nominal_file_grid"},
                "metrics": {"analyzed_frames": len(recorded_rows)},
                "recording": {"enabled": True, "exports_ready": True, "dropped": 0},
            }
        ),
        encoding="utf-8",
    )

    # Default archive view matches final live window (rev 2, gate 2) exactly
    arch_default = secured_live.get(f"/api/operations/live/{session.id}/passage").json()
    assert arch_default["summary"]["revision"] == 2
    assert arch_default["summary"]["gate_revision"] == 2
    assert arch_default["summary"]["forward_complete_trips"] == live_final["summary"]["forward_complete_trips"]
    assert arch_default["summary"]["analyzed_observations"] == live_final["summary"]["analyzed_observations"]
    assert [t["track_id"] for t in arch_default["tracks"]] == [30]

    # Historical revision + gate windows reproduce each earlier cutover cleanly and are marked historical
    arch_rev1 = secured_live.get(f"/api/operations/live/{session.id}/passage?revision=1&gate_revision=1").json()
    assert arch_rev1["summary"]["forward_complete_trips"] == 1
    assert arch_rev1["summary"]["analyzed_observations"] == 4
    assert arch_rev1["summary"]["total_recording_observations"] == 11
    assert arch_rev1["summary"]["evaluation_mode"] == "historical_window"
    assert arch_rev1["summary"]["retrospective"] is False
    assert [t["track_id"] for t in arch_rev1["tracks"]] == [10]

    arch_rev2_g1 = secured_live.get(f"/api/operations/live/{session.id}/passage?revision=2&gate_revision=1").json()
    assert arch_rev2_g1["summary"]["complete_trips"] == 0
    assert arch_rev2_g1["summary"]["total_midpoint_passages"] == 1
    assert arch_rev2_g1["summary"]["analyzed_observations"] == 3
    assert arch_rev2_g1["summary"]["total_recording_observations"] == 11
    assert arch_rev2_g1["summary"]["evaluation_mode"] == "historical_window"
    assert [t["track_id"] for t in arch_rev2_g1["tracks"]] == [20]

    # Explicit retrospective mode evaluates all 11 observations under historical revision 1 & gate 1
    retro_rev1 = secured_live.get(f"/api/operations/live/{session.id}/passage?revision=1&gate_revision=1&retrospective=true").json()
    assert retro_rev1["summary"]["evaluation_mode"] == "retrospective"
    assert retro_rev1["summary"]["retrospective"] is True
    assert retro_rev1["summary"]["analyzed_observations"] == 11
    assert retro_rev1["summary"]["total_recording_observations"] == 11

    # Spatial archive frames preserve per-frame live geometry_revision and gate_revision tags
    from crowdflow_dna.api.spatial_archive import MediaIndex, recording_frames
    from crowdflow_dna.spatial.schemas import ImageSize

    media = MediaIndex(
        ImageSize(width=100, height=100),
        tuple(i * 120_000 for i in range(len(recorded_rows))),
        tuple(range(1, len(recorded_rows) + 1)),
    )
    _, frames_iter = recording_frames(UUID(session.id), media, session.recording_root, 0, 10_000_000)
    frames = list(frames_iter)
    assert [f["observation"]["geometry_revision"] for f in frames[:4]] == [1, 1, 1, 1]
    assert [f["observation"]["geometry_revision"] for f in frames[4:7]] == [2, 2, 2]
    assert [f["observation"]["gate_revision"] for f in frames[:7]] == [1] * 7
    assert [f["observation"]["gate_revision"] for f in frames[7:11]] == [2] * 4

    # History snapshot exposes all immutable geometry revisions and gate revisions
    hist = secured_live.get(f"/api/operations/live/{session.id}?history=true").json()
    assert [r["revision"] for r in hist["revisions"]] == [1, 2]
    assert [(g["revision"], g["gate_revision"]) for g in hist["gate_revisions"]] == [(1, 1), (2, 1), (2, 2)]

    # Post-stop retrospective geometry revision evaluates across the full recording while
    # preserving earlier historical live cutover windows via ?revision=1&gate_revision=1.
    s3 = Shape(id=uuid4(), name="Post Stop Zone", kind="zone", points=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    r_post = secured_live.put(
        f"/api/operations/live/{session.id}/geometry",
        headers=auth,
        json={"expected_revision": 2, "scale_m_per_px": 1.0, "shapes": [s3.model_dump(mode="json")]},
    )
    r_post.raise_for_status()
    retrospective = secured_live.get(f"/api/operations/live/{session.id}/passage?revision=3").json()
    assert retrospective["summary"]["revision"] == 3
    assert retrospective["summary"]["evaluation_mode"] == "retrospective"
    assert retrospective["summary"]["retrospective"] is True
    assert retrospective["summary"]["analyzed_observations"] == 11
    csv_retro = secured_live.get(f"/api/operations/live/{session.id}/passage.csv?revision=3").text
    assert "# evaluation_mode=retrospective" in csv_retro
    assert "# retrospective=True" in csv_retro
    arch_rev1_still = secured_live.get(f"/api/operations/live/{session.id}/passage?revision=1&gate_revision=1").json()
    assert arch_rev1_still["summary"]["analyzed_observations"] == 4
    assert arch_rev1_still["summary"]["evaluation_mode"] == "historical_window"


def test_cache_invalidation_on_recording_deletion(
    secured_live: TestClient, tmp_path: Path,
) -> None:
    """Deleting a live recording invalidates cached passage entries immediately."""
    from crowdflow_dna.api.routes.operations import _passage_cache

    _passage_cache.clear()
    store = security_store()
    source = Source("sample.mp4", "replay", str(tmp_path / "sample.mp4"))
    settings = SessionConfig(source_id="sample.mp4", interval=3, recording=True)
    session = LiveSession(settings, source, tmp_path / "recordings")
    store.claim("live", session.id, "operator-a")
    session._state = "stopped"
    session.recording_root.mkdir(parents=True, exist_ok=True)
    row = {
        "observation": 1, "source_frame_index": 1, "epoch": 1, "timestamp_s": 0.1,
        "valid": True, "tracks": [{"track_id": 1, "x": 50, "y": 50, "w": 0, "h": 10, "conf": 0.9}],
    }
    (session.recording_root / "observations.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (session.recording_root / "session.json").write_text(
        json.dumps(
            {
                "id": session.id, "state": "stopped", "created_at": session.created_at,
                "source": source.public(), "config": settings.model_dump(mode="json"),
                "metadata": {"width": 100, "height": 100, "source_fps": 25.0, "timestamp_origin": "nominal_file_grid"},
                "metrics": {"analyzed_frames": 1}, "recording": {"enabled": True, "exports_ready": True, "dropped": 0},
            }
        ),
        encoding="utf-8",
    )

    auth = _login(secured_live, "operator-a")
    res = secured_live.get(f"/api/operations/live/{session.id}/passage")
    assert res.status_code == 200
    assert any(k[0] == "live" and k[1] == session.id for k in _passage_cache)

    deleted = secured_live.delete(f"/api/live/sessions/{session.id}/recording", headers=auth)
    assert deleted.status_code == 204
    assert not any(k[0] == "live" and k[1] == session.id for k in _passage_cache)


def test_job_purge_invalidates_caches_and_enforces_passage_ownership(
    secured_live: TestClient, tmp_path: Path,
) -> None:
    """Purging an offline job clears passage/media caches; cross-user passage requests return 404/401."""
    import time
    from crowdflow_dna.api.jobs.manager import get_job_manager
    from crowdflow_dna.api.routes.operations import _passage_cache
    from crowdflow_dna.api.schemas.inference import (
        InferenceResultDTO,
        JobStatusEnum,
        TimelineEntryDTO,
        VideoMetadataDTO,
    )

    _passage_cache.clear()
    store = security_store()
    auth_a = _login(secured_live, "operator-a")

    results_dir = tmp_path / "jobs"
    results_dir.mkdir(parents=True, exist_ok=True)
    clip = results_dir / "sample.mp4"
    clip.touch()

    mgr = get_job_manager()
    job_resp = mgr.submit_job(
        video_path=str(clip),
        owner="operator-a",
        task_fn=lambda *_, **__: InferenceResultDTO(
            timeline=[TimelineEntryDTO(frame_index=0, source_frame_index=1, timestamp_s=0.0)],
            metadata=VideoMetadataDTO(width=100, height=100, fps=25, frame_count=1, duration_seconds=0.1, sample_rate=1),
        ),
    )
    for _ in range(40):
        cur = mgr.get_job(job_resp.job_id)
        if cur is not None and cur.status == JobStatusEnum.COMPLETED:
            break
        time.sleep(0.05)
    job_id = job_resp.job_id
    store.claim("job", job_id, "operator-a")

    # Owner populates passage cache
    ok = secured_live.get(f"/api/operations/job/{job_id}/passage")
    assert ok.status_code == 200
    assert any(k[0] == "job" and k[1] == job_id for k in _passage_cache)

    # Different operator cannot read owner's passage/CSV/gates -> 404
    auth_b = _login(secured_live, "operator-b")
    assert secured_live.get(f"/api/operations/job/{job_id}/passage").status_code == 404
    assert secured_live.get(f"/api/operations/job/{job_id}/passage.csv").status_code == 404
    assert secured_live.get(f"/api/operations/job/{job_id}/passage-gates").status_code == 404
    assert secured_live.put(f"/api/operations/job/{job_id}/passage-gates", headers=auth_b, json={}).status_code == 404

    # Unauthenticated client rejected -> 401
    secured_live.cookies.clear()
    assert secured_live.get(f"/api/operations/job/{job_id}/passage").status_code == 401

    # Owner purges job -> passage cache invalidated cleanly
    auth_a = _login(secured_live, "operator-a")
    purged = secured_live.delete(f"/jobs/{job_id}/purge", headers=auth_a)
    assert purged.status_code == 200
    assert not any(k[0] == "job" and k[1] == job_id for k in _passage_cache)
