"""Regressions for the M9.7E research admission, scheduling and scoring."""

import json
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from typing import Any

import pytest

from scripts.benchmark_m97e_pair import scan_coverage
from scripts.m97e_live_lab import FifoGpu, PairAdmission, installed_lab
from scripts.score_m97e_live import align_source_frames, source_rows


def test_admission_limits_and_offline_exclusion() -> None:
    """Refuse a third stream and retain exclusion until the last release."""
    gate = PairAdmission(lambda slots: slots <= 2)
    assert gate.acquire_live()
    assert gate.acquire_live()
    assert not gate.acquire_live()
    gate.release_live()
    assert not gate.acquire_offline()
    gate.release_live()
    with gate.offline():
        assert not gate.acquire_live()
    assert gate.acquire_live()
    gate.release_live()
    assert not gate.live_active()


def test_denied_headroom_does_not_reserve_a_slot() -> None:
    """Reject capacity before mutating the admission state."""
    gate = PairAdmission(lambda slots: slots == 1)
    assert gate.acquire_live()
    assert not gate.acquire_live()
    gate.release_live()
    assert not gate.live_active()
    with pytest.raises(RuntimeError, match="Unbalanced"):
        gate.release_live()


def test_lab_restores_default_after_exception() -> None:
    """Restore product admission even if the research harness fails."""
    from crowdflow_dna.live import admission, session
    from crowdflow_dna.pipeline import CrowdFlowPipeline

    original_admission = admission.inference_admission
    original_process = CrowdFlowPipeline._process_frame
    with pytest.raises(ValueError, match="fixture failed"), installed_lab() as (gate, _):
        assert session.inference_admission is gate
        raise ValueError("fixture failed")
    assert session.inference_admission is original_admission
    assert CrowdFlowPipeline._process_frame is original_process


def test_scheduler_bounds_waiters_and_releases_after_failure() -> None:
    """Grant the waiting stream its turn even after an active worker fails."""
    scheduler = FifoGpu()
    active = Event()
    release = Event()
    order: list[str] = []

    def first() -> None:
        with pytest.raises(ValueError, match="inference failed"), scheduler.turn():
            order.append("first")
            active.set()
            assert release.wait(5)
            raise ValueError("inference failed")

    def second() -> None:
        with scheduler.turn():
            order.append("second")

    threads = [Thread(target=first), Thread(target=second)]
    threads[0].start()
    try:
        assert active.wait(5)
        threads[1].start()
        deadline = monotonic() + 5
        while not scheduler.max_waiters and monotonic() < deadline:
            sleep(.005)
        assert scheduler.max_waiters == 1
        with pytest.raises(RuntimeError, match="More than two"):
            with scheduler.turn():
                pytest.fail("third worker acquired a ticket")
    finally:
        release.set()
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=5)
    assert order == ["first", "second"]
    assert not any(thread.is_alive() for thread in threads)
    with scheduler.turn():
        assert not scheduler._waiting


def test_coverage_keeps_selection_and_overload_separate() -> None:
    """Account for a pending frame and exposure against both denominators."""
    captures = [dict(decoded=30, planned_skips=20, overwrites=3, pending_at_close=1)]
    coverage = scan_coverage(captures, observations=5, expired=1)
    assert coverage["source_coverage"] == pytest.approx(5 / 30)
    assert coverage["eligible_coverage"] == .5
    assert coverage["unaccounted"] == 0


def row(frame: int, pts: float | None, box_x: int = 0) -> dict[str, Any]:
    """Create a pared-down telemetry row."""
    return {
        "source_frame_index": frame, "epoch": 1,
        "raw_detections": [[box_x, 0, 2, 2, .9, 0]],
        "measurement": {"valid": True, "source_frame_index": frame,
                        "source_timestamp_s": pts, "tracks": [{"frame": frame}]},
    }


def test_alignment_rejects_equal_ordinals_with_pts_or_box_mismatch() -> None:
    """Certify only shared ordinals with matching timestamp and detections."""
    fixed = {1: row(1, 0.), 4: row(4, .12), 7: row(7, .24), 10: row(10, .36)}
    candidate = {1: row(1, 0.), 4: row(4, .16), 7: row(7, .24, 1), 13: row(13, .48)}
    assert align_source_frames(fixed, candidate) == ({1}, {4, 7})


def test_alignment_requires_verified_media_when_telemetry_pts_is_missing() -> None:
    """Verify the source selection without inventing observation timestamps."""
    fixed = {1: row(1, 0.), 4: row(4, .12)}
    candidate = {1: row(1, None), 4: row(4, .14)}
    assert align_source_frames(fixed, candidate) == (set(), {1, 4})
    assert align_source_frames(fixed, candidate, {1: 0., 4: .12}) == ({1}, {4})
    assert candidate[1]["measurement"]["source_timestamp_s"] is None


def test_source_rows_reject_duplicate_source_ordinal(tmp_path: Path) -> None:
    """Fail closed when an input conflates more than one source pass."""
    path = tmp_path / "source.jsonl"
    line = json.dumps(row(1, 0.))
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="frame 1"):
        source_rows(path)
