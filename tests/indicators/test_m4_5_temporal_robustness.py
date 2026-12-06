"""M4.5 controlled temporal robustness and alert stability stress tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from crowdflow_dna.indicators.engine import IndicatorEngine
from crowdflow_dna.indicators.schemas import IndicatorState
from crowdflow_dna.measurement.engine import MeasurementEngine
from crowdflow_dna.measurement.region import PolygonRegion
from crowdflow_dna.measurement.schemas import MeasurementStatus


@dataclass
class _StubTrack:
    track_id: int
    bbox: Tuple[float, float, float, float]
    velocity: Tuple[float, float]


def test_missing_frame_burst_resets_stale_alert_and_recovers() -> None:
    """Verify burst frame dropouts emit INSUFFICIENT_DATA, clear stale CRITICAL state, and recover."""
    reg = PolygonRegion("r1", "Zone", [(0, 0), (100, 0), (100, 100), (0, 100)])
    me = MeasurementEngine(fps=10.0, image_width=100, image_height=100, regions=[reg], window_duration_s=0.5)
    ie = IndicatorEngine()

    # Create high occupancy -> coverage = 0.80 -> drive IND_OCCUPANCY to CRITICAL (needs 3 frames)
    dense_tracks = [_StubTrack(1, (0.0, 0.0, 80.0, 100.0), (1.0, 0.0))]
    dense_dets = [(0.0, 0.0, 80.0, 100.0, 0.9, 0)]

    last_states = {}
    for f in range(1, 5):
        cm, rm, dm, _, wa = me.process_frame(f, dense_dets, dense_tracks, timestamp_s=f * 0.1)
        res = ie.evaluate_frame(cm, rm, dm, wa)
        last_states = {r.indicator_id: r.state for r in res}
    assert last_states["IND_OCCUPANCY"] == IndicatorState.CRITICAL

    # Inject 4-frame burst dropout (is_missing_frame=True)
    for f in range(5, 9):
        cm, rm, dm, _, wa = me.process_frame(f, [], [], timestamp_s=f * 0.1, is_missing_frame=True)
        res = ie.evaluate_frame(cm, rm, dm, wa)
        states = {r.indicator_id: r.state for r in res}
        assert states["IND_OCCUPANCY"] == IndicatorState.INSUFFICIENT_DATA

    # Feed resumes with normal occupancy (coverage = 0.10): must NOT carry over CRITICAL!
    normal_tracks = [_StubTrack(1, (0.0, 0.0, 20.0, 50.0), (2.0, 0.0))]
    normal_dets = [(0.0, 0.0, 20.0, 50.0, 0.9, 0)]
    cm, rm, dm, _, wa = me.process_frame(9, normal_dets, normal_tracks, timestamp_s=0.9)
    res = ie.evaluate_frame(cm, rm, dm, wa)
    occ = next(r for r in res if r.indicator_id == "IND_OCCUPANCY")
    assert occ.state == IndicatorState.NORMAL


def test_short_lived_spike_suppressed_by_persistence() -> None:
    """Verify transient 2-frame occupancy spikes never trigger HIGH or CRITICAL alerts."""
    reg = PolygonRegion("r1", "Zone", [(0, 0), (100, 0), (100, 100), (0, 100)])
    me = MeasurementEngine(fps=10.0, image_width=100, image_height=100, regions=[reg], window_duration_s=0.5)
    ie = IndicatorEngine()

    for f in range(1, 10):
        # Transient spike only on frames 4 and 5
        is_spike = f in (4, 5)
        bbox = (0.0, 0.0, 80.0, 100.0) if is_spike else (0.0, 0.0, 20.0, 50.0)
        cm, rm, dm, _, wa = me.process_frame(
            f, [(*bbox, 0.9, 0)], [_StubTrack(1, bbox, (2.0, 0.0))], timestamp_s=f * 0.1
        )
        res = ie.evaluate_frame(cm, rm, dm, wa)
        occ = next(r for r in res if r.indicator_id == "IND_OCCUPANCY")
        assert occ.state in (IndicatorState.NORMAL, IndicatorState.ELEVATED)


def test_fps_velocity_scaling_consistent_across_framerates() -> None:
    """A pedestrian walking 30 px/s must not be marked stagnant at 25 FPS (1.2 px/frame)."""
    reg = PolygonRegion("r1", "Corridor", [(0, 0), (500, 0), (500, 500), (0, 500)])

    # 25 FPS -> 1.2 px/frame * 25 fps = 30.0 px/s (NOT stagnant!)
    me_25 = MeasurementEngine(fps=25.0, image_width=500, image_height=500, regions=[reg])
    _, rm_25, _, _, _ = me_25.process_frame(
        1,
        [(100.0, 100.0, 140.0, 200.0, 0.9, 0)],
        [_StubTrack(1, (100.0, 100.0, 140.0, 200.0), (1.2, 0.0))],
    )
    assert rm_25["r1"].status == MeasurementStatus.VALID
    assert rm_25["r1"].mean_speed_px_s == 30.0
    assert rm_25["r1"].stagnant_ratio == 0.0
