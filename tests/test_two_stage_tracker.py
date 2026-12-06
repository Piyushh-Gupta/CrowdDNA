"""Unit tests for TwoStageByteTracker (crowdflow_dna/tracking/tracker.py).

Verifies the production two-stage Kalman BYTETracker implementation against
the TrackItem contract, occlusion recovery, and multi-frame continuity.
"""

from dataclasses import fields

import pytest

from crowdflow_dna.schemas import TrackItem
from crowdflow_dna.tracking.tracker import TwoStageByteTracker


def _box(x1: float, y1: float, x2: float, y2: float, conf: float = 0.9) -> tuple:
    return (x1, y1, x2, y2, conf, 0)


@pytest.fixture()
def tracker() -> TwoStageByteTracker:
    return TwoStageByteTracker(
        track_high_thresh=0.40,
        track_low_thresh=0.10,
        new_track_thresh=0.45,
        track_buffer=30,
        match_thresh=0.80,
        frame_rate=30,
    )


def test_empty_detections_returns_empty_list(tracker: TwoStageByteTracker) -> None:
    """Empty detection list returns empty list and does not crash."""
    result = tracker.update([])
    assert isinstance(result, list)
    assert len(result) == 0


def test_track_activation_and_continuity(tracker: TwoStageByteTracker) -> None:
    """Track becomes active by frame 2 and maintains identity continuity."""
    # Frame 1: tracklet initiated (unconfirmed in standard ByteTrack)
    tracker.update([_box(10.0, 10.0, 50.0, 100.0, 0.90)])

    # Frame 2: confirmed and active
    f2 = tracker.update([_box(12.0, 10.0, 52.0, 100.0, 0.90)])
    assert len(f2) == 1
    assert isinstance(f2[0], TrackItem)
    tid = f2[0].track_id

    # Verify TrackItem contract
    field_names = {f.name for f in fields(TrackItem)}
    assert field_names == {"track_id", "bbox", "centroid", "velocity"}

    # Frame 3: continues moving
    f3 = tracker.update([_box(14.0, 10.0, 54.0, 100.0, 0.90)])
    assert len(f3) == 1
    assert f3[0].track_id == tid
    assert f3[0].velocity[0] > 0.0  # moved in +x direction


def test_occlusion_recovery_maintains_id(tracker: TwoStageByteTracker) -> None:
    """Track lost during 1-2 frames of occlusion recovers same ID upon reappearance."""
    # Frame 1 & 2: establish confirmed track
    tracker.update([_box(100.0, 100.0, 150.0, 200.0, 0.92)])
    f2 = tracker.update([_box(102.0, 100.0, 152.0, 200.0, 0.92)])
    assert len(f2) == 1
    expected_id = f2[0].track_id

    # Frame 3: total occlusion (0 detections)
    f3 = tracker.update([])
    assert len(f3) == 0

    # Frame 4: pedestrian re-emerges near predicted location
    f4 = tracker.update([_box(106.0, 100.0, 156.0, 200.0, 0.91)])
    assert len(f4) == 1
    assert f4[0].track_id == expected_id, f"Expected ID {expected_id}, got {f4[0].track_id}"


def test_motion_aware_boundary_suppresses_exiting_not_parallel_or_entering() -> None:
    """Exiting tracks in normalized margin suppress grace; parallel/entering walkers keep grace."""
    # 1. Exiting across left margin (x1 <= margin_x, vx < 0): grace suppressed
    trk_exit = TwoStageByteTracker(
        track_high_thresh=0.30,
        track_low_thresh=0.10,
        new_track_thresh=0.30,
        occlusion_grace_frames=1,
        frame_bounds=(1920, 1080),  # margin_x = 38.4 px, margin_y = 21.6 px
    )
    trk_exit.update([_box(40.0, 300.0, 90.0, 450.0, 0.90)])
    trk_exit.update([_box(25.0, 300.0, 75.0, 450.0, 0.90)])  # moving left (vx = -15 px) inside margin_x=38.4
    lost_exit = trk_exit.update([])
    assert len(lost_exit) == 0

    # 2. Walking strictly parallel along bottom margin (y2 >= fh - margin_y, vx=+8, vy=0): retains grace
    trk_par = TwoStageByteTracker(
        track_high_thresh=0.30,
        track_low_thresh=0.10,
        new_track_thresh=0.30,
        occlusion_grace_frames=1,
        frame_bounds=(1920, 1080),
    )
    trk_par.update([_box(300.0, 910.0, 350.0, 1065.0, 0.90)])  # y2=1065 >= 1080 - 21.6 = 1058.4
    trk_par.update([_box(308.0, 910.0, 358.0, 1065.0, 0.90)])  # vy = 0.0, vx = +8.0
    lost_par = trk_par.update([])
    assert len(lost_par) == 1

    # 3. Entering from left margin moving inward (x1 <= margin_x, vx > +5): retains grace
    trk_ent = TwoStageByteTracker(
        track_high_thresh=0.30,
        track_low_thresh=0.10,
        new_track_thresh=0.30,
        occlusion_grace_frames=1,
        frame_bounds=(3840, 2160),  # 4K resolution: margin_x = 76.8 px
    )
    trk_ent.update([_box(15.0, 500.0, 65.0, 650.0, 0.90)])
    trk_ent.update([_box(35.0, 500.0, 85.0, 650.0, 0.90)])  # moving inward (+20 px)
    lost_ent = trk_ent.update([])
    assert len(lost_ent) == 1


def test_boundary_scales_across_4k_and_portrait_aspect_ratios() -> None:
    """Axis-normalized margins scale cleanly to 4K (3840x2160) and portrait (1080x1920)."""
    # 4K: margin_x = 76.8 px; exiting left at x1=60 px (which hardcoded 15px missed!) must suppress
    trk_4k = TwoStageByteTracker(
        track_high_thresh=0.30,
        track_low_thresh=0.10,
        new_track_thresh=0.30,
        occlusion_grace_frames=1,
        frame_bounds=(3840, 2160),
    )
    trk_4k.update([_box(80.0, 500.0, 140.0, 700.0, 0.90)])
    trk_4k.update([_box(60.0, 500.0, 120.0, 700.0, 0.90)])  # vx = -20 px, x1=60 <= 76.8
    assert len(trk_4k.update([])) == 0

    # Portrait (1080x1920): margin_y = 38.4 px; exiting bottom at y2=1890 must suppress
    trk_port = TwoStageByteTracker(
        track_high_thresh=0.30,
        track_low_thresh=0.10,
        new_track_thresh=0.30,
        occlusion_grace_frames=1,
        frame_bounds=(1080, 1920),
    )
    trk_port.update([_box(400.0, 1730.0, 460.0, 1875.0, 0.90)])
    trk_port.update([_box(400.0, 1745.0, 460.0, 1890.0, 0.90)])  # vy = +15 px, y2=1890 >= 1881.6
    assert len(trk_port.update([])) == 0
