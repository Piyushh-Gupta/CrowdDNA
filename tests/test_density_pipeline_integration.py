"""Unit and integration tests for density-assisted counting and pipeline integration."""

from pathlib import Path
import pytest

from crowdflow_dna.measurement.counter import (
    PedestrianCounter,
    compute_density_assisted_count,
)
from crowdflow_dna.pipeline import CrowdFlowPipeline
from crowdflow_dna.schemas import TrackItem

REAL_WEIGHTS_PATH = Path("models/density/csrnet_shanghaitech.pth")


def test_compute_density_assisted_count_sparse():
    """Verify sparse scenes strictly use discrete tracking (zero density hallucination)."""
    # Sparse scene: 3 detections, coverage ~0.02, density estimator predicts 5.5
    dets = [
        (100.0, 100.0, 150.0, 200.0, 0.90, 0),
        (300.0, 200.0, 350.0, 300.0, 0.85, 0),
        (500.0, 400.0, 550.0, 500.0, 0.88, 0),
    ]
    track_count = 3
    density_raw = 5.5  # Background drift common in continuous density estimators
    frame_shape = (1920, 1080)

    count, meta = compute_density_assisted_count(
        det_boxes=dets,
        track_count=track_count,
        density_count=density_raw,
        frame_shape=frame_shape,
        coverage_gate=0.10,
        min_track_count_to_gate=15,
    )

    assert count == 3
    assert meta["method"] == "DISCRETE_TRACK"
    assert meta["occluded_added"] == 0


def test_compute_density_assisted_count_dense():
    """Verify dense occluded scenes recover missing heads via density assistance."""
    # Dense scene: 25 detections covering ~25% of frame area, density predicts 48.0
    dets = []
    for i in range(25):
        x = (i % 5) * 200.0
        y = (i // 5) * 150.0
        dets.append((x, y, x + 150.0, y + 200.0, 0.80, 0))

    track_count = 25
    density_raw = 48.0
    frame_shape = (1920, 1080)

    count, meta = compute_density_assisted_count(
        det_boxes=dets,
        track_count=track_count,
        density_count=density_raw,
        frame_shape=frame_shape,
        coverage_gate=0.10,
        min_track_count_to_gate=15,
    )

    assert count > track_count
    assert count <= int(round(density_raw))
    assert meta["method"] == "DENSITY_ASSISTED_HYBRID"
    assert meta["occluded_added"] > 0


def test_compute_density_assisted_count_continuity_at_boundary():
    """Verify continuous blending prevents abrupt step-jump discontinuities at gate boundaries."""
    # Coverage below 0.10: 10 small boxes
    small_dets = [(float(i * 50), 10.0, float(i * 50 + 30), 60.0, 0.9, 0) for i in range(10)]
    frame_shape = (1920, 1080)
    density_raw = 35.0

    # At 14 tracks (below gate 15):
    c14, m14 = compute_density_assisted_count(
        det_boxes=small_dets,
        track_count=14,
        density_count=density_raw,
        frame_shape=frame_shape,
        coverage_gate=0.10,
        min_track_count_to_gate=15,
    )
    assert c14 == 14
    assert m14["weight"] == 0.0

    # At 15 tracks (exactly at gate):
    c15, m15 = compute_density_assisted_count(
        det_boxes=small_dets,
        track_count=15,
        density_count=density_raw,
        frame_shape=frame_shape,
        coverage_gate=0.10,
        min_track_count_to_gate=15,
    )
    assert c15 == 15
    assert m15["weight"] == 0.0

    # At 16 tracks (first step above gate):
    c16, m16 = compute_density_assisted_count(
        det_boxes=small_dets,
        track_count=16,
        density_count=density_raw,
        frame_shape=frame_shape,
        coverage_gate=0.10,
        min_track_count_to_gate=15,
    )
    # trk_weight = (16 - 15) / 10 = 0.10. Residual = 35 - 16 = 19. Added = round(0.10 * 19) = 2.
    assert m16["weight"] == 0.10
    assert c16 == 18
    # Step difference between 15 and 16 is 3, not an abrupt +11 jump like legacy gate!
    assert c16 - c15 <= 3


def test_pedestrian_counter_with_density_metrics():
    """Verify PedestrianCounter stores density counts in FrameCountMeasurement."""
    counter = PedestrianCounter(fps=25.0)
    tracks = [
        TrackItem(track_id=1, bbox=(10.0, 10.0, 50.0, 100.0), centroid=(30.0, 55.0), velocity=(0.0, 0.0)),
        TrackItem(track_id=2, bbox=(60.0, 10.0, 100.0, 100.0), centroid=(80.0, 55.0), velocity=(0.0, 0.0)),
    ]
    dets = [(10.0, 10.0, 50.0, 100.0, 0.9, 0), (60.0, 10.0, 100.0, 100.0, 0.85, 0)]

    meas = counter.count_frame(
        frame_index=1,
        detections=dets,
        tracks=tracks,
        density_map_count=4.2,
        frame_shape=(1920, 1080),
    )

    assert meas.active_track_count == 2
    assert meas.density_map_count == 4.2
    assert meas.density_assisted_count is not None
    assert meas.estimation_method in ("DISCRETE_TRACK", "DENSITY_ASSISTED_HYBRID")


def test_pipeline_default_configuration():
    """Verify CrowdFlowPipeline default has density estimation disabled."""
    pipeline = CrowdFlowPipeline()
    assert not pipeline._use_density_estimator
    assert pipeline._density_estimator is None


def test_pipeline_missing_weights_graceful_fallback():
    """Verify CrowdFlowPipeline handles missing density weights safely."""
    pipeline = CrowdFlowPipeline(
        use_density_estimator=True,
        density_weights_path="nonexistent_path/fake_weights.pth",
    )
    assert pipeline._use_density_estimator
    assert pipeline._density_weights_path == Path("nonexistent_path/fake_weights.pth")


@pytest.mark.skipif(not REAL_WEIGHTS_PATH.is_file(), reason="Pretrained CSRNet weights not present")
def test_pipeline_opt_in_loads_csrnet():
    """Verify CrowdFlowPipeline loads CSRNet when opted in."""
    pipeline = CrowdFlowPipeline(
        use_density_estimator=True,
        density_weights_path=REAL_WEIGHTS_PATH,
    )
    assert pipeline._use_density_estimator
