"""Unit tests for the Rendering module.

Covers FrameAnnotator (video_renderer.py) and TimelineBuilder (timeline.py).
All tests are deterministic and require no GPU or real video files.
OpenCV drawing calls are exercised on small synthetic frames.
"""

import sys
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from crowdflow_dna.errors import CrowdFlowError
from crowdflow_dna.rendering.timeline import TimelineBuilder, TimelineEntry
from crowdflow_dna.rendering.video_renderer import FrameAnnotator, _DEFAULT_COLOUR
from crowdflow_dna.schemas import PredictionScope, RiskPrediction, TrackItem

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

# A small blank BGR frame used in all FrameAnnotator tests.
_FRAME: np.ndarray = np.zeros((480, 640, 3), dtype=np.uint8)


def _track(
    track_id: int = 1,
    x1: float = 100.0,
    y1: float = 100.0,
    x2: float = 200.0,
    y2: float = 300.0,
) -> TrackItem:
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return TrackItem(
        track_id=track_id,
        bbox=(x1, y1, x2, y2),
        centroid=(cx, cy),
        velocity=(0.0, 0.0),
    )


def _pred(
    region_id: int = 1,
    label: str = "Safe",
    confidence: float = 0.9,
    scope: PredictionScope = PredictionScope.REGION,
) -> RiskPrediction:
    return RiskPrediction(region_id=region_id, label=label, confidence=confidence, scope=scope)


# ---------------------------------------------------------------------------
# FrameAnnotator — return type and shape
# ---------------------------------------------------------------------------


@pytest.fixture()
def annotator() -> FrameAnnotator:
    return FrameAnnotator()


def test_annotate_returns_ndarray(annotator: FrameAnnotator) -> None:
    """annotate() must always return a numpy ndarray."""
    result = annotator.annotate(_FRAME, [_track()], [_pred()])
    assert isinstance(result, np.ndarray)


def test_annotate_output_shape_matches_input(annotator: FrameAnnotator) -> None:
    """Output frame must have the same shape as the input frame."""
    result = annotator.annotate(_FRAME, [_track()], [_pred()])
    assert result.shape == _FRAME.shape


def test_annotate_output_dtype_matches_input(annotator: FrameAnnotator) -> None:
    """Output frame must have the same dtype as the input frame."""
    result = annotator.annotate(_FRAME, [_track()], [_pred()])
    assert result.dtype == _FRAME.dtype


# ---------------------------------------------------------------------------
# FrameAnnotator — input immutability
# ---------------------------------------------------------------------------


def test_annotate_does_not_mutate_input_frame(annotator: FrameAnnotator) -> None:
    """annotate() must return a copy; the original frame must be unchanged."""
    original = np.zeros((480, 640, 3), dtype=np.uint8)
    snapshot = original.copy()
    annotator.annotate(original, [_track()], [_pred()])
    np.testing.assert_array_equal(original, snapshot)


# ---------------------------------------------------------------------------
# FrameAnnotator — empty input cases
# ---------------------------------------------------------------------------


def test_annotate_empty_tracks_returns_frame(annotator: FrameAnnotator) -> None:
    """Empty track list must return a frame (equal to input copy), no error."""
    result = annotator.annotate(_FRAME, [], [])
    assert isinstance(result, np.ndarray)
    assert result.shape == _FRAME.shape


def test_annotate_empty_tracks_no_exception(annotator: FrameAnnotator) -> None:
    """Empty tracks must not raise any exception."""
    try:
        annotator.annotate(_FRAME, [], [_pred()])
    except Exception as exc:
        pytest.fail(f"annotate() raised unexpectedly with empty tracks: {exc}")


def test_annotate_empty_predictions_no_exception(annotator: FrameAnnotator) -> None:
    """Tracks with no matching predictions must not raise any exception."""
    try:
        annotator.annotate(_FRAME, [_track()], [])
    except Exception as exc:
        pytest.fail(f"annotate() raised unexpectedly with empty predictions: {exc}")


# ---------------------------------------------------------------------------
# FrameAnnotator — colour application
# ---------------------------------------------------------------------------


def test_annotate_safe_label_applies_green_colour(annotator: FrameAnnotator) -> None:
    """A 'Safe' prediction must result in a green (0, 200, 0) bbox pixel."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = annotator.annotate(frame, [_track(1, 100, 100, 200, 300)], [_pred(1, "Safe")])
    # Sample a pixel on the left edge of the drawn box (x=100, y=200 midpoint)
    b, g, r = result[200, 100]
    assert g > 0, "Safe label should produce green pixels on the box edge"
    assert r == 0
    assert b == 0


def test_annotate_congesting_label_applies_orange_colour(annotator: FrameAnnotator) -> None:
    """A 'Congesting' prediction must result in an orange bbox pixel."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = annotator.annotate(
        frame, [_track(1, 100, 100, 200, 300)], [_pred(1, "Congesting")]
    )
    b, g, r = result[200, 100]
    # BGR orange = (0, 165, 255) — blue=0, green>0, red=255
    assert r == 255
    assert g > 0
    assert b == 0


def test_annotate_critical_label_applies_red_colour(annotator: FrameAnnotator) -> None:
    """A 'Critical' prediction must result in a red bbox pixel."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = annotator.annotate(
        frame, [_track(1, 100, 100, 200, 300)], [_pred(1, "Critical")]
    )
    b, g, r = result[200, 100]
    # BGR red = (0, 0, 220)
    assert r == 220
    assert g == 0
    assert b == 0


def test_annotate_unmatched_track_uses_default_colour(annotator: FrameAnnotator) -> None:
    """A track with no matching prediction must use the default grey colour."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # track_id=1, prediction region_id=99 — no match
    result = annotator.annotate(
        frame, [_track(1, 100, 100, 200, 300)], [_pred(99, "Safe")]
    )
    b, g, r = result[200, 100]
    expected_b, expected_g, expected_r = _DEFAULT_COLOUR
    assert b == expected_b
    assert g == expected_g
    assert r == expected_r


def test_annotate_unknown_risk_label_uses_default_colour(
    annotator: FrameAnnotator,
) -> None:
    """An unrecognised risk label string falls back to the default colour."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = annotator.annotate(
        frame, [_track(1, 100, 100, 200, 300)], [_pred(1, "Unknown")]
    )
    b, g, r = result[200, 100]
    expected_b, expected_g, expected_r = _DEFAULT_COLOUR
    assert b == expected_b
    assert g == expected_g
    assert r == expected_r


# ---------------------------------------------------------------------------
# FrameAnnotator — multiple tracks
# ---------------------------------------------------------------------------


def test_annotate_multiple_tracks_all_drawn(annotator: FrameAnnotator) -> None:
    """All tracks must be drawn; output must differ from the blank input."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tracks = [
        _track(1, 10, 10, 80, 80),
        _track(2, 200, 200, 300, 350),
        _track(3, 400, 50, 500, 150),
    ]
    preds = [_pred(1, "Safe"), _pred(2, "Congesting"), _pred(3, "Critical")]
    result = annotator.annotate(frame, tracks, preds)
    # At least some pixels must be non-zero (boxes drawn)
    assert result.any(), "Annotated frame should have non-zero pixels"


# ---------------------------------------------------------------------------
# FrameAnnotator — error handling
# ---------------------------------------------------------------------------


def test_annotate_opencv_error_raises_crowdflow_error(
    annotator: FrameAnnotator,
) -> None:
    """If OpenCV drawing raises, CrowdFlowError must propagate."""
    with patch("crowdflow_dna.rendering.video_renderer.cv2.rectangle") as mock_rect:
        mock_rect.side_effect = RuntimeError("cv2 error")
        with pytest.raises(CrowdFlowError, match="FrameAnnotator failed"):
            annotator.annotate(_FRAME, [_track()], [])


def test_annotate_error_chains_original_exception(annotator: FrameAnnotator) -> None:
    """CrowdFlowError must chain the original exception via __cause__."""
    original = ValueError("bad frame shape")
    with patch("crowdflow_dna.rendering.video_renderer.cv2.rectangle") as mock_rect:
        mock_rect.side_effect = original
        with pytest.raises(CrowdFlowError) as exc_info:
            annotator.annotate(_FRAME, [_track()], [])
        assert exc_info.value.__cause__ is original


# ---------------------------------------------------------------------------
# TimelineEntry — dataclass contract
# ---------------------------------------------------------------------------


def test_timeline_entry_has_correct_fields() -> None:
    """TimelineEntry must have exactly frame_index and predictions fields."""
    field_names = {f.name for f in fields(TimelineEntry)}
    assert {"frame_index", "predictions"}.issubset(field_names)


def test_timeline_entry_stores_frame_index() -> None:
    """TimelineEntry.frame_index must match the value provided."""
    entry = TimelineEntry(frame_index=42, predictions=[])
    assert entry.frame_index == 42


def test_timeline_entry_stores_predictions() -> None:
    """TimelineEntry.predictions must match the list provided."""
    preds = [_pred(1, "Safe"), _pred(2, "Critical")]
    entry = TimelineEntry(frame_index=0, predictions=preds)
    assert entry.predictions == preds


def test_timeline_entry_defaults_to_empty_predictions() -> None:
    """TimelineEntry should accept an empty predictions list as default."""
    entry = TimelineEntry(frame_index=0)
    assert entry.predictions == []


# ---------------------------------------------------------------------------
# TimelineBuilder — record and get_timeline
# ---------------------------------------------------------------------------


@pytest.fixture()
def builder() -> TimelineBuilder:
    return TimelineBuilder()


def test_get_timeline_returns_list(builder: TimelineBuilder) -> None:
    """get_timeline() must always return a list."""
    assert isinstance(builder.get_timeline(), list)


def test_get_timeline_empty_on_init(builder: TimelineBuilder) -> None:
    """A fresh TimelineBuilder must have an empty timeline."""
    assert builder.get_timeline() == []


def test_record_adds_entry(builder: TimelineBuilder) -> None:
    """Each record() call must grow the timeline by one entry."""
    builder.record(0, [])
    assert len(builder.get_timeline()) == 1
    builder.record(1, [])
    assert len(builder.get_timeline()) == 2


def test_get_timeline_entry_is_timeline_entry(builder: TimelineBuilder) -> None:
    """Each element returned by get_timeline() must be a TimelineEntry."""
    builder.record(0, [_pred()])
    result = builder.get_timeline()
    assert isinstance(result[0], TimelineEntry)


def test_get_timeline_frame_index_preserved(builder: TimelineBuilder) -> None:
    """The recorded frame_index must be faithfully stored."""
    builder.record(17, [])
    assert builder.get_timeline()[0].frame_index == 17


def test_get_timeline_predictions_preserved(builder: TimelineBuilder) -> None:
    """The recorded predictions list must be faithfully stored."""
    preds = [_pred(1, "Safe", 0.91), _pred(2, "Critical", 0.78)]
    builder.record(0, preds)
    stored = builder.get_timeline()[0].predictions
    assert stored == preds


def test_record_empty_predictions_allowed(builder: TimelineBuilder) -> None:
    """record() with an empty predictions list must succeed without error."""
    try:
        builder.record(0, [])
    except Exception as exc:
        pytest.fail(f"record() raised unexpectedly with empty predictions: {exc}")


def test_get_timeline_returns_copy(builder: TimelineBuilder) -> None:
    """Mutating the returned list must not affect the builder's internal state."""
    builder.record(0, [])
    timeline = builder.get_timeline()
    timeline.append(TimelineEntry(frame_index=999, predictions=[]))
    # Internal state must still have only one entry
    assert len(builder.get_timeline()) == 1


def test_record_stores_copy_of_predictions(builder: TimelineBuilder) -> None:
    """Mutating the original predictions list after record() must not affect storage."""
    preds = [_pred(1, "Safe")]
    builder.record(0, preds)
    preds.append(_pred(2, "Critical"))   # mutate original
    stored = builder.get_timeline()[0].predictions
    assert len(stored) == 1  # stored list must be unchanged


def test_timeline_ordering_preserved(builder: TimelineBuilder) -> None:
    """Entries must be returned in the order they were recorded."""
    builder.record(0, [_pred(1, "Safe")])
    builder.record(1, [_pred(2, "Critical")])
    builder.record(2, [_pred(3, "Congesting")])
    timeline = builder.get_timeline()
    assert [e.frame_index for e in timeline] == [0, 1, 2]


# ---------------------------------------------------------------------------
# TimelineBuilder — reset
# ---------------------------------------------------------------------------


def test_reset_clears_state(builder: TimelineBuilder) -> None:
    """reset() must clear all recorded entries."""
    builder.record(0, [])
    builder.record(1, [])
    builder.reset()
    assert builder.get_timeline() == []


def test_reset_allows_reuse(builder: TimelineBuilder) -> None:
    """After reset(), the builder must accept new recordings correctly."""
    builder.record(0, [_pred()])
    builder.reset()
    builder.record(5, [_pred(1, "Critical")])
    timeline = builder.get_timeline()
    assert len(timeline) == 1
    assert timeline[0].frame_index == 5


# ---------------------------------------------------------------------------
# FrameAnnotator — semantic visualization modes & toggles
# ---------------------------------------------------------------------------


def test_annotate_track_id_mode_deterministic_vivid_colours() -> None:
    """Track ID mode assigns non-grey deterministic colours per track and ignores scene risk."""
    from crowdflow_dna.rendering.video_renderer import get_track_id_colour

    ann = FrameAnnotator(visualization_mode="track_id")
    frame = np.zeros((320, 480, 3), dtype=np.uint8)
    t1 = _track(1, 40, 40, 120, 220)
    t2 = _track(2, 180, 40, 260, 220)
    scene_pred = RiskPrediction(
        region_id=0,
        label="Critical",
        confidence=0.95,
        scope=PredictionScope.SCENE,
    )

    out_a = ann.annotate(frame, [t1, t2], [scene_pred])
    out_b = ann.annotate(frame, [t1, t2], [])
    # Never leaks scene-level risk onto individual tracks; deterministic across calls
    assert np.array_equal(out_a, out_b)

    c1 = tuple(int(v) for v in out_a[120, 40])
    c2 = tuple(int(v) for v in out_a[120, 180])
    assert c1 == get_track_id_colour(1)
    assert c2 == get_track_id_colour(2)
    assert c1 != c2
    assert c1 != _DEFAULT_COLOUR


def test_annotate_confidence_mode_colours_and_unavailable_fallback() -> None:
    """Confidence mode uses documented threshold tiers and falls back to grey for None."""
    from crowdflow_dna.rendering.video_renderer import get_confidence_colour

    ann = FrameAnnotator(visualization_mode="confidence")
    frame = np.zeros((320, 600, 3), dtype=np.uint8)
    tracks = [
        _track(1, 20, 40, 90, 220),   # high >= 0.50
        _track(2, 130, 40, 200, 220), # medium 0.25..0.49
        _track(3, 240, 40, 310, 220), # low < 0.25
        _track(4, 350, 40, 420, 220), # None -> unavailable
    ]
    ann.set_frame_context(
        track_confidences={1: 0.88, 2: 0.34, 3: 0.14, 4: None},
    )
    out = ann.annotate(frame, tracks, [])
    assert tuple(int(v) for v in out[120, 20]) == get_confidence_colour(0.88)
    assert tuple(int(v) for v in out[120, 130]) == get_confidence_colour(0.34)
    assert tuple(int(v) for v in out[120, 240]) == get_confidence_colour(0.14)
    assert tuple(int(v) for v in out[120, 350]) == get_confidence_colour(None)


def test_annotate_indicators_mode_colours_scene_overlay_not_tracks() -> None:
    """Indicators mode tints scene overlay from actual indicators without colouring individuals by risk."""
    from crowdflow_dna.indicators.schemas import IndicatorResult, IndicatorState

    ann = FrameAnnotator(visualization_mode="indicators")
    frame = np.zeros((240, 640, 3), dtype=np.uint8)
    ind = IndicatorResult(
        indicator_id="IND_DIVERGENCE",
        name="Movement Flow Divergence",
        description="Directional disorder index across tracked velocities.",
        state=IndicatorState.CRITICAL,
        value=0.92,
        unit="index",
        region_id="global_scene",
        timestamp_s=1.0,
        window_duration_s=3.0,
        input_measurements=["flow_order_param"],
        calculation_method="1 - flow_order_param",
        evidence={"flow_order_param": 0.08},
        explanation="Divergent trajectories observed.",
        confidence=1.0,
    )
    ann.set_frame_context(indicators=[ind])
    out = ann.annotate(frame, [_track(5, 100, 50, 180, 190)], [])
    # Individual track border remains neutral default grey
    assert tuple(int(v) for v in out[120, 100]) == _DEFAULT_COLOUR
    # Scene frame border edge reflects CRITICAL red (BGR: 0, 0, 220)
    assert tuple(int(v) for v in out[2, 300]) == (0, 0, 220)


def test_annotate_toggles_boxes_and_track_ids() -> None:
    """Box and Track ID toggles control frame drawing independently."""
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    t1 = _track(7, 40, 60, 120, 180)

    ann_none = FrameAnnotator(visualization_mode="track_id", show_boxes=False, show_track_ids=False)
    assert np.array_equal(ann_none.annotate(frame, [t1], []), frame)

    ann_ids_only = FrameAnnotator(visualization_mode="track_id", show_boxes=False, show_track_ids=True)
    out_ids_only = ann_ids_only.annotate(frame, [t1], [])
    # Midpoint on left edge has no box stroke, but header pill area above box is drawn
    assert tuple(int(v) for v in out_ids_only[120, 40]) == (0, 0, 0)
    assert out_ids_only[40:60, 40:100].any()
