"""Pedestrian counting module for CrowdDNA M3.4.

Provides frame-level and sequence-level pedestrian counting, separating raw detections
from persistent tracked identities, tracking appearance/disappearance events,
and computing measurement quality metrics.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence, Set, Tuple

import numpy as np

from crowdflow_dna.evaluation.perception import compute_iou_matrix
from crowdflow_dna.measurement.schemas import (
    FrameCountMeasurement,
    MeasurementStatus,
)

logger = logging.getLogger(__name__)


def compute_gated_hybrid_count(
    detections: Sequence[Tuple[float, float, float, float, float, int]],
    tracks: Sequence[Any],
    bbox_coverage_proxy: float,
    coverage_gate: float = 0.10,
    iou_match_thresh: float = 0.30,
    orphan_conf_thresh: float = 0.35,
) -> Tuple[int, int]:
    """Compute a density-regime-gated non-double-counted pedestrian count.

    Unconditional orphan detection additions degrade sparse scenes (M4.3
    ``PETS09-S2L1`` sparse control failed with Bias +0.473 > +0.20). When
    ``bbox_coverage_proxy`` is below ``coverage_gate``, this returns the strict
    tracked count alone; in dense scenes above the gate, it adds unmatched
    high-confidence pedestrian detections (max IoU < ``iou_match_thresh``).

    Args:
        detections: Detection tuples ``(x1, y1, x2, y2, conf, cls_id)``.
        tracks: Active tracked objects with ``.bbox``.
        bbox_coverage_proxy: Normalized frame bbox area ratio in ``[0.0, 1.0]``.
        coverage_gate: Minimum coverage ratio required to activate orphan recovery.
        iou_match_thresh: Maximum IoU with any track for a detection to count as orphan.
        orphan_conf_thresh: Minimum detection confidence to admit an orphan.

    Returns:
        Tuple ``(estimated_count, orphans_added)``.
    """
    base_count = len(tracks)
    if bbox_coverage_proxy < coverage_gate:
        return base_count, 0

    ped_dets = [d for d in detections if len(d) >= 6 and int(d[5]) == 0 and float(d[4]) >= orphan_conf_thresh]
    if not ped_dets:
        return base_count, 0
    if not tracks:
        return len(ped_dets), len(ped_dets)

    det_boxes = np.asarray([d[:4] for d in ped_dets], dtype=np.float64)
    trk_boxes = np.asarray([t.bbox for t in tracks], dtype=np.float64)
    iou = compute_iou_matrix(det_boxes, trk_boxes)
    max_iou = np.max(iou, axis=1)
    orphans = int(np.sum(max_iou < iou_match_thresh))
    return base_count + orphans, orphans


def compute_density_assisted_count(
    det_boxes: Sequence[Tuple[float, float, float, float, float, int]],
    track_count: int,
    density_count: float,
    frame_shape: Tuple[int, int],
    coverage_gate: float = 0.10,
    min_track_count_to_gate: int = 15,
) -> Tuple[int, Dict[str, Any]]:
    """Compute density-assisted hybrid count reconciling discrete tracks with continuous density.

    In sparse/moderate scenes (coverage < coverage_gate and track_count <= min_track_count),
    discrete tracking alone is authoritative (0 background hallucination).
    In dense scenes (coverage >= coverage_gate or track_count > min_track_count) where
    continuous density exceeds track count, the residual represents occluded headcount
    missed by the bounding-box detector.

    Uses continuous piecewise-linear blending to eliminate step-jump discontinuities
    at boundary transitions.
    """
    fw, fh = frame_shape
    total_area = float(fw * fh)
    bbox_area = sum(max(0.0, d[2] - d[0]) * max(0.0, d[3] - d[1]) for d in det_boxes)
    coverage = bbox_area / max(1.0, total_area)

    cov_weight = min(1.0, max(0.0, (coverage - coverage_gate) / 0.10))
    trk_weight = min(1.0, max(0.0, (float(track_count) - float(min_track_count_to_gate)) / 10.0))
    weight = max(cov_weight, trk_weight)

    if weight <= 0.0 or density_count <= track_count:
        return track_count, {
            "method": "DISCRETE_TRACK",
            "coverage": round(coverage, 4),
            "density_raw": round(density_count, 2),
            "weight": round(weight, 3),
            "occluded_added": 0,
        }

    raw_residual = density_count - track_count
    added = int(round(weight * raw_residual))
    if added <= 0:
        return track_count, {
            "method": "DISCRETE_TRACK",
            "coverage": round(coverage, 4),
            "density_raw": round(density_count, 2),
            "weight": round(weight, 3),
            "occluded_added": 0,
        }

    return track_count + added, {
        "method": "DENSITY_ASSISTED_HYBRID",
        "coverage": round(coverage, 4),
        "density_raw": round(density_count, 2),
        "weight": round(weight, 3),
        "occluded_added": added,
    }


def recommend_counting_mode(
    bbox_coverage_proxy: float,
    active_track_count: int,
    density_model_ready: bool = True,
) -> Tuple[str, str]:
    """Recommend counting mode based on empirical MOT20 vs sparse control evidence.

    - Sparse/moderate visible crowds (coverage < 0.08 and tracks < 15): use
      ``discrete_tracking`` to avoid CSRNet background hallucination (~2.6 bias on blank scenes).
    - Dense occluded scenes (coverage >= 0.08 or tracks >= 15): recommend ``hybrid``
      when CSRNet weights are available (combining stable track IDs with continuous density
      residual), else ``discrete_tracking``.
    """
    is_dense = (bbox_coverage_proxy >= 0.08) or (active_track_count >= 15)
    if is_dense and density_model_ready:
        return (
            "hybrid",
            "High bounding-box coverage or >=15 simultaneous tracks detected; hybrid mode reconciles missed occluded pedestrians without fabricating individual tracks.",
        )
    return (
        "discrete_tracking",
        "Sparse-to-moderate scene density favors discrete tracking to preserve exact identity counts with zero background hallucination.",
    )


class PedestrianCounter:
    """Manages frame-level and cumulative pedestrian counting."""

    def __init__(self, fps: float = 25.0) -> None:
        """Initializes the pedestrian counter.

        Args:
            fps: Video frame rate for timestamp generation if timestamps are missing.
        """
        self.fps = max(0.1, float(fps))
        self._all_seen_track_ids: Set[int] = set()
        self._retired_identity_count = 0
        self._previous_active_ids: Set[int] = set()
        self._frame_history: Dict[int, FrameCountMeasurement] = {}

    def reset(self) -> None:
        """Resets the internal tracking state."""
        self._all_seen_track_ids.clear()
        self._retired_identity_count = 0
        self._previous_active_ids.clear()
        self._frame_history.clear()

    def count_frame(
        self,
        frame_index: int,
        detections: Sequence[Tuple[float, float, float, float, float, int]],
        tracks: Sequence[Any],  # TrackItem or objects with track_id, bbox
        timestamp_s: Optional[float] = None,
        is_missing_frame: bool = False,
        density_map_count: Optional[float] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
        counting_mode: str = "hybrid",
    ) -> FrameCountMeasurement:
        """Computes pedestrian counts for a single frame.

        Args:
            frame_index: 1-based or 0-based sequential frame index.
            detections: List of detection tuples (x1, y1, x2, y2, conf, cls_id).
            tracks: List of active track items from tracker.
            timestamp_s: Timestamp in seconds. Defaults to frame_index / fps.
            is_missing_frame: If True, indicates frame was dropped or unreadable.
            density_map_count: Optional continuous density count from CSRNet.
            frame_shape: Optional (width, height) in pixels.
            counting_mode: Counting strategy ('discrete_tracking', 'standalone_density', or 'hybrid').

        Returns:
            FrameCountMeasurement containing raw detections, active tracks, and cumulative IDs.
        """
        t_s = float(frame_index / self.fps) if timestamp_s is None else float(timestamp_s)

        if is_missing_frame:
            measurement = FrameCountMeasurement(
                frame_index=frame_index,
                timestamp_s=t_s,
                raw_detection_count=0,
                active_track_count=0,
                unique_ids_to_date=self.total_unique_identities,
                status=MeasurementStatus.MISSING_DATA,
                quality_score=0.0,
                density_map_count=None,
                density_assisted_count=0,
                estimation_method="DISCRETE_TRACK",
            )
            self._frame_history[frame_index] = measurement
            return measurement

        # 1. Filter detections to class_id == 0 (pedestrian)
        valid_dets = [d for d in detections if len(d) >= 6 and int(d[5]) == 0]
        raw_det_count = len(valid_dets)

        # 2. Extract active track IDs
        current_active_ids: Set[int] = set()
        for trk in tracks:
            tid = getattr(trk, "track_id", None)
            if tid is not None:
                current_active_ids.add(int(tid))

        active_track_count = len(current_active_ids)

        # 3. Update cumulative unique identities
        self._all_seen_track_ids.update(current_active_ids)
        unique_to_date = self.total_unique_identities

        # 4. Compute frame quality score based on mean detection confidence
        if raw_det_count > 0:
            mean_conf = float(sum(d[4] for d in valid_dets) / raw_det_count)
            quality_score = max(0.1, min(1.0, mean_conf))
        else:
            quality_score = 1.0  # Empty scene is not an error

        # 5. Density assistance
        if counting_mode == "standalone_density" and density_map_count is not None:
            density_assisted_count = max(0, int(round(density_map_count)))
            est_method = "STANDALONE_DENSITY"
        elif counting_mode == "discrete_tracking":
            density_assisted_count = active_track_count
            est_method = "DISCRETE_TRACK"
        elif density_map_count is not None and frame_shape is not None:
            density_assisted_count, meta = compute_density_assisted_count(
                det_boxes=valid_dets,
                track_count=active_track_count,
                density_count=density_map_count,
                frame_shape=frame_shape,
            )
            est_method = meta.get("method", "DISCRETE_TRACK")
        else:
            density_assisted_count = active_track_count
            est_method = "DISCRETE_TRACK"

        # 6. Determine measurement status
        status = MeasurementStatus.VALID

        measurement = FrameCountMeasurement(
            frame_index=frame_index,
            timestamp_s=t_s,
            raw_detection_count=raw_det_count,
            active_track_count=active_track_count,
            unique_ids_to_date=unique_to_date,
            status=status,
            quality_score=round(quality_score, 4),
            density_map_count=density_map_count,
            density_assisted_count=density_assisted_count,
            estimation_method=est_method,
        )

        self._previous_active_ids = current_active_ids
        self._frame_history[frame_index] = measurement
        return measurement

    @property
    def total_unique_identities(self) -> int:
        """Returns the total number of unique pedestrian identities seen."""
        return self._retired_identity_count + len(self._all_seen_track_ids)

    def prune_live_history(self, retained_ids: set[int]) -> None:
        """Discard expired IDs and frame history while retaining the cumulative count."""
        previous_size = len(self._all_seen_track_ids)
        self._all_seen_track_ids.intersection_update(retained_ids)
        self._retired_identity_count += previous_size - len(self._all_seen_track_ids)
        self._frame_history.clear()

    def get_history(self) -> Dict[int, FrameCountMeasurement]:
        """Returns the historical count measurements keyed by frame index."""
        return dict(self._frame_history)
