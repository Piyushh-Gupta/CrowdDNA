"""Multi-object tracking module for CrowdFlow DNA.

Implements a lightweight IoU-based tracker (inspired by SORT/ByteTrack)
using only numpy and scipy — libraries already present in the project
dependency stack. No additional third-party tracker library is introduced.

The tracker consumes BoundingBox detections from the Detection module and
produces a List[TrackItem] for the Pipeline orchestrator, which is the
stable handshake contract consumed by downstream modules.
"""

from contextlib import contextmanager
import logging
import sys
import threading
import types
from typing import Dict, Iterator, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from crowdflow_dna import config
from crowdflow_dna.errors import ModelInferenceError
from crowdflow_dna.schemas import TrackItem

logger = logging.getLogger(__name__)

# Type alias imported from Detection module for clarity
BoundingBox = Tuple[float, float, float, float, float, int]


def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two bounding boxes in (x1, y1, x2, y2) format."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    intersection = inter_w * inter_h

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection

    return float(intersection / union) if union > 0 else 0.0


def _iou_matrix(
    tracks: List[np.ndarray], detections: List[np.ndarray]
) -> np.ndarray:
    """Build an (M, N) IoU cost matrix between M tracks and N detections."""
    matrix = np.zeros((len(tracks), len(detections)), dtype=np.float64)
    for i, t in enumerate(tracks):
        for j, d in enumerate(detections):
            matrix[i, j] = _iou(t, d)
    return matrix


class _Track:
    """Internal state for a single tracked pedestrian."""

    _id_counter: int = 0

    def __init__(self, bbox: np.ndarray, track_id: Optional[int] = None) -> None:
        if track_id is None:
            _Track._id_counter += 1
            self.track_id = _Track._id_counter
        else:
            self.track_id = int(track_id)
        self.bbox: np.ndarray = bbox.copy()
        self.prev_centroid: Optional[Tuple[float, float]] = None

    @classmethod
    def reset_id_counter(cls) -> None:
        """Reset the global ID counter (for testing only)."""
        cls._id_counter = 0

    def centroid(self) -> Tuple[float, float]:
        """Compute centroid from current bbox."""
        cx = (self.bbox[0] + self.bbox[2]) / 2.0
        cy = (self.bbox[1] + self.bbox[3]) / 2.0
        return float(cx), float(cy)


class ByteTracker:
    """Lightweight IoU-based multi-object tracker.

    Uses the Hungarian algorithm (scipy.optimize.linear_sum_assignment) to
    associate detection bounding boxes across frames via IoU matching —
    the same association strategy as SORT and ByteTrack.

    Built exclusively on numpy and scipy, which are already present in the
    project dependency stack. No new third-party tracker library is introduced.

    Velocity ``(vx, vy)`` is computed by differencing each track's centroid
    between the current and previous frame. Tracks on their first appearance
    receive velocity ``(0.0, 0.0)``. Disappeared tracks are immediately
    removed from internal state so memory does not grow indefinitely.

    Example usage::

        tracker = ByteTracker()
        for frame_detections in per_frame_detections:
            track_items: List[TrackItem] = tracker.update(frame_detections)
    """

    def __init__(self) -> None:
        """Initialise the tracker.

        Reads ``IOU_THRESHOLD`` from ``config`` to control the minimum IoU
        required for a detection to be matched to an existing track.
        """
        self._iou_threshold: float = float(config.IOU_THRESHOLD)
        self._active_tracks: Dict[int, _Track] = {}
        self._velocity_initialized_ids: Set[int] = set()
        self._next_track_id: int = 0
        logger.info(
            "ByteTracker initialised (iou_threshold=%.2f)", self._iou_threshold
        )

    def has_motion_history(self, track_id: int) -> bool:
        """Return True iff the track has a prior centroid observation for velocity."""
        return int(track_id) in self._velocity_initialized_ids

    def update(self, detections: List[BoundingBox]) -> List[TrackItem]:
        """Update the tracker with detections for the current frame.

        Args:
            detections: List of ``BoundingBox`` tuples
                ``(x1, y1, x2, y2, confidence, class_id)`` as produced by
                ``Yolov8Detector.detect()``. May be an empty list.

        Returns:
            A list of :class:`~crowdflow_dna.schemas.TrackItem` dataclasses,
            one per active track in this frame. Returns an empty list when
            no detections are provided or all detections fail to match.
            Tracks that disappear in this frame are removed from internal
            state immediately; they will receive a new ``track_id`` if they
            reappear in a later frame.

        Raises:
            ModelInferenceError: If the tracking association step raises an
                unexpected exception.
        """
        try:
            return self._update(detections)
        except ModelInferenceError:
            raise
        except Exception as exc:
            raise ModelInferenceError(
                f"ByteTracker.update() failed unexpectedly: {exc}"
            ) from exc

    def _update(self, detections: List[BoundingBox]) -> List[TrackItem]:
        """Internal update logic, separated for clean exception wrapping."""
        det_boxes = [
            np.array([d[0], d[1], d[2], d[3]], dtype=np.float64)
            for d in detections
        ]

        if not det_boxes:
            # No detections: all active tracks disappear.
            self._active_tracks.clear()
            return []

        if not self._active_tracks:
            # No existing tracks: create a new track for every detection.
            self._create_new_tracks(det_boxes)
            return self._build_track_items()

        track_list = list(self._active_tracks.values())
        track_boxes = [t.bbox for t in track_list]

        # Hungarian assignment on the IoU cost matrix.
        iou_mat = _iou_matrix(track_boxes, det_boxes)
        row_ind, col_ind = linear_sum_assignment(-iou_mat)  # maximise IoU

        matched_track_ids = set()
        matched_det_idxs = set()

        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= self._iou_threshold:
                matched_track_ids.add(track_list[r].track_id)
                matched_det_idxs.add(c)
                track_list[r].bbox = det_boxes[c].copy()

        # Remove tracks that were not matched (they disappeared this frame).
        # Explicit cleanup prevents _active_tracks from growing indefinitely.
        disappeared_ids = [
            t.track_id
            for t in track_list
            if t.track_id not in matched_track_ids
        ]
        for tid in disappeared_ids:
            del self._active_tracks[tid]
            logger.debug("Track %d lost — removed from state", tid)

        # Create new tracks for unmatched detections.
        unmatched_dets = [
            det_boxes[i]
            for i in range(len(det_boxes))
            if i not in matched_det_idxs
        ]
        self._create_new_tracks(unmatched_dets)

        # _build_track_items is called exactly once per update() call.
        # Calling it more than once would update prev_centroid prematurely,
        # causing velocity to read as (0, 0) on subsequent frames.
        return self._build_track_items()

    def _create_new_tracks(self, det_boxes: List[np.ndarray]) -> None:
        """Register new Track objects for each unmatched detection box.

        Does NOT call _build_track_items; that must be done exactly once
        by the caller (_update) after all state mutations are complete.
        """
        for box in det_boxes:
            self._next_track_id += 1
            track = _Track(box, track_id=self._next_track_id)
            self._active_tracks[track.track_id] = track

    def _build_track_items(self) -> List[TrackItem]:
        """Convert all active _Track objects to TrackItem dataclasses.

        Velocity is computed by differencing the current centroid from the
        centroid stored at the end of the previous frame. Tracks appearing
        for the first time receive velocity (0.0, 0.0) and are NOT marked
        in ``_velocity_initialized_ids`` so downstream kinematics distinguish
        unavailable motion from true stationarity.

        After velocities are computed, ``prev_centroid`` is updated on every
        active track so the next call has fresh reference values.
        """
        items: List[TrackItem] = []
        self._velocity_initialized_ids.clear()

        for track in self._active_tracks.values():
            cx, cy = track.centroid()

            if track.prev_centroid is None:
                vx, vy = 0.0, 0.0
            else:
                vx = cx - track.prev_centroid[0]
                vy = cy - track.prev_centroid[1]
                self._velocity_initialized_ids.add(track.track_id)

            # Update stored centroid for next frame's velocity computation.
            track.prev_centroid = (cx, cy)

            items.append(
                TrackItem(
                    track_id=track.track_id,
                    bbox=(
                        float(track.bbox[0]),
                        float(track.bbox[1]),
                        float(track.bbox[2]),
                        float(track.bbox[3]),
                    ),
                    centroid=(cx, cy),
                    velocity=(float(vx), float(vy)),
                )
            )

        logger.debug("ByteTracker: %d active track(s) this frame", len(items))
        return items


class _DetResultsAdapter:
    """Adapts List[BoundingBox] into the format expected by ultralytics BYTETracker."""

    def __init__(self, detections: List[BoundingBox]) -> None:
        if not detections:
            self.xywh = np.zeros((0, 4), dtype=np.float32)
            self.conf = np.zeros((0,), dtype=np.float32)
            self.cls = np.zeros((0,), dtype=np.float32)
        else:
            arr = np.array(detections, dtype=np.float32)
            x1, y1, x2, y2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            w = x2 - x1
            h = y2 - y1
            cx = x1 + w / 2.0
            cy = y1 + h / 2.0
            self.xywh = np.stack([cx, cy, w, h], axis=1)
            self.conf = arr[:, 4]
            self.cls = arr[:, 5]


def _ensure_lap_module() -> None:
    """Ensure ``lap`` is importable for Ultralytics trackers using SciPy fallback if absent."""
    try:
        import lap  # type: ignore  # noqa: F401

        return
    except ImportError:
        pass

    def _scipy_lapjv(
        cost_matrix: np.ndarray,
        extend_cost: bool = False,
        cost_limit: float = np.inf,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        cost = np.asarray(cost_matrix, dtype=np.float64)
        n_rows, n_cols = cost.shape
        x = np.full(n_rows, -1, dtype=np.int64)
        y = np.full(n_cols, -1, dtype=np.int64)
        if n_rows == 0 or n_cols == 0:
            return 0.0, x, y

        finite_limit = float(cost_limit) if np.isfinite(cost_limit) else None
        work = cost.copy()
        if finite_limit is not None:
            sentinel = max(1e6, abs(finite_limit) * 100.0 + 1.0)
            work = np.where(work <= finite_limit, work, sentinel)
        row_ind, col_ind = linear_sum_assignment(work)
        total = 0.0
        for r, c in zip(row_ind, col_ind):
            val = float(cost[r, c])
            if finite_limit is None or val <= finite_limit:
                x[r] = c
                y[c] = r
                total += val
        return total, x, y

    shim = types.ModuleType("lap")
    shim.__version__ = "0.0.0-scipy-fallback"  # type: ignore[attr-defined]
    shim.lapjv = _scipy_lapjv  # type: ignore[attr-defined]
    sys.modules["lap"] = shim


_ULTRALYTICS_ID_LOCK = threading.Lock()


@contextmanager
def _isolated_ultralytics_ids(cursor: list[int]) -> Iterator[None]:
    """Isolate Ultralytics' global BaseTrack._count counter per tracker instance."""
    from ultralytics.trackers.basetrack import BaseTrack

    with _ULTRALYTICS_ID_LOCK:
        saved_global = int(getattr(BaseTrack, "_count", 0))
        BaseTrack._count = int(cursor[0])
        try:
            yield
        finally:
            cursor[0] = int(getattr(BaseTrack, "_count", 0))
            BaseTrack._count = saved_global


class TwoStageByteTracker:
    """Production two-stage Kalman BYTETracker (Zhang et al. ECCV 2022).

    Integrates two-stage association (high-confidence + low-confidence)
    and Kalman filter motion prediction with a temporal track buffer to
    maintain track continuity across occlusions and dense pedestrian crossings.

    Produces List[TrackItem] with identical interface contract to ByteTracker.
    """

    def __init__(
        self,
        track_high_thresh: float = 0.40,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.45,
        track_buffer: int = 30,
        match_thresh: float = 0.80,
        frame_rate: int = 30,
        occlusion_grace_frames: int = 0,
        frame_bounds: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Initialise two-stage Kalman BYTETracker.

        Args:
            track_high_thresh: Minimum confidence threshold for first-stage association.
            track_low_thresh: Minimum confidence threshold for second-stage association.
            new_track_thresh: Minimum confidence threshold to initialize a new tracklet.
            track_buffer: Number of frames to retain lost tracks before permanent removal.
            match_thresh: IoU assignment threshold for matching tracks to detections.
            frame_rate: Video frame rate for Kalman transition scaling.
            occlusion_grace_frames: Optional max frames (default 0 = strict ByteTrack)
                during which briefly occluded lost tracks retain Kalman-projected output
                inside frame bounds.
            frame_bounds: Optional (width, height) bounds used to clip/filter predicted boxes
                when occlusion_grace_frames > 0.
        """
        from types import SimpleNamespace

        _ensure_lap_module()
        from ultralytics.trackers.byte_tracker import BYTETracker as _Ultrabytetracker

        self._ultra_cls = _Ultrabytetracker
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.track_buffer = int(track_buffer)
        self.match_thresh = float(match_thresh)
        self.frame_rate = int(frame_rate)
        self.occlusion_grace_frames = max(0, int(occlusion_grace_frames))
        self.frame_bounds = frame_bounds

        self._args = SimpleNamespace(
            track_high_thresh=self.track_high_thresh,
            track_low_thresh=self.track_low_thresh,
            new_track_thresh=self.new_track_thresh,
            track_buffer=self.track_buffer,
            match_thresh=self.match_thresh,
            fuse_score=True,
        )
        self._id_cursor: list[int] = [0]
        with _isolated_ultralytics_ids(self._id_cursor):
            self._tracker = self._ultra_cls(self._args, frame_rate=self.frame_rate)
        self._prev_centroids: Dict[int, Tuple[float, float]] = {}
        self._last_seen: Dict[int, int] = {}
        self._velocity_initialized_ids: Set[int] = set()
        self._frame_count: int = 0
        logger.info(
            "TwoStageByteTracker initialised (high_thresh=%.2f, low_thresh=%.2f, new=%.2f, buffer=%d, grace=%d)",
            self.track_high_thresh,
            self.track_low_thresh,
            self.new_track_thresh,
            self.track_buffer,
            self.occlusion_grace_frames,
        )

    def reset(self) -> None:
        """Reset internal Kalman tracker state cleanly between independent sequences."""
        self._id_cursor[0] = 0
        with _isolated_ultralytics_ids(self._id_cursor):
            self._tracker = self._ultra_cls(self._args, frame_rate=self.frame_rate)
        self._prev_centroids.clear()
        self._last_seen.clear()
        self._velocity_initialized_ids.clear()
        self._frame_count = 0

    def has_motion_history(self, track_id: int) -> bool:
        """Return True iff the track had a prior observation before its latest update."""
        return int(track_id) in self._velocity_initialized_ids

    def update(self, detections: List[BoundingBox]) -> List[TrackItem]:
        """Update tracker with detections for current frame.

        Args:
            detections: List of BoundingBox tuples (x1, y1, x2, y2, confidence, class_id).

        Returns:
            List of TrackItem dataclasses for all confirmed, active tracks.
        """
        try:
            return self._update(detections)
        except Exception as exc:
            raise ModelInferenceError(
                f"TwoStageByteTracker.update() failed unexpectedly: {exc}"
            ) from exc

    def _update(self, detections: List[BoundingBox]) -> List[TrackItem]:
        self._frame_count += 1
        adapter = _DetResultsAdapter(detections)
        with _isolated_ultralytics_ids(self._id_cursor):
            raw_tracks = self._tracker.update(adapter)

        items: List[TrackItem] = []
        active_tids: set[int] = set()
        self._velocity_initialized_ids.clear()

        for row in raw_tracks:
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            tid = int(row[4])
            active_tids.add(tid)
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            if tid in self._prev_centroids:
                prev_cx, prev_cy = self._prev_centroids[tid]
                vx = cx - prev_cx
                vy = cy - prev_cy
                self._velocity_initialized_ids.add(tid)
            else:
                vx = 0.0
                vy = 0.0

            self._prev_centroids[tid] = (cx, cy)
            self._last_seen[tid] = self._frame_count

            items.append(
                TrackItem(
                    track_id=tid,
                    bbox=(x1, y1, x2, y2),
                    centroid=(cx, cy),
                    velocity=(vx, vy),
                )
            )

        if self.occlusion_grace_frames > 0:
            for strack in getattr(self._tracker, "lost_stracks", []):
                tid = int(getattr(strack, "track_id", -1))
                if tid < 0 or tid in active_tids:
                    continue
                frames_lost = self._frame_count - int(getattr(strack, "frame_id", self._frame_count))
                if 1 <= frames_lost <= self.occlusion_grace_frames:
                    xyxy = getattr(strack, "xyxy", None)
                    if xyxy is None or len(xyxy) < 4:
                        continue
                    x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
                    if x2 <= x1 or y2 <= y1:
                        continue
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    # Extract velocity from Kalman state [vx, vy] when available,
                    # falling back to finite centroid difference.
                    mean = getattr(strack, "mean", None)
                    if mean is not None and len(mean) >= 6:
                        vx, vy = float(mean[4]), float(mean[5])
                    elif tid in self._prev_centroids:
                        prev_cx, prev_cy = self._prev_centroids[tid]
                        vx = cx - prev_cx
                        vy = cy - prev_cy
                    else:
                        vx, vy = 0.0, 0.0

                    if self.frame_bounds is not None:
                        fw, fh = self.frame_bounds
                        # Axis-normalized margins (2.0% of width/height, min 10px) combined with
                        # motion-aware outward egress gating so parallel walkers / entering
                        # pedestrians near edges retain occlusion grace while exiting tracks
                        # or border-clipped boxes terminate immediately.
                        margin_x = max(10.0, fw * 0.020)
                        margin_y = max(10.0, fh * 0.020)
                        at_hard_border = (
                            x1 <= 2.0 or y1 <= 2.0 or x2 >= (fw - 2.0) or y2 >= (fh - 2.0)
                        )
                        outward_tol = 0.20
                        exiting_margin = (
                            (x1 <= margin_x and vx < -outward_tol)
                            or (x2 >= (fw - margin_x) and vx > outward_tol)
                            or (y1 <= margin_y and vy < -outward_tol)
                            or (y2 >= (fh - margin_y) and vy > outward_tol)
                        )
                        if at_hard_border or exiting_margin:
                            continue

                    self._prev_centroids[tid] = (cx, cy)
                    active_tids.add(tid)
                    items.append(
                        TrackItem(
                            track_id=tid,
                            bbox=(x1, y1, x2, y2),
                            centroid=(cx, cy),
                            velocity=(vx, vy),
                        )
                    )

        stale_cutoff = self._frame_count - (2 * self.track_buffer)
        stale_ids = [
            tid for tid, seen in self._last_seen.items() if seen < stale_cutoff
        ]
        for tid in stale_ids:
            self._prev_centroids.pop(tid, None)
            self._last_seen.pop(tid, None)

        return items


class BoTSORTTracker:
    """Production BoT-SORT Kalman tracker with direct XYWH state covariance (Aharon et al. 2022).

    Uses an 8-state XYWH Kalman filter and two-stage detection association,
    improving MOTA, IDF1, and HOTA in crowded scenes compared to XYAH ByteTrack.
    """

    def __init__(
        self,
        track_high_thresh: float = 0.16,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.14,
        track_buffer: int = 45,
        match_thresh: float = 0.88,
        proximity_thresh: float = 0.50,
        appearance_thresh: float = 0.25,
        gmc_method: str = "None",
        frame_rate: int = 10,
        fuse_score: bool = False,
    ) -> None:
        from types import SimpleNamespace

        _ensure_lap_module()
        from ultralytics.trackers.bot_sort import BOTSORT

        self._bot_cls = BOTSORT
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.track_buffer = int(track_buffer)
        self.match_thresh = float(match_thresh)
        self.proximity_thresh = float(proximity_thresh)
        self.appearance_thresh = float(appearance_thresh)
        self.gmc_method = str(gmc_method)
        self.frame_rate = max(1, int(frame_rate))
        self.fuse_score = bool(fuse_score)

        self._args = SimpleNamespace(
            track_high_thresh=self.track_high_thresh,
            track_low_thresh=self.track_low_thresh,
            new_track_thresh=self.new_track_thresh,
            track_buffer=self.track_buffer,
            match_thresh=self.match_thresh,
            proximity_thresh=self.proximity_thresh,
            appearance_thresh=self.appearance_thresh,
            with_reid=False,
            gmc_method=self.gmc_method,
            fuse_score=self.fuse_score,
        )
        self._id_cursor: list[int] = [0]
        with _isolated_ultralytics_ids(self._id_cursor):
            self._tracker = self._bot_cls(self._args, frame_rate=self.frame_rate)
        self._prev_centroids: Dict[int, Tuple[float, float]] = {}
        self._velocity_initialized_ids: Set[int] = set()
        logger.info(
            "BoTSORTTracker initialised (high=%.2f, low=%.2f, new=%.2f, buf=%d, match=%.2f, fps=%d)",
            self.track_high_thresh,
            self.track_low_thresh,
            self.new_track_thresh,
            self.track_buffer,
            self.match_thresh,
            self.frame_rate,
        )

    def reset(self) -> None:
        """Reset internal BoT-SORT tracker state cleanly between independent sequences."""
        self._id_cursor[0] = 0
        with _isolated_ultralytics_ids(self._id_cursor):
            self._tracker = self._bot_cls(self._args, frame_rate=self.frame_rate)
        self._prev_centroids.clear()
        self._velocity_initialized_ids.clear()

    def has_motion_history(self, track_id: int) -> bool:
        """Return True iff the track had a prior centroid observation before this frame."""
        return int(track_id) in self._velocity_initialized_ids

    def prune_live_history(self) -> set[int]:
        """Retain centroid history for active and recoverable identities."""
        retained = {
            int(track.track_id)
            for track in (*self._tracker.tracked_stracks, *self._tracker.lost_stracks)
        }
        for track_id in self._prev_centroids.keys() - retained:
            del self._prev_centroids[track_id]
        return retained

    def update(
        self,
        detections: List[BoundingBox],
        img: Optional[np.ndarray] = None,
    ) -> List[TrackItem]:
        """Update tracker with current frame detections and return TrackItem list."""
        try:
            adapter = _DetResultsAdapter(detections)
            with _isolated_ultralytics_ids(self._id_cursor):
                raw_tracks = self._tracker.update(adapter, img=img)
            items: List[TrackItem] = []
            self._velocity_initialized_ids.clear()
            for row in raw_tracks:
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                tid = int(row[4])
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                if tid in self._prev_centroids:
                    px, py = self._prev_centroids[tid]
                    vx, vy = cx - px, cy - py
                    self._velocity_initialized_ids.add(tid)
                else:
                    vx, vy = 0.0, 0.0
                self._prev_centroids[tid] = (cx, cy)
                items.append(
                    TrackItem(
                        track_id=tid,
                        bbox=(x1, y1, x2, y2),
                        centroid=(cx, cy),
                        velocity=(vx, vy),
                    )
                )
            return items
        except Exception as exc:
            raise ModelInferenceError(
                f"BoTSORTTracker.update() failed unexpectedly: {exc}"
            ) from exc
