"""Movement, trajectory, and crowd flow analytics for CrowdDNA M3.4.

Provides pixel velocities, heading angles, trajectory consistency, virtual counting lines,
bidirectional flow rates, counter-flow detection, and movement divergence analysis.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from crowdflow_dna.measurement.schemas import (
    LineCrossingEvent,
    VirtualLineMeasurement,
)

logger = logging.getLogger(__name__)


def _segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> Tuple[bool, float]:
    """Tests if segment p1->p2 intersects segment q1->q2 using 2D cross products.

    Returns:
        (intersects, orientation):
            intersects: True if the segments strictly cross each other.
            orientation: Signed scalar representing crossing direction relative to q1->q2.
    """
    def cross_2d(v1: Tuple[float, float], v2: Tuple[float, float]) -> float:
        return v1[0] * v2[1] - v1[1] * v2[0]

    r = (p2[0] - p1[0], p2[1] - p1[1])
    s = (q2[0] - q1[0], q2[1] - q1[1])
    q_minus_p = (q1[0] - p1[0], q1[1] - p1[1])

    r_cross_s = cross_2d(r, s)
    if abs(r_cross_s) < 1e-9:
        return False, 0.0  # Parallel or collinear

    t = cross_2d(q_minus_p, s) / r_cross_s
    u = cross_2d(q_minus_p, r) / r_cross_s

    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        # Determine orientation (+1 if crossing from right-to-left of line q, -1 otherwise)
        orientation = 1.0 if r_cross_s > 0 else -1.0
        return True, orientation

    return False, 0.0


class VirtualCountingLine:
    """Represents a virtual counting line segment in the camera plane."""

    def __init__(
        self,
        line_id: str,
        name: str,
        start_point: Tuple[float, float],
        end_point: Tuple[float, float],
    ) -> None:
        """Initializes a virtual counting line.

        Args:
            line_id: Unique string identifier.
            name: Human-readable name (e.g., 'North Gate Egress').
            start_point: (x, y) coordinates of segment start.
            end_point: (x, y) coordinates of segment end.
        """
        self.line_id = str(line_id)
        self.name = str(name)
        self.p1 = (float(start_point[0]), float(start_point[1]))
        self.p2 = (float(end_point[0]), float(end_point[1]))
        self.in_count = 0
        self.out_count = 0
        self._crossed_pairs: Set[Tuple[int, int]] = set()  # (track_id, frame_index)

    def check_crossing(
        self,
        track_id: int,
        prev_pos: Tuple[float, float],
        curr_pos: Tuple[float, float],
        frame_index: int,
        timestamp_s: float,
    ) -> Optional[LineCrossingEvent]:
        """Checks if a pedestrian trajectory segment crossed this counting line."""
        pair_key = (track_id, frame_index)
        if pair_key in self._crossed_pairs:
            return None

        intersects, orientation = _segments_intersect(prev_pos, curr_pos, self.p1, self.p2)
        if intersects:
            self._crossed_pairs.add(pair_key)
            direction = 1 if orientation > 0 else -1
            if direction > 0:
                self.in_count += 1
            else:
                self.out_count += 1

            return LineCrossingEvent(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                track_id=track_id,
                line_id=self.line_id,
                direction=direction,
                entry_point=prev_pos,
                exit_point=curr_pos,
            )
        return None

    def get_measurement(self, time_window_s: float = 1.0) -> VirtualLineMeasurement:
        """Returns the current measurement snapshot for this line."""
        net = self.in_count - self.out_count
        rate = float((self.in_count + self.out_count) / max(1e-3, time_window_s))
        return VirtualLineMeasurement(
            line_id=self.line_id,
            line_name=self.name,
            in_count=self.in_count,
            out_count=self.out_count,
            net_flow=net,
            flow_rate_per_sec=round(rate, 2),
        )


class FlowAnalytics:
    """Computes comprehensive movement and flow analytics across frames."""

    def __init__(
        self,
        fps: float = 25.0,
        virtual_lines: Optional[Sequence[VirtualCountingLine]] = None,
    ) -> None:
        """Initializes the flow analytics engine.

        Args:
            fps: Frame rate of the video feed.
            virtual_lines: Optional list of virtual counting lines.
        """
        self.fps = max(0.1, float(fps))
        self.dt = 1.0 / self.fps
        self._virtual_lines: Dict[str, VirtualCountingLine] = {}
        if virtual_lines:
            for vline in virtual_lines:
                self.add_line(vline)

        # Track trajectory history: track_id -> list of (frame, (cx, cy), timestamp)
        self._track_history: Dict[int, List[Tuple[int, Tuple[float, float], float]]] = {}
        self._max_history_len = 150  # ~6 seconds of history at 25 fps

    def add_line(self, line: VirtualCountingLine) -> None:
        """Registers a virtual counting line."""
        self._virtual_lines[line.line_id] = line

    def update_frame(
        self,
        frame_index: int,
        tracks: Sequence[Any],
        timestamp_s: Optional[float] = None,
    ) -> List[LineCrossingEvent]:
        """Updates trajectory history and checks for virtual line crossings.

        Args:
            frame_index: Current frame index.
            tracks: Sequence of active track objects with track_id and bbox.
            timestamp_s: Timestamp in seconds.

        Returns:
            List of LineCrossingEvent occurrences detected in this frame.
        """
        t_s = float(frame_index / self.fps) if timestamp_s is None else float(timestamp_s)
        crossing_events: List[LineCrossingEvent] = []

        active_ids: Set[int] = set()

        for trk in tracks:
            tid = getattr(trk, "track_id", None)
            bbox = getattr(trk, "bbox", None)
            if tid is None or bbox is None:
                continue

            tid = int(tid)
            active_ids.add(tid)

            # Ground contact point
            cx = (bbox[0] + bbox[2]) / 2.0
            feet_y = bbox[3]
            curr_pos = (cx, feet_y)

            history = self._track_history.setdefault(tid, [])
            if history:
                prev_frame, prev_pos, prev_time = history[-1]
                # Only check crossing if consecutive or close frames (<= 5 frames apart)
                if 1 <= (frame_index - prev_frame) <= 5:
                    for line in self._virtual_lines.values():
                        event = line.check_crossing(tid, prev_pos, curr_pos, frame_index, t_s)
                        if event:
                            crossing_events.append(event)

            history.append((frame_index, curr_pos, t_s))
            if len(history) > self._max_history_len:
                history.pop(0)

        # Clean up stale tracks not seen in last 100 frames
        stale_threshold = frame_index - 100
        to_remove = [
            tid for tid, hist in self._track_history.items()
            if hist and hist[-1][0] < stale_threshold
        ]
        for tid in to_remove:
            del self._track_history[tid]

        return crossing_events

    def compute_trajectory_consistency(self, track_id: int) -> float:
        """Computes trajectory straightness ratio: net displacement / cumulative path length.

        Returns:
            Ratio in [0.0, 1.0]. 1.0 indicates perfectly straight movement.
        """
        hist = self._track_history.get(track_id, [])
        if len(hist) < 3:
            return 1.0

        p_start = np.array(hist[0][1])
        p_end = np.array(hist[-1][1])
        net_disp = float(np.linalg.norm(p_end - p_start))

        # Cumulative path length
        path_len = 0.0
        for i in range(1, len(hist)):
            step = float(np.linalg.norm(np.array(hist[i][1]) - np.array(hist[i-1][1])))
            path_len += step

        if path_len < 1e-4:
            return 1.0
        return float(min(1.0, max(0.0, net_disp / path_len)))

    def compute_spatial_velocity_divergence(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
    ) -> float:
        """Estimates macroscopic spatial divergence of the velocity field.

        A positive divergence indicates spreading/dispersing crowd flow;
        negative divergence indicates crowd convergence/compression.

        Args:
            positions: (N, 2) array of pedestrian positions (px).
            velocities: (N, 2) array of pedestrian velocity vectors (px/s).

        Returns:
            Estimated scalar divergence (1/s).
        """
        if len(positions) < 4:
            return 0.0

        # Compute centroid expansion rate: d/dt(Var(positions))
        centroid = np.mean(positions[:, :2], axis=0)
        r = positions[:, :2] - centroid
        r_sq = np.sum(r ** 2, axis=1)
        mean_r_sq = np.mean(r_sq)

        if mean_r_sq < 1e-3:
            return 0.0

        # Divergence proxy: sum(r_i . v_i) / sum(||r_i||^2)
        r_dot_v = np.sum(r * velocities[:, :2], axis=1)
        div = float(np.sum(r_dot_v) / (len(positions) * mean_r_sq))
        return div

    def get_line_measurements(self, duration_s: float = 1.0) -> Dict[str, VirtualLineMeasurement]:
        """Returns measurements for all registered virtual lines."""
        return {
            lid: line.get_measurement(time_window_s=duration_s)
            for lid, line in self._virtual_lines.items()
        }
