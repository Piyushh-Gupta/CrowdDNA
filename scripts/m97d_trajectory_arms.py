"""Independent, measured-evidence trajectory experiments for cached BoT-SORT replay."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import Any
from unittest.mock import patch

import numpy as np

from crowdflow_dna import config
from crowdflow_dna.detection.detector import BoundingBox
from crowdflow_dna.evaluation.perception import compute_iou_matrix
from crowdflow_dna.schemas import TrackItem
from crowdflow_dna.tracking.tracker import BoTSORTTracker
from scripts.benchmark_m97b_tracker import make_tracker

ARMS = ("frozen", "confirm_065", "confirm_078", "measured_motion", "bounded_reconnect")
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Observation:
    """Two consecutive detector boxes, or one box for a new observation."""

    frame: int
    box: Box
    prior: Box | None

    def predicted(self, elapsed: int) -> Box:
        """Project for association only. The projection never becomes a measured position."""
        x1, y1, x2, y2 = self.box
        if self.prior is None:
            return self.box
        px1, py1, px2, py2 = self.prior
        dx, dy = (x1+x2-px1-px2)/2, (y1+y2-py1-py2)/2
        limit = .60 * max(1., y2-y1)
        scale = min(1., limit / max(limit, float(np.hypot(dx, dy))))
        dx, dy = dx * elapsed * scale, dy * elapsed * scale
        return x1+dx, y1+dy, x2+dx, y2+dy


class MeasuredBoTSORT(BoTSORTTracker):
    """Wrap the pinned tracker with a single experiment selected at construction."""

    def __init__(self, arm: str, fps: float, step: int) -> None:
        super().__init__(
            track_high_thresh=config.TRACKER_HIGH_THRESH, track_low_thresh=config.TRACKER_LOW_THRESH,
            new_track_thresh=config.TRACKER_NEW_THRESH, track_buffer=config.TRACKER_BUFFER,
            match_thresh=config.TRACKER_MATCH_THRESH, frame_rate=max(1, round(fps / step)),
            fuse_score=config.TRACKER_FUSE_SCORE,
        )
        self.arm = arm
        self.actions: Counter[str] = Counter()
        self.evidence: dict[int, Observation] = {}
        self.aliases: dict[int, int] = {}
        self.raw_by_identity: dict[int, int] = {}
        self.identities = 0

    def reset(self) -> None:
        """Discard all experimental evidence at a hard source boundary."""
        super().reset()
        self.evidence.clear()
        self.aliases.clear()
        self.raw_by_identity.clear()
        self.identities = 0

    def _confirmation(self, detections: list[BoundingBox], image: np.ndarray | None) -> list[TrackItem]:
        from ultralytics.trackers.utils import matching

        original = matching.linear_assignment
        limit = .65 if self.arm == "confirm_065" else .78
        calls = 0

        def match(cost: np.ndarray, thresh: float) -> Any:
            nonlocal calls
            calls += 1
            if calls != 3:
                return original(cost, thresh)
            if thresh != .70:
                raise RuntimeError("The pinned confirmation pass changed")
            matched = original(cost, limit)
            self.actions["confirmation_matches"] += len(matched[0])
            return matched

        with patch.object(matching, "linear_assignment", match):
            tracks = super().update(detections, img=image)
        if calls != 3:
            raise RuntimeError("The pinned association stages changed")
        return tracks

    def _motion(self, detections: list[BoundingBox], image: np.ndarray | None) -> list[TrackItem]:
        original = self._tracker.get_dists
        first_pass = True

        def distance(tracks: list[Any], boxes: list[Any]) -> np.ndarray:
            nonlocal first_pass
            original_cost = original(tracks, boxes)
            if not first_pass:
                return original_cost
            first_pass = False
            if not tracks or not boxes:
                return original_cost
            expected = np.asarray([box.xyxy for box in boxes])
            centers = (expected[:, :2] + expected[:, 2:]) / 2
            for i, track in enumerate(tracks):
                history = self.evidence.get(track.track_id)
                if history is None or history.prior is None or history.frame != self._tracker.frame_id-1:
                    continue
                x1, y1, x2, y2 = history.predicted(1)
                target = ((x1+x2)/2, (y1+y2)/2)
                error = np.linalg.norm(centers-target, axis=1) / max(1., y2-y1)
                original_cost[i] += .08 * np.minimum(1., error)
                self.actions["motion_rows"] += 1
            return original_cost

        with patch.object(self._tracker, "get_dists", distance):
            return super().update(detections, img=image)

    def _measured_boxes(self, tracks: list[TrackItem], detections: list[BoundingBox]) -> dict[int, Box]:
        inner = self._tracker
        indices = {item.track_id: int(item.idx) for item in inner.tracked_stracks
                   if item.frame_id == inner.frame_id and item.is_activated}
        pairs = [(track, detections[indices[track.track_id]][:4]) for track in tracks
                 if 0 <= indices.get(track.track_id, -1) < len(detections)]
        if not pairs:
            return {}
        measured = np.asarray([box for _, box in pairs])
        proposed = np.asarray([track.bbox for track, _ in pairs])
        top = np.maximum(measured[:, :2], proposed[:, :2])
        bottom = np.minimum(measured[:, 2:], proposed[:, 2:])
        intersection = np.prod(np.maximum(0, bottom-top), axis=1)
        union = np.prod(measured[:, 2:]-measured[:, :2], axis=1) + np.prod(proposed[:, 2:]-proposed[:, :2], axis=1)
        supported = (intersection > 0) & (3*intersection >= union)
        return {track.track_id: box for (track, box), accepted in zip(pairs, supported, strict=True)
                if accepted}

    def _remember(self, current: dict[int, Box]) -> None:
        frame = self._tracker.frame_id
        for identity, box in current.items():
            previous = self.evidence.get(identity)
            prior = previous.box if previous and previous.frame == frame-1 else None
            self.evidence[identity] = Observation(frame, box, prior)
        self.evidence = {identity: row for identity, row in self.evidence.items() if frame-row.frame < 3}

    def _reconnect(self, tracks: list[TrackItem], measured: dict[int, Box]) -> list[TrackItem]:
        inner = self._tracker
        active = {track.track_id for track in tracks}
        tentative_births = {track.track_id for track in inner.tracked_stracks
                            if track.start_frame >= inner.frame_id-1 and track.track_id not in self.aliases}
        prior = {identity: row for identity, row in self.evidence.items()
                 if identity not in active and identity in self.aliases}
        for retired, successor in unique_reconnections(prior, measured, tentative_births, inner.frame_id):
            elapsed = inner.frame_id-prior[retired].frame
            self.aliases[successor] = self.aliases.pop(retired)
            self.evidence.pop(retired)
            self.actions["adjacent_links" if elapsed == 1 else "gap_links"] += 1
        for identity in sorted(active):
            if identity not in self.aliases:
                self.identities += 1
                self.aliases[identity] = self.identities
        retained = {track.track_id for track in (*inner.tracked_stracks, *inner.lost_stracks)}
        self.aliases = {raw: canonical for raw, canonical in self.aliases.items() if raw in retained}
        self.raw_by_identity = {canonical: raw for raw, canonical in self.aliases.items()}
        return [replace(track, track_id=self.aliases[track.track_id]) for track in tracks]

    def update(self, detections: list[BoundingBox], img: np.ndarray | None = None) -> list[TrackItem]:
        """Return detector-backed tracker outputs only, with an optional identity repair."""
        if self.arm.startswith("confirm_"):
            return self._confirmation(detections, img)
        tracks = self._motion(detections, img) if self.arm == "measured_motion" else super().update(detections, img=img)
        measured = self._measured_boxes(tracks, detections)
        output = self._reconnect(tracks, measured) if self.arm == "bounded_reconnect" else tracks
        self._remember(measured)
        return output

    def has_motion_history(self, track_id: int) -> bool:
        """Preserve the underlying motion-history qualification after identity remapping."""
        if self.arm == "bounded_reconnect":
            raw = self.raw_by_identity.get(track_id)
            return raw is not None and super().has_motion_history(raw)
        return super().has_motion_history(track_id)


def unique_reconnections(
    previous: dict[int, Observation], measured: dict[int, Box], new: set[int], frame: int,
) -> list[tuple[int, int]]:
    """Match mutual best endpoints with .50 predicted-box IoU and .10 separation."""
    previous = {identity: row for identity, row in previous.items()
                if row.prior is not None and 1 <= frame-row.frame <= 3}
    if not previous or not measured:
        return []
    old_ids, current_ids = list(previous), list(measured)
    positions = np.asarray([row.predicted(frame-row.frame) for row in previous.values()])
    overlaps = compute_iou_matrix(positions, np.asarray(list(measured.values())))
    links = []
    for i, row in enumerate(overlaps):
        j = int(row.argmax())
        value, column = row[j], overlaps[:, j]
        other_row = max(np.delete(row, j), default=0.)
        other_column = max(np.delete(column, i), default=0.)
        if (current_ids[j] in new and value >= .50 and value-other_row >= .10
                and value-other_column >= .10):
            links.append((old_ids[i], current_ids[j]))
    return links


def make_arm(arm: str, fps: float, step: int) -> BoTSORTTracker:
    """Reuse the frozen wrapper unchanged for the reference arm."""
    if arm == "frozen":
        tracker = make_tracker(arm, fps, step)
        assert isinstance(tracker, BoTSORTTracker)
        return tracker
    return MeasuredBoTSORT(arm, fps, step)
