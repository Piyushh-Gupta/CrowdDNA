"""Run experiment-only trackers against the exact same frozen detection observations."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict
from functools import wraps
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np

from crowdflow_dna import config
from crowdflow_dna.benchmark.metrics import compute_counting_metrics, evaluate_with_trackeval
from crowdflow_dna.detection.detector import BoundingBox
from crowdflow_dna.evaluation.perception import GroundTruthRecord, PerceptionEvaluator
from crowdflow_dna.pipeline import _match_track_confidences
from crowdflow_dna.tracking.tracker import BoTSORTTracker, TwoStageByteTracker
from scripts.audit_m97_perception import _associate, _detections, _score_crossings, _track
from scripts.compare_m7 import _ground_truth

Payload = dict[str, Any]
TRACKERS = {
    "frozen": {},
    "two_stage": {},
    "bot_high_014": {"track_high_thresh": .14},
    "bot_match_084": {"match_thresh": .84},
    "bot_match_092": {"match_thresh": .92},
    "bot_buffer_60": {"track_buffer": 60},
    "bot_fusion": {"fuse_score": True},
    "bot_unfused_iou": {},
}
DEVELOPMENT = ("MOT20-01", "MOT20-02", "PETS2009")
VALIDATION = ("MOT20-03", "MOT20-05")
HISTORICAL = dict(zip((*DEVELOPMENT, *VALIDATION), (0, 3, 12, 6, 9), strict=True))
PROXY_GATES = {"MOT20-03": [(0.26, 0.825), (0.82, 0.825)], "MOT20-05": [(0.25, 0.78), (0.80, 0.78)]}


def make_tracker(candidate: str, fps: float, step: int) -> BoTSORTTracker | TwoStageByteTracker:
    """Use the production wrapper settings, plus at most one BoT-SORT override."""
    settings = dict(
        track_high_thresh=config.TRACKER_HIGH_THRESH, track_low_thresh=config.TRACKER_LOW_THRESH,
        new_track_thresh=config.TRACKER_NEW_THRESH, track_buffer=config.TRACKER_BUFFER,
        match_thresh=config.TRACKER_MATCH_THRESH, frame_rate=max(1, round(fps / step)),
    )
    if candidate == "two_stage":
        return TwoStageByteTracker(**settings, occlusion_grace_frames=0)
    settings["fuse_score"] = config.TRACKER_FUSE_SCORE
    tracker = BoTSORTTracker(**(settings | TRACKERS[candidate]))
    if candidate == "bot_unfused_iou":
        use_unfused_iou(tracker)
    return tracker


def use_unfused_iou(tracker: BoTSORTTracker) -> None:
    """Isolate the association cost from the unconditional fusion in Ultralytics 8.1.29."""
    from ultralytics.trackers.utils.matching import iou_distance

    tracker._tracker.get_dists = iou_distance


def _trace_update(tracker: Any, detections: list[BoundingBox]) -> tuple[list[Any], Payload]:
    """Record existing association decisions without changing the solver."""
    from ultralytics.trackers.utils import matching

    inner = tracker._tracker
    states = {track.track_id: (track.state.name if hasattr(track.state, "name") else track.state, track.is_activated)
              for track in (*inner.tracked_stracks, *inner.lost_stracks)}
    original = matching.linear_assignment
    stages = []

    @wraps(original)
    def recorded(cost: np.ndarray, thresh: float) -> Any:
        matches, rejected_tracks, rejected_boxes = original(cost, thresh)
        stages.append({"shape": cost.shape, "cost_limit": thresh, "matched": len(matches),
                       "unmatched_tracks": len(rejected_tracks), "unmatched_boxes": len(rejected_boxes),
                       "unmatched_boxes_with_eligible_pair": sum(
                           bool(np.any(cost[:, column] <= thresh)) for column in rejected_boxes
                       ),
                       "boxes_without_eligible_pair": sum(
                           not bool(np.any(cost[:, column] <= thresh)) for column in rejected_boxes
                       )})
        return matches, rejected_tracks, rejected_boxes

    with patch.object(matching, "linear_assignment", recorded):
        tracks = tracker.update(detections)
    visible = {track.track_id for track in tracks}
    tentative = {track.track_id for track in inner.tracked_stracks if not track.is_activated}
    lost = {track.track_id for track in inner.lost_stracks}
    was_active = {identity for identity, (state, active) in states.items() if active and state == 1}
    was_lost = {identity for identity, (state, _) in states.items() if state == 2}
    was_tentative = {identity for identity, (state, active) in states.items() if not active and state == 1}
    source_by_index = {int(track.idx): int(track.track_id) for track in inner.tracked_stracks}
    return tracks, {
        "stages": dict(zip(("high", "low", "confirmation"), stages, strict=True)),
        "new": sorted((visible | tentative) - states.keys()),
        "confirmed": sorted(visible & was_tentative),
        "tentative_rejected": sorted(was_tentative - visible - tentative),
        "newly_lost": sorted(lost & was_active),
        "recovered": sorted(visible & was_lost),
        "retired_lost": sorted(was_lost - visible - lost),
        "source_to_track": source_by_index,
    }


def replay(
    cache: Payload, candidate: str, *, trace: bool = False,
    factory: Callable[[str, float, int], BoTSORTTracker | TwoStageByteTracker] = make_tracker,
) -> tuple[Payload, list[float], list[Payload]]:
    """Replay measured frames only, resetting identity state across input gaps."""
    step, fps = cache["step"], cache["fps"]
    tracker = factory(candidate, fps, step)
    identity_base, highest_id = 0, 0
    previous = None
    timeline, mot_rows, timings, diagnostics = [], [], [], []
    for entry in cache["frames"]:
        frame, timestamp = entry["frame"], entry["time_s"]
        valid = entry["detections"] is not None
        continuous = previous and frame == previous[0] + step and 0 < timestamp - previous[1] <= 1.75 * step / fps
        if previous and (not continuous or not valid):
            tracker = factory(candidate, fps, step)
            identity_base = highest_id
        previous = (frame, timestamp) if valid else None
        track_count = None
        if valid:
            boxes = [tuple(box) for box in entry["detections"]]
            start = perf_counter()
            if trace:
                tracks, state = _trace_update(tracker, boxes)
                diagnostics.append({"frame": frame, **state})
            else:
                tracks = tracker.update(boxes)
            timings.append((perf_counter() - start) * 1000)
            # Production discrete count is the number of distinct active IDs.
            track_count = len({track.track_id for track in tracks})
            confidences = _match_track_confidences(tracks, boxes)
            for track in tracks:
                x1, y1, x2, y2 = track.bbox
                identity = identity_base + track.track_id
                highest_id = max(highest_id, identity)
                mot_rows.append(dict(frame=frame, track_id=identity, x=round(x1, 2), y=round(y1, 2),
                                     w=round(max(0., x2-x1), 2), h=round(max(0., y2-y1), 2),
                                     conf=round(confidences[track.track_id] or 0., 4)))
        timeline.append(dict(source_frame_index=frame, timestamp_s=timestamp,
                             status="OK" if valid else "DETECTOR_ERROR", density_assisted_count=track_count))
    metadata = dict(width=cache["width"], height=cache["height"], fps=fps, sample_rate=step)
    return dict(timeline=timeline, mot_predictions=mot_rows, metadata=metadata), timings, diagnostics


def _score(cache: Payload, payload: Payload, truth: list[GroundTruthRecord]) -> Payload:
    ref_counts = Counter(row.frame_index for row in truth if not row.ignore)
    valid = [row for row in payload["timeline"] if row["status"] == "OK"]
    count, _ = compute_counting_metrics([
        (row["source_frame_index"], index, row["timestamp_s"], ref_counts[row["source_frame_index"]],
         row["density_assisted_count"]) for index, row in enumerate(valid)
    ])
    tracking = evaluate_with_trackeval([_track(row) for row in payload["mot_predictions"]], truth,
                                       [row["source_frame_index"] for row in valid])
    if tracking is None:
        raise RuntimeError("TrackEval required")
    return {"count": asdict(count), "tracking": tracking, "invalid": len(cache["frames"]) - len(valid)}


def _historical(cache_dir: Path, sequence: str) -> tuple[Payload, Payload]:
    saved = json.loads((cache_dir / f"{sequence}--discrete_tracking--{HISTORICAL[sequence]}.json").read_text(encoding="utf8"))
    meta = saved["metadata"]
    cache = {
        "sequence": sequence, "width": meta["width"], "height": meta["height"], "fps": meta["fps"],
        "step": meta["sample_rate"], "frames": [
            {"frame": row["source_frame_index"], "time_s": row["timestamp_s"],
             "detections": None if row["status"] == "DETECTOR_ERROR" else boxes}
            for row, boxes in zip(saved["timeline"], saved["raw_detections"], strict=True)
        ],
    }
    return cache, saved


def _manual_labels(mot: Path, pets: Path) -> Payload:
    labels = json.loads(mot.read_text(encoding="utf-8-sig"))
    manual = json.loads(pets.read_text(encoding="utf-8-sig"))
    labels["PETS2009"] = {
        "line": [(x / 768, y / 576) for x, y in manual["geometry_pixels"]["line"]],
        "ambiguous": [],
        "crossings": [(item["subject"], item["type"].replace("→", "to"), item["first"], item["last"], 0, 1)
                      for item in manual["matched"]],
    }
    return labels


def _proxy_labels(
    sequence: str, payload: Payload, truth: list[GroundTruthRecord], line: list[tuple[float, float]] | None = None,
) -> Payload:
    annotated = {row["source_frame_index"] for row in payload["timeline"] if row["status"] == "OK"}
    mot = []
    for row in truth:
        if row.ignore or row.frame_index not in annotated:
            continue
        x1, y1, x2, y2 = row.bbox
        mot.append(dict(frame=row.frame_index, track_id=row.track_id, x=x1, y=y1,
                        w=x2-x1, h=y2-y1, conf=1.))
    points = PROXY_GATES[sequence] if line is None else line
    (x1, y1), (x2, y2) = points
    labels = {"line": points, "position_axis": int(abs(y2-y1) > abs(x2-x1)),
              "crossings": [], "ambiguous": []}
    oracle = _score_crossings(payload | {"mot_predictions": mot}, labels)
    step = payload["metadata"]["sample_rate"]
    labels["crossings"] = [
        (str(i), direction, frame-step, frame+step, x_position-.035, x_position+.035)
        for i, (frame, direction, x_position) in enumerate(oracle["predictions"])
    ]
    return labels


def _target_trace(cache: Payload, payload: Payload, trace: list[Payload], truth: list[GroundTruthRecord]) -> list[Payload]:
    gt_by_frame: dict[int, list[GroundTruthRecord]] = defaultdict(list)
    tracks: dict[int, list[Payload]] = defaultdict(list)
    for row in truth:
        if not row.ignore:
            gt_by_frame[row.frame_index].append(row)
    for row in payload["mot_predictions"]:
        tracks[row["frame"]].append(row)
    results = []
    for entry, states in zip(cache["frames"], trace, strict=True):
        frame = entry["frame"]
        det = _detections(frame, entry["detections"])
        gt = gt_by_frame[frame]
        det_match, _ = _associate(gt, det, .30)
        trk_match, _ = _associate(gt, [_track(row) for row in tracks[frame]], .30)
        target = det_match.get(19)
        index = next((i for i, row in enumerate(det) if row is target), None)
        track = trk_match.get(19)
        results.append({"frame": frame, "matched_detector_conf": target.confidence if target else None,
                        "internal_detection_track": states["source_to_track"].get(index),
                        "visible_track": track.track_id if track else None, **states})
    return results


def main() -> None:
    """Replay a fixed partition and save benchmark evidence to a local directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development", "validation"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--mot-root", type=Path, required=True)
    parser.add_argument("--pets-gt", type=Path, required=True)
    parser.add_argument("--manual-mot", type=Path, required=True)
    parser.add_argument("--manual-pets", type=Path, required=True)
    parser.add_argument("--candidate", choices=TRACKERS, action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    development = args.phase == "development"
    if not development and not args.candidate:
        parser.error("Specify the development shortlist for locked validation")
    candidates = list(dict.fromkeys(["frozen", *(args.candidate or TRACKERS)]))
    labels = _manual_labels(args.manual_mot, args.manual_pets)
    result = {}
    for name in DEVELOPMENT if development else VALIDATION:
        path = args.cache / f"{name}.json"
        raw = path.read_bytes()
        cache = json.loads(raw)
        if cache["sequence"] != name or cache["step"] != 3 or cache["frames"][0]["frame"] != (1 if development else 91):
            raise ValueError(f"Incorrect source partition: {name}")
        # Keep the first 90 source frames isolated for historical reproduction.
        cache["frames"] = [row for row in cache["frames"] if row["frame"] >= 91]
        truth = _ground_truth(name, args.pets_gt, args.mot_root)
        historical, m7 = _historical(args.historical, name)
        frame_by_number = {row["frame"]: row for row in cache["frames"]}
        known = [r for r in truth if r.frame_index in frame_by_number and frame_by_number[r.frame_index]["detections"] is not None]
        observed = [_detections(row["frame"], row["detections"]) for row in cache["frames"] if row["detections"] is not None]
        result[name] = {"cache_sha256": hashlib.sha256(raw).hexdigest(), "frames": len(cache["frames"]),
                        "detector": asdict(PerceptionEvaluator().evaluate_detections(
                            [item for boxes in observed for item in boxes], known)),
                        "candidates": {}}
        proxy = None
        for candidate in candidates:
            replay(cache, candidate)  # warm Python/BLAS/assignment before measuring socket-free replay
            run_times, timed_p95 = [], []
            for _ in range(3):
                start = perf_counter()
                payload, timings, _ = replay(cache, candidate)
                run_times.append((perf_counter() - start) * 1000)
                timed_p95.append(float(np.percentile(timings, 95)))
            prior, _, trace = replay(historical, candidate, trace=name == "PETS2009")
            if candidate == "frozen" and prior["mot_predictions"] != m7["mot_predictions"]:
                raise ValueError(f"Frozen tracker diverged from the historical capture for {name}")
            scores = _score(cache, payload, truth)
            scores["runtime"] = {"median_replay_ms": median(run_times), "tracker_p95_ms": median(timed_p95)}
            if not development:
                if proxy is None:
                    proxy = _proxy_labels(name, payload, truth)
                scores["bbox_oracle_crossings"] = _score_crossings(payload, proxy)
            if name in labels:
                scores["historical_crossings"] = _score_crossings(prior, labels[name])
            if trace:
                scores["pets_trace"] = _target_trace(historical, prior, trace, truth)
            result[name]["candidates"][candidate] = scores
            print(name, candidate, scores["count"]["wape"], scores["tracking"]["hota"], scores["tracking"]["idf1"], flush=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
