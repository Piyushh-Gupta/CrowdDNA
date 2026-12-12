"""Rank trajectory candidates on development and score the frozen shortlist on validation."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from uuid import UUID

import numpy as np
from scipy.optimize import linear_sum_assignment

from crowdflow_dna.api.operational_measurement import OperationalEvaluator, footpoints
from crowdflow_dna.api.operational_models import Shape
from crowdflow_dna.evaluation.perception import GroundTruthRecord
from crowdflow_dna.tracking.tracker import BoTSORTTracker
from scripts.audit_m97_perception import _score_crossings
from scripts.benchmark_m97b_tracker import (
    DEVELOPMENT, PROXY_GATES, VALIDATION, Payload, _historical, _manual_labels, _proxy_labels, _score, replay,
)
from scripts.compare_m7 import _ground_truth
from scripts.m97d_trajectory_arms import ARMS, MeasuredBoTSORT, make_arm
from scripts.score_m97c_detectors import LINES, _block_errors, _paired_intervals

DwellInterval = tuple[str, int, int, float, float]
Rect = tuple[float, float, float, float]


def _read(path: Path) -> Payload:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _points(payload: Payload) -> dict[int, dict[int, tuple[float, float]]]:
    metadata = payload["metadata"]
    groups: dict[int, list[Payload]] = defaultdict(list)
    for row in payload["mot_predictions"]:
        groups[row["frame"]].append(row)
    return {frame: footpoints(tracks, metadata["width"], metadata["height"]) for frame, tracks in groups.items()}


def dwell_score(payload: Payload, bounds: Rect, intervals: list[DwellInterval], radius: float) -> Payload:
    """Score supported person-time over observed intervals using one anchor per subject."""
    x1, y1, x2, y2 = bounds
    zone = Shape(id=UUID(int=1), name="Observed dwell", kind="zone", points=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
    fps, step = (payload["metadata"][key] for key in ("fps", "sample_rate"))
    points = _points(payload)
    timestamps = {row["source_frame_index"]: row["timestamp_s"] for row in payload["timeline"]
                  if row["status"] != "DETECTOR_ERROR"}
    by_start: dict[int, list[DwellInterval]] = defaultdict(list)
    for interval in intervals:
        by_start[interval[1]].append(interval)
    results = []
    for first, starting in by_start.items():
        choices = points.get(first, {})
        identities = list(choices)
        distances = np.asarray([
            [hypot(x-choices[identity][0], y-choices[identity][1]) for identity in identities]
            for _, _, _, x, y in starting
        ]).reshape(len(starting), len(identities))
        eligible = distances <= radius
        indices, cols = linear_sum_assignment(eligible * (1 + min(eligible.shape) - distances), maximize=True)
        anchors = {int(i): identities[j] for i, j in zip(indices, cols, strict=True) if eligible[i, j]}
        for i, (label, _, last, _, _) in enumerate(starting):
            engine = OperationalEvaluator([zone], UUID(int=2))
            identity = anchors.get(i)
            observations = 0
            for frame in range(first, last+1, step):
                point = points.get(frame, {}).get(identity) if identity is not None else None
                observations += int(point is not None)
                engine.observe(frame=frame, ordinal=frame, epoch=0, time=timestamps.get(frame, (frame-1)/fps),
                               step=step, max_gap=1.75*step/fps, valid=frame in timestamps,
                               points={identity: point} if point is not None else {})
            expected = (last-first)/fps
            actual = engine.metrics[0].person_seconds
            results.append(dict(label=label, first=first, last=last, track=identity, expected_s=expected,
                                measured_s=actual, abs_error=abs(actual-expected), observations=observations))
    return dict(mae_s=mean(row["abs_error"] for row in results) if results else None, intervals=len(results),
                missing_start=sum(row["track"] is None for row in results), rows=results)


def _proxy_dwell(
    payload: Payload, truth: list[GroundTruthRecord], gate: list[tuple[float, float]],
) -> tuple[Rect, list[DwellInterval]]:
    (ax, ay), (bx, by) = gate
    if abs(by-ay) > abs(bx-ax):
        bounds = (max(0., ax-.07), min(ay, by), min(1., ax+.07), max(ay, by))
    else:
        bounds = (min(ax, bx), max(0., ay-.07), max(ax, bx), min(1., ay+.07))
    x1, y1, x2, y2 = bounds
    frames = {row["source_frame_index"] for row in payload["timeline"] if row["status"] != "DETECTOR_ERROR"}
    width, height, step = (payload["metadata"][key] for key in ("width", "height", "sample_rate"))
    groups: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for row in truth:
        if not row.ignore and row.visibility >= .50 and row.frame_index in frames:
            x = (row.bbox[0]+row.bbox[2])/(2*width)
            y = row.bbox[3]/height
            if x1+.008 < x < x2-.008 and y1+.008 < y < y2-.008:
                groups[row.track_id].append((row.frame_index, x, y))
    intervals = []
    for identity, observations in groups.items():
        segment: list[tuple[int, float, float]] = []
        for observation in sorted(observations):
            if segment and observation[0] != segment[-1][0]+step:
                _save_interval(intervals, segment, identity)
                segment = []
            segment.append(observation)
        _save_interval(intervals, segment, identity)
    return bounds, sorted(intervals, key=lambda row: (row[1], row[0]))


def _save_interval(intervals: list[DwellInterval], segment: list[tuple[int, float, float]], identity: int) -> None:
    if len(segment) >= 4:
        first, x, y = segment[0]
        intervals.append((f"gt-{identity}", first, segment[-1][0], x, y))


def _measure(cache: Payload, arm: str) -> tuple[Payload, Payload]:
    timings, walls = [], []
    created: list[MeasuredBoTSORT] = []

    def factory(name: str, fps: float, step: int) -> BoTSORTTracker:
        tracker = make_arm(name, fps, step)
        if isinstance(tracker, MeasuredBoTSORT):
            created.append(tracker)
        return tracker

    for _ in range(3):
        created.clear()
        start = perf_counter()
        payload, stage, _ = replay(cache, arm, factory=factory)
        walls.append((perf_counter()-start)*1000)
        timings.append(float(np.percentile(stage, 95)))
    actions: dict[str, int] = defaultdict(int)
    for tracker in created:
        for key, value in tracker.actions.items():
            actions[key] += value
    return payload, dict(tracker_p95_ms=median(timings), replay_wall_ms=median(walls), actions=dict(actions))


def _rank(results: Payload) -> list[Payload]:
    groups = (("MOT20-01", "MOT20-02"), ("PETS2009",))
    rankings = []
    for arm in ARMS[1:]:
        deltas = []
        guard = True
        for group in groups:
            base = [results[name]["frozen"] for name in group]
            candidates = [results[name][arm] for name in group]
            weights = [row["count"]["total_gt_count"] for row in base]
            wape = float(np.average([c["count"]["wape"]-b["count"]["wape"]
                                    for b, c in zip(base, candidates, strict=True)], weights=weights))
            hota, idf1 = (mean(c["tracking"][key]-b["tracking"][key]
                               for b, c in zip(base, candidates, strict=True)) for key in ("hota", "idf1"))
            crossing = mean((c["crossings"]["f1"] or 0)-(b["crossings"]["f1"] or 0)
                            for b, c in zip(base, candidates, strict=True))
            dwell = mean(c["dwell"]["mae_s"]-b["dwell"]["mae_s"] for b, c in zip(base, candidates, strict=True))
            guard &= wape <= 1.0000001 and min(hota, idf1) >= -.0100001
            deltas.append(dict(wape=wape, hota=hota, idf1=idf1, crossing_f1=crossing, dwell_mae_s=dwell))
        rankings.append(dict(arm=arm, guard=guard, groups=deltas))
    return sorted(rankings, key=lambda row: (not row["guard"], -mean(x["crossing_f1"] for x in row["groups"]),
                                             -mean(x["idf1"] for x in row["groups"]),
                                             mean(x["dwell_mae_s"] for x in row["groups"])))


def main() -> None:
    """Read matching frozen caches and isolate one arm at a time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development", "validation"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--mot-root", type=Path, required=True)
    parser.add_argument("--pets-gt", type=Path, required=True)
    parser.add_argument("--manual-mot", type=Path, required=True)
    parser.add_argument("--manual-pets", type=Path, required=True)
    parser.add_argument("--shortlist", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    development = args.phase == "development"
    arms = ARMS if development else ("frozen", _read(args.shortlist)["arm"])
    labels = _manual_labels(args.manual_mot, args.manual_pets)
    labels_mot = _read(args.manual_mot)
    labels_pets = _read(args.manual_pets)
    results = {}
    blocks_by_scene = []
    for name in DEVELOPMENT if development else VALIDATION:
        cache_path = args.cache / f"{name}.json"
        raw_cache = cache_path.read_bytes()
        cache = json.loads(raw_cache)
        cache["frames"] = [row for row in cache["frames"]
                           if 91 <= row["frame"] <= (540 if development else float("inf"))]
        if cache["sequence"] != name or cache["step"] != 3 or cache["frames"][0]["frame"] != 91:
            raise ValueError(f"Wrong input sequence or sampling grid: {name}")
        historical, frozen = _historical(args.historical, name)
        truth = _ground_truth(name, args.pets_gt, args.mot_root)
        results[name] = {}
        reference = None
        block = {}
        for arm in arms:
            payload, runtime = _measure(cache, arm)
            if reference is None:
                gate = LINES[name] if name in LINES else PROXY_GATES[name]
                reference = _proxy_labels(name, payload, truth, gate)
                zone, dwell_intervals = _proxy_dwell(payload, truth, gate)
            scores = _score(cache, payload, truth)
            scores["cache_sha256"] = sha256(raw_cache).hexdigest()
            scores["runtime"] = runtime
            scores["crossings"] = _score_crossings(payload, reference)
            scores["dwell"] = dwell_score(payload, zone, dwell_intervals, .030)
            if not development:
                block[arm] = _block_errors(cache, payload, truth)
            historical_rows, _, _ = replay(historical, arm, factory=make_arm)
            if arm == "frozen" and historical_rows["mot_predictions"] != frozen["mot_predictions"]:
                raise ValueError(f"Frozen historical output diverged for {name}")
            if name in labels:
                scores["historical_crossings"] = _score_crossings(historical_rows, labels[name])
            if name in labels_mot:
                data = labels_mot[name]
                scores["historical_dwell"] = dwell_score(historical_rows, data["dwell_zone"], data["dwell"], .045)
            if name == "PETS2009":
                a, _, c, _ = labels_pets["geometry_pixels"]["zone"]
                pt = _points(frozen)[61][28]
                scores["historical_dwell"] = dwell_score(historical_rows, (a[0]/768, a[1]/576, c[0]/768, c[1]/576),
                                                          [("frozen-anchored white bag", 61, 88, *pt)], .045)
            results[name][arm] = scores
            crossings = scores["crossings"]
            print(name, arm, scores["count"]["wape"], scores["tracking"]["hota"], scores["tracking"]["idf1"],
                  crossings["tp"], crossings["fp"], crossings["fn"], scores["dwell"]["mae_s"], runtime, flush=True)
        blocks_by_scene.append(block)
    if not development:
        results["paired_wape_150_frame_block_intervals"] = _paired_intervals(blocks_by_scene)
    raw = json.dumps(results, indent=2, ensure_ascii=False).encode("utf-8")
    args.out.write_bytes(raw)
    if development:
        ranks = _rank(results)
        args.shortlist.write_text(json.dumps(dict(arm=ranks[0]["arm"], ranking=ranks,
                                                  development_sha256=sha256(raw).hexdigest()), indent=2),
                                  encoding="utf-8")
        print("Frozen shortlist", ranks[0], flush=True)


if __name__ == "__main__":
    main()
