"""Score the frozen detector matrix and fixed-cadence diagnostics without production changes."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from crowdflow_dna.benchmark.metrics import compute_counting_metrics
from crowdflow_dna.evaluation.perception import GroundTruthRecord, compute_iou_matrix
from scripts.audit_m97_perception import _score_crossings, _visibility
from scripts.benchmark_m97b_tracker import _manual_labels, _proxy_labels, _score, replay
from scripts.capture_m97c_detectors import CONFIGURATIONS, DEVELOPMENT, VALIDATION
from scripts.compare_m7 import _ground_truth

Payload = dict[str, Any]
LINES = {
    "MOT20-01": [(0.27, 0.863), (0.81, 0.863)],
    "MOT20-02": [(0.27, 0.863), (0.81, 0.863)],
    "PETS2009": [(440 / 768, 185 / 576), (440 / 768, 365 / 576)],
}


def _same_grid(base: Payload, candidate: Payload) -> bool:
    args = ("sequence", "width", "height", "fps", "step")
    return (
        all(base[key] == candidate[key] for key in args)
        and [(row["frame"], row["time_s"]) for row in base["frames"]]
        == [(row["frame"], row["time_s"]) for row in candidate["frames"]]
    )


def _block_errors(cache: Payload, payload: Payload, truth: list[GroundTruthRecord]) -> np.ndarray:
    counts = Counter(row.frame_index for row in truth if not row.ignore)
    blocks: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
    for raw, measured in zip(cache["frames"], payload["timeline"], strict=True):
        if raw["detections"] is None:
            continue
        frame = raw["frame"]
        values = blocks[(frame-91)//150]
        values[0] += counts[frame]
        values[1] += abs(len(raw["detections"]) - counts[frame])
        values[2] += abs(measured["density_assisted_count"] - counts[frame])
    return np.asarray(list(blocks.values()), dtype=np.int64)


def _paired_intervals(samples: list[dict[str, np.ndarray]]) -> Payload:
    generator = np.random.default_rng(97)
    by_candidate: dict[str, np.ndarray] = {}
    for scene in samples:
        indices = generator.integers(len(scene["frozen"]), size=(2000, len(scene["frozen"])))
        for candidate, blocks in scene.items():
            total = blocks[indices].sum(axis=1)
            by_candidate[candidate] = by_candidate[candidate] + total if candidate in by_candidate else total
    frozen = by_candidate.pop("frozen")
    return {
        name: dict(zip(("raw_wape_delta_pp", "discrete_wape_delta_pp"), np.percentile(
            100*(candidate[:, 1:]/candidate[:, :1] - frozen[:, 1:]/frozen[:, :1]), [2.5, 97.5], axis=0,
        ).T.tolist(), strict=True))
        for name, candidate in by_candidate.items()
    }


def _read(path: Path) -> Payload:
    return json.loads(path.read_text(encoding="utf-8"))


def detection_score(cache: Payload, truth: list[GroundTruthRecord]) -> Payload:
    """Apply M7's confidence-ranked AP50 matching and explain unmatched detections."""
    boxes_by_frame = {row["frame"]: row["detections"] for row in cache["frames"] if row["detections"] is not None}
    truth_by_frame: dict[int, list[GroundTruthRecord]] = defaultdict(list)
    visible: dict[str, Counter[str]] = defaultdict(Counter)
    for row in truth:
        if row.frame_index in boxes_by_frame:
            truth_by_frame[row.frame_index].append(row)
            if not row.ignore:
                visible[_visibility(row.visibility)]["gt"] += 1
    predictions: list[tuple[float, bool]] = []
    unmatched: Counter[str] = Counter()
    for frame, raw_boxes in boxes_by_frame.items():
        refs = truth_by_frame[frame]
        boxes = sorted(raw_boxes, key=lambda row: -row[4])
        overlaps = compute_iou_matrix(np.asarray([box[:4] for box in boxes]), np.asarray([ref.bbox for ref in refs]))
        available = np.array([not row.ignore for row in refs], dtype=bool)
        active = available.copy()
        for i, box in enumerate(boxes):
            row = overlaps[i]
            usable = np.flatnonzero(available & (row >= .5))
            if len(usable):
                chosen = int(usable[int(np.argmax(row[usable]))])
                available[chosen] = False
                predictions.append((box[4], True))
            elif np.any(row[~active] >= .5):
                unmatched["ignored"] += 1
            else:
                predictions.append((box[4], False))
                nearby = np.flatnonzero(active & (row >= .1))
                if len(nearby):
                    best = int(nearby[int(np.argmax(row[nearby]))])
                    visible[_visibility(refs[best].visibility)]["fp_near_gt"] += 1
                    unmatched["duplicate"] += int(row[best] >= .5)
                    unmatched["near_below_match"] += int(row[best] < .5)
                else:
                    unmatched["fp_unassigned"] += 1
        for j in np.flatnonzero(available):
            visible[_visibility(refs[j].visibility)]["fn"] += 1
    ground_total = sum(bucket["gt"] for bucket in visible.values())
    if not ground_total:
        fp = sum(len(boxes) for boxes in boxes_by_frame.values())
        return {"ap50": 0. if fp else 1., "tp": 0, "fp": fp, "fn": 0,
                "visibility": {}, "unmatched_predictions": {"fp_unassigned": fp}}
    flags = [item[1] for item in sorted(predictions, key=lambda item: -item[0])]
    ranked_tp = np.cumsum(flags)
    tp = int(ranked_tp[-1]) if len(ranked_tp) else 0
    precision = ranked_tp / np.arange(1, len(flags)+1)
    recall = ranked_tp / ground_total
    ap50 = 0.
    for threshold in np.linspace(0., 1., 101):
        eligible = precision[recall >= threshold]
        ap50 += float(eligible.max()) / 101 if len(eligible) else 0.
    return {"ap50": round(ap50, 4), "tp": tp, "fp": len(flags)-tp, "fn": ground_total-tp,
            "visibility": dict(visible), "unmatched_predictions": dict(unmatched)}


def _raw_wape(cache: Payload, truth: list[GroundTruthRecord]) -> float | None:
    counts = Counter(row.frame_index for row in truth if not row.ignore)
    metrics, _ = compute_counting_metrics([
        (row["frame"], index, row["time_s"], counts[row["frame"]], len(row["detections"]))
        for index, row in enumerate(cache["frames"]) if row["detections"] is not None
    ])
    return metrics.wape


def _summary(cache: Payload, truth: list[GroundTruthRecord], tracker: str = "frozen") -> tuple[Payload, Payload]:
    payload, timings, _ = replay(cache, tracker)
    result = _score(cache, payload, truth)
    result["raw_wape"] = _raw_wape(cache, truth)
    result["detector"] = detection_score(cache, truth)
    result["tracker_p95_ms"] = float(np.percentile(timings, 95))
    observed = [row["detector_ms"] for row in cache["frames"] if "detector_ms" in row]
    if observed:
        result["detector_p95_ms"] = float(np.percentile(observed[1:], 95))
    return result, payload


def _rank(results: Payload) -> list[Payload]:
    groups = (("MOT20-01", "MOT20-02"), ("PETS2009",))
    deltas = []
    for candidate in CONFIGURATIONS:
        if candidate == "frozen":
            continue
        changes = []
        for group in groups:
            rows = [results[name][candidate] for name in group]
            refs = [results[name]["frozen"] for name in group]
            weights = [row["count"]["total_gt_count"] for row in refs]
            changes.append({
                "raw_wape": float(np.average([r["raw_wape"]-b["raw_wape"] for r, b in zip(rows, refs)], weights=weights)),
                "wape": float(np.average([r["count"]["wape"]-b["count"]["wape"] for r, b in zip(rows, refs)], weights=weights)),
                "ap50": mean(r["detector"]["ap50"]-b["detector"]["ap50"] for r, b in zip(rows, refs)),
                "hota": mean(r["tracking"]["hota"]-b["tracking"]["hota"] for r, b in zip(rows, refs)),
                "idf1": mean(r["tracking"]["idf1"]-b["tracking"]["idf1"] for r, b in zip(rows, refs)),
            })
        guard = all(row["wape"] <= 1.0000001 and row["ap50"] >= -.0050001
                    and min(row["hota"], row["idf1"]) >= -.0100001 for row in changes)
        gain = changes[0]["raw_wape"] <= -2 or changes[0]["ap50"] >= .02
        deltas.append(dict(candidate=candidate, guard=guard, dense_gain=gain, station=changes[0], pets=changes[1]))
    return sorted(deltas, key=lambda r: (not r["guard"], not r["dense_gain"],
                                         -r["station"]["ap50"], r["station"]["raw_wape"]))


def _sample(cache: Payload, stride: int, phase: int) -> Payload:
    start = cache["frames"][0]["frame"]
    return cache | {"step": stride, "frames": [
        row for row in cache["frames"] if (row["frame"] - start) % stride == phase
    ]}


def _oracle(sequence: str, cache: Payload, truth: list[GroundTruthRecord]) -> Payload:
    base = replay(cache | {"frames": [row | {"detections": []} for row in cache["frames"]]}, "frozen")[0]
    return _proxy_labels(sequence, base, truth, LINES[sequence])


def _lag(labels: Payload, candidates: list[tuple[int, str, float]]) -> list[int]:
    # Use the same admissibility as crossing scoring, then prefer nearer confirmations among equal-cardinality matches.
    rows = labels["crossings"]
    benefit = np.zeros((len(rows), len(candidates)))
    for i, (_, direction, first, last, left, right) in enumerate(rows):
        for j, (frame, kind, x_position) in enumerate(candidates):
            if direction == kind and first <= frame <= last and left <= x_position <= right:
                benefit[i, j] = 1 + min(benefit.shape) - abs(frame - (first+last)/2) / 4
    a, b = linear_sum_assignment(benefit, maximize=True)
    return [candidates[j][0] - (rows[i][2] + rows[i][3])//2 for i, j in zip(a, b) if benefit[i, j] > 0]


def _sampling(sequence: str, cache: Payload, truth: list[GroundTruthRecord], labels: Payload) -> Payload:
    oracle = _oracle(sequence, cache, truth)
    # Source-time tolerance is always three native frames, regardless of selected stride.
    oracle["crossings"] = [(name, direction, lo-2, hi+2, left, right)
                           for name, direction, lo, hi, left, right in oracle["crossings"]]
    baseline = replay(_sample(cache, 3, 0), "frozen")[0]
    base_count = {r["source_frame_index"]: r["density_assisted_count"] for r in baseline["timeline"]}
    gt_count = Counter(row.frame_index for row in truth if not row.ignore)
    tests = {}
    for step, phase in ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (6, 0)):
        sampled = _sample(cache, step, phase)
        result, output = _summary(sampled, truth)
        grid_oracle = _oracle(sequence, sampled, truth)
        predictions = [((first+last)//2, direction, (left+right)/2)
                       for _, direction, first, last, left, right in grid_oracle["crossings"]]
        oracle_lag = _lag(oracle, predictions)
        result["sampled_oracle"] = {"events": len(predictions), "native_events": len(oracle["crossings"]),
                                    "matched": len(oracle_lag), "confirmation_lag_frames": oracle_lag}
        result["tracked_oracle"] = _score_crossings(output, oracle)
        result["tracked_oracle"]["confirmation_lag_frames"] = _lag(oracle, result["tracked_oracle"]["predictions"])
        common = {row["source_frame_index"]: row["density_assisted_count"] for row in output["timeline"]
                  if row["source_frame_index"] in base_count}
        denominator = sum(gt_count[frame] for frame in common)
        result["same_frame_vs_stride3"] = {"frames": len(common), "mean_abs_count_delta": (
            mean(abs(value - base_count[frame]) for frame, value in common.items()) if common else None
        ), "discrete_wape": 100*sum(abs(value-gt_count[frame]) for frame, value in common.items()) / denominator
            if denominator else None,
            "stride3_wape": 100*sum(abs(base_count[frame]-gt_count[frame]) for frame in common) / denominator
            if denominator else None}
        if sequence in labels:
            window = output | {"timeline": [r for r in output["timeline"] if r["source_frame_index"] <= 90]}
            result["historical_manual"] = _score_crossings(window, labels[sequence])
        tests[f"{step}:{phase}"] = result
    return tests


def main() -> None:
    """Score development, locked validation, or native-cadence comparisons and save evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development", "native", "validation"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--mot-root", type=Path, required=True)
    parser.add_argument("--pets-gt", type=Path, required=True)
    parser.add_argument("--manual-mot", type=Path, required=True)
    parser.add_argument("--manual-pets", type=Path, required=True)
    parser.add_argument("--shortlist", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results: Payload = {}
    if args.phase == "native":
        labels = _manual_labels(args.manual_mot, args.manual_pets)
        for name in ("PETS2009", "MOT20-02"):
            truth = _ground_truth(name, args.pets_gt, args.mot_root)
            results[name] = _sampling(name, _read(args.cache / "frozen" / f"{name}.json"), truth, labels)
    else:
        development = args.phase == "development"
        candidates = list(CONFIGURATIONS)[1:] if development else [_read(args.shortlist)["candidate"]]
        samples = []
        for name in DEVELOPMENT if development else VALIDATION:
            truth = _ground_truth(name, args.pets_gt, args.mot_root)
            base = _read(args.baseline / f"{name}.json")
            base["frames"] = [row for row in base["frames"] if 91 <= row["frame"] <= (270 if development else float("inf"))]
            results[name] = {}
            labels = None
            image_digest = None if development else base["image_manifest_sha256"]
            blocks = {}
            for candidate in ("frozen", *candidates):
                cache = base if candidate == "frozen" else _read(args.cache / candidate / f"{name}.json")
                if not _same_grid(base, cache):
                    raise ValueError(f"Frame alignment changed for {name}, {candidate}")
                if candidate != "frozen":
                    current_digest = cache["image_manifest_sha256"]
                    if image_digest and current_digest != image_digest:
                        raise ValueError(f"Source image bytes changed for {name}, {candidate}")
                    image_digest = current_digest
                result, payload = _summary(cache, truth)
                if labels is None:
                    labels = _proxy_labels(name, payload, truth, LINES.get(name))
                result["box_oracle_crossings"] = _score_crossings(payload, labels)
                results[name][candidate] = result
                if not development:
                    blocks[candidate] = _block_errors(cache, payload, truth)
                print(name, candidate, result["raw_wape"], result["count"]["wape"],
                      result["detector"]["ap50"], flush=True)
            if not development:
                combo, detected = _summary(cache, truth, "bot_match_092")
                combo["box_oracle_crossings"] = _score_crossings(detected, labels)
                results[name]["combined_092"] = combo
                blocks["combined_092"] = _block_errors(cache, detected, truth)
                samples.append(blocks)
                print(name, "combined_092", combo["count"]["wape"], flush=True)
        if not development:
            results["paired_150_frame_block_intervals"] = _paired_intervals(samples)
    encoded = json.dumps(results, indent=2, ensure_ascii=False).encode("utf-8")
    args.out.write_bytes(encoded)
    if args.phase == "development":
        ranking = _rank(results)
        args.shortlist.write_text(json.dumps(dict(candidate=ranking[0]["candidate"], ranking=ranking,
                                                  development_sha256=sha256(encoded).hexdigest()), indent=2),
                                  encoding="utf-8")


if __name__ == "__main__":
    main()
