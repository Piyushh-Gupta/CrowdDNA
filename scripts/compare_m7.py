"""Score paired M7 benchmark artifacts against reference detections and M6 output."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
from typing import Any

from crowdflow_dna.benchmark.metrics import compute_counting_metrics, evaluate_with_trackeval
from crowdflow_dna.benchmark.mot_loader import load_mot_ground_truth
from crowdflow_dna.evaluation.perception import DetectionRecord, GroundTruthRecord, PerceptionEvaluator


def _ground_truth(sequence: str, pets: Path, mot_root: Path) -> list[GroundTruthRecord]:
    if sequence != "PETS2009":
        return load_mot_ground_truth(mot_root / sequence / "gt" / "gt.txt")
    rows = []
    for line in pets.read_text(encoding="utf-8").splitlines():
        if line.strip():
            frame, track, x, y, w, h, *_ = map(float, line.split(","))
            rows.append(GroundTruthRecord(int(frame), int(track), (x, y, x + w, y + h)))
    return rows


def _accuracy(payload: dict[str, Any], truth: list[GroundTruthRecord]) -> dict[str, float]:
    timeline = payload["timeline"]
    frames = [entry["source_frame_index"] for entry in timeline]
    if len(frames) != len(payload["raw_detections"]):
        raise ValueError("Detection capture length did not match the timeline.")
    valid_frames = set(frames)
    truth = [row for row in truth if row.frame_index in valid_frames]
    reference_counts = Counter(row.frame_index for row in truth if not row.ignore)
    detections = [
        DetectionRecord(frame, (x1, y1, x2, y2), confidence, class_id=class_id)
        for frame, boxes in zip(frames, payload["raw_detections"], strict=True)
        for x1, y1, x2, y2, confidence, class_id in boxes
    ]
    tracks = [
        DetectionRecord(
            row["frame"], (row["x"], row["y"], row["x"] + row["w"], row["y"] + row["h"]),
            row["conf"], row["track_id"],
        )
        for row in payload["mot_predictions"]
    ]
    counting, _ = compute_counting_metrics([
        (frame, i, entry["timestamp_s"], reference_counts[frame], entry["density_assisted_count"])
        for i, (frame, entry) in enumerate(zip(frames, timeline, strict=True))
    ])
    tracking = evaluate_with_trackeval(tracks, truth, frames)
    if tracking is None or counting.wape is None:
        raise ValueError("TrackEval and annotated non-empty counts are required.")
    return {
        "ap50": PerceptionEvaluator().evaluate_detections(detections, truth).ap50,
        "hota": tracking["hota"], "idf1": tracking["idf1"], "wape_pct": counting.wape,
    }


def _indicator_agreement(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]],
) -> dict[str, float]:
    eligible: Counter[str] = Counter()
    matching: Counter[str] = Counter()
    by_frame = {entry["source_frame_index"]: entry for entry in candidate}
    for m6 in baseline:
        m7 = by_frame.get(m6["source_frame_index"], {})
        states = {(row["region_id"], row["indicator_id"]): row["state"] for row in m7.get("indicators", [])}
        for row in m6["indicators"]:
            indicator = row["indicator_id"]
            if row["state"] != "INSUFFICIENT_DATA":
                eligible[indicator] += 1
                matching[indicator] += states.get((row["region_id"], indicator)) == row["state"]
    return {name: matching[name] / count for name, count in sorted(eligible.items())}


def _fingerprint(payload: dict[str, Any]) -> str:
    fields = ("timeline", "raw_detections", "mot_predictions", "calibration", "annotated_sha256")
    return hashlib.sha256(json.dumps([payload[key] for key in fields], sort_keys=True).encode()).hexdigest()


def _compare_outputs(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    baseline_timeline = baseline["timeline"]
    candidate_timeline = candidate["timeline"]
    stable = len(baseline_timeline) == len(candidate_timeline)
    density_diff = 0.0
    count_diff = 0
    count_changes = 0
    for b, c in zip(baseline_timeline, candidate_timeline):
        b = dict(b)
        c = dict(c)
        b_density, c_density = b.pop("density_map_count"), c.pop("density_map_count")
        if b_density is None or c_density is None:
            stable &= b_density == c_density
        else:
            density_diff = max(density_diff, abs(b_density - c_density))
        b_count, c_count = b.pop("density_assisted_count"), c.pop("density_assisted_count")
        if b_count is None or c_count is None:
            stable &= b_count == c_count
        else:
            count_diff = max(count_diff, abs(b_count - c_count))
            count_changes += b_count != c_count
            if b_density is None:
                stable &= b_count == c_count
        stable &= b == c
    stable &= all(baseline[key] == candidate[key] for key in (
        "raw_detections", "mot_predictions", "calibration", "annotated_sha256",
    ))
    return {
        "exact_outside_csrnet_count_fields": stable,
        "max_csrnet_count_delta": round(density_diff, 8),
        "max_integer_count_delta": count_diff,
        "integer_count_changes": count_changes,
        "passed": stable and density_diff <= 0.10000001 and count_diff <= 1,
    }


def _read_runs(directory: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    runs = {}
    for line in (directory / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["sequence"], row["mode"], row["workload_repeat"])
        if key in runs:
            raise ValueError(f"Duplicate benchmark repetition {key}")
        runs[key] = row
    return runs


def main() -> None:
    """Compare identical workload repetitions and write compact acceptance evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--mot-root", type=Path, required=True)
    parser.add_argument("--pets-gt", type=Path, default=Path("data/raw/pets2009/gt/gt.txt"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline_runs = _read_runs(args.baseline)
    candidate_runs = _read_runs(args.candidate)
    if baseline_runs.keys() != candidate_runs.keys():
        raise ValueError("Baseline and candidate workloads or repetitions differ.")
    truth_by_sequence: dict[str, list[GroundTruthRecord]] = {}
    scored: dict[tuple[str, str], dict[str, float]] = {}
    output: list[dict[str, Any]] = []
    for key, b_run in sorted(baseline_runs.items()):
        sequence, mode, repeat = key
        c_run = candidate_runs[key]
        if b_run["video_sha256"] != c_run["video_sha256"]:
            raise ValueError(f"Input video changed for {key}")
        b, c = [
            json.loads((directory / f"{sequence}--{mode}--{run['repetition']}.json").read_text(encoding="utf-8"))
            for run, directory in ((b_run, args.baseline), (c_run, args.candidate))
        ]
        if sequence not in truth_by_sequence:
            truth_by_sequence[sequence] = _ground_truth(sequence, args.pets_gt, args.mot_root)
        truth = truth_by_sequence[sequence]
        b_hash, c_hash = _fingerprint(b), _fingerprint(c)
        for tag, payload in ((b_hash, b), (c_hash, c)):
            if (sequence, tag) not in scored:
                scored[sequence, tag] = _accuracy(payload, truth)
        b_score, c_score = scored[sequence, b_hash], scored[sequence, c_hash]
        delta = {name: c_score[name] - b_score[name] for name in b_score}
        agreement = _indicator_agreement(b["timeline"], c["timeline"])
        parity = _compare_outputs(b, c)
        tolerance_pass = (
            delta["ap50"] >= -0.005 and delta["hota"] >= -0.01 and delta["idf1"] >= -0.01
            and delta["wape_pct"] <= 1 and all(value >= 0.99 for value in agreement.values())
        )
        output.append({
            "sequence": sequence, "mode": mode, "repeat": repeat, "clip_sha256": b_run["video_sha256"],
            "m6_metrics": b_score, "m7_metrics": c_score, "delta": delta,
            "indicator_agreement": agreement, "output_parity": parity,
            "acceptance_gate_pass": parity["passed"] and tolerance_pass,
            "m6_wall_s": b_run["wall_s"], "m7_wall_s": c_run["wall_s"],
            "speedup": b_run["wall_s"] / c_run["wall_s"],
        })
    summary = [{
        "sequence": sequence, "mode": mode,
        "speedup_median_wall_ratio": median(row["m6_wall_s"] for row in group) / median(row["m7_wall_s"] for row in group),
        "all_pass": all(row["acceptance_gate_pass"] for row in group), "repetitions": len(group),
    } for sequence, mode in sorted({key[:2] for key in baseline_runs})
        for group in [[row for row in output if (row["sequence"], row["mode"]) == (sequence, mode)]]]
    args.out.write_text(json.dumps({"summary": summary, "runs": output}, indent=2) + "\n", encoding="utf-8")
    if not all(row["acceptance_gate_pass"] for row in output):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
