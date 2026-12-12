"""Score frozen M7-format perception captures for the M9.7A audit."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import pairwise
import json
from pathlib import Path
from statistics import median
from typing import Any
from uuid import UUID

import numpy as np
from scipy.optimize import linear_sum_assignment

from crowdflow_dna.api.operational_measurement import OperationalEvaluator, footpoints
from crowdflow_dna.api.operational_models import Shape
from crowdflow_dna.benchmark.metrics import compute_counting_metrics, evaluate_with_trackeval
from crowdflow_dna.evaluation.perception import (
    DetectionRecord,
    GroundTruthRecord,
    PerceptionEvaluator,
    compute_iou_matrix,
)
from scripts.compare_m7 import _ground_truth

Payload = dict[str, Any]


def _detections(frame: int, boxes: list[list[float]]) -> list[DetectionRecord]:
    return [
        DetectionRecord(frame, (x1, y1, x2, y2), confidence, class_id=int(class_id))
        for x1, y1, x2, y2, confidence, class_id in boxes
    ]


def _track(row: Payload) -> DetectionRecord:
    x, y, w, h = (row[key] for key in ("x", "y", "w", "h"))
    return DetectionRecord(row["frame"], (x, y, x + w, y + h), row["conf"], row["track_id"])


def _associate(
    truth: list[GroundTruthRecord], predictions: list[DetectionRecord], threshold: float,
) -> tuple[dict[int, DetectionRecord], np.ndarray]:
    overlaps = np.zeros((len(truth), len(predictions)))
    if truth and predictions:
        overlaps = compute_iou_matrix(np.asarray([row.bbox for row in truth]),
                                      np.asarray([row.bbox for row in predictions]))
    eligible = overlaps >= threshold
    # Maximize the number of valid pairs before preferring larger overlaps.
    rows, cols = linear_sum_assignment(eligible * (overlaps + min(overlaps.shape) + 1), maximize=True)
    return {truth[r].track_id: predictions[c] for r, c in zip(rows, cols, strict=True) if eligible[r, c]}, overlaps


def _visibility(visibility: float) -> str:
    return "<0.50" if visibility < .5 else "0.50–<0.80" if visibility < .8 else "≥0.80"


def _count_field(payload: Payload, annotations: list[GroundTruthRecord], field: str) -> Payload:
    counts = Counter(row.frame_index for row in annotations if not row.ignore)
    aligned = [
        (row["source_frame_index"], i, row["timestamp_s"], counts[row["source_frame_index"]], row[field])
        for i, row in enumerate(payload["timeline"])
    ]
    metrics, _ = compute_counting_metrics(aligned)
    return asdict(metrics)


def _score(payload: Payload, truth: list[GroundTruthRecord]) -> Payload:
    frames = [row["source_frame_index"] for row in payload["timeline"]]
    if not frames or frames != list(range(1, 89, 3)):
        raise ValueError(f"Unexpected M7 repeat grid: {frames}")
    annotated = set(frames)
    reference = [row for row in truth if row.frame_index in annotated]
    by_frame: dict[int, list[GroundTruthRecord]] = defaultdict(list)
    ignored_by_frame: dict[int, list[GroundTruthRecord]] = defaultdict(list)
    track_by_frame: dict[int, list[DetectionRecord]] = defaultdict(list)
    for row in reference:
        (ignored_by_frame if row.ignore else by_frame)[row.frame_index].append(row)
    tracks = [_track(row) for row in payload["mot_predictions"]]
    for row in tracks:
        track_by_frame[row.frame_index].append(row)
    detections = []
    bins: dict[str, Counter[str]] = defaultdict(Counter)
    unmatched_predictions: Counter[str] = Counter()
    pair_history: dict[int, list[int | None]] = defaultdict(list)
    for frame, boxes in zip(frames, payload["raw_detections"], strict=True):
        observed = _detections(frame, boxes)
        detections.extend(observed)
        rows = by_frame[frame]
        matches, overlaps = _associate(rows, observed, .5)
        track_matches, _ = _associate(rows, track_by_frame[frame], .5)
        _, ignore_overlaps = _associate(ignored_by_frame[frame], observed, .5)
        matched_predictions = {id(prediction) for prediction in matches.values()}
        for column, prediction in enumerate(observed):
            if id(prediction) in matched_predictions:
                continue
            best = float(overlaps[:, column].max()) if rows else 0
            if ignore_overlaps.shape[0] and ignore_overlaps[:, column].max() >= .5:
                unmatched_predictions["ignored_overlap"] += 1
            elif best >= .5:
                unmatched_predictions["duplicate_or_assignment_conflict"] += 1
            elif best >= .1:
                unmatched_predictions["subthreshold_overlap"] += 1
            else:
                unmatched_predictions["low_or_no_active_overlap"] += 1
        for i, gt in enumerate(rows):
            bucket = bins[_visibility(gt.visibility)]
            bucket["gt"] += 1
            if gt.track_id not in matches:
                bucket["miss"] += 1
                best = float(overlaps[i].max()) if observed else 0
                if best >= .5:
                    bucket["assignment_conflict"] += 1
                elif best >= .1:
                    bucket["subthreshold_overlap"] += 1
            prediction = track_matches.get(gt.track_id)
            if prediction is None and gt.track_id in matches:
                bucket["tracker_miss_with_detection_match"] += 1
            pair_history[gt.track_id].append(prediction.track_id if prediction else None)
    tracking = evaluate_with_trackeval(tracks, reference, frames)
    if tracking is None:
        raise RuntimeError("Official TrackEval is required for HOTA and IDF1")
    return {
        "detection": asdict(PerceptionEvaluator().evaluate_detections(detections, reference)),
        "tracking": tracking,
        "counting": {field: _count_field(payload, reference, field) for field in (
            "pedestrian_count", "active_tracks", "density_assisted_count",
        )},
        "visibility": dict(bins),
        "diagnostic_unmatched_predictions": dict(unmatched_predictions),
        "gt_ids_multiple_matched_track_ids": sum(len(set(ids) - {None}) > 1 for ids in pair_history.values()),
        "gt_ids_with_internal_match_gap": sum(
            any(second > first + 1 for first, second in pairwise(i for i, value in enumerate(ids) if value is not None))
            for ids in pair_history.values()
        ),
    }


def _target_crossings(payload: Payload, truth: list[GroundTruthRecord]) -> Payload:
    gt_by_frame: dict[int, list[GroundTruthRecord]] = defaultdict(list)
    track_rows: dict[int, list[Payload]] = defaultdict(list)
    for row in truth:
        if row.frame_index <= 90 and not row.ignore:
            gt_by_frame[row.frame_index].append(row)
    for row in payload["mot_predictions"]:
        track_rows[row["frame"]].append(row)
    det_by_frame = {
        frame["source_frame_index"]: _detections(frame["source_frame_index"], boxes)
        for frame, boxes in zip(payload["timeline"], payload["raw_detections"], strict=True)
    }
    metadata = payload["metadata"]
    width, height, fps = (metadata[key] for key in ("width", "height", "fps"))
    line = Shape(id=UUID(int=1), name="PETS signpost", kind="line",
                 points=[(440 / width, 185 / height), (440 / width, 365 / height)])
    modes = ("native_oracle", "sampled_oracle", "detector_oracle_id", "detector_best_iou_oracle_id",
             "tracker", "tracker_oracle_id")
    results = {}
    for mode in modes:
        engine = OperationalEvaluator([line], UUID(int=2))
        step = 1 if mode == "native_oracle" else metadata["sample_rate"]
        observations = []
        events = []
        for frame in range(1, 91, step):
            rows = gt_by_frame[frame]
            target = next((row for row in rows if row.track_id == 19), None)
            detector_rows = det_by_frame.get(frame, [])
            detections, detector_overlaps = _associate(rows, detector_rows, .30)
            tracks, track_overlaps = _associate(rows, [_track(row) for row in track_rows[frame]], .30)
            target_index = rows.index(target) if target else None
            best_detector = None
            best_detector_iou = best_track_iou = 0.0
            if target_index is not None:
                if detector_rows:
                    column = int(detector_overlaps[target_index].argmax())
                    best_detector_iou = float(detector_overlaps[target_index, column])
                    if best_detector_iou >= .30:
                        best_detector = detector_rows[column]
                if track_rows[frame]:
                    best_track_iou = float(track_overlaps[target_index].max())
            row = {
                "native_oracle": target, "sampled_oracle": target, "detector_oracle_id": detections.get(19),
                "detector_best_iou_oracle_id": best_detector, "tracker": tracks.get(19),
                "tracker_oracle_id": tracks.get(19),
            }[mode]
            identity = row.track_id if row and mode == "tracker" else 19
            points = {}
            if row:
                x1, y1, x2, y2 = row.bbox
                conf = 1.0 if mode.endswith("oracle") else row.confidence
                points = footpoints([dict(track_id=identity, x=x1, y=y1, w=x2-x1, h=y2-y1, conf=conf)], width, height)
            emitted = engine.observe(frame=frame, ordinal=frame, epoch=0, time=(frame-1)/fps, step=step,
                                     max_gap=1.75*step/fps, points=points)
            observations.append({"frame": frame, "id": next(iter(points), None),
                                 "track_match": tracks[19].track_id if 19 in tracks else None,
                                 "detector_match": 19 in detections, "detector_best_iou": best_detector_iou,
                                 "track_best_iou": best_track_iou})
            events.extend({"frame": item.frame, "direction": item.type} for item in emitted)
        results[mode] = {"observations": observations, "events": events}
    return results


def _score_crossings(payload: Payload, labels: Payload) -> Payload:
    metadata = payload["metadata"]
    width, height, fps, step = (metadata[key] for key in ("width", "height", "fps", "sample_rate"))
    engine = OperationalEvaluator([Shape(id=UUID(int=1), name="Audit gate", kind="line",
                                         points=labels["line"])], UUID(int=2))
    by_frame: dict[int, list[Payload]] = defaultdict(list)
    for row in payload["mot_predictions"]:
        by_frame[row["frame"]].append(row)
    predictions = []
    position_axis = labels.get("position_axis", 0)
    for row in payload["timeline"]:
        frame = row["source_frame_index"]
        valid = row["status"] != "DETECTOR_ERROR"
        points = footpoints(by_frame[frame], width, height) if valid else {}
        for event in engine.observe(frame=frame, ordinal=frame, epoch=0, time=row["timestamp_s"],
                                    step=step, max_gap=1.75*step/fps, points=points, valid=valid):
            predictions.append((frame, event.type.replace("→", "to"), points[event.track][position_axis]))
    crossings = labels["crossings"]
    eligible = np.zeros((len(crossings), len(predictions)), dtype=bool)
    for i, (_, direction, first, last, left, right) in enumerate(crossings):
        for j, (frame, kind, x_position) in enumerate(predictions):
            eligible[i, j] = direction == kind and first <= frame <= last and left <= x_position <= right
    rows, columns = linear_sum_assignment(eligible.astype(int), maximize=True)
    matched = {column for row, column in zip(rows, columns, strict=True) if eligible[row, column]}
    ambiguous = sum(
        any(first <= frame <= last and left <= x_position <= right
            for first, last, left, right, _ in labels["ambiguous"])
        for i, (frame, _, x_position) in enumerate(predictions) if i not in matched
    )
    tp = len(matched)
    fp = len(predictions) - tp - ambiguous
    fn = len(crossings) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "ambiguous_predictions": ambiguous,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2*tp / (2*tp + fp + fn) if 2*tp + fp + fn else None, "predictions": predictions}


def main() -> None:
    """Score every frozen capture and run the identity-isolated PETS diagnosis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--m7-reference", type=Path, required=True)
    parser.add_argument("--mot-root", type=Path, required=True)
    parser.add_argument("--pets-gt", type=Path, required=True)
    parser.add_argument("--manual-mot", type=Path, help="Existing M9.6 hand-labeled gate windows")
    parser.add_argument("--manual-pets", type=Path, help="Existing M9.6 PETS visual annotation audit")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.runs / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    previous = [
        json.loads(line) for line in (args.m7_reference / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    labels = json.loads(args.manual_mot.read_text(encoding="utf-8-sig")) if args.manual_mot else {}
    if args.manual_pets:
        manual = json.loads(args.manual_pets.read_text(encoding="utf-8-sig"))
        labels["PETS2009"] = {
            "line": [(x / 768, y / 576) for x, y in manual["geometry_pixels"]["line"]],
            "ambiguous": [],
            "crossings": [(item["subject"], item["type"].replace("→", "to"), item["first"], item["last"], 0, 1)
                          for item in manual["matched"]],
        }
    results = {}
    for sequence in ("MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05", "PETS2009"):
        truth = _ground_truth(sequence, args.pets_gt, args.mot_root)
        repetitions = [row for row in rows if row["sequence"] == sequence and row["mode"] == "discrete_tracking"]
        reference_meta = next(row for row in previous if row["sequence"] == sequence and row["mode"] == "discrete_tracking")
        baseline = json.loads((args.m7_reference / f"{sequence}--discrete_tracking--{reference_meta['repetition']}.json").read_text(encoding="utf-8"))
        if len(repetitions) != 3 or any(row["video_sha256"] != reference_meta["video_sha256"] for row in repetitions):
            raise ValueError(f"{sequence} needs three runs of the same M7 source")
        metrics = []
        parity = []
        for row in repetitions:
            capture = args.runs / f"{sequence}--discrete_tracking--{row['repetition']}.json"
            payload = json.loads(capture.read_text(encoding="utf-8"))
            metrics.append(_score(payload, truth))
            if sequence in labels:
                metrics[-1]["manual_crossings"] = _score_crossings(payload, labels[sequence])
            parity.append({field: payload[field] == baseline[field] for field in (
                "timeline", "raw_detections", "mot_predictions",
            )})
        results[sequence] = {
            "runs": metrics, "exact_m7": parity,
            "median_wall_s": median(row["wall_s"] for row in repetitions),
            "median_frame_p95_ms": median(row["stages"]["frame_total"]["p95_ms"] for row in repetitions),
            "peak_allocated_mib": max(row["torch_peak_allocated_mib"] for row in repetitions),
            "peak_reserved_mib": max(row["torch_peak_reserved_mib"] for row in repetitions),
        }
        if sequence == "PETS2009":
            results[sequence]["target_crossings"] = _target_crossings(payload, truth)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
