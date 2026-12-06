"""Counting, tracking, and MOT-format export metrics for CrowdDNA benchmarks."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from crowdflow_dna.evaluation.perception import (
    DetectionRecord,
    GroundTruthRecord,
    compute_iou_matrix,
)

try:
    from trackeval.metrics import CLEAR as _TrackEvalCLEAR
    from trackeval.metrics import HOTA as _TrackEvalHOTA
    from trackeval.metrics import Identity as _TrackEvalIdentity

    _TRACKEVAL_AVAILABLE = True
except Exception:
    _TRACKEVAL_AVAILABLE = False


@dataclass(frozen=True)
class PerFrameCountRecord:
    """Frame-aligned crowd count comparison record."""

    source_frame_index: int
    processed_frame_index: int
    timestamp_s: float
    gt_count: int
    pred_count: float
    error: float
    abs_error: float


@dataclass(frozen=True)
class CountingMetrics:
    """Comprehensive frame-aligned crowd counting accuracy metrics."""

    num_frames: int
    total_gt_count: int
    total_pred_count: float
    mean_gt_count: float
    mean_pred_count: float
    mae: float
    mse: float
    rmse: float
    mape: Optional[float]
    mape_valid_frames: int
    wape: Optional[float]
    mean_counting_bias: float
    aggregate_relative_error_pct: Optional[float]
    exact_count_frame_pct: float
    peak_gt_count: int
    peak_pred_count: float
    peak_count_error: float


def compute_counting_metrics(
    aligned_rows: Sequence[Tuple[int, int, float, int, float]],
) -> Tuple[CountingMetrics, List[PerFrameCountRecord]]:
    """Compute counting accuracy metrics from aligned per-frame pairs.

    Args:
        aligned_rows: Sequence of ``(source_frame_idx, proc_frame_idx, timestamp_s, gt_count, pred_count)``.

    Returns:
        Tuple of ``(CountingMetrics, List[PerFrameCountRecord])``.
    """
    if not aligned_rows:
        raise ValueError("Cannot compute counting metrics on empty aligned frame sequence.")

    records: List[PerFrameCountRecord] = []
    gt_vals: List[float] = []
    pred_vals: List[float] = []

    for src_f, proc_f, ts_s, gt_c, pred_c in aligned_rows:
        err = float(pred_c) - float(gt_c)
        records.append(
            PerFrameCountRecord(
                source_frame_index=int(src_f),
                processed_frame_index=int(proc_f),
                timestamp_s=round(float(ts_s), 6),
                gt_count=int(gt_c),
                pred_count=float(pred_c),
                error=round(err, 4),
                abs_error=round(abs(err), 4),
            )
        )
        gt_vals.append(float(gt_c))
        pred_vals.append(float(pred_c))

    gt_arr = np.asarray(gt_vals, dtype=np.float64)
    pred_arr = np.asarray(pred_vals, dtype=np.float64)
    errs = pred_arr - gt_arr
    abs_errs = np.abs(errs)

    mae = float(np.mean(abs_errs))
    mse = float(np.mean(errs ** 2))
    rmse = float(np.sqrt(mse))
    bias = float(np.mean(errs))

    pos_mask = gt_arr > 0.0
    mape_valid = int(np.sum(pos_mask))
    mape: Optional[float] = None
    if mape_valid > 0:
        mape = round(float(np.mean(abs_errs[pos_mask] / gt_arr[pos_mask]) * 100.0), 4)

    sum_gt = float(np.sum(gt_arr))
    sum_pred = float(np.sum(pred_arr))
    wape = round(float(np.sum(abs_errs) / sum_gt * 100.0), 4) if sum_gt > 0.0 else None
    agg_rel = round(float((sum_pred - sum_gt) / sum_gt * 100.0), 4) if sum_gt > 0.0 else None

    exact_pct = float(np.mean(np.round(pred_arr) == gt_arr) * 100.0)
    peak_gt = int(np.max(gt_arr))
    peak_pred = float(np.max(pred_arr))

    metrics = CountingMetrics(
        num_frames=len(records),
        total_gt_count=int(round(sum_gt)),
        total_pred_count=round(sum_pred, 4),
        mean_gt_count=round(float(np.mean(gt_arr)), 4),
        mean_pred_count=round(float(np.mean(pred_arr)), 4),
        mae=round(mae, 4),
        mse=round(mse, 4),
        rmse=round(rmse, 4),
        mape=mape,
        mape_valid_frames=mape_valid,
        wape=wape,
        mean_counting_bias=round(bias, 4),
        aggregate_relative_error_pct=agg_rel,
        exact_count_frame_pct=round(exact_pct, 4),
        peak_gt_count=peak_gt,
        peak_pred_count=round(peak_pred, 4),
        peak_count_error=round(peak_pred - peak_gt, 4),
    )
    return metrics, records


def export_mot_predictions(
    predictions: Sequence[DetectionRecord],
    output_path: str | Path,
) -> Path:
    """Write predictions in official MOTChallenge format.

    Format: ``<frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, -1, -1, -1``
    using 1-based source frame indices.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sorted_preds = sorted(
        predictions,
        key=lambda p: (p.frame_index, p.track_id if p.track_id is not None else -1),
    )
    with open(out, "w", encoding="utf-8", newline="") as fh:
        for pred in sorted_preds:
            tid = int(pred.track_id) if pred.track_id is not None else -1
            x1, y1, x2, y2 = pred.bbox
            w = max(0.0, float(x2 - x1))
            h = max(0.0, float(y2 - y1))
            fh.write(
                f"{int(pred.frame_index)},{tid},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{pred.confidence:.4f},-1,-1,-1\n"
            )
    return out


def write_counting_csv(
    records: Sequence[PerFrameCountRecord],
    output_path: str | Path,
) -> Path:
    """Serialize per-frame aligned counting records to CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(PerFrameCountRecord.__dataclass_fields__.keys())
    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))
    return out


def evaluate_with_trackeval(
    predictions: Sequence[DetectionRecord],
    ground_truth: Sequence[GroundTruthRecord],
    evaluated_source_frames: Iterable[int],
) -> Optional[Dict[str, Any]]:
    """Compute official TrackEval HOTA, CLEAR, and Identity metrics on aligned frames.

    Handles both active GT pedestrians and ignored/distractor GT annotations by
    suppressing unmatched predictions that match ignore boxes with IoU >= 0.50 before
    evaluating on ``trackeval.metrics``.
    """
    if not _TRACKEVAL_AVAILABLE:
        return None

    frame_order = sorted(set(int(f) for f in evaluated_source_frames))
    if not frame_order:
        return None

    valid_gt = [g for g in ground_truth if (not g.ignore) and g.frame_index in frame_order]
    ignore_gt = [g for g in ground_truth if g.ignore and g.frame_index in frame_order]
    valid_pred = [
        p for p in predictions if p.track_id is not None and p.frame_index in frame_order
    ]

    gt_id_map: Dict[int, int] = {}
    for g in valid_gt:
        if g.track_id not in gt_id_map:
            gt_id_map[g.track_id] = len(gt_id_map)

    pred_id_map: Dict[int, int] = {}
    for p in valid_pred:
        tid = int(p.track_id)  # type: ignore[arg-type]
        if tid not in pred_id_map:
            pred_id_map[tid] = len(pred_id_map)

    gt_by_f: Dict[int, List[GroundTruthRecord]] = {f: [] for f in frame_order}
    for g in valid_gt:
        gt_by_f[g.frame_index].append(g)

    ign_by_f: Dict[int, List[GroundTruthRecord]] = {f: [] for f in frame_order}
    for g in ignore_gt:
        ign_by_f[g.frame_index].append(g)

    pred_by_f: Dict[int, List[DetectionRecord]] = {f: [] for f in frame_order}
    for p in valid_pred:
        pred_by_f[p.frame_index].append(p)

    # Filter ignore-overlapping predictions following MOTChallenge protocol
    from scipy.optimize import linear_sum_assignment

    filtered_pred_by_f: Dict[int, List[DetectionRecord]] = {f: [] for f in frame_order}
    for f in frame_order:
        f_preds = pred_by_f[f]
        f_gts = gt_by_f[f]
        f_igns = ign_by_f[f]
        if not f_preds or not f_igns:
            filtered_pred_by_f[f] = list(f_preds)
            continue

        matched_preds: set[int] = set()
        if f_gts:
            iou_gt = compute_iou_matrix(
                np.asarray([g.bbox for g in f_gts], dtype=np.float64),
                np.asarray([p.bbox for p in f_preds], dtype=np.float64),
            )
            rows, cols = linear_sum_assignment(1.0 - iou_gt)
            for r, c in zip(rows, cols):
                if iou_gt[r, c] >= 0.50:
                    matched_preds.add(c)

        ign_boxes = np.asarray([g.bbox for g in f_igns], dtype=np.float64)
        pred_boxes = np.asarray([p.bbox for p in f_preds], dtype=np.float64)
        iou_ign = compute_iou_matrix(pred_boxes, ign_boxes)
        max_ign = np.max(iou_ign, axis=1)

        for idx, p in enumerate(f_preds):
            if idx in matched_preds or max_ign[idx] < 0.50:
                filtered_pred_by_f[f].append(p)

    data: Dict[str, Any] = {
        "num_timesteps": len(frame_order),
        "num_gt_ids": len(gt_id_map),
        "num_tracker_ids": len(pred_id_map),
        "num_gt_dets": len(valid_gt),
        "num_tracker_dets": sum(len(v) for v in filtered_pred_by_f.values()),
        "gt_ids": [],
        "tracker_ids": [],
        "similarity_scores": [],
    }

    for f in frame_order:
        f_gts = gt_by_f[f]
        f_preds = filtered_pred_by_f[f]
        g_ids = np.array([gt_id_map[g.track_id] for g in f_gts], dtype=np.int64)
        t_ids = np.array(
            [pred_id_map[int(p.track_id)] for p in f_preds],  # type: ignore[arg-type]
            dtype=np.int64,
        )
        if f_gts and f_preds:
            sim = compute_iou_matrix(
                np.asarray([g.bbox for g in f_gts], dtype=np.float64),
                np.asarray([p.bbox for p in f_preds], dtype=np.float64),
            )
        else:
            sim = np.zeros((len(f_gts), len(f_preds)), dtype=np.float64)

        data["gt_ids"].append(g_ids)
        data["tracker_ids"].append(t_ids)
        data["similarity_scores"].append(sim)

    hota_metric = _TrackEvalHOTA({"PRINT_CONFIG": False})
    clear_metric = _TrackEvalCLEAR({"PRINT_CONFIG": False, "THRESHOLD": 0.50})
    id_metric = _TrackEvalIdentity({"PRINT_CONFIG": False, "THRESHOLD": 0.50})

    hota_res = hota_metric.eval_sequence(data)
    clear_res = clear_metric.eval_sequence(data)
    id_res = id_metric.eval_sequence(data)

    return {
        "hota": round(float(np.mean(hota_res["HOTA"])), 4),
        "deta": round(float(np.mean(hota_res["DetA"])), 4),
        "assa": round(float(np.mean(hota_res["AssA"])), 4),
        "loca": round(float(np.mean(hota_res["LocA"])), 4),
        "hota_50": round(float(hota_res["HOTA"][9]), 4),
        "mota": round(float(clear_res["MOTA"]), 4),
        "motp": round(float(clear_res["MOTP"]), 4),
        "idsw": int(clear_res["IDSW"]),
        "frag": int(clear_res["Frag"]),
        "tp": int(clear_res["CLR_TP"]),
        "fp": int(clear_res["CLR_FP"]),
        "fn": int(clear_res["CLR_FN"]),
        "idf1": round(float(id_res["IDF1"]), 4),
        "idp": round(float(id_res["IDR"] * 0.0 + id_res["IDP"]), 4),
        "idr": round(float(id_res["IDR"]), 4),
    }
