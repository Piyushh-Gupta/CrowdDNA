"""Standardized perception and multi-object tracking evaluation framework.

Implements benchmark-grade metrics for pedestrian detection and tracking:
- Detection: Precision, Recall, F1, AP@0.50 (continuous 101-point interpolated).
- Tracking: CLEAR-MOT (MOTA, MOTP, IDSW, Frag, MT, PT, ML).
- Identity: IDF1, IDP, IDR (via global maximum weight bipartite matching).
- HOTA: Higher Order Tracking Accuracy, DetA, AssA (Luiten et al., IJCV 2021).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger(__name__)


def compute_box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union (IoU) between two [x1, y1, x2, y2] bounding boxes.

    Args:
        box_a: [x1, y1, x2, y2] coordinates.
        box_b: [x1, y1, x2, y2] coordinates.

    Returns:
        IoU value in range [0.0, 1.0].
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    intersection = inter_w * inter_h

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection

    return float(intersection / union) if union > 0.0 else 0.0


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two sets of bounding boxes.

    Args:
        boxes_a: Array of shape (M, 4) in [x1, y1, x2, y2] format.
        boxes_b: Array of shape (N, 4) in [x1, y1, x2, y2] format.

    Returns:
        Array of shape (M, N) containing pairwise IoUs.
    """
    m, n = len(boxes_a), len(boxes_b)
    if m == 0 or n == 0:
        return np.zeros((m, n), dtype=np.float64)

    boxes_a = np.asarray(boxes_a, dtype=np.float64)
    boxes_b = np.asarray(boxes_b, dtype=np.float64)

    # Vectorized bounding box intersection
    x1 = np.maximum(boxes_a[:, 0:1], boxes_b[:, 0:1].T)
    y1 = np.maximum(boxes_a[:, 1:2], boxes_b[:, 1:2].T)
    x2 = np.minimum(boxes_a[:, 2:3], boxes_b[:, 2:3].T)
    y2 = np.minimum(boxes_a[:, 3:4], boxes_b[:, 3:4].T)

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    intersection = inter_w * inter_h

    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection

    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0.0, intersection / union, 0.0)
    return iou


@dataclass
class DetectionRecord:
    """Standardized detection observation for evaluation."""

    frame_index: int
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float
    track_id: Optional[int] = None
    class_id: int = 0


@dataclass
class GroundTruthRecord:
    """Standardized ground-truth observation for evaluation."""

    frame_index: int
    track_id: int
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    visibility: float = 1.0
    class_id: int = 1
    ignore: bool = False


@dataclass
class DetectionMetrics:
    """Container for pedestrian detection evaluation metrics."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    ap50: float
    total_gt: int
    total_detections: int


@dataclass
class TrackingMetrics:
    """Container for multi-object tracking evaluation metrics.

    Note on HOTA:
        'hota_50' is single-threshold Higher Order Tracking Accuracy evaluated
        strictly at spatial localization threshold alpha=0.50 (Luiten et al., IJCV 2021).
        It is defined as sqrt(DetA_50 * AssA_50). The official TrackEval standard integrates
        across 19 thresholds alpha in [0.05, 0.95]; in CrowdDNA M3, 'hota' is retained
        as an alias for 'hota_50'.
    """

    mota: float
    motp: float
    idf1: float
    idp: float
    idr: float
    hota: float
    deta: float
    assa: float
    id_switches: int
    fragmentations: int
    mostly_tracked: int
    partially_tracked: int
    mostly_lost: int
    total_gt_tracks: int
    total_pred_tracks: int
    total_gt_boxes: int
    total_pred_boxes: int
    track_purity: float = 0.0
    hota_50: float = 0.0
    tp: int = 0
    fp: int = 0
    fn: int = 0


@dataclass
class PerceptionEvaluationResult:
    """Complete perception evaluation result combining detection and tracking."""

    sequence_id: str
    detection: DetectionMetrics
    tracking: TrackingMetrics
    metadata: Dict[str, Any] = field(default_factory=dict)


class PerceptionEvaluator:
    """Evaluates pedestrian detector and tracker outputs against benchmark ground truth."""

    def __init__(self, iou_threshold: float = 0.50) -> None:
        """Initialize evaluator.

        Args:
            iou_threshold: Minimum IoU required for a valid match (default: 0.50).
        """
        if not 0.0 < iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold must be in (0.0, 1.0], got {iou_threshold}")
        self.iou_threshold = iou_threshold

    def evaluate_detections(
        self,
        predictions: Sequence[DetectionRecord],
        ground_truth: Sequence[GroundTruthRecord],
    ) -> DetectionMetrics:
        """Compute precision, recall, F1, and AP@0.50 for pedestrian detections.

        Follows standard PASCAL VOC / COCO evaluation protocol with 101-point
        interpolated average precision.

        Args:
            predictions: Collection of DetectionRecord items.
            ground_truth: Collection of GroundTruthRecord items.

        Returns:
            DetectionMetrics dataclass instance.
        """
        # Filter valid ground truth
        valid_gt = [g for g in ground_truth if not g.ignore]
        total_gt = len(valid_gt)
        total_pred = len(predictions)

        if total_gt == 0 and total_pred == 0:
            return DetectionMetrics(
                tp=0, fp=0, fn=0, precision=1.0, recall=1.0, f1=1.0, ap50=1.0,
                total_gt=0, total_detections=0
            )

        if total_gt == 0:
            return DetectionMetrics(
                tp=0, fp=total_pred, fn=0, precision=0.0, recall=0.0, f1=0.0, ap50=0.0,
                total_gt=0, total_detections=total_pred
            )

        if total_pred == 0:
            return DetectionMetrics(
                tp=0, fp=0, fn=total_gt, precision=0.0, recall=0.0, f1=0.0, ap50=0.0,
                total_gt=total_gt, total_detections=0
            )

        # Group ground truth by frame
        gt_by_frame: Dict[int, List[GroundTruthRecord]] = defaultdict(list)
        for g in ground_truth:
            gt_by_frame[g.frame_index].append(g)

        # Track matched status for each ground truth record
        gt_matched: Dict[int, Set[int]] = defaultdict(set)

        # Sort predictions by descending confidence
        sorted_preds = sorted(predictions, key=lambda p: p.confidence, reverse=True)

        tp_flags: List[int] = []
        fp_flags: List[int] = []

        for pred in sorted_preds:
            frame_gts = gt_by_frame.get(pred.frame_index, [])
            if not frame_gts:
                tp_flags.append(0)
                fp_flags.append(1)
                continue

            # Prioritize unmatched valid (non-ignore) GT boxes before ignore regions
            best_valid_iou = -1.0
            best_valid_idx = -1
            best_ignore_iou = -1.0

            for gt_idx, gt in enumerate(frame_gts):
                iou = compute_box_iou(pred.bbox, gt.bbox)
                if gt.ignore:
                    if iou > best_ignore_iou:
                        best_ignore_iou = iou
                elif gt_idx not in gt_matched[pred.frame_index] and iou > best_valid_iou:
                    best_valid_iou = iou
                    best_valid_idx = gt_idx

            if best_valid_iou >= self.iou_threshold and best_valid_idx >= 0:
                gt_matched[pred.frame_index].add(best_valid_idx)
                tp_flags.append(1)
                fp_flags.append(0)
            elif best_ignore_iou >= self.iou_threshold:
                # Overlap with ignore region only: do not penalize as FP or reward as TP
                continue
            else:
                tp_flags.append(0)
                fp_flags.append(1)

        tp_arr = np.cumsum(tp_flags, dtype=np.float64)
        fp_arr = np.cumsum(fp_flags, dtype=np.float64)

        tp_count = int(tp_arr[-1]) if len(tp_arr) > 0 else 0
        fp_count = int(fp_arr[-1]) if len(fp_arr) > 0 else 0
        fn_count = total_gt - tp_count

        precision = float(tp_count / (tp_count + fp_count)) if (tp_count + fp_count) > 0 else 0.0
        recall = float(tp_count / total_gt) if total_gt > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        # Calculate AP using continuous 101-point interpolation
        recalls = tp_arr / total_gt if total_gt > 0 else np.zeros_like(tp_arr)
        precisions = tp_arr / (tp_arr + fp_arr)

        ap50 = 0.0
        for r_thresh in np.linspace(0.0, 1.0, 101):
            prec_at_r = precisions[recalls >= r_thresh]
            p_interp = float(np.max(prec_at_r)) if len(prec_at_r) > 0 else 0.0
            ap50 += p_interp / 101.0

        return DetectionMetrics(
            tp=tp_count,
            fp=fp_count,
            fn=fn_count,
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            ap50=round(ap50, 4),
            total_gt=total_gt,
            total_detections=total_pred,
        )

    def evaluate_tracking(
        self,
        predictions: Sequence[DetectionRecord],
        ground_truth: Sequence[GroundTruthRecord],
    ) -> TrackingMetrics:
        """Compute CLEAR-MOT, IDF1, and HOTA multi-object tracking metrics.

        Args:
            predictions: Collection of DetectionRecord items with track_id populated.
            ground_truth: Collection of GroundTruthRecord items.

        Returns:
            TrackingMetrics dataclass instance.
        """
        # Filter valid ground truth
        valid_gt = [g for g in ground_truth if not g.ignore]
        valid_pred = [p for p in predictions if p.track_id is not None]

        total_gt_boxes = len(valid_gt)

        gt_track_ids = sorted(list({g.track_id for g in valid_gt}))
        total_gt_tracks = len(gt_track_ids)

        if total_gt_boxes == 0 and len(valid_pred) == 0:
            return TrackingMetrics(
                mota=1.0, motp=1.0, idf1=1.0, idp=1.0, idr=1.0,
                hota=1.0, deta=1.0, assa=1.0, id_switches=0, fragmentations=0,
                mostly_tracked=0, partially_tracked=0, mostly_lost=0,
                total_gt_tracks=0, total_pred_tracks=0,
                total_gt_boxes=0, total_pred_boxes=0, track_purity=1.0
            )

        if total_gt_boxes == 0:
            pred_track_ids = sorted(list({p.track_id for p in valid_pred}))
            total_pred_tracks = len(pred_track_ids)
            total_pred_boxes = len(valid_pred)
            return TrackingMetrics(
                mota=0.0, motp=0.0, idf1=0.0, idp=0.0, idr=0.0,
                hota=0.0, deta=0.0, assa=0.0, id_switches=0, fragmentations=0,
                mostly_tracked=0, partially_tracked=0, mostly_lost=0,
                total_gt_tracks=0, total_pred_tracks=total_pred_tracks,
                total_gt_boxes=0, total_pred_boxes=total_pred_boxes, track_purity=0.0
            )

        # Group by frame
        gt_by_frame: Dict[int, List[GroundTruthRecord]] = defaultdict(list)
        for g in valid_gt:
            gt_by_frame[g.frame_index].append(g)

        ignore_by_frame: Dict[int, List[GroundTruthRecord]] = defaultdict(list)
        for g in ground_truth:
            if g.ignore:
                ignore_by_frame[g.frame_index].append(g)

        pred_by_frame: Dict[int, List[DetectionRecord]] = defaultdict(list)
        for p in valid_pred:
            pred_by_frame[p.frame_index].append(p)

        all_frames = sorted(list(set(gt_by_frame.keys()).union(set(pred_by_frame.keys()))))

        # Track matching state
        prev_pred_for_gt: Dict[int, int] = {}
        total_idsw = 0
        total_fp = 0
        total_fn = 0
        matched_ious: List[float] = []

        # Association counts for IDF1 and HOTA
        # pairwise_matches[gt_id][pred_id] = number of matched frames
        pairwise_matches: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        gt_track_lengths: Dict[int, int] = defaultdict(int)
        pred_track_lengths: Dict[int, int] = defaultdict(int)

        # Track history for MT/PT/ML and fragmentation
        gt_frame_matched: Dict[int, Dict[int, bool]] = defaultdict(dict)

        for g in valid_gt:
            gt_track_lengths[g.track_id] += 1
            gt_frame_matched[g.track_id][g.frame_index] = False

        # Frame-by-frame Hungarian bipartite matching
        for f in all_frames:
            f_gts = gt_by_frame.get(f, [])
            f_preds = pred_by_frame.get(f, [])
            f_ignores = ignore_by_frame.get(f, [])

            if not f_gts:
                # Frame has no valid GT: check if predictions fall in ignore regions
                for pred in f_preds:
                    is_ignored = any(
                        compute_box_iou(pred.bbox, ign.bbox) >= self.iou_threshold
                        for ign in f_ignores
                    )
                    if not is_ignored:
                        total_fp += 1
                        pred_track_lengths[int(pred.track_id)] += 1  # type: ignore
                continue

            if not f_preds:
                total_fn += len(f_gts)
                continue

            gt_boxes = np.array([g.bbox for g in f_gts], dtype=np.float64)
            pred_boxes = np.array([p.bbox for p in f_preds], dtype=np.float64)

            iou_mat = compute_iou_matrix(gt_boxes, pred_boxes)
            cost_mat = 1.0 - iou_mat

            row_ind, col_ind = linear_sum_assignment(cost_mat)

            matched_gt_indices: Set[int] = set()
            matched_pred_indices: Set[int] = set()

            for r, c in zip(row_ind, col_ind):
                iou = iou_mat[r, c]
                if iou >= self.iou_threshold:
                    matched_gt_indices.add(r)
                    matched_pred_indices.add(c)
                    matched_ious.append(float(iou))

                    gt_id = f_gts[r].track_id
                    pred_id = int(f_preds[c].track_id)  # type: ignore

                    pairwise_matches[gt_id][pred_id] += 1
                    gt_frame_matched[gt_id][f] = True
                    pred_track_lengths[pred_id] += 1

                    # Check ID switch
                    if gt_id in prev_pred_for_gt:
                        if prev_pred_for_gt[gt_id] != pred_id:
                            total_idsw += 1
                    prev_pred_for_gt[gt_id] = pred_id

            frame_fn = len(f_gts) - len(matched_gt_indices)
            total_fn += frame_fn

            # For unmatched predictions, check if they overlap with ignore GT
            for c, p in enumerate(f_preds):
                if c not in matched_pred_indices:
                    is_ignored = any(
                        compute_box_iou(p.bbox, ign.bbox) >= self.iou_threshold
                        for ign in f_ignores
                    )
                    if not is_ignored:
                        total_fp += 1
                        pred_track_lengths[int(p.track_id)] += 1  # type: ignore

        total_pred_boxes = sum(pred_track_lengths.values())
        pred_track_ids = sorted(list([pid for pid, length in pred_track_lengths.items() if length > 0]))
        total_pred_tracks = len(pred_track_ids)

        # Compute MOTA and MOTP
        mota = 1.0 - (float(total_fn + total_fp + total_idsw) / float(total_gt_boxes))
        motp = float(np.mean(matched_ious)) if matched_ious else 0.0

        # Compute IDF1 via maximum-weight bipartite matching
        # Construct cost matrix of size (N_gt, N_pred)
        gt_idx_map = {gt_id: i for i, gt_id in enumerate(gt_track_ids)}
        pred_idx_map = {pred_id: j for j, pred_id in enumerate(pred_track_ids)}

        if total_gt_tracks > 0 and total_pred_tracks > 0:
            weight_mat = np.zeros((total_gt_tracks, total_pred_tracks), dtype=np.float64)
            for gt_id, preds in pairwise_matches.items():
                i = gt_idx_map[gt_id]
                for pred_id, match_count in preds.items():
                    j = pred_idx_map[pred_id]
                    weight_mat[i, j] = float(match_count)

            row_ind, col_ind = linear_sum_assignment(-weight_mat)
            idtp = float(sum(weight_mat[r, c] for r, c in zip(row_ind, col_ind)))
        else:
            idtp = 0.0

        idfp = float(total_pred_boxes - idtp)
        idfn = float(total_gt_boxes - idtp)

        idp = float(idtp / total_pred_boxes) if total_pred_boxes > 0 else 0.0
        idr = float(idtp / total_gt_boxes) if total_gt_boxes > 0 else 0.0
        idf1 = float(2 * idtp / (2 * idtp + idfp + idfn)) if (2 * idtp + idfp + idfn) > 0 else 0.0

        # Compute HOTA (Higher Order Tracking Accuracy)
        # DetA = TP / (TP + FP + FN)
        total_tp = len(matched_ious)
        deta_denom = total_tp + total_fp + total_fn
        deta = float(total_tp / deta_denom) if deta_denom > 0 else 0.0

        # AssA = 1 / TP * sum_{c in TP} ( |TPA(c)| / (|TPA(c)| + |FPA(c)| + |FNA(c)|) )
        assa_sum = 0.0
        for gt_id, preds in pairwise_matches.items():
            len_gt = gt_track_lengths[gt_id]
            for pred_id, tpa in preds.items():
                len_pred = pred_track_lengths[pred_id]
                fpa = len_pred - tpa
                fna = len_gt - tpa
                denom = tpa + fpa + fna
                similarity = float(tpa / denom) if denom > 0 else 0.0
                assa_sum += similarity * tpa  # multiplied by count of matches

        assa = float(assa_sum / total_tp) if total_tp > 0 else 0.0
        hota = float(np.sqrt(deta * assa))

        # Compute MT, PT, ML, Fragmentations
        mostly_tracked = 0
        partially_tracked = 0
        mostly_lost = 0
        fragmentations = 0

        for gt_id, frames_dict in gt_frame_matched.items():
            total_len = len(frames_dict)
            if total_len == 0:
                continue
            matched_len = sum(1 for m in frames_dict.values() if m)
            coverage = matched_len / total_len

            if coverage >= 0.80:
                mostly_tracked += 1
            elif coverage < 0.20:
                mostly_lost += 1
            else:
                partially_tracked += 1

            # Count fragmentations strictly per-GT track before summing globally
            sorted_frame_matches = [frames_dict[f] for f in sorted(frames_dict.keys())]
            was_matched = False
            track_frags = 0
            for is_m in sorted_frame_matches:
                if is_m and not was_matched:
                    track_frags += 1
                was_matched = is_m
            # Subtract initial appearance for this track
            if track_frags > 0:
                fragmentations += track_frags - 1

        # Track purity: percentage of predictions belonging to dominant GT per predicted track
        track_purity_list = []
        for p_id in pred_track_ids:
            p_len = pred_track_lengths[p_id]
            if p_len == 0:
                continue
            max_matches_for_p = max(
                (pairwise_matches[g_id].get(p_id, 0) for g_id in gt_track_ids),
                default=0,
            )
            track_purity_list.append(max_matches_for_p / p_len)
        track_purity = float(np.mean(track_purity_list)) if track_purity_list else 0.0

        return TrackingMetrics(
            mota=round(mota, 4),
            motp=round(motp, 4),
            idf1=round(idf1, 4),
            idp=round(idp, 4),
            idr=round(idr, 4),
            hota=round(hota, 4),
            hota_50=round(hota, 4),
            deta=round(deta, 4),
            assa=round(assa, 4),
            id_switches=total_idsw,
            fragmentations=fragmentations,
            mostly_tracked=mostly_tracked,
            partially_tracked=partially_tracked,
            mostly_lost=mostly_lost,
            total_gt_tracks=total_gt_tracks,
            total_pred_tracks=total_pred_tracks,
            total_gt_boxes=total_gt_boxes,
            total_pred_boxes=total_pred_boxes,
            track_purity=round(track_purity, 4),
            tp=total_tp,
            fp=total_fp,
            fn=total_fn,
        )

    def evaluate_sequence(
        self,
        sequence_id: str,
        predictions: Sequence[DetectionRecord],
        ground_truth: Sequence[GroundTruthRecord],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PerceptionEvaluationResult:
        """Run complete perception and tracking evaluation pipeline.

        Args:
            sequence_id: Unique sequence identifier.
            predictions: Collection of DetectionRecord items.
            ground_truth: Collection of GroundTruthRecord items.
            metadata: Optional dictionary of sequence metadata.

        Returns:
            PerceptionEvaluationResult instance.
        """
        det_metrics = self.evaluate_detections(predictions, ground_truth)
        track_metrics = self.evaluate_tracking(predictions, ground_truth)

        return PerceptionEvaluationResult(
            sequence_id=sequence_id,
            detection=det_metrics,
            tracking=track_metrics,
            metadata=metadata or {},
        )
