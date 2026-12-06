"""Diagnostic script for identity-level attribution of MOT20-02 tracking undercount."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.evaluation.perception import compute_iou_matrix
from crowdflow_dna.tracking.tracker import TwoStageByteTracker
from scripts.benchmark_perception import load_mot20_ground_truth


def run_identity_level_diagnosis(max_frames: int = 500) -> None:
    gt_path = Path("data/raw/mot20/train/MOT20-02/gt/gt.txt")
    img_dir = Path("data/raw/mot20/train/MOT20-02/img1")
    gt_records = load_mot20_ground_truth(gt_path)

    gt_by_frame: Dict[int, List[Tuple[int, Tuple[float, float, float, float], float]]] = {}
    for r in gt_records:
        if not r.ignore and 1 <= r.frame_index <= max_frames:
            gt_by_frame.setdefault(r.frame_index, []).append((r.track_id, r.bbox, r.visibility))

    img_files = sorted(
        list(img_dir.glob("*.jpg")),
        key=lambda p: int(p.stem),
    )[:max_frames]

    detector = Yolov8Detector(model_path="yolov8n.pt")
    tracker = TwoStageByteTracker(
        track_high_thresh=0.40,
        track_low_thresh=0.10,
        new_track_thresh=0.45,
        track_buffer=30,
        match_thresh=0.80,
    )

    # Batch extract detections matching evaluate_crowd_measurement_m3_4.py
    imgsz = 1280
    conf_thresh = 0.20
    batch_size = 16
    per_frame_dets: Dict[int, List[tuple]] = {}
    t0 = time.time()
    for b_idx in range(0, len(img_files), batch_size):
        b_files = img_files[b_idx : b_idx + batch_size]
        frames = [cv2.imread(str(p)) for p in b_files]
        results = detector._model(
            frames,
            verbose=False,
            device=detector.device,
            imgsz=imgsz,
            conf=conf_thresh,
        )
        for i, res in enumerate(results):
            f_num = b_idx + i + 1
            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clses = res.boxes.cls.cpu().numpy()
                for (x1, y1, x2, y2), c, cid in zip(xyxy, confs, clses):
                    if int(cid) == 0 and float(c) >= conf_thresh:
                        dets.append((float(x1), float(y1), float(x2), float(y2), float(c), 0))
            per_frame_dets[f_num] = dets
    print(f"Extraction finished in {time.time() - t0:.2f}s")

    # Identity-level frame-by-frame accounting
    totals = {
        "gt_count": 0,
        "det_count": 0,
        "det_tp": 0,
        "det_fp": 0,
        "det_fn": 0,
        "det_fn_small_lt30px": 0,
        "det_fn_medium_30_80px": 0,
        "det_fn_large_gt80px": 0,
        "det_fn_occluded_vis_lt05": 0,
        "det_low_conf_020_040": 0,
        "det_high_conf_ge040": 0,
        "active_track_count": 0,
        "track_tp": 0,
        "track_fp": 0,
        "track_fn": 0,
        "lost_stracks_count": 0,
        "unconfirmed_stracks_count": 0,
        "det_matched_to_gt_but_no_active_track": 0,
        "duplicate_track_on_same_gt": 0,
    }
    sample_frames = []

    for f_idx in range(1, max_frames + 1):
        dets = per_frame_dets.get(f_idx, [])
        gts = gt_by_frame.get(f_idx, [])
        active_tracks = tracker.update(dets)

        # Inspect internal ByteTrack pools
        ultra_bt = tracker._tracker
        tracked_pool = getattr(ultra_bt, "tracked_stracks", [])
        lost_pool = getattr(ultra_bt, "lost_stracks", [])
        unconfirmed_in_tracked = sum(1 for t in tracked_pool if not getattr(t, "is_activated", True))

        # Match GT <-> Detections (IoU >= 0.5)
        gt_boxes = np.array([g[1] for g in gts], dtype=np.float64) if gts else np.zeros((0, 4))
        det_boxes = np.array([d[:4] for d in dets], dtype=np.float64) if dets else np.zeros((0, 4))
        trk_boxes = np.array([t.bbox for t in active_tracks], dtype=np.float64) if active_tracks else np.zeros((0, 4))

        matched_gt_det = {}
        matched_det_indices = set()
        if len(gt_boxes) > 0 and len(det_boxes) > 0:
            iou_gd = compute_iou_matrix(gt_boxes, det_boxes)
            r_ind, c_ind = linear_sum_assignment(1.0 - iou_gd)
            for r, c in zip(r_ind, c_ind):
                if iou_gd[r, c] >= 0.50:
                    matched_gt_det[r] = c
                    matched_det_indices.add(c)

        # Match GT <-> Active Tracks (IoU >= 0.5)
        matched_gt_trk = {}
        matched_trk_indices = set()
        if len(gt_boxes) > 0 and len(trk_boxes) > 0:
            iou_gt = compute_iou_matrix(gt_boxes, trk_boxes)
            r_ind, c_ind = linear_sum_assignment(1.0 - iou_gt)
            for r, c in zip(r_ind, c_ind):
                if iou_gt[r, c] >= 0.50:
                    matched_gt_trk[r] = c
                    matched_trk_indices.add(c)

        det_tp = len(matched_gt_det)
        det_fp = len(dets) - det_tp
        det_fn = len(gts) - det_tp
        trk_tp = len(matched_gt_trk)
        trk_fp = len(active_tracks) - trk_tp
        trk_fn = len(gts) - trk_tp

        dropped_det_but_gt = sum(1 for r in matched_gt_det if r not in matched_gt_trk)

        for r, (gt_id, bbox, vis) in enumerate(gts):
            if r not in matched_gt_det:
                h = bbox[3] - bbox[1]
                if h < 30:
                    totals["det_fn_small_lt30px"] += 1
                elif h <= 80:
                    totals["det_fn_medium_30_80px"] += 1
                else:
                    totals["det_fn_large_gt80px"] += 1
                if vis < 0.5:
                    totals["det_fn_occluded_vis_lt05"] += 1

        low_c = sum(1 for d in dets if 0.20 <= d[4] < 0.40)
        high_c = sum(1 for d in dets if d[4] >= 0.40)

        totals["gt_count"] += len(gts)
        totals["det_count"] += len(dets)
        totals["det_tp"] += det_tp
        totals["det_fp"] += det_fp
        totals["det_fn"] += det_fn
        totals["det_low_conf_020_040"] += low_c
        totals["det_high_conf_ge040"] += high_c
        totals["active_track_count"] += len(active_tracks)
        totals["track_tp"] += trk_tp
        totals["track_fp"] += trk_fp
        totals["track_fn"] += trk_fn
        totals["lost_stracks_count"] += len(lost_pool)
        totals["unconfirmed_stracks_count"] += unconfirmed_in_tracked
        totals["det_matched_to_gt_but_no_active_track"] += dropped_det_but_gt

        if f_idx in (1, 2, 3, 10, 50, 250, 500):
            sample_frames.append({
                "frame": f_idx,
                "gt": len(gts),
                "det": len(dets),
                "det_tp": det_tp,
                "det_fp": det_fp,
                "det_fn": det_fn,
                "det_low_conf": low_c,
                "active_tracks": len(active_tracks),
                "trk_tp": trk_tp,
                "trk_fp": trk_fp,
                "lost_pool": len(lost_pool),
                "unconfirmed_pool": unconfirmed_in_tracked,
                "detected_gt_dropped_by_tracker": dropped_det_but_gt,
            })

    summary = {
        "evaluated_frames": max_frames,
        "means_per_frame": {k: round(v / max_frames, 3) for k, v in totals.items()},
        "totals": totals,
        "sample_frames": sample_frames,
    }
    out_path = Path("data/experiments/m4/mot20_02_undercount_diagnosis.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["means_per_frame"], indent=2))


if __name__ == "__main__":
    run_identity_level_diagnosis(500)
