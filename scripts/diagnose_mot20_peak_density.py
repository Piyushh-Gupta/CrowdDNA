"""Diagnostic script for identity-level attribution of MOT20-02 peak-density undercount.

Traces complete pipeline on MOT20-02 frames 1501-2000 (Peak Congestion regime):
Input frame -> detector -> detection filtering -> tracker association ->
track confirmation -> lost-track handling -> duplicate suppression ->
measurement engine -> hybrid counting -> DTO.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.evaluation.perception import compute_iou_matrix
from crowdflow_dna.measurement.counter import compute_gated_hybrid_count
from crowdflow_dna.measurement.engine import MeasurementEngine
from crowdflow_dna.measurement.region import PolygonRegion
from crowdflow_dna.tracking.tracker import TwoStageByteTracker
from scripts.benchmark_perception import load_mot20_ground_truth


def run_peak_density_diagnosis(
    start_frame: int = 1501,
    end_frame: int = 2000,
    imgsz: int = 1280,
    conf_thresh: float = 0.20,
    batch_size: int = 16,
) -> Dict[str, Any]:
    gt_path = Path("data/raw/mot20/train/MOT20-02/gt/gt.txt")
    img_dir = Path("data/raw/mot20/train/MOT20-02/img1")
    gt_records = load_mot20_ground_truth(gt_path)

    gt_by_frame: Dict[int, List[Tuple[int, Tuple[float, float, float, float], float]]] = {}
    for r in gt_records:
        if not r.ignore and start_frame <= r.frame_index <= end_frame:
            gt_by_frame.setdefault(r.frame_index, []).append((r.track_id, r.bbox, r.visibility))

    img_files = sorted(
        list(img_dir.glob("*.jpg")),
        key=lambda p: int(p.stem),
    )[start_frame - 1 : end_frame]

    detector = Yolov8Detector(model_path="yolov8n.pt")
    tracker = TwoStageByteTracker(
        track_high_thresh=0.30,
        track_low_thresh=0.10,
        new_track_thresh=0.30,
        track_buffer=30,
        match_thresh=0.80,
        occlusion_grace_frames=2,
        frame_bounds=(1920, 1080),
    )
    me = MeasurementEngine(
        fps=25.0,
        image_width=1920,
        image_height=1080,
        regions=[PolygonRegion("scene", "Full Scene", [(0, 0), (1920, 0), (1920, 1080), (0, 1080)])],
    )

    t0 = time.time()
    per_frame_dets: Dict[int, List[tuple]] = {}
    all_raw_boxes_below_conf: Dict[int, int] = {}

    for b_idx in range(0, len(img_files), batch_size):
        b_files = img_files[b_idx : b_idx + batch_size]
        frames = [cv2.imread(str(p)) for p in b_files]
        results = detector._model(
            frames,
            verbose=False,
            device=detector.device,
            imgsz=imgsz,
            conf=0.10,  # capture down to 0.10 to evaluate confidence filtering
        )
        for i, res in enumerate(results):
            f_num = start_frame + b_idx + i
            dets = []
            below_020 = 0
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clses = res.boxes.cls.cpu().numpy()
                for (x1, y1, x2, y2), c, cid in zip(xyxy, confs, clses):
                    if int(cid) == 0:
                        if float(c) >= conf_thresh:
                            dets.append((float(x1), float(y1), float(x2), float(y2), float(c), 0))
                        else:
                            below_020 += 1
            per_frame_dets[f_num] = dets
            all_raw_boxes_below_conf[f_num] = below_020

    extract_time = time.time() - t0

    totals = {
        "gt_count": 0,
        "det_count_ge020": 0,
        "det_below_020_filtered": 0,
        "det_tp": 0,
        "det_fp": 0,
        "det_fn": 0,
        "det_fn_small_lt30px": 0,
        "det_fn_medium_30_80px": 0,
        "det_fn_large_gt80px": 0,
        "det_fn_occluded_vis_lt05": 0,
        "det_fn_unoccluded_vis_ge05": 0,
        "det_conf_020_030": 0,
        "det_conf_030_050": 0,
        "det_conf_ge050": 0,
        "active_track_count": 0,
        "track_tp": 0,
        "track_fp": 0,
        "track_fn": 0,
        "lost_stracks_count": 0,
        "unconfirmed_stracks_count": 0,
        "det_matched_to_gt_but_no_active_track": 0,
        "duplicate_tracks_on_same_gt": 0,
        "gated_hybrid_count": 0,
        "orphans_added_by_hybrid": 0,
        "gating_activated_frames": 0,
    }
    sample_frames = []
    num_frames = end_frame - start_frame + 1

    for f_idx in range(start_frame, end_frame + 1):
        dets = per_frame_dets.get(f_idx, [])
        gts = gt_by_frame.get(f_idx, [])
        active_tracks = tracker.update(dets)

        # Measurement & Hybrid count
        cm, rm, dm, _, _ = me.process_frame(f_idx, dets, active_tracks, timestamp_s=f_idx / 25.0)
        hyb_count, orphans = compute_gated_hybrid_count(
            dets, active_tracks, bbox_coverage_proxy=dm.global_bbox_coverage, coverage_gate=0.10
        )
        if dm.global_bbox_coverage >= 0.10:
            totals["gating_activated_frames"] += 1
        totals["gated_hybrid_count"] += hyb_count
        totals["orphans_added_by_hybrid"] += orphans

        ultra_bt = tracker._tracker
        lost_pool = getattr(ultra_bt, "lost_stracks", [])
        tracked_pool = getattr(ultra_bt, "tracked_stracks", [])
        unconfirmed_in_tracked = sum(1 for t in tracked_pool if not getattr(t, "is_activated", True))

        # Hungarian match GT <-> Dets
        gt_boxes = np.array([g[1] for g in gts], dtype=np.float64) if gts else np.zeros((0, 4))
        det_boxes = np.array([d[:4] for d in dets], dtype=np.float64) if dets else np.zeros((0, 4))
        trk_boxes = np.array([t.bbox for t in active_tracks], dtype=np.float64) if active_tracks else np.zeros((0, 4))

        matched_gt_det = {}
        if len(gt_boxes) > 0 and len(det_boxes) > 0:
            iou_gd = compute_iou_matrix(gt_boxes, det_boxes)
            r_ind, c_ind = linear_sum_assignment(1.0 - iou_gd)
            for r, c in zip(r_ind, c_ind):
                if iou_gd[r, c] >= 0.50:
                    matched_gt_det[r] = c

        matched_gt_trk = {}
        dup_count = 0
        if len(gt_boxes) > 0 and len(trk_boxes) > 0:
            iou_gt = compute_iou_matrix(gt_boxes, trk_boxes)
            r_ind, c_ind = linear_sum_assignment(1.0 - iou_gt)
            for r, c in zip(r_ind, c_ind):
                if iou_gt[r, c] >= 0.50:
                    matched_gt_trk[r] = c
            # Count duplicates (where multiple tracks have IoU >= 0.5 with same GT)
            for r_idx in range(len(gt_boxes)):
                n_matching = sum(1 for c_idx in range(len(trk_boxes)) if iou_gt[r_idx, c_idx] >= 0.50)
                if n_matching > 1:
                    dup_count += (n_matching - 1)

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
                else:
                    totals["det_fn_unoccluded_vis_ge05"] += 1

        c_20_30 = sum(1 for d in dets if 0.20 <= d[4] < 0.30)
        c_30_50 = sum(1 for d in dets if 0.30 <= d[4] < 0.50)
        c_ge50 = sum(1 for d in dets if d[4] >= 0.50)

        totals["gt_count"] += len(gts)
        totals["det_count_ge020"] += len(dets)
        totals["det_below_020_filtered"] += all_raw_boxes_below_conf.get(f_idx, 0)
        totals["det_tp"] += det_tp
        totals["det_fp"] += det_fp
        totals["det_fn"] += det_fn
        totals["det_conf_020_030"] += c_20_30
        totals["det_conf_030_050"] += c_30_50
        totals["det_conf_ge050"] += c_ge50
        totals["active_track_count"] += len(active_tracks)
        totals["track_tp"] += trk_tp
        totals["track_fp"] += trk_fp
        totals["track_fn"] += trk_fn
        totals["lost_stracks_count"] += len(lost_pool)
        totals["unconfirmed_stracks_count"] += unconfirmed_in_tracked
        totals["det_matched_to_gt_but_no_active_track"] += dropped_det_but_gt
        totals["duplicate_tracks_on_same_gt"] += dup_count

        if f_idx in (start_frame, start_frame + 1, start_frame + 2, start_frame + 10, start_frame + 50, start_frame + 250, end_frame):
            sample_frames.append({
                "frame": f_idx,
                "gt": len(gts),
                "det": len(dets),
                "det_tp": det_tp,
                "det_fp": det_fp,
                "det_fn": det_fn,
                "active_tracks": len(active_tracks),
                "trk_tp": trk_tp,
                "trk_fp": trk_fp,
                "lost_pool": len(lost_pool),
                "unconfirmed_pool": unconfirmed_in_tracked,
                "hybrid_count": hyb_count,
                "orphans_added": orphans,
                "bbox_coverage": round(dm.global_bbox_coverage, 4),
            })

    report = {
        "sequence": "MOT20-02",
        "frame_range": [start_frame, end_frame],
        "total_frames": num_frames,
        "extraction_time_s": round(extract_time, 2),
        "means_per_frame": {k: round(v / num_frames, 3) for k, v in totals.items()},
        "totals": totals,
        "sample_frames": sample_frames,
    }

    out_path = Path("data/experiments/m5/mot20_02_peak_density_diagnosis.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved diagnostic report to {out_path}")
    print(json.dumps(report["means_per_frame"], indent=2))
    return report


if __name__ == "__main__":
    run_peak_density_diagnosis(1501, 2000)
