"""M4.3 Controlled Crowd Counting Validation & Hybrid Counter Experiment.

Compares across genuine local sequences (MOT20-01 tuning, MOT20-02 500f M3 regression,
PETS09-S2L1 795f sparse calibrated control):
1. raw_det_count: YOLOv8n @ 1280px conf=0.20 detections
2. strict_track_m3: TwoStageByteTracker M3 defaults (high=0.40, new=0.45, grace=0)
3. tuned_track_grace2: TwoStageByteTracker M4 tuned (high=0.30, new=0.30, grace=2)
4. hybrid_orphan_gated: tuned_track_grace2 + unmatched detections (max_iou < 0.30, conf >= 0.35)

Preserves all per-frame records under data/experiments/m4/m4_3_counting_validation.json.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.evaluation.perception import compute_iou_matrix
from crowdflow_dna.measurement.engine import MeasurementEngine
from crowdflow_dna.measurement.region import PolygonRegion
from crowdflow_dna.tracking.tracker import TwoStageByteTracker
from scripts.benchmark_perception import load_mot20_ground_truth, load_pets09_ground_truth

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("m4_3_counting")


def compute_metrics(gt: List[int], pred: List[int]) -> Dict[str, Any]:
    yt = np.array(gt, dtype=np.float64)
    yp = np.array(pred, dtype=np.float64)
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    over_frac = float(np.mean(err > 0))
    under_frac = float(np.mean(err < 0))
    exact_frac = float(np.mean(err == 0))

    nz = yt > 0
    mape = float(np.mean(np.abs(err[nz]) / yt[nz]) * 100.0) if np.any(nz) else 0.0
    pearson_r = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yt) > 1e-6 and np.std(yp) > 1e-6 else 0.0
    sp_res = spearmanr(yt, yp)
    spearman_rho = float(sp_res.statistic) if np.isfinite(sp_res.statistic) else 0.0
    jitter = float(np.std(np.diff(yp))) if len(yp) > 1 else 0.0
    gt_jitter = float(np.std(np.diff(yt))) if len(yt) > 1 else 0.0

    return {
        "mean_gt": round(float(np.mean(yt)), 2),
        "mean_pred": round(float(np.mean(yp)), 2),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "signed_bias": round(bias, 3),
        "mape_pct": round(mape, 2),
        "pearson_r": round(pearson_r, 4),
        "spearman_rho": round(spearman_rho, 4),
        "overcount_frame_frac": round(over_frac, 4),
        "undercount_frame_frac": round(under_frac, 4),
        "exact_frame_frac": round(exact_frac, 4),
        "temporal_diff_std_pred": round(jitter, 3),
        "temporal_diff_std_gt": round(gt_jitter, 3),
    }


def hybrid_count_step(
    dets: List[tuple],
    tracks: Sequence_Track,
    iou_match_thresh: float = 0.30,
    orphan_conf_thresh: float = 0.35,
) -> Tuple[int, int]:
    """Compute non-double-counted hybrid count: len(tracks) + unmatched high-conf dets."""
    if not dets:
        return len(tracks), 0
    if not tracks:
        orphans = sum(1 for d in dets if float(d[4]) >= orphan_conf_thresh)
        return orphans, orphans

    det_boxes = np.array([d[:4] for d in dets], dtype=np.float64)
    trk_boxes = np.array([t.bbox for t in tracks], dtype=np.float64)
    iou = compute_iou_matrix(det_boxes, trk_boxes)
    max_iou_per_det = np.max(iou, axis=1)

    orphans = 0
    for idx, d in enumerate(dets):
        if float(d[4]) >= orphan_conf_thresh and max_iou_per_det[idx] < iou_match_thresh:
            orphans += 1
    return len(tracks) + orphans, orphans


Sequence_Track = Any


def evaluate_counting_sequence(
    seq_id: str,
    split_role: str,
    img_files: List[Path],
    gt_by_frame: Dict[int, int],
    detector: Yolov8Detector,
    fps: float,
    img_size: Tuple[int, int],
    imgsz: int = 1280,
    conf: float = 0.20,
    batch_size: int = 16,
) -> Dict[str, Any]:
    w, h = img_size
    n = len(img_files)
    t0 = time.perf_counter()

    per_frame_dets: Dict[int, List[tuple]] = {}
    for b_idx in range(0, n, batch_size):
        chunk = img_files[b_idx : b_idx + batch_size]
        frames = [cv2.imread(str(p)) for p in chunk]
        results = detector._model(
            frames, verbose=False, device=detector.device, imgsz=imgsz, conf=conf
        )
        for i, res in enumerate(results):
            f_num = b_idx + i + 1
            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clses = res.boxes.cls.cpu().numpy()
                for (x1, y1, x2, y2), c, cid in zip(xyxy, confs, clses):
                    if int(cid) == 0 and float(c) >= conf:
                        dets.append((float(x1), float(y1), float(x2), float(y2), float(c), 0))
            per_frame_dets[f_num] = dets
    det_time = time.perf_counter() - t0

    trk_m3 = TwoStageByteTracker(0.40, 0.10, 0.45, 30, 0.80, frame_rate=int(round(fps)), occlusion_grace_frames=0)
    trk_m4 = TwoStageByteTracker(
        0.30, 0.10, 0.30, 30, 0.80, frame_rate=int(round(fps)), occlusion_grace_frames=2, frame_bounds=(w, h)
    )
    me = MeasurementEngine(
        fps=fps,
        image_width=w,
        image_height=h,
        regions=[PolygonRegion("scene", "Full Scene", [(0, 0), (w, 0), (w, h), (0, h)])],
    )

    gt_list, det_list, m3_trk_list, m4_trk_list, hybrid_list = [], [], [], [], []
    records = []
    for f_idx in range(1, n + 1):
        dets = per_frame_dets.get(f_idx, [])
        t_m3 = trk_m3.update(dets)
        t_m4 = trk_m4.update(dets)
        hyb_c, orphans = hybrid_count_step(dets, t_m4, iou_match_thresh=0.30, orphan_conf_thresh=0.35)

        cm, rm, dm, _, _ = me.process_frame(f_idx, dets, t_m4, timestamp_s=f_idx / fps)

        gt_c = gt_by_frame.get(f_idx, 0)
        gt_list.append(gt_c)
        det_list.append(cm.raw_detection_count)
        m3_trk_list.append(len(t_m3))
        m4_trk_list.append(cm.active_track_count)
        hybrid_list.append(hyb_c)

        records.append({
            "frame_index": f_idx,
            "gt": gt_c,
            "det": cm.raw_detection_count,
            "m3_track": len(t_m3),
            "m4_track_grace2": cm.active_track_count,
            "hybrid": hyb_c,
            "orphan_dets_added": orphans,
            "bbox_coverage_proxy": dm.global_bbox_coverage,
        })

    return {
        "sequence_id": seq_id,
        "split_role": split_role,
        "evaluated_frames": n,
        "detection_fps": round(n / det_time, 2),
        "metrics": {
            "raw_detection": compute_metrics(gt_list, det_list),
            "strict_track_m3": compute_metrics(gt_list, m3_trk_list),
            "tuned_track_grace2": compute_metrics(gt_list, m4_trk_list),
            "hybrid_orphan_gated": compute_metrics(gt_list, hybrid_list),
        },
        "per_frame_records": records,
    }


def main() -> None:
    detector = Yolov8Detector(model_path="yolov8n.pt")
    output: Dict[str, Any] = {
        "experiment_id": "EXP-M4-3-COUNTING-001",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": detector.device,
        "config": {"model": "yolov8n.pt", "imgsz": 1280, "conf": 0.20, "orphan_iou": 0.30, "orphan_conf": 0.35},
        "sequences": {},
    }

    # 1. MOT20-01 (In-Domain Tuning)
    m01_imgs = sorted(list(Path("data/raw/mot20/train/MOT20-01/img1").glob("*.jpg")), key=lambda p: int(p.stem))
    m01_gt: Dict[int, int] = {}
    for g in load_mot20_ground_truth(Path("data/raw/mot20/train/MOT20-01/gt/gt.txt")):
        if not g.ignore:
            m01_gt[g.frame_index] = m01_gt.get(g.frame_index, 0) + 1
    output["sequences"]["MOT20-01"] = evaluate_counting_sequence(
        "MOT20-01", "In-Domain Tuning", m01_imgs, m01_gt, detector, 25.0, (1920, 1080)
    )

    # 2. MOT20-02 (M3 Regression Benchmark - Frames 1-500)
    m02_imgs = sorted(list(Path("data/raw/mot20/train/MOT20-02/img1").glob("*.jpg")), key=lambda p: int(p.stem))[:500]
    m02_gt: Dict[int, int] = {}
    for g in load_mot20_ground_truth(Path("data/raw/mot20/train/MOT20-02/gt/gt.txt")):
        if not g.ignore and g.frame_index <= 500:
            m02_gt[g.frame_index] = m02_gt.get(g.frame_index, 0) + 1
    output["sequences"]["MOT20-02_500"] = evaluate_counting_sequence(
        "MOT20-02_500", "M3 Regression Benchmark (Dense)", m02_imgs, m02_gt, detector, 25.0, (1920, 1080)
    )

    # 3. PETS09-S2L1 (Sparse Calibrated Control - 795 frames)
    p_imgs = sorted(list(Path("data/raw/pets2009/S2_L1_View_001").glob("*.jpg")), key=lambda p: int(p.stem.split("_")[-1]))
    p_gt: Dict[int, int] = {}
    for g in load_pets09_ground_truth(Path("data/raw/pets2009/gt/gt.txt")):
        if not g.ignore:
            p_gt[g.frame_index] = p_gt.get(g.frame_index, 0) + 1
    output["sequences"]["PETS09-S2L1"] = evaluate_counting_sequence(
        "PETS09-S2L1", "Sparse Control Benchmark", p_imgs, p_gt, detector, 7.0, (768, 576)
    )

    out_file = Path("data/experiments/m4/m4_3_counting_validation.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(output, indent=2), encoding="utf-8")

    for seq, data in output["sequences"].items():
        logger.info("=== %s (%s) ===", seq, data["split_role"])
        for method, m in data["metrics"].items():
            logger.info(
                "  %-22s MAE=%.3f RMSE=%.3f Bias=%+.3f r=%.4f Over=%.2f%% Under=%.2f%%",
                method, m["mae"], m["rmse"], m["signed_bias"], m["pearson_r"],
                m["overcount_frame_frac"] * 100.0, m["undercount_frame_frac"] * 100.0,
            )


if __name__ == "__main__":
    main()
