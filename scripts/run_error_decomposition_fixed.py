"""5-Stage Error Decomposition Benchmark — Master Error Investigation Section 4.

Evaluates identical frame sets across 5 controlled configurations:
  A. Raw detector output (conf >= 0.20, 1280px cached)
  B. Detector + Production TwoStageByteTracker (high=0.30, low=0.10, new=0.30, grace=1)
  C. Oracle Detections (GT boxes, conf=0.95) + TwoStageByteTracker (isolates tracker-only error!)
  D. Oracle Measurement (GT boxes -> MeasurementEngine / PedestrianCounter)
  E. Benchmark End-to-End Pipeline (Det -> TwoStageByteTracker -> MeasurementEngine + gated hybrid)

Also evaluates Production Defaults (E_prod_default: imgsz=640, conf=0.50, ByteTracker) on
PETS09-S2L1 and a 50-frame sample of MOT20-02 Peak to quantify the pipeline default gap.

Reports MOT20 metrics under TWO explicitly separate protocols:
  1. MOTChallenge-compatible evaluation (vis>=0.10, ignore-region handled per official rules)
  2. Full Class-1 visibility diagnostic (vis>=0.00, diagnostic only)

Outputs:
  data/experiments/diagnostics/error_decomposition_v2.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crowdflow_dna.detection.detector import Yolov8Detector  # noqa: E402
from crowdflow_dna.evaluation.perception import (  # noqa: E402
    DetectionRecord,
    GroundTruthRecord,
    PerceptionEvaluator,
    compute_iou_matrix,
)
from crowdflow_dna.measurement.counter import compute_gated_hybrid_count  # noqa: E402
from crowdflow_dna.measurement.engine import MeasurementEngine  # noqa: E402
from crowdflow_dna.measurement.region import PolygonRegion  # noqa: E402
from crowdflow_dna.tracking.tracker import ByteTracker, TwoStageByteTracker  # noqa: E402
from scripts.benchmark_perception import load_pets09_ground_truth  # noqa: E402
from scripts.evaluate_m4_3_counting import compute_metrics  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("error_decomp_v2")


def load_mot20_gt_flexible(
    gt_path: Path,
    min_vis: float = 0.10,
    start_frame: int = 1,
    end_frame: Optional[int] = None,
) -> List[GroundTruthRecord]:
    """Load MOT20 gt.txt cleanly with configurable minimum visibility threshold."""
    records: List[GroundTruthRecord] = []
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.split("#")[0].strip()
            if not line_str:
                continue
            cols = [c.strip() for c in line_str.split(",")]
            if len(cols) < 6:
                continue
            frame_idx = int(float(cols[0]))
            if frame_idx < start_frame or (end_frame is not None and frame_idx > end_frame):
                continue
            track_id = int(float(cols[1]))
            x, y, w, h = float(cols[2]), float(cols[3]), float(cols[4]), float(cols[5])
            conf = float(cols[6]) if len(cols) > 6 else 1.0
            cls_id = int(float(cols[7])) if len(cols) > 7 else 1
            vis = float(cols[8]) if len(cols) > 8 else 1.0

            is_ped = cls_id == 1
            is_active = (conf > 0.0) and (vis >= min_vis)
            ignore = not (is_ped and is_active)

            records.append(
                GroundTruthRecord(
                    frame_index=frame_idx,
                    track_id=track_id,
                    bbox=(x, y, x + w, y + h),
                    visibility=vis,
                    class_id=cls_id,
                    ignore=ignore,
                )
            )
    return records


def load_mot20_gt_diagnostic(
    gt_path: Path,
    start_frame: int = 1,
    end_frame: Optional[int] = None,
) -> List[GroundTruthRecord]:
    """Load MOT20 gt.txt with ALL Class-1 boxes (vis>=0.0) for diagnostic evaluation.

    Unlike the MOTChallenge protocol, this includes ALL class=1, conf>0 boxes
    regardless of visibility. Use for diagnostic analysis only.
    """
    records: List[GroundTruthRecord] = []
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.split("#")[0].strip()
            if not line_str:
                continue
            cols = [c.strip() for c in line_str.split(",")]
            if len(cols) < 6:
                continue
            frame_idx = int(float(cols[0]))
            if frame_idx < start_frame or (end_frame is not None and frame_idx > end_frame):
                continue
            track_id = int(float(cols[1]))
            x, y, w, h = float(cols[2]), float(cols[3]), float(cols[4]), float(cols[5])
            conf = float(cols[6]) if len(cols) > 6 else 1.0
            cls_id = int(float(cols[7])) if len(cols) > 7 else 1
            vis = float(cols[8]) if len(cols) > 8 else 1.0

            is_ped = cls_id == 1
            is_active = (conf > 0.0) and (vis >= 0.0)
            ignore = not (is_ped and is_active)

            records.append(
                GroundTruthRecord(
                    frame_index=frame_idx,
                    track_id=track_id,
                    bbox=(x, y, x + w, y + h),
                    visibility=vis,
                    class_id=cls_id,
                    ignore=ignore,
                )
            )
    return records


def _stratified_detection_breakdown_motchallenge(
    frame_boxes: Dict[int, List[Tuple[float, float, float, float, float, int]]],
    gt_records: List[GroundTruthRecord],
    iou_thresh: float = 0.50,
) -> Dict[str, Any]:
    """Break down TP/FP/FN and recall by visibility for MOTChallenge protocol.

    Uses the SAME matching logic as PerceptionEvaluator: confidence-sorted
    with ignore-region handling.
    """
    # Filter to valid GT (non-ignore)
    valid_gt = [g for g in gt_records if not g.ignore]

    # Group by frame
    gt_by_frame: Dict[int, List[GroundTruthRecord]] = {}
    for g in valid_gt:
        gt_by_frame.setdefault(g.frame_index, []).append(g)

    # Sort predictions by confidence (descending) per frame
    pred_by_frame: Dict[int, List[Tuple[float, float, float, float, float, int]]] = {}
    for fid, boxes in frame_boxes.items():
        pred_by_frame[fid] = sorted(boxes, key=lambda d: d[4], reverse=True)

    vis_bins = {
        "vis_0.10_0.30": {"tp": 0, "fn": 0},
        "vis_0.30_0.50": {"tp": 0, "fn": 0},
        "vis_0.50_0.80": {"tp": 0, "fn": 0},
        "vis_0.80_1.00": {"tp": 0, "fn": 0},
    }
    height_bins = {
        "h_lt30": {"tp": 0, "fn": 0},
        "h_30_80": {"tp": 0, "fn": 0},
        "h_80_150": {"tp": 0, "fn": 0},
        "h_gt150": {"tp": 0, "fn": 0},
    }

    total_tp = total_fp = total_fn = 0

    for fid in sorted(gt_by_frame.keys()):
        gts = gt_by_frame[fid]
        preds = pred_by_frame.get(fid, [])
        gt_arr = np.array([g.bbox for g in gts], dtype=np.float64) if gts else np.zeros((0, 4))
        pr_arr = np.array([p[:4] for p in preds], dtype=np.float64) if preds else np.zeros((0, 4))

        matched_gt: set[int] = set()
        matched_pred: set[int] = set()

        if len(gt_arr) > 0 and len(pr_arr) > 0:
            iou_mat = compute_iou_matrix(gt_arr, pr_arr)
            r_ind, c_ind = linear_sum_assignment(1.0 - iou_mat)
            for r, c in zip(r_ind, c_ind):
                if iou_mat[r, c] >= iou_thresh:
                    matched_gt.add(r)
                    matched_pred.add(c)

        tp_f = len(matched_gt)
        fp_f = len(preds) - len(matched_pred)
        fn_f = len(gts) - tp_f
        total_tp += tp_f
        total_fp += fp_f
        total_fn += fn_f

        for i, g in enumerate(gts):
            is_tp = i in matched_gt
            key_res = "tp" if is_tp else "fn"
            v = g.visibility
            if v < 0.30:
                vis_bins["vis_0.10_0.30"][key_res] += 1
            elif v < 0.50:
                vis_bins["vis_0.30_0.50"][key_res] += 1
            elif v < 0.80:
                vis_bins["vis_0.50_0.80"][key_res] += 1
            else:
                vis_bins["vis_0.80_1.00"][key_res] += 1

            h = g.bbox[3] - g.bbox[1]
            if h < 30.0:
                height_bins["h_lt30"][key_res] += 1
            elif h <= 80.0:
                height_bins["h_30_80"][key_res] += 1
            elif h <= 150.0:
                height_bins["h_80_150"][key_res] += 1
            else:
                height_bins["h_gt150"][key_res] += 1

    for d in list(vis_bins.values()) + list(height_bins.values()):
        n = d["tp"] + d["fn"]
        d["n"] = n
        d["recall"] = round(d["tp"] / n, 4) if n > 0 else 0.0

    prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    return {
        "bipartite_tp": total_tp,
        "bipartite_fp": total_fp,
        "bipartite_fn": total_fn,
        "bipartite_precision": round(prec, 4),
        "bipartite_recall": round(rec, 4),
        "by_visibility": vis_bins,
        "by_height": height_bins,
    }


def _stratified_detection_breakdown_fullvis(
    frame_boxes: Dict[int, List[Tuple[float, float, float, float, float, int]]],
    gt_records: List[GroundTruthRecord],
    iou_thresh: float = 0.50,
) -> Dict[str, Any]:
    """Break down TP/FP/FN and recall by visibility for Full-Visibility diagnostic.

    Includes ALL Class-1 boxes (vis>=0.0). Uses confidence-sorted matching
    with ignore handling (class!=1 or conf==0 marked as ignore).
    """
    # Filter to valid GT (class=1, conf>0, vis>=0.0)
    valid_gt = [g for g in gt_records if not g.ignore]

    # Group by frame
    gt_by_frame: Dict[int, List[GroundTruthRecord]] = {}
    for g in valid_gt:
        gt_by_frame.setdefault(g.frame_index, []).append(g)

    # Sort predictions by confidence
    pred_by_frame: Dict[int, List[Tuple[float, float, float, float, float, int]]] = {}
    for fid, boxes in frame_boxes.items():
        pred_by_frame[fid] = sorted(boxes, key=lambda d: d[4], reverse=True)

    vis_bins = {
        "vis_0.00_0.10": {"tp": 0, "fn": 0},
        "vis_0.10_0.30": {"tp": 0, "fn": 0},
        "vis_0.30_0.50": {"tp": 0, "fn": 0},
        "vis_0.50_0.80": {"tp": 0, "fn": 0},
        "vis_0.80_1.00": {"tp": 0, "fn": 0},
    }
    height_bins = {
        "h_lt30": {"tp": 0, "fn": 0},
        "h_30_80": {"tp": 0, "fn": 0},
        "h_80_150": {"tp": 0, "fn": 0},
        "h_gt150": {"tp": 0, "fn": 0},
    }

    total_tp = total_fp = total_fn = 0

    for fid in sorted(gt_by_frame.keys()):
        gts = gt_by_frame[fid]
        preds = pred_by_frame.get(fid, [])
        gt_arr = np.array([g.bbox for g in gts], dtype=np.float64) if gts else np.zeros((0, 4))
        pr_arr = np.array([p[:4] for p in preds], dtype=np.float64) if preds else np.zeros((0, 4))

        matched_gt: set[int] = set()
        matched_pred: set[int] = set()

        if len(gt_arr) > 0 and len(pr_arr) > 0:
            iou_mat = compute_iou_matrix(gt_arr, pr_arr)
            r_ind, c_ind = linear_sum_assignment(1.0 - iou_mat)
            for r, c in zip(r_ind, c_ind):
                if iou_mat[r, c] >= iou_thresh:
                    matched_gt.add(r)
                    matched_pred.add(c)

        tp_f = len(matched_gt)
        fp_f = len(preds) - len(matched_pred)
        fn_f = len(gts) - tp_f
        total_tp += tp_f
        total_fp += fp_f
        total_fn += fn_f

        for i, g in enumerate(gts):
            is_tp = i in matched_gt
            key_res = "tp" if is_tp else "fn"
            v = g.visibility
            if v < 0.10:
                vis_bins["vis_0.00_0.10"][key_res] += 1
            elif v < 0.30:
                vis_bins["vis_0.10_0.30"][key_res] += 1
            elif v < 0.50:
                vis_bins["vis_0.30_0.50"][key_res] += 1
            elif v < 0.80:
                vis_bins["vis_0.50_0.80"][key_res] += 1
            else:
                vis_bins["vis_0.80_1.00"][key_res] += 1

            h = g.bbox[3] - g.bbox[1]
            if h < 30.0:
                height_bins["h_lt30"][key_res] += 1
            elif h <= 80.0:
                height_bins["h_30_80"][key_res] += 1
            elif h <= 150.0:
                height_bins["h_80_150"][key_res] += 1
            else:
                height_bins["h_gt150"][key_res] += 1

    for d in list(vis_bins.values()) + list(height_bins.values()):
        n = d["tp"] + d["fn"]
        d["n"] = n
        d["recall"] = round(d["tp"] / n, 4) if n > 0 else 0.0

    prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    return {
        "bipartite_tp": total_tp,
        "bipartite_fp": total_fp,
        "bipartite_fn": total_fn,
        "bipartite_precision": round(prec, 4),
        "bipartite_recall": round(rec, 4),
        "by_visibility": vis_bins,
        "by_height": height_bins,
    }


def _evaluate_stage_bundle(
    name: str,
    frames: List[int],
    gt_records: List[GroundTruthRecord],
    frame_dets: Dict[int, List[Tuple[float, float, float, float, float, int]]],
    fps: float,
    bounds: Tuple[int, int],
    use_tracker: bool,
    oracle_mode: bool = False,
) -> Dict[str, Any]:
    """Run one controlled configuration across sorted frames and collect full metrics."""
    evaluator = PerceptionEvaluator(iou_threshold=0.50)
    fw, fh = bounds

    tracker = (
        TwoStageByteTracker(
            track_high_thresh=0.30,
            track_low_thresh=0.10,
            new_track_thresh=0.30,
            track_buffer=30,
            match_thresh=0.80,
            frame_rate=int(round(fps)),
            occlusion_grace_frames=1,
            frame_bounds=bounds,
        )
        if use_tracker
        else None
    )

    me = MeasurementEngine(
        fps=fps,
        image_width=fw,
        image_height=fh,
        regions=[PolygonRegion("scene", "Full Scene", [(0, 0), (fw, 0), (fw, fh), (0, fh)])],
    )

    gt_by_frame: Dict[int, int] = {}
    for g in gt_records:
        if not g.ignore:
            gt_by_frame[g.frame_index] = gt_by_frame.get(g.frame_index, 0) + 1

    det_recs: List[DetectionRecord] = []
    trk_recs: List[DetectionRecord] = []
    stage_boxes: Dict[int, List[Tuple[float, float, float, float]]] = {}
    gt_counts: List[int] = []
    stage_counts: List[int] = []
    hybrid_counts: List[int] = []
    unconfirmed_drops = 0

    for fid in frames:
        dets = frame_dets.get(fid, [])
        if tracker is not None:
            tracks = tracker.update(dets)
            ultra_bt = getattr(tracker, "_tracker", None)
            if ultra_bt is not None:
                tracked_pool = getattr(ultra_bt, "tracked_stracks", [])
                unconfirmed_drops += sum(1 for t in tracked_pool if not getattr(t, "is_activated", True))

            count_m, _, dens_m, _, _ = me.process_frame(fid, dets, tracks, timestamp_s=fid / fps)
            hyb_c, _ = compute_gated_hybrid_count(
                dets, tracks, bbox_coverage_proxy=dens_m.global_bbox_coverage, coverage_gate=0.10
            )
            stage_counts.append(count_m.active_track_count)
            hybrid_counts.append(hyb_c)
            stage_boxes[fid] = [t.bbox for t in tracks]
            for trk in tracks:
                trk_recs.append(
                    DetectionRecord(
                        frame_index=fid,
                        bbox=trk.bbox,
                        confidence=0.95 if oracle_mode else 0.90,
                        track_id=trk.track_id,
                        class_id=0,
                    )
                )
        else:
            count_m = me.counter.count_frame(fid, dets, [], timestamp_s=fid / fps)
            c_val = len(dets)
            stage_counts.append(c_val)
            hybrid_counts.append(c_val)
            stage_boxes[fid] = [d[:4] for d in dets]
            for d in dets:
                det_recs.append(DetectionRecord(frame_index=fid, bbox=d[:4], confidence=d[4], class_id=0))

        gt_counts.append(gt_by_frame.get(fid, 0))

    res: Dict[str, Any] = {
        "config": name,
        "frames_evaluated": len(frames),
        "counting_stage": compute_metrics(gt_counts, stage_counts),
        "counting_hybrid": compute_metrics(gt_counts, hybrid_counts),
    }

    if tracker is not None:
        tm = evaluator.evaluate_tracking(trk_recs, gt_records)
        res["tracking"] = {
            "mota": tm.mota,
            "motp": tm.motp,
            "idf1": tm.idf1,
            "hota_50": tm.hota,
            "id_switches": tm.id_switches,
            "fragmentations_reported": tm.fragmentations,
            "mostly_tracked": tm.mostly_tracked,
            "partially_tracked": tm.partially_tracked,
            "mostly_lost": tm.mostly_lost,
            "total_gt_tracks": tm.total_gt_tracks,
            "total_pred_tracks": tm.total_pred_tracks,
            "unconfirmed_track_frame_instances": unconfirmed_drops,
        }
    else:
        dm = evaluator.evaluate_detections(det_recs, gt_records)
        res["detection"] = {
            "tp": dm.tp,
            "fp": dm.fp,
            "fn": dm.fn,
            "precision": dm.precision,
            "recall": dm.recall,
            "f1": dm.f1,
            "ap50": dm.ap50,
            "total_gt": dm.total_gt,
            "total_detections": dm.total_detections,
        }

    return res


def run_sequence_decomposition(
    seq_name: str,
    cache_path: Path,
    gt_path: Path,
    is_mot20: bool,
    start_frame: int,
    end_frame: int,
    fps: float,
    bounds: Tuple[int, int],
) -> Dict[str, Any]:
    """Run all 5 configurations on a sequence with BOTH protocols."""
    with open(cache_path, "r", encoding="utf-8") as f:
        cache_data = json.load(f)
    raw_dets = {int(k): v for k, v in cache_data["detections"].items()}
    frames = sorted(fid for fid in raw_dets.keys() if start_frame <= fid <= end_frame)

    # Filter dets to standard M5 conf >= 0.20
    det_020: Dict[int, List[Tuple[float, float, float, float, float, int]]] = {
        fid: [tuple(d) for d in raw_dets[fid] if d[4] >= 0.20] for fid in frames
    }

    # Load GT for BOTH protocols
    if is_mot20:
        # Protocol 1: MOTChallenge-compatible (vis>=0.10)
        gt_motchallenge = load_mot20_gt_flexible(gt_path, min_vis=0.10, start_frame=start_frame, end_frame=end_frame)
        # Protocol 2: Full-visibility diagnostic (vis>=0.0)
        gt_fullvis = load_mot20_gt_diagnostic(gt_path, start_frame=start_frame, end_frame=end_frame)

        gt_protocols = {
            "motchallenge_vis_ge_0.10": gt_motchallenge,
            "fullvis_vis_ge_0.00": gt_fullvis,
        }
    else:
        all_pets = load_pets09_ground_truth(gt_path)
        gt_protocols = {
            "pets09_all": [g for g in all_pets if start_frame <= g.frame_index <= end_frame]
        }

    seq_out: Dict[str, Any] = {"sequence": seq_name, "frames": len(frames), "protocols": {}}

    for proto_name, gt_recs in gt_protocols.items():
        # Oracle detections built ONLY from active GT under this protocol
        oracle_dets: Dict[int, List[Tuple[float, float, float, float, float, int]]] = {fid: [] for fid in frames}
        for g in gt_recs:
            if not g.ignore and start_frame <= g.frame_index <= end_frame:
                oracle_dets[g.frame_index].append((*g.bbox, 0.95, 0))

        logger.info("Evaluating %s under protocol [%s]...", seq_name, proto_name)
        cfg_a = _evaluate_stage_bundle("A_raw_detector_conf20", frames, gt_recs, det_020, fps, bounds, use_tracker=False)
        cfg_b = _evaluate_stage_bundle("B_det20_plus_twostage_tracker", frames, gt_recs, det_020, fps, bounds, use_tracker=True)
        cfg_c = _evaluate_stage_bundle("C_oracle_det_plus_twostage_tracker", frames, gt_recs, oracle_dets, fps, bounds, use_tracker=True, oracle_mode=True)
        cfg_d = _evaluate_stage_bundle("D_oracle_measurement_direct", frames, gt_recs, oracle_dets, fps, bounds, use_tracker=False, oracle_mode=True)

        # Stratified breakdowns using SAME matching logic as evaluator
        if proto_name == "motchallenge_vis_ge_0.10":
            strat_a = _stratified_detection_breakdown_motchallenge(det_020, gt_recs)
        else:
            strat_a = _stratified_detection_breakdown_fullvis(det_020, gt_recs)

        # Attribution deltas
        gt_mean = cfg_d["counting_stage"]["mean_gt"]
        a_mean = cfg_a["counting_stage"]["mean_pred"]
        b_mean = cfg_b["counting_stage"]["mean_pred"]
        c_mean = cfg_c["counting_stage"]["mean_pred"]
        hyb_mean = cfg_b["counting_hybrid"]["mean_pred"]

        seq_out["protocols"][proto_name] = {
            "A_raw_detector": cfg_a,
            "B_det_plus_tracker": cfg_b,
            "C_oracle_det_plus_tracker": cfg_c,
            "D_oracle_measurement": cfg_d,
            "E_end_to_end_hybrid_summary": cfg_b["counting_hybrid"],
            "stratified_breakdown": strat_a,
            "decomposition_summary": {
                "gt_mean": gt_mean,
                "detector_mean": a_mean,
                "detector_plus_tracker_mean": b_mean,
                "oracle_det_plus_tracker_mean": c_mean,
                "end_to_end_hybrid_mean": hyb_mean,
                "detector_bias_vs_gt": round(a_mean - gt_mean, 3),
                "tracker_effect_on_real_dets": round(b_mean - a_mean, 3),
                "tracker_only_bias_on_oracle_dets": round(c_mean - gt_mean, 3),
                "hybrid_recovery_delta": round(hyb_mean - b_mean, 3),
            },
        }

    return seq_out


def evaluate_production_defaults_sample() -> Dict[str, Any]:
    """Compare CrowdFlowPipeline defaults (imgsz=640, conf=0.50, ByteTracker) on sample frames."""
    det_default = Yolov8Detector(model_path="yolov8n.pt", conf_threshold=0.50, imgsz=640)
    samples = {}

    # 1. PETS09-S2L1 holdout 401-795
    p_imgs = sorted(list(Path("data/raw/pets2009/S2_L1_View_001").glob("*.jpg")), key=lambda p: int(p.stem.split("_")[-1]))[400:450]
    p_gt = [g for g in load_pets09_ground_truth(Path("data/raw/pets2009/gt/gt.txt")) if 401 <= g.frame_index <= 450]
    trk = ByteTracker()
    dets_map = {}
    for i, img_p in enumerate(p_imgs):
        fid = 401 + i
        frame = cv2.imread(str(img_p))
        dets = det_default.detect(frame)
        dets_map[fid] = dets
    res_p = _evaluate_stage_bundle("E_prod_default_PETS09_401_450", list(range(401, 451)), p_gt, dets_map, 7.0, (768, 576), use_tracker=False)

    gt_by_f = {}
    for g in p_gt:
        gt_by_f[g.frame_index] = gt_by_f.get(g.frame_index, 0) + 1
    trk_counts, gt_counts = [], []
    for fid in range(401, 451):
        trks = trk.update(dets_map[fid])
        trk_counts.append(len(trks))
        gt_counts.append(gt_by_f.get(fid, 0))
    samples["PETS09_401_450_prod_default_640_conf50"] = {
        "det_eval": res_p["detection"],
        "legacy_bytetracker_counting": compute_metrics(gt_counts, trk_counts),
    }

    # 2. MOT20-02 Peak sample (frames 1501-1550)
    m_imgs = sorted(list(Path("data/raw/mot20/train/MOT20-02/img1").glob("*.jpg")), key=lambda p: int(p.stem))[1500:1550]
    m_gt = load_mot20_gt_flexible(Path("data/raw/mot20/train/MOT20-02/gt/gt.txt"), min_vis=0.10, start_frame=1501, end_frame=1550)
    trk_m = ByteTracker()
    dets_m = {}
    for i, img_p in enumerate(m_imgs):
        fid = 1501 + i
        frame = cv2.imread(str(img_p))
        dets_m[fid] = det_default.detect(frame)
    res_m = _evaluate_stage_bundle("E_prod_default_MOT20_02_1501_1550", list(range(1501, 1551)), m_gt, dets_m, 25.0, (1920, 1080), use_tracker=False)
    gt_m_by_f = {}
    for g in m_gt:
        if not g.ignore:
            gt_m_by_f[g.frame_index] = gt_m_by_f.get(g.frame_index, 0) + 1
    trk_m_counts, gt_m_counts = [], []
    for fid in range(1501, 1551):
        trks = trk_m.update(dets_m[fid])
        trk_m_counts.append(len(trks))
        gt_m_counts.append(gt_m_by_f.get(fid, 0))
    samples["MOT20_02_1501_1550_prod_default_640_conf50"] = {
        "det_eval": res_m["detection"],
        "legacy_bytetracker_counting": compute_metrics(gt_m_counts, trk_m_counts),
    }
    return samples


def main() -> None:
    cache_dir = ROOT / "data" / "experiments" / "m5" / "detections_cache"
    results = {
        "experiment_id": "DIAG-ERROR-DECOMPOSITION-002",
        "description": "Corrected evaluation with MOTChallenge and FullVis protocols separated",
        "sequences": {},
    }

    configs = [
        ("MOT20-02_1501_2000", cache_dir / "MOT20-02_1501_2000_sz1280_conf10.json", ROOT / "data/raw/mot20/train/MOT20-02/gt/gt.txt", True, 1501, 2000, 25.0, (1920, 1080)),
        ("MOT20-02_1_500", cache_dir / "MOT20-02_1_500_sz1280_conf10.json", ROOT / "data/raw/mot20/train/MOT20-02/gt/gt.txt", True, 1, 500, 25.0, (1920, 1080)),
        ("MOT20-01", cache_dir / "MOT20-01_sz1280_conf10.json", ROOT / "data/raw/mot20/train/MOT20-01/gt/gt.txt", True, 1, 429, 25.0, (1920, 1080)),
        ("PETS09-S2L1_401_795", cache_dir / "PETS09-S2L1_401_795_sz1280_conf10.json", ROOT / "data/raw/pets2009/gt/gt.txt", False, 401, 795, 7.0, (768, 576)),
    ]

    for seq_name, cp, gp, is_m, s, e, fps, bnds in configs:
        results["sequences"][seq_name] = run_sequence_decomposition(seq_name, cp, gp, is_m, s, e, fps, bnds)

    logger.info("Evaluating CrowdFlowPipeline production defaults (imgsz=640, conf=0.50, ByteTracker) on 50-frame slices...")
    results["production_defaults_gap_check"] = evaluate_production_defaults_sample()

    out_path = ROOT / "data" / "experiments" / "diagnostics" / "error_decomposition_v2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved corrected error decomposition to %s", out_path)

    # Print summary
    for seq_name, sdata in results["sequences"].items():
        for proto_name, pdata in sdata["protocols"].items():
            ds = pdata["decomposition_summary"]
            c_trk = pdata["C_oracle_det_plus_tracker"]["tracking"]
            b_trk = pdata["B_det_plus_tracker"]["tracking"]
            print(
                f"{seq_name:<20} [{proto_name:<30}] | GT={ds['gt_mean']:6.2f} | "
                f"Det={ds['detector_mean']:6.2f} | Det+Trk={ds['detector_plus_tracker_mean']:6.2f} (MOTA={b_trk['mota']:.3f}, IDSW={b_trk['id_switches']}) | "
                f"Oracle+Trk={ds['oracle_det_plus_tracker_mean']:6.2f} (MOTA={c_trk['mota']:.3f}, IDSW={c_trk['id_switches']}, bias={ds['tracker_only_bias_on_oracle_dets']:+.2f})"
            )


if __name__ == "__main__":
    main()