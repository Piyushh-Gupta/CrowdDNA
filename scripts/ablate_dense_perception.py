"""Dense-Crowd Perception Ablation Study — Master Error Investigation Section 5.

Reproducibly evaluates on identical frame sets and both GT definitions:
Part 1 (Full sequences using cached 1280px conf>=0.10 detections):
  - Confidence thresholds: 0.50, 0.30, 0.20, 0.15, 0.10
  - Tracker thresholds paired with det_conf=0.20 and 0.15

Part 2 (Matched 30-frame live CPU slices across Peak, Dense, and Sparse):
  - Production default: imgsz=640, conf=0.50
  - M5 Baseline: imgsz=1280, conf=0.20, iou=0.70
  - Relaxed NMS: imgsz=1280, conf=0.20, iou=0.80
  - Native HD: imgsz=1920, conf=0.20, iou=0.70
  - SAHI current default: SlicedYolov8Detector(960x960, iou=0.50, ios=0.65)
  - SAHI relaxed IoS: SlicedYolov8Detector(960x960, iou=0.55, ios=0.95)

Outputs:
  data/experiments/diagnostics/dense_perception_ablation.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crowdflow_dna.detection.detector import Yolov8Detector  # noqa: E402
from crowdflow_dna.detection.sahi import SlicedYolov8Detector  # noqa: E402
from crowdflow_dna.evaluation.perception import DetectionRecord, PerceptionEvaluator  # noqa: E402
from crowdflow_dna.tracking.tracker import TwoStageByteTracker  # noqa: E402
from scripts.benchmark_perception import load_pets09_ground_truth  # noqa: E402
from scripts.evaluate_m4_3_counting import compute_metrics  # noqa: E402
from scripts.run_error_decomposition import load_mot20_gt_flexible  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dense_ablation")


def eval_dets_and_tracks(
    frames: List[int],
    frame_dets: Dict[int, List[Tuple[float, float, float, float, float, int]]],
    gt_records: List[Any],
    fps: float,
    bounds: Tuple[int, int],
    track_high: float = 0.30,
    track_low: float = 0.10,
    new_track: float = 0.30,
    grace: int = 1,
) -> Dict[str, Any]:
    evaluator = PerceptionEvaluator(iou_threshold=0.50)
    tracker = TwoStageByteTracker(
        track_high_thresh=track_high,
        track_low_thresh=track_low,
        new_track_thresh=new_track,
        track_buffer=30,
        match_thresh=0.80,
        frame_rate=int(round(fps)),
        occlusion_grace_frames=grace,
        frame_bounds=bounds,
    )
    gt_by_f: Dict[int, int] = {}
    for g in gt_records:
        if not g.ignore:
            gt_by_f[g.frame_index] = gt_by_f.get(g.frame_index, 0) + 1

    det_recs, trk_recs = [], []
    gt_c, det_c, trk_c = [], [], []
    for fid in frames:
        dets = frame_dets.get(fid, [])
        trks = tracker.update(dets)
        gt_c.append(gt_by_f.get(fid, 0))
        det_c.append(len(dets))
        trk_c.append(len(trks))
        for d in dets:
            det_recs.append(DetectionRecord(frame_index=fid, bbox=d[:4], confidence=d[4], class_id=0))
        for t in trks:
            trk_recs.append(DetectionRecord(frame_index=fid, bbox=t.bbox, confidence=0.90, track_id=t.track_id, class_id=0))

    dm = evaluator.evaluate_detections(det_recs, gt_records)
    tm = evaluator.evaluate_tracking(trk_recs, gt_records)
    return {
        "det_precision": dm.precision,
        "det_recall": dm.recall,
        "det_ap50": dm.ap50,
        "det_tp": dm.tp,
        "det_fp": dm.fp,
        "det_fn": dm.fn,
        "mota": tm.mota,
        "idf1": tm.idf1,
        "hota_50": tm.hota,
        "id_switches": tm.id_switches,
        "det_counting": compute_metrics(gt_c, det_c),
        "trk_counting": compute_metrics(gt_c, trk_c),
    }


def run_part1_confidence_and_tracker_sweep() -> Dict[str, Any]:
    cache_dir = ROOT / "data" / "experiments" / "m5" / "detections_cache"
    scenes = [
        ("MOT20-02_1501_2000", cache_dir / "MOT20-02_1501_2000_sz1280_conf10.json", ROOT / "data/raw/mot20/train/MOT20-02/gt/gt.txt", True, 1501, 2000, 25.0, (1920, 1080)),
        ("MOT20-01", cache_dir / "MOT20-01_sz1280_conf10.json", ROOT / "data/raw/mot20/train/MOT20-01/gt/gt.txt", True, 1, 429, 25.0, (1920, 1080)),
        ("PETS09-S2L1_401_795", cache_dir / "PETS09-S2L1_401_795_sz1280_conf10.json", ROOT / "data/raw/pets2009/gt/gt.txt", False, 401, 795, 7.0, (768, 576)),
    ]
    out: Dict[str, Any] = {}
    configs = [
        ("conf50_trk30", 0.50, 0.50, 0.50),
        ("conf30_trk30", 0.30, 0.30, 0.30),
        ("conf20_trk30_M4Locked", 0.20, 0.30, 0.30),
        ("conf20_trk20", 0.20, 0.20, 0.20),
        ("conf15_trk25_M5Tuned", 0.15, 0.25, 0.25),
        ("conf10_trk20", 0.10, 0.20, 0.20),
    ]
    for sc, cp, gp, is_m, s, e, fps, bnds in scenes:
        with open(cp, "r", encoding="utf-8") as f:
            raw = {int(k): v for k, v in json.load(f)["detections"].items()}
        frames = sorted(fid for fid in raw if s <= fid <= e)
        gt = (
            load_mot20_gt_flexible(gp, min_vis=0.10, start_frame=s, end_frame=e)
            if is_m
            else [g for g in load_pets09_ground_truth(gp) if s <= g.frame_index <= e]
        )
        out[sc] = {}
        for cname, dc, th, nt in configs:
            fd = {fid: [tuple(d) for d in raw[fid] if d[4] >= dc] for fid in frames}
            out[sc][cname] = eval_dets_and_tracks(frames, fd, gt, fps, bnds, track_high=th, new_track=nt)
    return out


def run_part2_resolution_nms_sahi() -> Dict[str, Any]:
    detector = Yolov8Detector("yolov8n.pt", conf_threshold=0.20)
    slices = [
        (
            "MOT20-02_Peak_1501_1530",
            sorted(list(Path("data/raw/mot20/train/MOT20-02/img1").glob("*.jpg")), key=lambda p: int(p.stem))[1500:1530],
            load_mot20_gt_flexible(Path("data/raw/mot20/train/MOT20-02/gt/gt.txt"), min_vis=0.10, start_frame=1501, end_frame=1530),
            1501,
            25.0,
            (1920, 1080),
        ),
        (
            "PETS09_401_430",
            sorted(list(Path("data/raw/pets2009/S2_L1_View_001").glob("*.jpg")), key=lambda p: int(p.stem.split("_")[-1]))[400:430],
            [g for g in load_pets09_ground_truth(Path("data/raw/pets2009/gt/gt.txt")) if 401 <= g.frame_index <= 430],
            401,
            7.0,
            (768, 576),
        ),
    ]

    variants = [
        ("YOLO_640_conf20_iou70", "yolo", 640, 0.20, 0.70),
        ("YOLO_1280_conf20_iou70_Baseline", "yolo", 1280, 0.20, 0.70),
        ("YOLO_1280_conf20_iou80_RelaxNMS", "yolo", 1280, 0.20, 0.80),
        ("YOLO_1920_conf20_iou70_NativeHD", "yolo", 1920, 0.20, 0.70),
        ("SAHI_960_conf20_iou50_ios65_Default", "sahi", 960, 0.20, 0.65),
        ("SAHI_960_conf20_iou55_ios95_NoAggressiveIoS", "sahi", 960, 0.20, 0.95),
    ]

    out: Dict[str, Any] = {}
    for sc, img_paths, gt, f_start, fps, bnds in slices:
        imgs = [cv2.imread(str(p)) for p in img_paths]
        frames = [f_start + i for i in range(len(imgs))]
        out[sc] = {}
        for vname, mode, sz, conf, param in variants:
            t0 = time.perf_counter()
            frame_dets: Dict[int, List[Tuple[float, float, float, float, float, int]]] = {}
            if mode == "yolo":
                for i, im in enumerate(imgs):
                    res = detector._model(im, verbose=False, device=detector.device, imgsz=sz, conf=conf, iou=param, max_det=500)[0]
                    dets = []
                    if res.boxes is not None and len(res.boxes) > 0:
                        for (x1, y1, x2, y2), c, cid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
                            if int(cid) == 0:
                                dets.append((float(x1), float(y1), float(x2), float(y2), float(c), 0))
                    frame_dets[f_start + i] = dets
            else:
                sahi = SlicedYolov8Detector(
                    base_detector=detector,
                    slice_width=960,
                    slice_height=960,
                    overlap_ratio=0.20,
                    include_full_frame=True,
                    merge_iou_threshold=0.50 if param < 0.8 else 0.55,
                    merge_ios_threshold=param,
                    patch_imgsz=sz,
                    full_frame_imgsz=1280,
                )
                for i, im in enumerate(imgs):
                    frame_dets[f_start + i] = sahi.detect(im, conf_threshold=conf)

            elapsed = time.perf_counter() - t0
            metrics = eval_dets_and_tracks(frames, frame_dets, gt, fps, bnds)
            metrics["elapsed_s"] = round(elapsed, 2)
            metrics["fps_cpu"] = round(len(imgs) / max(1e-6, elapsed), 2)
            out[sc][vname] = metrics
            logger.info("%s | %s -> Rec=%.4f, Prec=%.4f, AP50=%.4f, TrkMAE=%.2f, Bias=%+.2f, FPS=%.2f",
                        sc, vname, metrics["det_recall"], metrics["det_precision"], metrics["det_ap50"],
                        metrics["trk_counting"]["mae"], metrics["trk_counting"]["signed_bias"], metrics["fps_cpu"])
    return out


def main() -> None:
    logger.info("Running Part 1: Full-sequence confidence & tracker threshold sweep...")
    part1 = run_part1_confidence_and_tracker_sweep()
    logger.info("Running Part 2: Resolution, YOLO NMS IoU, and SAHI tiling ablation (30 frames)...")
    part2 = run_part2_resolution_nms_sahi()

    out_path = ROOT / "data" / "experiments" / "diagnostics" / "dense_perception_ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"part1_full_seq_sweep": part1, "part2_resolution_nms_sahi_30f": part2}, f, indent=2)
    logger.info("Saved ablation results to %s", out_path)


if __name__ == "__main__":
    main()
