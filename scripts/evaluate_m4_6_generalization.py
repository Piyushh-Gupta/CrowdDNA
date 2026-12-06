"""M4.6 Multi-Scene Generalization & Domain Shift Benchmark.

Evaluates the locked M4 detector/tracker/counter configuration across genuinely
available distinct scenes and density regimes:
1. PETS09-S2L1 View 001 (frames 401-795, Temporal Holdout, Sparse Calibrated ~5.5 ped)
2. MOT20-01 (frames 1-429, Indoor Exhibition Corridor, Medium-Dense ~38.4 ped)
3. MOT20-02 Ingress (frames 1-500, M3 Regression Benchmark ~33.9 ped)
4. MOT20-02 Peak (frames 1501-2000, Temporal Peak Congestion Regime ~50+ ped)

Clearly separates held-out dataset unavailability (Town Centre, Mall, MOT17,
ShanghaiTech) as NOT_RUN without synthesizing artificial replacements.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.evaluation.perception import DetectionRecord, GroundTruthRecord, PerceptionEvaluator
from crowdflow_dna.tracking.tracker import TwoStageByteTracker
from scripts.benchmark_perception import load_mot20_ground_truth, load_pets09_ground_truth
from scripts.evaluate_m4_3_counting import compute_metrics, hybrid_count_step

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("m4_6_generalization")


def eval_scene(
    scene_id: str,
    split_type: str,
    environment: str,
    img_files: List[Path],
    gt_records: List[GroundTruthRecord],
    detector: Yolov8Detector,
    fps: float,
    bounds: tuple[int, int],
    imgsz: int = 1280,
    conf: float = 0.20,
    batch_size: int = 16,
) -> Dict[str, Any]:
    evaluator = PerceptionEvaluator(iou_threshold=0.50)
    t0 = time.perf_counter()

    # Map frame files using their original frame index
    frame_dets: Dict[int, List[tuple]] = {}
    ordered_indices: List[int] = []
    for b_idx in range(0, len(img_files), batch_size):
        chunk = img_files[b_idx : b_idx + batch_size]
        imgs = [cv2.imread(str(p)) for p in chunk]
        results = detector._model(imgs, verbose=False, device=detector.device, imgsz=imgsz, conf=conf)
        for p, res in zip(chunk, results):
            f_idx = int("".join(filter(str.isdigit, p.stem.split("_")[-1])))
            ordered_indices.append(f_idx)
            dets: List[tuple] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clses = res.boxes.cls.cpu().numpy()
                for (x1, y1, x2, y2), c, cid in zip(xyxy, confs, clses):
                    if int(cid) == 0 and float(c) >= conf:
                        dets.append((float(x1), float(y1), float(x2), float(y2), float(c), 0))
            frame_dets[f_idx] = dets

    elapsed = time.perf_counter() - t0
    tracker = TwoStageByteTracker(
        0.30, 0.10, 0.30, 30, 0.80, frame_rate=int(round(fps)), occlusion_grace_frames=2, frame_bounds=bounds
    )

    det_recs: List[DetectionRecord] = []
    trk_recs: List[DetectionRecord] = []
    gt_counts_by_f: Dict[int, int] = {}
    for g in gt_records:
        if not g.ignore:
            gt_counts_by_f[g.frame_index] = gt_counts_by_f.get(g.frame_index, 0) + 1

    gt_c_list, trk_c_list, hyb_c_list = [], [], []
    for f_idx in sorted(ordered_indices):
        dets = frame_dets[f_idx]
        tracks = tracker.update(dets)
        hyb_c, _ = hybrid_count_step(dets, tracks)

        gt_c_list.append(gt_counts_by_f.get(f_idx, 0))
        trk_c_list.append(len(tracks))
        hyb_c_list.append(hyb_c)

        for d in dets:
            det_recs.append(DetectionRecord(frame_index=f_idx, bbox=d[:4], confidence=d[4], class_id=0))
        for trk in tracks:
            trk_recs.append(DetectionRecord(frame_index=f_idx, bbox=trk.bbox, confidence=0.90, track_id=trk.track_id, class_id=0))

    dm = evaluator.evaluate_detections(det_recs, gt_records)
    tm = evaluator.evaluate_tracking(trk_recs, gt_records)

    return {
        "scene_id": scene_id,
        "split_classification": split_type,
        "environment": environment,
        "evaluated_frames": len(ordered_indices),
        "fps_cpu": round(len(ordered_indices) / elapsed, 2),
        "detection": {"precision": dm.precision, "recall": dm.recall, "ap50": dm.ap50},
        "tracking": {"mota": tm.mota, "idf1": tm.idf1, "hota_50": tm.hota_50, "id_switches": tm.id_switches},
        "counting_track": compute_metrics(gt_c_list, trk_c_list),
        "counting_hybrid": compute_metrics(gt_c_list, hyb_c_list),
    }


def main() -> None:
    detector = Yolov8Detector(model_path="yolov8n.pt")
    p_imgs = sorted(list(Path("data/raw/pets2009/S2_L1_View_001").glob("*.jpg")), key=lambda p: int(p.stem.split("_")[-1]))
    p_gt_all = load_pets09_ground_truth(Path("data/raw/pets2009/gt/gt.txt"))
    # Temporal Holdout: frames 401-795 (image files 000001..000795 and GT are both 1-indexed)
    p_hold_imgs = p_imgs[400:]

    m01_imgs = sorted(list(Path("data/raw/mot20/train/MOT20-01/img1").glob("*.jpg")), key=lambda p: int(p.stem))
    m01_gt = load_mot20_ground_truth(Path("data/raw/mot20/train/MOT20-01/gt/gt.txt"))

    m02_imgs_all = sorted(list(Path("data/raw/mot20/train/MOT20-02/img1").glob("*.jpg")), key=lambda p: int(p.stem))
    m02_gt_all = load_mot20_ground_truth(Path("data/raw/mot20/train/MOT20-02/gt/gt.txt"))

    p_hold_gt = [g for g in p_gt_all if g.frame_index >= 401]
    results: Dict[str, Any] = {
        "experiment_id": "EXP-M4-6-GENERALIZATION-001",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": detector.device,
        "evaluated_sequences": {},
        "unavailable_heldout_datasets": {
            "town_centre": "NOT_RUN (Archive not downloaded locally)",
            "mall": "NOT_RUN (Archive not downloaded locally)",
            "mot17": "NOT_RUN (Archive not downloaded locally)",
            "shanghaitech_part_b": "NOT_RUN (Archive not downloaded locally)",
            "mot20_03_and_05": "NOT_RUN (Only MOT20-01 and MOT20-02 extracted locally)",
        },
    }

    p_res = eval_scene(
        "PETS09-S2L1_401_795",
        "Temporal Holdout (Same Camera)",
        "Outdoor low-density calibrated campus (768x576, 7 FPS)",
        p_hold_imgs,
        p_hold_gt,
        detector,
        7.0,
        (768, 576),
    )
    results["evaluated_sequences"]["PETS09-S2L1_TemporalHoldout"] = p_res

    m01_res = eval_scene(
        "MOT20-01",
        "In-Domain Tuning Corridor",
        "Indoor high-density hall (1920x1080, 25 FPS)",
        m01_imgs,
        m01_gt,
        detector,
        25.0,
        (1920, 1080),
    )
    results["evaluated_sequences"]["MOT20-01"] = m01_res

    m02_ing_res = eval_scene(
        "MOT20-02_1_500",
        "M3 Regression Benchmark (Ingress)",
        "Indoor dense hall ingress (1920x1080, 25 FPS)",
        m02_imgs_all[:500],
        [g for g in m02_gt_all if g.frame_index <= 500],
        detector,
        25.0,
        (1920, 1080),
    )
    results["evaluated_sequences"]["MOT20-02_Ingress_500"] = m02_ing_res

    m02_peak_res = eval_scene(
        "MOT20-02_1501_2000",
        "Temporal Peak Density Continuation (Dense Shift)",
        "Indoor extreme peak crowd density (1920x1080, 25 FPS)",
        m02_imgs_all[1500:2000],
        [g for g in m02_gt_all if 1501 <= g.frame_index <= 2000],
        detector,
        25.0,
        (1920, 1080),
    )
    results["evaluated_sequences"]["MOT20-02_Peak_500"] = m02_peak_res

    out = Path("data/experiments/m4/m4_6_generalization.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for k, v in results["evaluated_sequences"].items():
        logger.info(
            "%s [%s]: DetAP50=%.4f HOTA50=%.4f TrackMAE=%.3f HybridMAE=%.3f",
            k, v["split_classification"], v["detection"]["ap50"], v["tracking"]["hota_50"],
            v["counting_track"]["mae"], v["counting_hybrid"]["mae"],
        )


if __name__ == "__main__":
    main()
