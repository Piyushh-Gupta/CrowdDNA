"""Post-fix verification benchmark comparing updated evaluator & tracker vs baseline.

Saves new diagnostics artifact:
  data/experiments/diagnostics/benchmark_postfix_verification.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crowdflow_dna.evaluation.perception import DetectionRecord, PerceptionEvaluator  # noqa: E402
from crowdflow_dna.measurement.counter import compute_gated_hybrid_count  # noqa: E402
from crowdflow_dna.tracking.tracker import TwoStageByteTracker  # noqa: E402
from scripts.benchmark_perception import load_pets09_ground_truth  # noqa: E402
from scripts.evaluate_m4_3_counting import compute_metrics  # noqa: E402
from scripts.run_error_decomposition import load_mot20_gt_flexible  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("postfix_verify")


def main() -> None:
    cache_dir = ROOT / "data" / "experiments" / "m5" / "detections_cache"
    with open(ROOT / "data" / "experiments" / "m5" / "m5_dense_perception_benchmark.json", "r", encoding="utf-8") as f:
        baseline_m5 = json.load(f)["runs"]["M4_Locked_Grace1"]

    scenes = [
        ("PETS09-S2L1_401_795", cache_dir / "PETS09-S2L1_401_795_sz1280_conf10.json", ROOT / "data/raw/pets2009/gt/gt.txt", False, 401, 795, 7.0, (768, 576)),
        ("MOT20-02_1_500", cache_dir / "MOT20-02_1_500_sz1280_conf10.json", ROOT / "data/raw/mot20/train/MOT20-02/gt/gt.txt", True, 1, 500, 25.0, (1920, 1080)),
        ("MOT20-02_1501_2000", cache_dir / "MOT20-02_1501_2000_sz1280_conf10.json", ROOT / "data/raw/mot20/train/MOT20-02/gt/gt.txt", True, 1501, 2000, 25.0, (1920, 1080)),
        ("MOT20-01", cache_dir / "MOT20-01_sz1280_conf10.json", ROOT / "data/raw/mot20/train/MOT20-01/gt/gt.txt", True, 1, 429, 25.0, (1920, 1080)),
    ]

    results: Dict[str, Any] = {"experiment_id": "POSTFIX-BENCHMARK-VERIFY-001", "scenes": {}}
    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    for sc, cp, gp, is_m, s, e, fps, bnds in scenes:
        with open(cp, "r", encoding="utf-8") as f:
            raw = {int(k): v for k, v in json.load(f)["detections"].items()}
        frames = sorted(fid for fid in raw if s <= fid <= e)
        gt = (
            load_mot20_gt_flexible(gp, min_vis=0.10, start_frame=s, end_frame=e)
            if is_m
            else [g for g in load_pets09_ground_truth(gp) if s <= g.frame_index <= e]
        )
        gt_by_f: Dict[int, int] = {}
        for g in gt:
            if not g.ignore:
                gt_by_f[g.frame_index] = gt_by_f.get(g.frame_index, 0) + 1

        tracker = TwoStageByteTracker(
            track_high_thresh=0.30,
            track_low_thresh=0.10,
            new_track_thresh=0.30,
            track_buffer=30,
            match_thresh=0.80,
            frame_rate=int(round(fps)),
            occlusion_grace_frames=1,
            frame_bounds=bnds,
        )
        fw, fh = bnds
        frame_area = float(fw * fh)
        det_recs, trk_recs = [], []
        gt_c, trk_c, hyb_c = [], [], []

        for fid in frames:
            dets = [tuple(d) for d in raw[fid] if d[4] >= 0.20]
            trks = tracker.update(dets)
            cov = sum(max(0.0, d[2] - d[0]) * max(0.0, d[3] - d[1]) for d in dets) / frame_area
            hc, _ = compute_gated_hybrid_count(dets, trks, bbox_coverage_proxy=cov, coverage_gate=0.10)
            gt_c.append(gt_by_f.get(fid, 0))
            trk_c.append(len(trks))
            hyb_c.append(hc)
            for d in dets:
                det_recs.append(DetectionRecord(frame_index=fid, bbox=d[:4], confidence=d[4], class_id=0))
            for t in trks:
                trk_recs.append(DetectionRecord(frame_index=fid, bbox=t.bbox, confidence=0.90, track_id=t.track_id, class_id=0))

        dm = evaluator.evaluate_detections(det_recs, gt)
        tm = evaluator.evaluate_tracking(trk_recs, gt)
        cm_trk = compute_metrics(gt_c, trk_c)
        cm_hyb = compute_metrics(gt_c, hyb_c)
        base = baseline_m5[sc]

        results["scenes"][sc] = {
            "baseline_m5": {
                "ap50": base["detection"]["ap50"],
                "mota": base["tracking"]["mota"],
                "hota_50": base["tracking"]["hota_50"],
                "idf1": base["tracking"]["idf1"],
                "id_switches": base["tracking"]["id_switches"],
                "trk_mae": base["counting_track"]["mae"],
                "trk_bias": base["counting_track"]["signed_bias"],
                "trk_mape": base["counting_track"]["mape_pct"],
            },
            "post_fix": {
                "ap50": dm.ap50,
                "precision": dm.precision,
                "recall": dm.recall,
                "mota": tm.mota,
                "hota_50": tm.hota,
                "idf1": tm.idf1,
                "id_switches": tm.id_switches,
                "fragmentations": tm.fragmentations,
                "trk_mae": cm_trk["mae"],
                "trk_bias": cm_trk["signed_bias"],
                "trk_mape": cm_trk["mape_pct"],
                "trk_exact_frac": cm_trk["exact_frame_frac"],
                "hyb_mae": cm_hyb["mae"],
            },
        }
        pf = results["scenes"][sc]["post_fix"]
        bm = results["scenes"][sc]["baseline_m5"]
        print(
            f"{sc:<20} | AP50: {bm['ap50']:.4f}->{pf['ap50']:.4f} | MOTA: {bm['mota']:.4f}->{pf['mota']:.4f} | "
            f"HOTA: {bm['hota_50']:.4f}->{pf['hota_50']:.4f} | MAE: {bm['trk_mae']:.3f}->{pf['trk_mae']:.3f} | "
            f"Bias: {bm['trk_bias']:+.3f}->{pf['trk_bias']:+.3f} | Frags={pf['fragmentations']}"
        )

    out_path = ROOT / "data" / "experiments" / "diagnostics" / "benchmark_postfix_verification.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved post-fix verification to %s", out_path)


if __name__ == "__main__":
    main()
