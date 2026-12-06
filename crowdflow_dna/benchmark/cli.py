"""CLI entrypoint for reproducible MOT detection, tracking, and counting benchmarks."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
from typing import Any, Dict

from crowdflow_dna.benchmark.runner import (
    BenchmarkConfig,
    evaluate_job_json_baseline,
    run_mot_benchmark,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CrowdDNA Reproducible MOT Benchmark CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Run MOT detection/tracking/counting benchmark")
    run_p.add_argument("--sequence-dir", required=True, help="Path to MOT sequence folder")
    run_p.add_argument("--model-path", default="yolov8n.pt", help="YOLO weights path or name")
    run_p.add_argument("--imgsz", type=int, default=640)
    run_p.add_argument("--conf", type=float, default=0.50)
    run_p.add_argument("--nms-iou", type=float, default=0.70)
    run_p.add_argument("--max-det", type=int, default=300)
    run_p.add_argument("--sample-rate", type=int, default=5)
    run_p.add_argument("--max-frames", type=int, default=None)
    run_p.add_argument(
        "--tracker",
        default="iou_basic",
        choices=["iou_basic", "two_stage_bytetrack", "botsort"],
    )
    run_p.add_argument("--tracker-params", default="{}", help="JSON dict of tracker hyperparameters")
    run_p.add_argument(
        "--counting-mode",
        default="discrete_tracking",
        choices=["discrete_tracking", "standalone_density", "hybrid"],
    )
    run_p.add_argument("--min-visibility", type=float, default=0.0)
    run_p.add_argument("--use-sahi", action="store_true")
    run_p.add_argument("--device", default=None)
    run_p.add_argument("--half", action="store_true")
    run_p.add_argument("--output-dir", default=None)
    run_p.add_argument("--no-trackeval", action="store_true")

    job_p = subparsers.add_parser("audit-job", help="Evaluate persisted job.json against MOT GT")
    job_p.add_argument("--job-json", required=True)
    job_p.add_argument("--sequence-dir", required=True)
    job_p.add_argument("--min-visibility", type=float, default=0.0)
    job_p.add_argument("--output-json", default=None)

    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()

    if args.command == "audit-job":
        summary = evaluate_job_json_baseline(
            job_json_path=args.job_json,
            sequence_dir=args.sequence_dir,
            min_visibility=args.min_visibility,
        )
        print(json.dumps(summary, indent=2))
        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    tracker_params: Dict[str, Any] = json.loads(args.tracker_params)
    cfg = BenchmarkConfig(
        sequence_dir=args.sequence_dir,
        model_path=args.model_path,
        imgsz=args.imgsz,
        conf_threshold=args.conf,
        nms_iou=args.nms_iou,
        max_det=args.max_det,
        sample_rate=args.sample_rate,
        max_frames=args.max_frames,
        tracker_type=args.tracker,
        tracker_params=tracker_params,
        counting_mode=args.counting_mode,
        min_visibility=args.min_visibility,
        use_sahi=args.use_sahi,
        device=args.device,
        half=args.half,
        output_dir=args.output_dir,
        run_trackeval=not args.no_trackeval,
    )
    res = run_mot_benchmark(cfg)
    compact = {
        "sequence_id": res.sequence_id,
        "environment": res.environment,
        "runtime": res.runtime,
        "counting_tracker": asdict(res.counting_tracker),
        "counting_raw_detector": asdict(res.counting_raw_detector),
        "detection_raw": res.detection_raw,
        "tracking": res.tracking,
        "trackeval": res.trackeval,
        "unique_gt_identities": res.unique_gt_identities,
        "unique_pred_identities": res.unique_pred_identities,
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
