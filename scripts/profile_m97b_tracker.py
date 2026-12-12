"""Profile one tracker and one historical clip in a fresh GPU process."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from crowdflow_dna.pipeline import CrowdFlowPipeline
from scripts.benchmark_m7 import _run
from scripts.benchmark_m97b_tracker import TRACKERS, _historical, make_tracker, use_unfused_iou
from scripts.m97d_trajectory_arms import ARMS, make_arm


def main() -> None:
    """Use M7 instrumentation and verify that every run uses identical detections."""
    parser = argparse.ArgumentParser(description=__doc__)
    variants = parser.add_mutually_exclusive_group(required=True)
    variants.add_argument("--candidate", choices=TRACKERS)
    variants.add_argument("--trajectory-arm", choices=ARMS)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Use a fresh output directory: {args.out}")
    if not torch.cuda.is_available():
        parser.error("A CUDA device is required for paired runtime profiling")
    _, frozen = _historical(args.historical, args.clip.stem)
    args.out.mkdir(parents=True)
    (args.out / "pid.txt").write_text(str(os.getpid()), encoding="ascii")
    logging.basicConfig(level=logging.ERROR)
    original = CrowdFlowPipeline._prepare_analysis
    name = args.trajectory_arm or args.candidate
    factory = make_arm if args.trajectory_arm else make_tracker

    def prepare(pipeline: CrowdFlowPipeline, metadata: dict[str, Any], reasons: list[str],
                *, live: bool = False) -> Any:
        if pipeline._tracker is None and name != "frozen":
            pipeline._tracker = factory(name, metadata["fps"], metadata["sample_rate"])
        result = original(pipeline, metadata, reasons, live=live)
        if args.candidate == "bot_unfused_iou":
            use_unfused_iou(pipeline._tracker)
        return result

    with patch.object(CrowdFlowPipeline, "_prepare_analysis", prepare):
        for repetition in range(4):
            row = _run(args.clip.resolve(), "discrete_tracking", Path.cwd(), repetition, args.out, True)
            payload_path = args.out / f"{args.clip.stem}--discrete_tracking--{repetition}.json"
            capture = json.loads(payload_path.read_text(encoding="utf-8"))
            if capture["raw_detections"] != frozen["raw_detections"]:
                raise RuntimeError("Runtime replay produced different detections")
            if capture["metadata"]["performance"]["detector_device"] != "cuda":
                raise RuntimeError("Runtime replay left the frozen CUDA device")
            row["candidate"] = name
            row["warmup"] = repetition == 0
            with (args.out / "runs.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            print(name, args.clip.stem, repetition, row["wall_s"], flush=True)


if __name__ == "__main__":
    main()
