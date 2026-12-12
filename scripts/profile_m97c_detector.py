"""Measure one detector arm and fixed tracker on a historical M7 offline clip."""

from __future__ import annotations

import argparse
from functools import wraps
import json
import logging
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from crowdflow_dna.detection.detector import BoundingBox, Yolov8Detector
from crowdflow_dna.pipeline import CrowdFlowPipeline
from scripts.benchmark_m7 import _run
from scripts.benchmark_m97b_tracker import _historical, make_tracker
from scripts.capture_m97c_detectors import CONFIGURATIONS, model_path, tiled_detect


def main() -> None:
    """Write fresh-process, warmup plus repeated profile data through the M7 runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=CONFIGURATIONS, required=True)
    parser.add_argument("--tracker", choices=("frozen", "bot_match_092"), default="frozen")
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA device is required")
    model, resolution, tiles = CONFIGURATIONS[args.candidate]
    weights_path, checkpoint = model_path(model, args.weights)
    _, frozen = _historical(args.historical, args.clip.stem)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "pid.txt").write_text(str(os.getpid()), encoding="ascii")
    logging.basicConfig(level=logging.ERROR)
    original_init = Yolov8Detector.__init__
    original_detect = Yolov8Detector.detect
    original_prepare = CrowdFlowPipeline._prepare_analysis

    @wraps(original_init)
    def initialize(detector: Yolov8Detector, *positional: Any, **keywords: Any) -> None:
        original_init(detector, *positional, **(keywords | {"model_path": str(weights_path), "imgsz": resolution}))

    @wraps(original_detect)
    def detect(detector: Yolov8Detector, image: np.ndarray, *positional: Any, **keywords: Any) -> list[BoundingBox]:
        if tiles:
            return tiled_detect(image, lambda part: original_detect(detector, part, *positional, **keywords))
        return original_detect(detector, image, *positional, **keywords)

    def prepare(pipeline: CrowdFlowPipeline, metadata: dict[str, Any], reasons: list[str],
                *, live: bool = False) -> Any:
        if pipeline._tracker is None and args.tracker != "frozen":
            pipeline._tracker = make_tracker(args.tracker, metadata["fps"], metadata["sample_rate"])
        return original_prepare(pipeline, metadata, reasons, live=live)

    with (patch.object(Yolov8Detector, "__init__", initialize),
          patch.object(Yolov8Detector, "detect", detect),
          patch.object(CrowdFlowPipeline, "_prepare_analysis", prepare)):
        for repetition in range(4):
            row = _run(args.clip.resolve(), "discrete_tracking", Path.cwd(), repetition, args.out, True)
            capture_path = args.out / f"{args.clip.stem}--discrete_tracking--{repetition}.json"
            capture = json.loads(capture_path.read_text(encoding="utf-8"))
            if (capture["metadata"]["performance"]["detector_device"] != "cuda"
                    or len(capture["raw_detections"]) != len(frozen["raw_detections"])):
                raise RuntimeError("Profile must retain CUDA and full source observation coverage")
            if args.candidate == "frozen" and capture["raw_detections"] != frozen["raw_detections"]:
                raise RuntimeError("Frozen detector replay diverged from the reference")
            row.update(candidate=args.candidate, tracker=args.tracker, warmup=repetition == 0, weights_sha256=checkpoint)
            with (args.out / "runs.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            print(args.candidate, args.tracker, args.clip.stem, repetition, round(row["wall_s"], 3), flush=True)


if __name__ == "__main__":
    main()
