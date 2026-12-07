"""Screen CUDA precision, detection batch size, and CSRNet layout on tuning footage."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from crowdflow_dna.density.csrnet import CSRNetDensityEstimator
from crowdflow_dna.detection.detector import Yolov8Detector


def _frames(path: Path) -> list[np.ndarray]:
    reader = cv2.VideoCapture(str(path))
    result = []
    try:
        for index in range(24):
            ok, frame = reader.read()
            if not ok:
                break
            if index % 3 == 0:
                result.append(frame)
    finally:
        reader.release()
    if len(result) != 8:
        raise ValueError("Tuning requires at least 24 source frames.")
    return result


def _detector(frames: list[np.ndarray]) -> list[dict[str, Any]]:
    rows = []
    reference: list[np.ndarray] = []
    for half in (False, True):
        detector = Yolov8Detector(
            model_path="yolov8s.pt", device="cuda", half=half,
        )
        for batch in (1, 2, 4, 8):
            durations = []
            stages: dict[str, list[float]] = defaultdict(list)
            boxes = []
            torch.cuda.reset_peak_memory_stats()
            try:
                for repeat in range(4):
                    start = perf_counter()
                    boxes = []
                    for i in range(0, len(frames), batch):
                        results = detector._model(
                            frames[i:i + batch], device=detector.device, half=half, verbose=False,
                            imgsz=detector.imgsz, conf=detector._confidence_threshold,
                            iou=detector.iou_threshold, max_det=detector.max_det, classes=[0],
                        )
                        for result in results:
                            boxes.append(result.boxes.data.cpu().numpy())
                            if repeat:
                                for name, latency in result.speed.items():
                                    stages[name].append(latency)
                    if repeat:
                        durations.append(1000 * (perf_counter() - start) / len(frames))
            except (RuntimeError, torch.OutOfMemoryError) as exc:
                rows.append({"batch": batch, "half": half, "error": str(exc)})
                continue
            if not reference:
                reference = boxes
            rows.append({
                "batch": batch, "half": half, "median_wall_ms_per_frame": median(durations),
                "stage_median_ms": {key: median(values) for key, values in stages.items()},
                "exact_reference_frames": sum(np.array_equal(a, b) for a, b in zip(reference, boxes, strict=True)),
                "count_difference_frames": sum(len(a) != len(b) for a, b in zip(reference, boxes, strict=True)),
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            })
    return rows


def _density(frames: list[np.ndarray]) -> list[dict[str, Any]]:
    estimator = CSRNetDensityEstimator(
        weights_path="models/density/csrnet_shanghaitech.pth", target_resolution=(1280, 720), device="cuda",
    )
    if estimator.model is None:
        raise RuntimeError(estimator.error_reason)
    model = estimator.model
    tensors = [
        estimator._transform(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize(
            (1280, 720), Image.Resampling.BILINEAR,
        )).unsqueeze(0).to("cuda")
        for frame in frames
    ]
    rows = []
    reference: list[float] = []
    for channels_last, mixed in ((False, False), (True, False), (True, True)):
        layout = torch.channels_last if channels_last else torch.contiguous_format
        model.to(memory_format=layout)
        for use_inference_mode in ((False, True) if not channels_last else (True,)):
            durations = []
            counts = []
            torch.cuda.reset_peak_memory_stats()
            gradient_scope = torch.inference_mode if use_inference_mode else torch.no_grad
            for repeat in range(4):
                counts = []
                torch.cuda.synchronize()
                start = perf_counter()
                with gradient_scope(), (torch.autocast("cuda") if mixed else nullcontext()):
                    for tensor in tensors:
                        output = model(tensor.contiguous(memory_format=layout))
                        counts.append(float(output.float().clamp_min(0).sum().item()))
                if repeat:
                    durations.append(1000 * (perf_counter() - start) / len(frames))
            if not reference:
                reference = counts
            rows.append({
                "channels_last": channels_last, "autocast_fp16": mixed, "inference_mode": use_inference_mode,
                "median_gpu_path_ms_per_frame": median(durations),
                "max_absolute_count_delta": max(abs(a - b) for a, b in zip(reference, counts, strict=True)),
                "rounded_count_differences": sum(round(a, 2) != round(b, 2) for a, b in zip(reference, counts, strict=True)),
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            })
    return rows


def main() -> None:
    """Collect warm latency and compare candidate outputs to FP32 references."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("a working CUDA device is required")
    frames = _frames(args.clip)
    args.out.write_text(json.dumps({
        "clip": str(args.clip), "frames": len(frames), "warm_repetitions": 3,
        "detector": _detector(frames), "csrnet": _density(frames),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
