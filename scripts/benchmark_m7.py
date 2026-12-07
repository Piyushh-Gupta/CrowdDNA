"""Compare the same video workloads against isolated M6 and M7 source trees."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
import time
from typing import Any
from unittest.mock import patch

import numpy as np
import psutil
import torch


MODES = ("discrete_tracking", "standalone_density", "hybrid")


def _statistics(values: list[float]) -> dict[str, float]:
    return {
        "total_ms": round(sum(values) * 1000, 3),
        **{
            f"p{percentile}_ms": round(float(np.percentile(values, percentile)) * 1000, 3)
            for percentile in (50, 95, 99)
        },
    }


def _sample_resources(stop: Event, samples: list[dict[str, float]]) -> None:
    process = psutil.Process()
    process.cpu_percent()
    while not stop.wait(0.25):
        rss = process.memory_info().rss
        for child in process.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except psutil.Error:
                continue
        samples.append({"rss_mib": rss / 2**20, "process_cpu_pct": process.cpu_percent()})


def _run(
    clip: Path, mode: str, weights: Path, repetition: int, output: Path, profile: bool,
) -> dict[str, Any]:
    from crowdflow_dna.api.services.inference_service import InferenceService
    from crowdflow_dna.density.csrnet import CSRNetDensityEstimator
    from crowdflow_dna.detection.detector import Yolov8Detector
    from crowdflow_dna.indicators.engine import IndicatorEngine
    from crowdflow_dna.ingestion.video_loader import VideoIngestor
    from crowdflow_dna.measurement.engine import MeasurementEngine
    from crowdflow_dna.pipeline import CrowdFlowPipeline
    from crowdflow_dna.rendering.video_renderer import FrameAnnotator
    from crowdflow_dna.tracking.tracker import BoTSORTTracker

    durations: dict[str, list[float]] = defaultdict(list)
    detections: list[list[Any]] = []

    def timed(owner: type, method: str, stage: str) -> Any:
        original = getattr(owner, method)

        @wraps(original)
        def measured(self: Any, *args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            value = original(self, *args, **kwargs)
            if profile:
                durations[stage].append(time.perf_counter() - start)
            if owner is Yolov8Detector:
                detections.append(value)
            return value

        return patch.object(owner, method, measured)

    original_decode = VideoIngestor._sample_frames_ffmpeg

    def decode(self: Any, *args: Any, **kwargs: Any) -> Any:
        iterator = original_decode(self, *args, **kwargs)
        try:
            while True:
                start = time.perf_counter()
                try:
                    frame = next(iterator)
                except StopIteration:
                    return
                durations["decode_wait"].append(time.perf_counter() - start)
                yield frame
        finally:
            iterator.close()

    original_popen = subprocess.Popen

    def timed_popen(command: list[str], *args: Any, **kwargs: Any) -> Any:
        process = original_popen(command, *args, **kwargs)
        if isinstance(command, list) and command[0] == "ffmpeg" and "libx264" in command:
            raw_stdin = process.stdin
            original_wait = process.wait

            class EncoderInput:
                def write(self, data: bytes | memoryview) -> int:
                    start = time.perf_counter()
                    written = raw_stdin.write(data)
                    durations["encode_pipe_write"].append(time.perf_counter() - start)
                    return written

                def close(self) -> None:
                    raw_stdin.close()

            def wait(*args: Any, **kwargs: Any) -> int:
                start = time.perf_counter()
                code = original_wait(*args, **kwargs)
                durations["encoder_finalize"].append(time.perf_counter() - start)
                return code

            process.stdin = EncoderInput()
            process.wait = wait
        return process

    model = weights / "models/crowddna_rf_v1.joblib"
    pipe = CrowdFlowPipeline(
        model_path=str(model) if model.is_file() else "rules",
        counting_mode=mode,
        detector_model_path=str(weights / "yolov8s.pt"),
        density_weights_path=weights / "models/density/csrnet_shanghaitech.pth",
    )
    samples: list[dict[str, float]] = []
    stop = Event()
    sampler = Thread(target=_sample_resources, args=(stop, samples), daemon=True)
    sampler.start()
    started_unix_seconds = time.time()
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with ExitStack() as stack:
            stack.enter_context(timed(Yolov8Detector, "detect", "detection"))
            if profile:
                stack.enter_context(patch.object(VideoIngestor, "_sample_frames_ffmpeg", decode))
                stack.enter_context(patch.object(subprocess, "Popen", timed_popen))
                for owner, method, stage in (
                    (BoTSORTTracker, "update", "tracking"),
                    (CSRNetDensityEstimator, "estimate", "csrnet"),
                    (MeasurementEngine, "process_frame", "measurements"),
                    (IndicatorEngine, "evaluate_frame", "indicators"),
                    (FrameAnnotator, "annotate", "rendering"),
                    (CrowdFlowPipeline, "_process_frame", "frame_total"),
                ):
                    stack.enter_context(timed(owner, method, stage))
            start = time.perf_counter()
            result = pipe.run(str(clip))
            elapsed = time.perf_counter() - start
        start = time.perf_counter()
        dto = InferenceService.convert_result_to_dto(result)
        serialized = dto.model_dump_json()
        serialization = time.perf_counter() - start
        payload = json.loads(serialized)
        payload["raw_detections"] = detections
        payload["mot_predictions"] = result.mot_predictions
        with Path(result.output_video_path).open("rb") as video:
            payload["annotated_sha256"] = hashlib.file_digest(video, "sha256").hexdigest()
        Path(result.output_video_path).unlink()
    finally:
        stop.set()
        sampler.join()

    stem = f"{clip.stem}--{mode}--{repetition}"
    (output / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")
    frames = len(result.timeline)
    metadata = result.metadata
    return {
        "sequence": clip.stem, "mode": mode, "repetition": repetition,
        "started_unix_seconds": started_unix_seconds,
        "cache_state": "first_in_process" if repetition == 0 else "warm_process_new_job",
        "video_sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
        "source_fps": metadata["fps"], "sampling_interval": metadata["sample_rate"],
        "frames": frames, "wall_s": elapsed + serialization,
        "serialization_ms": serialization * 1000,
        "result_bytes": len(serialized.encode("utf-8")),
        "analyzed_fps": frames / (elapsed + serialization),
        "source_realtime_factor": metadata["duration_seconds"] / (elapsed + serialization),
        "rss_peak_sample_mib": max((sample["rss_mib"] for sample in samples), default=None),
        "mean_process_cpu_pct": float(np.mean([s["process_cpu_pct"] for s in samples])) if samples else None,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
        "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else None,
        "stages": {stage: _statistics(values) for stage, values in durations.items()},
    }


def main() -> None:
    """Run one or more workloads and retain metrics and parity artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights-root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, action="append")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--gpu-telemetry", action="store_true", help="Sample device-wide NVIDIA telemetry at 500 ms.")
    parser.add_argument("clips", type=Path, nargs="+")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    sys.path.insert(0, str(args.source.resolve()))
    logging.basicConfig(level=logging.ERROR)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "runs.jsonl").exists():
        parser.error("--out already has benchmark results; choose a new directory")
    with ExitStack() as stack:
        if args.gpu_telemetry:
            gpu_csv = stack.enter_context((args.out / "gpu.csv").open("w", encoding="utf-8"))
            monitor = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used",
                 "--format=csv,nounits", "--loop-ms=500"],
                stdout=gpu_csv,
            )
            stack.callback(monitor.wait, timeout=5)
            stack.callback(monitor.terminate)
        index = 0
        for clip in args.clips:
            for mode in args.mode or MODES:
                for repeat in range(args.repetitions):
                    row = _run(clip.resolve(), mode, args.weights_root.resolve(), index, args.out, args.profile)
                    row["workload_repeat"] = repeat + 1
                    with (args.out / "runs.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
                    index += 1


if __name__ == "__main__":
    main()
