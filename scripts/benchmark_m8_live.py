"""Measure live replay or a continuous local RTSP fixture using the production worker."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from crowdflow_dna.live.schemas import SessionConfig
from crowdflow_dna.live.session import LiveSession
from crowdflow_dna.live.sources import Source


def main() -> None:
    """Replay a video and persist one bounded telemetry row per observation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--mode", default="discrete_tracking",
                        choices=["discrete_tracking", "hybrid", "standalone_density"])
    parser.add_argument("--sampling", default="fixed", choices=["fixed", "adaptive"])
    parser.add_argument("--interval", default=3, type=int)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--rtsp-port", type=int, help="Read the loopback RTSP fixture at /crowd instead of the file.")
    parser.add_argument("--capture-artifacts", action="store_true", help="Retain scientific rows and MOT samples.")
    args = parser.parse_args()
    if args.rtsp_port is not None and not 1 <= args.rtsp_port <= 65535:
        parser.error("--rtsp-port must be between 1 and 65535")
    args.output.mkdir(parents=True, exist_ok=False)
    settings = SessionConfig(
        source_id=args.video.name, counting_mode=args.mode, interval=args.interval, sampling=args.sampling,
        replay_loop=not args.once and args.rtsp_port is None,
    )
    timings: list[float] = []
    start = time.perf_counter()
    cpu_started = time.process_time()
    recent_detections: list[Any] = []
    with ExitStack() as stack:
        target = stack.enter_context((args.output / "telemetry.jsonl").open("w", encoding="utf-8"))
        if args.capture_artifacts:
            from crowdflow_dna.detection.detector import Yolov8Detector

            detect = Yolov8Detector.detect

            def capture_detections(self: Any, *args: Any, **kwargs: Any) -> Any:
                result = detect(self, *args, **kwargs)
                recent_detections[:] = result
                return result

            stack.enter_context(patch.object(Yolov8Detector, "detect", capture_detections))

        def record(observation: dict[str, Any], metrics: dict[str, Any]) -> None:
            timings.append(observation["latency_ms"])
            data = {
                "observation": observation["observation"],
                "timestamp_s": observation["timestamp_s"],
                "source_frame_index": observation["source_frame_index"],
                "epoch": observation["epoch"],
                "latency_ms": observation["latency_ms"],
                "observed_interval_s": observation["observed_interval_s"],
                "fresh": observation["fresh"],
                **metrics,
            }
            if args.capture_artifacts:
                data["measurement"] = observation
                data["raw_detections"] = recent_detections.copy()
            target.write(json.dumps(data) + "\n")
            target.flush()

        source = (
            Source(args.video.name, "rtsp", f"rtsp://127.0.0.1:{args.rtsp_port}/crowd", 1920, 1080, 25)
            if args.rtsp_port is not None else Source(args.video.name, "replay", str(args.video.resolve()))
        )
        session = LiveSession(settings, source, args.output, observation_sink=record)
        gpu = None
        with (args.output / "gpu.csv").open("w", encoding="utf-8") as gpu_stream:
            try:
                gpu = subprocess.Popen(
                    ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
                     "--format=csv,nounits", "--loop-ms=1000"], stdout=gpu_stream, stderr=subprocess.DEVNULL,
                )
            except FileNotFoundError:
                pass
            try:
                session.start()
                began_streaming = None
                while True:
                    result = session.snapshot(include_frame=False)
                    if result["state"] in {"completed", "failed", "stopped"}:
                        break
                    if timings and began_streaming is None:
                        began_streaming = time.perf_counter()
                    if time.perf_counter() - (began_streaming or start) >= args.seconds:
                        session.stop(wait=10)
                        break
                    time.sleep(0.1)
            finally:
                session.stop(wait=10)
                if gpu is not None:
                    gpu.terminate()
                    gpu.wait(timeout=3)
    elapsed = time.perf_counter() - start
    result = session.snapshot(include_frame=False)
    report = {
        "workload": str(args.video), "input_kind": source.kind, "elapsed_s": elapsed,
        "observations": len(timings), "average_analyzed_fps": len(timings) / elapsed,
        "process_mean_cpu_pct": 100 * (time.process_time() - cpu_started) / elapsed,
        "latency_ms": {f"p{p}": round(float(np.percentile(timings, p)), 2) for p in (50, 95, 99)}
        if timings else {},
        "session": result,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if result["state"] == "failed" or not timings:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
