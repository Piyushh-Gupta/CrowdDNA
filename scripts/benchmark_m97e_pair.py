"""Run a bounded two-camera feasibility assay with the current production live workers."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
from threading import Event, Thread, local
from time import perf_counter, sleep
from typing import Any
from unittest.mock import patch

import numpy as np
import psutil
import torch

from crowdflow_dna.live.capture import Capture
from crowdflow_dna.live.schemas import SessionConfig
from crowdflow_dna.live.session import LiveSession
from crowdflow_dna.live.sources import Source
from scripts.m97e_live_lab import installed_lab

TERMINAL = {"completed", "failed", "stopped"}


def percentiles(values: list[float]) -> dict[str, float]:
    """Summarize received-frame latency and scheduling delays."""
    return {f"p{n}": round(float(np.percentile(values, n)), 3) for n in (50, 95, 99)} if values else {}


def scan_coverage(captures: list[dict[str, Any]], observations: int, expired: int) -> dict[str, Any]:
    """Reconcile decoded, selected, overwritten, expired, pending and analyzed observations."""
    decoded = sum(row["decoded"] for row in captures)
    skipped = sum(row["planned_skips"] for row in captures)
    overwritten = sum(row["overwrites"] for row in captures)
    pending = sum(row["pending_at_close"] for row in captures)
    eligible = decoded-skipped
    return dict(decoded=decoded, planned_skips=skipped, eligible=eligible, overwrites=overwritten,
                expired=expired, pending_at_close=pending, observed=observations,
                unaccounted=eligible-overwritten-expired-pending-observations,
                source_coverage=observations/decoded if decoded else None,
                eligible_coverage=observations/eligible if eligible else None)


def _resources(path: Path, stop: Event, start: float) -> None:
    process = psutil.Process()
    with path.open("w", encoding="utf-8") as output:
        while not stop.is_set():
            children = 0
            for child in process.children(recursive=True):
                try:
                    children += child.memory_info().rss
                except psutil.Error:
                    continue
            output.write(json.dumps({
                "s": perf_counter()-start, "rss_mib": process.memory_info().rss/2**20,
                "child_rss_mib": children/2**20, "available_ram_mib": psutil.virtual_memory().available/2**20,
                "allocated_mib": torch.cuda.memory_allocated()/2**20,
                "reserved_mib": torch.cuda.memory_reserved()/2**20,
            }) + "\n")
            output.flush()
            stop.wait(1)


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main() -> None:
    """Benchmark two fixed-CFR sources with separate production state in one lab process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", type=Path, required=True)
    parser.add_argument("--station", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=270)
    args = parser.parse_args()
    if not 20 <= args.seconds <= 1800:
        parser.error("Use 20 to 1,800 seconds")
    args.output.mkdir(parents=True, exist_ok=False)

    from crowdflow_dna.detection.detector import Yolov8Detector

    memory_stop = Event()
    start = perf_counter()
    names = ("dense", "station")
    video_paths = dict(zip(names, (args.dense, args.station), strict=True))
    frames: dict[str, list[tuple[float, float, float]]] = {name: [] for name in names}
    end_counters: dict[str, dict[str, Any]] = {name: {} for name in names}
    epochs: dict[str, set[int]] = {name: set() for name in names}
    capture_records: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    recent = local()
    original_detect = Yolov8Detector.detect
    original_close = Capture.close

    def detect(self: Any, *a: Any, **kw: Any) -> Any:
        boxes = original_detect(self, *a, **kw)
        recent.boxes = boxes
        return boxes

    def close(self: Capture) -> None:
        original_close(self)
        capture_records[self.source.id].append(dict(decoded=self.frames_seen, planned_skips=self.sampling_skips,
                                                   overwrites=self.overwritten, pending_at_close=self._queue.qsize(),
                                                   ffmpeg_exited=self._process is None or self._process.poll() is not None))

    with ExitStack() as stack:
        admission, scheduler = stack.enter_context(installed_lab())
        stack.enter_context(patch.object(Yolov8Detector, "detect", detect))
        stack.enter_context(patch.object(Capture, "close", close))
        outputs = {name: stack.enter_context((args.output / f"{name}.jsonl").open("w", encoding="utf-8"))
                   for name in names}

        def sink(name: str, observation: dict[str, Any], metrics: dict[str, Any]) -> None:
            sample = (perf_counter()-start, observation["latency_ms"], scheduler.last_wait_ms())
            frames[name].append(sample)
            end_counters[name] = metrics.copy()
            epochs[name].add(observation["epoch"])
            row = dict(observation=observation["observation"], source_frame_index=observation["source_frame_index"],
                       timestamp_s=observation["timestamp_s"], epoch=observation["epoch"], latency_ms=sample[1],
                       scheduler_wait_ms=sample[2], elapsed_s=sample[0], fresh=observation["fresh"], **metrics)
            limit = 750 if name == "dense" else 429
            if observation["epoch"] == 1 and observation["source_frame_index"] <= limit:
                row.update(measurement=observation, raw_detections=getattr(recent, "boxes", []))
            outputs[name].write(json.dumps(row) + "\n")

        sessions = {
            name: LiveSession(SessionConfig(source_id=name, counting_mode="hybrid" if name == "dense"
                                            else "discrete_tracking", interval=3),
                              Source(name, "replay", str(video_paths[name].resolve())), args.output,
                              observation_sink=lambda row, metrics, name=name: sink(name, row, metrics))
            for name in names
        }
        device_log = stack.enter_context((args.output / "gpu.csv").open("w", encoding="utf-8"))
        gpu = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,memory.total",
                                "--format=csv,nounits", "--loop-ms=1000"], stdout=device_log, stderr=subprocess.DEVNULL)
        sampler = Thread(target=_resources, args=(args.output / "resources.jsonl", memory_stop, start), daemon=True)
        sampler.start()
        overlap = None
        end = None
        try:
            for session in sessions.values():
                session.start()
            while perf_counter()-start < args.seconds+45:
                now = perf_counter()-start
                if all(frames.values()) and overlap is None:
                    overlap = now
                if any(s.snapshot(include_frame=False)["state"] in TERMINAL for s in sessions.values()):
                    break
                if overlap is not None and now-overlap >= args.seconds:
                    end = now
                    break
                sleep(.15)
        finally:
            for session in sessions.values():
                session.stop()
            for session in sessions.values():
                session.stop(wait=12)
            memory_stop.set()
            sampler.join(timeout=4)
            gpu.terminate()
            gpu.wait(timeout=5)
        end = end if end is not None else perf_counter()-start
        report = dict(
            requested_s=args.seconds, concurrent_s=end-overlap if overlap is not None else 0,
            input_sha256={name: _sha(path) for name, path in video_paths.items()},
            model_sha256={path: _sha(Path(path)) for path in ("yolov8s.pt", "models/density/csrnet_shanghaitech.pth")},
            admission_released=not admission.live_active(), max_scheduler_waiters=scheduler.max_waiters,
            streams={},
        )
        for name, session in sessions.items():
            snapshot = session.snapshot(include_frame=False)
            steady = [sample for sample in frames[name] if overlap is not None and overlap+5 <= sample[0] <= end]
            report["streams"][name] = dict(
                state=snapshot["state"], metadata=snapshot["metadata"], epochs=sorted(epochs[name]),
                lifecycle=snapshot["events"],
                coverage=scan_coverage(capture_records[name], len(frames[name]), end_counters[name].get("expired_before_analysis", 0)),
                captures=capture_records[name], latency_ms=percentiles([item[1] for item in steady]),
                scheduler_wait_ms=percentiles([item[2] for item in steady]),
                steady_fps=len(steady)/(end-overlap-5) if steady else None,
            )
        (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if overlap is None or report["concurrent_s"] < args.seconds or not report["admission_released"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
