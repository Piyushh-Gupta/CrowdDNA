"""Interruptible FFmpeg capture with a one-frame handoff to inference."""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass
from queue import Empty, Full, Queue
from typing import Any

import numpy as np

from crowdflow_dna.live.sources import Source
from crowdflow_dna.live.network import NetworkInlet


@dataclass(frozen=True)
class CapturedFrame:
    """Pixels and clocks for one observation."""

    bgr: np.ndarray
    index: int
    receipt_monotonic: float
    receipt_unix: float
    source_timestamp_s: float | None
    sampling_interval: int = 0


class Capture:
    """Continuously drain FFmpeg while keeping only the latest eligible frame."""

    def __init__(self, source: Source, metadata: dict[str, Any], interval: int) -> None:
        self.source = source
        self.metadata = metadata
        self.interval = interval
        self.frames_seen = 0
        self.sampling_skips = 0
        self.overwritten = 0
        self.last_receipt = time.perf_counter()
        self.done = threading.Event()
        self._stop = threading.Event()
        self._closed = False
        self._close_lock = threading.Lock()
        self._queue: Queue[CapturedFrame] = Queue(maxsize=1)
        self._process: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        self._inlet: NetworkInlet | None = None

    def start(self) -> None:
        """Open the enrolled input and start the blocked-read owner."""
        width, height = self.metadata["width"], self.metadata["height"]
        resize = [] if self.source.kind == "replay" else ["-vf", f"scale={width}:{height}"]
        try:
            with self._close_lock:
                if self._stop.is_set():
                    self.done.set()
                    return
                if self.source.kind in {"http", "rtsp"}:
                    self._inlet = NetworkInlet(self.source.locator)
            if self._inlet is not None:
                self._inlet.start()
            input_args = self.source.input_args(self._inlet.locator if self._inlet else None)
            if self.source.kind == "replay" and self.metadata.get("sample_in_decoder"):
                # Pace decoded frames on the CFR grid, including frames drained at EOF.
                input_args = input_args[1:]
            command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                *input_args, "-map", "0:v:0", "-an", "-sn", "-dn", *resize,
                "-fps_mode", "passthrough", "-threads:v", "2",
                "-c:v", "rawvideo", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
            ]
            with self._close_lock:
                if self._stop.is_set():
                    self.done.set()
                    return
                # FFmpeg diagnostics can contain passwords and signed URLs.
                self._process = subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
                self._reader = threading.Thread(target=self._read, name="live-ffmpeg-reader", daemon=True)
                self._reader.start()
        except BaseException:
            self.close()
            raise

    def _read(self) -> None:
        process = self._process
        assert process is not None and process.stdout is not None
        width, height = self.metadata["width"], self.metadata["height"]
        size = width * height * 3
        certified_replay = self.source.kind == "replay" and self.metadata.get("sample_in_decoder", False)
        replay_started: float | None = None
        try:
            while not self._stop.is_set():
                buffer = bytearray(size)
                if process.stdout.readinto(buffer) != size:
                    break
                if certified_replay:
                    if replay_started is None:
                        replay_started = time.perf_counter()
                    deadline = replay_started + self.frames_seen / self.metadata["fps"]
                    if self._stop.wait(max(0, deadline - time.perf_counter())):
                        break
                received = time.perf_counter()
                self.last_receipt = received
                index = self.frames_seen
                self.frames_seen += 1
                interval = self.interval
                if index % interval:
                    self.sampling_skips += 1
                    continue
                frame = CapturedFrame(
                    np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 3),
                    index + 1, received, time.time(),
                    index / self.metadata["fps"] if certified_replay else None,
                    interval,
                )
                try:
                    self._queue.put_nowait(frame)
                except Full:
                    try:
                        self._queue.get_nowait()
                        self.overwritten += 1
                    except Empty:
                        pass
                    self._queue.put_nowait(frame)
        except OSError:
            # The session supervisor handles EOF, timeout and termination uniformly.
            pass
        finally:
            self.done.set()

    def take(self, timeout: float) -> CapturedFrame | None:
        """Take the latest selected frame, waiting at most timeout seconds."""
        try:
            return self._queue.get(timeout=timeout)
        except Empty:
            return None

    def interrupt(self) -> None:
        """Signal immediate cancellation and terminate active child capture without blocking."""
        with self._close_lock:
            self._stop.set()
            process = self._process
            if process is not None and process.poll() is None:
                try:
                    process.kill()
                except OSError:
                    pass
            self.done.set()

    def close(self) -> None:
        """Terminate the child first to unblock the reader, then close its pipe."""
        with self._close_lock:
            self._stop.set()
            if self._closed:
                return
            self._closed = True
            process = self._process
            reader = self._reader
            inlet = self._inlet
            self._inlet = None
        try:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=3)
                if reader is not None:
                    reader.join(timeout=3)
                if process.stdout is not None and not getattr(process.stdout, "closed", False):
                    process.stdout.close()
        finally:
            if inlet is not None:
                inlet.close()
            self.done.set()
