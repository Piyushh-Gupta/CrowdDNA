"""Interrupt blocked FFmpeg pipes on cancellation or deadline."""

from __future__ import annotations

from subprocess import Popen
from threading import Event, Thread
import time


class ProcessWatchdog:
    """Kill a supervised child before blocked pipe I/O delays cleanup."""

    def __init__(self, process: Popen[bytes], deadline: float, cancel: Event | None) -> None:
        self._process = process
        self._deadline = deadline
        self._cancel = cancel
        self._finished = Event()
        self._worker = Thread(target=self._watch, name="ffmpeg-watchdog", daemon=True)
        self._worker.start()

    def close(self) -> None:
        """Stop observing a reaped child."""
        self._finished.set()
        self._worker.join(timeout=1)

    def _watch(self) -> None:
        while not self._finished.is_set():
            remaining = self._deadline - time.monotonic()
            if remaining <= 0 or (self._cancel is not None and self._cancel.is_set()):
                if self._process.poll() is None:
                    try:
                        self._process.kill()
                    except OSError:
                        pass
                return
            delay = remaining if self._cancel is None else min(remaining, 0.1)
            self._finished.wait(delay)
