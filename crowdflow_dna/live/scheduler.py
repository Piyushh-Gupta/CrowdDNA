"""Deterministic FIFO turn scheduler for fair concurrent inference resource allocation."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


class FairInferenceScheduler:
    """Coordinate shared inference compute without starvation or unbounded queuing."""

    def __init__(self, max_concurrent: int = 1) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1.")
        self.max_concurrent = int(max_concurrent)
        self._cond = threading.Condition()
        self._queue: deque[object] = deque()
        self._active = 0
        self._turns_completed = 0
        self._total_wait_ms = 0.0
        self._max_wait_ms = 0.0
        self._last_wait_ms = 0.0
        self._max_queue_depth = 0
        self._last_session_id: str | None = None

    def acquire(self, session_id: str | None = None) -> float:
        """Wait in FIFO order for an inference turn and return queue wait duration in ms."""
        ticket = object()
        entered = time.perf_counter()
        with self._cond:
            self._queue.append(ticket)
            self._max_queue_depth = max(self._max_queue_depth, len(self._queue))
            while self._active >= self.max_concurrent or self._queue[0] is not ticket:
                self._cond.wait()
            self._queue.popleft()
            self._active += 1
            self._last_session_id = session_id
            wait_ms = max(0.0, (time.perf_counter() - entered) * 1000.0)
            self._last_wait_ms = wait_ms
            self._total_wait_ms += wait_ms
            self._max_wait_ms = max(self._max_wait_ms, wait_ms)
            return wait_ms

    def release(self, session_id: str | None = None) -> None:
        """Release an acquired inference turn and wake waiting sessions in FIFO order."""
        del session_id
        with self._cond:
            if self._active > 0:
                self._active -= 1
                self._turns_completed += 1
            self._cond.notify_all()

    @contextmanager
    def turn(self, session_id: str | None = None) -> Iterator[float]:
        """Acquire a fair inference turn for session_id and release reliably on exit."""
        wait_ms = self.acquire(session_id)
        try:
            yield wait_ms
        finally:
            self.release(session_id)

    def snapshot(self) -> dict[str, Any]:
        """Return bounded aggregate scheduler telemetry."""
        with self._cond:
            completed_or_active = self._turns_completed + self._active
            avg_wait = self._total_wait_ms / completed_or_active if completed_or_active else 0.0
            return {
                "max_concurrent": self.max_concurrent,
                "active": self._active,
                "queue_depth": len(self._queue),
                "max_queue_depth": self._max_queue_depth,
                "turns_completed": self._turns_completed,
                "avg_wait_ms": round(avg_wait, 2),
                "max_wait_ms": round(self._max_wait_ms, 2),
                "last_wait_ms": round(self._last_wait_ms, 2),
            }


inference_scheduler = FairInferenceScheduler(max_concurrent=1)
