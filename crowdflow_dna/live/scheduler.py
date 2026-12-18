"""Deterministic FIFO turn scheduler for fair concurrent inference resource allocation."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any


@dataclass(eq=False)
class _ScheduledWaiter:
    """Queued FIFO scheduler ticket supporting deterministic cancellation."""

    session_id: str | None
    cancelled: bool = False


class FairInferenceScheduler:
    """Coordinate shared inference compute without starvation or unbounded queuing."""

    def __init__(self, max_concurrent: int = 1) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1.")
        self.max_concurrent = int(max_concurrent)
        self._cond = threading.Condition()
        self._queue: deque[_ScheduledWaiter] = deque()
        self._active = 0
        self._turns_completed = 0
        self._cancelled_waits = 0
        self._total_wait_ms = 0.0
        self._max_wait_ms = 0.0
        self._last_wait_ms = 0.0
        self._max_queue_depth = 0
        self._last_session_id: str | None = None

    def cancel(self, session_id: str) -> int:
        """Cancel queued waiting tickets for session_id and wake remaining waiters."""
        cancelled = 0
        with self._cond:
            kept: deque[_ScheduledWaiter] = deque()
            for ticket in self._queue:
                if ticket.session_id == session_id and not ticket.cancelled:
                    ticket.cancelled = True
                    cancelled += 1
                else:
                    kept.append(ticket)
            if cancelled:
                self._queue = kept
                self._cancelled_waits += cancelled
                self._cond.notify_all()
        return cancelled

    def acquire(
        self,
        session_id: str | None = None,
        *,
        cancel_event: threading.Event | None = None,
        cancel_check: Callable[[], bool] | None = None,
        timeout: float | None = None,
    ) -> float | None:
        """Wait in FIFO order for a turn, returning wait ms or None if cancelled/timed out."""
        ticket = _ScheduledWaiter(session_id=session_id)
        entered = time.perf_counter()
        deadline = entered + timeout if timeout is not None else None

        def _is_cancelled() -> bool:
            if ticket.cancelled:
                return True
            if cancel_event is not None and cancel_event.is_set():
                return True
            if cancel_check is not None and cancel_check():
                return True
            return False

        with self._cond:
            self._queue.append(ticket)
            self._max_queue_depth = max(self._max_queue_depth, len(self._queue))
            try:
                while True:
                    if _is_cancelled():
                        if ticket in self._queue:
                            self._queue.remove(ticket)
                            self._cancelled_waits += 1
                        self._cond.notify_all()
                        return None
                    if deadline is not None:
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0:
                            if ticket in self._queue:
                                self._queue.remove(ticket)
                                self._cancelled_waits += 1
                            self._cond.notify_all()
                            return None
                    if self._active < self.max_concurrent and self._queue and self._queue[0] is ticket:
                        break
                    wait_slice: float | None = None
                    if cancel_event is not None or cancel_check is not None:
                        wait_slice = 0.02
                    if deadline is not None:
                        rem = max(0.0, deadline - time.perf_counter())
                        wait_slice = rem if wait_slice is None else min(wait_slice, rem)
                    self._cond.wait(timeout=wait_slice)
                self._queue.popleft()
                self._active += 1
                self._last_session_id = session_id
                wait_ms = max(0.0, (time.perf_counter() - entered) * 1000.0)
                self._last_wait_ms = wait_ms
                self._total_wait_ms += wait_ms
                self._max_wait_ms = max(self._max_wait_ms, wait_ms)
                return wait_ms
            except BaseException:
                if ticket in self._queue:
                    self._queue.remove(ticket)
                    self._cancelled_waits += 1
                self._cond.notify_all()
                raise

    def release(self, session_id: str | None = None) -> None:
        """Release an acquired inference turn and wake waiting sessions in FIFO order."""
        del session_id
        with self._cond:
            if self._active > 0:
                self._active -= 1
                self._turns_completed += 1
            self._cond.notify_all()

    @contextmanager
    def turn(
        self,
        session_id: str | None = None,
        *,
        cancel_event: threading.Event | None = None,
        cancel_check: Callable[[], bool] | None = None,
        timeout: float | None = None,
    ) -> Iterator[float | None]:
        """Acquire a fair inference turn unless cancelled or timed out, releasing on exit."""
        wait_ms = self.acquire(
            session_id,
            cancel_event=cancel_event,
            cancel_check=cancel_check,
            timeout=timeout,
        )
        if wait_ms is None:
            yield None
            return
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
                "cancelled_waits": self._cancelled_waits,
                "avg_wait_ms": round(avg_wait, 2),
                "max_wait_ms": round(self._max_wait_ms, 2),
                "last_wait_ms": round(self._last_wait_ms, 2),
            }


inference_scheduler = FairInferenceScheduler(max_concurrent=1)
