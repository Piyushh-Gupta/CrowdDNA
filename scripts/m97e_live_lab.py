"""Experimental two-source admission and FIFO scheduling. Imported only by laboratory runners."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import wraps
from threading import Condition, Lock, current_thread, local
from time import perf_counter
from typing import Any
from unittest.mock import patch

import psutil
import torch

GIB = 2**30


class PairAdmission:
    """Reserve at most two live slots and exclude offline work until both stop."""

    def __init__(self, headroom: Callable[[int], bool]) -> None:
        self._lock = Lock()
        self._headroom = headroom
        self._live = self._offline = 0

    def acquire_live(self) -> bool:
        """Check the resource floor before each reservation."""
        with self._lock:
            if self._live == 2 or self._offline or not self._headroom(self._live + 1):
                return False
            self._live += 1
            return True

    def release_live(self) -> None:
        """Return a slot only after worker teardown."""
        with self._lock:
            if not self._live:
                raise RuntimeError("Unbalanced live reservation")
            self._live -= 1

    def live_active(self) -> bool:
        """Report whether any live slot remains reserved."""
        with self._lock:
            return self._live > 0

    def acquire_offline(self) -> bool:
        """Exclude offline workers from any active live slot."""
        with self._lock:
            if self._live:
                return False
            self._offline += 1
            return True

    def release_offline(self) -> None:
        """Return one offline slot."""
        with self._lock:
            if not self._offline:
                raise RuntimeError("Unbalanced offline reservation")
            self._offline -= 1

    @contextmanager
    def offline(self) -> Iterator[None]:
        """Match the production inference admission interface."""
        if not self.acquire_offline():
            raise RuntimeError("Inference is busy. Stop both live sessions and retry.")
        try:
            yield
        finally:
            self.release_offline()


class FifoGpu:
    """Serialize CUDA work in ticket order, with at most two tickets."""

    def __init__(self) -> None:
        self._condition = Condition()
        self._waiting: deque[object] = deque()
        self._busy = False
        self._local = local()
        self.max_waiters = 0

    @contextmanager
    def turn(self) -> Iterator[float]:
        """Release the active ticket on exit, including when inference raises."""
        ticket = object()
        with self._condition:
            if len(self._waiting) + int(self._busy) >= 2:
                raise RuntimeError("More than two live workers reached the GPU scheduler")
            start = perf_counter()
            self._waiting.append(ticket)
            self.max_waiters = max(self.max_waiters, len(self._waiting))
            try:
                self._condition.wait_for(lambda: not self._busy and self._waiting[0] is ticket)
            except BaseException:
                self._waiting.remove(ticket)
                self._condition.notify_all()
                raise
            self._waiting.popleft()
            self._busy = True
        try:
            yield (perf_counter() - start) * 1000
        finally:
            with self._condition:
                self._busy = False
                self._condition.notify_all()

    def instrument(self, original: Callable[..., Any]) -> Callable[..., Any]:
        """Schedule instance work only on live threads."""
        @wraps(original)
        def apply(*args: Any, **kwargs: Any) -> Any:
            if not current_thread().name.startswith("live-"):
                return original(*args, **kwargs)
            with self.turn() as wait:
                if original.__name__ == "_process_frame":
                    self._local.last_wait_ms = wait
                return original(*args, **kwargs)
        return apply

    def last_wait_ms(self) -> float:
        """Return the calling live thread's latest frame queue delay."""
        return getattr(self._local, "last_wait_ms", 0.)


def headroom(slots: int) -> bool:
    """Require CUDA and reserve 2 GiB of free GPU and host memory per slot."""
    if not torch.cuda.is_available():
        return False
    free, total = torch.cuda.mem_get_info()
    ram = psutil.virtual_memory()
    required = slots * 2 * GIB
    return free >= required and total >= 6 * GIB and ram.available >= required and ram.percent < 80


@contextmanager
def installed_lab() -> Iterator[tuple[PairAdmission, FifoGpu]]:
    """Install temporary admissions on all existing entry points in this process."""
    from crowdflow_dna.api.jobs import manager
    from crowdflow_dna.api.routes import live
    from crowdflow_dna.api.services import inference_service
    from crowdflow_dna.live import admission, session
    from crowdflow_dna.pipeline import CrowdFlowPipeline

    gate = PairAdmission(headroom)
    scheduler = FifoGpu()
    with ExitStack() as stack:
        for module in (admission, session, manager, live, inference_service):
            stack.enter_context(patch.object(module, "inference_admission", gate))
        for name in ("_prepare_analysis", "_process_frame"):
            original = getattr(CrowdFlowPipeline, name)
            stack.enter_context(patch.object(CrowdFlowPipeline, name, scheduler.instrument(original)))
        yield gate, scheduler
