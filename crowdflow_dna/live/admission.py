"""Admission between the existing offline job pool and one live inference worker."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock


class InferenceAdmission:
    """Isolate a live worker from all admitted offline work in this process."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._live = False
        self._offline = 0

    def acquire_live(self) -> bool:
        """Take exclusive admission if the offline pool is idle."""
        with self._lock:
            if self._live or self._offline:
                return False
            self._live = True
            return True

    def release_live(self) -> None:
        """Release admission after live model and capture teardown."""
        with self._lock:
            self._live = False

    def live_active(self) -> bool:
        """Return whether live inference currently owns admission."""
        with self._lock:
            return self._live

    @contextmanager
    def offline(self) -> Iterator[None]:
        """Admit an offline worker while excluding live inference."""
        with self._lock:
            if self._live:
                raise RuntimeError("Inference is busy. Stop the live session and retry the offline job.")
            self._offline += 1
        try:
            yield
        finally:
            with self._lock:
                self._offline -= 1


inference_admission = InferenceAdmission()
