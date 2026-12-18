"""Bounded admission between offline jobs and configurable concurrent live sessions."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from typing import Any

from crowdflow_dna.config import (
    MAX_LIVE_SESSIONS_DEFAULT,
    MAX_LIVE_SESSIONS_EXPERIMENTAL_LIMIT,
)


def parse_max_live_sessions(raw: str | None = None) -> tuple[int, str | None]:
    """Parse and validate configured concurrent live capacity, failing closed to 1."""
    value = os.environ.get("CROWDDNA_MAX_LIVE_SESSIONS") if raw is None else raw
    if value is None or not value.strip():
        return MAX_LIVE_SESSIONS_DEFAULT, None
    try:
        parsed = int(value.strip())
    except ValueError:
        return (
            MAX_LIVE_SESSIONS_DEFAULT,
            f"Invalid CROWDDNA_MAX_LIVE_SESSIONS={value!r}; failing closed to {MAX_LIVE_SESSIONS_DEFAULT}.",
        )
    if parsed < MAX_LIVE_SESSIONS_DEFAULT or parsed > MAX_LIVE_SESSIONS_EXPERIMENTAL_LIMIT:
        return (
            MAX_LIVE_SESSIONS_DEFAULT,
            (
                f"CROWDDNA_MAX_LIVE_SESSIONS={parsed} exceeds supported bounds "
                f"({MAX_LIVE_SESSIONS_DEFAULT}..{MAX_LIVE_SESSIONS_EXPERIMENTAL_LIMIT}); "
                f"failing closed to {MAX_LIVE_SESSIONS_DEFAULT}."
            ),
        )
    return parsed, None


class InferenceAdmission:
    """Coordinate bounded concurrent live sessions while excluding offline jobs when live is active."""

    def __init__(self, max_live: int | None = None) -> None:
        self._lock = Lock()
        if max_live is not None and (
            max_live < MAX_LIVE_SESSIONS_DEFAULT or max_live > MAX_LIVE_SESSIONS_EXPERIMENTAL_LIMIT
        ):
            raise ValueError(
                f"max_live must be between {MAX_LIVE_SESSIONS_DEFAULT} "
                f"and {MAX_LIVE_SESSIONS_EXPERIMENTAL_LIMIT}."
            )
        self._explicit_max_live = max_live
        self._live_sessions: set[str] = set()
        self._offline = 0
        self._rejected_live = 0
        self._rejected_offline = 0
        self._last_rejection_reason: str | None = None

    @property
    def max_live(self) -> int:
        """Return currently effective live concurrency limit."""
        if self._explicit_max_live is not None:
            return self._explicit_max_live
        limit, _ = parse_max_live_sessions()
        return limit

    def acquire_live(self, session_id: str | None = None) -> bool:
        """Acquire a live inference slot for session_id when offline work is idle and capacity permits."""
        token = session_id or "__anonymous__"
        with self._lock:
            if self._offline > 0:
                self._rejected_live += 1
                self._last_rejection_reason = "offline_job_active"
                return False
            if token in self._live_sessions:
                return True
            limit = self._explicit_max_live if self._explicit_max_live is not None else parse_max_live_sessions()[0]
            if len(self._live_sessions) >= limit:
                self._rejected_live += 1
                self._last_rejection_reason = f"live_capacity_reached ({len(self._live_sessions)}/{limit})"
                return False
            self._live_sessions.add(token)
            return True

    def release_live(self, session_id: str | None = None) -> None:
        """Release the live slot owned by session_id after capture and pipeline teardown."""
        with self._lock:
            if session_id is not None:
                self._live_sessions.discard(session_id)
            elif "__anonymous__" in self._live_sessions:
                self._live_sessions.discard("__anonymous__")
            elif len(self._live_sessions) == 1:
                self._live_sessions.clear()

    def live_active(self) -> bool:
        """Return whether one or more live sessions currently own admission."""
        with self._lock:
            return bool(self._live_sessions)

    def active_live_ids(self) -> tuple[str, ...]:
        """Return sorted IDs of live sessions currently holding admission."""
        with self._lock:
            return tuple(sorted(self._live_sessions))

    def acquire_offline(self) -> bool:
        """Reserve an offline slot before accepting work into its queue."""
        with self._lock:
            if self._live_sessions:
                self._rejected_offline += 1
                self._last_rejection_reason = "live_session_active"
                return False
            self._offline += 1
            return True

    def release_offline(self) -> None:
        """Release an offline reservation after worker cleanup."""
        with self._lock:
            self._offline = max(0, self._offline - 1)

    @contextmanager
    def offline(self) -> Iterator[None]:
        """Admit an offline worker while excluding live inference."""
        if not self.acquire_offline():
            raise RuntimeError("Inference is busy. Stop active live monitoring and retry the offline job.")
        try:
            yield
        finally:
            self.release_offline()

    def snapshot(self) -> dict[str, Any]:
        """Return bounded aggregate admission diagnostics without private source metadata."""
        if self._explicit_max_live is not None:
            limit, config_error = self._explicit_max_live, None
        else:
            limit, config_error = parse_max_live_sessions()
        with self._lock:
            active_count = len(self._live_sessions)
            return {
                "mode": "experimental_two_stream" if limit > 1 else "single_stream",
                "configured_max_live_sessions": limit,
                "experimental_limit": MAX_LIVE_SESSIONS_EXPERIMENTAL_LIMIT,
                "config_error": config_error,
                "active_live_sessions": active_count,
                "available_live_slots": max(0, limit - active_count),
                "offline_active": self._offline,
                "offline_excluded": active_count > 0,
                "rejected_live": self._rejected_live,
                "rejected_offline": self._rejected_offline,
                "last_rejection_reason": self._last_rejection_reason,
            }


inference_admission = InferenceAdmission()
