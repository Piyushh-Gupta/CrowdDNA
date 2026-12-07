"""Experimental live observations derived from fresh M6 indicator states."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass
class _Episode:
    since: float | None = None
    active: bool = False
    clear_since: float | None = None
    last_event: float = float("-inf")


class ObservationEvents:
    """Bounded notification state with persistence, hysteresis and cooldown."""

    def __init__(self, persistence_s: float, clear_s: float, cooldown_s: float) -> None:
        self.persistence_s = persistence_s
        self.clear_s = clear_s
        self.cooldown_s = cooldown_s
        self._episodes: dict[tuple[str, str], _Episode] = {}
        self.history: deque[dict[str, Any]] = deque(maxlen=100)

    def invalidate(self) -> None:
        """End episodes when observation continuity is lost."""
        for episode in self._episodes.values():
            episode.since = episode.clear_since = None
            episode.active = False

    def update(
        self, indicators: list[dict[str, Any]], timestamp: float, captured_at: float, latency_ms: float,
    ) -> list[dict[str, Any]]:
        """Return newly confirmed experimental observations for a fresh frame."""
        events = []
        seen = set()
        for indicator in indicators:
            key = (indicator["region_id"], indicator["indicator_id"])
            seen.add(key)
            episode = self._episodes.setdefault(key, _Episode())
            evidence_level = indicator.get("metadata", {}).get("evidence_level")
            if indicator.get("evidence_quality") != "COMPLETE" or evidence_level not in {
                "REFERENCE_MEASUREMENT_EVALUATED", "CONTROLLED_SCENARIO_VERIFIED", "REAL_WORLD_BEHAVIOUR_EVALUATED",
            }:
                state = "UNAVAILABLE"
            else:
                state = indicator["state"]
            if state in {"HIGH", "CRITICAL"}:
                episode.clear_since = None
                if episode.since is None:
                    episode.since = timestamp
                if (
                    not episode.active and timestamp - episode.since >= self.persistence_s
                    and timestamp - episode.last_event >= self.cooldown_s
                ):
                    episode.active = True
                    episode.last_event = timestamp
                    events.append({
                        "type": "experimental_crowd_observation",
                        "timestamp_s": timestamp, "captured_at": captured_at,
                        "observation_age_ms": latency_ms, "indicator": indicator,
                        "limitation": "Experimental observation. Independent behavioral validation is pending.",
                    })
            elif state in {"NORMAL", "ELEVATED"}:
                episode.since = None
                if episode.clear_since is None:
                    episode.clear_since = timestamp
                if timestamp - episode.clear_since >= self.clear_s:
                    episode.active = False
            else:
                episode.since = episode.clear_since = None
                episode.active = False
        for key in self._episodes.keys() - seen:
            del self._episodes[key]
        self.history.extend(events)
        return events
