"""Camera-local queue measurements over authoritative analyzed observations."""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from crowdflow_dna.api.operational_measurement import OperationalEvaluator, _continuous_elapsed
from crowdflow_dna.api.operational_models import Shape
from crowdflow_dna.api.passage_intelligence import PassageObservation

MAX_IDENTITIES = 4096
MAX_EVENTS = 500
MAX_SERIES = 600
RATE_WINDOW_S = 60.0
MIN_RATE_SPAN_S = 10.0


@dataclass(frozen=True)
class _RateSample:
    timestamp_s: float
    occupancy: int
    arrivals: int
    services: int
    exits: int


class QueueAccumulator:
    """Measure one queue revision for a single camera session and clock."""

    def __init__(self, definition: Mapping[str, Any], *, session_id: str, clock: str) -> None:
        """Set up a queue from an immutable normalized geometry definition."""
        self._namespace = uuid5(NAMESPACE_URL, f"circulation/{definition['id']}/{definition['revision']}/{session_id}")
        self._clock = clock
        self._region = Shape.model_validate(definition['region'])
        self._gates: dict[UUID, tuple[str, str]] = {}
        shapes = [self._region]
        for role, event in (("entry", "arrival"), ("service", "service"), ("exit", "exit")):
            gate = definition.get(f"{role}_gate")
            if gate is not None:
                shape = Shape.model_validate(gate)
                direction = "A → B" if definition[f"{role}_direction"] == "forward" else "B → A"
                self._gates[shape.id] = event, direction
                shapes.append(shape)
        self._service_configured = definition.get("service_gate") is not None
        self._evaluator = OperationalEvaluator(shapes, self._namespace)
        self._prev: PassageObservation | None = None
        self._active: dict[int, float] = {}
        self._counts = {"arrival": 0, "service": 0, "exit": 0}
        self._wait_count = 0
        self._censored = 0
        self._wait_sum = 0.0
        self._rates: deque[_RateSample] = deque()
        self._window_arrivals = 0
        self._window_services = 0
        self._window_exits = 0
        self._events: deque[dict[str, Any]] = deque(maxlen=MAX_EVENTS)
        self._series: deque[dict[str, Any]] = deque(maxlen=MAX_SERIES)
        self._event_count = 0
        self._sample_count = 0
        self._latest: dict[str, Any] = {}
        self._frame_number = 0
        self._truncated_observations = 0
        self._finished = False

    def observe(self, frame: PassageObservation) -> dict[str, Any]:
        """Ingest an exact analyzed observation and return its current sample."""
        previous = self._prev
        if self._finished or (previous and (
            frame.epoch < previous.epoch or (frame.epoch == previous.epoch and frame.ordinal <= previous.ordinal)
        )):
            return {}
        if not isfinite(frame.seconds) or frame.seconds < 0 or (previous and frame.seconds <= previous.seconds):
            self._cut(previous, "clock_discontinuity")
            self._evaluator.previous = None
            if previous:
                self._latest = self._sample(previous, False, True, None, {})
                self._retain_sample(self._latest)
            return self._latest.copy()

        exceeds_limit = len(frame.points) > MAX_IDENTITIES
        if exceeds_limit:
            self._truncated_observations += 1
        valid = frame.valid and not exceeds_limit
        connected = bool(valid and previous and self._evaluator.previous and (
            frame.step == previous.step and frame.geometry_revision == previous.geometry_revision
            and frame.gate_revision == previous.gate_revision
        ) and _continuous_elapsed(
            self._evaluator.previous, frame.epoch, frame.ordinal, frame.seconds, frame.step, frame.max_gap,
        ))
        gap = previous is not None and not connected
        if gap:
            self._cut(frame, "observation_gap" if valid else "invalid_observation")
            self._evaluator.previous = None
        self._frame_number += 1
        self._prev = replace(frame, points={})
        events = self._evaluator.observe(
            frame=self._frame_number, ordinal=frame.ordinal, epoch=frame.epoch, time=frame.seconds,
            step=frame.step, max_gap=frame.max_gap, points=frame.points if valid else {}, valid=valid,
        )
        per_frame = {"arrival": 0, "service": 0, "exit": 0}
        hits: dict[int, set[str]] = {}
        for event in events:
            role = self._gates.get(event.shape_id)
            if role and event.track is not None and event.type == role[1]:
                kind = role[0]
                self._counts[kind] += 1
                per_frame[kind] += 1
                hits.setdefault(event.track, set()).add(kind)
                self._event(frame, kind, event.track)

        region = self._evaluator.states[self._region.id]
        for identity in tuple(self._active):
            if identity not in frame.points:
                self._censor(frame, identity, "track_not_observed")
        for identity, track in region.tracks.items():
            if identity in self._active or identity in hits:
                self._observe_wait(frame, identity, track.side, hits.get(identity, set()))

        occupancy = region.metric.occupancy if valid else None
        rates = self._add_rates(frame.seconds, occupancy, per_frame) if occupancy is not None else {}
        self._latest = self._sample(frame, valid, gap, occupancy, rates)
        if (not self._series or gap or not valid or hits or
                frame.seconds - self._series[-1]["timestamp_s"] >= 1.0):
            self._retain_sample(self._latest)
        return self._latest.copy()

    def _observe_wait(self, frame: PassageObservation, identity: int, side: int, hits: set[str]) -> None:
        terminal = "service" if self._service_configured else "exit"
        if "arrival" in hits:
            if identity in self._active:
                self._censor(frame, identity, "reentered_before_completion")
            self._active[identity] = frame.seconds
            if terminal in hits or "exit" in hits:
                self._censor(frame, identity, "same_observation_gate_order_unknown")
            elif side != 1:
                self._censor(frame, identity, "arrival_outside_queue_region")
            return
        if identity not in self._active:
            return
        if terminal in hits:
            if terminal == "service" and "exit" in hits:
                self._censor(frame, identity, "same_observation_gate_order_unknown")
                return
            wait_s = frame.seconds - self._active.pop(identity)
            self._wait_count += 1
            self._wait_sum += wait_s
            self._event(frame, "wait_observed", identity, wait_s=round(wait_s, 4))
        elif "exit" in hits or side != 1:
            self._censor(frame, identity, "left_before_service" if "exit" in hits else "left_queue_region")

    def _censor(self, frame: PassageObservation, identity: int, reason: str) -> None:
        del self._active[identity]
        self._censored += 1
        self._event(frame, "wait_censored", identity, reason=reason)

    def _cut(self, frame: PassageObservation | None, reason: str) -> None:
        self._rates.clear()
        self._window_arrivals = self._window_services = self._window_exits = 0
        if frame:
            for identity in tuple(self._active):
                self._censor(frame, identity, reason)

    def _add_rates(self, time: float, occupancy: int, counts: Mapping[str, int]) -> dict[str, float]:
        self._rates.append(_RateSample(time, occupancy, counts["arrival"], counts["service"], counts["exit"]))
        self._window_arrivals += counts["arrival"]
        self._window_services += counts["service"]
        self._window_exits += counts["exit"]
        while self._rates and (len(self._rates) > MAX_IDENTITIES or time - self._rates[0].timestamp_s > RATE_WINDOW_S):
            removed = self._rates.popleft()
            self._window_arrivals -= removed.arrivals
            self._window_services -= removed.services
            self._window_exits -= removed.exits
        base = self._rates[0]
        span = time - base.timestamp_s
        if span < MIN_RATE_SPAN_S:
            return {"connected_span_s": round(span, 4)}
        factor = 60.0 / span
        return {
            "connected_span_s": round(span, 4),
            "arrival_rate_per_min": round((self._window_arrivals - base.arrivals) * factor, 3),
            "service_rate_per_min": round((self._window_services - base.services) * factor, 3),
            "throughput_per_min": round((self._window_exits - base.exits) * factor, 3),
            "growth_per_min": round((occupancy - base.occupancy) * factor, 3),
        }

    def _sample(
        self, frame: PassageObservation, valid: bool, gap: bool, occupancy: int | None, rates: Mapping[str, float],
    ) -> dict[str, Any]:
        return {
            "timestamp_s": frame.seconds, "media_us": frame.media_us, "epoch": frame.epoch,
            "source_frame_index": frame.ordinal, "geometry_revision": frame.geometry_revision,
            "gate_revision": frame.gate_revision, "valid": valid, "gap_before": gap, "occupancy": occupancy,
            "estimated_queue_length": occupancy, "arrivals": self._counts["arrival"],
            "services": self._counts["service"] if self._service_configured else None,
            "exits": self._counts["exit"], "arrival_rate_per_min": rates.get("arrival_rate_per_min"),
            "service_rate_per_min": rates.get("service_rate_per_min") if self._service_configured else None,
            "throughput_per_min": rates.get("throughput_per_min"), "connected_span_s": rates.get("connected_span_s"),
            "growth_per_min": rates.get("growth_per_min"), "observed_wait_count": self._wait_count,
            "observed_wait_mean_s": round(self._wait_sum / self._wait_count, 4) if self._wait_count else None,
            "censored_wait_count": self._censored, "active_wait_count": len(self._active), "estimated_wait_s": None,
        }

    def _event(
        self, frame: PassageObservation, kind: str, identity: int, *, wait_s: float | None = None,
        reason: str | None = None,
    ) -> None:
        self._event_count += 1
        event_id = uuid5(self._namespace, f"{frame.epoch}/{frame.ordinal}/{identity}/{kind}/{reason}")
        self._events.append({
            "id": str(event_id), "kind": kind, "timestamp_s": frame.seconds, "media_us": frame.media_us,
            "epoch": frame.epoch, "source_frame_index": frame.ordinal, "track_id": identity,
            "geometry_revision": frame.geometry_revision, "gate_revision": frame.gate_revision,
            "wait_s": wait_s, "reason": reason,
        })

    def _retain_sample(self, sample: dict[str, Any]) -> None:
        if self._series and self._series[-1]["timestamp_s"] == sample["timestamp_s"]:
            self._series[-1] = sample
            return
        self._series.append(sample)
        self._sample_count += 1

    def finish(self) -> None:
        """Censor still-active waits at session end without fabricating a terminal hit."""
        if self._finished:
            return
        self._finished = True
        if self._prev and self._latest:
            for identity in tuple(self._active):
                self._censor(self._prev, identity, "session_ended")
            self._latest = {**self._latest, "active_wait_count": 0, "censored_wait_count": self._censored}
            self._retain_sample(self._latest)

    def snapshot(self) -> dict[str, Any]:
        """Return bounded evidence with cumulative counters and explicit availability."""
        return {
            "clock": self._clock, "status": "observed" if self._latest.get("valid") else "insufficient_data",
            "summary": self._latest.copy(), "series": [row.copy() for row in self._series],
            "events": [row.copy() for row in self._events],
            "limits": {
                "series_limit": MAX_SERIES, "series_truncated": self._sample_count > len(self._series),
                "event_limit": MAX_EVENTS, "events_truncated": self._event_count > len(self._events),
                "max_identities_per_observation": MAX_IDENTITIES,
                "observations_rejected_by_identity_limit": self._truncated_observations,
                "rate_window_s": RATE_WINDOW_S, "minimum_rate_span_s": MIN_RATE_SPAN_S,
            },
        }
