"""Camera-session queue analysis over complete admitted observations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
from sqlite3 import Error as DatabaseError
from threading import Condition, Thread
from time import monotonic
from typing import TYPE_CHECKING, Any

from crowdflow_dna.api.passage_intelligence import PassageObservation
from crowdflow_dna.queueing.measurement import QueueAccumulator

if TYPE_CHECKING:
    from crowdflow_dna.queueing.schemas import QueueDefinition
    from crowdflow_dna.queueing.store import QueueStore

logger = logging.getLogger(__name__)


class LiveQueueAnalysis:
    """Pin a camera's queue geometry at admission and checkpoint queue evidence."""

    def __init__(
        self,
        store: QueueStore,
        session_id: str,
        definitions: Sequence[QueueDefinition],
        *,
        monotonic_clock: Callable[[], float] = monotonic,
    ) -> None:
        self._store = store
        self._session_id = session_id
        self._definitions = definitions
        self._monotonic = monotonic_clock
        self._clock = "session_receipt"
        self._accumulators: list[tuple[QueueDefinition, QueueAccumulator]] = []
        self._latest: dict[str, dict[str, Any]] = {}
        self._write_at = 0.0
        self._finished = False
        self._checkpoint_ready = Condition()
        self._checkpoint: tuple[bool, list[tuple[QueueDefinition, dict[str, Any]]]] | None = None
        self._writer: Thread | None = None

    def set_clock(self, clock: str) -> None:
        """Bind the observed session clock before the first admitted frame."""
        self._clock = clock

    def observe(self, frame: PassageObservation) -> None:
        """Evaluate one analyzed frame regardless of preview or recording delivery."""
        if self._finished:
            return
        if not self._accumulators:
            self._accumulators = [
                (definition, QueueAccumulator(
                    definition.model_dump(mode="json"), session_id=self._session_id, clock=self._clock,
                ))
                for definition in self._definitions
            ]
        self._latest = {}
        for definition, accumulator in self._accumulators:
            sample = accumulator.observe(frame)
            if sample and sample.get("valid") is True:
                self._latest[str(definition.id)] = {
                    "queue_revision": definition.revision,
                    "occupancy": sample.get("occupancy"),
                    "gap_before": sample.get("gap_before"),
                    "epoch": frame.epoch,
                    "source_frame_index": frame.ordinal,
                }
        now = self._monotonic()
        if now >= self._write_at:
            self._write_at = now + 2.0
            self._checkpoint_latest(finished=False)

    def alert_evidence(self, *, epoch: int | None, ordinal: int | None) -> dict[str, dict[str, Any]]:
        """Return eligible measurements only for the exact frame being evaluated."""
        return {
            queue_id: row for queue_id, row in self._latest.items()
            if row["epoch"] == epoch and row["source_frame_index"] == ordinal
        }

    def finish(self) -> None:
        """Close remaining waits as censored and checkpoint the terminal result."""
        if self._finished:
            return
        self._finished = True
        self._latest = {}
        for _, accumulator in self._accumulators:
            accumulator.finish()
        if self._accumulators:
            self._checkpoint_latest(finished=True)
        if self._writer is not None:
            self._writer.join(timeout=2.0)

    def _checkpoint_latest(self, *, finished: bool) -> None:
        checkpoint = [(definition, accumulator.snapshot()) for definition, accumulator in self._accumulators]
        with self._checkpoint_ready:
            # One pending snapshot supersedes older snapshots while SQLite is busy.
            self._checkpoint = finished, checkpoint
            if self._writer is None:
                self._writer = Thread(target=self._write_checkpoints, name="live-queue-checkpoint", daemon=True)
                self._writer.start()
            self._checkpoint_ready.notify()

    def _write_checkpoints(self) -> None:
        while True:
            with self._checkpoint_ready:
                self._checkpoint_ready.wait_for(lambda: self._checkpoint is not None)
                assert self._checkpoint is not None
                finished, checkpoint = self._checkpoint
                self._checkpoint = None
            for definition, snapshot in checkpoint:
                try:
                    self._store.save_session(
                        definition, self._session_id,
                        summary=snapshot["summary"], series=snapshot["series"], events=snapshot["events"],
                        clock=snapshot["clock"], measurement_status=snapshot["status"], limits=snapshot["limits"],
                        finished=finished,
                    )
                except (DatabaseError, ValueError):
                    logger.warning("queue_checkpoint_unavailable session=%s", self._session_id)
            if finished:
                return
