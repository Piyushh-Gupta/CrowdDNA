"""Feed complete analyzed observations into the versioned operational archive."""

from collections.abc import Callable, Iterator, Mapping, Sequence
import json
import logging
from pathlib import Path
from sqlite3 import Error as DatabaseError
from time import monotonic
from typing import Any, Literal
from uuid import NAMESPACE_URL, uuid5

from crowdflow_dna.api.operational_measurement import OperationalEvaluator, SpatialHeatmaps, footpoints
from crowdflow_dna.api.operational_models import Checkpoint, Incident, Point, Shape
from crowdflow_dna.api.operational_store import MAX_OPERATIONAL_INCIDENTS, OperationalConflict, OperationalStore, ServerProgress
from crowdflow_dna.api.schemas.inference import InferenceResultDTO

logger = logging.getLogger(__name__)


class MeasurementRun:
    """Evaluate one immutable revision and persist bounded, idempotent checkpoints."""

    def __init__(self, store: OperationalStore, kind: Literal["job", "live"], artifact: str, revision: dict[str, Any]):
        self.store, self.kind, self.artifact = store, kind, artifact
        self.revision = revision
        self.id = uuid5(NAMESPACE_URL, f"crowddna:{kind}:{artifact}:{revision['revision']}:server-v1")
        self.evaluator = OperationalEvaluator([Shape.model_validate(row) for row in revision["shapes"]], self.id)
        self.first_time = self.last_time = 0.0
        self.last_frame = 0
        self.observations = self.serial = self.omitted = 0
        self.pending: list[Incident] = []

    def observe(
        self, *, frame: int, ordinal: int, epoch: int, time: float, step: int, max_gap: float,
        points: Mapping[int, Point], valid: bool,
    ) -> None:
        """Record an analyzed frame even when its preview can never be delivered."""
        if frame <= self.last_frame:
            return
        if not self.observations:
            self.first_time = time
        self.last_time = time
        self.last_frame = frame
        self.observations += 1
        events = self.evaluator.observe(
            frame=frame, ordinal=ordinal, epoch=epoch, time=time, step=step, max_gap=max_gap,
            points=points, valid=valid,
        )
        available = MAX_OPERATIONAL_INCIDENTS - len(self.pending)
        self.pending.extend(events[:available])
        self.omitted += max(0, len(events) - available)

    def save(self, *, finished: bool = False) -> None:
        """Commit metrics and retained events together, preserving batches on transient errors."""
        if not self.observations:
            return
        self.serial += 1
        update = Checkpoint.model_construct(
            revision=self.revision["revision"], run_id=self.id, serial=self.serial,
            first_time=self.first_time, last_time=self.last_time,
            clock="source" if self.kind == "job" else "session",
            metrics=self.evaluator.metrics, incidents=self.pending,
        )
        self.omitted = self.store.checkpoint(
            self.kind, self.artifact, self.revision["author"], update,
            server=ServerProgress(self.observations, self.omitted, finished, self.evaluator.heatmaps.snapshot()),
        )
        self.pending.clear()


class LiveOperationalAnalysis:
    """Maintain per-session geometry without client polling or preview delivery."""

    def __init__(self, store: OperationalStore, artifact: str, clock: Callable[[], float] = monotonic) -> None:
        self.store, self.artifact, self.clock = store, artifact, clock
        self.active: MeasurementRun | None = None
        self.revision: int | None = None
        self.check_at = 0.0
        self.write_at = 0.0
        self.previous_interval: int | None = None
        self.spatial = SpatialHeatmaps()
        self.last_frame = 0

    def observe(
        self, *, frame: int, ordinal: int, epoch: int, time: float, step: int, fps: float,
        tracks: Sequence[Mapping[str, Any]], width: int, height: int, valid: bool,
    ) -> None:
        """Analyze admitted observations and cut over at the next geometry refresh."""
        if frame <= self.last_frame:
            return
        self.last_frame = frame
        points = footpoints(tracks, width, height) if valid else {}
        max_gap = 1.75 * step / fps
        self.spatial.observe(ordinal=ordinal, epoch=epoch, time=time, step=step, max_gap=max_gap,
                             points=points, valid=valid)
        now = self.clock()
        if now >= self.check_at:
            self.check_at = now + 0.5
            try:
                revision = self.store.latest("live", self.artifact)
                number = revision["revision"] if revision else None
                if number != self.revision:
                    if self.active:
                        self.active.save(finished=True)
                    self.active = MeasurementRun(self.store, "live", self.artifact, revision) if revision else None
                    self.revision = number
            except (DatabaseError, OperationalConflict):
                logger.warning("operational_revision_refresh_failed artifact=%s", self.artifact)
        if self.active:
            # An adaptive cadence transition has no certified skipped-frame schedule.
            if self.previous_interval is not None and step != self.previous_interval:
                self.active.evaluator.previous = None
            self.active.observe(frame=frame, ordinal=ordinal, epoch=epoch, time=time, step=step,
                                max_gap=max_gap, points=points, valid=valid)
        self.previous_interval = step
        if now >= self.write_at:
            self.write_at = now + 1
            self._save_heatmaps()
            if self.active:
                try:
                    self.active.save()
                except (DatabaseError, OperationalConflict):
                    logger.warning("operational_checkpoint_pending artifact=%s", self.artifact)

    def _save_heatmaps(self) -> None:
        try:
            self.store.save_heatmaps("live", self.artifact, self.spatial.snapshot())
        except DatabaseError:
            logger.warning("operational_heatmaps_pending artifact=%s", self.artifact)

    def finish(self) -> None:
        """Flush a stopped session independently from recorder and socket teardown."""
        if self.last_frame:
            self._save_heatmaps()
        if self.active:
            try:
                self.active.save(finished=True)
            except (DatabaseError, OperationalConflict):
                logger.warning("operational_final_checkpoint_failed artifact=%s", self.artifact)


def _job_frames(
    result: InferenceResultDTO, tracks: Sequence[Mapping[str, Any]],
) -> Iterator[tuple[int, float, int, float, dict[int, Point], bool]]:
    meta = result.metadata
    if not meta or meta.fps <= 0 or meta.width <= 0 or meta.height <= 0:
        raise OperationalConflict("Source dimensions and cadence are required for operational measurement.")
    by_frame: dict[int, list[Mapping[str, Any]]] = {}
    for track in tracks:
        by_frame.setdefault(int(track["frame"]), []).append(track)
    step = max(1, meta.sample_rate)
    max_gap = 1.75 * step / meta.fps
    last_frame = 0
    for entry in result.timeline:
        frame = entry.source_frame_index or entry.frame_index * step + 1
        if frame <= last_frame:
            continue
        last_frame = frame
        timestamp = entry.timestamp_s if entry.timestamp_s is not None else (frame - 1) / meta.fps
        valid = entry.status != "DETECTOR_ERROR"
        points = footpoints(by_frame.get(frame, ()), meta.width, meta.height) if valid else {}
        yield frame, timestamp, step, max_gap, points, valid


def heatmaps_from_job(
    result: InferenceResultDTO, tracks: Sequence[Mapping[str, Any]],
) -> dict[str, list[int] | list[float]]:
    """Reconstruct artifact-wide spatial grids from the preserved timeline and MOT rows."""
    spatial = SpatialHeatmaps()
    for frame, timestamp, step, max_gap, points, valid in _job_frames(result, tracks):
        spatial.observe(ordinal=frame, epoch=0, time=timestamp, step=step, max_gap=max_gap,
                        points=points, valid=valid)
    return spatial.snapshot()


def heatmaps_from_recording(root: Path) -> dict[str, list[int] | list[float]] | None:
    """Recover old fixed-cadence recordings only when every analyzed observation was retained."""
    meta_file, rows_file = root / "session.json", root / "observations.jsonl"
    if any(path.is_symlink() or not path.is_file() for path in (meta_file, rows_file)):
        return None
    try:
        session = json.loads(meta_file.read_text(encoding="utf-8"))
        config, recording, metadata = session["config"], session["recording"], session["metadata"]
        expected = int(session["metrics"]["analyzed_frames"])
        if (not recording["exports_ready"] or recording.get("dropped") != 0 or recording.get("limited_reason")
                or config.get("sampling") != "fixed" or expected <= 0):
            return None
        step, fps = int(config["interval"]), float(metadata["source_fps"])
        width, height = int(metadata["width"]), int(metadata["height"])
        if min(step, fps, width, height) <= 0:
            return None
        spatial = SpatialHeatmaps()
        count = 0
        with rows_file.open(encoding="utf-8") as stream:
            for count, line in enumerate(stream, 1):
                row = json.loads(line)
                if row["observation"] != count or count > expected:
                    return None
                valid = row["valid"]
                spatial.observe(
                    ordinal=row["source_frame_index"], epoch=row["epoch"], time=row["timestamp_s"],
                    step=step, max_gap=1.75 * step / fps,
                    points=footpoints(row["tracks"], width, height) if valid else {}, valid=valid,
                )
        return spatial.snapshot() if count == expected else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def analyze_offline(
    store: OperationalStore, artifact: str, revision: dict[str, Any],
    result: InferenceResultDTO, tracks: Sequence[Mapping[str, Any]],
) -> None:
    """Evaluate the complete preserved analysis, including frames with zero tracks."""
    if store.telemetry("job", artifact, revision["revision"]).get("run", {}).get("finished"):
        return
    run = MeasurementRun(store, "job", artifact, revision)
    for frame, timestamp, step, max_gap, points, valid in _job_frames(result, tracks):
        run.observe(frame=frame, ordinal=frame, epoch=0, time=timestamp, step=step,
                    max_gap=max_gap, points=points, valid=valid)
    run.save(finished=True)
