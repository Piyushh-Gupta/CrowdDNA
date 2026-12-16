"""Resolve archived observations against verified, presentation-order media clocks."""

from __future__ import annotations

from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
from threading import BoundedSemaphore, Event, Lock
from tempfile import TemporaryDirectory
from typing import Any
from uuid import UUID

from crowdflow_dna.api.operational_measurement import footpoints
from crowdflow_dna.api.schemas.inference import InferenceResultDTO, TimelineEntryDTO
from crowdflow_dna.spatial.schemas import ImageSize, Observation, Scene, SchematicPlane

MAX_BYTES = 512 * 1024
WINDOW_US = 1_000_000
MAX_FRAMES = 216_001  # 30 minutes at the existing 120 FPS ceiling, plus a guard frame.
_probe_slots = BoundedSemaphore(2)
_MEDIA_CACHE_LIMIT = 16
_media_cache: OrderedDict[tuple[Path, tuple[int, int, int], bool], "MediaIndex"] = OrderedDict()
_media_inflight: dict[tuple[Path, tuple[int, int, int], bool], tuple[Event, dict[str, Any]]] = {}
_media_lock = Lock()


class ArchiveUnavailable(ValueError):
    """Media and retained evidence cannot be safely synchronized."""


def retained(path: Path) -> Path:
    """Resolve only regular retained files without following symlinks."""
    if not path.is_file() or path.is_symlink() or path.resolve() != path:
        raise ArchiveUnavailable("Retained playback evidence is unavailable.")
    return path


def signature(path: Path) -> tuple[int, int, int]:
    """Identify the current retained file for bounded indexes and deletion checks."""
    stat = retained(path).stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


@dataclass(frozen=True)
class MediaIndex:
    """Decoded video dimensions and media timestamps in integer microseconds."""

    size: ImageSize
    ticks: tuple[int, ...]
    ingest_ordinals: tuple[int, ...] | None = None


def _vfr_ingest_ordinals(path: Path, demuxer: str, ticks: tuple[int, ...]) -> tuple[int, ...]:
    # Replay only the original decoder path. FFmpeg can duplicate or drop frames
    # before its raw image pipe, so the saved counter alone is not an input ordinal.
    by_tick = {time_us: i for i, time_us in enumerate(ticks, 1)}
    with TemporaryDirectory(prefix="crowddna-spatial-") as temporary:
        trace = Path(temporary) / "pts.csv"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-protocol_whitelist", "file,pipe",
             "-f", demuxer, "-i", str(path), "-stats_enc_pre", str(trace),
             "-stats_enc_pre_fmt", "{n},{ptsi},{tbi}", "-f", "image2pipe", "-pix_fmt", "bgr24",
             "-vcodec", "rawvideo", "-frames:v", str(MAX_FRAMES), os.devnull],
            capture_output=True, check=True, timeout=30,
        )
        ordinals: list[int] = []
        with trace.open(encoding="ascii") as records:
            for index, record in enumerate(records):
                counter, pts, base = record.strip().split(",")
                source = by_tick.get(round(int(pts) * Fraction(base) * 1_000_000))
                if int(counter) != index or source is None or (ordinals and source < ordinals[-1]):
                    raise ArchiveUnavailable("Variable-rate source ordinals could not be verified.")
                ordinals.append(source)
        if not 0 < len(ordinals) < MAX_FRAMES:
            raise ArchiveUnavailable("Variable-rate ingest mapping exceeds its frame budget.")
    return tuple(ordinals)


def _clear_media_cache() -> None:
    """Clear bounded media index entries deterministically."""
    with _media_lock:
        _media_cache.clear()


def invalidate_media_cache(target: Path) -> None:
    """Evict cached media index entries associated with a deleted artifact path."""
    resolved = target.resolve()
    with _media_lock:
        for key in [k for k in _media_cache if k[0] == resolved or k[0].is_relative_to(resolved)]:
            del _media_cache[key]


def media_index(path: Path, _signature: tuple[int, int, int], *, upload: bool) -> MediaIndex:
    """Probe immutable media with bounded single-flight deduplication and VFR alignment."""
    key = (path.resolve(), _signature, upload)
    leader = False
    while True:
        with _media_lock:
            cached = _media_cache.get(key)
            if cached is not None:
                _media_cache.move_to_end(key)
                return cached
            flight = _media_inflight.get(key)
            if flight is None:
                event = Event()
                holder: dict[str, Any] = {}
                _media_inflight[key] = (event, holder)
                leader = True
                break
        flight[0].wait(timeout=35)
        result = flight[1]
        if "index" in result:
            return result["index"]
        if "error" in result:
            raise result["error"]
        # Fallback retry if leader cleared abnormally.
        continue

    assert leader
    acquired = _probe_slots.acquire(blocking=False)
    if not acquired:
        err = ArchiveUnavailable("Media timing is busy. Try playback again.")
        with _media_lock:
            holder["error"] = err
            _media_inflight.pop(key, None)
        event.set()
        raise err
    try:
        demuxer = "avi" if path.suffix.lower() == ".avi" else "mov"
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", demuxer,
             "-read_intervals", f"%+#{MAX_FRAMES}", "-select_streams", "v", "-show_entries",
             "stream=width,height,time_base:stream_side_data=rotation:format=start_time:frame=pts,width,height",
             "-of", "json", str(path)], capture_output=True, check=True, timeout=20,
        )
        payload = json.loads(result.stdout)
        stream, = payload["streams"]
        if any(int(row.get("rotation", 0)) % 360 for row in stream.get("side_data_list", ())):
            raise ArchiveUnavailable("Rotated media has no verified spatial frame mapping.")
        size = ImageSize(width=stream["width"], height=stream["height"])
        time_base = Fraction(stream["time_base"])
        rows = payload["frames"]
        if (not 0 < len(rows) < MAX_FRAMES or time_base <= 0
                or Fraction(payload["format"]["start_time"]) != 0
                or any((row["width"], row["height"]) != (size.width, size.height) for row in rows)):
            raise ArchiveUnavailable("The source has an unsupported media clock or frame geometry.")
        pts = [int(row["pts"]) for row in rows]
        ticks = tuple(round(pts_value * time_base * 1_000_000) for pts_value in pts)
        if ticks[0] != 0 or any(b - a <= 4 for a, b in zip(ticks, ticks[1:])):
            raise ArchiveUnavailable("Media timestamps are ambiguous or missing a verified origin.")
        ordinals = _vfr_ingest_ordinals(path, demuxer, ticks) if (
            upload and len({b - a for a, b in zip(pts, pts[1:])}) > 1
        ) else None
        built = MediaIndex(size, ticks, ordinals)
        with _media_lock:
            _media_cache[key] = built
            _media_cache.move_to_end(key)
            while len(_media_cache) > _MEDIA_CACHE_LIMIT:
                _media_cache.popitem(last=False)
            holder["index"] = built
            _media_inflight.pop(key, None)
        event.set()
        return built
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        wrapped = exc if isinstance(exc, ArchiveUnavailable) else ArchiveUnavailable("Exact media timestamps are unavailable.")
        with _media_lock:
            holder["error"] = wrapped
            _media_inflight.pop(key, None)
        event.set()
        if isinstance(exc, ArchiveUnavailable):
            raise
        raise wrapped from exc
    finally:
        _probe_slots.release()


media_index.cache_clear = _clear_media_cache  # type: ignore[attr-defined]


@lru_cache(maxsize=4)
def recording_index(path: Path, _signature: tuple[int, int, int]) -> tuple[tuple[int, int, float], ...]:
    """Index retained recording rows by byte offset without caching track data."""
    index: list[tuple[int, int, float]] = []
    previous_epoch, previous_ordinal = -1, 0
    if _signature[0] > 128 * 1024 * 1024:
        raise ArchiveUnavailable("Recording evidence exceeds the index limit.")
    with retained(path).open("rb") as source:
        while line := source.readline(MAX_BYTES):
            offset = source.tell() - len(line)
            data = json.loads(line)
            sequence, seconds = data["observation"], float(data["timestamp_s"])
            epoch, ordinal = data["epoch"], data["source_frame_index"]
            if (not isinstance(sequence, int) or sequence < 1 or not 0 <= seconds < 10**9
                    or not isinstance(epoch, int) or not isinstance(ordinal, int) or ordinal < 1 or epoch < 0
                    or epoch < previous_epoch or (epoch == previous_epoch and ordinal <= previous_ordinal)
                    or (index and (sequence <= index[-1][1] or seconds <= index[-1][2]))):
                raise ArchiveUnavailable("Recording observations have inconsistent order.")
            previous_epoch, previous_ordinal = epoch, ordinal
            index.append((offset, sequence, seconds))
            if len(index) >= MAX_FRAMES:
                raise ArchiveUnavailable("Recording contains too many observations.")
    return tuple(index)


def _frame(
    *, scene: Scene, media_us: int, sequence: int, ordinal: int, epoch: int, seconds: float,
    analysis_seconds: float, step: int, valid: bool, boxes: list[dict[str, Any]], count: int | None,
    track_ordinal: int | None = None, geometry_revision: int | None = None,
    gate_revision: int | None = None,
) -> dict[str, Any]:
    if any(int(box["frame"]) != (track_ordinal or ordinal) for box in boxes):
        raise ArchiveUnavailable("Track ordinals do not match the retained observation.")
    points = footpoints(boxes, scene.image_size.width, scene.image_size.height) if valid else {}
    observation = Observation.model_validate(dict(
        ordinal=ordinal, epoch=epoch, seconds=seconds, sample_step=step, valid=valid,
        geometry_revision=geometry_revision,
        gate_revision=gate_revision,
        tracks=[{"track_id": track, "point": {"u": p[0], "v": p[1]}} for track, p in points.items()],
    ))
    return {
        "media_us": media_us, "sequence": sequence, "analysis_seconds": analysis_seconds,
        "observation": observation.model_dump(mode="json"), "count": count if valid else None,
        "boxes": [{key: box[key] for key in ("track_id", "x", "y", "w", "h")} for box in boxes
                  if box["track_id"] in points],
    }


def upload_frames(
    artifact: UUID, media: MediaIndex, result: InferenceResultDTO, boxes: list[dict[str, Any]], start: int, end: int,
) -> tuple[Scene, Iterator[dict[str, Any]]]:
    """Join explicit analyzed source ordinals to decoded presentation timestamps."""
    meta = result.metadata
    if (not meta or (meta.width, meta.height) != (media.size.width, media.size.height)
            or meta.frame_count != len(media.ticks) or not result.timeline):
        raise ArchiveUnavailable("Retained source dimensions or frame count do not match the analysis.")
    scene = Scene(artifact_kind="job", artifact_id=artifact, image_size=media.size,
                  clock="media_pts", plane=SchematicPlane())
    first, last = bisect_left(media.ticks, start) + 1, bisect_left(media.ticks, end) + 1
    candidates: dict[int, list[TimelineEntryDTO]] = {}
    previous = 0
    for row in result.timeline:
        analyzed = row.source_frame_index
        if analyzed is None:
            continue
        if not previous < analyzed <= len(media.ingest_ordinals or media.ticks):
            raise ArchiveUnavailable("Analyzed source ordinals are ambiguous.")
        previous = analyzed
        ordinal = media.ingest_ordinals[analyzed - 1] if media.ingest_ordinals else analyzed
        if first <= ordinal < last:
            candidates.setdefault(ordinal, []).append(row)
    selected = [(ordinal, entries[0]) for ordinal, entries in candidates.items()
                if len(entries) == 1 and entries[0].timestamp_s is not None]
    wanted = {row.source_frame_index for _, row in selected}
    by_frame: dict[int, list[dict[str, Any]]] = {}
    for box in boxes:
        if (key := int(box["frame"])) in wanted:
            by_frame.setdefault(key, []).append(box)

    def rows() -> Iterator[dict[str, Any]]:
        for ordinal, row in selected:
            analyzed = row.source_frame_index
            assert analyzed is not None and row.timestamp_s is not None
            tick = media.ticks[ordinal - 1]
            count = next((value for value in (row.density_assisted_count, row.active_tracks, row.pedestrian_count)
                          if value is not None), None)
            yield _frame(scene=scene, media_us=tick, sequence=analyzed, ordinal=ordinal, epoch=0,
                         seconds=tick / 1_000_000, analysis_seconds=row.timestamp_s, step=meta.sample_rate,
                         valid=row.status != "DETECTOR_ERROR", boxes=by_frame.get(analyzed, []), count=count,
                         track_ordinal=analyzed)

    return scene, rows()


def recording_frames(
    artifact: UUID, media: MediaIndex, root: Path, start: int, end: int,
) -> tuple[Scene, Iterator[dict[str, Any]]]:
    """Join retained JPEG rows to the generated recording's verified presentation order."""
    session = json.loads(retained(root / "session.json").read_bytes())
    config, meta = session["config"], session["metadata"]
    source_size = ImageSize(width=meta["width"], height=meta["height"])
    if (not session["recording"]["exports_ready"] or config["sampling"] != "fixed"
            or media.size.width != source_size.width + source_size.width % 2
            or media.size.height != source_size.height + source_size.height % 2):
        raise ArchiveUnavailable("The archive does not have a supported fixed-cadence recording map.")
    source = root / "observations.jsonl"
    index = recording_index(source, signature(source))
    if not index or len(media.ticks) != len(index):
        raise ArchiveUnavailable("The recording frame count does not match retained evidence.")
    # Verify the existing concat recorder's accumulated durations against the
    # container clock. The JPEG demuxer and MP4 encoder use 1 ms ticks.
    elapsed = 0.0
    for pos, (tick, (_, _, stamp)) in enumerate(zip(media.ticks, index, strict=True)):
        if pos:
            elapsed += round(max(.001, stamp - index[pos - 1][2]), 6)
        if abs(tick - round(elapsed * 1_000_000)) > 1100:
            raise ArchiveUnavailable("Recording presentation timestamps do not agree with retained intervals.")
    scene = Scene(artifact_kind="live", artifact_id=artifact, image_size=source_size,
                  clock="session_source_aligned" if meta.get("timestamp_origin") == "nominal_file_grid" else "session_receipt",
                  plane=SchematicPlane())
    first, last = bisect_left(media.ticks, start), bisect_left(media.ticks, end)

    def rows() -> Iterator[dict[str, Any]]:
        with retained(source).open("rb") as stream:
            for pos in range(first, last):
                offset, sequence, stamp = index[pos]
                stream.seek(offset)
                row = json.loads(stream.readline(MAX_BYTES))
                if (row["observation"], row["timestamp_s"]) != (sequence, stamp):
                    raise ArchiveUnavailable("Retained recording changed while reading playback.")
                yield _frame(scene=scene, media_us=media.ticks[pos], sequence=sequence,
                             ordinal=row["source_frame_index"], epoch=row["epoch"], seconds=stamp,
                             analysis_seconds=stamp, step=config["interval"], valid=row["valid"],
                             boxes=row["tracks"], count=row.get("estimated_count"),
                             geometry_revision=row.get("geometry_revision"),
                             gate_revision=row.get("gate_revision"))

    return scene, rows()


def encode_window(scene: Scene, frames: Iterable[dict[str, Any]], start: int, end: int) -> bytes:
    """Encode a half-open media window, ending at the first row beyond the byte budget."""
    prefix = b'{"scene":' + scene.model_dump_json().encode() + b',"start_us":' + str(start).encode()
    prefix += b',"frames":['
    parts: list[bytes] = []
    size = len(prefix) + 40  # Upper bound for the end timestamp and closing fields.
    for frame in frames:
        entry = json.dumps(frame, separators=(",", ":"), allow_nan=False).encode()
        if len(parts) == 128 or size + len(entry) + 1 > MAX_BYTES:
            if not parts:
                raise ArchiveUnavailable("One observation exceeds the playback payload budget.")
            end = frame["media_us"]
            break
        parts.append(entry)
        size += len(entry) + 1
    return prefix + b",".join(parts) + b'],"end_us":' + str(end).encode() + b'}'
