"""Single-stream live session lifecycle and shared M7 inference integration."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from uuid import NAMESPACE_URL, uuid4, uuid5

from crowdflow_dna.intelligence.engine import explain_live_observation
from crowdflow_dna.live.admission import inference_admission
from crowdflow_dna.live.capture import Capture
from crowdflow_dna.live.events import ObservationEvents
from crowdflow_dna.live.recording import Recorder
from crowdflow_dna.live.scheduler import inference_scheduler
from crowdflow_dna.live.schemas import SessionConfig
from crowdflow_dna.live.sources import Source
from crowdflow_dna.spatial.schemas import GroundPlane, GroundPoint, ImagePoint, ImageSize

if TYPE_CHECKING:
    from crowdflow_dna.api.operational_runner import LiveOperationalAnalysis

_ACTIVE = {"connecting", "streaming", "reconnecting", "paused", "stopping"}
_PREDICTIVE_FIELDS = (
    "observation", "timestamp_s", "source_frame_index", "epoch", "geometry_revision", "sampling_step",
    "observed_interval_s", "valid", "fresh", "estimated_count", "active_tracks", "pedestrian_count",
    "window", "regions", "physical_density_m2",
)


class LiveSession:
    """Own one source, one model set and one replaceable published snapshot."""

    def __init__(
        self, settings: SessionConfig, source: Source, recording_root: Path,
        observation_sink: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
        *,
        camera_id: str | None = None,
        session_history_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.id = str(uuid4())
        self.camera_id = camera_id
        self.created_at = time.time()
        self.settings = settings
        self.source = source
        self.recording_root = recording_root / self.id
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._reconnect = threading.Event()
        self._resumed = threading.Event()
        self._resumed.set()
        self._pause_reset = False
        self._worker: threading.Thread | None = None
        self._state = "ready"
        self._version = 0
        self._events: deque[dict[str, Any]] = deque(maxlen=100)
        self._latest: dict[str, Any] | None = None
        self._recorder: Recorder | None = None
        self._prestarted_capture: Capture | None = None
        self._metadata: dict[str, Any] = {}
        self._counters: dict[str, Any] = {}
        self._observation_at: float | None = None
        self._observation_sink = observation_sink
        self._predictive_rows: deque[dict[str, Any]] = deque(maxlen=60)
        self._session_history_sink = session_history_sink
        self._reconnect_count = 0
        self._gap_count = 0
        self._max_gap_s: float | None = None
        self._gaps: deque[dict[str, Any]] = deque(maxlen=200)
        self._total_observations = 0
        self._fresh_observations = 0
        self._observed_counts: deque[int] = deque(maxlen=2048)
        self._count_sum = 0
        self._count_samples = 0
        self._peak_observed_count: int | None = None
        self._latest_fresh_count: int | None = None
        self._last_observed_at: float | None = None
        self._ended_at: float | None = None
        self._last_error: str | None = None
        self._last_history_emit_mono = 0.0
        self._watchers: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self.operational_analysis: LiveOperationalAnalysis | None = None

    def subscribe(self, loop: asyncio.AbstractEventLoop, event: asyncio.Event) -> None:
        """Register a WebSocket coroutine wake-up event for immediate snapshot delivery."""
        with self._lock:
            self._watchers.add((loop, event))

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, event: asyncio.Event) -> None:
        """Unregister a WebSocket wake-up event."""
        with self._lock:
            self._watchers.discard((loop, event))

    def _notify_watchers(self) -> None:
        for loop, event in tuple(self._watchers):
            if not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(event.set)
                except RuntimeError:
                    pass

    def history_payload(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of session coverage, gaps, counts, and events."""
        with self._lock:
            last_obs_at = self._last_observed_at
            if last_obs_at is None and self._latest is not None and self._latest.get("captured_at") is not None:
                last_obs_at = float(self._latest["captured_at"])
            analyzed = int(self._counters.get("analyzed_frames", 0))
            total_obs = self._total_observations if self._total_observations > 0 else (analyzed if analyzed > 0 else None)
            fresh_obs = self._fresh_observations if self._total_observations > 0 else None
            latest_fresh = self._latest_fresh_count
            peak_count = self._peak_observed_count
            mean_count = round(self._count_sum / self._count_samples, 2) if self._count_samples > 0 else None
            if self._count_samples == 0 and self._latest is not None and self._latest.get("estimated_count") is not None:
                stub_count = int(self._latest["estimated_count"])
                peak_count = stub_count
                mean_count = float(stub_count)
                age = time.perf_counter() - self._observation_at if self._observation_at is not None else None
                if bool(self._latest.get("valid")) and self._state == "streaming" and age is not None and age <= self.settings.stale_after_s:
                    latest_fresh = stub_count
            return {
                "session_id": self.id,
                "camera_id": self.camera_id,
                "source_id": self.source.id,
                "source_kind": self.source.kind,
                "started_at": self.created_at,
                "ended_at": self._ended_at,
                "last_observed_at": last_obs_at,
                "final_state": self._state,
                "timestamp_origin": self._metadata.get("timestamp_origin", "frame_receipt"),
                "source_fps": self._metadata.get("source_fps", self.source.fps),
                "configured_interval": self.settings.interval,
                "stale_after_s": self.settings.stale_after_s,
                "gap_reset_s": self.settings.gap_reset_s,
                "recording_enabled": self.settings.recording,
                "captured_frames": int(self._counters.get("captured_frames", 0)),
                "analyzed_frames": analyzed,
                "dropped_frames": int(self._counters.get("dropped_frames", 0)),
                "overwritten_before_analysis": int(self._counters.get("overwritten_before_analysis", 0)),
                "expired_before_analysis": int(self._counters.get("expired_before_analysis", 0)),
                "fresh_observations": fresh_obs,
                "total_observations": total_obs,
                "reconnect_count": self._reconnect_count,
                "gap_count": self._gap_count,
                "max_gap_s": self._max_gap_s,
                "last_error": self._last_error,
                "events": list(self._events),
                "gaps": list(self._gaps),
                "observed_counts": list(self._observed_counts),
                "latest_fresh_count": latest_fresh,
                "peak_observed_count": peak_count,
                "mean_observed_count": mean_count,
            }

    def _emit_session_history(self, *, emit_at_mono: float | None = None) -> None:
        if self.camera_id is None or self._session_history_sink is None:
            return
        with self._lock:
            if emit_at_mono is not None:
                self._last_history_emit_mono = emit_at_mono
            payload = self.history_payload()
        try:
            self._session_history_sink(payload)
        except Exception:
            pass

    def _state_change(self, state: str, detail: str | None = None, *, emit_history: bool = True) -> None:
        should_emit = False
        with self._lock:
            if self._stop.is_set() and state in {"connecting", "streaming", "reconnecting"}:
                return
            if not self._resumed.is_set() and state in {"connecting", "streaming", "reconnecting"}:
                return
            if state == "reconnecting" and self._state != "reconnecting":
                self._reconnect_count += 1
            if state == "failed" and detail:
                self._last_error = detail
            self._state = state
            if state != "streaming":
                self._latest = None
                self._observation_at = None
            self._events.append({"type": "session", "state": state, "at": time.time(), "detail": detail})
            self._version += 1
            self._notify_watchers()
            should_emit = emit_history and self.camera_id is not None and self._session_history_sink is not None
        if should_emit:
            self._emit_session_history(emit_at_mono=time.monotonic())

    def update(self, settings: SessionConfig, source: Source) -> None:
        """Replace settings before the session starts."""
        with self._lock:
            if self._state != "ready":
                raise ValueError("Create a new session to change settings after starting.")
            self.settings = settings
            self.source = source
            self._version += 1
            self._notify_watchers()

    def start(self) -> None:
        """Acquire the shared inference slot and launch the session."""
        with self._lock:
            if self._state != "ready":
                raise ValueError("Only ready sessions can be started.")
            if not inference_admission.acquire_live(self.id):
                raise ValueError("Live inference capacity reached or offline inference is active.")
            self._state_change("connecting", emit_history=False)
            self._worker = threading.Thread(target=self._run, name=f"live-{self.id}", daemon=True)
            try:
                self._worker.start()
            except RuntimeError:
                inference_admission.release_live(self.id)
                self._state_change("failed", "Unable to start the inference worker.", emit_history=False)
                raise
        self._emit_session_history(emit_at_mono=time.monotonic())

    def stop(self, wait: float = 0) -> None:
        """Request a stop. Hold the inference slot until cleanup completes."""
        emit_now = False
        with self._lock:
            if self._state not in _ACTIVE:
                return
            self._stop.set()
            self._resumed.set()
            prestarted = self._prestarted_capture
            if self._state != "stopping":
                self._state_change("stopping", emit_history=False)
                emit_now = True
            worker = self._worker
        if prestarted is not None:
            interrupt = getattr(prestarted, "interrupt", None)
            if callable(interrupt):
                interrupt()
        inference_scheduler.cancel(self.id)
        if emit_now:
            self._emit_session_history(emit_at_mono=time.monotonic())
        if worker is not None and wait:
            worker.join(timeout=wait)

    def reconnect(self) -> None:
        """Interrupt capture and connect again with a clean tracking epoch."""
        with self._lock:
            if self._state not in {"connecting", "streaming", "reconnecting"}:
                raise ValueError("The session must be running to reconnect.")
            self._reconnect.set()
            self._state_change("reconnecting", "Reconnect requested.", emit_history=False)
        inference_scheduler.cancel(self.id)
        self._emit_session_history(emit_at_mono=time.monotonic())

    def pause(self) -> None:
        """Suspend camera inference and close capture at the next worker boundary."""
        with self._lock:
            if self.source.kind == "replay" or self._state not in {"connecting", "streaming", "reconnecting"}:
                raise ValueError("Only a running camera can pause inference.")
            self._resumed.clear()
            self._pause_reset = True
            self._reconnect.set()
            prestarted = self._prestarted_capture
            self._state_change("paused", "Inference paused; tracking continuity ended.", emit_history=False)
        if prestarted is not None:
            interrupt = getattr(prestarted, "interrupt", None)
            if callable(interrupt):
                interrupt()
        inference_scheduler.cancel(self.id)
        self._emit_session_history(emit_at_mono=time.monotonic())

    def resume(self) -> None:
        """Reconnect after a pause and start a fresh tracking epoch."""
        with self._lock:
            if self._state != "paused":
                raise ValueError("Only paused camera inference can resume.")
            self._resumed.set()
            self._state_change("reconnecting", "Inference resumed with a fresh tracking epoch.", emit_history=False)
        self._emit_session_history(emit_at_mono=time.monotonic())

    def snapshot(self, *, include_frame: bool = True) -> dict[str, Any]:
        """Return the latest state, with age computed independently of publisher progress."""
        with self._lock:
            age = time.perf_counter() - self._observation_at if self._observation_at is not None else None
            observation = dict(self._latest) if self._latest is not None else None
            if observation is not None:
                observation["fresh"] = (
                    bool(observation["valid"]) and self._state == "streaming"
                    and age is not None and age <= self.settings.stale_after_s
                )
                observation["age_ms"] = round(age * 1000, 2) if age is not None else None
                if not include_frame:
                    observation.pop("jpeg", None)
            return {
                "id": self.id, "camera_id": self.camera_id, "version": self._version, "state": self._state,
                "created_at": self.created_at, "source": self.source.public(),
                "config": self.settings.model_dump(mode="json"), "metadata": self._metadata.copy(),
                "metrics": self._counters.copy(), "observation": observation, "events": list(self._events),
                "recording": {
                    "enabled": self.settings.recording,
                    "dropped": self._recorder.dropped if self._recorder else 0,
                    "limited_reason": self._recorder.error if self._recorder else None,
                    "exports_ready": self._state in {"stopped", "completed", "failed"}
                    and (self.recording_root / "observations.jsonl").is_file(),
                },
            }

    def retain_predictive_observation(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        """Retain bounded predictive observations without video, identities or credentials."""
        with self._lock:
            self._predictive_rows.append({key: row.get(key) for key in _PREDICTIVE_FIELDS})
            return list(self._predictive_rows)

    def predictive_snapshot(self) -> tuple[str, list[dict[str, Any]], bool]:
        """Return session state, recent telemetry and trustworthy freshness together."""
        with self._lock:
            rows = list(self._predictive_rows)
            fresh = (
                self._state == "streaming" and self._latest is not None and bool(rows)
                and rows[-1]["observation"] == self._latest["observation"]
                and rows[-1]["valid"] is True and rows[-1]["fresh"] is True
                and self._observation_at is not None
                and time.perf_counter() - self._observation_at <= self.settings.stale_after_s
            )
            return self._state, rows, fresh

    def _run(self) -> None:
        final_state, detail = "completed", None
        try:
            if self.settings.recording:
                self._recorder = Recorder(self.recording_root, self.settings.record_seconds)
            self._analyze()
        except Exception as exc:
            # Exceptions from multimedia libraries may contain private input locators.
            final_state = "failed"
            detail = f"Live inference stopped ({type(exc).__name__})."
        except BaseException as exc:
            final_state = "failed"
            detail = f"Live inference cancelled ({type(exc).__name__})."
        finally:
            try:
                if self._recorder is not None:
                    self._recorder.stop()
                if self.operational_analysis is not None:
                    self.operational_analysis.finish()
                if self._stop.is_set():
                    final_state, detail = "stopped", None
                terminal_payload: dict[str, Any] | None = None
                with self._lock:
                    self._ended_at = time.time()
                    if self.camera_id is not None and self._session_history_sink is not None:
                        self._last_history_emit_mono = time.monotonic()
                        if final_state == "failed" and detail:
                            self._last_error = detail
                        terminal_payload = {
                            **self.history_payload(),
                            "final_state": final_state,
                            "events": [
                                *list(self._events),
                                {"type": "session", "state": final_state, "at": self._ended_at, "detail": detail},
                            ],
                        }
                if terminal_payload is not None and self._session_history_sink is not None:
                    try:
                        self._session_history_sink(terminal_payload)
                    except Exception:
                        pass
                with self._lock:
                    self._state_change(final_state, detail, emit_history=False)
                    if self._recorder is not None and self.recording_root.is_dir():
                        report = self.snapshot(include_frame=False)
                        temporary = self.recording_root / "session.json.tmp"
                        try:
                            temporary.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
                            temporary.replace(self.recording_root / "session.json")
                        except OSError:
                            self._recorder.error = "Recording summary could not be written."
                        finally:
                            temporary.unlink(missing_ok=True)
            finally:
                inference_admission.release_live(self.id)

    def _analyze(self) -> None:
        import cv2

        from crowdflow_dna.calibration import CalibrationConfig
        from crowdflow_dna.ingestion.video_loader import VideoIngestor
        from crowdflow_dna.pipeline import CrowdFlowPipeline

        settings, source = self.settings, self.source
        metadata: dict[str, Any] = {
            "width": source.width, "height": source.height, "fps": source.fps,
            "sample_rate": settings.interval,
        }
        if source.kind == "replay":
            metadata.update(VideoIngestor()._extract_metadata_ffprobe(
                Path(source.locator), time.monotonic() + settings.timeout_s, self._stop,
            ))
            metadata["sample_rate"] = settings.interval
        if not (2 <= metadata["width"] <= 3840 and 2 <= metadata["height"] <= 2160 and 0 < metadata["fps"] <= 120):
            raise ValueError("Unsupported frame dimensions or cadence.")

        calibration = CalibrationConfig()
        plane_payload: dict[str, Any] = {"mode": "schematic"}
        if settings.calibration is not None:
            width, height = metadata["width"], metadata["height"]
            corners = {(0, 0), (width, 0), (width, height), (0, height)}
            points = settings.calibration
            if set(points.image_points) != corners:
                raise ValueError("Global physical density requires full-frame calibration.")
            calibration = CalibrationConfig(True, points.image_points, points.world_points_m)
            if width <= 4096 and height <= 2160:
                plane_payload = GroundPlane(
                    calibration_revision=uuid5(
                        NAMESPACE_URL,
                        f"crowddna:live-cal:{self.id}:{points.image_points}:{points.world_points_m}",
                    ),
                    image_size=ImageSize(width=width, height=height),
                    image_controls=tuple(
                        ImagePoint(u=x / width, v=y / height) for x, y in points.image_points
                    ),
                    ground_controls=tuple(
                        GroundPoint(x_m=x, y_m=y) for x, y in points.world_points_m
                    ),
                ).model_dump(mode="json")
        if self._stop.is_set():
            return
        prestarted_capture: Capture | None = None
        try:
            with self._lock:
                if source.kind in {"rtsp", "http", "webcam"} and self._resumed.is_set() and not self._stop.is_set():
                    prestarted_capture = Capture(source, metadata, settings.interval)
                    self._prestarted_capture = prestarted_capture
            if prestarted_capture is not None:
                prestarted_capture.start()
                if self._stop.is_set() or not self._resumed.is_set():
                    with self._lock:
                        self._prestarted_capture = None
                    prestarted_capture.close()
                    prestarted_capture = None
            pipeline = CrowdFlowPipeline(
                counting_mode=settings.counting_mode, calibration_config=calibration, tracker_type="botsort",
            )
            reasons: list[str] = []
            graph, nominal_fps = pipeline._prepare_analysis(metadata, reasons, live=True)
            timestamp_origin = "nominal_file_grid" if metadata.get("sample_in_decoder") else "frame_receipt"
            if self.operational_analysis is not None:
                self.operational_analysis.set_clock_name(
                    "session_source_aligned" if timestamp_origin == "nominal_file_grid" else "session_receipt"
                )
            self._metadata = {
                "width": metadata["width"], "height": metadata["height"], "source_fps": metadata["fps"],
                "source_fps_kind": "file_metadata" if source.kind == "replay" else "configured",
                "timestamp_origin": timestamp_origin,
                "calibration": "PHYSICAL" if calibration.enabled else "IMAGE_PROXY",
                "plane": plane_payload,
                "detector_device": str(pipeline._detector.device),
                "detector_model": Path(pipeline._detector.model_path).name,
                "detector_imgsz": pipeline._detector.imgsz, "detector_precision": "fp32",
                "density_precision": (
                    "fp16_autocast_fp32_sum" if getattr(pipeline._density_estimator, "mixed_precision", False)
                    else "fp32" if pipeline._density_estimator is not None else None
                ),
                "fallback_reasons": reasons,
            }

            counter = 0
            epoch = 0
            retries = 0
            total_seen = total_skips = total_overwritten = expired = 0
            interval = settings.interval
            start_clock = time.perf_counter()
            analyzed_at: deque[float] = deque(maxlen=1024)
            average = 0.0
            prior_overwrites = 0
            last_published_timestamp = -1.0
            previous_row: dict[str, Any] | None = None
            observations = ObservationEvents(settings.persistence_s, settings.hysteresis_s, settings.cooldown_s)
            while not self._stop.is_set():
                if not self._resumed.is_set():
                    if prestarted_capture is not None:
                        with self._lock:
                            self._prestarted_capture = None
                        prestarted_capture.close()
                        prestarted_capture = None
                    if not self._resumed.wait(0.05):
                        continue
                with self._lock:
                    if self._stop.is_set() or not self._resumed.is_set():
                        if prestarted_capture is not None:
                            self._prestarted_capture = None
                        continue
                    self._reconnect.clear()
                    if self._pause_reset:
                        previous_row = None
                        analyzed_at.clear()
                        self._pause_reset = False
                    if prestarted_capture is not None:
                        capture = prestarted_capture
                        prestarted_capture = None
                        self._prestarted_capture = None
                        already_started = True
                    else:
                        capture = Capture(source, metadata, interval)
                        already_started = False
                self._state_change("connecting" if epoch == 0 else "reconnecting")
                epoch += 1
                prior_timestamp: float | None = None
                prior_wall_at: float | None = None
                source_anchor: float | None = None
                timeline_anchor: float | None = None
                origin_receipt: float | None = None
                try:
                    if epoch > 1:
                        graph, _ = pipeline._prepare_analysis(metadata, reasons, live=True)
                        observations.invalidate()
                    if not already_started:
                        capture.start()
                    while not self._stop.is_set() and not self._reconnect.is_set():
                        frame = capture.take(0.05)
                        if frame is None:
                            if capture.done.is_set() or time.perf_counter() - capture.last_receipt >= settings.timeout_s:
                                break
                            continue
                        if frame.receipt_monotonic + settings.stale_after_s < time.perf_counter():
                            expired += 1
                            continue
                        timestamp = frame.receipt_monotonic - start_clock
                        if frame.source_timestamp_s is not None:
                            if source_anchor is None:
                                source_anchor, timeline_anchor = frame.source_timestamp_s, timestamp
                            timestamp = timeline_anchor + frame.source_timestamp_s - source_anchor
                        timestamp = max(timestamp, last_published_timestamp + 1e-6)
                        gap = timestamp - prior_timestamp if prior_timestamp is not None else 1.0 / nominal_fps
                        if prior_timestamp is not None and gap > settings.gap_reset_s:
                            with self._lock:
                                self._gap_count += 1
                                self._max_gap_s = max(self._max_gap_s, gap) if self._max_gap_s is not None else gap
                                if prior_wall_at is not None:
                                    self._gaps.append(
                                        {
                                            "start_at_unix": float(prior_wall_at),
                                            "end_at_unix": float(frame.receipt_unix),
                                            "duration_s": round(gap, 3),
                                            "session_id": self.id,
                                            "reason": "gap_reset",
                                        }
                                    )
                            graph, _ = pipeline._prepare_analysis(metadata, reasons, live=True)
                            observations.invalidate()
                            self._state_change("connecting", "Reset tracking after observation gap.")
                            epoch += 1
                            gap = 1.0 / nominal_fps
                        prior_timestamp = timestamp
                        prior_wall_at = frame.receipt_unix
                        origin_receipt = origin_receipt or frame.receipt_monotonic
                        infer_start = time.perf_counter()

                        def _turn_cancelled() -> bool:
                            return self._stop.is_set() or self._reconnect.is_set() or not self._resumed.is_set()

                        with inference_scheduler.turn(self.id, cancel_check=_turn_cancelled) as scheduler_wait_ms:
                            if scheduler_wait_ms is None or _turn_cancelled():
                                continue
                            if frame.receipt_monotonic + settings.stale_after_s < time.perf_counter():
                                expired += 1
                                continue
                            infer_exec_start = time.perf_counter()
                            _, _, count, regions, density, indicators, window, tracks = pipeline._process_frame(
                                counter, frame.bgr, graph, metadata["width"], metadata["height"],
                                source_frame_index=frame.index, timestamp_s=timestamp,
                                observation_interval_s=gap, annotate=False,
                            )
                            inference_done = time.perf_counter()
                        inference_ms = round((inference_done - infer_exec_start) * 1000.0, 2)
                        if _turn_cancelled() or (self._pause_reset and self._reconnect.is_set()):
                            continue
                        counter += 1
                        geo_rev: int | None = None
                        gate_rev: int | None = None
                        if self.operational_analysis is not None:
                            obs_revs = self.operational_analysis.observe(
                                frame=counter, ordinal=frame.index, epoch=epoch, time=timestamp,
                                step=frame.sampling_interval or interval, fps=metadata["fps"], tracks=tracks,
                                width=metadata["width"], height=metadata["height"], valid=count is not None,
                            )
                            if isinstance(obs_revs, tuple):
                                geo_rev, gate_rev = obs_revs
                        analyzed_at.append(inference_done)
                        while analyzed_at and inference_done - analyzed_at[0] > 5.0:
                            analyzed_at.popleft()
                        analyzed_fps = (
                            (len(analyzed_at) - 1) / (analyzed_at[-1] - analyzed_at[0])
                            if len(analyzed_at) > 1 else 0.0
                        )
                        image_ok, jpeg = cv2.imencode(".jpg", frame.bgr, [cv2.IMWRITE_JPEG_QUALITY, 73])
                        if not image_ok:
                            continue
                        latency = (time.perf_counter() - frame.receipt_monotonic) * 1000
                        fresh = count is not None and latency <= settings.stale_after_s * 1000
                        items = [asdict(item) for item in indicators]
                        notifications_allowed = settings.experimental_notifications and settings.sampling == "fixed"
                        continuous = gap <= 1.5 / nominal_fps
                        if not fresh or not continuous:
                            observations.invalidate()
                        events = (
                            observations.update(items, timestamp, frame.receipt_unix, latency)
                            if fresh and continuous and notifications_allowed else []
                        )
                        row = {
                            "observation": counter, "timestamp_s": timestamp, "captured_at": frame.receipt_unix,
                            "source_frame_index": frame.index, "source_timestamp_s": frame.source_timestamp_s,
                            "epoch": epoch, "observed_interval_s": gap, "valid": count is not None, "fresh": fresh,
                            "sampling_step": frame.sampling_interval or interval,
                            "geometry_revision": geo_rev, "gate_revision": gate_rev,
                            "estimated_count": count.density_assisted_count if count else None,
                            "active_tracks": count.active_track_count if count else None,
                            "pedestrian_count": count.raw_detection_count if count else None,
                            "density_map_count": count.density_map_count if count else None,
                            "density_observed_at": frame.receipt_unix if count and count.density_map_count is not None else None,
                            "density_mode": density.mode.value if density else None,
                            "density_status": density.status.value if density else None,
                            "physical_density_m2": density.physical_density_m2 if density else None,
                            "regions": [asdict(item) for item in regions.values()],
                            "window": asdict(window) if window else None, "indicators": items,
                            "tracks": tracks, "latency_ms": round(latency, 2), "events": events,
                        }
                        row["insight"] = explain_live_observation(
                            row, previous_row, settings.counting_mode, calibration.enabled
                        ).model_dump()
                        previous_row = {
                            "estimated_count": row["estimated_count"],
                            "active_tracks": row["active_tracks"],
                            "pedestrian_count": row["pedestrian_count"],
                        }
                        jpeg_bytes = jpeg.tobytes()
                        service_time = time.perf_counter() - infer_start
                        average = service_time if not average else 0.85 * average + 0.15 * service_time
                        if settings.sampling == "adaptive" and counter % 8 == 0:
                            target = max(settings.interval, min(30, math.ceil(metadata["fps"] * average / 0.85)))
                            dropped = total_overwritten + capture.overwritten
                            if dropped - prior_overwrites >= 2 or latency > settings.stale_after_s * 750:
                                target = min(30, max(target, interval + 1))
                            prior_overwrites = dropped
                            interval = max(interval - 1, min(interval + 1, target))
                            capture.interval = interval
                        became_streaming = False
                        with self._lock:
                            if self._stop.is_set() or self._reconnect.is_set() or not self._resumed.is_set():
                                continue
                            if self._state != "streaming":
                                self._state_change("streaming", emit_history=False)
                                became_streaming = True
                            if not self._stop.is_set() and not self._reconnect.is_set():
                                self._latest = {**row, "jpeg": base64.b64encode(jpeg_bytes).decode("ascii")}
                                self._observation_at = frame.receipt_monotonic
                                self._last_observed_at = float(frame.receipt_unix)
                                self._total_observations += 1
                                if fresh:
                                    self._fresh_observations += 1
                                if row["estimated_count"] is not None:
                                    int_count = int(row["estimated_count"])
                                    self._observed_counts.append(int_count)
                                    self._count_sum += int_count
                                    self._count_samples += 1
                                    self._peak_observed_count = (
                                        max(self._peak_observed_count, int_count)
                                        if self._peak_observed_count is not None
                                        else int_count
                                    )
                                    if fresh:
                                        self._latest_fresh_count = int_count
                                self._events.extend(events)
                                self._counters = {
                                    "captured_frames": total_seen + capture.frames_seen,
                                    "sampling_skips": total_skips + capture.sampling_skips,
                                    "dropped_frames": total_overwritten + capture.overwritten + expired,
                                    "overwritten_before_analysis": total_overwritten + capture.overwritten,
                                    "expired_before_analysis": expired,
                                    "analyzed_frames": counter, "analyzed_fps": round(analyzed_fps, 3),
                                    "effective_interval": interval, "queue_capacity": 1,
                                    "inference_ms": inference_ms,
                                    "scheduler_wait_ms": round(scheduler_wait_ms, 2),
                                    "receipt_fps": round((capture.frames_seen - 1) /
                                                         max(0.001, capture.last_receipt - origin_receipt), 2),
                                    **_resources(pipeline),
                                }
                                self._version += 1
                                self._notify_watchers()
                        if self._observation_sink is not None:
                            self._observation_sink(row, self._counters)
                        now_mono = time.monotonic()
                        if (
                            self.camera_id is not None
                            and self._session_history_sink is not None
                            and (became_streaming or now_mono - self._last_history_emit_mono >= 5.0)
                        ):
                            self._emit_session_history(emit_at_mono=now_mono)
                        last_published_timestamp = timestamp
                        if self._recorder is not None and not self._stop.is_set():
                            self._recorder.add(row, jpeg_bytes)
                        retries = 0
                finally:
                    capture.close()
                    total_seen += capture.frames_seen
                    total_skips += capture.sampling_skips
                    total_overwritten += capture.overwritten
                if self._stop.is_set():
                    return
                if self._reconnect.is_set():
                    continue
                if source.kind == "replay" and capture.frames_seen >= metadata["frame_count"]:
                    if settings.replay_loop:
                        continue
                    return
                if retries >= settings.retries:
                    raise RuntimeError("Capture interrupted.")
                retries += 1
                self._state_change("reconnecting", "Capture stopped or timed out.")
                self._stop.wait(min(4.0, 0.25 * 2**retries))
        finally:
            with self._lock:
                if prestarted_capture is None:
                    prestarted_capture = self._prestarted_capture
                self._prestarted_capture = None
            if prestarted_capture is not None:
                prestarted_capture.close()


def probe_runtime_resources(*, cuda_enabled: bool | None = None) -> dict[str, Any]:
    """Return actual host CPU/RAM and supported GPU/VRAM telemetry; unsupported fields stay None."""
    rss_mib = system_ram_used_mib = system_ram_total_mib = cpu_pct = None
    try:
        import psutil

        rss_mib = round(psutil.Process().memory_info().rss / 2**20, 2)
        vm = psutil.virtual_memory()
        system_ram_used_mib = round(vm.used / 2**20, 2)
        system_ram_total_mib = round(vm.total / 2**20, 2)
        cpu_pct = round(float(psutil.cpu_percent(interval=None)), 1)
    except (ImportError, OSError):
        pass

    gpu_supported = False
    vram_allocated_mib = vram_reserved_mib = vram_total_mib = gpu_utilization_pct = None
    try:
        import torch

        use_cuda = bool(torch.cuda.is_available()) if cuda_enabled is None else bool(cuda_enabled and torch.cuda.is_available())
        if use_cuda:
            gpu_supported = True
            vram_allocated_mib = round(float(torch.cuda.memory_allocated()) / 2**20, 2)
            vram_reserved_mib = round(float(torch.cuda.memory_reserved()) / 2**20, 2)
            vram_total_mib = round(float(torch.cuda.get_device_properties(0).total_memory) / 2**20, 2)
            try:
                gpu_utilization_pct = round(float(torch.cuda.utilization()), 1)
            except Exception:
                gpu_utilization_pct = None
    except Exception:
        pass

    return {
        "scope": "shared_process_and_system",
        "rss_mib": rss_mib,
        "process_rss_mib": rss_mib,
        "system_ram_used_mib": system_ram_used_mib,
        "system_ram_total_mib": system_ram_total_mib,
        "cpu_pct": cpu_pct,
        "system_cpu_pct": cpu_pct,
        "gpu_supported": gpu_supported,
        "vram_mib": vram_allocated_mib,
        "vram_allocated_mib": vram_allocated_mib,
        "process_vram_allocated_mib": vram_allocated_mib,
        "vram_reserved_mib": vram_reserved_mib,
        "process_vram_reserved_mib": vram_reserved_mib,
        "vram_total_mib": vram_total_mib,
        "gpu_utilization_pct": gpu_utilization_pct,
    }


def _resources(pipeline: Any) -> dict[str, Any]:
    cuda = str(pipeline._detector.device).startswith("cuda")
    info = probe_runtime_resources(cuda_enabled=cuda)
    return {
        "resource_scope": info["scope"],
        "rss_mib": info["rss_mib"],
        "process_rss_mib": info["process_rss_mib"],
        "cpu_pct": info["cpu_pct"],
        "system_cpu_pct": info["system_cpu_pct"],
        "vram_mib": info["vram_allocated_mib"],
        "process_vram_allocated_mib": info["process_vram_allocated_mib"],
        "vram_reserved_mib": info["vram_reserved_mib"],
        "process_vram_reserved_mib": info["process_vram_reserved_mib"],
        "gpu_utilization_pct": info["gpu_utilization_pct"],
    }
