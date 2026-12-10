"""Pipeline orchestration module for CrowdFlow DNA.

Wires all completed pipeline stages end-to-end:

    VideoIngestor → Yolov8Detector → ByteTracker
        → GraphBuilder → SequenceBuffer → InferenceRuntime (optional)
        → FrameAnnotator → TimelineBuilder

The pipeline is the single entry point for processing a video file.
All component logic remains in the respective modules; this module
contains only orchestration and data-routing code.

When ``model_path`` is provided, the pipeline runs in **inference mode**:
``SequenceBuffer`` accumulates ``WINDOW_SIZE`` per-frame graphs, then
``InferenceRuntime.predict()`` produces an ``InferenceResult`` which is
translated into a ``List[RiskPrediction]`` for the rendering layer.

When ``model_path`` is ``None``, the pipeline operates in **dummy mode**:
no risk predictions are generated and all bounding boxes are rendered in
neutral grey. This satisfies the Phase 7/8 Definition of Done.
"""

import logging
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np





from crowdflow_dna import config
from crowdflow_dna.detection.detector import BoundingBox, Yolov8Detector
from crowdflow_dna.errors import CrowdFlowError, ModelInferenceError
from crowdflow_dna.evaluation.perception import compute_iou_matrix
from crowdflow_dna.graph.graph_builder import GraphBuilder
from crowdflow_dna.inference import (
    InferenceExecutionError,
    InferenceResult,
    InferenceRuntime,
    SequenceBuffer,
)
from crowdflow_dna.inference.sequence_buffer import (
    _EDGE_FEATURE_DIM,
    _NODE_FEATURE_DIM,
)
from crowdflow_dna.ingestion.video_loader import VideoIngestor
from crowdflow_dna.ingestion.process_guard import ProcessWatchdog
from crowdflow_dna.rendering.timeline import TimelineBuilder, TimelineEntry
from crowdflow_dna.rendering.video_renderer import FrameAnnotator
from crowdflow_dna.schemas import (
    CalibrationStatus,
    ModelInfo,
    PredictionScope,
    PredictionStatus,
    RiskPrediction,
    TrackItem,
)
from crowdflow_dna.features.feature_extractor import CrowdFeatureExtractor
from crowdflow_dna.tools.temp_cleanup import register_output_file
from crowdflow_dna.tracking.tracker import BoTSORTTracker, ByteTracker, TwoStageByteTracker
from crowdflow_dna.calibration import CalibrationConfig, MetricCalibrator
from crowdflow_dna.measurement.engine import MeasurementEngine
from crowdflow_dna.measurement.region import PolygonRegion
from crowdflow_dna.indicators.engine import IndicatorEngine

_ORIG_BYTE_TRACKER = ByteTracker
_ORIG_FRAME_ANNOTATOR = FrameAnnotator


def _match_track_confidences(
    tracks: List[TrackItem], detections: List[BoundingBox],
) -> Dict[int, Optional[float]]:
    if not detections:
        return {int(track.track_id): None for track in tracks}

    detection_boxes = np.asarray(detections, dtype=np.float64)[:, :4]
    confidences: Dict[int, Optional[float]] = {}
    # Bound the temporary IoU arrays even when detections reach the configured cap.
    for offset in range(0, len(tracks), 32):
        chunk = tracks[offset:offset + 32]
        track_boxes = np.asarray([track.bbox for track in chunk], dtype=np.float64)
        overlaps = compute_iou_matrix(track_boxes, detection_boxes)
        # argmax preserves the first detection on ties, as in the scalar loop.
        for track, row in zip(chunk, overlaps):
            best = int(row.argmax())
            confidences[int(track.track_id)] = float(detections[best][4]) if row[best] > 0.0 else None
    return confidences

try:
    import torch
    from torch_geometric.data import Data
    _PYG_AVAILABLE = True
except ImportError:
    _PYG_AVAILABLE = False

def get_rss_mb() -> Optional[float]:
    """Return process RSS in MB on Linux, or None if unavailable."""
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except Exception:
        pass
    return None

logger = logging.getLogger(__name__)

# Canonical class index → risk label mapping (must match model training).
_CLASS_NAMES: List[str] = ["Safe", "Congesting", "Critical"]

# Sequence buffer window size (frames per inference call). See INTEGRATION_CONTRACT.md §6.
_WINDOW_SIZE: int = 10


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class PipelineResult:
    """Structured output of a single ``CrowdFlowPipeline.run()`` call.

    Attributes:
        annotated_frames: Ordered list of BGR frames with bounding boxes,
            track IDs, and risk labels drawn on them. One entry per
            sampled frame (sampled at ``config.FRAME_SAMPLE_RATE``).
        timeline: Per-frame risk accumulation, one :class:`TimelineEntry`
            per sampled frame. Consumed by the Gradio UI (Phase 8).
        metadata: Stream-level metadata dict produced by
            :class:`~crowdflow_dna.ingestion.video_loader.VideoIngestor`,
            containing keys ``fps``, ``width``, ``height``, ``frame_count``,
            ``duration_seconds``, and ``sample_rate``.
    """

    output_video_path: str = ""
    timeline: List[TimelineEntry] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        output_video_path: str = "",
        timeline: Optional[List[TimelineEntry]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        model_info: Optional[ModelInfo] = None,
        calibration: Optional[CalibrationStatus] = None,
        mot_predictions: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.output_video_path = output_video_path
        self.timeline = timeline if timeline is not None else []
        self.metadata = metadata if metadata is not None else {}
        self.model_info = model_info
        self.calibration = calibration
        self.mot_predictions: List[Dict[str, Any]] = (
            list(mot_predictions) if mot_predictions is not None else []
        )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class CrowdFlowPipeline:
    """End-to-end orchestrator for the CrowdFlow DNA vision pipeline.

    Connects all completed modules in sequence, routing data between
    stages according to the published interfaces defined in
    ``docs/INTEGRATION_CONTRACT.md``.

    **Inference mode**

    Pass ``model_path`` to load a TorchScript (``.pt``) or ONNX
    (``.onnx``) model exported by ``ModelExporter``. The pipeline will
    buffer ``WINDOW_SIZE`` consecutive frames of graph data and invoke
    ``InferenceRuntime.predict()`` once the buffer is full. Until the buffer
    warms up (first ``WINDOW_SIZE`` frames), frames are rendered without
    risk predictions.

    **Dummy mode**

    When ``model_path`` is ``None`` (the default), the pipeline operates
    in dummy mode: no risk predictions are generated and all bounding boxes
    are rendered in neutral grey.

    Example usage::

        pipeline = CrowdFlowPipeline(model_path="exports/deployment.pt")
        result = pipeline.run("crowd_video.mp4")
        # result.annotated_frames — list of BGR frames
        # result.timeline         — List[TimelineEntry]
        # result.metadata         — fps, width, height, …
    """

    _use_density_estimator: bool = False
    _density_estimator: Any = None
    _density_weights_path: Any = None
    _counting_mode: str = "discrete_tracking"

    def __init__(
        self,
        model_path: str | Path | None = None,
        model_version: Optional[str] = None,
        window_size: int = _WINDOW_SIZE,
        calibration_config: Optional[CalibrationConfig] = None,
        regions: Optional[List[PolygonRegion]] = None,
        use_two_stage_tracker: bool = False,
        use_density_estimator: bool = False,
        density_weights_path: Optional[str | Path] = None,
        counting_mode: str = "discrete_tracking",
        detector_model_path: Optional[str] = None,
        detector_imgsz: Optional[int] = None,
        detector_conf: Optional[float] = None,
        tracker_type: Optional[str] = None,
        visualization_mode: str = "track_id",
        show_boxes: bool = True,
        show_track_ids: bool = True,
        cancel_event: Optional[Event] = None,
        frame_observer: Callable[..., None] | None = None,
    ) -> None:
        """Initialise all pipeline components.

        Args:
            model_path: Path to a ``.pt``, ``.onnx``, or ``.joblib`` deployment model,
                or 'rules' for Fruin rule baseline. When ``None``, the pipeline
                runs in dummy mode with no risk predictions.
            model_version: Optional version string forwarded to
                ``InferenceRuntime.load_model()`` for provenance tracking.
            window_size: Number of consecutive frames per inference call.
                Must be ≥ 1. Defaults to ``_WINDOW_SIZE`` (10).
            calibration_config: Optional configuration for mapping pixel
                coordinates to metric ground-plane coordinates.
            regions: Optional list of monitoring regions.
            use_two_stage_tracker: Whether to use TwoStageByteTracker.
            use_density_estimator: Whether to enable CSRNet density estimation.
            density_weights_path: Optional path to CSRNet weights.
            counting_mode: Counting strategy ('discrete_tracking', 'standalone_density', or 'hybrid').
            cancel_event: Optional job cancellation signal checked between frames.
            frame_observer: Optional observer for synchronized provisional evidence.

        Raises:
            ModelNotFoundError: If ``model_path`` is provided but the file
                does not exist.
            UnsupportedModelFormatError: If the file extension is not
                ``.pt`` or ``.onnx``.
            InferenceExecutionError: If the model file is corrupt or
                incompatible.
        """
        self._ingestor = VideoIngestor()
        self._cancel_event = cancel_event
        self._frame_observer = frame_observer
        
        # Heavy components are deferred until run()
        self._detector: Optional[Yolov8Detector] = None
        self._tracker: Optional[ByteTracker] = None
        self._annotator: Optional[FrameAnnotator] = None
        self._timeline: Optional[TimelineBuilder] = None
        self._runtime: Optional[InferenceRuntime] = None
        self._seq_buffer: Optional[SequenceBuffer] = None
        self._measurement_engine: Optional[MeasurementEngine] = None
        self._indicator_engine: Optional[IndicatorEngine] = None

        self._model_path = model_path
        self._model_version = model_version
        self._window_size = window_size
        self._calibration_config = calibration_config or CalibrationConfig()
        self._regions = regions
        self._use_two_stage_tracker = bool(use_two_stage_tracker)
        self._counting_mode = counting_mode
        self._use_density_estimator = bool(
            use_density_estimator or (counting_mode in ("standalone_density", "hybrid"))
        )
        self._density_weights_path = Path(density_weights_path) if density_weights_path else None
        self._detector_model_path = detector_model_path
        self._detector_imgsz = detector_imgsz
        self._detector_conf = detector_conf
        self._tracker_type = tracker_type
        self._visualization_mode = visualization_mode
        self._show_boxes = bool(show_boxes)
        self._show_track_ids = bool(show_track_ids)
        self._density_estimator: Optional[Any] = None
        self._calibrator = MetricCalibrator(self._calibration_config)
        self._prev_metric_positions: Dict[int, Tuple[float, float]] = {}
        self._feature_extractor = CrowdFeatureExtractor(
            measurement_area_m2=self._calibrator.calibrated_area_m2 or 100.0
        )

    @staticmethod
    def _create_output_file() -> str:
        """Create a secure, unique temporary MP4 file in crowddna_outputs."""
        output_dir = Path(tempfile.gettempdir()) / "crowddna_outputs"
        output_dir.mkdir(parents=True, exist_ok=True)
        fd, output_path = tempfile.mkstemp(
            prefix=f"output_{os.getpid()}_",
            suffix=".mp4",
            dir=str(output_dir),
        )
        os.close(fd)
        return output_path

    def run(self, video_path: str) -> PipelineResult:
        """Process a video file end-to-end.

        Loads the video, runs detection and tracking on each sampled frame,
        optionally buffers graphs and runs the risk model, annotates frames,
        and accumulates a risk timeline.

        Args:
            video_path: Absolute or relative path to an MP4 or AVI file.

        Returns:
            A :class:`PipelineResult` containing annotated frames, the risk
            timeline, and stream metadata.

        Raises:
            InvalidVideoFormatError: If the video format is unsupported.
            UploadSizeExceededError: If the file exceeds size/duration limits.
            VideoCorruptionError: If the file cannot be opened or read.
            ModelInferenceError: If the runtime raises during inference.
            CrowdFlowError: For any other unexpected failure during processing.
        """
        logger.info("Starting video inference")

        started = time.perf_counter()
        fallback_reasons: list[str] = []
        cancel_event = getattr(self, "_cancel_event", None)
        if cancel_event is not None and cancel_event.is_set():
            raise CrowdFlowError("Video processing cancelled.")
        ingestion_timeout = float(getattr(config, "INGESTION_TIMEOUT_SECONDS", 120))
        deadline = time.monotonic() + ingestion_timeout

        # ----------------------------------------------------------------
        # Stage 1: Ingestion (Streaming Metadata & Iterator)
        # ----------------------------------------------------------------
        if cancel_event is None:
            frames_iterator, metadata = self._ingestor.load(video_path, deadline)
        else:
            frames_iterator, metadata = self._ingestor.load(video_path, deadline, cancel_event)
        
        input_fps = float(metadata.get("fps", 30.0))
        sample_rate = int(metadata.get("sample_rate", 5))
        self._dt = float(sample_rate) / input_fps if input_fps > 0 else 0.1

        logger.info(
            "Ingestion metadata ready: %.1f fps, %dx%d, dt: %.3fs",
            input_fps,
            metadata["width"],
            metadata["height"],
            self._dt,
        )

        thread_id = __import__('threading').get_ident()

        graph_builder, effective_fps = self._prepare_analysis(metadata, fallback_reasons)
        width, height = metadata["width"], metadata["height"]
        output_fps = max(1.0, effective_fps)

        # ----------------------------------------------------------------
        # Stage 3.5: Set up FFmpeg Output Encoder
        # ----------------------------------------------------------------
        if not shutil.which("ffmpeg"):
            raise CrowdFlowError("ffmpeg executable not found in PATH for encoding output.")
        if cancel_event is not None and cancel_event.is_set():
            raise CrowdFlowError("Video processing cancelled.")

        output_path = self._create_output_file()
        output_limit_bytes = 400 * 1024**2

        encoder_cmd = [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", str(output_fps),
            "-i", "-", # Stdin
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-fs", str(output_limit_bytes),
            str(output_path)
        ]
        
        encoder_stderr_file = tempfile.TemporaryFile()
        try:
            encoder_process = subprocess.Popen(
                encoder_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=encoder_stderr_file
            )
        except BaseException:
            encoder_stderr_file.close()
            Path(output_path).unlink(missing_ok=True)
            raise
        encoder_watchdog = ProcessWatchdog(encoder_process, deadline, cancel_event)

        frames_processed = 0
        mot_predictions: List[Dict[str, Any]] = []
        rss_before_first_frame = get_rss_mb()
        if rss_before_first_frame is not None:
            logger.info("[PIPELINE_MEM] RSS before first frame processing: %.2f MB", rss_before_first_frame)

        # ----------------------------------------------------------------
        # Stage 4: Per-frame Incremental Loop
        # ----------------------------------------------------------------
        completed = False
        frame_observer = getattr(self, "_frame_observer", None)
        try:
            for frame_index, frame in enumerate(frames_iterator):
                if cancel_event is not None and cancel_event.is_set():
                    raise CrowdFlowError("Video processing cancelled.")
                if time.monotonic() > deadline:
                    raise CrowdFlowError("Global deadline exceeded during pipeline processing.")

                src_zero_idx = frame_index * sample_rate
                src_one_idx = src_zero_idx + 1
                src_timestamp_s = (
                    round(float(src_zero_idx) / input_fps, 6)
                    if input_fps > 0.0
                    else float(frame_index)
                )

                annotated, predictions, count_m, reg_m, density_m, indicators, window_agg, frame_mot = self._process_frame(
                    frame_index,
                    frame,
                    graph_builder,
                    width,
                    height,
                    source_frame_index=src_one_idx,
                    timestamp_s=src_timestamp_s,
                )
                mot_predictions.extend(frame_mot)
                
                # Write directly to encoder stdin
                if encoder_process.stdin:
                    try:
                        encoder_process.stdin.write(memoryview(np.ascontiguousarray(annotated)).cast("B"))
                    except BrokenPipeError:
                        raise CrowdFlowError("Encoder process closed before the frame was written.") from None

                if predictions:
                    status = (
                        predictions[0].status.value
                        if hasattr(predictions[0].status, "value")
                        else str(predictions[0].status)
                    )
                    scope = (
                        predictions[0].scope.value
                        if hasattr(predictions[0].scope, "value")
                        else str(predictions[0].scope)
                    )
                else:
                    status = (
                        PredictionStatus.INSUFFICIENT_DATA.value
                        if self._runtime is not None
                        else PredictionStatus.UNAVAILABLE.value
                    )
                    scope = PredictionScope.SCENE.value

                ped_count = count_m.raw_detection_count if count_m else None
                active_trk = count_m.active_track_count if count_m else None
                unique_ids = count_m.unique_ids_to_date if count_m else None
                coverage_proxy = getattr(density_m, "global_bbox_coverage", None) if density_m else None
                density_mode_str = density_m.mode.value if density_m else ("PHYSICAL" if self._calibration_config.enabled else "IMAGE_PROXY")

                reg_list = list(reg_m.values()) if reg_m else []
                ind_list = list(indicators) if indicators else []

                density_val = density_m.physical_density_m2 if (density_m and density_m.physical_density_m2 is not None) else (predictions[0].estimated_density if predictions else None)
                mean_speed_val = predictions[0].mean_speed if predictions else None

                self._timeline.record(
                    frame_index,
                    predictions,
                    status=status,
                    scope=scope,
                    density_ped_m2=density_val,
                    mean_speed_mps=mean_speed_val,
                    pedestrian_count=ped_count,
                    active_tracks=active_trk,
                    unique_identities=unique_ids,
                    bbox_coverage_proxy=coverage_proxy,
                    flow_order_param=window_agg.mean_flow_order_param if window_agg else None,
                    stagnant_ratio=window_agg.mean_stagnant_ratio if window_agg else None,
                    counterflow_ratio=window_agg.mean_counterflow_ratio if window_agg else None,
                    density_mode=density_mode_str,
                    region_measurements=reg_list,
                    indicators=ind_list,
                    density_assisted_count=getattr(count_m, "density_assisted_count", None),
                    density_map_count=getattr(count_m, "density_map_count", None),
                    estimation_method=getattr(count_m, "estimation_method", "DISCRETE_TRACK"),
                    source_frame_index=src_one_idx,
                    timestamp_s=src_timestamp_s,
                )
                frames_processed += 1
                if frame_observer is not None:
                    frame_observer(frame, src_one_idx, src_timestamp_s, sample_rate, input_fps,
                                   ped_count, active_trk, frame_mot, ind_list)

                # Clean up memory explicitly before next iteration
                del frame
                del annotated
                
                if frames_processed == 1:
                    rss_after_first_frame = get_rss_mb()
                    if rss_after_first_frame is not None:
                        logger.info("[PIPELINE_MEM] RSS after first frame processing: %.2f MB", rss_after_first_frame)

            if cancel_event is not None and cancel_event.is_set():
                raise CrowdFlowError("Video processing cancelled.")
            completed = True
        except CrowdFlowError as exc:
            logger.error("pipeline_failed frame=%d type=%s", frames_processed, type(exc).__name__)
            raise

        except Exception as exc:
            logger.error("pipeline_failed frame=%d type=%s", frames_processed, type(exc).__name__)
            raise CrowdFlowError(f"Unexpected error on frame {frames_processed}: {exc}") from exc
            
        finally:
            # ----------------------------------------------------------------
            # Stage 5: Teardown Encoder Process
            # ----------------------------------------------------------------
            try:
                close_frames = getattr(frames_iterator, "close", None)
                if close_frames is not None:
                    close_frames()
                if not completed and encoder_process.poll() is None:
                    encoder_process.terminate()
                if encoder_process.stdin:
                    try:
                        encoder_process.stdin.close()
                    except BrokenPipeError as exc:
                        if completed:
                            raise CrowdFlowError("Encoder pipe closed while finalizing the video.") from exc
                encoder_process.wait(timeout=max(1.0, deadline - time.monotonic()) if completed else 1.0)
            except subprocess.TimeoutExpired:
                logger.error("FFmpeg encoder timed out. Killing process.")
                encoder_process.kill()
                encoder_process.wait()
                if completed:
                    completed = False
                    raise CrowdFlowError("Encoder timed out finalizing the video.")
            except Exception:
                if encoder_process.poll() is None:
                    encoder_process.kill()
                    encoder_process.wait()
                if completed:
                    completed = False
                    raise
                logger.exception("Failed to clean up the interrupted pipeline.")
            finally:
                encoder_watchdog.close()
                encoder_stderr_file.close()
                if not completed:
                    Path(output_path).unlink(missing_ok=True)

            if completed and isinstance(encoder_process.returncode, int) and encoder_process.returncode != 0:
                if os.path.exists(output_path):
                    os.remove(output_path)
                raise CrowdFlowError(f"FFmpeg encoder failed with exit code {encoder_process.returncode}")

        if os.path.isfile(output_path) and os.path.getsize(output_path) >= output_limit_bytes:
            Path(output_path).unlink(missing_ok=True)
            raise CrowdFlowError("Annotated video exceeds the output storage limit.")

        if frames_processed == 0:
            logger.warning("[Thread %s] No frames processed from iterator.", thread_id)
            if os.path.exists(output_path):
                os.remove(output_path)
            return PipelineResult(metadata=metadata, output_video_path="")

        # Augment metadata with runtime and perception provenance
        metadata["effective_fps"] = round(effective_fps, 4)
        metadata["analyzed_frames"] = frames_processed
        metadata["detector_model"] = Path(str(getattr(self._detector, "model_path", "yolov8s.pt"))).name
        metadata["detector_imgsz"] = getattr(self._detector, "imgsz", None)
        metadata["detector_conf"] = getattr(self._detector, "_confidence_threshold", None)
        metadata["tracker_type"] = type(self._tracker).__name__
        elapsed = time.perf_counter() - started
        detector_device = getattr(self._detector, "device", None)
        density_device = getattr(self._density_estimator, "safe_device", None)
        metadata["performance"] = {
            "detector_backend": "pytorch",
            "detector_precision": "fp16" if getattr(self._detector, "half", False) else "fp32",
            "detector_device": detector_device if isinstance(detector_device, str) else None,
            "detector_batch_size": 1,
            "density_device": str(density_device) if density_device is not None else None,
            "density_precision": (
                "fp16_autocast_fp32_sum" if getattr(self._density_estimator, "mixed_precision", False)
                else "fp32" if density_device is not None else None
            ),
            "encoder": "libx264",
            "sampling_interval": sample_rate,
            "processing_seconds": round(elapsed, 4),
            "analyzed_fps": round(frames_processed / elapsed, 4),
            "source_realtime_factor": round(float(metadata.get("duration_seconds", frames_processed / effective_fps)) / elapsed, 4),
            "fallback_reasons": fallback_reasons,
        }
        if self._runtime is not None:
            metadata["backend"] = self._runtime.backend_name
            metadata["model_format"] = self._runtime.model_format
            metadata["model_version"] = self._runtime.model_version

        # Register the output file in the cleanup manifest
        output_path_str = str(output_path)
        try:
            register_output_file(output_path_str)
        except Exception as exc:
            logger.warning("Failed to register output file %s: %s", output_path_str, exc)

        # Build model_info and calibration status
        model_info = None
        if self._runtime is not None:
            backend_name = self._runtime.backend_name
            if backend_name == "FruinRuleBaseline":
                tier = 1
            elif backend_name in ("RandomForest", "HistGradientBoosting", "ConventionalML"):
                tier = 2
            else:
                tier = 3
            model_info = ModelInfo(
                name=backend_name,
                version=self._model_version or getattr(self._runtime, "model_version", "1.0.0") or "1.0.0",
                tier=tier,
                backend=backend_name,
                is_calibrated=bool(self._calibration_config.enabled),
            )

        calibration_status = CalibrationStatus(
            is_calibrated=bool(self._calibration_config.enabled),
            calibrated_area_m2=self._calibrator.calibrated_area_m2 if self._calibration_config.enabled else None,
            reprojection_error_m=self._calibrator.reprojection_error_m if self._calibration_config.enabled else None,
            calibration_method=getattr(self._calibrator, "calibration_method", "uncalibrated") if self._calibration_config.enabled else "uncalibrated",
        )

        result = PipelineResult(
            output_video_path=output_path_str,
            timeline=self._timeline.get_timeline(),
            metadata=metadata,
            model_info=model_info,
            calibration=calibration_status,
            mot_predictions=mot_predictions,
        )
        logger.info("[Thread %s] Exiting CrowdFlowPipeline.run() successfully", thread_id)
        return result

    def _prepare_analysis(
        self, metadata: Dict[str, Any], fallback_reasons: list[str], *, live: bool = False,
    ) -> tuple[GraphBuilder, float]:
        """Initialize shared inference models and reset observation state."""
        input_fps = float(metadata.get("fps", 30.0))
        sample_rate = int(metadata.get("sample_rate", 5))
        # ----------------------------------------------------------------
        # Stage 1.5: Deferred Initialization of Heavy Models
        # ----------------------------------------------------------------
        rss_before_init = get_rss_mb()
        if rss_before_init is not None:
            logger.info("[PIPELINE_MEM] RSS before heavy model init: %.2f MB", rss_before_init)

        if self._detector is None:
            logger.info("Initialising heavy pipeline components (Detector, Tracker, Models)...")
            raw_det_model = self._detector_model_path or getattr(
                config, "DETECTOR_MODEL_PATH", "yolov8n.pt"
            )
            repo_root = Path(__file__).resolve().parent.parent
            det_candidate = Path(raw_det_model)
            det_model = (
                str(repo_root / raw_det_model)
                if (not det_candidate.is_absolute() and not det_candidate.exists() and (repo_root / raw_det_model).is_file())
                else str(raw_det_model)
            )
            det_conf = (
                self._detector_conf
                if self._detector_conf is not None
                else float(config.CONFIDENCE_THRESHOLD)
            )
            det_iou = float(getattr(config, "NMS_IOU_THRESHOLD", 0.65))
            det_max_det = int(getattr(config, "DETECTOR_MAX_DET", 1000))
            try:
                self._detector = Yolov8Detector(
                    model_path=det_model,
                    conf_threshold=det_conf,
                    imgsz=self._detector_imgsz,
                    iou_threshold=det_iou,
                    max_det=det_max_det,
                )
            except ModelInferenceError:
                raw_fallback = getattr(config, "DETECTOR_FALLBACK_MODEL_PATH", "yolov8n.pt")
                fb_candidate = Path(raw_fallback)
                fallback_model = (
                    str(repo_root / raw_fallback)
                    if (not fb_candidate.is_absolute() and not fb_candidate.exists() and (repo_root / raw_fallback).is_file())
                    else str(raw_fallback)
                )
                if det_model != fallback_model:
                    logger.warning(
                        "Failed to load detector '%s'; falling back cleanly to '%s'.",
                        det_model,
                        fallback_model,
                    )
                    self._detector = Yolov8Detector(
                        model_path=fallback_model,
                        conf_threshold=det_conf,
                        imgsz=self._detector_imgsz,
                        iou_threshold=det_iou,
                        max_det=det_max_det,
                    )
                    fallback_reasons.append(f"Detector checkpoint {Path(det_model).name} failed to load")
                else:
                    raise

        effective_fps_for_tracker = max(
            1, int(round(input_fps / max(1, sample_rate)))
        )
        if self._tracker is None:
            requested_tracker = (
                self._tracker_type
                or ("two_stage_bytetrack" if getattr(self, "_use_two_stage_tracker", False) else getattr(config, "TRACKER_TYPE", "botsort"))
            ).lower()
            if ByteTracker is not _ORIG_BYTE_TRACKER:
                self._tracker = ByteTracker()
            elif requested_tracker == "botsort":
                self._tracker = BoTSORTTracker(
                    track_high_thresh=float(getattr(config, "TRACKER_HIGH_THRESH", 0.16)),
                    track_low_thresh=float(getattr(config, "TRACKER_LOW_THRESH", 0.10)),
                    new_track_thresh=float(getattr(config, "TRACKER_NEW_THRESH", 0.14)),
                    track_buffer=int(getattr(config, "TRACKER_BUFFER", 45)),
                    match_thresh=float(getattr(config, "TRACKER_MATCH_THRESH", 0.88)),
                    frame_rate=effective_fps_for_tracker,
                    fuse_score=bool(getattr(config, "TRACKER_FUSE_SCORE", False)),
                )
            elif requested_tracker == "two_stage_bytetrack" or getattr(self, "_use_two_stage_tracker", False):
                self._tracker = TwoStageByteTracker(
                    track_high_thresh=float(getattr(config, "TRACKER_HIGH_THRESH", 0.16)),
                    track_low_thresh=float(getattr(config, "TRACKER_LOW_THRESH", 0.10)),
                    new_track_thresh=float(getattr(config, "TRACKER_NEW_THRESH", 0.14)),
                    track_buffer=int(getattr(config, "TRACKER_BUFFER", 45)),
                    match_thresh=float(getattr(config, "TRACKER_MATCH_THRESH", 0.88)),
                    frame_rate=effective_fps_for_tracker,
                    occlusion_grace_frames=0,
                    frame_bounds=(int(metadata["width"]), int(metadata["height"])),
                )
            else:
                self._tracker = ByteTracker()
        elif isinstance(self._tracker, BoTSORTTracker):
            self._tracker.frame_rate = effective_fps_for_tracker
            self._tracker.reset()
        if self._annotator is None:
            self._annotator = FrameAnnotator(
                visualization_mode=getattr(self, "_visualization_mode", "track_id"),
                show_boxes=getattr(self, "_show_boxes", True),
                show_track_ids=getattr(self, "_show_track_ids", True),
            )
        if self._timeline is None:
            self._timeline = TimelineBuilder()

        if getattr(self, "_use_density_estimator", False) and getattr(self, "_density_estimator", None) is None:
            from crowdflow_dna.density.csrnet import CSRNetDensityEstimator
            default_weights = Path(__file__).resolve().parent.parent / "models" / "density" / "csrnet_shanghaitech.pth"
            w_path = getattr(self, "_density_weights_path", None) or default_weights
            self._density_estimator = CSRNetDensityEstimator(
                weights_path=w_path,
                target_resolution=(1280, 720),
                prefer_mixed_precision=True,
            )
            if not self._density_estimator.is_ready:
                if getattr(self, "_counting_mode", "discrete_tracking") in ("standalone_density", "hybrid"):
                    raise ModelInferenceError(
                        f"Requested counting mode '{self._counting_mode}' requires a ready density model, "
                        f"but initialization failed: {self._density_estimator.error_reason}"
                    )
                logger.warning(
                    "Density estimator requested but unready: %s. Falling back to discrete tracking.",
                    self._density_estimator.error_reason,
                )

        if self._model_path is not None and self._runtime is None:
            self._runtime = InferenceRuntime()
            self._runtime.load_model(self._model_path, version=self._model_version)
            self._seq_buffer = SequenceBuffer(window_size=self._window_size)
            logger.info(
                "CrowdFlowPipeline initialised in inference mode: %s (window=%d)",
                self._model_path,
                self._window_size,
            )
        elif self._model_path is None and self._runtime is None:
            logger.info("CrowdFlowPipeline initialised in dummy mode (no model).")

        rss_after_init = get_rss_mb()
        if rss_after_init is not None:
            logger.info("[PIPELINE_MEM] RSS after heavy model init: %.2f MB", rss_after_init)
            if rss_before_init is not None:
                logger.info("[PIPELINE_MEM] Model init memory cost: %.2f MB", rss_after_init - rss_before_init)

        # ----------------------------------------------------------------
        # Stage 2: Build GraphBuilder with normalised proximity radius
        # ----------------------------------------------------------------
        width: int = metadata["width"]
        height: int = metadata["height"]
        min_dim = min(width, height)

        raw_radius = float(config.PROXIMITY_RADIUS)
        if self._calibration_config.enabled:
            # Metric space expects the physical 2.0m radius from training
            final_radius = 2.0
            logger.info("Calibration enabled: using metric PROXIMITY_RADIUS=%.1f m", final_radius)
        else:
            norm_radius = raw_radius / min_dim if min_dim > 0 else 1.0
            if norm_radius > 1.0:
                logger.warning(
                    "Normalised proximity radius %.4f > 1.0 (frame %dx%d, "
                    "PROXIMITY_RADIUS=%.1f). Clamping to 1.0.",
                    norm_radius,
                    width,
                    height,
                    raw_radius,
                )
                norm_radius = 1.0
            final_radius = norm_radius

        graph_builder = GraphBuilder(proximity_radius=final_radius)

        # ----------------------------------------------------------------
        # Stage 3: Reset stateful components for this run
        # ----------------------------------------------------------------
        self._timeline.reset()
        if self._seq_buffer is not None:
            self._seq_buffer.reset()

        # Calculate exact effective FPS based on source FPS and sample rate
        input_fps = float(metadata.get("fps", 30.0))
        sample_rate = max(1, int(metadata.get("sample_rate", 1)))
        effective_fps = input_fps / float(sample_rate) if input_fps > 0 else 1.0
        self._dt = 1.0 / effective_fps if effective_fps > 0 else 0.1

        # Initialize or reset unified measurement and indicator engines
        matrix_attribute = "H" if live else "homography"
        homography = getattr(self._calibrator, matrix_attribute, None) if self._calibration_config.enabled else None
        calibrated_area_m2 = self._calibrator.calibrated_area_m2 if self._calibration_config.enabled else None
        calib_prov = getattr(self._calibrator, "calibration_method", "uncalibrated") if self._calibration_config.enabled else "uncalibrated"

        active_regions = getattr(self, "_regions", None) or [
            PolygonRegion(
                region_id="global_scene",
                name="Full Scene ROI",
                polygon_points=[
                    (0.0, 0.0),
                    (float(width), 0.0),
                    (float(width), float(height)),
                    (0.0, float(height)),
                ],
            )
        ]
        self._measurement_engine = MeasurementEngine(
            fps=max(0.1, effective_fps),
            image_width=width,
            image_height=height,
            regions=active_regions,
            calibrated_homography=homography,
            calibrated_area_m2=calibrated_area_m2,
            calibration_provenance=calib_prov,
        )
        self._indicator_engine = IndicatorEngine()
        if live:
            self._live_previous_ids: set[int] = set()
            self._live_nominal_dt = self._dt
            self._live_variable_cadence = False

        return graph_builder, effective_fps

    def _process_frame(
        self,
        frame_index: int,
        frame: np.ndarray,
        graph_builder: GraphBuilder,
        width: int,
        height: int,
        source_frame_index: Optional[int] = None,
        timestamp_s: Optional[float] = None,
        observation_interval_s: Optional[float] = None,
        annotate: bool = True,
    ) -> tuple:
        """Process a single frame through detection, tracking, measurement, indicators, graph, and rendering.

        Args:
            frame_index: Zero-based index of this frame in the sampled sequence.
            frame: BGR NumPy array from the ingestion stage.
            graph_builder: Pre-initialised GraphBuilder for this video.
            width: Frame width in pixels (used for centroid normalisation).
            height: Frame height in pixels (used for centroid normalisation).
            source_frame_index: Optional 1-based frame index in the source stream.
            timestamp_s: Optional exact source presentation timestamp in seconds.
            observation_interval_s: Actual elapsed seconds between live observations.
            annotate: Whether to draw overlays into the returned image.

        Returns:
            Tuple of (annotated_frame, predictions, count_m, reg_m, density_m, indicators, window_agg, frame_mot).
        """
        variable_interval = None
        if observation_interval_s is not None:
            self._dt = observation_interval_s
            # A regular live epoch reproduces M7, including the fixed-size window.
            # Once cadence diverges, use elapsed-time safeguards until epoch reset.
            nominal_dt = getattr(self, "_live_nominal_dt", 0.0)
            self._live_variable_cadence = getattr(self, "_live_variable_cadence", False) or not math.isclose(
                observation_interval_s, nominal_dt, abs_tol=1e-6,
            )
            if self._live_variable_cadence:
                variable_interval = observation_interval_s

        # Stage 4a — Detection
        detections = self._detector.detect(frame)
        if detections is None:
            logger.warning("Frame %d: Detector returned None (detector failure)", frame_index)
            err_preds = [
                RiskPrediction(
                    region_id=0,
                    label="DETECTOR_ERROR",
                    confidence=0.0,
                    status=PredictionStatus.DETECTOR_ERROR,
                    scope=PredictionScope.SCENE,
                    estimated_density=None,
                    mean_speed=None,
                )
            ]
            return frame.copy(), err_preds, None, {}, None, [], None, []

        # Stage 4b — Tracking
        if isinstance(self._tracker, BoTSORTTracker):
            tracks: List[TrackItem] = self._tracker.update(detections, img=frame)
        else:
            tracks = self._tracker.update(detections)

        src_frame_num = source_frame_index if source_frame_index is not None else (frame_index + 1)
        frame_mot: List[Dict[str, Any]] = []
        track_confidences = _match_track_confidences(tracks, detections)
        for trk in tracks:
            tx1, ty1, tx2, ty2 = trk.bbox
            det_conf = track_confidences[int(trk.track_id)]
            frame_mot.append(
                {
                    "frame": int(src_frame_num),
                    "track_id": int(trk.track_id),
                    "x": round(float(tx1), 2),
                    "y": round(float(ty1), 2),
                    "w": round(max(0.0, float(tx2 - tx1)), 2),
                    "h": round(max(0.0, float(ty2 - ty1)), 2),
                    "conf": round(det_conf if det_conf is not None else 0.0, 4),
                }
            )

        # Stage 4b.5 — Optional density estimation
        density_map_count: Optional[float] = None
        if (
            getattr(self, "_use_density_estimator", False)
            and getattr(self, "_density_estimator", None) is not None
            and getattr(self._density_estimator, "is_ready", False)
        ):
            density_res = self._density_estimator.estimate(frame)
            if density_res.status == "READY":
                density_map_count = density_res.estimated_count

        # Stage 4c — Measurements (Milestone M3.4) & Indicators (Milestone M3.5)
        count_m = None
        reg_m = {}
        density_m = None
        crossing_events = []
        window_agg = None
        indicators = []

        if self._measurement_engine is not None:
            t_s = (
                float(timestamp_s)
                if timestamp_s is not None
                else float(frame_index / self._measurement_engine.fps)
            )
            vel_valid_ids = (
                {
                    int(t.track_id)
                    for t in tracks
                    if self._tracker.has_motion_history(t.track_id)
                }
                if hasattr(self._tracker, "has_motion_history")
                else None
            )
            if observation_interval_s is not None:
                current_ids = {int(track.track_id) for track in tracks}
                previous_ids = getattr(self, "_live_previous_ids", set())
                if variable_interval is not None:
                    vel_valid_ids = (vel_valid_ids if vel_valid_ids is not None else current_ids) & previous_ids
                self._live_previous_ids = current_ids
            count_m, reg_m, density_m, crossing_events, window_agg = self._measurement_engine.process_frame(
                frame_index=frame_index,
                detections=detections,
                tracks=tracks,
                timestamp_s=t_s,
                density_map_count=density_map_count,
                counting_mode=getattr(self, "_counting_mode", "discrete_tracking"),
                velocity_valid_track_ids=vel_valid_ids,
                **({"observation_interval_s": variable_interval} if variable_interval is not None else {}),
            )
            if observation_interval_s is not None and isinstance(self._tracker, BoTSORTTracker):
                retained = self._tracker.prune_live_history()
                self._measurement_engine.counter.prune_live_history(retained)
                self._measurement_engine.region_manager.prune_live_history(retained)

        if self._indicator_engine is not None:
            indicators = self._indicator_engine.evaluate_frame(
                frame_count=count_m,
                region_measurements=reg_m,
                density_measurement=density_m,
                window_aggregate=window_agg,
            )

        # Stage 4d — Graph construction + buffering + inference
        predictions: List[RiskPrediction] = []

        if self._runtime is not None and self._seq_buffer is not None:
            predictions = self._run_inference(
                frame_index, tracks, graph_builder, width, height
            )

        # Stage 4e — Annotation
        if annotate and isinstance(self._annotator, _ORIG_FRAME_ANNOTATOR):
            region_polys = {
                r.region_id: [tuple(pt) for pt in r.points.tolist()]
                for r in (getattr(self, "_regions", None) or [])
            }
            self._annotator.set_frame_context(
                track_confidences=track_confidences,
                indicators=indicators,
                region_measurements=reg_m,
                region_polygons=region_polys,
            )
        annotated = self._annotator.annotate(frame, tracks, predictions) if annotate else frame

        logger.debug(
            "Frame %d: %d detection(s), %d track(s), %d prediction(s), %d indicator(s)",
            frame_index,
            len(detections),
            len(tracks),
            len(predictions),
            len(indicators),
        )
        return annotated, predictions, count_m, reg_m, density_m, indicators, window_agg, frame_mot

    def _run_inference(
        self,
        frame_index: int,
        tracks: List[TrackItem],
        graph_builder: GraphBuilder,
        width: int,
        height: int,
    ) -> List[RiskPrediction]:
        """Build a per-frame graph, push it into the buffer, and run inference.

        Args:
            frame_index: Zero-based frame index for logging.
            tracks: Active tracks for this frame.
            graph_builder: Pre-initialised GraphBuilder.
            width: Frame width in pixels.
            height: Frame height in pixels.

        Returns:
            List of ``RiskPrediction`` objects. Empty during warm-up or on
            inference failure.

        Raises:
            ModelInferenceError: If the runtime raises a non-recoverable error.
        """
        assert self._runtime is not None  # guarded by caller
        assert self._seq_buffer is not None

        # Build per-frame graph (empty graph when no tracks)
        try:
            if tracks:
                positions, velocities = self._extract_arrays(tracks, width, height)
                graph = graph_builder.build(positions, velocities)
            else:
                if not _PYG_AVAILABLE:
                    raise ImportError("torch_geometric not available")
                # Insert a zero-node placeholder graph (contract §6.4)
                graph = Data(
                    x=torch.zeros((0, _NODE_FEATURE_DIM), dtype=torch.float32),
                    edge_index=torch.zeros((2, 0), dtype=torch.long),
                    edge_attr=torch.zeros((0, _EDGE_FEATURE_DIM), dtype=torch.float32),
                    num_nodes=0,
                )
        except ImportError:
            logger.warning(
                "torch_geometric not available; skipping graph/inference on frame %d.",
                frame_index,
            )
            return []
        except Exception as exc:
            raise CrowdFlowError(
                f"Graph construction failed on frame {frame_index}: {exc}"
            ) from exc

        # Push graph into sliding-window buffer
        self._seq_buffer.push(graph)

        # During warm-up, not enough frames have accumulated yet
        if not self._seq_buffer.is_ready:
            logger.debug(
                "Frame %d: buffer warming up (%d/%d frames).",
                frame_index,
                self._seq_buffer.current_size,
                self._seq_buffer.window_size,
            )
            return []

        # Assemble flat-tensor batch from the window
        tensor_batch = self._seq_buffer.assemble()

        # Invoke InferenceRuntime with calibration context
        try:
            result = self._runtime.predict(
                tensor_batch.x,
                tensor_batch.edge_index,
                tensor_batch.edge_attr,
                tensor_batch.batch,
                tensor_batch.seq_lengths,
                is_metric_calibrated=self._calibration_config.enabled,
            )
        except InferenceExecutionError as exc:
            raise ModelInferenceError(
                f"InferenceRuntime failed on frame {frame_index}: {exc}"
            ) from exc

        # Extract macro features for physical metric tracking (density, speed)
        est_density = None
        mean_spd = None
        try:
            macro_features = self._seq_buffer.extract_macro_features(
                extractor=self._feature_extractor,
                is_metric_calibrated=self._calibration_config.enabled,
            )
            if self._calibration_config.enabled:
                est_density = float(macro_features.estimated_density_m2)
                mean_spd = float(macro_features.mean_speed)
        except Exception as exc:
            logger.debug("Could not extract macro features on frame %d: %s", frame_index, exc)

        if not tracks:
            status = PredictionStatus.EMPTY_SCENE
        elif not self._calibration_config.enabled:
            status = PredictionStatus.CALIBRATION_REQUIRED
        else:
            status = getattr(result, "status", PredictionStatus.AVAILABLE)

        # Translate InferenceResult -> RiskPrediction (contract §7)
        return self._result_to_predictions(
            result,
            tracks,
            estimated_density=est_density,
            mean_speed=mean_spd,
            status=status,
        )

    @staticmethod
    def _result_to_predictions(
        result: InferenceResult,
        tracks: List[TrackItem],
        estimated_density: float | None = None,
        mean_speed: float | None = None,
        status: PredictionStatus = PredictionStatus.AVAILABLE,
    ) -> List[RiskPrediction]:
        """Translate an ``InferenceResult`` into scene-level ``RiskPrediction`` objects.

        The model produces a single macroscopic scene-level classification.
        A prediction with scope=SCENE is emitted as a single macroscopic
        scene prediction rather than broadcasting duplicate entries per track.

        Args:
            result: An ``InferenceResult`` returned by ``InferenceRuntime``.
            tracks: Active tracks for this frame.
            estimated_density: Continuous physical density (ped/m^2) or None.
            mean_speed: Continuous mean flow speed (m/s) or None.
            status: PredictionStatus indicator.

        Returns:
            List with a single scene-level RiskPrediction.
        """
        if not (0 <= result.predicted_class < len(_CLASS_NAMES)):
            raise ModelInferenceError(
                f"Model returned invalid predicted_class index: {result.predicted_class}"
            )

        if status == PredictionStatus.CALIBRATION_REQUIRED:
            return [
                RiskPrediction(
                    region_id=0,
                    label="CALIBRATION_REQUIRED",
                    confidence=0.0,
                    status=PredictionStatus.CALIBRATION_REQUIRED,
                    scope=PredictionScope.SCENE,
                    estimated_density=None,
                    mean_speed=None,
                )
            ]

        # If there are no tracks in a calibrated observed frame, report Safe with confidence 1.0 and 0.0 density
        if not tracks:
            return [
                RiskPrediction(
                    region_id=0,
                    label="Safe",
                    confidence=1.0,
                    status=status,
                    scope=PredictionScope.SCENE,
                    estimated_density=0.0 if estimated_density is not None else None,
                    mean_speed=0.0 if mean_speed is not None else None,
                )
            ]

        label = _CLASS_NAMES[result.predicted_class]
        confidence = result.confidence

        return [
            RiskPrediction(
                region_id=0,
                label=label,
                confidence=confidence,
                status=status,
                scope=PredictionScope.SCENE,
                estimated_density=estimated_density,
                mean_speed=mean_speed,
            )
        ]

    def _extract_arrays(
        self,
        tracks: List[TrackItem],
        width: int,
        height: int,
    ) -> tuple:
        """Convert TrackItem centroids and velocities to GraphBuilder arrays.

        Args:
            tracks: Non-empty list of TrackItem objects for a single frame.
            width: Frame width in pixels.
            height: Frame height in pixels.

        Returns:
            Tuple ``(positions, velocities)`` where both are ``np.ndarray``
            of shape ``(N, 2)`` and dtype ``float32``.
        """
        if not self._calibration_config.enabled:
            # Fall back to original pixel-space (normalized) behaviour
            positions = np.array(
                [[t.centroid[0] / width, t.centroid[1] / height] for t in tracks],
                dtype=np.float32,
            )
            velocities = np.array(
                [[t.velocity[0], t.velocity[1]] for t in tracks],
                dtype=np.float32,
            )
            return positions, velocities
            
        # Metric Calibration Path
        # 1. Use bottom-center for ground plane projection
        bottom_centers = np.array([
            [(t.bbox[0] + t.bbox[2]) / 2.0, t.bbox[3]] for t in tracks
        ], dtype=np.float32)
        
        # 2. Transform to metric space
        metric_positions = self._calibrator.transform_positions(bottom_centers)
        
        # 3. Compute metric velocities
        metric_velocities = []
        new_prev_positions = {}
        
        for i, t in enumerate(tracks):
            curr_pos = (metric_positions[i, 0], metric_positions[i, 1])
            new_prev_positions[t.track_id] = curr_pos
            
            if t.track_id in self._prev_metric_positions:
                prev_pos = self._prev_metric_positions[t.track_id]
                vx = (curr_pos[0] - prev_pos[0]) / self._dt
                vy = (curr_pos[1] - prev_pos[1]) / self._dt
            else:
                vx, vy = 0.0, 0.0
                
            metric_velocities.append([vx, vy])
            
        self._prev_metric_positions = new_prev_positions
        
        return metric_positions, np.array(metric_velocities, dtype=np.float32)
