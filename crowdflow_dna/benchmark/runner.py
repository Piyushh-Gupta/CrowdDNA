"""Reusable MOT benchmark runner for detection, tracking, and counting evaluation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from crowdflow_dna.benchmark.metrics import (
    CountingMetrics,
    PerFrameCountRecord,
    compute_counting_metrics,
    evaluate_with_trackeval,
    export_mot_predictions,
    write_counting_csv,
)
from crowdflow_dna.benchmark.mot_loader import (
    MOTSequenceData,
    SampledFrameMapping,
    build_sampled_frame_mappings,
    load_mot_sequence,
    validate_frame_alignment,
)
from crowdflow_dna.detection.detector import BoundingBox, Yolov8Detector
from crowdflow_dna.detection.sahi import SlicedYolov8Detector
from crowdflow_dna.evaluation.perception import (
    DetectionRecord,
    GroundTruthRecord,
    PerceptionEvaluator,
)
from crowdflow_dna.measurement.counter import PedestrianCounter
from crowdflow_dna.tracking.tracker import ByteTracker, TwoStageByteTracker

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkConfig:
    """Configuration for a reproducible MOT benchmark evaluation run."""

    sequence_dir: str
    model_path: str = "yolov8n.pt"
    imgsz: int = 640
    conf_threshold: float = 0.50
    nms_iou: float = 0.70
    max_det: int = 300
    sample_rate: int = 5
    max_frames: Optional[int] = None
    tracker_type: str = "iou_basic"  # "iou_basic", "two_stage_bytetrack", "botsort"
    tracker_params: Dict[str, Any] = field(default_factory=dict)
    counting_mode: str = "discrete_tracking"
    min_visibility: float = 0.0
    use_sahi: bool = False
    sahi_params: Dict[str, Any] = field(default_factory=dict)
    density_weights_path: Optional[str] = None
    density_target_resolution: Tuple[int, int] = (1280, 720)
    device: Optional[str] = None
    half: bool = False
    iou_eval_threshold: float = 0.50
    seed: int = 42
    output_dir: Optional[str] = None
    run_trackeval: bool = True


@dataclass
class BenchmarkResult:
    """Complete structured output from a MOT benchmark run."""

    sequence_id: str
    config: Dict[str, Any]
    environment: Dict[str, Any]
    runtime: Dict[str, Any]
    counting_tracker: CountingMetrics
    counting_raw_detector: CountingMetrics
    detection_raw: Dict[str, Any]
    detection_tracked: Dict[str, Any]
    tracking: Dict[str, Any]
    trackeval: Optional[Dict[str, Any]]
    unique_gt_identities: int
    unique_pred_identities: int
    per_frame_counts: List[PerFrameCountRecord]
    predictions_mot_path: Optional[str] = None


def _file_sha256(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _create_tracker(
    cfg: BenchmarkConfig,
    effective_fps: float,
    frame_bounds: Tuple[int, int],
) -> Any:
    """Instantiate configured tracker implementation."""
    params = dict(cfg.tracker_params)
    t_type = cfg.tracker_type.lower()

    if t_type == "iou_basic":
        return ByteTracker()
    if t_type == "two_stage_bytetrack":
        return TwoStageByteTracker(
            track_high_thresh=float(params.get("track_high_thresh", 0.30)),
            track_low_thresh=float(params.get("track_low_thresh", 0.10)),
            new_track_thresh=float(params.get("new_track_thresh", 0.30)),
            track_buffer=int(params.get("track_buffer", 30)),
            match_thresh=float(params.get("match_thresh", 0.80)),
            frame_rate=max(1, int(round(effective_fps))),
            occlusion_grace_frames=int(params.get("occlusion_grace_frames", 0)),
            frame_bounds=frame_bounds,
        )
    if t_type == "botsort":
        from types import SimpleNamespace
        from ultralytics.trackers.bot_sort import BOTSORT

        args = SimpleNamespace(
            track_high_thresh=float(params.get("track_high_thresh", 0.30)),
            track_low_thresh=float(params.get("track_low_thresh", 0.10)),
            new_track_thresh=float(params.get("new_track_thresh", 0.30)),
            track_buffer=int(params.get("track_buffer", 30)),
            match_thresh=float(params.get("match_thresh", 0.80)),
            proximity_thresh=float(params.get("proximity_thresh", 0.50)),
            appearance_thresh=float(params.get("appearance_thresh", 0.25)),
            with_reid=bool(params.get("with_reid", False)),
            gmc_method=str(params.get("gmc_method", params.get("cmc_method", "none"))),
            fuse_score=bool(params.get("fuse_score", True)),
        )
        return _UltralyticsTrackerAdapter(
            BOTSORT(args, frame_rate=max(1, int(round(effective_fps)))),
            frame_bounds=frame_bounds,
        )
    raise ValueError(f"Unsupported tracker_type '{cfg.tracker_type}'")


class _UltralyticsTrackerAdapter:
    """Thin adapter exposing Ultralytics BOTSORT with CrowdDNA ``update(detections)`` contract."""

    def __init__(self, tracker: Any, frame_bounds: Optional[Tuple[int, int]] = None) -> None:
        self._tracker = tracker
        self._frame_bounds = frame_bounds
        self._prev_centroids: Dict[int, Tuple[float, float]] = {}

    def update(self, detections: List[BoundingBox], img: Optional[np.ndarray] = None) -> List[Any]:
        from crowdflow_dna.schemas import TrackItem
        from crowdflow_dna.tracking.tracker import _DetResultsAdapter

        adapter = _DetResultsAdapter(detections)
        raw_tracks = self._tracker.update(adapter, img=img)
        items: List[TrackItem] = []
        for row in raw_tracks:
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            tid = int(row[4])
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            if tid in self._prev_centroids:
                px, py = self._prev_centroids[tid]
                vx, vy = cx - px, cy - py
            else:
                vx, vy = 0.0, 0.0
            self._prev_centroids[tid] = (cx, cy)
            items.append(
                TrackItem(
                    track_id=tid,
                    bbox=(x1, y1, x2, y2),
                    centroid=(cx, cy),
                    velocity=(vx, vy),
                )
            )
        return items


def _match_track_confidence(
    track_bbox: Tuple[float, float, float, float],
    raw_detections: List[BoundingBox],
) -> float:
    """Recover detection confidence most closely overlapping a track box."""
    if not raw_detections:
        return 0.5
    best_iou = 0.0
    best_conf = 0.5
    tx1, ty1, tx2, ty2 = track_bbox
    area_t = max(0.0, tx2 - tx1) * max(0.0, ty2 - ty1)
    for dx1, dy1, dx2, dy2, conf, _ in raw_detections:
        ix1 = max(tx1, dx1)
        iy1 = max(ty1, dy1)
        ix2 = min(tx2, dx2)
        iy2 = min(ty2, dy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            continue
        union = area_t + max(0.0, dx2 - dx1) * max(0.0, dy2 - dy1) - inter
        iou = inter / union if union > 0.0 else 0.0
        if iou > best_iou:
            best_iou = iou
            best_conf = float(conf)
    return best_conf


def run_mot_benchmark(cfg: BenchmarkConfig) -> BenchmarkResult:
    """Execute a complete, reproducible MOT detection, tracking, and counting benchmark."""
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    seq: MOTSequenceData = load_mot_sequence(
        cfg.sequence_dir,
        min_visibility=cfg.min_visibility,
    )
    total_frames = len(seq.image_paths)
    mappings: List[SampledFrameMapping] = build_sampled_frame_mappings(
        total_source_frames=total_frames,
        source_fps=seq.seqinfo.frame_rate,
        sample_rate=cfg.sample_rate,
        max_source_frames=cfg.max_frames,
    )
    evaluated_source_frames = {m.source_frame_index for m in mappings}

    gt_by_frame: Dict[int, List[GroundTruthRecord]] = defaultdict(list)
    gt_records_eval: List[GroundTruthRecord] = []
    gt_unique_ids: set[int] = set()
    for g in seq.ground_truth:
        if g.frame_index in evaluated_source_frames:
            gt_records_eval.append(g)
            if not g.ignore:
                gt_by_frame[g.frame_index].append(g)
                gt_unique_ids.add(g.track_id)

    base_detector = Yolov8Detector(
        model_path=cfg.model_path,
        device=cfg.device,
        conf_threshold=cfg.conf_threshold,
        imgsz=cfg.imgsz,
    )
    active_detector: Any = base_detector
    if cfg.use_sahi:
        active_detector = SlicedYolov8Detector(
            base_detector=base_detector,
            slice_width=int(cfg.sahi_params.get("slice_width", 960)),
            slice_height=int(cfg.sahi_params.get("slice_height", 960)),
            overlap_ratio=float(cfg.sahi_params.get("overlap_ratio", 0.20)),
            include_full_frame=bool(cfg.sahi_params.get("include_full_frame", True)),
            merge_iou_threshold=float(cfg.sahi_params.get("merge_iou_threshold", 0.50)),
            merge_ios_threshold=float(cfg.sahi_params.get("merge_ios_threshold", 0.65)),
            patch_imgsz=int(cfg.sahi_params.get("patch_imgsz", cfg.imgsz)),
            full_frame_imgsz=int(cfg.sahi_params.get("full_frame_imgsz", cfg.imgsz)),
        )

    effective_fps = float(seq.seqinfo.frame_rate) / max(1, cfg.sample_rate)
    tracker = _create_tracker(
        cfg,
        effective_fps=effective_fps,
        frame_bounds=(seq.seqinfo.im_width, seq.seqinfo.im_height),
    )

    density_estimator = None
    if cfg.counting_mode in ("standalone_density", "hybrid"):
        from crowdflow_dna.density.csrnet import CSRNetDensityEstimator

        w_path = (
            Path(cfg.density_weights_path)
            if cfg.density_weights_path
            else Path(__file__).resolve().parent.parent.parent
            / "models"
            / "density"
            / "csrnet_shanghaitech.pth"
        )
        density_estimator = CSRNetDensityEstimator(
            weights_path=w_path,
            device=cfg.device,
            target_resolution=cfg.density_target_resolution,
        )

    counter = PedestrianCounter(fps=float(seq.seqinfo.frame_rate))

    if torch.cuda.is_available() and str(base_detector.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    raw_det_records: List[DetectionRecord] = []
    tracked_records: List[DetectionRecord] = []
    aligned_mode_rows: List[Tuple[int, int, float, int, float]] = []
    aligned_raw_rows: List[Tuple[int, int, float, int, float]] = []
    pred_unique_ids: set[int] = set()

    det_time_total = 0.0
    track_time_total = 0.0
    t_run_start = time.perf_counter()

    for mapping in mappings:
        img_path = seq.image_paths[mapping.source_frame_index]
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise FileNotFoundError(f"Could not read image frame: {img_path}")

        t0 = time.perf_counter()
        if cfg.use_sahi:
            raw_dets: List[BoundingBox] = active_detector.detect(
                frame,
                conf_threshold=cfg.conf_threshold,
                imgsz=cfg.imgsz,
            )
        else:
            raw_dets = _run_yolo_with_params(
                base_detector=base_detector,
                frame=frame,
                conf=cfg.conf_threshold,
                imgsz=cfg.imgsz,
                iou=cfg.nms_iou,
                max_det=cfg.max_det,
                half=cfg.half,
            )
        det_time_total += time.perf_counter() - t0

        for dx1, dy1, dx2, dy2, conf, cls_id in raw_dets:
            raw_det_records.append(
                DetectionRecord(
                    frame_index=mapping.source_frame_index,
                    bbox=(dx1, dy1, dx2, dy2),
                    confidence=conf,
                    track_id=None,
                    class_id=cls_id,
                )
            )

        t1 = time.perf_counter()
        if isinstance(tracker, _UltralyticsTrackerAdapter):
            tracks = tracker.update(raw_dets, img=frame)
        else:
            tracks = tracker.update(raw_dets)
        track_time_total += time.perf_counter() - t1

        for trk in tracks:
            pred_unique_ids.add(int(trk.track_id))
            conf = _match_track_confidence(trk.bbox, raw_dets)
            tracked_records.append(
                DetectionRecord(
                    frame_index=mapping.source_frame_index,
                    bbox=trk.bbox,
                    confidence=conf,
                    track_id=int(trk.track_id),
                    class_id=0,
                )
            )

        density_count: Optional[float] = None
        if density_estimator is not None and density_estimator.is_ready:
            d_res = density_estimator.estimate(frame)
            if d_res.status == "READY":
                density_count = d_res.estimated_count

        count_m = counter.count_frame(
            frame_index=mapping.source_frame_index,
            detections=raw_dets,
            tracks=tracks,
            timestamp_s=mapping.timestamp_s,
            density_map_count=density_count,
            frame_shape=(seq.seqinfo.im_width, seq.seqinfo.im_height),
            counting_mode=cfg.counting_mode,
        )

        gt_count = len(gt_by_frame.get(mapping.source_frame_index, []))
        if cfg.counting_mode == "standalone_density" and count_m.density_map_count is not None:
            mode_pred_count = float(count_m.density_map_count)
        elif count_m.density_assisted_count is not None:
            mode_pred_count = float(count_m.density_assisted_count)
        else:
            mode_pred_count = float(count_m.active_track_count)
        aligned_mode_rows.append(
            (
                mapping.source_frame_index,
                mapping.processed_frame_index,
                mapping.timestamp_s,
                gt_count,
                mode_pred_count,
            )
        )
        aligned_raw_rows.append(
            (
                mapping.source_frame_index,
                mapping.processed_frame_index,
                mapping.timestamp_s,
                gt_count,
                float(len(raw_dets)),
            )
        )

    total_elapsed = time.perf_counter() - t_run_start
    validate_frame_alignment(
        mappings=mappings,
        prediction_frames=[r.frame_index for r in tracked_records],
        available_gt_frames=set(gt_by_frame.keys()),
    )

    evaluator = PerceptionEvaluator(iou_threshold=cfg.iou_eval_threshold)
    det_raw_metrics = evaluator.evaluate_detections(raw_det_records, gt_records_eval)
    det_tracked_metrics = evaluator.evaluate_detections(tracked_records, gt_records_eval)
    track_metrics = evaluator.evaluate_tracking(tracked_records, gt_records_eval)

    trackeval_res: Optional[Dict[str, Any]] = None
    if cfg.run_trackeval:
        trackeval_res = evaluate_with_trackeval(
            predictions=tracked_records,
            ground_truth=gt_records_eval,
            evaluated_source_frames=[m.source_frame_index for m in mappings],
        )

    counting_mode_metrics, per_frame_records = compute_counting_metrics(aligned_mode_rows)
    counting_raw_metrics, _ = compute_counting_metrics(aligned_raw_rows)

    peak_vram_mb: Optional[float] = None
    if torch.cuda.is_available() and str(base_detector.device).startswith("cuda"):
        peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)

    resolved_model = Path(cfg.model_path)
    env_info = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "device": str(base_detector.device),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available() and str(base_detector.device).startswith("cuda")
            else None
        ),
        "weights_sha256": _file_sha256(resolved_model),
    }

    runtime_info = {
        "total_elapsed_s": round(total_elapsed, 4),
        "processing_fps": round(len(mappings) / max(1e-6, total_elapsed), 3),
        "avg_detection_ms": round(det_time_total / max(1, len(mappings)) * 1000.0, 2),
        "avg_tracking_ms": round(track_time_total / max(1, len(mappings)) * 1000.0, 2),
        "peak_gpu_memory_mb": peak_vram_mb,
        "frames_evaluated": len(mappings),
        "source_frames_total": total_frames,
        "source_fps": seq.seqinfo.frame_rate,
        "effective_analysis_fps": round(effective_fps, 4),
    }

    pred_mot_path_str: Optional[str] = None
    if cfg.output_dir:
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        mot_file = export_mot_predictions(tracked_records, out_dir / "predictions_mot.txt")
        pred_mot_path_str = str(mot_file)
        write_counting_csv(per_frame_records, out_dir / "counting_per_frame.csv")

    result = BenchmarkResult(
        sequence_id=seq.seqinfo.name,
        config=asdict(cfg),
        environment=env_info,
        runtime=runtime_info,
        counting_tracker=counting_mode_metrics,
        counting_raw_detector=counting_raw_metrics,
        detection_raw=asdict(det_raw_metrics),
        detection_tracked=asdict(det_tracked_metrics),
        tracking=asdict(track_metrics),
        trackeval=trackeval_res,
        unique_gt_identities=len(gt_unique_ids),
        unique_pred_identities=len(pred_unique_ids),
        per_frame_counts=per_frame_records,
        predictions_mot_path=pred_mot_path_str,
    )

    if cfg.output_dir:
        summary_path = Path(cfg.output_dir) / "metrics.json"
        serializable = {
            "sequence_id": result.sequence_id,
            "config": result.config,
            "environment": result.environment,
            "runtime": result.runtime,
            "counting_tracker": asdict(result.counting_tracker),
            "counting_raw_detector": asdict(result.counting_raw_detector),
            "detection_raw": result.detection_raw,
            "detection_tracked": result.detection_tracked,
            "tracking": result.tracking,
            "trackeval": result.trackeval,
            "unique_gt_identities": result.unique_gt_identities,
            "unique_pred_identities": result.unique_pred_identities,
            "predictions_mot_path": result.predictions_mot_path,
        }
        summary_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    return result


def _run_yolo_with_params(
    base_detector: Yolov8Detector,
    frame: np.ndarray,
    conf: float,
    imgsz: int,
    iou: float,
    max_det: int,
    half: bool,
) -> List[BoundingBox]:
    """Run YOLO detection forwarding NMS IoU, max_det, class filter, and precision flags."""
    results = base_detector._model(
        frame,
        verbose=False,
        device=base_detector.device,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        classes=[0],
        half=bool(half and str(base_detector.device).startswith("cuda")),
    )
    detections: List[BoundingBox] = []
    for res in results:
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clses = boxes.cls.cpu().numpy()
        for (x1, y1, x2, y2), c, cid in zip(xyxy, confs, clses):
            if int(cid) == 0 and float(c) >= conf:
                detections.append(
                    (float(x1), float(y1), float(x2), float(y2), float(c), 0)
                )
    return detections


def evaluate_job_json_baseline(
    job_json_path: str | Path,
    sequence_dir: str | Path,
    min_visibility: float = 0.0,
) -> Dict[str, Any]:
    """Audit persisted job.json timeline counts against aligned MOT ground truth."""
    job_data = json.loads(Path(job_json_path).read_text(encoding="utf-8"))
    res = job_data["result"]
    meta = res["metadata"]
    timeline = res["timeline"]

    seq = load_mot_sequence(sequence_dir, min_visibility=min_visibility)
    sample_rate = int(meta.get("sample_rate", 5))
    fps = float(meta.get("fps", seq.seqinfo.frame_rate))
    total_frames = int(meta.get("frame_count", seq.seqinfo.seq_length))

    mappings = build_sampled_frame_mappings(
        total_source_frames=total_frames,
        source_fps=fps,
        sample_rate=sample_rate,
    )
    if len(timeline) != len(mappings):
        raise ValueError(
            f"Job timeline length ({len(timeline)}) != sampled mapping count ({len(mappings)})"
        )

    gt_by_frame: Dict[int, List[GroundTruthRecord]] = defaultdict(list)
    gt_uids: set[int] = set()
    for g in seq.ground_truth:
        if not g.ignore and g.frame_index in {m.source_frame_index for m in mappings}:
            gt_by_frame[g.frame_index].append(g)
            gt_uids.add(g.track_id)

    aligned_rows: List[Tuple[int, int, float, int, float]] = []
    for entry, mapping in zip(timeline, mappings):
        gt_c = len(gt_by_frame.get(mapping.source_frame_index, []))
        pred_c = float(
            entry.get("active_tracks")
            if entry.get("active_tracks") is not None
            else entry.get("pedestrian_count", 0)
        )
        aligned_rows.append(
            (
                mapping.source_frame_index,
                mapping.processed_frame_index,
                mapping.timestamp_s,
                gt_c,
                pred_c,
            )
        )

    counting_metrics, _ = compute_counting_metrics(aligned_rows)
    return {
        "job_id": job_data.get("job_id"),
        "sequence_id": seq.seqinfo.name,
        "source_fps": fps,
        "sample_rate": sample_rate,
        "effective_analysis_fps": round(fps / sample_rate, 4),
        "counting": asdict(counting_metrics),
        "unique_gt_identities": len(gt_uids),
        "unique_pred_identities": timeline[-1].get("unique_identities") if timeline else 0,
    }
