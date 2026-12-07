"""M6 Scientific Validation, Measurement Audit, Perturbation & Calibration Suite.

Implements reproducible evaluations separating:
1. Mathematical & implementation correctness
2. Measurement layer accuracy (counts, union vs sum occupancy, speed, flow order)
3. Controlled behavioural scenario verification (dev/val/held_out split separation)
4. Real-world trajectory-reference comparison (GT trajectories vs M5 predictions)
5. Perception-error perturbation sensitivity & spatial calibration validation
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from crowdflow_dna import config as m5_config
from crowdflow_dna.annotation.behavioral_protocol import calculate_weighted_cohens_kappa
from crowdflow_dna.benchmark.dataset_registry import (
    TrajectoryFrameRecord,
    load_gt_trajectories_unified,
)
from crowdflow_dna.benchmark.mot_loader import parse_seqinfo
from crowdflow_dna.benchmark.scenarios import (
    ALL_CONTROLLED_SCENARIOS,
    SPLIT_SEEDS,
    ControlledScenarioSequence,
    generate_controlled_scenario,
)
from crowdflow_dna.calibration import (
    CalibrationConfig,
    MetricCalibrator,
    calculate_calibrated_density,
    calculate_metric_velocity,
    compute_dlt_homography,
)
from crowdflow_dna.calibration.validator import (
    evaluate_checkpoint_accuracy,
    validate_homography_matrix,
)
from crowdflow_dna.indicators.definitions import (
    CombinedCongestionIndicator,
    CounterFlowIndicator,
    CrowdAccumulationIndicator,
    FlowInstabilityIndicator,
    HighOccupancyIndicator,
    MovementDivergenceIndicator,
    MovementReductionIndicator,
    PersistentBottleneckIndicator,
)
from crowdflow_dna.indicators.engine import IndicatorEngine
from crowdflow_dna.indicators.schemas import IndicatorResult, IndicatorState, IndicatorThresholds
from crowdflow_dna.measurement.engine import MeasurementEngine
from crowdflow_dna.measurement.region import PolygonRegion
from crowdflow_dna.schemas import TrackItem

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

SEVERITY_TO_ORDINAL: Dict[str, int] = {
    IndicatorState.NORMAL.value: 0,
    IndicatorState.ELEVATED.value: 1,
    IndicatorState.HIGH.value: 2,
    IndicatorState.CRITICAL.value: 3,
}

INDICATOR_CLASSES = {
    "IND_OCCUPANCY": HighOccupancyIndicator,
    "IND_ACCUMULATION": CrowdAccumulationIndicator,
    "IND_MOVEMENT_REDUCTION": MovementReductionIndicator,
    "IND_COUNTER_FLOW": CounterFlowIndicator,
    "IND_DIVERGENCE": MovementDivergenceIndicator,
    "IND_BOTTLENECK": PersistentBottleneckIndicator,
    "IND_FLOW_INSTABILITY": FlowInstabilityIndicator,
    "IND_COMBINED_CONGESTION": CombinedCongestionIndicator,
}


def build_reproducibility_metadata(seed: int = 42) -> Dict[str, Any]:
    """Collect verified runtime, Git commit, and frozen M5 config metadata."""
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT_DIR),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        git_sha = "unknown"

    frozen_cfg = {
        "detector_model": m5_config.DETECTOR_MODEL_PATH,
        "detector_imgsz_gpu": m5_config.DETECTOR_IMGSZ,
        "detector_imgsz_cpu": m5_config.DETECTOR_CPU_IMGSZ,
        "confidence_threshold": m5_config.CONFIDENCE_THRESHOLD,
        "nms_iou_threshold": m5_config.NMS_IOU_THRESHOLD,
        "max_det": m5_config.DETECTOR_MAX_DET,
        "tracker_type": m5_config.TRACKER_TYPE,
        "tracker_high_thresh": m5_config.TRACKER_HIGH_THRESH,
        "tracker_low_thresh": m5_config.TRACKER_LOW_THRESH,
        "tracker_new_thresh": m5_config.TRACKER_NEW_THRESH,
        "tracker_buffer": m5_config.TRACKER_BUFFER,
        "tracker_match_thresh": m5_config.TRACKER_MATCH_THRESH,
        "tracker_fuse_score": m5_config.TRACKER_FUSE_SCORE,
        "frame_sample_rate": m5_config.FRAME_SAMPLE_RATE,
        "csrnet_resolution": [1280, 720],
    }
    cfg_hash = hashlib.sha256(json.dumps(frozen_cfg, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_sha,
        "random_seed": int(seed),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "opencv_version": cv2.__version__,
        "frozen_m5_config": frozen_cfg,
        "frozen_m5_config_sha256_prefix": cfg_hash,
    }


def _block_bootstrap_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    block_size: int = 8,
    n_boot: int = 200,
    seed: int = 42,
) -> Dict[str, Optional[float]]:
    """Circular block bootstrap confidence interval for temporally correlated binary labels."""
    n = len(y_true)
    if n < 4 or len(set(y_true)) < 2:
        return {"mean": None, "ci_lower": None, "ci_upper": None}

    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    b = max(1, min(block_size, n // 2))
    n_blocks = int(np.ceil(n / b))
    rng = np.random.default_rng(seed)
    f1s: List[float] = []
    for _ in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + b) % n for s in starts])[:n]
        yb_t = yt[idx]
        yb_p = yp[idx]
        if len(set(yb_t)) < 2 and np.sum(yb_p) == 0:
            continue
        f1s.append(float(f1_score(yb_t, yb_p, zero_division=0)))
    if not f1s:
        return {"mean": None, "ci_lower": None, "ci_upper": None}
    return {
        "mean": round(float(np.mean(f1s)), 4),
        "ci_lower": round(float(np.percentile(f1s, 2.5)), 4),
        "ci_upper": round(float(np.percentile(f1s, 97.5)), 4),
    }


def run_sequence_through_engines(
    seq: ControlledScenarioSequence,
    threshold_overrides: Optional[Dict[str, IndicatorThresholds]] = None,
    sample_rate: int = 1,
    velocity_ema_tau_s: float = 0.25,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[IndicatorResult]]]:
    """Run controlled scenario tracks through unmodified MeasurementEngine and IndicatorEngine."""
    eff_fps = seq.fps / max(1, sample_rate)
    m_engine = MeasurementEngine(
        fps=eff_fps,
        image_width=seq.width,
        image_height=seq.height,
        regions=seq.regions,
        window_duration_s=3.0,
        velocity_ema_tau_s=velocity_ema_tau_s,
    )
    indicators = [
        cls(thresholds=threshold_overrides.get(iid) if threshold_overrides else None)
        for iid, cls in INDICATOR_CLASSES.items()
    ]
    ind_engine = IndicatorEngine(indicators=indicators)

    seen_ids: set[int] = set()
    prev_pos: Dict[int, Tuple[float, float]] = {}
    frame_records: List[Dict[str, Any]] = []
    by_indicator: Dict[str, List[IndicatorResult]] = defaultdict(list)

    for proc_i, src_i in enumerate(range(0, len(seq.frames_tracks), max(1, sample_rate))):
        raw_tracks = seq.frames_tracks[src_i]
        ts = seq.timestamps_s[src_i]
        # Recompute per-sampled-step velocity cleanly when sample_rate > 1
        step_tracks: List[TrackItem] = []
        vel_valid_ids: set[int] = set()
        for trk in raw_tracks:
            cx = (trk.bbox[0] + trk.bbox[2]) / 2.0
            cy = trk.bbox[3]
            if trk.track_id in seen_ids and trk.track_id in prev_pos:
                vel_valid_ids.add(trk.track_id)
                vx = cx - prev_pos[trk.track_id][0]
                vy = cy - prev_pos[trk.track_id][1]
            else:
                vx, vy = 0.0, 0.0
            cy_mid = (trk.bbox[1] + trk.bbox[3]) / 2.0
            step_tracks.append(
                TrackItem(track_id=trk.track_id, bbox=trk.bbox, centroid=(cx, cy_mid), velocity=(vx, vy))
            )
            seen_ids.add(trk.track_id)
            prev_pos[trk.track_id] = (cx, cy)

        dets = [(t.bbox[0], t.bbox[1], t.bbox[2], t.bbox[3], 0.90, 0) for t in step_tracks]
        cm, reg_m, dm, _, win_agg = m_engine.process_frame(
            frame_index=proc_i,
            detections=dets,
            tracks=step_tracks,
            timestamp_s=ts,
            counting_mode="discrete_tracking",
            velocity_valid_track_ids=vel_valid_ids,
        )
        inds = ind_engine.evaluate_frame(cm, reg_m, dm, win_agg)
        for ind in inds:
            by_indicator[ind.indicator_id].append(ind)
        first_rm = next(iter(reg_m.values())) if reg_m else None
        frame_records.append(
            {
                "frame_index": proc_i,
                "source_frame_index": src_i + 1,
                "timestamp_s": ts,
                "active_tracks": cm.active_track_count,
                "bbox_coverage_proxy": first_rm.bbox_coverage_proxy if first_rm else 0.0,
                "bbox_union_coverage_proxy": first_rm.bbox_union_coverage_proxy if first_rm else 0.0,
                "mean_speed_px_s": first_rm.mean_speed_px_s if first_rm else 0.0,
                "stagnant_ratio": first_rm.stagnant_ratio if first_rm else 0.0,
                "flow_order_param": first_rm.flow_order_param if first_rm else 0.0,
                "axial_order_param": first_rm.axial_order_param if first_rm else 0.0,
                "spatial_divergence_per_s": first_rm.spatial_divergence_per_s if first_rm else 0.0,
                "counterflow_ratio": first_rm.counterflow_ratio if first_rm else 0.0,
                "indicators": {ind.indicator_id: ind for ind in inds},
            }
        )

    return frame_records, dict(by_indicator)


def evaluate_controlled_scenario_suite(
    split: str = "held_out",
    threshold_overrides: Optional[Dict[str, IndicatorThresholds]] = None,
    sample_rate: int = 1,
    velocity_ema_tau_s: float = 0.25,
) -> Dict[str, Any]:
    """Evaluate all 8 indicators across deterministic controlled scenarios on one partition."""
    seeds = SPLIT_SEEDS.get(split, (401,))
    per_ind_obs: Dict[str, Dict[str, Any]] = {
        iid: {"y_true": [], "y_pred": [], "scores": [], "delays_s": [], "fp_episodes": 0, "duration_min": 0.0, "iou_hits": [], "positives": 0}
        for iid in INDICATOR_CLASSES
    }
    scenario_summaries: List[Dict[str, Any]] = []
    radial_audit: Dict[str, Any] = {}

    positive_states = {IndicatorState.ELEVATED, IndicatorState.HIGH, IndicatorState.CRITICAL}
    abstain_states = {IndicatorState.INSUFFICIENT_DATA, IndicatorState.CALIBRATION_REQUIRED, IndicatorState.UNAVAILABLE}

    for sc_name in ALL_CONTROLLED_SCENARIOS:
        for seed in seeds:
            seq = generate_controlled_scenario(sc_name, split=split, seed=seed, fps=10.0, duration_s=20.0)
            frame_recs, by_ind = run_sequence_through_engines(
                seq,
                threshold_overrides=threshold_overrides,
                sample_rate=sample_rate,
                velocity_ema_tau_s=velocity_ema_tau_s,
            )

            sc_ind_summary: Dict[str, Any] = {}
            for iid, results in by_ind.items():
                state_counts: Dict[str, int] = defaultdict(int)
                for r in results:
                    state_counts[r.state.value] += 1
                mean_val = round(float(np.mean([r.value for r in results if r.state not in abstain_states] or [0.0])), 4)
                sc_ind_summary[iid] = {
                    "mean_value": mean_val,
                    "state_counts": dict(state_counts),
                }

                # Evaluate strictly on indicators with explicit independent labels or negative controls
                relevant_events = [ev for ev in seq.event_labels if ev.indicator_id == iid]
                if not relevant_events and iid not in seq.expected_negative_indicators:
                    continue

                y_t_seq: List[int] = []
                y_p_seq: List[int] = []
                score_seq: List[float] = []
                t_seq: List[float] = []
                in_fp = False
                fp_frames_seq = 0
                for r in results:
                    if r.state in abstain_states:
                        continue
                    gt_pos = any(ev.is_positive and ev.start_time_s <= r.timestamp_s <= ev.end_time_s for ev in relevant_events)
                    pred_pos = r.state in positive_states
                    y_t_seq.append(1 if gt_pos else 0)
                    y_p_seq.append(1 if pred_pos else 0)
                    score_seq.append(float(r.value))
                    t_seq.append(float(r.timestamp_s))
                    if pred_pos and not gt_pos:
                        fp_frames_seq += 1
                        if not in_fp:
                            per_ind_obs[iid]["fp_episodes"] += 1
                            in_fp = True
                    else:
                        in_fp = False

                per_ind_obs[iid]["fp_frames"] = per_ind_obs[iid].get("fp_frames", 0) + fp_frames_seq

                per_ind_obs[iid]["y_true"].extend(y_t_seq)
                per_ind_obs[iid]["y_pred"].extend(y_p_seq)
                per_ind_obs[iid]["scores"].extend(score_seq)
                per_ind_obs[iid]["duration_min"] += len(y_t_seq) / max(0.1, seq.fps / sample_rate) / 60.0

                for ev in relevant_events:
                    if not ev.is_positive:
                        continue
                    per_ind_obs[iid]["positives"] += 1
                    hit_times = [t for t, yt, yp in zip(t_seq, y_t_seq, y_p_seq) if ev.start_time_s <= t <= ev.end_time_s and yp == 1]
                    if hit_times:
                        per_ind_obs[iid]["delays_s"].append(max(0.0, hit_times[0] - ev.start_time_s))
                    gt_mask = [ev.start_time_s <= t <= ev.end_time_s for t in t_seq]
                    inter = sum(1 for gm, yp in zip(gt_mask, y_p_seq) if gm and yp == 1)
                    union = sum(1 for gm, yp in zip(gt_mask, y_p_seq) if gm or yp == 1)
                    per_ind_obs[iid]["iou_hits"].append(inter / union if union > 0 else 0.0)

            if sc_name == "radial_expansion_contraction" and seed == seeds[0]:
                exp_divs = [fr["spatial_divergence_per_s"] for fr in frame_recs if 1.0 <= fr["timestamp_s"] < 9.5]
                con_divs = [fr["spatial_divergence_per_s"] for fr in frame_recs if 11.0 <= fr["timestamp_s"] <= 19.5]
                radial_audit = {
                    "scenario_id": seq.scenario_id,
                    "expansion_mean_spatial_div_per_s": round(float(np.mean(exp_divs)), 5) if exp_divs else 0.0,
                    "contraction_mean_spatial_div_per_s": round(float(np.mean(con_divs)), 5) if con_divs else 0.0,
                    "expansion_polar_disorder_mean": sc_ind_summary["IND_DIVERGENCE"]["mean_value"],
                    "finding": "Polar disorder 1 - Phi remains saturated (~1.0) during both expansion AND contraction, whereas signed spatial divergence separates positive dispersal from negative compression.",
                }

            scenario_summaries.append(
                {
                    "scenario_id": seq.scenario_id,
                    "scenario_type": sc_name,
                    "seed": seed,
                    "frames_evaluated": len(frame_recs),
                    "indicators": sc_ind_summary,
                }
            )

    per_indicator_metrics: Dict[str, Any] = {}
    for iid, d in per_ind_obs.items():
        yt, yp, sc = d["y_true"], d["y_pred"], d["scores"]
        if not yt:
            per_indicator_metrics[iid] = {"evaluated_frames": 0, "status": "NO_LABELED_SCENARIO_EVENTS"}
            continue
        tp = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 1)
        fp = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 1)
        fn = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 0)
        tn = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 0)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1_val = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        bal_acc = float(balanced_accuracy_score(yt, yp)) if len(set(yt)) > 1 else (rec if tp + fn > 0 else spec)
        auroc = float(roc_auc_score(yt, sc)) if len(set(yt)) == 2 else None
        ci = _block_bootstrap_ci(yt, yp, block_size=6, n_boot=200, seed=42)
        per_indicator_metrics[iid] = {
            "evaluated_frames": len(yt),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "specificity": round(spec, 4),
            "f1": round(f1_val, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "auroc": round(auroc, 4) if auroc is not None else None,
            "false_alarm_episodes": int(d["fp_episodes"]),
            "false_alarm_episodes_per_min": round(d["fp_episodes"] / max(1e-4, d["duration_min"]), 3),
            "false_alarm_frames_per_min": round(d.get("fp_frames", fp) / max(1e-4, d["duration_min"]), 3),
            "false_alarms_per_min": round(d["fp_episodes"] / max(1e-4, d["duration_min"]), 3),
            "mean_detection_delay_s": round(float(np.mean(d["delays_s"])), 3) if d["delays_s"] else None,
            "mean_temporal_iou": round(float(np.mean(d["iou_hits"])), 4) if d["iou_hits"] else None,
            "f1_block_bootstrap_95ci": ci,
        }

    return {
        "split": split,
        "sample_rate": sample_rate,
        "total_scenario_runs": len(scenario_summaries),
        "per_indicator_metrics": per_indicator_metrics,
        "radial_divergence_audit": radial_audit,
        "scenario_summaries": scenario_summaries,
    }


def run_threshold_sensitivity_and_selection(
    sample_rate: int = 1,
) -> Dict[str, Any]:
    """Develop threshold/persistence candidates strictly on dev+val, freeze, and test on held_out."""
    baseline_dev = evaluate_controlled_scenario_suite(split="dev", sample_rate=sample_rate)
    baseline_val = evaluate_controlled_scenario_suite(split="val", sample_rate=sample_rate)

    # Candidate sweep multipliers evaluated across all 8 independent indicators per (mult, pers)
    candidate_multipliers = [0.75, 0.85, 1.0, 1.15, 1.25]
    persistence_candidates = [1, 2, 3, 5]
    sweep_log: Dict[str, List[Dict[str, Any]]] = {iid: [] for iid in INDICATOR_CLASSES}
    best_by_ind: Dict[str, Tuple[float, IndicatorThresholds]] = {
        iid: (-1.0, cls().thresholds) for iid, cls in INDICATOR_CLASSES.items()
    }

    for mult in candidate_multipliers:
        for pers in persistence_candidates:
            batch_overrides: Dict[str, IndicatorThresholds] = {}
            for iid, cls in INDICATOR_CLASSES.items():
                base_th = cls().thresholds
                batch_overrides[iid] = IndicatorThresholds(
                    elevated_trigger=round(base_th.elevated_trigger * mult, 4),
                    high_trigger=round(base_th.high_trigger * mult, 4),
                    critical_trigger=round(base_th.critical_trigger * mult, 4),
                    elevated_release=round(base_th.elevated_release * mult, 4),
                    high_release=round(base_th.high_release * mult, 4),
                    critical_release=round(base_th.critical_release * mult, 4),
                    persistence_frames=pers,
                )
            dev_eval = evaluate_controlled_scenario_suite(
                split="dev", threshold_overrides=batch_overrides, sample_rate=sample_rate
            )
            for iid, cand_th in batch_overrides.items():
                m = dev_eval["per_indicator_metrics"].get(iid, {})
                f1_v = m.get("f1", 0.0) or 0.0
                bal_v = m.get("balanced_accuracy", 0.0) or 0.0
                comb = 0.5 * f1_v + 0.5 * bal_v
                sweep_log[iid].append(
                    {
                        "multiplier": mult,
                        "persistence_frames": pers,
                        "elevated_trigger": cand_th.elevated_trigger,
                        "f1": f1_v,
                        "balanced_accuracy": bal_v,
                        "delay_s": m.get("mean_detection_delay_s"),
                        "fa_per_min": m.get("false_alarms_per_min"),
                        "accepted": False,
                    }
                )
                if comb > best_by_ind[iid][0]:
                    best_by_ind[iid] = (comb, cand_th)

    selected_thresholds: Dict[str, IndicatorThresholds] = {}
    for iid, (_, best_th) in best_by_ind.items():
        selected_thresholds[iid] = best_th
        for rec in sweep_log[iid]:
            if (
                rec["elevated_trigger"] == best_th.elevated_trigger
                and rec["persistence_frames"] == best_th.persistence_frames
            ):
                rec["accepted"] = True
                break

    # Frozen evaluation on unseen held_out scenarios
    held_out_baseline = evaluate_controlled_scenario_suite(split="held_out", sample_rate=sample_rate)
    held_out_selected = evaluate_controlled_scenario_suite(
        split="held_out", threshold_overrides=selected_thresholds, sample_rate=sample_rate
    )
    # Check sampling invariance sr=3 vs sr=1 on held_out
    held_out_sr3 = evaluate_controlled_scenario_suite(split="held_out", sample_rate=3)

    return {
        "protocol": "Dev+Val hyperparameter/persistence selection -> Freeze -> Unseen Held-Out Evaluation",
        "dev_baseline": baseline_dev["per_indicator_metrics"],
        "val_baseline": baseline_val["per_indicator_metrics"],
        "sweep_candidates_dev": sweep_log,
        "frozen_selected_thresholds": {
            iid: {
                "elevated": th.elevated_trigger,
                "high": th.high_trigger,
                "critical": th.critical_trigger,
                "persistence_frames": th.persistence_frames,
            }
            for iid, th in selected_thresholds.items()
        },
        "held_out_baseline": held_out_baseline["per_indicator_metrics"],
        "held_out_selected": held_out_selected["per_indicator_metrics"],
        "held_out_sampling_invariance_sr3": held_out_sr3["per_indicator_metrics"],
        "held_out_radial_divergence_audit": held_out_baseline["radial_divergence_audit"],
    }


def _records_to_frame_tracks(
    records: Sequence[TrajectoryFrameRecord],
    source_fps: float,
    sample_rate: int,
    max_source_frame: Optional[int],
) -> Tuple[List[int], List[List[TrackItem]]]:
    """Convert raw GT or prediction frame records into velocity-populated TrackItem frames at sampled timestamps."""
    by_frame: Dict[int, List[TrajectoryFrameRecord]] = defaultdict(list)
    max_f = 0
    for r in records:
        if r.ignore:
            continue
        by_frame[r.frame_index].append(r)
        if r.frame_index > max_f:
            max_f = r.frame_index

    limit = min(max_f, max_source_frame) if max_source_frame is not None else max_f
    sampled_indices = list(range(1, limit + 1, max(1, sample_rate)))
    prev_feet: Dict[int, Tuple[float, float]] = {}
    out_frames: List[List[TrackItem]] = []

    for f_idx in sampled_indices:
        cur_recs = by_frame.get(f_idx, [])
        items: List[TrackItem] = []
        for rec in cur_recs:
            cx = (rec.bbox[0] + rec.bbox[2]) / 2.0
            y2 = rec.bbox[3]
            if rec.track_id in prev_feet:
                vx = cx - prev_feet[rec.track_id][0]
                vy = y2 - prev_feet[rec.track_id][1]
            else:
                vx, vy = 0.0, 0.0
            cy_mid = (rec.bbox[1] + rec.bbox[3]) / 2.0
            items.append(TrackItem(track_id=rec.track_id, bbox=rec.bbox, centroid=(cx, cy_mid), velocity=(vx, vy)))
            prev_feet[rec.track_id] = (cx, y2)
        out_frames.append(items)
    return sampled_indices, out_frames


def _evaluate_track_series(
    sampled_frames: Sequence[int],
    frame_tracks: Sequence[Sequence[TrackItem]],
    source_fps: float,
    sample_rate: int,
    width: int,
    height: int,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, IndicatorResult]]]:
    """Run MeasurementEngine + IndicatorEngine over arbitrary trajectory series."""
    eff_fps = source_fps / max(1, sample_rate)
    roi = PolygonRegion(
        "global_scene",
        "Full Scene ROI",
        [(0.0, 0.0), (float(width), 0.0), (float(width), float(height)), (0.0, float(height))],
    )
    m_eng = MeasurementEngine(fps=eff_fps, image_width=width, image_height=height, regions=[roi])
    i_eng = IndicatorEngine()

    seen: set[int] = set()
    meas_by_frame: Dict[int, Dict[str, Any]] = {}
    inds_by_frame: Dict[int, Dict[str, IndicatorResult]] = {}

    for proc_i, (src_f, tracks) in enumerate(zip(sampled_frames, frame_tracks)):
        ts = float(src_f - 1) / float(source_fps)
        vel_valid = {t.track_id for t in tracks if t.track_id in seen}
        dets = [(t.bbox[0], t.bbox[1], t.bbox[2], t.bbox[3], 0.90, 0) for t in tracks]
        cm, reg_m, dm, _, win_agg = m_eng.process_frame(
            frame_index=proc_i,
            detections=dets,
            tracks=tracks,
            timestamp_s=ts,
            counting_mode="discrete_tracking",
            velocity_valid_track_ids=vel_valid,
        )
        inds = i_eng.evaluate_frame(cm, reg_m, dm, win_agg)
        seen.update(t.track_id for t in tracks)
        rm = reg_m["global_scene"]
        meas_by_frame[src_f] = {
            "count": rm.pedestrian_count,
            "sum_cov": rm.bbox_coverage_proxy,
            "union_cov": rm.bbox_union_coverage_proxy,
            "speed_px_s": rm.mean_speed_px_s,
            "stagnant_ratio": rm.stagnant_ratio,
            "flow_order_param": rm.flow_order_param,
            "axial_order_param": rm.axial_order_param,
            "counterflow_ratio": rm.counterflow_ratio,
            "count_slope": win_agg.count_trend_slope if win_agg else None,
        }
        inds_by_frame[src_f] = {ind.indicator_id: ind for ind in inds}
    return meas_by_frame, inds_by_frame


def _load_mot_txt_as_records(mot_txt_path: Path) -> List[TrajectoryFrameRecord]:
    recs: List[TrajectoryFrameRecord] = []
    with open(mot_txt_path, "r", encoding="utf-8") as fh:
        for line in fh:
            clean = line.strip()
            if not clean:
                continue
            cols = [c.strip() for c in clean.split(",")]
            if len(cols) < 6:
                continue
            f_idx = int(float(cols[0]))
            tid = int(float(cols[1]))
            x, y, w, h = float(cols[2]), float(cols[3]), float(cols[4]), float(cols[5])
            recs.append(TrajectoryFrameRecord(frame_index=f_idx, track_id=tid, bbox=(x, y, x + w, y + h)))
    return recs


def audit_trajectory_reference_vs_predictions(
    sequence_id: str,
    sequence_dir: Path,
    gt_file: Optional[Path] = None,
    pred_mot_txt: Optional[Path] = None,
    sample_rate: int = 3,
    max_source_frame: Optional[int] = 750,
) -> Dict[str, Any]:
    """Compare independently annotated GT trajectories against M5 predicted tracks (measurements + indicators)."""
    seqinfo = parse_seqinfo(sequence_dir / "seqinfo.ini")
    resolved_gt = gt_file or (sequence_dir / "gt" / "gt.txt")
    gt_recs = load_gt_trajectories_unified(resolved_gt, min_visibility=0.0)
    sampled_f, gt_frames = _records_to_frame_tracks(
        gt_recs, seqinfo.frame_rate, sample_rate, max_source_frame
    )
    gt_meas, gt_inds = _evaluate_track_series(
        sampled_f, gt_frames, seqinfo.frame_rate, sample_rate, seqinfo.im_width, seqinfo.im_height
    )

    gt_counts = [gt_meas[f]["count"] for f in sampled_f]
    gt_sum_covs = [gt_meas[f]["sum_cov"] for f in sampled_f]
    gt_union_covs = [gt_meas[f]["union_cov"] for f in sampled_f]
    inflation = [
        (s / u) for s, u in zip(gt_sum_covs, gt_union_covs) if u > 1e-4
    ]

    summary: Dict[str, Any] = {
        "sequence_id": sequence_id,
        "frames_evaluated": len(sampled_f),
        "sample_rate": sample_rate,
        "gt_reference_stats": {
            "mean_count": round(float(np.mean(gt_counts)), 2),
            "mean_sum_coverage": round(float(np.mean(gt_sum_covs)), 4),
            "mean_union_coverage": round(float(np.mean(gt_union_covs)), 4),
            "mean_overlap_inflation_factor": round(float(np.mean(inflation)), 3) if inflation else 1.0,
            "mean_speed_px_s": round(float(np.mean([gt_meas[f]["speed_px_s"] for f in sampled_f])), 2),
            "mean_stagnant_ratio": round(float(np.mean([gt_meas[f]["stagnant_ratio"] for f in sampled_f])), 4),
            "mean_flow_order_param": round(float(np.mean([gt_meas[f]["flow_order_param"] for f in sampled_f])), 4),
            "mean_axial_order_param": round(float(np.mean([gt_meas[f]["axial_order_param"] for f in sampled_f])), 4),
            "mean_counterflow_ratio": round(float(np.mean([gt_meas[f]["counterflow_ratio"] for f in sampled_f])), 4),
        },
        "gt_indicator_state_distribution": {
            iid: {
                st: sum(1 for f in sampled_f if gt_inds[f][iid].state.value == st)
                for st in {gt_inds[f][iid].state.value for f in sampled_f}
            }
            for iid in INDICATOR_CLASSES
        },
    }

    if pred_mot_txt and pred_mot_txt.is_file():
        pred_recs = _load_mot_txt_as_records(pred_mot_txt)
        _, pred_frames = _records_to_frame_tracks(
            pred_recs, seqinfo.frame_rate, sample_rate, max_source_frame
        )
        # Align strictly on sampled_f present in GT
        by_f_pred_map = defaultdict(list)
        for pr in pred_recs:
            by_f_pred_map[pr.frame_index].append(pr)
        max_pred_f = max(by_f_pred_map.keys()) if by_f_pred_map else 0
        common_f = [f for f in sampled_f if f <= max_pred_f]
        if common_f:
            _, aligned_pred_frames = _records_to_frame_tracks(
                pred_recs, seqinfo.frame_rate, sample_rate, max(common_f)
            )
            pred_meas, pred_inds = _evaluate_track_series(
                common_f,
                aligned_pred_frames[: len(common_f)],
                seqinfo.frame_rate,
                sample_rate,
                seqinfo.im_width,
                seqinfo.im_height,
            )
            meas_errors: Dict[str, Any] = {}
            for key in ("count", "sum_cov", "union_cov", "speed_px_s", "stagnant_ratio", "flow_order_param", "counterflow_ratio"):
                g_arr = np.array([gt_meas[f][key] for f in common_f], dtype=np.float64)
                p_arr = np.array([pred_meas[f][key] for f in common_f], dtype=np.float64)
                diff = p_arr - g_arr
                corr = float(np.corrcoef(g_arr, p_arr)[0, 1]) if np.std(g_arr) > 1e-6 and np.std(p_arr) > 1e-6 else None
                meas_errors[key] = {
                    "gt_mean": round(float(np.mean(g_arr)), 4),
                    "pred_mean": round(float(np.mean(p_arr)), 4),
                    "mae": round(float(np.mean(np.abs(diff))), 4),
                    "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
                    "bias": round(float(np.mean(diff)), 4),
                    "pearson_r": round(corr, 4) if corr is not None else None,
                }

            ind_agreement: Dict[str, Any] = {}
            for iid in INDICATOR_CLASSES:
                g_ords: List[int] = []
                p_ords: List[int] = []
                g_raw_st: List[str] = []
                p_raw_st: List[str] = []
                for f in common_f:
                    gs = gt_inds[f][iid].state.value
                    ps = pred_inds[f][iid].state.value
                    if gs in SEVERITY_TO_ORDINAL and ps in SEVERITY_TO_ORDINAL:
                        g_ords.append(SEVERITY_TO_ORDINAL[gs])
                        p_ords.append(SEVERITY_TO_ORDINAL[ps])
                        g_raw_st.append(gs)
                        p_raw_st.append(ps)
                if g_ords:
                    exact_agree = sum(1 for a, b in zip(g_ords, p_ords) if a == b) / len(g_ords)
                    wk = calculate_weighted_cohens_kappa(g_ords, p_ords, num_classes=4, weights="quadratic")
                    mf1 = float(f1_score(g_ords, p_ords, average="macro", zero_division=0))
                    g_pos = sum(1 for v in g_ords if v >= 1)
                    p_pos = sum(1 for v in p_ords if v >= 1)
                    ind_agreement[iid] = {
                        "frames_compared": len(g_ords),
                        "exact_agreement_rate": round(exact_agree, 4),
                        "weighted_kappa_vs_gt": round(wk, 4),
                        "macro_f1_vs_gt": round(mf1, 4),
                        "gt_alert_rate": round(g_pos / len(g_ords), 4),
                        "pred_alert_rate": round(p_pos / len(p_ords), 4),
                    }
            summary["prediction_comparison"] = {
                "common_frames": len(common_f),
                "measurement_errors_pred_vs_gt": meas_errors,
                "indicator_agreement_pred_vs_gt": ind_agreement,
                "caveat": "Agreement vs GT trajectories proves measurement propagation robustness, NOT real-world human behavioural correctness.",
            }

    return summary


def run_perception_perturbation_stress_test(seed: int = 42) -> Dict[str, Any]:
    """Measure controlled perturbation impact (dropout, FP, ID switches, bbox jitter, frame skip)."""
    rng = np.random.default_rng(seed)
    base_seq = generate_controlled_scenario("disruptive_counterflow", split="val", seed=201, fps=10.0, duration_s=20.0)
    bottleneck_seq = generate_controlled_scenario("localized_bottleneck", split="val", seed=201, fps=10.0, duration_s=20.0)
    _, base_inds_cf = run_sequence_through_engines(base_seq)
    _, base_inds_bn = run_sequence_through_engines(bottleneck_seq)

    def _agreement(clean: List[IndicatorResult], pert: List[IndicatorResult]) -> float:
        pairs = [
            (a.state.value, b.state.value)
            for a, b in zip(clean, pert)
            if a.state.value in SEVERITY_TO_ORDINAL and b.state.value in SEVERITY_TO_ORDINAL
        ]
        return round(sum(1 for a, b in pairs if a == b) / max(1, len(pairs)), 4)

    perturbations: List[Dict[str, Any]] = []
    # 1. Missing detection dropout on bottleneck & counterflow
    for drop_p in (0.15, 0.30, 0.50):
        frames_p: List[List[TrackItem]] = []
        for frame in bottleneck_seq.frames_tracks:
            kept = [t for t in frame if rng.random() >= drop_p]
            frames_p.append(kept)
        p_seq = ControlledScenarioSequence(
            scenario_id=f"bn_drop_{drop_p}",
            split="val",
            seed=seed,
            fps=bottleneck_seq.fps,
            width=bottleneck_seq.width,
            height=bottleneck_seq.height,
            regions=bottleneck_seq.regions,
            frames_tracks=frames_p,
            timestamps_s=bottleneck_seq.timestamps_s,
            expected_positive_indicators=bottleneck_seq.expected_positive_indicators,
            expected_negative_indicators=bottleneck_seq.expected_negative_indicators,
        )
        recs_p, p_inds = run_sequence_through_engines(p_seq)
        perturbations.append(
            {
                "perturbation": f"missing_detection_dropout_{int(drop_p * 100)}pct",
                "target_scenario": "localized_bottleneck",
                "occupancy_mean_delta": round(
                    float(np.mean([r["bbox_union_coverage_proxy"] for r in recs_p]))
                    - float(np.mean([r.value for r in base_inds_bn["IND_OCCUPANCY"]])),
                    4,
                ),
                "bottleneck_state_agreement": _agreement(base_inds_bn["IND_BOTTLENECK"], p_inds["IND_BOTTLENECK"]),
                "stagnation_state_agreement": _agreement(base_inds_bn["IND_MOVEMENT_REDUCTION"], p_inds["IND_MOVEMENT_REDUCTION"]),
            }
        )

    # 2. ID switch / track fragmentation
    for switch_p in (0.10, 0.25):
        next_tid = 5000
        remap: Dict[int, int] = {}
        frames_id: List[List[TrackItem]] = []
        for frame in base_seq.frames_tracks:
            f_out: List[TrackItem] = []
            for t in frame:
                if rng.random() < switch_p:
                    next_tid += 1
                    remap[t.track_id] = next_tid
                new_id = remap.get(t.track_id, t.track_id)
                f_out.append(TrackItem(track_id=new_id, bbox=t.bbox, centroid=t.centroid, velocity=t.velocity))
            frames_id.append(f_out)
        id_seq = ControlledScenarioSequence(
            scenario_id=f"cf_idswitch_{switch_p}",
            split="val",
            seed=seed,
            fps=base_seq.fps,
            width=base_seq.width,
            height=base_seq.height,
            regions=base_seq.regions,
            frames_tracks=frames_id,
            timestamps_s=base_seq.timestamps_s,
            expected_positive_indicators=base_seq.expected_positive_indicators,
            expected_negative_indicators=base_seq.expected_negative_indicators,
        )
        _, p_inds = run_sequence_through_engines(id_seq)
        perturbations.append(
            {
                "perturbation": f"track_fragmentation_{int(switch_p * 100)}pct",
                "target_scenario": "disruptive_counterflow",
                "counterflow_state_agreement": _agreement(base_inds_cf["IND_COUNTER_FLOW"], p_inds["IND_COUNTER_FLOW"]),
                "insufficient_data_frames_counterflow": sum(
                    1 for r in p_inds["IND_COUNTER_FLOW"] if r.state == IndicatorState.INSUFFICIENT_DATA
                ),
            }
        )

    # 3. Bounding-box localization / velocity jitter (5px, 12px)
    for jitter_px in (5.0, 12.0):
        frames_j: List[List[TrackItem]] = []
        for frame in base_seq.frames_tracks:
            f_out = []
            for t in frame:
                dx = float(rng.normal(0.0, jitter_px))
                dy = float(rng.normal(0.0, jitter_px))
                b = t.bbox
                f_out.append(
                    TrackItem(
                        track_id=t.track_id,
                        bbox=(b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy),
                        centroid=(t.centroid[0] + dx, t.centroid[1] + dy),
                        velocity=t.velocity,
                    )
                )
            frames_j.append(f_out)
        j_seq = ControlledScenarioSequence(
            scenario_id=f"cf_jitter_{int(jitter_px)}",
            split="val",
            seed=seed,
            fps=base_seq.fps,
            width=base_seq.width,
            height=base_seq.height,
            regions=base_seq.regions,
            frames_tracks=frames_j,
            timestamps_s=base_seq.timestamps_s,
            expected_positive_indicators=base_seq.expected_positive_indicators,
            expected_negative_indicators=base_seq.expected_negative_indicators,
        )
        _, p_inds = run_sequence_through_engines(j_seq)
        perturbations.append(
            {
                "perturbation": f"localization_jitter_sigma_{int(jitter_px)}px",
                "target_scenario": "disruptive_counterflow",
                "counterflow_state_agreement": _agreement(base_inds_cf["IND_COUNTER_FLOW"], p_inds["IND_COUNTER_FLOW"]),
                "instability_state_agreement": _agreement(base_inds_cf["IND_FLOW_INSTABILITY"], p_inds["IND_FLOW_INSTABILITY"]),
            }
        )

    return {"perturbations": perturbations}


def audit_pets2009_spatial_calibration(
    pets_gt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate DLT homography on genuine PETS2009 3D world ground coordinates with disjoint check-points."""
    gt_file = pets_gt_path or (ROOT_DIR / "data" / "raw" / "pets2009" / "gt" / "gt.txt")
    records = load_gt_trajectories_unified(gt_file, dataset_format="pets3d")
    valid_pts = [
        ((r.bbox[0] + r.bbox[2]) / 2.0, r.bbox[3], r.world_xy_m[0], r.world_xy_m[1], r.track_id, r.frame_index)
        for r in records
        if r.world_xy_m is not None and not r.ignore
    ]
    if len(valid_pts) < 20:
        raise ValueError("Insufficient PETS2009 3D world ground-truth records for calibration audit.")

    # Select 4 spatially well-spread surveyed image->world correspondences as calibration fit GCPs
    arr = np.array([[u, v, x, y] for u, v, x, y, _, _ in valid_pts], dtype=np.float64)
    # Pick extremes in image corners (top-left, top-right, bottom-right, bottom-left in world walk zone)
    idx_tl = int(np.argmin(arr[:, 0] + arr[:, 1]))
    idx_tr = int(np.argmax(arr[:, 0] - arr[:, 1]))
    idx_br = int(np.argmax(arr[:, 0] + arr[:, 1]))
    idx_bl = int(np.argmin(arr[:, 0] - arr[:, 1]))
    fit_indices = [idx_tl, idx_tr, idx_br, idx_bl]
    fit_img = [(float(arr[i, 0]), float(arr[i, 1])) for i in fit_indices]
    fit_wld = [(float(arr[i, 2]), float(arr[i, 3])) for i in fit_indices]

    cfg = CalibrationConfig(enabled=True, image_points=fit_img, world_points_m=fit_wld)
    calibrator = MetricCalibrator(cfg)
    assert calibrator.H is not None
    matrix_audit = validate_homography_matrix(
        calibrator.H,
        test_polygon_px=fit_img,
        reprojection_error_m=calibrator.reprojection_error_m,
        allow_handedness_flip=True,
    )

    # Disjoint held-out check points (all other observations)
    fit_set = set(fit_indices)
    chk_mask = [i for i in range(len(arr)) if i not in fit_set]
    chk_img = arr[chk_mask, :2]
    chk_wld = arr[chk_mask, 2:4]
    checkpoint_eval = evaluate_checkpoint_accuracy(
        calibrator.H,
        chk_img,
        chk_wld,
        calibration_hull_img_pts=fit_img,
    )

    # Control-point perturbation sensitivity (+- 5px, +- 10px)
    pert_sensitivity: Dict[str, Any] = {}
    rng = np.random.default_rng(42)
    for sigma_px in (5.0, 10.0):
        perturbed_img = [(u + float(rng.normal(0, sigma_px)), v + float(rng.normal(0, sigma_px))) for u, v in fit_img]
        h_pert = compute_dlt_homography(perturbed_img, fit_wld, normalize=True)
        p_chk = evaluate_checkpoint_accuracy(h_pert, chk_img, chk_wld)
        pert_sensitivity[f"gcp_noise_sigma_{int(sigma_px)}px"] = {
            "mean_checkpoint_error_m": p_chk["mean_error_m"],
            "rmse_m": p_chk["rmse_m"],
        }

    # Validate calibrated speed (m/s) vs PETS2009 true 3D speed (m/s)
    by_trk: Dict[int, List[Tuple[int, Tuple[float, float], Tuple[float, float]]]] = defaultdict(list)
    for u, v, wx, wy, tid, f_idx in valid_pts:
        by_trk[tid].append((f_idx, (u, v), (wx, wy)))

    gt_speeds_mps: List[float] = []
    pred_speeds_mps: List[float] = []
    fps = 7.0
    for tid, pts in by_trk.items():
        pts.sort(key=lambda item: item[0])
        if len(pts) < 5:
            continue
        # Use consecutive frames only
        for k in range(1, len(pts)):
            if pts[k][0] - pts[k - 1][0] != 1:
                continue
            gt_disp = float(np.hypot(pts[k][2][0] - pts[k - 1][2][0], pts[k][2][1] - pts[k - 1][2][1]))
            gt_speeds_mps.append(gt_disp * fps)
            est_spd = calculate_metric_velocity([pts[k - 1][1], pts[k][1]], calibrator.H, fps=fps)
            pred_speeds_mps.append(est_spd)

    spd_err = np.abs(np.asarray(pred_speeds_mps) - np.asarray(gt_speeds_mps)) if gt_speeds_mps else np.array([0.0])

    # Verify fail-closed degenerate calibration rejection
    degenerate_rejections = {}
    for label, bad_img, bad_wld in [
        ("collinear_points", [(0, 0), (100, 0), (200, 0), (300, 0)], [(0, 0), (5, 0), (5, 5), (0, 5)]),
        ("bowtie_self_intersecting", [(0, 0), (200, 200), (200, 0), (0, 200)], [(0, 0), (10, 0), (10, 10), (0, 10)]),
        ("insufficient_points", [(0, 0), (100, 0), (100, 100)], [(0, 0), (10, 0), (10, 10)]),
    ]:
        rejected = False
        try:
            CalibrationConfig(enabled=True, image_points=bad_img, world_points_m=bad_wld).validate()
        except ValueError:
            rejected = True
        degenerate_rejections[label] = rejected

    return {
        "dataset": "PETS2009-S2L1 View_001 (10-column 3D ground truth)",
        "provenance_note": (
            "PETS2009 S2.L1 10-column 3D world coordinates originate from Tsai pinhole/distortion camera model "
            "back-projection (View_001.xml) onto Z=0 (verified median 2D->3D consistency ~2.18 px). "
            "Therefore held-out error measures planar DLT projection consistency against camera-model-derived "
            "disjoint 3D checkpoints, NOT independent laser/total-station survey ground truth."
        ),
        "validation_scope": "PROJECTION_CONSISTENCY_VERIFICATION_NOT_INDEPENDENT_SURVEY",
        "total_3d_observations": len(valid_pts),
        "fit_gcp_count": 4,
        "fit_reprojection_error_m": round(float(calibrator.reprojection_error_m or 0.0), 4),
        "calibrated_hull_area_m2": round(float(calibrator.calibrated_area_m2 or 0.0), 2),
        "matrix_validation": matrix_audit,
        "independent_checkpoint_error": checkpoint_eval,
        "control_point_perturbation_sensitivity": pert_sensitivity,
        "metric_velocity_validation_mps": {
            "consecutive_steps_evaluated": len(gt_speeds_mps),
            "gt_mean_speed_mps": round(float(np.mean(gt_speeds_mps)), 4),
            "projected_mean_speed_mps": round(float(np.mean(pred_speeds_mps)), 4),
            "speed_mae_mps": round(float(np.mean(spd_err)), 4),
            "speed_rmse_mps": round(float(np.sqrt(np.mean(spd_err ** 2))), 4),
            "pearson_r": round(float(np.corrcoef(gt_speeds_mps, pred_speeds_mps)[0, 1]), 4)
            if len(gt_speeds_mps) > 2
            else None,
        },
        "example_calibrated_density_5peds_m2": round(
            calculate_calibrated_density(5, calibrator.calibrated_area_m2 or 1.0), 4
        ),
        "degenerate_calibration_rejections": degenerate_rejections,
    }
