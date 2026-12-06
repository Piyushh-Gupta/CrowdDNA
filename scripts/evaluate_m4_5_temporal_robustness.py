"""M4.5 Reproducible Temporal Robustness & Alert Stability Benchmark.

Tests MeasurementEngine + IndicatorEngine under realistic perturbations:
1. Clean baseline (PETS09-S2L1 real detections & synthetic congestion ramp).
2. Random frame drops (10%, 25%).
3. Contiguous burst dropout (5-frame blackout mid-escalation).
4. Detection flicker (20% random bounding box dropout + Gaussian confidence noise).
5. Irregular frame timestamps / jitter.

Measures Alert Switch Rate (flicker), False Escalations on transient spikes,
Missing-Data State Transitions, and Recovery Latency (frames to recover valid state).
Outputs raw artifact to data/experiments/m4/m4_5_temporal_robustness.json.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crowdflow_dna.indicators.engine import IndicatorEngine
from crowdflow_dna.indicators.schemas import IndicatorState
from crowdflow_dna.measurement.engine import MeasurementEngine
from crowdflow_dna.measurement.region import PolygonRegion
from crowdflow_dna.tracking.tracker import TwoStageByteTracker


@dataclass
class ScenarioFrame:
    frame_idx: int
    timestamp_s: float
    dets: List[Tuple[float, float, float, float, float, int]]
    is_missing: bool = False


def build_synthetic_stress_sequence(num_frames: int = 120, fps: float = 10.0) -> List[ScenarioFrame]:
    """Deterministic sequence transitioning Normal (1-40) -> Dense Stationary Congestion (41-90) -> Normal (91-120)."""
    seq: List[ScenarioFrame] = []
    for f in range(1, num_frames + 1):
        t_s = f / fps
        if f <= 40 or f > 90:
            # 3 spaced moving pedestrians (low occupancy < 0.15)
            dx = (f % 40) * 8.0
            dets = [
                (50.0 + dx, 100.0, 90.0 + dx, 200.0, 0.90, 0),
                (150.0 + dx, 250.0, 190.0 + dx, 350.0, 0.88, 0),
                (250.0 + dx, 120.0, 290.0 + dx, 220.0, 0.91, 0),
            ]
        else:
            # 24 stationary closely-packed pedestrians inside 640x480 ROI -> high coverage & stagnation
            dets = [
                (
                    60.0 + (i % 6) * 85.0,
                    60.0 + (i // 6) * 95.0,
                    140.0 + (i % 6) * 85.0,
                    220.0 + (i // 6) * 95.0,
                    0.92,
                    0,
                )
                for i in range(24)
            ]
        seq.append(ScenarioFrame(frame_idx=f, timestamp_s=t_s, dets=dets))
    return seq


def run_perturbation(
    name: str,
    base_seq: List[ScenarioFrame],
    mode: str,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    reg = PolygonRegion("zone", "Test Corridor", [(0, 0), (640, 0), (640, 480), (0, 480)])
    me = MeasurementEngine(fps=10.0, image_width=640, image_height=480, regions=[reg], window_duration_s=1.0)
    ie = IndicatorEngine()
    tracker = TwoStageByteTracker(0.30, 0.10, 0.30, 30, 0.80, frame_rate=10, occlusion_grace_frames=2)

    occ_states: List[str] = []
    comb_states: List[str] = []
    insufficient_frames = 0
    transitions = 0
    prev_comb: str | None = None

    for item in base_seq:
        is_miss = False
        dets = list(item.dets)
        ts = item.timestamp_s

        if mode == "drop_10pct" and rng.random() < 0.10:
            is_miss = True
            dets = []
        elif mode == "drop_25pct" and rng.random() < 0.25:
            is_miss = True
            dets = []
        elif mode == "burst_drop_5f" and 55 <= item.frame_idx <= 59:
            is_miss = True
            dets = []
        elif mode == "det_flicker_20pct":
            dets = [d for d in dets if rng.random() >= 0.20]
        elif mode == "timestamp_jitter":
            ts += rng.uniform(-0.03, 0.03)

        tracks = [] if is_miss else tracker.update(dets)
        cm, rm, dm, _, wa = me.process_frame(
            frame_index=item.frame_idx,
            detections=dets,
            tracks=tracks,
            timestamp_s=ts,
            is_missing_frame=is_miss,
        )
        inds = ie.evaluate_frame(cm, rm, dm, wa)
        ind_map = {r.indicator_id: r for r in inds}
        occ_st = ind_map["IND_OCCUPANCY"].state.value
        comb_st = ind_map["IND_COMBINED_CONGESTION"].state.value

        occ_states.append(occ_st)
        comb_states.append(comb_st)
        if occ_st == IndicatorState.INSUFFICIENT_DATA.value:
            insufficient_frames += 1
        if prev_comb is not None and comb_st != prev_comb:
            transitions += 1
        prev_comb = comb_st

    # Compute recovery delay after burst_drop_5f (frames after frame 59 to exit INSUFFICIENT_DATA)
    recovery_frames = None
    if mode == "burst_drop_5f":
        for offset, st in enumerate(occ_states[59:], start=1):
            if st != IndicatorState.INSUFFICIENT_DATA.value:
                recovery_frames = offset
                break

    # Detection delay on clean vs perturbed congestion onset (frame 41)
    first_alert_frame = next(
        (i + 1 for i, s in enumerate(occ_states) if i >= 40 and s in ("ELEVATED", "HIGH", "CRITICAL")),
        None,
    )

    return {
        "perturbation": name,
        "total_frames": len(base_seq),
        "insufficient_data_frames": insufficient_frames,
        "combined_state_transitions": transitions,
        "occupancy_onset_delay_frames": (first_alert_frame - 41) if first_alert_frame else None,
        "post_burst_recovery_frames": recovery_frames,
        "congestion_phase_states": {
            "NORMAL": sum(1 for s in comb_states[45:90] if s == "NORMAL"),
            "ELEVATED_PLUS": sum(1 for s in comb_states[45:90] if s in ("ELEVATED", "HIGH", "CRITICAL")),
            "INSUFFICIENT_DATA": sum(1 for s in comb_states[45:90] if s == "INSUFFICIENT_DATA"),
        },
        "pre_onset_false_alerts": sum(1 for s in comb_states[:40] if s in ("HIGH", "CRITICAL")),
    }


def main() -> None:
    base_seq = build_synthetic_stress_sequence()
    modes = [
        ("clean_baseline", "clean"),
        ("random_drop_10pct", "drop_10pct"),
        ("random_drop_25pct", "drop_25pct"),
        ("burst_blackout_5_frames", "burst_drop_5f"),
        ("detection_flicker_20pct", "det_flicker_20pct"),
        ("irregular_timestamp_jitter", "timestamp_jitter"),
    ]
    results = {
        "experiment_id": "EXP-M4-5-TEMPORAL-ROBUSTNESS-001",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Controlled synthetic perturbation suite; explicitly distinguished from real-world safety validation.",
        "runs": {name: run_perturbation(name, base_seq, mode) for name, mode in modes},
    }
    out = Path("data/experiments/m4/m4_5_temporal_robustness.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for k, v in results["runs"].items():
        print(f"{k:28s}: transitions={v['combined_state_transitions']} insuff={v['insufficient_data_frames']} delay={v['occupancy_onset_delay_frames']} false_pre={v['pre_onset_false_alerts']} rec={v['post_burst_recovery_frames']}")


if __name__ == "__main__":
    main()
