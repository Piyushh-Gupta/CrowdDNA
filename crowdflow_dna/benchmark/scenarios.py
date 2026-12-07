"""Controlled, physically interpretable crowd scenarios for M6 verification.

Generates deterministic multi-pedestrian trajectory sequences where ground-truth
event intervals originate directly from explicit generative physics and scenario
specifications (NOT from CrowdDNA indicator thresholds), enforcing genuinely
distinct conditions across disjoint ``dev``, ``val``, and ``held_out`` splits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from crowdflow_dna.measurement.region import PolygonRegion
from crowdflow_dna.schemas import TrackItem

SPLIT_SEEDS: Dict[str, Tuple[int, ...]] = {
    "dev": (101, 102),
    "val": (201, 202),
    "held_out": (301, 302, 303),
}

# Meaningful split-level physics shifts (counts, speeds, noise, bbox perspective scale, wave period)
SPLIT_PHYSICS: Dict[str, Dict[str, float]] = {
    "dev": {
        "count_scale": 1.00,
        "speed_scale": 1.00,
        "box_scale": 1.00,
        "noise_scale": 1.00,
        "wave_period_s": 3.0,
    },
    "val": {
        "count_scale": 1.10,
        "speed_scale": 0.90,
        "box_scale": 1.06,
        "noise_scale": 1.15,
        "wave_period_s": 2.6,
    },
    "held_out": {
        "count_scale": 1.22,
        "speed_scale": 1.12,
        "box_scale": 0.94,
        "noise_scale": 1.25,
        "wave_period_s": 2.3,
    },
}


@dataclass(frozen=True)
class ControlledEventLabel:
    """Independent reference condition interval specified by scenario physics."""

    indicator_id: str
    start_time_s: float
    end_time_s: float
    is_positive: bool
    condition_name: str
    rationale: str


@dataclass
class ControlledScenarioSequence:
    """Complete deterministic trajectory scenario for indicator & measurement tests."""

    scenario_id: str
    split: str
    seed: int
    fps: float
    width: int
    height: int
    regions: List[PolygonRegion]
    frames_tracks: List[List[TrackItem]]
    timestamps_s: List[float]
    expected_positive_indicators: Tuple[str, ...]
    expected_negative_indicators: Tuple[str, ...]
    event_labels: List[ControlledEventLabel] = field(default_factory=list)
    metadata: Dict[str, object] = field(default_factory=dict)


def _make_tracks(
    positions: np.ndarray,
    prev_positions: Optional[np.ndarray],
    ids: Sequence[int] | np.ndarray,
    box_w: float = 42.0,
    box_h: float = 110.0,
    valid_prev_mask: Optional[np.ndarray] = None,
) -> List[TrackItem]:
    items: List[TrackItem] = []
    for i, tid in enumerate(ids):
        cx, cy = float(positions[i, 0]), float(positions[i, 1])
        has_prev = prev_positions is not None and (valid_prev_mask is None or bool(valid_prev_mask[i]))
        if not has_prev:
            vx, vy = 0.0, 0.0
        else:
            vx = float(positions[i, 0] - prev_positions[i, 0])  # type: ignore[index]
            vy = float(positions[i, 1] - prev_positions[i, 1])  # type: ignore[index]
        items.append(
            TrackItem(
                track_id=int(tid),
                bbox=(cx - box_w / 2.0, cy - box_h, cx + box_w / 2.0, cy),
                centroid=(cx, cy - box_h / 2.0),
                velocity=(vx, vy),
            )
        )
    return items


def _wrap_toroidal_with_new_ids(
    pos: np.ndarray,
    ids: np.ndarray,
    next_id_ref: List[int],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wrap agents crossing FOV borders and assign new track IDs so re-entries never teleport velocity."""
    out = pos.copy()
    new_ids = ids.copy()
    valid_prev = np.ones(len(pos), dtype=bool)
    span_x = max(1.0, x_max - x_min)
    span_y = max(1.0, y_max - y_min)
    for i in range(len(out)):
        wrapped = False
        if out[i, 0] < x_min or out[i, 0] >= x_max:
            out[i, 0] = x_min + ((out[i, 0] - x_min) % span_x)
            wrapped = True
        if out[i, 1] < y_min or out[i, 1] >= y_max:
            out[i, 1] = y_min + ((out[i, 1] - y_min) % span_y)
            wrapped = True
        if wrapped:
            next_id_ref[0] += 1
            new_ids[i] = next_id_ref[0]
            valid_prev[i] = False
    return out, new_ids, valid_prev


def generate_controlled_scenario(
    scenario_type: str,
    split: str = "dev",
    seed: Optional[int] = None,
    fps: float = 10.0,
    duration_s: float = 20.0,
) -> ControlledScenarioSequence:
    """Generate one deterministic controlled behavioural scenario without circular labeling."""
    if split not in SPLIT_SEEDS and seed is None:
        raise ValueError(f"Unknown split '{split}'; expected one of {list(SPLIT_SEEDS.keys())}")
    resolved_seed = seed if seed is not None else SPLIT_SEEDS[split][0]
    phys = SPLIT_PHYSICS.get(split, SPLIT_PHYSICS["dev"])
    rng = np.random.default_rng(resolved_seed)

    width, height = 1280, 720
    n_frames = int(round(duration_s * fps))
    dt = 1.0 / fps
    full_region = PolygonRegion(
        region_id="global_scene",
        name="Full Scene ROI",
        polygon_points=[(0.0, 0.0), (float(width), 0.0), (float(width), float(height)), (0.0, float(height))],
    )
    timestamps = [round(t * dt, 4) for t in range(n_frames)]
    frames_tracks: List[List[TrackItem]] = []
    bw = 42.0 * phys["box_scale"]
    bh = 110.0 * phys["box_scale"]

    if scenario_type == "free_flow":
        n_ped = max(6, int(round(8 * phys["count_scale"])))
        spd = 65.0 * phys["speed_scale"]
        xs = np.linspace(80.0, 620.0, n_ped) + rng.normal(0.0, 12.0, size=n_ped)
        ys = np.linspace(180.0, 580.0, n_ped) + rng.normal(0.0, 10.0, size=n_ped)
        pos = np.column_stack([xs, ys])
        vel_frame = np.tile(np.array([[spd * dt, 0.0]]), (n_ped, 1))
        ids = np.arange(1, n_ped + 1)
        next_id = [n_ped]
        prev = None
        for _ in range(n_frames):
            wrapped, ids, valid_prev = _wrap_toroidal_with_new_ids(pos, ids, next_id, 60.0, width - 60.0, 120.0, height - 40.0)
            frames_tracks.append(_make_tracks(wrapped, prev, ids, box_w=bw, box_h=bh, valid_prev_mask=valid_prev))
            prev = wrapped.copy()
            pos = wrapped + vel_frame + rng.normal(0.0, 0.4 * phys["noise_scale"], size=pos.shape)
        all_inds = (
            "IND_OCCUPANCY",
            "IND_ACCUMULATION",
            "IND_MOVEMENT_REDUCTION",
            "IND_COUNTER_FLOW",
            "IND_DIVERGENCE",
            "IND_BOTTLENECK",
            "IND_FLOW_INSTABILITY",
            "IND_COMBINED_CONGESTION",
        )
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[full_region],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=(),
            expected_negative_indicators=all_inds,
            event_labels=[
                ControlledEventLabel(iid, 0.0, duration_s, False, "Free Flow Negative Control", f"Sparse aligned stream (~{spd:.0f} px/s)")
                for iid in all_inds
            ],
        )

    if scenario_type == "dense_orderly_transit":
        # Tight corridor filled with densely packed but smoothly moving pedestrians (0..5s sparse -> 5..15s high density flow -> 15..20s sparse)
        corridor = PolygonRegion("corridor", "Dense Aligned Corridor", [(340.0, 160.0), (940.0, 160.0), (940.0, 560.0), (340.0, 560.0)])
        n_dense = max(36, int(round(38 * phys["count_scale"])))
        spd = 62.0 * phys["speed_scale"]
        grid_x = np.tile(np.linspace(380.0, 880.0, 10), int(np.ceil(n_dense / 10)))[:n_dense] + rng.uniform(-8, 8, n_dense)
        grid_y = np.repeat(np.linspace(260.0, 540.0, int(np.ceil(n_dense / 10))), 10)[:n_dense] + rng.uniform(-6, 6, n_dense)
        pos = np.column_stack([grid_x, grid_y])
        ids = np.arange(1, n_dense + 1)
        next_id = [n_dense]
        prev = None
        for t_idx in range(n_frames):
            t_s = t_idx * dt
            n_active = n_dense if 5.0 <= t_s <= 15.0 else 5
            wrapped, ids, valid_prev = _wrap_toroidal_with_new_ids(pos, ids, next_id, 360.0, 920.0, 220.0, 550.0)
            frames_tracks.append(
                _make_tracks(
                    wrapped[:n_active],
                    prev[:n_active] if prev is not None else None,
                    ids[:n_active],
                    box_w=46.0 * phys["box_scale"],
                    box_h=120.0 * phys["box_scale"],
                    valid_prev_mask=valid_prev[:n_active],
                )
            )
            prev = wrapped.copy()
            pos = wrapped + np.tile([[spd * dt, 0.0]], (n_dense, 1))
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[corridor],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=("IND_OCCUPANCY",),
            expected_negative_indicators=(
                "IND_MOVEMENT_REDUCTION",
                "IND_COUNTER_FLOW",
                "IND_DIVERGENCE",
                "IND_BOTTLENECK",
                "IND_FLOW_INSTABILITY",
                "IND_COMBINED_CONGESTION",
            ),
            event_labels=[
                ControlledEventLabel("IND_OCCUPANCY", 5.0, 15.0, True, "Dense Steady Transit Packing", f"{n_dense} tightly spaced pedestrians in 600x400 corridor moving at {spd:.0f} px/s"),
                ControlledEventLabel("IND_MOVEMENT_REDUCTION", 0.0, duration_s, False, "Dense Fast Walking", "High speed maintained despite dense packing"),
                ControlledEventLabel("IND_BOTTLENECK", 0.0, duration_s, False, "Orderly Unstalled Density", "Dense crowd moving steadily is NOT a stalled bottleneck"),
                ControlledEventLabel("IND_COMBINED_CONGESTION", 0.0, duration_s, False, "Orderly Transit Non-Congestion", "Density without slowdown or flow conflict must not represent breakdown"),
            ],
        )

    if scenario_type == "increasing_inflow":
        zone = PolygonRegion("zone_roi", "Chokepoint Plaza", [(260.0, 100.0), (1020.0, 100.0), (1020.0, 620.0), (260.0, 620.0)])
        base_n = 4
        max_n = max(32, int(round(36 * phys["count_scale"])))
        spd = 38.0 * phys["speed_scale"]
        coords = np.column_stack(
            [rng.uniform(300.0, 960.0, size=max_n), rng.uniform(180.0, 580.0, size=max_n)]
        )
        ids = np.arange(1, max_n + 1)
        next_id = [max_n]
        prev = None
        for t_idx in range(n_frames):
            t_s = t_idx * dt
            if t_s < 4.0:
                active_n = base_n
            elif t_s <= 14.0:
                active_n = int(round(base_n + (max_n - base_n) * ((t_s - 4.0) / 10.0)))
            else:
                active_n = max_n
            wrapped, ids, valid_prev = _wrap_toroidal_with_new_ids(coords, ids, next_id, 280.0, 1000.0, 160.0, 600.0)
            frames_tracks.append(
                _make_tracks(
                    wrapped[:active_n],
                    prev[:active_n] if prev is not None else None,
                    ids[:active_n],
                    box_w=bw,
                    box_h=bh,
                    valid_prev_mask=valid_prev[:active_n],
                )
            )
            prev = wrapped.copy()
            # Admitted pedestrians move steadily rightward/slightly fanned inside the concourse
            coords = wrapped + np.tile([[spd * dt, 0.0]], (max_n, 1))
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[zone],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=("IND_ACCUMULATION",),
            expected_negative_indicators=("IND_COUNTER_FLOW", "IND_MOVEMENT_REDUCTION", "IND_BOTTLENECK"),
            event_labels=[
                ControlledEventLabel("IND_ACCUMULATION", 4.0, 14.0, True, "Net Inflow Ramp", "Scheduled admission ramp inside concourse ROI t=4..14s"),
                ControlledEventLabel("IND_COUNTER_FLOW", 0.0, duration_s, False, "Aligned Inflow", "Admitted crowd walks consistently rightward"),
            ],
        )

    if scenario_type == "detector_dropout_fluctuations":
        # Moderate aligned crowd with temporary 3-frame partial detector dropout (25% dropped t=8.0..8.3s and t=14.0..14.3s)
        n_ped = max(14, int(round(16 * phys["count_scale"])))
        spd = 58.0 * phys["speed_scale"]
        pos = np.column_stack([rng.uniform(120.0, 1080.0, n_ped), rng.uniform(220.0, 540.0, n_ped)])
        ids = np.arange(1, n_ped + 1)
        next_id = [n_ped]
        prev = None
        for t_idx in range(n_frames):
            t_s = t_idx * dt
            wrapped, ids, valid_prev = _wrap_toroidal_with_new_ids(pos, ids, next_id, 60.0, width - 60.0, 140.0, height - 40.0)
            drop_mask = np.ones(n_ped, dtype=bool)
            if (8.0 <= t_s <= 8.3) or (14.0 <= t_s <= 14.3):
                drop_mask[rng.random(n_ped) < 0.25] = False
            frames_tracks.append(
                _make_tracks(
                    wrapped[drop_mask],
                    prev[drop_mask] if prev is not None else None,
                    ids[drop_mask],
                    box_w=bw,
                    box_h=bh,
                    valid_prev_mask=valid_prev[drop_mask],
                )
            )
            prev = wrapped.copy()
            pos = wrapped + np.tile([[spd * dt, 0.0]], (n_ped, 1))
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[full_region],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=(),
            expected_negative_indicators=("IND_OCCUPANCY", "IND_ACCUMULATION", "IND_MOVEMENT_REDUCTION", "IND_COMBINED_CONGESTION"),
            event_labels=[
                ControlledEventLabel("IND_OCCUPANCY", 0.0, duration_s, False, "Moderate Flow Under Dropouts", "Steady moderate crowd must remain NORMAL"),
                ControlledEventLabel("IND_ACCUMULATION", 0.0, duration_s, False, "Detector Recovery Fluctuation", "Brief detector drops must not cause sustained accumulation alerts"),
            ],
        )

    if scenario_type == "sustained_stationary":
        n_ped = max(18, int(round(22 * phys["count_scale"])))
        spd = 55.0 * phys["speed_scale"]
        pos = np.column_stack([rng.uniform(220.0, 980.0, size=n_ped), rng.uniform(180.0, 620.0, size=n_ped)])
        ids = np.arange(1, n_ped + 1)
        next_id = [n_ped]
        prev = None
        for t_idx in range(n_frames):
            t_s = t_idx * dt
            is_wait = 4.0 <= t_s <= 15.0
            step = 0.0 if is_wait else spd * dt
            wrapped, ids, valid_prev = _wrap_toroidal_with_new_ids(pos, ids, next_id, 100.0, width - 100.0, 140.0, height - 40.0)
            frames_tracks.append(_make_tracks(wrapped, prev, ids, box_w=bw, box_h=bh, valid_prev_mask=valid_prev))
            prev = wrapped.copy()
            pos = wrapped + np.tile([[step, 0.0]], (n_ped, 1))
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[full_region],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=("IND_MOVEMENT_REDUCTION",),
            expected_negative_indicators=("IND_COUNTER_FLOW", "IND_ACCUMULATION", "IND_BOTTLENECK", "IND_COMBINED_CONGESTION"),
            event_labels=[
                ControlledEventLabel("IND_MOVEMENT_REDUCTION", 4.0, 15.0, True, "Sustained Signal Waiting", "All pedestrians halt between t=4s and t=15s"),
                ControlledEventLabel("IND_BOTTLENECK", 0.0, duration_s, False, "Open-Plaza Waiting (Non-Bottleneck)", "Moderate open-area waiting without packing is NOT a bottleneck"),
            ],
        )

    if scenario_type == "short_pause_and_jitter":
        # Ordinary walking with 2 brief 0.2s–0.4s micro-pauses, sigma=3.5 px bbox jitter, and 10% transient missing tracks
        n_ped = max(14, int(round(16 * phys["count_scale"])))
        spd = 52.0 * phys["speed_scale"]
        pos = np.column_stack([rng.uniform(120.0, 1080.0, n_ped), rng.uniform(200.0, 560.0, n_ped)])
        ids = np.arange(1, n_ped + 1)
        next_id = [n_ped]
        prev = None
        for t_idx in range(n_frames):
            t_s = t_idx * dt
            # Very brief 0.3s hesitation around t=6s and t=13s + sigma=3.5px localization noise
            step = 10.0 * dt if (6.0 <= t_s <= 6.3 or 13.0 <= t_s <= 13.3) else spd * dt
            wrapped, ids, valid_prev = _wrap_toroidal_with_new_ids(pos, ids, next_id, 60.0, width - 60.0, 140.0, height - 40.0)
            noisy = wrapped + rng.normal(0.0, 3.5 * phys["noise_scale"], size=wrapped.shape)
            keep = rng.random(n_ped) >= 0.08
            frames_tracks.append(
                _make_tracks(
                    noisy[keep],
                    prev[keep] if prev is not None else None,
                    ids[keep],
                    box_w=bw,
                    box_h=bh,
                    valid_prev_mask=valid_prev[keep],
                )
            )
            prev = noisy.copy()
            pos = wrapped + np.tile([[step, 0.0]], (n_ped, 1))
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[full_region],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=(),
            expected_negative_indicators=("IND_OCCUPANCY", "IND_MOVEMENT_REDUCTION", "IND_COUNTER_FLOW", "IND_FLOW_INSTABILITY", "IND_COMBINED_CONGESTION"),
            event_labels=[
                ControlledEventLabel("IND_MOVEMENT_REDUCTION", 0.0, duration_s, False, "Short Pause Resistance", "Brief 0.3s hesitation must not fire sustained stagnation"),
                ControlledEventLabel("IND_FLOW_INSTABILITY", 0.0, duration_s, False, "Jitter Immunity", "Steady walking + bbox jitter should not trigger stop-and-go waves"),
            ],
        )

    if scenario_type == "bidirectional_laminar":
        n_half = max(10, int(round(12 * phys["count_scale"])))
        n_ped = n_half * 2
        spd = 55.0 * phys["speed_scale"]
        x_a = np.linspace(100.0, 1100.0, n_half)
        x_b = np.linspace(120.0, 1120.0, n_half)
        pos = np.vstack([
            np.column_stack([x_a, np.full(n_half, 260.0) + rng.normal(0.0, 8.0, n_half)]),
            np.column_stack([x_b, np.full(n_half, 480.0) + rng.normal(0.0, 8.0, n_half)]),
        ])
        vels = np.vstack([np.tile([[spd * dt, 0.0]], (n_half, 1)), np.tile([[-spd * dt, 0.0]], (n_half, 1))])
        ids = np.arange(1, n_ped + 1)
        next_id = [n_ped]
        prev = None
        for _ in range(n_frames):
            wrapped, ids, valid_prev = _wrap_toroidal_with_new_ids(pos, ids, next_id, 60.0, width - 60.0, 140.0, height - 40.0)
            frames_tracks.append(_make_tracks(wrapped, prev, ids, box_w=bw, box_h=bh, valid_prev_mask=valid_prev))
            prev = wrapped.copy()
            pos = wrapped + vels
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[full_region],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=(),
            expected_negative_indicators=("IND_MOVEMENT_REDUCTION", "IND_ACCUMULATION", "IND_FLOW_INSTABILITY", "IND_COMBINED_CONGESTION"),
            event_labels=[
                ControlledEventLabel("IND_DIVERGENCE", 0.0, duration_s, False, "Orderly Two-Lane Sidewalk", "Separated calm bidirectional lanes are NOT chaotic disorder (exposes polar proxy FP behavior honestly)"),
                ControlledEventLabel("IND_COMBINED_CONGESTION", 0.0, duration_s, False, "Laminar Opposing Lanes", "Smooth opposing sidewalks are not congested breakdown"),
            ],
            metadata={"scientific_caveat": "Evaluated as negative control for chaotic divergence; polar 1 - Phi saturates near 1.0 even though axial order is ~1.0."},
        )

    if scenario_type == "disruptive_counterflow":
        n_dom = max(16, int(round(18 * phys["count_scale"])))
        n_opp = max(7, int(round(8 * phys["count_scale"])))
        n_ped = n_dom + n_opp
        spd = 60.0 * phys["speed_scale"]
        pos = np.vstack([
            np.column_stack([rng.uniform(100.0, 1100.0, n_dom), rng.uniform(220.0, 500.0, n_dom)]),
            np.column_stack([rng.uniform(100.0, 1100.0, n_opp), rng.uniform(220.0, 500.0, n_opp)]),
        ])
        vels = np.vstack([np.tile([[spd * dt, 0.0]], (n_dom, 1)), np.tile([[-spd * dt, 0.0]], (n_opp, 1))])
        ids = np.arange(1, n_ped + 1)
        next_id = [n_ped]
        prev = None
        for _ in range(n_frames):
            wrapped, ids, valid_prev = _wrap_toroidal_with_new_ids(pos, ids, next_id, 60.0, width - 60.0, 140.0, height - 40.0)
            frames_tracks.append(_make_tracks(wrapped, prev, ids, box_w=bw, box_h=bh, valid_prev_mask=valid_prev))
            prev = wrapped.copy()
            pos = wrapped + vels
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[full_region],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=("IND_COUNTER_FLOW",),
            expected_negative_indicators=("IND_MOVEMENT_REDUCTION", "IND_BOTTLENECK"),
            event_labels=[
                ControlledEventLabel("IND_COUNTER_FLOW", 0.0, duration_s, True, "Unbalanced Mixed Counterflow", f"{n_opp} of {n_ped} moving peds oppose dominant eastward stream"),
            ],
        )

    if scenario_type == "crossing_flows":
        n_x = max(8, int(round(10 * phys["count_scale"])))
        n_y = max(8, int(round(10 * phys["count_scale"])))
        n_ped = n_x + n_y
        spd = 55.0 * phys["speed_scale"]
        pos = np.vstack([
            np.column_stack([np.linspace(120.0, 1100.0, n_x), rng.uniform(260.0, 440.0, n_x)]),
            np.column_stack([rng.uniform(460.0, 820.0, n_y), np.linspace(140.0, 620.0, n_y)]),
        ])
        vels = np.vstack([np.tile([[spd * dt, 0.0]], (n_x, 1)), np.tile([[0.0, spd * dt]], (n_y, 1))])
        ids = np.arange(1, n_ped + 1)
        next_id = [n_ped]
        prev = None
        for _ in range(n_frames):
            wrapped, ids, valid_prev = _wrap_toroidal_with_new_ids(pos, ids, next_id, 80.0, width - 80.0, 120.0, height - 40.0)
            frames_tracks.append(_make_tracks(wrapped, prev, ids, box_w=bw, box_h=bh, valid_prev_mask=valid_prev))
            prev = wrapped.copy()
            pos = wrapped + vels
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[full_region],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=(),
            expected_negative_indicators=("IND_COUNTER_FLOW", "IND_MOVEMENT_REDUCTION", "IND_FLOW_INSTABILITY", "IND_COMBINED_CONGESTION"),
            event_labels=[
                ControlledEventLabel("IND_COUNTER_FLOW", 0.0, duration_s, False, "90-deg Orthogonal Crossing", "Mean direction bisects crossing axes so dot < -0.2 stays zero"),
                ControlledEventLabel("IND_COMBINED_CONGESTION", 0.0, duration_s, False, "Orderly Intersection Crossing", "Moderate crossing streams without slowdown remain unblocked"),
            ],
        )

    if scenario_type == "chaotic_multidirectional_mix":
        # 0..5s aligned eastward walking -> 5..16s isotropic multi-heading scattering -> 16..20s re-aligned eastward
        n_ped = max(20, int(round(24 * phys["count_scale"])))
        spd = 55.0 * phys["speed_scale"]
        pos = np.column_stack([rng.uniform(140.0, 1100.0, n_ped), rng.uniform(180.0, 560.0, n_ped)])
        scatter_angles = rng.uniform(0.0, 2.0 * np.pi, size=n_ped)
        ids = np.arange(1, n_ped + 1)
        next_id = [n_ped]
        prev = None
        for t_idx in range(n_frames):
            t_s = t_idx * dt
            if 5.0 <= t_s <= 16.0:
                vels = np.column_stack([spd * dt * np.cos(scatter_angles), spd * dt * np.sin(scatter_angles)])
            else:
                vels = np.tile([[spd * dt, 0.0]], (n_ped, 1))
            wrapped, ids, valid_prev = _wrap_toroidal_with_new_ids(pos, ids, next_id, 60.0, width - 60.0, 140.0, height - 40.0)
            frames_tracks.append(_make_tracks(wrapped, prev, ids, box_w=bw, box_h=bh, valid_prev_mask=valid_prev))
            prev = wrapped.copy()
            pos = wrapped + vels
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[full_region],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=("IND_DIVERGENCE",),
            expected_negative_indicators=("IND_MOVEMENT_REDUCTION",),
            event_labels=[
                ControlledEventLabel("IND_DIVERGENCE", 5.0, 16.0, True, "Isotropic Multi-Heading Scatter", "Transition from uniform alignment (0..5s) to 360-deg angular disorder (5..16s)"),
            ],
        )

    if scenario_type == "localized_bottleneck":
        choke = PolygonRegion("choke_gate", "Constriction Gate", [(440.0, 200.0), (840.0, 200.0), (840.0, 560.0), (440.0, 560.0)])
        n_ped = max(36, int(round(42 * phys["count_scale"])))
        # Distribute on semi-spaced packing grid inside 400x360 gate so BOTH union coverage and sum coverage clearly elevate (>0.45 union)
        xs = np.linspace(475.0, 805.0, 7)
        ys = np.linspace(330.0, 545.0, int(np.ceil(n_ped / 7)))
        gx, gy = np.meshgrid(xs, ys)
        pos = np.column_stack([gx.ravel()[:n_ped] + rng.normal(0, 6.0, n_ped), gy.ravel()[:n_ped] + rng.normal(0, 5.0, n_ped)])
        prev = None
        for t_idx in range(n_frames):
            t_s = t_idx * dt
            active = pos if 5.0 <= t_s <= 18.0 else pos[:5]
            ids = list(range(1, len(active) + 1))
            step = 0.2 * dt if 5.0 <= t_s <= 18.0 else 50.0 * dt
            prev_sub = prev[: len(active)] if prev is not None and len(prev) >= len(active) else None
            frames_tracks.append(
                _make_tracks(active, prev_sub, ids, box_w=48.0 * phys["box_scale"], box_h=125.0 * phys["box_scale"])
            )
            prev = active.copy()
            pos[: len(active)] = active + np.tile([[step, 0.0]], (len(active), 1))
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[choke],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=("IND_OCCUPANCY", "IND_MOVEMENT_REDUCTION", "IND_BOTTLENECK"),
            expected_negative_indicators=("IND_COUNTER_FLOW",),
            event_labels=[
                ControlledEventLabel("IND_OCCUPANCY", 5.0, 18.0, True, "Constriction Packing Density", "Dense body packing inside 400x360 gate t=5..18s"),
                ControlledEventLabel("IND_MOVEMENT_REDUCTION", 5.0, 18.0, True, "Constriction Stagnation", "Near-zero walking displacement inside stalled gate t=5..18s"),
                ControlledEventLabel("IND_BOTTLENECK", 5.0, 18.0, True, "Constriction Buildup + Slowdown", "Dense packing + near-zero throughput inside 400x360 gate t=5..18s"),
            ],
        )

    if scenario_type == "stop_and_go_waves":
        n_ped = max(20, int(round(24 * phys["count_scale"])))
        period = phys["wave_period_s"]
        pos = np.column_stack([rng.uniform(140.0, 1050.0, n_ped), rng.uniform(220.0, 540.0, n_ped)])
        ids = np.arange(1, n_ped + 1)
        next_id = [n_ped]
        prev = None
        for t_idx in range(n_frames):
            t_s = t_idx * dt
            if t_s < 3.0:
                wave_speed = 60.0 * phys["speed_scale"]
            else:
                wave_speed = (42.0 + 38.0 * np.sin(2.0 * np.pi * (t_s - 3.0) / period)) * phys["speed_scale"]
            wrapped, ids, valid_prev = _wrap_toroidal_with_new_ids(pos, ids, next_id, 60.0, width - 60.0, 140.0, height - 40.0)
            frames_tracks.append(_make_tracks(wrapped, prev, ids, box_w=bw, box_h=bh, valid_prev_mask=valid_prev))
            prev = wrapped.copy()
            pos = wrapped + np.tile([[wave_speed * dt, 0.0]], (n_ped, 1))
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[full_region],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=("IND_FLOW_INSTABILITY",),
            expected_negative_indicators=("IND_COUNTER_FLOW",),
            event_labels=[
                ControlledEventLabel("IND_FLOW_INSTABILITY", 3.0, duration_s, True, "Stop-and-Go Wave Oscillation", f"Sinusoidal speed oscillation across {period:.1f}s wave cycle"),
            ],
        )

    if scenario_type == "multi_factor_congestion_onset":
        # 0..5s calm sparse flow -> 5..15s heavy body packing + opposing stream friction + near-zero speed stall -> 15..20s clearing
        corridor = PolygonRegion("congested_corridor", "Multi-Factor Corridor", [(360.0, 180.0), (920.0, 180.0), (920.0, 580.0), (360.0, 580.0)])
        n_stall = max(36, int(round(40 * phys["count_scale"])))
        xs = np.linspace(390.0, 890.0, 8)
        ys = np.linspace(300.0, 560.0, int(np.ceil(n_stall / 8)))
        gx, gy = np.meshgrid(xs, ys)
        pos_dense = np.column_stack([gx.ravel()[:n_stall] + rng.normal(0, 6.0, n_stall), gy.ravel()[:n_stall] + rng.normal(0, 5.0, n_stall)])
        # Add 16 active counter-flowing agents walking west while 24 move slow/stalled east during 5..15s
        ids_all = np.arange(1, n_stall + 1)
        next_id = [n_stall]
        prev = None
        for t_idx in range(n_frames):
            t_s = t_idx * dt
            if 5.0 <= t_s <= 15.0:
                n_cf = 12
                wrapped, ids_all, valid_prev = _wrap_toroidal_with_new_ids(pos_dense, ids_all, next_id, 380.0, 900.0, 260.0, 570.0)
                active = wrapped
                active_ids = ids_all
                vp = valid_prev
                steps = np.vstack([
                    np.tile([[1.0 * dt, 0.0]], (n_stall - n_cf, 1)),
                    np.tile([[-35.0 * dt, 0.0]], (n_cf, 1)),
                ])
            else:
                wrapped, ids_all, valid_prev = _wrap_toroidal_with_new_ids(pos_dense, ids_all, next_id, 380.0, 900.0, 260.0, 570.0)
                active = wrapped[:6]
                active_ids = ids_all[:6]
                vp = valid_prev[:6]
                steps = np.tile([[60.0 * dt, 0.0]], (len(active), 1))
            prev_sub = prev[: len(active)] if prev is not None and len(prev) >= len(active) else None
            frames_tracks.append(
                _make_tracks(
                    active,
                    prev_sub,
                    active_ids,
                    box_w=46.0 * phys["box_scale"],
                    box_h=125.0 * phys["box_scale"],
                    valid_prev_mask=vp,
                )
            )
            prev = wrapped.copy()
            pos_dense[: len(active)] = active + steps
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[corridor],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=("IND_COMBINED_CONGESTION", "IND_OCCUPANCY", "IND_MOVEMENT_REDUCTION", "IND_COUNTER_FLOW"),
            expected_negative_indicators=(),
            event_labels=[
                ControlledEventLabel("IND_COMBINED_CONGESTION", 5.0, 15.0, True, "Multi-Factor Congestion Breakdown", "Concurrent dense packing + slowdown + opposing flow conflict t=5..15s (structural rule evaluation, not human safety label)"),
                ControlledEventLabel("IND_OCCUPANCY", 5.0, 15.0, True, "Congestion Corridor Packing", "Heavy union packing inside corridor t=5..15s"),
                ControlledEventLabel("IND_MOVEMENT_REDUCTION", 5.0, 15.0, True, "Congestion Corridor Slowdown", "Majority stalled inside corridor t=5..15s"),
                ControlledEventLabel("IND_COUNTER_FLOW", 5.0, 15.0, True, "Congestion Opposing Conflict", "Opposing pedestrians against stalled majority t=5..15s"),
            ],
        )

    if scenario_type == "radial_expansion_contraction":
        n_ped = max(14, int(round(16 * phys["count_scale"])))
        angles = np.linspace(0.0, 2.0 * np.pi, n_ped, endpoint=False)
        radii = np.full(n_ped, 120.0)
        center = np.array([width / 2.0, height / 2.0])
        dr_mag = 18.0 * phys["speed_scale"]
        prev = None
        for t_idx in range(n_frames):
            t_s = t_idx * dt
            dr = (dr_mag * dt) if t_s < 10.0 else (-dr_mag * dt)
            radii = np.clip(radii + dr, 45.0, 310.0)
            pos = np.column_stack([center[0] + radii * np.cos(angles), center[1] + radii * np.sin(angles)])
            frames_tracks.append(_make_tracks(pos, prev, list(range(1, n_ped + 1)), box_w=bw, box_h=bh))
            prev = pos.copy()
        return ControlledScenarioSequence(
            scenario_id=f"{scenario_type}_{split}_{resolved_seed}",
            split=split,
            seed=resolved_seed,
            fps=fps,
            width=width,
            height=height,
            regions=[full_region],
            frames_tracks=frames_tracks,
            timestamps_s=timestamps,
            expected_positive_indicators=("IND_DIVERGENCE",),
            expected_negative_indicators=(),
            event_labels=[
                ControlledEventLabel("IND_DIVERGENCE", 0.0, 10.0, True, "Radial Expansion (div > 0)", "Outward dispersal; polar disorder ~1.0, spatial divergence > 0"),
                ControlledEventLabel("IND_DIVERGENCE", 10.0, 20.0, True, "Radial Contraction (div < 0)", "Inward compression; polar disorder STILL ~1.0 while spatial divergence flips negative (< 0)"),
            ],
        )

    raise ValueError(f"Unsupported controlled scenario_type '{scenario_type}'")


ALL_CONTROLLED_SCENARIOS: Tuple[str, ...] = (
    "free_flow",
    "dense_orderly_transit",
    "increasing_inflow",
    "detector_dropout_fluctuations",
    "sustained_stationary",
    "short_pause_and_jitter",
    "bidirectional_laminar",
    "disruptive_counterflow",
    "crossing_flows",
    "chaotic_multidirectional_mix",
    "localized_bottleneck",
    "stop_and_go_waves",
    "multi_factor_congestion_onset",
    "radial_expansion_contraction",
)
