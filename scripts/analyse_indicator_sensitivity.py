"""Indicator Threshold Sensitivity Analysis — Backlog Task A-06.

Conducts a systematic perturbation study of trigger thresholds for all 8 CrowdDNA
macroscopic indicators:
  1. IND_OCCUPANCY (High Local Occupancy)
  2. IND_ACCUMULATION (Crowd Accumulation)
  3. IND_MOVEMENT_REDUCTION (Movement Stagnation)
  4. IND_COUNTER_FLOW (Counter-Flow Intensity)
  5. IND_DIVERGENCE (Movement Divergence)
  6. IND_BOTTLENECK (Persistent Bottleneck)
  7. IND_FLOW_INSTABILITY (Flow Instability)
  8. IND_COMBINED_CONGESTION (Composite Congestion Warning)

Methodology:
- For each indicator, define nominal trigger thresholds (elevated, high, critical).
- Perturb thresholds by factors: -50%, -20%, 0% (nominal), +20%, +50%.
- Evaluate across a representative domain of 1,000 synthetic operational input states
  covering the full operating range of crowd dynamics measurements.
- Measure alert trigger rate (% non-NORMAL states: ELEVATED, HIGH, CRITICAL).
- Quantify sensitivity gradient: d(AlertRate)/d(Threshold) around nominal (±20%).
- Classify each indicator as HIGH SENSITIVITY (delta > 10%), MODERATE (5-10%), or ROBUST (< 5%).

Usage:
    python scripts/analyse_indicator_sensitivity.py
        --output data/experiments/diag/indicator_threshold_sensitivity.json

Outputs:
    Structured JSON with sensitivity metrics, perturbation tables, and classification.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crowdflow_dna.indicators.definitions import (  # noqa: E402
    CombinedCongestionIndicator,
    CounterFlowIndicator,
    CrowdAccumulationIndicator,
    FlowInstabilityIndicator,
    HighOccupancyIndicator,
    MovementDivergenceIndicator,
    MovementReductionIndicator,
    PersistentBottleneckIndicator,
)
from crowdflow_dna.indicators.schemas import (  # noqa: E402
    IndicatorState,
    IndicatorThresholds,
)
from crowdflow_dna.measurement.schemas import (  # noqa: E402
    DensityMeasurement,
    DensityMode,
    FrameCountMeasurement,
    MeasurementStatus,
    RegionMeasurement,
    WindowAggregateMeasurement,
)

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DEFAULT = ROOT / "data" / "experiments" / "diag" / "indicator_threshold_sensitivity.json"


def _generate_operational_domain(n_samples: int = 1000, seed: int = 42) -> List[Tuple[RegionMeasurement, WindowAggregateMeasurement, FrameCountMeasurement, DensityMeasurement]]:
    """Generate representative operational states covering normal to severe congestion."""
    rng = np.random.default_rng(seed)
    samples = []

    for i in range(n_samples):
        # Coverage proxy in [0.0, 1.0]
        coverage = float(rng.beta(2.0, 5.0))  # Skewed toward moderate densities
        ped_count = int(rng.integers(1, 100))
        stagnant_ratio = float(rng.uniform(0.0, 1.0))
        counterflow_ratio = float(rng.uniform(0.0, 0.8))
        order_param = float(rng.uniform(0.1, 1.0))
        slope = float(rng.normal(0.0, 1.5))

        region = RegionMeasurement(
            region_id="roi_test",
            region_name="Test Region",
            pedestrian_count=ped_count,
            occupancy_ratio=coverage,
            bbox_coverage_proxy=coverage,
            status=MeasurementStatus.VALID,
            pedestrian_ids=list(range(ped_count)),
            mean_speed_px_s=float(max(1.0, rng.normal(20.0, 10.0))),
            stagnant_ratio=stagnant_ratio,
            counterflow_ratio=counterflow_ratio,
            flow_order_param=order_param,
        )

        window = WindowAggregateMeasurement(
            start_frame=max(1, i - 30),
            end_frame=i + 1,
            start_time_s=float(max(1, i - 30)) * 0.04,
            end_time_s=float(i + 1) * 0.04,
            duration_s=1.2,
            total_frames_observed=30,
            expected_frames=30,
            status=MeasurementStatus.VALID,
            mean_count=float(ped_count),
            max_count=ped_count + 5,
            min_count=max(0, ped_count - 5),
            count_trend_slope=slope,
            mean_speed_px_s=float(max(1.0, rng.normal(20.0, 10.0))),
            speed_variance_px_s=float(rng.uniform(0.0, 50.0)),
            mean_flow_order_param=order_param,
            mean_stagnant_ratio=stagnant_ratio,
            mean_counterflow_ratio=counterflow_ratio,
        )

        fc = FrameCountMeasurement(
            frame_index=i + 1,
            timestamp_s=(i + 1) * 0.04,
            raw_detection_count=ped_count,
            active_track_count=ped_count,
            unique_ids_to_date=ped_count + 10,
            status=MeasurementStatus.VALID,
        )

        dens = DensityMeasurement(
            frame_index=i + 1,
            timestamp_s=(i + 1) * 0.04,
            mode=DensityMode.IMAGE_PROXY,
            status=MeasurementStatus.VALID,
            global_bbox_coverage=coverage,
            region_coverages={"roi_test": coverage},
        )

        samples.append((region, window, fc, dens))

    return samples


def _perturb_thresholds(base_th: IndicatorThresholds, factor: float) -> IndicatorThresholds:
    """Scale trigger thresholds by (1 + factor), maintaining hysteresis offsets."""
    mult = max(0.05, 1.0 + factor)
    elev = base_th.elevated_trigger * mult
    high = base_th.high_trigger * mult
    crit = base_th.critical_trigger * mult
    # Maintain proportional release thresholds
    elev_rel = elev * 0.75
    high_rel = high * 0.80
    crit_rel = crit * 0.85

    return IndicatorThresholds(
        elevated_trigger=round(elev, 4),
        high_trigger=round(high, 4),
        critical_trigger=round(crit, 4),
        elevated_release=round(elev_rel, 4),
        high_release=round(high_rel, 4),
        critical_release=round(crit_rel, 4),
        persistence_frames=1,  # 1 for instantaneous sensitivity evaluation
    )


def evaluate_indicator_sensitivity() -> Dict[str, Any]:
    """Run sensitivity analysis across all 8 indicators."""
    samples = _generate_operational_domain(n_samples=1000, seed=42)
    perturbation_factors = [-0.50, -0.20, 0.0, 0.20, 0.50]

    # Indicator constructors and base thresholds
    indicator_configs = [
        ("IND_OCCUPANCY", HighOccupancyIndicator),
        ("IND_ACCUMULATION", CrowdAccumulationIndicator),
        ("IND_MOVEMENT_REDUCTION", MovementReductionIndicator),
        ("IND_COUNTER_FLOW", CounterFlowIndicator),
        ("IND_DIVERGENCE", MovementDivergenceIndicator),
        ("IND_BOTTLENECK", PersistentBottleneckIndicator),
        ("IND_FLOW_INSTABILITY", FlowInstabilityIndicator),
        ("IND_COMBINED_CONGESTION", CombinedCongestionIndicator),
    ]

    results: Dict[str, Any] = {}

    for ind_id, cls in indicator_configs:
        default_ind = cls()
        base_th = default_ind.thresholds

        factor_metrics = {}
        for factor in perturbation_factors:
            th = _perturb_thresholds(base_th, factor)
            ind = cls(thresholds=th)

            alert_count = 0
            elevated_count = 0
            high_count = 0
            critical_count = 0

            for reg, win, fc, dens in samples:
                res = ind.evaluate(
                    region_id="roi_test",
                    frame_count=fc,
                    region_measurement=reg,
                    density_measurement=dens,
                    window_aggregate=win,
                )
                if res.state != IndicatorState.NORMAL and res.state != IndicatorState.INSUFFICIENT_DATA:
                    alert_count += 1
                if res.state == IndicatorState.ELEVATED:
                    elevated_count += 1
                elif res.state == IndicatorState.HIGH:
                    high_count += 1
                elif res.state == IndicatorState.CRITICAL:
                    critical_count += 1

            alert_rate = alert_count / len(samples)
            factor_label = f"{factor:+0.0%}"
            factor_metrics[factor_label] = {
                "factor": factor,
                "thresholds": {
                    "elevated": th.elevated_trigger,
                    "high": th.high_trigger,
                    "critical": th.critical_trigger,
                },
                "alert_rate_pct": round(alert_rate * 100.0, 2),
                "elevated_rate_pct": round(elevated_count / len(samples) * 100.0, 2),
                "high_rate_pct": round(high_count / len(samples) * 100.0, 2),
                "critical_rate_pct": round(critical_count / len(samples) * 100.0, 2),
            }

        nominal_rate = factor_metrics["+0%"]["alert_rate_pct"]
        minus20_rate = factor_metrics["-20%"]["alert_rate_pct"]
        plus20_rate = factor_metrics["+20%"]["alert_rate_pct"]
        delta_20 = round(abs(minus20_rate - plus20_rate) / 2.0, 2)

        if delta_20 > 10.0:
            classification = "HIGH_SENSITIVITY (requires precise empirical calibration)"
        elif delta_20 > 5.0:
            classification = "MODERATE_SENSITIVITY"
        else:
            classification = "ROBUST (alert rate stable under threshold variation)"

        results[ind_id] = {
            "indicator_id": ind_id,
            "nominal_thresholds": {
                "elevated": base_th.elevated_trigger,
                "high": base_th.high_trigger,
                "critical": base_th.critical_trigger,
            },
            "nominal_alert_rate_pct": nominal_rate,
            "delta_alert_rate_at_pm20pct": delta_20,
            "sensitivity_classification": classification,
            "perturbation_sweep": factor_metrics,
        }

    return results


def main() -> None:
    """CLI runner for indicator sensitivity analysis."""
    parser = argparse.ArgumentParser(description="Indicator threshold sensitivity analysis (Task A-06)")
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT, help="Output JSON path")
    args = parser.parse_args()

    print("[sensitivity] Running indicator threshold sensitivity analysis across 1,000 operational states...")
    results = evaluate_indicator_sensitivity()

    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary_doc = {
        "experiment_id": "EXP-INDICATOR-SENSITIVITY-001",
        "task_reference": "Backlog Task A-06: Indicator Threshold Sensitivity Analysis",
        "evaluation_domain": "1,000 synthetic operational crowd-measurement states",
        "perturbation_factors": [-0.50, -0.20, 0.0, 0.20, 0.50],
        "findings_summary": {
            ind: data["sensitivity_classification"] for ind, data in results.items()
        },
        "indicators": results,
    }

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(summary_doc, fh, indent=2)

    print("\n[sensitivity] Results Summary:")
    print("-" * 80)
    for ind, data in results.items():
        print(
            f"  {ind:<26s} | Nominal: {data['nominal_alert_rate_pct']:5.1f}% | "
            f"Delta ±20%: {data['delta_alert_rate_at_pm20pct']:4.1f}% | {data['sensitivity_classification']}"
        )
    print("-" * 80)
    print(f"[sensitivity] Saved detailed report to: {output_path}")


if __name__ == "__main__":
    main()
