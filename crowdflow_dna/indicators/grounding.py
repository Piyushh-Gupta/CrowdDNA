"""M4.4 Indicator Scientific Grounding Specification and Evaluation Harness.

Provides:
- Auditable metadata catalog for all 8 CrowdDNA indicators (formulas, units,
  assumptions, failure cases, threshold provenance, proxy vs physical distinction).
- Window-level human consensus annotation & validation evaluator computing
  Precision, Recall, F1, False Positive Rate, False Alert Rate per minute,
  and Mean Detection Delay against independent human ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from crowdflow_dna.indicators.schemas import IndicatorResult, IndicatorState


@dataclass(frozen=True)
class IndicatorAuditSpec:
    """Scientific provenance and validation specification for one indicator."""

    indicator_id: str
    name: str
    formula: str
    input_features: List[str]
    unit: str
    assumptions: List[str]
    valid_operating_range: str
    missing_data_behavior: str
    known_failure_cases: List[str]
    is_physical_quantity: bool
    proxy_classification: str
    literature_references: List[str]
    threshold_provenance: str
    validation_status: str
    required_validation_evidence: str


INDICATOR_AUDIT_CATALOG: Dict[str, IndicatorAuditSpec] = {
    "IND_OCCUPANCY": IndicatorAuditSpec(
        indicator_id="IND_OCCUPANCY",
        name="High Local Occupancy",
        formula="union_mask(bbox_i for ped_i in ROI) / region_pixel_area (fallback: summed bbox area)",
        input_features=["region_measurement.bbox_union_coverage_proxy", "region_measurement.bbox_coverage_proxy"],
        unit="ratio [0.0, 1.0]",
        assumptions=[
            "Non-overlapping 2D bbox union approximates visual pixel screen occupancy better than summed boxes.",
            "Bounding boxes remain coarser than true human silhouette segmentation and never equal physical ped/m^2.",
        ],
        valid_operating_range="0.0 to 1.0 (uncalibrated pixel area fraction)",
        missing_data_behavior="Emits INSUFFICIENT_DATA; clears escalation streak; resets to NORMAL after 3 dropped frames.",
        known_failure_cases=[
            "Rectangular bounding-box union still overestimates true human silhouette area by background corners.",
            "Low camera pitch (<15 deg) foreshortening inflates foreground boxes near bottom frame edges.",
        ],
        is_physical_quantity=False,
        proxy_classification="Image-Space Bounding-Box Union Proxy (NOT silhouette occupancy or physical ped/m^2)",
        literature_references=[
            "Fruin, J. J. (1971). Pedestrian Planning and Design (conceptual LOS basis, adapted to pixels).",
        ],
        threshold_provenance="EXPERIMENTAL_HEURISTIC (m6.union: Elevated=0.28, High=0.45, Critical=0.62).",
        validation_status="REFERENCE_MEASUREMENT_EVALUATED (Human behavioural perception remains PENDING)",
        required_validation_evidence="Independent multi-rater congestion labels across >= 5 camera angles.",
    ),
    "IND_ACCUMULATION": IndicatorAuditSpec(
        indicator_id="IND_ACCUMULATION",
        name="Increasing Crowd Accumulation",
        formula="OLS linear regression slope dN/dt across valid frames in sliding window",
        input_features=["window_aggregate.count_trend_slope"],
        unit="ped/s",
        assumptions=[
            "Tracker maintains consistent detection recall across the 3s window.",
            "Camera ROI stays static.",
        ],
        valid_operating_range="-20.0 to +20.0 ped/s (requires >= 50% observed window frames)",
        missing_data_behavior="Emits INSUFFICIENT_DATA whenever valid window frames < min_required_frames.",
        known_failure_cases=[
            "Sudden detector recovery after occlusion looks like spurious positive accumulation.",
            "Unscaled to ROI area: +2 ped/s in small choke point != +2 ped/s in vast plaza.",
        ],
        is_physical_quantity=True,
        proxy_classification="Discrete Count Rate Proxy (depends on detector recall)",
        literature_references=[
            "Macroscopic continuity equation dN/dt = q_in - q_out (Helbing et al., Transportation Science 2005).",
        ],
        threshold_provenance="EXPERIMENTAL_HEURISTIC (Elevated=+1.0, High=+2.5, Critical=+4.0 ped/s; scale-dependent).",
        validation_status="UNVALIDATED_EXPERIMENTAL_HEURISTIC (Pending influx ground-truth labels)",
        required_validation_evidence="Evaluated against verified continuous inflow/outflow gate counts.",
    ),
    "IND_MOVEMENT_REDUCTION": IndicatorAuditSpec(
        indicator_id="IND_MOVEMENT_REDUCTION",
        name="Sustained Movement Reduction",
        formula="count(||v_i|| < 5.0 px/s) / pedestrian_count_in_region",
        input_features=["region_measurement.stagnant_ratio", "region_measurement.mean_speed_px_s"],
        unit="ratio [0.0, 1.0]",
        assumptions=[
            "Track velocities accurately reflect displacement per second (fixed in M4 via fps scaling).",
            "Stagnant cutoff 5.0 px/s corresponds to near-zero pedestrian walking speed.",
        ],
        valid_operating_range="0.0 to 1.0 (sensitive to perspective foreshortening near horizon)",
        missing_data_behavior="Emits INSUFFICIENT_DATA on MISSING_DATA frame status.",
        known_failure_cases=[
            "Distant pedestrians appear to move < 5 px/s even at normal walking speeds.",
            "Benign loitering or stationary queue triggers alerts indistinguishable from forced gridlock.",
        ],
        is_physical_quantity=False,
        proxy_classification="Image-Space Kinematic Proxy (px/s)",
        literature_references=[
            "Seyfried et al. (2005). Fundamental diagram of pedestrian movement.",
        ],
        threshold_provenance="EXPERIMENTAL_HEURISTIC (Elevated=0.40, High=0.65, Critical=0.85).",
        validation_status="UNVALIDATED_EXPERIMENTAL_HEURISTIC (Pending human-labeled stagnation consensus)",
        required_validation_evidence="Calibrated 3D ground velocity validation + queue annotation.",
    ),
    "IND_COUNTER_FLOW": IndicatorAuditSpec(
        indicator_id="IND_COUNTER_FLOW",
        name="Counter-Flow Intensity",
        formula="fraction of moving peds with (v_i / ||v_i||) . v_dom < -0.2",
        input_features=["region_measurement.counterflow_ratio", "region_measurement.flow_order_param"],
        unit="ratio [0.0, 1.0]",
        assumptions=[
            "A well-defined dominant flow direction exists (||mean_unit_v|| > 0.1).",
            "Corridor intersection involves at least 2 moving tracked pedestrians.",
        ],
        valid_operating_range="0.0 to 0.50 meaningful upper regime; bidirectional intersections",
        missing_data_behavior="Emits INSUFFICIENT_DATA when region measurement is invalid.",
        known_failure_cases=[
            "In isotropic plaza intersections (4-way scatter), dominant mean vector collapses near zero.",
            "Track ID swaps can corrupt instantaneous velocity directions.",
        ],
        is_physical_quantity=False,
        proxy_classification="Image-Space Directional Opposing Flow Index",
        literature_references=[
            "Helbing & Molnar (1995) Social Force bidirectional lane formation.",
        ],
        threshold_provenance="EXPERIMENTAL_HEURISTIC (Elevated=0.20, High=0.35, Critical=0.50).",
        validation_status="UNVALIDATED_EXPERIMENTAL_HEURISTIC (Pending bidirectional flow ground truth)",
        required_validation_evidence="Annotated opposing-stream corridor benchmarks.",
    ),
    "IND_DIVERGENCE": IndicatorAuditSpec(
        indicator_id="IND_DIVERGENCE",
        name="Directional Flow Disorder (Polar Proxy)",
        formula="1.0 - (||sum(v_i / ||v_i||)|| / N_moving) [polar disorder 1 - Phi, NOT div(v)]",
        input_features=["region_measurement.flow_order_param", "region_measurement.axial_order_param"],
        unit="index [0.0, 1.0]",
        assumptions=[
            "Unidirectional laminar flow has polar alignment Phi -> 1; bidirectional or scattering streams lower Phi -> 0.",
        ],
        valid_operating_range="0.0 to 1.0 (requires >= 2 moving pedestrians in region)",
        missing_data_behavior="Emits INSUFFICIENT_DATA on < 2 valid moving tracks or frame 0 warmup.",
        known_failure_cases=[
            "NOT spatial vector divergence div(v); calm 50/50 bidirectional streams produce Phi -> 0 (1 - Phi -> CRITICAL) despite orderly lane formation.",
            "Two pedestrians casually walking in perpendicular directions yields 0.29 disorder even at zero density.",
        ],
        is_physical_quantity=False,
        proxy_classification="Vicsek Polar Directional Disorder Proxy (1 - Phi)",
        literature_references=[
            "Vicsek et al. (1995). Novel type of phase transition in a system of self-driven particles, PRL 75(6), DOI: 10.1103/PhysRevLett.75.1226.",
        ],
        threshold_provenance="EXPERIMENTAL_HEURISTIC (Elevated=0.40, High=0.60, Critical=0.80).",
        validation_status="UNVALIDATED_EXPERIMENTAL_HEURISTIC",
        required_validation_evidence="Distinction between orderly bidirectional crossing vs chaotic crowd scatter.",
    ),
    "IND_BOTTLENECK": IndicatorAuditSpec(
        indicator_id="IND_BOTTLENECK",
        name="Crowd Concentration & Slowdown Index",
        formula="bbox_union_coverage_proxy * stagnant_ratio",
        input_features=["region_measurement.bbox_union_coverage_proxy", "region_measurement.stagnant_ratio"],
        unit="index [0.0, 1.0]",
        assumptions=[
            "Joint high visual union concentration AND high stationary fraction co-occur near flow constrictions.",
        ],
        valid_operating_range="0.0 to 1.0",
        missing_data_behavior="Emits INSUFFICIENT_DATA when valid velocity history is unavailable.",
        known_failure_cases=[
            "Measures spatial concentration x slowness without physical constriction geometry or upstream/downstream flow differential.",
            "Static plaza waiting groups can trigger alerts indistinguishable from physical corridor choke points.",
        ],
        is_physical_quantity=False,
        proxy_classification="Image-Space Concentration-Slowdown Co-Occurrence Proxy (NOT geometric bottleneck proof)",
        literature_references=[
            "Helbing, Johansson, Al-Abideen (2007). Dynamics of crowd disasters, Phys. Rev. E 75, DOI: 10.1103/PhysRevE.75.046109.",
        ],
        threshold_provenance="EXPERIMENTAL_HEURISTIC (m6.union: Elevated=0.18, High=0.30, Critical=0.48).",
        validation_status="CONTROLLED_SCENARIO_VERIFIED (No real bottleneck GT events in MOT20/PETS2009)",
        required_validation_evidence="Constriction geometry labels + multi-scene bottleneck corpus.",
    ),
    "IND_FLOW_INSTABILITY": IndicatorAuditSpec(
        indicator_id="IND_FLOW_INSTABILITY",
        name="Flow Instability and Turbulence",
        formula="min(1.0, sqrt(speed_variance_px_s) / max(5.0, mean_speed_px_s))",
        input_features=["window_aggregate.speed_variance_px_s", "window_aggregate.mean_speed_px_s"],
        unit="index [0.0, 1.0]",
        assumptions=[
            "Stop-and-go waves increase speed variance relative to mean speed across the sliding window.",
        ],
        valid_operating_range="0.0 to 1.0 (requires valid sliding window aggregate)",
        missing_data_behavior="Emits INSUFFICIENT_DATA when sliding window has < min_required_frames.",
        known_failure_cases=[
            "ID switches introduce outlier velocity spikes that inflate variance.",
            "Does NOT measure biomechanical shockwaves or physical pressure.",
        ],
        is_physical_quantity=False,
        proxy_classification="Image-Space Speed Coefficient of Variation Proxy",
        literature_references=[
            "Moussaid et al. (2011) stop-and-go crowd waves.",
        ],
        threshold_provenance="EXPERIMENTAL_HEURISTIC (Elevated=0.30, High=0.50, Critical=0.70).",
        validation_status="UNVALIDATED_EXPERIMENTAL_HEURISTIC",
        required_validation_evidence="Oscillatory stop-and-go human annotation benchmark.",
    ),
    "IND_COMBINED_CONGESTION": IndicatorAuditSpec(
        indicator_id="IND_COMBINED_CONGESTION",
        name="Combined Congestion Risk Warning",
        formula="0.30*min(1, cov/0.7) + 0.25*clip(dN_dt/3,0,1) + 0.25*stag + 0.20*min(1, cflow/0.5)",
        input_features=[
            "region_measurement.bbox_coverage_proxy",
            "window_aggregate.count_trend_slope",
            "region_measurement.stagnant_ratio",
            "region_measurement.counterflow_ratio",
        ],
        unit="risk_index [0.0, 1.0]",
        assumptions=[
            "Weighted additive score captures multi-factor macroscopic congestion progression.",
        ],
        valid_operating_range="0.0 to 1.0 (reduces confidence from 0.88 to 0.60 when window warmup incomplete)",
        missing_data_behavior="Emits INSUFFICIENT_DATA when region measurement missing; flags window_available=False if window unready.",
        known_failure_cases=[
            "Heuristic linear weights not learned or calibrated against human ground-truth labels.",
            "MUST NOT be interpreted as crush pressure or stampede prediction.",
        ],
        is_physical_quantity=False,
        proxy_classification="Heuristic Composite Flow-Anomaly Index (NOT safety/crush outcome)",
        literature_references=[
            "Synthetic synthesis of macroscopic congestion proxies; weights are uncalibrated heuristics.",
        ],
        threshold_provenance="EXPERIMENTAL_HEURISTIC (Elevated=0.35, High=0.60, Critical=0.80).",
        validation_status="UNVALIDATED_EXPERIMENTAL_HEURISTIC",
        required_validation_evidence="Supervised threshold optimization & AUROC calibration on consensus labels.",
    ),
}


@dataclass
class GroundTruthIntervalLabel:
    """Independent human consensus interval label for congestion/flow condition."""

    sequence_id: str
    start_time_s: float
    end_time_s: float
    condition_type: str  # e.g. 'CONGESTION', 'STAGNATION', 'COUNTER_FLOW', 'NORMAL'
    severity_is_positive: bool
    annotator_agreement_kappa: Optional[float] = None
    notes: str = ""


@dataclass
class IndicatorValidationMetrics:
    """Quantitative metrics evaluating an indicator against independent human interval labels."""

    indicator_id: str
    total_evaluated_frames: int
    tp_frames: int
    fp_frames: int
    fn_frames: int
    tn_frames: int
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    false_alerts_per_minute: float
    mean_detection_delay_s: Optional[float]
    alert_flicker_transitions: int
    validation_state: str = "EVALUATED_WITH_HUMAN_LABELS"
    extra: Dict[str, Any] = field(default_factory=dict)


def evaluate_indicator_against_labels(
    indicator_id: str,
    indicator_timeline: Sequence[IndicatorResult],
    gt_intervals: Sequence[GroundTruthIntervalLabel],
    positive_states: tuple[IndicatorState, ...] = (
        IndicatorState.ELEVATED,
        IndicatorState.HIGH,
        IndicatorState.CRITICAL,
    ),
    fps: float = 25.0,
) -> IndicatorValidationMetrics:
    """Evaluate indicator predictions against independent human interval labels.

    When gt_intervals is empty, refuses to invent scores and returns PENDING_HUMAN_LABELS.
    """
    valid_preds = [
        r for r in indicator_timeline
        if r.indicator_id == indicator_id
        and r.state not in (
            IndicatorState.INSUFFICIENT_DATA,
            IndicatorState.CALIBRATION_REQUIRED,
            IndicatorState.UNAVAILABLE,
        )
    ]

    transitions = 0
    prev_st: Optional[IndicatorState] = None
    for r in indicator_timeline:
        if r.indicator_id != indicator_id:
            continue
        if prev_st is not None and r.state != prev_st:
            transitions += 1
        prev_st = r.state

    if not gt_intervals:
        return IndicatorValidationMetrics(
            indicator_id=indicator_id,
            total_evaluated_frames=len(valid_preds),
            tp_frames=0,
            fp_frames=0,
            fn_frames=0,
            tn_frames=0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            false_positive_rate=0.0,
            false_alerts_per_minute=0.0,
            mean_detection_delay_s=None,
            alert_flicker_transitions=transitions,
            validation_state="PENDING_HUMAN_LABELS",
        )

    tp = fp = fn = tn = 0
    fp_alert_episodes = 0
    in_fp_episode = False

    def _is_gt_positive(t: float) -> bool:
        return any(
            lbl.severity_is_positive and lbl.start_time_s <= t <= lbl.end_time_s
            for lbl in gt_intervals
        )

    for r in valid_preds:
        pred_pos = r.state in positive_states
        gt_pos = _is_gt_positive(r.timestamp_s)
        if pred_pos and gt_pos:
            tp += 1
            in_fp_episode = False
        elif pred_pos and not gt_pos:
            fp += 1
            if not in_fp_episode:
                fp_alert_episodes += 1
                in_fp_episode = True
        elif not pred_pos and gt_pos:
            fn += 1
            in_fp_episode = False
        else:
            tn += 1
            in_fp_episode = False

    delays: List[float] = []
    for lbl in gt_intervals:
        if not lbl.severity_is_positive:
            continue
        first_hit = next(
            (
                r.timestamp_s - lbl.start_time_s
                for r in valid_preds
                if lbl.start_time_s <= r.timestamp_s <= lbl.end_time_s
                and r.state in positive_states
            ),
            None,
        )
        if first_hit is not None:
            delays.append(max(0.0, float(first_hit)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    duration_min = max(1e-6, len(valid_preds) / max(0.1, fps) / 60.0)

    return IndicatorValidationMetrics(
        indicator_id=indicator_id,
        total_evaluated_frames=len(valid_preds),
        tp_frames=tp,
        fp_frames=fp,
        fn_frames=fn,
        tn_frames=tn,
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        false_positive_rate=round(fpr, 4),
        false_alerts_per_minute=round(fp_alert_episodes / duration_min, 3),
        mean_detection_delay_s=round(sum(delays) / len(delays), 3) if delays else None,
        alert_flicker_transitions=transitions,
        validation_state="EVALUATED_WITH_HUMAN_LABELS",
    )
