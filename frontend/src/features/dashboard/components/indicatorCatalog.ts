import type { IndicatorDTO, TimelineEntryDTO, VideoMetadataDTO } from '../../../api/types';

export type IndicatorCategory =
  | 'Density & Spatial Coverage'
  | 'Pedestrian Activity & Accumulation'
  | 'Movement & Flow Kinematics'
  | 'Persistence & Bottleneck Conditions';

export interface StructuredEvidenceProfile {
  category: IndicatorCategory;
  epistemicTier: string;
  validationStatus: string;
  evidenceLevel: string;
  formulaVersion: string;
  thresholdVersion: string;
  whatCannotBeConcluded: string;
  plainSummary: string;
  plainExplanation: string;
  observedEvidence: string;
  calculationMethodology: string;
  formula: string;
  interpretation: string;
  limitations: string;
  confidenceExplanation: string;
  thresholdsSummary: string;
  referenceBasis: string;
}

interface CatalogStaticSpec {
  category: IndicatorCategory;
  defaultFormulaVersion: string;
  defaultThresholdVersion: string;
  defaultEvidenceLevel: string;
  plainExplanation: string;
  formula: string;
  calculationMethodology: string;
  thresholdsSummary: string;
  interpretation: string;
  whatCannotBeConcluded: string;
  limitations: string;
  referenceBasis: string;
  validationStatus: string;
  confidenceOrigin: (ind: IndicatorDTO) => string;
}

const CATALOG_SPECS: Record<string, CatalogStaticSpec> = {
  IND_OCCUPANCY: {
    category: 'Density & Spatial Coverage',
    defaultFormulaVersion: 'm6.v2.union_bbox_coverage',
    defaultThresholdVersion: 'm6.union.0.28_0.45_0.62',
    defaultEvidenceLevel: 'REFERENCE_MEASUREMENT_EVALUATED',
    plainExplanation:
      'Measures the non-overlapping geometric union of detected pedestrian bounding boxes relative to monitored region pixel area (distinct from summed boxes, exact human silhouettes, and physical ped/m²).',
    formula: 'bbox_union_coverage_proxy = area(union_i(bbox_i ∩ ROI)) / region_pixel_area (fallback: summed bbox area)',
    calculationMethodology:
      'Rasterizes bounding-box union inside the ROI polygon to eliminate overlap double-counting (audited alongside legacy summed bbox_coverage_proxy in crowdflow_dna/measurement/region.py).',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC, m6.union): Elevated >= 0.28 (release 0.20), High >= 0.45 (release 0.35), Critical >= 0.62 (release 0.52); escalation requires 3 consecutive frames.',
    interpretation:
      'Higher values indicate greater non-overlapping bounding-box pixel footprint in the camera view (distinct from human silhouette masks or floor density).',
    whatCannotBeConcluded:
      'Does NOT measure physical crowd density (ped/m²), human body silhouette occupancy, structural capacity, or crowd crush danger; fixed pixel coverage thresholds cannot transfer across camera angles.',
    limitations:
      'Rectangular bounding boxes include background pixels inside corners; perspective foreshortening inflates foreground boxes while summed boxes can exceed union by 1.2x–1.7x (MOT20-05: 99.4% sum vs 64.5% union).',
    referenceBasis:
      'Conceptual inspiration: Fruin, J. J. (1971), Pedestrian Planning and Design — adapted strictly as an uncalibrated image-space proxy.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Data-sufficiency score (${(ind.confidence * 100).toFixed(0)}%, semantics: ${ind.confidence_semantics || 'DATA_SUFFICIENCY_RATIO'}) derived from detection confidence & ROI availability — NOT a statistical accuracy probability.`,
  },

  IND_ACCUMULATION: {
    category: 'Pedestrian Activity & Accumulation',
    defaultFormulaVersion: 'm6.v2.regional_ols_slope',
    defaultThresholdVersion: 'm5.default.1.0_2.5_4.0',
    defaultEvidenceLevel: 'REFERENCE_MEASUREMENT_EVALUATED',
    plainExplanation:
      'Tracks whether active tracked pedestrian count inside the region (or full scene) is increasing or decreasing over a 3.0s temporal sliding window.',
    formula: 'dN/dt = OLS linear regression slope (np.polyfit deg=1) of regional/global active_track_count over valid timestamps (ped/s)',
    calculationMethodology:
      'Collects valid sampled frames across TemporalWindowAggregator and fits an ordinary least squares linear trend line for region_id (M6 v2 regional slope) vs elapsed source seconds.',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= +1.0 ped/s (release +0.5), High >= +2.5 ped/s (release +1.8), Critical >= +4.0 ped/s (release +3.0); escalation requires 2 consecutive frames.',
    interpretation:
      'Positive values indicate net pedestrian buildup in the ROI; near-zero or negative values indicate steady flow or egress.',
    whatCannotBeConcluded:
      'Does NOT prove crowd crush risk or distinguish sudden detector recovery (after transient occlusion) from genuine crowd arrival without optical inspection.',
    limitations:
      'Depends on tracker recall stability across window frames, and +2 ped/s carries different physical meaning in a narrow corridor vs a wide open plaza.',
    referenceBasis:
      'Discrete count continuity (dN/dt = q_in - q_out; Helbing et al., Transportation Science 2005, DOI: 10.1287/trsc.1040.0108) with uncalibrated heuristic triggers.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Data-sufficiency ratio (${(ind.confidence * 100).toFixed(0)}%, observed/expected window frames; emits 0% INSUFFICIENT_DATA during warmup). Not a confidence interval on regression slope.`,
  },

  IND_MOVEMENT_REDUCTION: {
    category: 'Movement & Flow Kinematics',
    defaultFormulaVersion: 'm6.v1.valid_kinematics_stagnation',
    defaultThresholdVersion: 'm5.default.0.40_0.65_0.85',
    defaultEvidenceLevel: 'REFERENCE_MEASUREMENT_EVALUATED',
    plainExplanation:
      'Measures the fraction of velocity-initialized tracked pedestrians displacing slower than 5.0 px/s, separating newborn frame-0 tracks from genuine observed slowing.',
    formula: 'stagnant_ratio = count(||v_i|| < 5.0 px/s and has_motion_history) / valid_velocity_count',
    calculationMethodology:
      'Filters out newborn tracks lacking >=2 frames of displacement history (preventing frame-0 zero-velocity false alarms), scales BoT-SORT displacement by effective FPS, and evaluates fraction < 5.0 px/s.',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= 0.40 (release 0.30), High >= 0.65 (release 0.50), Critical >= 0.85 (release 0.70); escalation requires 3 consecutive frames.',
    interpretation:
      'High values show that most tracked people with established motion history are standing still or creeping slowly.',
    whatCannotBeConcluded:
      'Cannot distinguish voluntary benign waiting/queuing (traffic lights, viewing displays) from dangerous forced gridlock; normal walking stays NORMAL (as verified on MOT20-05 GT).',
    limitations:
      'Operates in px/s without calibration (distant pedestrians move fewer pixels/s even at normal speed) and detector misses on stationary distant groups can bias observed ratios downward.',
    referenceBasis:
      'Conceptual link to pedestrian fundamental-diagram slowdowns (Seyfried et al., JSTAT 2005, DOI: 10.1088/1742-5468/2005/10/P10002).',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Velocity-history sufficiency ratio (${(ind.confidence * 100).toFixed(0)}%, valid_velocity_count / region_pedestrian_count). Reflects track motion coverage, not m/s precision.`,
  },

  IND_COUNTER_FLOW: {
    category: 'Movement & Flow Kinematics',
    defaultFormulaVersion: 'm6.v1.cosine_opposing_stream',
    defaultThresholdVersion: 'm5.default.0.20_0.35_0.50',
    defaultEvidenceLevel: 'REFERENCE_MEASUREMENT_EVALUATED',
    plainExplanation:
      'Measures what share of moving pedestrians travel opposite to the region mean velocity vector (dot product < -0.2).',
    formula: 'counterflow_ratio = count((unit_v_i · dominant_dir) < -0.2) / N_moving (requires ||mean(unit_v)|| > 0.1 and N_moving >= 2)',
    calculationMethodology:
      'Normalizes moving track velocities (> 1e-4 px/s), checks that net vector magnitude > 0.1, and computes fraction travelling opposite the dominant half-plane.',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= 0.20 (release 0.15), High >= 0.35 (release 0.25), Critical >= 0.50 (release 0.40); escalation requires 2 consecutive frames.',
    interpretation:
      'Highlights opposing pedestrian streams relative to the dominant corridor direction.',
    whatCannotBeConcluded:
      'Ordinary two-way pedestrian sidewalks frequently exhibit counter-flow without being unsafe; balanced 50/50 flows mathematically cancel mean vector magnitude (||mean|| <= 0.1) and suppress counter-flow to 0.',
    limitations:
      'Depends on net mean heading asymmetry; orthogonal 4-way intersections collapse mean heading norm near zero. Sensitive to ID switches in tight clusters.',
    referenceBasis:
      'Inspired by bidirectional lane formation (Helbing & Molnár, Phys. Rev. E 1995, DOI: 10.1103/PhysRevE.51.4282); thresholds remain uncalibrated.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Velocity-history sufficiency ratio (${(ind.confidence * 100).toFixed(0)}%, valid moving vector coverage). Does not quantify angular uncertainty.`,
  },

  IND_DIVERGENCE: {
    category: 'Movement & Flow Kinematics',
    defaultFormulaVersion: 'm6.v2.polar_disorder_with_axial_audit',
    defaultThresholdVersion: 'm5.default.0.40_0.60_0.80',
    defaultEvidenceLevel: 'REFERENCE_MEASUREMENT_EVALUATED',
    plainExplanation:
      'Measures directional velocity disorder across moving pedestrians (1 minus Vicsek polar alignment Phi). Despite the legacy ID IND_DIVERGENCE, this computes directional heading dispersion rather than vector-field spatial divergence.',
    formula: 'disorder_index = 1.0 - ||mean(v_i / ||v_i||)||_2 for N_moving >= 2 (audited alongside axial order & spatial div(v))',
    calculationMethodology:
      'Computes Vicsek polar order Phi in [0, 1] across normalized moving track headings and subtracts from 1.0, recording axial/nematic alignment and radial divergence in evidence.',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= 0.40 (release 0.30), High >= 0.60 (release 0.45), Critical >= 0.80 (release 0.65); escalation requires 2 consecutive frames.',
    interpretation:
      'Low values show everyone moving in one direction; high values indicate opposing, crossing, or scattered velocity headings.',
    whatCannotBeConcluded:
      'CRITICAL polar disorder does NOT prove dangerous crowd turbulence, panic, or radial outward dispersal: any calm two-way bidirectional street (e.g. MOT20-01/05) or sparse courtyard scatter pushes Phi -> 0 and triggers HIGH/CRITICAL.',
    limitations:
      'Conflates orderly 2-way bidirectional corridors with chaotic scatter and sparse random crossings; does not distinguish outward dispersal (div > 0) from inward compression (div < 0).',
    referenceBasis:
      'Vicsek polar order parameter (Vicsek et al., Phys. Rev. Lett. 1995, DOI: 10.1103/PhysRevLett.75.1226); thresholds remain uncalibrated.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Velocity-history sufficiency ratio (${(ind.confidence * 100).toFixed(0)}%, moving track velocity coverage). Emits INSUFFICIENT_DATA when < 2 moving tracks.`,
  },

  IND_BOTTLENECK: {
    category: 'Persistence & Bottleneck Conditions',
    defaultFormulaVersion: 'm6.v3.union_concentration_slowdown',
    defaultThresholdVersion: 'm6.union.0.18_0.30_0.48',
    defaultEvidenceLevel: 'CONTROLLED_SCENARIO_VERIFIED',
    plainExplanation:
      'Measures joint co-occurrence of non-overlapping bbox union coverage AND slow movement within a region (concentration-slowdown proxy).',
    formula: 'bottleneck_index = bbox_union_coverage_proxy * stagnant_ratio',
    calculationMethodology:
      'Multiplies region bbox_union_coverage_proxy [0..1] by EMA-smoothed velocity stagnant_ratio [0..1] when valid kinematics exist (with geometry_constriction_verified = false).',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC, m6.union): Elevated >= 0.18 (release 0.12), High >= 0.30 (release 0.22), Critical >= 0.48 (release 0.38); escalation requires 3 consecutive frames.',
    interpretation:
      'Rises only when both heavy visual crowding and sluggish speeds appear simultaneously inside the same ROI.',
    whatCannotBeConcluded:
      'Does NOT detect physical architectural constrictions, structural chokepoint failures, or physical crowd pressure (kg/m/s²); a dense stationary open plaza group scores similarly to a corridor bottleneck.',
    limitations:
      'No wall geometry, door width, or upstream/downstream throughput differential is modeled; inherits bbox perspective inflation and uncalibrated speed bounds.',
    referenceBasis:
      'Conceptually motivated by joint density-slowdown accumulation (cf. Helbing et al., Phys. Rev. E 2007, DOI: 10.1103/PhysRevE.75.046109); strictly image-space proxy.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Velocity-history sufficiency ratio (${(ind.confidence * 100).toFixed(0)}%). Does not represent probability of a true structural bottleneck.`,
  },

  IND_FLOW_INSTABILITY: {
    category: 'Movement & Flow Kinematics',
    defaultFormulaVersion: 'm6.v2.ema_window_speed_cv_with_indiv_audit',
    defaultThresholdVersion: 'm5.default.0.30_0.50_0.70',
    defaultEvidenceLevel: 'CONTROLLED_SCENARIO_VERIFIED',
    plainExplanation:
      'Tracks temporal fluctuation (coefficient of variation) of regional mean speed over a 3.0s window (while also auditing intra-frame individual speed CV).',
    formula: 'instability_index = min(1.0, sqrt(speed_variance_px_s) / max(5.0, mean_speed_px_s))',
    calculationMethodology:
      'Computes temporal standard deviation of frame-averaged regional speeds over the sliding window divided by max(5.0, mean speed), and logs individual_speed_cv in evidence.',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= 0.30 (release 0.20), High >= 0.50 (release 0.40), Critical >= 0.70 (release 0.60); escalation requires 2 consecutive frames.',
    interpretation:
      'Detects coherent scene-wide speed oscillations (such as synchronized stop-and-go waves across the ROI).',
    whatCannotBeConcluded:
      'Does NOT measure hydrodynamic turbulence, physical crowd pressure waves, or localized speed jitter when crowd-wide frame averaging smooths individual stops.',
    limitations:
      'Frame-mean averaging across 100+ pedestrians dampens localized individual variance (explaining low CV on dense MOT20 sequences), whereas sparse track entry/exit spikes CV artificially.',
    referenceBasis:
      'Motivated by stop-and-go pedestrian waves (Moussaïd et al., PNAS 2011, DOI: 10.1073/pnas.1016507108); uncalibrated heuristic CV bounds.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Temporal window completeness ratio (${(ind.confidence * 100).toFixed(0)}%; emits INSUFFICIENT_DATA until window frames >= min required).`,
  },

  IND_COMBINED_CONGESTION: {
    category: 'Persistence & Bottleneck Conditions',
    defaultFormulaVersion: 'm6.v2.union_renormalized_composite',
    defaultThresholdVersion: 'm6.union.0.35_0.60_0.80',
    defaultEvidenceLevel: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    plainExplanation:
      'Experimental weighted linear index combining bbox union occupancy, accumulation slope, stagnation, and counter-flow when >=2 component signals are valid.',
    formula:
      'renormalized(0.30*min(1, union_cov/0.55) + 0.25*clip(dN/dt / 3.0, 0, 1) + 0.25*stagnant_ratio + 0.20*min(1, counterflow/0.50))',
    calculationMethodology:
      'Renormalizes weights over active components using bbox union coverage (not summed overlap) in CombinedCongestionIndicator.evaluate() and fails closed to INSUFFICIENT_DATA if fewer than 2 components are valid.',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= 0.35 (release 0.25), High >= 0.60 (release 0.50), Critical >= 0.80 (release 0.70); escalation requires 3 consecutive frames.',
    interpretation:
      'Multi-signal screening index highlighting when visual occupancy and kinematic indicators elevate together.',
    whatCannotBeConcluded:
      'MUST NOT be treated as a validated life-safety risk level, injury/crush predictor, or emergency forecast; component weights are uncalibrated heuristics pending multi-rater human labels.',
    limitations:
      'Weighted linear combination is heavily sensitive to image bbox coverage saturation in oblique scenes (occupancy dominance verified in M6 sensitivity audits).',
    referenceBasis:
      'Experimental composite screening index; human real-world behavioural validation remains PENDING.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Active-component sufficiency ratio (${(ind.confidence * 100).toFixed(0)}%, active components / 4). Drops when temporal warmup or velocity history is partial — never a statistical safety probability.`,
  },
};

function formatPersistenceSummary(pFrames: unknown, state: string): string {
  if (typeof pFrames !== 'number') {
    return 'Hysteresis streak count is omitted for this indicator evaluation.';
  }
  if (pFrames === 0 && state === 'NORMAL') {
    return 'persistence_frames is 0 because the indicator is currently in NORMAL baseline state below its elevated threshold — 0 does NOT indicate missing or dropped data.';
  }
  if (pFrames === 0) {
    return 'persistence_frames is 0 (just entered/reset within hysteresis transition).';
  }
  return `persistence_frames is ${pFrames}, meaning this indicator has stayed above trigger bounds for ${pFrames} consecutive sampled frame${pFrames === 1 ? '' : 's'}.`;
}

export function categorizeIndicator(indicatorId: string): IndicatorCategory {
  return CATALOG_SPECS[indicatorId]?.category ?? 'Persistence & Bottleneck Conditions';
}

export function buildIndicatorExplanation(
  ind: IndicatorDTO,
  activeEntry: TimelineEntryDTO | null,
  _metadata?: VideoMetadataDTO | null,
): StructuredEvidenceProfile {
  const spec = CATALOG_SPECS[ind.indicator_id];
  const ev = ind.evidence || {};
  const valStr = typeof ind.value === 'number' ? ind.value.toFixed(4).replace(/\.?0+$/, '') : String(ind.value);
  const pFrames = ev.persistence_frames;

  if (!spec) {
    const isCalibratedMetric = ind.unit.includes('m²') || ind.unit.includes('m/s');
    return {
      category: 'Persistence & Bottleneck Conditions',
      epistemicTier: isCalibratedMetric ? 'CALIBRATED / RULE-EVALUATED' : 'EXPERIMENTAL HEURISTIC',
      validationStatus: isCalibratedMetric
        ? 'CALIBRATED_THRESHOLD_RULE'
        : 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
      evidenceLevel: String(ind.metadata?.evidence_level || 'UNVALIDATED_EXPERIMENTAL_HEURISTIC'),
      formulaVersion: String(ind.metadata?.formula_version || 'legacy'),
      thresholdVersion: String(ind.metadata?.threshold_version || 'legacy'),
      whatCannotBeConcluded:
        'Custom or legacy indicator schema without M6 human behavioural consensus validation.',
      plainSummary: ind.explanation,
      plainExplanation:
        ind.explanation || `Evaluates ${ind.name} in ${ind.unit || 'scalar units'} across region '${ind.region_id}'.`,
      observedEvidence: `Observed value is ${valStr} ${ind.unit} in region '${ind.region_id}' at t = ${ind.timestamp_s.toFixed(1)}s (state: ${ind.state}). ${formatPersistenceSummary(pFrames, ind.state)}`,
      calculationMethodology:
        'Formula details for this custom indicator ID are not listed in the core M4 catalog; refer directly to the raw traceable JSON payload below.',
      formula: 'Not documented in core M4 indicator catalog (see raw evidence fields).',
      interpretation:
        'Interpret strictly alongside annotated video frames and region context rather than in isolation.',
      limitations:
        'Custom or legacy indicator schema without a verified M4 grounding entry in crowdflow_dna/indicators/grounding.py.',
      confidenceExplanation: `Reported confidence is ${(ind.confidence * 100).toFixed(0)}% as supplied directly by the backend DTO.`,
      thresholdsSummary: 'State threshold definitions are governed by the emitting backend indicator class.',
      referenceBasis: 'Backend IndicatorDTO payload.',
    };
  }

  // Contextualized Observed Evidence per known M4 indicator
  const detailParts: string[] = [];
  if (ind.state === 'INSUFFICIENT_DATA') {
    detailParts.push(
      `At t = ${ind.timestamp_s.toFixed(1)}s, backend emitted INSUFFICIENT_DATA (${typeof ev.status === 'string' ? ev.status : 'missing or incomplete temporal window'}).`
    );
  } else {
    detailParts.push(
      `Observed ${ind.name} = ${valStr} ${ind.unit} in '${ind.region_id}' at t = ${ind.timestamp_s.toFixed(1)}s (State: ${ind.state}).`
    );
  }

  if (
    ind.indicator_id === 'IND_OCCUPANCY' &&
    (typeof ev.bbox_union_coverage_proxy === 'number' || typeof ev.bbox_coverage_proxy === 'number')
  ) {
    const unionVal =
      typeof ev.bbox_union_coverage_proxy === 'number'
        ? ev.bbox_union_coverage_proxy
        : (ev.bbox_coverage_proxy as number);
    const sumVal = typeof ev.bbox_coverage_proxy === 'number' ? ev.bbox_coverage_proxy : unionVal;
    const pedCnt = ev.pedestrian_count ?? activeEntry?.pedestrian_count ?? 'unknown';
    detailParts.push(
      `Detected ${pedCnt} pedestrian(s) cover ${(unionVal * 100).toFixed(2)}% of ROI area by non-overlapping bbox union (summed legacy proxy: ${(sumVal * 100).toFixed(2)}%; elevated union trigger >= 28.0%, distinct from silhouette occupancy and ped/m²).`
    );
  } else if (ind.indicator_id === 'IND_ACCUMULATION' && typeof ev.trend_slope_ped_s === 'number') {
    detailParts.push(
      `Estimated slope ${ev.trend_slope_ped_s >= 0 ? '+' : ''}${ev.trend_slope_ped_s.toFixed(2)} ped/s over ${ev.observed_frames ?? '?'} frames (mean count: ${typeof ev.window_mean_count === 'number' ? ev.window_mean_count.toFixed(1) : '?'}).`
    );
  } else if (ind.indicator_id === 'IND_MOVEMENT_REDUCTION' && typeof ev.stagnant_ratio === 'number') {
    detailParts.push(
      `${(ev.stagnant_ratio * 100).toFixed(1)}% of tracked pedestrians move slower than 5.0 px/s (regional mean speed: ${typeof ev.mean_speed_px_s === 'number' ? ev.mean_speed_px_s.toFixed(1) : '?'} px/s).`
    );
  } else if (ind.indicator_id === 'IND_COUNTER_FLOW' && typeof ev.counterflow_ratio === 'number') {
    detailParts.push(
      `${(ev.counterflow_ratio * 100).toFixed(1)}% of moving tracks oppose the dominant regional heading (flow order Phi = ${typeof ev.flow_order_param === 'number' ? ev.flow_order_param.toFixed(2) : '?'}).`
    );
  } else if (ind.indicator_id === 'IND_DIVERGENCE' && typeof ev.flow_order_param === 'number') {
    detailParts.push(
      `Flow alignment Phi is ${ev.flow_order_param.toFixed(2)}, yielding disorder 1 - Phi = ${(1 - ev.flow_order_param).toFixed(2)}.`
    );
  } else if (
    ind.indicator_id === 'IND_BOTTLENECK' &&
    (typeof ev.bbox_union_coverage_proxy === 'number' || typeof ev.bbox_coverage_proxy === 'number') &&
    typeof ev.stagnant_ratio === 'number'
  ) {
    const uCov =
      typeof ev.bbox_union_coverage_proxy === 'number'
        ? ev.bbox_union_coverage_proxy
        : (ev.bbox_coverage_proxy as number);
    detailParts.push(
      `Interaction of ${(uCov * 100).toFixed(1)}% bbox union coverage and ${(ev.stagnant_ratio * 100).toFixed(1)}% stagnation yields ${(uCov * ev.stagnant_ratio).toFixed(4)}.`
    );
  } else if (ind.indicator_id === 'IND_FLOW_INSTABILITY' && typeof ev.mean_speed_px_s === 'number') {
    detailParts.push(
      `Mean speed ${ev.mean_speed_px_s.toFixed(1)} px/s with speed variance ${typeof ev.speed_variance_px_s === 'number' ? ev.speed_variance_px_s.toFixed(1) : '?'} in window.`
    );
  } else if (ind.indicator_id === 'IND_COMBINED_CONGESTION') {
    detailParts.push(
      `Components — Coverage: ${typeof ev.coverage_component === 'number' ? (ev.coverage_component * 100).toFixed(1) + '%' : '?'}, Stagnation: ${typeof ev.stagnation_component === 'number' ? (ev.stagnation_component * 100).toFixed(0) + '%' : '?'}, Counterflow: ${typeof ev.counterflow_component === 'number' ? (ev.counterflow_component * 100).toFixed(0) + '%' : '?'}, Window Ready: ${String(ev.window_available ?? true)}.`
    );
  }

  detailParts.push(formatPersistenceSummary(pFrames, ind.state));

  return {
    category: spec.category,
    epistemicTier: 'EXPERIMENTAL HEURISTIC',
    validationStatus: spec.validationStatus,
    evidenceLevel: String(ind.metadata?.evidence_level || spec.defaultEvidenceLevel),
    formulaVersion: String(ind.metadata?.formula_version || spec.defaultFormulaVersion),
    thresholdVersion: String(ind.metadata?.threshold_version || spec.defaultThresholdVersion),
    whatCannotBeConcluded: spec.whatCannotBeConcluded,
    plainSummary: ind.explanation,
    plainExplanation: spec.plainExplanation,
    observedEvidence: detailParts.join(' '),
    calculationMethodology: `${spec.calculationMethodology} (${spec.thresholdsSummary})`,
    formula: spec.formula,
    interpretation: spec.interpretation,
    limitations: spec.limitations,
    confidenceExplanation: spec.confidenceOrigin(ind),
    thresholdsSummary: spec.thresholdsSummary,
    referenceBasis: spec.referenceBasis,
  };
}

export interface ConfidenceAuditNote {
  label: string;
  mechanism: string;
  calibrationNote: string;
}

export function auditSceneConfidence(
  isCalibrated: boolean,
  modelName?: string | null,
  confidenceValue?: number,
): ConfidenceAuditNote {
  const pct = confidenceValue != null ? `${(confidenceValue * 100).toFixed(1)}%` : '—';
  if (!isCalibrated) {
    return {
      label: `Heuristic Rule Weight (${pct})`,
      mechanism:
        'In uncalibrated Mode A (IMAGE_PROXY), ConventionalCrowdClassifier (models/crowddna_rf_v1.joblib) delegates fail-closed to FruinBaselineClassifier uncalibrated rules, which emit fixed class score distributions based on frame-window pedestrian count: Safe (< 10 peds) = 85.0%, Congesting (10–29 peds) = 70.0%, Severe Gridlock (>= 30 peds & slow) = 80.0%, Empty (0 peds) = 100.0%.',
      calibrationNote:
        'UNVALIDATED / NOT CALIBRATED ACCURACY: This percentage reflects deterministic rule weights passed through InferenceRuntime softmax(log(probs)), not statistical probability of real-world risk or detector accuracy.',
    };
  }

  return {
    label: `${modelName || 'Calibrated Classifier'} Score (${pct})`,
    mechanism:
      'Produced by InferenceRuntime from the active calibrated classifier (RandomForest predict_proba or Fruin physical density/speed rule baseline under verified ground-plane homography).',
    calibrationNote:
      'Model probability scores still depend on training/domain alignment and should be validated alongside observed track counts and physical density/speed measurements.',
  };
}
