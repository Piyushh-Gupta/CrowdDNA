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
  plainExplanation: string;
  formula: string;
  calculationMethodology: string;
  thresholdsSummary: string;
  interpretation: string;
  limitations: string;
  referenceBasis: string;
  validationStatus: string;
  confidenceOrigin: (ind: IndicatorDTO) => string;
}

const CATALOG_SPECS: Record<string, CatalogStaticSpec> = {
  IND_OCCUPANCY: {
    category: 'Density & Spatial Coverage',
    plainExplanation:
      'Measures what fraction of the monitored region in the image is covered by detected pedestrian bounding boxes. It is a purely visual, 2D screen-space saturation measure rather than a physical headcount per square meter.',
    formula: 'bbox_coverage_proxy = min(1.0, sum(bbox_area_i for ped_i in ROI) / region_pixel_area)',
    calculationMethodology:
      'Sums the pixel area ((x2 - x1) * (y2 - y1)) of every tracked pedestrian bounding box whose ground-contact point falls inside the region polygon, divides by the total polygon pixel area, and clips to [0.0, 1.0]. Evaluated in crowdflow_dna/measurement/region.py and indicators/definitions.py.',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= 0.35 (release 0.25), High >= 0.55 (release 0.45), Critical >= 0.75 (release 0.65); escalation requires 3 consecutive frames.',
    interpretation:
      'Higher values indicate larger pixel footprint occupied by pedestrians in the camera frame. Sustained increases across consecutive frames can signal visual crowding inside the field of view.',
    limitations:
      'This is strictly an uncalibrated image-space proxy, NOT physical crowd density (ped/m²). Perspective foreshortening at shallow camera angles (< 15 deg) inflates foreground boxes, overlapping pedestrians double-count pixel areas, and uncalibrated pixel ratios cannot enforce Fruin physical safety standards.',
    referenceBasis:
      'Conceptual inspiration: Fruin, J. J. (1971), Pedestrian Planning and Design — adapted here strictly to pixel-space occupancy ratios without metric calibration.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Static deterministic score (${(ind.confidence * 100).toFixed(0)}%) assigned by HighOccupancyIndicator whenever region_measurement.status == VALID. It does not measure detector precision or calibration accuracy.`,
  },

  IND_ACCUMULATION: {
    category: 'Pedestrian Activity & Accumulation',
    plainExplanation:
      'Tracks whether the number of active tracked pedestrians in the scene is growing or shrinking over a sliding 3–5 second temporal window.',
    formula: 'dN/dt = OLS linear regression slope (np.polyfit deg=1) of active_track_count over valid window frames',
    calculationMethodology:
      'Collects valid frames across the sliding TemporalWindowAggregator buffer (window >= 50% complete) and fits a first-order ordinary least squares line to track count vs elapsed seconds (ped/s). Evaluated in crowdflow_dna/measurement/temporal.py and indicators/definitions.py.',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= +1.0 ped/s (release +0.5), High >= +2.5 ped/s (release +1.8), Critical >= +4.0 ped/s (release +3.0); escalation requires 2 consecutive frames.',
    interpretation:
      'Positive values indicate net pedestrian influx over the rolling window; near-zero or negative values indicate steady occupancy or outflow.',
    limitations:
      'Depends heavily on consistent YOLO detection recall and ByteTrack continuity: sudden re-detection after occlusion creates artificial upward slopes, and a +2.0 ped/s rate has very different practical significance in a narrow corridor versus an open plaza.',
    referenceBasis:
      'Discrete adaptation of macroscopic count continuity (dN/dt = q_in - q_out; Helbing et al., Transportation Science 2005) with uncalibrated heuristic triggers.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Static deterministic score (${(ind.confidence * 100).toFixed(0)}%) emitted when TemporalWindowAggregator reaches minimum window coverage (0% / INSUFFICIENT_DATA during initial warmup). Not a statistical confidence interval on slope.`,
  },

  IND_MOVEMENT_REDUCTION: {
    category: 'Movement & Flow Kinematics',
    plainExplanation:
      'Measures what fraction of tracked pedestrians in the region are moving slower than 5.0 pixels per second — identifying stationary clusters, waiting queues, or slowed motion.',
    formula: 'stagnant_ratio = count(||v_i|| < 5.0 px/s) / pedestrian_count_in_region, where v_i = velocity_px_per_frame * fps',
    calculationMethodology:
      'Scales each ByteTrack displacement vector by effective sampled FPS to obtain image-plane speed in px/s, computes mean speed, and counts tracks below the fixed 5.0 px/s threshold. Evaluated in crowdflow_dna/measurement/region.py.',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= 0.40 (release 0.30), High >= 0.65 (release 0.50), Critical >= 0.85 (release 0.70); escalation requires 3 consecutive frames.',
    interpretation:
      'A high stagnation ratio indicates that most tracked people inside the ROI are barely displacing across frames.',
    limitations:
      'Measured in image pixels/sec rather than meters/sec: distant pedestrians near the horizon naturally move fewer pixels per second even when walking briskly. Cannot distinguish benign waiting/standing queues from forced gridlock without contextual inspection.',
    referenceBasis:
      'Related conceptually to pedestrian fundamental-diagram slowdowns (Seyfried et al., 2005), implemented in pixel coordinates with uncalibrated engineering thresholds.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Static rule weight (${(ind.confidence * 100).toFixed(0)}%) emitted whenever region_measurement is valid. Reflects rule availability, not speed estimation precision.`,
  },

  IND_COUNTER_FLOW: {
    category: 'Movement & Flow Kinematics',
    plainExplanation:
      'Measures the share of moving pedestrians travelling roughly opposite to the region’s dominant flow direction, highlighting intersecting or bidirectional streams.',
    formula: 'counterflow_ratio = count((unit_v_i · dominant_dir) < -0.2) / N_moving (when ||mean(unit_v)|| > 0.1 and N >= 2)',
    calculationMethodology:
      'Normalizes each moving track velocity into a unit vector (speed > 1e-4 px/s), averages them to find dominant direction, and counts tracks whose cosine similarity dot product falls below -0.2. Evaluated in crowdflow_dna/measurement/region.py.',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= 0.20 (release 0.15), High >= 0.35 (release 0.25), Critical >= 0.50 (release 0.40); escalation requires 2 consecutive frames.',
    interpretation:
      'Identifies when a noticeable minority of moving pedestrians are walking against the primary directional stream within the monitored ROI.',
    limitations:
      'When pedestrians cross in 4 directions evenly in an open plaza, the mean unit vector collapses near zero (<= 0.1), suppressing the indicator cleanly to 0.0. Also sensitive to ByteTrack ID switches during close passes.',
    referenceBasis:
      'Inspired by bidirectional lane-formation concepts (Helbing & Molnar, 1995 Social Force); dot-product threshold (-0.2) and severity bands are uncalibrated heuristics.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Static deterministic score (${(ind.confidence * 100).toFixed(0)}%) when region_measurement is valid. Does not reflect angular uncertainty bounds.`,
  },

  IND_DIVERGENCE: {
    category: 'Movement & Flow Kinematics',
    plainExplanation:
      'Evaluates angular velocity disorder across tracked pedestrians — low values mean everyone moves in roughly the same direction; values near 1.0 indicate multi-directional movement or scatter.',
    formula: 'disorder_index = max(0.0, min(1.0, 1.0 - flow_order_param)) for N >= 2, else 0.0; flow_order_param = ||mean(v_i / ||v_i||)||',
    calculationMethodology:
      'Computes the polar alignment order parameter (Phi in [0, 1]) from normalized moving track headings in crowdflow_dna/measurement/region.py and subtracts it from 1.0 in indicators/definitions.py.',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= 0.40 (release 0.30), High >= 0.60 (release 0.45), Critical >= 0.80 (release 0.65); escalation requires 2 consecutive frames.',
    interpretation:
      'Helps spot when movement in a scene shifts from aligned corridor traversal toward multi-directional crossing or irregular dispersion.',
    limitations:
      'With very few tracks (e.g., two pedestrians walking perpendicularly in an empty courtyard), disorder is ~0.29 despite negligible crowd pressure. Jitter on stationary boxes can also introduce noisy unit angles.',
    referenceBasis:
      'Adapts the polar order parameter from self-propelled particle kinematics (Vicsek et al., 1995) to pixel-space trajectories; state thresholds are uncalibrated.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Static rule score (${(ind.confidence * 100).toFixed(0)}%) emitted for valid region frames. Not validated against human turbulence annotations.`,
  },

  IND_BOTTLENECK: {
    category: 'Persistence & Bottleneck Conditions',
    plainExplanation:
      'Tests whether both high visual bounding-box saturation AND high movement stagnation occur together at the same time in a region.',
    formula: 'bottleneck_index = bbox_coverage_proxy * stagnant_ratio',
    calculationMethodology:
      'Multiplies the image-space bbox_coverage_proxy [0..1] by the region stagnant_ratio [0..1] directly in PersistentBottleneckIndicator.evaluate().',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= 0.20 (release 0.15), High >= 0.35 (release 0.25), Critical >= 0.55 (release 0.45); escalation requires 3 consecutive frames.',
    interpretation:
      'Values rise only when the camera sees both heavy spatial box coverage and sluggish movement simultaneously; isolated stationary groups in sparse frames remain low.',
    limitations:
      'Inherits every limitation of both bbox_coverage_proxy (camera angle foreshortening) and pixel stagnation speed (< 5 px/s near horizon). Multiplicative scaling is an intuitive engineering heuristic rather than physical crush pressure (kg/m/s²).',
    referenceBasis:
      'Loosely inspired by joint density-slowdown patterns (cf. crowd pressure concepts in Helbing et al., 2007), but strictly image-space and uncalibrated.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Static deterministic score (${(ind.confidence * 100).toFixed(0)}%) when valid measurements exist. Does not quantify bottleneck severity probability.`,
  },

  IND_FLOW_INSTABILITY: {
    category: 'Movement & Flow Kinematics',
    plainExplanation:
      'Tracks speed fluctuation across recent frames — rising when pedestrians repeatedly speed up and slow down relative to their average pace.',
    formula: 'instability_index = min(1.0, sqrt(speed_variance_px_s) / max(5.0, mean_speed_px_s))',
    calculationMethodology:
      'Computes the coefficient of variation (standard deviation divided by floored mean speed >= 5.0 px/s) across speeds collected in the active TemporalWindowAggregator sliding window.',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= 0.30 (release 0.20), High >= 0.50 (release 0.40), Critical >= 0.70 (release 0.60); escalation requires 2 consecutive frames.',
    interpretation:
      'Highlights uneven or stop-and-go pacing across the 3-second sliding window rather than steady uniform walking.',
    limitations:
      'Brief tracker ID swaps or noisy bounding box jitter can spike velocity variance artificially. Requires sliding window warmup before activation and does NOT measure physical biomechanical shockwaves.',
    referenceBasis:
      'Conceptual link to uneven/stop-and-go walking variability; clamped coefficient of variation thresholds are heuristic engineering bounds.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) =>
      `Static rule weight (${(ind.confidence * 100).toFixed(0)}%) emitted when window_aggregate.status == VALID (0% / INSUFFICIENT_DATA during warmup).`,
  },

  IND_COMBINED_CONGESTION: {
    category: 'Persistence & Bottleneck Conditions',
    plainExplanation:
      'Combines bounding-box coverage, accumulation rate, movement stagnation, and counter-flow into a single weighted anomaly index.',
    formula:
      '0.30*min(1, bbox_coverage/0.70) + 0.25*clip(dN/dt / 3.0, 0, 1) + 0.25*stagnant_ratio + 0.20*min(1, counterflow/0.50)',
    calculationMethodology:
      'Normalized weighted linear sum executed in CombinedCongestionIndicator.evaluate(). During initial window warmup (window_available == False), accumulation contributes 0.0 and reported confidence drops from 0.88 to 0.60.',
    thresholdsSummary:
      'Hysteresis thresholds (EXPERIMENTAL_HEURISTIC): Elevated >= 0.35 (release 0.25), High >= 0.60 (release 0.50), Critical >= 0.80 (release 0.70); escalation requires 3 consecutive frames.',
    interpretation:
      'Serves as a multi-signal summary screening flag showing whether several flow heuristics are trending upward together.',
    limitations:
      'Weights (0.30, 0.25, 0.25, 0.20) are hand-authored engineering priors rather than parameters learned or AUROC-calibrated against labeled real-world crowd incidents. Must NOT be interpreted as crush-risk prediction or life-safety forecasting.',
    referenceBasis:
      'Heuristic linear composite authored for CrowdDNA M3.5 observability; no clinical or structural validation exists.',
    validationStatus: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
    confidenceOrigin: (ind) => {
      const winAvail = ind.evidence?.window_available;
      if (winAvail === false) {
        return `Reduced rule confidence (${(ind.confidence * 100).toFixed(0)}%) because the 3s temporal sliding window is still warming up (window_available: false, so dN/dt contribution is 0). Not a calibrated error rate.`;
      }
      return `Fixed heuristic confidence (${(ind.confidence * 100).toFixed(0)}%) when both region measurements and temporal window are active (drops to 60% during window warmup). Not a statistical probability of congestion.`;
    },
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

  if (ind.indicator_id === 'IND_OCCUPANCY' && typeof ev.bbox_coverage_proxy === 'number') {
    const pct = (ev.bbox_coverage_proxy * 100).toFixed(2);
    const pedCnt = ev.pedestrian_count ?? activeEntry?.pedestrian_count ?? 'unknown';
    detailParts.push(
      `Detected ${pedCnt} pedestrian(s) cover ${pct}% of the ROI pixel area (elevated alert starts at 35.0%).`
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
  } else if (ind.indicator_id === 'IND_BOTTLENECK' && typeof ev.bbox_coverage_proxy === 'number' && typeof ev.stagnant_ratio === 'number') {
    detailParts.push(
      `Interaction of ${(ev.bbox_coverage_proxy * 100).toFixed(1)}% bbox coverage and ${(ev.stagnant_ratio * 100).toFixed(1)}% stagnation yields ${(ev.bbox_coverage_proxy * ev.stagnant_ratio).toFixed(4)}.`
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
