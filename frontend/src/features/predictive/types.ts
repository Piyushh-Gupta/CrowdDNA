export type AvailabilityStatus = 'AVAILABLE' | 'EXPERIMENTAL' | 'INSUFFICIENT_DATA' | 'UNAVAILABLE';
export type ForecastModelName = 'last_value_persistence' | 'damped_holt_conformal';

export interface TemporalFeaturePoint {
  index: number;
  timestamp_s: number;
  occupancy: number;
  occupancy_basis?: string | null;
  active_tracks: number | null;
  raw_detections: number | null;
  rate_of_change_per_s: number | null;
  rolling_mean: number | null;
  rolling_std: number | null;
  ema: number | null;
  rolling_median: number | null;
  rolling_mad: number | null;
  robust_z: number | null;
  stagnant_ratio: number | null;
  counterflow_ratio: number | null;
  flow_order_param: number | null;
  bbox_coverage_proxy: number | null;
  physical_density_m2: number | null;
  mean_speed_mps: number | null;
  gap_before: boolean;
  valid: boolean;
  continuity_ended?: boolean;
}

export interface PredictiveHorizonPoint {
  horizon_s: number;
  target_timestamp_s: number;
  predicted_occupancy: number;
  lower_80: number;
  upper_80: number;
  lower_95: number;
  upper_95: number;
  persistence_baseline: number;
  damped_trend_baseline: number;
}

export interface OccupancyForecastResult {
  status: AvailabilityStatus;
  model_name: string;
  scope_kind: 'scene' | 'zone';
  scope_id: string | null;
  horizon_s: number;
  step_s: number;
  origin_timestamp_s: number | null;
  origin_occupancy: number | null;
  recent_slope_per_s: number | null;
  contiguous_points: number;
  occupancy_basis?: string | null;
  basis_transition_count?: number;
  residual_mae: number | null;
  residual_rmse: number | null;
  interval_method: string;
  unavailable_reason: string | null;
  limitations: string[];
  points: PredictiveHorizonPoint[];
}

export interface AnomalyFinding {
  anomaly_id: string;
  kind: 'occupancy_surge' | 'accumulation_spike' | 'movement_pattern_shift';
  severity: 'info' | 'warning' | 'critical';
  evidence_classification: 'experimental_indicator';
  start_timestamp_s: number;
  end_timestamp_s: number;
  peak_timestamp_s: number;
  duration_s: number;
  metric_name: string;
  metric_unit: string;
  observed_value: number;
  baseline_median: number;
  baseline_mad: number;
  robust_z: number;
  calibrated: boolean;
  explanation: string;
  limitations: string[];
}

export interface PredictiveAnalysisResponse {
  source_kind: 'job' | 'live' | 'series';
  evidence_kind: 'job' | 'recording' | 'live' | 'stale' | 'unavailable';
  artifact_id: string;
  camera_id: string | null;
  zone_id: string | null;
  calibrated: boolean;
  experimental_notice: string;
  contiguous_observations: number;
  gap_count: number;
  stale_or_invalid_dropped: number;
  occupancy_basis?: string | null;
  observed_occupancy_bases?: string[];
  basis_transition_count?: number;
  historical_summary: Record<string, number | null>;
  history: TemporalFeaturePoint[];
  forecast: OccupancyForecastResult;
  anomalies: AnomalyFinding[];
  disclosures: string[];
}

export interface BaselineModelComparison {
  input_kind: 'ground_truth_counts' | 'detector_estimates';
  observation_fps: number;
  observation_sample_stride: number;
  interval_method: string | null;
  model_name: string;
  split_kind: 'chronological_holdout' | 'leave_one_sequence_out';
  sequence_id: string;
  horizon_s: number;
  n_samples: number;
  mae: number | null;
  rmse: number | null;
  smape_pct: number | null;
  pi80_coverage_pct: number | null;
  pi95_coverage_pct: number | null;
}

export interface PredictiveEvaluationReport {
  methodology_version: 'deployed_native_cadence_v1';
  generated_at: number;
  ground_truth_sources: string[];
  detector_estimate_sources: string[];
  step_s: number;
  horizons_s: number[];
  total_evaluation_windows: number;
  methodology_notes: string[];
  limitations: string[];
  aggregate_by_model: Record<string, Record<string, number | null>>;
  results: BaselineModelComparison[];
}
