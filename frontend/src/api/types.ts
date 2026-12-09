/**
 * CrowdDNA API Data Transfer Objects and Schema Contracts.
 * Mirrors FastAPI backend schemas from crowdflow_dna/api/schemas/.
 */

export type JobStatusEnum = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';

export type CountingModeType = 'discrete_tracking' | 'standalone_density' | 'hybrid';

export type PredictionStatusType =
  | 'AVAILABLE'
  | 'UNAVAILABLE'
  | 'INSUFFICIENT_DATA'
  | 'CALIBRATION_REQUIRED'
  | 'EMPTY_SCENE'
  | 'DETECTOR_ERROR'
  | 'MODEL_ERROR'
  | 'MODEL_NOT_TRAINED'
  | 'DATA_QUALITY_INSUFFICIENT'
  | 'LOW_CONFIDENCE'
  | string;

export type PredictionScopeType = 'SCENE' | 'REGION' | 'TRACK' | string;

export interface ModelInfoDTO {
  name: string;
  version: string;
  tier: number;
  backend: string;
  is_calibrated: boolean;
}

export interface CalibrationStatusDTO {
  is_calibrated: boolean;
  calibrated_area_m2?: number | null;
  reprojection_error_m?: number | null;
  calibration_method?: string;
}

export interface RiskPredictionDTO {
  region_id: number;
  label: 'Safe' | 'Congesting' | 'Critical' | string;
  confidence: number;
  status?: PredictionStatusType;
  scope?: PredictionScopeType;
  estimated_density?: number | null;
  mean_speed?: number | null;
}

export interface IndicatorDTO {
  indicator_id: string;
  name: string;
  state:
    | 'NORMAL'
    | 'ELEVATED'
    | 'HIGH'
    | 'CRITICAL'
    | 'INSUFFICIENT_DATA'
    | 'CALIBRATION_REQUIRED'
    | 'UNAVAILABLE'
    | string;
  value: number;
  unit: string;
  region_id: string;
  timestamp_s: number;
  window_duration_s: number;
  explanation: string;
  confidence: number;
  evidence_quality?: string | null;
  confidence_semantics?: string | null;
  validation_status?: string | null;
  evidence: Record<string, unknown>;
  metadata?: {
    formula_version?: string;
    threshold_version?: string;
    evidence_level?: string;
    achieved_dimensions?: string[];
    human_validation_status?: string;
    [key: string]: unknown;
  };
}

export interface RegionMeasurementDTO {
  region_id: string;
  region_name: string;
  pedestrian_count: number;
  occupancy_ratio: number;
  bbox_coverage_proxy: number;
  bbox_union_coverage_proxy?: number | null;
  stagnant_ratio: number;
  counterflow_ratio: number;
  flow_order_param: number;
  mean_speed_px_s: number;
  status: string;
}

export interface VirtualLineDTO {
  line_id: string;
  line_name: string;
  in_count: number;
  out_count: number;
  net_flow: number;
  flow_rate_per_sec: number;
}

export interface TimelineEntryDTO {
  frame_index: number;
  source_frame_index?: number | null;
  timestamp_s?: number | null;
  predictions: RiskPredictionDTO[];
  status?: PredictionStatusType;
  scope?: PredictionScopeType;
  density_ped_m2?: number | null;
  mean_speed_mps?: number | null;
  /** Raw per-frame YOLOv8 pedestrian detections (class=person, before tracker filtering). */
  pedestrian_count?: number | null;
  /** Active persistent multi-object tracking identities on this frame (BoT-SORT / tracker). */
  active_tracks?: number | null;
  /** Cumulative unique tracking identities observed up to this frame. */
  unique_identities?: number | null;
  bbox_coverage_proxy?: number | null;
  flow_order_param?: number | null;
  stagnant_ratio?: number | null;
  counterflow_ratio?: number | null;
  density_mode?: string | null;
  region_measurements?: RegionMeasurementDTO[];
  indicators?: IndicatorDTO[];
  /** Final mode-selected headcount estimate (discrete_tracking, gated hybrid, or standalone density). */
  density_assisted_count?: number | null;
  /** Continuous spatial integral of CSRNet crowd density map (estimated heads). */
  density_map_count?: number | null;
  /** Frame-level strategy: DISCRETE_TRACK | DENSITY_ASSISTED_HYBRID | STANDALONE_DENSITY. */
  estimation_method?: string | null;
}

export interface VideoMetadataDTO {
  fps: number;
  width: number;
  height: number;
  frame_count: number;
  duration_seconds: number;
  sample_rate: number;
  effective_fps?: number | null;
  analyzed_frames?: number | null;
  detector_model?: string | null;
  detector_imgsz?: number | null;
  detector_conf?: number | null;
  tracker_type?: string | null;
  performance?: {
    detector_backend: string;
    detector_precision: string;
    detector_device: string | null;
    detector_batch_size: number;
    density_device: string | null;
    density_precision: string | null;
    encoder: string;
    sampling_interval: number;
    processing_seconds: number;
    analyzed_fps: number;
    source_realtime_factor: number;
    fallback_reasons: string[];
  } | null;
}

export interface MotPredictionDTO {
  frame: number;
  track_id: number;
  x: number;
  y: number;
  w: number;
  h: number;
  conf?: number | null;
}

export interface InferenceResultDTO {
  peak_count?: number | null;
  output_video_path?: string | null;
  source_video_path?: string | null;
  has_source_video?: boolean | null;
  timeline: TimelineEntryDTO[];
  metadata?: VideoMetadataDTO | null;
  model_info?: ModelInfoDTO | null;
  calibration?: CalibrationStatusDTO | null;
  virtual_lines?: VirtualLineDTO[];
  active_indicators?: IndicatorDTO[];
  measurement_summary?: Record<string, unknown> | null;
  mot_predictions?: MotPredictionDTO[] | null;
  has_mot_predictions?: boolean | null;
}

export interface JobResponse {
  job_id: string;
  status: JobStatusEnum;
  source_filename?: string | null;
  counting_mode?: CountingModeType | string | null;
  created_at: string;
  started_at?: string | null;
  completed_at?: string | null;
  error?: string | null;
  result?: InferenceResultDTO | null;
}

export interface SampleInferenceRequest {
  sample_id: string;
  enable_calibration?: boolean;
  enable_density_estimation?: boolean;
  counting_mode?: CountingModeType;
}

export interface HealthStatus {
  status: string;
  timestamp: string;
  version: string;
}

export interface LiveStatus {
  status: string;
}

export interface ReadyStatus {
  status: string;
  ready?: boolean;
  model_loaded: boolean;
  device: string;
}

export interface VersionInfo {
  api_version: string;
  engine_version: string;
}

export interface CheckpointInfo {
  id: string;
  name: string;
  path: string;
  exists: boolean;
  size_mb?: number | null;
  role: string;
}

export interface SampleVideoInfo {
  id: string;
  filename: string;
  relative_path: string;
  size_mb: number;
}

export interface DeviceDiagnosticsDTO {
  python_version: string;
  torch_version: string;
  cuda_build?: string | null;
  cuda_available: boolean;
  gpu_name?: string | null;
  compute_capability?: number[] | null;
  requested_device: string;
  selected_device: string;
  reason: string;
}

export interface SystemDiagnosticsResponse {
  device: DeviceDiagnosticsDTO;
  checkpoints: CheckpointInfo[];
  samples: SampleVideoInfo[];
  persisted_job_count: number;
  max_file_size_mb: number;
  frame_sample_rate: number;
  confidence_threshold: number;
  detector_model?: string | null;
  detector_imgsz?: number | null;
  tracker_type?: string | null;
}

export interface IndicatorValidationRecordDTO {
  indicator_id: string;
  evidence_level: string;
  achieved_dimensions: string[];
  formula_version: string;
  threshold_version: string;
  dataset_coverage: string[];
  evaluation_methodology: string;
  sample_size: Record<string, number>;
  reported_metrics: Record<string, unknown>;
  known_failure_conditions?: string[];
  calibration_requirements?: string;
  human_validation_status: string;
  last_evaluation_provenance: string;
}

export interface SystemValidationResponse {
  manifest_available: boolean;
  schema_version: string;
  reproducibility?: Record<string, unknown>;
  human_behavioural_validation_gate?: {
    status: string;
    distinct_raters?: string[];
    annotated_intervals?: number;
    weighted_kappa_quadratic?: number | null;
    krippendorff_alpha_ordinal?: number | null;
  };
  controlled_heldout_metrics?: Record<string, Record<string, unknown>>;
  controlled_heldout_selected?: Record<string, Record<string, unknown>>;
  trajectory_reference_summary?: Record<string, Record<string, unknown>>;
  perception_perturbation_summary?: Array<Record<string, unknown>>;
  spatial_calibration_pets2009?: Record<string, unknown>;
  indicator_validation_records: Record<string, IndicatorValidationRecordDTO>;
}

export interface ErrorDetail {
  loc?: (string | number)[];
  msg: string;
  type?: string;
}

export interface ErrorResponse {
  detail: string | ErrorDetail[];
  error: string;
  status_code: number;
}

export interface MeasurementCitation {
  metric: string;
  value: string;
  unit: string;
  scope: string;
}

export interface EpistemicStatement {
  category: 'measured_fact' | 'supported_interpretation' | 'possible_cause' | 'unknown';
  statement: string;
}

export interface FrameExplanation {
  frame_index: number;
  source_frame_index: number;
  timestamp_s: number;
  what_happening: string;
  what_changed: string;
  supporting_measurements: MeasurementCitation[];
  why_it_matters: string;
  limitations: string[];
  sampling_note: string;
  temporal_sufficiency: 'SUFFICIENT' | 'WARMUP_OR_GAP' | 'UNAVAILABLE' | 'EMPTY_SCENE';
  regime_note: string;
  epistemic_statements: EpistemicStatement[];
}

export interface TemporalEpisode {
  episode_id: string;
  indicator_id: string;
  indicator_name: string;
  category: string;
  peak_state: string;
  onset_frame: number;
  onset_sample_index: number;
  onset_s: number;
  peak_frame: number;
  peak_sample_index: number;
  peak_s: number;
  end_frame: number;
  end_sample_index: number;
  end_s: number;
  duration_s: number;
  recovered: boolean;
  recovery_s?: number | null;
  peak_value: number;
  unit: string;
  affected_regions: string[];
  supporting_observations: number;
  validation_status: string;
  evidence_level: string;
  summary: string;
  caveat: string;
}

export interface SpatialCellSummary {
  row: number;
  col: number;
  label: string;
  mean_occupancy: number;
  peak_occupancy: number;
  mean_dx_px_s?: number | null;
  mean_dy_px_s?: number | null;
  mean_speed_px_s?: number | null;
  sample_vectors: number;
}

export interface SpatialAnalysisSummary {
  available: boolean;
  grid_rows: number;
  grid_cols: number;
  coordinate_regime: string;
  cells: SpatialCellSummary[];
  hotspots: string[];
  dominant_flow_description: string;
  region_summaries: Array<{
    region_id: string;
    region_name: string;
    mean_count: number;
    peak_count: number;
    peak_union_coverage_pct: number;
    mean_stagnant_pct?: number | null;
    mean_speed_px_s?: number | null;
  }>;
  virtual_lines: Record<string, unknown>[];
  findings: string[];
  limitations: string[];
}

export interface ChartSeriesInsight {
  chart_id: string;
  title: string;
  unit: string;
  supported: boolean;
  unavailable_reason?: string | null;
  valid_points: number;
  missing_points: number;
  min_value?: number | null;
  mean_value?: number | null;
  peak_value?: number | null;
  peak_s?: number | null;
  peak_frame?: number | null;
  interpretation: string;
  limitation: string;
}

export interface SelectedEvidenceFrame {
  role: string;
  sample_index: number;
  source_frame_index: number;
  timestamp_s: number;
  explanation: FrameExplanation;
}

export interface QuantitativeFindings {
  analyzed_frames: number;
  expected_duration_s: number;
  observed_span_s: number;
  sampling_gaps: number;
  insufficient_frames: number;
  empty_frames: number;
  counting_mode: string;
  calibration_mode: string;
  mean_selected_headcount: number;
  peak_selected_headcount: number;
  peak_selected_frame?: number | null;
  peak_selected_s?: number | null;
  mean_raw_detections?: number | null;
  peak_raw_detections?: number | null;
  mean_active_tracks?: number | null;
  peak_active_tracks?: number | null;
  cumulative_unique_identities?: number | null;
  mean_density_map_count?: number | null;
  peak_density_map_count?: number | null;
  mean_union_coverage_pct?: number | null;
  peak_union_coverage_pct?: number | null;
  mean_stagnant_pct?: number | null;
  peak_stagnant_pct?: number | null;
  mean_counterflow_pct?: number | null;
  peak_counterflow_pct?: number | null;
  mean_flow_order?: number | null;
  min_flow_order?: number | null;
  mean_speed_px_s?: number | null;
  mean_speed_mps?: number | null;
  peak_density_ped_m2?: number | null;
  note_occupancy_vs_unique: string;
}

export interface CombinedDiagnosticReport {
  artifact_id: string;
  source_type: 'offline_job' | 'live_recording';
  generated_at: string;
  source_metadata: Record<string, unknown>;
  analysis_configuration: Record<string, unknown>;
  executive_summary: string;
  quantitative_findings: QuantitativeFindings;
  chronological_narrative: string[];
  significant_intervals: TemporalEpisode[];
  spatial_findings: SpatialAnalysisSummary;
  chart_insights: ChartSeriesInsight[];
  selected_evidence_frames: SelectedEvidenceFrame[];
  possible_explanations: string[];
  investigation_recommendations: string[];
  reliability_and_limitations: string[];
  epistemic_notice: string;
}

export interface LiveObservationInsight {
  headline: string;
  what_changed: string;
  supporting_metrics: string[];
  temporal_status: string;
  caveat: string;
}
