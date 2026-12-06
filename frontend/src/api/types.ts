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
}

export interface RegionMeasurementDTO {
  region_id: string;
  region_name: string;
  pedestrian_count: number;
  occupancy_ratio: number;
  bbox_coverage_proxy: number;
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
