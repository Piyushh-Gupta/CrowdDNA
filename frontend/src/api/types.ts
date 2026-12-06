/**
 * CrowdDNA API Data Transfer Objects and Schema Contracts.
 * Mirrors FastAPI backend schemas from crowdflow_dna/api/schemas/.
 */

export type JobStatusEnum = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';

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
  state: 'NORMAL' | 'ELEVATED' | 'HIGH' | 'CRITICAL' | 'INSUFFICIENT_DATA' | 'CALIBRATION_REQUIRED' | 'UNAVAILABLE' | string;
  value: number;
  unit: string;
  region_id: string;
  timestamp_s: number;
  window_duration_s: number;
  explanation: string;
  confidence: number;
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
  predictions: RiskPredictionDTO[];
  status?: PredictionStatusType;
  scope?: PredictionScopeType;
  density_ped_m2?: number | null;
  mean_speed_mps?: number | null;
  pedestrian_count?: number | null;
  active_tracks?: number | null;
  unique_identities?: number | null;
  bbox_coverage_proxy?: number | null;
  flow_order_param?: number | null;
  stagnant_ratio?: number | null;
  counterflow_ratio?: number | null;
  density_mode?: string | null;
  region_measurements?: RegionMeasurementDTO[];
  indicators?: IndicatorDTO[];
  density_assisted_count?: number | null;
  density_map_count?: number | null;
  estimation_method?: string | null;
}

export interface VideoMetadataDTO {
  fps: number;
  width: number;
  height: number;
  frame_count: number;
  duration_seconds: number;
  sample_rate: number;
}

export interface InferenceResultDTO {
  output_video_path?: string | null;
  timeline: TimelineEntryDTO[];
  metadata?: VideoMetadataDTO | null;
  model_info?: ModelInfoDTO | null;
  calibration?: CalibrationStatusDTO | null;
  virtual_lines?: VirtualLineDTO[];
  active_indicators?: IndicatorDTO[];
  measurement_summary?: Record<string, unknown> | null;
}

export interface JobResponse {
  job_id: string;
  status: JobStatusEnum;
  created_at: string;
  started_at?: string | null;
  completed_at?: string | null;
  error?: string | null;
  result?: InferenceResultDTO | null;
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
