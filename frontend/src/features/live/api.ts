import { apiClient } from '../../api/client';
import type { IndicatorDTO, LiveObservationInsight, MotPredictionDTO } from '../../api/types';
import type { SpatialScene } from '../product/spatialPlayback';

export interface LiveSource {
  id: string;
  kind: string;
}

export interface Measurement {
  observation: number;
  source_frame_index?: number;
  timestamp_s: number;
  source_timestamp_s?: number | null;
  epoch?: number;
  captured_at: number;
  estimated_count: number | null;
  active_tracks: number | null;
  density_map_count: number | null;
  density_observed_at?: number | null;
  observed_interval_s?: number;
  density_mode: string | null;
  density_status: string | null;
  physical_density_m2: number | null;
  latency_ms: number;
  age_ms?: number | null;
  fresh: boolean;
  valid?: boolean;
  window?: { mean_flow_order_param: number } | null;
  regions: { bbox_union_coverage_proxy?: number; mean_speed_px_s?: number }[];
  indicators: IndicatorDTO[];
  tracks: MotPredictionDTO[];
  insight?: LiveObservationInsight;
  jpeg?: string;
}

interface LiveEvent {
  type: string;
  state?: string;
  detail?: string;
  captured_at?: number;
  at?: number;
  indicator?: IndicatorDTO;
}

export interface LiveSnapshot {
  id: string;
  state: string;
  source: LiveSource;
  config: { counting_mode: string; stale_after_s: number; interval?: number };
  metadata: {
    width?: number;
    height?: number;
    source_fps?: number;
    timestamp_origin?: 'nominal_file_grid' | 'frame_receipt' | string;
    detector_device?: string;
    calibration?: string;
    plane?: SpatialScene['plane'];
  };
  metrics: {
    captured_frames?: number; analyzed_frames?: number; analyzed_fps?: number; dropped_frames?: number;
    receipt_fps?: number; effective_interval?: number; resource_scope?: string; rss_mib?: number; process_rss_mib?: number;
    vram_mib?: number; process_vram_allocated_mib?: number | null;
    vram_reserved_mib?: number | null; process_vram_reserved_mib?: number | null;
    cpu_pct?: number | null; system_cpu_pct?: number | null; gpu_utilization_pct?: number | null;
    inference_ms?: number | null; scheduler_wait_ms?: number | null;
    sampling_skips?: number; expired_before_analysis?: number; overwritten_before_analysis?: number;
  };
  observation: Measurement | null;
  events: LiveEvent[];
  recording: { enabled: boolean; exports_ready: boolean; dropped: number; limited_reason?: string };
}

export interface LiveAdmissionDiagnostics {
  mode: 'single_stream' | 'experimental_two_stream';
  configured_max_live_sessions: number;
  experimental_limit: number;
  config_error?: string | null;
  active_live_sessions: number;
  available_live_slots: number;
  offline_active: number;
  offline_excluded: boolean;
  rejected_live: number;
  rejected_offline: number;
  last_rejection_reason?: string | null;
}

export interface LiveDiagnosticsResponse {
  admission: LiveAdmissionDiagnostics;
  scheduler: {
    max_concurrent: number;
    active: number;
    queue_depth: number;
    max_queue_depth: number;
    turns_completed: number;
    avg_wait_ms: number;
    max_wait_ms: number;
    last_wait_ms: number;
  };
  resources: {
    scope?: string;
    rss_mib: number | null;
    process_rss_mib?: number | null;
    system_ram_used_mib: number | null;
    system_ram_total_mib: number | null;
    cpu_pct: number | null;
    system_cpu_pct?: number | null;
    gpu_supported: boolean;
    vram_mib: number | null;
    vram_allocated_mib: number | null;
    process_vram_allocated_mib?: number | null;
    vram_reserved_mib: number | null;
    process_vram_reserved_mib?: number | null;
    vram_total_mib: number | null;
    gpu_utilization_pct: number | null;
  };
  sessions: Array<{
    id: string;
    state: string;
    source: LiveSource;
    counting_mode: string;
    sampling: string;
    source_fps?: number | null;
    analyzed_fps?: number | null;
    receipt_fps?: number | null;
    dropped_frames?: number | null;
    fresh: boolean;
    age_ms?: number | null;
    latency_ms?: number | null;
    inference_ms?: number | null;
    scheduler_wait_ms?: number | null;
  }>;
}

export const endpoint = '/api/live';
export const loadLiveSessions = (signal?: AbortSignal) => apiClient.get<LiveSnapshot[]>(endpoint + '/sessions', signal);
export const loadLiveDiagnostics = (signal?: AbortSignal) => apiClient.get<LiveDiagnosticsResponse>(endpoint + '/diagnostics', signal);
export const sessionPath = (id: string) => endpoint + '/sessions/' + encodeURIComponent(id);
