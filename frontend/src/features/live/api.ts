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
    receipt_fps?: number; effective_interval?: number; rss_mib?: number; vram_mib?: number;
    sampling_skips?: number; expired_before_analysis?: number;
  };
  observation: Measurement | null;
  events: LiveEvent[];
  recording: { enabled: boolean; exports_ready: boolean; dropped: number; limited_reason?: string };
}

export const endpoint = '/api/live';
export const loadLiveSessions = (signal?: AbortSignal) => apiClient.get<LiveSnapshot[]>(endpoint + '/sessions', signal);
export const sessionPath = (id: string) => endpoint + '/sessions/' + encodeURIComponent(id);
