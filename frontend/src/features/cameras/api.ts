import { apiClient } from '../../api/client';
import type { LiveDiagnosticsResponse } from '../live/api';

export type CameraStatus =
  | 'registered'
  | 'unmonitored'
  | 'connecting'
  | 'streaming'
  | 'stale'
  | 'paused'
  | 'reconnecting'
  | 'failed'
  | 'disabled';

export type ConnectivityStatus = 'unverified' | 'reachable' | 'unreachable';

export interface CameraSessionConfig {
  counting_mode: 'discrete_tracking' | 'hybrid' | 'standalone_density';
  sampling: 'fixed' | 'adaptive';
  interval: number;
  stale_after_s: number;
  gap_reset_s: number;
  timeout_s: number;
  retries: number;
  replay_loop: boolean;
  recording: boolean;
  record_seconds: number;
  experimental_notifications: boolean;
  persistence_s: number;
  hysteresis_s: number;
  cooldown_s: number;
  calibration: {
    image_points: [number, number][];
    world_points_m: [number, number][];
  } | null;
}

export const DEFAULT_CAMERA_CONFIG: CameraSessionConfig = {
  counting_mode: 'discrete_tracking',
  sampling: 'fixed',
  interval: 3,
  stale_after_s: 1.0,
  gap_reset_s: 2.0,
  timeout_s: 8.0,
  retries: 3,
  replay_loop: false,
  recording: false,
  record_seconds: 60,
  experimental_notifications: false,
  persistence_s: 1.0,
  hysteresis_s: 1.0,
  cooldown_s: 15.0,
  calibration: null,
};

export interface CameraDiagnostics {
  session_id: string | null;
  active_session_id: string | null;
  session_state: string | null;
  source_fps: number | null;
  analyzed_fps: number | null;
  receipt_fps: number | null;
  fresh: boolean;
  age_ms: number | null;
  latency_ms: number | null;
  inference_ms: number | null;
  scheduler_wait_ms: number | null;
  captured_frames: number;
  analyzed_frames: number;
  dropped_frames: number;
  overwritten_before_analysis: number;
  expired_before_analysis: number;
  last_observed_at: number | null;
  last_error: string | null;
  recording_enabled: boolean;
  recording_exports_ready: boolean;
}

export interface ManagedCamera {
  id: string;
  version: number;
  display_name: string;
  source_id: string;
  source_kind: string;
  source_available: boolean;
  location: string;
  tags: string[];
  description: string;
  enabled: boolean;
  status: CameraStatus;
  connectivity_status: ConnectivityStatus;
  config: CameraSessionConfig;
  owner_username: string;
  created_by: string;
  updated_by: string;
  created_at: number;
  updated_at: number;
  last_session_id: string | null;
  last_observed_at: number | null;
  last_error: string | null;
  last_test: {
    at: number;
    ok: boolean;
    summary: string;
    latency_ms: number | null;
  } | null;
  diagnostics: CameraDiagnostics;
}

export interface CameraSummary {
  total: number;
  enabled: number;
  disabled: number;
  active_monitoring: number;
  streaming: number;
  stale: number;
  failed: number;
  registered: number;
  unmonitored: number;
}

export interface CameraListResponse {
  schema_version: number;
  cameras: ManagedCamera[];
  summary: CameraSummary;
  admission: LiveDiagnosticsResponse['admission'] | null;
  scheduler: LiveDiagnosticsResponse['scheduler'] | null;
  resources: LiveDiagnosticsResponse['resources'] | null;
}

export interface EnrolledSourceInfo {
  id: string;
  kind: string;
  width: number;
  height: number;
  fps: number;
}

export interface ConnectionTestResult {
  camera_id: string;
  source_id: string;
  source_kind: string;
  ok: boolean;
  reachable: boolean;
  checked_at: number;
  latency_ms: number | null;
  width: number | null;
  height: number | null;
  fps: number | null;
  detail: string;
}

export interface CameraFilters {
  search?: string;
  status?: string;
  kind?: string;
  tag?: string;
  enabled?: '' | 'true' | 'false';
  venue_id?: string;
  floor_id?: string;
  event_id?: string;
}

export interface CameraCreatePayload {
  display_name: string;
  source_id: string;
  location: string;
  tags: string[];
  description: string;
  enabled: boolean;
  owner_username?: string;
  config: CameraSessionConfig;
}

export interface CameraUpdatePayload extends Partial<CameraCreatePayload> {
  expected_version?: number;
}

export const ALL_CAMERA_STATUSES: CameraStatus[] = [
  'registered',
  'unmonitored',
  'connecting',
  'streaming',
  'stale',
  'paused',
  'reconnecting',
  'failed',
  'disabled',
];

export const ACTIVE_CAMERA_STATUSES = new Set<CameraStatus>([
  'connecting',
  'streaming',
  'stale',
  'paused',
  'reconnecting',
]);

export function loadEnrolledSources(signal?: AbortSignal): Promise<EnrolledSourceInfo[]> {
  return apiClient.get<EnrolledSourceInfo[]>('/api/cameras/sources', signal);
}

export function loadCameras(filters?: CameraFilters, signal?: AbortSignal): Promise<CameraListResponse> {
  const params = new URLSearchParams();
  if (filters?.search?.trim()) params.set('search', filters.search.trim());
  if (filters?.status) params.set('status', filters.status);
  if (filters?.kind) params.set('kind', filters.kind);
  if (filters?.tag?.trim()) params.set('tag', filters.tag.trim());
  if (filters?.enabled === 'true' || filters?.enabled === 'false') {
    params.set('enabled', filters.enabled);
  }
  if (filters?.venue_id) params.set('venue_id', filters.venue_id);
  if (filters?.floor_id) params.set('floor_id', filters.floor_id);
  if (filters?.event_id) params.set('event_id', filters.event_id);
  const qs = params.toString();
  return apiClient.get<CameraListResponse>(qs ? `/api/cameras?${qs}` : '/api/cameras', signal);
}

export function createCamera(payload: CameraCreatePayload): Promise<ManagedCamera> {
  return apiClient.post<ManagedCamera>('/api/cameras', payload);
}

export function updateCamera(id: string, payload: CameraUpdatePayload): Promise<ManagedCamera> {
  return apiClient.patch<ManagedCamera>(`/api/cameras/${encodeURIComponent(id)}`, payload);
}

export function deleteCamera(id: string): Promise<void> {
  return apiClient.delete<void>(`/api/cameras/${encodeURIComponent(id)}`);
}

export function testCameraConnection(id: string): Promise<ConnectionTestResult> {
  return apiClient.post<ConnectionTestResult>(`/api/cameras/${encodeURIComponent(id)}/test`);
}

export function controlCameraSession(
  id: string,
  action: 'start' | 'stop' | 'pause' | 'resume' | 'reconnect',
): Promise<ManagedCamera> {
  return apiClient.post<ManagedCamera>(`/api/cameras/${encodeURIComponent(id)}/${action}`);
}
