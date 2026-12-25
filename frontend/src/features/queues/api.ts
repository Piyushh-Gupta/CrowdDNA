import { apiClient, buildUrl } from '../../api/client';
import { operationalPut } from '../product/operationalArchive';
import type { Shape } from '../product/operations';

export type GateDirection = 'forward' | 'reverse';
export type QueueGeometry = {
  region: Extract<Shape, { kind: 'zone' }>;
  entry_gate: Extract<Shape, { kind: 'line' }>;
  exit_gate: Extract<Shape, { kind: 'line' }>;
  service_gate: Extract<Shape, { kind: 'line' }> | null;
};

export type QueueDefinitionPayload = QueueGeometry & {
  name: string;
  camera_id: string;
  venue_id: string | null;
  floor_id: string | null;
  event_id: string | null;
  entry_direction: GateDirection;
  exit_direction: GateDirection;
  service_direction: GateDirection;
};

export interface QueueDefinition extends QueueDefinitionPayload {
  id: string;
  source_id: string | null;
  revision: number;
  created_at: number;
  created_by: string;
  retired: boolean;
}

export interface QueueSessionRef {
  session_id: string;
  revision: number;
  started_at: number;
  updated_at: number;
  status: 'active' | 'finished' | 'interrupted';
  runtime_state?: string | null;
  recording_available: boolean;
}

export interface QueueSample {
  timestamp_s: number;
  media_us: number | null;
  epoch: number;
  source_frame_index: number;
  valid: boolean;
  gap_before: boolean;
  occupancy: number | null;
  estimated_queue_length: number | null;
  arrivals: number;
  services: number | null;
  exits: number;
  arrival_rate_per_min: number | null;
  service_rate_per_min: number | null;
  throughput_per_min: number | null;
  connected_span_s: number;
  growth_per_min: number | null;
  observed_wait_count: number;
  observed_wait_mean_s: number | null;
  censored_wait_count: number;
  active_wait_count: number;
  estimated_wait_s: null;
}

export interface QueueEvent {
  id: string;
  kind: 'arrival' | 'service' | 'exit' | 'wait_observed' | 'wait_censored';
  timestamp_s: number;
  media_us: number | null;
  epoch: number;
  source_frame_index: number;
  track_id: number;
  wait_s: number | null;
  reason: string | null;
}

export interface QueueSessionReport extends Omit<QueueSessionRef, 'revision'> {
  definition: QueueDefinition;
  clock: string;
  measurement_status: 'observed' | 'insufficient_data';
  limits: Record<string, unknown>;
  summary: QueueSample | null;
  series: QueueSample[];
  events: QueueEvent[];
}

const root = '/api/queues';
const queuePath = (id: string) => `${root}/${encodeURIComponent(id)}`;
const sessionsPath = (id: string) => `${queuePath(id)}/sessions`;
const reportPath = (id: string, session: Pick<QueueSessionRef, 'session_id' | 'revision'>, extension = '') =>
  `${sessionsPath(id)}/${encodeURIComponent(session.session_id)}${extension}?revision=${session.revision}`;

export const listQueues = (cameraId: string, signal?: AbortSignal) =>
  apiClient.get<{ queues: QueueDefinition[] }>(
    `${root}?camera_id=${encodeURIComponent(cameraId)}&include_retired=true`, signal,
  );
export const queueRevisions = (id: string, signal?: AbortSignal) =>
  apiClient.get<{ revisions: QueueDefinition[] }>(`${queuePath(id)}/revisions`, signal);
export const queueSessions = (id: string, signal?: AbortSignal) =>
  apiClient.get<{ sessions: QueueSessionRef[] }>(sessionsPath(id), signal);
export const queueReport = (id: string, session: Pick<QueueSessionRef, 'session_id' | 'revision'>, signal?: AbortSignal) =>
  apiClient.get<QueueSessionReport>(reportPath(id, session), signal);
export const persistQueue = (payload: QueueDefinitionPayload, revision?: QueueDefinition) => revision
  ? operationalPut<QueueDefinition>(queuePath(revision.id), { ...payload, expected_revision: revision.revision })
  : apiClient.post<QueueDefinition>(root, payload);
export const retireQueue = (row: QueueDefinition) =>
  apiClient.delete<void>(`${queuePath(row.id)}?expected_revision=${row.revision}`);
export const queueExportUrl = (id: string, session: QueueSessionRef, format: 'csv' | 'json') =>
  buildUrl(reportPath(id, session, `.${format}`));
