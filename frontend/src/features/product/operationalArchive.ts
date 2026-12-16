import { apiClient, buildUrl } from '../../api/client';
import { requestInterceptor, responseInterceptor } from '../../api/interceptors';
import type { Shape } from './operations';

export interface Artifact { kind: 'job' | 'live'; id: string }
export interface GeometryRevision { revision: number; created_at: number; author: string; shapes: Shape[] }
export interface Incident {
  kind: Artifact['kind']; artifact: string; id: string; revision: number; frame: number; epoch: number;
  shape: string; type: string; time: number; track?: number; note: string; created_at: number;
  evidence_sha256?: string | null;
  origin: 'server' | 'operator' | 'legacy_browser';
}

export interface OperationalMetric {
  shape_id: string; occupancy: number; peak_occupancy: number; entries: number; exits: number;
  person_seconds: number; forward: number; reverse: number; entries_60s: number; exits_60s: number;
}

export interface HeatmapGrids {
  concentration: number[];
  dwell: number[];
}

export interface OperationalTelemetry {
  active?: GeometryRevision;
  run?: { observations: number; omitted_incidents: number; finished: boolean; metrics: OperationalMetric[] };
  incidents?: Incident[];
  alerts?: Incident[];
  heatmaps?: HeatmapGrids;
}

export interface GateRevisionHistoryEntry {
  revision: number | null;
  gate_revision?: number | null;
  updated_at?: number;
  author?: string;
  entry_ids: string[];
  midpoint_ids: string[];
  exit_ids: string[];
}

export interface OperationalSnapshotHistory {
  active?: GeometryRevision;
  revisions?: GeometryRevision[];
  gate_revisions?: GateRevisionHistoryEntry[];
  runs?: OperationalTelemetry['run'][];
  incidents?: Incident[];
}

export const operationalPath = (artifact: Artifact) => `/api/operations/${artifact.kind}/${encodeURIComponent(artifact.id)}`;
export const incidentPath = (row: Incident) => operationalPath({ kind: row.kind, id: row.artifact }) + '/incidents/' + row.id;
export const incidentEvidence = (row: Incident) => buildUrl(incidentPath(row) + '/evidence');

export async function operationalPut<T>(path: string, payload: object | Blob) {
  const body = payload instanceof Blob ? payload : JSON.stringify(payload);
  return responseInterceptor<T>(await fetch(buildUrl(path), requestInterceptor({
    method: 'PUT', body, headers: { 'Content-Type': payload instanceof Blob ? payload.type : 'application/json' },
  })));
}

export function readTelemetry(path: string, signal: AbortSignal) {
  return apiClient.get<OperationalTelemetry>(path + '/telemetry', signal);
}

export function readSnapshotHistory(path: string, signal: AbortSignal) {
  return apiClient.get<OperationalSnapshotHistory>(path + '?history=true', signal);
}

export async function frameEvidence(jpeg: string) {
  const bytes = Uint8Array.from(atob(jpeg), byte => byte.charCodeAt(0));
  const image = await createImageBitmap(new Blob([bytes], { type: 'image/jpeg' }));
  try {
    const canvas = document.createElement('canvas');
    const scale = Math.min(1, 480 / image.width, 320 / image.height);
    canvas.width = Math.max(1, Math.round(scale * image.width));
    canvas.height = Math.max(1, Math.round(scale * image.height));
    canvas.getContext('2d')?.drawImage(image, 0, 0, canvas.width, canvas.height);
    return await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(blob => blob && blob.size <= 60_000 ? resolve(blob) : reject(new Error('Evidence image could not be saved.')), 'image/jpeg', 0.62);
    });
  } finally {
    image.close();
  }
}
