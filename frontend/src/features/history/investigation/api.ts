import { apiClient, buildUrl } from '../../../api/client';
import type { Shape } from '../../product/operations';

export type ArtifactKind = 'job' | 'live';
export type MediaState = 'ready' | 'missing' | 'expired' | 'corrupt' | 'unavailable';
export type ArtifactRef = { kind: ArtifactKind; id: string };
export interface InvestigationArtifact extends ArtifactRef {
  title: string;
  status: string;
  created_at: number;
  ended_at: number | null;
  camera_id: string | null;
  venue_id: string | null;
  floor_id: string | null;
  event_id: string | null;
  camera_name?: string | null;
  venue_name?: string | null;
  floor_name?: string | null;
  event_name?: string | null;
  media_state: MediaState;
}
export interface InvestigationEvent {
  id: string;
  kind: 'incident' | 'queue' | 'anomaly' | 'operation' | 'audit';
  title: string;
  severity: string | null;
  artifact_kind: ArtifactKind | null;
  artifact_id: string | null;
  occurred_at: number | null;
  source_time_s: number | null;
  media_time_s: number | null;
  evidence_classification: string | null;
  details: Record<string, unknown>;
  incident_id: string | null;
  queue_id: string | null;
  queue_revision: number | null;
}
export interface SearchCoverageSource {
  source: string;
  label: string;
  description: string;
}
export interface EventSearchCoverage {
  exhaustive: boolean;
  included_sources: SearchCoverageSource[];
  excluded_sources: SearchCoverageSource[];
  disclosure: string;
}
export interface BasisTransition {
  source_time_s: number;
  source_frame_index: number | null;
  from_basis: string;
  to_basis: string;
}
export interface ObservationPoint {
  source_frame_index: number | null;
  source_time_s: number;
  media_time_s: number | null;
  epoch: number | null;
  occupancy: number | null;
  occupancy_basis?: string | null;
  counting_mode?: string | null;
  source_clock?: string | null;
  basis_transition?: string | null;
  valid: boolean;
  gap_before: boolean;
  geometry_revision: number | null;
  gate_revision?: number | null;
}
export interface ComparisonBasis {
  available?: boolean;
  withheld_reason?: string | null;
  value_kind?: string;
  unit?: string;
  scope_kind?: string;
  counting_mode?: string | null;
  source_clock?: string | null;
  coverage?: string;
  occupancy_basis?: string | null;
  observed_bases?: string[];
  basis_transitions?: BasisTransition[];
  compatibility_key?: string | null;
}
export interface InvestigationDetail {
  artifact: InvestigationArtifact;
  media: { state: MediaState; url: string | null; mapping_state: 'verified' | 'unavailable' };
  source_clock?: string;
  counting_mode?: string | null;
  measurement_provenance?: {
    source_clock: string;
    counting_mode: string | null;
    observed_bases: string[];
    basis_transitions: BasisTransition[];
    mixed_basis: boolean;
  };
  timeline: ObservationPoint[];
  geometry_revisions: { revision: number; shapes: Shape[]; unavailable?: boolean }[];
  gate_revisions: { revision: number; gate_revision: number; unavailable?: boolean;
    gates: { entry_ids: string[]; midpoint_ids: string[]; exit_ids: string[] } | null }[];
  events: InvestigationEvent[];
  linked_evidence: {
    queue_reports: { queue_id: string; revision: number; session_id: string; clock?: string; measurement_status?: string;
      definition: { name: string } }[];
    predictive_url: string | null;
    operational_url: string | null;
    measurement_summary?: {
      source_clock: string;
      counting_mode: string | null;
      observed_bases: string[];
      basis_transitions: BasisTransition[];
    };
  };
  comparison: ComparisonBasis | null;
  limitations: string[];
  has_more: boolean;
  next_start_s: number | null;
}
export interface InventoryFilters {
  kind?: ArtifactKind;
  search?: string;
  camera_id?: string;
  venue_id?: string;
  floor_id?: string;
  event_id?: string;
  severity?: string;
  from_ts?: number;
  to_ts?: number;
}
interface PageMeta { limit: number; offset: number; has_more: boolean }
export interface EvidenceAnchorInput { source_timestamp_s: number; source_frame_index?: number; epoch?: number }
export interface EvidenceAnnotationInput { kind: 'note' | 'bookmark'; text: string; anchor?: EvidenceAnchorInput }
export interface EvidenceAnnotation extends Omit<EvidenceAnnotationInput, 'anchor'> {
  id: string;
  anchor: (EvidenceAnchorInput & { media_us: number | null; provenance: 'operator_source_time' | 'exact_observation' }) | null;
  version: number;
  created_at: number;
  updated_at: number;
  created_by: string;
  updated_by: string;
}

const root = '/api/investigation';
export const investigationPath = ({ kind, id }: ArtifactRef) => `${root}/${kind}/${encodeURIComponent(id)}`;

function search(params: Record<string, number | string | undefined>) {
  const result = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) if (value !== undefined && value !== '') result.set(key, String(value));
  return result.size ? `?${result}` : '';
}

export function listInvestigationArtifacts(filters: InventoryFilters, offset: number, signal?: AbortSignal) {
  return apiClient.get<PageMeta & { artifacts: InvestigationArtifact[] }>(`${root}/artifacts${search({ ...filters, limit: 25, offset })}`, signal);
}

export function listInvestigationEvents(filters: InventoryFilters, offset: number, signal?: AbortSignal) {
  return apiClient.get<PageMeta & { events: InvestigationEvent[]; search_coverage?: EventSearchCoverage }>(
    `${root}/events${search({ ...filters, limit: 25, offset })}`,
    signal,
  );
}

export function investigationDetail(ref: ArtifactRef, start_s?: number, signal?: AbortSignal) {
  return apiClient.get<InvestigationDetail>(`${investigationPath(ref)}${search({ start_s, limit: 120 })}`, signal);
}

export const listEvidenceAnnotations = (ref: ArtifactRef, signal?: AbortSignal) =>
  apiClient.get<{ annotations: EvidenceAnnotation[] }>(`${investigationPath(ref)}/annotations`, signal);
export const createEvidenceAnnotation = (ref: ArtifactRef, input: EvidenceAnnotationInput) =>
  apiClient.post<EvidenceAnnotation>(`${investigationPath(ref)}/annotations`, input);
export const replaceEvidenceAnnotation = (ref: ArtifactRef, row: EvidenceAnnotation, input: EvidenceAnnotationInput) =>
  apiClient.patch<EvidenceAnnotation>(`${investigationPath(ref)}/annotations/${encodeURIComponent(row.id)}`, { ...input, expected_version: row.version });
export const removeEvidenceAnnotation = (ref: ArtifactRef, row: EvidenceAnnotation) =>
  apiClient.delete<void>(`${investigationPath(ref)}/annotations/${encodeURIComponent(row.id)}?expected_version=${row.version}`);
export const evidenceBundleUrl = (ref: ArtifactRef, format: 'json' | 'csv' | 'pdf', start_s?: number) =>
  buildUrl(`${investigationPath(ref)}/bundle.${format}${search({ start_s, limit: 120 })}`);

export function seekEvidence(video: HTMLVideoElement | null, mediaTime: number | null) {
  if (!video || mediaTime == null || !Number.isFinite(video.duration) || !Number.isFinite(mediaTime) || mediaTime < 0 || mediaTime > video.duration) return false;
  video.currentTime = mediaTime;
  return true;
}

export function internalEvidencePath(path: string | null) {
  return path?.startsWith('/') && !path.startsWith('//') && !path.includes('\\') ? path : null;
}

export const predictiveEvidenceLink = ({ kind, id }: ArtifactRef) =>
  `/analytics?${new URLSearchParams({ view: 'predictive', [kind === 'job' ? 'job_id' : 'session']: id })}`;
export const monitoringEvidenceLink = ({ kind, id }: ArtifactRef) =>
  kind === 'job' ? `/monitoring?${new URLSearchParams({ job_id: id })}`
    : `/monitoring?${new URLSearchParams({ source: 'camera', session: id })}`;
