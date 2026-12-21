import { apiClient, buildUrl } from '../../api/client';

export type CrossCameraWindowPreset = '15m' | '1h' | '6h' | '24h' | '7d' | 'custom';
export type CrossCameraSeverityFilter = 'all' | 'critical' | 'warning' | 'info';
export type CrossCameraCategoryFilter =
  | 'all'
  | 'zone_alert'
  | 'line_crossing'
  | 'experimental_indicator'
  | 'session_lifecycle'
  | 'connectivity'
  | 'bookmark';
export type CrossCameraSourceKindFilter = 'all' | 'camera_live' | 'live_unassigned' | 'offline_job';
export type CrossCameraExportFormat = 'json' | 'csv';
export type CrossCameraExportScope = 'events' | 'coverage' | 'combined';

export type CrossCameraClockProvenance =
  | 'wall_clock_receipt'
  | 'session_aligned_replay'
  | 'checkpoint_ingest_time'
  | 'source_media_clock'
  | 'session_replay'
  | 'checkpoint_ingest'
  | 'media_clock'
  | (string & {});

export type CrossCameraFreshnessBasis =
  | 'recorded_frame_level'
  | 'recorded_frames'
  | 'session_counters'
  | 'unavailable_unrecorded'
  | (string & {});

export interface CrossCameraAvailableCamera {
  id: string;
  display_name: string;
  source_id?: string | null;
  source_kind?: string | null;
  location: string;
  tags: string[];
  status: string;
  enabled?: boolean;
}

export interface CrossCameraDrillDown {
  monitoring_url?: string | null;
  wall_url?: string | null;
  report_url?: string | null;
  analytics_url?: string | null;
  monitoring?: string | null;
  wall?: string | null;
  reports?: string | null;
  logs?: string | null;
  analytics?: string | null;
}

export interface CrossCameraEventItem {
  event_id: string;
  category: string;
  severity: 'critical' | 'warning' | 'info' | (string & {});
  event_type: string;
  source_kind: string;
  source_id?: string | null;
  camera_id: string | null;
  camera_name: string | null;
  camera_deleted?: boolean;
  location?: string | null;
  artifact_kind: 'live' | 'job' | string;
  artifact_id: string;
  session_id?: string | null;
  job_id?: string | null;
  session_state?: string | null;
  occurred_at_unix: number | null;
  clock_provenance: CrossCameraClockProvenance;
  clock_provenance_label?: string | null;
  stream_time_s?: number | null;
  frame?: number | null;
  epoch?: number | null;
  revision?: number | null;
  experimental: boolean;
  stale?: boolean;
  title?: string | null;
  summary: string;
  note?: string | null;
  incident_path?: string | null;
  drilldown: CrossCameraDrillDown;
  evidence_url?: string | null;
}

export interface CrossCameraEventsParams {
  camera_ids?: string[];
  severity?: CrossCameraSeverityFilter;
  category?: CrossCameraCategoryFilter;
  source_kind?: CrossCameraSourceKindFilter;
  search?: string;
  window_preset?: CrossCameraWindowPreset;
  start_at?: number | string;
  end_at?: number | string;
  limit?: number;
  offset?: number;
}

export interface CrossCameraEventsResponse {
  events: CrossCameraEventItem[];
  total: number;
  available_cameras: CrossCameraAvailableCamera[];
  has_available_cameras_field: boolean;
  clock_provenance_notes: string[];
  excluded_offline_count?: number;
  stale_excluded_count?: number;
  epistemic_notice?: string;
}

export interface CrossCameraCorrelationMember {
  event_id: string;
  camera_id: string | null;
  camera_name: string;
  camera_deleted?: boolean;
  category: string;
  severity: string;
  event_type?: string;
  source_kind?: string;
  artifact_id?: string;
  session_id?: string | null;
  job_id?: string | null;
  occurred_at_unix: number | null;
  clock_provenance?: CrossCameraClockProvenance;
  stream_time_s?: number | null;
  experimental: boolean;
  summary: string;
  drilldown: CrossCameraDrillDown;
}

export interface CrossCameraCorrelationGroup {
  correlation_id: string;
  rule_id: string;
  rule_name: string;
  classification: string;
  window_start_unix: number | null;
  window_end_unix: number | null;
  span_s: number;
  camera_ids: string[];
  camera_names: string[];
  shared_location: string | null;
  shared_tags: string[];
  evidence_note: string;
  clock_provenance_summary?: Record<string, unknown> | string;
  members: CrossCameraCorrelationMember[];
}

export interface CrossCameraCorrelationsParams extends CrossCameraEventsParams {
  window_s?: number;
}

export interface CrossCameraCorrelationsResponse {
  window_s: number;
  groups: CrossCameraCorrelationGroup[];
  excluded_offline_count: number | null;
  stale_excluded_count: number | null;
  clock_provenance_summary?: string;
  limitations: string[];
}

export interface CrossCameraEventSeverityCounts {
  critical: number;
  warning: number;
  info: number;
}

export interface CrossCameraCameraCoverage {
  camera_id: string;
  camera_name: string;
  camera_deleted?: boolean;
  source_id?: string | null;
  source_kind: string;
  location: string;
  tags: string[];
  status: string;
  availability_pct: number | null;
  monitored_span_s: number | null;
  downtime_or_unmonitored_s: number | null;
  freshness_pct: number | null;
  freshness_basis: CrossCameraFreshnessBasis;
  captured_frames: number | null;
  analyzed_frames: number | null;
  dropped_frames: number | null;
  overwritten_before_analysis?: number | null;
  expired_before_analysis?: number | null;
  yield_pct: number | null;
  observation_gaps: number | null;
  max_gap_s: number | null;
  total_gap_s?: number | null;
  session_count?: number | null;
  failed_sessions: number | null;
  reconnect_events: number | null;
  avg_analyzed_fps?: number | null;
  source_fps?: number | null;
  event_counts_by_severity: CrossCameraEventSeverityCounts;
  latest_fresh_count: number | null;
  latest_count_fresh?: boolean;
  peak_observed_count: number | null;
  mean_observed_count: number | null;
  last_observed_at?: number | null;
  drilldown: CrossCameraDrillDown;
}

export interface CrossCameraCoverageParams {
  camera_ids?: string[];
  window_preset?: CrossCameraWindowPreset;
  start_at?: number | string;
  end_at?: number | string;
}

export interface CrossCameraCoverageResponse {
  coverage_basis?: string;
  label?: string;
  window_start?: number | null;
  window_end?: number | null;
  window_duration_s: number | null;
  available_cameras: CrossCameraAvailableCamera[];
  scientific_disclosures: string[];
  cameras: CrossCameraCameraCoverage[];
}

export interface CrossCameraExportParams extends CrossCameraCorrelationsParams {
  format: CrossCameraExportFormat;
  scope: CrossCameraExportScope;
}

export const WINDOW_PRESET_SECONDS: Record<Exclude<CrossCameraWindowPreset, 'custom'>, number> = {
  '15m': 15 * 60,
  '1h': 60 * 60,
  '6h': 6 * 60 * 60,
  '24h': 24 * 60 * 60,
  '7d': 7 * 24 * 60 * 60,
};

export function resolveWindowRange(
  preset: CrossCameraWindowPreset,
  customStart?: number,
  customEnd?: number,
): { start_at?: number; end_at?: number } {
  if (preset === 'custom') {
    return { start_at: customStart, end_at: customEnd };
  }
  const endAt = Math.floor(Date.now() / 1000);
  return {
    start_at: endAt - WINDOW_PRESET_SECONDS[preset],
    end_at: endAt,
  };
}

function appendFilterParams(
  searchParams: URLSearchParams,
  params: CrossCameraCorrelationsParams,
): void {
  if (params.camera_ids && params.camera_ids.length > 0) {
    for (const cameraId of params.camera_ids) {
      if (cameraId.trim()) {
        searchParams.append('camera_ids', cameraId.trim());
      }
    }
  }
  if (params.severity && params.severity !== 'all') {
    searchParams.set('severity', params.severity);
  }
  if (params.category && params.category !== 'all') {
    searchParams.set('category', params.category);
  }
  if (params.source_kind && params.source_kind !== 'all') {
    searchParams.set('source_kind', params.source_kind);
  }
  if (params.search && params.search.trim()) {
    searchParams.set('search', params.search.trim());
  }
  if (params.window_preset) {
    searchParams.set('window_preset', params.window_preset);
  }
  if (params.start_at !== undefined && params.start_at !== '') {
    searchParams.set('start_at', String(params.start_at));
  }
  if (params.end_at !== undefined && params.end_at !== '') {
    searchParams.set('end_at', String(params.end_at));
  }
  if (params.window_s !== undefined && Number.isFinite(params.window_s)) {
    searchParams.set('window_s', String(params.window_s));
  }
  if (params.limit !== undefined && Number.isFinite(params.limit)) {
    searchParams.set('limit', String(params.limit));
  }
  if (params.offset !== undefined && Number.isFinite(params.offset)) {
    searchParams.set('offset', String(params.offset));
  }
}

function isObjectRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

function asString(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

function asNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function asStringArray(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((v): v is string => typeof v === 'string') : [];
}

function normalizeDrilldown(raw: Record<string, unknown>): CrossCameraDrillDown {
  const nested = isObjectRecord(raw.drilldown)
    ? raw.drilldown
    : isObjectRecord(raw.drill_down)
      ? raw.drill_down
      : {};
  return {
    monitoring_url:
      asString(nested.monitoring_url) ??
      asString(nested.monitoring) ??
      asString(raw.monitoring_url),
    wall_url: asString(nested.wall_url) ?? asString(nested.wall) ?? asString(raw.wall_url),
    report_url:
      asString(nested.report_url) ?? asString(nested.reports) ?? asString(raw.report_url),
    analytics_url: asString(nested.analytics_url) ?? asString(nested.analytics),
    logs: asString(nested.logs),
  };
}

function normalizeAvailableCameras(rawList: unknown): CrossCameraAvailableCamera[] {
  if (!Array.isArray(rawList)) return [];
  const results: CrossCameraAvailableCamera[] = [];
  for (const item of rawList) {
    if (!isObjectRecord(item)) continue;
    const id = asString(item.id) ?? asString(item.camera_id);
    if (!id) continue;
    results.push({
      id,
      display_name: asString(item.display_name) ?? asString(item.camera_name) ?? id,
      source_id: asString(item.source_id),
      source_kind: asString(item.source_kind),
      location: asString(item.location) ?? '',
      tags: asStringArray(item.tags),
      status: asString(item.status) ?? 'unmonitored',
      enabled: typeof item.enabled === 'boolean' ? item.enabled : undefined,
    });
  }
  return results;
}

function normalizeEventItem(raw: Record<string, unknown>): CrossCameraEventItem | null {
  const eventId = asString(raw.event_id) ?? asString(raw.id);
  if (!eventId) return null;
  const title = asString(raw.title);
  const detail = asString(raw.detail);
  const summary = asString(raw.summary) ?? (title && detail ? `${title} — ${detail}` : title ?? detail ?? eventId);
  const category = asString(raw.category) ?? 'zone_alert';
  const experimental =
    typeof raw.experimental === 'boolean'
      ? raw.experimental
      : category === 'experimental_indicator' || category === 'line_crossing';
  const artifactKind = asString(raw.artifact_kind) ?? (raw.source_kind === 'offline_job' ? 'job' : 'live');
  const artifactId =
    asString(raw.artifact_id) ?? asString(raw.session_id) ?? asString(raw.job_id) ?? '';

  return {
    event_id: eventId,
    category,
    severity: asString(raw.severity) ?? 'info',
    event_type: asString(raw.event_type) ?? category,
    source_kind: asString(raw.source_kind) ?? 'camera_live',
    source_id: asString(raw.source_id),
    camera_id: asString(raw.camera_id),
    camera_name: asString(raw.camera_name),
    camera_deleted: Boolean(raw.camera_deleted),
    location: asString(raw.location),
    artifact_kind: artifactKind,
    artifact_id: artifactId,
    session_id: asString(raw.session_id) ?? (artifactKind === 'live' ? artifactId || null : null),
    job_id: asString(raw.job_id) ?? (artifactKind === 'job' ? artifactId || null : null),
    session_state: asString(raw.session_state),
    occurred_at_unix: asNumber(raw.occurred_at_unix) ?? asNumber(raw.occurred_at) ?? asNumber(raw.timestamp),
    clock_provenance: (asString(raw.clock_provenance) ?? 'wall_clock_receipt') as CrossCameraClockProvenance,
    clock_provenance_label: asString(raw.clock_provenance_label),
    stream_time_s: asNumber(raw.stream_time_s),
    frame: asNumber(raw.frame),
    epoch: asNumber(raw.epoch),
    revision: asNumber(raw.revision),
    experimental,
    stale: typeof raw.stale === 'boolean' ? raw.stale : undefined,
    title,
    summary,
    note: asString(raw.note),
    incident_path: asString(raw.incident_path),
    drilldown: normalizeDrilldown(raw),
    evidence_url: asString(raw.evidence_url),
  };
}

export function normalizeEventsResponse(raw: unknown): CrossCameraEventsResponse {
  if (!isObjectRecord(raw)) {
    return {
      events: [],
      total: 0,
      available_cameras: [],
      has_available_cameras_field: false,
      clock_provenance_notes: [],
    };
  }
  const rawEvents = Array.isArray(raw.events) ? raw.events : [];
  const events: CrossCameraEventItem[] = [];
  for (const item of rawEvents) {
    if (!isObjectRecord(item)) continue;
    const norm = normalizeEventItem(item);
    if (norm) events.push(norm);
  }
  const hasAvailableCamerasField = Array.isArray(raw.available_cameras);
  return {
    events,
    total: asNumber(raw.total) ?? asNumber(raw.total_count) ?? events.length,
    available_cameras: normalizeAvailableCameras(raw.available_cameras),
    has_available_cameras_field: hasAvailableCamerasField,
    clock_provenance_notes: asStringArray(raw.clock_provenance_notes),
    excluded_offline_count: asNumber(raw.excluded_offline_count) ?? undefined,
    stale_excluded_count: asNumber(raw.stale_excluded_count) ?? undefined,
    epistemic_notice: asString(raw.epistemic_notice) ?? undefined,
  };
}

export function normalizeCorrelationsResponse(
  raw: unknown,
  fallbackWindowS: number,
  eventsById?: Map<string, CrossCameraEventItem>,
): CrossCameraCorrelationsResponse {
  if (!isObjectRecord(raw)) {
    return {
      window_s: fallbackWindowS,
      groups: [],
      excluded_offline_count: null,
      stale_excluded_count: null,
      limitations: [],
    };
  }
  const rawGroups = Array.isArray(raw.groups)
    ? raw.groups
    : Array.isArray(raw.correlations)
      ? raw.correlations
      : [];

  const groups: CrossCameraCorrelationGroup[] = [];
  for (const grp of rawGroups) {
    if (!isObjectRecord(grp)) continue;
    const correlationId = asString(grp.correlation_id) ?? asString(grp.id);
    if (!correlationId) continue;

    const winStart = asNumber(grp.window_start_unix) ?? asNumber(grp.window_start) ?? asNumber(grp.first_at);
    const winEnd = asNumber(grp.window_end_unix) ?? asNumber(grp.window_end) ?? asNumber(grp.last_at);
    const spanS =
      asNumber(grp.span_s) ??
      (winStart != null && winEnd != null ? Math.max(0, winEnd - winStart) : 0);

    const rawMembers = Array.isArray(grp.members)
      ? grp.members
      : Array.isArray(grp.events)
        ? grp.events
        : [];
    const members: CrossCameraCorrelationMember[] = [];
    for (const mem of rawMembers) {
      if (!isObjectRecord(mem)) continue;
      const evId = asString(mem.event_id) ?? asString(mem.id);
      if (!evId) continue;
      const cat = asString(mem.category) ?? 'zone_alert';
      const artifactId = asString(mem.artifact_id) ?? asString(mem.session_id) ?? asString(mem.job_id) ?? '';
      members.push({
        event_id: evId,
        camera_id: asString(mem.camera_id),
        camera_name: asString(mem.camera_name) ?? asString(mem.camera_id) ?? 'Unknown camera',
        camera_deleted: Boolean(mem.camera_deleted),
        category: cat,
        severity: asString(mem.severity) ?? 'info',
        event_type: asString(mem.event_type) ?? undefined,
        source_kind: asString(mem.source_kind) ?? undefined,
        artifact_id: artifactId || undefined,
        session_id: asString(mem.session_id) ?? (artifactId || null),
        job_id: asString(mem.job_id),
        occurred_at_unix: asNumber(mem.occurred_at_unix) ?? asNumber(mem.occurred_at) ?? asNumber(mem.timestamp),
        clock_provenance: (asString(mem.clock_provenance) ?? undefined) as CrossCameraClockProvenance | undefined,
        stream_time_s: asNumber(mem.stream_time_s),
        experimental:
          typeof mem.experimental === 'boolean'
            ? mem.experimental
            : cat === 'experimental_indicator' || cat === 'line_crossing',
        summary: asString(mem.summary) ?? asString(mem.title) ?? evId,
        drilldown: normalizeDrilldown(mem),
      });
    }

    if (members.length === 0 && Array.isArray(grp.event_ids) && eventsById) {
      for (const idItem of grp.event_ids) {
        if (typeof idItem !== 'string') continue;
        const found = eventsById.get(idItem);
        if (!found) continue;
        members.push({
          event_id: found.event_id,
          camera_id: found.camera_id,
          camera_name: found.camera_name ?? found.camera_id ?? 'Camera',
          camera_deleted: found.camera_deleted,
          category: found.category,
          severity: found.severity,
          event_type: found.event_type,
          source_kind: found.source_kind,
          artifact_id: found.artifact_id,
          session_id: found.session_id,
          job_id: found.job_id,
          occurred_at_unix: found.occurred_at_unix,
          clock_provenance: found.clock_provenance,
          stream_time_s: found.stream_time_s,
          experimental: found.experimental,
          summary: found.summary,
          drilldown: found.drilldown,
        });
      }
    }

    groups.push({
      correlation_id: correlationId,
      rule_id: asString(grp.rule_id) ?? 'R1_multi_camera_temporal_window',
      rule_name: asString(grp.rule_name) ?? asString(grp.title) ?? 'Temporal co-occurrence',
      classification: asString(grp.classification) ?? 'correlated_temporal_evidence',
      window_start_unix: winStart,
      window_end_unix: winEnd,
      span_s: spanS,
      camera_ids: asStringArray(grp.camera_ids),
      camera_names: asStringArray(grp.camera_names),
      shared_location: asString(grp.shared_location),
      shared_tags: asStringArray(grp.shared_tags),
      evidence_note:
        asString(grp.evidence_note) ??
        asString(grp.summary) ??
        'Temporal co-occurrence observed across cameras.',
      members,
    });
  }

  let provenanceSummary: string | undefined;
  if (typeof raw.clock_provenance_summary === 'string') {
    provenanceSummary = raw.clock_provenance_summary;
  } else if (isObjectRecord(raw.clock_provenance_summary)) {
    provenanceSummary =
      asString(raw.clock_provenance_summary.offline_excluded_reason) ??
      asString(raw.clock_provenance_summary.live_clock_origin) ??
      undefined;
  }

  const limitations = asStringArray(raw.limitations);
  const disclosure = asString(raw.disclosure) ?? asString(raw.epistemic_notice);
  if (disclosure && !limitations.includes(disclosure)) {
    limitations.unshift(disclosure);
  }

  return {
    window_s: asNumber(raw.window_s) ?? fallbackWindowS,
    groups,
    excluded_offline_count: asNumber(raw.excluded_offline_count),
    stale_excluded_count: asNumber(raw.stale_excluded_count),
    clock_provenance_summary: provenanceSummary,
    limitations,
  };
}

export function normalizeCoverageResponse(raw: unknown): CrossCameraCoverageResponse {
  if (!isObjectRecord(raw)) {
    return {
      window_duration_s: null,
      available_cameras: [],
      scientific_disclosures: [],
      cameras: [],
    };
  }
  const rawCameras = Array.isArray(raw.cameras) ? raw.cameras : [];
  const cameras: CrossCameraCameraCoverage[] = [];

  for (const item of rawCameras) {
    if (!isObjectRecord(item)) continue;
    const cameraId = asString(item.camera_id) ?? asString(item.id);
    if (!cameraId) continue;

    const captured = asNumber(item.captured_frames);
    const analyzed = asNumber(item.analyzed_frames);
    const rawYield = asNumber(item.yield_pct);
    const computedYield =
      rawYield ??
      (captured != null && captured > 0 && analyzed != null ? (analyzed / captured) * 100 : null);

    const rawCounts = isObjectRecord(item.event_counts_by_severity)
      ? item.event_counts_by_severity
      : isObjectRecord(item.event_counts)
        ? item.event_counts
        : {};

    cameras.push({
      camera_id: cameraId,
      camera_name: asString(item.camera_name) ?? asString(item.display_name) ?? cameraId,
      camera_deleted: Boolean(item.camera_deleted),
      source_id: asString(item.source_id),
      source_kind: asString(item.source_kind) ?? 'camera',
      location: asString(item.location) ?? '',
      tags: asStringArray(item.tags),
      status: asString(item.status) ?? 'unmonitored',
      availability_pct: asNumber(item.availability_pct) ?? asNumber(item.observed_availability_pct),
      monitored_span_s: asNumber(item.monitored_span_s) ?? asNumber(item.observed_s) ?? asNumber(item.monitored_s),
      downtime_or_unmonitored_s:
        asNumber(item.downtime_or_unmonitored_s) ?? asNumber(item.downtime_s) ?? asNumber(item.unmonitored_s),
      freshness_pct: asNumber(item.freshness_pct),
      freshness_basis: (asString(item.freshness_basis) ?? 'unavailable_unrecorded') as CrossCameraFreshnessBasis,
      captured_frames: captured,
      analyzed_frames: analyzed,
      dropped_frames: asNumber(item.dropped_frames),
      overwritten_before_analysis: asNumber(item.overwritten_before_analysis),
      expired_before_analysis: asNumber(item.expired_before_analysis),
      yield_pct: computedYield,
      observation_gaps: asNumber(item.observation_gaps) ?? asNumber(item.observation_gaps_count),
      max_gap_s: asNumber(item.max_gap_s),
      total_gap_s: asNumber(item.total_gap_s),
      session_count: asNumber(item.session_count),
      failed_sessions: asNumber(item.failed_sessions),
      reconnect_events: asNumber(item.reconnect_events) ?? asNumber(item.reconnect_count),
      avg_analyzed_fps: asNumber(item.avg_analyzed_fps),
      source_fps: asNumber(item.source_fps),
      event_counts_by_severity: {
        critical: asNumber(rawCounts.critical) ?? 0,
        warning: asNumber(rawCounts.warning) ?? 0,
        info: asNumber(rawCounts.info) ?? 0,
      },
      latest_fresh_count: asNumber(item.latest_fresh_count),
      latest_count_fresh: typeof item.latest_count_fresh === 'boolean' ? item.latest_count_fresh : undefined,
      peak_observed_count: asNumber(item.peak_observed_count) ?? asNumber(item.peak_count),
      mean_observed_count: asNumber(item.mean_observed_count) ?? asNumber(item.mean_count),
      last_observed_at: asNumber(item.last_observed_at),
      drilldown: normalizeDrilldown(item),
    });
  }

  const disclosures = [
    ...asStringArray(raw.scientific_disclosures),
    ...asStringArray(raw.notices),
    ...asStringArray(raw.limitations),
  ];
  const singleNotice = asString(raw.epistemic_notice);
  if (singleNotice) disclosures.unshift(singleNotice);

  const rawWin = isObjectRecord(raw.window) ? raw.window : {};
  const winStart = asNumber(raw.window_start) ?? asNumber(rawWin.start_at);
  const winEnd = asNumber(raw.window_end) ?? asNumber(rawWin.end_at);
  const winDuration =
    asNumber(raw.window_duration_s) ??
    (winStart != null && winEnd != null ? Math.max(0, winEnd - winStart) : null);

  return {
    coverage_basis: asString(raw.coverage_basis) ?? undefined,
    label: asString(raw.label) ?? undefined,
    window_start: winStart,
    window_end: winEnd,
    window_duration_s: winDuration,
    available_cameras: normalizeAvailableCameras(raw.available_cameras),
    scientific_disclosures: disclosures,
    cameras,
  };
}

export async function loadCrossCameraEvents(
  params: CrossCameraEventsParams = {},
  signal?: AbortSignal,
): Promise<CrossCameraEventsResponse> {
  const searchParams = new URLSearchParams();
  appendFilterParams(searchParams, params);
  const qs = searchParams.toString();
  const raw = await apiClient.get<unknown>(
    qs ? `/api/cross-camera/events?${qs}` : '/api/cross-camera/events',
    signal,
  );
  return normalizeEventsResponse(raw);
}

export async function loadCrossCameraCorrelations(
  params: CrossCameraCorrelationsParams = {},
  signal?: AbortSignal,
): Promise<CrossCameraCorrelationsResponse> {
  const searchParams = new URLSearchParams();
  appendFilterParams(searchParams, params);
  const qs = searchParams.toString();
  const raw = await apiClient.get<unknown>(
    qs ? `/api/cross-camera/correlations?${qs}` : '/api/cross-camera/correlations',
    signal,
  );
  return normalizeCorrelationsResponse(raw, params.window_s ?? 30);
}

export async function loadCrossCameraCoverage(
  params: CrossCameraCoverageParams = {},
  signal?: AbortSignal,
): Promise<CrossCameraCoverageResponse> {
  const searchParams = new URLSearchParams();
  appendFilterParams(searchParams, params);
  const qs = searchParams.toString();
  const raw = await apiClient.get<unknown>(
    qs ? `/api/cross-camera/coverage?${qs}` : '/api/cross-camera/coverage',
    signal,
  );
  return normalizeCoverageResponse(raw);
}

export function crossCameraExportUrl(params: CrossCameraExportParams): string {
  const searchParams = new URLSearchParams();
  searchParams.set('format', params.format);
  searchParams.set('scope', params.scope);
  appendFilterParams(searchParams, params);
  return buildUrl(`/api/cross-camera/export?${searchParams.toString()}`);
}
