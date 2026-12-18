import { apiClient, buildUrl } from '../../api/client';
import { operationalPath, operationalPut, type Artifact } from './operationalArchive';
import type { Shape } from './operations';

export type PassageGateRole = 'entry' | 'midpoint' | 'exit';
export type TripStatus = 'complete' | 'partial' | 'ambiguous' | 'unavailable';

export interface PassageGateConfig {
  revision: number | null;
  gate_revision?: number | null;
  entry_ids: string[];
  midpoint_ids: string[];
  exit_ids: string[];
}

export type PassageEvaluationMode = 'live_incremental' | 'historical_window' | 'retrospective';

export interface PassageSummary {
  revision: number | null;
  gate_revision?: number | null;
  evaluation_mode?: PassageEvaluationMode;
  retrospective?: boolean;
  clock: string;
  gate_mode: 'configured' | 'implicit_lines' | 'no_gates';
  configured_roles: PassageGateRole[];
  complete_trip_evidence: 'available' | 'unavailable';
  media_seek_supported: boolean;
  mean_occupancy: number;
  peak_occupancy: number;
  peak_occupancy_time_s: number | null;
  peak_occupancy_media_us: number | null;
  total_midpoint_passages: number;
  peak_passage_time_s: number | null;
  peak_passage_media_us: number | null;
  peak_passage_count: number;
  passage_rate_per_min: number | null;
  complete_trips: number;
  forward_complete_trips?: number;
  reverse_complete_trips?: number;
  partial_trips: number;
  ambiguous_trips: number;
  unavailable_trips: number;
  forward_passages: number;
  reverse_passages: number;
  directional_balance: number | null;
  observed_duration_s: number;
  analyzed_observations: number;
  total_recording_observations?: number | null;
  valid_observations: number;
  valid_coverage_pct: number;
  total_series_observations?: number;
  series_limit?: number | null;
  series_downsampled?: boolean;
  series_window_truncated?: boolean;
  track_history_limit?: number | null;
  track_history_truncated?: boolean;
  track_events_truncated?: number;
  retained_tracks_count?: number;
}

export interface PassageZoneSummary {
  id: string;
  name: string;
  role: PassageGateRole | null;
  occupancy: number;
  peak_occupancy: number;
  peak_time_s: number | null;
  entries: number;
  exits: number;
  person_seconds: number;
}

export interface PassageLineSummary {
  id: string;
  name: string;
  role: PassageGateRole | null;
  forward: number;
  reverse: number;
  total: number;
}

export interface PassageSeriesPoint {
  ordinal: number | null;
  epoch: number | null;
  epochs?: number[];
  geometry_revision?: number | null;
  geometry_revisions?: number[];
  gate_revision?: number | null;
  gate_revisions?: number[];
  homogeneous?: boolean;
  mixed_epochs?: boolean;
  mixed_revisions?: boolean;
  seconds: number;
  media_us: number | null;
  valid: boolean;
  contiguous: boolean;
  occupancy: number | null;
  midpoint_passages: number;
  cumulative_passages: number;
  a_to_b: number;
  b_to_a: number;
  zone_occupancy: Record<string, number>;
  aggregated?: boolean;
  bucket_start_s?: number;
  bucket_end_s?: number;
  bucket_start_ordinal?: number;
  bucket_end_ordinal?: number;
  bucket_start_media_us?: number | null;
  bucket_end_media_us?: number | null;
  mean_occupancy?: number | null;
  peak_occupancy?: number | null;
  min_occupancy?: number | null;
  sample_count?: number;
  valid_sample_count?: number;
}

export interface PassageTrackRecord {
  trip_id?: string;
  track_id: number;
  epoch: number;
  segment_index: number;
  trip_status: TripStatus;
  trip_direction?: 'forward' | 'reverse' | null;
  direction: 'A → B' | 'B → A' | 'mixed' | 'none';
  entry_time_s: number | null;
  midpoint_time_s: number | null;
  exit_time_s: number | null;
  first_time_s: number;
  last_time_s: number;
  duration_s: number;
  first_media_us: number | null;
  last_media_us: number | null;
  peak_media_us: number | null;
  observed_samples: number;
  gap_interrupted: boolean;
  zones_visited: string[];
  zone_ids_visited: string[];
  gates_crossed: string[];
}

export interface PassageReport {
  summary: PassageSummary;
  gates: PassageGateConfig;
  zones: PassageZoneSummary[];
  lines: PassageLineSummary[];
  series: PassageSeriesPoint[];
  tracks: PassageTrackRecord[];
  total_tracks?: number;
  total_matching?: number;
  truncated: boolean;
  filtered_count?: number;
  limit?: number | null;
  offset?: number;
}

export interface PassageFilters {
  revision?: number | null;
  gateRevision?: number | null;
  gateUnconfigured?: boolean;
  retrospective?: boolean;
  zoneId?: string;
  direction?: 'A → B' | 'B → A' | 'mixed' | 'none' | '';
  tripStatus?: TripStatus | '';
  trackId?: string;
  limit?: number;
  offset?: number;
}

export interface SelectedTrackIdentity {
  track_id: number;
  epoch?: number;
  segment_index?: number;
  generation?: number;
}

function buildFilterQuery(filters?: PassageFilters, includePagination = true): string {
  if (!filters) return '';
  const params = new URLSearchParams();
  if (filters.revision != null) params.set('revision', String(filters.revision));
  if (filters.gateUnconfigured) {
    params.set('gate_unconfigured', 'true');
  } else if (filters.gateRevision != null) {
    params.set('gate_revision', String(filters.gateRevision));
  }
  if (filters.retrospective) params.set('retrospective', 'true');
  if (filters.zoneId) params.set('zone_id', filters.zoneId);
  if (filters.direction) params.set('direction', filters.direction);
  if (filters.tripStatus) params.set('trip_status', filters.tripStatus);
  const parsed = filters.trackId?.trim();
  if (parsed && /^\d+$/.test(parsed)) params.set('track_id', parsed);
  if (includePagination) {
    if (filters.limit != null) params.set('limit', String(filters.limit));
    if (filters.offset != null && filters.offset > 0) params.set('offset', String(filters.offset));
  }
  const query = params.toString();
  return query ? `?${query}` : '';
}

export function fetchPassageReport(
  artifact: Artifact,
  filters?: PassageFilters,
  signal?: AbortSignal,
): Promise<PassageReport> {
  return apiClient.get<PassageReport>(operationalPath(artifact) + '/passage' + buildFilterQuery(filters, true), signal);
}

export function savePassageGates(
  artifact: Artifact,
  payload: {
    expected_revision: number;
    expected_gate_revision?: number | null;
    entry_ids: string[];
    midpoint_ids: string[];
    exit_ids: string[];
  },
): Promise<PassageGateConfig> {
  return operationalPut<PassageGateConfig>(operationalPath(artifact) + '/passage-gates', payload);
}

export function passageCsvUrl(artifact: Artifact, filters?: PassageFilters): string {
  return buildUrl(operationalPath(artifact) + '/passage.csv' + buildFilterQuery(filters, false));
}

export function shapeRoleFor(id: string, gates?: PassageGateConfig | null): PassageGateRole | '' {
  if (!gates) return '';
  if (gates.entry_ids.includes(id)) return 'entry';
  if (gates.midpoint_ids.includes(id)) return 'midpoint';
  if (gates.exit_ids.includes(id)) return 'exit';
  return '';
}

export function assignShapeGateRole(
  gates: PassageGateConfig,
  shapeId: string,
  role: PassageGateRole | '',
): { entry_ids: string[]; midpoint_ids: string[]; exit_ids: string[] } {
  const without = (ids: string[]) => ids.filter(item => item !== shapeId);
  return {
    entry_ids: role === 'entry' ? [...without(gates.entry_ids), shapeId] : without(gates.entry_ids),
    midpoint_ids: role === 'midpoint' ? [...without(gates.midpoint_ids), shapeId] : without(gates.midpoint_ids),
    exit_ids: role === 'exit' ? [...without(gates.exit_ids), shapeId] : without(gates.exit_ids),
  };
}

export function autoAssignOrderedLineGates(shapes: readonly Shape[]) {
  const lines = shapes.filter(shape => shape.kind === 'line');
  if (!lines.length) return { entry_ids: [], midpoint_ids: [], exit_ids: [] };
  if (lines.length === 1) return { entry_ids: [], midpoint_ids: [lines[0].id], exit_ids: [] };
  if (lines.length === 2) return { entry_ids: [lines[0].id], midpoint_ids: [], exit_ids: [lines[1].id] };
  return {
    entry_ids: [lines[0].id],
    midpoint_ids: lines.slice(1, -1).map(line => line.id),
    exit_ids: [lines[lines.length - 1].id],
  };
}

export function directionalBalanceLabel(balance: number | null): string {
  if (balance === null) return 'No directional crossings';
  if (Math.abs(balance) < 0.1) return 'Balanced (A → B ≈ B → A)';
  return balance > 0 ? `A → B dominant (+${Math.round(balance * 100)}%)` : `B → A dominant (${Math.round(balance * 100)}%)`;
}

export function pointTimeSeconds(point: PassageSeriesPoint): number {
  const mediaUs = point.media_us;
  return mediaUs != null ? mediaUs / 1e6 : point.seconds;
}

export function pointSeekMediaUs(point: PassageSeriesPoint): number | null {
  if (point.aggregated) {
    return point.bucket_start_media_us ?? null;
  }
  return point.media_us ?? null;
}

export function seriesMinTimeSeconds(point: PassageSeriesPoint): number {
  if (point.aggregated) {
    if (point.bucket_start_media_us != null) return point.bucket_start_media_us / 1e6;
    if (point.bucket_start_s != null) return point.bucket_start_s;
  }
  return pointTimeSeconds(point);
}

export function seriesMaxTimeSeconds(point: PassageSeriesPoint): number {
  if (point.aggregated) {
    if (point.bucket_end_media_us != null) return point.bucket_end_media_us / 1e6;
    if (point.bucket_end_s != null) return point.bucket_end_s;
  }
  return pointTimeSeconds(point);
}

export function nearestSeriesIndex(series: readonly PassageSeriesPoint[], currentTimeS: number): number {
  if (!series.length) return -1;
  let bestIndex = 0;
  let bestDelta = Math.abs(pointTimeSeconds(series[0]) - currentTimeS);
  for (let i = 1; i < series.length; i++) {
    const delta = Math.abs(pointTimeSeconds(series[i]) - currentTimeS);
    if (delta < bestDelta) {
      bestDelta = delta;
      bestIndex = i;
    }
  }
  return bestIndex;
}

export interface SegmentedPathResult {
  paths: string[];
  gapIntervals: Array<{ startX: number; endX: number }>;
  minTimeS: number;
  maxTimeS: number;
  xAtTime: (timeSeconds: number) => number;
  xScale: (index: number) => number;
}

/**
 * Build contiguous SVG polyline paths scaled strictly by actual observation timestamps
 * (rather than array indices) and broken across invalid frames or discontinuities.
 */
export function segmentedLinePaths(
  series: readonly PassageSeriesPoint[],
  width: number,
  height: number,
  padX: number,
  padY: number,
  maxValue: number,
  pick: (point: PassageSeriesPoint) => number | null,
): SegmentedPathResult {
  const innerW = Math.max(1, width - padX * 2);
  const innerH = Math.max(1, height - padY * 2);
  const minTimeS = series.length ? seriesMinTimeSeconds(series[0]) : 0;
  const maxTimeS = series.length ? seriesMaxTimeSeconds(series[series.length - 1]) : 0;
  const span = maxTimeS - minTimeS;

  const xAtTime = (timeSeconds: number) => {
    if (span <= 0) return padX + innerW / 2;
    const clamped = Math.max(minTimeS, Math.min(maxTimeS, timeSeconds));
    return padX + ((clamped - minTimeS) / span) * innerW;
  };
  const xScale = (index: number) =>
    series[index] ? xAtTime(pointTimeSeconds(series[index])) : padX + innerW / 2;
  const safeMax = Math.max(1, maxValue);
  const yScale = (value: number) => padY + innerH - (Math.max(0, value) / safeMax) * innerH;

  const paths: string[] = [];
  const gapIntervals: Array<{ startX: number; endX: number }> = [];
  let current: string[] = [];
  let gapStart: number | null = null;
  let prevHeterogeneous = false;

  for (let i = 0; i < series.length; i++) {
    const pt = series[i];
    const heterogeneous = pt.homogeneous === false || Boolean(pt.mixed_epochs) || Boolean(pt.mixed_revisions);
    const value = pt.valid ? pick(pt) : null;
    const x = xScale(i);

    if (!pt.valid || value === null) {
      if (current.length) {
        paths.push(current.join(' '));
        current = [];
      }
      if (gapStart === null) gapStart = i > 0 ? xScale(i - 1) : x;
      prevHeterogeneous = false;
      continue;
    }

    if (gapStart !== null) {
      gapIntervals.push({ startX: gapStart, endX: x });
      gapStart = null;
    } else if (i > 0 && (!pt.contiguous || heterogeneous || prevHeterogeneous)) {
      if (current.length) {
        paths.push(current.join(' '));
        current = [];
      }
      gapIntervals.push({ startX: xScale(i - 1), endX: x });
    }

    if (heterogeneous) {
      paths.push(`M ${x.toFixed(1)} ${yScale(value).toFixed(1)} L ${(x + 0.5).toFixed(1)} ${yScale(value).toFixed(1)}`);
      prevHeterogeneous = true;
      continue;
    }

    prevHeterogeneous = false;
    const command = current.length === 0 ? `M ${x.toFixed(1)} ${yScale(value).toFixed(1)}` : `L ${x.toFixed(1)} ${yScale(value).toFixed(1)}`;
    current.push(command);
  }
  if (gapStart !== null && series.length > 0) {
    gapIntervals.push({ startX: gapStart, endX: xScale(series.length - 1) });
  }
  if (current.length) paths.push(current.join(' '));

  return { paths, gapIntervals, minTimeS, maxTimeS, xAtTime, xScale };
}
