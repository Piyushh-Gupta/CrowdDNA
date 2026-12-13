import { apiClient, buildUrl } from '../../api/client';
import { operationalPath, operationalPut, type Artifact } from './operationalArchive';
import type { Shape } from './operations';

export type PassageGateRole = 'entry' | 'midpoint' | 'exit';

export interface PassageGateConfig {
  revision: number | null;
  entry_ids: string[];
  midpoint_ids: string[];
  exit_ids: string[];
}

export interface PassageSummary {
  revision: number | null;
  clock: string;
  gate_mode: 'configured' | 'implicit_lines' | 'no_gates';
  configured_roles: PassageGateRole[];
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
  partial_trips: number;
  forward_passages: number;
  reverse_passages: number;
  directional_balance: number | null;
  observed_duration_s: number;
  analyzed_observations: number;
  valid_observations: number;
  valid_coverage_pct: number;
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
  ordinal: number;
  epoch: number;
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
}

export interface PassageTrackRecord {
  track_id: number;
  epoch: number;
  segment_index: number;
  trip_status: 'complete' | 'partial';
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
  truncated: boolean;
  filtered_count?: number;
}

export interface PassageFilters {
  zoneId?: string;
  direction?: 'A → B' | 'B → A' | 'mixed' | 'none' | '';
  tripStatus?: 'complete' | 'partial' | '';
  trackId?: string;
}

function buildFilterQuery(filters?: PassageFilters): string {
  if (!filters) return '';
  const params = new URLSearchParams();
  if (filters.zoneId) params.set('zone_id', filters.zoneId);
  if (filters.direction) params.set('direction', filters.direction);
  if (filters.tripStatus) params.set('trip_status', filters.tripStatus);
  const parsed = filters.trackId?.trim();
  if (parsed && /^\d+$/.test(parsed)) params.set('track_id', parsed);
  const query = params.toString();
  return query ? `?${query}` : '';
}

export function fetchPassageReport(
  artifact: Artifact,
  filters?: PassageFilters,
  signal?: AbortSignal,
): Promise<PassageReport> {
  return apiClient.get<PassageReport>(operationalPath(artifact) + '/passage' + buildFilterQuery(filters), signal);
}

export function savePassageGates(
  artifact: Artifact,
  payload: { expected_revision: number; entry_ids: string[]; midpoint_ids: string[]; exit_ids: string[] },
): Promise<PassageGateConfig> {
  return operationalPut<PassageGateConfig>(operationalPath(artifact) + '/passage-gates', payload);
}

export function passageCsvUrl(artifact: Artifact, filters?: PassageFilters): string {
  return buildUrl(operationalPath(artifact) + '/passage.csv' + buildFilterQuery(filters));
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

export function nearestSeriesIndex(series: readonly PassageSeriesPoint[], currentTimeS: number): number {
  if (!series.length) return -1;
  let bestIndex = 0;
  const firstMedia = series[0].media_us;
  let bestDelta = Math.abs((firstMedia != null ? firstMedia / 1e6 : series[0].seconds) - currentTimeS);
  for (let i = 1; i < series.length; i++) {
    const media = series[i].media_us;
    const t = media != null ? media / 1e6 : series[i].seconds;
    const delta = Math.abs(t - currentTimeS);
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
  xScale: (index: number) => number;
}

/**
 * Build contiguous SVG polyline paths broken explicitly across invalid frames
 * or epoch/cadence discontinuities so unobserved intervals are shown as gaps,
 * never interpolated as zero values.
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
  const xScale = (index: number) =>
    series.length <= 1 ? padX + innerW / 2 : padX + (index / (series.length - 1)) * innerW;
  const safeMax = Math.max(1, maxValue);
  const yScale = (value: number) => padY + innerH - (Math.max(0, value) / safeMax) * innerH;

  const paths: string[] = [];
  const gapIntervals: Array<{ startX: number; endX: number }> = [];
  let current: string[] = [];
  let gapStart: number | null = null;

  for (let i = 0; i < series.length; i++) {
    const pt = series[i];
    const value = pt.valid ? pick(pt) : null;
    const x = xScale(i);

    if (!pt.valid || value === null) {
      if (current.length) {
        paths.push(current.join(' '));
        current = [];
      }
      if (gapStart === null) gapStart = i > 0 ? xScale(i - 1) : x;
      continue;
    }

    if (gapStart !== null) {
      gapIntervals.push({ startX: gapStart, endX: x });
      gapStart = null;
    } else if (i > 0 && !pt.contiguous) {
      if (current.length) {
        paths.push(current.join(' '));
        current = [];
      }
      gapIntervals.push({ startX: xScale(i - 1), endX: x });
    }

    const command = current.length === 0 ? `M ${x.toFixed(1)} ${yScale(value).toFixed(1)}` : `L ${x.toFixed(1)} ${yScale(value).toFixed(1)}`;
    current.push(command);
  }
  if (gapStart !== null) {
    gapIntervals.push({ startX: gapStart, endX: xScale(series.length - 1) });
  }
  if (current.length) paths.push(current.join(' '));

  return { paths, gapIntervals, xScale };
}
