import { describe, expect, it } from 'vitest';
import {
  assignShapeGateRole,
  autoAssignOrderedLineGates,
  directionalBalanceLabel,
  nearestSeriesIndex,
  passageCsvUrl,
  segmentedLinePaths,
  shapeRoleFor,
  type PassageGateConfig,
  type PassageSeriesPoint,
} from './passageAnalytics';
import type { Shape } from './operations';

describe('passageAnalytics helpers', () => {
  it('maps SVG polylines by actual observation timestamps and breaks across gaps', () => {
    const series: PassageSeriesPoint[] = [
      { ordinal: 1, epoch: 0, seconds: 0.0, media_us: 0, valid: true, contiguous: false, occupancy: 4, midpoint_passages: 0, cumulative_passages: 0, a_to_b: 0, b_to_a: 0, zone_occupancy: {} },
      { ordinal: 2, epoch: 0, seconds: 1.0, media_us: 1_000_000, valid: true, contiguous: true, occupancy: 6, midpoint_passages: 1, cumulative_passages: 1, a_to_b: 1, b_to_a: 0, zone_occupancy: {} },
      { ordinal: 3, epoch: 0, seconds: 2.0, media_us: 2_000_000, valid: false, contiguous: false, occupancy: null, midpoint_passages: 0, cumulative_passages: 1, a_to_b: 0, b_to_a: 0, zone_occupancy: {} },
      { ordinal: 4, epoch: 1, seconds: 9.0, media_us: 9_000_000, valid: true, contiguous: false, occupancy: 8, midpoint_passages: 2, cumulative_passages: 3, a_to_b: 2, b_to_a: 0, zone_occupancy: {} },
      { ordinal: 5, epoch: 1, seconds: 10.0, media_us: 10_000_000, valid: true, contiguous: true, occupancy: 8, midpoint_passages: 0, cumulative_passages: 3, a_to_b: 0, b_to_a: 0, zone_occupancy: {} },
    ];

    const result = segmentedLinePaths(series, 420, 140, 10, 10, 10, pt => pt.occupancy);
    expect(result.paths).toHaveLength(2);
    expect(result.gapIntervals).toHaveLength(1);
    // Non-uniform time mapping: t=1s should sit at 10% of inner width (10 + 0.1*400 = 50), not array index 25% (110).
    expect(result.xScale(1)).toBeCloseTo(50, 1);
    expect(result.xAtTime(5.0)).toBeCloseTo(210, 1);
    expect(nearestSeriesIndex(series, 8.7)).toBe(3);

    const csv = passageCsvUrl(
      { kind: 'job', id: 'j1' },
      { tripStatus: 'ambiguous', limit: 120, offset: 240 },
    );
    expect(csv).toContain('trip_status=ambiguous');
    expect(csv).not.toContain('limit=');
    expect(csv).not.toContain('offset=');
  });

  it('keeps gate role assignments mutually exclusive across shapes', () => {
    const gates: PassageGateConfig = {
      revision: 1,
      entry_ids: ['a'],
      midpoint_ids: ['b'],
      exit_ids: ['c'],
    };
    expect(shapeRoleFor('b', gates)).toBe('midpoint');
    const updated = assignShapeGateRole(gates, 'a', 'exit');
    expect(updated.entry_ids).toEqual([]);
    expect(updated.midpoint_ids).toEqual(['b']);
    expect(updated.exit_ids).toEqual(['c', 'a']);

    const lines: Shape[] = [
      { id: '1', name: 'L1', kind: 'line', points: [[0.2, 0.2], [0.2, 0.8]] },
      { id: '2', name: 'L2', kind: 'line', points: [[0.5, 0.2], [0.5, 0.8]] },
      { id: '3', name: 'L3', kind: 'line', points: [[0.8, 0.2], [0.8, 0.8]] },
    ];
    expect(autoAssignOrderedLineGates(lines)).toEqual({
      entry_ids: ['1'],
      midpoint_ids: ['2'],
      exit_ids: ['3'],
    });
    expect(directionalBalanceLabel(0.05)).toBe('Balanced (A → B ≈ B → A)');
    expect(directionalBalanceLabel(-0.5)).toContain('B → A dominant');
  });

  it('uses bucket start/end timestamps cleanly for downsampled aggregate series', () => {
    const buckets: PassageSeriesPoint[] = [
      {
        ordinal: null,
        epoch: 0,
        seconds: 1.0,
        media_us: null,
        valid: true,
        contiguous: false,
        occupancy: 4.5,
        midpoint_passages: 2,
        cumulative_passages: 2,
        a_to_b: 2,
        b_to_a: 0,
        zone_occupancy: {},
        aggregated: true,
        bucket_start_s: 0.0,
        bucket_end_s: 2.0,
        mean_occupancy: 4.5,
        peak_occupancy: 7,
        min_occupancy: 2,
        sample_count: 5,
        valid_sample_count: 5,
      },
      {
        ordinal: null,
        epoch: 0,
        seconds: 9.0,
        media_us: null,
        valid: true,
        contiguous: true,
        occupancy: 8.5,
        midpoint_passages: 1,
        cumulative_passages: 3,
        a_to_b: 0,
        b_to_a: 1,
        zone_occupancy: {},
        aggregated: true,
        bucket_start_s: 8.0,
        bucket_end_s: 10.0,
        mean_occupancy: 8.5,
        peak_occupancy: 10,
        min_occupancy: 7,
        sample_count: 5,
        valid_sample_count: 5,
      },
    ];
    const result = segmentedLinePaths(buckets, 420, 140, 10, 10, 10, pt => pt.occupancy);
    expect(result.minTimeS).toBeCloseTo(0.0, 2);
    expect(result.maxTimeS).toBeCloseTo(10.0, 2);
    // Bucket midpoint t=1.0s sits at 10% of inner width (10 + 0.1*400 = 50), not index 0 edge
    expect(result.xScale(0)).toBeCloseTo(50, 1);
    expect(result.xScale(1)).toBeCloseTo(370, 1);
  });

  it('breaks line continuity across mixed-epoch/mixed-revision buckets and encodes provenance query params', () => {
    const mixedSeries: PassageSeriesPoint[] = [
      {
        ordinal: null, epoch: 1, seconds: 1.0, media_us: null, valid: true, contiguous: true,
        occupancy: 4, midpoint_passages: 0, cumulative_passages: 0, a_to_b: 0, b_to_a: 0, zone_occupancy: {},
        aggregated: true, homogeneous: true, mixed_epochs: false, mixed_revisions: false,
      },
      {
        ordinal: null, epoch: null, epochs: [1, 2], geometry_revision: null, geometry_revisions: [1, 2],
        seconds: 5.0, media_us: null, valid: true, contiguous: false,
        occupancy: 6, midpoint_passages: 2, cumulative_passages: 2, a_to_b: 2, b_to_a: 0, zone_occupancy: {},
        aggregated: true, homogeneous: false, mixed_epochs: true, mixed_revisions: true,
      },
      {
        ordinal: null, epoch: 2, seconds: 9.0, media_us: null, valid: true, contiguous: true,
        occupancy: 8, midpoint_passages: 1, cumulative_passages: 3, a_to_b: 1, b_to_a: 0, zone_occupancy: {},
        aggregated: true, homogeneous: true, mixed_epochs: false, mixed_revisions: false,
      },
    ];
    const segmented = segmentedLinePaths(mixedSeries, 420, 140, 10, 10, 10, pt => pt.occupancy);
    expect(segmented.paths).toHaveLength(3);
    expect(segmented.gapIntervals.length).toBeGreaterThanOrEqual(2);

    const url = passageCsvUrl(
      { kind: 'live', id: 'rec-1' },
      { revision: 1, gateRevision: 2, retrospective: true },
    );
    expect(url).toContain('revision=1');
    expect(url).toContain('gate_revision=2');
    expect(url).toContain('retrospective=true');
  });
});
