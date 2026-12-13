import { describe, expect, it } from 'vitest';
import {
  assignShapeGateRole,
  autoAssignOrderedLineGates,
  directionalBalanceLabel,
  nearestSeriesIndex,
  segmentedLinePaths,
  shapeRoleFor,
  type PassageGateConfig,
  type PassageSeriesPoint,
} from './passageAnalytics';
import type { Shape } from './operations';

describe('passageAnalytics helpers', () => {
  it('breaks SVG polylines across invalid observations and non-contiguous gaps', () => {
    const series: PassageSeriesPoint[] = [
      { ordinal: 1, epoch: 0, seconds: 0.0, media_us: 0, valid: true, contiguous: false, occupancy: 4, midpoint_passages: 0, cumulative_passages: 0, a_to_b: 0, b_to_a: 0, zone_occupancy: {} },
      { ordinal: 2, epoch: 0, seconds: 0.5, media_us: 500_000, valid: true, contiguous: true, occupancy: 6, midpoint_passages: 1, cumulative_passages: 1, a_to_b: 1, b_to_a: 0, zone_occupancy: {} },
      { ordinal: 3, epoch: 0, seconds: 1.0, media_us: 1_000_000, valid: false, contiguous: false, occupancy: null, midpoint_passages: 0, cumulative_passages: 1, a_to_b: 0, b_to_a: 0, zone_occupancy: {} },
      { ordinal: 4, epoch: 1, seconds: 2.0, media_us: 2_000_000, valid: true, contiguous: false, occupancy: 8, midpoint_passages: 2, cumulative_passages: 3, a_to_b: 2, b_to_a: 0, zone_occupancy: {} },
      { ordinal: 5, epoch: 1, seconds: 2.5, media_us: 2_500_000, valid: true, contiguous: true, occupancy: 8, midpoint_passages: 0, cumulative_passages: 3, a_to_b: 0, b_to_a: 0, zone_occupancy: {} },
    ];

    const result = segmentedLinePaths(series, 420, 140, 10, 10, 10, pt => pt.occupancy);
    expect(result.paths).toHaveLength(2);
    expect(result.gapIntervals).toHaveLength(1);
    expect(nearestSeriesIndex(series, 1.9)).toBe(3);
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
});
