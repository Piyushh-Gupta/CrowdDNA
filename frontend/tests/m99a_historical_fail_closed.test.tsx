import { render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../src/api/client';
import { resolveHistoricalOverlays } from '../src/features/product/historicalOverlays';
import type { Shape } from '../src/features/product/operations';
import { PassageWorkspace } from '../src/features/product/PassageWorkspace';

const rev1Shape: Shape = { id: 'line-r1', name: 'Rev1 Gate', kind: 'line', points: [[0.5, 0.1], [0.5, 0.9]] };
const rev2Shape: Shape = { id: 'line-r2', name: 'Rev2 Gate', kind: 'line', points: [[0.4, 0.1], [0.4, 0.9]] };

describe('M9.9A fail-closed historical geometry and gate fallback', () => {
  beforeEach(() => {
    vi.spyOn(apiClient, 'get').mockResolvedValue({
      summary: {
        revision: 1,
        gate_revision: 2,
        evaluation_mode: 'historical_window',
        retrospective: false,
        clock: 'session_source_aligned',
        gate_mode: 'unconfigured',
        configured_roles: [],
        complete_trip_evidence: 'unavailable',
        media_seek_supported: true,
        mean_occupancy: 0,
        peak_occupancy: 0,
        peak_occupancy_time_s: null,
        peak_occupancy_media_us: null,
        total_midpoint_passages: 0,
        peak_passage_time_s: null,
        peak_passage_media_us: null,
        peak_passage_count: 0,
        passage_rate_per_min: 0,
        complete_trips: 0,
        partial_trips: 0,
        ambiguous_trips: 0,
        unavailable_trips: 0,
        forward_passages: 0,
        reverse_passages: 0,
        directional_balance: null,
        observed_duration_s: 2,
        analyzed_observations: 3,
        total_recording_observations: 6,
        valid_observations: 3,
        valid_coverage_pct: 100,
      },
      gates: { revision: 1, gate_revision: 2, entry_ids: [], midpoint_ids: [], exit_ids: [] },
      zones: [],
      lines: [],
      series: [],
      tracks: [],
      truncated: false,
    } as never);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('withholds archived geometry and gate overlays when authoritative historical revisions are missing', () => {
    const activeGates = { revision: 2, gate_revision: 1, entry_ids: [], midpoint_ids: [rev2Shape.id], exit_ids: [] };

    const missingGeo = resolveHistoricalOverlays({
      archivedPlayback: true,
      archivedSelection: { observation: { geometry_revision: 1, gate_revision: 2 } },
      opsHistory: {
        revisions: [{ revision: 2, created_at: 2, author: 'op', shapes: [rev2Shape] }],
        gate_revisions: [{ revision: 1, gate_revision: 1, entry_ids: [], midpoint_ids: [rev1Shape.id], exit_ids: [] }],
      },
      activeRevision: 2,
      activeShapes: [rev2Shape],
      activeGates,
    });
    expect(missingGeo.overlayRevision).toBe(1);
    expect(missingGeo.shapes).toEqual([]);
    expect(missingGeo.gates).toBeNull();
    expect(missingGeo.missingGeometryRevision).toBe(true);
    expect(missingGeo.missingGateRevision).toBe(true);

    const beforeDecode = resolveHistoricalOverlays({
      archivedPlayback: true,
      archivedSelection: undefined,
      opsHistory: undefined,
      activeRevision: 2,
      activeShapes: [rev2Shape],
      activeGates,
    });
    expect(beforeDecode.overlayRevision).toBeNull();
    expect(beforeDecode.shapes).toEqual([]);
    expect(beforeDecode.gates).toBeNull();

    const liveMode = resolveHistoricalOverlays({
      archivedPlayback: false,
      archivedSelection: undefined,
      opsHistory: undefined,
      activeRevision: 2,
      activeShapes: [rev2Shape],
      activeGates,
    });
    expect(liveMode.overlayRevision).toBe(2);
    expect(liveMode.shapes).toEqual([rev2Shape]);
    expect(liveMode.gates).toEqual(activeGates);
    expect(liveMode.missingGeometryRevision).toBe(false);
    expect(liveMode.missingGateRevision).toBe(false);
  });

  it('does not substitute active geometry shapes in PassageWorkspace when archived revision history is missing', async () => {
    render(
      <PassageWorkspace
        artifact={{ kind: 'live', id: '33333333-3333-3333-3333-333333333333' }}
        shapes={[rev2Shape]}
        revision={2}
        observationRevision={1}
        observationGateRevision={2}
        revisions={[{ revision: 2, created_at: 2, author: 'op', shapes: [rev2Shape] }]}
        gateRevisions={[]}
        telemetryReady
        liveActive={false}
        canEdit
        currentTime={1.0}
        onSelectTrack={() => {}}
        onSeek={() => {}}
      />,
    );

    const summary = await screen.findByTestId('passage-provenance-summary');
    expect(summary).toHaveTextContent('Geometry rev 1');
    expect(screen.queryByText('Rev2 Gate')).not.toBeInTheDocument();
  });
});
