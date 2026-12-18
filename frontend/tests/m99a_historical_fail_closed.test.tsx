import { fireEvent, render, screen, waitFor } from '@testing-library/react';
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
        gate_revision: null,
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
      gates: { revision: 1, gate_revision: null, entry_ids: [], midpoint_ids: [], exit_ids: [] },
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

  it('withholds archived geometry and gate overlays when authoritative historical revisions are missing or recorded pre-gate', () => {
    const activeGates = { revision: 2, gate_revision: 1, entry_ids: [], midpoint_ids: [rev2Shape.id], exit_ids: [] };
    const rev1Gates = { revision: 1, gate_revision: 1, entry_ids: [], midpoint_ids: [rev1Shape.id], exit_ids: [] };

    // 1. Missing geometry history must ALSO withhold gates even if matching gate_revisions exist
    const missingGeoWithGate = resolveHistoricalOverlays({
      archivedPlayback: true,
      archivedSelection: { observation: { geometry_revision: 1, gate_revision: 1 } },
      opsHistory: {
        revisions: [{ revision: 2, created_at: 2, author: 'op', shapes: [rev2Shape] }],
        gate_revisions: [rev1Gates],
      },
      activeRevision: 2,
      activeShapes: [rev2Shape],
      activeGates,
    });
    expect(missingGeoWithGate.overlayRevision).toBe(1);
    expect(missingGeoWithGate.shapes).toEqual([]);
    expect(missingGeoWithGate.gates).toBeNull();
    expect(missingGeoWithGate.missingGeometryRevision).toBe(true);
    expect(missingGeoWithGate.missingGateRevision).toBe(true);

    // 2. Observation recorded BEFORE gates existed (gate_revision: null) must NOT resolve to subsequent gate_revision: 1
    const preGateObservation = resolveHistoricalOverlays({
      archivedPlayback: true,
      archivedSelection: { observation: { geometry_revision: 1, gate_revision: null } },
      opsHistory: {
        revisions: [{ revision: 1, created_at: 1, author: 'op', shapes: [rev1Shape] }],
        gate_revisions: [rev1Gates],
      },
      activeRevision: 1,
      activeShapes: [rev1Shape],
      activeGates: rev1Gates,
    });
    expect(preGateObservation.overlayRevision).toBe(1);
    expect(preGateObservation.shapes).toEqual([rev1Shape]);
    expect(preGateObservation.gates).toBeNull();
    expect(preGateObservation.missingGeometryRevision).toBe(false);
    expect(preGateObservation.missingGateRevision).toBe(false);

    // 3. Before frame decode completes, withhold both geometry and gates
    const beforeDecode = resolveHistoricalOverlays({
      archivedPlayback: true,
      archivedSelection: undefined,
      opsHistory: {
        revisions: [{ revision: 2, created_at: 2, author: 'op', shapes: [rev2Shape] }],
        gate_revisions: [activeGates],
      },
      activeRevision: 2,
      activeShapes: [rev2Shape],
      activeGates,
    });
    expect(beforeDecode.overlayRevision).toBeNull();
    expect(beforeDecode.shapes).toEqual([]);
    expect(beforeDecode.gates).toBeNull();

    // 4. Live mode passes through active geometry & gates unchanged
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

  it('requests gate_unconfigured=true for pre-gate windows and clears stale report when selected revision is unavailable', async () => {
    const getSpy = vi.spyOn(apiClient, 'get');
    render(
      <PassageWorkspace
        artifact={{ kind: 'live', id: '33333333-3333-3333-3333-333333333333' }}
        shapes={[rev2Shape]}
        revision={2}
        observationRevision={1}
        observationGateRevision={null}
        revisions={[{ revision: 2, created_at: 2, author: 'op', shapes: [rev2Shape] }]}
        gateRevisions={[
          { revision: 1, gate_revision: 1, entry_ids: [], midpoint_ids: [rev1Shape.id], exit_ids: [] },
          { revision: 2, gate_revision: 1, entry_ids: [], midpoint_ids: [rev2Shape.id], exit_ids: [] },
        ]}
        telemetryReady
        liveActive={false}
        canEdit
        currentTime={1.0}
        onSelectTrack={() => {}}
        onSeek={() => {}}
      />,
    );

    const summary = await screen.findByTestId('passage-provenance-summary');
    expect(summary).toHaveTextContent('Historical live measurement (3 of 6 recording obs)');
    expect(screen.queryByText('Rev2 Gate')).not.toBeInTheDocument();

    // Must explicitly request gate_unconfigured=true instead of omitting gate_revision
    expect(getSpy).toHaveBeenCalledWith(expect.stringContaining('revision=1'), expect.any(AbortSignal));
    expect(getSpy).toHaveBeenCalledWith(expect.stringContaining('gate_unconfigured=true'), expect.any(AbortSignal));
    const csvLink = screen.getByRole('link', { name: /Export Passage CSV/i });
    expect(csvLink).toHaveAttribute('href', expect.stringContaining('gate_unconfigured=true'));

    // Switching to an unavailable revision clears the old report cleanly instead of leaving stale metrics visible
    getSpy.mockRejectedValueOnce(new Error('Geometry revision not found.'));
    fireEvent.change(screen.getByLabelText('Passage revision window'), { target: { value: '2:1' } });
    await waitFor(() => expect(screen.getByText('Geometry revision not found.')).toBeInTheDocument());
    expect(screen.queryByText('Historical live measurement (3 of 6 recording obs)')).not.toBeInTheDocument();
  });

  it('withholds implicit latest fetch and CSV export in follow-frame mode when observationRevision is missing, while preserving explicit modes', async () => {
    const getSpy = vi.spyOn(apiClient, 'get');
    render(
      <PassageWorkspace
        artifact={{ kind: 'live', id: '44444444-4444-4444-4444-444444444444' }}
        shapes={[rev2Shape]}
        revision={2}
        observationRevision={null}
        observationGateRevision={null}
        revisions={[{ revision: 2, created_at: 2, author: 'op', shapes: [rev2Shape] }]}
        gateRevisions={[{ revision: 2, gate_revision: 1, entry_ids: [], midpoint_ids: [rev2Shape.id], exit_ids: [] }]}
        telemetryReady
        liveActive={false}
        canEdit
        currentTime={1.0}
        onSelectTrack={() => {}}
        onSeek={() => {}}
      />,
    );

    const summary = await screen.findByTestId('passage-provenance-summary');
    expect(summary).toHaveTextContent(/Historical geometry provenance is unavailable/i);
    expect(getSpy).not.toHaveBeenCalled();
    expect(screen.queryByRole('link', { name: /Export Passage CSV/i })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Export Passage CSV/i })).toBeDisabled();

    // Explicitly selecting a historical window resolves that revision and enables matching CSV export
    fireEvent.change(screen.getByLabelText('Passage revision window'), { target: { value: '2:1' } });
    await waitFor(() => expect(getSpy).toHaveBeenCalledWith(expect.stringContaining('revision=2&gate_revision=1'), expect.any(AbortSignal)));
    expect(screen.getByRole('link', { name: /Export Passage CSV/i })).toHaveAttribute('href', expect.stringContaining('revision=2&gate_revision=1'));

    // Switching back to follow and explicitly enabling Retrospective full-recording works too
    fireEvent.change(screen.getByLabelText('Passage revision window'), { target: { value: 'follow' } });
    await waitFor(() => expect(screen.getByRole('button', { name: /Export Passage CSV/i })).toBeDisabled());
    fireEvent.click(screen.getByRole('checkbox', { name: 'Retrospective full-recording' }));
    await waitFor(() => expect(getSpy).toHaveBeenCalledWith(expect.stringContaining('retrospective=true'), expect.any(AbortSignal)));
    expect(screen.getByRole('link', { name: /Export Passage CSV/i })).toHaveAttribute('href', expect.stringContaining('retrospective=true'));
  });
});
