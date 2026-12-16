import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../src/api/client';
import type { Shape } from '../src/features/product/operations';
import { PassageWorkspace } from '../src/features/product/PassageWorkspace';

const rev1Shape: Shape = { id: 'line-r1', name: 'Rev1 Gate', kind: 'line', points: [[0.5, 0.1], [0.5, 0.9]] };
const rev2Shape: Shape = { id: 'line-r2', name: 'Rev2 Gate', kind: 'line', points: [[0.4, 0.1], [0.4, 0.9]] };

describe('M9.8F historical vs retrospective passage provenance', () => {
  beforeEach(() => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
      const isRetro = url.includes('retrospective=true');
      const isRev1 = url.includes('revision=1');
      if (isRetro) {
        return {
          summary: {
            revision: isRev1 ? 1 : 2,
            gate_revision: 1,
            evaluation_mode: 'retrospective',
            retrospective: true,
            clock: 'session_source_aligned',
            gate_mode: 'configured',
            configured_roles: ['midpoint'],
            complete_trip_evidence: 'unavailable',
            media_seek_supported: true,
            mean_occupancy: 4,
            peak_occupancy: 6,
            peak_occupancy_time_s: 2.0,
            peak_occupancy_media_us: 2_000_000,
            total_midpoint_passages: 3,
            peak_passage_time_s: 2.0,
            peak_passage_media_us: 2_000_000,
            peak_passage_count: 2,
            passage_rate_per_min: 15,
            complete_trips: 0,
            partial_trips: 1,
            ambiguous_trips: 0,
            unavailable_trips: 0,
            forward_passages: 3,
            reverse_passages: 0,
            directional_balance: 1,
            observed_duration_s: 12,
            analyzed_observations: 11,
            total_recording_observations: 11,
            valid_observations: 11,
            valid_coverage_pct: 100,
            series_downsampled: true,
            total_series_observations: 11,
          },
          gates: { revision: isRev1 ? 1 : 2, gate_revision: 1, entry_ids: [], midpoint_ids: [rev1Shape.id], exit_ids: [] },
          zones: [],
          lines: [],
          series: [
            {
              ordinal: null, epoch: null, epochs: [1, 2], seconds: 2.0, media_us: null,
              valid: true, contiguous: false, occupancy: 4, midpoint_passages: 2,
              cumulative_passages: 2, a_to_b: 2, b_to_a: 0, zone_occupancy: {},
              aggregated: true, bucket_start_s: 1.0, bucket_end_s: 3.0,
              homogeneous: false, mixed_epochs: true, mixed_revisions: true,
              sample_count: 5, valid_sample_count: 5,
            },
          ],
          tracks: [],
          truncated: false,
        } as never;
      }
      return {
        summary: {
          revision: isRev1 ? 1 : 2,
          gate_revision: 1,
          evaluation_mode: 'historical_window',
          retrospective: false,
          clock: 'session_source_aligned',
          gate_mode: 'configured',
          configured_roles: ['midpoint'],
          complete_trip_evidence: 'unavailable',
          media_seek_supported: true,
          mean_occupancy: 2,
          peak_occupancy: 2,
          peak_occupancy_time_s: 0.5,
          peak_occupancy_media_us: 500_000,
          total_midpoint_passages: 1,
          peak_passage_time_s: 0.5,
          peak_passage_media_us: 500_000,
          peak_passage_count: 1,
          passage_rate_per_min: 12,
          complete_trips: 0,
          partial_trips: 1,
          ambiguous_trips: 0,
          unavailable_trips: 0,
          forward_passages: 1,
          reverse_passages: 0,
          directional_balance: 1,
          observed_duration_s: 5,
          analyzed_observations: isRev1 ? 4 : 7,
          total_recording_observations: 11,
          valid_observations: isRev1 ? 4 : 7,
          valid_coverage_pct: 100,
        },
        gates: { revision: isRev1 ? 1 : 2, gate_revision: 1, entry_ids: [], midpoint_ids: [isRev1 ? rev1Shape.id : rev2Shape.id], exit_ids: [] },
        zones: [],
        lines: [],
        series: [],
        tracks: [],
        truncated: false,
      } as never;
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('distinguishes historical observation window from explicit retrospective analysis and binds matching revision shapes', async () => {
    render(
      <PassageWorkspace
        artifact={{ kind: 'live', id: '22222222-2222-2222-2222-222222222222' }}
        shapes={[rev2Shape]}
        revision={2}
        observationRevision={1}
        observationGateRevision={1}
        revisions={[
          { revision: 1, created_at: 1, author: 'op', shapes: [rev1Shape] },
          { revision: 2, created_at: 2, author: 'op', shapes: [rev2Shape] },
        ]}
        gateRevisions={[
          { revision: 1, gate_revision: 1, entry_ids: [], midpoint_ids: [rev1Shape.id], exit_ids: [] },
          { revision: 2, gate_revision: 1, entry_ids: [], midpoint_ids: [rev2Shape.id], exit_ids: [] },
        ]}
        telemetryReady
        liveActive={false}
        canEdit
        currentTime={2.0}
        onSelectTrack={() => {}}
        onSeek={() => {}}
      />,
    );

    const summary = await screen.findByTestId('passage-provenance-summary');
    expect(summary).toHaveTextContent('Historical live measurement (4 of 11 recording obs)');
    expect(summary).toHaveTextContent('Geometry rev 1 · Gate rev 1');
    expect(screen.getByText('Rev1 Gate')).toBeInTheDocument();

    // Switch to retrospective full-recording re-analysis and verify explicit provenance + heterogeneous bucket copy
    const retroCheckbox = screen.getByRole('checkbox', { name: 'Retrospective full-recording' });
    fireEvent.click(retroCheckbox);

    await waitFor(() =>
      expect(screen.getByTestId('passage-provenance-summary')).toHaveTextContent('Retrospective analysis (all 11 obs re-evaluated)'),
    );
    expect(screen.getByText(/Mixed epochs\/revisions bucket \(heterogeneous evidence, not continuous\)/)).toBeInTheDocument();
  });
});
