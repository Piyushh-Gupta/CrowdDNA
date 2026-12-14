import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../src/api/client';
import { PassageWorkspace } from '../src/features/product/PassageWorkspace';
import { SceneFootageOverlay } from '../src/features/product/SceneLayoutEditor';
import type { Shape } from '../src/features/product/operations';
import type { PassageReport } from '../src/features/product/passageAnalytics';

const entryLine: Shape = { id: '11111111-1111-1111-1111-111111111111', name: 'Entry Gate', kind: 'line', points: [[0.2, 0.2], [0.2, 0.8]] };
const midLine: Shape = { id: '22222222-2222-2222-2222-222222222222', name: 'Mid Gate', kind: 'line', points: [[0.5, 0.2], [0.5, 0.8]] };
const exitLine: Shape = { id: '33333333-3333-3333-3333-333333333333', name: 'Exit Gate', kind: 'line', points: [[0.8, 0.2], [0.8, 0.8]] };
const concourse: Shape = {
  id: '44444444-4444-4444-4444-444444444444',
  name: 'Concourse',
  kind: 'zone',
  points: [[0.15, 0.15], [0.85, 0.15], [0.85, 0.85], [0.15, 0.85]],
  capacity: 12,
  restricted: false,
};

function mockReport(seekSupported = true): PassageReport {
  return {
    summary: {
      revision: 1,
      gate_revision: 2,
      clock: seekSupported ? 'media_pts' : 'source',
      gate_mode: 'configured',
      configured_roles: ['entry', 'midpoint', 'exit'],
      complete_trip_evidence: 'available',
      media_seek_supported: seekSupported,
      mean_occupancy: 6.5,
      peak_occupancy: 9,
      peak_occupancy_time_s: 1.5,
      peak_occupancy_media_us: seekSupported ? 1_500_000 : null,
      total_midpoint_passages: 4,
      peak_passage_time_s: 1.0,
      peak_passage_media_us: seekSupported ? 1_000_000 : null,
      peak_passage_count: 2,
      passage_rate_per_min: 12.0,
      complete_trips: 3,
      partial_trips: 1,
      ambiguous_trips: 1,
      unavailable_trips: 0,
      forward_passages: 3,
      reverse_passages: 1,
      directional_balance: 0.5,
      observed_duration_s: 20.0,
      analyzed_observations: 4,
      valid_observations: 3,
      valid_coverage_pct: 75.0,
    },
    gates: {
      revision: 1,
      gate_revision: 2,
      entry_ids: [entryLine.id],
      midpoint_ids: [midLine.id],
      exit_ids: [exitLine.id],
    },
    zones: [
      { id: concourse.id, name: 'Concourse', role: null, occupancy: 4, peak_occupancy: 9, peak_time_s: 1.5, entries: 5, exits: 1, person_seconds: 18.4 },
    ],
    lines: [
      { id: entryLine.id, name: 'Entry Gate', role: 'entry', forward: 3, reverse: 1, total: 4 },
      { id: midLine.id, name: 'Mid Gate', role: 'midpoint', forward: 3, reverse: 1, total: 4 },
      { id: exitLine.id, name: 'Exit Gate', role: 'exit', forward: 3, reverse: 0, total: 3 },
    ],
    series: [
      { ordinal: 1, epoch: 0, seconds: 0.0, media_us: seekSupported ? 0 : null, valid: true, contiguous: false, occupancy: 4, midpoint_passages: 0, cumulative_passages: 0, a_to_b: 0, b_to_a: 0, zone_occupancy: {} },
      { ordinal: 2, epoch: 0, seconds: 1.0, media_us: seekSupported ? 1_000_000 : null, valid: true, contiguous: true, occupancy: 7, midpoint_passages: 2, cumulative_passages: 2, a_to_b: 2, b_to_a: 0, zone_occupancy: {} },
      { ordinal: 3, epoch: 0, seconds: 1.5, media_us: seekSupported ? 1_500_000 : null, valid: false, contiguous: false, occupancy: null, midpoint_passages: 0, cumulative_passages: 2, a_to_b: 0, b_to_a: 0, zone_occupancy: {} },
      { ordinal: 4, epoch: 1, seconds: 2.0, media_us: seekSupported ? 2_000_000 : null, valid: true, contiguous: false, occupancy: 9, midpoint_passages: 2, cumulative_passages: 4, a_to_b: 1, b_to_a: 1, zone_occupancy: {} },
    ],
    tracks: [
      {
        trip_id: 'e0-t14-s0',
        track_id: 14,
        epoch: 0,
        segment_index: 0,
        trip_status: 'complete',
        direction: 'A → B',
        entry_time_s: 0.2,
        midpoint_time_s: 1.0,
        exit_time_s: 1.8,
        first_time_s: 0.0,
        last_time_s: 2.0,
        duration_s: 2.0,
        first_media_us: seekSupported ? 0 : null,
        last_media_us: seekSupported ? 2_000_000 : null,
        peak_media_us: seekSupported ? 1_000_000 : null,
        observed_samples: 3,
        gap_interrupted: false,
        zones_visited: ['Concourse'],
        zone_ids_visited: [concourse.id],
        gates_crossed: ['Entry Gate', 'Mid Gate', 'Exit Gate'],
      },
      {
        trip_id: 'e1-t22-s0',
        track_id: 22,
        epoch: 1,
        segment_index: 0,
        trip_status: 'ambiguous',
        direction: 'mixed',
        entry_time_s: null,
        midpoint_time_s: 2.0,
        exit_time_s: 1.2,
        first_time_s: 1.0,
        last_time_s: 2.0,
        duration_s: 1.0,
        first_media_us: seekSupported ? 1_000_000 : null,
        last_media_us: seekSupported ? 2_000_000 : null,
        peak_media_us: seekSupported ? 2_000_000 : null,
        observed_samples: 2,
        gap_interrupted: true,
        zones_visited: [],
        zone_ids_visited: [],
        gates_crossed: ['Exit Gate', 'Mid Gate'],
      },
    ],
    total_tracks: 2,
    total_matching: 2,
    truncated: false,
  };
}

describe('M9.8D Spatial & Passage Intelligence workspace', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders KPI cards, synchronized charts, composite track selection, filters, and CSV export link', async () => {
    const getSpy = vi.spyOn(apiClient, 'get').mockResolvedValue(mockReport(true));
    const onSelectTrack = vi.fn();
    const onSeek = vi.fn();

    render(
      <PassageWorkspace
        artifact={{ kind: 'job', id: 'job-98d-01' }}
        shapes={[entryLine, midLine, exitLine, concourse]}
        revision={1}
        canEdit={true}
        currentTime={1.0}
        selectedTrack={{ track_id: 14, epoch: 0, segment_index: 0 }}
        onSelectTrack={onSelectTrack}
        onSeek={onSeek}
      />,
    );

    await waitFor(() => expect(screen.getByText('6.5 avg · 9 peak')).toBeInTheDocument());
    expect(screen.getByText('12.0 / min')).toBeInTheDocument();
    expect(screen.getByText('3 complete')).toBeInTheDocument();
    expect(screen.getByText(/Experimental crossing & gate-passage indicators/i)).toBeInTheDocument();
    expect(screen.getByTestId('selected-track-passage-detail')).toHaveTextContent('Inspecting Track #14 (Epoch 0, seg 1)');

    // CSV export reflects artifact endpoint without pagination caps
    const csvLink = screen.getByRole('link', { name: /Export Passage CSV/i });
    expect(csvLink).toHaveAttribute('href', expect.stringContaining('/api/operations/job/job-98d-01/passage.csv'));

    // Peak jump triggers verified media seek
    fireEvent.click(screen.getByRole('button', { name: /Peak occupancy/i }));
    expect(onSeek).toHaveBeenCalledWith(1.5);

    // Track row selection updates composite (track_id, epoch, segment_index)
    fireEvent.click(screen.getByText('#22'));
    expect(onSelectTrack).toHaveBeenCalledWith({ track_id: 22, epoch: 1, segment_index: 0 });

    // Filtering triggers server query across all statuses
    fireEvent.change(screen.getByLabelText('Filter by trip status'), { target: { value: 'ambiguous' } });
    await waitFor(() => expect(getSpy).toHaveBeenCalledWith(expect.stringContaining('trip_status=ambiguous'), expect.any(AbortSignal)));
  });

  it('disables seeks when verified media timestamps are unavailable', async () => {
    vi.spyOn(apiClient, 'get').mockResolvedValue(mockReport(false));
    const onSeek = vi.fn();

    render(
      <PassageWorkspace
        artifact={{ kind: 'job', id: 'job-98d-nomedia' }}
        shapes={[entryLine, midLine, exitLine]}
        revision={1}
        canEdit={false}
        currentTime={0}
        selectedTrack={{ track_id: 14, epoch: 0, segment_index: 0 }}
        onSelectTrack={vi.fn()}
        onSeek={onSeek}
      />,
    );

    await waitFor(() => expect(screen.getByRole('button', { name: /Peak occupancy/i })).toBeDisabled());
    expect(screen.getByRole('button', { name: /Peak passage/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: /Seek to start/i })).toBeDisabled();
    expect(screen.getByText(/Media-clock seeking is disabled/i)).toBeInTheDocument();
    expect(screen.getByLabelText('Gate role for Entry Gate')).toBeDisabled();
    expect(screen.queryByRole('button', { name: /Save gate roles/i })).not.toBeInTheDocument();
  });

  it('selects tracks bidirectionally via coordinate hit-testing on 2D footage overlay', () => {
    const onSelectTrack = vi.fn();
    render(
      <SceneFootageOverlay
        layout={{ title: 'Scene', areas: [] }}
        selectedArea={null}
        setLayout={vi.fn()}
        selectArea={vi.fn()}
        editing={false}
        width={1000}
        height={500}
        trackId={14}
        showTracks={true}
        onSelectTrack={onSelectTrack}
        exact={{
          media_us: 0,
          sequence: 1,
          analysis_seconds: 0,
          count: 2,
          observation: { ordinal: 1, epoch: 0, seconds: 0, sample_step: 1, valid: true, tracks: [] },
          boxes: [
            { track_id: 14, x: 100, y: 100, w: 40, h: 80 },
            { track_id: 22, x: 300, y: 120, w: 45, h: 85 },
          ],
        }}
      />,
    );

    const overlay = screen.getByTestId('scene-footage-overlay');
    vi.spyOn(overlay, 'getBoundingClientRect').mockReturnValue({
      left: 0, top: 0, width: 1000, height: 500, right: 1000, bottom: 500, x: 0, y: 0, toJSON: () => ({}),
    });
    fireEvent.click(overlay, { clientX: 320, clientY: 160 });
    expect(onSelectTrack).toHaveBeenCalledWith(22);
  });

  it('displays explicit time-bucket semantics when series are downsampled', async () => {
    const downsampled = mockReport(true);
    downsampled.summary.series_downsampled = true;
    downsampled.summary.total_series_observations = 1800;
    downsampled.summary.forward_complete_trips = 2;
    downsampled.summary.reverse_complete_trips = 1;
    downsampled.series = [
      {
        ordinal: null,
        epoch: 0,
        seconds: 1.0,
        media_us: null,
        valid: true,
        contiguous: false,
        occupancy: 6.2,
        midpoint_passages: 4,
        cumulative_passages: 4,
        a_to_b: 3,
        b_to_a: 1,
        zone_occupancy: {},
        aggregated: true,
        bucket_start_s: 0.0,
        bucket_end_s: 2.0,
        bucket_start_media_us: 0,
        bucket_end_media_us: 2_000_000,
        mean_occupancy: 6.2,
        peak_occupancy: 9,
        min_occupancy: 3,
        sample_count: 6,
        valid_sample_count: 6,
      },
    ];
    vi.spyOn(apiClient, 'get').mockResolvedValue(downsampled);
    const onSeek = vi.fn();

    render(
      <PassageWorkspace
        artifact={{ kind: 'job', id: 'job-98d-bucket' }}
        shapes={[entryLine, midLine, exitLine]}
        revision={1}
        canEdit={false}
        currentTime={1.0}
        onSelectTrack={vi.fn()}
        onSeek={onSeek}
      />,
    );

    await waitFor(() => expect(screen.getByText(/Bucket 0\.00–2\.00s \(6\/6 obs\)/i)).toBeInTheDocument());
    expect(screen.getByText(/6\.2 avg \(9 peak\) · 4 crossings in bucket/i)).toBeInTheDocument();
    expect(screen.getByText(/2 fwd · 1 rev/i)).toBeInTheDocument();
    expect(screen.getByText(/1800 observations aggregated into 1 time buckets/i)).toBeInTheDocument();
    expect(screen.queryByText(/^At 1\.00s:/i)).not.toBeInTheDocument();
  });
});
