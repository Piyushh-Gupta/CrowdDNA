import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../src/api/client';
import type { LiveSnapshot } from '../src/features/live/api';
import LiveMonitorPage from '../src/features/live/pages';

vi.mock('../src/features/product/SpatialRenderer', () => ({
  default: ({ frame, twin }: { frame: { status?: string; liveStatus?: string; liveClock?: string; selection?: readonly { count?: number | null }[] | null }; twin?: { selectedTrack?: number | null; onSelect?: (id: number) => void } }) => (
    <div data-testid="mock-spatial-renderer" data-status={frame?.status ?? 'loading'} data-live-status={frame?.liveStatus ?? ''}>
      <span>Mock 3D {frame?.liveClock ?? ''}</span>
      <span>Selected track {twin?.selectedTrack ?? 'none'}</span>
      <button type="button" onClick={() => twin?.onSelect?.(42)}>Pick 3D Track #42</button>
    </div>
  ),
}));

class FakeWebSocket {
  static instances: FakeWebSocket[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((event: MessageEvent<string>) => void) | null = null;
  onclose: (() => void) | null = null;
  close = vi.fn();
  constructor() {
    FakeWebSocket.instances.push(this);
  }
  emit(value: unknown) {
    this.onmessage?.(new MessageEvent('message', { data: JSON.stringify(value) }));
  }
}

const sessionBase: LiveSnapshot = {
  id: '11111111-1111-1111-1111-111111111111',
  state: 'streaming',
  source: { id: 'rtsp_gate', kind: 'rtsp' },
  config: { counting_mode: 'discrete_tracking', stale_after_s: 1, interval: 3 },
  metadata: { width: 640, height: 360, source_fps: 25, timestamp_origin: 'frame_receipt' },
  metrics: { analyzed_fps: 8.1, receipt_fps: 25, effective_interval: 3 },
  observation: null,
  events: [],
  recording: { enabled: true, exports_ready: false, dropped: 0 },
};

describe('M9.8E real-time live spatial workspace', () => {
  beforeEach(() => {
    FakeWebSocket.instances = [];
    vi.stubGlobal('WebSocket', FakeWebSocket);
    vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
      if (url.endsWith('/sources')) return [sessionBase.source] as never;
      if (url.endsWith('/sessions')) return [] as never;
      if (url.includes('/scene-layout')) return null as never;
      if (url.includes('/telemetry')) return { active: { revision: 1, created_at: 1, author: 'op', shapes: [] }, heatmaps: { concentration: new Array(24 * 14).fill(1), dwell: new Array(24 * 14).fill(0) } } as never;
      if (url.includes('/passage')) {
        return {
          summary: {
            revision: 1, gate_revision: null, clock: 'session_receipt', gate_mode: 'no_gates',
            configured_roles: [], complete_trip_evidence: 'unavailable', media_seek_supported: false,
            mean_occupancy: 1, peak_occupancy: 1, peak_occupancy_time_s: 0.2, peak_occupancy_media_us: null,
            total_midpoint_passages: 0, peak_passage_time_s: null, peak_passage_media_us: null, peak_passage_count: 0,
            passage_rate_per_min: 0, complete_trips: 0, forward_complete_trips: 0, reverse_complete_trips: 0,
            partial_trips: 0, ambiguous_trips: 0, unavailable_trips: 1, forward_passages: 0, reverse_passages: 0,
            directional_balance: null, observed_duration_s: 0.2, analyzed_observations: 2, valid_observations: 2,
            valid_coverage_pct: 100, total_series_observations: 2, series_downsampled: false,
          },
          gates: { revision: 1, gate_revision: null, entry_ids: [], midpoint_ids: [], exit_ids: [] },
          zones: [], lines: [],
          series: [
            { ordinal: 1, epoch: 1, seconds: 0.1, media_us: null, valid: true, contiguous: false, occupancy: 1, midpoint_passages: 0, cumulative_passages: 0, a_to_b: 0, b_to_a: 0, zone_occupancy: {} },
          ],
          tracks: [
            {
              trip_id: 'e1-t42-s0', track_id: 42, epoch: 1, segment_index: 0,
              trip_status: 'unavailable', trip_direction: null, direction: 'none',
              entry_time_s: null, midpoint_time_s: null, exit_time_s: null,
              first_time_s: 0.1, last_time_s: 0.2, duration_s: 0.1,
              first_media_us: null, last_media_us: null, peak_media_us: null,
              observed_samples: 2, gap_interrupted: false, zones_visited: [], zone_ids_visited: [], gates_crossed: [],
            },
          ],
          total_tracks: 1, total_matching: 1, truncated: false,
        } as never;
      }
      if (url.endsWith('/chart')) return { observations: [] } as never;
      if (url.endsWith('/report')) return { executive_summary: 'Recorded archive', significant_intervals: [], quantitative_findings: { mean_selected_headcount: 1, peak_selected_headcount: 1 }, epistemic_notice: 'Experimental' } as never;
      throw new Error('Unexpected get ' + url);
    });
    vi.spyOn(apiClient, 'post').mockImplementation(async (url) => {
      if (url.endsWith('/stop')) return { ...sessionBase, state: 'stopped', recording: { enabled: true, exports_ready: true, dropped: 0 } } as never;
      return sessionBase as never;
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('opens live 3D twin, syncs selection across 3D and passage explorer, marks stale state, and transitions cleanly to archive', async () => {
    render(<MemoryRouter initialEntries={['/live']}><LiveMonitorPage /></MemoryRouter>);
    await screen.findByRole('option', { name: 'rtsp_gate · rtsp' });
    fireEvent.click(screen.getByRole('button', { name: 'Start' }));
    await waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));
    const ws = FakeWebSocket.instances[0];
    act(() => {
      ws.onopen?.();
      ws.emit({
        ...sessionBase, type: 'snapshot',
        observation: {
          observation: 1, source_frame_index: 1, epoch: 1, timestamp_s: 0.1, captured_at: Date.now() / 1000,
          fresh: true, valid: true, estimated_count: 1, active_tracks: 1, density_mode: 'IMAGE_PROXY',
          latency_ms: 35, regions: [], indicators: [], tracks: [{ track_id: 42, x: 100, y: 100, w: 40, h: 80, conf: 0.9 }],
        },
      });
    });

    // Open 3D view during active streaming
    const openBtn = await screen.findByRole('button', { name: 'Open 3D view' });
    fireEvent.click(openBtn);

    const renderer = await screen.findByTestId('mock-spatial-renderer');
    expect(renderer).toHaveAttribute('data-live-status', 'fresh');
    expect(renderer).toHaveTextContent('session_receipt');

    // Passage workspace appears with live incremental data & track #42 sync
    await waitFor(() => expect(screen.getByText('Spatial & Passage Intelligence')).toBeInTheDocument());
    fireEvent.click(screen.getByRole('button', { name: 'Pick 3D Track #42' }));
    await waitFor(() => expect(screen.getByTestId('selected-track-passage-detail')).toHaveTextContent('Inspecting Track #42'));

    // Stale heartbeat propagates explicitly to spatial twin without fabricating fresh telemetry
    act(() => ws.emit({ type: 'heartbeat', state: 'streaming', fresh: false }));
    await waitFor(() => expect(screen.getByTestId('mock-spatial-renderer')).toHaveAttribute('data-live-status', 'stale'));

    // Stopping recorded live session transitions seamlessly to archived playback while preserving 3D view
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
    expect(await screen.findByLabelText('Archived live recording')).toBeInTheDocument();
    expect(await screen.findByTestId('live-recording-report')).toHaveTextContent('Recorded archive');
  });
});
