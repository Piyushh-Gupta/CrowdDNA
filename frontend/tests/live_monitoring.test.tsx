import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../src/api/client';
import type { LiveSnapshot } from '../src/features/live/api';
import LiveMonitorPage from '../src/features/live/pages';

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

const path = '/api/live/sessions/s1';
const session: LiveSnapshot = {
  id: 's1',
  state: 'streaming',
  source: { id: 'fixture.mp4', kind: 'replay' },
  config: { counting_mode: 'discrete_tracking', stale_after_s: 1 },
  metadata: { width: 640, height: 480 },
  metrics: { analyzed_fps: 8, receipt_fps: 25, effective_interval: 3, sampling_skips: 18, dropped_frames: 3, expired_before_analysis: 1 },
  observation: null,
  events: [],
  recording: { enabled: false, exports_ready: false, dropped: 0 },
};

function open(route = '/live') {
  render(<MemoryRouter initialEntries={[route]}><LiveMonitorPage /></MemoryRouter>);
}

describe('Live monitoring controls and observations', () => {
  beforeEach(() => {
    FakeWebSocket.instances = [];
    vi.stubGlobal('WebSocket', FakeWebSocket);
    vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
      if (url.endsWith('/sources')) return [session.source] as never;
      if (url.endsWith('/sessions')) return [] as never;
      if (url === path) return { ...session, state: 'completed', recording: { enabled: true, exports_ready: true, dropped: 0 } } as never;
      if (url === path + '/chart') return { observations: [] } as never;
      if (url === '/api/operations/live/s1/telemetry') return {
        heatmaps: { concentration: [2], dwell: [0.1] },
      } as never;
      throw new Error('Unexpected path ' + url);
    });
    vi.spyOn(apiClient, 'post').mockImplementation(async (url) =>
      ({ ...session, state: url.endsWith('/stop') ? 'stopped' : 'streaming' }) as never,
    );
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('defaults to fixed with notifications off and prevents enabling them for adaptive sampling', async () => {
    open();
    await screen.findByRole('option', { name: 'fixture.mp4 · replay' });
    const sampling = screen.getByLabelText('Sampling');
    const notifications = screen.getByRole('checkbox', { name: 'Enable experimental notifications', hidden: true });
    expect(sampling).toHaveValue('fixed');
    expect(notifications).not.toBeChecked();
    fireEvent.click(notifications);
    fireEvent.change(sampling, { target: { value: 'adaptive' } });
    expect(notifications).toBeDisabled();
    expect(screen.getByText(/failed the dense hybrid count and indicator parity checks/i)).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Start' }));
    await waitFor(() => expect(apiClient.post).toHaveBeenCalledWith('/api/live/sessions',
      expect.objectContaining({ sampling: 'adaptive', experimental_notifications: false })));
  });

  it('hides stale measurements and requires backend reconnect and stop actions', async () => {
    open();
    await screen.findByRole('option', { name: 'fixture.mp4 · replay' });
    fireEvent.click(screen.getByRole('button', { name: 'Start' }));
    await waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));
    const ws = FakeWebSocket.instances[0];
    act(() => {
      ws.onopen?.();
      const events = [{ type: 'experimental_crowd_observation', captured_at: Date.now() / 1000,
        indicator: { name: 'High Local Occupancy', state: 'HIGH', explanation: 'Complete occupancy evidence.' } }];
      ws.emit({ ...session, type: 'snapshot', events, observation: {
        observation: 1, timestamp_s: 1, captured_at: Date.now() / 1000, fresh: true,
        estimated_count: 123, active_tracks: 4, density_mode: 'IMAGE_PROXY',
        latency_ms: 40, regions: [], indicators: [], tracks: [],
      } });
    });
    const measurements = within(screen.getByRole('region', { name: 'Current measurements' }));
    expect(measurements.getByText('123')).toBeVisible();
    expect(measurements.getByText(/planned skips 18 · overload drops 2 · expired 1/)).toBeVisible();
    expect(screen.getByText('High Local Occupancy · HIGH')).toBeVisible();
    act(() => ws.emit({ type: 'heartbeat', fresh: false }));
    expect(measurements.queryByText('123')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Reconnect' }));
    await waitFor(() => expect(apiClient.post).toHaveBeenCalledWith(path + '/reconnect', {}));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Stop' })).toBeEnabled());
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
    await waitFor(() => expect(apiClient.post).toHaveBeenCalledWith(path + '/stop', {}));
    await waitFor(() => expect(ws.close).toHaveBeenCalled());
  });

  it('shows all export controls for an archived recording', async () => {
    open('/live?session=s1');
    for (const extension of ['json', 'csv', 'mot', 'mp4']) {
      const link = await screen.findByRole('link', { name: extension.toUpperCase() });
      expect(link.getAttribute('href')).toMatch(new RegExp(path + '/export/' + extension + '$'));
    }
  });

  it('offers either independent heatmap over archived media without geometry', async () => {
    const drawImage = vi.fn();
    const clearRect = vi.fn();
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      createRadialGradient: () => ({ addColorStop: vi.fn() }), fillRect: vi.fn(), drawImage, clearRect,
    } as unknown as CanvasRenderingContext2D);
    open('/live?session=s1');
    expect(await screen.findByLabelText('Archived live recording')).toBeInTheDocument();
    const concentration = await screen.findByRole('button', { name: 'Heatmap' });
    await waitFor(() => expect(concentration).toBeEnabled());
    fireEvent.click(concentration);
    expect(concentration).toHaveAttribute('aria-pressed', 'true');
    expect(drawImage).toHaveBeenCalled();
    const dwell = screen.getByRole('button', { name: 'Dwell heatmap' });
    fireEvent.click(dwell);
    expect(dwell).toHaveAttribute('aria-pressed', 'true');
    expect(concentration).toHaveAttribute('aria-pressed', 'false');
    expect(clearRect).toHaveBeenCalledTimes(2);
  });
});
