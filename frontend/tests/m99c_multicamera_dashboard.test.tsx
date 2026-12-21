import { act, fireEvent, render, renderHook, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient, ApiError } from '../src/api/client';
import type { CameraListResponse, ManagedCamera } from '../src/features/cameras/api';
import type { LiveSnapshot } from '../src/features/live/api';
import { Monitoring, ProductOverview } from '../src/features/product/Product';
import { WallTileCanvas } from '../src/features/wall/components/WallTileCanvas';
import { useTileSessionSocket } from '../src/features/wall/hooks/useTileSessionSocket';
import { MultiCameraWallPage } from '../src/features/wall/pages/index';
import { AuthProvider, type Account } from '../src/providers/AuthProvider';
import { ThemeProvider } from '../src/providers/ThemeProvider';

class FakeWebSocket {
  static instances: FakeWebSocket[] = [];
  readonly url: string;
  onopen: (() => void) | null = null;
  onmessage: ((event: MessageEvent<string>) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  close = vi.fn();

  constructor(url: string | URL) {
    this.url = String(url);
    FakeWebSocket.instances.push(this);
  }

  emit(value: unknown) {
    this.onmessage?.(new MessageEvent('message', { data: JSON.stringify(value) }));
  }

  triggerClose(code = 1006, reason = '') {
    this.onclose?.(new CloseEvent('close', { code, reason, wasClean: code === 1000 }));
  }
}

const baseConfig: ManagedCamera['config'] = {
  counting_mode: 'discrete_tracking',
  sampling: 'fixed',
  interval: 3,
  stale_after_s: 1.0,
  gap_reset_s: 2.0,
  timeout_s: 8.0,
  retries: 3,
  replay_loop: false,
  recording: true,
  record_seconds: 60,
  experimental_notifications: false,
  persistence_s: 1.0,
  hysteresis_s: 1.0,
  cooldown_s: 15.0,
  calibration: null,
};

function makeCamera(overrides: Partial<ManagedCamera> & { id: string; display_name: string }): ManagedCamera {
  return {
    version: 1,
    source_id: 'rtsp_north',
    source_kind: 'rtsp',
    source_available: true,
    location: 'Concourse A',
    tags: ['entry'],
    description: '',
    enabled: true,
    status: 'registered',
    connectivity_status: 'reachable',
    config: { ...baseConfig },
    owner_username: 'op-a',
    created_by: 'admin',
    updated_by: 'admin',
    created_at: 1_700_000_000,
    updated_at: 1_700_000_100,
    last_session_id: null,
    last_observed_at: null,
    last_error: null,
    last_test: null,
    diagnostics: {
      session_id: null,
      active_session_id: null,
      session_state: null,
      source_fps: 25,
      analyzed_fps: null,
      receipt_fps: null,
      fresh: false,
      age_ms: null,
      latency_ms: null,
      inference_ms: null,
      scheduler_wait_ms: null,
      captured_frames: 0,
      analyzed_frames: 0,
      dropped_frames: 0,
      overwritten_before_analysis: 0,
      expired_before_analysis: 0,
      last_observed_at: null,
      last_error: null,
      recording_enabled: true,
      recording_exports_ready: false,
    },
    ...overrides,
  };
}

function makeSnapshot(overrides?: Partial<LiveSnapshot>): LiveSnapshot {
  return {
    id: 'sess-1',
    state: 'streaming',
    source: { id: 'rtsp_north', kind: 'rtsp' },
    config: { counting_mode: 'discrete_tracking', stale_after_s: 1.0, interval: 3 },
    metadata: { width: 640, height: 360, source_fps: 25, timestamp_origin: 'frame_receipt' },
    metrics: {
      captured_frames: 30,
      analyzed_frames: 10,
      analyzed_fps: 8.2,
      receipt_fps: 25.0,
      dropped_frames: 0,
    },
    observation: {
      observation: 1,
      timestamp_s: 0.4,
      captured_at: Date.now() / 1000,
      estimated_count: 14,
      active_tracks: 9,
      density_map_count: null,
      density_mode: 'IMAGE_PROXY',
      density_status: null,
      physical_density_m2: null,
      latency_ms: 48,
      age_ms: 25,
      fresh: true,
      valid: true,
      regions: [],
      indicators: [
        {
          name: 'High Local Occupancy',
          state: 'HIGH',
          explanation: 'Occupancy proxy exceeded threshold.',
        },
      ],
      tracks: [{ track_id: 7, x: 20, y: 30, w: 40, h: 90, conf: 0.92 }],
      jpeg: 'AAAA',
    },
    events: [],
    recording: { enabled: true, exports_ready: false, dropped: 0 },
    ...overrides,
  };
}

function makeCameraList(
  cameras: ManagedCamera[],
  admissionOverrides?: Partial<NonNullable<CameraListResponse['admission']>> | null,
): CameraListResponse {
  const streaming = cameras.filter(c => c.status === 'streaming').length;
  const active = cameras.filter(c => ['connecting', 'streaming', 'stale', 'paused', 'reconnecting'].includes(c.status)).length;
  return {
    schema_version: 1,
    cameras,
    summary: {
      total: cameras.length,
      enabled: cameras.filter(c => c.enabled).length,
      disabled: cameras.filter(c => !c.enabled).length,
      active_monitoring: active,
      streaming,
      stale: cameras.filter(c => c.status === 'stale').length,
      failed: cameras.filter(c => c.status === 'failed').length,
      registered: cameras.filter(c => c.status === 'registered').length,
      unmonitored: cameras.filter(c => c.status === 'unmonitored').length,
    },
    admission:
      admissionOverrides === null
        ? null
        : {
            mode: 'experimental_two_stream',
            configured_max_live_sessions: 2,
            experimental_limit: 2,
            active_live_sessions: active,
            available_live_slots: Math.max(0, 2 - active),
            offline_active: 0,
            offline_excluded: true,
            rejected_live: 0,
            rejected_offline: 0,
            ...admissionOverrides,
          },
    scheduler:
      admissionOverrides === null
        ? null
        : {
            max_concurrent: 1,
            active: 0,
            queue_depth: 0,
            max_queue_depth: 1,
            turns_completed: 25,
            avg_wait_ms: 4.5,
            max_wait_ms: 12.0,
            last_wait_ms: 3.1,
          },
    resources:
      admissionOverrides === null
        ? null
        : {
            scope: 'shared_process_and_system',
            rss_mib: 1420,
            system_ram_used_mib: 11000,
            system_ram_total_mib: 24205,
            cpu_pct: 16.0,
            gpu_supported: true,
            vram_mib: 180.0,
            vram_allocated_mib: 180.0,
            vram_reserved_mib: 380.0,
            vram_total_mib: 8150,
            gpu_utilization_pct: 22,
          },
  };
}

function makeAccount(role: Account['role']): Account {
  return {
    username: role === 'admin' ? 'admin' : role === 'operator' ? 'op-a' : 'viewer-a',
    role,
    expires_at: Math.floor(Date.now() / 1000) + 300,
    csrf: 'csrf-token',
  };
}

function renderWall() {
  return render(
    <ThemeProvider>
      <AuthProvider>
        <MemoryRouter>
          <MultiCameraWallPage />
        </MemoryRouter>
      </AuthProvider>
    </ThemeProvider>,
  );
}

function renderOverview() {
  return render(
    <ThemeProvider>
      <AuthProvider>
        <MemoryRouter>
          <ProductOverview />
        </MemoryRouter>
      </AuthProvider>
    </ThemeProvider>,
  );
}

function findTileForCamera(cameraId: string): HTMLElement {
  const tiles = screen.getAllByTestId(/^wall-tile-\d+$/);
  const match = tiles.find(tile => {
    const select = within(tile).queryByLabelText('Tile camera assignment') as HTMLSelectElement | null;
    return select?.value === cameraId;
  });
  if (!match) {
    throw new Error(`Could not find tile assigned to camera ${cameraId}`);
  }
  return match;
}

describe('M9.9C Multi-Camera Live Wall & Command Center', () => {
  beforeEach(() => {
    FakeWebSocket.instances = [];
    vi.stubGlobal('WebSocket', FakeWebSocket);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  describe('useTileSessionSocket lifecycle & isolation', () => {
    it('opens WebSocket only when sessionId is truthy and closes cleanly on unmount without scheduling reconnects', () => {
      vi.useFakeTimers();
      const { rerender, unmount } = renderHook(
        ({ id }: { id: string | null }) => useTileSessionSocket(id, 1.0),
        { initialProps: { id: null as string | null } },
      );

      expect(FakeWebSocket.instances).toHaveLength(0);

      rerender({ id: 'sess-alpha' });
      expect(FakeWebSocket.instances).toHaveLength(1);
      const ws = FakeWebSocket.instances[0];
      expect(ws.url).toContain('/api/live/sessions/sess-alpha/ws');

      unmount();
      expect(ws.close).toHaveBeenCalled();

      act(() => {
        ws.triggerClose(1006);
        vi.advanceTimersByTime(60_000);
      });
      expect(FakeWebSocket.instances).toHaveLength(1);
    });

    it('drops out-of-order snapshot packets and cross-session packets while accepting newer matching snapshots', () => {
      const { result } = renderHook(() => useTileSessionSocket('sess-1', 2.0));
      expect(FakeWebSocket.instances).toHaveLength(1);
      const ws = FakeWebSocket.instances[0];

      act(() => {
        ws.onopen?.();
        ws.emit({
          ...makeSnapshot({ id: 'sess-1' }),
          type: 'snapshot',
          observation: { ...makeSnapshot().observation!, observation: 5, estimated_count: 15 },
        });
      });

      expect(result.current.snapshot?.id).toBe('sess-1');
      expect(result.current.snapshot?.observation?.observation).toBe(5);
      expect(result.current.snapshot?.observation?.estimated_count).toBe(15);

      // Cross-session packet must be ignored
      act(() => {
        ws.emit({
          ...makeSnapshot({ id: 'sess-2' }),
          type: 'snapshot',
          observation: { ...makeSnapshot().observation!, observation: 99, estimated_count: 99 },
        });
      });
      expect(result.current.snapshot?.id).toBe('sess-1');
      expect(result.current.snapshot?.observation?.observation).toBe(5);
      expect(result.current.snapshot?.observation?.estimated_count).toBe(15);

      // Out-of-order packet (seq < lastSeq) must be ignored
      act(() => {
        ws.emit({
          ...makeSnapshot({ id: 'sess-1' }),
          type: 'snapshot',
          observation: { ...makeSnapshot().observation!, observation: 3, estimated_count: 3 },
        });
      });
      expect(result.current.snapshot?.observation?.observation).toBe(5);
      expect(result.current.snapshot?.observation?.estimated_count).toBe(15);

      // Newer matching packet updates state
      act(() => {
        ws.emit({
          ...makeSnapshot({ id: 'sess-1' }),
          type: 'snapshot',
          observation: { ...makeSnapshot().observation!, observation: 6, estimated_count: 18 },
        });
      });
      expect(result.current.snapshot?.observation?.observation).toBe(6);
      expect(result.current.snapshot?.observation?.estimated_count).toBe(18);
    });

    it('degrades effectiveFresh on heartbeat fresh: false and after staleAfterS elapses', () => {
      vi.useFakeTimers();
      vi.setSystemTime(new Date('2026-12-21T12:00:00Z'));

      const { result } = renderHook(() => useTileSessionSocket('sess-fresh', 1.0));
      const ws = FakeWebSocket.instances[0];

      act(() => {
        ws.onopen?.();
        ws.emit({
          ...makeSnapshot({ id: 'sess-fresh', state: 'streaming' }),
          type: 'snapshot',
          observation: {
            ...makeSnapshot().observation!,
            observation: 1,
            captured_at: Date.now() / 1000,
            fresh: true,
            valid: true,
          },
        });
      });
      expect(result.current.effectiveFresh).toBe(true);

      act(() => {
        ws.emit({ type: 'heartbeat', state: 'streaming', fresh: false });
      });
      expect(result.current.effectiveFresh).toBe(false);

      act(() => {
        ws.emit({
          ...makeSnapshot({ id: 'sess-fresh', state: 'streaming' }),
          type: 'snapshot',
          observation: {
            ...makeSnapshot().observation!,
            observation: 2,
            captured_at: Date.now() / 1000,
            fresh: true,
            valid: true,
          },
        });
      });
      expect(result.current.effectiveFresh).toBe(true);

      act(() => {
        vi.advanceTimersByTime(1500);
      });
      expect(result.current.effectiveFresh).toBe(false);
    });

    it('caps reconnect attempts at MAX_RECONNECT_ATTEMPTS = 5, stops on 1008 or terminal state, and allows manual retry()', () => {
      vi.useFakeTimers();

      // 1. Cap at 5 automatic reconnect attempts, then manual retry() opens a new socket
      const { result, unmount } = renderHook(() => useTileSessionSocket('sess-cap', 1.0));
      expect(FakeWebSocket.instances).toHaveLength(1);

      for (let attempt = 0; attempt < 6; attempt += 1) {
        const latest = FakeWebSocket.instances.at(-1)!;
        act(() => {
          latest.triggerClose(1006);
          vi.advanceTimersByTime(60_000);
        });
      }
      expect(FakeWebSocket.instances).toHaveLength(6);

      act(() => {
        result.current.retry();
      });
      expect(FakeWebSocket.instances).toHaveLength(7);
      unmount();

      // 2. Close code 1008 (policy/auth violation) stops automatic reconnects
      FakeWebSocket.instances = [];
      const authHook = renderHook(() => useTileSessionSocket('sess-1008', 1.0));
      expect(FakeWebSocket.instances).toHaveLength(1);
      act(() => {
        FakeWebSocket.instances[0].triggerClose(1008);
        vi.advanceTimersByTime(60_000);
      });
      expect(FakeWebSocket.instances).toHaveLength(1);
      authHook.unmount();

      // 3. Terminal session states (stopped, completed, failed) stop automatic reconnects
      for (const terminalState of ['stopped', 'completed', 'failed'] as const) {
        FakeWebSocket.instances = [];
        const termHook = renderHook(() => useTileSessionSocket(`sess-${terminalState}`, 1.0));
        const ws = FakeWebSocket.instances[0];
        act(() => {
          ws.onopen?.();
          ws.emit({
            ...makeSnapshot({ id: `sess-${terminalState}`, state: terminalState }),
            type: 'snapshot',
            observation: null,
          });
          ws.triggerClose(1000);
          vi.advanceTimersByTime(60_000);
        });
        expect(FakeWebSocket.instances).toHaveLength(1);
        termHook.unmount();
      }
    });
  });

  describe('MultiCameraWallPage layouts, admission & isolation', () => {
    const fourCameras: ManagedCamera[] = [
      makeCamera({
        id: 'cam-1',
        display_name: 'North Gate',
        source_id: 'rtsp_north',
        source_kind: 'rtsp',
        status: 'streaming',
        last_session_id: 'sess-1',
        diagnostics: {
          ...makeCamera({ id: 'cam-1', display_name: 'North Gate' }).diagnostics,
          session_id: 'sess-1',
          active_session_id: 'sess-1',
          session_state: 'streaming',
          analyzed_fps: 8.2,
          fresh: true,
          latency_ms: 48,
          recording_enabled: true,
        },
      }),
      makeCamera({
        id: 'cam-2',
        display_name: 'South Courtyard',
        source_id: 'pets09.mp4',
        source_kind: 'replay',
        status: 'registered',
      }),
      makeCamera({
        id: 'cam-3',
        display_name: 'East Concourse',
        source_id: 'rtsp_east',
        source_kind: 'rtsp',
        status: 'unmonitored',
        last_session_id: 'sess-3-old',
        diagnostics: {
          ...makeCamera({ id: 'cam-3', display_name: 'East Concourse' }).diagnostics,
          session_id: 'sess-3-old',
          session_state: 'stopped',
        },
      }),
      makeCamera({
        id: 'cam-4',
        display_name: 'West Exit',
        source_id: 'rtsp_west',
        source_kind: 'rtsp',
        status: 'paused',
        last_session_id: 'sess-4',
        diagnostics: {
          ...makeCamera({ id: 'cam-4', display_name: 'West Exit' }).diagnostics,
          session_id: 'sess-4',
          active_session_id: 'sess-4',
          session_state: 'paused',
        },
      }),
    ];

    it('renders 1×1, 1×2, and 2×2 layouts, search, pin, and focus without ever calling start/stop/reconnect', async () => {
      expect(WallTileCanvas).toBeDefined();
      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
        if (url.startsWith('/api/cameras')) return makeCameraList(fourCameras) as never;
        if (url.endsWith('/api/live/diagnostics')) return { admission: makeCameraList(fourCameras).admission, scheduler: {}, resources: {}, sessions: [] } as never;
        throw new Error(`Unexpected GET ${url}`);
      });
      const postSpy = vi.spyOn(apiClient, 'post').mockResolvedValue({} as never);

      renderWall();
      await waitFor(() => expect(findTileForCamera('cam-1')).toBeInTheDocument());
      expect(findTileForCamera('cam-2')).toBeInTheDocument();
      expect(findTileForCamera('cam-3')).toBeInTheDocument();
      expect(findTileForCamera('cam-4')).toBeInTheDocument();

      // Switch between 1×2, 1×1, and 2×2 layouts
      fireEvent.click(screen.getByRole('button', { name: /1\s*[×x]\s*2/i }));
      expect(screen.getAllByTestId(/^wall-tile-\d+$/)).toHaveLength(2);
      fireEvent.click(screen.getByRole('button', { name: /1\s*[×x]\s*1/i }));
      expect(screen.getAllByTestId(/^wall-tile-\d+$/)).toHaveLength(1);
      fireEvent.click(screen.getByRole('button', { name: /2\s*[×x]\s*2/i }));
      expect(screen.getAllByTestId(/^wall-tile-\d+$/)).toHaveLength(4);

      // Search cameras
      const searchInput = screen.getByPlaceholderText(/search/i);
      fireEvent.change(searchInput, { target: { value: 'South Courtyard' } });
      expect(screen.getAllByTestId(/^wall-tile-\d+$/)).toHaveLength(1);
      expect(findTileForCamera('cam-2')).toBeInTheDocument();
      fireEvent.change(searchInput, { target: { value: '' } });
      expect(screen.getAllByTestId(/^wall-tile-\d+$/)).toHaveLength(4);

      // Pin & Focus / Exit focus
      const northTile = findTileForCamera('cam-1');
      const pinBtn = within(northTile).getByRole('button', { name: /pin/i });
      fireEvent.click(pinBtn);
      const focusBtn = within(northTile).getByRole('button', { name: /focus/i });
      fireEvent.click(focusBtn);
      expect(screen.getAllByTestId(/^wall-tile-\d+$/)).toHaveLength(1);
      const focusedNorthTile = findTileForCamera('cam-1');
      const exitFocusBtn = await within(focusedNorthTile).findByRole('button', { name: /exit focus/i });
      fireEvent.click(exitFocusBtn);
      expect(screen.getAllByTestId(/^wall-tile-\d+$/)).toHaveLength(4);

      expect(postSpy).not.toHaveBeenCalled();
    });

    it('renders 4 tiles in 2×2 even under single-stream cap and disables Start when slots are exhausted vs enabled when free', async () => {
      // Case 1: configured_max_live_sessions: 1, available_live_slots: 0 -> Start disabled with capacity explanation
      const singleCapExhausted = makeCameraList(fourCameras, {
        mode: 'single_stream',
        configured_max_live_sessions: 1,
        active_live_sessions: 1,
        available_live_slots: 0,
      });
      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
        if (url.startsWith('/api/cameras')) return singleCapExhausted as never;
        if (url.endsWith('/api/live/diagnostics')) return { admission: singleCapExhausted.admission, scheduler: {}, resources: {}, sessions: [] } as never;
        throw new Error(`Unexpected GET ${url}`);
      });

      const firstRender = renderWall();
      await waitFor(() => expect(findTileForCamera('cam-2')).toBeInTheDocument());
      expect(screen.getAllByTestId(/^wall-tile-\d+$/)).toHaveLength(4);

      const southTile = findTileForCamera('cam-2');
      const disabledStart = within(southTile).getByRole('button', { name: /^Start/i });
      expect(disabledStart).toBeDisabled();
      expect(disabledStart.getAttribute('title') ?? '').toMatch(/limit|slot|capacity/i);
      expect(document.body.textContent ?? '').toMatch(/1\s*\/\s*1|single-stream|capacity/i);
      firstRender.unmount();

      // Case 2: available_live_slots: 1 -> Start on inactive enabled tile is enabled
      const idleCameras = fourCameras.map(c => ({
        ...c,
        status: 'registered' as const,
        last_session_id: null,
        diagnostics: { ...c.diagnostics, session_id: null, active_session_id: null, session_state: null },
      }));
      const singleCapAvailable = makeCameraList(idleCameras, {
        mode: 'single_stream',
        configured_max_live_sessions: 1,
        active_live_sessions: 0,
        available_live_slots: 1,
      });
      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
        if (url.startsWith('/api/cameras')) return singleCapAvailable as never;
        if (url.endsWith('/api/live/diagnostics')) return { admission: singleCapAvailable.admission, scheduler: {}, resources: {}, sessions: [] } as never;
        throw new Error(`Unexpected GET ${url}`);
      });

      renderWall();
      await waitFor(() => expect(findTileForCamera('cam-2')).toBeInTheDocument());
      const southTileReady = findTileForCamera('cam-2');
      expect(within(southTileReady).getByRole('button', { name: /^Start/i })).toBeEnabled();
    });

    it('isolates tile control errors inline on tile 1 without crashing or clearing tile 2', async () => {
      const twoStreaming = [
        makeCamera({
          id: 'cam-1',
          display_name: 'Tile Alpha',
          source_id: 'rtsp_north',
          status: 'streaming',
          last_session_id: 'sess-1',
          diagnostics: {
            ...makeCamera({ id: 'cam-1', display_name: 'Tile Alpha' }).diagnostics,
            session_id: 'sess-1',
            active_session_id: 'sess-1',
            session_state: 'streaming',
            analyzed_fps: 8.2,
            fresh: true,
          },
        }),
        makeCamera({
          id: 'cam-2',
          display_name: 'Tile Beta',
          source_id: 'rtsp_south',
          status: 'streaming',
          last_session_id: 'sess-2',
          diagnostics: {
            ...makeCamera({ id: 'cam-2', display_name: 'Tile Beta' }).diagnostics,
            session_id: 'sess-2',
            active_session_id: 'sess-2',
            session_state: 'streaming',
            analyzed_fps: 9.4,
            fresh: true,
          },
        }),
      ];

      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
        if (url.startsWith('/api/cameras')) return makeCameraList(twoStreaming) as never;
        if (url.endsWith('/api/live/diagnostics')) return { admission: makeCameraList(twoStreaming).admission, scheduler: {}, resources: {}, sessions: [] } as never;
        throw new Error(`Unexpected GET ${url}`);
      });
      vi.spyOn(apiClient, 'post').mockRejectedValue(new ApiError('Stop rejected on Tile Alpha', 'CONFLICT', 409));

      renderWall();
      await waitFor(() => expect(FakeWebSocket.instances).toHaveLength(2));

      act(() => {
        for (const ws of FakeWebSocket.instances) {
          ws.onopen?.();
          if (ws.url.includes('sess-1')) {
            ws.emit({
              ...makeSnapshot({ id: 'sess-1' }),
              type: 'snapshot',
              observation: { ...makeSnapshot().observation!, observation: 1, estimated_count: 12, captured_at: Date.now() / 1000 },
            });
          } else {
            ws.emit({
              ...makeSnapshot({ id: 'sess-2' }),
              type: 'snapshot',
              observation: { ...makeSnapshot().observation!, observation: 1, estimated_count: 27, captured_at: Date.now() / 1000 },
            });
          }
        }
      });

      const tileAlpha = await waitFor(() => findTileForCamera('cam-1'));
      const tileBeta = findTileForCamera('cam-2');
      await waitFor(() => {
        expect(within(tileAlpha).getByText('12')).toBeInTheDocument();
        expect(within(tileBeta).getByText('27')).toBeInTheDocument();
      });

      fireEvent.click(within(tileAlpha).getByRole('button', { name: /^Stop/i }));
      await waitFor(() => expect(within(tileAlpha).getByText(/Stop rejected on Tile Alpha/i)).toBeInTheDocument());

      // Pause and Reconnect failures also render inline on tileAlpha without disrupting tileBeta
      vi.spyOn(apiClient, 'post').mockRejectedValueOnce(new ApiError('Pause rejected on Tile Alpha', 'CONFLICT', 409));
      fireEvent.click(within(tileAlpha).getByRole('button', { name: /^Pause/i }));
      await waitFor(() => expect(within(tileAlpha).getByText(/Pause rejected on Tile Alpha/i)).toBeInTheDocument());

      vi.spyOn(apiClient, 'post').mockRejectedValueOnce(new ApiError('Reconnect rejected on Tile Alpha', 'CONFLICT', 409));
      fireEvent.click(within(tileAlpha).getByRole('button', { name: /^Reconnect/i }));
      await waitFor(() => expect(within(tileAlpha).getByText(/Reconnect rejected on Tile Alpha/i)).toBeInTheDocument());

      // Tile Beta remains unaffected and preserves its live observation
      expect(within(tileBeta).getByText('27')).toBeInTheDocument();
      expect(within(tileBeta).queryByRole('alert')).not.toBeInTheDocument();
    });

    it('renders em-dash and withholds bbox overlays for stale/unmonitored/paused/failed tiles while showing full telemetry on fresh tiles', async () => {
      const strokeRect = vi.fn();
      const fillRect = vi.fn();
      const drawImage = vi.fn();
      const clearRect = vi.fn();
      vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
        strokeRect,
        fillRect,
        drawImage,
        clearRect,
        measureText: () => ({ width: 24 }),
        strokeText: vi.fn(),
        fillText: vi.fn(),
        beginPath: vi.fn(),
        rect: vi.fn(),
        stroke: vi.fn(),
        save: vi.fn(),
        restore: vi.fn(),
      } as unknown as CanvasRenderingContext2D);
      vi.stubGlobal(
        'Image',
        class FakeImage {
          naturalWidth = 640;
          naturalHeight = 360;
          complete = true;
          onload: (() => void) | null = null;
          set src(_val: string) {
            queueMicrotask(() => this.onload?.());
          }
        },
      );

      const mixedCameras: ManagedCamera[] = [
        makeCamera({
          id: 'cam-fresh',
          display_name: 'Fresh Stream',
          source_id: 'rtsp_north',
          source_kind: 'rtsp',
          status: 'streaming',
          last_session_id: 'sess-fresh',
          diagnostics: {
            ...makeCamera({ id: 'cam-fresh', display_name: 'Fresh Stream' }).diagnostics,
            session_id: 'sess-fresh',
            active_session_id: 'sess-fresh',
            session_state: 'streaming',
            analyzed_fps: 8.2,
            fresh: true,
            latency_ms: 48,
            recording_enabled: true,
          },
        }),
        makeCamera({
          id: 'cam-paused',
          display_name: 'Paused Stream',
          status: 'paused',
          last_session_id: 'sess-paused',
          diagnostics: {
            ...makeCamera({ id: 'cam-paused', display_name: 'Paused Stream' }).diagnostics,
            session_id: 'sess-paused',
            active_session_id: 'sess-paused',
            session_state: 'paused',
          },
        }),
        makeCamera({
          id: 'cam-failed',
          display_name: 'Failed Stream',
          status: 'failed',
          last_error: 'Source disconnected',
          diagnostics: {
            ...makeCamera({ id: 'cam-failed', display_name: 'Failed Stream' }).diagnostics,
            session_state: 'failed',
            last_error: 'Source disconnected',
          },
        }),
        makeCamera({
          id: 'cam-unmon',
          display_name: 'Unmonitored Stream',
          source_kind: 'replay',
          source_id: 'pets09.mp4',
          status: 'unmonitored',
          last_session_id: 'sess-unmon',
          diagnostics: {
            ...makeCamera({ id: 'cam-unmon', display_name: 'Unmonitored Stream' }).diagnostics,
            session_id: 'sess-unmon',
            session_state: 'stopped',
          },
        }),
      ];

      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
        if (url.startsWith('/api/cameras')) return makeCameraList(mixedCameras) as never;
        if (url.endsWith('/api/live/diagnostics')) return { admission: makeCameraList(mixedCameras).admission, scheduler: {}, resources: {}, sessions: [] } as never;
        throw new Error(`Unexpected GET ${url}`);
      });

      renderWall();
      await waitFor(() => expect(FakeWebSocket.instances.some(ws => ws.url.includes('sess-fresh'))).toBe(true));

      const freshWs = FakeWebSocket.instances.find(ws => ws.url.includes('sess-fresh'))!;
      act(() => {
        freshWs.onopen?.();
        freshWs.emit({
          ...makeSnapshot({ id: 'sess-fresh', state: 'streaming' }),
          type: 'snapshot',
          observation: {
            ...makeSnapshot().observation!,
            observation: 2,
            captured_at: Date.now() / 1000,
            fresh: true,
            valid: true,
            estimated_count: 14,
            active_tracks: 9,
            latency_ms: 48,
            indicators: [
              { name: 'High Local Occupancy', state: 'HIGH', explanation: 'Threshold exceeded.' },
            ],
            tracks: [{ track_id: 7, x: 20, y: 30, w: 40, h: 90, conf: 0.92 }],
          },
        });
      });

      const freshTile = await waitFor(() => findTileForCamera('cam-fresh'));
      await waitFor(() => {
        expect(within(freshTile).getByText('14')).toBeInTheDocument();
        expect(within(freshTile).getByText('9')).toBeInTheDocument();
      });
      expect(within(freshTile).getByText(/8\.2\s*FPS\s*\/\s*25\s*FPS/i)).toBeInTheDocument();
      expect(within(freshTile).getByText(/HIGH \(Experimental\)/i)).toBeInTheDocument();
      expect(within(freshTile).getByText(/48\s*ms/i)).toBeInTheDocument();
      expect(within(freshTile).getByText(/Recording on/i)).toBeInTheDocument();

      // Verify bounding-box overlay was drawn for fresh streaming tile
      await waitFor(() => expect(strokeRect).toHaveBeenCalled());
      const callsAfterFresh = strokeRect.mock.calls.length;

      // Verify paused, failed, and unmonitored tiles show '—' for count & tracks (never '0')
      for (const camId of ['cam-paused', 'cam-failed', 'cam-unmon']) {
        const tile = findTileForCamera(camId);
        expect(within(tile).getAllByText('—').length).toBeGreaterThanOrEqual(2);
        expect(within(tile).queryByText('0')).not.toBeInTheDocument();
      }

      // Send stale heartbeat on Fresh Stream -> must degrade to '—' and withhold bbox overlays
      act(() => {
        freshWs.emit({ type: 'heartbeat', state: 'streaming', fresh: false });
      });
      await waitFor(() => {
        expect(within(freshTile).queryByText('14')).not.toBeInTheDocument();
        expect(within(freshTile).getAllByText('—').length).toBeGreaterThanOrEqual(2);
      });
      expect(strokeRect.mock.calls.length).toBe(callsAfterFresh);

      // Direct WallTileCanvas render with fresh={false} also withholds bbox strokeRect even when tracks exist
      const directCallsBefore = strokeRect.mock.calls.length;
      render(
        <WallTileCanvas
          snapshot={makeSnapshot()}
          fresh={false}
          showBoxes
          showLabels
          cameraName="Direct Stale"
          status="stale"
          sessionState="streaming"
        />,
      );
      await waitFor(() => expect(fillRect).toHaveBeenCalled());
      expect(strokeRect.mock.calls.length).toBe(directCallsBefore);
    });

    it('preserves /monitoring?source=<kind>&session=<id> and /cameras links, and enforces viewer RBAC', async () => {
      const cameras = [
        makeCamera({
          id: 'cam-rtsp',
          display_name: 'Lobby RTSP',
          source_id: 'rtsp_north',
          source_kind: 'rtsp',
          status: 'streaming',
          last_session_id: 'sess-rtsp-1',
          diagnostics: {
            ...makeCamera({ id: 'cam-rtsp', display_name: 'Lobby RTSP' }).diagnostics,
            session_id: 'sess-rtsp-1',
            active_session_id: 'sess-rtsp-1',
            session_state: 'streaming',
            fresh: true,
          },
        }),
        makeCamera({
          id: 'cam-rep',
          display_name: 'Archive Replay',
          source_id: 'pets09.mp4',
          source_kind: 'replay',
          status: 'unmonitored',
          last_session_id: 'sess-rep-2',
          diagnostics: {
            ...makeCamera({ id: 'cam-rep', display_name: 'Archive Replay' }).diagnostics,
            session_id: 'sess-rep-2',
            session_state: 'stopped',
          },
        }),
      ];

      const getSpy = vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) return makeAccount('viewer') as never;
        if (url.startsWith('/api/cameras')) return makeCameraList(cameras, null) as never;
        throw new Error(`Unexpected GET ${url}`);
      });

      renderWall();
      await waitFor(() => expect(screen.getAllByTestId(/^wall-tile-\d+$/)).toHaveLength(4));

      // Viewer never requests /api/live/diagnostics
      expect(getSpy.mock.calls.some(([url]) => String(url).includes('/api/live/diagnostics'))).toBe(false);

      // Viewer sees read-only notice and cannot trigger tile session controls
      expect(screen.getByText(/read-only|viewer/i)).toBeInTheDocument();
      for (const btn of screen.queryAllByRole('button', { name: /^(Start|Stop|Pause|Resume|Reconnect)$/i })) {
        expect(btn).toBeDisabled();
      }

      // Navigation links to /cameras and /monitoring?source=<kind>&session=<id>
      const links = screen.getAllByRole('link');
      expect(links.some(a => a.getAttribute('href') === '/cameras')).toBe(true);
      const monitoringLinks = links
        .map(a => a.getAttribute('href') ?? '')
        .filter(href => href.startsWith('/monitoring?'));
      expect(monitoringLinks.some(href => /source=(rtsp|camera)/.test(href) && href.includes('session=sess-rtsp-1'))).toBe(true);
      expect(monitoringLinks.some(href => href.includes('source=replay') && href.includes('session=sess-rep-2'))).toBe(true);
    });
  });

  describe('ProductOverview command-center summaries', () => {
    it('fetches loadCameras, loadLiveSessions, and /api/live/sessions/{id} for real fresh count and multi-stream admission', async () => {
      const cam1 = makeCamera({
        id: 'cam-1',
        display_name: 'Main Gate',
        status: 'streaming',
        last_session_id: 'sess-live-1',
        diagnostics: {
          ...makeCamera({ id: 'cam-1', display_name: 'Main Gate' }).diagnostics,
          session_id: 'sess-live-1',
          active_session_id: 'sess-live-1',
          session_state: 'streaming',
          fresh: true,
        },
      });
      const listPayload = makeCameraList([cam1], {
        mode: 'experimental_two_stream',
        configured_max_live_sessions: 2,
        active_live_sessions: 1,
        available_live_slots: 1,
      });

      const getSpy = vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
        if (url.startsWith('/api/cameras')) return listPayload as never;
        if (url === '/api/live/sessions') {
          return [makeSnapshot({ id: 'sess-live-1', state: 'streaming', observation: null })] as never;
        }
        if (url === '/api/live/sessions/sess-live-1') {
          return makeSnapshot({
            id: 'sess-live-1',
            state: 'streaming',
            observation: {
              ...makeSnapshot().observation!,
              estimated_count: 19,
              fresh: true,
              valid: true,
            },
          }) as never;
        }
        if (url === '/jobs') return [] as never;
        if (url.startsWith('/api/operations/incidents')) return [] as never;
        throw new Error(`Unexpected GET ${url}`);
      });

      renderOverview();

      await waitFor(() => expect(getSpy).toHaveBeenCalledWith('/api/live/sessions/sess-live-1', expect.anything()));
      expect(getSpy).toHaveBeenCalledWith('/api/cameras', expect.anything());
      expect(getSpy).toHaveBeenCalledWith('/api/live/sessions', expect.anything());

      const countCard = screen.getByText('Current count').closest('.metric-card') as HTMLElement;
      expect(within(countCard).getByText('19')).toBeInTheDocument();

      expect(document.body.textContent ?? '').toMatch(/1\s*\/\s*2.*experimental/i);
      expect(document.body.textContent ?? '').not.toMatch(/Single live stream/i);

      const hrefs = screen.getAllByRole('link').map(a => a.getAttribute('href'));
      expect(hrefs).toContain('/wall');
      expect(hrefs).toContain('/cameras');
    });

    it('renders em-dash (never 0) for Current count when stale/unmonitored/error, shows safe default admission, and tolerates viewer admission null', async () => {
      // 1. Stale active session -> Current count is '—' (never '0')
      const staleCam = makeCamera({
        id: 'cam-stale',
        display_name: 'Stale Gate',
        status: 'stale',
        last_session_id: 'sess-stale-1',
      });
      const staleList = makeCameraList([staleCam], {
        mode: 'single_stream',
        configured_max_live_sessions: 1,
        active_live_sessions: 1,
        available_live_slots: 0,
      });

      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
        if (url.startsWith('/api/cameras')) return staleList as never;
        if (url === '/api/live/sessions') {
          return [makeSnapshot({ id: 'sess-stale-1', state: 'streaming', observation: null })] as never;
        }
        if (url === '/api/live/sessions/sess-stale-1') {
          return makeSnapshot({
            id: 'sess-stale-1',
            state: 'streaming',
            observation: {
              ...makeSnapshot().observation!,
              estimated_count: 0,
              fresh: false,
            },
          }) as never;
        }
        if (url === '/jobs') return [] as never;
        if (url.startsWith('/api/operations/incidents')) return [] as never;
        throw new Error(`Unexpected GET ${url}`);
      });

      const first = renderOverview();
      await waitFor(() => {
        const staleCard = screen.getByText('Current count').closest('.metric-card') as HTMLElement;
        expect(within(staleCard).getByText('—')).toBeInTheDocument();
        expect(within(staleCard).queryByText('0')).not.toBeInTheDocument();
      });
      first.unmount();

      // 2. Idle single-stream -> 0/1 safe default admission and '—' count
      const idleCam = makeCamera({
        id: 'cam-idle',
        display_name: 'Idle Gate',
        status: 'unmonitored',
      });
      const safeDefaultList = makeCameraList([idleCam], {
        mode: 'single_stream',
        configured_max_live_sessions: 1,
        active_live_sessions: 0,
        available_live_slots: 1,
      });
      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
        if (url.startsWith('/api/cameras')) return safeDefaultList as never;
        if (url === '/api/live/sessions') return [] as never;
        if (url === '/jobs') return [] as never;
        if (url.startsWith('/api/operations/incidents')) return [] as never;
        throw new Error(`Unexpected GET ${url}`);
      });

      const second = renderOverview();
      await waitFor(() => expect(document.body.textContent ?? '').toMatch(/0\s*\/\s*1.*safe default/i));
      const idleCard = screen.getByText('Current count').closest('.metric-card') as HTMLElement;
      expect(within(idleCard).getByText('—')).toBeInTheDocument();
      expect(within(idleCard).queryByText('0')).not.toBeInTheDocument();
      second.unmount();

      // 3. Viewer role with admission: null and session detail error -> renders cleanly with '—'
      const viewerList = makeCameraList([], null);
      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) return makeAccount('viewer') as never;
        if (url.startsWith('/api/cameras')) return viewerList as never;
        if (url === '/api/live/sessions') {
          return [makeSnapshot({ id: 'sess-err', state: 'streaming', observation: null })] as never;
        }
        if (url === '/api/live/sessions/sess-err') {
          throw new ApiError('Session unavailable', 'NOT_FOUND', 404);
        }
        if (url === '/jobs') return [] as never;
        if (url.startsWith('/api/operations/incidents')) return [] as never;
        throw new Error(`Unexpected GET ${url}`);
      });

      renderOverview();
      await waitFor(() => {
        const card = screen.getByText('Current count').closest('.metric-card') as HTMLElement;
        expect(within(card).getByText('—')).toBeInTheDocument();
        expect(within(card).queryByText('0')).not.toBeInTheDocument();
      });
      const hrefs = screen.getAllByRole('link').map(a => a.getAttribute('href'));
      expect(hrefs).toContain('/wall');
      expect(hrefs).toContain('/cameras');
    });

    it('normalizes webcam drill-down links to local live monitoring rather than upload inference', async () => {
      const webcamCam = makeCamera({
        id: 'cam-webcam',
        display_name: 'USB Desk Cam',
        source_id: 'webcam_0',
        source_kind: 'webcam',
        status: 'streaming',
        last_session_id: 'sess-webcam-1',
        diagnostics: {
          ...makeCamera({ id: 'cam-webcam', display_name: 'USB Desk Cam' }).diagnostics,
          session_id: 'sess-webcam-1',
          active_session_id: 'sess-webcam-1',
          session_state: 'streaming',
          fresh: true,
        },
      });
      const list = makeCameraList([webcamCam]);
      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
        if (url.startsWith('/api/cameras')) return list as never;
        if (url.endsWith('/api/live/diagnostics')) return { admission: list.admission, scheduler: {}, resources: {}, sessions: [] } as never;
        throw new Error(`Unexpected GET ${url}`);
      });

      const wallView = renderWall();
      await waitFor(() => expect(findTileForCamera('cam-webcam')).toBeInTheDocument());
      const tile = findTileForCamera('cam-webcam');
      const liveLink = within(tile).getByRole('link', { name: /live & 3d workspace/i });
      expect(liveLink.getAttribute('href')).toBe('/monitoring?source=local&session=sess-webcam-1');
      wallView.unmount();

      window.sessionStorage.setItem('crowddna-responsible-use:op-a', 'yes');
      render(
        <MemoryRouter initialEntries={['/monitoring?source=webcam&session=sess-webcam-1']}>
          <ThemeProvider>
            <AuthProvider>
              <Monitoring />
            </AuthProvider>
          </ThemeProvider>
        </MemoryRouter>,
      );
      await waitFor(() => {
        const picker = screen.getByLabelText(/source type/i) as HTMLSelectElement;
        expect(picker.value).toBe('local');
      });
    });
  });
});
