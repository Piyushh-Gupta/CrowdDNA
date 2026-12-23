import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter, useNavigate } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient, ApiError } from '../src/api/client';
import type { CombinedDiagnosticReport, JobResponse } from '../src/api/types';
import { SignInGate } from '../src/features/auth/SignInGate';
import { AnalyticsPage } from '../src/features/analytics/pages';
import type { CameraListResponse, EnrolledSourceInfo, ManagedCamera } from '../src/features/cameras/api';
import { CameraDrawer } from '../src/features/cameras/components/CameraDrawer';
import DashboardPage from '../src/features/dashboard/pages';
import type { LiveSnapshot } from '../src/features/live/api';
import LiveMonitorPage from '../src/features/live/pages';
import { ObservationStage, type Observation } from '../src/features/product/ObservationStage';
import { PassageWorkspace } from '../src/features/product/PassageWorkspace';
import { ProductOverview } from '../src/features/product/Product';
import type { OperationalTelemetry } from '../src/features/product/operationalArchive';
import type { PassageGateConfig, PassageReport } from '../src/features/product/passageAnalytics';
import { CameraWallTile } from '../src/features/wall/components/CameraWallTile';
import { AuthProvider, type Account } from '../src/providers/AuthProvider';
import { ThemeProvider } from '../src/providers/ThemeProvider';

class FakeWebSocket {
  static instances: FakeWebSocket[] = [];
  readonly url: string;
  readyState = 1;
  onopen: (() => void) | null = null;
  onmessage: ((event: MessageEvent<string>) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  close = vi.fn(() => {
    this.readyState = 3;
  });

  constructor(url: string | URL) {
    this.url = String(url);
    FakeWebSocket.instances.push(this);
  }

  emit(value: unknown) {
    this.onmessage?.(new MessageEvent('message', { data: JSON.stringify(value) }));
  }

  triggerClose(code = 1006, reason = '') {
    this.readyState = 3;
    this.onclose?.(new CloseEvent('close', { code, reason, wasClean: code === 1000 }));
  }
}

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (reason?: unknown) => void;
}

function createDeferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function mockCanvasAndImage() {
  const clearRect = vi.fn();
  const drawImage = vi.fn();
  const fillRect = vi.fn();
  const strokeRect = vi.fn();
  const beginPath = vi.fn();
  const moveTo = vi.fn();
  const lineTo = vi.fn();
  const closePath = vi.fn();
  const fill = vi.fn();
  const stroke = vi.fn();

  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
    clearRect,
    drawImage,
    fillRect,
    strokeRect,
    strokeText: vi.fn(),
    fillText: vi.fn(),
    measureText: () => ({ width: 24 }),
    beginPath,
    moveTo,
    lineTo,
    closePath,
    fill,
    stroke,
    save: vi.fn(),
    restore: vi.fn(),
    rect: vi.fn(),
    createRadialGradient: () => ({ addColorStop: vi.fn() }),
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

  return { clearRect, drawImage, fillRect, strokeRect };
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
      indicators: [],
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
    scheduler: null,
    resources: null,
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

function makeReport(artifactId: string, summaryText: string, meanCount: number, peakCount: number): CombinedDiagnosticReport {
  return {
    artifact_id: artifactId,
    source_type: artifactId.startsWith('sess') ? 'live_recording' : 'offline_job',
    generated_at: '2026-12-21T10:00:00Z',
    source_metadata: {},
    analysis_configuration: {},
    executive_summary: summaryText,
    quantitative_findings: {
      analyzed_frames: 10,
      expected_duration_s: 5,
      observed_span_s: 5,
      sampling_gaps: 0,
      insufficient_frames: 0,
      empty_frames: 0,
      counting_mode: 'discrete_tracking',
      calibration_mode: 'IMAGE_PROXY',
      mean_selected_headcount: meanCount,
      peak_selected_headcount: peakCount,
      peak_selected_frame: 1,
      peak_selected_s: 1.0,
      cumulative_unique_identities: peakCount,
      note_occupancy_vs_unique: 'Simultaneous occupancy vs cumulative unique track IDs.',
    },
    chronological_narrative: [],
    significant_intervals: [],
    spatial_findings: {
      available: false,
      grid_rows: 2,
      grid_cols: 2,
      coordinate_regime: 'IMAGE_PROXY',
      cells: [],
      hotspots: [],
      dominant_flow_description: 'Uniform flow.',
      region_summaries: [],
      virtual_lines: [],
      findings: [],
      limitations: [],
    },
    chart_insights: [],
    selected_evidence_frames: [],
    possible_explanations: [],
    investigation_recommendations: [],
    reliability_and_limitations: [],
    epistemic_notice: 'Image-space proxy metrics.',
  };
}

function makeCompletedJob(jobId: string, peakCount: number, filename: string): JobResponse {
  return {
    job_id: jobId,
    status: 'completed',
    source_filename: filename,
    counting_mode: 'discrete_tracking',
    created_at: '2026-12-21T10:00:00Z',
    started_at: '2026-12-21T10:00:01Z',
    completed_at: '2026-12-21T10:00:05Z',
    result: {
      output_video_path: `/outputs/${jobId}.mp4`,
      peak_count: peakCount,
      metadata: {
        fps: 25,
        width: 640,
        height: 360,
        frame_count: 50,
        duration_seconds: 2.0,
        sample_rate: 1,
      },
      timeline: [
        {
          frame_index: 0,
          status: 'AVAILABLE',
          pedestrian_count: peakCount,
          active_tracks: peakCount,
          density_assisted_count: peakCount,
          predictions: [{ region_id: 1, label: 'Safe', confidence: 0.95 }],
        },
        {
          frame_index: 1,
          status: 'AVAILABLE',
          pedestrian_count: peakCount,
          active_tracks: peakCount,
          density_assisted_count: peakCount,
          predictions: [{ region_id: 1, label: 'Safe', confidence: 0.95 }],
        },
      ],
    },
  };
}

function makePassageReport(overrides?: Partial<PassageReport>): PassageReport {
  return {
    summary: {
      revision: 1,
      gate_revision: 1,
      evaluation_mode: 'live_incremental',
      clock: 'session',
      gate_mode: 'configured',
      configured_roles: ['entry', 'exit'],
      complete_trip_evidence: 'available',
      media_seek_supported: false,
      mean_occupancy: 4,
      peak_occupancy: 6,
      peak_occupancy_time_s: 1.0,
      peak_occupancy_media_us: null,
      total_midpoint_passages: 2,
      peak_passage_time_s: 1.0,
      peak_passage_media_us: null,
      peak_passage_count: 2,
      passage_rate_per_min: 12,
      complete_trips: 1,
      partial_trips: 0,
      ambiguous_trips: 0,
      unavailable_trips: 0,
      forward_passages: 2,
      reverse_passages: 0,
      directional_balance: 1,
      observed_duration_s: 10,
      analyzed_observations: 10,
      valid_observations: 10,
      valid_coverage_pct: 100,
    },
    gates: { revision: 1, gate_revision: 1, entry_ids: ['line-1'], midpoint_ids: [], exit_ids: ['line-2'] },
    zones: [{ id: 'zone-1', name: 'Concourse Zone', role: null, occupancy: 4, peak_occupancy: 6, peak_time_s: 1, entries: 2, exits: 1, person_seconds: 12 }],
    lines: [
      { id: 'line-1', name: 'North Line', role: 'entry', forward: 2, reverse: 0, total: 2 },
      { id: 'line-2', name: 'South Line', role: 'exit', forward: 1, reverse: 0, total: 1 },
    ],
    series: [
      { ordinal: 1, epoch: 0, seconds: 0, media_us: null, valid: true, contiguous: true, occupancy: 3, midpoint_passages: 1, cumulative_passages: 1, a_to_b: 1, b_to_a: 0, zone_occupancy: {} },
    ],
    tracks: [
      {
        trip_id: 'trip-1',
        track_id: 42,
        epoch: 0,
        segment_index: 0,
        trip_status: 'complete',
        trip_direction: 'forward',
        direction: 'A → B',
        entry_time_s: 0.2,
        midpoint_time_s: null,
        exit_time_s: 1.5,
        first_time_s: 0.2,
        last_time_s: 1.5,
        duration_s: 1.3,
        first_media_us: null,
        last_media_us: null,
        peak_media_us: null,
        observed_samples: 5,
        gap_interrupted: false,
        zones_visited: ['Concourse Zone'],
        zone_ids_visited: ['zone-1'],
        gates_crossed: ['North Line', 'South Line'],
      },
    ],
    truncated: false,
    ...overrides,
  };
}

describe('M9.9 Final Closure Regressions', () => {
  beforeEach(() => {
    FakeWebSocket.instances = [];
    vi.stubGlobal('WebSocket', FakeWebSocket);
  });

  afterEach(() => {
    document.documentElement.removeAttribute('data-theme');
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  describe('Command Center (ProductOverview)', () => {
    it('never sums counts across two fresh active streams; renders Per-camera with camera-scoped counts and not summed', async () => {
      const nowSec = Date.now() / 1000;
      const camNorth = makeCamera({
        id: 'cam-north',
        display_name: 'North Gate',
        source_id: 'rtsp_north',
        status: 'streaming',
        last_session_id: 'sess-north',
        diagnostics: {
          ...makeCamera({ id: 'cam-north', display_name: 'North Gate' }).diagnostics,
          session_id: 'sess-north',
          active_session_id: 'sess-north',
          session_state: 'streaming',
          fresh: true,
        },
      });
      const camSouth = makeCamera({
        id: 'cam-south',
        display_name: 'South Gate',
        source_id: 'rtsp_south',
        status: 'streaming',
        last_session_id: 'sess-south',
        diagnostics: {
          ...makeCamera({ id: 'cam-south', display_name: 'South Gate' }).diagnostics,
          session_id: 'sess-south',
          active_session_id: 'sess-south',
          session_state: 'streaming',
          fresh: true,
        },
      });

      const listPayload = makeCameraList([camNorth, camSouth], {
        mode: 'experimental_two_stream',
        configured_max_live_sessions: 2,
        active_live_sessions: 2,
        available_live_slots: 0,
      });

      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
        if (url.startsWith('/api/cameras')) return listPayload as never;
        if (url === '/api/live/sessions') {
          return [
            makeSnapshot({ id: 'sess-north', source: { id: 'rtsp_north', kind: 'rtsp' }, state: 'streaming', observation: null }),
            makeSnapshot({ id: 'sess-south', source: { id: 'rtsp_south', kind: 'rtsp' }, state: 'streaming', observation: null }),
          ] as never;
        }
        if (url === '/api/live/sessions/sess-north') {
          return makeSnapshot({
            id: 'sess-north',
            source: { id: 'rtsp_north', kind: 'rtsp' },
            state: 'streaming',
            observation: { ...makeSnapshot().observation!, estimated_count: 14, captured_at: nowSec, fresh: true, valid: true },
          }) as never;
        }
        if (url === '/api/live/sessions/sess-south') {
          return makeSnapshot({
            id: 'sess-south',
            source: { id: 'rtsp_south', kind: 'rtsp' },
            state: 'streaming',
            observation: { ...makeSnapshot().observation!, estimated_count: 9, captured_at: nowSec, fresh: true, valid: true },
          }) as never;
        }
        if (url === '/jobs') return [] as never;
        if (url.startsWith('/api/operations/incidents')) return [] as never;
        throw new Error(`Unexpected GET ${url}`);
      });

      render(
        <ThemeProvider>
          <AuthProvider>
            <MemoryRouter>
              <ProductOverview />
            </MemoryRouter>
          </AuthProvider>
        </ThemeProvider>,
      );

      await waitFor(() => {
        const countCard = screen.getByText('Current count').closest('.metric-card') as HTMLElement;
        expect(within(countCard).getByText('Per-camera')).toBeInTheDocument();
      });

      const countCard = screen.getByText('Current count').closest('.metric-card') as HTMLElement;
      expect(countCard.textContent ?? '').not.toMatch(/\b23\b/);
      expect(document.body.textContent ?? '').not.toMatch(/\b23\b/);
      expect(countCard.textContent ?? '').toMatch(/\b14\b/);
      expect(countCard.textContent ?? '').toMatch(/\b9\b/);
      expect(countCard.textContent ?? '').toMatch(/not summed/i);
    });

    it('expires a single fresh active stream cleanly to em-dash when stale_after_s elapses, refreshes via bounded polling, and aborts pending fetches on unmount', async () => {
      vi.useFakeTimers();
      vi.setSystemTime(new Date('2026-12-21T12:00:00Z'));

      const cam1 = makeCamera({
        id: 'cam-1',
        display_name: 'Main Gate',
        status: 'streaming',
        last_session_id: 'sess-1',
        diagnostics: {
          ...makeCamera({ id: 'cam-1', display_name: 'Main Gate' }).diagnostics,
          session_id: 'sess-1',
          active_session_id: 'sess-1',
          session_state: 'streaming',
          fresh: true,
        },
      });
      const listPayload = makeCameraList([cam1], {
        mode: 'single_stream',
        configured_max_live_sessions: 1,
        active_live_sessions: 1,
        available_live_slots: 0,
      });

      let currentServerCount = 14;
      let currentCapturedAt = Date.now() / 1000;

      const getSpy = vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
        if (url.startsWith('/api/cameras')) return listPayload as never;
        if (url === '/api/live/sessions') {
          return [makeSnapshot({ id: 'sess-1', state: 'streaming', observation: null })] as never;
        }
        if (url === '/api/live/sessions/sess-1') {
          return makeSnapshot({
            id: 'sess-1',
            state: 'streaming',
            config: { counting_mode: 'discrete_tracking', stale_after_s: 1.0, interval: 3 },
            observation: {
              ...makeSnapshot().observation!,
              estimated_count: currentServerCount,
              captured_at: currentCapturedAt,
              fresh: true,
              valid: true,
            },
          }) as never;
        }
        if (url === '/jobs') return [] as never;
        if (url.startsWith('/api/operations/incidents')) return [] as never;
        throw new Error(`Unexpected GET ${url}`);
      });

      const first = render(
        <ThemeProvider>
          <AuthProvider>
            <MemoryRouter>
              <ProductOverview />
            </MemoryRouter>
          </AuthProvider>
        </ThemeProvider>,
      );

      await act(async () => {
        await vi.advanceTimersByTimeAsync(50);
      });

      const countCard = screen.getByText('Current count').closest('.metric-card') as HTMLElement;
      expect(within(countCard).getByText('14')).toBeInTheDocument();

      // Advance past stale_after_s = 1.0s without updating currentCapturedAt -> must expire to '—'
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1500);
      });

      expect(within(countCard).getByText('—')).toBeInTheDocument();
      expect(within(countCard).queryByText('14')).not.toBeInTheDocument();

      // Update server snapshot to fresh count 21 and advance bounded refresh window
      currentServerCount = 21;
      currentCapturedAt = Date.now() / 1000;
      const callsBeforeRefresh = getSpy.mock.calls.length;

      for (let step = 0; step < 30; step += 1) {
        await act(async () => {
          await vi.advanceTimersByTimeAsync(1000);
        });
        currentCapturedAt = Date.now() / 1000;
        if (within(countCard).queryByText('21')) break;
      }

      expect(getSpy.mock.calls.length).toBeGreaterThan(callsBeforeRefresh);
      expect(within(countCard).getByText('21')).toBeInTheDocument();
      first.unmount();

      // Verify pending fetch abort and zero timer leaks after unmount
      const pendingSignals: AbortSignal[] = [];
      const pendingSessions = createDeferred<LiveSnapshot[]>();
      const unmountSpy = vi.spyOn(apiClient, 'get').mockImplementation((url, signal) => {
        if (url.endsWith('/api/auth/session')) return Promise.resolve(makeAccount('operator')) as never;
        if (url === '/api/live/sessions') {
          if (signal) pendingSignals.push(signal);
          return pendingSessions.promise as never;
        }
        if (url.startsWith('/api/cameras')) return Promise.resolve(listPayload) as never;
        if (url === '/jobs') return Promise.resolve([]) as never;
        if (url.startsWith('/api/operations/incidents')) return Promise.resolve([]) as never;
        throw new Error(`Unexpected GET ${url}`);
      });

      const second = render(
        <ThemeProvider>
          <AuthProvider>
            <MemoryRouter>
              <ProductOverview />
            </MemoryRouter>
          </AuthProvider>
        </ThemeProvider>,
      );

      await act(async () => {
        await vi.advanceTimersByTimeAsync(50);
      });

      expect(pendingSignals.length).toBeGreaterThan(0);
      expect(pendingSignals.every(sig => !sig.aborted)).toBe(true);

      second.unmount();
      expect(pendingSignals.every(sig => sig.aborted)).toBe(true);

      const callsAtUnmount = unmountSpy.mock.calls.length;
      await act(async () => {
        await vi.advanceTimersByTimeAsync(60_000);
      });
      expect(unmountSpy.mock.calls.length).toBe(callsAtUnmount);
    });

    it('pauses scheduled polling when document.visibilityState is hidden and resumes bounded refresh when visible', async () => {
      vi.useFakeTimers();
      vi.setSystemTime(new Date('2026-12-21T12:00:00Z'));

      let visibilityState: DocumentVisibilityState = 'visible';
      const originalDescriptor = Object.getOwnPropertyDescriptor(document, 'visibilityState');
      Object.defineProperty(document, 'visibilityState', {
        configurable: true,
        get: () => visibilityState,
      });

      try {
        const cam1 = makeCamera({
          id: 'cam-1',
          display_name: 'Main Gate',
          status: 'streaming',
          last_session_id: 'sess-1',
          diagnostics: {
            ...makeCamera({ id: 'cam-1', display_name: 'Main Gate' }).diagnostics,
            session_id: 'sess-1',
            active_session_id: 'sess-1',
            session_state: 'streaming',
            fresh: true,
          },
        });
        const listPayload = makeCameraList([cam1], {
          mode: 'single_stream',
          configured_max_live_sessions: 1,
          active_live_sessions: 1,
          available_live_slots: 0,
        });

        let serverCount = 14;
        const getSpy = vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
          if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
          if (url.startsWith('/api/cameras')) return listPayload as never;
          if (url === '/api/live/sessions') {
            return [makeSnapshot({ id: 'sess-1', state: 'streaming', observation: null })] as never;
          }
          if (url === '/api/live/sessions/sess-1') {
            return makeSnapshot({
              id: 'sess-1',
              state: 'streaming',
              config: { counting_mode: 'discrete_tracking', stale_after_s: 10.0, interval: 3 },
              observation: {
                ...makeSnapshot().observation!,
                estimated_count: serverCount,
                captured_at: Date.now() / 1000,
                fresh: true,
                valid: true,
              },
            }) as never;
          }
          if (url === '/jobs') return [] as never;
          if (url.startsWith('/api/operations/incidents')) return [] as never;
          throw new Error(`Unexpected GET ${url}`);
        });

        render(
          <ThemeProvider>
            <AuthProvider>
              <MemoryRouter>
                <ProductOverview />
              </MemoryRouter>
            </AuthProvider>
          </ThemeProvider>,
        );

        await act(async () => {
          await vi.advanceTimersByTimeAsync(50);
        });

        const countCard = screen.getByText('Current count').closest('.metric-card') as HTMLElement;
        expect(within(countCard).getByText('14')).toBeInTheDocument();

        // Confirm bounded polling runs while visible (5000ms cadence)
        const callsAfterMount = getSpy.mock.calls.length;
        serverCount = 19;
        await act(async () => {
          await vi.advanceTimersByTimeAsync(5100);
        });
        expect(getSpy.mock.calls.length).toBeGreaterThan(callsAfterMount);
        expect(within(countCard).getByText('19')).toBeInTheDocument();

        // Switch tab to hidden -> polling must pause completely
        visibilityState = 'hidden';
        await act(async () => {
          document.dispatchEvent(new Event('visibilitychange'));
          await Promise.resolve();
        });

        const callsWhileHiddenStart = getSpy.mock.calls.length;
        serverCount = 33;
        await act(async () => {
          await vi.advanceTimersByTimeAsync(25_000);
        });
        expect(getSpy.mock.calls.length).toBe(callsWhileHiddenStart);
        expect(within(countCard).queryByText('33')).not.toBeInTheDocument();

        // Switch tab back to visible -> immediate refresh and resumed bounded 5s cadence
        visibilityState = 'visible';
        await act(async () => {
          document.dispatchEvent(new Event('visibilitychange'));
          await vi.advanceTimersByTimeAsync(50);
        });
        expect(getSpy.mock.calls.length).toBeGreaterThan(callsWhileHiddenStart);
        expect(within(countCard).getByText('33')).toBeInTheDocument();

        const callsAfterResume = getSpy.mock.calls.length;
        serverCount = 44;
        await act(async () => {
          await vi.advanceTimersByTimeAsync(5100);
        });
        expect(getSpy.mock.calls.length).toBeGreaterThan(callsAfterResume);
        expect(within(countCard).getByText('44')).toBeInTheDocument();
      } finally {
        if (originalDescriptor) {
          Object.defineProperty(document, 'visibilityState', originalDescriptor);
        } else {
          delete (document as unknown as Record<string, unknown>).visibilityState;
        }
      }
    });
  });

  describe('Rapid session-switching isolation', () => {
    it('LiveMonitorPage closes stale WS sockets, drops late WS messages, clears frames/observations/reports/archiveTime synchronously, and rejects stale GET/POST responses', async () => {
      if (typeof globalThis.ResizeObserver === 'undefined') {
        vi.stubGlobal(
          'ResizeObserver',
          class FakeResizeObserver {
            observe() {}
            unobserve() {}
            disconnect() {}
          },
        );
      }
      vi.stubGlobal(
        'fetch',
        vi.fn().mockResolvedValue(new Response(JSON.stringify({}), { status: 404, headers: { 'Content-Type': 'application/json' } })),
      );
      const sessBGet = createDeferred<LiveSnapshot>();
      const sessBChart = createDeferred<{ observations: LiveSnapshot['observation'][] }>();
      const sessBReport = createDeferred<CombinedDiagnosticReport>();
      const postControlDefer = createDeferred<LiveSnapshot>();
      let sessBSignal: AbortSignal | undefined;

      const sessASnap = makeSnapshot({
        id: 'sess-A',
        state: 'streaming',
        source: { id: 'cam_a', kind: 'rtsp' },
        observation: null,
      });
      const sessCSnap = makeSnapshot({
        id: 'sess-C',
        state: 'completed',
        source: { id: 'cam_c.mp4', kind: 'replay' },
        observation: null,
        recording: { enabled: true, exports_ready: true, dropped: 0 },
      });
      const sessDSnap = makeSnapshot({
        id: 'sess-D',
        state: 'streaming',
        source: { id: 'cam_d', kind: 'rtsp' },
        observation: null,
      });

      vi.spyOn(apiClient, 'get').mockImplementation(async (url, signal) => {
        if (url === '/api/live/sources') return [{ id: 'cam_a', kind: 'rtsp' }, { id: 'cam_c.mp4', kind: 'replay' }] as never;
        if (url === '/api/live/sessions') return [sessASnap] as never;
        if (url === '/api/live/diagnostics') return { admission: makeCameraList([]).admission, scheduler: {}, resources: {}, sessions: [] } as never;

        if (url === '/api/live/sessions/sess-B') {
          sessBSignal = signal;
          return sessBGet.promise as never;
        }
        if (url === '/api/live/sessions/sess-B/chart') return sessBChart.promise as never;
        if (url === '/api/live/sessions/sess-B/report') return sessBReport.promise as never;

        if (url === '/api/live/sessions/sess-C') return sessCSnap as never;
        if (url === '/api/live/sessions/sess-C/chart') {
          return {
            observations: [{ ...makeSnapshot().observation!, observation: 1, timestamp_s: 1.0, estimated_count: 15, fresh: true }],
          } as never;
        }
        if (url === '/api/live/sessions/sess-C/report') {
          return makeReport('sess-C', 'Report summary for sess-C', 15, 15) as never;
        }
        if (url === '/api/operations/live/sess-C/telemetry') return {} as never;
        if (url.startsWith('/api/operations/live/sess-C?history=true')) return { revisions: [], gate_revisions: [], incidents: [] } as never;
        if (url.startsWith('/api/operations/live/sess-C/passage')) return makePassageReport({ series: [
          { ordinal: 1, epoch: 0, seconds: 0, media_us: 0, valid: true, contiguous: true, occupancy: 3, midpoint_passages: 0, cumulative_passages: 0, a_to_b: 0, b_to_a: 0, zone_occupancy: {} },
          { ordinal: 2, epoch: 0, seconds: 12.5, media_us: 12_500_000, valid: true, contiguous: true, occupancy: 99, midpoint_passages: 0, cumulative_passages: 0, a_to_b: 0, b_to_a: 0, zone_occupancy: {} },
        ] }) as never;

        if (url === '/api/live/sessions/sess-D') return sessDSnap as never;
        if (url === '/api/live/sessions/sess-D/chart') return { observations: [] } as never;
        if (url === '/api/live/sessions/sess-D/report') return makeReport('sess-D', 'Report summary for sess-D', 31, 31) as never;
        if (url === '/api/operations/live/sess-D/telemetry') return {} as never;
        if (url.startsWith('/api/operations/live/sess-B/')) return {} as never;

        throw new Error(`Unexpected GET ${url}`);
      });

      vi.spyOn(apiClient, 'post').mockImplementation(async (url) => {
        if (url === '/api/live/sessions/sess-A/reconnect') {
          return postControlDefer.promise as never;
        }
        return sessASnap as never;
      });

      function LiveHarness() {
        const navigate = useNavigate();
        return (
          <div>
            <button type="button" onClick={() => navigate('/live?session=sess-B')}>switch-B</button>
            <button type="button" onClick={() => navigate('/live?session=sess-C')}>switch-C</button>
            <button type="button" onClick={() => navigate('/live?session=sess-D')}>switch-D</button>
            <LiveMonitorPage />
          </div>
        );
      }

      render(
        <MemoryRouter initialEntries={['/live']}>
          <LiveHarness />
        </MemoryRouter>,
      );

      // 1. sess-A active WS opens and receives live frame
      await waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));
      const wsA = FakeWebSocket.instances[0];
      expect(wsA.url).toContain('/api/live/sessions/sess-A/ws');

      act(() => {
        wsA.onopen?.();
        wsA.emit({
          ...sessASnap,
          type: 'snapshot',
          observation: {
            ...makeSnapshot().observation!,
            observation: 5,
            timestamp_s: 2.5,
            captured_at: Date.now() / 1000,
            estimated_count: 42,
            active_tracks: 11,
            fresh: true,
          },
        });
      });

      const measurements = within(screen.getByRole('region', { name: 'Current measurements' }));
      expect(measurements.getByText('42')).toBeInTheDocument();
      expect(screen.getByText(/1 plotted observations/i)).toBeInTheDocument();

      // Trigger slow control POST on sess-A before switching
      fireEvent.click(screen.getByRole('button', { name: 'Reconnect' }));

      // 2. Switch rapidly to sess-B (slow archived)
      fireEvent.click(screen.getByRole('button', { name: 'switch-B' }));

      // Must synchronously close wsA and clear prior frame & observations
      await waitFor(() => expect(wsA.close).toHaveBeenCalled());
      expect(measurements.queryByText('42')).not.toBeInTheDocument();
      expect(screen.getByText(/Count history appears after fresh observations arrive\./i)).toBeInTheDocument();

      // Late WS message from sess-A must be dropped
      act(() => {
        wsA.emit({
          ...sessASnap,
          type: 'snapshot',
          observation: {
            ...makeSnapshot().observation!,
            observation: 6,
            timestamp_s: 3.0,
            captured_at: Date.now() / 1000,
            estimated_count: 777,
            fresh: true,
          },
        });
      });
      expect(measurements.queryByText('777')).not.toBeInTheDocument();

      // 3. Rapidly switch to sess-C (fast archived) before sess-B resolves
      fireEvent.click(screen.getByRole('button', { name: 'switch-C' }));

      expect(await screen.findByText('Report summary for sess-C')).toBeInTheDocument();
      expect(sessBSignal?.aborted).toBe(true);

      // Advance archiveTime on sess-C and open 3D/Passage workspace to observe archiveTime
      const archiveVideo = await screen.findByLabelText('Archived live recording');
      fireEvent.timeUpdate(archiveVideo, { target: { currentTime: 12.5 } });
      fireEvent.click(screen.getByRole('button', { name: /Open 3D view/i }));
      fireEvent.click(await screen.findByLabelText(/Retrospective full-recording/i));
      await waitFor(() => expect(screen.getByText(/At 12\.50s: 99 people/i)).toBeInTheDocument());

      // 4. Resolve stale sess-B GETs and stale sess-A control POST -> must NOT overwrite sess-C
      await act(async () => {
        sessBGet.resolve(makeSnapshot({ id: 'sess-B', state: 'completed', recording: { enabled: true, exports_ready: true, dropped: 0 } }));
        sessBChart.resolve({ observations: [{ ...makeSnapshot().observation!, observation: 1, timestamp_s: 1, estimated_count: 888, fresh: true }] });
        sessBReport.resolve(makeReport('sess-B', 'Report summary for sess-B', 888, 888));
        postControlDefer.resolve({
          ...sessASnap,
          observation: { ...makeSnapshot().observation!, observation: 9, estimated_count: 999, fresh: true },
        });
        await Promise.resolve();
      });

      expect(screen.getByText('Report summary for sess-C')).toBeInTheDocument();
      expect(screen.queryByText('Report summary for sess-B')).not.toBeInTheDocument();
      expect(measurements.queryByText('888')).not.toBeInTheDocument();
      expect(measurements.queryByText('999')).not.toBeInTheDocument();

      // 5. Switch to sess-D (active WS) -> clears sess-C archived report, observations, and archiveTime synchronously
      fireEvent.click(screen.getByRole('button', { name: 'switch-D' }));

      await waitFor(() => expect(FakeWebSocket.instances.some(ws => ws.url.includes('sess-D'))).toBe(true));
      expect(screen.queryByText('Report summary for sess-C')).not.toBeInTheDocument();
      expect(screen.queryByText(/At 12\.50s: 99 people/i)).not.toBeInTheDocument();

      const wsD = FakeWebSocket.instances.find(ws => ws.url.includes('sess-D'))!;
      act(() => {
        wsD.onopen?.();
        wsD.emit({
          ...sessDSnap,
          type: 'snapshot',
          observation: {
            ...makeSnapshot().observation!,
            observation: 1,
            timestamp_s: 0.5,
            captured_at: Date.now() / 1000,
            estimated_count: 31,
            active_tracks: 8,
            fresh: true,
          },
        });
      });

      expect(measurements.getByText('31')).toBeInTheDocument();
    });

    it('LiveMonitorPage re-enables Reconnect/Stop/Pause controls immediately and clears prior error banners when rapidly switching from active sess-A to active sess-D during an in-flight Reconnect POST', async () => {
      if (typeof globalThis.ResizeObserver === 'undefined') {
        vi.stubGlobal(
          'ResizeObserver',
          class FakeResizeObserver {
            observe() {}
            unobserve() {}
            disconnect() {}
          },
        );
      }
      vi.stubGlobal(
        'fetch',
        vi.fn().mockResolvedValue(new Response(JSON.stringify({}), { status: 404, headers: { 'Content-Type': 'application/json' } })),
      );

      const reconnectADefer = createDeferred<LiveSnapshot>();
      const sessASnap = makeSnapshot({
        id: 'sess-A',
        state: 'streaming',
        source: { id: 'cam_a', kind: 'rtsp' },
        observation: null,
      });
      const sessDSnap = makeSnapshot({
        id: 'sess-D',
        state: 'streaming',
        source: { id: 'cam_d', kind: 'rtsp' },
        observation: null,
      });
      const sessESnap = makeSnapshot({
        id: 'sess-E',
        state: 'streaming',
        source: { id: 'cam_e', kind: 'rtsp' },
        observation: null,
      });

      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url === '/api/live/sources') {
          return [
            { id: 'cam_a', kind: 'rtsp' },
            { id: 'cam_d', kind: 'rtsp' },
            { id: 'cam_e', kind: 'rtsp' },
          ] as never;
        }
        if (url === '/api/live/sessions') return [sessASnap] as never;
        if (url === '/api/live/diagnostics') {
          return { admission: makeCameraList([]).admission, scheduler: {}, resources: {}, sessions: [] } as never;
        }
        if (url === '/api/live/sessions/sess-D') return sessDSnap as never;
        if (url === '/api/live/sessions/sess-D/chart') return { observations: [] } as never;
        if (url === '/api/live/sessions/sess-D/report') return makeReport('sess-D', 'Report summary for sess-D', 31, 31) as never;
        if (url === '/api/operations/live/sess-D/telemetry') return {} as never;
        if (url === '/api/live/sessions/sess-E') return sessESnap as never;
        if (url === '/api/live/sessions/sess-E/chart') return { observations: [] } as never;
        if (url === '/api/live/sessions/sess-E/report') return makeReport('sess-E', 'Report summary for sess-E', 12, 12) as never;
        if (url === '/api/operations/live/sess-E/telemetry') return {} as never;
        throw new Error(`Unexpected GET ${url}`);
      });

      const postSpy = vi.spyOn(apiClient, 'post').mockImplementation(async (url) => {
        if (url === '/api/live/sessions/sess-A/reconnect') {
          return reconnectADefer.promise as never;
        }
        if (url === '/api/live/sessions/sess-D/pause') {
          throw new Error('Pause failed on sess-D');
        }
        return sessDSnap as never;
      });

      function LiveSwitchHarness() {
        const navigate = useNavigate();
        return (
          <div>
            <button type="button" onClick={() => navigate('/live?session=sess-D')}>switch-D</button>
            <button type="button" onClick={() => navigate('/live?session=sess-E')}>switch-E</button>
            <LiveMonitorPage />
          </div>
        );
      }

      render(
        <MemoryRouter initialEntries={['/live']}>
          <LiveSwitchHarness />
        </MemoryRouter>,
      );

      await waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));
      expect(FakeWebSocket.instances[0].url).toContain('/api/live/sessions/sess-A/ws');

      const reconnectBtn = () => screen.getByRole('button', { name: 'Reconnect' });
      const pauseBtn = () => screen.getByRole('button', { name: 'Pause inference' });
      const stopBtn = () => screen.getByRole('button', { name: 'Stop' });

      expect(reconnectBtn()).not.toBeDisabled();
      expect(pauseBtn()).not.toBeDisabled();
      expect(stopBtn()).not.toBeDisabled();

      // Trigger slow Reconnect POST on sess-A -> controls must become disabled while in-flight
      fireEvent.click(reconnectBtn());
      expect(postSpy).toHaveBeenCalledWith('/api/live/sessions/sess-A/reconnect', {});
      expect(reconnectBtn()).toBeDisabled();
      expect(pauseBtn()).toBeDisabled();
      expect(stopBtn()).toBeDisabled();

      // Switch rapidly to active sess-D while sess-A's Reconnect POST is STILL pending
      fireEvent.click(screen.getByRole('button', { name: 'switch-D' }));

      await waitFor(() => expect(FakeWebSocket.instances.some(ws => ws.url.includes('/api/live/sessions/sess-D/ws'))).toBe(true));

      // sess-D controls must be immediately enabled even before sess-A's POST settles
      expect(reconnectBtn()).not.toBeDisabled();
      expect(pauseBtn()).not.toBeDisabled();
      expect(stopBtn()).not.toBeDisabled();

      // Stale sess-A Reconnect POST failing later must not affect sess-D or raise an alert
      await act(async () => {
        reconnectADefer.reject(new Error('Stale sess-A reconnect error'));
        await Promise.resolve();
      });

      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
      expect(reconnectBtn()).not.toBeDisabled();
      expect(pauseBtn()).not.toBeDisabled();
      expect(stopBtn()).not.toBeDisabled();

      // Trigger an error banner on sess-D, then switch to sess-E -> prior error banner must clear on switch
      fireEvent.click(pauseBtn());
      expect(await screen.findByRole('alert')).toHaveTextContent('Pause failed on sess-D');

      fireEvent.click(screen.getByRole('button', { name: 'switch-E' }));
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();

      await waitFor(() => expect(FakeWebSocket.instances.some(ws => ws.url.includes('/api/live/sessions/sess-E/ws'))).toBe(true));
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
      expect(reconnectBtn()).not.toBeDisabled();
      expect(pauseBtn()).not.toBeDisabled();
      expect(stopBtn()).not.toBeDisabled();
    });

    it('ObservationStage resets revisionFloor/shapes/telemetry and clears canvas pixels when !frame?.jpeg on artifact switch', async () => {
      const { clearRect, drawImage } = mockCanvasAndImage();

      const art1Telemetry: OperationalTelemetry = {
        active: {
          revision: 5,
          created_at: 1_700_000_000,
          author: 'op-a',
          shapes: [{ id: 'z-alpha', name: 'Zone Alpha', kind: 'zone', points: [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]], capacity: 10, restricted: false }],
        },
        run: {
          observations: 12,
          omitted_incidents: 0,
          finished: false,
          metrics: [{ shape_id: 'z-alpha', occupancy: 11, peak_occupancy: 12, entries: 3, exits: 1, person_seconds: 22.5, forward: 0, reverse: 0, entries_60s: 2, exits_60s: 1 }],
        },
        incidents: [],
      };
      const art2Telemetry: OperationalTelemetry = {
        active: {
          revision: 1,
          created_at: 1_700_000_100,
          author: 'op-a',
          shapes: [{ id: 'l-beta', name: 'Line Beta', kind: 'line', points: [[0.2, 0.2], [0.8, 0.2]] }],
        },
        run: {
          observations: 3,
          omitted_incidents: 0,
          finished: false,
          metrics: [{ shape_id: 'l-beta', occupancy: 0, peak_occupancy: 0, entries: 0, exits: 0, person_seconds: 0, forward: 4, reverse: 2, entries_60s: 0, exits_60s: 0 }],
        },
        incidents: [],
      };

      const art2Deferred = createDeferred<OperationalTelemetry>();

      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url === '/api/operations/live/art-1/telemetry') return art1Telemetry as never;
        if (url === '/api/operations/live/art-2/telemetry') return art2Deferred.promise as never;
        throw new Error(`Unexpected GET ${url}`);
      });
      vi.stubGlobal(
        'fetch',
        vi.fn().mockResolvedValue(
          new Response(
            JSON.stringify({
              revision: 6,
              created_at: 1_700_000_050,
              author: 'op-a',
              shapes: [],
            }),
            { status: 200, headers: { 'Content-Type': 'application/json' } },
          ),
        ),
      );

      const obs1: Observation = {
        sequence: 1,
        timestamp_s: 1.0,
        captured_at: Date.now() / 1000,
        width: 640,
        height: 360,
        tracks: [{ track_id: 1, x: 10, y: 10, w: 30, h: 60, conf: 0.9 }],
        jpeg: 'AAAA',
      };

      const { rerender } = render(
        <ObservationStage
          artifact={{ kind: 'live', id: 'art-1' }}
          observation={obs1}
          fresh={true}
          live={true}
        />,
      );

      await waitFor(() => expect(screen.getByText('Zone Alpha')).toBeInTheDocument());
      await waitFor(() => expect(drawImage).toHaveBeenCalled());

      // Trigger revise() on art-1 so revisionFloor bumps to 6 (> art-2's revision 1)
      fireEvent.click(screen.getByRole('button', { name: 'Remove Zone Alpha' }));
      await waitFor(() => expect(screen.getByText('Geometry revision 6 saved.')).toBeInTheDocument());

      const clearCountBeforeSwitch = clearRect.mock.calls.length;

      // Switch artifact to art-2 with !frame?.jpeg (observation=null) while art-2 telemetry is still pending
      rerender(
        <ObservationStage
          artifact={{ kind: 'live', id: 'art-2' }}
          observation={null}
          fresh={false}
          live={true}
        />,
      );

      // Must clear canvas pixels when !frame?.jpeg and clear shapes/telemetry immediately
      await waitFor(() => expect(clearRect.mock.calls.length).toBeGreaterThan(clearCountBeforeSwitch));
      expect(screen.queryByText('Zone Alpha')).not.toBeInTheDocument();
      expect(screen.queryByText('Geometry revision 6 saved.')).not.toBeInTheDocument();

      // Resolve art-2 telemetry with revision 1 (< art-1's revisionFloor 6) -> must NOT be dropped
      await act(async () => {
        art2Deferred.resolve(art2Telemetry);
        await Promise.resolve();
      });

      expect(await screen.findByText('Line Beta')).toBeInTheDocument();
      expect(screen.getByText(/A → B 4 · B → A 2/)).toBeInTheDocument();
    });

    it('PassageWorkspace resets filters/trackInput/gateStatus on artifact switch and ignores stale savePassageGates completion', async () => {
      const saveGateDeferred = createDeferred<Response>();
      const onGatesSaved = vi.fn();

      const art1Shapes = [
        { id: 'line-1', name: 'North Line', kind: 'line' as const, points: [[0.1, 0.2], [0.9, 0.2]] as [[number, number], [number, number]] },
        { id: 'line-2', name: 'South Line', kind: 'line' as const, points: [[0.1, 0.8], [0.9, 0.8]] as [[number, number], [number, number]] },
      ];
      const art2Shapes = [
        { id: 'line-3', name: 'West Line', kind: 'line' as const, points: [[0.2, 0.1], [0.2, 0.9]] as [[number, number], [number, number]] },
      ];

      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.includes('/api/operations/live/art-1/passage')) {
          return makePassageReport() as never;
        }
        if (url.includes('/api/operations/live/art-2/passage')) {
          return makePassageReport({
            gates: { revision: 1, gate_revision: 1, entry_ids: [], midpoint_ids: ['line-3'], exit_ids: [] },
            lines: [{ id: 'line-3', name: 'West Line', role: 'midpoint', forward: 0, reverse: 0, total: 0 }],
            zones: [],
            tracks: [],
          }) as never;
        }
        throw new Error(`Unexpected GET ${url}`);
      });

      vi.stubGlobal(
        'fetch',
        vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
          if (String(input).includes('/api/operations/live/art-1/passage-gates')) {
            return saveGateDeferred.promise;
          }
          return new Response(JSON.stringify({ revision: 1, gate_revision: 2, entry_ids: [], midpoint_ids: [], exit_ids: [] }), {
            status: 200,
            headers: { 'Content-Type': 'application/json' },
          });
        }),
      );

      const { rerender } = render(
        <PassageWorkspace
          artifact={{ kind: 'live', id: 'art-1' }}
          shapes={art1Shapes}
          revision={1}
          revisions={[{ revision: 1, created_at: 1_700_000_000, author: 'op-a', shapes: art1Shapes }]}
          liveActive={true}
          canEdit={true}
          currentTime={0}
          onSelectTrack={vi.fn()}
          onSeek={vi.fn()}
          onGatesSaved={onGatesSaved}
        />,
      );

      await waitFor(() => expect(screen.getByText('#42')).toBeInTheDocument());

      // Mutate filters and trackInput on art-1
      const tripSelect = screen.getByLabelText('Filter by trip status') as HTMLSelectElement;
      const dirSelect = screen.getByLabelText('Filter by direction') as HTMLSelectElement;
      const trackInput = screen.getByLabelText('Filter track ID') as HTMLInputElement;
      fireEvent.change(tripSelect, { target: { value: 'complete' } });
      fireEvent.change(dirSelect, { target: { value: 'A → B' } });
      fireEvent.change(trackInput, { target: { value: '42' } });

      expect(tripSelect.value).toBe('complete');
      expect(dirSelect.value).toBe('A → B');
      expect(trackInput.value).toBe('42');

      // Trigger in-flight savePassageGates on art-1
      const gateSelect = screen.getByLabelText('Gate role for North Line') as HTMLSelectElement;
      fireEvent.change(gateSelect, { target: { value: 'midpoint' } });
      fireEvent.click(screen.getByRole('button', { name: 'Save gate roles' }));

      onGatesSaved.mockClear();

      // Switch artifact to art-2 before savePassageGates resolves
      rerender(
        <PassageWorkspace
          artifact={{ kind: 'live', id: 'art-2' }}
          shapes={art2Shapes}
          revision={1}
          revisions={[{ revision: 1, created_at: 1_700_000_100, author: 'op-a', shapes: art2Shapes }]}
          liveActive={true}
          canEdit={true}
          currentTime={0}
          onSelectTrack={vi.fn()}
          onSeek={vi.fn()}
          onGatesSaved={onGatesSaved}
        />,
      );

      await waitFor(() => expect(screen.getByLabelText('Gate role for West Line')).toBeInTheDocument());

      // filters, trackInput, and gateStatus must be reset
      expect((screen.getByLabelText('Filter by trip status') as HTMLSelectElement).value).toBe('');
      expect((screen.getByLabelText('Filter by direction') as HTMLSelectElement).value).toBe('');
      expect((screen.getByLabelText('Filter track ID') as HTMLInputElement).value).toBe('');

      // Resolve stale savePassageGates from art-1 -> must be ignored
      const staleSavedGates: PassageGateConfig = {
        revision: 1,
        gate_revision: 99,
        entry_ids: [],
        midpoint_ids: ['line-1'],
        exit_ids: ['line-2'],
      };
      await act(async () => {
        saveGateDeferred.resolve(
          new Response(JSON.stringify(staleSavedGates), {
            status: 200,
            headers: { 'Content-Type': 'application/json' },
          }),
        );
        await Promise.resolve();
      });

      expect(screen.queryByText(/Immutable gate config rev 99 saved/i)).not.toBeInTheDocument();
      expect(onGatesSaved).not.toHaveBeenCalledWith(staleSavedGates);
      expect((screen.getByLabelText('Gate role for West Line') as HTMLSelectElement).value).toBe('midpoint');
    });

    it('AnalyticsPage aborts prior job fetch on rapid job-A -> job-B switch, clears stale selectedJob/serverReport, and renders only job-B', async () => {
      const jobASummary: JobResponse = { job_id: 'job-A', status: 'completed', source_filename: 'alpha.mp4', created_at: '2026-12-21T10:00:00Z' };
      const jobBSummary: JobResponse = { job_id: 'job-B', status: 'completed', source_filename: 'beta.mp4', created_at: '2026-12-21T10:05:00Z' };
      const jobAFull = makeCompletedJob('job-A', 55, 'alpha.mp4');
      const jobBFull = makeCompletedJob('job-B', 17, 'beta.mp4');

      const jobADeferred = createDeferred<JobResponse>();
      const reportADeferred = createDeferred<CombinedDiagnosticReport>();
      let signalA: AbortSignal | undefined;

      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url === '/api/live/sessions') return [] as never;
        throw new Error(`Unexpected GET ${url}`);
      });
      vi.spyOn(apiClient, 'listJobs').mockResolvedValue([jobASummary, jobBSummary]);
      vi.spyOn(apiClient, 'getJob').mockImplementation(async (id, signal) => {
        if (id === 'job-A') {
          signalA = signal;
          return jobADeferred.promise;
        }
        if (id === 'job-B') return jobBFull;
        throw new Error(`Unexpected job ${id}`);
      });
      vi.spyOn(apiClient, 'getJobReport').mockImplementation(async (id) => {
        if (id === 'job-A') return reportADeferred.promise;
        if (id === 'job-B') return makeReport('job-B', 'Server Executive Summary B', 17, 17);
        throw new Error(`Unexpected report ${id}`);
      });

      function AnalyticsHarness() {
        const navigate = useNavigate();
        return (
          <div>
            <button type="button" onClick={() => navigate('/analytics?job_id=job-B')}>go-job-B</button>
            <AnalyticsPage />
          </div>
        );
      }

      render(
        <MemoryRouter initialEntries={['/analytics?job_id=job-A']}>
          <AnalyticsHarness />
        </MemoryRouter>,
      );

      await waitFor(() => expect(apiClient.getJob).toHaveBeenCalledWith('job-A', expect.anything()));
      expect(signalA?.aborted).toBe(false);

      // Rapidly switch to job-B before job-A resolves
      fireEvent.click(screen.getByRole('button', { name: 'go-job-B' }));

      await waitFor(() => expect(signalA?.aborted).toBe(true));

      // Job B renders
      const select = await screen.findByLabelText('Select completed session for analytics') as HTMLSelectElement;
      await waitFor(() => expect(select.value).toBe('job-B'));
      const summaryAside = screen.getByText('Selected window').closest('aside') as HTMLElement;
      expect(within(summaryAside).getByText('17')).toBeInTheDocument();

      // Open detailed analysis to verify serverReport is for job-B
      fireEvent.click(screen.getByText('Detailed analysis and scientific evidence'));
      expect(await screen.findByText('Server Executive Summary B')).toBeInTheDocument();

      // Late resolution of job-A must not overwrite job-B
      await act(async () => {
        jobADeferred.resolve(jobAFull);
        reportADeferred.resolve(makeReport('job-A', 'Server Executive Summary A', 55, 55));
        await Promise.resolve();
      });

      expect(select.value).toBe('job-B');
      expect(screen.getByText('Server Executive Summary B')).toBeInTheDocument();
      expect(screen.queryByText('Server Executive Summary A')).not.toBeInTheDocument();
      expect(screen.queryByText('55')).not.toBeInTheDocument();
    });

    it('DashboardPage aborts prior job fetch on rapid job-A -> job-B switch, clears stale currentJob/serverReport, and renders only job-B', async () => {
      vi.spyOn(apiClient, 'getHealth').mockResolvedValue({ status: 'healthy', timestamp: '2026-12-21T10:00:00Z', version: '1.0.0' });
      vi.spyOn(apiClient, 'getReady').mockResolvedValue({ status: 'ready', ready: true, model_loaded: true, device: 'cuda:0' });
      vi.spyOn(apiClient, 'getVersion').mockResolvedValue({ api_version: '1.0.0', engine_version: '1.0.0' });
      vi.spyOn(apiClient, 'listJobs').mockResolvedValue([]);

      const job0 = makeCompletedJob('job-0', 12, 'zero.mp4');
      const jobA = makeCompletedJob('job-A', 55, 'alpha.mp4');
      const jobB = makeCompletedJob('job-B', 19, 'beta.mp4');

      const jobADeferred = createDeferred<JobResponse>();
      const jobBDeferred = createDeferred<JobResponse>();
      let signalA: AbortSignal | undefined;

      vi.spyOn(apiClient, 'getJob').mockImplementation(async (id, signal) => {
        if (id === 'job-0') return job0;
        if (id === 'job-A') {
          signalA = signal;
          return jobADeferred.promise;
        }
        if (id === 'job-B') return jobBDeferred.promise;
        throw new Error(`Unexpected job ${id}`);
      });

      vi.spyOn(apiClient, 'getJobReport').mockImplementation(async (id) => {
        if (id === 'job-0') return makeReport('job-0', 'Server Executive Summary 0', 12, 12);
        if (id === 'job-A') return makeReport('job-A', 'Server Executive Summary A', 55, 55);
        if (id === 'job-B') return makeReport('job-B', 'Server Executive Summary B', 19, 19);
        throw new Error(`Unexpected report ${id}`);
      });

      function DashboardHarness() {
        const navigate = useNavigate();
        return (
          <div>
            <button type="button" onClick={() => navigate('/dashboard?job_id=job-A')}>dash-A</button>
            <button type="button" onClick={() => navigate('/dashboard?job_id=job-B')}>dash-B</button>
            <DashboardPage />
          </div>
        );
      }

      render(
        <MemoryRouter initialEntries={['/dashboard?job_id=job-0']}>
          <DashboardHarness />
        </MemoryRouter>,
      );

      expect(await screen.findByText('Server Executive Summary 0')).toBeInTheDocument();
      expect(screen.getByTestId('job-id-display')).toHaveTextContent('job-0');

      // Switch to slow job-A -> must clear stale job-0 and Server Executive Summary 0 synchronously
      fireEvent.click(screen.getByRole('button', { name: 'dash-A' }));
      await waitFor(() => expect(apiClient.getJob).toHaveBeenCalledWith('job-A', expect.anything()));
      expect(screen.queryByText('Server Executive Summary 0')).not.toBeInTheDocument();
      expect(screen.queryByTestId('job-id-display')).not.toBeInTheDocument();

      // Rapidly switch to job-B -> must abort job-A
      fireEvent.click(screen.getByRole('button', { name: 'dash-B' }));
      await waitFor(() => expect(signalA?.aborted).toBe(true));

      // Resolve job-B first
      await act(async () => {
        jobBDeferred.resolve(jobB);
        await Promise.resolve();
      });

      expect(await screen.findByTestId('job-id-display')).toHaveTextContent('job-B');
      expect(await screen.findByText('Server Executive Summary B')).toBeInTheDocument();

      // Late resolution of job-A must be ignored
      await act(async () => {
        jobADeferred.resolve(jobA);
        await Promise.resolve();
      });

      expect(screen.getByTestId('job-id-display')).toHaveTextContent('job-B');
      expect(screen.getByText('Server Executive Summary B')).toBeInTheDocument();
      expect(screen.queryByText('Server Executive Summary A')).not.toBeInTheDocument();
    });

    it('CameraWallTile resets canvas/socket state and drops stale sess-A messages on camera switch to cam-B or unmonitored', async () => {
      const { clearRect } = mockCanvasAndImage();

      const camA = makeCamera({
        id: 'cam-A',
        display_name: 'Camera Alpha',
        status: 'streaming',
        last_session_id: 'sess-A',
        diagnostics: {
          ...makeCamera({ id: 'cam-A', display_name: 'Camera Alpha' }).diagnostics,
          session_id: 'sess-A',
          active_session_id: 'sess-A',
          session_state: 'streaming',
          fresh: true,
        },
      });
      const camB = makeCamera({
        id: 'cam-B',
        display_name: 'Camera Beta',
        status: 'streaming',
        last_session_id: 'sess-B',
        diagnostics: {
          ...makeCamera({ id: 'cam-B', display_name: 'Camera Beta' }).diagnostics,
          session_id: 'sess-B',
          active_session_id: 'sess-B',
          session_state: 'streaming',
          fresh: true,
        },
      });
      const camUnmonitored = makeCamera({
        id: 'cam-C',
        display_name: 'Camera Gamma',
        status: 'unmonitored',
        last_session_id: 'sess-C-old',
        diagnostics: {
          ...makeCamera({ id: 'cam-C', display_name: 'Camera Gamma' }).diagnostics,
          session_id: 'sess-C-old',
          active_session_id: null,
          session_state: 'stopped',
        },
      });

      const cameras = [camA, camB, camUnmonitored];
      const baseProps = {
        tileIndex: 0,
        cameras,
        isPinned: false,
        isFocused: false,
        showBoxes: true,
        showLabels: true,
        canControl: true,
        availableSlots: 1,
        onAssignCamera: vi.fn(),
        onTogglePin: vi.fn(),
        onToggleFocus: vi.fn(),
        onActionCompleted: vi.fn(),
      };

      const { rerender } = render(
        <MemoryRouter>
          <CameraWallTile {...baseProps} camera={camA} />
        </MemoryRouter>,
      );

      expect(FakeWebSocket.instances).toHaveLength(1);
      const wsA = FakeWebSocket.instances[0];
      expect(wsA.url).toContain('sess-A');

      act(() => {
        wsA.onopen?.();
        wsA.emit({
          ...makeSnapshot({ id: 'sess-A', state: 'streaming' }),
          type: 'snapshot',
          observation: { ...makeSnapshot().observation!, observation: 1, estimated_count: 14, active_tracks: 9, captured_at: Date.now() / 1000, fresh: true },
        });
      });

      await waitFor(() => expect(screen.getByText('14')).toBeInTheDocument());
      const clearBeforeSwitch = clearRect.mock.calls.length;

      // Switch to cam-B / sess-B
      rerender(
        <MemoryRouter>
          <CameraWallTile {...baseProps} camera={camB} />
        </MemoryRouter>,
      );

      expect(wsA.close).toHaveBeenCalled();
      expect(FakeWebSocket.instances).toHaveLength(2);
      const wsB = FakeWebSocket.instances[1];
      expect(wsB.url).toContain('sess-B');

      // Canvas cleared and count reset to '—' immediately on switch
      await waitFor(() => expect(clearRect.mock.calls.length).toBeGreaterThan(clearBeforeSwitch));
      expect(screen.queryByText('14')).not.toBeInTheDocument();

      // Late sess-A messages on either wsA or cross-delivered on wsB must be dropped
      act(() => {
        wsA.emit({
          ...makeSnapshot({ id: 'sess-A', state: 'streaming' }),
          type: 'snapshot',
          observation: { ...makeSnapshot().observation!, observation: 2, estimated_count: 77, captured_at: Date.now() / 1000, fresh: true },
        });
        wsB.onopen?.();
        wsB.emit({
          ...makeSnapshot({ id: 'sess-A', state: 'streaming' }),
          type: 'snapshot',
          observation: { ...makeSnapshot().observation!, observation: 3, estimated_count: 88, captured_at: Date.now() / 1000, fresh: true },
        });
      });
      expect(screen.queryByText('77')).not.toBeInTheDocument();
      expect(screen.queryByText('88')).not.toBeInTheDocument();

      // Valid sess-B frame renders
      act(() => {
        wsB.emit({
          ...makeSnapshot({ id: 'sess-B', state: 'streaming' }),
          type: 'snapshot',
          observation: { ...makeSnapshot().observation!, observation: 1, estimated_count: 6, active_tracks: 4, captured_at: Date.now() / 1000, fresh: true },
        });
      });
      await waitFor(() => expect(screen.getByText('6')).toBeInTheDocument());

      // Switch to unmonitored camera -> closes wsB, clears canvas, drops late wsB messages
      const clearBeforeUnmonitored = clearRect.mock.calls.length;
      rerender(
        <MemoryRouter>
          <CameraWallTile {...baseProps} camera={camUnmonitored} />
        </MemoryRouter>,
      );

      expect(wsB.close).toHaveBeenCalled();
      expect(FakeWebSocket.instances).toHaveLength(2);
      await waitFor(() => expect(clearRect.mock.calls.length).toBeGreaterThan(clearBeforeUnmonitored));
      expect(screen.queryByText('6')).not.toBeInTheDocument();

      act(() => {
        wsB.emit({
          ...makeSnapshot({ id: 'sess-B', state: 'streaming' }),
          type: 'snapshot',
          observation: { ...makeSnapshot().observation!, observation: 2, estimated_count: 55, captured_at: Date.now() / 1000, fresh: true },
        });
      });
      expect(screen.queryByText('55')).not.toBeInTheDocument();
    });
  });

  describe('CSS & UI Contract Verification', () => {
    const scmsCss = readFileSync(resolve(__dirname, '../src/features/product/scms.css'), 'utf8');
    const camerasCss = readFileSync(resolve(__dirname, '../src/features/cameras/pages/cameras.css'), 'utf8');
    const wallCss = readFileSync(resolve(__dirname, '../src/features/wall/pages/wall.css'), 'utf8');

    it('enforces dark surface/input contrast rules on .m96-signin and wrapping on .metric-card sublabels in scms.css', () => {
      // .m96-signin must define dark --color-surface (not white/light) OR explicit input contrast rules matching light ink
      const hasDarkSurfaceToken = /\.m96-signin[^{]*\{[^}]*--color-surface\s*:\s*(?:#0|#1|#2|rgba?\(\s*[0-3]\d|var\(--m96-bg\))/i.test(scmsCss);
      const hasExplicitInputContrast = /\.m96-signin[^{]*input[^{]*\{[^}]*background(?:-color)?\s*:[^;]+;[^}]*color\s*:/i.test(scmsCss)
        || /\.m96-signin[^{]*input[^{]*\{[^}]*color\s*:[^;]+;[^}]*background(?:-color)?\s*:/i.test(scmsCss);

      expect(hasDarkSurfaceToken || hasExplicitInputContrast).toBe(true);
      expect(scmsCss).toMatch(/\.m96-signin[^{]*\{[^}]*color\s*:\s*#eef3ff/i);

      // .metric-card sublabels (em) must permit wrapping (white-space: normal)
      expect(scmsCss).toMatch(/(?:\.metric-card\s+small\s*,\s*)?\.metric-card\s+em[^{]*\{[^}]*white-space\s*:\s*normal/i);

      // .m96-start .m96-signin .callout-warning must override light-theme warning bg (#fffbeb) with dark high-contrast bg and readable ink
      const calloutWarningMatch = scmsCss.match(/\.m96-start\s+\.m96-signin\s+\.callout-warning\s*\{([^}]+)\}/i);
      expect(calloutWarningMatch).not.toBeNull();
      const calloutWarningRule = calloutWarningMatch?.[1] ?? '';
      expect(calloutWarningRule).toMatch(/background(?:-color)?\s*:\s*(?:#322614|#[0-3][0-9a-f]{5}|rgba?\(\s*[0-5]?\d\s*,)/i);
      expect(calloutWarningRule).not.toMatch(/#fffbeb|var\(--color-status-warning-bg\)/i);
      expect(calloutWarningRule).toMatch(/(?:^|[;\s])color\s*:\s*(?:#ffd993|#eef3ff|#fff(?:fff)?|#[d-f][0-9a-f]{5}|var\(--m96-ink\))/i);
      expect(calloutWarningRule).not.toMatch(/(?:^|[;\s])color\s*:\s*(?:#92400e|var\(--color-status-warning-text\)|var\(--color-ink\))/i);
    });

    it('enforces minmax(0, 1fr) and ellipsis overflow guards on .cam-form-grid and .wall-tile-select', () => {
      expect(camerasCss).toMatch(/\.cam-form-grid\s*\{[^}]*grid-template-columns\s*:[^;]*minmax\(0,\s*1fr\)/i);
      expect(camerasCss).toMatch(/\.cam-drawer[^}]*\.form-select[^{]*\{[^}]*text-overflow\s*:\s*ellipsis/i);

      expect(wallCss).toMatch(/\.wall-tile-select\s*\{[^}]*min-width\s*:\s*0/i);
      expect(wallCss).toMatch(/\.wall-tile-select\s*\{[^}]*overflow\s*:\s*hidden/i);
      expect(wallCss).toMatch(/\.wall-tile-select\s*\{[^}]*text-overflow\s*:\s*ellipsis/i);
    });

    it('renders SignInGate under data-theme="light" with .m96-signin dark form container and CameraDrawer <select> inside .cam-form-grid', async () => {
      document.documentElement.setAttribute('data-theme', 'light');
      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url.endsWith('/api/auth/session')) {
          throw new ApiError('Unauthorized', 'UNAUTHORIZED', 401);
        }
        throw new Error(`Unexpected GET ${url}`);
      });
      vi.spyOn(apiClient, 'post').mockRejectedValueOnce(new ApiError('Invalid credentials', 'UNAUTHORIZED', 401));

      const gateView = render(
        <ThemeProvider>
          <AuthProvider>
            <SignInGate>
              <div>Protected workspace</div>
            </SignInGate>
          </AuthProvider>
        </ThemeProvider>,
      );

      const form = (await screen.findByRole('heading', { name: 'Sign in to CrowdDNA' })).closest('form') as HTMLFormElement;
      expect(form).toHaveClass('m96-panel', 'm96-signin');
      expect(form.closest('main')).toHaveClass('m96-start');
      const accountInput = screen.getByLabelText('Account');
      const passwordInput = screen.getByLabelText('Password');
      expect(accountInput).toHaveAttribute('id', 'account-name');
      expect(passwordInput).toHaveAttribute('id', 'account-password');

      fireEvent.change(accountInput, { target: { value: 'operator' } });
      fireEvent.change(passwordInput, { target: { value: 'wrong-pass' } });
      fireEvent.click(screen.getByRole('button', { name: 'Sign in' }));

      const signInAlert = await screen.findByRole('alert');
      expect(signInAlert).toHaveTextContent('Invalid credentials');
      expect(signInAlert).toHaveClass('callout', 'callout-warning');
      expect(signInAlert.closest('form')).toBe(form);
      expect(signInAlert.closest('main')).toHaveClass('m96-start');
      gateView.unmount();

      const longSource: EnrolledSourceInfo = {
        id: 'rtsp_concourse_north_terminal_gate_01_ultra_long_identifier_for_overflow_guard',
        kind: 'rtsp',
        width: 1920,
        height: 1080,
        fps: 25,
      };

      render(
        <CameraDrawer
          mode="create"
          sources={[longSource]}
          defaultOwner="op-a"
          activeSessionBlocking={false}
          saving={false}
          error=""
          onClose={vi.fn()}
          onSubmit={vi.fn()}
        />,
      );

      const sourceSelect = screen.getByLabelText('Enrolled source') as HTMLSelectElement;
      expect(sourceSelect).toHaveClass('form-select');
      expect(sourceSelect.closest('.cam-form-grid')).not.toBeNull();
      expect(sourceSelect.value).toBe(longSource.id);
    });
  });
});
