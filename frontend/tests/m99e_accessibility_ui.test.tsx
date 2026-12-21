import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../src/api/client';
import type { CameraListResponse, ManagedCamera } from '../src/features/cameras/api';
import { CameraManagementPage } from '../src/features/cameras/pages';
import { CrossCameraCoveragePanel } from '../src/features/crossCamera/components/CrossCameraCoveragePanel';
import { CrossCameraTimelinePanel } from '../src/features/crossCamera/components/CrossCameraTimelinePanel';
import { MultiCameraWallPage } from '../src/features/wall/pages/index';
import { AuthProvider, type Account } from '../src/providers/AuthProvider';
import { ThemeProvider, useTheme } from '../src/providers/ThemeProvider';

class MockWebSocket {
  static instances: MockWebSocket[] = [];
  readonly url: string;
  onopen: (() => void) | null = null;
  onmessage: ((event: MessageEvent<string>) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  close = vi.fn();

  constructor(url: string | URL) {
    this.url = String(url);
    MockWebSocket.instances.push(this);
  }
}

function makeAccount(role: Account['role']): Account {
  return {
    username: role === 'admin' ? 'qa-admin' : role === 'operator' ? 'qa-operator' : 'qa-viewer',
    role,
    expires_at: Math.floor(Date.now() / 1000) + 600,
    csrf: 'csrf-token',
  };
}

const baseConfig: ManagedCamera['config'] = {
  counting_mode: 'discrete_tracking',
  sampling: 'fixed',
  interval: 3,
  stale_after_s: 1.0,
  gap_reset_s: 2.0,
  timeout_s: 8.0,
  retries: 3,
  replay_loop: true,
  recording: false,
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
    source_id: 'rtsp_mot01',
    source_kind: 'rtsp',
    source_available: true,
    location: 'North Concourse',
    tags: ['entry'],
    description: '',
    enabled: true,
    status: 'registered',
    connectivity_status: 'unverified',
    config: { ...baseConfig },
    owner_username: 'qa-operator',
    created_by: 'qa-admin',
    updated_by: 'qa-admin',
    created_at: 1_760_000_000,
    updated_at: 1_760_000_100,
    last_session_id: null,
    last_observed_at: null,
    last_error: null,
    last_test: null,
    diagnostics: {
      session_id: null,
      active_session_id: null,
      session_state: null,
      source_fps: null,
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
      recording_enabled: false,
      recording_exports_ready: false,
    },
    ...overrides,
  };
}

const sampleCameras: ManagedCamera[] = [
  makeCamera({
    id: '11111111-1111-1111-1111-111111111111',
    display_name: 'RTSP North Gate',
    source_id: 'rtsp_mot01',
    source_kind: 'rtsp',
    status: 'stale',
    connectivity_status: 'reachable',
    last_session_id: 'sess-stale-1',
    diagnostics: {
      session_id: 'sess-stale-1',
      active_session_id: 'sess-stale-1',
      session_state: 'streaming',
      source_fps: 25,
      analyzed_fps: null,
      receipt_fps: null,
      fresh: false,
      age_ms: 1950,
      latency_ms: null,
      inference_ms: null,
      scheduler_wait_ms: null,
      captured_frames: 20,
      analyzed_frames: 6,
      dropped_frames: 1,
      overwritten_before_analysis: 1,
      expired_before_analysis: 0,
      last_observed_at: 1_760_000_200,
      last_error: null,
      recording_enabled: false,
      recording_exports_ready: false,
    },
  }),
  makeCamera({
    id: '22222222-2222-2222-2222-222222222222',
    display_name: 'Replay South Courtyard',
    source_id: 'mot20/mot20_01_sample_60f.mp4',
    source_kind: 'replay',
    status: 'registered',
    connectivity_status: 'unverified',
  }),
];

function makeCameraList(unavailableResources = true): CameraListResponse {
  return {
    schema_version: 1,
    cameras: sampleCameras,
    summary: {
      total: 2,
      enabled: 2,
      disabled: 0,
      active_monitoring: 1,
      streaming: 0,
      stale: 1,
      failed: 0,
      registered: 1,
      unmonitored: 0,
    },
    admission: {
      mode: 'experimental_two_stream',
      configured_max_live_sessions: 2,
      experimental_limit: 2,
      active_live_sessions: 1,
      available_live_slots: 1,
      offline_active: 0,
      offline_excluded: true,
      rejected_live: 0,
      rejected_offline: 0,
    },
    scheduler: {
      max_concurrent: 1,
      active: 0,
      queue_depth: 0,
      max_queue_depth: 1,
      turns_completed: 6,
      avg_wait_ms: 4.1,
      max_wait_ms: 9.0,
      last_wait_ms: 3.5,
    },
    resources: unavailableResources
      ? {
          scope: 'shared_process_and_system',
          rss_mib: null,
          system_ram_used_mib: null,
          system_ram_total_mib: null,
          cpu_pct: null,
          gpu_supported: false,
          vram_mib: null,
          vram_allocated_mib: null,
          vram_reserved_mib: null,
          vram_total_mib: null,
          gpu_utilization_pct: null,
        }
      : {
          scope: 'shared_process_and_system',
          rss_mib: 1420,
          system_ram_used_mib: 10500,
          system_ram_total_mib: 24205,
          cpu_pct: 22.4,
          gpu_supported: true,
          vram_mib: 210,
          vram_allocated_mib: 210,
          vram_reserved_mib: 384,
          vram_total_mib: 8150,
          gpu_utilization_pct: 19.0,
        },
  };
}

const sampleCoveragePayload = {
  coverage_basis: 'observed_monitoring_availability',
  label: 'Observed Monitoring Availability (Temporal)',
  window_start: 1_760_000_000,
  window_end: 1_760_002_000,
  window_duration_s: 2000,
  available_cameras: [
    {
      id: '11111111-1111-1111-1111-111111111111',
      display_name: 'RTSP North Gate',
      location: 'North Concourse',
      tags: ['entry'],
      status: 'stale',
    },
    {
      id: '22222222-2222-2222-2222-222222222222',
      display_name: 'Replay South Courtyard',
      location: 'Courtyard',
      tags: [],
      status: 'registered',
    },
  ],
  scientific_disclosures: [
    'Per-camera counts are reported independently; CrowdDNA does not sum multi-camera counts into global unique occupancy.',
  ],
  cameras: [
    {
      camera_id: '11111111-1111-1111-1111-111111111111',
      camera_name: 'RTSP North Gate',
      camera_deleted: false,
      location: 'North Concourse',
      tags: ['entry'],
      source_kind: 'rtsp',
      status: 'stale',
      availability_pct: 75.0,
      monitored_span_s: 1500,
      downtime_or_unmonitored_s: 500,
      freshness_pct: null,
      freshness_basis: 'unavailable_unrecorded',
      captured_frames: 100,
      analyzed_frames: 30,
      dropped_frames: 2,
      overwritten_before_analysis: 1,
      expired_before_analysis: 1,
      yield_pct: 30.0,
      observation_gaps: 1,
      max_gap_s: null,
      total_gap_s: 0,
      session_count: 1,
      failed_sessions: 0,
      reconnect_events: 1,
      avg_analyzed_fps: null,
      source_fps: 25.0,
      event_counts_by_severity: { critical: 0, warning: 1, info: 0 },
      latest_fresh_count: null,
      peak_observed_count: null,
      mean_observed_count: null,
      last_observed_at: 1_760_000_200,
      drilldown: {
        monitoring_url: '/monitoring?source=rtsp&session=sess-stale-1',
        wall_url: '/wall?camera=11111111-1111-1111-1111-111111111111',
        report_url: '/reports?session=sess-stale-1',
        analytics_url: '/analytics?kind=live&artifact=sess-stale-1',
      },
    },
  ],
};

const sampleTimelinePayload = {
  events: [
    {
      event_id: 'ev-m99e-1',
      category: 'session_lifecycle',
      severity: 'info',
      event_type: 'session_reconnecting',
      source_kind: 'camera_live',
      camera_id: '11111111-1111-1111-1111-111111111111',
      camera_name: 'RTSP North Gate',
      camera_deleted: false,
      artifact_kind: 'live',
      artifact_id: 'sess-stale-1',
      session_state: 'reconnecting',
      occurred_at_unix: null,
      clock_provenance: 'wall_clock_receipt',
      stream_time_s: null,
      frame: null,
      epoch: 1,
      revision: null,
      experimental: false,
      summary: 'Reconnecting after transient RTSP frame gap',
      note: null,
      incident_path: null,
      drilldown: {
        monitoring_url: '/monitoring?source=rtsp&session=sess-stale-1',
        wall_url: '/wall?camera=11111111-1111-1111-1111-111111111111',
        report_url: '/reports?session=sess-stale-1',
        analytics_url: '/analytics?kind=live&artifact=sess-stale-1',
      },
    },
  ],
  total: 1,
  available_cameras: sampleCoveragePayload.available_cameras,
  clock_provenance_notes: ['Receipt timestamps reflect local workstation wall clock.'],
};

const sampleCorrelationsPayload = {
  window_s: 30,
  groups: [],
  excluded_offline_count: undefined,
  stale_excluded_count: undefined,
  clock_provenance_summary: 'Evaluates live events only.',
  limitations: ['Temporal co-occurrence only; Re-ID disabled.'],
};

function ThemeHarness({ children }: { children: React.ReactNode }) {
  const { dark, toggle } = useTheme();
  return (
    <div>
      <button type="button" aria-pressed={dark} onClick={toggle}>
        {dark ? 'Switch to light theme' : 'Switch to dark theme'}
      </button>
      {children}
    </div>
  );
}

function setupApiMock(role: Account['role'] = 'admin', unavailableResources = true) {
  vi.spyOn(apiClient, 'get').mockImplementation(async (path: string) => {
    if (path === '/api/auth/session') return makeAccount(role);
    if (path === '/api/cameras/sources') {
      return [
        { id: 'rtsp_mot01', kind: 'rtsp', width: 1920, height: 1080, fps: 25 },
        { id: 'mot20/mot20_01_sample_60f.mp4', kind: 'replay', width: 1920, height: 1080, fps: 25 },
      ];
    }
    if (path.startsWith('/api/cameras')) return makeCameraList(unavailableResources);
    if (path.startsWith('/api/cross-camera/coverage')) return sampleCoveragePayload;
    if (path.startsWith('/api/cross-camera/events')) return sampleTimelinePayload;
    if (path.startsWith('/api/cross-camera/correlations')) return sampleCorrelationsPayload;
    throw new Error(`Unexpected GET ${path}`);
  });
}

function renderWithProviders(ui: React.ReactNode, initialEntries: string[] = ['/']) {
  return render(
    <ThemeProvider>
      <AuthProvider>
        <MemoryRouter initialEntries={initialEntries}>
          <ThemeHarness>{ui}</ThemeHarness>
        </MemoryRouter>
      </AuthProvider>
    </ThemeProvider>,
  );
}

describe('M9.9E Frontend Accessibility, Light/Dark Theme & Non-Fabrication UI', () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.removeAttribute('data-theme');
    MockWebSocket.instances = [];
    vi.stubGlobal('WebSocket', MockWebSocket);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('switches ThemeProvider between light and dark without crashing across all multi-camera surfaces', async () => {
    setupApiMock('admin', false);
    renderWithProviders(
      <>
        <CameraManagementPage />
        <MultiCameraWallPage />
        <CrossCameraTimelinePanel />
        <CrossCameraCoveragePanel />
      </>,
    );

    await waitFor(() => {
      expect(
        screen.getByRole('heading', { name: /Camera Inventory & Diagnostics/i }),
      ).toBeInTheDocument();
      expect(
        screen.getByRole('heading', { name: /Multi-Camera Monitoring Wall/i }),
      ).toBeInTheDocument();
      expect(
        screen.getByRole('heading', { name: /Unified Authorized Event Timeline/i }),
      ).toBeInTheDocument();
      expect(
        screen.getByRole('heading', { name: /Observed Monitoring Availability/i }),
      ).toBeInTheDocument();
    });

    expect(document.documentElement.getAttribute('data-theme')).toBe('light');
    const toggleBtn = screen.getByRole('button', { name: /Switch to dark theme/i });
    expect(toggleBtn).toHaveAttribute('aria-pressed', 'false');

    fireEvent.click(toggleBtn);
    await waitFor(() => {
      expect(document.documentElement.getAttribute('data-theme')).toBe('dark');
      expect(window.localStorage.getItem('crowddna-theme')).toBe('dark');
    });
    expect(screen.getByRole('button', { name: /Switch to light theme/i })).toHaveAttribute(
      'aria-pressed',
      'true',
    );

    // Switch back to light theme cleanly
    fireEvent.click(screen.getByRole('button', { name: /Switch to light theme/i }));
    await waitFor(() => {
      expect(document.documentElement.getAttribute('data-theme')).toBe('light');
      expect(window.localStorage.getItem('crowddna-theme')).toBe('light');
    });
  });

  it('verifies CameraManagementPage ARIA controls, shared host telemetry labelling, and missing-data non-fabrication', async () => {
    setupApiMock('admin', true);
    renderWithProviders(<CameraManagementPage />, ['/cameras']);

    await waitFor(() => {
      expect(screen.getByLabelText('Selected camera diagnostics')).toBeInTheDocument();
    });

    // Accessible native filter controls
    expect(screen.getByLabelText('Filter by lifecycle status').tagName).toBe('SELECT');
    expect(screen.getByLabelText('Filter by source type').tagName).toBe('SELECT');
    expect(screen.getByLabelText('Filter by tag').tagName).toBe('SELECT');
    expect(screen.getByLabelText('Filter by enabled state').tagName).toBe('SELECT');

    // Shared host resource panel explicitly discloses shared process/system scope and never fabricates 0s
    const sharedPanel = screen.getByTestId('shared-resource-panel');
    expect(sharedPanel).toHaveTextContent(/shared_process_and_system/i);
    expect(sharedPanel).toHaveTextContent(/never per-camera allocations/i);
    expect(sharedPanel).toHaveTextContent(/Shared system CPU:\s*Unavailable/i);
    expect(sharedPanel).toHaveTextContent(/Shared process RAM:\s*Unavailable/i);
    expect(sharedPanel).toHaveTextContent(/Shared process VRAM:\s*Unavailable/i);
    expect(sharedPanel).toHaveTextContent(/GPU utilization:\s*Unavailable/i);

    // Stale/unobserved selected camera uses em-dash placeholders instead of fabricated 0 FPS / 0 ms
    const detailPanel = screen.getByLabelText('Selected camera diagnostics');
    expect(within(detailPanel).getByText(/Unobserved\/Stale · —/)).toBeInTheDocument();
    expect(within(detailPanel).getByText(/— \/ 25 FPS/)).toBeInTheDocument();

    // Native keyboard-accessible buttons for controls
    const buttons = within(detailPanel).getAllByRole('button');
    expect(buttons.length).toBeGreaterThan(0);
    for (const btn of buttons) {
      expect(btn.tagName).toBe('BUTTON');
    }
  });

  it('verifies MultiCameraWallPage ARIA groups, pressed states, native controls, and stale non-fabrication', async () => {
    setupApiMock('operator', true);
    renderWithProviders(<MultiCameraWallPage />, ['/wall']);

    await waitFor(() => {
      expect(screen.getByLabelText('Camera wall grid')).toBeInTheDocument();
    });

    expect(screen.getByLabelText('Wall layout and filter controls')).toBeInTheDocument();
    const layoutGroup = screen.getByRole('group', { name: 'Wall layout' });
    const btn1x1 = within(layoutGroup).getByRole('button', { name: '1×1 Single' });
    const btn1x2 = within(layoutGroup).getByRole('button', { name: '1×2 Dual' });
    const btn2x2 = within(layoutGroup).getByRole('button', { name: '2×2 Quad' });

    expect(btn2x2).toHaveAttribute('aria-pressed', 'true');
    expect(btn1x1).toHaveAttribute('aria-pressed', 'false');
    expect(btn1x2).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(btn1x2);
    expect(btn1x2).toHaveAttribute('aria-pressed', 'true');
    expect(btn2x2).toHaveAttribute('aria-pressed', 'false');

    const statusGroup = screen.getByRole('group', { name: 'Status quick filter' });
    const issuesBtn = within(statusGroup).getByRole('button', { name: 'Stale / Failed' });
    expect(issuesBtn).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(issuesBtn);
    expect(issuesBtn).toHaveAttribute('aria-pressed', 'true');

    // Search input has accessible label
    expect(
      screen.getByLabelText('Search cameras by name, source, location, tag'),
    ).toHaveAttribute('type', 'search');

    // Shared resource banner clearly labels shared scope & Unavailable telemetry
    const wallShared = screen.getByTestId('wall-shared-resources');
    expect(wallShared).toHaveTextContent(/not per-camera/i);
    expect(wallShared).toHaveTextContent(/Shared host CPU:\s*Unavailable/i);
    expect(wallShared).toHaveTextContent(/Shared process VRAM:\s*Unavailable/i);

    // Tile 0 (stale RTSP camera) never fabricates 0 count/tracks/latency when stale
    const tile0 = screen.getByTestId('wall-tile-0');
    expect(within(tile0).getByLabelText('Tile camera assignment').tagName).toBe('SELECT');
    expect(within(tile0).getByText('— · Stale')).toBeInTheDocument();
    const pinBtn = within(tile0).getByRole('button', { name: /^Pin$/i });
    expect(pinBtn).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(pinBtn);
    expect(within(tile0).getByRole('button', { name: /^Pinned$/i })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
  });

  it('verifies CrossCameraTimelinePanel and CrossCameraCoveragePanel ARIA landmarks and non-fabrication safeguards', async () => {
    setupApiMock('viewer', true);
    renderWithProviders(
      <>
        <CrossCameraTimelinePanel />
        <CrossCameraCoveragePanel />
      </>,
      ['/analytics'],
    );

    await waitFor(() => {
      expect(screen.getByLabelText('Cross-camera event filters')).toBeInTheDocument();
      expect(screen.getByLabelText('Cross-camera coverage comparison table')).toBeInTheDocument();
    });

    // Timeline ARIA regions & non-fabrication for missing counts/timestamps
    expect(screen.getByLabelText('Correlated temporal evidence')).toBeInTheDocument();
    expect(screen.getByLabelText('Unified authorized event timeline')).toBeInTheDocument();
    expect(screen.getByText(/Excluded offline events:\s*—/)).toBeInTheDocument();
    expect(screen.getByText(/Stale buffer exclusions:\s*—/)).toBeInTheDocument();

    // Coverage ARIA regions, progressbars & unrecorded non-fabrication
    expect(screen.getByLabelText('Cross-camera coverage controls')).toBeInTheDocument();
    expect(screen.getByLabelText('Temporal coverage summary')).toBeInTheDocument();

    const availBar = screen.getByRole('progressbar', { name: 'RTSP North Gate availability' });
    expect(availBar).toHaveAttribute('aria-valuemin', '0');
    expect(availBar).toHaveAttribute('aria-valuemax', '100');
    expect(availBar).toHaveAttribute('aria-valuenow', '75');

    // Table shows Unavailable (unrecorded) and em-dash rather than fabricating 0% freshness
    const tableRegion = screen.getByLabelText('Cross-camera coverage comparison table');
    expect(within(tableRegion).getByText('Unavailable (unrecorded)')).toBeInTheDocument();
    expect(within(tableRegion).queryByText('0.0%')).not.toBeInTheDocument();

    // Switch to Camera cards mode using accessible segmented button
    const layoutGroup = screen.getByRole('group', { name: 'Coverage layout' });
    const cardsBtn = within(layoutGroup).getByRole('button', { name: 'Camera cards' });
    fireEvent.click(cardsBtn);
    expect(cardsBtn).toHaveAttribute('aria-pressed', 'true');

    const cardsRegion = await screen.findByLabelText('Per-camera coverage cards');
    const freshnessBar = within(cardsRegion).getByRole('progressbar', {
      name: 'RTSP North Gate freshness',
    });
    expect(freshnessBar).not.toHaveAttribute('aria-valuenow');
    expect(within(cardsRegion).getAllByText('Unavailable (unrecorded)').length).toBeGreaterThanOrEqual(1);
  });
});
