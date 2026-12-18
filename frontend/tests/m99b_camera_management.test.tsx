import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient, ApiError } from '../src/api/client';
import type { CameraListResponse, ManagedCamera } from '../src/features/cameras/api';
import { CameraManagementPage } from '../src/features/cameras/pages';
import { AuthProvider, type Account } from '../src/providers/AuthProvider';
import { ThemeProvider } from '../src/providers/ThemeProvider';

const enrolledSources = [
  { id: 'pets09.mp4', kind: 'replay', width: 768, height: 576, fps: 7 },
  { id: 'rtsp_north', kind: 'rtsp', width: 1920, height: 1080, fps: 25 },
];

const sampleCameras: ManagedCamera[] = [
  {
    id: '11111111-1111-1111-1111-111111111111',
    version: 1,
    display_name: 'North Gate',
    source_id: 'rtsp_north',
    source_kind: 'rtsp',
    source_available: true,
    location: 'Concourse A',
    tags: ['entry', 'priority'],
    description: 'Primary concourse ingress',
    enabled: true,
    status: 'streaming',
    connectivity_status: 'reachable',
    config: {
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
    },
    owner_username: 'op-a',
    created_by: 'admin',
    updated_by: 'admin',
    created_at: 1_700_000_000,
    updated_at: 1_700_000_100,
    last_session_id: 'sess-111',
    last_observed_at: 1_700_000_200,
    last_error: null,
    last_test: { at: 1_700_000_050, ok: true, summary: 'Verified pinned RTSP video stream.', latency_ms: 82.4 },
    diagnostics: {
      session_id: 'sess-111',
      active_session_id: 'sess-111',
      session_state: 'streaming',
      source_fps: 25,
      analyzed_fps: 8.15,
      receipt_fps: 25.0,
      fresh: true,
      age_ms: 64.2,
      latency_ms: 72.1,
      inference_ms: 41.3,
      scheduler_wait_ms: 12.0,
      captured_frames: 250,
      analyzed_frames: 83,
      dropped_frames: 1,
      overwritten_before_analysis: 1,
      expired_before_analysis: 0,
      last_observed_at: 1_700_000_200,
      last_error: null,
      recording_enabled: true,
      recording_exports_ready: false,
    },
  },
  {
    id: '22222222-2222-2222-2222-222222222222',
    version: 2,
    display_name: 'South Courtyard',
    source_id: 'pets09.mp4',
    source_kind: 'replay',
    source_available: true,
    location: 'Courtyard',
    tags: ['sparse'],
    description: '',
    enabled: true,
    status: 'registered',
    connectivity_status: 'unverified',
    config: {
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
    },
    owner_username: 'op-a',
    created_by: 'admin',
    updated_by: 'admin',
    created_at: 1_700_000_010,
    updated_at: 1_700_000_010,
    last_session_id: null,
    last_observed_at: null,
    last_error: null,
    last_test: null,
    diagnostics: {
      session_id: null,
      active_session_id: null,
      session_state: null,
      source_fps: 7,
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
  },
];

function buildPayload(overrides?: Partial<CameraListResponse>): CameraListResponse {
  return {
    schema_version: 1,
    cameras: sampleCameras,
    summary: {
      total: 2,
      enabled: 2,
      disabled: 0,
      active_monitoring: 1,
      streaming: 1,
      stale: 0,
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
      turns_completed: 83,
      avg_wait_ms: 8.2,
      max_wait_ms: 41.0,
      last_wait_ms: 12.0,
    },
    resources: {
      scope: 'shared_process_and_system',
      rss_mib: 1620,
      system_ram_used_mib: 12000,
      system_ram_total_mib: 24205,
      cpu_pct: 18.5,
      gpu_supported: true,
      vram_mib: 192.4,
      vram_allocated_mib: 192.4,
      vram_reserved_mib: 410.0,
      vram_total_mib: 8150,
      gpu_utilization_pct: null,
    },
    ...overrides,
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

function renderWithRole() {
  return render(
    <ThemeProvider>
      <AuthProvider>
        <MemoryRouter>
          <CameraManagementPage />
        </MemoryRouter>
      </AuthProvider>
    </ThemeProvider>,
  );
}

describe('M9.9B Camera Management & Diagnostics Workspace', () => {
  beforeEach(() => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('admin') as never;
      if (url.endsWith('/api/cameras/sources')) return enrolledSources as never;
      if (url.startsWith('/api/cameras')) return buildPayload() as never;
      throw new Error(`Unexpected GET ${url}`);
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders KPI summary, shared resource panel, inventory rows and admin camera registration drawer', async () => {
    const postSpy = vi.spyOn(apiClient, 'post').mockResolvedValue(sampleCameras[1] as never);
    renderWithRole();

    expect(await screen.findAllByText('North Gate')).toHaveLength(2);
    expect(screen.getByText('South Courtyard')).toBeInTheDocument();
    expect(screen.getByTestId('shared-resource-panel')).toHaveTextContent(/Shared host resources/i);
    expect(screen.getByTestId('shared-resource-panel')).toHaveTextContent(/1\/2 active concurrent slots/i);
    expect(screen.getByText(/Connectivity unverified/i)).toBeInTheDocument();

    // Open Create drawer as admin and register a camera
    fireEvent.click(await screen.findByRole('button', { name: /Register camera/i }));
    fireEvent.change(screen.getByLabelText('Display name'), { target: { value: 'East Plaza' } });
    fireEvent.change(screen.getByLabelText('Location'), { target: { value: 'East Wing' } });
    fireEvent.click(screen.getByRole('button', { name: /Save camera/i }));

    await waitFor(() => expect(postSpy).toHaveBeenCalledWith(
      '/api/cameras',
      expect.objectContaining({ display_name: 'East Plaza', location: 'East Wing' }),
    ));
  });

  it('lets operators run bounded connection tests and session controls while hiding admin inventory writes', async () => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
      if (url.endsWith('/api/cameras/sources')) return enrolledSources as never;
      if (url.startsWith('/api/cameras')) return buildPayload() as never;
      throw new Error(`Unexpected GET ${url}`);
    });
    const postSpy = vi.spyOn(apiClient, 'post').mockResolvedValue({
      camera_id: sampleCameras[1].id,
      source_id: 'pets09.mp4',
      source_kind: 'replay',
      ok: true,
      reachable: true,
      checked_at: 1_700_000_300,
      latency_ms: 42.1,
      width: 768,
      height: 576,
      fps: 7,
      detail: 'Verified enrolled replay video stream.',
    } as never);

    renderWithRole();
    await screen.findByText('South Courtyard');

    // Admin CRUD actions hidden for operator
    expect(screen.queryByRole('button', { name: /Register camera/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Delete camera/i })).not.toBeInTheDocument();

    // Select South Courtyard and run connection test
    fireEvent.click(screen.getByText('South Courtyard'));
    fireEvent.click(await screen.findByRole('button', { name: /Test connection/i }));

    await waitFor(() => expect(postSpy).toHaveBeenCalledWith(`/api/cameras/${sampleCameras[1].id}/test`));
    expect((await screen.findAllByText(/Verified enrolled replay video stream\./i)).length).toBeGreaterThanOrEqual(1);
  });

  it('enforces viewer read-only view, empty state, and error surface cleanly', async () => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('viewer') as never;
      if (url.endsWith('/api/cameras/sources')) return enrolledSources as never;
      return buildPayload({
        cameras: [],
        admission: null,
        scheduler: null,
        resources: null,
        summary: {
          total: 0, enabled: 0, disabled: 0, active_monitoring: 0,
          streaming: 0, stale: 0, failed: 0, registered: 0, unmonitored: 0,
        },
      }) as never;
    });

    renderWithRole();
    expect(await screen.findByText(/No cameras match/i)).toBeInTheDocument();
    expect(screen.getByText(/Read-only viewer scope/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Test connection/i })).not.toBeInTheDocument();
  });

  it('shows unavailable source notice, loading state, and 403 permission denied banner cleanly', async () => {
    const unavailableCam: ManagedCamera = {
      ...sampleCameras[1],
      source_available: false,
      status: 'failed',
      diagnostics: { ...sampleCameras[1].diagnostics, last_error: 'Source capture failed (ValueError).' },
    };
    let resolveFirst!: (val: CameraListResponse) => void;
    vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('admin') as never;
      if (url.endsWith('/api/cameras/sources')) return [] as never;
      return new Promise(resolve => {
        resolveFirst = resolve as (val: CameraListResponse) => void;
      }) as never;
    });

    renderWithRole();
    expect(screen.getByText(/Loading persistent camera registry/i)).toBeInTheDocument();

    resolveFirst(buildPayload({ cameras: [unavailableCam] }));
    expect(await screen.findByText(/is currently unavailable in server environment configuration/i)).toBeInTheDocument();
    expect(screen.getByText(/Last session error: Source capture failed/i)).toBeInTheDocument();

    // Trigger filter fetch that returns 403 Permission Denied
    vi.spyOn(apiClient, 'get').mockRejectedValue(new ApiError('Loopback workstation access required.', 'FORBIDDEN', 403));
    fireEvent.change(screen.getByPlaceholderText(/Filter by name/i), { target: { value: 'north' } });
    expect(await screen.findByText(/Permission denied:/i)).toBeInTheDocument();
  });
});
