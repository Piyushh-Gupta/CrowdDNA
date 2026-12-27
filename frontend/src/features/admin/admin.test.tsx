import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../../api/client';
import { AuthProvider, type Account } from '../../providers/AuthProvider';
import { ThemeProvider } from '../../providers/ThemeProvider';
import { ProductShell } from '../product/Product';
import { SettingsPage } from '../settings/pages/index';
import { AdminWorkspace } from './AdminWorkspace';
import type {
  AdminAccountsResponse,
  AdminAuditLogsResponse,
  AdminOverviewResponse,
} from './types';

function makeAccount(role: Account['role'], username?: string): Account {
  return {
    username: username ?? (role === 'admin' ? 'admin' : role === 'operator' ? 'operator-a' : 'viewer-a'),
    role,
    expires_at: Math.floor(Date.now() / 1000) + 3600,
    csrf: 'csrf-token-test',
  };
}

function makeDegradedOverview(overrides: Partial<AdminOverviewResponse> = {}): AdminOverviewResponse {
  return {
    checked_at: 1_760_000_500,
    overall_status: 'degraded',
    degraded_reasons: ['GPU telemetry unavailable on host', 'Camera cam-stale is stale'],
    application: {
      api_version: '0.9.16',
      engine_version: '0.9.16-core',
      uptime_s: null,
      started_at: null,
      requests: 1420,
      request_errors: 3,
      mean_response_ms: null,
      active_ws_connections: 2,
      selected_device: 'cpu',
    },
    database: {
      status: 'healthy',
      integrity: 'ok',
      latency_ms: 1.8,
      size_bytes: 2_097_152,
      schema_versions: { auth: 2, operations: 4 },
      counts: {
        users: 4,
        active_sessions: 3,
        cameras: 3,
        incidents: 12,
        audit_entries: 45,
      },
    },
    storage: {
      used_bytes: 524_288_000,
      quota_bytes: 2_147_483_648,
      available_bytes: 1_623_195_648,
      minimum_free_bytes: 104_857_600,
      disk_total_bytes: null,
      disk_free_bytes: null,
      utilization_pct: 24.4,
      jobs_dir_accessible: true,
      live_dir_accessible: true,
      floorplan_dir_accessible: false,
      retention_candidates: [{ kind: 'job', id: 'job-old-1', modified_at: 1_759_000_000 }],
    },
    resources: {
      resource_scope: 'Shared host CPU/RAM and single Python API process RSS/VRAM',
      system_cpu_pct: null,
      process_rss_mib: 412.5,
      ram_total_mib: null,
      ram_available_mib: null,
      gpu_name: null,
      process_vram_allocated_mib: null,
      process_vram_reserved_mib: null,
      gpu_utilization_pct: null,
      cuda_available: false,
    },
    dependencies: [
      { name: 'opencv', status: 'available', version: '4.10.0', detail: 'Video I/O ready' },
      { name: 'psutil', status: 'unavailable', version: null, detail: 'Not installed in runtime' },
    ],
    models: [
      {
        id: 'yolov8s',
        name: 'YOLOv8s Detector',
        path: 'models/yolov8s.pt',
        available: true,
        size_mb: 22.5,
        role: 'Primary detector',
      },
      {
        id: 'csrnet',
        name: 'CSRNet Density',
        path: 'models/csrnet.pth',
        available: false,
        size_mb: null,
        role: 'Density estimator',
      },
    ],
    deployed_model_loaded: true,
    workers: {
      offline_jobs: {
        status: 'healthy',
        worker_alive: true,
        pending: 1,
        processing: 1,
        completed: 14,
        failed: 1,
        cancelled: 0,
        capacity: 8,
        active_jobs: [
          {
            job_id: 'job-active-1',
            status: 'processing',
            source_filename: 'concourse_peak.mp4',
            progress_pct: 48,
            created_at: 1_760_000_400,
          },
        ],
      },
      live_inference: {
        status: 'healthy',
        active_sessions: 1,
        max_live: 1,
        experimental_ceiling: 2,
        scheduler_queued: 0,
        scheduler_turns: 12,
        rejected_live: 1,
        rejected_offline: 0,
        last_rejection_reason: 'Live stream capacity reached',
      },
      recordings: {
        status: 'healthy',
        active_recordings: 1,
        completed_recordings: 6,
        total_dropped_frames: 4,
        quota_exhausted_warnings: 0,
      },
      simulation: {
        status: 'healthy',
        worker_available: true,
        solver_installed: true,
        active_run_id: null,
        queued: 0,
        running: 0,
        completed: 3,
        failed: 0,
      },
    },
    cameras: [
      {
        id: 'cam-active',
        display_name: 'North Gate',
        owner_username: 'operator-a',
        enabled: true,
        state: 'streaming',
        source_kind: 'rtsp',
        source_id: 'rtsp-north',
        enrolled_source_present: true,
        fresh: true,
        age_ms: 120,
        source_fps: 25,
        analyzed_fps: 12.5,
        dropped_frames: 0,
        recording_enabled: true,
        last_observed_at: 1_760_000_499,
        last_error: null,
      },
      {
        id: 'cam-stale',
        display_name: 'South Concourse',
        owner_username: 'operator-a',
        enabled: true,
        state: 'stale',
        source_kind: 'http',
        source_id: 'http-south',
        enrolled_source_present: true,
        fresh: false,
        age_ms: 4800,
        source_fps: null,
        analyzed_fps: null,
        dropped_frames: null,
        recording_enabled: false,
        last_observed_at: 1_760_000_495,
        last_error: null,
      },
      {
        id: 'cam-disabled',
        display_name: 'Maintenance Bay',
        owner_username: 'admin',
        enabled: false,
        state: 'stopped',
        source_kind: 'webcam',
        source_id: '0',
        enrolled_source_present: false,
        fresh: false,
        age_ms: null,
        source_fps: null,
        analyzed_fps: null,
        dropped_frames: null,
        recording_enabled: false,
        last_observed_at: null,
        last_error: 'Source disconnected',
      },
    ],
    errors: [
      {
        category: 'dependency',
        severity: 'warning',
        source_id: 'psutil',
        message: 'psutil missing; host CPU and RAM telemetry degraded.',
        timestamp: 1_760_000_500,
        action_hint: 'Install psutil in the backend environment for host CPU/RAM visibility.',
      },
    ],
    ...overrides,
  };
}

function makeAccountsResponse(): AdminAccountsResponse {
  return {
    accounts: [
      {
        username: 'admin',
        role: 'admin',
        active_sessions: 1,
        last_session_expires_at: 1_760_010_000,
        owned_artifacts: 2,
      },
      {
        username: 'operator-a',
        role: 'operator',
        active_sessions: 2,
        last_session_expires_at: 1_760_008_000,
        owned_artifacts: 5,
      },
      {
        username: 'viewer-a',
        role: 'viewer',
        active_sessions: 0,
        last_session_expires_at: null,
        owned_artifacts: 0,
      },
    ],
    summary: {
      total: 3,
      admin: 1,
      operator: 1,
      viewer: 1,
      active_sessions: 3,
    },
  };
}

function makeAuditPage(offset = 0, total = 30, search = '', event = ''): AdminAuditLogsResponse {
  const items =
    offset === 0
      ? [
          {
            id: 101,
            recorded_at: 1_760_000_450,
            actor: 'admin',
            event: event || 'account_role_updated',
            target: search || 'operator-a',
          },
          {
            id: 100,
            recorded_at: 1_760_000_300,
            actor: 'admin',
            event: event || 'session_pruned',
            target: search || 'expired_sessions',
          },
        ]
      : [
          {
            id: 75,
            recorded_at: 1_759_999_000,
            actor: 'admin',
            event: event || 'db_checkpoint',
            target: search || 'wal',
          },
        ];

  return {
    items,
    total,
    limit: 25,
    offset,
    has_more: offset + 25 < total,
  };
}

function renderWorkspace(node: React.ReactNode, initialEntries: string[] = ['/admin']) {
  return render(
    <ThemeProvider>
      <AuthProvider>
        <MemoryRouter initialEntries={initialEntries}>{node}</MemoryRouter>
      </AuthProvider>
    </ThemeProvider>,
  );
}

describe('M9.16 Admin & System Health Workspace', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it.each(['operator', 'viewer'] as const)(
    'enforces fail-closed 403 UI for %s role with zero /api/admin/* fetches and hides admin sidebar link',
    async (role) => {
      const getSpy = vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
        if (url.endsWith('/api/auth/session')) return makeAccount(role) as never;
        return [] as never;
      });

      renderWorkspace(
        <ProductShell>
          <Routes>
            <Route path="/admin" element={<AdminWorkspace />} />
          </Routes>
        </ProductShell>,
        ['/admin'],
      );

      expect(await screen.findByTestId('admin-forbidden')).toBeInTheDocument();
      expect(screen.getByText(/Administrator access required/i)).toBeInTheDocument();
      expect(screen.getByText('403 Forbidden')).toBeInTheDocument();
      expect(screen.queryByRole('link', { name: 'Administration' })).not.toBeInTheDocument();

      const adminCalls = getSpy.mock.calls.filter(([url]) => String(url).startsWith('/api/admin/'));
      expect(adminCalls).toHaveLength(0);
    },
  );

  it('renders degraded/unavailable metrics honestly as Unavailable instead of 0 and switches tabs cleanly', async () => {
    const overview = makeDegradedOverview();
    const accounts = makeAccountsResponse();

    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('admin') as never;
      if (url === '/api/admin/overview') return overview as never;
      if (url === '/api/admin/accounts') return accounts as never;
      if (url.startsWith('/api/admin/audit-logs')) return makeAuditPage(0) as never;
      return [] as never;
    });

    renderWorkspace(
      <ProductShell>
        <Routes>
          <Route path="/admin" element={<AdminWorkspace />} />
        </Routes>
      </ProductShell>,
      ['/admin'],
    );

    expect(await screen.findByRole('link', { name: 'Administration' })).toHaveAttribute('href', '/admin');
    expect(await screen.findByTestId('admin-workspace')).toBeInTheDocument();
    expect(await screen.findByText('Degraded')).toBeInTheDocument();
    expect(screen.getByText('GPU telemetry unavailable on host')).toBeInTheDocument();
    expect(screen.getByText(/Shared host CPU\/RAM and single Python API process RSS\/VRAM/i)).toBeInTheDocument();

    // Null metrics must show "Unavailable" rather than 0 / 0%
    const unavailableNodes = screen.getAllByText('Unavailable');
    expect(unavailableNodes.length).toBeGreaterThanOrEqual(8);
    expect(screen.queryByText('0.0%')).not.toBeInTheDocument();

    // Dependency & checkpoint availability
    expect(screen.getByText('psutil')).toBeInTheDocument();
    expect(screen.getByText('CSRNet Density')).toBeInTheDocument();

    // Switch to Cameras & Workers tab
    fireEvent.click(screen.getByRole('tab', { name: /Cameras & Workers/i }));
    expect(await screen.findByText('concourse_peak.mp4')).toBeInTheDocument();
    expect(screen.getByText('North Gate')).toBeInTheDocument();
    expect(screen.getByText('South Concourse')).toBeInTheDocument();
    expect(screen.getByText('Maintenance Bay')).toBeInTheDocument();

    // Filter cameras by Stale and confirm stale cameras remain stoppable
    fireEvent.click(screen.getByRole('button', { name: /Stale \(1\)/i }));
    expect(screen.getByText('South Concourse')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Stop session/i })).toBeEnabled();
    expect(screen.queryByText('North Gate')).not.toBeInTheDocument();

    // Switch to Users & Roles tab
    fireEvent.click(screen.getByRole('tab', { name: /Users & Roles/i }));
    expect(await screen.findByText('Registered accounts & active sessions')).toBeInTheDocument();
    expect(screen.getByText('operator-a')).toBeInTheDocument();

    // Switch to Audit Logs & Errors tab
    fireEvent.click(screen.getByRole('tab', { name: /Audit Logs & Errors/i }));
    expect(await screen.findByText(/psutil missing; host CPU and RAM telemetry degraded/i)).toBeInTheDocument();
    expect(await screen.findByText('account_role_updated')).toBeInTheDocument();
  });

  it('executes operational actions, account CRUD, role update, session revocation, and audit log pagination', async () => {
    const overview = makeDegradedOverview();
    const accounts = makeAccountsResponse();

    const getSpy = vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('admin') as never;
      if (url === '/api/admin/overview') return overview as never;
      if (url === '/api/admin/accounts') return accounts as never;
      if (url.startsWith('/api/admin/audit-logs')) {
        const parsed = new URL(url, 'http://localhost');
        const offset = Number(parsed.searchParams.get('offset') ?? '0');
        const search = parsed.searchParams.get('search') ?? '';
        const event = parsed.searchParams.get('event') ?? '';
        return makeAuditPage(offset, 30, search, event) as never;
      }
      return [] as never;
    });

    const postSpy = vi.spyOn(apiClient, 'post').mockImplementation(async (url: string, data?: unknown) => {
      if (url === '/api/admin/actions/prune_expired_sessions') {
        return {
          action: 'prune_expired_sessions',
          status: 'ok',
          detail: 'Pruned 2 expired session(s).',
          affected_count: 2,
        } as never;
      }
      if (url === '/api/admin/actions/cancel_offline_job') {
        return {
          action: 'cancel_offline_job',
          status: 'ok',
          detail: 'Cancelled offline job job-active-1.',
          affected_count: 1,
        } as never;
      }
      if (url === '/api/admin/actions/stop_camera_session') {
        return {
          action: 'stop_camera_session',
          status: 'ok',
          detail: 'Stopped camera session cam-active.',
          affected_count: 1,
        } as never;
      }
      if (url === '/api/admin/accounts') {
        void data;
        return undefined as never;
      }
      return {} as never;
    });

    const patchSpy = vi.spyOn(apiClient, 'patch').mockResolvedValue({
      username: 'operator-a',
      role: 'viewer',
      sessions_revoked: 2,
    } as never);

    const deleteSpy = vi.spyOn(apiClient, 'delete').mockResolvedValue(undefined as never);

    renderWorkspace(<AdminWorkspace />);
    await screen.findByText('Administration & System Health');

    // Safe operational action: prune_expired_sessions
    fireEvent.click(screen.getByRole('button', { name: /Prune expired sessions/i }));
    await waitFor(() =>
      expect(postSpy).toHaveBeenCalledWith(
        '/api/admin/actions/prune_expired_sessions',
        {},
        undefined,
        undefined,
      ),
    );
    const pruneStatus = await screen.findByText(/Pruned 2 expired session\(s\)\. \(affected: 2\)/i);
    expect(pruneStatus).toHaveAttribute('role', 'status');

    // Worker & camera actions
    fireEvent.click(screen.getByRole('tab', { name: /Cameras & Workers/i }));
    fireEvent.click(await screen.findByRole('button', { name: /Cancel job/i }));
    await waitFor(() =>
      expect(postSpy).toHaveBeenCalledWith(
        '/api/admin/actions/cancel_offline_job',
        { target_id: 'job-active-1' },
        undefined,
        undefined,
      ),
    );

    const northGateRow = screen.getByText('North Gate').closest('tr')!;
    fireEvent.click(within(northGateRow).getByRole('button', { name: /Stop session/i }));
    await waitFor(() =>
      expect(postSpy).toHaveBeenCalledWith(
        '/api/admin/actions/stop_camera_session',
        { target_id: 'cam-active' },
        undefined,
        undefined,
      ),
    );

    // Users & Roles tab: validation + create + role patch + revoke sessions
    fireEvent.click(screen.getByRole('tab', { name: /Users & Roles/i }));
    await screen.findByRole('heading', { name: 'Create account' });

    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'operator-b' } });
    fireEvent.change(screen.getByLabelText(/Password/i), { target: { value: 'short' } });
    fireEvent.click(screen.getByRole('button', { name: /Create account/i }));
    expect(await screen.findByRole('alert')).toHaveTextContent(/at least 12 characters/i);

    fireEvent.change(screen.getByLabelText(/Password/i), { target: { value: 'SecurePassword123!' } });
    fireEvent.click(screen.getByRole('button', { name: /Create account/i }));
    await waitFor(() =>
      expect(postSpy).toHaveBeenCalledWith(
        '/api/admin/accounts',
        { username: 'operator-b', role: 'operator', password: 'SecurePassword123!' },
        undefined,
        undefined,
      ),
    );
    const createdStatus = await screen.findByText(/Created account "operator-b"/i);
    expect(createdStatus).toHaveAttribute('role', 'status');

    // Self role change & revoke disabled
    const adminRow = screen.getByLabelText('Role for admin').closest('tr')!;
    expect(within(adminRow).getByLabelText('Role for admin')).toBeDisabled();
    expect(within(adminRow).getByRole('button', { name: /Update role/i })).toBeDisabled();
    expect(within(adminRow).getByRole('button', { name: /Revoke sessions/i })).toBeDisabled();

    // Update role on operator-a
    const opRow = screen.getByLabelText('Role for operator-a').closest('tr')!;
    fireEvent.change(within(opRow).getByLabelText('Role for operator-a'), { target: { value: 'viewer' } });
    fireEvent.click(within(opRow).getByRole('button', { name: /Update role/i }));
    await waitFor(() =>
      expect(patchSpy).toHaveBeenCalledWith(
        '/api/admin/accounts/operator-a/role',
        { role: 'viewer' },
        undefined,
      ),
    );
    const roleStatus = await screen.findByText(/Revoked 2 active session\(s\)/i);
    expect(roleStatus).toHaveAttribute('role', 'status');

    // Revoke sessions on operator-a
    fireEvent.click(within(opRow).getByRole('button', { name: /Revoke sessions/i }));
    await waitFor(() =>
      expect(deleteSpy).toHaveBeenCalledWith('/api/admin/accounts/operator-a/sessions', undefined),
    );

    // Audit Logs & Errors tab: search + pagination
    fireEvent.click(screen.getByRole('tab', { name: /Audit Logs & Errors/i }));
    expect(await screen.findByText(/Showing 1–2 of 30/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Next' }));
    await waitFor(() =>
      expect(getSpy).toHaveBeenCalledWith(
        expect.stringContaining('/api/admin/audit-logs?search=&event=&actor=&limit=25&offset=25'),
        expect.any(AbortSignal),
      ),
    );
    expect(await screen.findByText('db_checkpoint')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Previous' }));
    await waitFor(() =>
      expect(getSpy).toHaveBeenCalledWith(
        expect.stringContaining('/api/admin/audit-logs?search=&event=&actor=&limit=25&offset=0'),
        expect.any(AbortSignal),
      ),
    );
    expect(await screen.findByText('account_role_updated')).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Search audit logs'), { target: { value: 'cam-1' } });
    fireEvent.change(screen.getByLabelText('Event filter'), { target: { value: 'camera_stopped' } });
    await waitFor(() =>
      expect(getSpy).toHaveBeenCalledWith(
        expect.stringContaining('/api/admin/audit-logs?search=cam-1&event=camera_stopped&actor=&limit=25&offset=0'),
        expect.any(AbortSignal),
      ),
    );
  });

  it('surfaces backend API failures clearly via accessible alerts', async () => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('admin') as never;
      if (url === '/api/admin/overview') throw new Error('Backend diagnostics probe timed out');
      if (url === '/api/admin/accounts') throw new Error('Accounts database locked');
      return [] as never;
    });

    renderWorkspace(<AdminWorkspace />);
    const alerts = await screen.findAllByRole('alert');
    expect(alerts.some((el) => /Backend diagnostics probe timed out/i.test(el.textContent ?? ''))).toBe(true);
  });

  it('renders Open Administration Workspace link in SettingsPage only for admin users', async () => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('admin') as never;
      return {} as never;
    });
    vi.spyOn(apiClient, 'getHealth').mockResolvedValue({ status: 'ok', version: '0.9.16', timestamp: '2026-01-01' });
    vi.spyOn(apiClient, 'getLive').mockResolvedValue({ status: 'alive' });
    vi.spyOn(apiClient, 'getReady').mockResolvedValue({ status: 'ready', device: 'cpu', model_loaded: true });
    vi.spyOn(apiClient, 'getVersion').mockResolvedValue({ api_version: '0.9.16', engine_version: '0.9.16' });
    vi.spyOn(apiClient, 'getSystemDiagnostics').mockResolvedValue({
      device: { selected_device: 'cpu', cuda_available: false },
      persisted_job_count: 0,
      checkpoints: [],
      samples: [],
    } as never);

    renderWorkspace(<SettingsPage />, ['/settings']);
    const adminLink = await screen.findByRole('link', { name: /Open Administration Workspace/i });
    expect(adminLink).toHaveAttribute('href', '/admin');
  });

  it('hides Open Administration Workspace link in SettingsPage for non-admin users', async () => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
      return {} as never;
    });
    vi.spyOn(apiClient, 'getHealth').mockResolvedValue({ status: 'ok', version: '0.9.16', timestamp: '2026-01-01' });
    vi.spyOn(apiClient, 'getLive').mockResolvedValue({ status: 'alive' });
    vi.spyOn(apiClient, 'getReady').mockResolvedValue({ status: 'ready', device: 'cpu', model_loaded: true });
    vi.spyOn(apiClient, 'getVersion').mockResolvedValue({ api_version: '0.9.16', engine_version: '0.9.16' });
    vi.spyOn(apiClient, 'getSystemDiagnostics').mockResolvedValue({
      device: { selected_device: 'cpu', cuda_available: false },
      persisted_job_count: 0,
      checkpoints: [],
      samples: [],
    } as never);

    renderWorkspace(<SettingsPage />, ['/settings']);
    await screen.findByTestId('settings-page');
    expect(screen.queryByRole('link', { name: /Open Administration Workspace/i })).not.toBeInTheDocument();
  });
});
