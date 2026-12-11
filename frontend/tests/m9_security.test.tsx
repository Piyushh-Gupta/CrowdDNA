import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { useEffect } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { useQueryClient, type QueryClient } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../src/api/client';
import { requestInterceptor, responseInterceptor, setCsrf } from '../src/api/interceptors';
import { Header } from '../src/components/layout/Header';
import { SignInGate } from '../src/features/auth/SignInGate';
import JobHistoryPage from '../src/features/history/pages';
import LiveMonitorPage from '../src/features/live/pages';
import { SettingsPage } from '../src/features/settings/pages';
import { AuthProvider, type Account, useAuth } from '../src/providers/AuthProvider';
import { QueryProvider } from '../src/providers/QueryProvider';

function makeAccount(username: string, role: Account['role'], ttlSeconds = 300): Account {
  return {
    username,
    role,
    expires_at: Math.floor(Date.now() / 1000) + ttlSeconds,
    csrf: `${username}-csrf-token`,
  };
}

describe('M9 frontend authentication, role controls, session expiry and cache isolation', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    setCsrf(null);
    window.localStorage.clear();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    setCsrf(null);
  });

  it('normalizes credentials, removes legacy localStorage tokens and reports login failure', async () => {
    window.localStorage.setItem('crowd_dna_token', 'stale-token');
    window.localStorage.setItem('crowddna_recent_jobs', '["legacy"]');
    vi.spyOn(apiClient, 'get').mockRejectedValue(new Error('Authentication required.'));
    const postSpy = vi.spyOn(apiClient, 'post').mockRejectedValueOnce(new Error('Invalid credentials.'));

    render(<AuthProvider><SignInGate><div>Workspace</div></SignInGate></AuthProvider>);

    const accountInput = await screen.findByLabelText('Account');
    const passwordInput = screen.getByLabelText('Password') as HTMLInputElement;
    fireEvent.change(accountInput, { target: { value: '  Operator.One ' } });
    fireEvent.change(passwordInput, { target: { value: 'wrong-passphrase-123' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }));

    expect(await screen.findByRole('alert')).toHaveTextContent('Invalid credentials.');
    expect(postSpy).toHaveBeenCalledWith('/api/auth/login', {
      username: 'operator.one',
      password: 'wrong-passphrase-123',
    });
    expect(passwordInput.value).toBe('');
    expect(window.localStorage.getItem('crowd_dna_token')).toBeNull();
    expect(window.localStorage.getItem('crowddna_recent_jobs')).toBeNull();
  });

  it('sends cookies and CSRF only on state-changing requests and emits session-expired on 401', async () => {
    setCsrf('csrf-abc');
    const safeReq = requestInterceptor({ method: 'GET' });
    expect(safeReq.credentials).toBe('include');
    expect(new Headers(safeReq.headers).get('X-CrowdDNA-CSRF')).toBeNull();

    const unsafeReq = requestInterceptor({ method: 'POST' });
    expect(unsafeReq.credentials).toBe('include');
    expect(new Headers(unsafeReq.headers).get('X-CrowdDNA-CSRF')).toBe('csrf-abc');

    const expiredListener = vi.fn();
    window.addEventListener('crowddna:session-expired', expiredListener);
    const unauthorized = new Response(
      JSON.stringify({ detail: 'Authentication required.', error: 'Unauthorized', status_code: 401 }),
      { status: 401, headers: { 'Content-Type': 'application/json' } },
    );

    await expect(responseInterceptor(unauthorized)).rejects.toThrow('Authentication required.');
    expect(expiredListener).toHaveBeenCalledTimes(1);
    window.removeEventListener('crowddna:session-expired', expiredListener);
  });

  it('enforces role controls across Header, Settings, LiveMonitor and JobHistory', async () => {
    const sampleJob = {
      job_id: 'job-owned-1',
      status: 'completed',
      source_filename: 'clip.mp4',
      counting_mode: 'discrete_tracking',
      created_at: '2026-12-08T10:00:00Z',
    };
    const mockByRole = (account: Account) => {
      vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
        if (url === '/api/auth/session') return account as never;
        if (url === '/api/live/sources') return [{ id: 'sample.mp4', kind: 'replay' }] as never;
        if (url === '/api/live/sessions') return [] as never;
        if (url === '/jobs') return [sampleJob] as never;
        if (url === '/api/admin/operations') {
          return {
            queue: { pending: 0, capacity: 8 },
            storage: { used_bytes: 0, quota_bytes: 1024 * 1024, available_bytes: 1024 * 1024 },
            http: { requests: 1, errors: 0 },
            retention_candidates: [],
          } as never;
        }
        return {} as never;
      });
      vi.spyOn(apiClient, 'listJobs').mockResolvedValue([sampleJob] as never);
      vi.spyOn(apiClient, 'getHealth').mockResolvedValue({ status: 'healthy', timestamp: '2026-12-08T10:00:00Z', version: '1.0.0' });
      vi.spyOn(apiClient, 'getLive').mockResolvedValue({ status: 'alive' });
      vi.spyOn(apiClient, 'getReady').mockResolvedValue({ status: 'ready', model_loaded: false, device: 'cpu' });
      vi.spyOn(apiClient, 'getVersion').mockResolvedValue({ api_version: '1.0.0', engine_version: '1.0.0' });
      vi.spyOn(apiClient, 'getSystemDiagnostics').mockRejectedValue(new Error('forbidden'));
    };

    mockByRole(makeAccount('viewer-1', 'viewer'));
    const viewerView = render(
      <MemoryRouter>
        <AuthProvider>
          <Header />
          <SettingsPage />
          <LiveMonitorPage />
          <JobHistoryPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    expect(await screen.findByRole('button', { name: 'Sign out · viewer' })).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Analyze Video' })).not.toBeInTheDocument();
    expect(screen.queryByRole('region', { name: 'Operations and storage' })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Start' })).toBeDisabled();
    expect(await screen.findByRole('button', { name: 'Purge' })).toBeDisabled();
    viewerView.unmount();

    vi.restoreAllMocks();
    mockByRole(makeAccount('admin-1', 'admin'));
    render(
      <MemoryRouter>
        <AuthProvider>
          <Header />
          <SettingsPage />
          <LiveMonitorPage />
          <JobHistoryPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    expect(await screen.findByRole('button', { name: 'Sign out · admin' })).toBeVisible();
    expect(screen.getByRole('button', { name: 'Analyze Video' })).toBeEnabled();
    expect(screen.getByRole('region', { name: 'Operations and storage' })).toBeVisible();
    expect(screen.getByRole('button', { name: 'Start' })).toBeEnabled();
    expect(await screen.findByRole('button', { name: 'Purge' })).toBeEnabled();
  });

  it('expires an active session when its expires_at deadline is reached', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.spyOn(apiClient, 'get').mockResolvedValue(makeAccount('operator-1', 'operator', 2));

    render(<AuthProvider><SignInGate><div>Active Workspace</div></SignInGate></AuthProvider>);

    expect(await screen.findByText('Active Workspace')).toBeVisible();
    expect(requestInterceptor({ method: 'POST' }).headers).toBeDefined();
    expect(new Headers(requestInterceptor({ method: 'POST' }).headers).get('X-CrowdDNA-CSRF')).toBe('operator-1-csrf-token');

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2500);
    });

    expect(await screen.findByRole('heading', { name: 'Sign in to CrowdDNA' })).toBeVisible();
    expect(new Headers(requestInterceptor({ method: 'POST' }).headers).get('X-CrowdDNA-CSRF')).toBeNull();
  });

  it('isolates cached query data across different users after logout or session revocation', async () => {
    const captured: { user: string | undefined; client: QueryClient }[] = [];
    function Probe() {
      const { account, logout } = useAuth();
      const client = useQueryClient();
      useEffect(() => {
        captured.push({ user: account?.username, client });
      }, [account?.username, client]);
      return (
        <div>
          <span>user:{account?.username}</span>
          <button onClick={() => void logout()}>Sign out</button>
        </div>
      );
    }

    vi.spyOn(apiClient, 'get').mockResolvedValue(makeAccount('alice', 'operator'));
    vi.spyOn(apiClient, 'post').mockImplementation(async (path, body) => {
      if (path === '/api/auth/login') {
        const username = (body as { username: string }).username;
        return makeAccount(username, 'admin') as never;
      }
      return undefined as never;
    });

    render(
      <AuthProvider>
        <SignInGate>
          <QueryProvider>
            <Probe />
          </QueryProvider>
        </SignInGate>
      </AuthProvider>,
    );

    expect(await screen.findByText('user:alice')).toBeVisible();
    await waitFor(() => expect(captured).toHaveLength(1));
    captured[0].client.setQueryData(['jobs', 'alice'], [{ id: 'secret-alice-job' }]);

    fireEvent.click(screen.getByRole('button', { name: 'Sign out' }));
    fireEvent.change(await screen.findByLabelText('Account'), { target: { value: 'bob' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'bob-strong-passphrase' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }));

    expect(await screen.findByText('user:bob')).toBeVisible();
    await waitFor(() => expect(captured).toHaveLength(2));
    expect(captured[1].client).not.toBe(captured[0].client);
    expect(captured[1].client.getQueryData(['jobs', 'alice'])).toBeUndefined();
  });
});
