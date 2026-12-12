import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../src/api/client';
import { AuthProvider, useAuth } from '../src/providers/AuthProvider';
import { SignInGate } from '../src/features/auth/SignInGate';
import { useEffect } from 'react';
import { useQueryClient, type QueryClient } from '@tanstack/react-query';
import { QueryProvider } from '../src/providers/QueryProvider';

function Workspace() {
  const { account, logout } = useAuth();
  return <div>
    <h1>Workspace</h1>
    <p>{account?.role}</p>
    <button onClick={() => void logout()}>Sign out</button>
  </div>;
}

function mount() {
  return render(<AuthProvider><SignInGate><Workspace /></SignInGate></AuthProvider>);
}

const viewer = { username: 'viewer-test', role: 'viewer', expires_at: Date.now() / 1000 + 300, csrf: 'fixture-csrf' };

describe('Authenticated workspace routing', () => {
  beforeEach(() => {
    vi.spyOn(apiClient, 'get').mockRejectedValue(new Error('Authentication required.'));
    vi.spyOn(apiClient, 'post').mockImplementation(async (path) => (path.endsWith('/login') ? viewer : undefined) as never);
  });

  afterEach(() => vi.restoreAllMocks());

  it('shows a sign-in form before mounting the workspace', async () => {
    mount();
    expect(await screen.findByRole('heading', { name: 'Sign in to CrowdDNA' })).toBeVisible();
    expect(screen.queryByRole('heading', { name: 'Workspace' })).not.toBeInTheDocument();
  });

  it('renders the server role after login and clears the workspace on logout', async () => {
    mount();
    fireEvent.change(await screen.findByLabelText('Account'), { target: { value: 'viewer-test' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'local-fixture-password' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }));
    expect(await screen.findByRole('heading', { name: 'Workspace' })).toBeVisible();
    expect(screen.getByText('viewer')).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Sign out' }));
    expect(await screen.findByRole('heading', { name: 'Sign in to CrowdDNA' })).toBeVisible();
    expect(apiClient.post).toHaveBeenLastCalledWith('/api/auth/logout');
  });

  it('returns to sign-in when the API revokes the current session', async () => {
    vi.mocked(apiClient.get).mockResolvedValue(viewer);
    mount();
    await screen.findByRole('heading', { name: 'Workspace' });
    act(() => window.dispatchEvent(new Event('crowddna:session-expired')));
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Sign in to CrowdDNA' })).toBeVisible());
  });

  it('isolates cached artifact data across sign-ins on the same browser', async () => {
    const clients: QueryClient[] = [];
    function CaptureCache() {
      const client = useQueryClient();
      useEffect(() => { clients.push(client); }, [client]);
      return <Workspace />;
    }

    vi.mocked(apiClient.get).mockResolvedValue(viewer);
    render(<AuthProvider><SignInGate><QueryProvider><CaptureCache /></QueryProvider></SignInGate></AuthProvider>);
    await waitFor(() => expect(clients).toHaveLength(1));
    const first = clients[0];
    first.setQueryData(['owned-job'], 'first-session-data');
    fireEvent.click(screen.getByRole('button', { name: 'Sign out' }));
    fireEvent.change(await screen.findByLabelText('Account'), { target: { value: 'viewer-test' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'local-fixture-password' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }));
    await waitFor(() => expect(clients).toHaveLength(2));
    expect(clients[1]).not.toBe(first);
    expect(clients[1].getQueryData(['owned-job'])).toBeUndefined();
  });
});
