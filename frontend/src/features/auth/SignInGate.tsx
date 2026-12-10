import { useState, type FormEvent, type ReactNode } from 'react';
import { useAuth } from '../../providers/AuthProvider';

export function SignInGate({ children }: { children: ReactNode }) {
  const { account, loading, login } = useAuth();
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  if (loading) return <main className="m96-start" aria-busy="true"><span className="m96-mark" aria-hidden="true">◈</span><h1>CrowdDNA</h1><p>Checking session…</p></main>;
  if (account) return children;

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError('');
    try {
      await login(username.trim().toLowerCase(), password);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sign-in failed.');
    } finally {
      setPassword('');
      setBusy(false);
    }
  }

  return (
    <main className="m96-start">
      <form className="m96-panel m96-signin" onSubmit={submit}>
        <span className="m96-mark" aria-hidden="true">◈</span>
        <h1>Sign in to CrowdDNA</h1>
        <label htmlFor="account-name">Account</label>
        <input id="account-name" autoComplete="username" value={username} required maxLength={64} onChange={(event) => setUsername(event.target.value)} />
        <label htmlFor="account-password">Password</label>
        <input id="account-password" type="password" autoComplete="current-password" value={password} required maxLength={256} onChange={(event) => setPassword(event.target.value)} />
        {error && <p className="callout callout-warning" role="alert">{error}</p>}
        <button className="btn btn-primary" type="submit" disabled={busy}>{busy ? 'Signing in…' : 'Sign in'}</button>
      </form>
    </main>
  );
}
