import { useState, type FormEvent, type ReactNode } from 'react';
import { useAuth } from '../../providers/AuthProvider';

export function SignInGate({ children }: { children: ReactNode }) {
  const { account, loading, login } = useAuth();
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  if (loading) return <main className="main-layout" aria-busy="true">Checking session…</main>;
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
    <main className="main-layout" style={{ padding: '48px 20px' }}>
      <form className="card" style={{ maxWidth: 420, padding: 28, margin: '0 auto', display: 'grid', gap: 12 }} onSubmit={submit}>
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
