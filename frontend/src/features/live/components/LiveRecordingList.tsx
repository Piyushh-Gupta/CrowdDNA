import { Link } from 'react-router-dom';
import { useState } from 'react';
import { apiClient } from '../../../api/client';
import { useAuth } from '../../../providers/AuthProvider';
import { sessionPath, type LiveSnapshot } from '../api';
import '../pages/live.css';

export function LiveRecordingList({ sessions }: { sessions: LiveSnapshot[] }) {
  const { account } = useAuth();
  const [removed, setRemoved] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const recorded = sessions.filter((session) => session.recording.exports_ready && !removed.includes(session.id));
  if (!recorded.length) return null;

  async function remove(session: LiveSnapshot) {
    if (!window.confirm('Delete this recording and its exports?')) return;
    setBusy(true);
    setError('');
    try {
      await apiClient.delete(sessionPath(session.id) + '/recording');
      setRemoved((current) => [...current, session.id]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The recording could not be deleted.');
    } finally {
      setBusy(false);
    }
  }
  return (
    <section className="surface-panel live-panel" aria-label="Live recordings">
      <h2>Live recordings</h2>
      {error && <p className="callout callout-warning" role="alert">{error}</p>}
      <ul className="live-list">
        {recorded.map((session) => (
          <li key={session.id}>
            <Link to={`/live?session=${session.id}`}>{session.source.id}</Link>
            <span>{session.config.counting_mode.replaceAll('_', ' ')} · {session.metrics.analyzed_frames ?? 0} observations</span>
            {account && account.role !== 'viewer' && <button className="btn btn-secondary btn-sm" type="button" disabled={busy} onClick={() => void remove(session)}>Delete recording</button>}
          </li>
        ))}
      </ul>
    </section>
  );
}
