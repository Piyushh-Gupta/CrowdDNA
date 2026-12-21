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
  const recorded = sessions.filter((session) => Boolean(session?.recording?.exports_ready) && !removed.includes(session.id));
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
            <div>
              <Link to={`/monitoring?source=camera&session=${session.id}`} style={{ fontWeight: 600 }}>{session?.source?.id ?? session.id.slice(0, 8)}</Link>
              <div className="live-muted" style={{ marginTop: '2px' }}>
                {(session?.config?.counting_mode ?? 'discrete_tracking').replaceAll('_', ' ')} · {session?.metrics?.analyzed_frames ?? 0} observations
              </div>
            </div>
            <div className="live-actions">
              <Link className="btn btn-secondary btn-sm" to={`/analytics?session=${session.id}`}>Analytics</Link>
              <Link className="btn btn-secondary btn-sm" to={`/reports?session=${session.id}`}>Report</Link>
              {account && account.role !== 'viewer' && <button className="btn btn-outline btn-sm" type="button" disabled={busy} onClick={() => void remove(session)}>Delete recording</button>}
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
