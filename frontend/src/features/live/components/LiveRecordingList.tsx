import { Link } from 'react-router-dom';
import type { LiveSnapshot } from '../api';
import '../pages/live.css';

export function LiveRecordingList({ sessions }: { sessions: LiveSnapshot[] }) {
  const recorded = sessions.filter((session) => session.recording.exports_ready);
  if (!recorded.length) return null;
  return (
    <section className="surface-panel live-panel" aria-label="Live recordings">
      <h2>Live recordings</h2>
      <ul className="live-list">
        {recorded.map((session) => (
          <li key={session.id}>
            <Link to={`/live?session=${session.id}`}>{session.source.id}</Link>
            <span>{session.config.counting_mode.replaceAll('_', ' ')} · {session.metrics.analyzed_frames ?? 0} observations</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
