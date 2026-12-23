import { Link } from 'react-router-dom';
import { VENUE_MONITORING_NOTICE, type VenueMonitoringSnapshot } from '../types';

interface VenueMonitoringPanelProps {
  venueId: string;
  floorId?: string;
  eventId?: string;
  snapshot: VenueMonitoringSnapshot | null;
  loading: boolean;
  nowMs?: number;
  snapshotLoadedAtMs?: number | null;
  onRefresh: () => void;
}

function formatObservedTime(epochSeconds?: number | null): string {
  if (epochSeconds == null) return 'Never observed';
  return new Date(epochSeconds * 1000).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

function buildScopeQuery(venueId: string, floorId?: string, eventId?: string): string {
  const params = new URLSearchParams();
  if (venueId) params.set('venue_id', venueId);
  if (floorId) params.set('floor_id', floorId);
  if (eventId) params.set('event_id', eventId);
  const qs = params.toString();
  return qs ? `?${qs}` : '';
}

export function VenueMonitoringPanel({
  venueId,
  floorId,
  eventId,
  snapshot,
  loading,
  nowMs,
  snapshotLoadedAtMs = null,
  onRefresh,
}: VenueMonitoringPanelProps) {
  const scopeQs = buildScopeQuery(venueId, floorId, eventId);
  const entries = snapshot?.cameras ?? [];
  const noticeText = snapshot?.notice || VENUE_MONITORING_NOTICE;
  const floorById = new Map((snapshot?.floors ?? []).map((f) => [f.id, f]));

  return (
    <section
      className="panel"
      aria-label="Venue monitoring snapshot"
      data-testid="venue-monitoring-panel"
    >
      <div className="panel-heading">
        <div>
          <h3>Venue Per-Camera Monitoring</h3>
          <p>
            Independent per-camera live status and calibration provenance. Multi-camera counts are
            never summed.
          </p>
        </div>
        <div className="venue-btn-row">
          <Link className="btn btn-secondary btn-sm" to={`/wall${scopeQs}`}>
            Open in Camera Wall
          </Link>
          <Link className="btn btn-secondary btn-sm" to={`/cameras${scopeQs}`}>
            View Filtered Cameras
          </Link>
          <button type="button" className="btn btn-secondary btn-sm" onClick={onRefresh}>
            Refresh telemetry
          </button>
        </div>
      </div>

      <div className="callout callout-info" role="note" data-testid="venue-scientific-notice">
        <strong>Scientific Guardrail:</strong> {noticeText}
      </div>

      {loading && !snapshot ? (
        <div className="empty-state" aria-busy="true">
          Loading venue monitoring snapshot…
        </div>
      ) : entries.length === 0 ? (
        <div className="empty-state">
          No assigned cameras in this venue scope yet. Assign cameras above to inspect live
          per-camera status.
        </div>
      ) : (
        <div className="venue-monitor-grid">
          {entries.map((entry) => {
            const cam = entry.camera;
            const obs = entry.latest_observation;
            const floor = floorById.get(entry.floor_id);
            const status = entry.camera_deleted ? 'disabled' : (cam?.status ?? 'registered');
            const isCalibrated = entry.calibration.calibrated;
            const rawFresh = Boolean(obs?.fresh ?? cam?.diagnostics.fresh);
            const ageMs = obs?.age_ms ?? cam?.diagnostics.age_ms ?? null;
            const staleAfterMs = Math.max(0.2, cam?.config.stale_after_s ?? 1.0) * 1000;
            const elapsedSinceFetchMs =
              nowMs != null && snapshotLoadedAtMs != null ? Math.max(0, nowMs - snapshotLoadedAtMs) : 0;
            const expiredByTimer =
              nowMs != null &&
              snapshotLoadedAtMs != null &&
              elapsedSinceFetchMs > staleAfterMs + (ageMs ?? 0) &&
              elapsedSinceFetchMs > staleAfterMs;
            const isFresh =
              rawFresh &&
              !expiredByTimer &&
              (status === 'streaming' || (cam == null && obs?.fresh === true));
            const observedCount = obs?.estimated_count ?? null;
            const analyzedFps = cam?.diagnostics.analyzed_fps ?? null;
            const sessionId = cam?.diagnostics.session_id ?? null;
            const lastObserved = obs?.captured_at ?? cam?.diagnostics.last_observed_at ?? null;
            const lastError = cam?.diagnostics.last_error ?? null;

            return (
              <article key={entry.assignment_id} className="venue-monitor-card">
                <div className="venue-monitor-head">
                  <div>
                    <strong>{entry.camera_name}</strong>
                    <small>
                      {cam ? `${cam.source_id} (${cam.source_kind})` : 'Deleted camera'}
                      {floor ? ` · L${floor.level_order} ${floor.name}` : ''}
                    </small>
                  </div>
                  <span className={`cam-pill ${status}`}>{status}</span>
                </div>

                <div className="venue-monitor-badges">
                  <span className={isCalibrated ? 'badge badge-safe' : 'badge badge-warning'}>
                    {isCalibrated ? 'Calibrated ground plane' : 'Uncalibrated image space'}
                  </span>
                  <span className={isFresh ? 'badge badge-info' : 'badge badge-neutral'}>
                    {isFresh ? 'Fresh stream' : 'Stale / Unobserved'}
                  </span>
                </div>

                <dl className="venue-monitor-stats">
                  <div>
                    <dt>Observed count (single camera)</dt>
                    <dd>{isFresh && observedCount != null ? observedCount : '—'}</dd>
                  </div>
                  <div>
                    <dt>Analyzed FPS</dt>
                    <dd>
                      {isFresh && analyzedFps != null ? `${analyzedFps.toFixed(1)} FPS` : '—'}
                    </dd>
                  </div>
                  <div>
                    <dt>Freshness age</dt>
                    <dd>
                      {isFresh && ageMs != null
                        ? `${ageMs.toFixed(0)} ms`
                        : obs || cam?.diagnostics.fresh === false
                          ? 'Unavailable (stale)'
                          : 'No active obs'}
                    </dd>
                  </div>
                  <div>
                    <dt>Session binding</dt>
                    <dd>{sessionId ?? 'Unbound'}</dd>
                  </div>
                  <div>
                    <dt>Last observed</dt>
                    <dd>{formatObservedTime(lastObserved)}</dd>
                  </div>
                  <div>
                    <dt>Calibration frame</dt>
                    <dd>{entry.calibration.frame}</dd>
                  </div>
                </dl>

                {lastError && (
                  <div className="callout callout-critical" role="alert">
                    {lastError}
                  </div>
                )}

                {cam && sessionId && (
                  <div className="venue-btn-row">
                    <Link
                      className="btn btn-secondary btn-sm"
                      to={`/monitoring?source=${encodeURIComponent(cam.source_kind === 'replay' ? 'replay' : 'camera')}&session=${encodeURIComponent(sessionId)}`}
                    >
                      Open stream review
                    </Link>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}

export default VenueMonitoringPanel;
