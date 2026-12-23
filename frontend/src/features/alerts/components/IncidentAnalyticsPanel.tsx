import { useEffect, useState } from 'react';
import { useAuth } from '../../../providers/AuthProvider';
import {
  getIncidentAnalytics,
  getNotificationPreferences,
  updateNotificationPreferences,
} from '../api';
import type {
  AlertAnalyticsSummary,
  AlertSeverity,
  EvidenceClassification,
  NotificationPreferences,
} from '../types';

function formatStat(val: number | null | undefined): string {
  if (val == null || !Number.isFinite(val)) return '—';
  return `${val.toFixed(1)}s`;
}

export function IncidentAnalyticsPanel({ refreshToken = 0 }: { refreshToken?: number }) {
  const { account } = useAuth();
  const canWrite = account?.role === 'admin' || account?.role === 'operator';

  const [summary, setSummary] = useState<AlertAnalyticsSummary | null>(null);
  const [prefs, setPrefs] = useState<NotificationPreferences | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [statusMsg, setStatusMsg] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    Promise.all([
      getIncidentAnalytics({}, controller.signal),
      getNotificationPreferences(controller.signal),
    ])
      .then(([analyticsData, prefData]) => {
        setSummary(analyticsData);
        setPrefs(prefData);
      })
      .catch(() => {})
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [refreshToken]);

  async function savePrefs() {
    if (!prefs || !canWrite) return;
    setSaving(true);
    setStatusMsg('');
    try {
      const updated = await updateNotificationPreferences(prefs);
      setPrefs(updated);
      setStatusMsg('Notification preferences updated.');
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Unable to save preferences.');
    } finally {
      setSaving(false);
    }
  }

  function toggleClassification(cls: EvidenceClassification) {
    if (!prefs || !canWrite) return;
    const exists = prefs.enabled_classifications.includes(cls);
    const next = exists
      ? prefs.enabled_classifications.filter((c) => c !== cls)
      : [...prefs.enabled_classifications, cls];
    setPrefs({ ...prefs, enabled_classifications: next });
  }

  return (
    <div className="alerts-shell" data-testid="incident-analytics-panel">
      <div>
        <h2 style={{ margin: '0 0 2px' }}>Response Analytics &amp; Notification Preferences</h2>
        <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--muted)' }}>
          Workflow response metrics use logged transition timestamps only; unmeasured windows display
          as —.
        </p>
      </div>

      {loading ? (
        <div className="empty-state">Loading incident response metrics…</div>
      ) : (
        summary && (
          <section className="panel" aria-label="Incident KPI summary">
            <div className="alerts-kpi-row">
              <div className="alerts-kpi">
                <small>Total incidents</small>
                <strong>{summary.total_incidents}</strong>
              </div>
              <div className="alerts-kpi">
                <small>Open / Active</small>
                <strong>
                  {summary.open_count + summary.acknowledged_count + summary.investigating_count}
                </strong>
              </div>
              <div className="alerts-kpi">
                <small>Resolved / Dismissed</small>
                <strong>{summary.resolved_count + summary.dismissed_count}</strong>
              </div>
              <div className="alerts-kpi">
                <small>Mean time to ack</small>
                <strong>{formatStat(summary.mean_ack_s)}</strong>
              </div>
              <div className="alerts-kpi">
                <small>P95 time to ack</small>
                <strong>{formatStat(summary.p95_ack_s)}</strong>
              </div>
              <div className="alerts-kpi">
                <small>Median resolution</small>
                <strong>{formatStat(summary.median_resolve_s)}</strong>
              </div>
            </div>
            {summary.disclosures.length > 0 && (
              <div className="alerts-disclosure" style={{ marginTop: '12px' }}>
                {summary.disclosures.join(' ')}
              </div>
            )}
          </section>
        )
      )}

      {prefs && (
        <section className="panel alerts-drawer" aria-label="Notification preferences">
          <h3 style={{ margin: 0 }}>In-App Notification Preferences</h3>
          <div className="alerts-form-grid">
            <label className="alerts-field">
              Minimum severity
              <select
                disabled={!canWrite}
                value={prefs.min_severity}
                onChange={(e) =>
                  setPrefs({ ...prefs, min_severity: e.target.value as AlertSeverity })
                }
              >
                <option value="info">Info</option>
                <option value="warning">Warning</option>
                <option value="critical">Critical</option>
              </select>
            </label>
          </div>
          <div style={{ display: 'grid', gap: '8px', fontSize: '0.82rem' }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <input
                type="checkbox"
                disabled={!canWrite}
                checked={prefs.include_experimental}
                onChange={(e) => setPrefs({ ...prefs, include_experimental: e.target.checked })}
              />
              Opt in to experimental indicator notifications (unvalidated behavioral alerts)
            </label>
            <label style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <input
                type="checkbox"
                disabled={!canWrite}
                checked={prefs.quiet_hours_enabled}
                onChange={(e) => setPrefs({ ...prefs, quiet_hours_enabled: e.target.checked })}
              />
              Quiet mode (suppress non-critical in-app alerts)
            </label>
            <div className="alerts-badges" style={{ marginTop: '4px' }}>
              {(
                [
                  'validated_measurement_rule',
                  'correlated_temporal_evidence',
                  'operator_confirmed_incident',
                  'experimental_indicator',
                ] as EvidenceClassification[]
              ).map((cls) => (
                <label
                  key={cls}
                  className="alerts-badge"
                  style={{ cursor: canWrite ? 'pointer' : 'default', gap: '6px' }}
                >
                  <input
                    type="checkbox"
                    disabled={!canWrite}
                    checked={prefs.enabled_classifications.includes(cls)}
                    onChange={() => toggleClassification(cls)}
                  />
                  {cls.replace(/_/g, ' ')}
                </label>
              ))}
            </div>
          </div>
          {statusMsg && (
            <p className="status-banner" role="status">
              {statusMsg}
            </p>
          )}
          {canWrite && (
            <div className="alerts-actions-bar">
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={saving}
                onClick={() => void savePrefs()}
              >
                Save preferences
              </button>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
