import { useCallback, useEffect, useState } from 'react';
import { apiClient } from '../../../api/client';
import { useAuth } from '../../../providers/AuthProvider';
import { loadCameras } from '../../cameras/api';
import { createAlertRule, deleteAlertRule, listAlertRules, updateAlertRule } from '../api';
import type {
  AlertMetricKind,
  AlertOperator,
  AlertRule,
  AlertRuleScope,
  AlertSeverity,
} from '../types';

export function AlertRulesPanel() {
  const { account } = useAuth();
  const canWrite = account?.role === 'admin' || account?.role === 'operator';

  const [rules, setRules] = useState<AlertRule[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [statusMsg, setStatusMsg] = useState('');
  const [busyId, setBusyId] = useState('');
  const [createOpen, setCreateOpen] = useState(false);

  const [cameras, setCameras] = useState<Array<{ id: string; display_name: string }>>([]);
  const [venues, setVenues] = useState<Array<{ id: string; name: string }>>([]);

  const [name, setName] = useState('');
  const [scopeKind, setScopeKind] = useState<AlertRuleScope>('camera');
  const [cameraId, setCameraId] = useState('');
  const [venueId, setVenueId] = useState('');
  const [metricKind, setMetricKind] = useState<AlertMetricKind>('estimated_count');
  const [operator, setOperator] = useState<AlertOperator>('gte');
  const [thresholdValue, setThresholdValue] = useState('25');
  const [zoneId, setZoneId] = useState('');
  const [zoneName, setZoneName] = useState('');
  const [severity, setSeverity] = useState<AlertSeverity>('warning');
  const [persistenceS, setPersistenceS] = useState('2');
  const [hysteresisDelta, setHysteresisDelta] = useState('2');
  const [cooldownS, setCooldownS] = useState('30');
  const [requiresCalibration, setRequiresCalibration] = useState(false);

  const loadAll = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setError('');
    try {
      const data = await listAlertRules({}, signal);
      setRules(data ?? []);
    } catch (err) {
      if (!signal?.aborted) {
        setError(err instanceof Error ? err.message : 'Unable to load alert rules.');
      }
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadAll(controller.signal);
    loadCameras({}, controller.signal)
      .then((res) => {
        const list = Array.isArray(res?.cameras)
          ? res.cameras.map((c) => ({ id: c.id, display_name: c.display_name }))
          : [];
        setCameras(list);
        if (list.length > 0) setCameraId((prev) => prev || list[0].id);
      })
      .catch(() => {});
    apiClient
      .get<{ venues?: Array<{ id: string; name: string }> }>('/api/venues', controller.signal)
      .then((res) => {
        const list = Array.isArray(res?.venues) ? res.venues : [];
        setVenues(list);
        if (list.length > 0) setVenueId((prev) => prev || list[0].id);
      })
      .catch(() => {});
    return () => controller.abort();
  }, [loadAll]);

  async function handleCreate(e: React.FormEvent) {
    e.preventDefault();
    setStatusMsg('');
    setBusyId('create');
    try {
      const isExp =
        metricKind === 'experimental_indicator' || metricKind === 'predictive_anomaly';
      await createAlertRule({
        name: name.trim(),
        scope_kind: scopeKind,
        camera_id: scopeKind === 'camera' ? cameraId || null : null,
        venue_id: scopeKind === 'venue' ? venueId || null : null,
        zone_id: metricKind === 'zone_occupancy' ? zoneId.trim() || null : null,
        zone_name: metricKind === 'zone_occupancy' ? zoneName.trim() : '',
        metric_kind: metricKind,
        operator: isExp ? 'state_in' : operator === 'state_in' ? 'gte' : operator,
        threshold_value: isExp ? null : Number(thresholdValue),
        threshold_states: isExp ? ['HIGH', 'CRITICAL'] : [],
        severity,
        persistence_s: Number(persistenceS),
        hysteresis_delta: Number(hysteresisDelta),
        cooldown_s: Number(cooldownS),
        requires_calibration: requiresCalibration,
      });
      setName('');
      setCreateOpen(false);
      setStatusMsg('Alert rule saved and activated.');
      await loadAll();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Could not create alert rule.');
    } finally {
      setBusyId('');
    }
  }

  async function toggleEnabled(rule: AlertRule) {
    setBusyId(rule.id);
    setStatusMsg('');
    try {
      await updateAlertRule(rule.id, {
        expected_version: rule.version,
        enabled: !rule.enabled,
      });
      setStatusMsg(`Rule '${rule.name}' ${rule.enabled ? 'disabled' : 'enabled'}.`);
      await loadAll();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed to toggle rule.');
    } finally {
      setBusyId('');
    }
  }

  async function handleDelete(rule: AlertRule) {
    setBusyId(rule.id);
    setStatusMsg('');
    try {
      await deleteAlertRule(rule.id);
      setStatusMsg(`Deleted rule '${rule.name}'. Existing incident records were preserved.`);
      await loadAll();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed to delete rule.');
    } finally {
      setBusyId('');
    }
  }

  return (
    <div className="alerts-shell" data-testid="alert-rules-panel">
      <div className="alerts-subnav">
        <div>
          <h2 style={{ margin: '0 0 2px' }}>Alert Rules &amp; Hysteresis Policies</h2>
          <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--muted)' }}>
            Configure persistence, cooldown, deduplication, and calibration guards on validated or
            experimental metrics.
          </p>
        </div>
        {canWrite && (
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => setCreateOpen((v) => !v)}
          >
            {createOpen ? 'Cancel new rule' : 'Create alert rule'}
          </button>
        )}
      </div>

      {createOpen && canWrite && (
        <form className="panel alerts-drawer" onSubmit={(e) => void handleCreate(e)}>
          <h3 style={{ margin: 0 }}>New Alert Rule</h3>
          {(metricKind === 'experimental_indicator' || metricKind === 'predictive_anomaly') && (
            <div className="alerts-disclosure" role="note">
              Experimental or predictive indicator rules remain unvalidated against external human ground truth
              and are visually badged as experimental in all incident views and exports.
            </div>
          )}
          {metricKind === 'predictive_anomaly' && (
            <p className="caption">Predictive rules use scene-wide observations for each eligible camera.</p>
          )}
          <div className="alerts-form-grid">
            <label className="alerts-field">
              Rule name
              <input
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. Gate A High Headcount"
              />
            </label>
            <label className="alerts-field">
              Scope
              <select
                value={scopeKind}
                onChange={(e) => setScopeKind(e.target.value as AlertRuleScope)}
              >
                <option value="camera">Camera</option>
                <option value="venue">Venue</option>
                <option value="global">Global</option>
              </select>
            </label>
            {scopeKind === 'camera' && (
              <label className="alerts-field">
                Camera
                <select value={cameraId} onChange={(e) => setCameraId(e.target.value)} required>
                  <option value="">Select camera</option>
                  {cameras.map((cam) => (
                    <option key={cam.id} value={cam.id}>
                      {cam.display_name}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {scopeKind === 'venue' && (
              <label className="alerts-field">
                Venue
                <select value={venueId} onChange={(e) => setVenueId(e.target.value)} required>
                  <option value="">Select venue</option>
                  {venues.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <label className="alerts-field">
              Metric
              <select
                value={metricKind}
                onChange={(e) => {
                  const next = e.target.value as AlertMetricKind;
                  setMetricKind(next);
                  setOperator(
                    next === 'experimental_indicator' || next === 'predictive_anomaly'
                      ? 'state_in'
                      : 'gte',
                  );
                }}
              >
                <option value="estimated_count">Estimated headcount</option>
                <option value="active_tracks">Active tracks</option>
                <option value="zone_occupancy">Zone occupancy</option>
                <option value="experimental_indicator">Experimental indicator</option>
                <option value="predictive_anomaly">Predictive anomaly proxy (Exp.)</option>
              </select>
            </label>
            {metricKind !== 'experimental_indicator' && metricKind !== 'predictive_anomaly' && (
              <>
                <label className="alerts-field">
                  Operator
                  <select
                    value={operator}
                    onChange={(e) => setOperator(e.target.value as AlertOperator)}
                  >
                    <option value="gte">&ge; Greater or equal</option>
                    <option value="gt">&gt; Greater than</option>
                    <option value="lte">&le; Less or equal</option>
                    <option value="lt">&lt; Less than</option>
                  </select>
                </label>
                <label className="alerts-field">
                  Threshold
                  <input
                    type="number"
                    step="0.1"
                    required
                    value={thresholdValue}
                    onChange={(e) => setThresholdValue(e.target.value)}
                  />
                </label>
              </>
            )}
            {metricKind === 'zone_occupancy' && (
              <>
                <label className="alerts-field">
                  Zone UUID
                  <input
                    type="text"
                    required
                    value={zoneId}
                    onChange={(e) => setZoneId(e.target.value)}
                    placeholder="Operational shape UUID"
                  />
                </label>
                <label className="alerts-field">
                  Zone label
                  <input
                    type="text"
                    value={zoneName}
                    onChange={(e) => setZoneName(e.target.value)}
                    placeholder="Optional display name"
                  />
                </label>
              </>
            )}
            <label className="alerts-field">
              Severity
              <select value={severity} onChange={(e) => setSeverity(e.target.value as AlertSeverity)}>
                <option value="info">Info</option>
                <option value="warning">Warning</option>
                <option value="critical">Critical</option>
              </select>
            </label>
            <label className="alerts-field">
              Persistence (s)
              <input
                type="number"
                min="0"
                step="0.5"
                value={persistenceS}
                onChange={(e) => setPersistenceS(e.target.value)}
              />
            </label>
            <label className="alerts-field">
              Hysteresis delta
              <input
                type="number"
                min="0"
                step="0.5"
                value={hysteresisDelta}
                onChange={(e) => setHysteresisDelta(e.target.value)}
              />
            </label>
            <label className="alerts-field">
              Cooldown (s)
              <input
                type="number"
                min="0"
                step="1"
                value={cooldownS}
                onChange={(e) => setCooldownS(e.target.value)}
              />
            </label>
          </div>
          <label style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '0.82rem' }}>
            <input
              type="checkbox"
              checked={requiresCalibration}
              onChange={(e) => setRequiresCalibration(e.target.checked)}
            />
            Require valid physical spatial calibration before evaluation
          </label>
          <div className="alerts-actions-bar">
            <button type="submit" className="btn btn-primary btn-sm" disabled={busyId === 'create'}>
              Save rule
            </button>
          </div>
        </form>
      )}

      {error && (
        <p className="field-error" role="alert">
          {error}
        </p>
      )}
      {statusMsg && (
        <p className="status-banner" role="status">
          {statusMsg}
        </p>
      )}

      <section className="panel" aria-label="Configured alert rules">
        {loading ? (
          <div className="empty-state">Loading alert rules…</div>
        ) : rules.length === 0 ? (
          <div className="empty-state">
            No persistent alert rules configured yet. Fresh observations and calibration checks gate
            all rules automatically.
          </div>
        ) : (
          <div className="alerts-list">
            {rules.map((rule) => (
              <article key={rule.id} className="alerts-row" style={{ cursor: 'default' }}>
                <div className="alerts-row-head">
                  <div>
                    <h3 className="alerts-row-title">{rule.name}</h3>
                    <p className="alerts-row-summary">
                      {rule.metric_kind === 'experimental_indicator' ||
                      rule.metric_kind === 'predictive_anomaly'
                        ? `${rule.metric_kind === 'predictive_anomaly' ? 'Predictive anomaly' : 'Experimental indicator'} ∈ [${rule.threshold_states.join(', ')}]`
                        : `${rule.metric_kind} ${rule.operator} ${rule.threshold_value}`}{' '}
                      · persist {rule.persistence_s}s · hysteresis {rule.hysteresis_delta} ·
                      cooldown {rule.cooldown_s}s
                    </p>
                  </div>
                  <div className="alerts-badges">
                    <span className={`alerts-badge sev-${rule.severity}`}>{rule.severity}</span>
                    <span className="alerts-badge">{rule.scope_kind}</span>
                    {rule.requires_calibration && (
                      <span className="alerts-badge">Calibration required</span>
                    )}
                    {rule.experimental_notice && (
                      <span className="alerts-badge cls-experimental_indicator">Experimental</span>
                    )}
                    {canWrite && (
                      <>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={busyId === rule.id}
                          onClick={() => void toggleEnabled(rule)}
                        >
                          {rule.enabled ? 'Disable' : 'Enable'}
                        </button>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={busyId === rule.id}
                          onClick={() => void handleDelete(rule)}
                        >
                          Delete
                        </button>
                      </>
                    )}
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
