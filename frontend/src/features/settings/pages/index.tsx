import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { apiClient } from '../../../api/client';
import type {
  CountingModeType,
  HealthStatus,
  LiveStatus,
  ReadyStatus,
  SystemDiagnosticsResponse,
  VersionInfo,
} from '../../../api/types';
import { StatusBadge } from '../../../components/ui/StatusBadge';
import { useAuth } from '../../../providers/AuthProvider';
import { useTheme } from '../../../providers/ThemeProvider';
import {
  type CrowdDNAPreferences,
  DEFAULT_PREFERENCES,
  loadPreferences,
  savePreferences,
} from '../../../stores/preferencesStore';

export function SettingsPage() {
  const admin = useAuth().account?.role === 'admin';
  const [operations, setOperations] = useState<{
    queue: { pending: number; capacity: number };
    storage: { used_bytes: number; quota_bytes: number; available_bytes: number };
    http: { requests: number; errors: number };
    retention_candidates: { id: string }[];
  } | null>(null);
  const [operationsError, setOperationsError] = useState('');
  const { dark, toggle } = useTheme();
  const [prefs, setPrefs] = useState<CrowdDNAPreferences>(() => loadPreferences());
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [live, setLive] = useState<LiveStatus | null>(null);
  const [ready, setReady] = useState<ReadyStatus | null>(null);
  const [version, setVersion] = useState<VersionInfo | null>(null);
  const [diagnostics, setDiagnostics] = useState<SystemDiagnosticsResponse | null>(null);

  const [probing, setProbing] = useState(true);
  const [probeError, setProbeError] = useState<string | null>(null);
  const [lastProbeAt, setLastProbeAt] = useState<string | null>(null);

  const pingProbes = useCallback(async () => {
    setProbing(true);
    setProbeError(null);

    const [hRes, lRes, rRes, vRes, dRes] = await Promise.allSettled([
      apiClient.getHealth(),
      apiClient.getLive(),
      apiClient.getReady(),
      apiClient.getVersion(),
      apiClient.getSystemDiagnostics(),
    ]);

    let failures = 0;
    if (hRes.status === 'fulfilled') setHealth(hRes.value);
    else {
      setHealth(null);
      failures += 1;
    }

    if (lRes.status === 'fulfilled') setLive(lRes.value);
    else setLive(null);

    if (rRes.status === 'fulfilled') setReady(rRes.value);
    else {
      setReady(null);
      failures += 1;
    }

    if (vRes.status === 'fulfilled') setVersion(vRes.value);
    else setVersion(null);

    if (dRes.status === 'fulfilled') setDiagnostics(dRes.value);
    else setDiagnostics(null);

    if (failures > 0) {
      setProbeError('One or more backend endpoints did not respond. Verify FastAPI is running on port 8000.');
    }

    setLastProbeAt(new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }));
    setProbing(false);
  }, []);

  useEffect(() => {
    void pingProbes();
  }, [pingProbes]);

  const handleSavePrefs = () => {
    savePreferences(prefs);
    setSavedNotice('Preferences persisted locally in browser storage.');
    setTimeout(() => setSavedNotice(null), 2500);
  };

  const handleResetPrefs = () => {
    setPrefs(DEFAULT_PREFERENCES);
    savePreferences(DEFAULT_PREFERENCES);
    setSavedNotice('Preferences reset to CrowdDNA defaults.');
    setTimeout(() => setSavedNotice(null), 2500);
  };

  const activeDevice = diagnostics?.device.selected_device || ready?.device || 'cpu';

  async function refreshOperations() {
    setOperationsError('');
    try {
      setOperations(await apiClient.get<NonNullable<typeof operations>>('/api/admin/operations'));
    } catch (err) {
      setOperationsError(err instanceof Error ? err.message : 'Operations are unavailable.');
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }} data-testid="settings-page">
      <section className="panel-heading">
        <div><h2>Workspace preferences</h2><p>Configure the display and default video analysis mode.</p></div>
        <button type="button" className="btn btn-secondary btn-sm" disabled={probing} onClick={() => void pingProbes()}>
          {probing ? 'Pinging Probes…' : 'Ping Probes Now'}
        </button>
      </section>

      {probeError && (
        <div className="callout callout-critical">
          <strong>Backend Probe Failed:</strong> {probeError}
        </div>
      )}

      {savedNotice && (
        <div className="callout callout-info">
          <strong>Saved:</strong> {savedNotice}
        </div>
      )}

      {admin && <section className="card" aria-label="Operations and storage">
        <h2>Operations and storage</h2>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', alignItems: 'center', marginBottom: '10px' }}>
          <Link to="/admin" className="btn btn-primary btn-sm">Open Administration Workspace</Link>
          <button className="btn btn-secondary btn-sm" type="button" onClick={() => void refreshOperations()}>Refresh status</button>
        </div>
        {operationsError && <p role="alert">{operationsError}</p>}
        {operations && <dl>
          <dt>Pending offline jobs</dt><dd>{operations.queue.pending} / {operations.queue.capacity}</dd>
          <dt>Managed storage</dt><dd>{Math.round(operations.storage.used_bytes / 2 ** 20)} / {Math.round(operations.storage.quota_bytes / 2 ** 20)} MiB</dd>
          <dt>Free storage</dt><dd>{Math.round(operations.storage.available_bytes / 2 ** 20)} MiB</dd>
          <dt>Request errors</dt><dd>{operations.http.errors} / {operations.http.requests}</dd>
          <dt>Retention candidates</dt><dd>{operations.retention_candidates.length}</dd>
        </dl>}
      </section>}

      <div className="settings-grid">
        {/* Right: Real Persisted Browser Preferences */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">AI detection</h2>
              <div className="card-subtitle">Choose a supported upload mode. Detector weights and thresholds use the verified configuration.</div>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            <div>
              <label htmlFor="pref-counting-mode" style={{ display: 'block', fontWeight: 600, marginBottom: '6px' }}>
                Default Counting Mode
              </label>
              <select
                id="pref-counting-mode"
                className="select"
                style={{ width: '100%' }}
                value={prefs.defaultCountingMode}
                onChange={(e) =>
                  setPrefs((prev) => ({
                    ...prev,
                    defaultCountingMode: e.target.value as CountingModeType,
                  }))
                }
              >
                <option value="discrete_tracking">Discrete Tracking (YOLOv8s + BoT-SORT)</option>
                <option value="hybrid">Hybrid Density + Tracking (YOLOv8s + BoT-SORT + CSRNet)</option>
                <option value="standalone_density">Standalone Density (CSRNet Continuous Map)</option>
              </select>
            </div>

          </div>
        </div>
        <div className="card">
          <h2>Display and evidence</h2>
          <div className="settings-fields">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '12px', padding: '10px 12px', borderRadius: '10px', background: 'var(--color-surface)', border: '1px solid var(--color-border-subtle)' }}>
              <div>
                <div style={{ fontWeight: 600, fontSize: '13.5px' }}>Interface theme</div>
                <div className="caption">Current: {dark ? 'Dark' : 'Light (default)'}</div>
              </div>
              <button type="button" className="btn btn-secondary btn-sm" onClick={toggle}>
                Switch to {dark ? 'Light' : 'Dark'} theme
              </button>
            </div>

            <label style={{ display: 'flex', alignItems: 'center', gap: '10px', cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={prefs.autoScrubVideo}
                onChange={(e) => setPrefs((prev) => ({ ...prev, autoScrubVideo: e.target.checked }))}
              />
              <span>Auto-sync Risk Timeline clicks with Video Player playback position</span>
            </label>

            <label style={{ display: 'flex', alignItems: 'center', gap: '10px', cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={prefs.showOverlayHud}
                onChange={(e) => setPrefs((prev) => ({ ...prev, showOverlayHud: e.target.checked }))}
              />
              <span>Show synchronized live telemetry HUD overlay inside Video Player</span>
            </label>

            <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', paddingTop: '6px' }}>
              <button type="button" className="btn btn-primary" onClick={handleSavePrefs}>
                Save Preferences
              </button>
              <button type="button" className="btn btn-outline" onClick={handleResetPrefs}>
                Reset Defaults
              </button>
            </div>
          </div>
        </div>
      </div>
      <details className="m96-disclosure"><summary>System diagnostics</summary>
        <p>Runtime {activeDevice.toUpperCase()} · {lastProbeAt ? `Last checked ${lastProbeAt}` : 'Awaiting probe'}</p>
        {/* Left: Real Endpoint Health Probes */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Live FastAPI Health &amp; Readiness Probes</h2>
              <div className="card-subtitle">Real HTTP requests — failures are reported accurately without mock 200 fallbacks.</div>
            </div>
            <StatusBadge
              status={health && ready ? 'Online' : 'Offline'}
              variant={health && ready ? 'safe' : 'critical'}
            />
          </div>

          <div className="table-container">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Endpoint</th>
                  <th>Observed Result</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td className="mono-value">GET /health</td>
                  <td className="mono-value">
                    {health ? `${health.status} (v${health.version})` : 'Unreachable'}
                  </td>
                  <td>
                    <StatusBadge
                      status={health ? '200 OK' : 'OFFLINE'}
                      variant={health ? 'safe' : 'critical'}
                    />
                  </td>
                </tr>
                <tr>
                  <td className="mono-value">GET /health/live</td>
                  <td className="mono-value">{live ? live.status : 'Unreachable'}</td>
                  <td>
                    <StatusBadge
                      status={live ? 'ALIVE' : 'OFFLINE'}
                      variant={live ? 'safe' : 'critical'}
                    />
                  </td>
                </tr>
                <tr>
                  <td className="mono-value">GET /health/ready</td>
                  <td className="mono-value">
                    {ready
                      ? `Device: ${ready.device} • model_loaded=${String(ready.model_loaded)}`
                      : 'Device: cpu (Unreachable)'}
                  </td>
                  <td>
                    <StatusBadge
                      status={ready ? ready.status : 'UNREACHABLE'}
                      variant={ready ? 'safe' : 'critical'}
                    />
                  </td>
                </tr>
                <tr>
                  <td className="mono-value">GET /version</td>
                  <td className="mono-value">
                    {version ? `API ${version.api_version} • Engine ${version.engine_version}` : 'Unreachable'}
                  </td>
                  <td>
                    <StatusBadge
                      status={version ? 'VERIFIED' : 'OFFLINE'}
                      variant={version ? 'info' : 'neutral'}
                    />
                  </td>
                </tr>
                <tr>
                  <td className="mono-value">GET /system/diagnostics</td>
                  <td className="mono-value">
                    {diagnostics
                      ? `${diagnostics.device.selected_device} • ${diagnostics.persisted_job_count} jobs`
                      : 'Unavailable'}
                  </td>
                  <td>
                    <StatusBadge
                      status={diagnostics ? 'INSPECTED' : 'UNAVAILABLE'}
                      variant={diagnostics ? 'safe' : 'warning'}
                    />
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

      </details>

      {/* Local Storage & Provenance Audit */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Local Storage &amp; Provenance Audit</h2>
            <div className="card-subtitle">Every completed job writes immutable JSON results and annotated MP4s to disk.</div>
          </div>
          <Link to="/history" className="btn btn-secondary btn-sm">
            Manage Job Archive
          </Link>
        </div>

        <div className="grid-4">
          <div style={{ padding: '12px', borderRadius: '10px', background: 'var(--color-surface)', border: '1px solid var(--color-border-subtle)' }}>
            <div className="caption">Persistence directory</div>
            <div className="mono-value" style={{ fontWeight: 600, marginTop: '4px' }}>data/jobs/&lt;uuid&gt;/</div>
          </div>
          <div style={{ padding: '12px', borderRadius: '10px', background: 'var(--color-surface)', border: '1px solid var(--color-border-subtle)' }}>
            <div className="caption">Indexed jobs on disk</div>
            <div className="mono-value" style={{ fontWeight: 600, marginTop: '4px' }}>
              {diagnostics ? `${diagnostics.persisted_job_count} persisted jobs` : 'Awaiting backend probe'}
            </div>
          </div>
          <div style={{ padding: '12px', borderRadius: '10px', background: 'var(--color-surface)', border: '1px solid var(--color-border-subtle)' }}>
            <div className="caption">Verified checkpoints</div>
            <div className="mono-value" style={{ fontWeight: 600, marginTop: '4px' }}>
              {diagnostics
                ? `${diagnostics.checkpoints.filter((c) => c.exists).length} / ${diagnostics.checkpoints.length} found`
                : 'Awaiting backend probe'}
            </div>
          </div>
          <div style={{ padding: '12px', borderRadius: '10px', background: 'var(--color-surface)', border: '1px solid var(--color-border-subtle)' }}>
            <div className="caption">Sample clips discovered</div>
            <div className="mono-value" style={{ fontWeight: 600, marginTop: '4px' }}>
              {diagnostics ? `${diagnostics.samples.length} local MP4 clips` : 'Awaiting backend probe'}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default SettingsPage;
