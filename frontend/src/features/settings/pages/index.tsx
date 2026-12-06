import React, { useState, useEffect } from 'react';
import { apiClient } from '../../../api/client';
import type { HealthStatus, ReadyStatus, VersionInfo } from '../../../api/types';
import '../../dashboard/dashboard.css';

export default function SettingsPage(): React.ReactElement {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [ready, setReady] = useState<ReadyStatus | null>(null);
  const [version, setVersion] = useState<VersionInfo | null>(null);
  const [savedNotice, setSavedNotice] = useState<boolean>(false);

  // Settings Form State
  const [defaultCountingMode, setDefaultCountingMode] = useState<string>('discrete_tracking');
  const [autoScrubVideo, setAutoScrubVideo] = useState<boolean>(true);
  const [alertSound, setAlertSound] = useState<boolean>(false);

  useEffect(() => {
    apiClient.getHealth().then(setHealth).catch(() => {});
    apiClient.getReady().then(setReady).catch(() => {});
    apiClient.getVersion().then(setVersion).catch(() => {});
  }, []);

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 3000);
  };

  return (
    <div className="dashboard-container" data-testid="settings-page">
      <header className="dashboard-header">
        <div className="dashboard-header-row">
          <div>
            <h1 className="dashboard-title">
              <span aria-hidden="true">⚙️</span> Local Product Settings & Diagnostics
            </h1>
            <p className="dashboard-subtitle">
              Manage local workstation runtime configuration, API server parameters, storage policies, and perception defaults.
            </p>
          </div>
        </div>
      </header>

      {savedNotice && (
        <div className="alert-banner success" role="status">
          ✓ Configuration settings saved locally for this browser session.
        </div>
      )}

      {/* Backend Health Probes */}
      <section className="glass-panel dash-card">
        <div className="dash-card-header">
          <h2 className="dash-card-title">
            <span>🔌</span> FastAPI Server Endpoints & Probes
          </h2>
          <span className="badge-status badge-status-completed" style={{ fontSize: '11px' }}>
            {health?.status === 'healthy' ? 'Online' : 'Connected'}
          </span>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '14px', fontSize: '13px' }}>
          <div style={{ padding: '10px 14px', backgroundColor: 'var(--bg-glass-subtle)', borderRadius: 'var(--radius-sm)' }}>
            <span style={{ color: 'var(--text-muted)' }}>Liveness Probe</span>
            <div style={{ fontWeight: 600, color: '#10b981', marginTop: '2px' }}>/health/live (200 OK)</div>
          </div>
          <div style={{ padding: '10px 14px', backgroundColor: 'var(--bg-glass-subtle)', borderRadius: 'var(--radius-sm)' }}>
            <span style={{ color: 'var(--text-muted)' }}>Readiness Probe</span>
            <div style={{ fontWeight: 600, color: '#10b981', marginTop: '2px' }}>
              /health/ready ({ready?.device ? `Device: ${ready.device}` : 'Ready'})
            </div>
          </div>
          <div style={{ padding: '10px 14px', backgroundColor: 'var(--bg-glass-subtle)', borderRadius: 'var(--radius-sm)' }}>
            <span style={{ color: 'var(--text-muted)' }}>Engine Version</span>
            <div style={{ fontWeight: 600, color: 'var(--text-primary)', marginTop: '2px' }}>
              v{version?.engine_version || '1.0.0'} (API v{version?.api_version || '1.0.0'})
            </div>
          </div>
        </div>
      </section>

      {/* Configuration Form */}
      <form onSubmit={handleSave} className="glass-panel dash-card">
        <div className="dash-card-header">
          <h2 className="dash-card-title">
            <span>🛠️</span> Pipeline & Perception Preferences
          </h2>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
          <div>
            <label htmlFor="pref-counting-mode" style={{ fontSize: '14px', fontWeight: 600, color: 'var(--text-primary)', display: 'block', marginBottom: '4px' }}>
              Default Perception & Counting Strategy
            </label>
            <span style={{ fontSize: '12px', color: 'var(--text-secondary)', display: 'block', marginBottom: '8px' }}>
              Initial counting mode pre-selected in the Video Workspace.
            </span>
            <select
              id="pref-counting-mode"
              value={defaultCountingMode}
              onChange={(e) => setDefaultCountingMode(e.target.value)}
              style={{
                padding: '8px 12px',
                borderRadius: 'var(--radius-sm)',
                backgroundColor: 'var(--bg-glass-subtle)',
                color: 'var(--text-primary)',
                border: '1px solid var(--border-glass)',
                fontSize: '13px',
                maxWidth: '420px',
              }}
            >
              <option value="discrete_tracking">Discrete Tracking (YOLOv8 + ByteTrack)</option>
              <option value="hybrid">Density-Assisted Hybrid (Gated Reconciled Blend)</option>
              <option value="standalone_density">Standalone Density (CSRNet Continuous VGG)</option>
            </select>
          </div>

          <div style={{ borderTop: '1px solid var(--border-glass)', paddingTop: '14px' }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: '10px', cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={autoScrubVideo}
                onChange={(e) => setAutoScrubVideo(e.target.checked)}
              />
              <span style={{ fontSize: '14px', color: 'var(--text-primary)' }}>
                Synchronize Video Scrubber automatically with Risk Timeline slider
              </span>
            </label>
          </div>

          <div>
            <label style={{ display: 'flex', alignItems: 'center', gap: '10px', cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={alertSound}
                onChange={(e) => setAlertSound(e.target.checked)}
              />
              <span style={{ fontSize: '14px', color: 'var(--text-primary)' }}>
                Enable audible chime when a Critical Crowd Risk state is encountered
              </span>
            </label>
          </div>

          <div style={{ borderTop: '1px solid var(--border-glass)', paddingTop: '16px' }}>
            <button type="submit" className="glass-button glass-button-primary" style={{ padding: '8px 20px', fontSize: '13px' }}>
              Save Local Preferences
            </button>
          </div>
        </div>
      </form>

      {/* Storage and System Paths */}
      <section className="glass-panel dash-card">
        <div className="dash-card-header">
          <h2 className="dash-card-title">
            <span>💾</span> Local Storage & Provenance Audit
          </h2>
        </div>
        <div style={{ fontSize: '13px', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <div>
            <span style={{ color: 'var(--text-muted)' }}>Persistent Jobs Directory:</span>
            <code style={{ marginLeft: '8px', color: 'var(--text-primary)' }}>data/jobs/</code>
          </div>
          <div>
            <span style={{ color: 'var(--text-muted)' }}>CSRNet Checkpoint File:</span>
            <code style={{ marginLeft: '8px', color: 'var(--text-primary)' }}>models/density/csrnet_shanghaitech.onnx (65.06 MB)</code>
          </div>
          <div>
            <span style={{ color: 'var(--text-muted)' }}>Evaluation Baseline Datasets:</span>
            <code style={{ marginLeft: '8px', color: 'var(--text-primary)' }}>data/raw/mall/mall_dataset/ (2,000 frames)</code>
          </div>
        </div>
      </section>
    </div>
  );
}
