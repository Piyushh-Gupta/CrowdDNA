import { useCallback, useEffect, useMemo, useState, type FormEvent } from 'react';
import { Link } from 'react-router-dom';
import { StatusBadge, type StatusVariant } from '../../components/ui/StatusBadge';
import { useAuth, type Account } from '../../providers/AuthProvider';
import {
  createAdminAccount,
  getAdminOverview,
  listAdminAccounts,
  listAdminAuditLogs,
  revokeAdminAccountSessions,
  runAdminAction,
  updateAdminAccountRole,
} from './api';
import type {
  AccountRole,
  AdminAccountsResponse,
  AdminActionName,
  AdminAuditLogsResponse,
  AdminCameraHealth,
  AdminOverviewResponse,
} from './types';
import './admin.css';

type AdminTab = 'overview' | 'workers' | 'users' | 'audit';
type CameraFilter = 'all' | 'active' | 'stale' | 'failed' | 'disabled';

const AUDIT_PAGE_SIZE = 25;
const ADMIN_TABS = ['overview', 'workers', 'users', 'audit'] as const;
const ACTIVE_CAMERA_STATES = new Set(['streaming', 'stale', 'connecting', 'reconnecting', 'paused', 'stopping']);

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError';
}

function errorMessage(error: unknown, fallback: string): string {
  if (error instanceof Error && error.message.trim()) return error.message;
  return fallback;
}

function formatTimestamp(value: number | string | null | undefined): string {
  if (value == null || value === '') return 'Unavailable';
  if (typeof value === 'string') {
    const numeric = Number(value);
    if (Number.isFinite(numeric) && value.trim() !== '') {
      const ms = numeric > 1e12 ? numeric : numeric * 1000;
      return new Date(ms).toLocaleString();
    }
    const parsed = Date.parse(value);
    return Number.isNaN(parsed) ? value : new Date(parsed).toLocaleString();
  }
  if (!Number.isFinite(value)) return 'Unavailable';
  const ms = value > 1e12 ? value : value * 1000;
  return new Date(ms).toLocaleString();
}

function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return 'Unavailable';
  const whole = Math.max(0, Math.floor(seconds));
  const days = Math.floor(whole / 86400);
  const hours = Math.floor((whole % 86400) / 3600);
  const mins = Math.floor((whole % 3600) / 60);
  const secs = whole % 60;
  if (days > 0) return `${days}d ${hours}h ${mins}m`;
  if (hours > 0) return `${hours}h ${mins}m ${secs}s`;
  if (mins > 0) return `${mins}m ${secs}s`;
  return `${secs}s`;
}

function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return 'Unavailable';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KiB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
}

function formatMib(mib: number | null | undefined): string {
  if (mib == null || !Number.isFinite(mib)) return 'Unavailable';
  if (mib >= 1024) return `${(mib / 1024).toFixed(2)} GiB`;
  return `${mib.toFixed(1)} MiB`;
}

function formatMetric(value: number | null | undefined, suffix = '', digits = 1): string {
  if (value == null || !Number.isFinite(value)) return 'Unavailable';
  const formatted = Number.isInteger(value) ? String(value) : value.toFixed(digits);
  return `${formatted}${suffix}`;
}

function healthVariant(status: string): StatusVariant {
  const normalized = status.toLowerCase();
  if (normalized === 'healthy' || normalized === 'available' || normalized === 'active' || normalized === 'ok') {
    return 'safe';
  }
  if (normalized === 'degraded' || normalized === 'warning' || normalized === 'stale' || normalized === 'busy') {
    return 'warning';
  }
  if (normalized === 'critical' || normalized === 'unavailable' || normalized === 'failed' || normalized === 'error') {
    return 'critical';
  }
  return 'neutral';
}

function overallStatusLabel(status: string): string {
  if (status === 'healthy') return 'Healthy';
  if (status === 'degraded') return 'Degraded';
  if (status === 'critical') return 'Critical';
  return status;
}

function classifyCameraFilter(cam: AdminCameraHealth): Exclude<CameraFilter, 'all'> | 'idle' {
  const state = cam.state.toLowerCase();
  if (!cam.enabled) return 'disabled';
  if (state === 'failed' || state === 'error' || (Boolean(cam.last_error) && !ACTIVE_CAMERA_STATES.has(state))) {
    return 'failed';
  }
  if (state === 'stale') return 'stale';
  if (ACTIVE_CAMERA_STATES.has(state)) {
    return cam.fresh ? 'active' : 'stale';
  }
  return 'idle';
}

function cameraStateVariant(cam: AdminCameraHealth): StatusVariant {
  const bucket = classifyCameraFilter(cam);
  if (bucket === 'active') return 'safe';
  if (bucket === 'stale') return 'warning';
  if (bucket === 'failed') return 'critical';
  return 'neutral';
}

function AdminWorkspaceContent({ account }: { account: Account }) {
  const [activeTab, setActiveTab] = useState<AdminTab>('overview');
  const [overview, setOverview] = useState<AdminOverviewResponse | null>(null);
  const [accountsData, setAccountsData] = useState<AdminAccountsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [loadError, setLoadError] = useState('');
  const [accountsError, setAccountsError] = useState('');
  const [refreshTick, setRefreshTick] = useState(0);

  const [actionBusy, setActionBusy] = useState<string | null>(null);
  const [actionNotice, setActionNotice] = useState('');
  const [actionError, setActionError] = useState('');

  const [cameraFilter, setCameraFilter] = useState<CameraFilter>('all');

  const [newUsername, setNewUsername] = useState('');
  const [newRole, setNewRole] = useState<AccountRole>('operator');
  const [newPassword, setNewPassword] = useState('');
  const [draftRoles, setDraftRoles] = useState<Record<string, AccountRole>>({});
  const [userNotice, setUserNotice] = useState('');
  const [userError, setUserError] = useState('');
  const [userBusy, setUserBusy] = useState<string | null>(null);

  const [auditSearch, setAuditSearch] = useState('');
  const [auditEvent, setAuditEvent] = useState('');
  const [auditActor, setAuditActor] = useState('');
  const [auditOffset, setAuditOffset] = useState(0);
  const [auditLogs, setAuditLogs] = useState<AdminAuditLogsResponse | null>(null);
  const [auditLoading, setAuditLoading] = useState(false);
  const [auditError, setAuditError] = useState('');

  const triggerRefresh = useCallback(() => {
    setRefreshing(true);
    setRefreshTick((tick) => tick + 1);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    async function loadCore() {
      if (refreshTick === 0) setLoading(true);
      setLoadError('');
      setAccountsError('');

      const [overviewRes, accountsRes] = await Promise.allSettled([
        getAdminOverview(controller.signal),
        listAdminAccounts(controller.signal),
      ]);

      if (!active || controller.signal.aborted) return;

      if (overviewRes.status === 'fulfilled') {
        setOverview(overviewRes.value);
      } else if (!isAbortError(overviewRes.reason)) {
        setLoadError(errorMessage(overviewRes.reason, 'Failed to load system health telemetry.'));
      }

      if (accountsRes.status === 'fulfilled') {
        setAccountsData(accountsRes.value);
        setDraftRoles((prev) => {
          const next: Record<string, AccountRole> = {};
          for (const item of accountsRes.value.accounts) {
            next[item.username] = prev[item.username] ?? item.role;
          }
          return next;
        });
      } else if (!isAbortError(accountsRes.reason)) {
        setAccountsError(errorMessage(accountsRes.reason, 'Failed to load user accounts.'));
      }

      setLoading(false);
      setRefreshing(false);
    }

    void loadCore();
    return () => {
      active = false;
      controller.abort();
    };
  }, [refreshTick]);

  useEffect(() => {
    if (activeTab !== 'audit') return;
    const controller = new AbortController();
    let active = true;

    async function loadAudit() {
      setAuditLoading(true);
      setAuditError('');
      try {
        const res = await listAdminAuditLogs(
          {
            search: auditSearch.trim(),
            event: auditEvent.trim(),
            actor: auditActor.trim(),
            limit: AUDIT_PAGE_SIZE,
            offset: auditOffset,
          },
          controller.signal,
        );
        if (!active || controller.signal.aborted) return;
        setAuditLogs(res);
      } catch (error) {
        if (!active || controller.signal.aborted || isAbortError(error)) return;
        setAuditError(errorMessage(error, 'Failed to load operational audit logs.'));
      } finally {
        if (active && !controller.signal.aborted) {
          setAuditLoading(false);
        }
      }
    }

    void loadAudit();
    return () => {
      active = false;
      controller.abort();
    };
  }, [activeTab, auditSearch, auditEvent, auditActor, auditOffset, refreshTick]);

  async function handleOperationalAction(action: AdminActionName, targetId?: string) {
    const key = targetId ? `${action}:${targetId}` : action;
    setActionBusy(key);
    setActionNotice('');
    setActionError('');
    try {
      const result = await runAdminAction(action, targetId);
      setActionNotice(`${result.detail} (affected: ${result.affected_count})`);
      triggerRefresh();
    } catch (error) {
      setActionError(errorMessage(error, `Administrative action "${action}" failed.`));
    } finally {
      setActionBusy(null);
    }
  }

  async function handleCreateAccount(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setUserNotice('');
    setUserError('');

    const username = newUsername.trim();
    if (!username) {
      setUserError('Username is required.');
      return;
    }
    if (newPassword.length < 12) {
      setUserError('Password must be at least 12 characters long.');
      return;
    }

    setUserBusy('create');
    try {
      await createAdminAccount({ username, role: newRole, password: newPassword });
      setNewUsername('');
      setNewPassword('');
      setNewRole('operator');
      setUserNotice(`Created account "${username}" with role ${newRole}.`);
      triggerRefresh();
    } catch (error) {
      setUserError(errorMessage(error, 'Failed to create account.'));
    } finally {
      setUserBusy(null);
    }
  }

  async function handleUpdateRole(username: string) {
    const nextRole = draftRoles[username];
    if (!nextRole) return;
    setUserBusy(`role:${username}`);
    setUserNotice('');
    setUserError('');
    try {
      const result = await updateAdminAccountRole(username, nextRole);
      setUserNotice(
        `Updated "${result.username}" to ${result.role}. Revoked ${result.sessions_revoked} active session(s).`,
      );
      triggerRefresh();
    } catch (error) {
      setUserError(errorMessage(error, `Failed to update role for "${username}".`));
    } finally {
      setUserBusy(null);
    }
  }

  async function handleRevokeSessions(username: string) {
    setUserBusy(`revoke:${username}`);
    setUserNotice('');
    setUserError('');
    try {
      await revokeAdminAccountSessions(username);
      setUserNotice(`Revoked active sessions for "${username}".`);
      triggerRefresh();
    } catch (error) {
      setUserError(errorMessage(error, `Failed to revoke sessions for "${username}".`));
    } finally {
      setUserBusy(null);
    }
  }

  const cameraCounts = useMemo(() => {
    const cameras = overview?.cameras ?? [];
    const counts: Record<CameraFilter, number> = {
      all: cameras.length,
      active: 0,
      stale: 0,
      failed: 0,
      disabled: 0,
    };
    for (const cam of cameras) {
      const bucket = classifyCameraFilter(cam);
      if (bucket !== 'idle') counts[bucket] += 1;
    }
    return counts;
  }, [overview?.cameras]);

  const filteredCameras = useMemo(() => {
    const cameras = overview?.cameras ?? [];
    if (cameraFilter === 'all') return cameras;
    return cameras.filter((cam) => classifyCameraFilter(cam) === cameraFilter);
  }, [overview?.cameras, cameraFilter]);

  const rawUtilizationPct = overview?.storage.utilization_pct;
  const storagePct =
    rawUtilizationPct != null && Number.isFinite(rawUtilizationPct)
      ? Math.max(0, Math.min(100, rawUtilizationPct))
      : 0;
  const storagePressureClass =
    rawUtilizationPct == null ? '' : storagePct >= 90 ? 'is-critical' : storagePct >= 75 ? 'is-warning' : '';

  const errorCount = overview?.errors.length ?? 0;

  return (
    <div className="admin-workspace" data-testid="admin-workspace">
      <section className="panel admin-header-panel" aria-label="System health summary">
        <div className="admin-header-top">
          <div>
            <div className="admin-header-title-row">
              <h2>Administration &amp; System Health</h2>
              {overview ? (
                <StatusBadge
                  status={overallStatusLabel(overview.overall_status)}
                  variant={healthVariant(overview.overall_status)}
                />
              ) : (
                <StatusBadge
                  status={loading ? 'Checking' : 'Unavailable'}
                  variant={loading ? 'info' : 'critical'}
                />
              )}
            </div>
            <div className="admin-header-meta">
              <span>
                Last checked: <strong>{overview ? formatTimestamp(overview.checked_at) : 'Unavailable'}</strong>
              </span>
              <span>
                Signed in as: <strong>{account.username}</strong> (admin)
              </span>
            </div>
          </div>

          <div className="admin-header-actions">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={refreshing || loading}
              onClick={triggerRefresh}
            >
              {refreshing ? 'Refreshing…' : 'Refresh telemetry'}
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={actionBusy !== null}
              onClick={() => void handleOperationalAction('prune_expired_sessions')}
            >
              {actionBusy === 'prune_expired_sessions' ? 'Pruning…' : 'Prune expired sessions'}
            </button>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={actionBusy !== null}
              onClick={() => void handleOperationalAction('db_checkpoint')}
            >
              {actionBusy === 'db_checkpoint' ? 'Checkpointing…' : 'DB checkpoint'}
            </button>
          </div>
        </div>

        {overview && overview.degraded_reasons.length > 0 && (
          <div
            className={`callout ${overview.overall_status === 'critical' ? 'callout-critical' : 'callout-warning'}`}
            role={overview.overall_status === 'critical' ? 'alert' : 'status'}
          >
            <strong>
              {overview.overall_status === 'critical' ? 'Critical system conditions detected:' : 'Degraded system reasons:'}
            </strong>
            <ul className="admin-reasons-list">
              {overview.degraded_reasons.map((reason) => (
                <li key={reason}>{reason}</li>
              ))}
            </ul>
          </div>
        )}

        {actionNotice && (
          <div className="callout callout-info" role="status">
            {actionNotice}
          </div>
        )}
        {actionError && (
          <div className="callout callout-critical" role="alert">
            {actionError}
          </div>
        )}
        {loadError && (
          <div className="callout callout-critical" role="alert">
            <strong>Overview telemetry failed:</strong> {loadError}
          </div>
        )}
      </section>

      <nav className="panel admin-subnav" aria-label="Administration sections">
        <div className="admin-tabs" role="tablist" aria-label="Administration workspace tabs">
          {(
            [
              ['overview', 'Overview & Health'],
              ['workers', 'Cameras & Workers'],
              ['users', 'Users & Roles'],
              ['audit', 'Audit Logs & Errors'],
            ] as const
          ).map(([tabId, label]) => (
            <button
              key={tabId}
              id={`admin-tab-${tabId}`}
              type="button"
              role="tab"
              tabIndex={activeTab === tabId ? 0 : -1}
              aria-selected={activeTab === tabId}
              aria-controls={`admin-panel-${tabId}`}
              className={`admin-tab ${activeTab === tabId ? 'is-active' : ''}`}
              onClick={() => setActiveTab(tabId)}
              onKeyDown={(e) => {
                const idx = ADMIN_TABS.indexOf(tabId);
                let nextIdx: number | null = null;
                if (e.key === 'ArrowRight') nextIdx = (idx + 1) % ADMIN_TABS.length;
                else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + ADMIN_TABS.length) % ADMIN_TABS.length;
                else if (e.key === 'Home') nextIdx = 0;
                else if (e.key === 'End') nextIdx = ADMIN_TABS.length - 1;
                if (nextIdx !== null) {
                  e.preventDefault();
                  const targetTab = ADMIN_TABS[nextIdx];
                  setActiveTab(targetTab);
                  document.getElementById(`admin-tab-${targetTab}`)?.focus();
                }
              }}
            >
              <span>{label}</span>
              {tabId === 'audit' && errorCount > 0 && (
                <span className="admin-tab-count" aria-label={`${errorCount} active errors`}>
                  {errorCount}
                </span>
              )}
            </button>
          ))}
        </div>
        <span className="caption">Admin-only diagnostics, worker telemetry, RBAC &amp; audit trail</span>
      </nav>

      {loading && !overview && (
        <section className="panel" aria-busy="true" role="status">
          Loading administration telemetry…
        </section>
      )}

      {activeTab === 'overview' && overview && (
        <div
          id="admin-panel-overview"
          role="tabpanel"
          aria-labelledby="admin-tab-overview"
          className="admin-workspace"
        >
          <section className="admin-kpi-grid" aria-label="Key system telemetry">
            <div className="admin-kpi-card">
              <small>Application uptime</small>
              <strong>{formatDuration(overview.application.uptime_s)}</strong>
              <span>Started: {formatTimestamp(overview.application.started_at)}</span>
            </div>
            <div className="admin-kpi-card">
              <small>HTTP traffic &amp; errors</small>
              <strong>
                {overview.application.requests} / {overview.application.request_errors}
              </strong>
              <span>
                Mean response: {formatMetric(overview.application.mean_response_ms, ' ms')} · WS:{' '}
                {overview.application.active_ws_connections}
              </span>
            </div>
            <div className="admin-kpi-card">
              <small>Compute device &amp; model</small>
              <strong>{overview.application.selected_device || 'Unavailable'}</strong>
              <span>
                Deployed model: {overview.deployed_model_loaded ? 'Loaded' : 'Not loaded'}
              </span>
            </div>
            <div className="admin-kpi-card">
              <small>Database latency</small>
              <strong>{formatMetric(overview.database.latency_ms, ' ms')}</strong>
              <span>
                Integrity: {overview.database.integrity || 'Unavailable'} · Size:{' '}
                {formatBytes(overview.database.size_bytes)}
              </span>
            </div>
          </section>

          <div className="admin-grid-2">
            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Application &amp; HTTP telemetry</h3>
                  <p>Runtime versions, request counters, and WebSocket connections.</p>
                </div>
                <StatusBadge
                  status={overview.deployed_model_loaded ? 'Model loaded' : 'Model unloaded'}
                  variant={overview.deployed_model_loaded ? 'safe' : 'warning'}
                />
              </div>
              <dl className="admin-dl">
                <dt>API version</dt>
                <dd className="mono-value">{overview.application.api_version}</dd>
                <dt>Engine version</dt>
                <dd className="mono-value">{overview.application.engine_version}</dd>
                <dt>Uptime</dt>
                <dd>{formatDuration(overview.application.uptime_s)}</dd>
                <dt>Started at</dt>
                <dd>{formatTimestamp(overview.application.started_at)}</dd>
                <dt>Total HTTP requests</dt>
                <dd>{overview.application.requests}</dd>
                <dt>HTTP request errors</dt>
                <dd>{overview.application.request_errors}</dd>
                <dt>Mean response latency</dt>
                <dd>{formatMetric(overview.application.mean_response_ms, ' ms')}</dd>
                <dt>Active WebSocket connections</dt>
                <dd>{overview.application.active_ws_connections}</dd>
                <dt>Selected compute device</dt>
                <dd className="mono-value">{overview.application.selected_device || 'Unavailable'}</dd>
              </dl>
            </section>

            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Database health &amp; integrity</h3>
                  <p>SQLite quick_check, schema versions, and core record counts.</p>
                </div>
                <StatusBadge
                  status={overview.database.status}
                  variant={healthVariant(overview.database.status)}
                />
              </div>
              <dl className="admin-dl">
                <dt>Integrity check</dt>
                <dd className="mono-value">{overview.database.integrity || 'Unavailable'}</dd>
                <dt>Query latency</dt>
                <dd>{formatMetric(overview.database.latency_ms, ' ms')}</dd>
                <dt>Database size</dt>
                <dd>{formatBytes(overview.database.size_bytes)}</dd>
                <dt>Users / Active sessions</dt>
                <dd>
                  {overview.database.counts.users} users · {overview.database.counts.active_sessions} sessions
                </dd>
                <dt>Cameras / Incidents</dt>
                <dd>
                  {overview.database.counts.cameras} cameras · {overview.database.counts.incidents} incidents
                </dd>
                <dt>Audit entries</dt>
                <dd>{overview.database.counts.audit_entries}</dd>
                <dt>Schema versions</dt>
                <dd className="mono-value">
                  {Object.keys(overview.database.schema_versions).length > 0
                    ? Object.entries(overview.database.schema_versions)
                        .map(([key, ver]) => `${key}=v${ver}`)
                        .join(', ')
                    : 'Unavailable'}
                </dd>
              </dl>
            </section>

            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Storage &amp; disk pressure</h3>
                  <p>Managed quota utilization, host disk capacity, and artifact directories.</p>
                </div>
                <StatusBadge
                  status={
                    overview.storage.utilization_pct != null
                      ? `${overview.storage.utilization_pct.toFixed(1)}% used`
                      : 'Unavailable'
                  }
                  variant={
                    overview.storage.utilization_pct == null
                      ? 'warning'
                      : storagePct >= 90
                        ? 'critical'
                        : storagePct >= 75
                          ? 'warning'
                          : 'safe'
                  }
                />
              </div>
              <div className="admin-pressure-block">
                <div className="admin-pressure-head">
                  <span>Managed storage quota</span>
                  <strong className="mono-value">
                    {formatBytes(overview.storage.used_bytes)} / {formatBytes(overview.storage.quota_bytes)}
                  </strong>
                </div>
                <div
                  className="admin-pressure-track"
                  role="progressbar"
                  aria-label="Managed storage utilization"
                  aria-valuenow={Math.round(storagePct)}
                  aria-valuemin={0}
                  aria-valuemax={100}
                >
                  <div
                    className={`admin-pressure-fill ${storagePressureClass}`}
                    style={{ width: `${storagePct}%` }}
                  />
                </div>
              </div>
              <dl className="admin-dl">
                <dt>Available quota</dt>
                <dd>{formatBytes(overview.storage.available_bytes)}</dd>
                <dt>Minimum free reserve</dt>
                <dd>{formatBytes(overview.storage.minimum_free_bytes)}</dd>
                <dt>Host disk free / total</dt>
                <dd>
                  {overview.storage.disk_free_bytes != null && overview.storage.disk_total_bytes != null
                    ? `${formatBytes(overview.storage.disk_free_bytes)} / ${formatBytes(overview.storage.disk_total_bytes)}`
                    : 'Unavailable'}
                </dd>
                <dt>Retention candidates</dt>
                <dd>{overview.storage.retention_candidates.length}</dd>
              </dl>
              <div className="admin-dir-pills" aria-label="Storage directory accessibility">
                <StatusBadge
                  status={`jobs: ${overview.storage.jobs_dir_accessible ? 'Accessible' : 'Unavailable'}`}
                  variant={overview.storage.jobs_dir_accessible ? 'safe' : 'critical'}
                />
                <StatusBadge
                  status={`live: ${overview.storage.live_dir_accessible ? 'Accessible' : 'Unavailable'}`}
                  variant={overview.storage.live_dir_accessible ? 'safe' : 'critical'}
                />
                <StatusBadge
                  status={`floorplans: ${overview.storage.floorplan_dir_accessible ? 'Accessible' : 'Unavailable'}`}
                  variant={overview.storage.floorplan_dir_accessible ? 'safe' : 'critical'}
                />
              </div>
            </section>

            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Hardware resources</h3>
                  <p>Host CPU/RAM and CUDA GPU/VRAM telemetry.</p>
                </div>
                <StatusBadge
                  status={overview.resources.cuda_available ? 'CUDA available' : 'CPU mode'}
                  variant={overview.resources.cuda_available ? 'safe' : 'info'}
                />
              </div>
              <dl className="admin-dl">
                <dt>System CPU utilization</dt>
                <dd>{formatMetric(overview.resources.system_cpu_pct, '%')}</dd>
                <dt>Process RSS memory</dt>
                <dd>{formatMib(overview.resources.process_rss_mib)}</dd>
                <dt>Host RAM available / total</dt>
                <dd>
                  {overview.resources.ram_available_mib != null && overview.resources.ram_total_mib != null
                    ? `${formatMib(overview.resources.ram_available_mib)} / ${formatMib(overview.resources.ram_total_mib)}`
                    : 'Unavailable'}
                </dd>
                <dt>GPU device</dt>
                <dd>{overview.resources.gpu_name ?? 'Unavailable'}</dd>
                <dt>GPU utilization</dt>
                <dd>{formatMetric(overview.resources.gpu_utilization_pct, '%')}</dd>
                <dt>Process VRAM allocated</dt>
                <dd>{formatMib(overview.resources.process_vram_allocated_mib)}</dd>
                <dt>Process VRAM reserved</dt>
                <dd>{formatMib(overview.resources.process_vram_reserved_mib)}</dd>
              </dl>
              <div className="admin-scope-note">
                <strong>Measurement scope:</strong> {overview.resources.resource_scope || 'Shared host & process scope'}.
                Metrics shown as <em>Unavailable</em> are unreported by the host or runtime probe.
              </div>
            </section>
          </div>

          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>Dependencies</h3>
                <p>Runtime library and external binary availability.</p>
              </div>
            </div>
            {overview.dependencies.length === 0 ? (
              <div className="empty-state">No runtime dependencies reported.</div>
            ) : (
              <div className="table-container">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">Dependency</th>
                      <th scope="col">Status</th>
                      <th scope="col">Version</th>
                      <th scope="col">Detail</th>
                    </tr>
                  </thead>
                  <tbody>
                    {overview.dependencies.map((dep) => (
                      <tr key={dep.name}>
                        <td>
                          <strong>{dep.name}</strong>
                        </td>
                        <td>
                          <StatusBadge
                            status={dep.status === 'available' ? 'Available' : 'Unavailable'}
                            variant={dep.status === 'available' ? 'safe' : 'critical'}
                          />
                        </td>
                        <td className="mono">{dep.version ?? 'Unavailable'}</td>
                        <td>{dep.detail || '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>Model checkpoints</h3>
                <p>Configured inference model weights and disk verification.</p>
              </div>
            </div>
            {overview.models.length === 0 ? (
              <div className="empty-state">No model checkpoints configured.</div>
            ) : (
              <div className="table-container">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">Model</th>
                      <th scope="col">Role</th>
                      <th scope="col">Status</th>
                      <th scope="col">Size</th>
                      <th scope="col">Path</th>
                    </tr>
                  </thead>
                  <tbody>
                    {overview.models.map((model) => (
                      <tr key={model.id}>
                        <td>
                          <strong>{model.name}</strong>
                          <div className="caption mono-value">{model.id}</div>
                        </td>
                        <td>{model.role}</td>
                        <td>
                          <StatusBadge
                            status={model.available ? 'Available' : 'Unavailable'}
                            variant={model.available ? 'safe' : 'critical'}
                          />
                        </td>
                        <td className="mono">
                          {model.size_mb != null ? `${model.size_mb.toFixed(1)} MB` : 'Unavailable'}
                        </td>
                        <td className="mono">{model.path}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      )}

      {activeTab === 'workers' && overview && (
        <div
          id="admin-panel-workers"
          role="tabpanel"
          aria-labelledby="admin-tab-workers"
          className="admin-workspace"
        >
          <div className="admin-grid-2">
            <section className="panel admin-worker-card">
              <div className="panel-heading">
                <div>
                  <h3>Offline job worker</h3>
                  <p>Asynchronous video inference queue and worker heartbeat.</p>
                </div>
                <StatusBadge
                  status={overview.workers.offline_jobs.status}
                  variant={healthVariant(overview.workers.offline_jobs.status)}
                />
              </div>
              <dl className="admin-dl">
                <dt>Worker thread</dt>
                <dd>{overview.workers.offline_jobs.worker_alive ? 'Alive' : 'Down'}</dd>
                <dt>Pending / Processing</dt>
                <dd>
                  {overview.workers.offline_jobs.pending} pending · {overview.workers.offline_jobs.processing} processing
                  (cap {overview.workers.offline_jobs.capacity})
                </dd>
                <dt>Completed / Failed / Cancelled</dt>
                <dd>
                  {overview.workers.offline_jobs.completed} / {overview.workers.offline_jobs.failed} /{' '}
                  {overview.workers.offline_jobs.cancelled}
                </dd>
              </dl>

              {overview.workers.offline_jobs.active_jobs.length === 0 ? (
                <div className="empty-state">No queued or processing offline jobs.</div>
              ) : (
                <div className="table-container">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th scope="col">Job</th>
                        <th scope="col">Status</th>
                        <th scope="col">Progress</th>
                        <th scope="col">Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {overview.workers.offline_jobs.active_jobs.map((job) => (
                        <tr key={job.job_id}>
                          <td>
                            <strong>{job.source_filename ?? 'Uploaded video'}</strong>
                            <div className="caption mono-value">{job.job_id}</div>
                          </td>
                          <td>
                            <StatusBadge status={job.status} variant={healthVariant(job.status)} />
                          </td>
                          <td className="mono">
                            {job.progress_pct != null ? `${job.progress_pct}%` : 'Unavailable'}
                          </td>
                          <td>
                            <button
                              type="button"
                              className="btn btn-danger btn-sm"
                              disabled={actionBusy !== null}
                              onClick={() => void handleOperationalAction('cancel_offline_job', job.job_id)}
                            >
                              {actionBusy === `cancel_offline_job:${job.job_id}` ? 'Cancelling…' : 'Cancel job'}
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            <section className="panel admin-worker-card">
              <div className="panel-heading">
                <div>
                  <h3>Live inference &amp; scheduler</h3>
                  <p>Stream admission capacity and GPU scheduler rejections.</p>
                </div>
                <StatusBadge
                  status={overview.workers.live_inference.status}
                  variant={healthVariant(overview.workers.live_inference.status)}
                />
              </div>
              <dl className="admin-dl">
                <dt>Active live sessions</dt>
                <dd>
                  {overview.workers.live_inference.active_sessions} / {overview.workers.live_inference.max_live} (exp.
                  ceiling {overview.workers.live_inference.experimental_ceiling})
                </dd>
                <dt>Scheduler queue / turns</dt>
                <dd>
                  {overview.workers.live_inference.scheduler_queued} queued ·{' '}
                  {overview.workers.live_inference.scheduler_turns} turns
                </dd>
                <dt>Rejected live / offline</dt>
                <dd>
                  {overview.workers.live_inference.rejected_live} live ·{' '}
                  {overview.workers.live_inference.rejected_offline} offline
                </dd>
                <dt>Last rejection reason</dt>
                <dd>{overview.workers.live_inference.last_rejection_reason ?? 'None'}</dd>
              </dl>
            </section>

            <section className="panel admin-worker-card">
              <div className="panel-heading">
                <div>
                  <h3>Recording worker</h3>
                  <p>Live session video export pipeline and frame drop counters.</p>
                </div>
                <StatusBadge
                  status={overview.workers.recordings.status}
                  variant={healthVariant(overview.workers.recordings.status)}
                />
              </div>
              <dl className="admin-dl">
                <dt>Active / Completed</dt>
                <dd>
                  {overview.workers.recordings.active_recordings} active ·{' '}
                  {overview.workers.recordings.completed_recordings} completed
                </dd>
                <dt>Total dropped frames</dt>
                <dd>{overview.workers.recordings.total_dropped_frames}</dd>
                <dt>Quota warnings</dt>
                <dd>{overview.workers.recordings.quota_exhausted_warnings}</dd>
              </dl>
            </section>

            <section className="panel admin-worker-card">
              <div className="panel-heading">
                <div>
                  <h3>Simulation worker</h3>
                  <p>Bounded synthetic crowd simulation runner and solver readiness.</p>
                </div>
                <StatusBadge
                  status={overview.workers.simulation.status}
                  variant={healthVariant(overview.workers.simulation.status)}
                />
              </div>
              <dl className="admin-dl">
                <dt>Worker / Solver</dt>
                <dd>
                  {overview.workers.simulation.worker_available ? 'Worker ready' : 'Unavailable'} ·{' '}
                  {overview.workers.simulation.solver_installed ? 'Solver installed' : 'Solver missing'}
                </dd>
                <dt>Active run</dt>
                <dd className="mono-value">{overview.workers.simulation.active_run_id ?? 'None'}</dd>
                <dt>Queued / Running</dt>
                <dd>
                  {overview.workers.simulation.queued} queued · {overview.workers.simulation.running} running
                </dd>
                <dt>Completed / Failed</dt>
                <dd>
                  {overview.workers.simulation.completed} completed · {overview.workers.simulation.failed} failed
                </dd>
              </dl>
            </section>
          </div>

          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>Cameras &amp; connectivity</h3>
                <p>Live camera state, observation freshness, frame rates, and safe session controls.</p>
              </div>
            </div>

            <div className="admin-filter-row">
              <div className="admin-filter-pills" role="group" aria-label="Filter cameras by health state">
                {(
                  [
                    ['all', 'All'],
                    ['active', 'Active'],
                    ['stale', 'Stale'],
                    ['failed', 'Failed'],
                    ['disabled', 'Disabled'],
                  ] as const
                ).map(([filterKey, label]) => (
                  <button
                    key={filterKey}
                    type="button"
                    className="m96-pill"
                    aria-pressed={cameraFilter === filterKey}
                    onClick={() => setCameraFilter(filterKey)}
                  >
                    {label} ({cameraCounts[filterKey]})
                  </button>
                ))}
              </div>
            </div>

            {filteredCameras.length === 0 ? (
              <div className="empty-state">
                {overview.cameras.length === 0
                  ? 'No cameras registered in the workspace.'
                  : 'No cameras match the selected health filter.'}
              </div>
            ) : (
              <div className="table-container">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">Camera</th>
                      <th scope="col">State</th>
                      <th scope="col">Freshness</th>
                      <th scope="col">FPS (Src / Analyzed)</th>
                      <th scope="col">Dropped</th>
                      <th scope="col">Recording</th>
                      <th scope="col">Last error</th>
                      <th scope="col">Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredCameras.map((cam) => {
                      const canStop = ACTIVE_CAMERA_STATES.has(cam.state.toLowerCase());
                      return (
                        <tr key={cam.id}>
                          <td>
                            <strong>{cam.display_name}</strong>
                            <div className="caption mono-value">
                              {cam.id} · {cam.source_kind}:{cam.source_id} · owner: {cam.owner_username}
                            </div>
                          </td>
                          <td>
                            <StatusBadge status={cam.enabled ? cam.state : 'disabled'} variant={cameraStateVariant(cam)} />
                          </td>
                          <td>
                            <div>{cam.fresh ? 'Fresh' : 'Stale'}</div>
                            <div className="caption mono-value">
                              age: {formatMetric(cam.age_ms, ' ms', 0)}
                            </div>
                          </td>
                          <td className="mono">
                            {formatMetric(cam.source_fps)} / {formatMetric(cam.analyzed_fps)}
                          </td>
                          <td className="mono">{formatMetric(cam.dropped_frames, '', 0)}</td>
                          <td>{cam.recording_enabled ? 'Enabled' : 'Off'}</td>
                          <td>{cam.last_error ?? 'None'}</td>
                          <td>
                            {canStop ? (
                              <button
                                type="button"
                                className="btn btn-danger btn-sm"
                                disabled={actionBusy !== null}
                                onClick={() => void handleOperationalAction('stop_camera_session', cam.id)}
                              >
                                {actionBusy === `stop_camera_session:${cam.id}` ? 'Stopping…' : 'Stop session'}
                              </button>
                            ) : (
                              <span className="caption">—</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      )}

      {activeTab === 'users' && (
        <div
          id="admin-panel-users"
          role="tabpanel"
          aria-labelledby="admin-tab-users"
          className="admin-workspace"
        >
          {accountsError && (
            <div className="callout callout-critical" role="alert">
              <strong>Accounts unavailable:</strong> {accountsError}
            </div>
          )}

          {accountsData && (
            <section className="admin-kpi-grid-5" aria-label="Account role summary">
              <div className="admin-kpi-card">
                <small>Total accounts</small>
                <strong>{accountsData.summary.total}</strong>
              </div>
              <div className="admin-kpi-card">
                <small>Admins</small>
                <strong>{accountsData.summary.admin}</strong>
              </div>
              <div className="admin-kpi-card">
                <small>Operators</small>
                <strong>{accountsData.summary.operator}</strong>
              </div>
              <div className="admin-kpi-card">
                <small>Viewers</small>
                <strong>{accountsData.summary.viewer}</strong>
              </div>
              <div className="admin-kpi-card">
                <small>Active sessions</small>
                <strong>{accountsData.summary.active_sessions}</strong>
              </div>
            </section>
          )}

          {userNotice && (
            <div className="callout callout-info" role="status">
              {userNotice}
            </div>
          )}
          {userError && (
            <div className="callout callout-critical" role="alert">
              {userError}
            </div>
          )}

          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>Create account</h3>
                <p>Provision a new CrowdDNA user with an explicit RBAC role and 12+ character password.</p>
              </div>
            </div>
            <form className="admin-form-grid" onSubmit={(e) => void handleCreateAccount(e)}>
              <label className="admin-field" htmlFor="admin-create-username">
                Username
                <input
                  id="admin-create-username"
                  type="text"
                  value={newUsername}
                  onChange={(e) => setNewUsername(e.target.value)}
                  placeholder="operator-b"
                  autoComplete="off"
                />
              </label>
              <label className="admin-field" htmlFor="admin-create-role">
                Role
                <select
                  id="admin-create-role"
                  value={newRole}
                  onChange={(e) => setNewRole(e.target.value as AccountRole)}
                >
                  <option value="operator">operator</option>
                  <option value="viewer">viewer</option>
                  <option value="admin">admin</option>
                </select>
              </label>
              <label className="admin-field" htmlFor="admin-create-password">
                Password (min 12 characters)
                <input
                  id="admin-create-password"
                  type="password"
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  placeholder="At least 12 characters"
                  autoComplete="new-password"
                />
              </label>
              <div>
                <button type="submit" className="btn btn-primary" disabled={userBusy !== null}>
                  {userBusy === 'create' ? 'Creating…' : 'Create account'}
                </button>
              </div>
            </form>
          </section>

          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>Registered accounts &amp; active sessions</h3>
                <p>
                  Changing an account&apos;s role immediately revokes all active sessions for that user. Self-role changes
                  and self-session revocation are disabled.
                </p>
              </div>
            </div>

            {!accountsData || accountsData.accounts.length === 0 ? (
              <div className="empty-state">No user accounts found.</div>
            ) : (
              <div className="table-container">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">Username</th>
                      <th scope="col">Current role</th>
                      <th scope="col">Active sessions</th>
                      <th scope="col">Last session expires</th>
                      <th scope="col">Owned artifacts</th>
                      <th scope="col">Role management</th>
                      <th scope="col">Sessions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {accountsData.accounts.map((item) => {
                      const isSelf = item.username === account.username;
                      const selectedRole = draftRoles[item.username] ?? item.role;
                      return (
                        <tr key={item.username}>
                          <td>
                            <strong>{item.username}</strong>
                            {isSelf && <span className="caption"> (You)</span>}
                          </td>
                          <td>
                            <StatusBadge
                              status={item.role}
                              variant={
                                item.role === 'admin' ? 'info' : item.role === 'operator' ? 'safe' : 'neutral'
                              }
                            />
                          </td>
                          <td className="mono">{item.active_sessions}</td>
                          <td>
                            {item.last_session_expires_at != null
                              ? formatTimestamp(item.last_session_expires_at)
                              : 'None'}
                          </td>
                          <td className="mono">{item.owned_artifacts}</td>
                          <td>
                            <div className="admin-inline-actions">
                              <select
                                className="select admin-role-select"
                                aria-label={`Role for ${item.username}`}
                                value={selectedRole}
                                disabled={isSelf || userBusy !== null}
                                onChange={(e) =>
                                  setDraftRoles((prev) => ({
                                    ...prev,
                                    [item.username]: e.target.value as AccountRole,
                                  }))
                                }
                              >
                                <option value="admin">admin</option>
                                <option value="operator">operator</option>
                                <option value="viewer">viewer</option>
                              </select>
                              <button
                                type="button"
                                className="btn btn-secondary btn-sm"
                                disabled={isSelf || userBusy !== null || selectedRole === item.role}
                                onClick={() => void handleUpdateRole(item.username)}
                              >
                                {userBusy === `role:${item.username}` ? 'Updating…' : 'Update role'}
                              </button>
                            </div>
                          </td>
                          <td>
                            <button
                              type="button"
                              className="btn btn-danger btn-sm"
                              disabled={isSelf || userBusy !== null}
                              onClick={() => void handleRevokeSessions(item.username)}
                            >
                              {userBusy === `revoke:${item.username}` ? 'Revoking…' : 'Revoke sessions'}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      )}

      {activeTab === 'audit' && (
        <div
          id="admin-panel-audit"
          role="tabpanel"
          aria-labelledby="admin-tab-audit"
          className="admin-workspace"
        >
          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>Actionable errors &amp; warnings</h3>
                <p>Active component faults with remediation hints from backend diagnostics.</p>
              </div>
              <StatusBadge
                status={`${errorCount} ${errorCount === 1 ? 'issue' : 'issues'}`}
                variant={errorCount > 0 ? 'critical' : 'safe'}
              />
            </div>

            {!overview || overview.errors.length === 0 ? (
              <div className="empty-state">No active system errors or degraded component warnings.</div>
            ) : (
              <ul className="admin-error-list">
                {overview.errors.map((err, idx) => (
                  <li
                    key={`${err.category}-${err.source_id}-${idx}`}
                    className={`admin-error-item ${err.severity === 'critical' ? 'is-critical' : 'is-warning'}`}
                  >
                    <div className="admin-error-head">
                      <div className="admin-inline-actions">
                        <StatusBadge
                          status={err.severity}
                          variant={err.severity === 'critical' ? 'critical' : 'warning'}
                        />
                        <strong>{err.category}</strong>
                        <span className="mono-value">{err.source_id}</span>
                      </div>
                      <span className="caption">{formatTimestamp(err.timestamp)}</span>
                    </div>
                    <div>{err.message}</div>
                    <div className="caption">
                      <strong>Action hint:</strong> {err.action_hint}
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>

          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>Operational audit logs</h3>
                <p>Immutable security, RBAC, and administrative action history.</p>
              </div>
            </div>

            <div className="admin-form-grid" style={{ marginBottom: '14px' }}>
              <label className="admin-field" htmlFor="admin-audit-search">
                Search audit logs
                <input
                  id="admin-audit-search"
                  type="search"
                  value={auditSearch}
                  onChange={(e) => {
                    setAuditSearch(e.target.value);
                    setAuditOffset(0);
                  }}
                  placeholder="Search target, event, or actor"
                />
              </label>
              <label className="admin-field" htmlFor="admin-audit-event">
                Event filter
                <input
                  id="admin-audit-event"
                  type="text"
                  value={auditEvent}
                  onChange={(e) => {
                    setAuditEvent(e.target.value);
                    setAuditOffset(0);
                  }}
                  placeholder="e.g. account_role_updated"
                />
              </label>
              <label className="admin-field" htmlFor="admin-audit-actor">
                Actor filter
                <input
                  id="admin-audit-actor"
                  type="text"
                  value={auditActor}
                  onChange={(e) => {
                    setAuditActor(e.target.value);
                    setAuditOffset(0);
                  }}
                  placeholder="e.g. admin"
                />
              </label>
              <div className="admin-inline-actions">
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => {
                    setAuditSearch('');
                    setAuditEvent('');
                    setAuditActor('');
                    setAuditOffset(0);
                  }}
                >
                  Clear filters
                </button>
              </div>
            </div>

            {auditError && (
              <div className="callout callout-critical" role="alert" style={{ marginBottom: '12px' }}>
                {auditError}
              </div>
            )}

            {auditLoading && !auditLogs ? (
              <div className="empty-state" aria-busy="true">
                Loading audit logs…
              </div>
            ) : !auditLogs || auditLogs.items.length === 0 ? (
              <div className="empty-state">No audit log entries match the current filters.</div>
            ) : (
              <>
                <div className="table-container">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th scope="col">Recorded at</th>
                        <th scope="col">Actor</th>
                        <th scope="col">Event</th>
                        <th scope="col">Target</th>
                        <th scope="col">ID</th>
                      </tr>
                    </thead>
                    <tbody>
                      {auditLogs.items.map((entry) => (
                        <tr key={String(entry.id)}>
                          <td>{formatTimestamp(entry.recorded_at)}</td>
                          <td>{entry.actor ?? 'system'}</td>
                          <td className="mono">{entry.event}</td>
                          <td className="mono">{entry.target ?? '—'}</td>
                          <td className="mono">{entry.id}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="admin-pagination">
                  <span className="caption">
                    Showing {auditLogs.offset + 1}–{auditLogs.offset + auditLogs.items.length} of {auditLogs.total}
                  </span>
                  <div className="admin-inline-actions">
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={auditOffset === 0 || auditLoading}
                      onClick={() => setAuditOffset((prev) => Math.max(0, prev - AUDIT_PAGE_SIZE))}
                    >
                      Previous
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={!auditLogs.has_more || auditLoading}
                      onClick={() => setAuditOffset((prev) => prev + AUDIT_PAGE_SIZE)}
                    >
                      Next
                    </button>
                  </div>
                </div>
              </>
            )}
          </section>
        </div>
      )}
    </div>
  );
}

export function AdminWorkspace() {
  const { account, loading } = useAuth();

  if (loading) {
    return (
      <section className="panel" aria-busy="true" role="status">
        Verifying administrator session…
      </section>
    );
  }

  if (!account || account.role !== 'admin') {
    return (
      <section className="panel admin-forbidden" role="alert" data-testid="admin-forbidden">
        <StatusBadge status="403 Forbidden" variant="critical" />
        <h2>Administrator access required</h2>
        <p>
          You do not have permission to view the Administration &amp; System Health workspace. An authenticated account
          with the <strong>admin</strong> role is required to inspect host telemetry, manage user accounts, or run
          operational actions.
        </p>
        <Link to="/" className="btn btn-primary btn-sm">
          Return to Overview
        </Link>
      </section>
    );
  }

  return <AdminWorkspaceContent account={account} />;
}

export default AdminWorkspace;
