import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { ApiError } from '../../../api/errors';
import { useAuth } from '../../../providers/AuthProvider';
import { listFloors, listOperationalEvents, listVenues } from '../../venues/api';
import type { Floor, OperationalEvent, Venue } from '../../venues/types';
import { CameraDrawer } from '../components/CameraDrawer';
import {
  ACTIVE_CAMERA_STATUSES,
  ALL_CAMERA_STATUSES,
  controlCameraSession,
  createCamera,
  deleteCamera,
  loadCameras,
  loadEnrolledSources,
  testCameraConnection,
  updateCamera,
  type CameraCreatePayload,
  type CameraFilters,
  type CameraListResponse,
  type CameraUpdatePayload,
  type ConnectionTestResult,
  type EnrolledSourceInfo,
  type ManagedCamera,
} from '../api';
import './cameras.css';

function formatTimestamp(epochSeconds?: number | null): string {
  if (epochSeconds == null) return 'Never observed';
  return new Date(epochSeconds * 1000).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

function connectivityText(camera: ManagedCamera): string {
  if (camera.connectivity_status === 'reachable') return 'Connectivity reachable';
  if (camera.connectivity_status === 'unreachable') return 'Connectivity unreachable';
  return 'Connectivity unverified';
}

export function CameraManagementPage() {
  const { account } = useAuth();
  const isAdmin = account?.role === 'admin';
  const canControl = account?.role === 'admin' || account?.role === 'operator';
  const isViewer = account?.role === 'viewer';

  const [searchParams, setSearchParams] = useSearchParams();
  const [data, setData] = useState<CameraListResponse | null>(null);
  const [sources, setSources] = useState<EnrolledSourceInfo[]>([]);
  const [venues, setVenues] = useState<Venue[]>([]);
  const [venueFloors, setVenueFloors] = useState<Floor[]>([]);
  const [venueEvents, setVenueEvents] = useState<OperationalEvent[]>([]);
  const [selectedId, setSelectedId] = useState<string>('');
  const [filters, setFilters] = useState<CameraFilters>(() => ({
    search: '',
    status: '',
    kind: '',
    tag: '',
    enabled: '',
    venue_id: searchParams.get('venue_id') ?? '',
    floor_id: searchParams.get('floor_id') ?? '',
    event_id: searchParams.get('event_id') ?? '',
  }));
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [permissionError, setPermissionError] = useState('');
  const [actionBusy, setActionBusy] = useState('');
  const [actionNotice, setActionNotice] = useState('');
  const [testOutcome, setTestOutcome] = useState<ConnectionTestResult | null>(null);
  const [drawerMode, setDrawerMode] = useState<'create' | 'edit' | null>(null);
  const [drawerSaving, setDrawerSaving] = useState(false);
  const [drawerError, setDrawerError] = useState('');
  const [refreshTick, setRefreshTick] = useState(0);

  const fetchAll = useCallback(
    (signal?: AbortSignal, silent = false) => {
      if (!silent) setLoading(true);
      loadCameras(filters, signal)
        .then(payload => {
          if (signal?.aborted) return;
          setData(payload);
          setError('');
          setPermissionError('');
          setSelectedId(prior => {
            if (prior && payload.cameras.some(cam => cam.id === prior)) return prior;
            return payload.cameras[0]?.id ?? '';
          });
        })
        .catch(cause => {
          if (signal?.aborted) return;
          if (cause instanceof ApiError && cause.statusCode === 403) {
            setPermissionError(cause.message || 'Permission denied for camera inventory.');
          } else {
            setError(cause instanceof Error ? cause.message : 'Unable to load camera inventory.');
          }
        })
        .finally(() => {
          if (!signal?.aborted) setLoading(false);
        });
    },
    [filters],
  );

  // Defensive venue option fetch before main camera inventory fetch
  useEffect(() => {
    const controller = new AbortController();
    listVenues(controller.signal)
      .then((list) => {
        if (!controller.signal.aborted) setVenues(list);
      })
      .catch(() => {
        if (!controller.signal.aborted) setVenues([]);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!filters.venue_id) {
      setVenueFloors([]);
      setVenueEvents([]);
      return;
    }
    const controller = new AbortController();
    Promise.allSettled([
      listFloors(filters.venue_id, controller.signal),
      listOperationalEvents(filters.venue_id, undefined, controller.signal),
    ]).then(([floorsRes, eventsRes]) => {
      if (controller.signal.aborted) return;
      setVenueFloors(floorsRes.status === 'fulfilled' ? floorsRes.value : []);
      setVenueEvents(eventsRes.status === 'fulfilled' ? eventsRes.value : []);
    });
    return () => controller.abort();
  }, [filters.venue_id]);

  const updateVenueScope = useCallback(
    (patch: { venue_id?: string; floor_id?: string; event_id?: string }) => {
      const next = { ...filters, ...patch };
      setFilters(next);
      const params = new URLSearchParams(searchParams);
      if (next.venue_id) params.set('venue_id', next.venue_id);
      else params.delete('venue_id');
      if (next.floor_id) params.set('floor_id', next.floor_id);
      else params.delete('floor_id');
      if (next.event_id) params.set('event_id', next.event_id);
      else params.delete('event_id');
      setSearchParams(params, { replace: true });
    },
    [filters, searchParams, setSearchParams],
  );

  useEffect(() => {
    const controller = new AbortController();
    fetchAll(controller.signal, false);
    loadEnrolledSources(controller.signal)
      .then(list => {
        if (!controller.signal.aborted) setSources(list);
      })
      .catch(() => {});
    return () => controller.abort();
  }, [fetchAll, refreshTick]);

  const hasActiveCameras = (data?.summary.active_monitoring ?? 0) > 0;
  useEffect(() => {
    if (!hasActiveCameras) return;
    const timer = window.setInterval(() => {
      fetchAll(undefined, true);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [hasActiveCameras, fetchAll]);

  const cameras = useMemo(() => data?.cameras ?? [], [data?.cameras]);
  const selectedCamera = useMemo(
    () => cameras.find(cam => cam.id === selectedId) ?? cameras[0] ?? null,
    [cameras, selectedId],
  );

  const availableTags = useMemo(() => {
    const set = new Set<string>();
    for (const cam of cameras) {
      for (const tag of cam.tags) set.add(tag);
    }
    return [...set].sort();
  }, [cameras]);

  async function handleDrawerSubmit(payload: CameraCreatePayload | CameraUpdatePayload) {
    setDrawerSaving(true);
    setDrawerError('');
    try {
      if (drawerMode === 'create') {
        const created = await createCamera(payload as CameraCreatePayload);
        setSelectedId(created.id);
        setActionNotice(`Registered camera "${created.display_name}".`);
      } else if (drawerMode === 'edit' && selectedCamera) {
        const updated = await updateCamera(selectedCamera.id, payload as CameraUpdatePayload);
        setSelectedId(updated.id);
        setActionNotice(`Updated "${updated.display_name}" (config v${updated.version}).`);
      }
      setDrawerMode(null);
      setRefreshTick(n => n + 1);
    } catch (cause) {
      if (cause instanceof ApiError && cause.statusCode === 403) {
        setPermissionError(cause.message);
        setDrawerMode(null);
      } else {
        setDrawerError(cause instanceof Error ? cause.message : 'Unable to save camera configuration.');
      }
    } finally {
      setDrawerSaving(false);
    }
  }

  async function handleTestConnection(camera: ManagedCamera) {
    setActionBusy(`test:${camera.id}`);
    setError('');
    setActionNotice('');
    try {
      const result = await testCameraConnection(camera.id);
      setTestOutcome(result);
      setActionNotice(
        `${camera.display_name}: ${result.detail}${result.latency_ms != null ? ` (${result.latency_ms.toFixed(1)} ms)` : ''}`,
      );
      setRefreshTick(n => n + 1);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Connection test failed.');
    } finally {
      setActionBusy('');
    }
  }

  async function handleControl(
    camera: ManagedCamera,
    action: 'start' | 'stop' | 'pause' | 'resume' | 'reconnect',
  ) {
    setActionBusy(`${action}:${camera.id}`);
    setError('');
    setActionNotice('');
    try {
      const updated = await controlCameraSession(camera.id, action);
      setActionNotice(`${updated.display_name}: session ${action} acknowledged (${updated.status}).`);
      setRefreshTick(n => n + 1);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : `Unable to ${action} camera monitoring.`);
    } finally {
      setActionBusy('');
    }
  }

  async function handleToggleEnabled(camera: ManagedCamera) {
    setActionBusy(`toggle:${camera.id}`);
    setError('');
    try {
      const updated = await updateCamera(camera.id, {
        expected_version: camera.version,
        enabled: !camera.enabled,
      });
      setActionNotice(`${updated.display_name} ${updated.enabled ? 'enabled' : 'disabled'}.`);
      setRefreshTick(n => n + 1);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to update camera enabled state.');
    } finally {
      setActionBusy('');
    }
  }

  async function handleDelete(camera: ManagedCamera) {
    setActionBusy(`delete:${camera.id}`);
    setError('');
    try {
      await deleteCamera(camera.id);
      setActionNotice(
        `Removed camera "${camera.display_name}" from inventory. Historical session recordings remain preserved.`,
      );
      setSelectedId('');
      setRefreshTick(n => n + 1);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to remove camera.');
    } finally {
      setActionBusy('');
    }
  }

  const summary = data?.summary;
  const admission = data?.admission;
  const resources = data?.resources;
  const selectedActive = selectedCamera ? ACTIVE_CAMERA_STATUSES.has(selectedCamera.status) : false;

  return (
    <div className="cam-page" data-testid="camera-management-page">
      <div className="cam-head">
        <div>
          <h2>Camera Inventory &amp; Diagnostics</h2>
          <p>
            Manage persistent enrolled camera definitions, run non-destructive source probes, and monitor live admission without auto-assuming hardware reachability.
          </p>
        </div>
        <div className="cam-head-actions">
          <Link
            className="btn btn-secondary btn-sm"
            to={filters.venue_id ? `/wall?venue_id=${encodeURIComponent(filters.venue_id)}` : '/wall'}
          >
            Open Camera Wall
          </Link>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setRefreshTick(n => n + 1)}
          >
            Refresh inventory
          </button>
          {isAdmin && (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => {
                setDrawerError('');
                setDrawerMode('create');
              }}
            >
              Register camera
            </button>
          )}
        </div>
      </div>

      {isViewer && (
        <div className="callout callout-info" role="status">
          Read-only viewer scope: you can inspect cameras assigned to your account. Operators control monitoring; administrators manage inventory.
        </div>
      )}

      {permissionError && (
        <div className="callout callout-critical" role="alert">
          <strong>Permission denied:</strong> {permissionError}
        </div>
      )}

      {error && (
        <div className="callout callout-warning" role="alert">
          {error}
        </div>
      )}

      {actionNotice && (
        <div className="callout callout-info" role="status">
          {actionNotice}
        </div>
      )}

      {/* 5 Summary KPI Cards */}
      <div className="cam-kpi-grid">
        <div className="metric-card">
          <div>
            <small>Registered Cameras</small>
            <strong>{summary?.total ?? 0}</strong>
            <em>{summary?.registered ?? 0} awaiting first stream</em>
          </div>
        </div>
        <div className="metric-card">
          <div>
            <small>Enabled</small>
            <strong>{summary?.enabled ?? 0}</strong>
            <em>{summary?.disabled ?? 0} disabled</em>
          </div>
        </div>
        <div className="metric-card">
          <div>
            <small>Active Monitoring</small>
            <strong>{summary?.active_monitoring ?? 0}</strong>
            <em>{summary?.unmonitored ?? 0} unmonitored prior cameras</em>
          </div>
        </div>
        <div className="metric-card">
          <div>
            <small>Healthy Streaming</small>
            <strong>{summary?.streaming ?? 0}</strong>
            <em>Fresh within stale threshold</em>
          </div>
        </div>
        <div className="metric-card">
          <div>
            <small>Stale / Failed</small>
            <strong>{(summary?.stale ?? 0) + (summary?.failed ?? 0)}</strong>
            <em>{summary?.stale ?? 0} stale · {summary?.failed ?? 0} failed</em>
          </div>
        </div>
      </div>

      {/* Clearly Labelled Shared Host Resource & Admission Panel */}
      {resources && admission && (
        <section className="panel cam-shared-panel" data-testid="shared-resource-panel">
          <div>
            <h3>Shared Host Resources &amp; Concurrent Capacity</h3>
            <p style={{ margin: 0, fontSize: '0.72rem' }}>
              Process-wide and host-wide telemetry ({resources.scope ?? 'shared_process_and_system'}), never per-camera allocations. Camera registration is decoupled from simultaneous GPU inference capacity.
            </p>
          </div>
          <div className="cam-shared-metrics">
            <span>
              <strong>
                {admission.active_live_sessions}/{admission.configured_max_live_sessions} active concurrent slots
              </strong>{' '}
              ({admission.mode === 'experimental_two_stream' ? 'experimental cap 2' : 'safe default cap 1'})
            </span>
            <span>
              Offline jobs: <strong>{admission.offline_excluded ? 'excluded while live active' : 'idle'}</strong>
            </span>
            <span>
              Shared system CPU: <strong>{resources.cpu_pct != null ? `${resources.cpu_pct}%` : 'Unavailable'}</strong>
            </span>
            <span>
              Shared process RAM: <strong>{resources.rss_mib != null ? `${resources.rss_mib.toFixed(0)} MiB` : 'Unavailable'}</strong>
            </span>
            <span>
              Shared process VRAM:{' '}
              <strong>
                {resources.vram_allocated_mib != null
                  ? `${resources.vram_allocated_mib.toFixed(0)} / ${resources.vram_reserved_mib?.toFixed(0) ?? '—'} MiB`
                  : 'Unavailable'}
              </strong>
            </span>
            <span>
              GPU utilization:{' '}
              <strong>
                {resources.gpu_utilization_pct != null ? `${resources.gpu_utilization_pct}%` : 'Unavailable'}
              </strong>
            </span>
          </div>
        </section>
      )}

      {/* Search & Filter Toolbar */}
      <section className="panel">
        <div className="cam-filter-bar">
          <label className="field">
            <span>Search inventory</span>
            <input
              className="form-control"
              type="search"
              placeholder="Filter by name, enrolled source, location or tag…"
              value={filters.search ?? ''}
              onChange={e => setFilters(prev => ({ ...prev, search: e.target.value }))}
            />
          </label>
          <label className="field">
            <span>Lifecycle status</span>
            <select
              className="form-select"
              aria-label="Filter by lifecycle status"
              value={filters.status ?? ''}
              onChange={e => setFilters(prev => ({ ...prev, status: e.target.value }))}
            >
              <option value="">All states</option>
              {ALL_CAMERA_STATUSES.map(st => (
                <option key={st} value={st}>{st}</option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Source type</span>
            <select
              className="form-select"
              aria-label="Filter by source type"
              value={filters.kind ?? ''}
              onChange={e => setFilters(prev => ({ ...prev, kind: e.target.value }))}
            >
              <option value="">All types</option>
              <option value="rtsp">RTSP</option>
              <option value="http">HTTP</option>
              <option value="webcam">Webcam</option>
              <option value="replay">Replay</option>
            </select>
          </label>
          <label className="field">
            <span>Tag</span>
            <select
              className="form-select"
              aria-label="Filter by tag"
              value={filters.tag ?? ''}
              onChange={e => setFilters(prev => ({ ...prev, tag: e.target.value }))}
            >
              <option value="">All tags</option>
              {availableTags.map(tag => (
                <option key={tag} value={tag}>{tag}</option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Enabled</span>
            <select
              className="form-select"
              aria-label="Filter by enabled state"
              value={filters.enabled ?? ''}
              onChange={e => setFilters(prev => ({ ...prev, enabled: e.target.value as '' | 'true' | 'false' }))}
            >
              <option value="">All</option>
              <option value="true">Enabled only</option>
              <option value="false">Disabled only</option>
            </select>
          </label>
          <label className="field">
            <span>Venue</span>
            <select
              className="form-select"
              aria-label="Filter by venue"
              value={filters.venue_id ?? ''}
              onChange={e =>
                updateVenueScope({
                  venue_id: e.target.value,
                  floor_id: '',
                  event_id: '',
                })
              }
            >
              <option value="">All venues</option>
              {venues.map(v => (
                <option key={v.id} value={v.id}>{v.name}</option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Floor</span>
            <select
              className="form-select"
              aria-label="Filter by floor"
              disabled={!filters.venue_id}
              value={filters.floor_id ?? ''}
              onChange={e => updateVenueScope({ floor_id: e.target.value })}
            >
              <option value="">All floors</option>
              {venueFloors.map(f => (
                <option key={f.id} value={f.id}>L{f.level_order} · {f.name}</option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Operational event</span>
            <select
              className="form-select"
              aria-label="Filter by operational event"
              disabled={!filters.venue_id}
              value={filters.event_id ?? ''}
              onChange={e => updateVenueScope({ event_id: e.target.value })}
            >
              <option value="">All events</option>
              {venueEvents.map(ev => (
                <option key={ev.id} value={ev.id}>{ev.name} ({ev.status})</option>
              ))}
            </select>
          </label>
        </div>
      </section>

      {loading && !data ? (
        <section className="panel" aria-busy="true">
          <div className="empty-state">Loading persistent camera registry and live diagnostics…</div>
        </section>
      ) : (
        <div className="cam-main-grid">
          {/* Inventory Table */}
          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>Enrolled Cameras ({cameras.length})</h3>
                <p>Select a camera to inspect telemetry, test connectivity, or control monitoring.</p>
              </div>
            </div>
            {cameras.length === 0 ? (
              <div className="empty-state">
                No cameras match the active filters or permission scope.
              </div>
            ) : (
              <div className="cam-table-wrap">
                <table className="cam-table">
                  <thead>
                    <tr>
                      <th>Camera &amp; Source</th>
                      <th>Status</th>
                      <th>Connectivity</th>
                      <th>Throughput</th>
                      <th>Freshness</th>
                    </tr>
                  </thead>
                  <tbody>
                    {cameras.map(cam => {
                      const activeRow = selectedCamera?.id === cam.id;
                      return (
                        <tr
                          key={cam.id}
                          className={`cam-row ${activeRow ? 'selected' : ''}`}
                          onClick={() => setSelectedId(cam.id)}
                        >
                          <td>
                            <span className="cam-row-title">{cam.display_name}</span>
                            <span className="cam-row-sub">
                              {cam.source_id} ({cam.source_kind})
                              {!cam.source_available && ' · Source unavailable'}
                              {cam.location ? ` · ${cam.location}` : ''}
                            </span>
                            {cam.tags.length > 0 && (
                              <div className="cam-tags">
                                {cam.tags.map(tag => (
                                  <span key={tag} className="cam-tag-chip">{tag}</span>
                                ))}
                              </div>
                            )}
                          </td>
                          <td>
                            <span className={`cam-pill ${cam.status}`}>{cam.status}</span>
                            <span className="cam-row-sub">v{cam.version} · {cam.owner_username}</span>
                          </td>
                          <td>
                            <span className="cam-row-sub">{connectivityText(cam)}</span>
                            <span className="cam-row-sub">
                              {cam.last_test?.latency_ms != null ? `${cam.last_test.latency_ms.toFixed(0)} ms probe` : 'Not tested'}
                            </span>
                          </td>
                          <td>
                            <span className="cam-row-title">
                              {cam.diagnostics.analyzed_fps != null ? `${cam.diagnostics.analyzed_fps.toFixed(1)} FPS` : '—'}
                            </span>
                            <span className="cam-row-sub">
                              src {cam.diagnostics.source_fps ?? '—'} FPS · {cam.diagnostics.dropped_frames} dropped
                            </span>
                          </td>
                          <td>
                            <span className="cam-row-sub">
                              {cam.diagnostics.age_ms != null ? `${cam.diagnostics.age_ms.toFixed(0)} ms age` : 'No active obs'}
                            </span>
                            <span className="cam-row-sub">{formatTimestamp(cam.diagnostics.last_observed_at)}</span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {/* Selected Camera Diagnostics & Controls */}
          <section className="panel cam-detail-card" aria-label="Selected camera diagnostics">
            {!selectedCamera ? (
              <div className="empty-state">Select a camera to inspect configuration and diagnostics.</div>
            ) : (
              <>
                <div className="panel-heading">
                  <div>
                    <h3>{selectedCamera.display_name}</h3>
                    <p>
                      {selectedCamera.location || 'No location'} · Source <code>{selectedCamera.source_id}</code> ({selectedCamera.source_kind}) · Owner <code>{selectedCamera.owner_username}</code>
                    </p>
                  </div>
                  <span className={`cam-pill ${selectedCamera.status}`}>{selectedCamera.status}</span>
                </div>

                {!selectedCamera.source_available && (
                  <div className="callout callout-warning" role="status">
                    Enrolled source <code>{selectedCamera.source_id}</code> is currently unavailable in server environment configuration. Historical identity and past recordings remain preserved.
                  </div>
                )}

                {selectedCamera.diagnostics.last_error && (
                  <div className="callout callout-critical" role="alert">
                    Last session error: {selectedCamera.diagnostics.last_error}
                  </div>
                )}

                {selectedCamera.description && (
                  <p style={{ margin: 0, fontSize: '0.76rem' }}>{selectedCamera.description}</p>
                )}

                <div className="cam-detail-grid">
                  <div className="cam-stat-box">
                    <small>Analyzed / Source FPS</small>
                    <strong>
                      {selectedCamera.diagnostics.analyzed_fps != null ? `${selectedCamera.diagnostics.analyzed_fps.toFixed(2)}` : '—'} / {selectedCamera.diagnostics.source_fps ?? '—'} FPS
                    </strong>
                  </div>
                  <div className="cam-stat-box">
                    <small>Freshness &amp; E2E Latency</small>
                    <strong>
                      {selectedCamera.diagnostics.fresh ? 'Fresh' : 'Unobserved/Stale'} · {selectedCamera.diagnostics.latency_ms != null ? `${selectedCamera.diagnostics.latency_ms.toFixed(0)} ms` : '—'}
                    </strong>
                  </div>
                  <div className="cam-stat-box">
                    <small>Frames (Analyzed / Dropped)</small>
                    <strong>
                      {selectedCamera.diagnostics.analyzed_frames} / {selectedCamera.diagnostics.dropped_frames}
                    </strong>
                  </div>
                  <div className="cam-stat-box">
                    <small>Last Observed Timestamp</small>
                    <strong>{formatTimestamp(selectedCamera.diagnostics.last_observed_at)}</strong>
                  </div>
                </div>

                <div className="cam-stat-box">
                  <small>Connectivity Verification ({connectivityText(selectedCamera)})</small>
                  <strong style={{ fontSize: '0.78rem', fontWeight: 600 }}>
                    {testOutcome?.camera_id === selectedCamera.id
                      ? testOutcome.detail
                      : selectedCamera.last_test
                        ? `${selectedCamera.last_test.summary} (${formatTimestamp(selectedCamera.last_test.at)})`
                        : 'Physical connectivity is unverified until a bounded connection test runs.'}
                  </strong>
                </div>

                {canControl && (
                  <div className="cam-action-bar">
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={!selectedCamera.enabled || !selectedCamera.source_available || actionBusy !== ''}
                      onClick={() => void handleTestConnection(selectedCamera)}
                    >
                      {actionBusy === `test:${selectedCamera.id}` ? 'Testing…' : 'Test connection'}
                    </button>
                    {!selectedActive ? (
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        disabled={!selectedCamera.enabled || !selectedCamera.source_available || actionBusy !== ''}
                        onClick={() => void handleControl(selectedCamera, 'start')}
                      >
                        Start monitoring
                      </button>
                    ) : (
                      <>
                        {selectedCamera.status === 'paused' ? (
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            disabled={actionBusy !== ''}
                            onClick={() => void handleControl(selectedCamera, 'resume')}
                          >
                            Resume
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            disabled={selectedCamera.source_kind === 'replay' || actionBusy !== ''}
                            title={selectedCamera.source_kind === 'replay' ? 'Pause is supported for camera streams only' : undefined}
                            onClick={() => void handleControl(selectedCamera, 'pause')}
                          >
                            Pause
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={actionBusy !== ''}
                          onClick={() => void handleControl(selectedCamera, 'reconnect')}
                        >
                          Reconnect
                        </button>
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          disabled={actionBusy !== ''}
                          onClick={() => void handleControl(selectedCamera, 'stop')}
                        >
                          Stop monitoring
                        </button>
                      </>
                    )}
                    {selectedCamera.diagnostics.session_id && (
                      <Link
                        className="btn btn-secondary btn-sm"
                        to={`/monitoring?source=${encodeURIComponent(selectedCamera.source_kind === 'replay' ? 'replay' : 'camera')}&session=${encodeURIComponent(selectedCamera.diagnostics.session_id)}`}
                      >
                        Open stream review
                      </Link>
                    )}
                  </div>
                )}

                {isAdmin && (
                  <div className="cam-action-bar" style={{ borderTop: '1px solid var(--line)', paddingTop: '10px' }}>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => {
                        setDrawerError('');
                        setDrawerMode('edit');
                      }}
                    >
                      Edit configuration
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={selectedActive || actionBusy !== ''}
                      title={selectedActive ? 'Stop the active session before disabling or enabling' : undefined}
                      onClick={() => void handleToggleEnabled(selectedCamera)}
                    >
                      {selectedCamera.enabled ? 'Disable camera' : 'Enable camera'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-danger btn-sm"
                      disabled={selectedActive || actionBusy !== ''}
                      title={selectedActive ? 'Stop the active session before deleting' : undefined}
                      onClick={() => void handleDelete(selectedCamera)}
                    >
                      Delete camera
                    </button>
                  </div>
                )}
              </>
            )}
          </section>
        </div>
      )}

      {drawerMode && (
        <CameraDrawer
          mode={drawerMode}
          initialCamera={drawerMode === 'edit' && selectedCamera ? selectedCamera : undefined}
          sources={sources}
          defaultOwner={account?.username ?? ''}
          activeSessionBlocking={drawerMode === 'edit' && selectedActive}
          saving={drawerSaving}
          error={drawerError}
          onClose={() => setDrawerMode(null)}
          onSubmit={payload => void handleDrawerSubmit(payload)}
        />
      )}
    </div>
  );
}

export default CameraManagementPage;
