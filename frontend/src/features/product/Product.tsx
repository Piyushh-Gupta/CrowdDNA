import { useEffect, useMemo, useState, type ReactNode } from 'react';
import {
  faBars, faBell, faCamera, faChartColumn, faChevronLeft, faChevronRight, faCircleInfo, faCircleQuestion, faClipboardList, faComments, faFlask,
  faFileLines, faGear, faHeartPulse, faHouse, faLayerGroup, faMagnifyingGlass, faMoon, faMountainSun, faPeopleGroup, faShieldHalved, faSun, faTableCells, faUsers, faVideo,
} from '@fortawesome/free-solid-svg-icons';
import { Link, NavLink, useLocation, useSearchParams } from 'react-router-dom';
import { apiClient, buildUrl, type JobResponse } from '../../api/client';
import { ApiError } from '../../api/errors';
import type { CombinedDiagnosticReport, TimelineEntryDTO } from '../../api/types';
import { useAuth } from '../../providers/AuthProvider';
import { useTheme } from '../../providers/ThemeProvider';
import { loadCameras, type CameraListResponse } from '../cameras/api';
import { AlertRulesPanel } from '../alerts/components/AlertRulesPanel';
import { IncidentAnalyticsPanel } from '../alerts/components/IncidentAnalyticsPanel';
import { IncidentInboxPanel } from '../alerts/components/IncidentInboxPanel';
import { NotificationBell } from '../alerts/components/NotificationBell';
import { crossCameraExportUrl } from '../crossCamera/api';
import '../alerts/alerts.css';
import { CrossCameraTimelinePanel } from '../crossCamera/components/CrossCameraTimelinePanel';
import { loadLiveSessions, sessionPath, type LiveSnapshot } from '../live/api';
import * as Lazy from '../../routing/lazy';
import {
  incidentEvidence,
  incidentPath,
  operationalPath,
  operationalPut,
  readTelemetry,
  type Incident,
  type OperationalTelemetry,
} from './operationalArchive';
import '@fontsource-variable/manrope';
import './product.css';
import './scms.css';

const pages = [
  ['/', 'Overview', faHouse],
  ['/monitoring', 'Monitoring', faVideo],
  ['/wall', 'Camera wall', faTableCells],
  ['/cameras', 'Cameras', faCamera],
  ['/venues', 'Venues', faLayerGroup],
  ['/queues', 'Queues', faPeopleGroup],
  ['/analytics', 'Analytics', faChartColumn],
  ['/simulation', 'Simulation', faFlask],
  ['/reports', 'Reports', faFileLines],
  ['/history', 'History', faMagnifyingGlass],
  ['/logs', 'Event logs', faClipboardList],
  ['/assistant', 'AI Assistant', faComments],
  ['/settings', 'Settings', faGear],
  ['/about', 'About', faCircleInfo],
  ['/help', 'Help', faCircleQuestion],
] as const;

function Icon({ symbol }: { symbol: typeof faHouse }) {
  const [width, height, , , path] = symbol.icon;
  return <svg className="scms-icon" aria-hidden="true" viewBox={`0 0 ${width} ${height}`}>
    {(typeof path === 'string' ? [path] : path).map(value => <path key={value} d={value} />)}
  </svg>;
}

function buildTrendPolyline(points: Array<{ x: number; y: number }>, width: number, height: number): string {
  if (points.length === 0) return '';
  const padX = 14;
  const padY = 14;
  const minX = points[0].x;
  const maxX = Math.max(minX + 0.1, points[points.length - 1].x);
  const maxY = Math.max(1, ...points.map((p) => p.y));
  return points
    .map((p) => {
      const px = padX + ((p.x - minX) / (maxX - minX)) * (width - 2 * padX);
      const py = height - padY - (p.y / (maxY * 1.08)) * (height - 2 * padY);
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(' ');
}

export function ProductShell({ children }: { children: ReactNode }) {
  const { account, logout } = useAuth();
  const { dark, toggle } = useTheme();
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [signoutError, setSignoutError] = useState('');
  const location = useLocation();
  const isLegacyMonitor = ['/inference', '/live', '/dashboard', '/spatial'].includes(location.pathname);
  const path = location.pathname === '/events' ? '/logs' : location.pathname;
  const navPages = useMemo(
    () =>
      account?.role === 'admin'
        ? ([
            ...pages.slice(0, 13),
            ['/admin', 'Administration', faHeartPulse] as const,
            ...pages.slice(13),
          ] as const)
        : pages,
    [account?.role],
  );
  const title =
    navPages.find((row) => row[0] === path)?.[1] ??
    (path === '/admin' ? 'Administration' : isLegacyMonitor ? 'Monitoring' : 'Workspace');
  const headings: Record<string, string> = {
    '/': 'Command center', '/monitoring': 'Live monitoring', '/wall': 'Multi-camera wall', '/cameras': 'Camera management', '/venues': 'Venue & floorplan management', '/queues': 'Queue intelligence', '/analytics': 'Crowd analytics',
    '/simulation': 'Crowd simulation', '/reports': 'Reports', '/history': 'Historical investigation', '/logs': 'Event logs', '/assistant': 'AI Assistant', '/settings': 'System settings', '/admin': 'Administration & health', '/about': 'About CrowdDNA', '/help': 'Help center',
  };

  useEffect(() => {
    document.title = `${title} | CrowdDNA`;
  }, [title]);

  useEffect(() => {
    const warm = window.setTimeout(() => {
      void import('../inference/pages/index').catch(() => {});
      void import('../live/pages/index').catch(() => {});
      void import('../analytics/pages/index').catch(() => {});
      void import('../history/HistoryWorkspace').catch(() => {});
      void import('../settings/pages/index').catch(() => {});
    }, 1000);
    return () => window.clearTimeout(warm);
  }, []);

  return (
    <div className={`scms app-shell ${collapsed ? 'sidebar-collapsed' : ''}`}
         onKeyDown={(event) => { if (event.key === 'Escape') setMobileOpen(false); }}>
      <a className="m96-skip" href="#workspace">Skip to workspace</a>
      {mobileOpen && <button type="button" className="sidebar-scrim" aria-label="Close navigation" onClick={() => setMobileOpen(false)} />}
      <aside className={`sidebar ${mobileOpen ? 'mobile-open' : ''}`} id="workspace-navigation">
        <div className="sidebar-top">
          <Link className="brand" to="/" aria-label="CrowdDNA overview" onClick={() => setMobileOpen(false)}>
            <span className="brand-icon" aria-hidden="true"><Icon symbol={faShieldHalved} /></span>
            <span className="brand-copy"><b>CrowdDNA</b><small>Safety operations</small></span>
          </Link>
          <button type="button" className="sidebar-collapse" aria-label={collapsed ? 'Expand navigation' : 'Collapse navigation'}
                  aria-expanded={!collapsed} onClick={() => setCollapsed(!collapsed)}><Icon symbol={collapsed ? faChevronRight : faChevronLeft} /></button>
        </div>
        <nav className="main-nav" aria-label="Workspace">
          {navPages.map(([target, label, icon]) => (
            <NavLink key={target} end={target === '/'} to={target} title={label} onClick={() => setMobileOpen(false)}
              className={path === target || (isLegacyMonitor && target === '/monitoring') ? 'active' : undefined}>
              <i aria-hidden="true"><Icon symbol={icon} /></i><span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-status"><i className="status-dot" aria-hidden="true" /><div className="brand-copy"><small>System status</small><b>Workspace online</b></div></div>
      </aside>
      <div className="content-area">
        <header className="topbar">
          <div className="topbar-title">
            <button type="button" className="icon-button mobile-menu" aria-label={mobileOpen ? 'Close navigation' : 'Open navigation'}
                    aria-expanded={mobileOpen} aria-controls="workspace-navigation" onClick={() => setMobileOpen(!mobileOpen)}><Icon symbol={faBars} /></button>
            <div><div className="eyebrow">Safety operations</div><h1>{headings[path] ?? title}</h1></div>
          </div>
          <div className="top-actions">
            <span className="system-chip"><i className="status-dot" aria-hidden="true" /> System ready</span>
            <button
              type="button"
              className="icon-button"
              aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'}
              title={dark ? 'Light theme' : 'Dark theme'}
              onClick={toggle}
            >
              <Icon symbol={dark ? faSun : faMoon} />
            </button>
            {account && <NotificationBell />}
            {account && (
              <details className="m96-account">
                <summary>
                  <span aria-hidden="true">{account.username[0].toUpperCase()}</span>
                  <span>
                    {account.username}
                    <small>{account.role}</small>
                  </span>
                </summary>
                <div>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => {
                      void logout().catch(() => setSignoutError('Sign out failed. Try again.'));
                    }}
                  >
                    Sign out
                  </button>
                  {signoutError && <p role="alert">{signoutError}</p>}
                </div>
              </details>
            )}
          </div>
        </header>
        <main className={`scms-content scms-${path === '/' ? 'overview' : path.slice(1)}`} id="workspace">
          {children}
        </main>
      </div>
    </div>
  );
}

const ACTIVE_OVERVIEW_STATES = new Set(['connecting', 'streaming', 'reconnecting', 'paused', 'stopping']);

function useArchive(refreshMs?: number) {
  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [streams, setStreams] = useState<LiveSnapshot[]>([]);
  const [cameraData, setCameraData] = useState<CameraListResponse | null>(null);
  const [recentAlerts, setRecentAlerts] = useState<number | null>(null);
  const [alertsFailed, setAlertsFailed] = useState(false);
  const [failed, setFailed] = useState(false);
  const [liveFailed, setLiveFailed] = useState(false);
  const [liveOnlyFailed, setLiveOnlyFailed] = useState(false);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let disposed = false;
    let timer: number | undefined;
    let activeController: AbortController | null = null;
    const includeIncidents = refreshMs !== undefined;

    const scheduleNext = () => {
      if (disposed || !refreshMs || refreshMs <= 0) return;
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        void runCycle();
      }, refreshMs);
    };

    const runCycle = async () => {
      if (disposed) return;
      if (refreshMs && typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
      window.clearTimeout(timer);
      activeController?.abort();
      const controller = new AbortController();
      activeController = controller;

      try {
        const [jobResult, liveResult, cameraResult, incidentsResult] = await Promise.allSettled([
          apiClient.listJobs(controller.signal),
          loadLiveSessions(controller.signal),
          loadCameras(undefined, controller.signal),
          includeIncidents
            ? apiClient.get<Incident[]>('/api/operations/incidents?limit=100', controller.signal)
            : Promise.resolve<Incident[]>([]),
        ]);
        if (controller.signal.aborted || disposed) return;

        if (jobResult.status === 'fulfilled') setJobs(jobResult.value);
        if (cameraResult.status === 'fulfilled') setCameraData(cameraResult.value);

        if (liveResult.status === 'fulfilled') {
          const baseStreams = liveResult.value;
          const activeList = baseStreams.filter((stream) => ACTIVE_OVERVIEW_STATES.has(stream.state));
          if (activeList.length > 0) {
            const detailResults = await Promise.allSettled(
              activeList.map((stream) =>
                apiClient.get<LiveSnapshot>(sessionPath(stream.id), controller.signal),
              ),
            );
            if (controller.signal.aborted || disposed) return;
            const detailsById = new Map<string, LiveSnapshot>();
            for (const res of detailResults) {
              if (res.status === 'fulfilled' && res.value?.id) {
                detailsById.set(res.value.id, res.value);
              }
            }
            setStreams(baseStreams.map((stream) => detailsById.get(stream.id) ?? stream));
          } else {
            setStreams(baseStreams);
          }
        }

        if (includeIncidents) {
          if (incidentsResult.status === 'fulfilled') {
            setRecentAlerts(
              incidentsResult.value.filter(
                (row) => row.origin === 'server' && /capacity|restricted/i.test(row.type),
              ).length,
            );
            setAlertsFailed(false);
          } else {
            setAlertsFailed(true);
          }
        }

        setLiveOnlyFailed(liveResult.status === 'rejected');
        setLiveFailed(liveResult.status === 'rejected' && cameraResult.status === 'rejected');
        setFailed(
          jobResult.status === 'rejected' ||
            liveResult.status === 'rejected' ||
            cameraResult.status === 'rejected',
        );
        setLoading(false);
      } finally {
        if (!disposed && activeController === controller && !controller.signal.aborted) {
          scheduleNext();
        }
      }
    };

    const handleVisibilityChange = () => {
      if (disposed || !refreshMs || refreshMs <= 0) return;
      if (document.visibilityState === 'hidden') {
        window.clearTimeout(timer);
        activeController?.abort();
      } else {
        window.clearTimeout(timer);
        void runCycle();
      }
    };

    void runCycle();
    if (refreshMs && refreshMs > 0 && typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', handleVisibilityChange);
    }

    return () => {
      disposed = true;
      window.clearTimeout(timer);
      activeController?.abort();
      if (refreshMs && refreshMs > 0 && typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', handleVisibilityChange);
      }
    };
  }, [refreshMs]);

  return { jobs, streams, cameraData, recentAlerts, alertsFailed, failed, liveFailed, liveOnlyFailed, loading };
}

export function ProductOverview() {
  const { jobs, streams, cameraData, recentAlerts, alertsFailed, failed, liveFailed, liveOnlyFailed, loading } = useArchive(5000);
  const activeStreams = streams.filter((stream) =>
    ['connecting', 'streaming', 'reconnecting', 'paused'].includes(stream.state),
  );
  const hasActiveStreams = activeStreams.length > 0;
  const [nowMs, setNowMs] = useState(() => Date.now());
  useEffect(() => {
    if (!hasActiveStreams) return;
    setNowMs(Date.now());
    const timer = window.setInterval(() => {
      setNowMs(Date.now());
    }, 1000);
    return () => window.clearInterval(timer);
  }, [hasActiveStreams]);

  const freshActiveStreams = activeStreams.filter(
    (stream) =>
      stream.state === 'streaming' &&
      stream.observation?.fresh === true &&
      stream.observation.estimated_count != null &&
      stream.observation.captured_at != null &&
      Math.max(0, nowMs - stream.observation.captured_at * 1000) <=
        Math.max(0.2, stream.config?.stale_after_s ?? 1.0) * 1000,
  );

  let currentCount: number | string = '—';
  let currentCountDetail = 'No fresh live stream';
  if (freshActiveStreams.length === 1) {
    const soleStream = freshActiveStreams[0];
    currentCount = soleStream.observation!.estimated_count!;
    currentCountDetail = `${soleStream.source?.id ?? soleStream.id.slice(0, 8)} · single camera`;
  } else if (freshActiveStreams.length > 1) {
    currentCount = 'Per-camera';
    currentCountDetail = `${freshActiveStreams
      .map((s) => `${s.source?.id ?? s.id.slice(0, 8)}: ${s.observation!.estimated_count}`)
      .join(' · ')} (not summed)`;
  }

  const summary = cameraData?.summary ?? null;
  const admission = cameraData?.admission ?? null;

  const completed = jobs.filter((job) => job.status === 'completed');
  const recordings = streams.filter((stream) => Boolean(stream?.recording?.exports_ready));
  const latest = completed[0]?.result;
  const counts = latest?.timeline.flatMap(row => {
    const count = row.density_assisted_count ?? row.active_tracks ?? row.pedestrian_count;
    return count == null ? [] : [count];
  }) ?? [];
  const activeCountValue = liveFailed
    ? '—'
    : admission
      ? admission.active_live_sessions
      : liveOnlyFailed
        ? (summary?.active_monitoring ?? '—')
        : activeStreams.length;
  const activeDetail = admission
    ? `${admission.active_live_sessions}/${admission.configured_max_live_sessions} ${admission.mode === 'experimental_two_stream' ? 'experimental cap' : 'safe default'}`
    : `${summary?.total ?? 0} registered cameras`;
  const healthValue =
    failed || alertsFailed || (summary?.failed ?? 0) > 0 || (summary?.stale ?? 0) > 0
      ? 'Check status'
      : 'Ready';

  const stats = [
    ['Active cameras', activeCountValue, activeDetail, faVideo, 'violet'],
    ['Current count', currentCount, currentCountDetail, faUsers, 'green'],
    ['Average count', (counts.length ? (counts.reduce((sum, count) => sum + count, 0) / counts.length).toFixed(1) : null) ?? '—', 'Latest completed upload', faChartColumn, 'blue'],
    ['Peak count', latest?.peak_count ?? '—', 'Latest completed upload', faMountainSun, 'violet'],
    ['Safety alerts', recentAlerts ?? '—', alertsFailed ? 'Could not load incidents' : 'In the latest 100 incidents', faBell, 'amber'],
    ['System health', healthValue, 'Workspace services', faHeartPulse, 'teal'],
  ] as const;

  const readinessLine = admission
    ? `${admission.available_live_slots} ${admission.available_live_slots === 1 ? 'slot' : 'slots'} available · ${admission.active_live_sessions}/${admission.configured_max_live_sessions} active (${admission.mode === 'experimental_two_stream' ? 'experimental 2-stream cap' : 'single-stream default'})`
    : summary
      ? `Camera inventory summary: ${summary.total} registered (${summary.active_monitoring} active)`
      : 'Camera inventory summary';

  return (
    <>
      <section className="hero-card">
        <div className="hero-content">
          <span className="tag">Crowd safety operations</span>
          <h2>Clear, informed crowd operations from one command center.</h2>
          <p>Monitor live sources, review crowd patterns across time, and investigate alerts with synchronized video and evidence.</p>
          <div className="hero-actions">
            <Link className="btn btn-primary" to="/monitoring?source=camera">Open monitoring</Link>
            <Link className="btn btn-ghost-light" to="/analytics">View analytics</Link>
          </div>
        </div>
        <div className="hero-visual" aria-hidden="true"><i><Icon symbol={faPeopleGroup} /></i><b>LIVE<br />SAFETY</b></div>
      </section>

      {failed && (
        <p className="callout callout-warning" role="status">
          Some workspace activity could not be loaded.
        </p>
      )}

      <section aria-label="Workspace status" className="metric-grid metric-grid-six">
        {stats.map(([label, value, detail, icon, tone]) => (
          <div className="metric-card" key={label}>
            <span className={`metric-icon ${tone}`} aria-hidden="true"><Icon symbol={icon} /></span>
            <div><small>{label}</small><strong>{loading ? '—' : value}</strong><em>{detail}</em></div>
          </div>
        ))}
      </section>

      <div className="overview-grid">
        <section className="panel">
          <h2>Quick start</h2><p>Choose a secure source to create a workspace.</p>
          <Link className="m96-row-link" to="/monitoring?source=camera">
            <span>◉</span>
            <div>
              <strong>Connect a live source</strong>
              <small>Enrolled webcam, RTSP or HTTP camera with fixed operational sampling</small>
            </div>
            <b>↗</b>
          </Link>
          <Link className="m96-row-link" to="/monitoring">
            <span>↑</span>
            <div>
              <strong>Upload footage</strong>
              <small>Process MP4 or AVI clips with synchronized counts, graphs and PDF exports</small>
            </div>
            <b>↗</b>
          </Link>
          <Link className="m96-row-link" to="/monitoring?source=replay">
            <span>▷</span>
            <div>
              <strong>Replay a sample clip</strong>
              <small>Test counting lines, zone alerts and dense overlays on enrolled clips</small>
            </div>
            <b>↗</b>
          </Link>
        </section>

        <section className="panel">
          <div className="m96-section-head">
            <h2>Operational activity</h2>
            <Link to="/logs">Open log</Link>
          </div>
          {loading && <p>Loading activity…</p>}
          {!loading && !completed.length && !recordings.length && <p>Completed video analyses and live recordings will appear here.</p>}
          {completed.slice(0, 3).map((job) => (
            <Link className="m96-row-link" key={job.job_id} to={`/monitoring?job_id=${job.job_id}`}>
              <span>▤</span>
              <div>
                <strong>{job.source_filename || 'Video analysis'}</strong>
                <small>
                  Video analysis · {new Date(job.created_at).toLocaleDateString()} · Peak{' '}
                  {job.result?.peak_count ?? '—'}
                </small>
              </div>
              <b>↗</b>
            </Link>
          ))}
          {recordings.slice(0, Math.max(1, 3 - completed.slice(0, 3).length)).map((rec) => (
            <Link className="m96-row-link" key={rec.id} to={`/reports?session=${rec.id}`}>
              <span>◉</span>
              <div>
                <strong>{rec?.source?.id ?? rec.id.slice(0, 8)} · Live recording</strong>
                <small>Saved session {rec.id.slice(0, 8)} · Ready for report &amp; analytics</small>
              </div>
              <b>↗</b>
            </Link>
          ))}
        </section>
        <section className="panel system-panel">
          <h2>Platform readiness</h2>
          <p>{readinessLine}</p>
          {summary && (
            <p>
              {summary.total} total · {summary.enabled} enabled · {summary.unmonitored} unmonitored ·{' '}
              {summary.stale} stale · {summary.failed} failed
            </p>
          )}
          <p>{loading ? 'Checking stored sessions…' : `${completed.length} completed video analyses`}</p>
          <Link className="m96-row-link" to="/wall">
            <span aria-hidden="true">⊞</span>
            <div><strong>Open camera wall</strong></div>
            <b>↗</b>
          </Link>
          <Link className="m96-row-link" to="/cameras">
            <span aria-hidden="true">◉</span>
            <div><strong>Manage cameras</strong></div>
            <b>↗</b>
          </Link>
          <Link className="m96-row-link" to="/settings"><span aria-hidden="true">⚙</span><strong>System settings</strong></Link>
        </section>
      </div>

      <details className="m96-disclosure">
        <summary>
          <span>Measurement &amp; scientific safeguards</span>
          <span className="badge badge-neutral">Evidence disclosure</span>
        </summary>
        <p style={{ fontSize: '13px' }}>
          Counts represent detected/tracked individuals in image space unless surveyed ground-plane calibration (Mode B) is verified. Crowd behaviour indicators and virtual counting lines/zones are experimental tools requiring human visual review before operational decisions.
        </p>
      </details>
    </>
  );
}

export function Monitoring() {
  const [params, setParams] = useSearchParams();
  const querySource = params.get('source');
  const normalizedQuerySource = querySource === 'webcam' ? 'local' : querySource;
  const source =
    normalizedQuerySource && ['camera', 'local', 'rtsp', 'http', 'replay'].includes(normalizedQuerySource)
      ? normalizedQuerySource
      : 'upload';
  const { account } = useAuth();
  const consentKey = 'crowddna-responsible-use:' + (account?.username ?? '');
  const [accepted, setAccepted] = useState(() => window.sessionStorage.getItem(consentKey) === 'yes');

  const sourcePicker = (
    <label className="source-field">
      <span>Source type</span>
      <select className="select" value={source} onChange={(event) => {
        const updated = new URLSearchParams(params);
        updated.delete('job_id');
        updated.delete('session');
        if (event.target.value === 'upload') updated.delete('source');
        else updated.set('source', event.target.value);
        setParams(updated);
      }}>
        <option value="upload">Upload video</option>
        <option value="camera">Live camera</option>
        <option value="local">Webcam / USB camera</option>
        <option value="rtsp">RTSP camera</option>
        <option value="http">HTTP camera</option>
        <option value="replay">Replay</option>
      </select>
    </label>
  );

  return (
    <>
      {!accepted && (
        <section className="panel source-panel">
          <div className="panel-heading"><div><h2>Camera source</h2><p>Choose an enrolled camera, replay, or video file.</p></div>
            <Link to="/help">Camera help</Link>
          </div>
          <div className="source-config">{sourcePicker}</div>
        </section>
      )}
      {!accepted ? (
        <section className="m96-panel m96-onboarding" aria-labelledby="responsible-heading">
          <span className="m96-mark" aria-hidden="true">
            ◈
          </span>
          <h2 id="responsible-heading">Before you connect a source</h2>
          <p style={{ marginBottom: '14px' }}>
            Process only authorized footage, retain exports only as needed for operations, and have an operator verify counts and alerts directly in the video before taking action. Crowd behaviour indicators and line crossings remain experimental.
          </p>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => {
              window.sessionStorage.setItem(consentKey, 'yes');
              setAccepted(true);
            }}
          >
            Acknowledge and continue
          </button>
        </section>
      ) : source === 'upload' ? (
        <Lazy.Inference sourcePicker={sourcePicker} />
      ) : (
        <Lazy.Live sourcePicker={sourcePicker} />
      )}
    </>
  );
}

type EventCategory = 'all' | 'crossings' | 'zones' | 'bookmarks';

function classifyEvent(row: Incident): Exclude<EventCategory, 'all'> {
  const kind = `${row.type} ${row.origin}`.toLowerCase();
  if (kind.includes('bookmark') || row.origin === 'operator') return 'bookmarks';
  if (kind.includes('cross') || kind.includes('line') || kind.includes('→')) {
    return 'crossings';
  }
  return 'zones';
}

export function ProductEvents() {
  const { account } = useAuth();
  const [searchParams, setSearchParams] = useSearchParams();
  const initialCameraId = searchParams.get('camera_id') || undefined;
  const requestedIncidentId = searchParams.get('incident') || '';
  const initialTab = (() => {
    const paramTab = searchParams.get('tab');
    if (requestedIncidentId || paramTab === 'inbox') return 'inbox' as const;
    if (paramTab === 'rules') return 'rules' as const;
    if (paramTab === 'analytics') return 'analytics' as const;
    return 'timeline' as const;
  })();
  const [eventsTab, setEventsTab] = useState<'timeline' | 'inbox' | 'rules' | 'analytics'>(initialTab);
  const [selectedIncidentId, setSelectedIncidentId] = useState(requestedIncidentId);
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState<EventCategory>('all');
  const [notes, setNotes] = useState<Record<string, string>>({});
  const [notice, setNotice] = useState('');
  const [entries, setEntries] = useState<Incident[]>([]);
  const [loading, setLoading] = useState(true);
  const [more, setMore] = useState(false);
  const [pending, setPending] = useState('');
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    if (requestedIncidentId) {
      setSelectedIncidentId(requestedIncidentId);
      setEventsTab('inbox');
    }
  }, [requestedIncidentId]);

  useEffect(() => {
    const controller = new AbortController();
    apiClient
      .get<Incident[]>('/api/operations/incidents', controller.signal)
      .then((rows) => {
        setEntries(rows);
        setMore(rows.length === 100);
      })
      .catch(() => {
        if (!controller.signal.aborted) setNotice('Incident history could not be loaded.');
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [refresh]);

  async function loadMore() {
    const last = entries.at(-1);
    if (!last) return;
    setLoading(true);
    try {
      const cursor = new URLSearchParams({
        before: String(last.created_at),
        before_key: `${last.kind}/${last.artifact}/${last.id}`,
      });
      const rows = await apiClient.get<Incident[]>(`/api/operations/incidents?${cursor}`);
      setEntries([...entries, ...rows]);
      setMore(rows.length === 100);
    } catch {
      setNotice('Earlier incidents could not be loaded.');
    } finally {
      setLoading(false);
    }
  }

  async function save(row: Incident, key: string, remove = false) {
    if (remove && !window.confirm('Delete this incident, its investigation note and frame evidence?')) return;
    setPending(key);
    try {
      const note = notes[key] ?? row.note;
      if (remove) await apiClient.delete(incidentPath(row));
      else await operationalPut(incidentPath(row), { note });
      setEntries((prior) =>
        remove
          ? prior.filter((item) => incidentPath(item) !== key)
          : prior.map((item) => (incidentPath(item) === key ? { ...item, note } : item)),
      );
      setNotice(remove ? 'Incident deleted.' : 'Investigation note saved.');
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'The incident could not be updated.');
    } finally {
      setPending('');
    }
  }

  const shown = useMemo(
    () =>
      entries.filter((row) => {
        const matchesCat = category === 'all' || classifyEvent(row) === category;
        const q = query.trim().toLowerCase();
        const matchesQuery =
          !q || [row.shape, row.type, row.artifact, row.note].some((value) => value.toLowerCase().includes(q));
        return matchesCat && matchesQuery;
      }),
    [entries, category, query],
  );

  function selectEventsTab(nextTab: 'timeline' | 'inbox' | 'rules' | 'analytics') {
    setEventsTab(nextTab);
    const next = new URLSearchParams(searchParams);
    next.set('tab', nextTab);
    if (nextTab !== 'inbox') next.delete('incident');
    setSearchParams(next, { replace: true });
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '18px', minWidth: 0, width: '100%', maxWidth: '100%' }}>
      <div className="panel alerts-subnav" role="navigation" aria-label="Event logs and incident sections">
        <div className="alerts-tabs" role="tablist" aria-label="Alert and event workspace views">
          {(
            [
              ['timeline', 'Cross-Camera & Audit'],
              ['inbox', 'Incident Inbox'],
              ['rules', 'Alert Rules'],
              ['analytics', 'Response & Preferences'],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={eventsTab === key}
              className={`alerts-tab ${eventsTab === key ? 'is-active' : ''}`}
              onClick={() => selectEventsTab(key)}
            >
              {label}
            </button>
          ))}
        </div>
        <span style={{ fontSize: '0.76rem', color: 'var(--muted)' }}>
          Unified M9.11 alerts, rules, and operational incident workflow
        </span>
      </div>

      {eventsTab === 'inbox' && (
        <IncidentInboxPanel
          initialIncidentId={selectedIncidentId}
          initialCameraId={initialCameraId ?? ''}
        />
      )}

      {eventsTab === 'rules' && <AlertRulesPanel />}

      {eventsTab === 'analytics' && <IncidentAnalyticsPanel />}

      {eventsTab === 'timeline' && (
        <>
          <CrossCameraTimelinePanel
            initialCameraId={initialCameraId}
            onPromoted={(incId) => {
              setSelectedIncidentId(incId);
              selectEventsTab('inbox');
            }}
          />
          <section className="panel event-log">
        <div className="panel-heading"><div><h2>Operational audit trail</h2><p>Search retained incidents, measurements and operator bookmarks.</p></div>
          <button type="button" className="btn btn-secondary btn-sm" disabled={loading || Boolean(pending)} onClick={() => { setLoading(true); setRefresh(value => value + 1); }}>Refresh</button>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '12px', justifyContent: 'space-between', alignItems: 'end', marginBottom: '12px' }}>
          <label className="m96-search" style={{ flex: '1 1 280px' }}>
            Search events
            <input
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search by source, zone, track, or note"
            />
          </label>
          <div className="m96-filter-pills" role="group" aria-label="Event category filter">
            {(
              [
                ['all', 'All'],
                ['crossings', 'Line Crossings (Exp.)'],
                ['zones', 'Zone Alerts'],
                ['bookmarks', 'Bookmarks'],
              ] as const
            ).map(([key, label]) => (
              <button key={key} type="button" className="m96-pill" aria-pressed={category === key} onClick={() => setCategory(key)}>
                {label}
              </button>
            ))}
          </div>
        </div>

        <p className="caption" style={{ marginBottom: '12px' }}>
          Note: Line crossings and directional counts are experimental measurements from visible tracked boxes; verify clips before taking action. Showing {shown.length} of {entries.length} loaded events.
        </p>

        {notice && (
          <p className="callout callout-info" role="status" style={{ marginBottom: '12px' }}>
            {notice}
          </p>
        )}

        {!shown.length && (
          <p>
            {loading
              ? 'Loading incidents…'
              : entries.length
                ? 'No events match your current search or filter.'
                : 'Crossings, zone alerts and bookmarks from live or uploaded sessions will appear here.'}
          </p>
        )}

        <div className="table-container">
          <table className="data-table app-table">
            <thead><tr><th>Time (UTC)</th><th>Category</th><th>Level</th><th>Source</th><th>Event</th><th>Evidence</th></tr></thead>
            <tbody>
            {shown.map((row) => {
              const key = incidentPath(row);
              const archive = row.kind === 'job' ? `/monitoring?job_id=${row.artifact}` : `/monitoring?source=camera&session=${row.artifact}`;
              const cat = classifyEvent(row);
              const time = new Date(row.created_at * 1000).toISOString();
              return (
                <tr key={key}>
                  <td><time dateTime={time}>{time.replace('T', ' ').slice(0, 19)}</time></td>
                  <td>{cat === 'crossings' ? 'Line Crossing (Exp.)' : cat === 'bookmarks' ? 'Bookmark' : 'Zone Alert'}</td>
                  <td>{cat === 'zones' ? 'Alert' : 'Informational'}</td>
                  <td><Link to={archive}>{row.kind === 'job' ? 'Upload' : 'Live'} · {row.artifact.slice(0, 8)}</Link></td>
                  <td><strong>{row.type} · {row.shape}</strong><br />
                    <small>{row.time.toFixed(2)} s · frame {row.frame} · rev {row.revision}{row.track == null ? '' : ` · Track #${row.track}`}</small>
                    <br /><small>{row.origin === 'server' ? 'Server measurement' : row.origin === 'operator' ? 'Operator bookmark' : 'Legacy browser evidence'}</small>
                  </td>
                  <td>
                    {row.evidence_sha256 && <a href={incidentEvidence(row)} target="_blank" rel="noreferrer">Open frame evidence ↗</a>}
                    <details><summary>Investigation</summary>
                  {account?.role !== 'viewer' ? (
                    <form
                      className="m96-tools"
                      style={{ marginTop: '4px' }}
                      onSubmit={(event) => {
                        event.preventDefault();
                        void save(row, key);
                      }}
                    >
                      <label style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', flex: '1 1 220px' }}>
                        <span className="caption">Note</span>
                        <input
                          value={notes[key] ?? row.note}
                          maxLength={500}
                          placeholder="Add investigation note…"
                          style={{ flex: 1 }}
                          onChange={(event) => setNotes({ ...notes, [key]: event.target.value })}
                        />
                      </label>
                      <button className="btn btn-secondary btn-sm" disabled={Boolean(pending)}>
                        Save note
                      </button>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={Boolean(pending)}
                        onClick={() => void save(row, key, true)}
                      >
                        Delete incident
                      </button>
                    </form>
                  ) : (
                    row.note && <p style={{ fontSize: '13px' }}>{row.note}</p>
                  )}
                    <Link className="btn btn-secondary btn-sm" to={archive}>Open session</Link>
                    </details>
                  </td>
                </tr>
              );
            })}
            </tbody>
          </table>
        </div>

        {more && (
          <div style={{ marginTop: '14px' }}>
            <button type="button" className="btn btn-secondary" disabled={loading} onClick={() => void loadMore()}>
              Load earlier incidents
            </button>
          </div>
        )}
          </section>
        </>
      )}
    </div>
  );
}

interface GeneratedReport {
  id: string;
  kind: 'job' | 'live';
  artifact: string;
  format: string;
  created_at: number;
}

export function ProductReports() {
  const { jobs, streams, failed, loading } = useArchive();
  const [params] = useSearchParams();
  const initialParam = params.get('session') || params.get('job_id') || '';
  const [selected, setSelected] = useState(initialParam);
  const [format, setFormat] = useState('pdf');
  const [report, setReport] = useState<CombinedDiagnosticReport | null>(null);
  const { account } = useAuth();
  const [generated, setGenerated] = useState<GeneratedReport[]>([]);
  const [generationError, setGenerationError] = useState('');
  const [historyLimitReached, setHistoryLimitReached] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [reloadGenerated, setReloadGenerated] = useState(0);
  const [detailsOpen, setDetailsOpen] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    apiClient.get<GeneratedReport[]>('/api/reports', controller.signal)
      .then(rows => { if (!controller.signal.aborted) setGenerated(rows); })
      .catch(() => { if (!controller.signal.aborted) setGenerationError('Generated history could not be loaded.'); });
    return () => controller.abort();
  }, [reloadGenerated]);
  const [error, setError] = useState('');
  const [timeline, setTimeline] = useState<TimelineEntryDTO[]>([]);
  const [telemetry, setTelemetry] = useState<OperationalTelemetry | null>(null);

  const completedJobs = useMemo(() => jobs.filter((entry) => entry.status === 'completed'), [jobs]);
  const readyStreams = useMemo(() => streams.filter((entry) => Boolean(entry?.recording?.exports_ready)), [streams]);

  useEffect(() => {
    if (selected || loading) return;
    if (completedJobs.length > 0) {
      setSelected(completedJobs[0].job_id);
    } else if (readyStreams.length > 0) {
      setSelected(readyStreams[0].id);
    }
  }, [selected, loading, completedJobs, readyStreams]);

  const job = completedJobs.find((entry) => entry.job_id === selected);
  const stream = readyStreams.find((entry) => entry.id === selected);
  const base = job ? `/jobs/${encodeURIComponent(selected)}` : stream ? sessionPath(selected) : '';

  useEffect(() => {
    if (!base || !detailsOpen) {
      setError('');
      setReport(null);
      setTimeline([]);
      setTelemetry(null);
      return;
    }
    const controller = new AbortController();
    setError('');
    setReport(null);
    setTimeline([]);
    setTelemetry(null);

    apiClient
      .get<CombinedDiagnosticReport>(base + '/report', controller.signal)
      .then((loaded) => {
        if (controller.signal.aborted) return;
        setReport(loaded);
      })
      .catch(() => {
        if (!controller.signal.aborted) setError('The report could not be loaded.');
      });

    if (job) {
      apiClient
        .getJob(job.job_id, controller.signal)
        .then((fullJob) => {
          if (controller.signal.aborted) return;
          setTimeline(fullJob.result?.timeline ?? []);
        })
        .catch(() => undefined);
    }

    const opKind: 'job' | 'live' = job ? 'job' : 'live';
    readTelemetry(operationalPath({ kind: opKind, id: selected }), controller.signal)
      .then((loadedTelemetry) => {
        if (controller.signal.aborted) return;
        setTelemetry(loadedTelemetry);
      })
      .catch(() => undefined);

    return () => controller.abort();
  }, [base, job, selected, detailsOpen]);

  async function generateReport() {
    setGenerating(true);
    setGenerationError('');
    setHistoryLimitReached(false);
    try {
      if (account?.role === 'viewer' && chosenFormat === 'txt') {
        const findings = await apiClient.get<CombinedDiagnosticReport>(base + '/report');
        const text = [findings.executive_summary, 'Limitations',
          findings.reliability_and_limitations.join('\n'), findings.epistemic_notice].join('\n\n');
        const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
        const anchor = document.createElement('a');
        anchor.href = url;
        anchor.download = `crowddna-${selected}-summary.txt`;
        anchor.click();
        window.setTimeout(() => URL.revokeObjectURL(url), 2000);
        return;
      }
      const { id } = await apiClient.post<{ id: string }>('/api/reports', {
        kind: job ? 'job' : 'live', artifact: selected, format: chosenFormat,
      });
      setReloadGenerated(value => value + 1);
      const anchor = document.createElement('a');
      anchor.href = buildUrl(`/api/reports/${id}`);
      anchor.download = '';
      anchor.click();
    } catch (cause) {
      setGenerationError(cause instanceof Error ? cause.message : 'Report generation failed.');
      setHistoryLimitReached(cause instanceof ApiError && cause.statusCode === 413);
    } finally {
      setGenerating(false);
    }
  }

  const trendPoints = useMemo(
    () =>
      timeline.map((entry, idx) => ({
        x: typeof entry.timestamp_s === 'number' ? entry.timestamp_s : idx,
        y: Number(entry.density_assisted_count ?? entry.active_tracks ?? entry.pedestrian_count ?? 0),
      })),
    [timeline],
  );
  const trendPolyline = useMemo(() => buildTrendPolyline(trendPoints, 560, 140), [trendPoints]);
  const q = report?.quantitative_findings;
  const exportFormats = ['pdf', 'csv', 'json', 'mot', 'mp4', 'txt'].filter((item) =>
    !job || ((item !== 'mot' || job.result?.has_mot_predictions) && (item !== 'mp4' || job.result?.output_video_path)));
  const chosenFormat = exportFormats.includes(format) ? format : 'pdf';
  const exportHref = (item: string) => buildUrl(base + (job && item === 'mp4' ? '/video' : `/export/${item}`));

  return (
    <>
      <div className="section-intro">
        <div><span className="tag">Evidence export</span><h2>Operational reports</h2>
          <p>Review completed sessions and generate evidence packages.</p></div>
      </div>
      <section className="panel report-builder">
        <div><h2>Generate a report</h2><p>Select a completed session and export format.</p></div>
        {failed && <p className="callout callout-warning" role="alert">Some sessions could not be loaded.</p>}
        <div className="report-form">
          <label className="m96-search" style={{ flex: '1 1 320px' }}>
            Completed session
            <select
              value={selected}
              disabled={loading}
              onChange={(event) => {
                setSelected(event.target.value);
                setError('');
                setHistoryLimitReached(false);
                setGenerationError('');
              }}
            >
              <option value="">{loading ? 'Loading sessions…' : 'Choose a completed session'}</option>
              <optgroup label="Video analysis">
                {completedJobs.map((entry) => (
                  <option value={entry.job_id} key={entry.job_id}>
                    {entry.source_filename ?? entry.job_id} · {new Date(entry.created_at).toLocaleDateString()}
                  </option>
                ))}
              </optgroup>
              <optgroup label="Live recording">
                {readyStreams.map((entry) => (
                  <option value={entry.id} key={entry.id}>
                    {entry?.source?.id ?? entry.id.slice(0, 8)} · {entry.id.slice(0, 8)}
                  </option>
                ))}
              </optgroup>
            </select>
          </label>
          <label className="m96-search">Format
            <select value={chosenFormat} onChange={event => {
              setFormat(event.target.value);
              setHistoryLimitReached(false);
              setGenerationError('');
            }}>
              {exportFormats.map(item => <option key={item} value={item}>{item.toUpperCase()}</option>)}
            </select>
          </label>
          {base && (account?.role === 'viewer' || ['mot', 'mp4'].includes(chosenFormat)) && chosenFormat !== 'txt' ?
            <a className="btn btn-primary" href={exportHref(chosenFormat)} download>Download {chosenFormat.toUpperCase()}</a> :
            <button type="button" className="btn btn-primary" onClick={() => void generateReport()}
              disabled={!base || generating}>{generating ? 'Generating…' : account?.role === 'viewer' ? 'Download TXT' : 'Generate report'}</button>}

        </div>
      </section>

      {generationError && <p className="callout callout-warning" role="alert">{generationError}
        {historyLimitReached && base && chosenFormat !== 'txt' && <> <a href={exportHref(chosenFormat)} download>Download directly</a></>}
      </p>}
      <section className="panel">
        <div className="panel-heading"><div><h2>Generated reports</h2><p>Saved exports for your account. The ten most recent are retained, subject to workstation capacity.</p></div>
          <Link className="btn btn-secondary" to="/history">Session history</Link>
        </div>
        <div className="table-container">
          <table className="data-table"><thead><tr><th>Created</th><th>Format</th><th>Session</th><th>Download</th></tr></thead>
            <tbody>{generated.length ? generated.map(row => <tr key={row.id}>
              <td>{new Date(row.created_at).toLocaleString()}</td><td>{row.format.toUpperCase()}</td>
              <td>{completedJobs.find(entry => entry.job_id === row.artifact)?.source_filename ??
                readyStreams.find(entry => entry.id === row.artifact)?.source?.id ?? row.artifact.slice(0, 8)}</td>
              <td><a href={buildUrl(`/api/reports/${row.id}`)} download>Download report</a></td>
            </tr>) : <tr><td colSpan={4} className="empty-state">No reports generated.</td></tr>}</tbody>
          </table>
        </div>
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div>
            <h2>Cross-camera evidence exports</h2>
            <p>Download combined multi-camera events and temporal coverage summaries (24h window).</p>
          </div>
          <div className="inline-actions" style={{ flexWrap: 'wrap' }}>
            <Link className="btn btn-secondary btn-sm" to="/analytics?view=cross-camera">
              Coverage analytics
            </Link>
            <a
              className="btn btn-secondary btn-sm"
              href={crossCameraExportUrl({ format: 'csv', scope: 'combined', window_preset: '24h' })}
              download
            >
              Combined CSV
            </a>
            <a
              className="btn btn-secondary btn-sm"
              href={crossCameraExportUrl({ format: 'json', scope: 'combined', window_preset: '24h' })}
              download
            >
              Combined JSON
            </a>
          </div>
        </div>
      </section>

        {base && (
          <details className="m96-report m96-disclosure" onToggle={event => setDetailsOpen(event.currentTarget.open)}><summary>Report findings and scientific evidence</summary>
            {error && <p className="callout callout-critical">{error}</p>}
            {!error && !report && <p>Loading report…</p>}

            {report && (
              <>
                <div className="m96-kpi-grid" style={{ marginBottom: '16px' }}>
                  <div className="m96-panel m96-stat" style={{ background: 'var(--color-surface)' }}>
                    <p>Estimated average crowd</p>
                    <strong>{q ? q.mean_selected_headcount.toFixed(1) : '—'}</strong>
                    <small>{q?.counting_mode ?? 'Selected'} headcount</small>
                  </div>
                  <div className="m96-panel m96-stat" style={{ background: 'var(--color-surface)' }}>
                    <p>Estimated peak crowd</p>
                    <strong>{q ? q.peak_selected_headcount : '—'}</strong>
                    <small>{q?.peak_selected_s != null ? `Peak at ${q.peak_selected_s.toFixed(1)} s` : 'Peak sample'}</small>
                  </div>
                  <div className="m96-panel m96-stat" style={{ background: 'var(--color-surface)' }}>
                    <p>Observed span &amp; frames</p>
                    <strong>{q ? `${q.observed_span_s.toFixed(1)} s` : '—'}</strong>
                    <small>{q ? `${q.analyzed_frames} analyzed observations` : ''}</small>
                  </div>
                  <div className="m96-panel m96-stat" style={{ background: 'var(--color-surface)' }}>
                    <p>Spatial regime</p>
                    <strong style={{ fontSize: '20px' }}>{q?.calibration_mode === 'MODE_B' ? 'Mode B (Metric)' : 'Mode A (Image)'}</strong>
                    <small>{q?.calibration_mode === 'MODE_B' ? 'Ground-plane calibrated' : 'Pixel-plane proxies only'}</small>
                  </div>
                </div>

                <div className="m96-report-grid">
                  <section className="m96-panel" style={{ background: 'var(--color-surface)' }}>
                    <h2>Session summary</h2>
                    <p className="m96-preline" style={{ marginBottom: '12px' }}>
                      {report.executive_summary}
                    </p>
                    {report.chronological_narrative.length > 0 && (
                      <ul style={{ margin: '0 0 10px', paddingLeft: '18px', fontSize: '13px', display: 'grid', gap: '4px' }}>
                        {report.chronological_narrative.slice(0, 4).map((line, i) => (
                          <li key={i}>{line}</li>
                        ))}
                      </ul>
                    )}
                    {q?.note_occupancy_vs_unique && <small>{q.note_occupancy_vs_unique}</small>}
                  </section>

                  <section className="m96-panel" style={{ background: 'var(--color-surface)' }}>
                    <div className="m96-section-head">
                      <h2>Headcount timeline &amp; intervals</h2>
                      <span className="badge badge-neutral">
                        {report.significant_intervals.length} episode{report.significant_intervals.length === 1 ? '' : 's'}
                      </span>
                    </div>
                    {trendPolyline ? (
                      <svg
                        viewBox="0 0 560 140"
                        style={{
                          width: '100%',
                          height: 'auto',
                          display: 'block',
                          background: 'var(--m96-panel)',
                          borderRadius: '8px',
                          border: '1px solid var(--m96-edge)',
                          marginBottom: '10px',
                        }}
                        role="img"
                        aria-label="Report headcount trend chart"
                      >
                        <polyline fill="none" stroke="var(--color-chart-count)" strokeWidth="2.2" points={trendPolyline} />
                      </svg>
                    ) : (
                      <div style={{ display: 'grid', gap: '8px', marginBottom: '10px' }}>
                        {report.chart_insights.slice(0, 3).map((ci) => (
                          <div key={ci.chart_id} style={{ fontSize: '13px', padding: '8px 10px', borderRadius: '8px', border: '1px solid var(--m96-edge)', background: 'var(--m96-panel)' }}>
                            <strong>{ci.title}</strong>: {ci.interpretation}
                          </div>
                        ))}
                      </div>
                    )}
                    {report.significant_intervals.length > 0 ? (
                      <ul style={{ margin: 0, paddingLeft: '18px', fontSize: '13px', display: 'grid', gap: '4px' }}>
                        {report.significant_intervals.slice(0, 4).map((ep) => (
                          <li key={ep.episode_id}>
                            <strong>{ep.indicator_name}</strong> ({ep.peak_state}) · {ep.onset_s.toFixed(1)}–{ep.end_s.toFixed(1)} s
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p style={{ fontSize: '13px' }}>No sustained indicator threshold episodes were triggered during this session.</p>
                    )}
                  </section>
                </div>

                {(telemetry?.run?.metrics?.length || telemetry?.incidents?.length || report.spatial_findings.hotspots.length > 0) && (
                  <div className="m96-report-grid">
                    <section className="m96-panel" style={{ background: 'var(--color-surface)' }}>
                      <div className="m96-section-head">
                        <h2>Operational lines &amp; zones</h2>
                        <span className="badge badge-info">Experimental</span>
                      </div>
                      {telemetry?.run?.metrics?.length ? (
                        <ul style={{ margin: 0, paddingLeft: '18px', fontSize: '13px', display: 'grid', gap: '6px' }}>
                          {telemetry.run.metrics.map((m) => (
                            <li key={m.shape_id}>
                              <strong>{telemetry.active?.shapes.find((s) => s.id === m.shape_id)?.name ?? m.shape_id}</strong>: occupancy {m.occupancy} (peak {m.peak_occupancy}) · {m.entries} in / {m.exits} out · {m.forward} fwd / {m.reverse} rev
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <p style={{ fontSize: '13px' }}>No saved operational line or zone counters attached to this session.</p>
                      )}
                      {telemetry?.incidents && telemetry.incidents.length > 0 && (
                        <p style={{ fontSize: '13px', marginTop: '8px' }}>
                          {telemetry.incidents.length} retained incident record(s) linked in <Link to="/events">Events</Link>.
                        </p>
                      )}
                    </section>

                    <section className="m96-panel" style={{ background: 'var(--color-surface)' }}>
                      <h2>Spatial &amp; follow-up notes</h2>
                      <p style={{ fontSize: '13px', marginBottom: '8px' }}>{report.spatial_findings.dominant_flow_description}</p>
                      {report.investigation_recommendations.length > 0 && (
                        <ul style={{ margin: 0, paddingLeft: '18px', fontSize: '13px', display: 'grid', gap: '4px' }}>
                          {report.investigation_recommendations.slice(0, 3).map((rec, i) => (
                            <li key={i}>{rec}</li>
                          ))}
                        </ul>
                      )}
                    </section>
                  </div>
                )}

                <details className="m96-disclosure" style={{ marginTop: '16px' }}>
                  <summary>
                    <span>Scientific methodology &amp; measurement limitations</span>
                    <span className="badge badge-neutral">Evidence disclosure</span>
                  </summary>
                  <p style={{ fontSize: '13px', marginBottom: '8px' }}>{report.epistemic_notice}</p>
                  <ul style={{ margin: 0, paddingLeft: '18px', fontSize: '12.5px', display: 'grid', gap: '4px' }}>
                    {report.reliability_and_limitations.map((lim, i) => (
                      <li key={i}>{lim}</li>
                    ))}
                  </ul>
                </details>
              </>
            )}
          </details>
        )}
    </>
  );
}

export function ProductHelp({ about = false }: { about?: boolean }) {
  return (
    <>
      {about ? (
        <>
          <header className="help-intro"><h2>Welcome</h2><p>CrowdDNA · Crowd monitoring and evidence review</p></header>
          <section className="panel about-overview">
            <h2>Overview</h2>
            <p>Monitor enrolled cameras and analyze recorded footage. Review occupancy, counting lines and zone thresholds alongside the source evidence.</p>
          </section>
          <div className="about-grid">
          <section className="m96-panel">
            <h2>Technology stack</h2>
            <p style={{ marginBottom: '10px' }}>
              CrowdDNA runs YOLOv8s pedestrian detection with BoT-SORT tracking alongside optional CSRNet density estimation. Outputs preserve true source-frame timestamps across fixed sample intervals.
            </p>
            <p style={{ marginBottom: '14px' }}>
              <strong>Mode A vs Mode B:</strong> Uncalibrated scenes report image-plane bounding-box coverage and pixel movement only. Ground-plane speed (m/s) and density (ped/m²) appear only when verified calibration points are supplied.
            </p>
            <Link className="btn btn-secondary" to="/help">
              Read the operator guide
            </Link>
          </section>
          <section className="m96-panel">
            <h2>Core capabilities</h2>
            <ul><li>Live and uploaded video monitoring</li><li>Occupancy analytics and geometry</li>
              <li>Historical sessions and report downloads</li></ul>
            <details className="m96-disclosure"><summary>Scientific safeguards</summary>
            <p style={{ marginBottom: '10px' }}>
              Behavioral indicators and virtual counting lines/zones are experimental analytics derived from visible trajectories. CrowdDNA does not predict panic, stampedes, or safety clearance without human review.
            </p>
            <p>
              Independent human behavioral validation (<code>PENDING_INDEPENDENT_HUMAN_ANNOTATIONS</code>) remains open, and dense scenes (&gt;150 visible people) carry documented recall limitations (~51% MOTA-level track matching under heavy occlusion).
            </p></details>
          </section>
          </div>
        </>
      ) : (
        <div className="help-center">
          <header className="help-intro"><span className="tag">Help &amp; FAQ</span>
            <p>Setup, troubleshooting and interpretation for everyday monitoring.</p></header>
          <section className="panel">
            <h2>Frequently asked questions</h2>
          <details open>
            <summary>Getting started</summary>
            <ol style={{ display: 'grid', gap: '8px', paddingLeft: '20px', marginBottom: '16px' }}>
              <li>Open Monitoring and acknowledge responsible local operation.</li>
              <li>Upload an MP4/AVI video or connect an enrolled live camera or replay stream.</li>
              <li>Draw optional experimental counting lines or zones and verify dense-crowd tracks directly in video.</li>
              <li>Inspect trends in Analytics, investigate saved alerts in Events, and export PDF/CSV/MP4 packages in Reports.</li>
            </ol>
            <Link className="btn btn-primary" to="/monitoring">
              Open monitoring
            </Link>
          </details>
            <details>
              <summary>My camera source is missing</summary>
              <p>
                Ask your local administrator to enroll the webcam, RTSP, or HTTP source. Connection URLs and credentials stay on the host. Enrolled test clips appear under Replay.
              </p>
            </details>
            <details>
              <summary>The live preview stalled or shows stale warnings</summary>
              <p>
                Check camera power, network reachability, or whether another local app holds the webcam lock, then press Reconnect.
              </p>
            </details>
            <details>
              <summary>Which sampling mode should I use?</summary>
              <p>
                Use fixed sampling for operational monitoring. Adaptive sampling reduces matched-frame parity; experimental alerts require fixed sampling and explicit opt-in.
              </p>
            </details>
            <details>
              <summary>Why do crossing counts differ from manual observation?</summary>
              <p>
                Virtual line crossings and zone alerts depend on unbroken track IDs across boundary crossings and are marked Experimental. Occlusion or ID switches can cause missed or double counts—check raw footage before logging incidents.
              </p>
            </details>
          </section>

        </div>
      )}
    </>
  );
}
