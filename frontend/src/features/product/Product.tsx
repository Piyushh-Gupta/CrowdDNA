import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { Link, NavLink, useLocation, useSearchParams } from 'react-router-dom';
import { apiClient, buildUrl, type JobResponse } from '../../api/client';
import type { CombinedDiagnosticReport, TimelineEntryDTO } from '../../api/types';
import { useAuth } from '../../providers/AuthProvider';
import { useTheme } from '../../providers/ThemeProvider';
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
import './product.css';

const pages = [
  ['/', 'Overview', '◈'],
  ['/monitoring', 'Monitoring', '⊙'],
  ['/analytics', 'Analytics', '▥'],
  ['/events', 'Events', '◇'],
  ['/reports', 'Reports', '▤'],
  ['/history', 'History', '◴'],
  ['/settings', 'Settings', '⚙'],
  ['/about', 'About', 'ⓘ'],
  ['/help', 'Help', '?'],
] as const;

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
  const [signoutError, setSignoutError] = useState('');
  const location = useLocation();
  const isLegacyMonitor = ['/inference', '/live', '/dashboard', '/spatial'].includes(location.pathname);
  const title = pages.find((row) => row[0] === location.pathname)?.[1] ?? (isLegacyMonitor ? 'Monitoring' : 'Workspace');

  useEffect(() => {
    document.title = `${title} | CrowdDNA`;
  }, [title]);

  useEffect(() => {
    const warm = window.setTimeout(() => {
      void import('../inference/pages/index').catch(() => {});
      void import('../live/pages/index').catch(() => {});
      void import('../analytics/pages/index').catch(() => {});
      void import('../history/pages/index').catch(() => {});
      void import('../settings/pages/index').catch(() => {});
    }, 1000);
    return () => window.clearTimeout(warm);
  }, []);

  return (
    <div className={`m96-app ${collapsed ? 'm96-collapsed' : ''}`}>
      <a className="m96-skip" href="#workspace">
        Skip to workspace
      </a>
      <aside className="m96-rail">
        <Link className="m96-lockup" to="/" aria-label="CrowdDNA overview">
          <span className="m96-mark" aria-hidden="true">
            ◈
          </span>
          <span className="m96-lockup-label">
            Crowd<span>DNA</span>
            <small>CROWD INTELLIGENCE</small>
          </span>
        </Link>
        <nav aria-label="Workspace">
          {pages.map(([path, label, icon], index) => (
            <NavLink
              key={path}
              end={path === '/'}
              to={path}
              title={label}
              className={({ isActive }) =>
                `${index === 6 ? 'm96-nav-separator' : ''} ${isActive || (isLegacyMonitor && path === '/monitoring') ? 'm96-nav-active' : ''}`
              }
            >
              <span className="m96-nav-icon" aria-hidden="true">
                {icon}
              </span>
              <span className="m96-nav-label">{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="m96-rail-foot" aria-hidden="true">
          <i />
          Local workstation
        </div>
      </aside>
      <div className="m96-main">
        <header className="m96-top">
          <div className="m96-crumb">
            <button
              className="m96-icon-button"
              type="button"
              aria-label={collapsed ? 'Expand navigation' : 'Collapse navigation'}
              aria-expanded={!collapsed}
              onClick={() => setCollapsed(!collapsed)}
            >
              ☰
            </button>
            <span>Workspace</span>
            <b>/</b>
            <strong>{title}</strong>
          </div>
          <div className="m96-tools">
            <button
              type="button"
              className="m96-icon-button"
              aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'}
              title={dark ? 'Light theme' : 'Dark theme'}
              onClick={toggle}
            >
              {dark ? '☀' : '☾'}
            </button>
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
        <main className="content-workspace" id="workspace">
          {children}
        </main>
      </div>
    </div>
  );
}

function useArchive() {
  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [streams, setStreams] = useState<LiveSnapshot[]>([]);
  const [failed, setFailed] = useState(false);
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    const controller = new AbortController();
    Promise.allSettled([apiClient.listJobs(controller.signal), loadLiveSessions(controller.signal)]).then(([jobResult, liveResult]) => {
      if (controller.signal.aborted) return;
      if (jobResult.status === 'fulfilled') setJobs(jobResult.value);
      if (liveResult.status === 'fulfilled') setStreams(liveResult.value);
      setFailed(jobResult.status === 'rejected' || liveResult.status === 'rejected');
      setLoading(false);
    });
    return () => controller.abort();
  }, []);
  return { jobs, streams, failed, loading };
}

export function ProductOverview() {
  const { jobs, streams, failed, loading } = useArchive();
  const active = streams.find((stream) => ['connecting', 'streaming', 'reconnecting', 'paused'].includes(stream.state));
  const completed = jobs.filter((job) => job.status === 'completed');
  const recordings = streams.filter((stream) => stream.recording.exports_ready);
  const stats = [
    ['Stream admission', active ? 'In use' : 'Available', active?.source.id ?? 'Single live stream slot ready'],
    ['Video analyses', completed.length, 'Completed uploads & sample evaluations'],
    ['Live recordings', recordings.length, 'Saved stream sessions with evidence'],
  ] as const;

  return (
    <>
      <section className="m96-hero">
        <div className="m96-hero-copy">
          <span className="m96-eyebrow">
            <i /> CROWD OPERATIONS &amp; EVIDENCE
          </span>
          <h1>
            Crowd monitoring
            <br />
            <em>and analytical review</em>
          </h1>
          <p>
            Track pedestrian movement in image space or verified physical units, review zone &amp; crossing alerts, and inspect reproducible evidence behind every report.
          </p>
          <div className="m96-tools">
            <Link className="btn btn-primary" to="/monitoring?source=camera">
              Open monitoring <span aria-hidden="true">↗</span>
            </Link>
            <Link className="btn btn-secondary" to="/monitoring">
              Analyze a video
            </Link>
            <Link className="btn btn-secondary" to="/reports">
              View reports
            </Link>
          </div>
        </div>
        <div className="m96-topology" aria-hidden="true">
          <span />
          <span />
          <span />
          <span />
          <span />
          <span />
          <span />
          <span />
        </div>
      </section>

      {failed && (
        <p className="callout callout-warning" role="status">
          Some workspace activity could not be loaded.
        </p>
      )}

      <section aria-label="Workspace status" className="m96-status-grid">
        {stats.map(([label, value, detail]) => (
          <div className="m96-panel m96-stat" key={label}>
            <p>{label}</p>
            <strong>{loading || failed ? '—' : value}</strong>
            <small>{detail}</small>
          </div>
        ))}
      </section>

      <div className="m96-columns">
        <section className="m96-panel">
          <h2>Quick start</h2>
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

        <section className="m96-panel">
          <div className="m96-section-head">
            <h2>Recent completed sessions</h2>
            <Link to="/history">View all history →</Link>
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
                <strong>{rec.source.id} · Live recording</strong>
                <small>Saved session {rec.id.slice(0, 8)} · Ready for report &amp; analytics</small>
              </div>
              <b>↗</b>
            </Link>
          ))}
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
  const [params] = useSearchParams();
  const source = params.get('source') === 'camera' ? 'camera' : params.get('source') === 'replay' ? 'replay' : 'upload';
  const { account } = useAuth();
  const consentKey = 'crowddna-responsible-use:' + (account?.username ?? '');
  const [accepted, setAccepted] = useState(() => window.sessionStorage.getItem(consentKey) === 'yes');

  return (
    <>
      <div className="m96-page-title">
        <div>
          <h1>Monitoring</h1>
          <p>Analyze uploaded clips, connect enrolled cameras, or replay recorded test streams in one unified stage.</p>
        </div>
        <div className="m96-tools">
          <Link className="btn btn-secondary btn-sm" to="/analytics">
            Open Analytics
          </Link>
          <Link className="btn btn-secondary btn-sm" to="/help">
            Camera help
          </Link>
        </div>
      </div>

      <nav className="m96-tabs" aria-label="Monitoring source">
        {(
          [
            ['upload', 'Upload video'],
            ['camera', 'Live camera'],
            ['replay', 'Replay'],
          ] as const
        ).map(([key, label]) => (
          <Link key={key} to={key === 'upload' ? '/monitoring' : `/monitoring?source=${key}`} aria-current={source === key ? 'page' : undefined}>
            {label}
          </Link>
        ))}
      </nav>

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
        <Lazy.Inference />
      ) : (
        <Lazy.Live key={source} />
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
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState<EventCategory>('all');
  const [notes, setNotes] = useState<Record<string, string>>({});
  const [notice, setNotice] = useState('');
  const [entries, setEntries] = useState<Incident[]>([]);
  const [loading, setLoading] = useState(true);
  const [more, setMore] = useState(false);
  const [pending, setPending] = useState('');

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
  }, []);

  async function loadMore() {
    setLoading(true);
    try {
      const rows = await apiClient.get<Incident[]>(`/api/operations/incidents?before=${entries.at(-1)?.created_at ?? ''}`);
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

  return (
    <>
      <div className="m96-page-title">
        <div>
          <h1>Events</h1>
          <p>Review saved line crossings, zone alerts, operator bookmarks, frame evidence, and investigation notes.</p>
        </div>
        <div className="m96-tools">
          <Link className="btn btn-secondary" to="/reports">
            Open Reports
          </Link>
          <Link className="btn btn-primary" to="/monitoring?source=camera">
            Open monitoring
          </Link>
        </div>
      </div>

      <section className="m96-panel">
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

        <ol className="m96-event-grid">
          {shown.map((row) => {
            const key = incidentPath(row);
            const archive =
              row.kind === 'job' ? `/monitoring?job_id=${row.artifact}` : `/monitoring?source=camera&session=${row.artifact}`;
            const cat = classifyEvent(row);
            return (
              <li key={key} className="m96-event-card">
                <div style={{ minWidth: 0, display: 'grid', gap: '6px' }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', alignItems: 'center' }}>
                    <span className={`badge ${cat === 'zones' ? 'badge-warning' : cat === 'bookmarks' ? 'badge-info' : 'badge-neutral'}`}>
                      {cat === 'crossings' ? 'Line Crossing (Exp.)' : cat === 'bookmarks' ? 'Bookmark' : 'Zone Alert'}
                    </span>
                    <strong style={{ fontSize: '14px' }}>
                      {row.type} · {row.shape}
                    </strong>
                    <small>
                      {row.time.toFixed(2)} s · frame {row.frame} · rev {row.revision}
                      {row.track == null ? '' : ` · Track #${row.track}`}
                    </small>
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '12px', alignItems: 'center', fontSize: '12px' }}>
                    <small>
                      {row.origin === 'server'
                        ? 'Server measurement'
                        : row.origin === 'operator'
                          ? 'Operator bookmark'
                          : 'Legacy browser evidence'}
                    </small>
                    {row.evidence_sha256 && (
                      <a href={incidentEvidence(row)} target="_blank" rel="noreferrer">
                        Open frame evidence ↗
                      </a>
                    )}
                  </div>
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
                </div>
                <div className="m96-tools">
                  <Link className="btn btn-secondary btn-sm" to={archive}>
                    Open session
                  </Link>
                </div>
              </li>
            );
          })}
        </ol>

        {more && (
          <div style={{ marginTop: '14px' }}>
            <button type="button" className="btn btn-secondary" disabled={loading} onClick={() => void loadMore()}>
              Load earlier incidents
            </button>
          </div>
        )}
      </section>
    </>
  );
}

export function ProductReports() {
  const { jobs, streams, failed, loading } = useArchive();
  const [params] = useSearchParams();
  const initialParam = params.get('session') || params.get('job_id') || '';
  const [selected, setSelected] = useState(initialParam);
  const [report, setReport] = useState<CombinedDiagnosticReport | null>(null);
  const [summary, setSummary] = useState('');
  const [error, setError] = useState('');
  const [timeline, setTimeline] = useState<TimelineEntryDTO[]>([]);
  const [telemetry, setTelemetry] = useState<OperationalTelemetry | null>(null);

  const completedJobs = useMemo(() => jobs.filter((entry) => entry.status === 'completed'), [jobs]);
  const readyStreams = useMemo(() => streams.filter((entry) => entry.recording.exports_ready), [streams]);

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
    if (!base) return;
    const controller = new AbortController();
    setError('');
    setReport(null);
    setSummary('');
    setTimeline([]);
    setTelemetry(null);

    apiClient
      .get<CombinedDiagnosticReport>(base + '/report', controller.signal)
      .then((loaded) => {
        setReport(loaded);
        setSummary(loaded.executive_summary + '\n\n' + loaded.epistemic_notice);
      })
      .catch(() => {
        if (!controller.signal.aborted) setError('The report could not be loaded.');
      });

    if (job) {
      apiClient
        .getJob(job.job_id, controller.signal)
        .then((fullJob) => {
          setTimeline(fullJob.result?.timeline ?? []);
        })
        .catch(() => undefined);
    }

    const opKind: 'job' | 'live' = job ? 'job' : 'live';
    readTelemetry(operationalPath({ kind: opKind, id: selected }), controller.signal)
      .then(setTelemetry)
      .catch(() => undefined);

    return () => controller.abort();
  }, [base, job, selected]);

  function downloadText() {
    const content = [
      report?.executive_summary ?? summary,
      '',
      'Limitations:',
      ...(report?.reliability_and_limitations ?? []),
      '',
      report?.epistemic_notice ?? '',
    ]
      .filter(Boolean)
      .join('\n');
    const url = URL.createObjectURL(new Blob([content], { type: 'text/plain;charset=utf-8' }));
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `crowddna-${selected}-summary.txt`;
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 2000);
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

  return (
    <>
      <div className="m96-page-title">
        <div>
          <h1>Reports</h1>
          <p>Analytical studio combining executive summaries, trend charts, operational findings, and traceable exports.</p>
        </div>
        <Link className="btn btn-secondary" to="/history">
          Session history
        </Link>
      </div>

      <section className="m96-panel">
        {failed && (
          <p className="callout callout-warning" role="alert">
            Some sessions could not be loaded.
          </p>
        )}
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '14px', alignItems: 'end', justifyContent: 'space-between' }}>
          <label className="m96-search" style={{ flex: '1 1 320px' }}>
            Completed session
            <select
              value={selected}
              disabled={loading}
              onChange={(event) => {
                setSelected(event.target.value);
                setSummary('');
                setError('');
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
                    {entry.source.id} · {entry.id.slice(0, 8)}
                  </option>
                ))}
              </optgroup>
            </select>
          </label>
          {base && (
            <div className="m96-tools">
              {job && (
                <Link className="btn btn-primary" to={`/analytics?job_id=${job.job_id}`}>
                  Explore analytics
                </Link>
              )}
              {stream && (
                <Link className="btn btn-primary" to={`/monitoring?source=camera&session=${stream.id}`}>
                  Open recording
                </Link>
              )}
            </div>
          )}
        </div>

        {!base && !loading && (
          <p style={{ marginTop: '14px' }}>
            No completed video analyses or saved live recordings found yet. Run a video upload or record a live session under Monitoring.
          </p>
        )}

        {base && (
          <div className="m96-report">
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

                <div className="m96-tools" style={{ marginTop: '16px' }}>
                  {['pdf', 'csv', 'json', 'mot', 'mp4']
                    .filter((format) => !job || ((format !== 'mot' || job.result?.has_mot_predictions) && (format !== 'mp4' || job.result?.output_video_path)))
                    .map((format) => (
                      <a
                        className="btn btn-secondary"
                        key={format}
                        download
                        href={buildUrl(base + (job && format === 'mp4' ? '/video' : `/export/${format}`))}
                      >
                        {format.toUpperCase()}
                      </a>
                    ))}
                  <button type="button" className="btn btn-secondary" onClick={downloadText} disabled={!summary}>
                    TXT summary
                  </button>
                </div>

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
          </div>
        )}
      </section>
    </>
  );
}

export function ProductHelp({ about = false }: { about?: boolean }) {
  return (
    <>
      <div className="m96-page-title">
        <div>
          <h1>{about ? 'About CrowdDNA' : 'Help'}</h1>
          <p>{about ? 'Transparent local crowd monitoring, spatial intelligence, and evidence review.' : 'Get sources connected cleanly and interpret results accurately.'}</p>
        </div>
      </div>

      {about ? (
        <div className="m96-columns">
          <section className="m96-panel">
            <h2>Perception &amp; spatial intelligence</h2>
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
            <h2>Experimental &amp; scientific safeguards</h2>
            <p style={{ marginBottom: '10px' }}>
              Behavioral indicators and virtual counting lines/zones are experimental analytics derived from visible trajectories. CrowdDNA does not predict panic, stampedes, or safety clearance without human review.
            </p>
            <p>
              Independent human behavioral validation (<code>PENDING_INDEPENDENT_HUMAN_ANNOTATIONS</code>) remains open, and dense scenes (&gt;150 visible people) carry documented recall limitations (~51% MOTA-level track matching under heavy occlusion).
            </p>
          </section>
        </div>
      ) : (
        <div className="m96-columns">
          <section className="m96-panel">
            <h2>Operator workflow</h2>
            <ol style={{ display: 'grid', gap: '8px', paddingLeft: '20px', marginBottom: '16px' }}>
              <li>Open Monitoring and acknowledge responsible local operation.</li>
              <li>Upload an MP4/AVI video or connect an enrolled live camera or replay stream.</li>
              <li>Draw optional experimental counting lines or zones and verify dense-crowd tracks directly in video.</li>
              <li>Inspect trends in Analytics, investigate saved alerts in Events, and export PDF/CSV/MP4 packages in Reports.</li>
            </ol>
            <Link className="btn btn-primary" to="/monitoring">
              Open monitoring
            </Link>
          </section>
          <section className="m96-panel">
            <h2>Camera &amp; analysis FAQ</h2>
            <details open>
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
