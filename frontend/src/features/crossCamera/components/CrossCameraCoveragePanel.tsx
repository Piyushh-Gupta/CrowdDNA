import { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  crossCameraExportUrl,
  loadCrossCameraCoverage,
  resolveWindowRange,
  type CrossCameraAvailableCamera,
  type CrossCameraCameraCoverage,
  type CrossCameraCoverageResponse,
  type CrossCameraFreshnessBasis,
  type CrossCameraWindowPreset,
} from '../api';
import '../crossCamera.css';

const COVERAGE_WINDOWS: ReadonlyArray<{
  value: Exclude<CrossCameraWindowPreset, 'custom'>;
  label: string;
}> = [
  { value: '15m', label: '15m' },
  { value: '1h', label: '1h' },
  { value: '6h', label: '6h' },
  { value: '24h', label: '24h' },
  { value: '7d', label: '7d' },
];

const FRESHNESS_BASIS_LABELS: Record<string, string> = {
  recorded_frame_level: 'Recorded frames',
  recorded_frames: 'Recorded frames',
  session_counters: 'Session counters',
  unavailable_unrecorded: 'Unavailable (unrecorded)',
};

function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return '—';
  if (seconds < 60) return `${seconds.toFixed(seconds < 10 ? 1 : 0)} s`;
  const mins = Math.floor(seconds / 60);
  const remS = Math.round(seconds % 60);
  if (mins < 60) return `${mins}m ${remS}s`;
  const hours = Math.floor(mins / 60);
  const remM = mins % 60;
  return `${hours}h ${remM}m`;
}

function formatPct(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—';
  return `${value.toFixed(1)}%`;
}

function formatNumber(value: number | null | undefined, decimals = 0): string {
  if (value == null || !Number.isFinite(value)) return '—';
  return decimals > 0 ? value.toFixed(decimals) : String(Math.round(value));
}

function isFreshnessUnavailable(
  basis: CrossCameraFreshnessBasis | undefined,
  freshnessPct: number | null | undefined,
): boolean {
  const normalized = (basis ?? '').toLowerCase();
  return (
    freshnessPct == null ||
    !Number.isFinite(freshnessPct) ||
    normalized === 'unavailable_unrecorded' ||
    normalized === 'unavailable (unrecorded)'
  );
}

function formatFreshnessBasis(basis: CrossCameraFreshnessBasis | undefined): string {
  if (!basis) return 'Unavailable (unrecorded)';
  return FRESHNESS_BASIS_LABELS[basis] ?? basis;
}

function barToneClass(pct: number | null | undefined, unavailable = false): string {
  if (unavailable || pct == null || !Number.isFinite(pct)) return 'tone-unrecorded';
  if (pct >= 85) return 'tone-good';
  if (pct >= 50) return 'tone-warn';
  return 'tone-crit';
}

function normalizeMonitoringSource(sourceKind?: string | null): string {
  if (!sourceKind) return 'camera';
  if (sourceKind === 'webcam') return 'local';
  if (['camera', 'local', 'rtsp', 'http', 'replay'].includes(sourceKind)) return sourceKind;
  return 'camera';
}

function buildCameraLinks(cam: CrossCameraCameraCoverage): {
  monitoring: string;
  wall: string;
  logs: string;
} {
  const d = cam.drilldown;
  const sourceParam = normalizeMonitoringSource(cam.source_kind);
  const monitoring =
    d?.monitoring_url ||
    d?.monitoring ||
    `/monitoring?source=${encodeURIComponent(sourceParam)}`;

  const wall = d?.wall_url || d?.wall || '/wall';
  const logs = d?.logs || `/logs?camera_id=${encodeURIComponent(cam.camera_id)}`;
  return { monitoring, wall, logs };
}

export function CrossCameraCoveragePanel() {
  const [windowPreset, setWindowPreset] = useState<Exclude<CrossCameraWindowPreset, 'custom'>>('24h');
  const [selectedCameraIds, setSelectedCameraIds] = useState<string[]>([]);
  const [displayMode, setDisplayMode] = useState<'table' | 'cards'>('table');
  const [refreshTick, setRefreshTick] = useState(0);

  const [knownCameras, setKnownCameras] = useState<CrossCameraAvailableCamera[]>([]);
  const [coverageData, setCoverageData] = useState<CrossCameraCoverageResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  // Recompute sliding window bounds on every manual Refresh so live updates are included.
  const windowRange = useMemo(
    () => resolveWindowRange(windowPreset),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [windowPreset, refreshTick],
  );

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError('');

    loadCrossCameraCoverage(
      {
        window_preset: windowPreset,
        start_at: windowRange.start_at,
        end_at: windowRange.end_at,
        camera_ids: selectedCameraIds.length > 0 ? selectedCameraIds : undefined,
      },
      controller.signal,
    )
      .then((res) => {
        if (controller.signal.aborted) return;
        setCoverageData(res);

        const derived =
          res.available_cameras.length > 0
            ? res.available_cameras
            : res.cameras.map((cam) => ({
                id: cam.camera_id,
                display_name: cam.camera_name,
                source_id: cam.source_id,
                source_kind: cam.source_kind,
                location: cam.location,
                tags: cam.tags,
                status: cam.status,
              }));

        if (derived.length > 0) {
          setKnownCameras((prev) => {
            const byId = new Map<string, CrossCameraAvailableCamera>();
            for (const cam of prev) byId.set(cam.id, cam);
            for (const cam of derived) byId.set(cam.id, cam);
            return Array.from(byId.values());
          });
        }
      })
      .catch((cause) => {
        if (controller.signal.aborted) return;
        setError(
          cause instanceof Error
            ? cause.message
            : 'Unable to load cross-camera temporal coverage comparison.',
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [windowPreset, windowRange.start_at, windowRange.end_at, selectedCameraIds, refreshTick]);

  const toggleCamera = (cameraId: string) => {
    setSelectedCameraIds((prev) =>
      prev.includes(cameraId) ? prev.filter((id) => id !== cameraId) : [...prev, cameraId],
    );
  };

  const exportFilters = useMemo(
    () => ({
      window_preset: windowPreset,
      start_at: windowRange.start_at,
      end_at: windowRange.end_at,
      camera_ids: selectedCameraIds.length > 0 ? selectedCameraIds : undefined,
    }),
    [windowPreset, windowRange.start_at, windowRange.end_at, selectedCameraIds],
  );

  const coverageCsvHref = useMemo(
    () => crossCameraExportUrl({ format: 'csv', scope: 'coverage', ...exportFilters }),
    [exportFilters],
  );
  const coverageJsonHref = useMemo(
    () => crossCameraExportUrl({ format: 'json', scope: 'coverage', ...exportFilters }),
    [exportFilters],
  );
  const combinedCsvHref = useMemo(
    () => crossCameraExportUrl({ format: 'csv', scope: 'combined', ...exportFilters }),
    [exportFilters],
  );
  const combinedJsonHref = useMemo(
    () => crossCameraExportUrl({ format: 'json', scope: 'combined', ...exportFilters }),
    [exportFilters],
  );

  const cameras = useMemo(() => coverageData?.cameras ?? [], [coverageData?.cameras]);

  const summary = useMemo(() => {
    if (!coverageData) return null;
    const availValues = cameras
      .map((c) => c.availability_pct)
      .filter((v): v is number => v != null && Number.isFinite(v));
    const meanAvail =
      availValues.length > 0
        ? availValues.reduce((sum, v) => sum + v, 0) / availValues.length
        : null;
    const camerasWithGaps = cameras.filter((c) => (c.observation_gaps ?? 0) > 0).length;
    const reconnects = cameras.reduce((sum, c) => sum + (c.reconnect_events ?? 0), 0);
    const failed = cameras.reduce((sum, c) => sum + (c.failed_sessions ?? 0), 0);
    const totalEvents = cameras.reduce(
      (sum, c) =>
        sum +
        (c.event_counts_by_severity.critical +
          c.event_counts_by_severity.warning +
          c.event_counts_by_severity.info),
      0,
    );
    return {
      totalCameras: cameras.length,
      meanAvail,
      camerasWithGaps,
      reconnects,
      failed,
      totalEvents,
    };
  }, [coverageData, cameras]);

  return (
    <div className="cc-section" data-testid="cross-camera-coverage-panel">
      <section className="panel cc-filter-panel" aria-label="Cross-camera coverage controls">
        <div className="cc-header">
          <div className="cc-header-copy">
            <span className="tag">Temporal availability &amp; comparison</span>
            <h2>Observed Monitoring Availability (Temporal Coverage)</h2>
            <p>
              Compare per-camera uptime, frame freshness, observation gaps, and per-camera
              headcount bounds across the selected window.
            </p>
          </div>

          <div className="cc-header-actions">
            <a className="btn btn-secondary btn-sm" href={coverageCsvHref} download>
              Coverage CSV
            </a>
            <a className="btn btn-secondary btn-sm" href={coverageJsonHref} download>
              Coverage JSON
            </a>
            <a className="btn btn-secondary btn-sm" href={combinedCsvHref} download>
              Combined CSV
            </a>
            <a className="btn btn-secondary btn-sm" href={combinedJsonHref} download>
              Combined JSON
            </a>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={loading}
              onClick={() => setRefreshTick((v) => v + 1)}
            >
              {loading ? 'Refreshing…' : 'Refresh'}
            </button>
          </div>
        </div>

        <div className="cc-epistemic-banner">
          <strong>Observed Monitoring Availability (Temporal Coverage)</strong>
          <p>
            Coverage metrics measure temporal uptime, frame yield, and observation freshness rather
            than spatial field-of-view (FOV) geometry. Peak, mean, and latest fresh counts are
            strictly per-camera and are never summed into a global unique occupancy or cross-camera
            headcount. Cross-camera Re-Identification (ReID) is disabled; track IDs remain local
            to each camera epoch.
          </p>
          {coverageData?.scientific_disclosures.map((note, idx) => (
            <p key={idx}>{note}</p>
          ))}
        </div>

        <div className="cc-filter-row">
          <div className="segmented-group" role="group" aria-label="Coverage window selector">
            {COVERAGE_WINDOWS.map((win) => (
              <button
                key={win.value}
                type="button"
                className={`segmented-btn ${windowPreset === win.value ? 'active' : ''}`}
                aria-pressed={windowPreset === win.value}
                onClick={() => setWindowPreset(win.value)}
              >
                {win.label}
              </button>
            ))}
          </div>

          <div className="segmented-group" role="group" aria-label="Coverage layout">
            <button
              type="button"
              className={`segmented-btn ${displayMode === 'table' ? 'active' : ''}`}
              aria-pressed={displayMode === 'table'}
              onClick={() => setDisplayMode('table')}
            >
              Comparison table
            </button>
            <button
              type="button"
              className={`segmented-btn ${displayMode === 'cards' ? 'active' : ''}`}
              aria-pressed={displayMode === 'cards'}
              onClick={() => setDisplayMode('cards')}
            >
              Camera cards
            </button>
          </div>
        </div>

        {knownCameras.length > 0 && (
          <div className="cc-camera-picker">
            <span className="cc-fieldset-label">Cameras compared</span>
            <div className="cc-camera-chips" role="group" aria-label="Coverage camera filter">
              <button
                type="button"
                className="cc-camera-chip"
                aria-pressed={selectedCameraIds.length === 0}
                onClick={() => setSelectedCameraIds([])}
              >
                All cameras ({knownCameras.length})
              </button>
              {knownCameras.map((cam) => {
                const checked = selectedCameraIds.includes(cam.id);
                return (
                  <label key={cam.id} className="cc-camera-chip" aria-pressed={checked}>
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleCamera(cam.id)}
                    />
                    <span>
                      {cam.display_name} ({cam.status})
                    </span>
                  </label>
                );
              })}
            </div>
          </div>
        )}
      </section>

      {error && (
        <p className="callout callout-critical" role="alert">
          {error}
        </p>
      )}

      {summary && (
        <section className="cc-kpi-strip" aria-label="Temporal coverage summary">
          <div className="cc-kpi-card">
            <small>Authorized cameras</small>
            <strong>{summary.totalCameras}</strong>
            <span>Window: {formatDuration(coverageData?.window_duration_s)}</span>
          </div>
          <div className="cc-kpi-card">
            <small>Mean availability</small>
            <strong>{formatPct(summary.meanAvail)}</strong>
            <span>Temporal uptime across scope</span>
          </div>
          <div className="cc-kpi-card">
            <small>Cameras with gaps</small>
            <strong>{summary.camerasWithGaps}</strong>
            <span>Observed telemetry interruptions</span>
          </div>
          <div className="cc-kpi-card">
            <small>Reconnects / Failed</small>
            <strong>
              {summary.reconnects} / {summary.failed}
            </strong>
            <span>Session stability counters</span>
          </div>
          <div className="cc-kpi-card">
            <small>Authorized events</small>
            <strong>{summary.totalEvents}</strong>
            <span>Severity-tagged in window</span>
          </div>
        </section>
      )}

      {loading && !coverageData ? (
        <section className="panel">
          <div className="empty-state">Loading cross-camera coverage metrics…</div>
        </section>
      ) : cameras.length === 0 ? (
        <section className="panel">
          <div className="empty-state">
            No authorized cameras match the current coverage filter.
          </div>
        </section>
      ) : displayMode === 'cards' ? (
        <section className="cc-coverage-cards" aria-label="Per-camera coverage cards">
            {cameras.map((cam) => {
              const links = buildCameraLinks(cam);
              const freshnessUnavailable = isFreshnessUnavailable(
                cam.freshness_basis,
                cam.freshness_pct,
              );
              const availabilityWidth =
                cam.availability_pct != null && Number.isFinite(cam.availability_pct)
                  ? Math.max(0, Math.min(100, cam.availability_pct))
                  : 0;
              const freshnessWidth =
                !freshnessUnavailable && cam.freshness_pct != null
                  ? Math.max(0, Math.min(100, cam.freshness_pct))
                  : 0;
              const fpsLabel =
                cam.avg_analyzed_fps != null && cam.source_fps != null
                  ? `${cam.avg_analyzed_fps.toFixed(1)} / ${Math.round(cam.source_fps)} FPS`
                  : cam.avg_analyzed_fps != null
                    ? `${cam.avg_analyzed_fps.toFixed(1)} FPS`
                    : '—';

              return (
                <article key={cam.camera_id} className="panel cc-coverage-card">
                  <div className="cc-coverage-card-head">
                    <div>
                      <h3>{cam.camera_name}</h3>
                      <p>
                        {cam.source_id ? `${cam.source_id} · ` : ''}
                        {cam.source_kind}
                        {cam.location ? ` · ${cam.location}` : ''}
                      </p>
                    </div>
                    <div className="cc-drill-links">
                      <span className={`cc-status-pill ${cam.status}`}>{cam.status}</span>
                      <span className="cc-badge cc-badge-neutral">
                        {formatFreshnessBasis(cam.freshness_basis)}
                      </span>
                    </div>
                  </div>

                  <div className="cc-bar-group">
                    <div className="cc-bar-row">
                      <div className="cc-bar-label">
                        <span>Availability</span>
                        <strong>{formatPct(cam.availability_pct)}</strong>
                      </div>
                      <div
                        className="cc-bar-track"
                        role="progressbar"
                        aria-label={`${cam.camera_name} availability`}
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={
                          cam.availability_pct != null
                            ? Math.round(cam.availability_pct)
                            : undefined
                        }
                      >
                        <div
                          className={`cc-bar-fill ${barToneClass(cam.availability_pct, cam.availability_pct == null)}`}
                          style={{ width: `${availabilityWidth}%` }}
                        />
                      </div>
                    </div>

                    <div className="cc-bar-row">
                      <div className="cc-bar-label">
                        <span>Freshness</span>
                        <strong>
                          {freshnessUnavailable
                            ? 'Unavailable (unrecorded)'
                            : formatPct(cam.freshness_pct)}
                        </strong>
                      </div>
                      <div
                        className="cc-bar-track"
                        role="progressbar"
                        aria-label={`${cam.camera_name} freshness`}
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={
                          freshnessUnavailable || cam.freshness_pct == null
                            ? undefined
                            : Math.round(cam.freshness_pct)
                        }
                      >
                        <div
                          className={`cc-bar-fill ${barToneClass(cam.freshness_pct, freshnessUnavailable)}`}
                          style={{ width: `${freshnessWidth}%` }}
                        />
                      </div>
                    </div>
                  </div>

                  <div className="cc-stat-grid">
                    <div className="cc-stat-cell">
                      <small>Downtime / Unmonitored</small>
                      <strong>{formatDuration(cam.downtime_or_unmonitored_s)}</strong>
                    </div>
                    <div className="cc-stat-cell">
                      <small>Frame yield</small>
                      <strong>
                        {formatPct(cam.yield_pct)} ({formatNumber(cam.analyzed_frames)}/
                        {formatNumber(cam.captured_frames)})
                      </strong>
                    </div>
                    <div className="cc-stat-cell">
                      <small>Dropped / Rate</small>
                      <strong>
                        {formatNumber(cam.dropped_frames)} · {fpsLabel}
                      </strong>
                    </div>
                    <div className="cc-stat-cell">
                      <small>Obs. gaps / Max gap</small>
                      <strong>
                        {formatNumber(cam.observation_gaps)} / {formatDuration(cam.max_gap_s)}
                      </strong>
                    </div>
                    <div className="cc-stat-cell">
                      <small>Reconnects / Failed</small>
                      <strong>
                        {formatNumber(cam.reconnect_events)} / {formatNumber(cam.failed_sessions)}
                      </strong>
                    </div>
                    <div className="cc-stat-cell">
                      <small>Per-camera counts (Peak / Mean / Latest)</small>
                      <strong>
                        {formatNumber(cam.peak_observed_count)} /{' '}
                        {formatNumber(cam.mean_observed_count, 1)} /{' '}
                        {cam.latest_count_fresh === false
                          ? 'Stale'
                          : formatNumber(cam.latest_fresh_count)}
                      </strong>
                    </div>
                  </div>

                  <div className="cc-filter-row">
                    <div className="cc-drill-links">
                      <span className="cc-badge cc-badge-critical">
                        Critical: {cam.event_counts_by_severity.critical}
                      </span>
                      <span className="cc-badge cc-badge-warning">
                        Warning: {cam.event_counts_by_severity.warning}
                      </span>
                      <span className="cc-badge cc-badge-info">
                        Info: {cam.event_counts_by_severity.info}
                      </span>
                    </div>
                    <div className="cc-drill-links">
                      <Link className="btn btn-secondary btn-sm" to={links.monitoring}>
                        Monitoring
                      </Link>
                      <Link className="btn btn-secondary btn-sm" to={links.wall}>
                        Wall
                      </Link>
                      <Link className="btn btn-secondary btn-sm" to={links.logs}>
                        Event logs
                      </Link>
                    </div>
                  </div>
                </article>
              );
            })}
          </section>
      ) : (
        <section className="panel cc-section" aria-label="Cross-camera coverage comparison table">
          <div className="panel-heading">
            <div>
              <h3>Comparative coverage table</h3>
              <p>
                Side-by-side temporal availability, freshness basis, frame yield, and per-camera
                headcount summaries (never summed across cameras).
              </p>
            </div>
          </div>

          <div className="cc-table-wrap">
            <table className="cc-table">
              <thead>
                <tr>
                  <th>Camera</th>
                  <th>Availability</th>
                  <th>Downtime</th>
                  <th>Freshness &amp; Basis</th>
                  <th>Captured / Analyzed / Dropped (Yield · FPS)</th>
                  <th>Gaps / Max gap</th>
                  <th>Reconnects / Failed</th>
                  <th>Per-camera Peak / Mean / Latest</th>
                  <th>Events (C / W / I)</th>
                  <th>Drill-down</th>
                </tr>
              </thead>
              <tbody>
                {cameras.map((cam) => {
                  const links = buildCameraLinks(cam);
                  const freshnessUnavailable = isFreshnessUnavailable(
                    cam.freshness_basis,
                    cam.freshness_pct,
                  );
                  const availabilityWidth =
                    cam.availability_pct != null && Number.isFinite(cam.availability_pct)
                      ? Math.max(0, Math.min(100, cam.availability_pct))
                      : 0;
                  const fpsLabel =
                    cam.avg_analyzed_fps != null && cam.source_fps != null
                      ? `${cam.avg_analyzed_fps.toFixed(1)} / ${Math.round(cam.source_fps)} FPS`
                      : cam.avg_analyzed_fps != null
                        ? `${cam.avg_analyzed_fps.toFixed(1)} FPS`
                        : '—';
                  return (
                    <tr key={cam.camera_id}>
                      <td>
                        <div className="cc-cell-stack">
                          <strong>{cam.camera_name}</strong>
                          <span className="cc-cell-sub">
                            {cam.source_id ? `${cam.source_id} · ` : ''}
                            {cam.source_kind} · {cam.status}
                            {cam.location ? ` · ${cam.location}` : ''}
                          </span>
                        </div>
                      </td>
                      <td>
                        <div className="cc-cell-stack" style={{ minWidth: '110px' }}>
                          <strong>{formatPct(cam.availability_pct)}</strong>
                          <div
                            className="cc-bar-track"
                            role="progressbar"
                            aria-label={`${cam.camera_name} availability`}
                            aria-valuemin={0}
                            aria-valuemax={100}
                            aria-valuenow={
                              cam.availability_pct != null
                                ? Math.round(cam.availability_pct)
                                : undefined
                            }
                          >
                            <div
                              className={`cc-bar-fill ${barToneClass(cam.availability_pct, cam.availability_pct == null)}`}
                              style={{ width: `${availabilityWidth}%` }}
                            />
                          </div>
                        </div>
                      </td>
                      <td>{formatDuration(cam.downtime_or_unmonitored_s)}</td>
                      <td>
                        <div className="cc-cell-stack">
                          <strong>
                            {freshnessUnavailable ? '—' : formatPct(cam.freshness_pct)}
                          </strong>
                          <span className="cc-badge cc-badge-neutral">
                            {formatFreshnessBasis(cam.freshness_basis)}
                          </span>
                        </div>
                      </td>
                      <td>
                        <div className="cc-cell-stack">
                          <span>
                            {formatNumber(cam.captured_frames)} /{' '}
                            {formatNumber(cam.analyzed_frames)} /{' '}
                            {formatNumber(cam.dropped_frames)} ({formatPct(cam.yield_pct)})
                          </span>
                          <span className="cc-cell-sub">{fpsLabel}</span>
                        </div>
                      </td>
                      <td>
                        {formatNumber(cam.observation_gaps)} / {formatDuration(cam.max_gap_s)}
                      </td>
                      <td>
                        {formatNumber(cam.reconnect_events)} / {formatNumber(cam.failed_sessions)}
                      </td>
                      <td>
                        {formatNumber(cam.peak_observed_count)} /{' '}
                        {formatNumber(cam.mean_observed_count, 1)} /{' '}
                        {cam.latest_count_fresh === false
                          ? 'Stale'
                          : formatNumber(cam.latest_fresh_count)}
                      </td>
                      <td>
                        {cam.event_counts_by_severity.critical} /{' '}
                        {cam.event_counts_by_severity.warning} /{' '}
                        {cam.event_counts_by_severity.info}
                      </td>
                      <td>
                        <div className="cc-drill-links">
                          <Link className="btn btn-secondary btn-sm" to={links.monitoring}>
                            Monitor
                          </Link>
                          <Link className="btn btn-secondary btn-sm" to={links.wall}>
                            Wall
                          </Link>
                          <Link className="btn btn-secondary btn-sm" to={links.logs}>
                            Logs
                          </Link>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
