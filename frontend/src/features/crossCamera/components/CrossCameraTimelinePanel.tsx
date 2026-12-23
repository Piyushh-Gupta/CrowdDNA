import { useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { apiClient } from '../../../api/client';
import { useAuth } from '../../../providers/AuthProvider';
import { promoteCorrelatedGroup } from '../../alerts/api';
import { loadCameras } from '../../cameras/api';
import {
  crossCameraExportUrl,
  loadCrossCameraCorrelations,
  loadCrossCameraEvents,
  normalizeCorrelationsResponse,
  resolveWindowRange,
  type CrossCameraAvailableCamera,
  type CrossCameraCategoryFilter,
  type CrossCameraClockProvenance,
  type CrossCameraCorrelationMember,
  type CrossCameraCorrelationsResponse,
  type CrossCameraDrillDown,
  type CrossCameraEventItem,
  type CrossCameraEventsResponse,
  type CrossCameraSeverityFilter,
  type CrossCameraSourceKindFilter,
  type CrossCameraWindowPreset,
} from '../api';
import '../crossCamera.css';

interface CrossCameraTimelinePanelProps {
  initialCameraId?: string;
  onPromoted?: (incidentId: string) => void;
}

const WINDOW_PRESETS: ReadonlyArray<{ value: CrossCameraWindowPreset; label: string }> = [
  { value: '15m', label: 'Last 15 minutes (15m)' },
  { value: '1h', label: 'Last 1 hour (1h)' },
  { value: '6h', label: 'Last 6 hours (6h)' },
  { value: '24h', label: 'Last 24 hours (24h)' },
  { value: '7d', label: 'Last 7 days (7d)' },
  { value: 'custom', label: 'Custom window' },
];

const CORRELATION_WINDOWS: ReadonlyArray<number> = [10, 30, 60, 120];

const CLOCK_PROVENANCE_LABELS: Record<string, string> = {
  wall_clock_receipt: 'Wall-clock receipt',
  session_aligned_replay: 'Session replay',
  session_replay: 'Session replay',
  checkpoint_ingest_time: 'Checkpoint ingest',
  checkpoint_ingest: 'Checkpoint ingest',
  source_media_clock: 'Media clock',
  media_clock: 'Media clock',
};

const CATEGORY_LABELS: Record<string, string> = {
  zone_alert: 'Zone alert',
  line_crossing: 'Line crossing',
  experimental_indicator: 'Experimental indicator',
  session_lifecycle: 'Session lifecycle',
  connectivity: 'Connectivity',
  bookmark: 'Bookmark',
  incident: 'Incident',
};

const SOURCE_KIND_LABELS: Record<string, string> = {
  camera_live: 'Managed camera',
  live_unassigned: 'Unassigned live',
  offline_job: 'Offline upload',
};

function formatClockProvenance(
  provenance: CrossCameraClockProvenance | undefined,
  explicitLabel?: string | null,
): string {
  if (explicitLabel && explicitLabel.trim()) return explicitLabel;
  if (!provenance) return 'Wall-clock receipt';
  return CLOCK_PROVENANCE_LABELS[provenance] ?? provenance.replace(/_/g, ' ');
}

function formatCategory(category: string): string {
  return CATEGORY_LABELS[category] ?? category.replace(/_/g, ' ');
}

function formatSourceKind(sourceKind?: string): string {
  if (!sourceKind) return 'Live source';
  return SOURCE_KIND_LABELS[sourceKind] ?? sourceKind.replace(/_/g, ' ');
}

function formatEventTimestamp(timestamp: number | null | undefined): string {
  if (timestamp != null && Number.isFinite(timestamp) && timestamp > 0) {
    return new Date(timestamp * 1000).toISOString().replace('T', ' ').slice(0, 19);
  }
  return '—';
}

function severityBadgeClass(severity: string): string {
  const lower = severity.toLowerCase();
  if (lower === 'critical') return 'cc-badge cc-badge-critical';
  if (lower === 'warning') return 'cc-badge cc-badge-warning';
  if (lower === 'info') return 'cc-badge cc-badge-info';
  return 'cc-badge cc-badge-neutral';
}

function parseCustomDatetime(value: string): number | undefined {
  if (!value.trim()) return undefined;
  const ms = Date.parse(value);
  if (!Number.isFinite(ms)) return undefined;
  return Math.floor(ms / 1000);
}

function normalizeMonitoringSource(sourceKind?: string | null): string {
  if (!sourceKind) return 'camera';
  if (sourceKind === 'webcam') return 'local';
  if (['camera', 'local', 'rtsp', 'http', 'replay'].includes(sourceKind)) return sourceKind;
  return 'camera';
}

function buildDrillDownLinks(item: {
  source_kind?: string;
  artifact_kind?: string;
  artifact_id?: string;
  session_id?: string | null;
  job_id?: string | null;
  drilldown?: CrossCameraDrillDown | null;
}): { monitoring: string; wall: string; reports: string } {
  const d = item.drilldown;
  const sessionId = item.session_id || (item.artifact_kind !== 'job' ? item.artifact_id : null);
  const jobId = item.job_id || (item.artifact_kind === 'job' ? item.artifact_id : null);

  const monitoring =
    d?.monitoring_url ||
    d?.monitoring ||
    ((item.source_kind === 'offline_job' || item.artifact_kind === 'job') && jobId
      ? `/monitoring?job_id=${encodeURIComponent(jobId)}`
      : sessionId
        ? `/monitoring?source=${encodeURIComponent(normalizeMonitoringSource(item.source_kind))}&session=${encodeURIComponent(sessionId)}`
        : `/monitoring?source=${encodeURIComponent(normalizeMonitoringSource(item.source_kind))}`);

  const wall = d?.wall_url || d?.wall || '/wall';
  const reports =
    d?.report_url ||
    d?.reports ||
    (sessionId
      ? `/reports?session=${encodeURIComponent(sessionId)}`
      : jobId
        ? `/reports?job_id=${encodeURIComponent(jobId)}`
        : '/reports');

  return { monitoring, wall, reports };
}

export function CrossCameraTimelinePanel({
  initialCameraId,
  onPromoted,
}: CrossCameraTimelinePanelProps) {
  const { account } = useAuth();
  const canPromote = account?.role === 'admin' || account?.role === 'operator';
  const [promotingGroupId, setPromotingGroupId] = useState('');
  const [promoteFeedback, setPromoteFeedback] = useState<Record<string, string>>({});
  const [selectedCameraIds, setSelectedCameraIds] = useState<string[]>(() =>
    initialCameraId ? [initialCameraId] : [],
  );
  const [severity, setSeverity] = useState<CrossCameraSeverityFilter>('all');
  const [category, setCategory] = useState<CrossCameraCategoryFilter>('all');
  const [sourceKind, setSourceKind] = useState<CrossCameraSourceKindFilter>('all');
  const [search, setSearch] = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [windowPreset, setWindowPreset] = useState<CrossCameraWindowPreset>('24h');
  const [customStart, setCustomStart] = useState('');
  const [customEnd, setCustomEnd] = useState('');
  const [correlationWindowS, setCorrelationWindowS] = useState<number>(30);
  const [refreshTick, setRefreshTick] = useState(0);

  const [knownCameras, setKnownCameras] = useState<CrossCameraAvailableCamera[]>([]);
  const fallbackCamerasFetchedRef = useRef(false);
  const [eventsData, setEventsData] = useState<CrossCameraEventsResponse | null>(null);
  const [rawCorrelationsPayload, setRawCorrelationsPayload] = useState<unknown>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    setSelectedCameraIds(initialCameraId ? [initialCameraId] : []);
  }, [initialCameraId]);

  useEffect(() => {
    const trimmed = search.trim();
    if (!trimmed) {
      setDebouncedSearch('');
      return;
    }
    const timer = window.setTimeout(() => setDebouncedSearch(trimmed), 250);
    return () => window.clearTimeout(timer);
  }, [search]);

  const parsedCustomStart = useMemo(() => parseCustomDatetime(customStart), [customStart]);
  const parsedCustomEnd = useMemo(() => parseCustomDatetime(customEnd), [customEnd]);

  const filterParams = useMemo(() => {
    const range = resolveWindowRange(windowPreset, parsedCustomStart, parsedCustomEnd);
    return {
      camera_ids: selectedCameraIds.length > 0 ? selectedCameraIds : undefined,
      severity,
      category,
      source_kind: sourceKind,
      search: debouncedSearch || undefined,
      window_preset: windowPreset,
      start_at: range.start_at,
      end_at: range.end_at,
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    selectedCameraIds,
    severity,
    category,
    sourceKind,
    debouncedSearch,
    windowPreset,
    parsedCustomStart,
    parsedCustomEnd,
    refreshTick,
  ]);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError('');

    const searchParamsCorr = new URLSearchParams();
    if (filterParams.camera_ids) {
      for (const id of filterParams.camera_ids) searchParamsCorr.append('camera_ids', id);
    }
    if (filterParams.severity && filterParams.severity !== 'all') {
      searchParamsCorr.set('severity', filterParams.severity);
    }
    if (filterParams.category && filterParams.category !== 'all') {
      searchParamsCorr.set('category', filterParams.category);
    }
    if (filterParams.source_kind && filterParams.source_kind !== 'all') {
      searchParamsCorr.set('source_kind', filterParams.source_kind);
    }
    if (filterParams.search) searchParamsCorr.set('search', filterParams.search);
    if (filterParams.window_preset) searchParamsCorr.set('window_preset', filterParams.window_preset);
    if (filterParams.start_at !== undefined) searchParamsCorr.set('start_at', String(filterParams.start_at));
    if (filterParams.end_at !== undefined) searchParamsCorr.set('end_at', String(filterParams.end_at));
    searchParamsCorr.set('window_s', String(correlationWindowS));

    Promise.all([
      loadCrossCameraEvents(filterParams, controller.signal),
      apiClient.get<unknown>(
        `/api/cross-camera/correlations?${searchParamsCorr.toString()}`,
        controller.signal,
      ),
    ])
      .then(([eventsRes, rawCorrRes]) => {
        if (controller.signal.aborted) return;
        setEventsData(eventsRes);
        setRawCorrelationsPayload(rawCorrRes);

        if (eventsRes.available_cameras.length > 0) {
          setKnownCameras((prev) => {
            const byId = new Map<string, CrossCameraAvailableCamera>();
            for (const cam of prev) byId.set(cam.id, cam);
            for (const cam of eventsRes.available_cameras) byId.set(cam.id, cam);
            return Array.from(byId.values());
          });
        } else if (!eventsRes.has_available_cameras_field && !fallbackCamerasFetchedRef.current) {
          fallbackCamerasFetchedRef.current = true;
          void loadCameras(undefined, controller.signal)
            .then((camList) => {
              if (controller.signal.aborted || !Array.isArray(camList?.cameras)) return;
              setKnownCameras((prev) => {
                const byId = new Map<string, CrossCameraAvailableCamera>();
                for (const cam of prev) byId.set(cam.id, cam);
                for (const cam of camList.cameras) {
                  byId.set(cam.id, {
                    id: cam.id,
                    display_name: cam.display_name,
                    source_id: cam.source_id,
                    source_kind: cam.source_kind,
                    location: cam.location,
                    tags: cam.tags,
                    status: cam.status,
                    enabled: cam.enabled,
                  });
                }
                return Array.from(byId.values());
              });
            })
            .catch(() => {});
        }
      })
      .catch((cause) => {
        if (controller.signal.aborted) return;
        setError(
          cause instanceof Error
            ? cause.message
            : 'Unable to load cross-camera event timeline and correlations.',
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [filterParams, correlationWindowS, refreshTick]);

  const eventsById = useMemo(() => {
    const map = new Map<string, CrossCameraEventItem>();
    for (const item of eventsData?.events ?? []) {
      map.set(item.event_id, item);
    }
    return map;
  }, [eventsData?.events]);

  const correlationsData: CrossCameraCorrelationsResponse | null = useMemo(() => {
    if (rawCorrelationsPayload === null) return null;
    if (
      typeof rawCorrelationsPayload === 'object' &&
      rawCorrelationsPayload !== null &&
      !Array.isArray(rawCorrelationsPayload)
    ) {
      return normalizeCorrelationsResponse(rawCorrelationsPayload, correlationWindowS, eventsById);
    }
    return null;
  }, [rawCorrelationsPayload, correlationWindowS, eventsById]);

  // Keep unused-export clean: loadCrossCameraCorrelations remains available for direct API callers
  void loadCrossCameraCorrelations;

  const jsonExportHref = useMemo(
    () =>
      crossCameraExportUrl({
        format: 'json',
        scope: 'events',
        ...filterParams,
        window_s: correlationWindowS,
      }),
    [filterParams, correlationWindowS],
  );

  const csvExportHref = useMemo(
    () =>
      crossCameraExportUrl({
        format: 'csv',
        scope: 'events',
        ...filterParams,
        window_s: correlationWindowS,
      }),
    [filterParams, correlationWindowS],
  );

  const toggleCamera = (cameraId: string) => {
    setSelectedCameraIds((prev) =>
      prev.includes(cameraId) ? prev.filter((id) => id !== cameraId) : [...prev, cameraId],
    );
  };

  const resetFilters = () => {
    setSelectedCameraIds([]);
    setSeverity('all');
    setCategory('all');
    setSourceKind('all');
    setSearch('');
    setWindowPreset('24h');
    setCustomStart('');
    setCustomEnd('');
    setCorrelationWindowS(30);
  };

  const events = eventsData?.events ?? [];
  const groups = correlationsData?.groups ?? [];
  const excludedOfflineCount =
    correlationsData?.excluded_offline_count ?? eventsData?.excluded_offline_count;
  const staleExcludedCount =
    correlationsData?.stale_excluded_count ?? eventsData?.stale_excluded_count;

  return (
    <div className="cc-section" data-testid="cross-camera-timeline-panel">
      <section className="panel cc-filter-panel" aria-label="Cross-camera event filters">
        <div className="cc-header">
          <div className="cc-header-copy">
            <span className="tag">Unified multi-camera log</span>
            <h2>Unified Authorized Event Timeline &amp; Temporal Correlations</h2>
            <p>
              Filter authorized events across managed cameras, unassigned live streams, and offline
              uploads with explicit clock provenance.
            </p>
          </div>
          <div className="cc-header-actions">
            <a className="btn btn-secondary btn-sm" href={csvExportHref} download>
              Export CSV
            </a>
            <a className="btn btn-secondary btn-sm" href={jsonExportHref} download>
              Export JSON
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

        <div className="cc-filter-grid">
          <label className="cc-field">
            <span>Camera</span>
            <select
              className="form-select"
              value={selectedCameraIds.length === 1 ? selectedCameraIds[0] : ''}
              onChange={(e) => {
                const val = e.target.value;
                setSelectedCameraIds(val ? [val] : []);
              }}
            >
              <option value="">All authorized cameras</option>
              {knownCameras.map((cam) => (
                <option key={cam.id} value={cam.id}>
                  {cam.display_name}
                </option>
              ))}
            </select>
          </label>

          <label className="cc-field">
            <span>Severity</span>
            <select
              className="form-select"
              value={severity}
              onChange={(e) => setSeverity(e.target.value as CrossCameraSeverityFilter)}
            >
              <option value="all">All severities</option>
              <option value="critical">Critical</option>
              <option value="warning">Warning</option>
              <option value="info">Info</option>
            </select>
          </label>

          <label className="cc-field">
            <span>Category</span>
            <select
              className="form-select"
              value={category}
              onChange={(e) => setCategory(e.target.value as CrossCameraCategoryFilter)}
            >
              <option value="all">All categories</option>
              <option value="zone_alert">Zone alert</option>
              <option value="line_crossing">Line crossing (Exp.)</option>
              <option value="experimental_indicator">Experimental indicator</option>
              <option value="session_lifecycle">Session lifecycle</option>
              <option value="connectivity">Connectivity</option>
              <option value="bookmark">Bookmark</option>
            </select>
          </label>

          <label className="cc-field">
            <span>Source kind</span>
            <select
              className="form-select"
              value={sourceKind}
              onChange={(e) => setSourceKind(e.target.value as CrossCameraSourceKindFilter)}
            >
              <option value="all">All sources</option>
              <option value="camera_live">Managed camera</option>
              <option value="live_unassigned">Live unassigned</option>
              <option value="offline_job">Offline job</option>
            </select>
          </label>

          <label className="cc-field">
            <span>Time window</span>
            <select
              className="form-select"
              value={windowPreset}
              onChange={(e) => setWindowPreset(e.target.value as CrossCameraWindowPreset)}
            >
              {WINDOW_PRESETS.map((preset) => (
                <option key={preset.value} value={preset.value}>
                  {preset.label}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="cc-filter-row">
          <label className="cc-field" style={{ flex: '1 1 260px' }}>
            <span>Search</span>
            <input
              type="search"
              className="form-control"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search camera, summary, event, or location"
            />
          </label>

          <label className="cc-field" style={{ minWidth: '160px' }}>
            <span>Correlation window</span>
            <select
              className="form-select"
              value={correlationWindowS}
              onChange={(e) => setCorrelationWindowS(Number(e.target.value))}
            >
              {CORRELATION_WINDOWS.map((sec) => (
                <option key={sec} value={sec}>
                  ±{sec}s window
                </option>
              ))}
            </select>
          </label>

          <button type="button" className="text-button" onClick={resetFilters}>
            Reset filters
          </button>
        </div>

        {windowPreset === 'custom' && (
          <div className="cc-custom-range">
            <label className="cc-field">
              <span>Start time (local)</span>
              <input
                type="datetime-local"
                className="form-control"
                value={customStart}
                onChange={(e) => setCustomStart(e.target.value)}
              />
            </label>
            <label className="cc-field">
              <span>End time (local)</span>
              <input
                type="datetime-local"
                className="form-control"
                value={customEnd}
                onChange={(e) => setCustomEnd(e.target.value)}
              />
            </label>
          </div>
        )}

        {knownCameras.length > 0 && (
          <div className="cc-camera-picker">
            <span className="cc-fieldset-label">Multi-camera selection</span>
            <div className="cc-camera-chips" role="group" aria-label="Filter by cameras">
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
                    <span>{cam.display_name}</span>
                    {cam.location && <small className="cc-cell-sub">· {cam.location}</small>}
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

      <section
        className="panel cc-section"
        data-testid="cross-camera-correlations"
        aria-label="Correlated temporal evidence"
      >
        <div className="cc-epistemic-banner">
          <strong>Correlated Temporal Evidence (Not Confirmed Shared Incidents)</strong>
          <p>
            Temporal groups pair events received within ±{correlationsData?.window_s ?? correlationWindowS}s
            based on asynchronous receipt timestamps. Network latency, clock jitter, and stale-buffer
            exclusions affect alignment; CrowdDNA does not perform cross-camera re-identification (ReID)
            or confirm shared physical individuals across views.
          </p>
          {correlationsData?.clock_provenance_summary && (
            <p>{correlationsData.clock_provenance_summary}</p>
          )}
          <div className="cc-epistemic-stats">
            <span className="cc-badge cc-badge-neutral">
              Excluded offline events:{' '}
              {typeof excludedOfflineCount === 'number' ? excludedOfflineCount : '—'}
            </span>
            <span className="cc-badge cc-badge-neutral">
              Stale buffer exclusions:{' '}
              {typeof staleExcludedCount === 'number' ? staleExcludedCount : '—'}
            </span>
            <span className="cc-badge cc-badge-primary">
              Correlation groups: {groups.length}
            </span>
          </div>
        </div>

        {loading && !correlationsData ? (
          <div className="empty-state">Evaluating temporal evidence across authorized cameras…</div>
        ) : groups.length === 0 ? (
          <div className="empty-state">
            No multi-camera temporal correlations matched within the ±{correlationWindowS}s window
            for the selected filters.
          </div>
        ) : (
          <div className="cc-correlations-grid">
            {groups.map((group) => (
              <article key={group.correlation_id} className="cc-corr-card">
                <div className="cc-corr-head">
                  <div>
                    <h4>{group.rule_name}</h4>
                    <div className="cc-corr-meta">
                      <span>Span: {group.span_s.toFixed(1)} s</span>
                      <span>· Cameras: {group.camera_names.join(', ') || '—'}</span>
                    </div>
                  </div>
                  <span className="cc-badge cc-badge-primary">Correlated Temporal Evidence</span>
                </div>

                {(group.shared_location || group.shared_tags.length > 0) && (
                  <div className="cc-corr-meta">
                    {group.shared_location && (
                      <span className="cc-badge cc-badge-neutral">
                        Location: {group.shared_location}
                      </span>
                    )}
                    {group.shared_tags.map((tag) => (
                      <span key={tag} className="cc-badge cc-badge-neutral">
                        #{tag}
                      </span>
                    ))}
                  </div>
                )}

                <p className="cc-corr-note">{group.evidence_note}</p>

                {canPromote && (
                  <div className="cc-drill-links" style={{ marginBottom: '6px' }}>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={promotingGroupId === group.correlation_id}
                      onClick={() => {
                        setPromotingGroupId(group.correlation_id);
                        const memberCams = Array.from(
                          new Set(
                            group.members
                              .map((m) => m.camera_id)
                              .filter((id): id is string => Boolean(id)),
                          ),
                        );
                        void promoteCorrelatedGroup({
                          correlated_group_id: group.correlation_id,
                          title: group.rule_name,
                          severity: group.members.some((m) => m.severity === 'critical')
                            ? 'critical'
                            : 'warning',
                          camera_ids: memberCams,
                          summary: group.evidence_note,
                        })
                          .then((created) => {
                            setPromoteFeedback((prev) => ({
                              ...prev,
                              [group.correlation_id]: 'Promoted to incident inbox.',
                            }));
                            onPromoted?.(created.id);
                          })
                          .catch((err) => {
                            setPromoteFeedback((prev) => ({
                              ...prev,
                              [group.correlation_id]:
                                err instanceof Error ? err.message : 'Unable to promote group.',
                            }));
                          })
                          .finally(() => setPromotingGroupId(''));
                      }}
                    >
                      Promote to incident
                    </button>
                    {promoteFeedback[group.correlation_id] && (
                      <span className="cc-cell-sub">{promoteFeedback[group.correlation_id]}</span>
                    )}
                  </div>
                )}

                <ul className="cc-corr-members">
                  {group.members.map((member: CrossCameraCorrelationMember) => {
                    const links = buildDrillDownLinks(member);
                    return (
                      <li key={member.event_id} className="cc-corr-member">
                        <div className="cc-corr-member-top">
                          <strong>{member.camera_name}</strong>
                          <div className="cc-drill-links">
                            <span className={severityBadgeClass(member.severity)}>
                              {member.severity}
                            </span>
                            <span className="cc-badge cc-badge-neutral">
                              {formatCategory(member.category)}
                            </span>
                            {member.experimental && (
                              <span className="cc-badge cc-badge-experimental">Experimental</span>
                            )}
                            <span className="cc-badge cc-badge-neutral">
                              {formatClockProvenance(member.clock_provenance)}
                            </span>
                            <time className="cc-cell-sub">
                              {formatEventTimestamp(member.occurred_at_unix)}
                            </time>
                          </div>
                        </div>
                        {member.summary && (
                          <p className="cc-corr-member-summary">{member.summary}</p>
                        )}
                        <div className="cc-drill-links">
                          <Link className="btn btn-secondary btn-sm" to={links.monitoring}>
                            Open monitoring
                          </Link>
                          <Link className="btn btn-secondary btn-sm" to={links.wall}>
                            Camera wall
                          </Link>
                          <Link className="btn btn-secondary btn-sm" to={links.reports}>
                            Report
                          </Link>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              </article>
            ))}
          </div>
        )}
      </section>

      <section className="panel cc-section" aria-label="Unified authorized event timeline">
        <div className="panel-heading">
          <div>
            <h3>Unified chronological timeline</h3>
            <p>
              Showing {events.length} authorized event{events.length === 1 ? '' : 's'}
              {typeof eventsData?.total === 'number'
                ? ` of ${eventsData.total} matching`
                : ''}
              .
            </p>
          </div>
          <span className="cc-badge cc-badge-neutral">Provenance tracked</span>
        </div>

        {loading && !eventsData ? (
          <div className="empty-state">Loading cross-camera event timeline…</div>
        ) : events.length === 0 ? (
          <div className="empty-state">
            No cross-camera events match the active camera, severity, category, or time-window
            filters.
          </div>
        ) : (
          <div className="cc-table-wrap">
            <table className="cc-table">
              <thead>
                <tr>
                  <th>Timestamp &amp; Clock Provenance</th>
                  <th>Camera &amp; Source</th>
                  <th>Severity &amp; Category</th>
                  <th>Summary</th>
                  <th>Drill-down</th>
                </tr>
              </thead>
              <tbody>
                {events.map((item) => {
                  const links = buildDrillDownLinks(item);
                  return (
                    <tr key={item.event_id}>
                      <td>
                        <div className="cc-cell-stack">
                          <time>{formatEventTimestamp(item.occurred_at_unix)}</time>
                          <div>
                            <span className="cc-badge cc-badge-neutral">
                              {formatClockProvenance(
                                item.clock_provenance,
                                item.clock_provenance_label,
                              )}
                            </span>
                          </div>
                        </div>
                      </td>
                      <td>
                        <div className="cc-cell-stack">
                          <strong>{item.camera_name || item.camera_id || 'Unassigned source'}</strong>
                          <span className="cc-cell-sub">
                            {formatSourceKind(item.source_kind)}
                            {item.location ? ` · ${item.location}` : ''}
                            {item.source_id ? ` · ${item.source_id}` : ''}
                          </span>
                        </div>
                      </td>
                      <td>
                        <div className="cc-cell-stack">
                          <div className="cc-drill-links">
                            <span className={severityBadgeClass(item.severity)}>
                              {item.severity}
                            </span>
                            {item.experimental && (
                              <span className="cc-badge cc-badge-experimental">Experimental</span>
                            )}
                          </div>
                          <span className="cc-cell-sub">{formatCategory(item.category)}</span>
                        </div>
                      </td>
                      <td>
                        <div className="cc-cell-stack">
                          {item.title && <strong>{item.title}</strong>}
                          <span>{item.summary}</span>
                          {item.stale && (
                            <span className="cc-cell-sub">Flagged stale at capture/receipt</span>
                          )}
                        </div>
                      </td>
                      <td>
                        <div className="cc-drill-links">
                          <Link className="btn btn-secondary btn-sm" to={links.monitoring}>
                            Monitoring
                          </Link>
                          <Link className="btn btn-secondary btn-sm" to={links.wall}>
                            Wall
                          </Link>
                          <Link className="btn btn-secondary btn-sm" to={links.reports}>
                            Reports
                          </Link>
                        </div>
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
  );
}
