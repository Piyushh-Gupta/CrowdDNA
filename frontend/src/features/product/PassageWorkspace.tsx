import { useEffect, useMemo, useRef, useState } from 'react';
import type { Artifact, GateRevisionHistoryEntry, GeometryRevision, Incident } from './operationalArchive';
import type { Shape } from './operations';
import {
  assignShapeGateRole,
  autoAssignOrderedLineGates,
  directionalBalanceLabel,
  fetchPassageReport,
  nearestSeriesIndex,
  passageCsvUrl,
  pointSeekMediaUs,
  pointTimeSeconds,
  savePassageGates,
  segmentedLinePaths,
  shapeRoleFor,
  type PassageFilters,
  type PassageGateConfig,
  type PassageGateRole,
  type PassageReport,
  type PassageTrackRecord,
  type SelectedTrackIdentity,
} from './passageAnalytics';

const CHART_W = 640;
const CHART_H = 164;
const PAD_X = 28;
const PAD_Y = 16;
const PAGE_SIZE = 120;
const EMPTY_SERIES: PassageReport['series'] = [];

export function PassageWorkspace({
  artifact,
  shapes,
  revision,
  observationRevision,
  observationGateRevision,
  revisions,
  gateRevisions,
  telemetryReady = true,
  refreshToken = 0,
  liveActive = false,
  canEdit,
  currentTime,
  selectedTrack,
  incidents,
  onSelectTrack,
  onSeek,
  onGatesSaved,
}: {
  artifact: Artifact;
  shapes: readonly Shape[];
  revision?: number | null;
  observationRevision?: number | null;
  observationGateRevision?: number | null;
  revisions?: readonly GeometryRevision[];
  gateRevisions?: readonly GateRevisionHistoryEntry[];
  telemetryReady?: boolean;
  refreshToken?: number;
  liveActive?: boolean;
  canEdit: boolean;
  currentTime: number;
  selectedTrack?: SelectedTrackIdentity | null;
  incidents?: readonly Incident[];
  onSelectTrack: (track: SelectedTrackIdentity | null) => void;
  onSeek: (seconds: number) => void;
  onGatesSaved?: (gates: PassageGateConfig) => void;
}) {
  const [report, setReport] = useState<PassageReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [filters, setFilters] = useState<PassageFilters>({ limit: PAGE_SIZE, offset: 0 });
  const [windowChoice, setWindowChoice] = useState<string>('follow');
  const [retrospectiveMode, setRetrospectiveMode] = useState<boolean>(false);
  const [trackInput, setTrackInput] = useState('');
  const [draftGates, setDraftGates] = useState<PassageGateConfig>({
    revision: revision ?? null,
    entry_ids: [],
    midpoint_ids: [],
    exit_ids: [],
  });
  const [savingGates, setSavingGates] = useState(false);
  const [gateStatus, setGateStatus] = useState('');
  const [gateVersion, setGateVersion] = useState(0);
  const abortRef = useRef<AbortController | null>(null);
  const gatesSavedRef = useRef(onGatesSaved);
  gatesSavedRef.current = onGatesSaved;
  const { kind: artifactKind, id: artifactId } = artifact;
  const activeArtifactKey = `${artifactKind}:${artifactId}`;
  const activeArtifactRef = useRef(activeArtifactKey);
  activeArtifactRef.current = activeArtifactKey;
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);
  const { zoneId, direction, tripStatus, trackId, limit, offset } = filters;

  const manualSelection = useMemo(() => {
    if (windowChoice === 'follow') return null;
    const [rStr, gStr] = windowChoice.split(':');
    const rev = rStr ? Number(rStr) : null;
    if (gStr === 'unconfigured' || gStr === '') {
      return { rev, gateRev: null, gateUnconfigured: true };
    }
    return {
      rev,
      gateRev: gStr ? Number(gStr) : null,
      gateUnconfigured: false,
    };
  }, [windowChoice]);

  const queryRevision = !liveActive && artifactKind === 'live'
    ? (manualSelection ? manualSelection.rev : (observationRevision ?? null))
    : null;
  const queryGateUnconfigured = !liveActive && artifactKind === 'live'
    ? (manualSelection
      ? manualSelection.gateUnconfigured
      : (observationRevision != null && observationGateRevision == null))
    : false;
  const queryGateRevision = !liveActive && artifactKind === 'live' && !queryGateUnconfigured
    ? (manualSelection ? manualSelection.gateRev : (observationRevision != null ? (observationGateRevision ?? null) : null))
    : null;
  const queryRetrospective = !liveActive && retrospectiveMode;
  const historicalFollowUnresolved =
    !liveActive && artifactKind === 'live' && !manualSelection && !queryRetrospective && observationRevision == null;

  useEffect(() => {
    setWindowChoice('follow');
    setRetrospectiveMode(false);
    setReport(null);
    setError('');
    setFilters({ limit: PAGE_SIZE, offset: 0 });
    setTrackInput('');
    setDraftGates({ revision: null, gate_revision: null, entry_ids: [], midpoint_ids: [], exit_ids: [] });
    setGateStatus('');
    setSavingGates(false);
  }, [artifactKind, artifactId]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setFilters(prev => ((prev.trackId ?? '') === trackInput ? prev : { ...prev, trackId: trackInput, offset: 0 }));
    }, 200);
    return () => window.clearTimeout(timer);
  }, [trackInput]);

  useEffect(() => {
    if (!telemetryReady) return;
    if (historicalFollowUnresolved) {
      abortRef.current?.abort();
      setLoading(false);
      setReport(null);
      setDraftGates({ revision: null, gate_revision: null, entry_ids: [], midpoint_ids: [], exit_ids: [] });
      setError('');
      return;
    }
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    if (!liveActive) {
      setLoading(true);
      setReport(null);
      setDraftGates({
        revision: queryRevision ?? null,
        gate_revision: queryGateRevision ?? null,
        entry_ids: [],
        midpoint_ids: [],
        exit_ids: [],
      });
    }
    setError('');
    fetchPassageReport(
      { kind: artifactKind, id: artifactId },
      {
        revision: queryRevision,
        gateRevision: queryGateRevision,
        gateUnconfigured: queryGateUnconfigured,
        retrospective: queryRetrospective,
        zoneId,
        direction,
        tripStatus,
        trackId,
        limit,
        offset,
      },
      controller.signal,
    )
      .then(data => {
        if (controller.signal.aborted) return;
        setReport(data);
        setDraftGates(data.gates);
        gatesSavedRef.current?.(data.gates);
      })
      .catch(cause => {
        if (controller.signal.aborted) return;
        if (!liveActive) {
          setReport(null);
          setDraftGates({
            revision: queryRevision ?? null,
            gate_revision: queryGateRevision ?? null,
            entry_ids: [],
            midpoint_ids: [],
            exit_ids: [],
          });
        }
        setError(cause instanceof Error ? cause.message : 'Passage analytics could not be loaded.');
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [artifactKind, artifactId, revision, queryRevision, queryGateRevision, queryGateUnconfigured, queryRetrospective, historicalFollowUnresolved, telemetryReady, refreshToken, liveActive, gateVersion, zoneId, direction, tripStatus, trackId, limit, offset]);

  const series = report?.series ?? EMPTY_SERIES;
  const maxOccupancy = useMemo(
    () => Math.max(1, ...series.map(pt => (pt.valid && pt.occupancy !== null ? pt.occupancy : 0))),
    [series],
  );
  const maxPassage = useMemo(
    () => Math.max(1, ...series.map(pt => pt.midpoint_passages)),
    [series],
  );
  const maxFlow = useMemo(
    () => Math.max(1, ...series.map(pt => Math.max(pt.a_to_b, pt.b_to_a))),
    [series],
  );

  const occupancyChart = useMemo(
    () => segmentedLinePaths(series, CHART_W, CHART_H, PAD_X, PAD_Y, maxOccupancy, pt => pt.occupancy),
    [series, maxOccupancy],
  );

  const activeIndex = useMemo(() => nearestSeriesIndex(series, currentTime), [series, currentTime]);
  const activePoint = activeIndex >= 0 ? series[activeIndex] : undefined;
  const playheadX = series.length > 0 ? occupancyChart.xAtTime(currentTime) : null;

  const selectedTrackRecord: PassageTrackRecord | undefined = useMemo(() => {
    if (!selectedTrack || !report) return undefined;
    const candidates = report.tracks.filter(
      row =>
        row.track_id === selectedTrack.track_id &&
        (selectedTrack.epoch === undefined || row.epoch === selectedTrack.epoch),
    );
    if (!candidates.length) return undefined;
    if (selectedTrack.segment_index !== undefined) {
      return candidates.find(row => row.segment_index === selectedTrack.segment_index) ?? candidates[0];
    }
    return candidates.find(row => currentTime >= row.first_time_s && currentTime <= row.last_time_s) ?? candidates[0];
  }, [report, selectedTrack, currentTime]);

  const dirtyGates = Boolean(
    report && (
      JSON.stringify(draftGates.entry_ids) !== JSON.stringify(report.gates.entry_ids) ||
      JSON.stringify(draftGates.midpoint_ids) !== JSON.stringify(report.gates.midpoint_ids) ||
      JSON.stringify(draftGates.exit_ids) !== JSON.stringify(report.gates.exit_ids)
    ),
  );

  async function persistGates(next?: { entry_ids: string[]; midpoint_ids: string[]; exit_ids: string[] }) {
    if (!revision) return;
    const expectedKey = `${artifactKind}:${artifactId}`;
    const targetArtifact = { kind: artifactKind, id: artifactId };
    const payload = next ?? {
      entry_ids: draftGates.entry_ids,
      midpoint_ids: draftGates.midpoint_ids,
      exit_ids: draftGates.exit_ids,
    };
    setSavingGates(true);
    setGateStatus('');
    try {
      const saved = await savePassageGates(targetArtifact, {
        expected_revision: revision,
        expected_gate_revision: draftGates.gate_revision ?? undefined,
        ...payload,
      });
      if (!mountedRef.current || activeArtifactRef.current !== expectedKey) return;
      setDraftGates(saved);
      gatesSavedRef.current?.(saved);
      setGateStatus(`Immutable gate config rev ${saved.gate_revision ?? 1} saved (geometry rev ${saved.revision}).`);
      setGateVersion(v => v + 1);
    } catch (cause) {
      if (!mountedRef.current || activeArtifactRef.current !== expectedKey) return;
      setGateStatus(cause instanceof Error ? cause.message : 'Unable to save gate roles.');
    } finally {
      if (mountedRef.current && activeArtifactRef.current === expectedKey) {
        setSavingGates(false);
      }
    }
  }

  const summary = report?.summary;
  const seekSupported = Boolean(summary?.media_seek_supported);

  function handleChartClick(clientX: number, target: SVGSVGElement) {
    if (!seekSupported || !series.length) return;
    const rect = target.getBoundingClientRect();
    const clickSvgX = ((clientX - rect.left) / Math.max(1, rect.width)) * CHART_W;
    const innerW = Math.max(1, CHART_W - PAD_X * 2);
    const ratio = Math.max(0, Math.min(1, (clickSvgX - PAD_X) / innerW));
    const targetTime = occupancyChart.minTimeS + ratio * (occupancyChart.maxTimeS - occupancyChart.minTimeS);
    const idx = nearestSeriesIndex(series, targetTime);
    const pt = idx >= 0 ? series[idx] : undefined;
    const seekUs = pt ? pointSeekMediaUs(pt) : null;
    if (seekUs == null) return;
    onSeek(seekUs / 1e6);
  }

  const evaluatedRevision = !liveActive && artifactKind === 'live'
    ? (summary?.revision ?? queryRevision ?? null)
    : (summary?.revision ?? queryRevision ?? revision ?? null);
  const activeRevisionShapes = useMemo(() => {
    if (!liveActive && artifactKind === 'live') {
      if (evaluatedRevision == null) return [];
      return revisions?.find(item => item.revision === evaluatedRevision)?.shapes ?? [];
    }
    return revisions?.find(item => item.revision === evaluatedRevision)?.shapes ?? shapes;
  }, [liveActive, artifactKind, revisions, evaluatedRevision, shapes]);
  const lineShapes = activeRevisionShapes.filter(shape => shape.kind === 'line');
  const exportFilters: PassageFilters = {
    ...filters,
    revision: queryRevision ?? undefined,
    gateRevision: queryGateRevision ?? undefined,
    gateUnconfigured: queryGateUnconfigured || undefined,
    retrospective: queryRetrospective || undefined,
  };
  const exportHref = passageCsvUrl(artifact, exportFilters);
  const totalMatching = report?.total_matching ?? report?.tracks.length ?? 0;
  const totalTracks = report?.total_tracks ?? totalMatching;
  const currentOffset = report?.offset ?? offset ?? 0;
  const pageEnd = currentOffset + (report?.tracks.length ?? 0);
  const windowChoices = useMemo(() => {
    if (!revisions?.length) return [];
    const out: Array<{ key: string; label: string }> = [];
    for (const rev of revisions) {
      const gatesForRev = gateRevisions?.filter(g => g.revision === rev.revision) ?? [];
      if (!gatesForRev.length || (observationRevision === rev.revision && observationGateRevision == null)) {
        out.push({ key: `${rev.revision}:unconfigured`, label: `Geometry rev ${rev.revision} · Pre-gate / No gates` });
      }
      for (const g of gatesForRev) {
        out.push({
          key: `${rev.revision}:${g.gate_revision ?? 1}`,
          label: `Geometry rev ${rev.revision} · Gate rev ${g.gate_revision ?? 1}`,
        });
      }
    }
    return out;
  }, [revisions, gateRevisions, observationRevision, observationGateRevision]);

  return (
    <section className="m98d-workspace" aria-label="Spatial passage intelligence">
      <div className="m98d-header">
        <div>
          <h3>Spatial &amp; Passage Intelligence</h3>
          <p className="m98d-sub" data-testid="passage-provenance-summary">
            {historicalFollowUnresolved
              ? 'Historical geometry provenance is unavailable for follow-frame selection; latest passage analytics and CSV export are withheld until you select a revision window or enable Retrospective full-recording.'
              : summary?.evaluation_mode === 'historical_window'
                ? `Historical live measurement (${summary.analyzed_observations} of ${summary.total_recording_observations ?? summary.analyzed_observations} recording obs)`
                : summary?.evaluation_mode === 'retrospective'
                  ? `Retrospective analysis (all ${summary.total_recording_observations ?? summary.analyzed_observations} obs re-evaluated)`
                  : liveActive
                    ? 'Live incremental evaluation from analyzed observations'
                    : 'Derived strictly from analyzed observations'}
            {summary ? ` · Clock: ${summary.clock}` : ''}
            {summary?.revision ? ` · Geometry rev ${summary.revision}` : ''}
            {summary?.gate_revision ? ` · Gate rev ${summary.gate_revision}` : ''}
            {summary ? ` · Coverage ${summary.valid_coverage_pct}%` : ''}
          </p>
        </div>
        <div className="m98d-actions">
          {!liveActive && artifactKind === 'live' && (
            <>
              {windowChoices.length > 0 && (
                <select
                  aria-label="Passage revision window"
                  value={windowChoice}
                  onChange={event => setWindowChoice(event.target.value)}
                >
                  <option value="follow">Follow frame revision{observationRevision ? ` (rev ${observationRevision}${observationGateRevision ? ` · gate ${observationGateRevision}` : ' · pre-gate'})` : ' (provenance unavailable)'}</option>
                  {windowChoices.map(item => (
                    <option key={item.key} value={item.key}>{item.label}</option>
                  ))}
                </select>
              )}
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: '5px', fontSize: '12px' }}>
                <input
                  type="checkbox"
                  checked={retrospectiveMode || summary?.evaluation_mode === 'retrospective'}
                  disabled={summary?.evaluation_mode === 'retrospective' && !retrospectiveMode}
                  onChange={event => setRetrospectiveMode(event.target.checked)}
                />
                Retrospective full-recording
              </label>
            </>
          )}
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={!seekSupported || summary?.peak_occupancy_media_us == null}
            title={!seekSupported ? 'Verified media timestamps unavailable for seek' : undefined}
            onClick={() => summary?.peak_occupancy_media_us != null && onSeek(summary.peak_occupancy_media_us / 1e6)}
          >
            {summary?.peak_occupancy_time_s != null
              ? `Peak occupancy (${summary.peak_occupancy} @ ${summary.peak_occupancy_time_s.toFixed(1)}s)`
              : 'Peak occupancy'}
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={!seekSupported || !summary?.total_midpoint_passages || summary?.peak_passage_media_us == null}
            title={!seekSupported ? 'Verified media timestamps unavailable for seek' : undefined}
            onClick={() => summary?.peak_passage_media_us != null && onSeek(summary.peak_passage_media_us / 1e6)}
          >
            {summary?.peak_passage_time_s != null && summary.total_midpoint_passages > 0
              ? `Peak passage (${summary.peak_passage_time_s.toFixed(1)}s)`
              : 'Peak passage'}
          </button>
          {historicalFollowUnresolved ? (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled
              title="Authoritative historical geometry provenance is unavailable; select a revision window or retrospective mode to export CSV."
            >
              Export Passage CSV
            </button>
          ) : (
            <a
              className="btn btn-primary btn-sm"
              href={exportHref}
              download={`crowddna-${artifact.kind}-${artifact.id}-passage.csv`}
            >
              Export Passage CSV
            </a>
          )}
        </div>
      </div>

      {error && <div className="callout callout-warning" role="alert">{error}</div>}

      <p className="m98d-notice" role="status">
        Experimental crossing &amp; gate-passage indicators · Image-plane coordinate proxies; valid complete trips require unbroken Entry-to-Exit sequences without inferring unseen journeys.
        {liveActive ? ' Timeline seeking is disabled during active live monitoring.' : summary && !seekSupported ? ' Media-clock seeking is disabled because verified source media timestamps are unavailable.' : ''}
        {summary && (summary.track_history_truncated || summary.series_window_truncated || (summary.track_events_truncated ?? 0) > 0)
          ? ` Retained history bounded (${summary.track_history_limit ?? 'all'} closed tracks · ${summary.series_limit ?? 'all'} series points); lifetime counters remain exact and CSV reflects retained rows.`
          : ''}
      </p>

      {/* 4 Prominent Essential KPI Cards */}
      <div className="metric-grid m98d-kpis">
        <div className="metric-card">
          <div className="m98d-kpi-copy">
            <small>Observed Occupancy</small>
            <strong>{summary ? `${summary.mean_occupancy.toFixed(1)} avg · ${summary.peak_occupancy} peak` : '—'}</strong>
            <em>{summary?.peak_occupancy_time_s != null ? `Peak at ${summary.peak_occupancy_time_s.toFixed(2)} s` : 'No valid observations'}</em>
          </div>
        </div>
        <div className="metric-card">
          <div className="m98d-kpi-copy">
            <small>Midpoint Passages</small>
            <strong>{summary ? summary.total_midpoint_passages : '—'}</strong>
            <em>{summary ? `A → B ${summary.forward_passages} · B → A ${summary.reverse_passages}` : 'Configure lines to count crossings'}</em>
          </div>
        </div>
        <div className="metric-card">
          <div className="m98d-kpi-copy">
            <small>Passage Rate</small>
            <strong>{summary?.passage_rate_per_min != null ? `${summary.passage_rate_per_min.toFixed(1)} / min` : '—'}</strong>
            <em>{summary ? `Over ${summary.observed_duration_s.toFixed(1)} s valid span` : 'Awaiting timeline'}</em>
          </div>
        </div>
        <div className="metric-card">
          <div className="m98d-kpi-copy">
            <small>Complete Trips</small>
            <strong>
              {summary
                ? summary.complete_trip_evidence === 'available'
                  ? `${summary.complete_trips} complete`
                  : 'Unavailable (gates needed)'
                : '—'}
            </strong>
            <em>
              {summary
                ? `${
                    summary.complete_trip_evidence === 'available' &&
                    summary.forward_complete_trips != null &&
                    summary.reverse_complete_trips != null
                      ? `${summary.forward_complete_trips} fwd · ${summary.reverse_complete_trips} rev · `
                      : ''
                  }${summary.partial_trips} partial · ${summary.ambiguous_trips} ambiguous · ${summary.unavailable_trips} unavail · ${directionalBalanceLabel(summary.directional_balance)}`
                : 'Contiguous epochs only'}
            </em>
          </div>
        </div>
      </div>

      {/* Synchronized Timestamp Charts */}
      <div className="m98d-grid">
        <div className="surface-panel m98d-card">
          <div className="m98d-card-head">
            <div>
              <h4>Occupancy &amp; Midpoint Passages</h4>
              <p>
                {activePoint
                  ? activePoint.aggregated
                    ? (activePoint.homogeneous === false || activePoint.mixed_epochs || activePoint.mixed_revisions)
                      ? `Bucket ${(activePoint.bucket_start_s ?? activePoint.seconds).toFixed(2)}–${(activePoint.bucket_end_s ?? activePoint.seconds).toFixed(2)}s (${activePoint.valid_sample_count ?? activePoint.sample_count ?? 0}/${activePoint.sample_count ?? 0} obs): Mixed epochs/revisions bucket (heterogeneous evidence, not continuous)`
                      : `Bucket ${(activePoint.bucket_start_s ?? activePoint.seconds).toFixed(2)}–${(activePoint.bucket_end_s ?? activePoint.seconds).toFixed(2)}s (${activePoint.valid_sample_count ?? activePoint.sample_count ?? 0}/${activePoint.sample_count ?? 0} obs): ${
                        activePoint.valid
                          ? `${(activePoint.mean_occupancy ?? activePoint.occupancy ?? 0).toFixed(1)} avg (${activePoint.peak_occupancy ?? '—'} peak) · ${activePoint.midpoint_passages} crossings in bucket`
                          : 'Invalid / unavailable bucket'
                      }`
                    : `At ${pointTimeSeconds(activePoint).toFixed(2)}s: ${activePoint.valid ? `${activePoint.occupancy} people · ${activePoint.midpoint_passages} crossings` : 'Invalid / unavailable observation'}`
                  : seekSupported
                    ? 'Click timeline to seek footage & 3D scene'
                    : 'Chart seeks unavailable without verified media mapping'}
              </p>
            </div>
          </div>
          {!series.length ? (
            <p className="empty-state">{loading ? 'Evaluating observations…' : 'No timeline observations available.'}</p>
          ) : (
            <svg
              className={seekSupported ? 'm98d-chart' : 'm98d-chart is-static'}
              viewBox={`0 0 ${CHART_W} ${CHART_H}`}
              role="img"
              aria-label="Synchronized occupancy and midpoint passage chart"
              onClick={event => handleChartClick(event.clientX, event.currentTarget)}
            >
              {occupancyChart.gapIntervals.map((gap, i) => (
                <rect
                  key={i}
                  x={Math.min(gap.startX, gap.endX)}
                  y={PAD_Y}
                  width={Math.max(3, Math.abs(gap.endX - gap.startX))}
                  height={CHART_H - PAD_Y * 2}
                  className="m98d-chart-gap"
                />
              ))}
              {series.map((pt, idx) => {
                if (pt.midpoint_passages <= 0) return null;
                const x = occupancyChart.xScale(idx);
                const barH = (pt.midpoint_passages / maxPassage) * (CHART_H - PAD_Y * 2) * 0.65;
                return (
                  <rect
                    key={idx}
                    x={x - 2}
                    y={CHART_H - PAD_Y - barH}
                    width={4}
                    height={barH}
                    className="m98d-chart-bar"
                  />
                );
              })}
              {occupancyChart.paths.map((d, i) => (
                <path key={i} d={d} fill="none" className="m98d-chart-line" />
              ))}
              {playheadX !== null && (
                <line x1={playheadX} y1={PAD_Y} x2={playheadX} y2={CHART_H - PAD_Y} className="m98d-chart-playhead" />
              )}
            </svg>
          )}
          <div className="m98d-chart-legend">
            <span><i className="m98d-swatch line" /> {summary?.series_downsampled ? 'Mean occupancy (bucketed)' : 'Occupancy'}</span>
            <span><i className="m98d-swatch bar" /> {summary?.series_downsampled ? 'Bucket crossings total' : 'Midpoint crossings'}</span>
            <span><i className="m98d-swatch gap" /> Unobserved / gap break</span>
            {summary?.series_downsampled && <span>{summary.total_series_observations} observations aggregated into {series.length} time buckets</span>}
          </div>
        </div>

        <div className="surface-panel m98d-card">
          <div className="m98d-card-head">
            <div>
              <h4>Directional Flow (A → B vs B → A)</h4>
              <p>{summary ? directionalBalanceLabel(summary.directional_balance) : 'Click timeline to jump to crossing events'}</p>
            </div>
          </div>
          {!series.length ? (
            <p className="empty-state">{loading ? 'Loading directional series…' : 'No flow observations.'}</p>
          ) : (
            <svg
              className={seekSupported ? 'm98d-chart' : 'm98d-chart is-static'}
              viewBox={`0 0 ${CHART_W} ${CHART_H}`}
              role="img"
              aria-label="Synchronized directional flow chart"
              onClick={event => handleChartClick(event.clientX, event.currentTarget)}
            >
              <line x1={PAD_X} y1={CHART_H / 2} x2={CHART_W - PAD_X} y2={CHART_H / 2} className="m98d-chart-zero" />
              {series.map((pt, idx) => {
                const x = occupancyChart.xScale(idx);
                const halfH = (CHART_H - PAD_Y * 2) / 2;
                const up = pt.a_to_b > 0 ? (pt.a_to_b / maxFlow) * halfH : 0;
                const down = pt.b_to_a > 0 ? (pt.b_to_a / maxFlow) * halfH : 0;
                return (
                  <g key={idx}>
                    {up > 0 && <rect x={x - 2} y={CHART_H / 2 - up} width={4} height={up} className="m98d-chart-fwd" />}
                    {down > 0 && <rect x={x - 2} y={CHART_H / 2} width={4} height={down} className="m98d-chart-rev" />}
                  </g>
                );
              })}
              {playheadX !== null && (
                <line x1={playheadX} y1={PAD_Y} x2={playheadX} y2={CHART_H - PAD_Y} className="m98d-chart-playhead" />
              )}
            </svg>
          )}
          <div className="m98d-chart-legend">
            <span><i className="m98d-swatch fwd" /> A → B ({summary?.forward_passages ?? 0})</span>
            <span><i className="m98d-swatch rev" /> B → A ({summary?.reverse_passages ?? 0})</span>
            {Boolean(incidents?.length) && <span>{incidents?.length} operational incidents</span>}
          </div>
        </div>
      </div>

      {/* Collapsible Gate Role Configurator & Compact Zone/Line Summary */}
      <details className="surface-panel m98d-card m98d-gates-disclosure">
        <summary>
          <strong>Configure Entry / Midpoint / Exit Gates &amp; View Shape Measurements</strong>
          <span>
            {summary?.revision
              ? `Geometry rev ${summary.revision}${summary.gate_revision ? ` · Gate rev ${summary.gate_revision}` : ' · Unconfigured'} (${activeRevisionShapes.length} shapes)`
              : 'No saved geometry revision'}
          </span>
        </summary>
        <div className="m98d-grid m98d-disclosure-body">
          <div className="m98d-card-sub">
            <div className="m98d-card-head">
              <div>
                <h4>Entry / Midpoint / Exit Gates</h4>
                <p>Appends immutable gate configurations bound to geometry revisions.</p>
              </div>
              {canEdit && revision && lineShapes.length >= 2 && (evaluatedRevision == null || evaluatedRevision === revision) && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={savingGates}
                  onClick={() => {
                    const preset = autoAssignOrderedLineGates(activeRevisionShapes);
                    setDraftGates({ revision, gate_revision: draftGates.gate_revision, ...preset });
                    void persistGates(preset);
                  }}
                >
                  Auto-assign lines
                </button>
              )}
            </div>
            {!activeRevisionShapes.length ? (
              <p className="empty-state">Draw counting lines or zones in Geometry above to enable gate roles and trip tracking.</p>
            ) : (
              <div className="m98d-gates-list">
                {activeRevisionShapes.map(shape => {
                  const role = shapeRoleFor(shape.id, draftGates);
                  return (
                    <div className="m98d-gate-row" key={shape.id}>
                      <div>
                        <strong>{shape.name}</strong>
                        <small>{shape.kind === 'line' ? 'Counting line' : `Zone${shape.restricted ? ' · Restricted' : ''}`}</small>
                      </div>
                      <select
                        aria-label={`Gate role for ${shape.name}`}
                        value={role}
                        disabled={!canEdit || !revision || savingGates || (evaluatedRevision != null && evaluatedRevision !== revision)}
                        onChange={event => {
                          const nextRole = event.target.value as PassageGateRole | '';
                          const updated = assignShapeGateRole(draftGates, shape.id, nextRole);
                          setDraftGates({ revision: revision ?? null, gate_revision: draftGates.gate_revision, ...updated });
                        }}
                      >
                        <option value="">Unassigned</option>
                        <option value="entry">Entry gate</option>
                        <option value="midpoint">Midpoint gate</option>
                        <option value="exit">Exit gate</option>
                      </select>
                    </div>
                  );
                })}
                {canEdit && revision && (
                  <div className="m98d-gate-actions">
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      disabled={!dirtyGates || savingGates}
                      onClick={() => void persistGates()}
                    >
                      {savingGates ? 'Saving gates…' : 'Save gate roles'}
                    </button>
                    {gateStatus && <span className="m98d-status" role="status">{gateStatus}</span>}
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="m98d-card-sub">
            <div className="m98d-card-head">
              <div>
                <h4>Zone &amp; Line Measurements</h4>
                <p>Authoritative server totals for active geometry revision.</p>
              </div>
            </div>
            {!report?.zones.length && !report?.lines.length ? (
              <p className="empty-state">No zones or lines configured for this revision.</p>
            ) : (
              <div className="m98d-shape-metrics">
                {report?.zones.map(zone => (
                  <div className="m98d-shape-chip" key={zone.id}>
                    <strong>{zone.name}{zone.role ? ` (${zone.role})` : ''}</strong>
                    <span>Peak {zone.peak_occupancy} · {zone.entries} entries / {zone.exits} exits · {zone.person_seconds.toFixed(1)} person-s</span>
                  </div>
                ))}
                {report?.lines.map(line => (
                  <div className="m98d-shape-chip" key={line.id}>
                    <strong>{line.name}{line.role ? ` (${line.role})` : ''}</strong>
                    <span>{line.total} total · A → B {line.forward} · B → A {line.reverse}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </details>

      {/* Track Inspector & Server-Filtered Paginated Explorer */}
      <div className="surface-panel m98d-card">
        <div className="m98d-card-head">
          <div>
            <h4>Track Journeys &amp; Passage Explorer</h4>
            <p>Click a row to select that composite epoch/track segment across footage and 3D scene.</p>
          </div>
          <div className="m98d-filters" aria-label="Filter passage tracks">
            <select
              aria-label="Filter by trip status"
              value={filters.tripStatus ?? ''}
              onChange={event => setFilters(prev => ({ ...prev, tripStatus: event.target.value as PassageFilters['tripStatus'], offset: 0 }))}
            >
              <option value="">All trips</option>
              <option value="complete">Complete only</option>
              <option value="partial">Partial only</option>
              <option value="ambiguous">Ambiguous only</option>
              <option value="unavailable">Unavailable only</option>
            </select>
            <select
              aria-label="Filter by direction"
              value={filters.direction ?? ''}
              onChange={event => setFilters(prev => ({ ...prev, direction: event.target.value as PassageFilters['direction'], offset: 0 }))}
            >
              <option value="">All directions</option>
              <option value="A → B">A → B</option>
              <option value="B → A">B → A</option>
              <option value="mixed">Mixed</option>
              <option value="none">No crossing</option>
            </select>
            <select
              aria-label="Filter by zone"
              value={filters.zoneId ?? ''}
              onChange={event => setFilters(prev => ({ ...prev, zoneId: event.target.value, offset: 0 }))}
            >
              <option value="">All zones</option>
              {report?.zones.map(zone => (
                <option key={zone.id} value={zone.id}>{zone.name}</option>
              ))}
            </select>
            <input
              aria-label="Filter track ID"
              type="search"
              placeholder="Track #"
              value={trackInput}
              onChange={event => setTrackInput(event.target.value)}
            />
          </div>
        </div>

        {selectedTrackRecord && (
          <div className="m98d-track-detail" data-testid="selected-track-passage-detail">
            <div>
              <strong>
                Inspecting Track #{selectedTrackRecord.track_id} (Epoch {selectedTrackRecord.epoch}, seg {selectedTrackRecord.segment_index + 1})
              </strong>
              <span className={`m98d-pill ${selectedTrackRecord.trip_status}`}>{selectedTrackRecord.trip_status}</span>
              <span> · Direction: {selectedTrackRecord.direction}</span>
              <span> · Window: {selectedTrackRecord.first_time_s.toFixed(2)}s – {selectedTrackRecord.last_time_s.toFixed(2)}s ({selectedTrackRecord.duration_s.toFixed(2)}s)</span>
              {selectedTrackRecord.gates_crossed.length > 0 && (
                <span> · Gates: {selectedTrackRecord.gates_crossed.join(' → ')}</span>
              )}
              {selectedTrackRecord.zones_visited.length > 0 && (
                <span> · Zones: {selectedTrackRecord.zones_visited.join(', ')}</span>
              )}
              {selectedTrackRecord.gap_interrupted && (
                <span className="m98d-pill gap">Gap / epoch break</span>
              )}
            </div>
            <div className="m98d-detail-actions">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={!seekSupported || selectedTrackRecord.first_media_us == null}
                title={!seekSupported || selectedTrackRecord.first_media_us == null ? 'Verified media timestamp unavailable' : undefined}
                onClick={() => selectedTrackRecord.first_media_us != null && onSeek(selectedTrackRecord.first_media_us / 1e6)}
              >
                Seek to start
              </button>
              <button type="button" className="btn btn-secondary btn-sm" onClick={() => onSelectTrack(null)}>
                Clear selection
              </button>
            </div>
          </div>
        )}

        {!report?.tracks.length ? (
          <p className="empty-state">{loading ? 'Loading track passages…' : 'No tracks match the active filters.'}</p>
        ) : (
          <div className="m98d-table-wrap">
            <table className="m98d-table">
              <thead>
                <tr>
                  <th>Identity</th>
                  <th>Trip</th>
                  <th>Direction</th>
                  <th>Entry</th>
                  <th>Midpoint</th>
                  <th>Exit</th>
                  <th>Duration</th>
                  <th>Zones</th>
                </tr>
              </thead>
              <tbody>
                {report.tracks.map(row => {
                  const active = Boolean(
                    selectedTrack &&
                    row.track_id === selectedTrack.track_id &&
                    (selectedTrack.epoch === undefined || row.epoch === selectedTrack.epoch) &&
                    (selectedTrack.segment_index === undefined || row.segment_index === selectedTrack.segment_index),
                  );
                  return (
                    <tr
                      key={row.trip_id ?? `${row.epoch}-${row.track_id}-${row.segment_index}`}
                      className={active ? 'is-selected' : undefined}
                      onClick={() => onSelectTrack({ track_id: row.track_id, epoch: row.epoch, segment_index: row.segment_index })}
                    >
                      <td>
                        <strong>#{row.track_id}</strong>
                        <small> ep {row.epoch}{row.segment_index > 0 ? ` · seg ${row.segment_index + 1}` : ''}</small>
                        {row.gap_interrupted && <span className="m98d-pill gap">gap</span>}
                      </td>
                      <td>
                        <span className={`m98d-pill ${row.trip_status}`}>
                          {row.trip_status}
                          {row.trip_status === 'complete' && row.trip_direction
                            ? ` (${row.trip_direction === 'forward' ? 'fwd' : 'rev'})`
                            : ''}
                        </span>
                      </td>
                      <td>{row.direction}</td>
                      <td>{row.entry_time_s != null ? `${row.entry_time_s.toFixed(2)}s` : '—'}</td>
                      <td>{row.midpoint_time_s != null ? `${row.midpoint_time_s.toFixed(2)}s` : '—'}</td>
                      <td>{row.exit_time_s != null ? `${row.exit_time_s.toFixed(2)}s` : '—'}</td>
                      <td>{row.duration_s.toFixed(2)}s ({row.observed_samples})</td>
                      <td>{row.zones_visited.join(', ') || '—'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <div className="m98d-pager">
              <span className="m98d-table-note">
                Showing {currentOffset + 1}–{pageEnd} of {totalMatching} matching ({totalTracks} total segments). CSV exports all matching rows.
              </span>
              {totalMatching > PAGE_SIZE && (
                <div className="m98d-detail-actions">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={currentOffset <= 0 || loading}
                    onClick={() => setFilters(prev => ({ ...prev, offset: Math.max(0, currentOffset - PAGE_SIZE) }))}
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={!report.truncated || loading}
                    onClick={() => setFilters(prev => ({ ...prev, offset: currentOffset + PAGE_SIZE }))}
                  >
                    Next
                  </button>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
