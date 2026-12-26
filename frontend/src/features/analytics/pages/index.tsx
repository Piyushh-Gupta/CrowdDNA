import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { apiClient } from '../../../api/client';
import type { CombinedDiagnosticReport, JobResponse, TimelineEntryDTO } from '../../../api/types';
import { MetricCard } from '../../../components/ui/MetricCard';
import { StatusBadge } from '../../../components/ui/StatusBadge';
import { RiskTimeline } from '../../dashboard/components/RiskTimeline';
import { CrowdIntelligenceCard } from '../../dashboard/components/CrowdIntelligenceCard';
import { loadLiveSessions, sessionPath, type LiveSnapshot, type Measurement } from '../../live/api';
import { IntelligentResultsWorkspace } from '../../results/components/IntelligentResultsWorkspace';
import { LiveRecordingList } from '../../live/components/LiveRecordingList';
import { CrossCameraCoveragePanel } from '../../crossCamera/components/CrossCameraCoveragePanel';
import { PredictiveAnalyticsPanel } from '../../predictive/components/PredictiveAnalyticsPanel';

type WindowPreset = 'all' | 'first_half' | 'second_half' | 'peak';
type AnalyticsViewMode = 'single' | 'cross-camera' | 'predictive';

export function AnalyticsPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const urlJobId = searchParams.get('job_id') || '';
  const urlSessionId = searchParams.get('session') || '';
  const urlView = searchParams.get('view');

  const [viewMode, setViewMode] = useState<AnalyticsViewMode>(() => {
    if (urlView === 'predictive' && !urlJobId && !urlSessionId) return 'predictive';
    if (urlView === 'cross-camera' && !urlJobId && !urlSessionId) return 'cross-camera';
    return 'single';
  });
  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [selectedJob, setSelectedJob] = useState<JobResponse | null>(null);
  const [liveRecordings, setLiveRecordings] = useState<LiveSnapshot[]>([]);
  const [selectedLive, setSelectedLive] = useState<LiveSnapshot | null>(null);
  const [liveTimeline, setLiveTimeline] = useState<TimelineEntryDTO[]>([]);
  const [liveReport, setLiveReport] = useState<CombinedDiagnosticReport | null>(null);
  const [windowPreset, setWindowPreset] = useState<WindowPreset>('all');
  const [activeFrameIndex, setActiveFrameIndex] = useState(0);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (urlView === 'predictive') {
      setViewMode('predictive');
    } else if (urlView === 'cross-camera') {
      setViewMode('cross-camera');
    } else if (urlJobId || urlSessionId) {
      setViewMode('single');
    }
  }, [urlJobId, urlSessionId, urlView]);

  const handleSelectViewMode = (nextMode: AnalyticsViewMode) => {
    setViewMode(nextMode);
    const updated = new URLSearchParams(searchParams);
    if (nextMode === 'cross-camera' || nextMode === 'predictive') {
      updated.set('view', nextMode);
      updated.delete('job_id');
      updated.delete('session');
    } else {
      updated.delete('view');
    }
    setSearchParams(updated);
  };

  const prevLiveTargetRef = useRef<string>('');

  useEffect(() => {
    if (viewMode !== 'single') return;
    const controller = new AbortController();
    loadLiveSessions(controller.signal)
      .then((sessions) => {
        if (!controller.signal.aborted) setLiveRecordings(sessions);
      })
      .catch(() => {});
    return () => controller.abort();
  }, [viewMode]);

  const readyLiveRecordings = useMemo(
    () => liveRecordings.filter((s) => Boolean(s?.recording?.exports_ready)),
    [liveRecordings],
  );

  useEffect(() => {
    if (viewMode !== 'single') return;
    const controller = new AbortController();
    const loadAnalytics = async () => {
      setLoading(true);
      setError(null);
      setSelectedJob(null);
      setActiveFrameIndex(0);
      setWindowPreset('all');
      setReviewOpen(false);
      try {
        const list = await apiClient.listJobs(controller.signal);
        if (controller.signal.aborted) return;
        const completed = list.filter((j) => j.status === 'completed');
        setJobs(completed);

        if (urlSessionId) {
          setSelectedJob(null);
          return;
        }

        const initialJob =
          (urlJobId && completed.find((j) => j.job_id === urlJobId)) ||
          completed[0] ||
          null;

        if (initialJob?.result?.timeline?.length) {
          setSelectedJob(initialJob);
          setActiveFrameIndex(0);
        } else if (initialJob) {
          const full = await apiClient.getJob(initialJob.job_id, controller.signal);
          if (controller.signal.aborted) return;
          setSelectedJob(full);
          setActiveFrameIndex(0);
        } else {
          setSelectedJob(null);
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          setSelectedJob(null);
          setActiveFrameIndex(0);
          setError(err instanceof Error ? err.message : 'Unable to fetch analytics from backend.');
        }
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    };
    void loadAnalytics();
    return () => controller.abort();
  }, [urlJobId, urlSessionId, viewMode]);

  useEffect(() => {
    if (viewMode !== 'single') return;
    const targetSessionId =
      urlSessionId || (!urlJobId && !selectedJob && readyLiveRecordings.length > 0 ? readyLiveRecordings[0].id : '');
    if (prevLiveTargetRef.current !== targetSessionId) {
      prevLiveTargetRef.current = targetSessionId;
      setLiveTimeline([]);
      setLiveReport(null);
      if (targetSessionId) {
        setActiveFrameIndex(0);
        setWindowPreset('all');
        setReviewOpen(false);
      }
    }
    if (!targetSessionId) {
      setSelectedLive(null);
      setLiveTimeline([]);
      setLiveReport(null);
      return;
    }
    const match = readyLiveRecordings.find((s) => s.id === targetSessionId) ?? null;
    setSelectedLive(match);
    const controller = new AbortController();
    apiClient
      .get<{ observations: Measurement[] }>(sessionPath(targetSessionId) + '/chart', controller.signal)
      .then((data) => {
        if (controller.signal.aborted) return;
        const rows: TimelineEntryDTO[] = (data.observations || []).map((obs, idx) => ({
          frame_index: obs.observation ?? idx,
          source_frame_index: obs.observation ?? idx,
          timestamp_s: obs.source_timestamp_s ?? obs.timestamp_s ?? idx,
          pedestrian_count: obs.active_tracks ?? obs.estimated_count ?? 0,
          active_tracks: obs.active_tracks ?? undefined,
          density_assisted_count: obs.estimated_count ?? undefined,
          density_map_count: obs.density_map_count ?? undefined,
          flow_order_param: obs.window?.mean_flow_order_param ?? undefined,
          indicators: obs.indicators ?? [],
          predictions: [],
          status: obs.fresh ? 'AVAILABLE' : 'INSUFFICIENT_DATA',
        }));
        setLiveTimeline(rows);
        setActiveFrameIndex(0);
      })
      .catch(() => {
        if (!controller.signal.aborted) setLiveTimeline([]);
      });
    apiClient
      .get<CombinedDiagnosticReport>(sessionPath(targetSessionId) + '/report', controller.signal)
      .then((reportData) => {
        if (!controller.signal.aborted) setLiveReport(reportData);
      })
      .catch(() => {
        if (!controller.signal.aborted) setLiveReport(null);
      });
    return () => controller.abort();
  }, [urlSessionId, urlJobId, selectedJob, readyLiveRecordings, viewMode]);

  const rawTimeline: TimelineEntryDTO[] = useMemo(
    () => (selectedLive && urlSessionId ? liveTimeline : selectedJob ? selectedJob.result?.timeline ?? [] : liveTimeline),
    [selectedJob, selectedLive, urlSessionId, liveTimeline],
  );

  const timeline: TimelineEntryDTO[] = useMemo(() => {
    if (rawTimeline.length <= 2 || windowPreset === 'all') return rawTimeline;
    const mid = Math.floor(rawTimeline.length / 2);
    if (windowPreset === 'first_half') return rawTimeline.slice(0, mid);
    if (windowPreset === 'second_half') return rawTimeline.slice(mid);
    let peakIdx = 0;
    let peakVal = -1;
    rawTimeline.forEach((e, idx) => {
      const val = e.density_assisted_count ?? e.active_tracks ?? e.pedestrian_count ?? 0;
      if (val > peakVal) {
        peakVal = val;
        peakIdx = idx;
      }
    });
    const halfSpan = Math.max(4, Math.floor(rawTimeline.length * 0.2));
    return rawTimeline.slice(Math.max(0, peakIdx - halfSpan), Math.min(rawTimeline.length, peakIdx + halfSpan + 1));
  }, [rawTimeline, windowPreset]);

  const meta = selectedJob?.result?.metadata;
  const safeFps = meta?.fps && meta.fps > 0 ? meta.fps : selectedLive?.metadata.source_fps || 25;
  const activeFrameEntry = timeline[Math.min(activeFrameIndex, Math.max(0, timeline.length - 1))] ?? null;
  const showingLive = Boolean((urlSessionId || !selectedJob) && selectedLive);

  const summaryStats = useMemo(() => {
    if (timeline.length === 0) {
      return {
        peakCount: 0,
        meanCount: 0,
        peakStagnationPct: 0,
        meanOrderParam: 0,
        hasDensityMap: false,
        methodCounts: {} as Record<string, number>,
        riskCounts: { Safe: 0, Congesting: 0, Critical: 0 } as Record<string, number>,
        indicatorSummary: {} as Record<string, { valid: number; insufficient: number; alert: number }>,
      };
    }

    let peakCount = 0;
    let sumCount = 0;
    let peakRawDet = 0;
    let peakActiveTracks = 0;
    let peakStag = 0;
    let sumOrder = 0;
    let orderCount = 0;
    let hasDensityMap = false;
    let hasActiveTracks = false;
    const methodCounts: Record<string, number> = {};
    const riskCounts: Record<string, number> = { Safe: 0, Congesting: 0, Critical: 0 };
    const indicatorSummary: Record<string, { valid: number; insufficient: number; alert: number }> = {};

    timeline.forEach((entry) => {
      (entry.indicators || []).forEach((ind) => {
        if (!indicatorSummary[ind.indicator_id]) {
          indicatorSummary[ind.indicator_id] = { valid: 0, insufficient: 0, alert: 0 };
        }
        if (
          ind.state === 'INSUFFICIENT_DATA' ||
          ind.state === 'CALIBRATION_REQUIRED' ||
          ind.state === 'UNAVAILABLE'
        ) {
          indicatorSummary[ind.indicator_id].insufficient += 1;
        } else {
          indicatorSummary[ind.indicator_id].valid += 1;
          if (ind.state === 'ELEVATED' || ind.state === 'HIGH' || ind.state === 'CRITICAL') {
            indicatorSummary[ind.indicator_id].alert += 1;
          }
        }
      });
      const cnt = entry.density_assisted_count ?? entry.active_tracks ?? entry.pedestrian_count ?? 0;
      peakCount = Math.max(peakCount, cnt);
      sumCount += cnt;

      if (typeof entry.pedestrian_count === 'number') {
        peakRawDet = Math.max(peakRawDet, entry.pedestrian_count);
      }
      if (typeof entry.active_tracks === 'number') {
        hasActiveTracks = true;
        peakActiveTracks = Math.max(peakActiveTracks, entry.active_tracks);
      }

      const stag = (entry.stagnant_ratio ?? 0) * 100;
      peakStag = Math.max(peakStag, stag);

      if (typeof entry.flow_order_param === 'number') {
        sumOrder += entry.flow_order_param;
        orderCount += 1;
      }

      if (typeof entry.density_map_count === 'number' || typeof entry.density_assisted_count === 'number') {
        hasDensityMap = true;
      }

      const method = entry.estimation_method || 'DISCRETE_TRACK';
      methodCounts[method] = (methodCounts[method] || 0) + 1;

      const primaryPred = entry.predictions?.[0];
      const label =
        entry.status === 'CALIBRATION_REQUIRED' ||
        primaryPred?.status === 'CALIBRATION_REQUIRED' ||
        primaryPred?.label === 'CALIBRATION_REQUIRED'
          ? 'CALIBRATION_REQUIRED'
          : primaryPred?.label || entry.status || 'UNAVAILABLE';
      riskCounts[label] = (riskCounts[label] || 0) + 1;
    });

    return {
      peakCount,
      meanCount: sumCount / timeline.length,
      peakRawDet,
      peakActiveTracks,
      peakStagnationPct: peakStag,
      meanOrderParam: orderCount > 0 ? sumOrder / orderCount : 0,
      hasDensityMap,
      hasActiveTracks,
      methodCounts,
      riskCounts,
      indicatorSummary,
    };
  }, [timeline]);

  // SVG Series Builder separating Raw Detections, Active Tracks, and CSRNet/Hybrid Headcount
  const chartGeometry = useMemo(() => {
    if (timeline.length === 0) return null;
    const w = 720;
    const h = 210;
    const padX = 40;
    const padY = 20;
    const innerW = w - padX * 2;
    const innerH = h - padY * 2;

    const maxVal = timeline.reduce(
      (max, t) =>
        Math.max(
          max,
          t.pedestrian_count ?? 0,
          t.active_tracks ?? 0,
          t.density_assisted_count ?? 0,
          t.density_map_count ?? 0,
        ),
      1,
    );

    const toPoint = (idx: number, val: number) => {
      const x =
        timeline.length === 1
          ? padX + innerW / 2
          : padX + (idx / (timeline.length - 1)) * innerW;
      const y = padY + innerH - (val / maxVal) * innerH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    };

    const rawDetPts = timeline.map((t, i) => toPoint(i, t.pedestrian_count ?? 0)).join(' ');
    const activeTrackPts = summaryStats.hasActiveTracks
      ? timeline.map((t, i) => toPoint(i, t.active_tracks ?? t.pedestrian_count ?? 0)).join(' ')
      : null;
    const csrnetPts = summaryStats.hasDensityMap
      ? timeline
          .map((t, i) => toPoint(i, t.density_map_count ?? t.density_assisted_count ?? t.active_tracks ?? 0))
          .join(' ')
      : null;

    return { w, h, padX, padY, innerW, innerH, maxVal, rawDetPts, activeTrackPts, csrnetPts };
  }, [timeline, summaryStats.hasDensityMap, summaryStats.hasActiveTracks]);

  return (
    <div
      style={{ display: 'flex', flexDirection: 'column', gap: '18px', minWidth: 0, width: '100%', maxWidth: '100%' }}
      data-testid="analytics-page"
    >
      <div className="section-intro">
        <div>
          <span className="tag">Historical intelligence</span>
          <h2>Occupancy analytics</h2>
          <p>
            {viewMode === 'cross-camera'
              ? 'Compare temporal availability, frame freshness, and per-camera bounds across authorized cameras.'
              : viewMode === 'predictive'
                ? 'Explore short-horizon statistical occupancy extrapolation, baseline anomalies, and MOT20/PETS2009 benchmarks.'
                : 'Inspect trends and measurements from completed sessions.'}
          </p>
        </div>
        <div className="segmented-group" role="group" aria-label="Analytics view mode">
          <button
            type="button"
            className={`segmented-btn ${viewMode === 'single' ? 'active' : ''}`}
            aria-pressed={viewMode === 'single'}
            onClick={() => handleSelectViewMode('single')}
          >
            Single-session deep dive
          </button>
          <button
            type="button"
            className={`segmented-btn ${viewMode === 'cross-camera' ? 'active' : ''}`}
            aria-pressed={viewMode === 'cross-camera'}
            onClick={() => handleSelectViewMode('cross-camera')}
          >
            Cross-camera coverage &amp; comparison
          </button>
          <button
            type="button"
            className={`segmented-btn ${viewMode === 'predictive' ? 'active' : ''}`}
            aria-pressed={viewMode === 'predictive'}
            onClick={() => handleSelectViewMode('predictive')}
          >
            Predictive &amp; anomalies
          </button>
        </div>
      </div>

      {viewMode === 'cross-camera' ? (
        <CrossCameraCoveragePanel />
      ) : viewMode === 'predictive' ? (
        <PredictiveAnalyticsPanel initialJobId={urlJobId} initialSessionId={urlSessionId} />
      ) : (
        <>
          <section className="panel analytics-toolbar" aria-label="Analytics filters">
        <div className="segmented-group" role="group" aria-label="Time window preset">
                  {(
                    [
                      ['all', 'All'],
                      ['first_half', 'First half'],
                      ['second_half', 'Second half'],
                      ['peak', 'Peak window'],
                    ] as const
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      disabled={!rawTimeline.length}
                      className={`segmented-btn ${windowPreset === key ? 'active' : ''}`}
                      onClick={() => {
                        setWindowPreset(key);
                        setActiveFrameIndex(0);
                      }}
                    >
                      {label}
                    </button>
                  ))}
                </div>
        <div className="analytics-controls">
              <select
                className="select"
                disabled={!jobs.length && !readyLiveRecordings.length}
                aria-label="Select completed session for analytics"
                value={showingLive && selectedLive ? `live:${selectedLive.id}` : selectedJob?.job_id || ''}
                onChange={(e) => {
                  const val = e.target.value;
                  setWindowPreset('all');
                  if (val.startsWith('live:')) {
                    setSearchParams({ session: val.slice(5) });
                  } else {
                    setSearchParams({ job_id: val });
                  }
                }}
                style={{ minWidth: '240px' }}
              >
                {!jobs.length && !readyLiveRecordings.length && <option value="">No completed sessions</option>}
                {jobs.length > 0 && (
                  <optgroup label="Video analysis jobs">
                    {jobs.map((j) => (
                      <option key={j.job_id} value={j.job_id}>
                        {j.source_filename || j.job_id.slice(0, 8)} · {new Date(j.created_at).toLocaleDateString()}
                      </option>
                    ))}
                  </optgroup>
                )}
                {readyLiveRecordings.length > 0 && (
                  <optgroup label="Live recordings">
                    {readyLiveRecordings.map((s) => (
                      <option key={s.id} value={`live:${s.id}`}>
                        {s?.source?.id ?? s.id.slice(0, 8)} · {s.id.slice(0, 8)}
                      </option>
                    ))}
                  </optgroup>
                )}
              </select>
            <Link to="/monitoring" className="btn btn-primary btn-sm">
              New analysis
            </Link>
        </div>
      </section>

      {error && (
        <div className="callout callout-critical">
          <strong>Unable to load analytics:</strong> {error}
        </div>
      )}

      {loading && !selectedJob && !selectedLive ? (
        <section className="panel">
          <div className="empty-state">
            <strong>Loading completed sessions…</strong>
          </div>
        </section>
      ) : !selectedJob && !selectedLive ? (
        <div className="analytics-grid" data-testid="analytics-empty-state">
          <section className="panel analytics-chart-panel">
            <h2>Occupancy over time</h2>
            <div className="empty-state">
              <strong>No Completed Sessions Available</strong>
              <p>Analyze a video or save a live recording to view occupancy trends.</p>
            </div>
          </section>
          <aside className="panel analytics-summary"><h2>Selected window</h2>
            <dl><dt>Analyzed observations</dt><dd>—</dd><dt>Estimated mean count</dt><dd>—</dd>
              <dt>Estimated peak count</dt><dd>—</dd></dl>
          </aside>
        </div>
      ) : (
        <>
          <div className="analytics-grid">
          {/* Primary SVG Headcount Comparison Chart + Window Filter */}
          <div className="card analytics-chart-panel">
            <div className="card-header">
              <div>
                <h2 className="card-title">Occupancy over time</h2>
                <div className="card-subtitle">
                  Comparing raw detections, persistent active tracks across {timeline.length} displayed samples
                  {summaryStats.hasDensityMap ? ', and CSRNet density estimates' : ''}.
                </div>
              </div>
              <div style={{ display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' }}>
                <StatusBadge
                  status={
                    showingLive
                      ? selectedLive?.metadata.calibration === 'MODE_B'
                        ? 'Physical'
                        : 'Image space'
                      : selectedJob?.result?.calibration?.is_calibrated
                        ? 'Physical'
                        : 'Image space'
                  }
                />
                {selectedJob && (
                  <Link to={`/monitoring?job_id=${selectedJob.job_id}`} className="btn btn-secondary btn-sm">
                    Open Video Workspace
                  </Link>
                )}
                {showingLive && selectedLive && (
                  <Link to={`/reports?session=${selectedLive.id}`} className="btn btn-secondary btn-sm">
                    Open Report
                  </Link>
                )}
              </div>
            </div>

            {chartGeometry && (
              <div style={{ width: '100%', overflowX: 'auto' }}>
                <svg
                  viewBox={`0 0 ${chartGeometry.w} ${chartGeometry.h}`}
                  style={{ width: '100%', minWidth: '480px', height: '340px', display: 'block' }}
                  role="img"
                  aria-label="Pedestrian headcount curve over sampled frames"
                >
                  {/* Gridlines */}
                  {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                    const y = chartGeometry.padY + (1 - frac) * chartGeometry.innerH;
                    const labelVal = Math.round(frac * chartGeometry.maxVal);
                    return (
                      <g key={frac}>
                        <line
                          x1={chartGeometry.padX}
                          y1={y}
                          x2={chartGeometry.w - chartGeometry.padX}
                          y2={y}
                          stroke="var(--color-border-subtle)"
                          strokeDasharray="3 3"
                        />
                        <text
                          x={chartGeometry.padX - 8}
                          y={y + 4}
                          textAnchor="end"
                          fontSize="10"
                          fill="var(--color-ink-muted)"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {labelVal}
                        </text>
                      </g>
                    );
                  })}

                  <polyline
                    fill="none"
                    stroke="var(--primary)"
                    strokeWidth="2.5"
                    strokeLinejoin="round"
                    points={chartGeometry.rawDetPts}
                  />
                  {chartGeometry.activeTrackPts && (
                    <polyline
                      fill="none"
                      stroke="#10B981"
                      strokeWidth="2"
                      strokeLinejoin="round"
                      points={chartGeometry.activeTrackPts}
                    />
                  )}
                  {chartGeometry.csrnetPts && (
                    <polyline
                      fill="none"
                      stroke="#2563EB"
                      strokeWidth="2"
                      strokeDasharray="5 3"
                      strokeLinejoin="round"
                      points={chartGeometry.csrnetPts}
                    />
                  )}
                </svg>

                <div style={{ display: 'flex', gap: '16px', flexWrap: 'wrap', marginTop: '8px', fontSize: '12px' }}>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                    <span style={{ width: '14px', height: '3px', background: 'var(--primary)', display: 'inline-block' }} />
                    Raw YOLO Detections (pedestrian_count)
                  </span>
                  {chartGeometry.activeTrackPts && (
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                      <span style={{ width: '14px', height: '3px', background: '#10B981', display: 'inline-block' }} />
                      Active Persistent Tracks (active_tracks)
                    </span>
                  )}
                  {chartGeometry.csrnetPts && (
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                      <span style={{ width: '14px', height: '3px', background: '#2563EB', display: 'inline-block' }} />
                      CSRNet Density Integral / Final Mode Estimate
                    </span>
                  )}
                </div>
              </div>
            )}
          </div>

            <aside className="panel analytics-summary">
              <h2>Selected window</h2>
              <dl>
                <dt>Analyzed observations</dt><dd>{timeline.length}</dd>
                <dt>Estimated mean count</dt><dd>{summaryStats.meanCount.toFixed(1)}</dd>
                <dt>Estimated peak count</dt><dd>{summaryStats.peakCount}</dd>
              </dl>
              {(selectedJob || selectedLive) && <Link className="btn btn-secondary btn-sm" to={showingLive && selectedLive ?
                `/reports?session=${selectedLive.id}` : `/reports?job_id=${selectedJob?.job_id}`}>Reports and downloads</Link>}
            </aside>
          </div>

          {/* Reusing existing interactive RiskTimeline for frame scrub inspection */}
          <RiskTimeline
            timeline={timeline}
            fps={safeFps}
            activeFrameIndex={activeFrameIndex}
            onSelectFrame={setActiveFrameIndex}
          />

          {selectedJob && <details className="m96-disclosure analytics-review" onToggle={event => setReviewOpen(event.currentTarget.open)}>
            <summary>Detailed analysis and scientific evidence</summary>
            {reviewOpen && <IntelligentResultsWorkspace job={selectedJob} activeFrameIndex={activeFrameIndex}
              onSelectFrame={setActiveFrameIndex} showExports={false} />}
          </details>}
          <details className="m96-disclosure">
            <summary>Scientific diagnostics</summary>
          <div className="grid-4">
            <MetricCard
              label="Peak Estimated Count"
              value={summaryStats.peakCount}
              unit="peds"
              subtext={`Mean: ${summaryStats.meanCount.toFixed(1)} · Active tracks: ${summaryStats.peakActiveTracks} · Detections: ${summaryStats.peakRawDet}`}
            />
            <MetricCard
              label="Sampled Observations"
              value={timeline.length}
              unit="frames"
              subtext={
                meta
                  ? `${meta.duration_seconds.toFixed(1)}s @ ${meta.fps.toFixed(1)} FPS (step ${meta.sample_rate})`
                  : `${rawTimeline.length} total recorded points`
              }
            />
            <MetricCard
              label="Directional Alignment"
              value={summaryStats.meanOrderParam.toFixed(2)}
              trendText={summaryStats.meanOrderParam >= 0.7 ? 'Coherent flow' : 'Mixed directions'}
              trendType={summaryStats.meanOrderParam >= 0.7 ? 'positive' : 'warning'}
              subtext="Mean normalized velocity vector coherence (0–1)"
            />
            <MetricCard
              label="Peak Low-Movement Share"
              value={summaryStats.peakStagnationPct.toFixed(1)}
              unit="%"
              trendText={summaryStats.peakStagnationPct > 30 ? 'Slowdown noted' : 'Steady movement'}
              trendType={summaryStats.peakStagnationPct > 30 ? 'warning' : 'positive'}
              subtext="Share of tracked pedestrians moving slowly"
            />
          </div>

          {liveReport && showingLive && (
            <div className="callout callout-info">
              <strong>Live recording summary:</strong> {liveReport.executive_summary}
            </div>
          )}

          </details>

          <details className="m96-disclosure">
            <summary>
              <span>Scientific &amp; experimental indicator breakdown</span>
              <span className="badge badge-neutral">Advanced diagnostics</span>
            </summary>
            <p style={{ fontSize: '13px', marginBottom: '12px' }}>
              All curves reflect persisted CrowdDNA pipeline outputs. Derived crowd indicators and macro state classifications remain unvalidated experimental heuristics (PENDING_INDEPENDENT_HUMAN_ANNOTATIONS) and stay in image space unless surveyed ground-plane calibration is active.
            </p>
            <div className="grid-2">
              <div className="card">
                <div className="card-header">
                  <h2 className="card-title">Estimation &amp; State Breakdown</h2>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
                  <div>
                    <div className="caption" style={{ fontWeight: 700, marginBottom: '6px' }}>
                      Estimation method per frame
                    </div>
                    {Object.entries(summaryStats.methodCounts).map(([method, count]) => (
                      <div
                        key={method}
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          padding: '6px 0',
                          borderBottom: '1px solid var(--color-border-subtle)',
                        }}
                      >
                        <span className="mono-value">{method}</span>
                        <strong>{count} frames</strong>
                      </div>
                    ))}
                  </div>

                  <div>
                    <div className="caption" style={{ fontWeight: 700, marginBottom: '6px' }}>
                      Indicator observation coverage &amp; abstentions
                    </div>
                    {Object.keys(summaryStats.indicatorSummary || {}).length === 0 ? (
                      <div className="caption">No per-indicator records in this historical run.</div>
                    ) : (
                      Object.entries(summaryStats.indicatorSummary).map(([iid, st]) => (
                        <div
                          key={iid}
                          style={{
                            display: 'flex',
                            justifyContent: 'space-between',
                            alignItems: 'center',
                            padding: '4px 0',
                            borderBottom: '1px solid var(--color-border-subtle)',
                            fontSize: '12px',
                          }}
                        >
                          <span className="mono-value">{iid}</span>
                          <span className="mono-value">
                            {st.valid} valid ({st.alert} alert) · {st.insufficient} INSUFFICIENT_DATA
                          </span>
                        </div>
                      ))
                    )}
                  </div>

                  <div>
                    <div className="caption" style={{ fontWeight: 700, marginBottom: '6px' }}>
                      Heuristic state distribution
                    </div>
                    {Object.entries(summaryStats.riskCounts).map(([label, count]) => (
                      <div
                        key={label}
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          padding: '6px 0',
                          borderBottom: '1px solid var(--color-border-subtle)',
                        }}
                      >
                        <StatusBadge status={label} />
                        <span className="mono-value">
                          {count} frames ({timeline.length ? ((count / timeline.length) * 100).toFixed(0) : 0}%)
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <CrowdIntelligenceCard
                  activeFrameEntry={activeFrameEntry}
                  frameIndex={activeFrameEntry?.frame_index ?? 0}
                  fps={safeFps}
                />
              </div>
            </div>
          </details>

          <LiveRecordingList sessions={liveRecordings} />

          {/* Persisted Job Cross-Run Comparison Table */}
          {jobs.length > 0 && (
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Completed Runs Comparison ({jobs.length})</h2>
                <div className="card-subtitle">Compare completed video analyses or jump directly to interactive playback and full reports.</div>
              </div>
              <Link to="/history" className="btn btn-outline btn-sm">
                Full Archive &amp; Exports
              </Link>
            </div>
            <div className="table-container">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Job / Source</th>
                    <th>Mode</th>
                    <th>Frames</th>
                    <th>Peak Count</th>
                    <th style={{ textAlign: 'right' }}>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.slice(0, 8).map((job) => {
                    const tl = job.result?.timeline || [];
                    const peak = tl.reduce(
                      (acc, cur) =>
                        Math.max(
                          acc,
                          cur.density_assisted_count ?? cur.active_tracks ?? cur.pedestrian_count ?? 0,
                        ),
                      0,
                    );
                    return (
                      <tr key={job.job_id}>
                        <td>
                          <strong>{job.source_filename || job.job_id.slice(0, 8)}</strong>
                          <div className="caption mono-value">{job.job_id}</div>
                        </td>
                        <td className="mono-value">{job.counting_mode || 'discrete_tracking'}</td>
                        <td className="mono-value">{tl.length}</td>
                        <td className="mono-value" style={{ fontWeight: 700 }}>{peak} peds</td>
                        <td style={{ textAlign: 'right' }}>
                          <div style={{ display: 'inline-flex', gap: '6px' }}>
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              onClick={() => setSearchParams({ job_id: job.job_id })}
                            >
                              Select Chart
                            </button>
                            <Link
                              to={`/monitoring?job_id=${job.job_id}`}
                              className="btn btn-outline btn-sm"
                            >
                              Inspect Video
                            </Link>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
          )}
        </>
      )}
        </>
      )}
    </div>
  );
}

export default AnalyticsPage;
