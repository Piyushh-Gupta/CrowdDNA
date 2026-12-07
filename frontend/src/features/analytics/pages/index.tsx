import { useEffect, useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { apiClient } from '../../../api/client';
import type { JobResponse, TimelineEntryDTO } from '../../../api/types';
import { SubBar } from '../../../components/layout/SubBar';
import { MetricCard } from '../../../components/ui/MetricCard';
import { StatusBadge } from '../../../components/ui/StatusBadge';
import { RiskTimeline } from '../../dashboard/components/RiskTimeline';
import { CrowdIntelligenceCard } from '../../dashboard/components/CrowdIntelligenceCard';
import { loadLiveSessions, type LiveSnapshot } from '../../live/api';
import { LiveRecordingList } from '../../live/components/LiveRecordingList';

export function AnalyticsPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const urlJobId = searchParams.get('job_id') || '';

  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [selectedJob, setSelectedJob] = useState<JobResponse | null>(null);
  const [liveRecordings, setLiveRecordings] = useState<LiveSnapshot[]>([]);
  const [activeFrameIndex, setActiveFrameIndex] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    loadLiveSessions(controller.signal).then(setLiveRecordings).catch(() => {});
    return () => controller.abort();
  }, []);

  useEffect(() => {
    let active = true;
    const loadAnalytics = async () => {
      setLoading(true);
      setError(null);
      try {
        const list = await apiClient.listJobs();
        if (!active) return;
        const completed = list.filter((j) => j.status === 'completed');
        setJobs(completed);

        const initialJob =
          (urlJobId && completed.find((j) => j.job_id === urlJobId)) ||
          completed[0] ||
          null;

        if (initialJob?.result?.timeline?.length) {
          setSelectedJob(initialJob);
          setActiveFrameIndex(0);
        } else if (initialJob) {
          const full = await apiClient.getJob(initialJob.job_id);
          if (active) {
            setSelectedJob(full);
            setActiveFrameIndex(0);
          }
        } else {
          setSelectedJob(null);
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : 'Unable to fetch analytics from backend.');
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    void loadAnalytics();
    return () => {
      active = false;
    };
  }, [urlJobId]);

  const timeline: TimelineEntryDTO[] = useMemo(
    () => selectedJob?.result?.timeline ?? [],
    [selectedJob],
  );
  const meta = selectedJob?.result?.metadata;
  const safeFps = meta?.fps && meta.fps > 0 ? meta.fps : 25;
  const activeFrameEntry = timeline[Math.min(activeFrameIndex, Math.max(0, timeline.length - 1))] ?? null;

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
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }} data-testid="analytics-page">
      <LiveRecordingList sessions={liveRecordings} />
      <SubBar
        breadcrumbs={['CrowdDNA', 'Analytics']}
        title="Cross-Frame Behavioral Analytics"
        stationName={selectedJob ? selectedJob.source_filename || selectedJob.job_id.slice(0, 8) : 'No Job Selected'}
        runtimeInfo={selectedJob ? (selectedJob.counting_mode || 'discrete_tracking') : 'Real Persisted Jobs'}
        syncInfo={`${jobs.length} completed runs`}
        actions={
          <>
            {jobs.length > 0 && (
              <select
                className="select"
                aria-label="Select completed job for analytics"
                value={selectedJob?.job_id || ''}
                onChange={(e) => setSearchParams({ job_id: e.target.value })}
                style={{ minWidth: '220px' }}
              >
                {jobs.map((j) => (
                  <option key={j.job_id} value={j.job_id}>
                    {j.source_filename || j.job_id.slice(0, 8)} • {j.job_id.slice(0, 8)} (
                    {new Date(j.created_at).toLocaleDateString()})
                  </option>
                ))}
              </select>
            )}
            <Link to="/video-analysis" className="btn btn-primary btn-sm">
              Run New Analysis
            </Link>
          </>
        }
      />

      {error && (
        <div className="callout callout-critical">
          <strong>Analytics Load Error:</strong> {error}
        </div>
      )}

      <div className="callout callout-warning">
        <strong>Scientific Honesty Notice (UNVALIDATED_EXPERIMENTAL_HEURISTIC):</strong>{' '}
        Every curve and aggregate below comes directly from persisted CrowdDNA backend outputs (GET /jobs/{'{id}'}).
        Derived risk classifications (Safe, Congesting, Critical) and macro crowd indicators remain empirical heuristics gated behind calibration verification.
      </div>

      {loading && !selectedJob ? (
        <div className="card" style={{ textAlign: 'center', padding: '48px 24px' }}>
          <p className="body-secondary">Loading completed job analytics from backend...</p>
        </div>
      ) : !selectedJob ? (
        <div className="card" style={{ textAlign: 'center', padding: '48px 24px' }} data-testid="analytics-empty-state">
          <h3 style={{ margin: '0 0 8px' }}>No Completed Inference Jobs Available</h3>
          <p className="body-secondary" style={{ marginBottom: '18px' }}>
            Analytics inspects real time-series results stored in `data/jobs/`. Run a video analysis first to populate real curves.
          </p>
          <Link to="/video-analysis" className="btn btn-primary">
            Open Video Analysis
          </Link>
        </div>
      ) : (
        <>
          {/* KPI Strip */}
          <div className="grid-4">
            <MetricCard
              label="Peak Mode Estimate"
              value={summaryStats.peakCount}
              unit="peds"
              subtext={`Mean: ${summaryStats.meanCount.toFixed(1)} • Active tracks peak: ${summaryStats.peakActiveTracks} • Raw det peak: ${summaryStats.peakRawDet}`}
            />
            <MetricCard
              label="Sampled Timeline Frames"
              value={timeline.length}
              unit="frames"
              subtext={
                meta
                  ? `${meta.duration_seconds.toFixed(1)}s @ ${meta.fps.toFixed(1)} FPS (step ${meta.sample_rate})`
                  : 'Real timeline length'
              }
            />
            <MetricCard
              label="Flow Alignment Order"
              value={summaryStats.meanOrderParam.toFixed(2)}
              trendText={summaryStats.meanOrderParam >= 0.7 ? 'ALIGNED' : 'TURBULENT'}
              trendType={summaryStats.meanOrderParam >= 0.7 ? 'positive' : 'warning'}
              subtext="Mean normalized velocity vector coherence"
            />
            <MetricCard
              label="Peak Stagnation"
              value={summaryStats.peakStagnationPct.toFixed(1)}
              unit="%"
              trendText={summaryStats.peakStagnationPct > 30 ? 'CONGESTION' : 'MOVING'}
              trendType={summaryStats.peakStagnationPct > 30 ? 'warning' : 'positive'}
              subtext="Peak low-displacement pedestrian ratio"
            />
          </div>

          {/* Primary SVG Headcount Comparison Chart */}
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Headcount &amp; CSRNet Density Curve (Real Frame Series)</h2>
                <div className="card-subtitle">
                  Comparing raw YOLOv8 detections (pedestrian_count), persistent BoT-SORT active tracks (active_tracks) across {timeline.length} sampled frames
                  {summaryStats.hasDensityMap ? ', and CSRNet density estimation' : ''}.
                </div>
              </div>
              <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                <StatusBadge status={selectedJob.result?.calibration?.is_calibrated ? 'PHYSICAL' : 'IMAGE_PROXY'} />
                <Link
                  to={`/video-analysis?job_id=${selectedJob.job_id}`}
                  className="btn btn-secondary btn-sm"
                >
                  Open in Video Workspace
                </Link>
              </div>
            </div>

            {chartGeometry && (
              <div style={{ width: '100%', overflowX: 'auto' }}>
                <svg
                  viewBox={`0 0 ${chartGeometry.w} ${chartGeometry.h}`}
                  style={{ width: '100%', minWidth: '480px', height: '220px', display: 'block' }}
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
                    stroke="#FEAE0F"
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
                    <span style={{ width: '14px', height: '3px', background: '#FEAE0F', display: 'inline-block' }} />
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

          {/* Method & Risk Distributions + Frame Indicator Table */}
          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">Estimation &amp; State Breakdown</h2>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
                <div>
                  <div className="caption" style={{ fontWeight: 700, marginBottom: '6px' }}>
                    ESTIMATION METHOD PER FRAME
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
                    INDICATOR OBSERVATION COVERAGE &amp; ABSTENTIONS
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
                          {st.valid} valid ({st.alert} alert) • {st.insufficient} INSUFFICIENT_DATA
                        </span>
                      </div>
                    ))
                  )}
                </div>

                <div>
                  <div className="caption" style={{ fontWeight: 700, marginBottom: '6px' }}>
                    RISK LABEL DISTRIBUTION (HEURISTIC)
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

          {/* Reusing existing interactive RiskTimeline for frame scrub inspection */}
          <RiskTimeline
            timeline={timeline}
            fps={safeFps}
            activeFrameIndex={activeFrameIndex}
            onSelectFrame={setActiveFrameIndex}
          />

          {/* Persisted Job Cross-Run Comparison Table */}
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Completed Runs Comparison ({jobs.length})</h2>
                <div className="card-subtitle">Click Inspect to open any historical run in Video Analysis or Analytics.</div>
              </div>
              <Link to="/history" className="btn btn-outline btn-sm">
                Full Archive &amp; CSV/JSON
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
                              to={`/video-analysis?job_id=${job.job_id}`}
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
        </>
      )}
    </div>
  );
}

export default AnalyticsPage;
