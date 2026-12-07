import { useEffect, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { apiClient } from '../../../api/client';
import type { JobResponse, TimelineEntryDTO } from '../../../api/types';
import { SubBar } from '../../../components/layout/SubBar';
import { MetricCard } from '../../../components/ui/MetricCard';
import { StatusBadge } from '../../../components/ui/StatusBadge';
import { CalibrationBanner } from '../../dashboard/components/CalibrationBanner';
import { RegionRiskBreakdown } from '../../dashboard/components/RegionRiskBreakdown';

export function SpatialIntelligencePage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const urlJobId = searchParams.get('job_id') || '';

  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [selectedJob, setSelectedJob] = useState<JobResponse | null>(null);
  const [frameCursor, setFrameCursor] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const loadSpatial = async () => {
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
          setFrameCursor(0);
        } else if (initialJob) {
          const full = await apiClient.getJob(initialJob.job_id);
          if (active) {
            setSelectedJob(full);
            setFrameCursor(0);
          }
        } else {
          setSelectedJob(null);
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : 'Unable to fetch spatial telemetry.');
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    void loadSpatial();
    return () => {
      active = false;
    };
  }, [urlJobId]);

  const timeline: TimelineEntryDTO[] = selectedJob?.result?.timeline || [];
  const activeFrame = timeline[Math.min(frameCursor, Math.max(0, timeline.length - 1))];
  const regions = activeFrame?.region_measurements || [];
  const virtualLines = selectedJob?.result?.virtual_lines || [];
  const measurementSummary = selectedJob?.result?.measurement_summary;
  const calibration = selectedJob?.result?.calibration;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }} data-testid="spatial-page">
      <SubBar
        breadcrumbs={['CrowdDNA', 'Spatial & Calibration']}
        title="Spatial Regions & Homography Audit"
        stationName={selectedJob ? selectedJob.source_filename || selectedJob.job_id.slice(0, 8) : 'No Job Selected'}
        runtimeInfo={calibration?.is_calibrated ? 'Mode B: PHYSICAL (m²)' : 'Mode A: IMAGE_PROXY (px)'}
        syncInfo={`${regions.length} ROI(s) in frame`}
        actions={
          <>
            {jobs.length > 0 && (
              <select
                className="select"
                aria-label="Select completed job for spatial inspection"
                value={selectedJob?.job_id || ''}
                onChange={(e) => setSearchParams({ job_id: e.target.value })}
                style={{ minWidth: '220px' }}
              >
                {jobs.map((j) => (
                  <option key={j.job_id} value={j.job_id}>
                    {j.source_filename || j.job_id.slice(0, 8)} • {j.job_id.slice(0, 8)}
                  </option>
                ))}
              </select>
            )}
            {selectedJob && (
              <Link
                to={`/video-analysis?job_id=${selectedJob.job_id}`}
                className="btn btn-primary btn-sm"
              >
                Inspect Video Overlay
              </Link>
            )}
          </>
        }
      />

      {error && (
        <div className="callout callout-critical">
          <strong>Spatial Fetch Error:</strong> {error}
        </div>
      )}

      {loading && !selectedJob ? (
        <div className="card" style={{ textAlign: 'center', padding: '48px 24px' }}>
          <p className="body-secondary">Loading persisted job calibration &amp; region telemetry...</p>
        </div>
      ) : !selectedJob ? (
        <div className="card" style={{ textAlign: 'center', padding: '48px 24px' }} data-testid="spatial-empty-state">
          <h3 style={{ margin: '0 0 8px' }}>No Completed Inference Jobs Available</h3>
          <p className="body-secondary" style={{ marginBottom: '18px' }}>
            Spatial inspection reads real `calibration`, `region_measurements`, and `virtual_lines` data emitted by M4 inference jobs.
          </p>
          <Link to="/video-analysis" className="btn btn-primary">
            Run Video Analysis
          </Link>
        </div>
      ) : (
        <>
          <CalibrationBanner calibration={calibration} />

          <div className="callout callout-info">
            <strong>Spatial Coordinate &amp; Calibration Validity Disclosure:</strong> Unless an explicit 4-point planar ground homography is computed, passes condition/determinant/area-distortion checks, and is audited on independent ground check-points, CrowdDNA executes fail-closed in{' '}
            <strong>Mode A (`IMAGE_PROXY`)</strong> — physical density (`ped/m²`) and real-world speed (`m/s`) remain withheld (`null`). Fit residual on the 4 defining GCPs does NOT prove accuracy outside the surveyed convex hull or off the planar floor.
          </div>

          {/* KPI Strip */}
          <div className="grid-4">
            <MetricCard
              label="Coordinate Mode"
              value={calibration?.is_calibrated ? 'PHYSICAL' : 'IMAGE_PROXY'}
              trendText={calibration?.is_calibrated ? 'CALIBRATED' : 'UNCONVERTED'}
              trendType={calibration?.is_calibrated ? 'positive' : 'warning'}
              subtext={calibration?.calibration_method || 'Fail-closed pixel space'}
            />
            <MetricCard
              label="Calibrated Ground Area"
              value={calibration?.calibrated_area_m2 != null ? calibration.calibrated_area_m2.toFixed(1) : 'N/A'}
              unit={calibration?.calibrated_area_m2 != null ? 'm²' : undefined}
              subtext={
                calibration?.reprojection_error_m != null
                  ? `Reprojection RMSE: ${calibration.reprojection_error_m.toFixed(3)}m`
                  : 'No verified homography points'
              }
            />
            <MetricCard
              label="Frame Proxy Coverage"
              value={
                activeFrame?.bbox_coverage_proxy != null
                  ? `${(activeFrame.bbox_coverage_proxy * 100).toFixed(1)}`
                  : '0.0'
              }
              unit="%"
              subtext="Screen-space bounding box coverage ratio"
            />
            <MetricCard
              label="Virtual Counting Gates"
              value={virtualLines.length}
              unit="lines"
              subtext={virtualLines.length > 0 ? 'Directional in/out flow active' : 'None configured in this run'}
            />
          </div>

          {/* Frame Scrubber + Region Breakdown */}
          {timeline.length > 0 && (
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">
                    Timeline Spatial Scrubber — Frame #{activeFrame?.frame_index ?? 0}
                  </h2>
                  <div className="card-subtitle">
                    Inspect real per-region telemetry extracted at sampled frame index {frameCursor + 1} of{' '}
                    {timeline.length}.
                  </div>
                </div>
                <StatusBadge
                  status={
                    activeFrame?.predictions?.[0]?.label ||
                    (calibration?.is_calibrated ? 'PHYSICAL' : 'IMAGE_PROXY')
                  }
                />
              </div>
              <input
                type="range"
                min={0}
                max={Math.max(0, timeline.length - 1)}
                value={frameCursor}
                onChange={(e) => setFrameCursor(Number(e.target.value))}
                style={{ width: '100%', accentColor: '#FEAE0F', cursor: 'pointer' }}
                aria-label="Scrub spatial frame"
              />
            </div>
          )}

          {/* Region Measurements Table & Cards */}
          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">Per-Region Measurements (Frame #{activeFrame?.frame_index ?? 0})</h2>
              </div>
              {regions.length === 0 ? (
                <p className="body-secondary">No `region_measurements` emitted for this frame.</p>
              ) : (
                <div className="table-container">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Region</th>
                        <th>Count</th>
                        <th>Union / Sum Coverage</th>
                        <th>Stagnant</th>
                        <th>Speed (px/s)</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {regions.map((r) => (
                        <tr key={r.region_id}>
                          <td>
                            <strong>{r.region_name}</strong>
                            <div className="caption mono-value">{r.region_id}</div>
                          </td>
                          <td className="mono-value">{r.pedestrian_count}</td>
                          <td className="mono-value">
                            {r.bbox_union_coverage_proxy != null
                              ? `${(r.bbox_union_coverage_proxy * 100).toFixed(1)}% union / ${(r.bbox_coverage_proxy * 100).toFixed(1)}% sum`
                              : `${(r.bbox_coverage_proxy * 100).toFixed(1)}% sum`}
                          </td>
                          <td className="mono-value">{(r.stagnant_ratio * 100).toFixed(1)}%</td>
                          <td className="mono-value">{r.mean_speed_px_s.toFixed(1)}</td>
                          <td>
                            <StatusBadge status={(r.status || 'VALID').replace(/^MeasurementStatus\./i, '')} />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <h2 className="card-title">Virtual Line Crossing Telemetry</h2>
              </div>
              {virtualLines.length === 0 ? (
                <div className="callout callout-info">
                  <strong>No Virtual Lines Configured:</strong> This inference job ran without geometric line-crossing definitions (`virtual_lines: []`). Net directional flow rates are not synthesized when gates are absent.
                </div>
              ) : (
                <div className="table-container">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Gate Name</th>
                        <th>In</th>
                        <th>Out</th>
                        <th>Net Flow</th>
                        <th>Rate (/s)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {virtualLines.map((line) => (
                        <tr key={line.line_id}>
                          <td>
                            <strong>{line.line_name}</strong>
                            <div className="caption mono-value">{line.line_id}</div>
                          </td>
                          <td className="mono-value">{line.in_count}</td>
                          <td className="mono-value">{line.out_count}</td>
                          <td className="mono-value">{line.net_flow}</td>
                          <td className="mono-value">{line.flow_rate_per_sec.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {measurementSummary && Object.keys(measurementSummary).length > 0 && (
                <div style={{ marginTop: '16px' }}>
                  <div className="caption" style={{ fontWeight: 700, marginBottom: '6px' }}>
                    BACKEND MEASUREMENT SUMMARY
                  </div>
                  <pre
                    style={{
                      margin: 0,
                      padding: '10px 12px',
                      borderRadius: '8px',
                      background: 'var(--color-surface-raised)',
                      border: '1px solid var(--color-border-subtle)',
                      fontSize: '12px',
                      overflowX: 'auto',
                    }}
                  >
                    {JSON.stringify(measurementSummary, null, 2)}
                  </pre>
                </div>
              )}
            </div>
          </div>

          <RegionRiskBreakdown
            activeFrameEntry={activeFrame ?? null}
            frameIndex={activeFrame?.frame_index ?? 0}
            fps={selectedJob.result?.metadata?.fps ?? 25}
          />
        </>
      )}
    </div>
  );
}

export default SpatialIntelligencePage;
