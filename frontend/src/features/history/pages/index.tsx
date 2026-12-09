import { useAuth } from '../../../providers/AuthProvider';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { apiClient } from '../../../api/client';
import type { JobResponse } from '../../../api/types';
import { SubBar } from '../../../components/layout/SubBar';
import { MetricCard } from '../../../components/ui/MetricCard';
import { StatusBadge } from '../../../components/ui/StatusBadge';
import { loadLiveSessions, type LiveSnapshot } from '../../live/api';
import { LiveRecordingList } from '../../live/components/LiveRecordingList';

export function JobHistoryPage() {
  const viewer = useAuth().account?.role === "viewer";
  const navigate = useNavigate();
  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [liveRecordings, setLiveRecordings] = useState<LiveSnapshot[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [purgingId, setPurgingId] = useState<string | null>(null);

  const fetchJobs = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await apiClient.listJobs();
      setJobs(list);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load persisted job history.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchJobs();
  }, [fetchJobs]);

  useEffect(() => {
    const controller = new AbortController();
    loadLiveSessions(controller.signal).then(setLiveRecordings).catch(() => {});
    return () => controller.abort();
  }, []);

  const handleCopy = (id: string) => {
    navigator.clipboard?.writeText(id);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const handlePurge = async (jobId: string) => {
    setPurgingId(jobId);
    try {
      await apiClient.purgeJob(jobId);
      setJobs((prev) => prev.filter((j) => j.job_id !== jobId));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to purge job.');
    } finally {
      setPurgingId(null);
    }
  };

  const filteredJobs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return jobs.filter((job) => {
      const matchesStatus = statusFilter === 'all' || job.status === statusFilter;
      const matchesSearch =
        !q ||
        job.job_id.toLowerCase().includes(q) ||
        (job.source_filename && job.source_filename.toLowerCase().includes(q)) ||
        (job.counting_mode && String(job.counting_mode).toLowerCase().includes(q));
      return matchesStatus && matchesSearch;
    });
  }, [jobs, searchQuery, statusFilter]);

  const completedCount = jobs.filter((j) => j.status === 'completed').length;
  const activeCount = jobs.filter((j) => j.status === 'running' || j.status === 'queued').length;
  const failedOrCancelledCount = jobs.filter(
    (j) => j.status === 'failed' || j.status === 'cancelled',
  ).length;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }} data-testid="job-history-page">
      <SubBar
        breadcrumbs={['CrowdDNA', 'History & Exports']}
        title="Persistent Job Archive & Exports"
        stationName="data/jobs/"
        runtimeInfo={`${jobs.length} persisted jobs`}
        syncInfo={error ? 'Backend Offline' : 'Real Disk Ledger'}
        actions={
          <>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => void fetchJobs()}
              disabled={loading}
            >
              {loading ? 'Refreshing...' : 'Refresh Archive'}
            </button>
            <Link to="/video-analysis" className="btn btn-primary btn-sm">
              New Video Analysis
            </Link>
          </>
        }
      />

      {error && (
        <div className="callout callout-critical">
          <strong>Archive Connection Error:</strong> {error}
        </div>
      )}

      {/* Summary KPIs */}
      <LiveRecordingList sessions={liveRecordings} />
      <div className="grid-4">
        <MetricCard label="Total Persisted Jobs" value={jobs.length} subtext="Indexed from disk storage" />
        <MetricCard
          label="Completed Runs"
          value={completedCount}
          trendText={completedCount > 0 ? 'READY TO INSPECT' : 'NONE YET'}
          trendType={completedCount > 0 ? 'positive' : 'neutral'}
          accentColor="#10B981"
          subtext="With video & JSON/CSV outputs"
        />
        <MetricCard
          label="Active Queue"
          value={activeCount}
          trendText={activeCount > 0 ? 'IN PROGRESS' : 'IDLE'}
          trendType={activeCount > 0 ? 'warning' : 'neutral'}
          subtext="Running or queued inference"
        />
        <MetricCard
          label="Failed / Cancelled"
          value={failedOrCancelledCount}
          accentColor="#EF4444"
          subtext="Retained for audit or purge"
        />
      </div>

      {/* Filter Toolbar */}
      <div
        className="card"
        style={{
          padding: '14px 16px',
          display: 'flex',
          flexWrap: 'wrap',
          gap: '12px',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        <input
          type="text"
          className="input"
          placeholder="Search by Job ID, filename, or counting mode..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          data-testid="history-search-input"
          style={{ flex: '1 1 260px', maxWidth: '460px' }}
        />

        <div className="segmented-group" role="group" aria-label="Filter jobs by status">
          {['all', 'completed', 'running', 'failed', 'cancelled'].map((st) => (
            <button
              key={st}
              type="button"
              className={`segmented-btn ${statusFilter === st ? 'active' : ''}`}
              onClick={() => setStatusFilter(st)}
              style={{ textTransform: 'capitalize' }}
            >
              {st}
            </button>
          ))}
        </div>
      </div>

      {/* Archive Table or Empty State */}
      {loading && jobs.length === 0 ? (
        <div className="card" style={{ textAlign: 'center', padding: '48px 24px' }}>
          <div style={{ fontSize: '15px', fontWeight: 700, marginBottom: '6px' }}>
            Loading persistent job history...
          </div>
          <p className="caption">Querying GET /jobs from FastAPI persistence manager.</p>
        </div>
      ) : filteredJobs.length === 0 ? (
        <div
          className="card"
          style={{ textAlign: 'center', padding: '48px 24px' }}
          data-testid="history-empty-state"
        >
          <h3 style={{ margin: '0 0 8px' }}>No Analysis Jobs Found</h3>
          <p className="body-secondary" style={{ marginBottom: '18px' }}>
            {jobs.length === 0
              ? 'No inference runs have been executed yet. Upload a clip or run one of the verified sample videos in Video Analysis.'
              : 'No jobs match your current search query or status filter.'}
          </p>
          <Link to="/video-analysis" className="btn btn-primary">
            Open Video Analysis
          </Link>
        </div>
      ) : (
        <div className="table-container">
          <table className="data-table">
            <thead>
              <tr>
                <th>Job ID</th>
                <th>Video / Mode</th>
                <th>Status</th>
                <th>Created</th>
                <th>Duration / Frames</th>
                <th>Peak Count</th>
                <th style={{ textAlign: 'right' }}>Inspect & Exports</th>
              </tr>
            </thead>
            <tbody>
              {filteredJobs.map((job) => {
                const timeline = job.result?.timeline || [];
                const maxCount = job.result?.peak_count ?? timeline.reduce(
                  (acc, cur) =>
                    Math.max(
                      acc,
                      cur.density_assisted_count ?? cur.active_tracks ?? cur.pedestrian_count ?? 0,
                    ),
                  0,
                );
                const isCompleted = job.status === 'completed';
                const isRunning = job.status === 'running' || job.status === 'queued';

                return (
                  <tr key={job.job_id} data-testid={`job-row-${job.job_id}`}>
                    <td className="mono-value">
                      <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                        <span title={job.job_id}>{job.job_id.slice(0, 8)}…</span>
                        <button
                          type="button"
                          onClick={() => handleCopy(job.job_id)}
                          className="btn btn-outline btn-sm"
                          style={{ padding: '2px 7px', fontSize: '11px' }}
                          title="Copy Full UUID"
                        >
                          {copiedId === job.job_id ? 'Copied' : 'Copy'}
                        </button>
                      </div>
                    </td>
                    <td>
                      <div style={{ fontWeight: 600, color: 'var(--color-ink)' }}>
                        {job.source_filename || 'Uploaded Video'}
                      </div>
                      <div className="caption">
                        {(job.counting_mode || 'discrete_tracking').replace(/_/g, ' ')}
                        {job.result?.calibration?.is_calibrated ? ' • PHYSICAL' : ' • IMAGE_PROXY'}
                      </div>
                    </td>
                    <td>
                      <StatusBadge status={job.status} />
                    </td>
                    <td>
                      <div>
                        {new Date(job.created_at).toLocaleTimeString([], {
                          hour: '2-digit',
                          minute: '2-digit',
                        })}
                      </div>
                      <div className="caption">
                        {new Date(job.created_at).toLocaleDateString([], {
                          month: 'short',
                          day: 'numeric',
                          year: 'numeric',
                        })}
                      </div>
                    </td>
                    <td className="mono-value">
                      {job.result?.metadata
                        ? `${job.result.metadata.duration_seconds.toFixed(1)}s (${job.result.metadata.frame_count}f)`
                        : '—'}
                    </td>
                    <td className="mono-value" style={{ fontWeight: 700 }}>
                      {isCompleted ? `${maxCount} peds` : '—'}
                    </td>
                    <td style={{ textAlign: 'right' }}>
                      <div
                        style={{
                          display: 'inline-flex',
                          gap: '6px',
                          alignItems: 'center',
                          flexWrap: 'wrap',
                          justifyContent: 'flex-end',
                        }}
                      >
                        {isCompleted && (
                          <>
                            <button
                              type="button"
                              className="btn btn-primary btn-sm"
                              onClick={() => navigate(`/video-analysis?job_id=${job.job_id}`)}
                              title="Inspect full results & annotated playback"
                            >
                              Inspect
                            </button>
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              onClick={() => navigate(`/analytics?job_id=${job.job_id}`)}
                              title="Open Analytics charts for this job"
                            >
                              Analytics
                            </button>
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              onClick={() => navigate(`/spatial?job_id=${job.job_id}`)}
                              title="Open Spatial & Calibration details for this job"
                            >
                              Spatial
                            </button>
                            <a
                              href={apiClient.getExportPdfUrl(job.job_id)}
                              download={`crowddna_job_${job.job_id}_report.pdf`}
                              className="btn btn-primary btn-sm"
                              title="Download multi-page PDF intelligence report"
                            >
                              PDF
                            </a>
                            <a
                              href={apiClient.getExportCsvUrl(job.job_id)}
                              download={`crowddna_${job.job_id}.csv`}
                              className="btn btn-outline btn-sm"
                              title="Download frame metrics as CSV"
                            >
                              CSV
                            </a>
                            <a
                              href={apiClient.getExportJsonUrl(job.job_id)}
                              download={`crowddna_${job.job_id}.json`}
                              className="btn btn-outline btn-sm"
                              title="Download complete results JSON"
                            >
                              JSON
                            </a>
                            <a
                              href={apiClient.getVideoUrl(job.job_id)}
                              download={`annotated_${job.job_id}.mp4`}
                              className="btn btn-outline btn-sm"
                              title="Download annotated MP4"
                            >
                              MP4
                            </a>
                          </>
                        )}
                        {!isRunning && (
                          <button
                            type="button"
                            className="btn btn-danger btn-sm"
                            onClick={() => void handlePurge(job.job_id)}
                            disabled={viewer || purgingId === job.job_id}
                            title="Permanently delete job from disk"
                          >
                            {purgingId === job.job_id ? 'Purging…' : 'Purge'}
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export default JobHistoryPage;
