import React, { useState, useEffect, useCallback } from 'react';
import { useNavigate, Link } from 'react-router-dom';
import { apiClient } from '../../../api/client';
import type { JobResponse, JobStatusEnum } from '../../../api/types';
import '../../dashboard/dashboard.css';

export default function JobHistoryPage(): React.ReactElement {
  const navigate = useNavigate();
  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [purgingId, setPurgingId] = useState<string | null>(null);

  const fetchJobs = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await apiClient.listJobs();
      setJobs(data);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to retrieve jobs from server.';
      setError(msg);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchJobs();
  }, [fetchJobs]);

  const handleCopy = (jobId: string) => {
    navigator.clipboard.writeText(jobId).then(() => {
      setCopiedId(jobId);
      setTimeout(() => setCopiedId(null), 2000);
    });
  };

  const handlePurge = async (jobId: string) => {
    if (!window.confirm(`Permanently delete job ${jobId} and all associated files from disk?`)) {
      return;
    }
    setPurgingId(jobId);
    try {
      await apiClient.purgeJob(jobId);
      setJobs((prev) => prev.filter((j) => j.job_id !== jobId));
    } catch (err: unknown) {
      alert(err instanceof Error ? err.message : 'Failed to purge job.');
    } finally {
      setPurgingId(null);
    }
  };

  const filteredJobs = jobs.filter((job) => {
    const matchesSearch = job.job_id.toLowerCase().includes(searchQuery.toLowerCase().trim());
    const matchesStatus = statusFilter === 'all' || job.status === statusFilter;
    return matchesSearch && matchesStatus;
  });

  const getStatusBadgeClass = (status: JobStatusEnum) => {
    switch (status) {
      case 'completed':
        return 'badge-status badge-status-completed';
      case 'running':
        return 'badge-status badge-status-running';
      case 'failed':
        return 'badge-status badge-status-failed';
      case 'cancelled':
        return 'badge-status badge-status-cancelled';
      default:
        return 'badge-status';
    }
  };

  return (
    <div className="dashboard-container" data-testid="job-history-page">
      <header className="dashboard-header">
        <div className="dashboard-header-row">
          <div>
            <h1 className="dashboard-title">
              <span aria-hidden="true">🗄️</span> Job History & Analysis Audit Vault
            </h1>
            <p className="dashboard-subtitle">
              Persistent record of all crowd intelligence runs, frame timelines, model predictions, and data exports.
            </p>
          </div>
          <div style={{ display: 'flex', gap: '8px' }}>
            <button
              type="button"
              className="glass-button"
              onClick={fetchJobs}
              disabled={loading}
              aria-label="Refresh job list"
            >
              {loading ? 'Refreshing...' : '🔄 Refresh'}
            </button>
            <Link to="/inference" className="glass-button glass-button-primary" style={{ textDecoration: 'none' }}>
              + New Video Analysis
            </Link>
          </div>
        </div>
      </header>

      {error && (
        <div className="error-banner-panel" role="alert">
          <span className="error-banner-icon" aria-hidden="true">⚠️</span>
          <div className="error-banner-body">
            <span className="error-banner-title">Error Loading Jobs</span>
            <span className="error-banner-message">{error}</span>
          </div>
        </div>
      )}

      {/* Filter and Search Bar */}
      <div className="glass-panel" style={{ padding: 'var(--space-4)', display: 'flex', gap: '12px', flexWrap: 'wrap', alignItems: 'center' }}>
        <input
          type="text"
          placeholder="Search by Job ID..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          data-testid="history-search-input"
          style={{
            flex: 1,
            minWidth: '220px',
            padding: '8px 12px',
            borderRadius: 'var(--radius-sm)',
            backgroundColor: 'var(--bg-glass-subtle)',
            border: '1px solid var(--border-glass)',
            color: 'var(--text-primary)',
            outline: 'none',
          }}
        />

        <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
          {['all', 'completed', 'running', 'failed', 'cancelled'].map((st) => (
            <button
              key={st}
              type="button"
              className={`glass-button ${statusFilter === st ? 'glass-button-primary' : ''}`}
              onClick={() => setStatusFilter(st)}
              style={{ textTransform: 'capitalize', padding: '6px 12px', fontSize: '12px' }}
            >
              {st}
            </button>
          ))}
        </div>
      </div>

      {/* Jobs Table or Empty State */}
      {loading && jobs.length === 0 ? (
        <div className="glass-panel" style={{ padding: 'var(--space-8)', textAlign: 'center' }}>
          <div className="animate-spin" style={{ fontSize: '28px', marginBottom: '10px' }}>⟳</div>
          <p style={{ color: 'var(--text-secondary)' }}>Loading persistent job history...</p>
        </div>
      ) : filteredJobs.length === 0 ? (
        <div className="glass-panel" style={{ padding: 'var(--space-8)', textAlign: 'center' }} data-testid="history-empty-state">
          <div style={{ fontSize: '32px', marginBottom: '8px' }}>📂</div>
          <h3 style={{ margin: '0 0 6px', color: 'var(--text-primary)' }}>No Analysis Jobs Found</h3>
          <p style={{ color: 'var(--text-secondary)', marginBottom: '16px' }}>
            {jobs.length === 0
              ? 'No inference runs have been executed yet. Submit a video file in the Video Workspace.'
              : 'No jobs match your current search and filter criteria.'}
          </p>
          <Link to="/inference" className="glass-button glass-button-primary" style={{ textDecoration: 'none' }}>
            Go to Video Workspace
          </Link>
        </div>
      ) : (
        <div className="glass-panel" style={{ overflowX: 'auto', borderRadius: 'var(--radius-lg)' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '13px' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border-glass)', color: 'var(--text-muted)' }}>
                <th style={{ padding: '12px 16px' }}>Job ID</th>
                <th style={{ padding: '12px 16px' }}>Status</th>
                <th style={{ padding: '12px 16px' }}>Created</th>
                <th style={{ padding: '12px 16px' }}>Duration / Frames</th>
                <th style={{ padding: '12px 16px' }}>Peak Count</th>
                <th style={{ padding: '12px 16px', textAlign: 'right' }}>Actions</th>
              </tr>
            </thead>
            <tbody>
              {filteredJobs.map((job) => {
                const timeline = job.result?.timeline || [];
                const maxCount = timeline.reduce((acc, cur) => Math.max(acc, cur.pedestrian_count || 0), 0);
                const isCompleted = job.status === 'completed';
                const isRunning = job.status === 'running' || job.status === 'queued';

                return (
                  <tr
                    key={job.job_id}
                    style={{ borderBottom: '1px solid rgba(255, 255, 255, 0.05)', transition: 'background 0.2s' }}
                    data-testid={`job-row-${job.job_id}`}
                  >
                    <td style={{ padding: '12px 16px', fontFamily: 'var(--mono)', color: 'var(--text-primary)' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                        <span>{job.job_id.slice(0, 8)}...</span>
                        <button
                          type="button"
                          onClick={() => handleCopy(job.job_id)}
                          style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--text-muted)', fontSize: '11px' }}
                          title="Copy Full UUID"
                        >
                          {copiedId === job.job_id ? '✓' : '📋'}
                        </button>
                      </div>
                    </td>
                    <td style={{ padding: '12px 16px' }}>
                      <span className={getStatusBadgeClass(job.status)}>
                        {isRunning && <span className="spinner" aria-hidden="true" style={{ width: '10px', height: '10px' }}></span>}
                        {job.status}
                      </span>
                    </td>
                    <td style={{ padding: '12px 16px', color: 'var(--text-secondary)' }}>
                      {new Date(job.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}{' '}
                      {new Date(job.created_at).toLocaleDateString([], { month: 'short', day: 'numeric' })}
                    </td>
                    <td style={{ padding: '12px 16px', color: 'var(--text-secondary)' }}>
                      {job.result?.metadata ? `${job.result.metadata.duration_seconds.toFixed(1)}s (${job.result.metadata.frame_count}f)` : '—'}
                    </td>
                    <td style={{ padding: '12px 16px', color: 'var(--text-primary)', fontWeight: 600 }}>
                      {isCompleted ? `${maxCount} peds` : '—'}
                    </td>
                    <td style={{ padding: '12px 16px', textAlign: 'right' }}>
                      <div style={{ display: 'inline-flex', gap: '6px', alignItems: 'center' }}>
                        {isCompleted && (
                          <>
                            <button
                              type="button"
                              className="glass-button glass-button-primary"
                              onClick={() => navigate(`/?job_id=${job.job_id}`)}
                              style={{ padding: '4px 8px', fontSize: '11px' }}
                              title="Inspect full results in Dashboard"
                            >
                              Inspect
                            </button>
                            <a
                              href={apiClient.getExportCsvUrl(job.job_id)}
                              download={`crowddna_${job.job_id}.csv`}
                              className="glass-button"
                              style={{ padding: '4px 8px', fontSize: '11px', textDecoration: 'none' }}
                              title="Download frame metrics as CSV"
                            >
                              CSV
                            </a>
                            <a
                              href={apiClient.getExportJsonUrl(job.job_id)}
                              download={`crowddna_${job.job_id}.json`}
                              className="glass-button"
                              style={{ padding: '4px 8px', fontSize: '11px', textDecoration: 'none' }}
                              title="Download complete results JSON"
                            >
                              JSON
                            </a>
                            <a
                              href={apiClient.getVideoUrl(job.job_id)}
                              download={`annotated_${job.job_id}.mp4`}
                              className="glass-button"
                              style={{ padding: '4px 8px', fontSize: '11px', textDecoration: 'none' }}
                              title="Download annotated MP4"
                            >
                              MP4
                            </a>
                          </>
                        )}
                        {!isRunning && (
                          <button
                            type="button"
                            className="glass-button"
                            onClick={() => handlePurge(job.job_id)}
                            disabled={purgingId === job.job_id}
                            style={{ padding: '4px 8px', fontSize: '11px', color: '#ef4444' }}
                            title="Permanently delete job from disk"
                          >
                            {purgingId === job.job_id ? 'Purging...' : '🗑️'}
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
