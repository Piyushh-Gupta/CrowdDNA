import { useState, useEffect, useCallback, useRef } from 'react';
import { useSearchParams } from 'react-router-dom';
import { apiClient } from '../../../api/client';
import type { JobResponse } from '../../../api/types';
import { SystemStatusCard } from '../components/SystemStatusCard';
import { JobInspectorCard } from '../components/JobInspectorCard';
import { CalibrationBanner } from '../components/CalibrationBanner';
import { VideoMetadataCard } from '../components/VideoMetadataCard';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { SAMPLE_JOB_RESULT } from '../components/SampleJobData';
import { IntelligentResultsWorkspace } from '../../results/components/IntelligentResultsWorkspace';
import '../dashboard.css';

export default function DashboardPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const urlJobId = searchParams.get('job_id') || '';

  const [jobIdInput, setJobIdInput] = useState<string>(urlJobId);
  const [currentJob, setCurrentJob] = useState<JobResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [jobFetchError, setJobFetchError] = useState<string | null>(null);
  const [activeFrameIndex, setActiveFrameIndex] = useState<number>(0);
  const [recentJobIds, setRecentJobIds] = useState<string[]>([]);
  const activeJobIdRef = useRef<string | null>(null);
  const mountedRef = useRef(true);
  const fetchControllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    activeJobIdRef.current = currentJob?.job_id ?? urlJobId ?? null;
  }, [currentJob?.job_id, urlJobId]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      fetchControllerRef.current?.abort();
    };
  }, []);

  // Sync with persistent jobs from server
  useEffect(() => {
    const controller = new AbortController();
    apiClient
      .listJobs(controller.signal)
      .then((data) => {
        if (controller.signal.aborted) return;
        if (data && data.length > 0) {
          const ids = data.map((j) => j.job_id);
          setRecentJobIds((prev) => Array.from(new Set([...prev, ...ids])).slice(0, 10));
        }
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);

  // Save recent job ID
  const recordRecentJob = useCallback((id: string) => {
    if (!id || id.startsWith('job-demo-')) return;
    setRecentJobIds((prev) => {
      const filtered = prev.filter((item) => item !== id);
      return [id, ...filtered].slice(0, 8);
    });
  }, []);

  // Fetch job by ID
  const fetchJob = useCallback(
    async (id: string, signal?: AbortSignal) => {
      const targetId = id.trim();
      if (!targetId) return;
      let localController: AbortController | null = null;
      let activeSignal = signal;
      if (!activeSignal) {
        fetchControllerRef.current?.abort();
        localController = new AbortController();
        fetchControllerRef.current = localController;
        activeSignal = localController.signal;
      }

      setLoading(true);
      setJobFetchError(null);
      setCurrentJob(null);
      setActiveFrameIndex(0);

      // Check for demo mock job
      if (targetId === SAMPLE_JOB_RESULT.job_id) {
        setCurrentJob(SAMPLE_JOB_RESULT);
        setActiveFrameIndex(0);
        setLoading(false);
        return;
      }

      try {
        const data = await apiClient.getJob(targetId, activeSignal);
        if (activeSignal?.aborted || !mountedRef.current) return;
        setCurrentJob(data);
        setActiveFrameIndex(0);
        recordRecentJob(targetId);
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : 'Job retrieval failed';
        if (!activeSignal?.aborted && mountedRef.current) {
          setCurrentJob(null);
          setActiveFrameIndex(0);
          setJobFetchError(msg);
        }
      } finally {
        if (!activeSignal?.aborted && mountedRef.current) {
          setLoading(false);
        }
      }
    },
    [recordRecentJob]
  );

  // Handle URL query parameter changes
  useEffect(() => {
    fetchControllerRef.current?.abort();
    const controller = new AbortController();
    fetchControllerRef.current = controller;
    if (urlJobId) {
      setJobIdInput(urlJobId);
      void fetchJob(urlJobId, controller.signal);
    } else {
      setCurrentJob(null);
      setJobFetchError(null);
      setActiveFrameIndex(0);
      setLoading(false);
    }
    return () => controller.abort();
  }, [urlJobId, fetchJob]);

  // Polling for queued/running jobs
  const pendingJobId =
    currentJob?.job_id === urlJobId &&
    (currentJob.status === 'queued' || currentJob.status === 'running')
      ? currentJob.job_id
      : null;
  useEffect(() => {
    if (!pendingJobId) return;
    const controller = new AbortController();
    const poll = async () => {
      try {
        const job = await apiClient.getJob(pendingJobId, controller.signal);
        if (controller.signal.aborted) return;
        setCurrentJob((current) =>
          current?.job_id === pendingJobId &&
          (current.status === 'queued' || current.status === 'running') ? job : current,
        );
        if (job.status !== 'queued' && job.status !== 'running') return;
      } catch {
        // Retry transient polling failures while this job is selected.
      }
      if (!controller.signal.aborted) timer = window.setTimeout(poll, 3000);
    };
    let timer = window.setTimeout(poll, 3000);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [pendingJobId]);

  const handleLoadJob = (id: string) => {
    setSearchParams({ job_id: id });
    setJobIdInput(id);
    if (id === urlJobId) void fetchJob(id);
  };

  const handleCancelJob = async (id: string) => {
    const controller = new AbortController();
    try {
      const cancelled = await apiClient.cancelJob(id, controller.signal);
      if (!mountedRef.current || activeJobIdRef.current !== id) return;
      setCurrentJob(cancelled);
    } catch (err: unknown) {
      if (!mountedRef.current || activeJobIdRef.current !== id) return;
      const msg = err instanceof Error ? err.message : 'Failed to cancel job';
      setJobFetchError(msg);
    }
  };

  const handleLoadDemoJob = () => {
    setSearchParams({ job_id: SAMPLE_JOB_RESULT.job_id });
    setJobIdInput(SAMPLE_JOB_RESULT.job_id);
    setCurrentJob(SAMPLE_JOB_RESULT);
    setActiveFrameIndex(0);
    setJobFetchError(null);
  };

  const handleClearJob = () => {
    setSearchParams(new URLSearchParams());
    setJobIdInput('');
    setCurrentJob(null);
    setJobFetchError(null);
    setActiveFrameIndex(0);
  };

  const timeline = currentJob?.result?.timeline || [];
  const metadata = currentJob?.result?.metadata;

  return (
    <div className="dashboard-container" data-testid="dashboard-page">
      {/* Page Header */}
      <header className="dashboard-header">
        <div className="dashboard-header-row">
          <div>
            <h1 className="dashboard-title">
              Inference Results
            </h1>
            <p className="dashboard-subtitle">
              Pedestrian telemetry, regional risk classification, and frame-by-frame scrubber
            </p>
          </div>
        </div>
      </header>

      {/* Top Diagnostics & Inspector Grid */}
      <div className="dashboard-top-grid">
        <SystemStatusCard />

        <JobInspectorCard
          currentJob={currentJob}
          loading={loading}
          jobIdInput={jobIdInput}
          onJobIdInputChange={setJobIdInput}
          onLoadJob={handleLoadJob}
          onCancelJob={handleCancelJob}
          onLoadDemoJob={handleLoadDemoJob}
          recentJobIds={recentJobIds}
          onSelectRecentJob={handleLoadJob}
          onClearJob={handleClearJob}
        />
      </div>

      {/* Job Fetch Error Alert */}
      {jobFetchError && (
        <div className="error-banner-panel" role="alert" data-testid="fetch-error-alert">
          <span className="error-banner-icon" aria-hidden="true">⚠️</span>
          <div className="error-banner-body">
            <span className="error-banner-title">Unable to Load Job</span>
            <span className="error-banner-message">{jobFetchError}</span>
          </div>
        </div>
      )}

      {/* Job Execution Failure / Cancellation Banner */}
      {currentJob && (currentJob.status === 'failed' || currentJob.status === 'cancelled') && (
        <ErrorBanner job={currentJob} onRetry={() => fetchJob(currentJob.job_id)} />
      )}

      {/* Main Content Area: Either Loaded Job Output or Empty State */}
      {currentJob ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
          {/* Completed M9.5 Crowd Intelligence Results Workspace */}
          {currentJob.status === 'completed' && timeline.length > 0 ? (
            <IntelligentResultsWorkspace
              job={currentJob}
              activeFrameIndex={activeFrameIndex}
              onSelectFrame={setActiveFrameIndex}
              isDemoJob={currentJob.job_id === SAMPLE_JOB_RESULT.job_id}
            />
          ) : (
            <>
              <CalibrationBanner calibration={currentJob.result?.calibration} modelInfo={currentJob.result?.model_info} />
              <VideoMetadataCard metadata={metadata} />
            </>
          )}

          {currentJob.status === 'running' && (
            <div
              className="glass-panel"
              style={{ padding: 'var(--space-8)', textAlign: 'center' }}
            >
              <div className="animate-spin" style={{ fontSize: '32px', marginBottom: '12px' }}>
                ⟳
              </div>
              <h3 className="text-h3" style={{ margin: '0 0 6px' }}>
                Inference Job Running
              </h3>
              <p className="text-body" style={{ margin: 0 }}>
                Processing pedestrian tracking, metric calibration, and region risk estimation...
              </p>
            </div>
          )}
        </div>
      ) : (
        <EmptyState
          onLoadDemoJob={handleLoadDemoJob}
          recentJobIds={recentJobIds}
          onSelectRecentJob={handleLoadJob}
        />
      )}
    </div>
  );
}
