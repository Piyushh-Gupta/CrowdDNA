import { useAuth } from '../../../providers/AuthProvider';
import React, { useState, useRef, useEffect, useCallback } from 'react';
import { useNavigate, Link, useSearchParams } from 'react-router-dom';
import { apiClient } from '../../../api/client';
import type {
  CountingModeType,
  JobResponse,
  SampleVideoInfo,
  SystemDiagnosticsResponse,
} from '../../../api/types';
import { loadPreferences } from '../../../stores/preferencesStore';
import { AnalysisSummaryHero } from '../../dashboard/components/AnalysisSummaryHero';
import { CalibrationBanner } from '../../dashboard/components/CalibrationBanner';
import { VideoMetadataCard } from '../../dashboard/components/VideoMetadataCard';
import { RiskTimeline } from '../../dashboard/components/RiskTimeline';
import { RegionRiskBreakdown } from '../../dashboard/components/RegionRiskBreakdown';
import { CrowdIntelligenceCard } from '../../dashboard/components/CrowdIntelligenceCard';
import { OutputVideoCard } from '../../dashboard/components/OutputVideoCard';
import '../../dashboard/dashboard.css';
import './InferencePage.css';

/** Maximum allowed video upload size: 200 Megabytes */
export const MAX_UPLOAD_SIZE_BYTES = 200 * 1024 * 1024;

/** Permitted video file extensions */
export const ALLOWED_EXTENSIONS = ['.mp4', '.avi'] as const;

/**
 * Validates selected file for extension and size constraints.
 * Returns null if valid, or an error string if invalid.
 */
export function validateVideoFile(file: File): string | null {
  if (!file || !file.name) {
    return 'No file selected. Please select a video file.';
  }

  const nameParts = file.name.split('.');
  const extension = '.' + (nameParts.length > 1 ? nameParts.pop()?.toLowerCase() : '');
  const isAllowed = ALLOWED_EXTENSIONS.some((ext) => ext.toLowerCase() === extension);
  if (!isAllowed) {
    return `Unsupported format "${extension}". Only ${ALLOWED_EXTENSIONS.join(' and ')} video files are supported.`;
  }

  if (file.size === 0) {
    return 'The selected file is empty (0 bytes). Please select a valid video.';
  }

  if (file.size > MAX_UPLOAD_SIZE_BYTES) {
    const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
    return `File size (${sizeMb} MB) exceeds maximum allowed limit of 200 MB.`;
  }

  return null;
}

/** Formats byte counts into human-readable strings */
export function formatFileSize(bytes: number): string {
  if (bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(1024));
  return `${(bytes / Math.pow(1024, i)).toFixed(1)} ${units[i]}`;
}

/** Formats ISO timestamp into readable localized string */
export function formatTimestamp(isoString?: string | null): string {
  if (!isoString) return '—';
  try {
    const date = new Date(isoString);
    if (isNaN(date.getTime())) return isoString;
    return (
      date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) +
      ' ' +
      date.toLocaleDateString([], { month: 'short', day: 'numeric', year: 'numeric' })
    );
  } catch {
    return isoString;
  }
}

export default function InferencePage(): React.ReactElement {
  const viewer = useAuth().account?.role === "viewer";
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const urlJobId = searchParams.get('job_id') || '';

  const fileInputRef = useRef<HTMLInputElement>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const videoEvidenceRef = useRef<HTMLDivElement>(null);

  // Upload & Form State
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [enableCalibration, setEnableCalibration] = useState<boolean>(false);
  const [countingMode, setCountingMode] = useState<CountingModeType>(
    () => loadPreferences().defaultCountingMode
  );
  const [isDragging, setIsDragging] = useState<boolean>(false);

  // Job Submission, Polling & Inspection State
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [currentJob, setCurrentJob] = useState<JobResponse | null>(null);
  const [isCancelling, setIsCancelling] = useState<boolean>(false);
  const [cancelError, setCancelError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<boolean>(false);
  const [activeFrameIndex, setActiveFrameIndex] = useState<number>(0);

  // Real local samples & persisted jobs from backend
  const [samples, setSamples] = useState<SampleVideoInfo[]>([]);
  const [systemDiagnostics, setSystemDiagnostics] = useState<SystemDiagnosticsResponse | null>(null);
  const [recentJobs, setRecentJobs] = useState<JobResponse[]>([]);
  const activeJobIdRef = useRef<string | null>(null);

  useEffect(() => {
    activeJobIdRef.current = currentJob?.job_id ?? null;
  }, [currentJob?.job_id]);

  const loadWorkspaceContext = useCallback(() => {
    apiClient
      .getSystemDiagnostics()
      .then((d) => {
        setSystemDiagnostics(d);
        setSamples(d.samples || []);
      })
      .catch(() => {});
    apiClient
      .listJobs()
      .then((list) => setRecentJobs(list || []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    loadWorkspaceContext();
  }, [loadWorkspaceContext]);

  // Load exact job if ?job_id= is provided in URL
  useEffect(() => {
    if (!urlJobId || activeJobIdRef.current === urlJobId) return;
    let active = true;
    setSubmitError(null);
    apiClient
      .getJob(urlJobId)
      .then((job) => {
        if (!active) return;
        setCurrentJob(job);
        setActiveFrameIndex(0);
      })
      .catch((err: unknown) => {
        if (!active) return;
        const msg = err instanceof Error ? err.message : `Failed to load job ${urlJobId}.`;
        setSubmitError(msg);
      });
    return () => {
      active = false;
    };
  }, [urlJobId]);

  const handleFile = useCallback((file: File) => {
    setSubmitError(null);
    setCancelError(null);
    const error = validateVideoFile(file);
    if (error) {
      setValidationError(error);
      setSelectedFile(null);
    } else {
      setValidationError(null);
      setSelectedFile(file);
    }
  }, []);

  const handleInputChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      handleFile(file);
    }
  };

  const handleDragEnter = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(true);
  };

  const handleDragOver = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);

    const file = event.dataTransfer.files?.[0];
    if (file) {
      handleFile(file);
    }
  };

  const handleClearFile = (e: React.MouseEvent) => {
    e.stopPropagation();
    setSelectedFile(null);
    setValidationError(null);
    setSubmitError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const startPollingJob = (jobId: string) => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    const controller = new AbortController();
    abortControllerRef.current = controller;

    apiClient
      .pollJob(
        jobId,
        1000,
        180000,
        (updatedJob) => {
          setCurrentJob(updatedJob);
        },
        controller.signal
      )
      .then((terminalJob) => {
        if (!controller.signal.aborted) {
          setCurrentJob(terminalJob);
          setActiveFrameIndex(0);
          loadWorkspaceContext();
        }
      })
      .catch((err) => {
        if (!controller.signal.aborted) {
          console.warn('Polling finished with error or timeout:', err);
        }
      });
  };

  // Submit Uploaded Video Job
  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!selectedFile) {
      setValidationError('Please select a video file to upload.');
      return;
    }

    const error = validateVideoFile(selectedFile);
    if (error) {
      setValidationError(error);
      return;
    }

    setIsSubmitting(true);
    setSubmitError(null);
    setCancelError(null);

    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    const controller = new AbortController();
    abortControllerRef.current = controller;

    try {
      const response =
        countingMode === 'discrete_tracking'
          ? await apiClient.submitInference(selectedFile, enableCalibration)
          : await apiClient.submitInference(
              selectedFile,
              enableCalibration,
              controller.signal,
              true,
              countingMode
            );
      setCurrentJob(response);
      activeJobIdRef.current = response.job_id;
      setActiveFrameIndex(0);
      setSearchParams({ job_id: response.job_id });

      if (response.status === 'queued' || response.status === 'running') {
        startPollingJob(response.job_id);
      } else {
        loadWorkspaceContext();
      }
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Inference job submission failed.';
      setSubmitError(message);
    } finally {
      setIsSubmitting(false);
    }
  };

  // Submit Verified Local Sample Video
  const handleRunSample = async (sampleId: string) => {
    setIsSubmitting(true);
    setSubmitError(null);
    setCancelError(null);
    try {
      const response = await apiClient.submitSampleInference({
        sample_id: sampleId,
        enable_calibration: enableCalibration,
        enable_density_estimation: countingMode !== 'discrete_tracking',
        counting_mode: countingMode,
      });
      setCurrentJob(response);
      activeJobIdRef.current = response.job_id;
      setActiveFrameIndex(0);
      setSearchParams({ job_id: response.job_id });
      if (response.status === 'queued' || response.status === 'running') {
        startPollingJob(response.job_id);
      } else {
        loadWorkspaceContext();
      }
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Failed to start sample inference.';
      setSubmitError(message);
    } finally {
      setIsSubmitting(false);
    }
  };

  // Cancel Inference Job
  const handleCancelJob = async () => {
    if (!currentJob || isCancelling) return;

    setIsCancelling(true);
    setCancelError(null);
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }

    try {
      const cancelled = await apiClient.cancelJob(currentJob.job_id);
      setCurrentJob(cancelled);
      loadWorkspaceContext();
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Failed to cancel inference job.';
      setCancelError(message);
    } finally {
      setIsCancelling(false);
    }
  };

  useEffect(() => {
    return () => {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }
    };
  }, []);

  const handleCopyJobId = async () => {
    if (!currentJob?.job_id) return;
    try {
      await navigator.clipboard.writeText(currentJob.job_id);
      setCopiedId(true);
      setTimeout(() => setCopiedId(false), 2000);
    } catch {
      setCopiedId(false);
    }
  };

  const handleResetWorkflow = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    setCurrentJob(null);
    setSelectedFile(null);
    setValidationError(null);
    setSubmitError(null);
    setCancelError(null);
    setActiveFrameIndex(0);
    setSearchParams(new URLSearchParams());
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const isJobActive = currentJob?.status === 'queued' || currentJob?.status === 'running';
  const timeline = currentJob?.result?.timeline || [];
  const metadata = currentJob?.result?.metadata;
  const fps = metadata?.fps || 30;
  const activeFrameEntry = timeline[activeFrameIndex] || null;
  const activeDetectorLabel =
    metadata?.detector_model ||
    systemDiagnostics?.detector_model ||
    'YOLOv8s';
  const activeDetectorImgsz =
    metadata?.detector_imgsz ?? systemDiagnostics?.detector_imgsz ?? null;
  const rawTrackerLabel =
    metadata?.tracker_type ||
    systemDiagnostics?.tracker_type ||
    'BoT-SORT';
  const activeTrackerLabel = rawTrackerLabel.toLowerCase().includes('botsort')
    ? 'BoT-SORT'
    : rawTrackerLabel;
  const pipelineStackLabel = `${activeDetectorLabel}${activeDetectorImgsz ? `@${activeDetectorImgsz}` : ''} + ${activeTrackerLabel} + CSRNet`;

  return (
    <div
      className="inference-page"
      role="region"
      aria-label="Crowd Inference Engine"
      data-testid="inference-page"
    >
      <header className="inference-header">
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: '12px' }}>
          <div>
            <h1>Crowd Inference &amp; Risk Prediction</h1>
            <p data-testid="inference-pipeline-subtitle">
              Upload crowd footage (.mp4, .avi) or run a verified local sample through{' '}
              <strong>{pipelineStackLabel}</strong> and inspect synchronized annotated playback,
              timeline metrics, and telemetry exports.
            </p>
          </div>
          {recentJobs.length > 0 && (
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <select
                className="select"
                aria-label="Inspect persisted job"
                value={currentJob?.job_id || ''}
                onChange={(e) => {
                  const id = e.target.value;
                  if (id) setSearchParams({ job_id: id });
                }}
              >
                <option value="">Inspect Persisted Job ({recentJobs.length})...</option>
                {recentJobs.slice(0, 20).map((j) => (
                  <option key={j.job_id} value={j.job_id}>
                    {(j.source_filename || j.job_id.slice(0, 12))} [{j.status}]
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>
      </header>

      {/* Global Submission or Execution Error Banner */}
      {(submitError || (currentJob?.status === 'failed' && currentJob.error)) && (
        <div className="alert-banner error" role="alert" aria-live="assertive">
          <svg className="alert-icon" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"
            />
          </svg>
          <div className="alert-content">
            <strong>Error: </strong>
            <span>{submitError || currentJob?.error || 'Inference execution failed.'}</span>
          </div>
        </div>
      )}

      {/* Cancellation Error Banner */}
      {cancelError && (
        <div className="alert-banner error" role="alert" aria-live="polite">
          <div className="alert-content">
            <strong>Cancellation Notice: </strong>
            <span>{cancelError}</span>
          </div>
        </div>
      )}

      {/* Success Banner when Inference is Completed */}
      {currentJob?.status === 'completed' && (
        <div className="alert-banner success" role="status" aria-live="polite" data-testid="job-state-completed">
          <div className="alert-content">
            <strong>Inference Completed Successfully!</strong>
            {currentJob.result?.output_video_path && (
              <div style={{ marginTop: '4px', fontSize: '12px', fontFamily: 'var(--font-mono)' }}>
                Annotated video output: <code>{currentJob.result.output_video_path}</code>
              </div>
            )}
            <div style={{ marginTop: '4px', fontSize: '12px' }}>
              Generated telemetry timeline with {timeline.length} sampled frames analyzed.
            </div>
            <div className="alert-actions">
              <button
                type="button"
                className="banner-action-btn"
                onClick={() => navigate('/dashboard?job_id=' + currentJob.job_id)}
                aria-label="View Results in Dashboard"
                data-testid="view-in-dashboard-button"
              >
                View Results in Dashboard
              </button>
              <a
                href={apiClient.getVideoUrl(currentJob.job_id)}
                download={`annotated_${currentJob.job_id}.mp4`}
                className="banner-secondary-btn"
              >
                ⬇ Download MP4
              </a>
              <a
                href={apiClient.getExportCsvUrl(currentJob.job_id)}
                download={`crowddna_${currentJob.job_id}.csv`}
                className="banner-secondary-btn"
              >
                ⬇ Export CSV
              </a>
              <a
                href={apiClient.getExportJsonUrl(currentJob.job_id)}
                download={`crowddna_${currentJob.job_id}.json`}
                className="banner-secondary-btn"
              >
                ⬇ Export JSON
              </a>
              {currentJob.result?.has_mot_predictions ||
              (currentJob.result?.mot_predictions && currentJob.result.mot_predictions.length > 0) ? (
                <a
                  href={apiClient.getExportMotUrl(currentJob.job_id)}
                  download={`crowddna_${currentJob.job_id}_mot.txt`}
                  className="banner-secondary-btn"
                >
                  ⬇ Export MOT (.txt)
                </a>
              ) : (
                <span
                  className="banner-secondary-btn"
                  aria-disabled="true"
                  style={{ opacity: 0.55, cursor: 'not-allowed' }}
                >
                  MOT Unavailable
                </span>
              )}
              <Link
                to={`/analytics?job_id=${encodeURIComponent(currentJob.job_id)}`}
                className="banner-secondary-btn"
              >
                Open Analytics
              </Link>
              <button
                type="button"
                className="banner-secondary-btn"
                onClick={handleResetWorkflow}
                aria-label="Submit another video"
              >
                New Analysis
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Upload and Configuration Form */}
      <form onSubmit={handleSubmit} className="inference-section-card" noValidate>
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: '10px' }}>
          <h2 className="section-title">1. Video Upload &amp; Pipeline Configuration</h2>
          <span className="badge badge-neutral">POST /inference • MAX 200 MB</span>
        </div>

        {/* Drag and Drop Zone */}
        <div
          className={`dropzone ${isDragging ? 'dragging' : ''}`}
          onDragEnter={handleDragEnter}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          tabIndex={0}
          role="button"
          aria-label="Drag and drop video file zone, or press Enter to browse files"
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".mp4,.avi,video/mp4,video/x-msvideo"
            onChange={handleInputChange}
            style={{ display: 'none' }}
            data-testid="video-file-input"
          />

          <svg className="dropzone-icon" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden="true">
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={1.5}
              d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"
            />
          </svg>

          <p className="dropzone-text">
            Drag and drop your video file here, or <span className="dropzone-browse">browse</span>
          </p>
          <span className="dropzone-hint">
            Accepted formats: <strong>.mp4, .avi</strong> &bull; Maximum file size: <strong>200 MB</strong>
          </span>
        </div>

        {/* Validation Error Message */}
        {validationError && (
          <div
            className="alert-banner error"
            role="alert"
            aria-live="assertive"
            data-testid="file-validation-error"
          >
            <div className="alert-content">{validationError}</div>
          </div>
        )}

        {/* Selected File Details Box */}
        {selectedFile && !validationError && (
          <div className="selected-file-box" data-testid="selected-file-box">
            <div className="file-info">
              <div className="file-details">
                <span className="file-name" title={selectedFile.name}>
                  {selectedFile.name}
                </span>
                <span className="file-size">{formatFileSize(selectedFile.size)}</span>
              </div>
            </div>
            <button
              type="button"
              className="file-remove-btn"
              onClick={handleClearFile}
              aria-label="Remove selected file"
            >
              Remove
            </button>
          </div>
        )}

        {/* Counting Strategy Selector */}
        <div className="calibration-container">
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <label htmlFor="counting-mode-select" className="calibration-title">
              Crowd Perception &amp; Counting Strategy
            </label>
            <span className="calibration-desc">
              Choose the active pedestrian counting and density estimation mode executed by the CrowdDNA backend ({activeDetectorLabel} + {activeTrackerLabel}).
            </span>
            <select
              id="counting-mode-select"
              value={countingMode}
              onChange={(e) => setCountingMode(e.target.value as CountingModeType)}
              data-testid="counting-mode-select"
              className="select"
              style={{ maxWidth: '520px' }}
            >
              <option value="discrete_tracking">Discrete Tracking (YOLOv8s + BoT-SORT) — Sparse / Open Scenes</option>
              <option value="hybrid">Density-Assisted Hybrid (YOLOv8s + BoT-SORT + CSRNet) — Dense / Occluded</option>
              <option value="standalone_density">Standalone Density (CSRNet Continuous VGG) — High Density Surveillance</option>
            </select>
          </div>
        </div>

        {/* Metric Calibration Toggle Switch */}
        <div className="calibration-container">
          <label className="calibration-toggle-row" htmlFor="metric-calibration-switch">
            <div className="calibration-label-group">
              <span className="calibration-title" id="calibration-label">
                Enable Ground-Plane Metric Calibration
              </span>
              <span className="calibration-desc">
                Requests physical metric projection (meters, ped/m², m/s). Note: unless verified ground-control points are configured on the server, the backend enforces fail-closed Mode A (IMAGE_PROXY).
              </span>
            </div>
            <div className="switch">
              <input
                id="metric-calibration-switch"
                type="checkbox"
                role="switch"
                aria-checked={enableCalibration}
                aria-labelledby="calibration-label"
                checked={enableCalibration}
                onChange={(e) => setEnableCalibration(e.target.checked)}
                data-testid="calibration-toggle"
              />
              <span className="slider"></span>
            </div>
          </label>
        </div>

        {/* Submit Row */}
        <div className="submit-action-row">
          <button
            type="submit"
            className="submit-btn"
            disabled={viewer || !selectedFile || Boolean(validationError) || isSubmitting || isJobActive}
            aria-busy={isSubmitting}
            data-testid="submit-inference-btn"
          >
            {isSubmitting ? (
              <>
                <span className="spinner" aria-hidden="true"></span>
                <span>Submitting Video...</span>
              </>
            ) : (
              <span>Submit Inference Job</span>
            )}
          </button>

          {samples.length > 0 && (
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '8px' }}>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--color-text-secondary)' }}>
                OR RUN VERIFIED SAMPLE:
              </span>
              {samples.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={viewer || isSubmitting || isJobActive}
                  onClick={() => handleRunSample(s.id)}
                  data-testid={`run-sample-${s.id}`}
                >
                  ▶ {s.filename} ({s.size_mb} MB)
                </button>
              ))}
            </div>
          )}
        </div>
      </form>

      {/* Live Asynchronous Job Tracking Card */}
      {currentJob && (
        <section className="tracking-card" aria-label="Inference Job Tracking" data-testid="job-tracking-card">
          <div className="tracking-header">
            <div className="tracking-header-left">
              <h2 className="tracking-title">
                2. Inference Job Status {currentJob.source_filename ? `• ${currentJob.source_filename}` : ''}
              </h2>
              <div className="job-id-row">
                <span>Job ID:</span>
                <span className="job-id-code" data-testid="job-id-display">{currentJob.job_id}</span>
                <button
                  type="button"
                  className="copy-btn"
                  onClick={handleCopyJobId}
                  aria-label="Copy Job ID"
                >
                  {copiedId ? 'Copied!' : 'Copy'}
                </button>
              </div>
            </div>

            <div
              className={`status-badge ${currentJob.status}`}
              role="status"
              aria-label={`Job status: ${currentJob.status}`}
              data-testid="job-status-badge"
            >
              {currentJob.status === 'running' && <span className="spinner" aria-hidden="true"></span>}
              <span>{currentJob.status}</span>
            </div>
          </div>

          <div className="timestamps-grid">
            <div className="timestamp-item">
              <span className="timestamp-label">Created At</span>
              <span className="timestamp-value" data-testid="timestamp-created">
                {formatTimestamp(currentJob.created_at)}
              </span>
            </div>
            <div className="timestamp-item">
              <span className="timestamp-label">Started At</span>
              <span className="timestamp-value" data-testid="timestamp-started">
                {currentJob.started_at ? formatTimestamp(currentJob.started_at) : 'Pending worker pickup'}
              </span>
            </div>
            <div className="timestamp-item">
              <span className="timestamp-label">Finished At</span>
              <span className="timestamp-value" data-testid="timestamp-finished">
                {currentJob.completed_at
                  ? formatTimestamp(currentJob.completed_at)
                  : isJobActive
                  ? 'Processing in background...'
                  : '—'}
              </span>
            </div>
          </div>

          <div className="tracking-footer">
            <div className="polling-indicator">
              {isJobActive && (
                <>
                  <span className="spinner" aria-hidden="true"></span>
                  <span>Live telemetry polling active (1.0s interval)...</span>
                </>
              )}
            </div>

            {isJobActive && (
              <button
                type="button"
                className="cancel-job-btn"
                onClick={handleCancelJob}
                disabled={viewer || isCancelling}
                aria-busy={isCancelling}
                data-testid="cancel-job-btn"
              >
                {isCancelling ? 'Cancelling Job...' : 'Cancel Job'}
              </button>
            )}

            {currentJob.status === 'completed' && (
              <Link
                to={`/dashboard?job_id=${encodeURIComponent(currentJob.job_id)}`}
                className="banner-action-btn"
                aria-label="Go to Dashboard"
              >
                Go to Dashboard &rarr;
              </Link>
            )}
          </div>
        </section>
      )}

      {/* Integrated Completed Results Workspace */}
      {currentJob?.status === 'completed' && timeline.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }} data-testid="completed-results-workspace">
          {/* A. Prominent Analysis Summary Hero — immediate clarity on findings, mode & scope */}
          <AnalysisSummaryHero
            job={currentJob}
            onJumpToFrame={setActiveFrameIndex}
            onJumpToVideo={() => {
              videoEvidenceRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }}
          />

          <CalibrationBanner
            calibration={currentJob.result?.calibration}
            modelInfo={currentJob.result?.model_info}
          />

          {/* B. Primary Video Evidence & Synchronized Timeline */}
          <div ref={videoEvidenceRef} style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            <OutputVideoCard
              outputVideoPath={currentJob.result?.output_video_path}
              jobId={currentJob.job_id}
              timeline={timeline}
              fps={fps}
              metadata={metadata}
              motPredictions={currentJob.result?.mot_predictions}
              activeFrameIndex={activeFrameIndex}
              onFrameScrub={setActiveFrameIndex}
              hasSourceVideo={Boolean(
                currentJob.result?.has_source_video || currentJob.result?.source_video_path
              )}
              hasMotTracks={Boolean(
                currentJob.result?.has_mot_predictions ||
                  (currentJob.result?.mot_predictions && currentJob.result.mot_predictions.length > 0)
              )}
            />

            <RiskTimeline
              timeline={timeline}
              fps={fps}
              activeFrameIndex={activeFrameIndex}
              onSelectFrame={setActiveFrameIndex}
            />
          </div>

          {/* C. Macroscopic Scene Flow Assessment & Confidence Provenance */}
          <RegionRiskBreakdown
            activeFrameEntry={activeFrameEntry}
            frameIndex={activeFrameIndex}
            fps={fps}
            isCalibrated={Boolean(currentJob.result?.calibration?.is_calibrated)}
            modelName={currentJob.result?.model_info?.name}
          />

          {/* D. Categorized Telemetry & 6-Part Scientific Indicator Explanations */}
          <CrowdIntelligenceCard
            activeFrameEntry={activeFrameEntry}
            frameIndex={activeFrameIndex}
            fps={fps}
            metadata={metadata}
          />

          {/* E. Collapsible Technical Stream Metadata (progressive disclosure) */}
          <details
            className="card"
            style={{ padding: '14px 18px' }}
          >
            <summary
              style={{
                cursor: 'pointer',
                fontFamily: 'var(--font-mono)',
                fontSize: '12px',
                fontWeight: 700,
                color: 'var(--color-ink)',
              }}
            >
              Technical Stream Metadata ({metadata ? `${metadata.width}×${metadata.height} • ${metadata.fps.toFixed(1)} FPS • ${metadata.frame_count} frames` : 'Expand'})
            </summary>
            <div style={{ marginTop: '14px' }}>
              <VideoMetadataCard metadata={metadata} />
            </div>
          </details>
        </div>
      )}
    </div>
  );
}
