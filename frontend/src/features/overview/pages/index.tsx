import { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { apiClient } from '../../../api/client';
import type {
  HealthStatus,
  JobResponse,
  ReadyStatus,
  SystemDiagnosticsResponse,
} from '../../../api/types';
import { SubBar } from '../../../components/layout/SubBar';
import { MetricCard } from '../../../components/ui/MetricCard';
import { StatusBadge } from '../../../components/ui/StatusBadge';

interface PipelineStageSpec {
  step: string;
  title: string;
  status: 'IMPLEMENTED' | 'EXPERIMENTAL' | 'CALIBRATION-GATED';
  module: string;
  whatItDoes: string;
  whatItOutputs: string;
}

const PIPELINE_STAGES: PipelineStageSpec[] = [
  {
    step: '01',
    title: 'Video Ingestion & Frame Sampling',
    status: 'IMPLEMENTED',
    module: 'crowdflow_dna/ingestion/video_loader.py',
    whatItDoes:
      'Validates MP4/AVI uploads (up to backend limit), extracts stream metadata (FPS, resolution, frame count), and samples frames cleanly for bounded memory.',
    whatItOutputs: 'Decoded BGR frames and VideoMetadataDTO.',
  },
  {
    step: '02',
    title: 'YOLOv8n Pedestrian Detection',
    status: 'IMPLEMENTED',
    module: 'crowdflow_dna/detection/detector.py',
    whatItDoes:
      'Detects individual persons (COCO class 0) per sampled frame using Ultralytics YOLOv8n with configurable confidence thresholding.',
    whatItOutputs: 'Per-frame pedestrian bounding boxes and raw detection counts.',
  },
  {
    step: '03',
    title: 'Two-Stage ByteTrack Multi-Object Tracking',
    status: 'IMPLEMENTED',
    module: 'crowdflow_dna/tracking/tracker.py',
    whatItDoes:
      'Associates detections across sampled frames using Kalman constant-velocity filtering and two-stage IoU matching with boundary-exit grace handling.',
    whatItOutputs: 'Persistent track IDs, cumulative unique identities, and image-space motion vectors.',
  },
  {
    step: '04',
    title: 'CSRNet Continuous Density & Hybrid Gating',
    status: 'IMPLEMENTED',
    module: 'crowdflow_dna/density/csrnet.py • measurement/counter.py',
    whatItDoes:
      'In standalone_density or hybrid mode, runs VGG-16 + dilated CNN density regression (CSRNet) when scenes become crowded or occluded, compensating for 2D detector saturation.',
    whatItOutputs: 'Continuous headcount integral (density_map_count) and gated hybrid count.',
  },
  {
    step: '05',
    title: 'Spatial Measurement & 8 Macro Indicators',
    status: 'EXPERIMENTAL',
    module: 'crowdflow_dna/measurement/ • indicators/engine.py',
    whatItDoes:
      'Computes bounding-box coverage proxy, flow alignment order parameter, stagnation/counterflow ratios, and 8 deterministic heuristic indicators. Physical ped/m² and m/s require verified ground-plane calibration.',
    whatItOutputs: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC indicator states & Mode A IMAGE_PROXY / Mode B PHYSICAL metrics.',
  },
  {
    step: '06',
    title: 'Annotated MP4 Rendering & Exports',
    status: 'IMPLEMENTED',
    module: 'crowdflow_dna/rendering/ • api/routes/inference.py',
    whatItDoes:
      'Encodes annotated MP4 playback via FFmpeg and persists job JSON artifacts under data/jobs/ for scrubbing, CSV/JSON export, and historical audit.',
    whatItOutputs: 'Playable annotated.mp4, 17-column CSV telemetry, and full JSON job payload.',
  },
];

export default function OverviewPage() {
  const navigate = useNavigate();
  const [selectedStageIdx, setSelectedStageIdx] = useState<number>(0);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [ready, setReady] = useState<ReadyStatus | null>(null);
  const [diag, setDiag] = useState<SystemDiagnosticsResponse | null>(null);
  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [selectedShowcaseId, setSelectedShowcaseId] = useState<string>('');
  const [showcaseDetails, setShowcaseDetails] = useState<JobResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [backendError, setBackendError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setBackendError(null);

    Promise.all([
      apiClient.getHealth().catch(() => null),
      apiClient.getReady().catch(() => null),
      apiClient.getSystemDiagnostics().catch(() => null),
      apiClient.listJobs().catch(() => null),
    ])
      .then(([hRes, rRes, dRes, jRes]) => {
        if (!active) return;
        if (!hRes && !rRes && !dRes) {
          setBackendError(
            'CrowdDNA FastAPI backend is not reachable. Start the backend via `python run_app.py` to analyze videos and inspect persisted jobs.'
          );
        }
        setHealth(hRes);
        setReady(rRes);
        setDiag(dRes);
        const list = jRes || [];
        setJobs(list);
        const completedWithVideo = list.find(
          (j) => j.status === 'completed' && j.result?.output_video_path
        );
        if (completedWithVideo) {
          setSelectedShowcaseId(completedWithVideo.job_id);
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  const completedJobs = jobs.filter((j) => j.status === 'completed');
  const showcaseJob =
    completedJobs.find((j) => j.job_id === selectedShowcaseId) || completedJobs[0] || null;
  const showcaseId = showcaseJob?.job_id;
  useEffect(() => {
    if (!showcaseId) return;
    const controller = new AbortController();
    apiClient.getJob(showcaseId, controller.signal).then((job) => {
      if (!controller.signal.aborted) setShowcaseDetails(job);
    }).catch(() => {});
    return () => controller.abort();
  }, [showcaseId]);
  const availableCheckpoints = (diag?.checkpoints || []).filter((c) => c.exists);
  const activeStage = PIPELINE_STAGES[selectedStageIdx];

  const showcaseTimeline = (showcaseDetails?.job_id === showcaseId
    ? showcaseDetails?.result?.timeline
    : showcaseJob?.result?.timeline) || [];
  const peakCount = showcaseTimeline.reduce((max, entry) => {
    const c =
      entry.density_assisted_count ??
      entry.pedestrian_count ??
      entry.active_tracks ??
      0;
    return Math.max(max, c);
  }, 0);
  const latestEntry = showcaseTimeline[showcaseTimeline.length - 1];

  return (
    <div data-testid="overview-page" style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      <SubBar
        breadcrumbs={['CROWDNA', 'PRODUCT OVERVIEW']}
        title="CROWDNA // VIDEO-BASED CROWD INTELLIGENCE"
        stationName={diag?.device?.gpu_name || 'LOCAL WORKSTATION'}
        runtimeInfo={
          diag?.device
            ? `PYTORCH ${diag.device.torch_version} • ${diag.device.selected_device.toUpperCase()}`
            : 'CONNECTING...'
        }
        syncInfo={health?.status === 'healthy' ? 'BACKEND ONLINE' : 'OFFLINE'}
        actions={
          <>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => navigate('/history')}
            >
              Job History ({jobs.length})
            </button>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => navigate('/video-analysis')}
              data-testid="overview-analyze-cta"
            >
              Analyze a Video
            </button>
          </>
        }
      />

      {backendError && (
        <div className="callout callout-critical" role="alert">
          <strong>Backend Offline:</strong> {backendError}
        </div>
      )}

      {/* Hero Product Story Section */}
      <section
        className="card"
        style={{
          padding: '28px',
          backgroundColor: 'var(--color-canvas)',
          borderLeft: '4px solid var(--color-primary)',
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
          gap: '24px',
          alignItems: 'center',
        }}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', alignItems: 'center' }}>
            <span className="badge badge-dark">LOCAL-FIRST COMPUTER VISION</span>
            <span className="badge badge-warning">SCIENTIFICALLY GROUNDED</span>
          </div>

          <h2
            style={{
              margin: 0,
              fontSize: '28px',
              lineHeight: 1.15,
              color: 'var(--color-ink)',
              fontWeight: 700,
            }}
          >
            Understand Pedestrian Density, Flow &amp; Occlusion From Real Crowd Video
          </h2>

          <p style={{ margin: 0, fontSize: '14px', lineHeight: 1.6, color: 'var(--color-text-secondary)' }}>
            Standard object detectors lose pedestrians when crowds compress and people occlude one another.
            CrowdDNA pairs <strong>YOLOv8n + Two-Stage ByteTrack</strong> for individual trajectories with{' '}
            <strong>CSRNet continuous density estimation</strong> for high-density scenes, rendering annotated
            footage and exporting frame-by-frame crowd telemetry locally on your workstation.
          </p>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '10px', marginTop: '4px' }}>
            <button
              type="button"
              className="btn btn-primary btn-lg"
              onClick={() => navigate('/video-analysis')}
            >
              Upload or Run Sample Video
            </button>
            <Link to="/models" className="btn btn-secondary btn-lg">
              Inspect Real Models &amp; Hardware
            </Link>
          </div>
        </div>

        {/* What CrowdDNA Extracts & Scientific Honesty Box */}
        <div
          style={{
            backgroundColor: 'var(--color-surface)',
            border: '1px solid var(--color-border)',
            padding: '18px',
            display: 'flex',
            flexDirection: 'column',
            gap: '12px',
          }}
        >
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', fontWeight: 700, color: 'var(--color-ink)' }}>
            WHAT THIS SYSTEM EXTRACTS VS. EXPERIMENTAL BOUNDARIES
          </div>
          <ul
            style={{
              margin: 0,
              paddingLeft: '18px',
              fontSize: '13px',
              lineHeight: 1.55,
              color: 'var(--color-text-secondary)',
              display: 'flex',
              flexDirection: 'column',
              gap: '6px',
            }}
          >
            <li>
              <strong style={{ color: 'var(--color-ink)' }}>Implemented:</strong> MP4/AVI ingestion, YOLOv8n detection, ByteTrack IDs, CSRNet density maps, annotated MP4 rendering, CSV/JSON exports.
            </li>
            <li>
              <strong style={{ color: 'var(--color-ink)' }}>Experimental Heuristic:</strong> Eight crowd-flow indicators and scene risk classifications are deterministic heuristics labeled{' '}
              <code>UNVALIDATED_EXPERIMENTAL_HEURISTIC</code> (never stampede/panic prediction).
            </li>
            <li>
              <strong style={{ color: 'var(--color-ink)' }}>Calibration-Gated:</strong> Without verified 4-point ground control points, jobs run in <strong>Mode A (IMAGE_PROXY)</strong> rather than inventing physical meters/m².
            </li>
          </ul>
        </div>
      </section>

      {/* Real System Diagnostics KPI Band */}
      <div className="grid-4">
        <MetricCard
          label="Backend Service"
          value={loading ? '...' : health?.status === 'healthy' ? 'ONLINE' : 'OFFLINE'}
          unit={health?.version ? `API v${health.version}` : ''}
          subtext="Live HTTP response from FastAPI GET /health"
          trendText={ready?.status ? ready.status.toUpperCase() : 'UNAVAILABLE'}
          trendType={health?.status === 'healthy' ? 'positive' : 'negative'}
          accentPercent={health?.status === 'healthy' ? 100 : 20}
          accentColor={health?.status === 'healthy' ? '#10B981' : '#EF4444'}
        />

        <MetricCard
          label="Compute Device"
          value={
            loading
              ? '...'
              : (diag?.device?.selected_device || ready?.device || 'unknown').toUpperCase()
          }
          unit={diag?.device?.cuda_build ? `CUDA ${diag.device.cuda_build}` : ''}
          subtext={diag?.device?.gpu_name || diag?.device?.reason || 'Probed via crowdflow_dna/device.py'}
          trendText={diag?.device?.selected_device?.startsWith('cuda') ? 'GPU VERIFIED' : 'CPU SAFE'}
          trendType={diag?.device?.selected_device?.startsWith('cuda') ? 'positive' : 'warning'}
          accentPercent={100}
          accentColor={diag?.device?.selected_device?.startsWith('cuda') ? '#10B981' : '#FEAE0F'}
        />

        <MetricCard
          label="Local Model Artifacts"
          value={diag ? `${availableCheckpoints.length} / ${diag.checkpoints.length}` : '—'}
          unit="ON DISK"
          subtext={
            availableCheckpoints.length > 0
              ? availableCheckpoints.map((c) => c.id).join(', ')
              : 'Checked via GET /system/diagnostics'
          }
          trendText={availableCheckpoints.length > 0 ? 'VERIFIED' : 'MISSING'}
          trendType={availableCheckpoints.length > 0 ? 'positive' : 'warning'}
          accentPercent={
            diag && diag.checkpoints.length > 0
              ? (availableCheckpoints.length / diag.checkpoints.length) * 100
              : 0
          }
        />

        <MetricCard
          label="Persisted Analysis Jobs"
          value={loading ? '...' : completedJobs.length}
          unit={`/ ${jobs.length} TOTAL`}
          subtext="Stored under data/jobs/ and accessible across History, Analytics & Spatial"
          trendText="REAL DISK JOBS"
          trendType="neutral"
          accentPercent={jobs.length > 0 ? (completedJobs.length / jobs.length) * 100 : 0}
          accentColor="#0284C7"
        />
      </div>

      {/* Interactive 6-Stage Processing Pipeline Walkthrough */}
      <section className="card" aria-labelledby="pipeline-walkthrough-heading">
        <div className="card-header">
          <div>
            <h2 id="pipeline-walkthrough-heading" className="card-title">
              How CrowdDNA Analyzes Video (Actual M4 Pipeline)
            </h2>
            <p style={{ margin: '4px 0 0', fontSize: '12px', color: 'var(--color-text-secondary)' }}>
              Select any stage to inspect its exact module, processing role, and output artifacts.
            </p>
          </div>
          <span className="badge badge-neutral">6 STAGES IN crowdflow_dna/pipeline.py</span>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
            gap: '8px',
            marginBottom: '16px',
          }}
        >
          {PIPELINE_STAGES.map((st, idx) => {
            const isActive = idx === selectedStageIdx;
            return (
              <button
                key={st.step}
                type="button"
                onClick={() => setSelectedStageIdx(idx)}
                style={{
                  textAlign: 'left',
                  padding: '12px',
                  border: isActive ? '2px solid var(--color-primary)' : '1px solid var(--color-border)',
                  backgroundColor: isActive ? 'var(--color-surface-bright)' : 'var(--color-surface)',
                  cursor: 'pointer',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '6px',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', fontWeight: 700, color: 'var(--color-text-secondary)' }}>
                    STAGE {st.step}
                  </span>
                  <StatusBadge
                    status={st.status}
                    variant={st.status === 'IMPLEMENTED' ? 'safe' : 'warning'}
                    showDot={false}
                  />
                </div>
                <div style={{ fontSize: '13px', fontWeight: 700, color: 'var(--color-ink)' }}>
                  {st.title}
                </div>
              </button>
            );
          })}
        </div>

        <div
          style={{
            backgroundColor: 'var(--color-surface)',
            border: '1px solid var(--color-border)',
            padding: '16px',
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))',
            gap: '16px',
          }}
        >
          <div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--color-text-secondary)' }}>
              STAGE {activeStage.step} IMPLEMENTATION • <code>{activeStage.module}</code>
            </div>
            <h3 style={{ margin: '6px 0', fontSize: '16px', color: 'var(--color-ink)' }}>
              {activeStage.title}
            </h3>
            <p style={{ margin: 0, fontSize: '13px', color: 'var(--color-text-secondary)', lineHeight: 1.5 }}>
              {activeStage.whatItDoes}
            </p>
          </div>
          <div style={{ backgroundColor: 'var(--color-canvas)', border: '1px solid var(--color-border)', padding: '12px' }}>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', fontWeight: 700, color: 'var(--color-text-secondary)', marginBottom: '6px' }}>
              EXTRACTED OUTPUTS
            </div>
            <div style={{ fontSize: '13px', color: 'var(--color-ink)', lineHeight: 1.5 }}>
              {activeStage.whatItOutputs}
            </div>
          </div>
        </div>
      </section>

      {/* Verified Real Inference Showcase */}
      <section className="card" aria-labelledby="verified-showcase-heading">
        <div className="card-header">
          <div>
            <h2 id="verified-showcase-heading" className="card-title">
              Verified Persisted Analysis Output
            </h2>
            <p style={{ margin: '4px 0 0', fontSize: '12px', color: 'var(--color-text-secondary)' }}>
              Actual annotated video and frame telemetry loaded directly from your persisted M4 job storage.
            </p>
          </div>

          {completedJobs.length > 0 && (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', alignItems: 'center' }}>
              <select
                className="select"
                aria-label="Select persisted job to preview"
                value={showcaseJob?.job_id || ''}
                onChange={(e) => setSelectedShowcaseId(e.target.value)}
              >
                {completedJobs.slice(0, 12).map((j) => (
                  <option key={j.job_id} value={j.job_id}>
                    {j.source_filename || j.job_id.slice(0, 12)} ({j.counting_mode || j.result?.timeline?.[0]?.estimation_method || 'run'})
                  </option>
                ))}
              </select>
              {showcaseJob && (
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => navigate(`/video-analysis?job_id=${encodeURIComponent(showcaseJob.job_id)}`)}
                >
                  Open Full Workspace →
                </button>
              )}
            </div>
          )}
        </div>

        {showcaseJob ? (
          <div className="grid-split">
            <div style={{ backgroundColor: 'var(--color-viewport-bg)', border: '1px solid var(--color-viewport-border)' }}>
              <video
                key={showcaseJob.job_id}
                src={apiClient.getVideoUrl(showcaseJob.job_id)}
                controls
                playsInline
                muted
                preload="metadata"
                style={{ width: '100%', maxHeight: '380px', display: 'block', objectFit: 'contain' }}
              />
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <div style={{ backgroundColor: 'var(--color-surface)', border: '1px solid var(--color-border)', padding: '14px' }}>
                <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--color-text-secondary)' }}>
                  JOB ID: <strong>{showcaseJob.job_id}</strong>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px', marginTop: '12px', fontFamily: 'var(--font-mono)', fontSize: '12px' }}>
                  <div>
                    <div style={{ fontSize: '10px', color: 'var(--color-text-secondary)' }}>RESOLUTION</div>
                    <strong>
                      {showcaseJob.result?.metadata?.width || '—'}×{showcaseJob.result?.metadata?.height || '—'} @{' '}
                      {showcaseJob.result?.metadata?.fps?.toFixed(1) || '—'} FPS
                    </strong>
                  </div>
                  <div>
                    <div style={{ fontSize: '10px', color: 'var(--color-text-secondary)' }}>PEAK OBSERVED COUNT</div>
                    <strong>{peakCount} peds</strong>
                  </div>
                  <div>
                    <div style={{ fontSize: '10px', color: 'var(--color-text-secondary)' }}>DENSITY MODE</div>
                    <strong>{latestEntry?.density_mode || 'IMAGE_PROXY'}</strong>
                  </div>
                  <div>
                    <div style={{ fontSize: '10px', color: 'var(--color-text-secondary)' }}>ESTIMATION METHOD</div>
                    <strong>{latestEntry?.estimation_method || 'DISCRETE_TRACK'}</strong>
                  </div>
                </div>
              </div>

              <div className="callout callout-warning" style={{ fontSize: '12px' }}>
                <strong>Indicator Status: UNVALIDATED_EXPERIMENTAL_HEURISTIC</strong>
                <span>
                  {latestEntry?.indicators?.length
                    ? `${latestEntry.indicators.length} macro indicators evaluated on sampled frame #${latestEntry.frame_index}.`
                    : 'Inspect the full job workspace to scrub sampled frames and evidence.'}
                </span>
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
                <a
                  href={apiClient.getExportCsvUrl(showcaseJob.job_id)}
                  className="btn btn-secondary btn-sm"
                  download
                >
                  Download Real CSV
                </a>
                <a
                  href={apiClient.getExportJsonUrl(showcaseJob.job_id)}
                  className="btn btn-secondary btn-sm"
                  download
                >
                  Download Real JSON
                </a>
                <Link
                  to={`/analytics?job_id=${encodeURIComponent(showcaseJob.job_id)}`}
                  className="btn btn-outline btn-sm"
                >
                  View Analytics
                </Link>
              </div>
            </div>
          </div>
        ) : (
          <div style={{ padding: '28px', textAlign: 'center', backgroundColor: 'var(--color-surface)', border: '1px solid var(--color-border)' }}>
            <div style={{ fontWeight: 700, fontSize: '15px', color: 'var(--color-ink)' }}>
              No Persisted Completed Jobs Found Yet
            </div>
            <p style={{ margin: '8px 0 16px', fontSize: '13px', color: 'var(--color-text-secondary)' }}>
              Upload a crowd video or launch one of the local sample videos in Video Analysis to populate real annotated results here.
            </p>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => navigate('/video-analysis')}
            >
              Launch Video Analysis →
            </button>
          </div>
        )}
      </section>
    </div>
  );
}
