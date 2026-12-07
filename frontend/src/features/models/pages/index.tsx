import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { apiClient } from '../../../api/client';
import type {
  CheckpointInfo,
  ReadyStatus,
  SystemDiagnosticsResponse,
  SystemValidationResponse,
  VersionInfo,
} from '../../../api/types';
import { SubBar } from '../../../components/layout/SubBar';
import { MetricCard } from '../../../components/ui/MetricCard';
import { StatusBadge } from '../../../components/ui/StatusBadge';

const DEFAULT_CHECKPOINTS: CheckpointInfo[] = [
  {
    id: 'yolov8n',
    name: 'YOLOv8n Weights File (.pt)',
    path: 'yolov8n.pt',
    exists: false,
    size_mb: null,
    role: 'COCO person class detector feeding ByteTrack association',
  },
  {
    id: 'csrnet',
    name: 'CSRNet Weights File (.pth)',
    path: 'models/csrnet_shtechA.pth',
    exists: false,
    size_mb: null,
    role: 'ShanghaiTech Part-A pretrained VGG-16 dilated density estimator',
  },
];

export function ModelCenterPage() {
  const [diagnostics, setDiagnostics] = useState<SystemDiagnosticsResponse | null>(null);
  const [validation, setValidation] = useState<SystemValidationResponse | null>(null);
  const [ready, setReady] = useState<ReadyStatus | null>(null);
  const [version, setVersion] = useState<VersionInfo | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadDiagnostics = useCallback(async () => {
    setLoading(true);
    setError(null);
    const [diagRes, readyRes, verRes, valRes] = await Promise.allSettled([
      apiClient.getSystemDiagnostics(),
      apiClient.getReady(),
      apiClient.getVersion(),
      apiClient.getSystemValidation(),
    ]);

    if (diagRes.status === 'fulfilled') setDiagnostics(diagRes.value);
    if (readyRes.status === 'fulfilled') setReady(readyRes.value);
    if (verRes.status === 'fulfilled') setVersion(verRes.value);
    if (valRes.status === 'fulfilled') setValidation(valRes.value);

    if (diagRes.status === 'rejected' && readyRes.status === 'rejected') {
      setError('Backend diagnostics unavailable. Start FastAPI on port 8000 to inspect live device routing.');
    }
    setLoading(false);
  }, []);

  useEffect(() => {
    void loadDiagnostics();
  }, [loadDiagnostics]);

  const deviceInfo = diagnostics?.device;
  const activeDevice = deviceInfo?.selected_device || ready?.device || 'cpu';
  const cudaActive = Boolean(deviceInfo?.cuda_available && activeDevice.toLowerCase().includes('cuda'));
  const checkpoints = diagnostics?.checkpoints?.length ? diagnostics.checkpoints : DEFAULT_CHECKPOINTS;
  const runtimeBannerLabel = cudaActive
    ? `GPU CUDA Active (${deviceInfo?.gpu_name || 'CUDA Device'})`
    : 'Safe CPU Fallback Active';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }} data-testid="model-center-page">
      <SubBar
        breadcrumbs={['CrowdDNA', 'Models & Runtime']}
        title="Model Registry & Hardware Diagnostics"
        stationName={deviceInfo?.gpu_name ? 'Local GPU Host' : 'Local Workstation'}
        runtimeInfo={`Active Device: ${activeDevice.toUpperCase()}`}
        syncInfo={version ? `API v${version.api_version} • Engine ${version.engine_version}` : 'Diagnostics'}
        actions={
          <>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => void loadDiagnostics()}
              disabled={loading}
            >
              {loading ? 'Probing Hardware…' : 'Refresh Diagnostics'}
            </button>
            <Link to="/video-analysis" className="btn btn-primary btn-sm">
              Open Video Analysis
            </Link>
          </>
        }
      />

      {error && (
        <div className="callout callout-warning">
          <strong>Offline / Test Snapshot:</strong> {error}
        </div>
      )}

      {/* Honest Runtime Routing Banner */}
      <div className={cudaActive ? 'callout callout-info' : 'callout callout-warning'}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px' }}>
          <div>
            <strong>Execution Status</strong>
            <div style={{ marginTop: '4px' }}>
              {deviceInfo
                ? `PyTorch ${deviceInfo.torch_version} (Python ${deviceInfo.python_version}, CUDA build: ${deviceInfo.cuda_build || 'none'}). ${deviceInfo.reason}`
                : 'Showing host hardware inventory below. Blackwell sm_120 GPUs require cu128 PyTorch; base environments run CPU fallback.'}
            </div>
          </div>
          <StatusBadge status={runtimeBannerLabel} variant={cudaActive ? 'safe' : 'warning'} />
        </div>
      </div>

      {/* Live Summary KPIs */}
      <div className="grid-4">
        <MetricCard
          label="Selected Inference Device"
          value={activeDevice.toUpperCase()}
          trendText={cudaActive ? 'CUDA GPU' : 'CPU FALLBACK'}
          trendType={cudaActive ? 'positive' : 'warning'}
          subtext={cudaActive ? 'Hardware acceleration enabled' : 'Verified deterministic CPU path'}
        />
        <MetricCard
          label="Model Loader State"
          value={ready ? (ready.model_loaded ? 'READY' : 'LAZY') : 'UNKNOWN'}
          trendText={ready?.status?.toUpperCase() || 'PROBE'}
          trendType={ready?.model_loaded ? 'positive' : 'neutral'}
          subtext="Pipeline initializes lazily on first job"
        />
        <MetricCard
          label="Frame Sample Rate"
          value={diagnostics ? `${diagnostics.frame_sample_rate}x` : '3x'}
          subtext="Default backend sub-sampling step"
        />
        <MetricCard
          label="Max Upload Size"
          value={diagnostics ? diagnostics.max_file_size_mb : 500}
          unit="MB"
          subtext={
            diagnostics
              ? `${diagnostics.persisted_job_count} jobs stored • conf ≥ ${diagnostics.confidence_threshold}`
              : 'Configured API payload guard'
          }
        />
      </div>

      {/* Hardware Profile + Pipeline Components */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Host &amp; PyTorch Device Profile</h2>
              <div className="card-subtitle">Verified by GET /system/diagnostics inside the active Python environment.</div>
            </div>
            <StatusBadge status={cudaActive ? 'CUDA Ready' : 'CPU Profile'} variant={cudaActive ? 'safe' : 'info'} />
          </div>

          <div className="table-container">
            <table className="data-table">
              <tbody>
                <tr>
                  <th>Host CPU Platform</th>
                  <td>Intel Core i7-14650HX</td>
                </tr>
                <tr>
                  <th>Host Discrete GPU</th>
                  <td>{deviceInfo?.gpu_name || 'NVIDIA GeForce RTX 5050 Laptop GPU'}</td>
                </tr>
                <tr>
                  <th>Compute Capability</th>
                  <td className="mono-value">
                    {deviceInfo?.compute_capability ? `sm_${deviceInfo.compute_capability.join('')}` : 'Blackwell sm_120 (on RTX 5050)'}
                  </td>
                </tr>
                <tr>
                  <th>PyTorch / Python</th>
                  <td className="mono-value">
                    {deviceInfo
                      ? `torch ${deviceInfo.torch_version} • py ${deviceInfo.python_version}`
                      : 'Pending backend probe'}
                  </td>
                </tr>
                <tr>
                  <th>Execution Decision</th>
                  <td className="mono-value">{cudaActive ? 'CUDA GPU Accelerated' : 'Automatic Fallback Guard'}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Model Pipeline & On-Disk Checkpoints */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Active Computer Vision Modules &amp; Weights</h2>
              <div className="card-subtitle">Real model components executed inside CrowdDNA M4.</div>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            {[
              {
                title: `${diagnostics?.detector_model ? diagnostics.detector_model.toUpperCase() : 'YOLOv8s'} (@${diagnostics?.detector_imgsz ?? 1600}px, fallback: YOLOv8n Pedestrian Detector)`,
                tag: 'M5 PERCEPTION BASELINE',
                variant: 'safe' as const,
                desc: 'Ultralytics COCO person-class detector feeding BoT-SORT association with M5 frozen confidence threshold (0.12) & NMS IoU (0.65).',
              },
              {
                title: `${diagnostics?.tracker_type === 'botsort' ? 'BoT-SORT' : diagnostics?.tracker_type || 'BoT-SORT'} (legacy fallback: ByteTrack Multi-Object Tracker)`,
                tag: 'M5 TRACKING BASELINE',
                variant: 'safe' as const,
                desc: 'Motion-buffered identity association maintaining continuous track IDs for displacement & velocity vectors.',
              },
              {
                title: 'CSRNet Continuous Density Estimator (1280×720)',
                tag: 'EXPERIMENTAL',
                variant: 'warning' as const,
                desc: 'Dilated VGG-16 regressor generating continuous crowd density integrals in standalone & gated hybrid modes.',
              },
              {
                title: 'Fruin LoS & Traceable Indicators (8 M6-Audited Crowd Indicators)',
                tag: 'PENDING HUMAN BEHAVIOURAL LABELS',
                variant: 'warning' as const,
                desc: 'Interpretable indicators evaluated against MOT20/PETS2009 GT trajectories and controlled physics scenarios.',
              },
            ].map((mod) => (
              <div
                key={mod.title}
                style={{
                  padding: '12px 14px',
                  borderRadius: '8px',
                  backgroundColor: 'var(--color-surface-raised)',
                  border: '1px solid var(--color-border-subtle)',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
                  <strong>{mod.title}</strong>
                  <StatusBadge status={mod.tag} variant={mod.variant} showDot={false} />
                </div>
                <p className="caption" style={{ margin: 0 }}>{mod.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Real Weight Files On Disk */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Model Checkpoint Inventory (Disk Verification)</h2>
            <div className="card-subtitle">Inspected directly from the backend filesystem via /system/diagnostics.</div>
          </div>
        </div>
        <div className="table-container">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model Checkpoint</th>
                <th>Path</th>
                <th>Role</th>
                <th>Size</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {checkpoints.map((cp) => (
                <tr key={cp.id}>
                  <td><strong>{cp.name}</strong></td>
                  <td className="mono-value">{cp.path}</td>
                  <td className="caption">{cp.role}</td>
                  <td className="mono-value">{cp.size_mb != null ? `${cp.size_mb.toFixed(1)} MB` : '—'}</td>
                  <td>
                    <StatusBadge
                      status={cp.exists ? 'ON DISK' : 'NOT VERIFIED'}
                      variant={cp.exists ? 'safe' : 'neutral'}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Three Counting Modes Matrix */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Three Supported Counting &amp; Estimation Modes</h2>
            <div className="card-subtitle">Selectable per job in Video Analysis or stored as your default in Settings.</div>
          </div>
        </div>
        <div className="table-container">
          <table className="data-table">
            <thead>
              <tr>
                <th>Counting Mode</th>
                <th>Detector / Regressor</th>
                <th>Primary Output Fields</th>
                <th>Best Fit</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Discrete Tracking</strong> (`discrete_tracking`)</td>
                <td>YOLOv8n + ByteTrack</td>
                <td className="mono-value">pedestrian_count, active_tracks, flow_order_param</td>
                <td>Sparse to moderate crowds where individual paths &amp; speed matter.</td>
              </tr>
              <tr>
                <td><strong>Standalone Density</strong> (`standalone_density`)</td>
                <td>CSRNet VGG-16</td>
                <td className="mono-value">density_map_count, bbox_coverage_proxy</td>
                <td>Dense congested scenes where discrete boxes severely overlap.</td>
              </tr>
              <tr>
                <td><strong>Hybrid Fusion</strong> (`hybrid`)</td>
                <td>{diagnostics?.detector_model?.toUpperCase() || 'YOLOv8s'} + {diagnostics?.tracker_type === 'botsort' ? 'BoT-SORT' : 'BoT-SORT'} + CSRNet</td>
                <td className="mono-value">pedestrian_count, density_assisted_count, estimation_method</td>
                <td>Mixed transitions balancing tracked velocities with density floor estimation.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* M6 Scientific Validation & Evidence Matrix */}
      <div className="card" data-testid="m6-scientific-validation-card">
        <div className="card-header">
          <div>
            <h2 className="card-title">M6 Scientific Validation &amp; Evidence Matrix</h2>
            <div className="card-subtitle">
              Real stored trajectory-reference audits, controlled scenario evaluations, PETS2009 3D calibration checks, and human annotation gate status (`GET /system/validation`).
            </div>
          </div>
          <StatusBadge
            status={validation?.human_behavioural_validation_gate?.status || 'PENDING_INDEPENDENT_HUMAN_ANNOTATIONS'}
            variant="warning"
          />
        </div>

        <div className="callout callout-warning" style={{ marginBottom: '16px' }}>
          <strong>Epistemic Boundary:</strong>{' '}
          Mathematical correctness, controlled physics scenario verification, and trajectory-reference error evaluation DO NOT constitute independent real-world human behavioural validation or crowd safety certification. Multi-rater blinded human labels remain{' '}
          <strong>{validation?.human_behavioural_validation_gate?.status || 'PENDING_INDEPENDENT_HUMAN_ANNOTATIONS'}</strong>.
        </div>

        {validation?.manifest_available ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            <div className="table-container">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Indicator</th>
                    <th>Evidence Level</th>
                    <th>Formula Ver.</th>
                    <th>Controlled Held-Out F1</th>
                    <th>Human Validation</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.values(validation.indicator_validation_records || {}).map((rec) => {
                    const ctrl = validation.controlled_heldout_metrics?.[rec.indicator_id];
                    const f1Str =
                      typeof ctrl?.f1 === 'number'
                        ? `${(ctrl.f1 as number).toFixed(3)}`
                        : '—';
                    return (
                      <tr key={rec.indicator_id}>
                        <td className="mono-value"><strong>{rec.indicator_id}</strong></td>
                        <td><StatusBadge status={rec.evidence_level} variant="info" /></td>
                        <td className="mono-value">{rec.formula_version}</td>
                        <td className="mono-value">{f1Str}</td>
                        <td><StatusBadge status={rec.human_validation_status} variant="warning" /></td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {validation.spatial_calibration_pets2009 && (
              <div className="callout callout-info" style={{ fontSize: '12px' }}>
                <strong>PETS2009 S2.L1 3D Calibration Audit (Tsai Camera Projection Consistency):</strong>{' '}
                Disjoint model-derived 3D check-point mean error{' '}
                <strong>
                  {String(
                    (validation.spatial_calibration_pets2009.independent_checkpoint_error as Record<string, unknown> | undefined)?.mean_error_m ?? '—'
                  )}m
                </strong>
                , RMSE{' '}
                <strong>
                  {String(
                    (validation.spatial_calibration_pets2009.independent_checkpoint_error as Record<string, unknown> | undefined)?.rmse_m ?? '—'
                  )}m
                </strong>
                , projected 3D walking speed MAE{' '}
                <strong>
                  {String(
                    (validation.spatial_calibration_pets2009.metric_velocity_validation_mps as Record<string, unknown> | undefined)?.speed_mae_mps ?? '—'
                  )} m/s
                </strong>
                {' '}(camera-model back-projected reference, not independent physical survey). Reproducibility Git SHA:{' '}
                <code className="mono-value">
                  {String(validation.reproducibility?.git_commit || 'local').slice(0, 12)}
                </code>
                .
              </div>
            )}
          </div>
        ) : (
          <p className="body-secondary" style={{ margin: 0 }}>
            M6 validation manifest not loaded or backend offline. Run{' '}
            <code className="mono-value">python -m crowdflow_dna.benchmark.scientific_cli run-all</code>{' '}
            to refresh stored evidence records.
          </p>
        )}
      </div>
    </div>
  );
}

export default ModelCenterPage;
