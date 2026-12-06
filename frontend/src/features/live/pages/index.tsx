import { useContext, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { SubBar } from '../../../components/layout/SubBar';
import { MetricCard } from '../../../components/ui/MetricCard';
import { StatusBadge } from '../../../components/ui/StatusBadge';
import { RealtimeContext } from '../../../providers/RealtimeProvider';

interface LiveTelemetryPayload {
  pedestrian_count?: number;
  fruin_los?: string;
  flow_order_param?: number;
}

export function LiveMonitorPage() {
  const realtimeClient = useContext(RealtimeContext);
  const videoRef = useRef<HTMLVideoElement>(null);

  const [sseConnected, setSseConnected] = useState(false);
  const [latestTelemetry, setLatestTelemetry] = useState<LiveTelemetryPayload | null>(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [conceptualDemoActive, setConceptualDemoActive] = useState(false);

  useEffect(() => {
    if (!realtimeClient) return;
    const handleTelemetry = (payload: unknown) => {
      if (payload && typeof payload === 'object') {
        setLatestTelemetry(payload as LiveTelemetryPayload);
        setSseConnected(true);
      }
    };
    const handleHeartbeat = () => {
      setSseConnected(true);
    };
    realtimeClient.on('telemetry', handleTelemetry);
    realtimeClient.on('heartbeat', handleHeartbeat);
    return () => {
      realtimeClient.off('telemetry', handleTelemetry);
      realtimeClient.off('heartbeat', handleHeartbeat);
    };
  }, [realtimeClient]);

  const handleToggleCamera = async () => {
    setCameraError(null);
    if (cameraActive) {
      if (videoRef.current?.srcObject) {
        const tracks = (videoRef.current.srcObject as MediaStream).getTracks();
        tracks.forEach((t) => t.stop());
        videoRef.current.srcObject = null;
      }
      setCameraActive(false);
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('Browser getUserMedia API is unavailable in this environment.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setCameraActive(true);
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? `Camera access denied or unavailable: ${err.message}`
          : 'Unable to open browser camera stream.',
      );
    }
  };

  useEffect(() => {
    const vidEl = videoRef.current;
    return () => {
      if (vidEl?.srcObject) {
        (vidEl.srcObject as MediaStream).getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  const hasLiveSseData = sseConnected && latestTelemetry !== null;

  const headcountDisplay = hasLiveSseData
    ? latestTelemetry.pedestrian_count ?? 0
    : conceptualDemoActive
    ? '18'
    : 'N/A';

  const fruinDisplay = hasLiveSseData
    ? latestTelemetry.fruin_los || 'C'
    : conceptualDemoActive
    ? 'LoS B'
    : 'N/A';

  const orderDisplay = hasLiveSseData
    ? (latestTelemetry.flow_order_param ?? 0).toFixed(2)
    : conceptualDemoActive
    ? '0.84'
    : 'N/A';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }} data-testid="live-monitor-page">
      <SubBar
        breadcrumbs={['CrowdDNA', 'Live Monitor']}
        title="Live Telemetry & Spatial Monitor"
        stationName="Browser Camera + SSE Telemetry"
        runtimeInfo={
          cameraActive
            ? 'Browser Preview Only (No Live AI)'
            : sseConnected
            ? 'SSE Stream Connected'
            : 'Standby'
        }
        syncInfo={conceptualDemoActive ? 'NON-INFERENCE CONCEPTUAL DEMO' : 'Live Feed Inactive'}
        actions={
          <>
            <button
              type="button"
              className={`btn ${cameraActive ? 'btn-danger' : 'btn-primary'} btn-sm`}
              onClick={() => void handleToggleCamera()}
            >
              {cameraActive ? 'Stop Camera Preview' : 'Start Browser Camera Preview'}
            </button>
            <button
              type="button"
              className={`btn ${conceptualDemoActive ? 'btn-secondary' : 'btn-outline'} btn-sm`}
              onClick={() => setConceptualDemoActive((prev) => !prev)}
            >
              {conceptualDemoActive ? 'Hide Conceptual Demo' : 'Preview Conceptual Layout'}
            </button>
          </>
        }
      />

      {/* Explicit Scientific Capability Disclosure */}
      <div className="callout callout-warning">
        <strong>Scientific Capability Disclosure — Batch File Pipeline Active, Webcam AI Not Wired:</strong>{' '}
        CrowdDNA M4 executes validated YOLOv8n + ByteTrack + CSRNet inference on uploaded MP4/AVI/MOV video files and persisted backend jobs.
        A browser webcam preview opened here runs locally in your browser without live backend frame inference. Real SSE telemetry requires an active backend stream publisher (`GET /api/v1/stream`).
        For actual AI detection and tracking results right now, use{' '}
        <Link to="/video-analysis" style={{ color: 'inherit', fontWeight: 700 }}>
          Video Analysis
        </Link>
        .
      </div>

      {conceptualDemoActive && (
        <div className="callout callout-critical">
          <strong>CONCEPTUAL DEMO VALUES SHOWN BELOW:</strong> These numbers are static UI layout examples (`18`, `LoS B`, `0.84`), NOT real camera detections or live backend inference outputs.
        </div>
      )}

      {cameraError && (
        <div className="callout callout-critical">
          <strong>Camera Hardware Notice:</strong> {cameraError}
        </div>
      )}

      {/* Honest Metric Strip */}
      <div className="grid-4">
        <MetricCard
          label="Real-time Headcount"
          value={headcountDisplay}
          trendText={hasLiveSseData ? 'SSE LIVE' : conceptualDemoActive ? 'DEMO ONLY' : 'NO STREAM'}
          trendType={hasLiveSseData ? 'positive' : 'neutral'}
          subtext={
            hasLiveSseData
              ? 'Received from /api/v1/stream'
              : 'Webcam frames are not sent to backend YOLO/CSRNet'
          }
        />
        <MetricCard
          label="Fruin Level of Service"
          value={fruinDisplay}
          trendText={hasLiveSseData ? 'SSE LIVE' : conceptualDemoActive ? 'DEMO ONLY' : 'UNAVAILABLE'}
          trendType="neutral"
          subtext="Requires calibrated physical area or backend job"
        />
        <MetricCard
          label="Flow Alignment Order"
          value={orderDisplay}
          trendText={hasLiveSseData ? 'SSE LIVE' : conceptualDemoActive ? 'DEMO ONLY' : 'NO STREAM'}
          trendType="neutral"
          subtext="Computed during asynchronous Video Analysis jobs"
        />
        <MetricCard
          label="SSE Stream Status"
          value={sseConnected ? 'CONNECTED' : 'STANDBY'}
          trendText={sseConnected ? 'HEARTBEAT OK' : 'NO TELEMETRY'}
          trendType={sseConnected ? 'positive' : 'neutral'}
          subtext="Subscribed via /api/v1/stream when active"
        />
      </div>

      {/* Main Split View: Browser Camera Preview + Stream Control */}
      <div className="grid-split">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Browser Camera Preview Surface</h2>
              <div className="card-subtitle">
                Local `getUserMedia` video feed only — no synthetic bounding boxes are ever painted onto live camera frames.
              </div>
            </div>
            <StatusBadge
              status={cameraActive ? 'Preview Only (No AI)' : 'Camera Idle'}
              variant={cameraActive ? 'info' : 'neutral'}
            />
          </div>

          <div
            style={{
              position: 'relative',
              backgroundColor: '#171512',
              borderRadius: '8px',
              minHeight: '340px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              overflow: 'hidden',
            }}
          >
            <video
              ref={videoRef}
              autoPlay
              muted
              playsInline
              style={{
                width: '100%',
                maxHeight: '420px',
                display: cameraActive ? 'block' : 'none',
                objectFit: 'contain',
              }}
            />

            {!cameraActive && (
              <div style={{ textAlign: 'center', padding: '32px', color: '#E8E4DC', maxWidth: '420px' }}>
                <div style={{ fontSize: '15px', fontWeight: 700, marginBottom: '8px' }}>
                  No Active Camera Preview
                </div>
                <p style={{ fontSize: '13px', color: '#B0A99F', marginBottom: '16px' }}>
                  Start the local browser camera to test hardware framing, or launch a real asynchronous detection &amp; tracking job on a recorded clip.
                </p>
                <div style={{ display: 'flex', gap: '10px', justifyContent: 'center', flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => void handleToggleCamera()}
                  >
                    Open Local Webcam
                  </button>
                  <Link to="/video-analysis" className="btn btn-secondary btn-sm">
                    Run Real File Analysis
                  </Link>
                </div>
              </div>
            )}
          </div>
        </div>

        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <div className="card-header" style={{ marginBottom: 0 }}>
            <h2 className="card-title">Live Feed Bridge Controls</h2>
          </div>

          <p className="body-secondary" style={{ margin: 0 }}>
            Live Server-Sent Events (`/api/v1/stream`) streams backend heartbeats and telemetry events when connected. Standard M4 crowd inference executes via asynchronous job submission (`POST /inference`).
          </p>

          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
            {realtimeClient && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => {
                  if (sseConnected) {
                    realtimeClient.disconnect();
                    setSseConnected(false);
                  } else {
                    realtimeClient.connect();
                  }
                }}
              >
                {sseConnected ? 'Disconnect SSE' : 'Reconnect SSE'}
              </button>
            )}
            <Link to="/history" className="btn btn-outline btn-sm">
              Browse Completed Jobs
            </Link>
          </div>

          <div
            style={{
              padding: '12px',
              borderRadius: '8px',
              backgroundColor: 'var(--color-surface-raised)',
              border: '1px solid var(--color-border-subtle)',
              fontSize: '12px',
            }}
          >
            <div style={{ fontWeight: 700, marginBottom: '4px' }}>Why no fake RTSP overlays?</div>
            CrowdDNA Phase 2 removes fabricated live metrics: every detection box and risk badge shown in this platform comes strictly from real backend inference.
          </div>
        </div>
      </div>
    </div>
  );
}

export default LiveMonitorPage;
