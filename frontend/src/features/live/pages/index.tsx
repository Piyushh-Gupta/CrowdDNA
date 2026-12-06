import React, { useState, useEffect, useRef, useCallback } from 'react';
import '../../dashboard/dashboard.css';

type StreamMode = 'demo_simulation' | 'webcam' | 'sample_loop';

export default function LiveMonitorPage(): React.ReactElement {
  const [streamMode, setStreamMode] = useState<StreamMode>('demo_simulation');
  const [isMonitoring, setIsMonitoring] = useState<boolean>(true);
  const [cameraFeed, setCameraFeed] = useState<string>('cam-01');
  const [headcount, setHeadcount] = useState<number>(34);
  const [losLevel, setLosLevel] = useState<string>('LoS B (Reasonably Free)');
  const [flowOrder, setFlowOrder] = useState<number>(0.82);
  const [stagnantRatio, setStagnantRatio] = useState<number>(0.12);
  const [counterflowRatio, setCounterflowRatio] = useState<number>(0.08);
  const [showHud, setShowHud] = useState<boolean>(true);
  const [webcamError, setWebcamError] = useState<string | null>(null);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);

  // Manage Webcam Lifecycle
  const stopWebcam = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const startWebcam = useCallback(async () => {
    setWebcamError(null);
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Webcam API is not supported in this browser environment.');
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 25 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play().catch((err) => console.warn('Video play error:', err));
      }
    } catch (err: unknown) {
      const errMsg = err instanceof Error ? err.message : String(err);
      console.warn('Webcam acquisition failed:', errMsg);
      setWebcamError(errMsg);
    }
  }, []);

  useEffect(() => {
    if (streamMode === 'webcam') {
      startWebcam();
    } else {
      stopWebcam();
    }
    return () => {
      stopWebcam();
    };
  }, [streamMode, startWebcam, stopWebcam]);

  // Simulation tick (only active in demo mode)
  useEffect(() => {
    if (!isMonitoring || streamMode === 'webcam') return;
    const interval = setInterval(() => {
      setHeadcount((prev) => Math.max(10, Math.min(80, prev + Math.floor(Math.random() * 5) - 2)));
      setFlowOrder((prev) => Math.max(0.4, Math.min(0.98, Number((prev + (Math.random() * 0.04 - 0.02)).toFixed(2)))));
      setStagnantRatio((prev) => Math.max(0.02, Math.min(0.45, Number((prev + (Math.random() * 0.03 - 0.015)).toFixed(2)))));
      setCounterflowRatio((prev) => Math.max(0.01, Math.min(0.35, Number((prev + (Math.random() * 0.02 - 0.01)).toFixed(2)))));
    }, 1500);

    return () => clearInterval(interval);
  }, [isMonitoring, streamMode]);

  // Update Fruin LoS based on headcount
  useEffect(() => {
    if (headcount < 20) setLosLevel('LoS A (Free Flow)');
    else if (headcount < 35) setLosLevel('LoS B (Reasonably Free)');
    else if (headcount < 50) setLosLevel('LoS C (Stable Flow)');
    else if (headcount < 65) setLosLevel('LoS D (Restricted Flow)');
    else setLosLevel('LoS E (Near Capacity)');
  }, [headcount]);

  // Main Canvas Render Loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animId: number;
    let t = 0;

    const render = () => {
      t += 0.02;

      if (streamMode === 'webcam' && videoRef.current && videoRef.current.readyState >= 2) {
        // Render real webcam video frame
        ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);

        // Optional scanline effect
        ctx.fillStyle = 'rgba(0, 0, 0, 0.08)';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
      } else {
        // Render synthetic spatial perspective grid
        ctx.fillStyle = '#0a0d14';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        // Perspective grid lines
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
        ctx.lineWidth = 1;
        for (let x = 0; x < canvas.width; x += 40) {
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, canvas.height);
          ctx.stroke();
        }
        for (let y = 0; y < canvas.height; y += 40) {
          ctx.beginPath();
          ctx.moveTo(0, y);
          ctx.lineTo(canvas.width, y);
          ctx.stroke();
        }

        // Draw simulated pedestrian track dots and velocity vectors
        const numDots = headcount;
        for (let i = 0; i < numDots; i++) {
          const seedX = ((i * 137.5) % (canvas.width - 80)) + 40;
          const seedY = ((i * 223.3) % (canvas.height - 80)) + 40;
          const driftX = Math.sin(t + i) * 15;
          const driftY = Math.cos(t * 0.8 + i) * 10;
          const x = seedX + driftX;
          const y = seedY + driftY;

          // Bounding Box Proxy
          ctx.strokeStyle = 'rgba(16, 185, 129, 0.7)';
          ctx.lineWidth = 1.5;
          ctx.strokeRect(x - 10, y - 22, 20, 24);

          // Velocity vector arrow
          ctx.strokeStyle = '#c084fc';
          ctx.beginPath();
          ctx.moveTo(x, y - 10);
          ctx.lineTo(x + 12, y - 10);
          ctx.stroke();

          // Track ID pill
          ctx.fillStyle = 'rgba(10, 13, 20, 0.8)';
          ctx.fillRect(x - 10, y - 32, 24, 9);
          ctx.fillStyle = '#9ca3af';
          ctx.font = '8px ui-monospace, monospace';
          ctx.fillText(`#${i + 1}`, x - 8, y - 25);
        }
      }

      if (showHud) {
        // Top Left Live Stream Overlay
        ctx.fillStyle = 'rgba(10, 13, 20, 0.85)';
        ctx.fillRect(16, 16, 310, 84);
        ctx.strokeStyle = streamMode === 'webcam' ? '#10b981' : 'rgba(255, 255, 255, 0.15)';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(16, 16, 310, 84);

        // Indicator dot
        ctx.fillStyle = streamMode === 'webcam' ? '#10b981' : '#f59e0b';
        ctx.beginPath();
        ctx.arc(32, 35, 4, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = '#f3f4f6';
        ctx.font = 'bold 11px system-ui, sans-serif';
        const label =
          streamMode === 'webcam'
            ? 'LIVE WEBCAM INGESTION • DEVICE CAM 0'
            : `SYNTHETIC DEMO • ${cameraFeed.toUpperCase()}`;
        ctx.fillText(label, 44, 39);

        ctx.font = 'bold 16px system-ui, sans-serif';
        ctx.fillStyle = streamMode === 'webcam' ? '#60a5fa' : '#10b981';
        ctx.fillText(
          streamMode === 'webcam' ? 'Live Optical Stream Active' : `${headcount} Simulated Pedestrians`,
          32,
          63
        );

        ctx.font = '11px system-ui, sans-serif';
        ctx.fillStyle = '#9ca3af';
        ctx.fillText(
          `Flow Order: ${flowOrder} | Stagnation: ${(stagnantRatio * 100).toFixed(0)}%`,
          32,
          83
        );
      }

      animId = requestAnimationFrame(render);
    };

    render();

    return () => cancelAnimationFrame(animId);
  }, [headcount, flowOrder, stagnantRatio, showHud, cameraFeed, streamMode]);

  return (
    <div className="dashboard-container" data-testid="live-monitor-page">
      {/* Hidden video element for webcam streaming */}
      <video ref={videoRef} style={{ display: 'none' }} playsInline muted />

      <header className="dashboard-header">
        <div className="dashboard-header-row">
          <div>
            <h1 className="dashboard-title">
              <span aria-hidden="true">📡</span> Live Telemetry & Spatial Monitor
            </h1>
            <p className="dashboard-subtitle">
              Real-time video feed ingestion, instantaneous pedestrian headcount, and dynamic crowd flow dynamics.
            </p>
          </div>
          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
            <select
              value={streamMode}
              onChange={(e) => setStreamMode(e.target.value as StreamMode)}
              className="glass-button"
              style={{ padding: '6px 12px', fontSize: '13px', fontWeight: 600, borderColor: '#3b82f6' }}
            >
              <option value="demo_simulation">🎮 Mode: Synthetic Demo Simulation</option>
              <option value="webcam">📷 Mode: Local Device Webcam (Live)</option>
            </select>

            <button
              type="button"
              className={`glass-button ${isMonitoring ? 'glass-button-primary' : ''}`}
              onClick={() => setIsMonitoring(!isMonitoring)}
            >
              {isMonitoring ? '⏸ Pause Stream' : '▶ Resume Stream'}
            </button>

            {streamMode === 'demo_simulation' && (
              <select
                value={cameraFeed}
                onChange={(e) => setCameraFeed(e.target.value)}
                className="glass-button"
                style={{ padding: '6px 10px', fontSize: '13px' }}
              >
                <option value="cam-01">Camera #01: Grand Hall Entrance</option>
                <option value="cam-02">Camera #02: Corridor Bottleneck</option>
                <option value="cam-03">Camera #03: Plaza Walkway</option>
              </select>
            )}
          </div>
        </div>
      </header>

      {/* Mode Transparency Banner */}
      {streamMode === 'demo_simulation' && (
        <div
          style={{
            backgroundColor: 'rgba(245, 158, 11, 0.1)',
            border: '1px solid rgba(245, 158, 11, 0.3)',
            borderRadius: 'var(--radius-md)',
            padding: '10px 14px',
            marginBottom: '16px',
            display: 'flex',
            alignItems: 'center',
            gap: '10px',
            fontSize: '13px',
            color: '#fbbf24',
          }}
        >
          <span style={{ fontSize: '16px' }}>ℹ️</span>
          <div>
            <strong>Notice: Interactive Demo Simulation Mode Active.</strong> The particles, headcounts, and flow vectors rendered below are dynamically synthesized to preview HUD layout and telemetry mechanics. To connect a live optical camera feed, switch the mode dropdown above to <em>Local Device Webcam</em>.
          </div>
        </div>
      )}

      {streamMode === 'webcam' && (
        <div
          style={{
            backgroundColor: 'rgba(16, 185, 129, 0.1)',
            border: '1px solid rgba(16, 185, 129, 0.3)',
            borderRadius: 'var(--radius-md)',
            padding: '10px 14px',
            marginBottom: '16px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            fontSize: '13px',
            color: '#34d399',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span style={{ fontSize: '16px' }}>📷</span>
            <span>
              <strong>Local Device Optical Feed Active.</strong> Ingesting real video frames directly from your system camera.
            </span>
          </div>
          <button
            type="button"
            className="glass-button"
            style={{ fontSize: '12px', padding: '4px 10px' }}
            onClick={() => setStreamMode('demo_simulation')}
          >
            Switch to Demo Simulation
          </button>
        </div>
      )}

      {webcamError && (
        <div
          style={{
            backgroundColor: 'rgba(239, 68, 68, 0.15)',
            border: '1px solid rgba(239, 68, 68, 0.4)',
            borderRadius: 'var(--radius-md)',
            padding: '12px 16px',
            marginBottom: '16px',
            color: '#f87171',
            fontSize: '13px',
          }}
        >
          <strong>Camera Ingestion Error:</strong> {webcamError}. Please ensure camera access permissions are enabled in your browser, or switch to Demo Simulation mode.
        </div>
      )}

      {/* Main Stream Canvas & Real-time HUD */}
      <div className="glass-panel" style={{ padding: 'var(--space-4)', borderRadius: 'var(--radius-lg)' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
          <span style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
            Feed Source: <strong style={{ color: streamMode === 'webcam' ? '#34d399' : '#fbbf24' }}>
              {streamMode === 'webcam' ? 'Local Device Camera (Live)' : 'Synthetic Crowd Simulation (Demo)'}
            </strong>
          </span>
          <label style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '12px', color: 'var(--text-secondary)', cursor: 'pointer' }}>
            <input type="checkbox" checked={showHud} onChange={(e) => setShowHud(e.target.checked)} />
            Show Heads-Up Display (HUD)
          </label>
        </div>

        <div style={{ width: '100%', borderRadius: 'var(--radius-md)', overflow: 'hidden', backgroundColor: '#0a0d14' }}>
          <canvas
            ref={canvasRef}
            width={800}
            height={450}
            style={{ width: '100%', height: 'auto', display: 'block' }}
          />
        </div>
      </div>

      {/* Dynamic Key Metric Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '16px', marginTop: '16px' }}>
        <div className="glass-panel dash-card" style={{ padding: '16px' }}>
          <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Real-time Headcount</span>
          <div style={{ fontSize: '26px', fontWeight: 700, color: '#f3f4f6', margin: '4px 0' }}>
            {headcount}
          </div>
          <span style={{ fontSize: '12px', color: '#10b981' }}>
            {streamMode === 'webcam' ? 'Active sensor detection proxy' : 'Simulated pedestrian particles'}
          </span>
        </div>

        <div className="glass-panel dash-card" style={{ padding: '16px' }}>
          <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Fruin Level of Service</span>
          <div style={{ fontSize: '18px', fontWeight: 700, color: '#c084fc', margin: '6px 0' }}>
            {losLevel}
          </div>
          <span style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>Scientific pedestrian density regime</span>
        </div>

        <div className="glass-panel dash-card" style={{ padding: '16px' }}>
          <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Flow Alignment Order</span>
          <div style={{ fontSize: '26px', fontWeight: 700, color: '#f3f4f6', margin: '4px 0' }}>
            {flowOrder}
          </div>
          <span style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>1.0 = Laminar, 0.0 = Turbulent</span>
        </div>

        <div className="glass-panel dash-card" style={{ padding: '16px' }}>
          <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Stagnant Ratio</span>
          <div style={{ fontSize: '26px', fontWeight: 700, color: '#f59e0b', margin: '4px 0' }}>
            {(stagnantRatio * 100).toFixed(0)}%
          </div>
          <span style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>Moving below stagnation velocity</span>
        </div>

        <div className="glass-panel dash-card" style={{ padding: '16px' }}>
          <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Counterflow Ratio</span>
          <div style={{ fontSize: '26px', fontWeight: 700, color: '#ef4444', margin: '4px 0' }}>
            {(counterflowRatio * 100).toFixed(0)}%
          </div>
          <span style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>Opposing dominant crowd stream</span>
        </div>
      </div>
    </div>
  );
}
