import React from 'react';
import '../../dashboard/dashboard.css';

export default function ModelCenterPage(): React.ReactElement {
  return (
    <div className="dashboard-container" data-testid="model-center-page">
      <header className="dashboard-header">
        <div className="dashboard-header-row">
          <div>
            <h1 className="dashboard-title">
              <span aria-hidden="true">🧠</span> Model Center & Hardware Intelligence
            </h1>
            <p className="dashboard-subtitle">
              Inspect active neural perception models, continuous density estimators, and local hardware execution telemetry.
            </p>
          </div>
        </div>
      </header>

      {/* Hardware Acceleration & Device Diagnostics */}
      <section className="glass-panel dash-card">
        <div className="dash-card-header">
          <h2 className="dash-card-title">
            <span>⚡</span> Local Compute Platform & Device Routing
          </h2>
          <span className="badge-status badge-status-completed" style={{ fontSize: '11px' }}>
            Safe CPU Fallback Active
          </span>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '16px' }}>
          <div style={{ padding: '12px', borderRadius: 'var(--radius-md)', backgroundColor: 'var(--bg-glass-subtle)', border: '1px solid var(--border-glass)' }}>
            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Host Processor</span>
            <div style={{ fontSize: '14px', fontWeight: 600, color: 'var(--text-primary)', marginTop: '4px' }}>
              Intel Core i7-14650HX (16 Cores, 24 Threads)
            </div>
            <span style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>16 GB DDR5 RAM &bull; Windows 11 Home</span>
          </div>

          <div style={{ padding: '12px', borderRadius: 'var(--radius-md)', backgroundColor: 'var(--bg-glass-subtle)', border: '1px solid var(--border-glass)' }}>
            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Discrete Laptop GPU</span>
            <div style={{ fontSize: '14px', fontWeight: 600, color: 'var(--text-primary)', marginTop: '4px' }}>
              NVIDIA GeForce RTX 5050 Laptop GPU
            </div>
            <span style={{ fontSize: '12px', color: '#f59e0b' }}>
              Blackwell sm_120 (Terminates PyTorch sm_90 limits; safely protected by CPU fallback)
            </span>
          </div>

          <div style={{ padding: '12px', borderRadius: 'var(--radius-md)', backgroundColor: 'var(--bg-glass-subtle)', border: '1px solid var(--border-glass)' }}>
            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>ONNX Runtime Acceleration</span>
            <div style={{ fontSize: '14px', fontWeight: 600, color: '#10b981', marginTop: '4px' }}>
              CPU Steady-State 254.25 ms (3.93 FPS)
            </div>
            <span style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
              1.34x speedup over PyTorch CPU &bull; Count divergence &lt; 0.001 heads
            </span>
          </div>
        </div>
      </section>

      {/* Model Cards Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))', gap: '20px' }}>
        {/* YOLOv8n */}
        <section className="glass-panel dash-card">
          <div className="dash-card-header">
            <h2 className="dash-card-title">
              <span>🎯</span> YOLOv8n Pedestrian Detector
            </h2>
            <span className="badge-risk badge-risk-safe" style={{ fontSize: '11px' }}>Operational</span>
          </div>
          <div style={{ fontSize: '13px', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <p style={{ margin: 0 }}>
              Single-stage anchor-free convolutional detector trained on MS COCO. Extracts pedestrian bounding boxes (class ID 0) with confidence filtering.
            </p>
            <div style={{ display: 'flex', justifyContent: 'space-between', borderTop: '1px solid var(--border-glass)', paddingTop: '6px' }}>
              <span>Native Input Resolution</span>
              <strong style={{ color: 'var(--text-primary)' }}>640 × 640 px</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Authoritative Regime</span>
              <strong style={{ color: 'var(--text-primary)' }}>Sparse crowds (&lt; 15 peds, coverage &lt; 10%)</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Precision / Recall Target</span>
              <strong style={{ color: 'var(--text-primary)' }}>P &gt; 90%, R ~ 85% on clear scenes</strong>
            </div>
          </div>
        </section>

        {/* ByteTrack */}
        <section className="glass-panel dash-card">
          <div className="dash-card-header">
            <h2 className="dash-card-title">
              <span>🔄</span> ByteTrack Multi-Object Tracker
            </h2>
            <span className="badge-risk badge-risk-safe" style={{ fontSize: '11px' }}>Operational</span>
          </div>
          <div style={{ fontSize: '13px', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <p style={{ margin: 0 }}>
              State estimation via 8-state Kalman filtering and hierarchical Hungarian IoU association. Preserves track IDs across temporary occlusions.
            </p>
            <div style={{ display: 'flex', justifyContent: 'space-between', borderTop: '1px solid var(--border-glass)', paddingTop: '6px' }}>
              <span>Association Stages</span>
              <strong style={{ color: 'var(--text-primary)' }}>2-Stage (High-conf 0.50, Low-conf 0.10)</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Lost Track Retention</span>
              <strong style={{ color: 'var(--text-primary)' }}>30 Frames (1.0s buffer at 30 fps)</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Trajectory Smoothing</span>
              <strong style={{ color: 'var(--text-primary)' }}>Kalman Constant-Velocity Motion Model</strong>
            </div>
          </div>
        </section>

        {/* CSRNet */}
        <section className="glass-panel dash-card">
          <div className="dash-card-header">
            <h2 className="dash-card-title">
              <span>📊</span> CSRNet Continuous Density Estimator
            </h2>
            <span className="badge-risk badge-risk-safe" style={{ fontSize: '11px' }}>Benchmarked</span>
          </div>
          <div style={{ fontSize: '13px', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <p style={{ margin: 0 }}>
              Dilated convolutional network mapping full images directly to continuous spatial crowd density maps. Robust against severe occlusions.
            </p>
            <div style={{ display: 'flex', justifyContent: 'space-between', borderTop: '1px solid var(--border-glass)', paddingTop: '6px' }}>
              <span>Architecture</span>
              <strong style={{ color: 'var(--text-primary)' }}>VGG-16 + 6 Dilated Convs (Rate = 2)</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Checkpoint Footprint</span>
              <strong style={{ color: 'var(--text-primary)' }}>65.06 MB (132.45 MB RAM loaded)</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Mall Dataset MAE</span>
              <strong style={{ color: '#10b981' }}>13.235 (46.5% error reduction vs tracking)</strong>
            </div>
          </div>
        </section>

        {/* Fruin Risk & Indicators */}
        <section className="glass-panel dash-card">
          <div className="dash-card-header">
            <h2 className="dash-card-title">
              <span>⚠️</span> Fruin LoS & Traceable Indicators
            </h2>
            <span className="badge-risk badge-risk-safe" style={{ fontSize: '11px' }}>Calibrated</span>
          </div>
          <div style={{ fontSize: '13px', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <p style={{ margin: 0 }}>
              Physical Fruin Level of Service (LoS A through F) classification with 8 interpretable macroscopic indicators conforming to scientific validation policy.
            </p>
            <div style={{ display: 'flex', justifyContent: 'space-between', borderTop: '1px solid var(--border-glass)', paddingTop: '6px' }}>
              <span>Classification Categories</span>
              <strong style={{ color: 'var(--text-primary)' }}>Safe (LoS A/B), Congesting (C/D), Critical (E/F)</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Evaluated Indicators</span>
              <strong style={{ color: 'var(--text-primary)' }}>Occupancy, Flow Order, Stagnation, Counterflow</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Scientific Status</span>
              <strong style={{ color: 'var(--text-muted)' }}>UNVALIDATED_EXPERIMENTAL_HEURISTIC</strong>
            </div>
          </div>
        </section>
      </div>

      {/* Counting Mode Guidance Matrix */}
      <section className="glass-panel dash-card">
        <h2 className="dash-card-title">
          <span>📋</span> Counting Mode Decision Matrix
        </h2>
        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '13px' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border-glass)', color: 'var(--text-muted)' }}>
                <th style={{ padding: '10px 14px' }}>Mode</th>
                <th style={{ padding: '10px 14px' }}>Recommended Scene</th>
                <th style={{ padding: '10px 14px' }}>Strengths</th>
                <th style={{ padding: '10px 14px' }}>Limitations</th>
              </tr>
            </thead>
            <tbody>
              <tr style={{ borderBottom: '1px solid rgba(255, 255, 255, 0.05)' }}>
                <td style={{ padding: '10px 14px', fontWeight: 600, color: 'var(--text-primary)' }}>
                  Discrete Tracking
                </td>
                <td style={{ padding: '10px 14px', color: 'var(--text-secondary)' }}>
                  Sparse corridors, open plazas, entrance gates
                </td>
                <td style={{ padding: '10px 14px', color: '#10b981' }}>
                  Zero background hallucination, exact trajectory identity tracking
                </td>
                <td style={{ padding: '10px 14px', color: '#ef4444' }}>
                  Undercounts heavily under dense occlusion (&gt; 50% missed)
                </td>
              </tr>
              <tr style={{ borderBottom: '1px solid rgba(255, 255, 255, 0.05)' }}>
                <td style={{ padding: '10px 14px', fontWeight: 600, color: 'var(--text-primary)' }}>
                  Density-Assisted Hybrid
                </td>
                <td style={{ padding: '10px 14px', color: 'var(--text-secondary)' }}>
                  Dense transit hubs, festival crowds, corridor bottlenecks
                </td>
                <td style={{ padding: '10px 14px', color: '#10b981' }}>
                  Gated continuous blend recovers occluded headcount without false positives on sparse scenes
                </td>
                <td style={{ padding: '10px 14px', color: '#f59e0b' }}>
                  Requires both models; higher CPU inference latency
                </td>
              </tr>
              <tr>
                <td style={{ padding: '10px 14px', fontWeight: 600, color: 'var(--text-primary)' }}>
                  Standalone Density
                </td>
                <td style={{ padding: '10px 14px', color: 'var(--text-secondary)' }}>
                  Distant wide-angle surveillance (e.g. Mall, stadium stands)
                </td>
                <td style={{ padding: '10px 14px', color: '#10b981' }}>
                  Lowest MAE on distant surveillance views where detector recall collapses
                </td>
                <td style={{ padding: '10px 14px', color: '#ef4444' }}>
                  May integrate spurious density from textured pavement in empty scenes
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
