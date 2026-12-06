import React, { useState } from 'react';
import type { TimelineEntryDTO, IndicatorDTO } from '../../../api/types';

interface CrowdIntelligenceCardProps {
  activeFrameEntry: TimelineEntryDTO | null;
  frameIndex: number;
  fps: number;
}

export const CrowdIntelligenceCard: React.FC<CrowdIntelligenceCardProps> = ({
  activeFrameEntry,
  frameIndex,
  fps,
}) => {
  const [expandedIndicator, setExpandedIndicator] = useState<string | null>(null);

  if (!activeFrameEntry) {
    return null;
  }

  const timestampSeconds = (frameIndex / (fps > 0 ? fps : 25)).toFixed(1);
  const pedCount = activeFrameEntry.pedestrian_count ?? null;
  const activeTracks = activeFrameEntry.active_tracks ?? null;
  const uniqueIds = activeFrameEntry.unique_identities ?? null;
  const coverageProxy = activeFrameEntry.bbox_coverage_proxy ?? null;
  const flowOrder = activeFrameEntry.flow_order_param ?? null;
  const stagnantRatio = activeFrameEntry.stagnant_ratio ?? null;
  const densityMode = activeFrameEntry.density_mode || 'IMAGE_PROXY';

  // Strict backend-only indicators: never generate synthetic indicators if missing
  const indicators: IndicatorDTO[] = activeFrameEntry.indicators ?? [];
  const hasIndicators = indicators.length > 0;
  const frameStatus = activeFrameEntry.status || 'AVAILABLE';

  const getBadgeClass = (state: string) => {
    switch (state) {
      case 'CRITICAL':
        return 'badge-critical';
      case 'HIGH':
        return 'badge-critical';
      case 'ELEVATED':
      case 'WARNING':
        return 'badge-congesting';
      case 'INSUFFICIENT_DATA':
      case 'CALIBRATION_REQUIRED':
      case 'UNAVAILABLE':
        return 'badge-unavailable';
      default:
        return 'badge-safe';
    }
  };

  return (
    <div className="glass-panel" data-testid="crowd-intelligence-card" style={{ padding: 'var(--space-6)' }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 'var(--space-4)' }}>
        <div>
          <h2 className="text-h3" style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span>🧠</span> Real-World Crowd Flow Intelligence (M3.4 / M3.5)
          </h2>
          <p className="text-caption" style={{ margin: '4px 0 0', color: 'var(--text-secondary)' }}>
            Frame {frameIndex} • {timestampSeconds}s • Mode: <span style={{ fontWeight: 600 }}>{densityMode}</span>
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <span className="badge badge-safe">ByteTrack MOT</span>
          {densityMode === 'IMAGE_PROXY' ? (
            <span className="badge badge-congesting" title="Physical calibration unverified; operating in image proxy mode">
              Mode A: Image Proxy
            </span>
          ) : (
            <span className="badge badge-safe">Mode B: Calibrated Metric</span>
          )}
        </div>
      </div>

      {/* Primary Telemetry Grid */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
          gap: 'var(--space-4)',
          marginBottom: 'var(--space-6)',
        }}
      >
        <div className="telemetry-stat-box" style={{ background: 'var(--bg-glass)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-light)' }}>
          <span className="text-caption" style={{ color: 'var(--text-secondary)' }}>Active Pedestrians</span>
          <div data-testid="telemetry-ped-count" style={{ fontSize: '24px', fontWeight: 700, color: 'var(--text-primary)' }}>
            {pedCount !== null ? pedCount : '—'}
          </div>
          <span className="text-caption" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Detections (cls=0)</span>
        </div>

        <div className="telemetry-stat-box" style={{ background: 'var(--bg-glass)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-light)' }}>
          <span className="text-caption" style={{ color: 'var(--text-secondary)' }}>Active Tracks</span>
          <div data-testid="telemetry-active-tracks" style={{ fontSize: '24px', fontWeight: 700, color: 'var(--text-primary)' }}>
            {activeTracks !== null ? activeTracks : '—'}
          </div>
          <span className="text-caption" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Confirmed trajectories</span>
        </div>

        <div className="telemetry-stat-box" style={{ background: 'var(--bg-glass)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-light)' }}>
          <span className="text-caption" style={{ color: 'var(--text-secondary)' }}>Unique IDs to Date</span>
          <div data-testid="telemetry-unique-ids" style={{ fontSize: '24px', fontWeight: 700, color: 'var(--text-primary)' }}>
            {uniqueIds !== null ? uniqueIds : '—'}
          </div>
          <span className="text-caption" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Cumulative pedestrians</span>
        </div>

        <div className="telemetry-stat-box" style={{ background: 'var(--bg-glass)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-light)' }}>
          <span className="text-caption" style={{ color: 'var(--text-secondary)' }}>BBox Coverage Proxy</span>
          <div data-testid="telemetry-coverage-proxy" style={{ fontSize: '24px', fontWeight: 700, color: 'var(--text-primary)' }}>
            {coverageProxy !== null ? `${(coverageProxy * 100).toFixed(1)}%` : '—'}
          </div>
          <span className="text-caption" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Image-space density</span>
        </div>

        <div className="telemetry-stat-box" style={{ background: 'var(--bg-glass)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-light)' }}>
          <span className="text-caption" style={{ color: 'var(--text-secondary)' }}>Flow Order (Φ)</span>
          <div data-testid="telemetry-flow-order" style={{ fontSize: '24px', fontWeight: 700, color: 'var(--text-primary)' }}>
            {flowOrder !== null ? flowOrder.toFixed(2) : '—'}
          </div>
          <span className="text-caption" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
            {flowOrder !== null ? (flowOrder > 0.7 ? 'Laminar directional' : 'Turbulent mixing') : 'Uncomputed'}
          </span>
        </div>

        <div className="telemetry-stat-box" style={{ background: 'var(--bg-glass)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-light)' }}>
          <span className="text-caption" style={{ color: 'var(--text-secondary)' }}>Stagnation Ratio</span>
          <div data-testid="telemetry-stagnant-ratio" style={{ fontSize: '24px', fontWeight: 700, color: 'var(--text-primary)' }}>
            {stagnantRatio !== null ? `${(stagnantRatio * 100).toFixed(0)}%` : '—'}
          </div>
          <span className="text-caption" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Speed &lt; 5 px/s</span>
        </div>
      </div>

      {/* Interpretable Indicators Section */}
      <div>
        <h3 className="text-h4" style={{ margin: '0 0 var(--space-3)', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span>🛡️</span> Deterministic Interpretable Indicators (M3.5)
        </h3>

        {!hasIndicators ? (
          <div
            data-testid="no-indicators-state"
            style={{
              background: 'var(--bg-surface)',
              borderRadius: '6px',
              border: '1px solid var(--border-light)',
              padding: '16px',
              textAlign: 'center',
            }}
          >
            {frameStatus === 'INSUFFICIENT_DATA' ? (
              <div>
                <span className="badge badge-unavailable" data-testid="indicator-status-badge" style={{ marginBottom: '8px', display: 'inline-block' }}>
                  INSUFFICIENT_DATA
                </span>
                <p className="text-body" style={{ margin: 0, color: 'var(--text-secondary)', fontSize: '13px' }}>
                  Insufficient observations in temporal window to evaluate crowd risk indicators.
                </p>
              </div>
            ) : frameStatus === 'CALIBRATION_REQUIRED' ? (
              <div>
                <span className="badge badge-unavailable" data-testid="indicator-status-badge" style={{ marginBottom: '8px', display: 'inline-block' }}>
                  CALIBRATION_REQUIRED
                </span>
                <p className="text-body" style={{ margin: 0, color: 'var(--text-secondary)', fontSize: '13px' }}>
                  Physical ground-plane calibration required to compute metric risk indicators.
                </p>
              </div>
            ) : frameStatus === 'UNAVAILABLE' ? (
              <div>
                <span className="badge badge-unavailable" data-testid="indicator-status-badge" style={{ marginBottom: '8px', display: 'inline-block' }}>
                  UNAVAILABLE
                </span>
                <p className="text-body" style={{ margin: 0, color: 'var(--text-secondary)', fontSize: '13px' }}>
                  Indicator telemetry not provided by the current model execution path.
                </p>
              </div>
            ) : (
              <div>
                <span className="badge badge-unavailable" data-testid="indicator-status-badge" style={{ marginBottom: '8px', display: 'inline-block' }}>
                  NO_DATA
                </span>
                <p className="text-body" style={{ margin: 0, color: 'var(--text-secondary)', fontSize: '13px' }}>
                  No indicator observations recorded for this frame.
                </p>
              </div>
            )}
          </div>
        ) : (
          <div data-testid="indicators-list" style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
            {indicators.map((ind) => {
              const isExpanded = expandedIndicator === ind.indicator_id;
              return (
                <div
                  key={ind.indicator_id}
                  data-testid={`indicator-item-${ind.indicator_id}`}
                  style={{
                    background: 'var(--bg-surface)',
                    borderRadius: '6px',
                    border: '1px solid var(--border-light)',
                    padding: '12px 16px',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                      <span className={`badge ${getBadgeClass(ind.state)}`} style={{ minWidth: '90px', textAlign: 'center' }}>
                        {ind.state}
                      </span>
                      <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>{ind.name}</span>
                      <span className="text-caption" style={{ color: 'var(--text-secondary)' }}>
                        Value: {typeof ind.value === 'number' ? ind.value.toFixed(2) : ind.value} {ind.unit}
                      </span>
                    </div>

                    <button
                      className="btn btn-secondary"
                      style={{ padding: '4px 10px', fontSize: '12px' }}
                      onClick={() => setExpandedIndicator(isExpanded ? null : ind.indicator_id)}
                      aria-expanded={isExpanded}
                    >
                      {isExpanded ? 'Hide Evidence ▲' : 'Explain Evidence ▼'}
                    </button>
                  </div>

                  {/* Explanation text */}
                  <p className="text-body" style={{ margin: '8px 0 0', fontSize: '13px', color: 'var(--text-secondary)' }}>
                    {ind.explanation}
                  </p>

                  {/* Expandable Traceable Evidence Drawer */}
                  {isExpanded && (
                    <div
                      data-testid={`evidence-drawer-${ind.indicator_id}`}
                      style={{
                        marginTop: '10px',
                        padding: '10px 12px',
                        background: 'var(--bg-glass)',
                        borderRadius: '6px',
                        borderLeft: '3px solid var(--primary-accent)',
                        fontSize: '12px',
                      }}
                    >
                      <div style={{ fontWeight: 600, marginBottom: '4px', color: 'var(--text-primary)' }}>
                        Traceable Scientific Evidence:
                      </div>
                      <pre style={{ margin: 0, fontFamily: 'monospace', whiteSpace: 'pre-wrap', color: 'var(--text-secondary)' }}>
                        {JSON.stringify(ind.evidence || {}, null, 2)}
                      </pre>
                      <div style={{ marginTop: '6px', color: 'var(--text-muted)', fontSize: '11px' }}>
                        Confidence: {(ind.confidence * 100).toFixed(0)}% • Region: {ind.region_id} • Observation Window: {ind.window_duration_s}s
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
