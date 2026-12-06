import type { FC } from 'react';
import type { RiskPredictionDTO, TimelineEntryDTO } from '../../../api/types';
import '../dashboard.css';
import { auditSceneConfidence } from './indicatorCatalog';

export interface RegionRiskBreakdownProps {
  activeFrameEntry?: TimelineEntryDTO | null;
  frameIndex: number;
  fps?: number;
  isCalibrated?: boolean;
  modelName?: string | null;
}

const getRiskColor = (label: string): { text: string; bg: string; fill: string } => {
  const l = label.toLowerCase();
  if (l.includes('critical') || l.includes('gridlock')) {
    return {
      text: 'var(--risk-critical)',
      bg: 'var(--risk-critical-bg)',
      fill: 'var(--risk-critical)',
    };
  }
  if (l.includes('congest')) {
    return {
      text: 'var(--risk-congesting)',
      bg: 'var(--risk-congesting-bg)',
      fill: 'var(--risk-congesting)',
    };
  }
  return {
    text: 'var(--risk-safe)',
    bg: 'var(--risk-safe-bg)',
    fill: 'var(--risk-safe)',
  };
};

export const RegionRiskBreakdown: FC<RegionRiskBreakdownProps> = ({
  activeFrameEntry,
  frameIndex,
  fps = 30,
  isCalibrated = false,
  modelName,
}) => {
  const predictions: RiskPredictionDTO[] = activeFrameEntry?.predictions || [];
  const safeFps = fps > 0 ? fps : 30;
  const frameNum = activeFrameEntry?.source_frame_index ?? activeFrameEntry?.frame_index ?? frameIndex;
  const timestamp = (
    activeFrameEntry?.timestamp_s != null
      ? activeFrameEntry.timestamp_s
      : (activeFrameEntry?.frame_index ?? frameIndex) / safeFps
  ).toFixed(2);

  const isSceneScope =
    predictions.length > 0 &&
    (predictions[0].scope === 'SCENE' || activeFrameEntry?.scope === 'SCENE');

  const safeCount = predictions.filter((p) => p.label.toLowerCase().includes('safe')).length;
  const congestingCount = predictions.filter((p) =>
    p.label.toLowerCase().includes('congest')
  ).length;
  const criticalCount = predictions.filter((p) => {
    const l = p.label.toLowerCase();
    return l.includes('critical') || l.includes('gridlock');
  }).length;

  return (
    <section className="card dash-card" aria-labelledby="region-breakdown-heading">
      <div className="dash-card-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
          <h2 id="region-breakdown-heading" className="dash-card-title">
            {isSceneScope ? 'Macroscopic Scene Flow Assessment' : 'Region-Level Risk & Score Breakdown'}
          </h2>
          <span className="caption">
            Frame #{frameNum} ({timestamp}s)
          </span>
        </div>

        <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
          {predictions.length > 0 && !isSceneScope ? (
            <>
              {criticalCount > 0 && <span className="badge badge-critical">{criticalCount} Critical</span>}
              {congestingCount > 0 && <span className="badge badge-warning">{congestingCount} Congesting</span>}
              {safeCount > 0 && <span className="badge badge-safe">{safeCount} Safe</span>}
            </>
          ) : (
            <span className="badge badge-neutral">
              {isCalibrated ? 'PHYSICAL MODE B' : 'HEURISTIC MODE A'}
            </span>
          )}
        </div>
      </div>

      {predictions.length === 0 ? (
        <div style={{ padding: '16px', textAlign: 'center', color: 'var(--color-text-secondary)', fontSize: '13px' }}>
          {activeFrameEntry?.status === 'INSUFFICIENT_DATA'
            ? `Temporal buffer warming up for Frame #${frameNum} (requires window sequence fill before scene classification).`
            : activeFrameEntry?.status === 'UNAVAILABLE'
            ? `Scene risk predictions unavailable for Frame #${frameNum}.`
            : `No tracked entities in Frame #${frameNum}.`}
        </div>
      ) : isSceneScope ? (
        <div className="scene-assessment-container" data-testid="scene-risk-card">
          {(() => {
            const p = predictions[0];
            const isGateActive =
              p.status === 'CALIBRATION_REQUIRED' ||
              p.label === 'CALIBRATION_REQUIRED' ||
              activeFrameEntry?.status === 'CALIBRATION_REQUIRED';
            const isCalReq = isGateActive || !isCalibrated;
            const displayLabel = isGateActive ? 'CALIBRATION_REQUIRED' : p.label;
            const confPct = isGateActive ? 0 : Math.min(100, Math.max(0, p.confidence * 100));
            const color = isGateActive
              ? { fill: 'var(--color-border-strong, #9ca3af)', text: 'var(--color-text-secondary)' }
              : getRiskColor(displayLabel);
            const confAudit = auditSceneConfidence(!isCalReq, modelName, isGateActive ? 0 : p.confidence);

            return (
              <div className="region-item-card" style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div className="region-header" style={{ marginBottom: 0 }}>
                  <div>
                    <span className="region-id-label" style={{ fontWeight: 700, fontSize: '14px' }}>
                      Global Scene Flow Assessment
                    </span>
                    <div className="caption">
                      Evaluated across full camera view •{' '}
                      {isGateActive
                        ? 'Classification gated (Calibration Required)'
                        : isCalReq
                        ? 'Uncalibrated heuristic'
                        : 'Calibrated metric classification'}
                    </div>
                  </div>
                  <span
                    className={`badge ${
                      isGateActive
                        ? 'badge-warning'
                        : displayLabel.toLowerCase().includes('critical') || displayLabel.toLowerCase().includes('gridlock')
                        ? 'badge-critical'
                        : displayLabel.toLowerCase().includes('congest')
                        ? 'badge-warning'
                        : 'badge-safe'
                    }`}
                    data-testid="scene-risk-label"
                  >
                    {displayLabel}
                  </span>
                </div>

                {isCalReq && (
                  <div
                    data-testid="uncalibrated-warning"
                    className="callout callout-warning"
                    style={{ margin: 0, padding: '10px 12px', fontSize: '12px' }}
                  >
                    <strong>Camera uncalibrated (Mode A):</strong> Physical density (ped/m²) and speed (m/s) are unavailable. Fail-closed gating withholds Safe/Congesting/Critical labels until verified ground-plane calibration is supplied.
                  </div>
                )}

                <div className="confidence-bar-container">
                  <div className="confidence-bar-header">
                    <span>
                      {isGateActive
                        ? 'Classification Gate Status (Gated)'
                        : isCalReq
                        ? 'Rule Output Score (Not System Accuracy)'
                        : 'Classifier Confidence Score'}
                    </span>
                    <span
                      data-testid="scene-risk-confidence"
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontWeight: 700,
                        color: color.text,
                      }}
                    >
                      {isGateActive ? 'Unavailable (Calibration Required)' : `${confPct.toFixed(1)}%`}
                    </span>
                  </div>

                  {!isGateActive && (
                    <div
                      className="confidence-bar-track"
                      role="progressbar"
                      aria-valuenow={Math.round(confPct)}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-label={`Scene risk score: ${confPct.toFixed(1)}%`}
                    >
                      <div
                        className="confidence-bar-fill"
                        style={{
                          width: `${confPct}%`,
                          backgroundColor: color.fill,
                        }}
                      />
                    </div>
                  )}
                </div>

                {(p.estimated_density != null || p.mean_speed != null) && (
                  <div
                    style={{
                      display: 'flex',
                      gap: '20px',
                      flexWrap: 'wrap',
                      padding: '10px 12px',
                      backgroundColor: 'var(--color-canvas)',
                      border: '1px solid var(--color-border-subtle)',
                      fontSize: '12px',
                    }}
                  >
                    {p.estimated_density != null && (
                      <div>
                        <span className="caption">Estimated Physical Density: </span>
                        <strong data-testid="scene-density-metric" className="mono-value">
                          {p.estimated_density.toFixed(2)} ped/m²
                        </strong>
                      </div>
                    )}
                    {p.mean_speed != null && (
                      <div>
                        <span className="caption">Mean Physical Speed: </span>
                        <strong data-testid="scene-speed-metric" className="mono-value">
                          {p.mean_speed.toFixed(2)} m/s
                        </strong>
                      </div>
                    )}
                  </div>
                )}

                <details
                  style={{
                    backgroundColor: 'var(--color-canvas)',
                    border: '1px solid var(--color-border-subtle)',
                    padding: '8px 12px',
                  }}
                >
                  <summary style={{ cursor: 'pointer', fontSize: '12px', fontWeight: 600, color: 'var(--color-ink)' }}>
                    What does &ldquo;{confPct.toFixed(1)}%&rdquo; represent mathematically?
                  </summary>
                  <div style={{ marginTop: '8px', fontSize: '12px', lineHeight: 1.5, color: 'var(--color-text-secondary)' }}>
                    <p style={{ margin: '0 0 6px' }}>
                      <strong>Mechanism:</strong> {confAudit.mechanism}
                    </p>
                    <p style={{ margin: 0, color: 'var(--color-status-warning-text)' }}>
                      <strong>Honest Limitation:</strong> {confAudit.calibrationNote}
                    </p>
                  </div>
                </details>
              </div>
            );
          })()}
        </div>
      ) : (
        <div className="regions-grid" data-testid="regions-grid">
          {predictions.map((p) => {
            const confPct = Math.min(100, Math.max(0, p.confidence * 100));
            const color = getRiskColor(p.label);

            return (
              <div
                key={p.region_id}
                className="region-item-card"
                data-testid={`region-card-${p.region_id}`}
              >
                <div className="region-header">
                  <span className="region-id-label">Region #{p.region_id}</span>
                  <span
                    className={`badge ${
                      p.label.toLowerCase().includes('critical') || p.label.toLowerCase().includes('gridlock')
                        ? 'badge-critical'
                        : p.label.toLowerCase().includes('congest')
                        ? 'badge-warning'
                        : 'badge-safe'
                    }`}
                  >
                    {p.label}
                  </span>
                </div>

                <div className="confidence-bar-container">
                  <div className="confidence-bar-header">
                    <span>Class Score (Not Accuracy)</span>
                    <span
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontWeight: 700,
                        color: color.text,
                      }}
                    >
                      {confPct.toFixed(1)}%
                    </span>
                  </div>

                  <div
                    className="confidence-bar-track"
                    role="progressbar"
                    aria-valuenow={Math.round(confPct)}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-label={`Region ${p.region_id} score: ${confPct.toFixed(1)}%`}
                  >
                    <div
                      className="confidence-bar-fill"
                      style={{
                        width: `${confPct}%`,
                        backgroundColor: color.fill,
                      }}
                    />
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
};
