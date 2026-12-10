import { useState, type FC } from 'react';
import type { CombinedDiagnosticReport, SpatialCellSummary, TimelineEntryDTO } from '../../../api/types';
import { RegionRiskBreakdown } from '../../dashboard/components/RegionRiskBreakdown';

export interface SpatialAnalysisSectionProps {
  report: CombinedDiagnosticReport;
  activeFrameEntry: TimelineEntryDTO | null;
  frameIndex: number;
  fps: number;
  isCalibrated: boolean;
  modelName?: string | null;
}

export const SpatialAnalysisSection: FC<SpatialAnalysisSectionProps> = ({
  report,
  activeFrameEntry,
  frameIndex,
  fps,
  isCalibrated,
  modelName,
}) => {
  const spatial = report.spatial_findings;
  const [selectedCell, setSelectedCell] = useState<SpatialCellSummary | null>(null);
  const maxOcc = Math.max(0.01, ...spatial.cells.map((c) => c.mean_occupancy));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }} data-testid="results-spatial-section">
      <div className="grid-2" style={{ gap: '14px' }}>
        <section className="card" style={{ padding: '18px 20px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px', flexWrap: 'wrap', gap: '8px' }}>
            <div>
              <h3 className="card-title" style={{ margin: 0 }}>Spatial Concentration &amp; Directional Flow Grid</h3>
              <p className="caption" style={{ margin: '2px 0 0' }}>
                {spatial.coordinate_regime} view · Click any grid cell to inspect local density and net flow.
              </p>
            </div>
            <span className="badge badge-neutral">
              {spatial.grid_rows > 0 ? `${spatial.grid_rows}×${spatial.grid_cols} zones` : 'Region-only'}
            </span>
          </div>

          {spatial.cells.length > 0 && spatial.grid_rows > 0 && spatial.grid_cols > 0 ? (
            <svg viewBox="0 0 600 320" style={{ width: '100%', height: 'auto', display: 'block', background: '#0F172A', borderRadius: '8px' }} role="img" aria-label="Spatial concentration heatmap and directional flow grid">
              {spatial.cells.map((cell) => {
                const cellW = 600 / spatial.grid_cols;
                const cellH = 320 / spatial.grid_rows;
                const x = cell.col * cellW;
                const y = cell.row * cellH;
                const intensity = Math.min(1, cell.mean_occupancy / maxOcc);
                const alpha = 0.08 + intensity * 0.72;
                const isSelected = selectedCell?.row === cell.row && selectedCell?.col === cell.col;
                const cx = x + cellW / 2;
                const cy = y + cellH / 2;
                const dx = cell.mean_dx_px_s ?? 0;
                const dy = cell.mean_dy_px_s ?? 0;
                const mag = Math.hypot(dx, dy);
                const arrowLen = mag > 1 ? Math.min(28, 8 + mag * 0.35) : 0;
                const ax = mag > 1 ? (dx / mag) * arrowLen : 0;
                const ay = mag > 1 ? (dy / mag) * arrowLen : 0;

                return (
                  <g key={`${cell.row}-${cell.col}`} style={{ cursor: 'pointer' }} onClick={() => setSelectedCell(cell)}>
                    <rect
                      x={x + 1}
                      y={y + 1}
                      width={cellW - 2}
                      height={cellH - 2}
                      fill={`rgba(245, 158, 11, ${alpha.toFixed(2)})`}
                      stroke={isSelected ? '#FFFFFF' : 'rgba(148,163,184,0.35)'}
                      strokeWidth={isSelected ? 2.5 : 1}
                      rx="4"
                    />
                    <text x={x + 8} y={y + 18} fill="#F8FAFC" fontSize="11" fontWeight="bold">
                      {cell.mean_occupancy.toFixed(1)}
                    </text>
                    {arrowLen > 0 && (
                      <>
                        <line x1={cx} y1={cy} x2={cx + ax} y2={cy + ay} stroke="#38BDF8" strokeWidth="2.2" />
                        <circle cx={cx + ax} cy={cy + ay} r="3" fill="#38BDF8" />
                      </>
                    )}
                  </g>
                );
              })}
            </svg>
          ) : (
            <p className="caption" style={{ margin: '12px 0 0' }}>
              {spatial.dominant_flow_description}
            </p>
          )}

          {selectedCell && (
            <div style={{ marginTop: '10px', padding: '10px 12px', borderRadius: '8px', background: 'var(--color-surface)', border: '1px solid var(--color-border-subtle)', fontSize: '12.5px' }}>
              <strong>{selectedCell.label}:</strong> mean {selectedCell.mean_occupancy.toFixed(2)} tracks/frame, peak {selectedCell.peak_occupancy} tracks
              {selectedCell.mean_speed_px_s != null ? `, net vector speed ${selectedCell.mean_speed_px_s.toFixed(1)} px/s (${selectedCell.sample_vectors} steps)` : ''}.
            </div>
          )}
        </section>

        <section className="card" style={{ padding: '18px 20px', display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <h3 className="card-title" style={{ margin: 0 }}>Spatial Hotspots &amp; Region Telemetry</h3>
          <p style={{ margin: 0, fontSize: '13px' }}>{spatial.dominant_flow_description}</p>
          <div>
            <div style={{ fontSize: '12px', fontWeight: 700, marginBottom: '4px' }}>Top Concentration Hotspots</div>
            {spatial.hotspots.length > 0 ? (
              <ul style={{ margin: 0, paddingLeft: '16px', fontSize: '12.5px' }}>
                {spatial.hotspots.map((h, i) => <li key={i}>{h}</li>)}
              </ul>
            ) : (
              <p className="caption" style={{ margin: 0 }}>No localized concentration hotspots observed.</p>
            )}
          </div>
          {spatial.virtual_lines.length > 0 && (
            <div>
              <div style={{ fontSize: '12px', fontWeight: 700, marginBottom: '4px' }}>Virtual Line Crossings (Experimental)</div>
              <ul style={{ margin: 0, paddingLeft: '16px', fontSize: '12.5px' }}>
                {spatial.virtual_lines.map((vl, i) => (
                  <li key={i}>
                    {String(vl.line_name ?? `Line ${i + 1}`)}: {String(vl.in_count ?? 0)} in / {String(vl.out_count ?? 0)} out
                  </li>
                ))}
              </ul>
            </div>
          )}
          <div>
            <div style={{ fontSize: '12px', fontWeight: 700, marginBottom: '4px' }}>Spatial Limitations</div>
            <ul style={{ margin: 0, paddingLeft: '16px', fontSize: '12px', color: 'var(--color-text-secondary)' }}>
              {spatial.limitations.map((lim, i) => <li key={i}>{lim}</li>)}
            </ul>
          </div>
        </section>
      </div>

      <RegionRiskBreakdown
        activeFrameEntry={activeFrameEntry}
        frameIndex={frameIndex}
        fps={fps}
        isCalibrated={isCalibrated}
        modelName={modelName}
      />
    </div>
  );
};
