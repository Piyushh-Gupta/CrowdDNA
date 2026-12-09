import type { FC } from 'react';
import type { CombinedDiagnosticReport } from '../../../api/types';

export interface OverviewSectionProps {
  report: CombinedDiagnosticReport;
  onJumpToFrame: (sampleIndex: number) => void;
  onOpenGraphs: () => void;
  onOpenFrameAnalysis: () => void;
  onOpenScience?: () => void;
}

export const OverviewSection: FC<OverviewSectionProps> = ({
  report,
  onJumpToFrame,
  onOpenGraphs,
  onOpenFrameAnalysis,
  onOpenScience,
}) => {
  const q = report.quantitative_findings;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }} data-testid="results-overview-section">
      {/* Executive Summary Banner */}
      <section className="card" style={{ padding: '20px 22px', borderLeft: '4px solid var(--color-amber, #FEAE0F)' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '12px', flexWrap: 'wrap' }}>
          <div>
            <span className="caption" style={{ textTransform: 'uppercase', letterSpacing: '0.06em', fontWeight: 700 }}>
              Executive Summary • {q.calibration_mode}
            </span>
            <p style={{ margin: '6px 0 0', fontSize: '15px', lineHeight: 1.55, color: 'var(--color-ink)', fontWeight: 500 }}>
              {report.executive_summary}
            </p>
          </div>
          <span className="badge badge-neutral">{q.counting_mode.replace(/_/g, ' ')}</span>
        </div>

        <p className="caption" style={{ margin: '10px 0 0' }}>
          {q.note_occupancy_vs_unique}
        </p>
      </section>

      {/* Clean 4-Metric Quantitative Strip */}
      <div className="grid-4">
        <div className="card" style={{ padding: '14px 16px' }}>
          <div className="caption">Average Crowd (Simultaneous)</div>
          <div style={{ fontSize: '24px', fontWeight: 700, marginTop: '4px' }}>
            {q.mean_selected_headcount.toFixed(1)}
          </div>
          <div className="caption">pedestrians per sampled frame</div>
        </div>
        <div className="card" style={{ padding: '14px 16px' }}>
          <div className="caption">Peak Crowd (Simultaneous)</div>
          <div style={{ fontSize: '24px', fontWeight: 700, marginTop: '4px' }}>
            {q.peak_selected_headcount}
          </div>
          <div className="caption">
            {q.peak_selected_frame != null ? `Frame #${q.peak_selected_frame} (${q.peak_selected_s ?? 0}s)` : 'Peak sample'}
          </div>
        </div>
        <div className="card" style={{ padding: '14px 16px' }}>
          <div className="caption">Cumulative Unique Track IDs</div>
          <div style={{ fontSize: '24px', fontWeight: 700, marginTop: '4px' }}>
            {q.cumulative_unique_identities ?? '—'}
          </div>
          <div className="caption">Distinct IDs seen (not simultaneous)</div>
        </div>
        <div className="card" style={{ padding: '14px 16px' }}>
          <div className="caption">Observation Coverage</div>
          <div style={{ fontSize: '24px', fontWeight: 700, marginTop: '4px' }}>
            {q.analyzed_frames} frames
          </div>
          <div className="caption">
            {q.sampling_gaps > 0 ? `${q.sampling_gaps} gap(s) · ` : ''}
            {q.insufficient_frames} warmup/incomplete
          </div>
        </div>
      </div>

      {/* Significant Event Intervals */}
      <section className="card" style={{ padding: '18px 20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px', gap: '8px', flexWrap: 'wrap' }}>
          <div>
            <h3 className="card-title" style={{ margin: 0 }}>Significant Event Intervals ({report.significant_intervals.length})</h3>
            <p className="caption" style={{ margin: '2px 0 0' }}>
              Aggregated sustained indicator episodes (single-frame noise suppressed; M6 caveats attached).
            </p>
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={onOpenGraphs}>
            View in Graphs &amp; Trends
          </button>
        </div>

        {report.significant_intervals.length === 0 ? (
          <p style={{ margin: 0, fontSize: '13px', color: 'var(--color-text-secondary)' }}>
            No sustained elevated crowd episodes occurred across this video. Indicators remained at baseline levels throughout the observation window.
          </p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            {report.significant_intervals.map((ep) => (
              <div
                key={ep.episode_id}
                style={{
                  border: '1px solid var(--color-border-subtle)',
                  borderRadius: '8px',
                  padding: '12px 14px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '6px',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                    <strong>{ep.indicator_name}</strong>
                    <span className={`badge ${ep.peak_state === 'CRITICAL' || ep.peak_state === 'HIGH' ? 'badge-critical' : 'badge-warning'}`}>
                      {ep.peak_state}
                    </span>
                    <span className="caption">{ep.onset_s.toFixed(1)}s – {ep.end_s.toFixed(1)}s ({ep.duration_s.toFixed(1)}s)</span>
                  </div>
                  <div style={{ display: 'flex', gap: '6px' }}>
                    <button
                      type="button"
                      className="btn btn-outline btn-sm"
                      onClick={() => {
                        onJumpToFrame(ep.peak_sample_index);
                        onOpenFrameAnalysis();
                      }}
                    >
                      Jump to Peak (#{ep.peak_frame})
                    </button>
                  </div>
                </div>
                <p style={{ margin: 0, fontSize: '13px' }}>{ep.summary}</p>
                <p className="caption" style={{ margin: 0 }}>
                  Provenance: {ep.supporting_observations} obs · {ep.validation_status} · {ep.caveat}
                </p>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Major Findings, Chronological Narrative & Recommendations */}
      <div className="grid-2">
        <section className="card" style={{ padding: '18px 20px' }}>
          <h3 className="card-title" style={{ marginTop: 0 }}>Chronological Flow &amp; Spatial Summary</h3>
          <ul style={{ margin: '8px 0 0', paddingLeft: '18px', display: 'grid', gap: '6px', fontSize: '13px' }}>
            {report.chronological_narrative.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
            {report.spatial_findings.findings.slice(0, 2).map((line, i) => (
              <li key={`sp-${i}`}>{line}</li>
            ))}
          </ul>
        </section>

        <section className="card" style={{ padding: '18px 20px' }}>
          <h3 className="card-title" style={{ marginTop: 0 }}>Recommendations &amp; Hypotheses</h3>
          <ul style={{ margin: '8px 0 0', paddingLeft: '18px', display: 'grid', gap: '6px', fontSize: '13px' }}>
            {report.investigation_recommendations.map((rec, i) => (
              <li key={`rec-${i}`}><strong>Recommended check:</strong> {rec}</li>
            ))}
            {report.possible_explanations.map((hyp, i) => (
              <li key={`hyp-${i}`}><strong>Hypothesis (unverified):</strong> {hyp}</li>
            ))}
          </ul>
          <p className="caption" style={{ margin: '10px 0 0' }}>{report.epistemic_notice}</p>
        </section>
      </div>

      {/* Compact Material Limitations Strip (always visible in default Overview) */}
      {report.reliability_and_limitations.length > 0 && (
        <section
          className="card"
          style={{ padding: '14px 18px', borderLeft: '4px solid var(--color-border-strong, #94A3B8)' }}
          data-testid="overview-limitations-strip"
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap', marginBottom: '6px' }}>
            <strong style={{ fontSize: '13px' }}>Measurement Boundaries &amp; Key Limitations</strong>
            {onOpenScience && (
              <button type="button" className="btn btn-outline btn-sm" onClick={onOpenScience}>
                Full Scientific Evidence
              </button>
            )}
          </div>
          <ul style={{ margin: 0, paddingLeft: '18px', display: 'grid', gap: '3px', fontSize: '12.5px', color: 'var(--color-text-secondary)' }}>
            {report.reliability_and_limitations.slice(0, 3).map((lim, i) => (
              <li key={i}>{lim}</li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
};
