import React, { useMemo, useState } from 'react';
import type { IndicatorDTO, TimelineEntryDTO, VideoMetadataDTO } from '../../../api/types';
import {
  buildIndicatorExplanation,
  categorizeIndicator,
  type IndicatorCategory,
} from './indicatorCatalog';

interface CrowdIntelligenceCardProps {
  activeFrameEntry: TimelineEntryDTO | null;
  frameIndex: number;
  fps: number;
  metadata?: VideoMetadataDTO | null;
}

const CATEGORY_OPTIONS: Array<'All' | IndicatorCategory> = [
  'All',
  'Density & Spatial Coverage',
  'Pedestrian Activity & Accumulation',
  'Movement & Flow Kinematics',
  'Persistence & Bottleneck Conditions',
];

export const CrowdIntelligenceCard: React.FC<CrowdIntelligenceCardProps> = ({
  activeFrameEntry,
  frameIndex,
  fps,
  metadata,
}) => {
  const [expandedIndicator, setExpandedIndicator] = useState<string | null>(null);
  const [selectedCategory, setSelectedCategory] = useState<'All' | IndicatorCategory>('All');

  const indicators: IndicatorDTO[] = useMemo(
    () => activeFrameEntry?.indicators ?? [],
    [activeFrameEntry],
  );

  const visibleIndicators = useMemo(() => {
    if (selectedCategory === 'All') return indicators;
    return indicators.filter((ind) => categorizeIndicator(ind.indicator_id) === selectedCategory);
  }, [indicators, selectedCategory]);

  if (!activeFrameEntry) {
    return null;
  }

  const actualFrameNum = activeFrameEntry.source_frame_index ?? activeFrameEntry.frame_index ?? frameIndex;
  const timestampSeconds = (
    activeFrameEntry.timestamp_s != null
      ? activeFrameEntry.timestamp_s
      : (activeFrameEntry.frame_index ?? frameIndex) / (fps > 0 ? fps : 25)
  ).toFixed(2);
  const pedCount = activeFrameEntry.pedestrian_count ?? null;
  const activeTracks = activeFrameEntry.active_tracks ?? null;
  const uniqueIds = activeFrameEntry.unique_identities ?? null;
  const coverageProxy = activeFrameEntry.bbox_coverage_proxy ?? null;
  const unionCoverageProxy = activeFrameEntry.region_measurements?.[0]?.bbox_union_coverage_proxy ?? null;
  const displayCoverageProxy = unionCoverageProxy ?? coverageProxy;
  const flowOrder = activeFrameEntry.flow_order_param ?? null;
  const stagnantRatio = activeFrameEntry.stagnant_ratio ?? null;
  const counterflowRatio = activeFrameEntry.counterflow_ratio ?? null;
  const densityMapCount = activeFrameEntry.density_map_count ?? null;
  const densityAssistedCount = activeFrameEntry.density_assisted_count ?? null;
  const densityMode = activeFrameEntry.density_mode || 'IMAGE_PROXY';
  const regionSpeedPx = activeFrameEntry.region_measurements?.[0]?.mean_speed_px_s ?? null;

  const hasIndicators = indicators.length > 0;
  const frameStatus = activeFrameEntry.status || 'AVAILABLE';
  const hasWarmupWindowGap = flowOrder === null && stagnantRatio === null;

  const getBadgeClass = (state: string) => {
    switch (state) {
      case 'CRITICAL':
      case 'HIGH':
        return 'badge badge-critical';
      case 'ELEVATED':
      case 'WARNING':
        return 'badge badge-warning';
      case 'INSUFFICIENT_DATA':
      case 'CALIBRATION_REQUIRED':
      case 'UNAVAILABLE':
        return 'badge badge-neutral';
      default:
        return 'badge badge-safe';
    }
  };

  return (
    <section
      className="card"
      data-testid="crowd-intelligence-card"
      style={{ padding: '22px 24px', display: 'flex', flexDirection: 'column', gap: '22px' }}
    >
      {/* Section Header */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'flex-start',
          flexWrap: 'wrap',
          gap: '12px',
          borderBottom: '1px solid var(--color-border-subtle)',
          paddingBottom: '14px',
        }}
      >
        <div>
          <h2 className="card-title" style={{ margin: 0, fontSize: '18px' }}>
            Crowd Flow Intelligence &amp; Scientific Evidence
          </h2>
          <p className="caption" style={{ margin: '4px 0 0' }}>
            Sampled Frame #{actualFrameNum} ({timestampSeconds}s) • Spatial Regime:{' '}
            <strong>{densityMode}</strong>
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <span className="badge badge-neutral">
            {metadata?.detector_model
              ? `${metadata.detector_model.toUpperCase()} + ${metadata.tracker_type === 'botsort' ? 'BoT-SORT' : metadata.tracker_type || 'Tracker'}`
              : 'Detection + Multi-Object Tracker'}
          </span>
          {densityMode === 'IMAGE_PROXY' ? (
            <span
              className="badge badge-warning"
              title="Physical calibration unverified; operating strictly in image-space pixel proxy mode"
            >
              Mode A: Image Proxy
            </span>
          ) : (
            <span className="badge badge-safe">Mode B: Calibrated Metric</span>
          )}
        </div>
      </div>

      {/* TIER 1: DIRECTLY OBSERVED vs PROXY MEASUREMENTS (Categorized cleanly) */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px' }}>
          <span className="caption" style={{ fontWeight: 700, letterSpacing: '0.05em', color: 'var(--color-ink)' }}>
            A. PER-FRAME OBSERVED MEASUREMENTS &amp; IMAGE PROXIES
          </span>
          <span className="caption">
            Updates live as you play or scrub the annotated video timeline.
          </span>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(290px, 1fr))',
            gap: '14px',
          }}
        >
          {/* Group 1: Pedestrian Activity (Direct Model & Tracker Outputs) */}
          <div
            style={{
              backgroundColor: 'var(--color-surface)',
              border: '1px solid var(--color-border)',
              padding: '16px',
              display: 'flex',
              flexDirection: 'column',
              gap: '12px',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <strong style={{ fontSize: '13px', color: 'var(--color-ink)' }}>
                Pedestrian Activity
              </strong>
              <span className="badge badge-safe" style={{ fontSize: '10px' }}>
                DIRECT MODEL OUTPUT
              </span>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: '10px' }}>
              <div>
                <div className="caption">Raw Detections</div>
                <div
                  data-testid="telemetry-ped-count"
                  style={{ fontSize: '22px', fontWeight: 700, fontFamily: 'var(--font-mono)', color: 'var(--color-ink)' }}
                >
                  {pedCount !== null ? pedCount : '—'}
                </div>
                <div className="caption" style={{ fontSize: '11px' }}>YOLO cls=0 (pre-track)</div>
              </div>

              <div>
                <div className="caption">Active Tracks</div>
                <div
                  data-testid="telemetry-active-tracks"
                  style={{ fontSize: '22px', fontWeight: 700, fontFamily: 'var(--font-mono)', color: 'var(--color-ink)' }}
                >
                  {activeTracks !== null ? activeTracks : '—'}
                </div>
                <div className="caption" style={{ fontSize: '11px' }}>
                  {metadata?.tracker_type === 'botsort' ? 'BoT-SORT IDs' : 'Tracker IDs'}
                </div>
              </div>

              <div>
                <div className="caption">Cumulative Unique IDs</div>
                <div
                  data-testid="telemetry-unique-ids"
                  style={{ fontSize: '22px', fontWeight: 700, fontFamily: 'var(--font-mono)', color: 'var(--color-ink)' }}
                >
                  {uniqueIds !== null ? uniqueIds : '—'}
                </div>
                <div className="caption" style={{ fontSize: '11px' }}>Seen through frame</div>
              </div>
            </div>

            {(densityMapCount !== null || densityAssistedCount !== null) && (
              <div
                data-testid="telemetry-density-breakdown"
                style={{
                  borderTop: '1px solid var(--color-border-subtle)',
                  paddingTop: '8px',
                  fontSize: '12px',
                  color: 'var(--color-text-secondary)',
                  display: 'flex',
                  flexWrap: 'wrap',
                  gap: '10px',
                }}
              >
                {densityMapCount !== null && (
                  <span>
                    Density-Estimated Headcount (CSRNet): <strong>{densityMapCount.toFixed(1)} heads</strong>
                  </span>
                )}
                {densityAssistedCount !== null && (
                  <span>
                    {activeFrameEntry.estimation_method === 'STANDALONE_DENSITY'
                      ? 'Standalone Density Headcount'
                      : activeFrameEntry.estimation_method === 'DENSITY_ASSISTED_HYBRID'
                      ? 'Final Hybrid Headcount'
                      : 'Final Mode Count'}
                    : <strong>{densityAssistedCount}</strong>
                  </span>
                )}
              </div>
            )}
          </div>

          {/* Group 2: Spatial Coverage & Movement Kinematics (Proxies) */}
          <div
            style={{
              backgroundColor: 'var(--color-surface)',
              border: '1px solid var(--color-border)',
              padding: '16px',
              display: 'flex',
              flexDirection: 'column',
              gap: '12px',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <strong style={{ fontSize: '13px', color: 'var(--color-ink)' }}>
                Spatial Coverage &amp; Flow Kinematics
              </strong>
              <span className="badge badge-warning" style={{ fontSize: '10px' }}>
                IMAGE-SPACE PROXIES
              </span>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: '10px' }}>
              <div>
                <div className="caption">{unionCoverageProxy !== null ? 'BBox Union Coverage' : 'BBox Coverage'}</div>
                <div
                  data-testid="telemetry-coverage-proxy"
                  style={{ fontSize: '22px', fontWeight: 700, fontFamily: 'var(--font-mono)', color: 'var(--color-ink)' }}
                >
                  {displayCoverageProxy !== null ? `${(displayCoverageProxy * 100).toFixed(1)}%` : '—'}
                </div>
                <div className="caption" style={{ fontSize: '11px' }}>
                  {unionCoverageProxy !== null && coverageProxy !== null
                    ? `Sum ${(coverageProxy * 100).toFixed(1)}% (not silhouette or ped/m²)`
                    : 'Not silhouette or ped/m²'}
                </div>
              </div>

              <div>
                <div className="caption">Flow Order (Φ)</div>
                <div
                  data-testid="telemetry-flow-order"
                  style={{ fontSize: '22px', fontWeight: 700, fontFamily: 'var(--font-mono)', color: 'var(--color-ink)' }}
                >
                  {flowOrder !== null ? flowOrder.toFixed(2) : '—'}
                </div>
                <div className="caption" style={{ fontSize: '11px' }}>
                  {flowOrder !== null
                    ? flowOrder > 0.7
                      ? 'Aligned'
                      : 'Multi-directional'
                    : hasWarmupWindowGap
                    ? 'Window warmup'
                    : 'Uncomputed'}
                </div>
              </div>

              <div>
                <div className="caption">Stagnation (&lt;5px/s)</div>
                <div
                  data-testid="telemetry-stagnant-ratio"
                  style={{ fontSize: '22px', fontWeight: 700, fontFamily: 'var(--font-mono)', color: 'var(--color-ink)' }}
                >
                  {stagnantRatio !== null ? `${(stagnantRatio * 100).toFixed(0)}%` : '—'}
                </div>
                <div className="caption" style={{ fontSize: '11px' }}>
                  {regionSpeedPx !== null ? `Mean ${regionSpeedPx.toFixed(0)} px/s` : 'Image speed'}
                </div>
              </div>
            </div>

            <div
              style={{
                borderTop: '1px solid var(--color-border-subtle)',
                paddingTop: '8px',
                fontSize: '12px',
                color: 'var(--color-text-secondary)',
              }}
            >
              {hasWarmupWindowGap
                ? 'Timeline window aggregates require >= 50% of the 3s temporal buffer before reporting Flow Order & Stagnation.'
                : `Counter-flow share: ${counterflowRatio !== null ? `${(counterflowRatio * 100).toFixed(1)}%` : '—'} • Pixel-space indicators depend on camera perspective.`}
            </div>
          </div>
        </div>
      </div>

      {/* TIER 2: DERIVED & EXPERIMENTAL CROWD INDICATORS */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: '10px',
          }}
        >
          <div>
            <h3 style={{ margin: 0, fontSize: '15px', fontWeight: 700, color: 'var(--color-ink)' }}>
              B. Derived Crowd-Flow Indicators (M3.5 Heuristic Rules)
            </h3>
            <p className="caption" style={{ margin: '2px 0 0' }}>
              Status: <strong>UNVALIDATED_EXPERIMENTAL_HEURISTIC</strong> — deterministic rules with hysteresis; click{' '}
              <em>Explain Evidence</em> on any indicator to inspect its formula, limitations, and confidence origin.
            </p>
          </div>

          {hasIndicators && indicators.length > 1 && (
            <div className="segmented-group" role="group" aria-label="Filter indicators by category">
              {CATEGORY_OPTIONS.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  className={`segmented-btn ${selectedCategory === cat ? 'active' : ''}`}
                  onClick={() => setSelectedCategory(cat)}
                  style={{ fontSize: '11px' }}
                >
                  {cat === 'All'
                    ? `All (${indicators.length})`
                    : cat.replace('Pedestrian Activity & ', '').replace('Movement & Flow ', '').replace('Density & ', '').replace('Persistence & ', '')}
                </button>
              ))}
            </div>
          )}
        </div>

        {!hasIndicators ? (
          <div
            data-testid="no-indicators-state"
            style={{
              backgroundColor: 'var(--color-surface)',
              border: '1px solid var(--color-border)',
              padding: '20px',
              textAlign: 'center',
            }}
          >
            {frameStatus === 'INSUFFICIENT_DATA' ? (
              <div>
                <span className="badge badge-neutral" data-testid="indicator-status-badge" style={{ marginBottom: '8px' }}>
                  INSUFFICIENT_DATA
                </span>
                <p className="body-secondary" style={{ margin: 0 }}>
                  Insufficient observations in temporal window to evaluate crowd flow indicators at this frame.
                </p>
              </div>
            ) : frameStatus === 'CALIBRATION_REQUIRED' ? (
              <div>
                <span className="badge badge-neutral" data-testid="indicator-status-badge" style={{ marginBottom: '8px' }}>
                  CALIBRATION_REQUIRED
                </span>
                <p className="body-secondary" style={{ margin: 0 }}>
                  Physical ground-plane calibration is required before computing calibrated metric risk indicators.
                </p>
              </div>
            ) : frameStatus === 'UNAVAILABLE' ? (
              <div>
                <span className="badge badge-neutral" data-testid="indicator-status-badge" style={{ marginBottom: '8px' }}>
                  UNAVAILABLE
                </span>
                <p className="body-secondary" style={{ margin: 0 }}>
                  Indicator telemetry was not emitted by this execution path.
                </p>
              </div>
            ) : (
              <div>
                <span className="badge badge-neutral" data-testid="indicator-status-badge" style={{ marginBottom: '8px' }}>
                  NO_DATA
                </span>
                <p className="body-secondary" style={{ margin: 0 }}>
                  No indicator evaluations recorded for Frame #{actualFrameNum}.
                </p>
              </div>
            )}
          </div>
        ) : (
          <div data-testid="indicators-list" style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            {visibleIndicators.map((ind) => {
              const isExpanded = expandedIndicator === ind.indicator_id;
              const profile = buildIndicatorExplanation(ind, activeFrameEntry, metadata);

              return (
                <div
                  key={ind.indicator_id}
                  data-testid={`indicator-item-${ind.indicator_id}`}
                  style={{
                    backgroundColor: isExpanded ? 'var(--color-canvas)' : 'var(--color-surface)',
                    border: isExpanded ? '1px solid #FEAE0F' : '1px solid var(--color-border)',
                    padding: '14px 16px',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: '10px',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                      <span className={getBadgeClass(ind.state)} style={{ minWidth: '84px', justifyContent: 'center' }}>
                        {ind.state}
                      </span>
                      <div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                          <strong style={{ fontSize: '14px', color: 'var(--color-ink)' }}>{ind.name}</strong>
                          <span
                            className="caption"
                            style={{
                              padding: '1px 6px',
                              backgroundColor: 'var(--color-surface-raised)',
                              border: '1px solid var(--color-border-subtle)',
                              fontSize: '10px',
                            }}
                          >
                            {profile.category}
                          </span>
                        </div>
                        <div className="caption" style={{ marginTop: '2px', display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                          <span className="mono-value" style={{ color: 'var(--color-ink)', fontWeight: 600 }}>
                            {`Value: ${typeof ind.value === 'number' ? ind.value.toFixed(2) : ind.value} ${ind.unit}`}
                          </span>
                          <span>• {profile.epistemicTier}</span>
                          <span className="mono-value" title="Graduated M6 validation evidence tier">
                            • {profile.evidenceLevel}
                          </span>
                        </div>
                      </div>
                    </div>

                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => setExpandedIndicator(isExpanded ? null : ind.indicator_id)}
                      aria-expanded={isExpanded}
                    >
                      {isExpanded ? 'Hide Evidence ▲' : 'Explain Evidence ▼'}
                    </button>
                  </div>

                  {/* Concise 1-sentence summary */}
                  <p className="body-secondary" style={{ margin: '8px 0 0', fontSize: '13px' }}>
                    {profile.plainSummary}
                  </p>

                  {/* 6-Part Scientific Interpretability Panel */}
                  {isExpanded && (
                    <div
                      data-testid={`evidence-drawer-${ind.indicator_id}`}
                      style={{
                        marginTop: '14px',
                        paddingTop: '14px',
                        borderTop: '1px solid var(--color-border)',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: '14px',
                      }}
                    >
                      <div
                        style={{
                          display: 'grid',
                          gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
                          gap: '12px',
                        }}
                      >
                        <div style={{ padding: '12px', backgroundColor: 'var(--color-surface)', border: '1px solid var(--color-border-subtle)' }}>
                          <div className="caption" style={{ fontWeight: 700, color: 'var(--color-ink)', marginBottom: '4px' }}>
                            1. PLAIN-LANGUAGE EXPLANATION
                          </div>
                          <p style={{ margin: 0, fontSize: '13px', lineHeight: 1.5, color: 'var(--color-text-secondary)' }}>
                            {profile.plainExplanation}
                          </p>
                        </div>

                        <div style={{ padding: '12px', backgroundColor: 'var(--color-surface)', border: '1px solid var(--color-border-subtle)' }}>
                          <div className="caption" style={{ fontWeight: 700, color: 'var(--color-ink)', marginBottom: '4px' }}>
                            2. OBSERVED EVIDENCE IN THIS ANALYSIS
                          </div>
                          <p style={{ margin: 0, fontSize: '13px', lineHeight: 1.5, color: 'var(--color-text-secondary)' }}>
                            {profile.observedEvidence}
                          </p>
                        </div>
                      </div>

                      <div
                        style={{
                          display: 'grid',
                          gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
                          gap: '12px',
                        }}
                      >
                        <div style={{ padding: '12px', backgroundColor: 'var(--color-surface)', border: '1px solid var(--color-border-subtle)' }}>
                          <div className="caption" style={{ fontWeight: 700, color: 'var(--color-ink)', marginBottom: '4px' }}>
                            3. CALCULATION &amp; METHODOLOGY
                          </div>
                          <code
                            style={{
                              display: 'block',
                              padding: '6px 8px',
                              marginBottom: '6px',
                              backgroundColor: 'var(--color-surface-raised)',
                              border: '1px solid var(--color-border-subtle)',
                              fontSize: '11px',
                              fontFamily: 'var(--font-mono)',
                              color: 'var(--color-ink)',
                              overflowX: 'auto',
                            }}
                          >
                            {profile.formula}
                          </code>
                          <p style={{ margin: 0, fontSize: '12px', lineHeight: 1.45, color: 'var(--color-text-secondary)' }}>
                            {profile.calculationMethodology}
                          </p>
                        </div>

                        <div style={{ padding: '12px', backgroundColor: 'var(--color-surface)', border: '1px solid var(--color-border-subtle)' }}>
                          <div className="caption" style={{ fontWeight: 700, color: 'var(--color-ink)', marginBottom: '4px' }}>
                            4. REASONABLE INTERPRETATION
                          </div>
                          <p style={{ margin: 0, fontSize: '13px', lineHeight: 1.5, color: 'var(--color-text-secondary)' }}>
                            {profile.interpretation}
                          </p>
                          <p style={{ margin: '6px 0 0', fontSize: '12px', lineHeight: 1.45, color: 'var(--color-ink)' }}>
                            <strong>What Cannot Be Concluded:</strong> {profile.whatCannotBeConcluded}
                          </p>
                          <div className="caption" style={{ marginTop: '8px', fontStyle: 'italic' }}>
                            Basis: {profile.referenceBasis} • Formula {profile.formulaVersion} • Thresholds {profile.thresholdVersion}
                          </div>
                        </div>
                      </div>

                      {/* 5. Limitations & Confidence Audit */}
                      <div
                        style={{
                          padding: '12px 14px',
                          backgroundColor: 'var(--color-status-warning-bg)',
                          border: '1px solid var(--color-status-warning-border)',
                        }}
                      >
                        <div className="caption" style={{ fontWeight: 700, color: 'var(--color-status-warning-text)', marginBottom: '4px' }}>
                          5. LIMITATIONS, ASSUMPTIONS &amp; CONFIDENCE PROVENANCE
                        </div>
                        <p style={{ margin: '0 0 6px', fontSize: '12px', lineHeight: 1.5, color: 'var(--color-ink)' }}>
                          {profile.limitations}
                        </p>
                        <p style={{ margin: 0, fontSize: '12px', lineHeight: 1.5, color: 'var(--color-text-secondary)' }}>
                          <strong>
                            Why {(ind.confidence * 100).toFixed(0)}%{' '}
                            {ind.confidence_semantics === 'DATA_SUFFICIENCY_RATIO' ? 'Data Sufficiency' : 'Confidence'} is shown:
                          </strong>{' '}
                          {profile.confidenceExplanation}
                        </p>
                      </div>

                      {/* 6. Collapsible Traceable Technical Details (raw JSON hidden by default) */}
                      <details
                        style={{
                          backgroundColor: 'var(--color-surface)',
                          border: '1px solid var(--color-border)',
                          padding: '10px 12px',
                        }}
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
                          6. Traceable Technical Details ({ind.indicator_id} •{' '}
                          {ind.confidence_semantics === 'DATA_SUFFICIENCY_RATIO' ? 'Sufficiency' : 'Confidence'}:{' '}
                          {(ind.confidence * 100).toFixed(0)}% • Region: {ind.region_id} • Window:{' '}
                          {ind.window_duration_s}s)
                        </summary>
                        <div style={{ marginTop: '10px', fontSize: '12px', color: 'var(--color-text-secondary)' }}>
                          <div className="mono-value" style={{ marginBottom: '6px' }}>
                            Validation: {ind.validation_status || profile.validationStatus}
                            {ind.evidence_quality ? ` • Quality: ${ind.evidence_quality}` : ''} | Timestamp:{' '}
                            {ind.timestamp_s.toFixed(2)}s | Window: {ind.window_duration_s}s
                          </div>
                          <pre
                            style={{
                              margin: 0,
                              padding: '10px',
                              backgroundColor: 'var(--color-surface-raised)',
                              border: '1px solid var(--color-border-subtle)',
                              fontFamily: 'var(--font-mono)',
                              fontSize: '11px',
                              whiteSpace: 'pre-wrap',
                              color: 'var(--color-ink)',
                            }}
                          >
                            {JSON.stringify(ind.evidence || {}, null, 2)}
                          </pre>
                        </div>
                      </details>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
};
