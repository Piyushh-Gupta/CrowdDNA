import type { FC } from 'react';
import { Link } from 'react-router-dom';
import { apiClient } from '../../../api/client';
import type { CountingModeType, JobResponse, TimelineEntryDTO } from '../../../api/types';

export interface AnalysisSummaryHeroProps {
  job: JobResponse;
  onJumpToFrame?: (frameIndex: number) => void;
  onJumpToVideo?: () => void;
}

const MODE_LABELS: Record<string, string> = {
  discrete_tracking: 'Discrete Tracking (Multi-Object)',
  hybrid: 'Density-Assisted Hybrid (Tracking + CSRNet)',
  standalone_density: 'Standalone Density Map (CSRNet VGG-16)',
};

export const AnalysisSummaryHero: FC<AnalysisSummaryHeroProps> = ({
  job,
  onJumpToFrame,
  onJumpToVideo,
}) => {
  const result = job.result;
  const timeline: TimelineEntryDTO[] = result?.timeline || [];
  const meta = result?.metadata;
  const isCalibrated = Boolean(result?.calibration?.is_calibrated);
  const countingMode = (job.counting_mode as CountingModeType) || 'discrete_tracking';
  const hasMotTracks = Boolean(
    result?.has_mot_predictions || (result?.mot_predictions && result.mot_predictions.length > 0)
  );
  const isLegacyPreM5 =
    timeline.length > 0 &&
    timeline[0]?.source_frame_index == null &&
    timeline[0]?.timestamp_s == null &&
    !meta?.detector_model;

  // Derive strictly from backend timeline observations (no invented metrics)
  let minCount = Infinity;
  let maxCount = 0;
  let maxCountSampleIdx = 0;
  let maxRawDet = 0;
  let maxActiveTracks = 0;
  let maxUniqueIds = 0;
  let maxCoveragePct = 0;
  let hasCsrnet = false;
  let maxCsrnetCount = 0;

  let safeFrames = 0;
  let congestingFrames = 0;
  let criticalFrames = 0;
  let peakElevatedIndicator: { name: string; state: string; sampleIdx: number; frameIdx: number } | null = null;

  timeline.forEach((entry, idx) => {
    const obsCount = entry.density_assisted_count ?? entry.active_tracks ?? entry.pedestrian_count ?? 0;
    if (obsCount < minCount) minCount = obsCount;
    if (obsCount > maxCount) {
      maxCount = obsCount;
      maxCountSampleIdx = idx;
    }
    if (typeof entry.pedestrian_count === 'number') {
      maxRawDet = Math.max(maxRawDet, entry.pedestrian_count);
    }
    if (typeof entry.active_tracks === 'number') {
      maxActiveTracks = Math.max(maxActiveTracks, entry.active_tracks);
    }
    if (typeof entry.unique_identities === 'number' && entry.unique_identities > maxUniqueIds) {
      maxUniqueIds = entry.unique_identities;
    }
    if (typeof entry.bbox_coverage_proxy === 'number' && entry.bbox_coverage_proxy * 100 > maxCoveragePct) {
      maxCoveragePct = entry.bbox_coverage_proxy * 100;
    }
    if (typeof entry.density_map_count === 'number') {
      hasCsrnet = true;
      maxCsrnetCount = Math.max(maxCsrnetCount, entry.density_map_count);
    }

    const pred = entry.predictions?.[0];
    const isGatedCal =
      !pred ||
      pred.status === 'CALIBRATION_REQUIRED' ||
      entry.status === 'CALIBRATION_REQUIRED' ||
      pred.label === 'CALIBRATION_REQUIRED';
    if (!isGatedCal && pred) {
      const label = pred.label.toLowerCase();
      if (label.includes('critical') || label.includes('gridlock')) criticalFrames += 1;
      else if (label.includes('congest')) congestingFrames += 1;
      else if (label.includes('safe')) safeFrames += 1;
    }

    (entry.indicators || []).forEach((ind) => {
      if (ind.state === 'CRITICAL' || ind.state === 'HIGH' || ind.state === 'ELEVATED') {
        const rank = (s: string) => (s === 'CRITICAL' ? 3 : s === 'HIGH' ? 2 : 1);
        if (!peakElevatedIndicator || rank(ind.state) > rank(peakElevatedIndicator.state)) {
          peakElevatedIndicator = {
            name: ind.name,
            state: ind.state,
            sampleIdx: idx,
            frameIdx: entry.source_frame_index ?? entry.frame_index ?? idx,
          };
        }
      }
    });
  });

  if (minCount === Infinity) minCount = 0;

  const classifiedFrames = safeFrames + congestingFrames + criticalFrames;
  const dominantRegime =
    criticalFrames > 0
      ? 'Severe Gridlock / Critical Heuristic Alert Detected'
      : congestingFrames > 0
      ? 'Transient Congestion Heuristic Flagged'
      : safeFrames > 0
      ? 'Nominal Uncongested Flow Regime (Heuristic)'
      : !isCalibrated
      ? 'Risk Classification Gated (Calibration Required) — Pedestrian Telemetry Complete'
      : 'Pedestrian Tracking Complete (Classifier Window Warmup)';

  const peakSample = timeline[maxCountSampleIdx];
  const peakFrameNumber = peakSample?.source_frame_index ?? peakSample?.frame_index ?? maxCountSampleIdx;
  const durationDisplay = meta ? `${meta.duration_seconds.toFixed(2)}s` : '—';

  return (
    <section
      className="card"
      data-testid="analysis-summary-hero"
      aria-labelledby="analysis-summary-heading"
      style={{
        borderLeft: '4px solid #FEAE0F',
        padding: '22px 24px',
        display: 'flex',
        flexDirection: 'column',
        gap: '18px',
      }}
    >
      {/* Top Status & Context Row */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: '10px',
          borderBottom: '1px solid var(--color-border-subtle)',
          paddingBottom: '12px',
        }}
      >
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '8px' }}>
          <span className="badge badge-safe">ANALYSIS COMPLETED</span>
          <span className="badge badge-neutral">
            {job.source_filename || `Job ${job.job_id.slice(0, 8)}`}
          </span>
          <span className="badge badge-warning">
            {isCalibrated ? 'MODE B: PHYSICAL METRIC (m²)' : 'MODE A: IMAGE PROXY (px)'}
          </span>
          <span className="badge badge-neutral" title="Risk states and M3.5 indicators are uncalibrated heuristics">
            UNVALIDATED_EXPERIMENTAL_HEURISTIC
          </span>
          {isLegacyPreM5 && (
            <span
              className="badge badge-warning"
              data-testid="legacy-job-notice"
              title="Pre-M5 historical job: source-frame timestamps, model provenance, and MOT track exports were not recorded"
            >
              LEGACY PRE-M5 RECORD (LIMITED PROVENANCE)
            </span>
          )}
        </div>

        <span
          className="mono-value"
          style={{ fontSize: '11px', color: 'var(--color-text-secondary)' }}
        >
          {MODE_LABELS[countingMode] || countingMode}
          {meta?.detector_model || meta?.tracker_type
            ? ` • ${meta.detector_model || 'YOLOv8'}${meta.detector_imgsz ? `@${meta.detector_imgsz}` : ''} + ${meta.tracker_type === 'botsort' ? 'BoT-SORT' : meta.tracker_type || 'Tracker'}`
            : ''}
        </span>
      </div>

      {/* Headline Finding Synthesis */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        <h2
          id="analysis-summary-heading"
          style={{ margin: 0, fontSize: '21px', fontWeight: 700, color: 'var(--color-ink)', lineHeight: 1.25 }}
        >
          {dominantRegime}
        </h2>
        <p style={{ margin: 0, fontSize: '14px', color: 'var(--color-text-secondary)', lineHeight: 1.55, maxWidth: '88ch' }}>
          Across <strong>{timeline.length} sampled frames</strong>
          {meta
            ? ` (${durationDisplay} @ ${meta.fps.toFixed(1)} FPS source, ${meta.width}×${meta.height}, step ${meta.sample_rate}×${meta.effective_fps ? ` / ${meta.effective_fps.toFixed(1)} FPS analyzed` : ''})`
            : ''}
          , final mode headcount ranged between <strong>{minCount}</strong> and <strong>{maxCount}</strong> pedestrians per frame
          {maxRawDet > 0 || maxActiveTracks > 0
            ? ` (raw YOLO detections peaked at ${maxRawDet}; active ${meta?.tracker_type === 'botsort' ? 'BoT-SORT' : 'tracker'} tracks peaked at ${maxActiveTracks}`
            : ''}
          {maxUniqueIds > 0 ? `${maxRawDet > 0 || maxActiveTracks > 0 ? ', ' : ' ('}${maxUniqueIds} cumulative unique track IDs)` : (maxRawDet > 0 || maxActiveTracks > 0 ? ')' : '')}.
          {hasCsrnet ? ` CSRNet density-estimated headcount peaked at ${maxCsrnetCount.toFixed(1)} heads.` : ''}
          {' '}Peak image-space bounding-box saturation reached <strong>{maxCoveragePct.toFixed(1)}%</strong>.
          {peakElevatedIndicator && (
            <>
              {' '}Highest heuristic indicator state: <strong>{(peakElevatedIndicator as { name: string; state: string }).name}</strong> ({(peakElevatedIndicator as { name: string; state: string }).state}).
            </>
          )}
        </p>
      </div>

      {/* Primary Hierarchical Findings (3 Focused Pillars, NOT an undifferentiated metric grid) */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
          gap: '14px',
        }}
      >
        <div
          style={{
            padding: '14px 16px',
            backgroundColor: 'var(--color-surface)',
            border: '1px solid var(--color-border)',
          }}
        >
          <div className="caption" style={{ fontWeight: 700, letterSpacing: '0.04em' }}>
            {countingMode === 'hybrid'
              ? '1. FINAL HYBRID HEADCOUNT ESTIMATE'
              : countingMode === 'standalone_density'
              ? '1. STANDALONE DENSITY HEADCOUNT'
              : '1. ACTIVE TRACKED PEDESTRIANS'}
          </div>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: '8px', marginTop: '6px' }}>
            <span style={{ fontSize: '28px', fontWeight: 700, fontFamily: 'var(--font-mono)', color: 'var(--color-ink)' }}>
              {maxCount}
            </span>
            <span className="body-secondary" style={{ fontSize: '13px' }}>
              peak headcount (Frame #{peakFrameNumber})
            </span>
          </div>
          <div className="caption" style={{ marginTop: '4px' }}>
            Range: {minCount}–{maxCount} • Active tracks peak: {maxActiveTracks} • Raw YOLO peak: {maxRawDet} • Cumulative unique IDs: {maxUniqueIds}
            {hasCsrnet ? ` • CSRNet integral peak: ${maxCsrnetCount.toFixed(1)}` : ''}
          </div>
        </div>

        <div
          style={{
            padding: '14px 16px',
            backgroundColor: 'var(--color-surface)',
            border: '1px solid var(--color-border)',
          }}
        >
          <div className="caption" style={{ fontWeight: 700, letterSpacing: '0.04em' }}>
            2. SCENE REGIME &amp; INDICATORS
          </div>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: '8px', marginTop: '6px' }}>
            <span style={{ fontSize: '20px', fontWeight: 700, color: 'var(--color-ink)' }}>
              {criticalFrames > 0
                ? `${criticalFrames} Critical`
                : congestingFrames > 0
                ? `${congestingFrames} Congesting`
                : classifiedFrames > 0
                ? `${safeFrames}/${timeline.length} Safe`
                : !isCalibrated
                ? 'Calibration Required'
                : `${timeline.length}/${timeline.length} Warmup`}
            </span>
            <span className="body-secondary" style={{ fontSize: '12px' }}>
              {classifiedFrames === 0 && !isCalibrated ? 'risk classification gated' : 'sampled frames'}
            </span>
          </div>
          <div className="caption" style={{ marginTop: '4px' }}>
            {!isCalibrated
              ? 'Fail-closed gating active: Safe/Congesting/Critical risk labels are withheld until verified ground-plane calibration is supplied; detections, tracking & indicators remain active.'
              : classifiedFrames === 0
              ? 'Clip has fewer sampled frames than the sequence classifier warmup window; per-frame YOLO counts & M3.5 indicators remain active.'
              : `Calibrated ground area: ${result?.calibration?.calibrated_area_m2?.toFixed(1) ?? '—'} m²`}
          </div>
        </div>

        <div
          style={{
            padding: '14px 16px',
            backgroundColor: 'var(--color-surface)',
            border: '1px solid var(--color-border)',
          }}
        >
          <div className="caption" style={{ fontWeight: 700, letterSpacing: '0.04em' }}>
            3. EVIDENCE &amp; VERIFICATION BOUNDARY
          </div>
          <p className="caption" style={{ margin: '6px 0 0', lineHeight: 1.45, color: 'var(--color-text-secondary)' }}>
            Bounding boxes and tracks are observed YOLO/{meta?.tracker_type === 'botsort' ? 'BoT-SORT' : 'tracker'} outputs. Coverage proxies, risk states, and 8 M3.5 indicators are unvalidated engineering heuristics — they do not predict crowd crush, panic, or emergencies.
          </p>
        </div>
      </div>

      {/* Action & Navigation Bar */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '10px',
          paddingTop: '4px',
        }}
      >
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
          {onJumpToFrame && (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => {
                onJumpToFrame(maxCountSampleIdx);
                onJumpToVideo?.();
              }}
              data-testid="jump-peak-frame-btn"
            >
              Inspect Peak Frame (#{peakFrameNumber})
            </button>
          )}
          {peakElevatedIndicator && onJumpToFrame && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => {
                onJumpToFrame((peakElevatedIndicator as { sampleIdx: number }).sampleIdx);
                onJumpToVideo?.();
              }}
            >
              Jump to Peak {(peakElevatedIndicator as { name: string }).name} (#
              {(peakElevatedIndicator as { frameIdx: number }).frameIdx})
            </button>
          )}
          <a
            href={apiClient.getVideoUrl(job.job_id)}
            download={`annotated_${job.job_id}.mp4`}
            className="btn btn-outline btn-sm"
          >
            Download MP4
          </a>
          <a
            href={apiClient.getExportCsvUrl(job.job_id)}
            download={`crowddna_${job.job_id}.csv`}
            className="btn btn-outline btn-sm"
          >
            Export CSV
          </a>
          <a
            href={apiClient.getExportJsonUrl(job.job_id)}
            download={`crowddna_${job.job_id}.json`}
            className="btn btn-outline btn-sm"
          >
            Export JSON
          </a>
          {hasMotTracks ? (
            <a
              href={apiClient.getExportMotUrl(job.job_id)}
              download={`crowddna_${job.job_id}_mot.txt`}
              className="btn btn-outline btn-sm"
            >
              Export MOT (.txt)
            </a>
          ) : (
            <span
              className="btn btn-outline btn-sm"
              data-testid="mot-export-unavailable"
              aria-disabled="true"
              style={{ opacity: 0.55, cursor: 'not-allowed' }}
              title="Per-object MOT predictions were not recorded for this job (historical or density-only run)"
            >
              MOT Export Unavailable
            </span>
          )}
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
          <Link to={`/analytics?job_id=${encodeURIComponent(job.job_id)}`} className="btn btn-secondary btn-sm">
            Analytics Curves
          </Link>
          <Link to={`/spatial?job_id=${encodeURIComponent(job.job_id)}`} className="btn btn-secondary btn-sm">
            Spatial &amp; Calibration
          </Link>
        </div>
      </div>
    </section>
  );
};
