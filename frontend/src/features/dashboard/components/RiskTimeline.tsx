import { useEffect, useState, useRef, useMemo, type FC } from 'react';
import type { TimelineEntryDTO } from '../../../api/types';
import '../dashboard.css';
import { getFrameRisk, type RiskLevel } from './riskUtils';

export interface RiskTimelineProps {
  timeline: TimelineEntryDTO[];
  fps?: number;
  activeFrameIndex: number;
  onSelectFrame: (index: number | ((prevIndex: number) => number)) => void;
}

interface TimelineTransition {
  sampleIdx: number;
  frameNum: number;
  timestampS: string;
  description: string;
}

export const RiskTimeline: FC<RiskTimelineProps> = ({
  timeline,
  fps = 30,
  activeFrameIndex,
  onSelectFrame,
}) => {
  const [isPlaying, setIsPlaying] = useState(false);
  const playIntervalRef = useRef<number | null>(null);

  useEffect(() => {
    setIsPlaying(false);
  }, [timeline]);

  const totalFrames = timeline.length;
  const safeFps = fps > 0 ? fps : 30;

  // Compute frame-by-frame risk categories, summary statistics, and meaningful changes
  const { frameRisks, safeCount, congestingCount, criticalCount, unavailableCount, transitions } =
    useMemo(() => {
      let s = 0;
      let c = 0;
      let cr = 0;
      let u = 0;
      const risks: RiskLevel[] = [];
      const detectedTransitions: TimelineTransition[] = [];

      let prevRisk: RiskLevel | null = null;
      let prevCount: number | null = null;

      for (let i = 0; i < timeline.length; i++) {
        const entry = timeline[i];
        const risk = getFrameRisk(entry);
        risks.push(risk);
        if (risk === 'Critical') cr++;
        else if (risk === 'Congesting') c++;
        else if (risk === 'Safe') s++;
        else u++;

        const fNum = entry.frame_index ?? i;
        const srcNum = entry.source_frame_index ?? fNum;
        const tsNum = entry.timestamp_s != null ? entry.timestamp_s : fNum / safeFps;
        const ts = tsNum.toFixed(1);
        const cnt = entry.density_assisted_count ?? entry.pedestrian_count ?? entry.active_tracks ?? 0;

        if (prevRisk !== null && risk !== prevRisk && risk !== 'Unavailable' && prevRisk !== 'Unavailable') {
          detectedTransitions.push({
            sampleIdx: i,
            frameNum: srcNum,
            timestampS: ts,
            description: `Frame #${srcNum} (${ts}s): ${prevRisk} → ${risk}`,
          });
        } else if (prevCount !== null && Math.abs(cnt - prevCount) >= 3 && detectedTransitions.length < 4) {
          detectedTransitions.push({
            sampleIdx: i,
            frameNum: srcNum,
            timestampS: ts,
            description: `Frame #${srcNum} (${ts}s): Count shift ${prevCount} → ${cnt}`,
          });
        }

        prevRisk = risk;
        prevCount = cnt;
      }

      return {
        frameRisks: risks,
        safeCount: s,
        congestingCount: c,
        criticalCount: cr,
        unavailableCount: u,
        transitions: detectedTransitions.slice(0, 5),
      };
    }, [timeline, safeFps]);

  const safePct = totalFrames > 0 ? ((safeCount / totalFrames) * 100).toFixed(1) : '0';
  const congestingPct =
    totalFrames > 0 ? ((congestingCount / totalFrames) * 100).toFixed(1) : '0';
  const criticalPct =
    totalFrames > 0 ? ((criticalCount / totalFrames) * 100).toFixed(1) : '0';
  const unavailablePct =
    totalFrames > 0 ? ((unavailableCount / totalFrames) * 100).toFixed(1) : '0';

  const clampedIndex = Math.max(0, Math.min(activeFrameIndex, Math.max(0, totalFrames - 1)));
  const activeEntry = timeline[clampedIndex];
  const activeRisk = frameRisks[clampedIndex] || 'Unavailable';
  const activeFrameNumber = activeEntry?.source_frame_index ?? activeEntry?.frame_index ?? clampedIndex;
  const activeTimestamp = (
    activeEntry?.timestamp_s != null
      ? activeEntry.timestamp_s
      : (activeEntry?.frame_index ?? clampedIndex) / safeFps
  ).toFixed(2);

  useEffect(() => {
    if (isPlaying && totalFrames > 1) {
      playIntervalRef.current = window.setInterval(() => {
        onSelectFrame((prevIndex) => {
          if (prevIndex >= totalFrames - 1) {
            setIsPlaying(false);
            return 0;
          }
          return prevIndex + 1;
        });
      }, 1000 / Math.min(safeFps, 15));
    } else if (playIntervalRef.current) {
      clearInterval(playIntervalRef.current);
      playIntervalRef.current = null;
    }
    return () => {
      if (playIntervalRef.current) clearInterval(playIntervalRef.current);
    };
  }, [isPlaying, totalFrames, safeFps, onSelectFrame]);

  const handleStep = (step: number) => {
    setIsPlaying(false);
    const next = Math.max(0, Math.min(clampedIndex + step, totalFrames - 1));
    onSelectFrame(next);
  };

  const togglePlay = () => {
    if (clampedIndex >= totalFrames - 1 && !isPlaying) {
      onSelectFrame(0);
    }
    setIsPlaying(!isPlaying);
  };

  if (totalFrames === 0) {
    return (
      <section className="card timeline-card" aria-labelledby="risk-timeline-heading">
        <div className="dash-card-header">
          <h2 id="risk-timeline-heading" className="dash-card-title">
            Scene Flow Timeline
          </h2>
          <span className="caption">No frames</span>
        </div>
        <p className="body-secondary" style={{ fontSize: '13px', margin: 0 }}>
          No timeline data is available for this job.
        </p>
      </section>
    );
  }

  const playheadPercent =
    totalFrames > 1 ? (clampedIndex / (totalFrames - 1)) * 100 : 0;

  return (
    <section
      className="card timeline-card"
      aria-labelledby="risk-timeline-heading"
      data-testid="risk-timeline-section"
    >
      <div className="dash-card-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
          <h2 id="risk-timeline-heading" className="dash-card-title">
            Frame-by-Frame Flow Timeline (Heuristic State)
          </h2>
          <span
            className={`badge-risk ${
              activeRisk === 'Critical'
                ? 'badge-risk-critical'
                : activeRisk === 'Congesting'
                ? 'badge-risk-congesting'
                : activeRisk === 'Safe'
                ? 'badge-risk-safe'
                : 'badge-risk-neutral'
            }`}
            data-testid="active-frame-risk-badge"
          >
            Frame #{activeFrameNumber}: {activeRisk}
          </span>
        </div>

        <div className="caption">
          <strong style={{ color: 'var(--color-ink)' }}>{clampedIndex + 1}</strong> / {totalFrames} sampled frames ({activeTimestamp}s)
        </div>
      </div>

      {/* Interpretive Context Strip */}
      <p className="caption" style={{ margin: '0 0 12px', lineHeight: 1.45 }}>
        Each segment tracks the macroscopic scene classification along video playback. Colors denote{' '}
        <strong>UNVALIDATED_EXPERIMENTAL_HEURISTIC</strong> rule outputs (Fruin Level-of-Service thresholds on calibrated metrics or uncalibrated pedestrian counts) — click any bar segment to jump video playback and inspect frame evidence.
      </p>

      {/* Legend & Aggregate Stats Summary Bar */}
      <div className="timeline-stats-summary" data-testid="timeline-stats-summary">
        <div className="stat-pill" title="Total sampled video frames in inference timeline">
          <span className="stat-pill-label">Samples:</span>
          <span className="stat-pill-value">{totalFrames}</span>
        </div>

        <div
          className="stat-pill"
          style={{ borderColor: 'var(--risk-safe-border)' }}
          title="Safe (Heuristic): free-flow threshold (<10 uncalibrated peds or Fruin LoS A-C)"
        >
          <span
            aria-hidden="true"
            style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: 'var(--risk-safe)' }}
          />
          <span className="stat-pill-label">Safe:</span>
          <span className="stat-pill-value" style={{ color: 'var(--risk-safe)' }} data-testid="stat-safe-count">
            {safeCount} ({safePct}%)
          </span>
        </div>

        <div
          className="stat-pill"
          style={{ borderColor: 'var(--risk-congesting-border)' }}
          title="Congesting (Heuristic): elevated count (10–29 peds uncalibrated) or Fruin LoS D-E"
        >
          <span
            aria-hidden="true"
            style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: 'var(--risk-congesting)' }}
          />
          <span className="stat-pill-label">Congesting:</span>
          <span className="stat-pill-value" style={{ color: 'var(--risk-congesting)' }} data-testid="stat-congesting-count">
            {congestingCount} ({congestingPct}%)
          </span>
        </div>

        <div
          className="stat-pill"
          style={{ borderColor: 'var(--risk-critical-border)' }}
          title="Critical (Heuristic): >=30 peds with arrested speed or Fruin LoS F (>=2.0 ped/m²)"
        >
          <span
            aria-hidden="true"
            style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: 'var(--risk-critical)' }}
          />
          <span className="stat-pill-label">Critical:</span>
          <span className="stat-pill-value" style={{ color: 'var(--risk-critical)' }} data-testid="stat-critical-count">
            {criticalCount} ({criticalPct}%)
          </span>
        </div>

        {unavailableCount > 0 && (
          <div
            className="stat-pill"
            title="Frames during temporal sequence warmup or unavailable runtime prediction"
          >
            <span
              aria-hidden="true"
              style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: '#94a3b8' }}
            />
            <span className="stat-pill-label">Unavailable:</span>
            <span className="stat-pill-value" style={{ color: '#6b7280' }} data-testid="stat-unavailable-count">
              {unavailableCount} ({unavailablePct}%)
            </span>
          </div>
        )}

        {activeEntry && (activeEntry.density_ped_m2 != null || activeEntry.mean_speed_mps != null) && (
          <div
            className="stat-pill"
            title="Calibrated physical metrics for selected frame (Mode B)"
            data-testid="active-frame-macro-metrics"
          >
            {activeEntry.density_ped_m2 != null && (
              <span style={{ marginRight: '8px' }}>
                <span className="stat-pill-label">Physical Density: </span>
                <span className="stat-pill-value">{activeEntry.density_ped_m2.toFixed(2)} ped/m²</span>
              </span>
            )}
            {activeEntry.mean_speed_mps != null && (
              <span>
                <span className="stat-pill-label">Physical Speed: </span>
                <span className="stat-pill-value">{activeEntry.mean_speed_mps.toFixed(2)} m/s</span>
              </span>
            )}
          </div>
        )}
      </div>

      {/* Interactive Timeline Heatmap Bar */}
      <div className="timeline-strip-container">
        <div
          className="timeline-strip"
          role="region"
          aria-label="Click to scrub frame timeline"
          onClick={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const clickX = e.clientX - rect.left;
            const fraction = Math.max(0, Math.min(1, clickX / rect.width));
            const targetIdx = Math.round(fraction * (totalFrames - 1));
            setIsPlaying(false);
            onSelectFrame(targetIdx);
          }}
        >
          {timeline.map((entry, idx) => {
            const r = frameRisks[idx];
            const isSelected = idx === clampedIndex;
            const segmentClass =
              r === 'Critical'
                ? 'timeline-segment-critical'
                : r === 'Congesting'
                ? 'timeline-segment-congesting'
                : r === 'Safe'
                ? 'timeline-segment-safe'
                : 'timeline-segment-neutral';

            const pedCount = entry.density_assisted_count ?? entry.active_tracks ?? entry.pedestrian_count ?? '—';
            const fNum = entry.source_frame_index ?? entry.frame_index ?? idx;
            const tSec = (
              entry.timestamp_s != null ? entry.timestamp_s : (entry.frame_index ?? idx) / safeFps
            ).toFixed(2);

            return (
              <div
                key={entry.frame_index ?? idx}
                className={`timeline-segment ${segmentClass} ${isSelected ? 'active-segment' : ''}`}
                title={`Frame #${fNum} (${tSec}s) • State: ${r} (Heuristic) • Observed: ${pedCount} peds`}
                data-testid={`timeline-tick-${idx}`}
              />
            );
          })}

          <div
            className="timeline-scrubber-playhead"
            style={{ left: `${playheadPercent}%` }}
            aria-hidden="true"
          />
        </div>
      </div>

      {/* Scrubber Controls */}
      <div className="timeline-controls">
        <div className="playback-controls">
          <button
            type="button"
            className="btn btn-outline btn-sm"
            onClick={() => {
              setIsPlaying(false);
              onSelectFrame(0);
            }}
            disabled={clampedIndex === 0}
            title="Jump to Start"
            aria-label="Jump to first frame"
          >
            ⏮
          </button>
          <button
            type="button"
            className="btn btn-outline btn-sm"
            onClick={() => handleStep(-1)}
            disabled={clampedIndex === 0}
            title="Previous Frame"
            aria-label="Step to previous frame"
          >
            ◀
          </button>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={togglePlay}
            title={isPlaying ? 'Pause' : 'Play Simulation'}
            aria-label={isPlaying ? 'Pause timeline playback' : 'Play timeline playback'}
            style={{ minWidth: '80px' }}
          >
            {isPlaying ? '⏸ Pause' : '▶ Play'}
          </button>
          <button
            type="button"
            className="btn btn-outline btn-sm"
            onClick={() => handleStep(1)}
            disabled={clampedIndex >= totalFrames - 1}
            title="Next Frame"
            aria-label="Step to next frame"
          >
            ▶
          </button>
          <button
            type="button"
            className="btn btn-outline btn-sm"
            onClick={() => {
              setIsPlaying(false);
              onSelectFrame(totalFrames - 1);
            }}
            disabled={clampedIndex >= totalFrames - 1}
            title="Jump to End"
            aria-label="Jump to last frame"
          >
            ⏭
          </button>
        </div>

        <div className="scrubber-slider-wrapper">
          <input
            type="range"
            className="scrubber-slider"
            min={0}
            max={totalFrames - 1}
            value={clampedIndex}
            onChange={(e) => {
              setIsPlaying(false);
              onSelectFrame(Number(e.target.value));
            }}
            aria-label="Frame scrubber"
            aria-valuenow={clampedIndex + 1}
            aria-valuemin={1}
            aria-valuemax={totalFrames}
            aria-valuetext={`Frame ${clampedIndex + 1} of ${totalFrames}`}
            data-testid="timeline-scrubber-slider"
          />
          <span className="mono-value" style={{ fontSize: '12px', color: 'var(--color-text-secondary)', minWidth: '58px', textAlign: 'right' }}>
            {activeTimestamp}s
          </span>
        </div>
      </div>

      {/* Notable Events / Transitions */}
      {transitions.length > 0 && (
        <div
          style={{
            marginTop: '12px',
            paddingTop: '10px',
            borderTop: '1px solid var(--color-border-subtle)',
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            gap: '8px',
          }}
        >
          <span className="caption" style={{ fontWeight: 700 }}>NOTABLE TRANSITIONS:</span>
          {transitions.map((tr) => (
            <button
              key={tr.sampleIdx}
              type="button"
              className="btn btn-outline btn-sm"
              onClick={() => {
                setIsPlaying(false);
                onSelectFrame(tr.sampleIdx);
              }}
              style={{ fontSize: '11px', padding: '3px 8px' }}
            >
              {tr.description}
            </button>
          ))}
        </div>
      )}
    </section>
  );
};
