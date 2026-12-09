import { useEffect, useState, type FC } from 'react';
import { apiClient } from '../../../api/client';
import type {
  FrameExplanation,
  MotPredictionDTO,
  TimelineEntryDTO,
  VideoMetadataDTO,
} from '../../../api/types';
import { OutputVideoCard } from '../../dashboard/components/OutputVideoCard';
import { RiskTimeline } from '../../dashboard/components/RiskTimeline';
import { synthesizeFrameExplanation } from '../insightSynthesis';

export interface FrameAnalysisSectionProps {
  jobId: string;
  isDemoJob?: boolean;
  outputVideoPath?: string | null;
  hasSourceVideo?: boolean;
  hasMotTracks?: boolean;
  timeline: TimelineEntryDTO[];
  fps: number;
  metadata?: VideoMetadataDTO | null;
  motPredictions?: MotPredictionDTO[] | null;
  activeFrameIndex: number;
  onFrameScrub: (idx: number | ((prev: number) => number)) => void;
  isCalibrated: boolean;
  countingMode: string;
}

export const FrameAnalysisSection: FC<FrameAnalysisSectionProps> = ({
  jobId,
  isDemoJob = false,
  outputVideoPath,
  hasSourceVideo = false,
  hasMotTracks = false,
  timeline,
  fps,
  metadata,
  motPredictions,
  activeFrameIndex,
  onFrameScrub,
  isCalibrated,
  countingMode,
}) => {
  const sampleRate = Math.max(1, metadata?.sample_rate ?? 1);
  const clampedIndex = Math.max(0, Math.min(activeFrameIndex, Math.max(0, timeline.length - 1)));
  const fallbackExplanation = synthesizeFrameExplanation(
    timeline,
    clampedIndex,
    fps,
    sampleRate,
    isCalibrated,
    countingMode,
  );
  const [serverExplanation, setServerExplanation] = useState<FrameExplanation | null>(null);

  useEffect(() => {
    if (!jobId || isDemoJob || timeline.length === 0) {
      setServerExplanation(null);
      return;
    }
    const controller = new AbortController();
    apiClient
      .explainJobFrame(jobId, clampedIndex, controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) setServerExplanation(res);
      })
      .catch(() => {
        if (!controller.signal.aborted) setServerExplanation(null);
      });
    return () => controller.abort();
  }, [jobId, isDemoJob, clampedIndex, timeline.length]);

  const explanation = serverExplanation ?? fallbackExplanation;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }} data-testid="results-frame-analysis-section">
      <OutputVideoCard
        outputVideoPath={outputVideoPath}
        jobId={jobId}
        timeline={timeline}
        fps={fps}
        metadata={metadata}
        motPredictions={motPredictions}
        activeFrameIndex={clampedIndex}
        onFrameScrub={(idx) => onFrameScrub(idx)}
        hasSourceVideo={hasSourceVideo}
        hasMotTracks={hasMotTracks}
      />

      <RiskTimeline
        timeline={timeline}
        fps={fps}
        activeFrameIndex={clampedIndex}
        onSelectFrame={onFrameScrub}
      />

      {explanation && (
        <section className="card" style={{ padding: '20px 22px' }} data-testid="frame-explanation-panel">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap', marginBottom: '10px' }}>
            <div>
              <h3 className="card-title" style={{ margin: 0 }}>
                Frame #{explanation.source_frame_index} Explanation ({explanation.timestamp_s.toFixed(2)}s)
              </h3>
              <p className="caption" style={{ margin: '2px 0 0' }}>
                {explanation.sampling_note} · {explanation.regime_note}
              </p>
            </div>
            <span className={`badge ${explanation.temporal_sufficiency === 'SUFFICIENT' ? 'badge-safe' : 'badge-warning'}`}>
              {explanation.temporal_sufficiency}
            </span>
          </div>

          <div className="grid-2" style={{ gap: '12px' }}>
            <div style={{ minWidth: 0 }}>
              <p style={{ margin: '0 0 8px', fontSize: '13.5px' }}>
                <strong>What is happening:</strong> {explanation.what_happening}
              </p>
              <p style={{ margin: '0 0 8px', fontSize: '13px', color: 'var(--color-text-secondary)' }}>
                <strong>Change vs prior sample:</strong> {explanation.what_changed}
              </p>
              <p style={{ margin: 0, fontSize: '13px' }}>
                <strong>Why it matters:</strong> {explanation.why_it_matters}
              </p>
            </div>

            <div style={{ minWidth: 0 }}>
              <div style={{ fontSize: '12px', fontWeight: 700, marginBottom: '6px' }}>Supporting Measurements</div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginBottom: '10px' }}>
                {explanation.supporting_measurements.map((m) => (
                  <span
                    key={m.metric}
                    className="badge badge-neutral"
                    title={m.scope}
                    style={{
                      whiteSpace: 'normal',
                      maxWidth: '100%',
                      wordBreak: 'break-word',
                      textAlign: 'left',
                      lineHeight: 1.35,
                    }}
                  >
                    {m.metric}: {m.value} {m.unit}
                  </span>
                ))}
              </div>
              <div style={{ fontSize: '12px', fontWeight: 700, marginBottom: '4px' }}>Applicable Limitations</div>
              <ul style={{ margin: 0, paddingLeft: '16px', fontSize: '12px', color: 'var(--color-text-secondary)' }}>
                {explanation.limitations.map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
            </div>
          </div>
        </section>
      )}
    </div>
  );
};
