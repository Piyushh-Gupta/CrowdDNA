import { useState, type FC } from 'react';
import { apiClient } from '../../../api/client';
import { VideoPlayerWithCanvas } from './VideoPlayerWithCanvas';
import type { TimelineEntryDTO } from '../../../api/types';

export interface OutputVideoCardProps {
  outputVideoPath?: string | null;
  jobId?: string;
  timeline?: TimelineEntryDTO[];
  fps?: number;
  onFrameScrub?: (frameIndex: number) => void;
  activeFrameIndex?: number;
}

export const OutputVideoCard: FC<OutputVideoCardProps> = ({
  outputVideoPath,
  jobId,
  timeline = [],
  fps = 25,
  onFrameScrub,
  activeFrameIndex,
}) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    if (outputVideoPath) {
      navigator.clipboard.writeText(outputVideoPath).then(() => {
        setCopied(true);
        setTimeout(() => setCopied(false), 2000);
      });
    }
  };

  const isHttpUrl =
    outputVideoPath?.startsWith('http://') || outputVideoPath?.startsWith('https://');

  // Derive video streaming URL from backend endpoint or direct HTTP URL
  const videoStreamUrl = isHttpUrl
    ? outputVideoPath
    : jobId
    ? apiClient.getVideoUrl(jobId)
    : null;

  return (
    <section className="glass-panel dash-card" aria-labelledby="output-video-heading">
      <div className="dash-card-header">
        <h2 id="output-video-heading" className="dash-card-title">
          <span aria-hidden="true">🎥</span> Output Annotated Video & Telemetry Overlay
        </h2>
        {outputVideoPath ? (
          <span className="badge-risk badge-risk-safe" style={{ fontSize: '11px' }}>
            Generated
          </span>
        ) : (
          <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Not Available</span>
        )}
      </div>

      {outputVideoPath ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <p style={{ fontSize: '13px', color: 'var(--text-secondary)', margin: 0 }}>
            Annotated pedestrian bounding boxes, track IDs, motion vectors, and crowd risk levels are rendered with synchronized canvas overlays.
          </p>

          {/* Interactive Canvas Video Player */}
          {videoStreamUrl ? (
            <div className="output-video-player-container" style={{ position: 'relative' }}>
              <VideoPlayerWithCanvas
                videoUrl={videoStreamUrl}
                timeline={timeline}
                fps={fps}
                onFrameScrub={onFrameScrub}
                activeFrameIndex={activeFrameIndex}
              />
            </div>
          ) : (
            <div
              className="video-fallback-banner"
              data-testid="video-fallback-banner"
              style={{
                padding: 'var(--space-4)',
                borderRadius: 'var(--radius-md)',
                backgroundColor: 'rgba(30, 41, 59, 0.6)',
                fontSize: '13px',
                color: 'var(--text-secondary)',
                border: '1px dashed rgba(255, 255, 255, 0.15)',
              }}
            >
              ℹ️ Simulated demonstration mode. Video playback is active for uploaded real video analysis jobs.
            </div>
          )}

          {/* Secondary File Path & Actions */}
          <div className="output-video-box">
            <span
              style={{
                color: 'var(--text-primary)',
                wordBreak: 'break-all',
                fontSize: '12px',
                fontFamily: 'var(--font-mono)',
              }}
              data-testid="output-video-path"
            >
              {outputVideoPath}
            </span>
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              <button
                type="button"
                className="glass-button"
                onClick={handleCopy}
                style={{ fontSize: '12px', padding: '4px 10px' }}
                data-testid="copy-video-path-button"
              >
                {copied ? '✓ Copied' : '📋 Copy Path'}
              </button>

              {jobId && (
                <>
                  <a
                    href={apiClient.getVideoUrl(jobId)}
                    download={`crowddna_job_${jobId}_annotated.mp4`}
                    className="glass-button glass-button-primary"
                    style={{ fontSize: '12px', padding: '4px 12px', textDecoration: 'none' }}
                  >
                    ⬇ MP4 Video
                  </a>
                  <a
                    href={apiClient.getExportCsvUrl(jobId)}
                    download={`crowddna_job_${jobId}_telemetry.csv`}
                    className="glass-button"
                    style={{ fontSize: '12px', padding: '4px 12px', textDecoration: 'none' }}
                  >
                    📊 CSV Telemetry
                  </a>
                  <a
                    href={apiClient.getExportJsonUrl(jobId)}
                    download={`crowddna_job_${jobId}_results.json`}
                    className="glass-button"
                    style={{ fontSize: '12px', padding: '4px 12px', textDecoration: 'none' }}
                  >
                    📋 Full JSON
                  </a>
                </>
              )}
            </div>
          </div>
        </div>
      ) : (
        <div style={{ padding: 'var(--space-4)', color: 'var(--text-muted)', fontSize: '13px' }}>
          No annotated video is associated with this job record.
        </div>
      )}
    </section>
  );
};
