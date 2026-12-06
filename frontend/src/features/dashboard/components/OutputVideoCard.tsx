import { useState, type FC } from 'react';
import { apiClient } from '../../../api/client';
import { VideoPlayerWithCanvas } from './VideoPlayerWithCanvas';
import type { MotPredictionDTO, TimelineEntryDTO, VideoMetadataDTO } from '../../../api/types';

export interface OutputVideoCardProps {
  outputVideoPath?: string | null;
  jobId?: string;
  timeline?: TimelineEntryDTO[];
  fps?: number;
  metadata?: VideoMetadataDTO | null;
  motPredictions?: MotPredictionDTO[] | null;
  onFrameScrub?: (frameIndex: number) => void;
  activeFrameIndex?: number;
  hasMotTracks?: boolean;
  hasSourceVideo?: boolean;
}

export const OutputVideoCard: FC<OutputVideoCardProps> = ({
  outputVideoPath,
  jobId,
  timeline = [],
  fps = 25,
  metadata = null,
  motPredictions = null,
  onFrameScrub,
  activeFrameIndex,
  hasMotTracks = true,
  hasSourceVideo = false,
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

  const videoStreamUrl = isHttpUrl
    ? outputVideoPath
    : jobId
    ? apiClient.getVideoUrl(jobId)
    : null;

  const sourceStreamUrl =
    jobId && hasSourceVideo ? apiClient.getSourceVideoUrl(jobId) : null;

  return (
    <section className="card dash-card" aria-labelledby="output-video-heading" style={{ padding: '20px 22px' }}>
      <div className="dash-card-header">
        <div>
          <h2 id="output-video-heading" className="dash-card-title">
            Annotated Video Evidence &amp; Telemetry Overlay
          </h2>
          <p className="caption" style={{ margin: '4px 0 0' }}>
            {sourceStreamUrl
              ? 'Clean unannotated playback with exclusive Canvas overlays; permanently annotated MP4 remains available for download.'
              : 'Permanently annotated MP4 playback with synchronized frame telemetry (source footage unavailable for this job).'}
          </p>
        </div>
        {outputVideoPath ? (
          <span className="badge badge-safe">
            {sourceStreamUrl ? 'Clean Source + MP4 Export' : 'Generated MP4'}
          </span>
        ) : (
          <span className="badge badge-neutral">Not Available</span>
        )}
      </div>

      {outputVideoPath ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
          {videoStreamUrl ? (
            <div className="output-video-player-container" style={{ position: 'relative' }}>
              <VideoPlayerWithCanvas
                videoUrl={videoStreamUrl}
                sourceVideoUrl={sourceStreamUrl}
                timeline={timeline}
                fps={fps}
                metadata={metadata}
                motPredictions={motPredictions}
                onFrameScrub={onFrameScrub}
                activeFrameIndex={activeFrameIndex}
              />
            </div>
          ) : (
            <div
              className="callout callout-info"
              data-testid="video-fallback-banner"
            >
              Simulated demonstration mode. Video playback is active for completed analysis jobs backed by disk storage.
            </div>
          )}

          {/* Export & Provenance Action Strip */}
          <div className="output-video-box">
            <span
              className="mono-value"
              style={{
                color: 'var(--color-text-secondary)',
                wordBreak: 'break-all',
                fontSize: '11px',
              }}
              data-testid="output-video-path"
            >
              {outputVideoPath}
            </span>
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn btn-outline btn-sm"
                onClick={handleCopy}
                data-testid="copy-video-path-button"
              >
                {copied ? 'Path Copied' : 'Copy Path'}
              </button>

              {jobId && (
                <>
                  <a
                    href={apiClient.getVideoUrl(jobId)}
                    download={`crowddna_job_${jobId}_annotated.mp4`}
                    className="btn btn-primary btn-sm"
                  >
                    Download MP4
                  </a>
                  <a
                    href={apiClient.getExportCsvUrl(jobId)}
                    download={`crowddna_job_${jobId}_telemetry.csv`}
                    className="btn btn-secondary btn-sm"
                  >
                    CSV Telemetry
                  </a>
                  <a
                    href={apiClient.getExportJsonUrl(jobId)}
                    download={`crowddna_job_${jobId}_results.json`}
                    className="btn btn-secondary btn-sm"
                  >
                    Full JSON
                  </a>
                  {hasMotTracks ? (
                    <a
                      href={apiClient.getExportMotUrl(jobId)}
                      download={`crowddna_job_${jobId}_mot.txt`}
                      className="btn btn-secondary btn-sm"
                    >
                      MOT Tracks (.txt)
                    </a>
                  ) : (
                    <span
                      className="btn btn-secondary btn-sm"
                      data-testid="video-mot-unavailable"
                      aria-disabled="true"
                      style={{ opacity: 0.55, cursor: 'not-allowed' }}
                      title="MOT track predictions are unavailable for this historical or density-only job"
                    >
                      MOT Tracks Unavailable
                    </span>
                  )}
                </>
              )}
            </div>
          </div>
        </div>
      ) : (
        <div className="body-secondary" style={{ padding: '16px', fontSize: '13px' }}>
          No annotated video is associated with this job record.
        </div>
      )}
    </section>
  );
};
