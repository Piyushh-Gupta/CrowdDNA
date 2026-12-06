import React, { useRef, useEffect, useState, useCallback } from 'react';
import type { TimelineEntryDTO } from '../../../api/types';
import { loadPreferences } from '../../../stores/preferencesStore';

interface VideoPlayerWithCanvasProps {
  videoUrl: string;
  timeline?: TimelineEntryDTO[];
  fps?: number;
  onFrameScrub?: (frameIndex: number) => void;
  activeFrameIndex?: number;
}

export const VideoPlayerWithCanvas: React.FC<VideoPlayerWithCanvasProps> = ({
  videoUrl,
  timeline = [],
  fps = 30,
  onFrameScrub,
  activeFrameIndex,
}) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentFrame, setCurrentFrame] = useState<number>(0);
  const [duration, setDuration] = useState<number>(0);
  const [showOverlays, setShowOverlays] = useState<boolean>(() => loadPreferences().showOverlayHud);
  const [videoError, setVideoError] = useState<boolean>(false);

  // Reset error flag if videoUrl changes
  useEffect(() => {
    setVideoError(false);
  }, [videoUrl]);

  const computeTimelineIndex = useCallback(
    (currentTime: number, vidDuration: number): number => {
      if (timeline.length <= 1 || vidDuration <= 0) return 0;
      const progress = Math.min(1.0, Math.max(0.0, currentTime / vidDuration));
      return Math.min(timeline.length - 1, Math.floor(progress * timeline.length));
    },
    [timeline.length]
  );

  const computeTargetTime = useCallback(
    (idx: number, vidDuration: number): number => {
      if (timeline.length <= 1 || vidDuration <= 0) return idx / (fps > 0 ? fps : 30);
      return (idx / Math.max(1, timeline.length - 1)) * vidDuration;
    },
    [timeline.length, fps]
  );

  useEffect(() => {
    if (activeFrameIndex !== undefined && activeFrameIndex !== currentFrame && videoRef.current) {
      const vidDuration = videoRef.current.duration || duration;
      const targetTime = computeTargetTime(activeFrameIndex, vidDuration);
      if (Number.isFinite(targetTime) && Math.abs(videoRef.current.currentTime - targetTime) > 0.05) {
        try {
          videoRef.current.currentTime = targetTime;
        } catch {
          // Ignore seek errors before metadata loads
        }
        setCurrentFrame(activeFrameIndex);
      }
    }
  }, [activeFrameIndex, computeTargetTime, currentFrame, duration]);

  const drawOverlay = useCallback(
    (frameIdx: number) => {
      const canvas = canvasRef.current;
      const video = videoRef.current;
      if (!canvas || !video) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (!showOverlays) return;
      const entry = timeline[frameIdx];
      if (!entry) return;

      // Top-left compact telemetry HUD banner separating observed counts from heuristic label
      ctx.fillStyle = 'rgba(23, 21, 18, 0.86)';
      ctx.fillRect(12, 12, 316, 66);
      ctx.strokeStyle = 'rgba(254, 174, 15, 0.7)';
      ctx.lineWidth = 1;
      ctx.strokeRect(12, 12, 316, 66);

      const safeFps = fps > 0 ? fps : 30;
      const actualFrameNum = entry.source_frame_index ?? entry.frame_index ?? frameIdx;
      const timeSec = (entry.timestamp_s != null ? entry.timestamp_s : (entry.frame_index ?? frameIdx) / safeFps).toFixed(2);

      ctx.fillStyle = '#D4CFC7';
      ctx.font = '11px "JetBrains Mono", monospace';
      ctx.fillText(`FRAME #${actualFrameNum} | T: ${timeSec}s`, 22, 28);

      const pedCount =
        entry.density_assisted_count ??
        entry.active_tracks ??
        entry.pedestrian_count ??
        0;
      ctx.fillStyle = '#FFFFFF';
      ctx.font = 'bold 14px "Inter", sans-serif';
      ctx.fillText(`OBS: ${pedCount} peds (${entry.estimation_method || 'DISCRETE_TRACK'})`, 22, 47);

      const risk = entry.predictions?.[0];
      const riskLabel = risk?.label || entry.status || 'AVAILABLE';
      let badgeColor = '#10b981';
      if (riskLabel.toLowerCase().includes('congest')) badgeColor = '#feae0f';
      if (riskLabel.toLowerCase().includes('critical') || riskLabel.toLowerCase().includes('gridlock')) badgeColor = '#ef4444';
      if (riskLabel === 'INSUFFICIENT_DATA' || riskLabel === 'UNAVAILABLE') badgeColor = '#9ca3af';

      ctx.fillStyle = badgeColor;
      ctx.fillRect(22, 57, 8, 8);
      ctx.font = 'bold 11px "JetBrains Mono", monospace';
      ctx.fillText(`HEURISTIC: ${riskLabel.toUpperCase()}`, 36, 65);

      // Top-right CSRNet density pill only when genuine CSRNet map count exists
      if (entry.density_map_count !== undefined && entry.density_map_count !== null) {
        ctx.fillStyle = 'rgba(11, 15, 25, 0.86)';
        ctx.fillRect(canvas.width - 210, 12, 198, 30);
        ctx.strokeStyle = '#feae0f';
        ctx.strokeRect(canvas.width - 210, 12, 198, 30);

        ctx.fillStyle = '#feae0f';
        ctx.font = 'bold 11px "Space Mono", monospace';
        ctx.fillText(`CSRNET: ${entry.density_map_count.toFixed(1)} HEADS`, canvas.width - 198, 31);
      }
    },
    [timeline, fps, showOverlays]
  );

  useEffect(() => {
    drawOverlay(currentFrame);
  }, [currentFrame, showOverlays, drawOverlay]);

  const handleTimeUpdate = () => {
    if (!videoRef.current) return;
    const vidDuration = videoRef.current.duration || duration;
    const idx = computeTimelineIndex(videoRef.current.currentTime, vidDuration);
    if (idx !== currentFrame) {
      setCurrentFrame(idx);
      drawOverlay(idx);
      if (onFrameScrub) {
        onFrameScrub(idx);
      }
    }
  };

  const handleLoadedMetadata = () => {
    if (videoRef.current) {
      setDuration(videoRef.current.duration);
      drawOverlay(currentFrame);
    }
  };

  const togglePlay = () => {
    if (!videoRef.current) return;
    if (videoRef.current.paused) {
      videoRef.current.play().catch(() => {});
      setIsPlaying(true);
    } else {
      videoRef.current.pause();
      setIsPlaying(false);
    }
  };

  const handleSeek = (e: React.ChangeEvent<HTMLInputElement>) => {
    const idx = Number(e.target.value);
    setCurrentFrame(idx);
    if (videoRef.current) {
      const vidDuration = videoRef.current.duration || duration;
      videoRef.current.currentTime = computeTargetTime(idx, vidDuration);
    }
    drawOverlay(idx);
    if (onFrameScrub) {
      onFrameScrub(idx);
    }
  };

  const maxFrames = Math.max(0, timeline.length - 1);

  return (
    <div className="card" style={{ padding: '16px' }}>
      {/* Dedicated Non-Overlapping Control Header */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: '10px',
          marginBottom: '12px',
        }}
      >
        <h3 className="card-title" style={{ margin: 0 }}>
          Annotated Video Playback &amp; Synchronized Telemetry HUD
        </h3>
        <label
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            fontFamily: 'var(--font-mono)',
            fontSize: '11px',
            color: 'var(--color-text-secondary)',
            cursor: 'pointer',
          }}
        >
          <input
            type="checkbox"
            checked={showOverlays}
            onChange={(e) => {
              setShowOverlays(e.target.checked);
            }}
          />
          SHOW HUD OVERLAY
        </label>
      </div>

      <div
        style={{
          position: 'relative',
          width: '100%',
          overflow: 'hidden',
          backgroundColor: 'var(--color-viewport-bg)',
          border: '1px solid var(--color-viewport-border)',
        }}
      >
        <video
          ref={videoRef}
          src={videoUrl}
          data-testid="output-video-player"
          playsInline
          muted
          preload="auto"
          onTimeUpdate={handleTimeUpdate}
          onLoadedMetadata={handleLoadedMetadata}
          onPlay={() => setIsPlaying(true)}
          onPause={() => setIsPlaying(false)}
          onError={() => setVideoError(true)}
          style={{
            width: '100%',
            display: videoError ? 'none' : 'block',
            maxHeight: '560px',
            objectFit: 'contain',
          }}
        />
        <canvas
          ref={canvasRef}
          style={{
            position: 'absolute',
            top: 0,
            left: 0,
            width: '100%',
            height: '100%',
            pointerEvents: 'none',
            display: videoError ? 'none' : 'block',
          }}
        />

        {videoError && (
          <div style={{ padding: '32px', textAlign: 'center', color: 'var(--color-viewport-muted)', fontFamily: 'var(--font-mono)', fontSize: '12px' }}>
            Annotated MP4 stream could not be loaded for this job. Verify backend job storage or run a new analysis.
          </div>
        )}
      </div>

      {/* Playback & Frame Scrubber Bar */}
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '12px', marginTop: '12px' }}>
        <button
          type="button"
          onClick={togglePlay}
          className="btn btn-primary btn-sm"
          disabled={videoError}
        >
          {isPlaying ? '⏸ Pause' : '▶ Play'}
        </button>

        <span style={{ fontSize: '12px', fontFamily: 'var(--font-mono)', color: 'var(--color-text-secondary)', minWidth: '100px' }}>
          {(videoRef.current ? videoRef.current.currentTime : computeTargetTime(currentFrame, duration)).toFixed(2)}s /{' '}
          {duration.toFixed(2)}s
        </span>

        <input
          type="range"
          min={0}
          max={maxFrames}
          value={currentFrame}
          onChange={handleSeek}
          style={{ flex: 1, minWidth: '140px', cursor: 'pointer', accentColor: 'var(--color-primary)' }}
          aria-label="Frame scrubber"
        />

        <span style={{ fontSize: '11px', fontFamily: 'var(--font-mono)', color: 'var(--color-text-secondary)' }}>
          SAMPLE {timeline.length > 0 ? currentFrame + 1 : 0} / {timeline.length}
          {timeline[currentFrame]?.source_frame_index != null
            ? ` • SRC #${timeline[currentFrame].source_frame_index}`
            : ''}
        </span>
      </div>
    </div>
  );
};
