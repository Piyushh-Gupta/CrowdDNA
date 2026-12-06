import React, { useRef, useEffect, useState, useCallback } from 'react';
import type { TimelineEntryDTO } from '../../../api/types';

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
  const [showOverlays, setShowOverlays] = useState<boolean>(true);
  const [videoError, setVideoError] = useState<boolean>(false);

  // Helper to map video playback time to timeline sample index
  const computeTimelineIndex = useCallback(
    (currentTime: number, vidDuration: number): number => {
      if (timeline.length <= 1 || vidDuration <= 0) return 0;
      const progress = Math.min(1.0, Math.max(0.0, currentTime / vidDuration));
      return Math.min(timeline.length - 1, Math.floor(progress * timeline.length));
    },
    [timeline.length]
  );

  // Helper to map timeline sample index to video playback time
  const computeTargetTime = useCallback(
    (idx: number, vidDuration: number): number => {
      if (timeline.length <= 1 || vidDuration <= 0) return idx / fps;
      return (idx / Math.max(1, timeline.length - 1)) * vidDuration;
    },
    [timeline.length, fps]
  );

  // Sync external activeFrameIndex if changed from scrub bar or timeline click
  useEffect(() => {
    if (activeFrameIndex !== undefined && activeFrameIndex !== currentFrame && videoRef.current) {
      const vidDuration = videoRef.current.duration || duration;
      const targetTime = computeTargetTime(activeFrameIndex, vidDuration);
      if (Math.abs(videoRef.current.currentTime - targetTime) > 0.05) {
        videoRef.current.currentTime = targetTime;
        setCurrentFrame(activeFrameIndex);
      }
    }
  }, [activeFrameIndex, computeTargetTime, currentFrame, duration]);

  // Draw HUD overlay on canvas
  const drawOverlay = useCallback(
    (frameIdx: number) => {
      const canvas = canvasRef.current;
      const video = videoRef.current;
      if (!canvas || !video || !showOverlays) return;

      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      // Match canvas dimensions to video rendered size
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const entry = timeline[frameIdx];
      if (!entry) return;

      // Draw Top HUD Banner
      ctx.fillStyle = 'rgba(10, 13, 20, 0.75)';
      ctx.fillRect(12, 12, 340, 68);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
      ctx.lineWidth = 1;
      ctx.strokeRect(12, 12, 340, 68);

      // Frame & Timestamp Info
      ctx.fillStyle = '#9ca3af';
      ctx.font = '11px ui-monospace, monospace';
      const timeSec = (frameIdx / fps).toFixed(2);
      ctx.fillText(`FRAME #${frameIdx}  |  T: ${timeSec}s`, 22, 28);

      // Pedestrian Count Display
      const pedCount = entry.pedestrian_count ?? entry.active_tracks ?? 0;
      ctx.fillStyle = '#f3f4f6';
      ctx.font = 'bold 15px system-ui, sans-serif';
      ctx.fillText(`Count: ${pedCount} pedestrians`, 22, 48);

      // Risk Label & Confidence Badge
      const risk = entry.predictions?.[0];
      const riskLabel = risk?.label || 'Safe';
      const riskConf = risk?.confidence ? Math.round(risk.confidence * 100) : 90;

      let badgeColor = '#10b981'; // Safe
      if (riskLabel === 'Congesting') badgeColor = '#f59e0b';
      if (riskLabel === 'Critical') badgeColor = '#ef4444';

      ctx.fillStyle = badgeColor;
      ctx.fillRect(22, 56, 10, 10);
      ctx.fillStyle = badgeColor;
      ctx.font = 'bold 12px system-ui, sans-serif';
      ctx.fillText(`${riskLabel.toUpperCase()} (${riskConf}%)`, 38, 65);

      // Continuous Density Pill if available
      if (entry.density_map_count !== undefined && entry.density_map_count !== null) {
        ctx.fillStyle = 'rgba(168, 85, 247, 0.2)';
        ctx.fillRect(canvas.width - 200, 12, 188, 32);
        ctx.strokeStyle = 'rgba(168, 85, 247, 0.5)';
        ctx.strokeRect(canvas.width - 200, 12, 188, 32);

        ctx.fillStyle = '#c084fc';
        ctx.font = 'bold 11px system-ui, sans-serif';
        ctx.fillText(`CSRNet Density: ${entry.density_map_count.toFixed(1)} heads`, canvas.width - 190, 32);
      }
    },
    [timeline, fps, showOverlays]
  );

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
      drawOverlay(0);
    }
  };

  const togglePlay = () => {
    if (!videoRef.current) return;
    if (videoRef.current.paused) {
      videoRef.current.play();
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
    <div className="glass-panel" style={{ padding: 'var(--space-4)', borderRadius: 'var(--radius-lg)' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
        <h3 style={{ margin: 0, fontSize: '15px', color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span>🎬</span> Video Playback with Synchronized Canvas HUD
        </h3>
        <label style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '12px', color: 'var(--text-secondary)', cursor: 'pointer' }}>
          <input
            type="checkbox"
            checked={showOverlays}
            onChange={(e) => {
              setShowOverlays(e.target.checked);
              if (e.target.checked) drawOverlay(currentFrame);
              else {
                const ctx = canvasRef.current?.getContext('2d');
                ctx?.clearRect(0, 0, canvasRef.current?.width || 0, canvasRef.current?.height || 0);
              }
            }}
          />
          Show Analytics HUD
        </label>
      </div>

      <div style={{ position: 'relative', width: '100%', borderRadius: 'var(--radius-md)', overflow: 'hidden', backgroundColor: '#0a0d14' }}>
        <video
          ref={videoRef}
          src={videoUrl}
          data-testid="output-video-player"
          playsInline
          preload="auto"
          onTimeUpdate={handleTimeUpdate}
          onLoadedMetadata={handleLoadedMetadata}
          onPlay={() => setIsPlaying(true)}
          onPause={() => setIsPlaying(false)}
          onError={() => setVideoError(true)}
          style={{ width: '100%', display: videoError ? 'none' : 'block', maxHeight: '460px', objectFit: 'contain' }}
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
          <div style={{ padding: 'var(--space-6)', textAlign: 'center', color: 'var(--text-secondary)' }}>
            ⚠️ Annotated video preview is currently unavailable or still encoding.
          </div>
        )}
      </div>

      {/* Scrub & Playback Controls */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginTop: '12px' }}>
        <button
          type="button"
          onClick={togglePlay}
          className="glass-button"
          style={{ padding: '6px 14px', fontSize: '13px', display: 'flex', alignItems: 'center', gap: '6px' }}
        >
          {isPlaying ? '⏸ Pause' : '▶ Play'}
        </button>

        <span style={{ fontSize: '12px', fontFamily: 'var(--mono)', color: 'var(--text-secondary)', minWidth: '85px' }}>
          {(videoRef.current ? videoRef.current.currentTime : computeTargetTime(currentFrame, duration)).toFixed(2)}s / {duration.toFixed(2)}s
        </span>

        <input
          type="range"
          min={0}
          max={maxFrames}
          value={currentFrame}
          onChange={handleSeek}
          style={{ flex: 1, cursor: 'pointer', accentColor: 'var(--accent)' }}
          aria-label="Video Frame Scrubber"
        />

        <span style={{ fontSize: '12px', fontFamily: 'var(--mono)', color: 'var(--text-muted)' }}>
          Frame {timeline[currentFrame]?.frame_index ?? currentFrame} ({currentFrame + 1}/{timeline.length || 1})
        </span>
      </div>
    </div>
  );
};
