import React, { useRef, useEffect, useState, useCallback, useMemo } from 'react';
import type {
  MotPredictionDTO,
  TimelineEntryDTO,
  VideoMetadataDTO,
} from '../../../api/types';
import {
  loadPreferences,
  type OverlayVisualizationMode,
} from '../../../stores/preferencesStore';

/**
 * Curated 24-colour high-contrast RGB palette matching backend OpenCV FrameAnnotator
 * BGR palette so track identities retain consistent colours between baked MP4 exports
 * and interactive browser Canvas overlays.
 */
const TRACK_ID_RGB_PALETTE: readonly string[] = [
  '#2ECC71',
  '#3498DB',
  '#F1C40F',
  '#E74C3C',
  '#9B59B6',
  '#1ABC9C',
  '#E67E22',
  '#00BFFF',
  '#FF1493',
  '#9ACD32',
  '#4169E1',
  '#FF8C00',
  '#48D1CC',
  '#4B0082',
  '#FF8A5C',
  '#00FF7F',
  '#1E90FF',
  '#DAA520',
  '#DA70D6',
  '#4682B4',
  '#4CAF50',
  '#513FB5',
  '#FFD700',
  '#FF3366',
];

const CONF_HIGH_COLOR = '#3CC83C';
const CONF_MED_COLOR = '#FFB400';
const CONF_LOW_COLOR = '#F04632';
const CONF_NA_COLOR = '#A0A0A0';

const INDICATOR_COLORS: Record<string, string> = {
  CRITICAL: '#DC0000',
  HIGH: '#FF7300',
  ELEVATED: '#FFBE00',
  NORMAL: '#3CC350',
  INSUFFICIENT_DATA: '#9CA3AF',
};

const INDICATOR_RANK: Record<string, number> = {
  INSUFFICIENT_DATA: 0,
  NORMAL: 1,
  ELEVATED: 2,
  HIGH: 3,
  CRITICAL: 4,
};

export interface RenderedVideoRect {
  offsetX: number;
  offsetY: number;
  renderedW: number;
  renderedH: number;
}

/**
 * Compute exact pixel rectangle of the video image inside its DOM container,
 * accounting for aspect ratio, object-fit ('contain' / 'cover'), and letterboxing/pillarboxing.
 */
export function computeRenderedVideoRect(
  containerW: number,
  containerH: number,
  srcW: number,
  srcH: number,
  objectFit: 'contain' | 'cover' = 'contain'
): RenderedVideoRect {
  if (
    !Number.isFinite(containerW) ||
    !Number.isFinite(containerH) ||
    !Number.isFinite(srcW) ||
    !Number.isFinite(srcH) ||
    containerW <= 0 ||
    containerH <= 0 ||
    srcW <= 0 ||
    srcH <= 0
  ) {
    return {
      offsetX: 0,
      offsetY: 0,
      renderedW: Math.max(0, Number.isFinite(containerW) ? containerW : 0),
      renderedH: Math.max(0, Number.isFinite(containerH) ? containerH : 0),
    };
  }

  const videoAspect = srcW / srcH;
  const boxAspect = containerW / containerH;

  if (objectFit === 'cover') {
    if (boxAspect > videoAspect) {
      const renderedW = containerW;
      const renderedH = containerW / videoAspect;
      return {
        offsetX: 0,
        offsetY: (containerH - renderedH) / 2,
        renderedW,
        renderedH,
      };
    }
    const renderedH = containerH;
    const renderedW = containerH * videoAspect;
    return {
      offsetX: (containerW - renderedW) / 2,
      offsetY: 0,
      renderedW,
      renderedH,
    };
  }

  // Default: object-fit: contain (letterbox top/bottom or pillarbox left/right)
  if (boxAspect > videoAspect) {
    const renderedH = containerH;
    const renderedW = containerH * videoAspect;
    return {
      offsetX: (containerW - renderedW) / 2,
      offsetY: 0,
      renderedW,
      renderedH,
    };
  }
  const renderedW = containerW;
  const renderedH = containerW / videoAspect;
  return {
    offsetX: 0,
    offsetY: (containerH - renderedH) / 2,
    renderedW,
    renderedH,
  };
}

export function getTrackIdColor(trackId: number): string {
  return TRACK_ID_RGB_PALETTE[Math.abs(Math.trunc(trackId)) % TRACK_ID_RGB_PALETTE.length];
}

export function getConfidenceColor(conf?: number | null): {
  color: string;
  tier: 'high' | 'medium' | 'low' | 'na';
  label: string;
} {
  if (typeof conf !== 'number' || !Number.isFinite(conf) || conf <= 0) {
    return { color: CONF_NA_COLOR, tier: 'na', label: 'n/a' };
  }
  if (conf >= 0.5) {
    return { color: CONF_HIGH_COLOR, tier: 'high', label: conf.toFixed(2) };
  }
  if (conf >= 0.25) {
    return { color: CONF_MED_COLOR, tier: 'medium', label: conf.toFixed(2) };
  }
  return { color: CONF_LOW_COLOR, tier: 'low', label: conf.toFixed(2) };
}

interface VideoPlayerWithCanvasProps {
  /** Fallback permanently annotated MP4 stream (used when clean unannotated source is unavailable). */
  videoUrl: string;
  /** Clean unannotated source video URL used for authoritative interactive Canvas overlays. */
  sourceVideoUrl?: string | null;
  timeline?: TimelineEntryDTO[];
  fps?: number;
  metadata?: VideoMetadataDTO | null;
  motPredictions?: MotPredictionDTO[] | null;
  onFrameScrub?: (frameIndex: number) => void;
  activeFrameIndex?: number;
}

export const VideoPlayerWithCanvas: React.FC<VideoPlayerWithCanvasProps> = ({
  videoUrl,
  sourceVideoUrl = null,
  timeline = [],
  fps = 30,
  metadata = null,
  motPredictions = null,
  onFrameScrub,
  activeFrameIndex,
}) => {
  const viewportRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const pendingSeekIndexRef = useRef<number | null>(null);
  const suppressTimeUpdateUntilRef = useRef<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);
  const [currentFrame, setCurrentFrame] = useState<number>(0);
  const [duration, setDuration] = useState<number>(0);
  const [initialPrefs] = useState(() => loadPreferences());
  const [showOverlays, setShowOverlays] = useState<boolean>(initialPrefs.showOverlayHud);
  const [vizMode, setVizMode] = useState<OverlayVisualizationMode>(initialPrefs.visualizationMode);
  const [showBoxes, setShowBoxes] = useState<boolean>(initialPrefs.showBoundingBoxes);
  const [showTrackIds, setShowTrackIds] = useState<boolean>(initialPrefs.showTrackIds);
  const [videoError, setVideoError] = useState<boolean>(false);
  const [sourcePlaybackFailed, setSourcePlaybackFailed] = useState<boolean>(false);
  const [videoNaturalSize, setVideoNaturalSize] = useState<{ w: number; h: number } | null>(null);
  const [renderedRect, setRenderedRect] = useState<RenderedVideoRect>({
    offsetX: 0,
    offsetY: 0,
    renderedW: 640,
    renderedH: 360,
  });

  // Clean source video takes priority whenever retained & playable; fall back cleanly otherwise.
  const usingCleanSource = Boolean(sourceVideoUrl) && !sourcePlaybackFailed;
  const activeStreamUrl = usingCleanSource ? (sourceVideoUrl as string) : videoUrl;
  const isPermanentAnnotatedStream = !usingCleanSource;

  useEffect(() => {
    setVideoError(false);
    setSourcePlaybackFailed(false);
    setVideoNaturalSize(null);
  }, [videoUrl, sourceVideoUrl]);

  // Index MOT predictions by source frame for O(1) playback lookup
  const motByFrame = useMemo(() => {
    const map = new Map<number, MotPredictionDTO[]>();
    if (!motPredictions || motPredictions.length === 0) return map;
    for (const item of motPredictions) {
      const f = Number(item.frame);
      if (!Number.isFinite(f)) continue;
      const bucket = map.get(f);
      if (bucket) bucket.push(item);
      else map.set(f, [item]);
    }
    return map;
  }, [motPredictions]);

  const hasTrackBoxes = motByFrame.size > 0;
  // Strictly never draw duplicate interactive boxes on top of permanently annotated MP4 footage
  const canRenderInteractiveTrackBoxes = usingCleanSource && hasTrackBoxes;

  const resolveSourceSize = useCallback((): { w: number; h: number } => {
    const video = videoRef.current;
    if (video && video.videoWidth > 0 && video.videoHeight > 0) {
      return { w: video.videoWidth, h: video.videoHeight };
    }
    if (videoNaturalSize) return videoNaturalSize;
    if (metadata && metadata.width > 0 && metadata.height > 0) {
      return { w: metadata.width, h: metadata.height };
    }
    return { w: 640, h: 480 };
  }, [metadata, videoNaturalSize]);

  const measureVideoRect = useCallback((): RenderedVideoRect => {
    const container = viewportRef.current;
    const video = videoRef.current;
    const containerW = container?.clientWidth || video?.clientWidth || 640;
    const containerH = container?.clientHeight || video?.clientHeight || 360;
    const { w: srcW, h: srcH } = resolveSourceSize();
    return computeRenderedVideoRect(containerW, containerH, srcW, srcH, 'contain');
  }, [resolveSourceSize]);

  const timestampIndex = useMemo(() => {
    const entries = timeline.flatMap((entry, index) =>
      typeof entry.timestamp_s === 'number' && Number.isFinite(entry.timestamp_s)
        ? [{ time: entry.timestamp_s, index }]
        : [],
    );
    entries.sort((a, b) => a.time - b.time || a.index - b.index);
    return entries.filter((entry, i) => i === 0 || entry.time !== entries[i - 1].time);
  }, [timeline]);

  const computeTimelineIndex = useCallback(
    (currentTime: number, vidDuration: number): number => {
      if (timeline.length <= 1) return 0;
      if (timestampIndex.length > 0) {
        const lastTs = timeline[timeline.length - 1]?.timestamp_s ?? vidDuration;
        const scaledTime =
          vidDuration > 0 && lastTs > 0
            ? (currentTime / vidDuration) * lastTs
            : currentTime;
        let left = 0;
        let right = timestampIndex.length;
        while (left < right) {
          const mid = Math.floor((left + right) / 2);
          if (timestampIndex[mid].time < scaledTime) left = mid + 1;
          else right = mid;
        }
        const before = timestampIndex[left - 1];
        const after = timestampIndex[left];
        if (!before) return after.index;
        if (!after) return before.index;
        const distanceBefore = scaledTime - before.time;
        const distanceAfter = after.time - scaledTime;
        if (distanceBefore === distanceAfter) return Math.min(before.index, after.index);
        return distanceBefore < distanceAfter ? before.index : after.index;
      }
      if (vidDuration <= 0) return 0;
      const progress = Math.min(1.0, Math.max(0.0, currentTime / vidDuration));
      return Math.min(timeline.length - 1, Math.floor(progress * timeline.length));
    },
    [timeline, timestampIndex]
  );

  const computeTargetTime = useCallback(
    (idx: number, vidDuration: number): number => {
      const ts = timeline[idx]?.timestamp_s;
      if (typeof ts === 'number' && Number.isFinite(ts) && ts >= 0) {
        return vidDuration > 0 ? Math.min(vidDuration, ts) : ts;
      }
      if (timeline.length > 1 && vidDuration > 0) {
        return (idx / Math.max(1, timeline.length - 1)) * vidDuration;
      }
      const step = Math.max(1, metadata?.sample_rate ?? 1);
      return (idx * step) / (fps > 0 ? fps : 30);
    },
    [timeline, fps, metadata]
  );

  useEffect(() => {
    if (activeFrameIndex !== undefined && activeFrameIndex !== currentFrame) {
      setCurrentFrame(activeFrameIndex);
      suppressTimeUpdateUntilRef.current =
        (typeof performance !== 'undefined' ? performance.now() : Date.now()) + 450;
      const vid = videoRef.current;
      if (vid) {
        if (vid.readyState >= 1) {
          const vidDuration = vid.duration || duration;
          const targetTime = computeTargetTime(activeFrameIndex, vidDuration);
          pendingSeekIndexRef.current = null;
          if (Number.isFinite(targetTime) && Math.abs(vid.currentTime - targetTime) > 0.05) {
            try {
              vid.currentTime = targetTime;
            } catch {
              // Ignore seek errors before media allows seeking
            }
          }
        } else {
          pendingSeekIndexRef.current = activeFrameIndex;
        }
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

      const rect = measureVideoRect();
      setRenderedRect((prev) =>
        Math.abs(prev.offsetX - rect.offsetX) < 0.5 &&
        Math.abs(prev.offsetY - rect.offsetY) < 0.5 &&
        Math.abs(prev.renderedW - rect.renderedW) < 0.5 &&
        Math.abs(prev.renderedH - rect.renderedH) < 0.5
          ? prev
          : rect
      );

      const dpr = (typeof window !== 'undefined' && window.devicePixelRatio) || 1;
      const drawW = Math.max(1, rect.renderedW);
      const drawH = Math.max(1, rect.renderedH);
      const targetPixelW = Math.max(1, Math.round(drawW * dpr));
      const targetPixelH = Math.max(1, Math.round(drawH * dpr));
      if (canvas.width !== targetPixelW || canvas.height !== targetPixelH) {
        canvas.width = targetPixelW;
        canvas.height = targetPixelH;
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, drawW, drawH);

      const entry = timeline[frameIdx];
      if (!entry) return;

      const { w: srcW, h: srcH } = resolveSourceSize();
      const scaleX = drawW / Math.max(1, srcW);
      const scaleY = drawH / Math.max(1, srcH);

      // Clip strictly inside the actual rendered video picture (never leak into letterbox bars)
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, drawW, drawH);
      ctx.clip();

      // 1. Experimental Crowd Indicators scene/region overlay when Indicators mode is selected
      if (vizMode === 'indicators') {
        let worstState = 'INSUFFICIENT_DATA';
        let worstName = 'No Evaluated Indicators';
        for (const ind of entry.indicators || []) {
          const st = ind.state || 'INSUFFICIENT_DATA';
          if ((INDICATOR_RANK[st] ?? -1) > (INDICATOR_RANK[worstState] ?? -1)) {
            worstState = st;
            worstName = ind.name || ind.indicator_id;
          }
        }
        const indColor = INDICATOR_COLORS[worstState] || INDICATOR_COLORS.INSUFFICIENT_DATA;
        ctx.save();
        ctx.strokeStyle = indColor;
        ctx.lineWidth = Math.max(2, Math.round(drawW / 320));
        ctx.strokeRect(2, 2, drawW - 4, drawH - 4);
        ctx.fillStyle = `${indColor}18`;
        ctx.fillRect(3, 3, drawW - 6, drawH - 6);

        const fontPx = Math.max(10, Math.min(13, Math.round(drawW / 72)));
        const bannerH = fontPx + 10;
        const bannerW = Math.min(drawW - 16, 480);
        ctx.fillStyle = 'rgba(14, 17, 24, 0.86)';
        ctx.fillRect(8, drawH - bannerH - 8, bannerW, bannerH);
        ctx.strokeStyle = indColor;
        ctx.lineWidth = 1;
        ctx.strokeRect(8, drawH - bannerH - 8, bannerW, bannerH);
        ctx.fillStyle = indColor;
        ctx.fillRect(13, drawH - bannerH - 3, 8, bannerH - 10);
        ctx.fillStyle = '#F8FAFC';
        ctx.font = `600 ${fontPx}px "JetBrains Mono", monospace`;
        ctx.fillText(
          `EXP. INDICATOR (SCENE): ${worstState} [${worstName}]`,
          26,
          drawH - 13,
          bannerW - 22
        );
        ctx.restore();
      }

      // 2. Interactive per-track Bounding Boxes & Compact Track ID Labels
      //    Strictly executed ONLY over unannotated source video so boxes never double-draw over baked MP4.
      if (canRenderInteractiveTrackBoxes && (showBoxes || showTrackIds)) {
        const sampleRate = metadata?.sample_rate && metadata.sample_rate > 0 ? metadata.sample_rate : 1;
        const lookupFrame =
          entry.source_frame_index ??
          ((entry.frame_index ?? frameIdx) * sampleRate + 1);
        const frameTracks =
          motByFrame.get(lookupFrame) ??
          motByFrame.get((entry.frame_index ?? frameIdx) + 1) ??
          [];

        if (frameTracks.length > 0) {
          const dense = frameTracks.length > 25;
          const veryDense = frameTracks.length > 60;
          const lineW = dense ? 1.15 : 1.9;
          const labelFontPx = dense
            ? Math.max(8.5, Math.min(9.5, Math.round(drawW / 100)))
            : Math.max(10.5, Math.min(12.5, Math.round(drawW / 72)));
          const pillH = labelFontPx + 4;

          ctx.save();
          ctx.font = `600 ${labelFontPx}px "JetBrains Mono", monospace`;

          for (const trk of frameTracks) {
            const bx = trk.x * scaleX;
            const by = trk.y * scaleY;
            const bw = Math.max(1, trk.w * scaleX);
            const bh = Math.max(1, trk.h * scaleY);

            // Skip completely off-frame boxes
            if (bx + bw < 0 || by + bh < 0 || bx > drawW || by > drawH) {
              continue;
            }

            let strokeColor = getTrackIdColor(trk.track_id);
            let pillText = showTrackIds ? `${trk.track_id}` : '';

            if (vizMode === 'confidence') {
              const confInfo = getConfidenceColor(trk.conf);
              strokeColor = confInfo.color;
              pillText = showTrackIds ? `${trk.track_id}·${confInfo.label}` : '';
            } else if (vizMode === 'indicators') {
              // Scene indicator mode keeps individual boxes neutral (never applies scene risk labels)
              strokeColor = '#D4CFC7';
              pillText = showTrackIds ? `${trk.track_id}` : '';
            }

            if (showBoxes) {
              ctx.save();
              ctx.globalAlpha = dense ? 0.84 : 0.96;
              ctx.strokeStyle = strokeColor;
              ctx.lineWidth = lineW;
              ctx.strokeRect(bx, by, bw, bh);
              ctx.restore();
            }

            if (showTrackIds && pillText && (!veryDense || (trk.track_id % 3 === 0))) {
              const labelStr = dense ? `${pillText}` : `ID:${pillText}`;
              const tw = ctx.measureText(labelStr).width;
              const pillW = tw + 7;
              const px = Math.max(0, Math.min(drawW - pillW, bx));
              const py = Math.max(0, by - pillH);

              // Translucent dark pill + coloured left stripe keeps neighbours visible in dense scenes
              ctx.fillStyle = dense ? 'rgba(11, 15, 22, 0.62)' : 'rgba(11, 15, 22, 0.8)';
              ctx.fillRect(px, py, pillW, pillH);
              ctx.fillStyle = strokeColor;
              ctx.fillRect(px, py, 2, pillH);
              ctx.fillStyle = '#F8FAFC';
              ctx.fillText(labelStr, px + 4, py + pillH - 3);
            }
          }
          ctx.restore();
        }
      }

      // 3. Top-left compact Telemetry HUD banner (independent toggle)
      if (showOverlays) {
        const hudScale = Math.max(0.75, Math.min(1.1, drawW / 860));
        const hudW = Math.min(drawW - 20, Math.round(295 * hudScale));
        const hudH = Math.round(62 * hudScale);
        const pad = Math.round(10 * hudScale);

        ctx.save();
        ctx.fillStyle = 'rgba(20, 19, 17, 0.82)';
        ctx.fillRect(pad, pad, hudW, hudH);
        ctx.strokeStyle = 'rgba(254, 174, 15, 0.72)';
        ctx.lineWidth = 1;
        ctx.strokeRect(pad, pad, hudW, hudH);

        const safeFps = fps > 0 ? fps : 30;
        const actualFrameNum = entry.source_frame_index ?? entry.frame_index ?? frameIdx;
        const timeSec = (
          entry.timestamp_s != null ? entry.timestamp_s : (entry.frame_index ?? frameIdx) / safeFps
        ).toFixed(2);

        ctx.fillStyle = '#D4CFC7';
        ctx.font = `${Math.round(10 * hudScale)}px "JetBrains Mono", monospace`;
        ctx.fillText(
          `FRAME #${actualFrameNum} | T: ${timeSec}s`,
          pad + Math.round(8 * hudScale),
          pad + Math.round(15 * hudScale),
          hudW - 16
        );

        const pedCount =
          entry.density_assisted_count ??
          entry.active_tracks ??
          entry.pedestrian_count ??
          0;
        ctx.fillStyle = '#FFFFFF';
        ctx.font = `bold ${Math.round(12 * hudScale)}px "Inter", sans-serif`;
        ctx.fillText(
          `OBS: ${pedCount} peds (${entry.estimation_method || 'DISCRETE_TRACK'})`,
          pad + Math.round(8 * hudScale),
          pad + Math.round(33 * hudScale),
          hudW - 16
        );

        const risk = entry.predictions?.[0];
        const riskLabel = risk?.label || entry.status || 'AVAILABLE';
        let badgeColor = '#10b981';
        if (riskLabel.toLowerCase().includes('congest')) badgeColor = '#feae0f';
        if (riskLabel.toLowerCase().includes('critical') || riskLabel.toLowerCase().includes('gridlock'))
          badgeColor = '#ef4444';
        if (
          riskLabel === 'INSUFFICIENT_DATA' ||
          riskLabel === 'UNAVAILABLE' ||
          riskLabel === 'CALIBRATION_REQUIRED'
        ) {
          badgeColor = '#9ca3af';
        }

        ctx.fillStyle = badgeColor;
        ctx.fillRect(
          pad + Math.round(8 * hudScale),
          pad + Math.round(42 * hudScale),
          Math.round(7 * hudScale),
          Math.round(7 * hudScale)
        );
        ctx.font = `bold ${Math.round(10 * hudScale)}px "JetBrains Mono", monospace`;
        ctx.fillText(
          `SCENE: ${riskLabel.toUpperCase()}`,
          pad + Math.round(20 * hudScale),
          pad + Math.round(49 * hudScale),
          hudW - 28
        );

        if (entry.density_map_count !== undefined && entry.density_map_count !== null && drawW > 420) {
          const pillW = Math.round(180 * hudScale);
          const pillH2 = Math.round(26 * hudScale);
          ctx.fillStyle = 'rgba(11, 15, 25, 0.84)';
          ctx.fillRect(drawW - pillW - pad, pad, pillW, pillH2);
          ctx.strokeStyle = '#feae0f';
          ctx.strokeRect(drawW - pillW - pad, pad, pillW, pillH2);

          ctx.fillStyle = '#feae0f';
          ctx.font = `bold ${Math.round(10 * hudScale)}px "Space Mono", monospace`;
          ctx.fillText(
            `CSRNET: ${entry.density_map_count.toFixed(1)} HEADS`,
            drawW - pillW - pad + Math.round(8 * hudScale),
            pad + Math.round(17 * hudScale)
          );
        }
        ctx.restore();
      }

      ctx.restore();
    },
    [
      timeline,
      fps,
      metadata,
      motByFrame,
      canRenderInteractiveTrackBoxes,
      vizMode,
      showBoxes,
      showTrackIds,
      showOverlays,
      resolveSourceSize,
      measureVideoRect,
    ]
  );

  // Redraw immediately on frame, controls, resize, and fullscreen state changes
  useEffect(() => {
    drawOverlay(currentFrame);
  }, [currentFrame, drawOverlay, isFullscreen]);

  useEffect(() => {
    const syncLayout = () => {
      drawOverlay(currentFrame);
    };
    window.addEventListener('resize', syncLayout);
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
      // Allow browser layout to settle after fullscreen transition
      window.requestAnimationFrame(syncLayout);
    };
    document.addEventListener('fullscreenchange', onFsChange);

    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined' && viewportRef.current) {
      observer = new ResizeObserver(syncLayout);
      observer.observe(viewportRef.current);
      if (videoRef.current) observer.observe(videoRef.current);
    }

    return () => {
      window.removeEventListener('resize', syncLayout);
      document.removeEventListener('fullscreenchange', onFsChange);
      if (observer) observer.disconnect();
    };
  }, [currentFrame, drawOverlay]);

  const handleTimeUpdate = () => {
    const vid = videoRef.current;
    if (!vid) return;
    const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (nowMs < suppressTimeUpdateUntilRef.current || pendingSeekIndexRef.current !== null || vid.seeking) {
      return;
    }
    const vidDuration = vid.duration || duration;
    const idx = computeTimelineIndex(vid.currentTime, vidDuration);
    if (idx !== currentFrame) {
      setCurrentFrame(idx);
      if (onFrameScrub) {
        onFrameScrub(idx);
      }
    }
  };

  const handleLoadedMetadata = () => {
    const vid = videoRef.current;
    if (vid) {
      setDuration(vid.duration);
      if (vid.videoWidth > 0 && vid.videoHeight > 0) {
        setVideoNaturalSize({
          w: vid.videoWidth,
          h: vid.videoHeight,
        });
      }
      const targetIdx = pendingSeekIndexRef.current ?? (activeFrameIndex ?? currentFrame);
      pendingSeekIndexRef.current = null;
      if (targetIdx > 0) {
        const targetTime = computeTargetTime(targetIdx, vid.duration);
        suppressTimeUpdateUntilRef.current =
          (typeof performance !== 'undefined' ? performance.now() : Date.now()) + 450;
        if (Number.isFinite(targetTime) && Math.abs(vid.currentTime - targetTime) > 0.05) {
          try {
            vid.currentTime = targetTime;
          } catch {
            // Ignore seek failure if stream does not support seek
          }
        }
      }
      drawOverlay(targetIdx);
    }
  };

  const handleStreamError = () => {
    if (usingCleanSource) {
      // Fall back gracefully to annotated MP4 if retained source stream fails
      setSourcePlaybackFailed(true);
      setVideoError(false);
    } else {
      setVideoError(true);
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

  const toggleFullscreen = () => {
    const el = viewportRef.current;
    if (!el) return;
    if (!document.fullscreenElement) {
      el.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  };

  const handleSeek = (e: React.ChangeEvent<HTMLInputElement>) => {
    const idx = Number(e.target.value);
    setCurrentFrame(idx);
    if (videoRef.current) {
      const vidDuration = videoRef.current.duration || duration;
      videoRef.current.currentTime = computeTargetTime(idx, vidDuration);
    }
    if (onFrameScrub) {
      onFrameScrub(idx);
    }
  };

  const maxFrames = Math.max(0, timeline.length - 1);

  return (
    <div className="card" style={{ padding: '16px' }}>
      {/* Dedicated Control Header */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: '10px',
          marginBottom: '10px',
        }}
      >
        <h3 className="card-title" style={{ margin: 0 }}>
          {usingCleanSource
            ? 'Interactive Source Video & Synchronized Canvas Overlays'
            : 'Annotated Video Playback (Baked MP4) & Telemetry HUD'}
        </h3>

        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '12px' }}>
          <label
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
              color: 'var(--color-text-secondary)',
            }}
          >
            <span>OVERLAY MODE:</span>
            <select
              aria-label="Visualization overlay mode"
              data-testid="overlay-mode-select"
              className="select"
              value={vizMode}
              onChange={(e) => setVizMode(e.target.value as OverlayVisualizationMode)}
              style={{ padding: '4px 8px', fontSize: '11px' }}
            >
              <option value="track_id" disabled={isPermanentAnnotatedStream && !hasTrackBoxes}>
                Track ID Colours (Default)
              </option>
              <option value="confidence" disabled={!canRenderInteractiveTrackBoxes}>
                Detection Confidence {!canRenderInteractiveTrackBoxes ? '(Requires Clean Source)' : ''}
              </option>
              <option value="indicators">Experimental Crowd Indicators</option>
            </select>
          </label>

          <label
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '5px',
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
              color: 'var(--color-text-secondary)',
              opacity: canRenderInteractiveTrackBoxes ? 1 : 0.5,
              cursor: canRenderInteractiveTrackBoxes ? 'pointer' : 'not-allowed',
            }}
            title={
              canRenderInteractiveTrackBoxes
                ? 'Toggle bounding boxes in interactive Canvas overlay'
                : 'Disabled on historical baked MP4 streams to prevent duplicate annotations'
            }
          >
            <input
              type="checkbox"
              data-testid="toggle-boxes"
              checked={canRenderInteractiveTrackBoxes ? showBoxes : false}
              disabled={!canRenderInteractiveTrackBoxes}
              onChange={(e) => setShowBoxes(e.target.checked)}
            />
            BOXES
          </label>

          <label
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '5px',
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
              color: 'var(--color-text-secondary)',
              opacity: canRenderInteractiveTrackBoxes ? 1 : 0.5,
              cursor: canRenderInteractiveTrackBoxes ? 'pointer' : 'not-allowed',
            }}
            title={
              canRenderInteractiveTrackBoxes
                ? 'Toggle Track ID labels in interactive Canvas overlay'
                : 'Disabled on historical baked MP4 streams to prevent duplicate IDs'
            }
          >
            <input
              type="checkbox"
              data-testid="toggle-track-ids"
              checked={canRenderInteractiveTrackBoxes ? showTrackIds : false}
              disabled={!canRenderInteractiveTrackBoxes}
              onChange={(e) => setShowTrackIds(e.target.checked)}
            />
            TRACK IDs
          </label>

          <label
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '5px',
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
              color: 'var(--color-text-secondary)',
              cursor: 'pointer',
            }}
          >
            <input
              type="checkbox"
              data-testid="toggle-hud"
              checked={showOverlays}
              onChange={(e) => setShowOverlays(e.target.checked)}
            />
            SHOW HUD OVERLAY
          </label>
        </div>
      </div>

      {/* Mode Legend & Clean Source vs Baked MP4 Export Distinction */}
      <div
        data-testid="visualization-legend"
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: '8px',
          padding: '8px 10px',
          marginBottom: '10px',
          backgroundColor: 'var(--color-surface)',
          border: '1px solid var(--color-border-subtle)',
          fontSize: '11px',
          color: 'var(--color-text-secondary)',
        }}
      >
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '12px' }}>
          {vizMode === 'track_id' && (
            <span>
              <strong style={{ color: 'var(--color-ink)' }}>Track ID Palette:</strong> Deterministic
              24-colour palette hashed by persistent <code>track_id</code> across frames (never
              infers risk per pedestrian).
            </span>
          )}
          {vizMode === 'confidence' && (
            <>
              <strong style={{ color: 'var(--color-ink)' }}>Detection Confidence Legend:</strong>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                <span style={{ width: '10px', height: '10px', background: CONF_HIGH_COLOR, display: 'inline-block' }} />
                &ge; 0.50 (High)
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                <span style={{ width: '10px', height: '10px', background: CONF_MED_COLOR, display: 'inline-block' }} />
                0.25–0.49 (Medium)
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                <span style={{ width: '10px', height: '10px', background: CONF_LOW_COLOR, display: 'inline-block' }} />
                &lt; 0.25 (Low)
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                <span style={{ width: '10px', height: '10px', background: CONF_NA_COLOR, display: 'inline-block' }} />
                n/a (Coasted Track)
              </span>
            </>
          )}
          {vizMode === 'indicators' && (
            <>
              <strong style={{ color: 'var(--color-ink)' }}>Experimental Crowd Indicators (Scene/Region Only):</strong>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                <span style={{ width: '10px', height: '10px', background: INDICATOR_COLORS.NORMAL, display: 'inline-block' }} />
                NORMAL
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                <span style={{ width: '10px', height: '10px', background: INDICATOR_COLORS.ELEVATED, display: 'inline-block' }} />
                ELEVATED
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                <span style={{ width: '10px', height: '10px', background: INDICATOR_COLORS.HIGH, display: 'inline-block' }} />
                HIGH
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                <span style={{ width: '10px', height: '10px', background: INDICATOR_COLORS.CRITICAL, display: 'inline-block' }} />
                CRITICAL
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                <span style={{ width: '10px', height: '10px', background: INDICATOR_COLORS.INSUFFICIENT_DATA, display: 'inline-block' }} />
                INSUFFICIENT_DATA
              </span>
            </>
          )}
        </div>

        <span
          data-testid="overlay-source-distinction"
          style={{ fontFamily: 'var(--font-mono)', fontSize: '10px' }}
          title="Interactive playback renders directly on clean unannotated footage whenever available; downloaded MP4 keeps permanently burned Track ID annotations."
        >
          {canRenderInteractiveTrackBoxes
            ? 'Clean Unannotated Source Stream • Canvas Overlays Exclusive (Download MP4 retains baked Track IDs)'
            : isPermanentAnnotatedStream
            ? 'Historical Baked MP4 Fallback: per-box Canvas overlays disabled to prevent duplicate boxes'
            : 'No Track Boxes Available (Density-only / Empty Track Stream): HUD & Scene Indicators Active'}
        </span>
      </div>

      {/* Viewport with computed content rect Canvas so overlays NEVER extend into letterbox bars */}
      <div
        ref={viewportRef}
        data-testid="video-viewport-container"
        style={{
          position: 'relative',
          width: '100%',
          height: isFullscreen ? '100vh' : undefined,
          maxHeight: isFullscreen ? '100vh' : '560px',
          backgroundColor: 'var(--color-viewport-bg)',
          border: isFullscreen ? 'none' : '1px solid var(--color-viewport-border)',
          overflow: 'hidden',
          display: 'flex',
          justifyContent: 'center',
          alignItems: 'center',
        }}
      >
        <video
          ref={videoRef}
          src={activeStreamUrl}
          data-testid="output-video-player"
          playsInline
          muted
          preload="auto"
          onTimeUpdate={handleTimeUpdate}
          onSeeked={handleTimeUpdate}
          onLoadedMetadata={handleLoadedMetadata}
          onPlay={() => setIsPlaying(true)}
          onPause={() => setIsPlaying(false)}
          onError={handleStreamError}
          style={{
            width: '100%',
            height: isFullscreen ? '100%' : 'auto',
            maxHeight: isFullscreen ? '100vh' : '560px',
            display: videoError ? 'none' : 'block',
            objectFit: 'contain',
          }}
        />
        <canvas
          ref={canvasRef}
          data-testid="interactive-video-canvas"
          style={{
            position: 'absolute',
            left: `${renderedRect.offsetX}px`,
            top: `${renderedRect.offsetY}px`,
            width: `${renderedRect.renderedW}px`,
            height: `${renderedRect.renderedH}px`,
            pointerEvents: 'none',
            display: videoError ? 'none' : 'block',
          }}
        />

        {videoError && (
          <div style={{ padding: '32px', textAlign: 'center', color: 'var(--color-viewport-muted)', fontFamily: 'var(--font-mono)', fontSize: '12px' }}>
            Video stream could not be loaded for this job. Verify backend job storage or run a new analysis.
          </div>
        )}
      </div>

      {/* Playback, Frame Scrubber & Fullscreen Bar */}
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

        <button
          type="button"
          onClick={toggleFullscreen}
          className="btn btn-outline btn-sm"
          disabled={videoError}
          data-testid="toggle-fullscreen-btn"
          title="Toggle Fullscreen Video & Interactive Overlay"
        >
          {isFullscreen ? 'Exit Fullscreen' : '⛶ Fullscreen'}
        </button>
      </div>
    </div>
  );
};
