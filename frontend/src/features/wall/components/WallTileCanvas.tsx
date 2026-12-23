import { useEffect, useRef, useState } from 'react';
import type { CameraStatus } from '../../cameras/api';
import type { LiveSnapshot } from '../../live/api';

const TRACK_PALETTE = [
  '#0ea5e9',
  '#22c55e',
  '#f59e0b',
  '#ec4899',
  '#8b5cf6',
  '#14b8a6',
  '#f97316',
  '#3b82f6',
] as const;

export interface WallTileCanvasProps {
  snapshot: LiveSnapshot | null;
  fresh: boolean;
  showBoxes: boolean;
  showLabels: boolean;
  cameraName: string;
  status: CameraStatus;
  sessionState?: string | null;
  socketReconnecting?: boolean;
  socketExhausted?: boolean;
  lastError?: string | null;
}

interface PlaceholderInfo {
  tone: 'neutral' | 'info' | 'warning' | 'critical';
  title: string;
  detail: string;
}

function describeLifecyclePlaceholder(
  status: CameraStatus,
  sessionState: string | null | undefined,
  socketReconnecting: boolean | undefined,
  socketExhausted: boolean | undefined,
  lastError: string | null | undefined,
  hasFrame: boolean,
): PlaceholderInfo {
  if (sessionState === 'stopping') {
    return {
      tone: 'warning',
      title: 'Stopping stream',
      detail: 'Finalizing active session; overlays withheld.',
    };
  }
  if (status === 'disabled') {
    return {
      tone: 'neutral',
      title: 'Camera disabled',
      detail: 'Enable this camera in Camera Management before starting monitoring.',
    };
  }
  if (status === 'failed' || sessionState === 'failed') {
    return {
      tone: 'critical',
      title: 'Stream failed',
      detail: lastError ? `${lastError} — overlays withheld.` : 'Session failed; overlays withheld.',
    };
  }
  if (status === 'paused' || sessionState === 'paused') {
    return {
      tone: 'warning',
      title: 'Stream paused',
      detail: 'Inference paused; overlays withheld until resumed.',
    };
  }
  if (socketExhausted) {
    return {
      tone: 'critical',
      title: 'Stream disconnected',
      detail: 'Reconnect limit reached; overlays withheld. Retry stream to resume.',
    };
  }
  if (socketReconnecting || status === 'reconnecting' || sessionState === 'reconnecting') {
    return {
      tone: 'info',
      title: 'Reconnecting stream',
      detail: 'Restoring WebSocket feed; overlays withheld.',
    };
  }
  if (status === 'connecting' || sessionState === 'connecting') {
    return {
      tone: 'info',
      title: 'Connecting to stream',
      detail: 'Awaiting first analyzed observation frame.',
    };
  }
  if (status === 'registered') {
    return {
      tone: 'neutral',
      title: 'Registered · awaiting first stream',
      detail: 'Start monitoring when a concurrent slot is available.',
    };
  }
  if (status === 'unmonitored' || sessionState === 'stopped' || sessionState === 'completed') {
    return {
      tone: 'neutral',
      title: 'Unmonitored',
      detail: 'Stream stopped; no live detections active.',
    };
  }
  return {
    tone: 'warning',
    title: hasFrame ? 'Stale frame · overlays withheld' : 'Stale stream · overlays withheld',
    detail: 'No fresh frame within stale threshold; bounding boxes and counts are withheld.',
  };
}

export function WallTileCanvas({
  snapshot,
  fresh,
  showBoxes,
  showLabels,
  cameraName,
  status,
  sessionState,
  socketReconnecting,
  socketExhausted,
  lastError,
}: WallTileCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageCacheRef = useRef<{ jpeg: string; image: HTMLImageElement } | null>(null);
  const lastSessionIdRef = useRef<string | null>(snapshot?.id ?? null);
  const [resizeTick, setResizeTick] = useState(0);

  const jpeg = snapshot?.observation?.jpeg;
  const hasFrame = Boolean(jpeg);

  useEffect(() => {
    const node = canvasRef.current;
    if (!node || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      setResizeTick(t => t + 1);
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const node = canvasRef.current;
    if (!node) return;
    let context: CanvasRenderingContext2D | null = null;
    try {
      context = node.getContext('2d');
    } catch {
      return;
    }
    if (!context) return;

    const currentSessionId = snapshot?.id ?? null;
    const sessionChanged = lastSessionIdRef.current !== currentSessionId;
    lastSessionIdRef.current = currentSessionId;

    if (!jpeg) {
      imageCacheRef.current = null;
      context.clearRect(0, 0, node.width, node.height);
      return;
    }

    let cancelled = false;
    let rafId = 0;

    const cached = imageCacheRef.current?.jpeg === jpeg ? imageCacheRef.current.image : null;
    if (!cached) {
      imageCacheRef.current = null;
      if (sessionChanged) {
        context.clearRect(0, 0, node.width, node.height);
      }
    }
    const image = cached ?? new Image();

    const paint = () => {
      rafId = window.requestAnimationFrame(() => {
        if (cancelled) return;
        const obs = snapshot?.observation;
        const frameW = snapshot?.metadata?.width || image.naturalWidth || 640;
        const frameH = snapshot?.metadata?.height || image.naturalHeight || 360;
        const cw = node.clientWidth || frameW;
        const ch = node.clientHeight || frameH;
        if (node.width !== cw) node.width = cw;
        if (node.height !== ch) node.height = ch;

        context.fillStyle = '#080c17';
        context.fillRect(0, 0, cw, ch);

        const iw = image.naturalWidth || frameW;
        const ih = image.naturalHeight || frameH;
        const scale = Math.min(cw / Math.max(1, iw), ch / Math.max(1, ih));
        const dw = iw * scale;
        const dh = ih * scale;
        const dx = (cw - dw) / 2;
        const dy = (ch - dh) / 2;

        if (image.complete && image.naturalWidth > 0) {
          context.drawImage(image, dx, dy, dw, dh);
        }

        // Scientific safeguard: draw pedestrian boxes ONLY when frame is verified fresh.
        if (fresh && showBoxes && obs?.tracks?.length) {
          context.save();
          context.lineWidth = 1.5;
          context.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
          for (const box of obs.tracks) {
            const color = TRACK_PALETTE[Math.abs(box.track_id) % TRACK_PALETTE.length];
            const bx = dx + (box.x / frameW) * dw;
            const by = dy + (box.y / frameH) * dh;
            const bw = (box.w / frameW) * dw;
            const bh = (box.h / frameH) * dh;

            context.strokeStyle = color;
            context.strokeRect(bx, by, bw, bh);

            if (showLabels) {
              const label = `#${box.track_id}`;
              const labelWidth = context.measureText(label).width + 8;
              const pillY = Math.max(0, by - 15);
              context.fillStyle = 'rgba(8, 12, 23, 0.82)';
              context.fillRect(bx, pillY, labelWidth, 14);
              context.fillStyle = color;
              context.fillText(label, bx + 4, pillY + 10.5);
            }
          }
          context.restore();
        }
      });
    };

    if (cached) {
      paint();
    } else {
      image.onload = () => {
        if (cancelled) return;
        imageCacheRef.current = { jpeg, image };
        paint();
      };
      image.src = `data:image/jpeg;base64,${jpeg}`;
      if (image.complete && image.naturalWidth > 0) {
        imageCacheRef.current = { jpeg, image };
        paint();
      }
    }

    return () => {
      cancelled = true;
      window.cancelAnimationFrame(rafId);
    };
  }, [jpeg, snapshot, fresh, showBoxes, showLabels, resizeTick]);

  const showOverlayNotice = !hasFrame || !fresh;
  const placeholder = showOverlayNotice
    ? describeLifecyclePlaceholder(
        status,
        sessionState,
        socketReconnecting,
        socketExhausted,
        lastError,
        hasFrame,
      )
    : null;

  return (
    <div className="wall-tile-stage">
      <canvas
        ref={canvasRef}
        className="wall-tile-canvas"
        aria-label={`${cameraName} live frame canvas`}
      />
      {!hasFrame && placeholder && (
        <div
          className={`wall-tile-placeholder tone-${placeholder.tone}`}
          role="status"
          aria-live="polite"
        >
          <strong>{placeholder.title}</strong>
          <span>{placeholder.detail}</span>
        </div>
      )}
      {hasFrame && !fresh && placeholder && (
        <div
          className={`wall-tile-stale-banner tone-${placeholder.tone}`}
          role="status"
          aria-live="polite"
        >
          <strong>{placeholder.title}</strong>
          <span>{placeholder.detail}</span>
        </div>
      )}
    </div>
  );
}
