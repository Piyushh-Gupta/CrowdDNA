import { useEffect, useRef, type RefObject } from 'react';
import { buildUrl } from '../../api/client';
import { requestInterceptor, responseInterceptor } from '../../api/interceptors';
import type { Artifact } from './operationalArchive';
import type { Track } from './operations';

export interface SpatialFrame {
  media_us: number;
  sequence: number;
  analysis_seconds: number;
  count: number | null;
  observation: {
    ordinal: number;
    epoch: number;
    seconds: number;
    sample_step: number;
    valid: boolean;
    tracks: { track_id: number; point: { u: number; v: number } }[];
  };
  boxes: Track[];
}

export type ImageAnchor = { u: number; v: number };
export type GroundControl = { x_m: number; y_m: number };
export interface SpatialScene {
  schema_version: 1;
  artifact_id: string;
  artifact_kind: Artifact['kind'];
  image_size: { width: number; height: number };
  plane: { mode: 'schematic' } | {
    mode: 'ground_plane';
    calibration_revision: string;
    image_size: { width: number; height: number };
    image_controls: ImageAnchor[];
    ground_controls: GroundControl[];
  };
}

export interface SpatialWindow {
  scene: SpatialScene;
  start_us: number;
  end_us: number;
  frames: SpatialFrame[];
}

type LoadWindow = (start: number, signal: AbortSignal) => Promise<SpatialWindow>;
export type SpatialSelection = readonly [SpatialFrame, SpatialScene, SpatialFrame?];
const timestampToleranceUs = 2;

export async function loadSpatialWindow({ kind, id }: Artifact, start: number, signal: AbortSignal) {
  const response = await fetch(
    buildUrl(`/api/operations/${kind}/${encodeURIComponent(id)}/spatial?start_us=${start}`),
    requestInterceptor({ method: 'GET', signal }),
  );
  signal.throwIfAborted();
  const result = await responseInterceptor<SpatialWindow>(response);
  if (result.scene.schema_version !== 1 || result.scene.artifact_id !== id || result.scene.artifact_kind !== kind) {
    throw new Error('Spatial window does not belong to this playback.');
  }
  return result;
}

/** Resolve only exact presentation timestamps with one request and at most two cached windows. */
export class SpatialPlayback {
  private windows: SpatialWindow[] = [];
  private request?: AbortController;
  private failed?: number;
  private load: LoadWindow;
  private onReady: () => void;

  constructor(load: LoadWindow, onReady: () => void) {
    this.load = load;
    this.onReady = onReady;
  }

  seek() {
    const request = this.request;
    this.request = undefined;
    request?.abort();
    this.windows = [];
    this.failed = undefined;
  }

  frameAt(mediaUs: number): SpatialSelection | null {
    if (!Number.isSafeInteger(mediaUs) || mediaUs < 0) return null;
    const start = Math.max(0, mediaUs - timestampToleranceUs);
    for (const window of this.windows) {
      const index = window.frames.findIndex(item => Math.abs(item.media_us - mediaUs) <= timestampToleranceUs);
      if (index >= 0) {
        const frame = window.frames[index];
        return frame.observation.valid ? [frame, window.scene, window.frames[index + 1]] : null;
      }
      if (window.start_us <= start && mediaUs + timestampToleranceUs < window.end_us) return null;
    }
    if (this.request || this.failed === Math.floor(mediaUs / 1_000_000)) return null;
    const request = new AbortController();
    this.request = request;
    void this.load(start, request.signal).then(result => {
      if (this.request !== request) return;
      this.request = undefined;
      if (result.start_us !== start || result.end_us <= mediaUs) {
        this.failed = Math.floor(mediaUs / 1_000_000);
        return;
      }
      this.windows = [...this.windows.slice(-1), result];
      this.onReady();
    }).catch(() => {
      if (this.request !== request) return;
      this.request = undefined;
      this.failed = Math.floor(mediaUs / 1_000_000);
    });
    return null;
  }
}

/** Bind the same seek-safe controller to uploaded footage and archived live video. */
export function useSpatialPlayback(
  ref: RefObject<HTMLVideoElement | null>,
  artifact: Artifact | undefined,
  publish: (selection: SpatialSelection | null, media: HTMLVideoElement, generation: number) => void,
) {
  const current = useRef(publish);
  current.current = publish;
  const kind = artifact?.kind;
  const id = artifact?.id;
  useEffect(() => {
    const media = ref.current;
    if (!media || !kind || !id || !media.requestVideoFrameCallback) return;
    let callback = 0;
    let generation = 0;
    let last: number | undefined;
    let presented: SpatialFrame | null = null;
    let disposed = false;
    const paint = (mediaUs: number) => {
      const selected = controller.frameAt(mediaUs);
      const row = selected?.[0] ?? null;
      if (row === presented) return;
      presented = row;
      if (row) {
        media.dataset.spatialOrdinal = String(row.observation.ordinal);
        media.dataset.spatialEpoch = String(row.observation.epoch);
        media.dataset.spatialMediaUs = String(row.media_us);
      } else {
        delete media.dataset.spatialOrdinal;
        delete media.dataset.spatialEpoch;
        delete media.dataset.spatialMediaUs;
      }
      current.current(selected, media, generation);
    };
    const controller = new SpatialPlayback((start, signal) => loadSpatialWindow({ kind, id }, start, signal), () => {
      if (!disposed && media.paused && !media.seeking && last !== undefined) paint(last);
    });
    const schedule = () => {
      const expected = generation;
      callback = media.requestVideoFrameCallback((_, info) => {
        if (disposed || expected !== generation) return;
        last = Math.round(info.mediaTime * 1_000_000);
        if (!media.seeking) paint(last);
        schedule();
      });
    };
    const reset = () => {
      generation++;
      last = undefined;
      controller.seek();
      media.cancelVideoFrameCallback(callback);
      presented = null;
      delete media.dataset.spatialOrdinal;
      delete media.dataset.spatialEpoch;
      delete media.dataset.spatialMediaUs;
      current.current(null, media, generation);
      schedule();
    };
    const seeked = () => {
      if (last !== undefined) paint(last);
    };
    media.addEventListener('seeking', reset);
    media.addEventListener('emptied', reset);
    media.addEventListener('seeked', seeked);
    schedule();
    return () => {
      disposed = true;
      controller.seek();
      media.cancelVideoFrameCallback(callback);
      media.removeEventListener('seeking', reset);
      media.removeEventListener('emptied', reset);
      media.removeEventListener('seeked', seeked);
    };
  }, [kind, id, ref]);
}
