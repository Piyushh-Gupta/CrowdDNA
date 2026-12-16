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
    geometry_revision?: number | null;
    gate_revision?: number | null;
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
  clock?: 'media_pts' | 'nominal_cfr' | 'session_receipt' | 'session_source_aligned';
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
export type SpatialInterval = readonly [SpatialFrame, SpatialScene, SpatialFrame];
export type DecodedSpatialFrame = { mediaUs: number; interval: SpatialInterval | null; waiting: boolean };
export const timestampToleranceUs = 2;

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
  private scene?: SpatialScene;
  private load: LoadWindow;
  private onReady: () => void;
  private lookBehindUs: number;

  constructor(load: LoadWindow, onReady: () => void, lookBehindUs = 0) {
    this.load = load;
    this.onReady = onReady;
    this.lookBehindUs = lookBehindUs;
  }

  seek() {
    const request = this.request;
    this.request = undefined;
    request?.abort();
    this.windows = [];
    this.failed = undefined;
    this.scene = undefined;
  }

  frameAt(mediaUs: number): SpatialSelection | null {
    if (!Number.isSafeInteger(mediaUs) || mediaUs < 0) return null;
    const start = Math.max(0, mediaUs - timestampToleranceUs);
    for (const window of this.windows) {
      const index = window.frames.findIndex(item => Math.abs(item.media_us - mediaUs) <= timestampToleranceUs);
      if (this.lookBehindUs && window.start_us <= start && mediaUs < window.end_us
          && window.end_us - mediaUs <= 250_000
          && !this.windows.some(page => page.start_us === window.end_us)) {
        this.fetchWindow(window.end_us, window.end_us);
      }
      if (index >= 0) {
        const frame = window.frames[index];
        const next = window.frames[index + 1]
          ?? this.windows.find(page => page.start_us === window.end_us)?.frames[0];
        return frame.observation.valid ? [frame, window.scene, next] : null;
      }
      if (window.start_us <= start && mediaUs + timestampToleranceUs < window.end_us) return null;
    }
    this.fetchWindow(Math.max(0, start - this.lookBehindUs), mediaUs);
    return null;
  }

  intervalAt(mediaUs: number): SpatialInterval | null {
    let before: SpatialFrame | undefined;
    let after: SpatialFrame | undefined;
    for (const page of this.windows) for (const row of page.frames) {
      if (row.media_us < mediaUs - timestampToleranceUs && (!before || before.media_us < row.media_us)) before = row;
      if (row.media_us >= mediaUs - timestampToleranceUs && (!after || after.media_us > row.media_us)) after = row;
    }
    return before && after && this.scene && after.media_us > mediaUs + timestampToleranceUs
      ? [before, this.scene, after] : null;
  }

  get waiting() { return Boolean(this.request); }

  private fetchWindow(start: number, mediaUs: number) {
    if (this.request || this.failed === Math.floor(mediaUs / 1_000_000)) return;
    const request = new AbortController();
    this.request = request;
    void this.load(start, request.signal).then(result => {
      if (this.request !== request) return;
      this.request = undefined;
      if (result.start_us !== start || result.end_us <= mediaUs) {
        this.failed = Math.floor(mediaUs / 1_000_000);
        this.onReady();
        return;
      }
      // Reuse the scene only when every part of the provenance agrees.
      if (JSON.stringify(this.scene) === JSON.stringify(result.scene) && this.scene) result.scene = this.scene;
      else {
        this.windows = [];
        this.scene = result.scene;
      }
      this.windows = [...this.windows.slice(-1), result];
      this.onReady();
    }).catch(() => {
      if (this.request !== request) return;
      this.request = undefined;
      this.failed = Math.floor(mediaUs / 1_000_000);
      this.onReady();
    });
  }
}

/** Bind the same seek-safe controller to uploaded footage and archived live video. */
export function useSpatialPlayback(
  ref: RefObject<HTMLVideoElement | null>,
  artifact: Artifact | undefined,
  publish: (selection: SpatialSelection | null, media: HTMLVideoElement, generation: number,
    decoded?: DecodedSpatialFrame) => void,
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
    let confirmed: number | undefined;
    let presented: SpatialFrame | null = null;
    let shownInterval: SpatialInterval | null = null;
    let presentedUs: number | undefined;
    let lookahead: SpatialFrame | undefined;
    let wasWaiting = false;
    let disposed = false;
    const paint = (mediaUs: number) => {
      const selected = controller.frameAt(mediaUs);
      const row = selected?.[0] ?? null;
      const interval = row ? null : controller.intervalAt(mediaUs);
      const waiting = !row && !interval && controller.waiting;
      if (row === presented && selected?.[2] === lookahead && interval?.[0] === shownInterval?.[0]
          && interval?.[2] === shownInterval?.[2] && (!interval || mediaUs === presentedUs) && waiting === wasWaiting) return;
      presented = row;
      shownInterval = interval;
      presentedUs = mediaUs;
      lookahead = selected?.[2];
      wasWaiting = waiting;
      if (row) {
        media.dataset.spatialOrdinal = String(row.observation.ordinal);
        media.dataset.spatialEpoch = String(row.observation.epoch);
        media.dataset.spatialMediaUs = String(row.media_us);
      } else {
        delete media.dataset.spatialOrdinal;
        delete media.dataset.spatialEpoch;
        delete media.dataset.spatialMediaUs;
      }
      current.current(selected, media, generation, { mediaUs, interval, waiting });
    };
    const controller = new SpatialPlayback((start, signal) => loadSpatialWindow({ kind, id }, start, signal), () => {
      if (!disposed && !media.seeking && last !== undefined) paint(last);
    }, 250_000);
    const schedule = () => {
      const expected = generation;
      callback = media.requestVideoFrameCallback((_, info) => {
        if (disposed || expected !== generation) return;
        last = Math.round(info.mediaTime * 1_000_000);
        if (!media.seeking) {
          confirmed = last;
          paint(last);
        }
        schedule();
      });
    };
    const reset = (event: Event) => {
      generation++;
      last = undefined;
      const requested = Math.round(media.currentTime * 1_000_000);
      if (event.type === 'emptied' || confirmed === undefined
          || Math.abs(requested - confirmed) > timestampToleranceUs) confirmed = undefined;
      controller.seek();
      media.cancelVideoFrameCallback(callback);
      presented = null;
      shownInterval = null;
      presentedUs = undefined;
      lookahead = undefined;
      wasWaiting = false;
      delete media.dataset.spatialOrdinal;
      delete media.dataset.spatialEpoch;
      delete media.dataset.spatialMediaUs;
      current.current(null, media, generation, { mediaUs: requested, interval: null, waiting: true });
      schedule();
    };
    const seeked = () => {
      // A paused seek to the currently decoded PTS may not generate a second video frame callback.
      if (last === undefined && confirmed !== undefined
          && Math.abs(Math.round(media.currentTime * 1_000_000) - confirmed) <= timestampToleranceUs) {
        last = confirmed;
      }
      if (last !== undefined) {
        confirmed = last;
        paint(last);
      }
    };
    const onLoadedData = () => {
      if (disposed || media.seeking || last !== undefined || media.readyState < 2) return;
      last = Math.round(media.currentTime * 1_000_000);
      confirmed = last;
      paint(last);
    };
    media.addEventListener('seeking', reset);
    media.addEventListener('emptied', reset);
    media.addEventListener('seeked', seeked);
    media.addEventListener('loadeddata', onLoadedData);
    schedule();
    onLoadedData();
    return () => {
      disposed = true;
      controller.seek();
      media.cancelVideoFrameCallback(callback);
      media.removeEventListener('seeking', reset);
      media.removeEventListener('emptied', reset);
      media.removeEventListener('seeked', seeked);
      media.removeEventListener('loadeddata', onLoadedData);
    };
  }, [kind, id, ref]);
}
