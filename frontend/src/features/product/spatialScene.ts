import type { LiveSnapshot, Measurement } from '../live/api';
import type { DecodedSpatialFrame, ImageAnchor, SpatialFrame, SpatialScene, SpatialSelection } from './spatialPlayback';

export const MARKER_LIMIT = 1000;
export const TRAIL_LIMIT = 20;
export type GroundPosition = [x: number, y: 0, z: number];
type Pair = [number, number];

function sides(hull: Pair[], [x, y]: Pair) {
  return hull.map(([u, v], i) => {
    const [a, b] = hull[(i + 1) % hull.length];
    return (a - u) * (y - v) - (b - v) * (x - u);
  });
}

function convex(hull: Pair[]) {
  if (hull.length !== 4 || hull.some(p => p.some(x => !Number.isFinite(x)))) return false;
  const turns = hull.map((p, i) => sides(hull, p)[(i + 1) % 4]);
  return turns.every(x => x > 0) || turns.every(x => x < 0);
}

function coefficients(image: Pair[], world: Pair[]): number[] | null {
  // Four correspondences give eight linear equations after fixing H[2, 2].
  const equations = image.flatMap(([u, v], i) => {
    const [x, y] = world[i];
    return [[u, v, 1, 0, 0, 0, -u * x, -v * x, x], [0, 0, 0, u, v, 1, -u * y, -v * y, y]];
  });
  for (let col = 0; col < 8; col++) {
    let pivot = col;
    for (let i = col + 1; i < 8; i++) {
      if (Math.abs(equations[i][col]) > Math.abs(equations[pivot][col])) pivot = i;
    }
    [equations[col], equations[pivot]] = [equations[pivot], equations[col]];
    const denominator = equations[col][col];
    if (!Number.isFinite(denominator) || Math.abs(denominator) < 1e-12) return null;
    equations[col] = equations[col].map(x => x / denominator);
    for (let i = 0; i < 8; i++) {
      if (i === col) continue;
      const scale = equations[i][col];
      equations[i] = equations[i].map((x, j) => x - scale * equations[col][j]);
    }
  }
  return equations.map(row => row[8]);
}

export interface SpatialPlane {
  key: string;
  label: string;
  outline: GroundPosition[];
  project: (point: ImageAnchor) => GroundPosition | null;
}

/** Convert trusted scene DTO controls and keep projection inside their footprint. */
export function makeSpatialPlane(scene: SpatialScene): SpatialPlane | null {
  const { plane } = scene;
  const normalized = ({ u, v }: ImageAnchor) => u >= 0 && u <= 1 && v >= 0 && v <= 1;
  if (plane.mode === 'schematic') return {
    key: 'schematic',
    label: 'Schematic · image coordinates',
    outline: [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
    project: p => normalized(p) ? [p.u, 0, p.v] : null,
  };
  if (!plane.calibration_revision || plane.image_size.width !== scene.image_size.width
      || plane.image_size.height !== scene.image_size.height) return null;
  const image = plane.image_controls.map(({ u, v }): Pair => [u, v]);
  const ground = plane.ground_controls.map(({ x_m, y_m }): Pair => [x_m, y_m]);
  if (!plane.image_controls.every(normalized) || !convex(image) || !convex(ground)) return null;
  const [x0, y0] = ground[0];
  const u0 = image.reduce((sum, [u]) => sum + u, 0) / 4;
  const v0 = image.reduce((sum, [, v]) => sum + v, 0) / 4;
  const scale = Math.max(...ground.map(([x, y]) => Math.hypot(x - x0, y - y0)));
  if (!Number.isFinite(scale) || scale <= 0) return null;
  const h = coefficients(image.map(([u, v]) => [u - u0, v - v0]),
    ground.map(([x, y]) => [(x - x0) / scale, (y - y0) / scale]));
  if (!h) return null;
  const w = ([u, v]: Pair) => h[6] * (u - u0) + h[7] * (v - v0) + 1;
  const denominators = image.map(w);
  if (!denominators.every(d => d > 1e-10) && !denominators.every(d => d < -1e-10)) return null;
  return {
    key: plane.calibration_revision,
    label: 'Calibrated ground plane · metres',
    outline: ground.map(([x, y]) => [x, 0, -y]),
    project: ({ u, v }) => {
      if (!normalized({ u, v })) return null;
      const edges = sides(image, [u, v]);
      if (Math.min(...edges) < 0 && Math.max(...edges) > 0) return null;
      const x = x0 + scale * (h[0] * (u - u0) + h[1] * (v - v0) + h[2]) / w([u, v]);
      const y = y0 + scale * (h[3] * (u - u0) + h[4] * (v - v0) + h[5]) / w([u, v]);
      return Number.isFinite(x) && Number.isFinite(y) ? [x, 0, -y] : null;
    },
  };
}

export interface SpatialViewFrame {
  selection: SpatialSelection | null;
  generation: number;
  history: SpatialFrame[];
  historyScene?: SpatialScene;
  motion?: readonly [SpatialFrame, SpatialFrame];
  status?: 'exact' | 'between' | 'missing' | 'loading';
  decodedMediaUs?: number;
  lastObserved?: SpatialFrame;
  presentedAt: number;
  liveStatus?: 'fresh' | 'stale' | 'paused' | 'reconnecting' | 'missing';
  liveClock?: 'session_receipt' | 'session_source_aligned';
  livePresentedAt?: number;
  liveWindowMs?: number;
}

export function consecutiveSpatialRows(first: SpatialFrame, next: SpatialFrame | undefined, maxGap: number): next is SpatialFrame {
  if (!next) return false;
  const a = first.observation;
  const b = next.observation;
  return a.valid && b.valid && a.epoch === b.epoch && a.sample_step > 0 && a.sample_step === b.sample_step
    && a.ordinal + a.sample_step === b.ordinal && b.seconds > a.seconds && b.seconds - a.seconds <= maxGap
    && next.media_us > first.media_us && (next.media_us - first.media_us) / 1_000_000 <= maxGap;
}

/** Maintain a bounded trail window only where consecutive observed ordinals prove continuity. */
export function advanceSpatialView(
  previous: SpatialViewFrame | null, selection: SpatialSelection | null,
  generation: number, maxGap: number, presentedAt: number, collect = true, decoded?: DecodedSpatialFrame,
): SpatialViewFrame {
  const prior = previous?.generation === generation ? previous : null;
  const interval = decoded?.interval;
  if (!selection && interval && consecutiveSpatialRows(interval[0], interval[2], maxGap)) {
    const [first, scene, next] = interval;
    const observed = advanceSpatialView(prior, [first, scene, next], generation, maxGap, presentedAt, collect);
    return { ...observed, selection: null, status: 'between', decodedMediaUs: decoded.mediaUs };
  }
  if (!selection) return { selection, generation, presentedAt,
    status: decoded?.waiting ? 'loading' : 'missing',
    history: prior?.history ?? [],
    motion: !decoded && collect ? prior?.motion : undefined,
    lastObserved: prior?.lastObserved,
    historyScene: previous?.historyScene };
  const [frame, scene, next] = selection;
  const last = previous?.history.at(-1);
  const priorScene = previous?.historyScene;
  const carry = collect && prior && priorScene === scene && last
    && (last === frame || consecutiveSpatialRows(last, frame, maxGap));
  return { selection, generation, presentedAt, historyScene: scene, status: 'exact', lastObserved: frame,
    decodedMediaUs: frame.media_us,
    motion: consecutiveSpatialRows(frame, next, maxGap) ? [frame, next] : undefined,
    history: carry && last === frame ? prior.history : [...(carry ? prior.history.slice(1 - TRAIL_LIMIT) : []), frame] };
}

/** Return only consecutive projected observations for the selected track. */
export function trackChords(history: SpatialFrame[], id: number | null, plane: SpatialPlane): Float32Array {
  const vertices: number[] = [];
  let previous: GroundPosition | null = null;
  for (const row of history) {
    const anchor = row.observation.tracks.find(track => track.track_id === id)?.point;
    const current = anchor ? plane.project(anchor) : null;
    if (current && previous) vertices.push(...previous, ...current);
    previous = current;
  }
  return new Float32Array(vertices);
}

function clampUnit(value: number): number {
  return Math.max(0, Math.min(1, value));
}

/** Build a schema-valid SpatialScene from live session metadata without inventing calibration. */
export function buildLiveSpatialScene(snapshot: LiveSnapshot): SpatialScene | null {
  const width = snapshot.metadata.width ?? 0;
  const height = snapshot.metadata.height ?? 0;
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return null;
  }
  const clock = snapshot.metadata.timestamp_origin === 'nominal_file_grid'
    ? 'session_source_aligned'
    : 'session_receipt';
  return {
    schema_version: 1,
    artifact_kind: 'live',
    artifact_id: snapshot.id,
    image_size: { width, height },
    clock,
    plane: snapshot.metadata.plane ?? { mode: 'schematic' },
  };
}

function toLiveSpatialFrame(snapshot: LiveSnapshot, frame: Measurement): SpatialFrame {
  const width = snapshot.metadata.width ?? 1;
  const height = snapshot.metadata.height ?? 1;
  const sampleStep = Math.max(1, snapshot.metrics.effective_interval ?? snapshot.config.interval ?? 1);
  const seen = new Set<number>();
  const tracks: { track_id: number; point: ImageAnchor }[] = [];
  for (const item of frame.tracks) {
    if (item.track_id <= 0 || seen.has(item.track_id)) continue;
    if (typeof item.conf === 'number' && item.conf <= 0) continue;
    seen.add(item.track_id);
    tracks.push({
      track_id: item.track_id,
      point: {
        u: clampUnit((item.x + item.w / 2) / width),
        v: clampUnit((item.y + item.h) / height),
      },
    });
  }
  const ordinal = frame.source_frame_index ?? frame.observation;
  return {
    media_us: Math.round(frame.timestamp_s * 1_000_000),
    sequence: frame.observation,
    analysis_seconds: frame.timestamp_s,
    count: frame.estimated_count,
    boxes: frame.fresh ? frame.tracks : [],
    observation: {
      ordinal,
      epoch: frame.epoch ?? 0,
      seconds: frame.timestamp_s,
      sample_step: sampleStep,
      valid: frame.valid ?? frame.estimated_count !== null,
      tracks,
    },
  };
}

/** Advance live spatial presentation safely across fresh ticks, stale pauses, gaps, and epoch resets. */
export function advanceLiveSpatialView(
  previous: SpatialViewFrame | null,
  snapshot: LiveSnapshot,
  frame: Measurement | null,
  fresh: boolean,
  presentedAt: number,
): SpatialViewFrame {
  const scene = buildLiveSpatialScene(snapshot);
  const liveClock: 'session_receipt' | 'session_source_aligned' = snapshot.metadata.timestamp_origin === 'nominal_file_grid'
    ? 'session_source_aligned'
    : 'session_receipt';
  const reconnecting = snapshot.state === 'reconnecting' || snapshot.state === 'connecting';
  const paused = snapshot.state === 'paused';
  const liveStatus: SpatialViewFrame['liveStatus'] = reconnecting
    ? 'reconnecting'
    : paused
      ? 'paused'
      : !fresh
        ? 'stale'
        : !frame || frame.valid === false || !scene
          ? 'missing'
          : 'fresh';

  if (liveStatus !== 'fresh' || !scene || !frame) {
    const resetHistory = reconnecting || paused || !scene;
    return {
      selection: null,
      generation: (previous?.generation ?? 0) + (resetHistory ? 1 : 0),
      history: resetHistory ? [] : (previous?.history ?? []),
      historyScene: resetHistory ? (scene ?? undefined) : (previous?.historyScene ?? scene ?? undefined),
      motion: undefined,
      status: 'missing',
      decodedMediaUs: previous?.decodedMediaUs,
      lastObserved: resetHistory ? undefined : previous?.lastObserved,
      presentedAt,
      liveStatus,
      liveClock,
    };
  }

  const curr = toLiveSpatialFrame(snapshot, frame);
  const sameSession = previous?.historyScene?.artifact_id === scene.artifact_id
    && previous.historyScene.plane.mode === scene.plane.mode;
  const prev = sameSession ? previous?.lastObserved : undefined;

  if (
    previous
    && prev
    && prev.observation.epoch === curr.observation.epoch
    && prev.observation.ordinal === curr.observation.ordinal
    && prev.observation.seconds === curr.observation.seconds
  ) {
    return {
      ...previous,
      liveStatus: 'fresh',
      liveClock,
    };
  }

  const fps = snapshot.metadata.source_fps && snapshot.metadata.source_fps > 0
    ? snapshot.metadata.source_fps
    : 25;
  const maxGap = 1.75 * curr.observation.sample_step / fps;
  const ordinalStepOk = frame.source_frame_index !== undefined
    ? (prev !== undefined
      && curr.observation.sample_step === prev.observation.sample_step
      && curr.observation.ordinal - prev.observation.ordinal === curr.observation.sample_step)
    : (prev !== undefined && curr.observation.ordinal === prev.observation.ordinal + 1);
  const continuous = Boolean(
    prev
    && prev.observation.valid
    && curr.observation.valid
    && prev.observation.epoch === curr.observation.epoch
    && ordinalStepOk
    && curr.observation.seconds > prev.observation.seconds
    && curr.observation.seconds - prev.observation.seconds <= maxGap,
  );

  const historyBase = continuous && previous ? previous.history : [];
  const motion: readonly [SpatialFrame, SpatialFrame] | undefined = continuous && prev ? [prev, curr] : undefined;
  const elapsedMs = prev ? (curr.observation.seconds - prev.observation.seconds) * 850 : 120;
  const liveWindowMs = motion ? Math.min(200, Math.max(60, elapsedMs)) : undefined;

  return {
    selection: [curr, scene, undefined],
    generation: previous?.generation ?? 0,
    history: [...historyBase.slice(1 - TRAIL_LIMIT), curr],
    historyScene: scene,
    motion,
    status: 'exact',
    decodedMediaUs: curr.media_us,
    lastObserved: curr,
    presentedAt,
    liveStatus: 'fresh',
    liveClock,
    livePresentedAt: motion ? presentedAt : undefined,
    liveWindowMs,
  };
}
