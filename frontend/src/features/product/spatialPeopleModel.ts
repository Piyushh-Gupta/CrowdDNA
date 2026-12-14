import { timestampToleranceUs, type SpatialFrame } from './spatialPlayback';
import { MARKER_LIMIT, type GroundPosition, type SpatialPlane, type SpatialViewFrame } from './spatialScene';

export interface PersonAnchor {
  id: number;
  position: GroundPosition;
  next?: GroundPosition;
  previous?: GroundPosition;
}

export function personAnchors(start: SpatialFrame | undefined, next: SpatialFrame | undefined,
  prior: SpatialFrame | undefined, plane: SpatialPlane | null) {
  if (!start || !plane) return [];
  const points = (row?: SpatialFrame) => new Map(row?.observation.tracks.slice(0, MARKER_LIMIT)
    .map(({ track_id, point }) => [track_id, point]));
  const following = points(next);
  const preceding = points(prior);
  return start.observation.tracks.slice(0, MARKER_LIMIT).flatMap(({ track_id: id, point }) => {
    const position = plane.project(point);
    const end = following.get(id), previous = preceding.get(id);
    return position ? [{ id, position, next: end ? plane.project(end) ?? undefined : undefined,
      previous: previous ? plane.project(previous) ?? undefined : undefined }] : [];
  });
}

/** Return the pose progress for the committed decoded frame or bounded live transition, without extrapolation. */
export function presentationProgress(frame: SpatialViewFrame | null, nowMs = performance.now()) {
  if (frame?.liveStatus) {
    if (frame.liveStatus !== 'fresh') return null;
    if (!frame.motion || frame.livePresentedAt === undefined) return 0;
    const spanMs = Math.max(1, frame.liveWindowMs ?? 120);
    return Math.max(0, Math.min(1, (nowMs - frame.livePresentedAt) / spanMs));
  }
  if (frame?.selection) return 0;
  const span = frame?.motion;
  const us = frame?.decodedMediaUs;
  if (frame?.status !== 'between' || !span || us === undefined || !Number.isFinite(us)
      || us <= span[0].media_us + timestampToleranceUs || us >= span[1].media_us - timestampToleranceUs) {
    return null;
  }
  return (us - span[0].media_us) / (span[1].media_us - span[0].media_us);
}

export function personPose({ position, next }: PersonAnchor, progress: number) {
  const [x, , z] = position;
  const between = progress > 0;
  if (!between || !next) return { x, z, dx: 0, dz: 0, animated: false, snapshot: between };
  const dx = next[0] - x, dz = next[2] - z;
  return { x: x + dx * progress, z: z + dz * progress, dx, dz, animated: true, snapshot: false };
}

/** Interpolate live pedestrians smoothly from prior observation to current arrival without extrapolating past 1. */
export function liveArrivalPose({ position, previous }: PersonAnchor, progress: number) {
  const [x, , z] = position;
  if (!previous || progress >= 1) {
    const dx = previous ? x - previous[0] : 0;
    const dz = previous ? z - previous[2] : 0;
    return { x, z, dx, dz, animated: false, snapshot: false };
  }
  const clamped = Math.max(0, Math.min(1, progress));
  const dx = x - previous[0];
  const dz = z - previous[2];
  return {
    x: previous[0] + dx * clamped,
    z: previous[2] + dz * clamped,
    dx,
    dz,
    animated: true,
    snapshot: false,
  };
}
