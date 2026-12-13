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

/** Return the pose progress for the committed decoded frame, with no extrapolation. */
export function presentationProgress(frame: SpatialViewFrame | null) {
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
