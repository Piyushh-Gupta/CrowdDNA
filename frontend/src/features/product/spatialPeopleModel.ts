import type { SpatialFrame } from './spatialPlayback';
import { MARKER_LIMIT, type GroundPosition, type SpatialPlane, type SpatialViewFrame } from './spatialScene';

export interface PersonAnchor {
  id: number;
  position: GroundPosition;
  next?: GroundPosition;
  previous?: GroundPosition;
}

export function personAnchors(frame: SpatialViewFrame | null, plane: SpatialPlane | null) {
  const start = frame?.selection?.[0] ?? frame?.motion?.[0];
  if (!start || !plane) return [];
  const next = frame?.motion?.[1];
  const prior = frame?.selection ? frame.history.at(-2) : undefined;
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

export function presentationProgress(frame: SpatialViewFrame | null, seconds: number, playing: boolean) {
  const exact = frame?.selection?.[0];
  const span = frame?.motion;
  if (!span) return exact ? 0 : null;
  if (exact && !playing) return 0;
  const us = seconds * 1_000_000;
  if (!Number.isFinite(us) || us < span[0].media_us || us >= span[1].media_us) {
    return exact ? 0 : null;
  }
  return (us - span[0].media_us) / (span[1].media_us - span[0].media_us);
}
