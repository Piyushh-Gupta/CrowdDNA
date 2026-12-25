export type Point = readonly [x: number, y: number];
export type Shape =
  | { id: string; name: string; kind: 'line'; points: readonly [Point, Point] }
  | { id: string; name: string; kind: 'zone'; points: readonly Point[]; capacity: number; restricted: boolean };
export interface Track { track_id: number; x: number; y: number; w: number; h: number }
const EDGE_BAND = 0.008;
const cross = (a: Point, b: Point, p: Point) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
const clamp = (value: number) => Math.max(0, Math.min(1, value));
export const foot = (track: Track, width: number, height: number): Point =>
  [clamp((track.x + track.w / 2) / width), clamp((track.y + track.h) / height)];

export function footagePoint(
  bounds: Pick<DOMRect, 'left' | 'top' | 'width' | 'height'>, clientX: number, clientY: number,
): Point | null {
  if (bounds.width <= 0 || bounds.height <= 0) return null;
  const x = (clientX - bounds.left) / bounds.width;
  const y = (clientY - bounds.top) / bounds.height;
  return x >= 0 && x <= 1 && y >= 0 && y <= 1 ? [x, y] : null;
}

export function validCountingLine(points: readonly Point[]): points is readonly [Point, Point] {
  return points.length === 2 &&
    Math.hypot(points[0][0] - points[1][0], points[0][1] - points[1][1]) >= 2 * EDGE_BAND;
}

export function validPolygon(points: readonly Point[]) {
  if (points.length < 3) return false;
  let area = 0;
  for (let i = 0; i < points.length; i++) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    if (Math.hypot(a[0] - b[0], a[1] - b[1]) < EDGE_BAND) return false;
    area += a[0] * b[1] - b[0] * a[1];
    for (let j = i + 2; j < points.length; j++) {
      if (i === 0 && j === points.length - 1) continue;
      const c = points[j];
      const d = points[(j + 1) % points.length];
      const overlaps = [0, 1].every(axis =>
        Math.max(Math.min(a[axis], b[axis]), Math.min(c[axis], d[axis])) <=
        Math.min(Math.max(a[axis], b[axis]), Math.max(c[axis], d[axis])));
      if (overlaps && cross(a, b, c) * cross(a, b, d) <= 0 && cross(c, d, a) * cross(c, d, b) <= 0) return false;
    }
  }
  return Math.abs(area) > 0.0002;
}
