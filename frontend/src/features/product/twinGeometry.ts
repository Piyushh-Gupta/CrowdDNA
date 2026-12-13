export const SURFACES = ['road', 'crossing', 'sidewalk', 'platform', 'floor', 'wall', 'boundary'] as const;
type Surface = typeof SURFACES[number];

export interface SceneArea {
  kind: Surface;
  x: number;
  z: number;
  width: number;
  depth: number;
  angle?: number;
  zone?: string;
}

const crossing: SceneArea[] = [
  { kind: 'road', x: .5, z: .5, width: 1, depth: 1 },
  { kind: 'sidewalk', x: .18, z: .13, width: .36, depth: .26 },
  { kind: 'sidewalk', x: .84, z: .13, width: .32, depth: .26 },
  { kind: 'sidewalk', x: .18, z: .895, width: .36, depth: .21 },
  { kind: 'sidewalk', x: .84, z: .895, width: .32, depth: .21 },
  { kind: 'crossing', x: .51, z: .7, width: .29, depth: .18, angle: -.12, zone: 'South crossing' },
  { kind: 'crossing', x: .51, z: .29, width: .29, depth: .15, angle: .07, zone: 'North crossing' },
  { kind: 'crossing', x: .83, z: .54, width: .32, depth: .135, angle: Math.PI / 2, zone: 'East crossing' },
  { kind: 'crossing', x: .18, z: .51, width: .31, depth: .14, angle: Math.PI / 2, zone: 'West crossing' },
];

const concourse: SceneArea[] = [
  { kind: 'floor', x: .5, z: .5, width: 1, depth: 1 },
  { kind: 'platform', x: .19, z: .59, width: .28, depth: .68, zone: 'West walkway' },
  { kind: 'platform', x: .81, z: .59, width: .28, depth: .68, zone: 'East walkway' },
  { kind: 'floor', x: .5, z: .56, width: .32, depth: .66, zone: 'Central concourse' },
  { kind: 'wall', x: .145, z: .064, width: .29, depth: .032 },
  { kind: 'wall', x: .855, z: .064, width: .29, depth: .032 },
  { kind: 'wall', x: .025, z: .45, width: .023, depth: .77 },
  { kind: 'wall', x: .975, z: .45, width: .023, depth: .77 },
  { kind: 'boundary', x: .5, z: .948, width: .9, depth: .005 },
];

export const SCENE_PRESETS = { crossing, concourse };
export type ScenePreset = keyof typeof SCENE_PRESETS;
export const presetLabels = { crossing: 'Outdoor crossing', concourse: 'Indoor concourse' };

export function readSceneLayout(raw: string): SceneArea[] {
  if (raw.length > 24_000) throw new Error('Scene layout exceeds 24,000 characters.');
  const elements: SceneArea[] = JSON.parse(raw);
  if (!Array.isArray(elements) || elements.length > 32) throw new Error('Use an array with up to 32 scene areas.');
  const names = new Set<string>();
  for (const area of elements) {
    if (!area || !SURFACES.includes(area.kind) || ![area.x, area.z, area.width, area.depth].every(Number.isFinite)
        || area.x < 0 || area.x > 1 || area.z < 0 || area.z > 1
        || area.width <= 0 || area.width > 1 || area.depth <= 0 || area.depth > 1
        || (area.angle !== undefined && (!Number.isFinite(area.angle) || Math.abs(area.angle) > Math.PI))) {
      throw new Error('Each area needs a supported kind, normalized center and size, and an optional rotation in radians.');
    }
    if (area.zone !== undefined) {
      if (typeof area.zone !== 'string' || !area.zone.trim() || area.zone.length > 48 || names.has(area.zone)) {
        throw new Error('Use unique zone names of 1–48 characters.');
      }
      names.add(area.zone);
    }
  }
  return elements;
}

export function insideSceneArea(area: SceneArea, u: number, v: number) {
  const cos = Math.cos(area.angle ?? 0);
  const sin = Math.sin(area.angle ?? 0);
  const x = u - area.x, z = v - area.z;
  return Math.abs(x * cos - z * sin) <= area.width / 2 && Math.abs(x * sin + z * cos) <= area.depth / 2;
}
