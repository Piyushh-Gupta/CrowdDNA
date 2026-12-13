import { buildUrl } from '../../api/client';
import { requestInterceptor, responseInterceptor } from '../../api/interceptors';
import type { Artifact } from './operationalArchive';

export const SURFACES = ['path', 'grass', 'floor', 'obstacle', 'boundary', 'sidewalk', 'platform', 'wall', 'road', 'crossing'] as const;
export type Surface = typeof SURFACES[number];
export type ScenePoint = [number, number];
export interface SceneArea {
  id: string;
  name: string;
  kind: Surface;
  points: ScenePoint[];
  zone: boolean;
}
export interface SceneLayout {
  revision: number | null;
  title: string;
  areas: SceneArea[];
}

export const NEUTRAL_LAYOUT: SceneLayout = { revision: null, title: 'Schematic observation area', areas: [] };
export const MAX_SCENE_AREAS = 24;
export const MAX_SCENE_POINTS = 12;

export const surfaceColors: Record<Surface, string> = {
  path: '#d4c5af', grass: '#679560', floor: '#cfb99c', obstacle: '#52776b',
  boundary: '#8c877e', sidewalk: '#b3b8b6', platform: '#9cadab', wall: '#a6a298',
  road: '#596574', crossing: '#e5dbc1',
};

export function insideSceneArea({ points }: SceneArea, u: number, v: number) {
  let inside = false;
  for (let i = 0; i < points.length; i++) {
    const [x, y] = points[i];
    const [a, b] = points[(i + 1) % points.length];
    if ((y > v) !== (b > v) && u < x + (a - x) * (v - y) / (b - y)) inside = !inside;
  }
  return inside;
}

function layoutUrl({ kind, id }: Artifact) {
  return buildUrl(`/api/operations/${kind}/${encodeURIComponent(id)}/scene-layout`);
}

export async function getSceneLayout(artifact: Artifact, signal: AbortSignal) {
  const response = await fetch(layoutUrl(artifact), requestInterceptor({ signal }));
  return responseInterceptor<SceneLayout | null>(response);
}

export async function saveSceneLayout(artifact: Artifact, layout: SceneLayout, signal: AbortSignal) {
  const { revision, title, areas } = layout;
  const response = await fetch(layoutUrl(artifact), requestInterceptor({
    method: 'PUT', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ expected_revision: revision, title, areas }), signal,
  }));
  return responseInterceptor<SceneLayout>(response);
}
