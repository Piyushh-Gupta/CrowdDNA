import { useLayoutEffect, useMemo, useRef } from 'react';
import { Color, InstancedMesh, Object3D } from 'three';
import type { HeatmapGrids } from './operationalArchive';
import type { SpatialFrame } from './spatialPlayback';
import type { SpatialPlane } from './spatialScene';

const BACKEND_COLS = 24;
const BACKEND_ROWS = 14;
const FALLBACK_GRID = 16;

const warmRamp = [
  new Color('#49b7a2'),
  new Color('#efc454'),
  new Color('#f0724c'),
  new Color('#d94158'),
];

function sampleRamp(t: number, out: Color) {
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (warmRamp.length - 1);
  const idx = Math.min(warmRamp.length - 2, Math.floor(scaled));
  out.lerpColors(warmRamp[idx], warmRamp[idx + 1], scaled - idx);
}

export type HeatmapLayerMode = 'off' | 'concentration' | 'dwell';

export function SpatialConcentration({
  sample,
  plane,
  heatmaps,
  mode = 'concentration',
}: {
  sample?: SpatialFrame;
  plane: SpatialPlane;
  heatmaps?: HeatmapGrids | null;
  mode?: HeatmapLayerMode;
}) {
  const mesh = useRef<InstancedMesh>(null);
  const scratch = useMemo(() => new Object3D(), []);
  const colorScratch = useMemo(() => new Color(), []);

  const cells = useMemo(() => {
    const serverValues =
      mode === 'dwell' ? heatmaps?.dwell : mode === 'concentration' ? heatmaps?.concentration : undefined;

    if (serverValues && serverValues.length === BACKEND_COLS * BACKEND_ROWS) {
      const peak = Math.max(0.0001, ...serverValues);
      const result: Array<{ u: number; v: number; ratio: number }> = [];
      for (let i = 0; i < serverValues.length; i++) {
        const value = serverValues[i];
        if (value <= 0) continue;
        result.push({
          u: (i % BACKEND_COLS + 0.5) / BACKEND_COLS,
          v: (Math.floor(i / BACKEND_COLS) + 0.5) / BACKEND_ROWS,
          ratio: Math.min(1, value / peak),
        });
      }
      return { cols: BACKEND_COLS, rows: BACKEND_ROWS, entries: result };
    }

    if (mode !== 'concentration') return { cols: FALLBACK_GRID, rows: FALLBACK_GRID, entries: [] };

    const counts = new Map<number, number>();
    for (const { point } of sample?.observation.tracks ?? []) {
      const x = Math.min(FALLBACK_GRID - 1, Math.floor(point.u * FALLBACK_GRID));
      const z = Math.min(FALLBACK_GRID - 1, Math.floor(point.v * FALLBACK_GRID));
      const key = z * FALLBACK_GRID + x;
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    const peak = Math.max(1, ...counts.values());
    const result = [...counts.entries()].map(([key, count]) => ({
      u: (key % FALLBACK_GRID + 0.5) / FALLBACK_GRID,
      v: (Math.floor(key / FALLBACK_GRID) + 0.5) / FALLBACK_GRID,
      ratio: count / peak,
    }));
    return { cols: FALLBACK_GRID, rows: FALLBACK_GRID, entries: result };
  }, [heatmaps, mode, sample]);

  const capacity = BACKEND_COLS * BACKEND_ROWS;

  useLayoutEffect(() => {
    const target = mesh.current;
    if (!target) return;
    let count = 0;
    const halfU = 0.46 / cells.cols;
    const halfV = 0.46 / cells.rows;
    for (const cell of cells.entries) {
      const position = plane.project({ u: cell.u, v: cell.v });
      if (!position) continue;
      const right = plane.project({ u: Math.min(1, cell.u + halfU), v: cell.v });
      const left = plane.project({ u: Math.max(0, cell.u - halfU), v: cell.v });
      const front = plane.project({ u: cell.u, v: Math.min(1, cell.v + halfV) });
      const back = plane.project({ u: cell.u, v: Math.max(0, cell.v - halfV) });
      const spanX = right && left ? Math.max(0.01, Math.hypot(right[0] - left[0], right[2] - left[2])) : 0.92 / cells.cols;
      const spanZ = front && back ? Math.max(0.01, Math.hypot(front[0] - back[0], front[2] - back[2])) : 0.92 / cells.rows;
      scratch.position.set(position[0], 0.0022, position[2]);
      scratch.scale.set(spanX, 0.0016 + cell.ratio * 0.003, spanZ);
      scratch.updateMatrix();
      target.setMatrixAt(count, scratch.matrix);
      sampleRamp(cell.ratio, colorScratch);
      target.setColorAt(count, colorScratch);
      count += 1;
    }
    target.count = count;
    target.instanceMatrix.needsUpdate = true;
    if (target.instanceColor) target.instanceColor.needsUpdate = true;
  }, [cells, plane, scratch, colorScratch]);

  if (mode === 'off') return null;

  return (
    <instancedMesh ref={mesh} args={[undefined, undefined, capacity]} frustumCulled={false}>
      <boxGeometry args={[1, 1, 1]} />
      <meshBasicMaterial transparent opacity={0.56} />
    </instancedMesh>
  );
}
