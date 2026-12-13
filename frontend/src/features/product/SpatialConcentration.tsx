import { useLayoutEffect, useMemo, useRef } from 'react';
import { Color, Object3D, type InstancedMesh } from 'three';
import type { SpatialFrame } from './spatialPlayback';
import type { SpatialPlane } from './spatialScene';

const grid = 16;

export function SpatialConcentration({ sample, plane }: { sample?: SpatialFrame; plane: SpatialPlane }) {
  const mesh = useRef<InstancedMesh>(null);
  const hits = useMemo(() => {
    const counts = new Map<number, number>();
    for (const { point } of sample?.observation.tracks ?? []) {
      const x = Math.min(grid - 1, Math.floor(point.u * grid));
      const z = Math.min(grid - 1, Math.floor(point.v * grid));
      const key = z * grid + x;
      counts.set(key, 1 + (counts.get(key) ?? 0));
    }
    return counts;
  }, [sample]);
  useLayoutEffect(() => {
    const item = mesh.current;
    if (!item) return;
    const scratch = new Object3D();
    const color = new Color();
    let index = 0;
    for (const [key, count] of hits) {
      const position = plane.project({ u: (key % grid + .5) / grid, v: (Math.floor(key / grid) + .5) / grid });
      if (!position) continue;
      scratch.position.set(position[0], .0055, position[2]);
      scratch.scale.set(.96 / grid, .001, .96 / grid);
      scratch.updateMatrix();
      item.setMatrixAt(index, scratch.matrix);
      item.setColorAt(index, color.setHSL(.12 - Math.min(.11, (count - 1) * .024), .9, .55));
      index++;
    }
    item.count = index;
    item.instanceMatrix.needsUpdate = true;
    if (item.instanceColor) item.instanceColor.needsUpdate = true;
  }, [hits, plane]);
  return <instancedMesh ref={mesh} args={[undefined, undefined, grid * grid]} frustumCulled={false}>
    <boxGeometry />
    <meshBasicMaterial transparent opacity={.53} depthWrite={false} />
  </instancedMesh>;
}
