import { useLayoutEffect, useMemo, useRef } from 'react';
import { Color, Object3D, type InstancedMesh } from 'three';
import type { SceneArea } from './twinGeometry';

type Solid = { x: number; y: number; z: number; w: number; h: number; d: number; color: string; angle?: number };

function buildScene(areas: SceneArea[]): Solid[] {
  const solids: Solid[] = [{ x: .5, y: -.026, z: .5, w: 1.018, h: .046, d: 1.018, color: '#929996' }];
  for (const area of areas) {
    const { kind, width, depth, angle = 0 } = area;
    const add = (x: number, z: number, w: number, d: number, height: number, top: number, color: string) => {
      solids.push({
        x: area.x + Math.cos(angle) * x + Math.sin(angle) * z, y: top - height / 2,
        z: area.z - Math.sin(angle) * x + Math.cos(angle) * z, w, h: height, d, angle, color,
      });
    };
    switch (kind) {
      case 'road':
        add(0, 0, width, depth, .01, -.002, '#505a63');
        for (const side of [-1, 1]) {
          for (let i = 0; i < 3; i++) {
            add(side * width * (.36 + i * .052), 0, width * .028, depth * .003, .001, -.001, '#c4a66c');
            add(0, side * depth * (.37 + i * .052), width * .003, depth * .028, .001, -.001, '#c4a66c');
          }
        }
        break;
      case 'crossing': {
        add(0, 0, width, depth, .003, .0002, '#58646d');
        const stripes = Math.min(20, Math.max(4, Math.round(width * 47)));
        for (let i = 0; i < stripes; i++) {
          add(width * ((i + .5) / stripes - .5), 0, width * .57 / stripes, depth * .86, .001, .0015, '#f6edd6');
        }
        for (const side of [-1, 1]) add(0, side * depth * .47, width, .002, .001, .0016, '#dbd6bd');
        break;
      }
      case 'sidewalk':
      case 'platform':
        add(0, 0, width, depth, .016, -.0001, '#c3bbb0');
        add(0, 0, width * .966, depth * .965, .013, .001, kind === 'platform' ? '#9baaa9' : '#a0aaa6');
        for (let i = 1; i < 7; i++) {
          add(width * (i / 7 - .5), 0, .0014, depth * .955, .001, .0016, '#87928e');
          add(0, depth * (i / 7 - .5), width * .957, .0014, .001, .0016, '#87928e');
        }
        break;
      case 'floor':
        add(0, 0, width, depth, .007, area.zone ? .00025 : -.001, area.zone ? '#bdbbab' : '#d0c9b8');
        if (area.zone) {
          for (const side of [-1, 1]) add(side * width * .45, 0, .004, depth * .98, .001, .001, '#a48755');
        } else for (let i = 1; i < 13; i++) {
          add(width * (i / 13 - .5), 0, .0012, depth, .001, -.0002, '#aba89e');
          add(0, depth * (i / 13 - .5), width, .0012, .001, -.0002, '#aba89e');
        }
        break;
      case 'wall':
        add(0, 0, width, depth, .052, .050, '#e3d9c8');
        add(0, 0, width, depth, .005, .055, '#9aaba9');
        break;
      case 'boundary':
        add(0, 0, width, depth, .008, .006, '#ba9259');
        break;
    }
  }
  return solids;
}

export function SceneArchitecture({ areas }: { areas: SceneArea[] }) {
  const solids = useMemo(() => buildScene(areas), [areas]);
  const mesh = useRef<InstancedMesh>(null);
  useLayoutEffect(() => {
    const item = mesh.current;
    if (!item) return;
    const transform = new Object3D();
    const color = new Color();
    solids.forEach(({ x, y, z, w, h, d, angle, color: shade }, index) => {
      transform.position.set(x, y, z);
      transform.scale.set(w, h, d);
      transform.rotation.y = angle ?? 0;
      transform.updateMatrix();
      item.setMatrixAt(index, transform.matrix);
      item.setColorAt(index, color.set(shade));
    });
    item.instanceMatrix.needsUpdate = true;
    if (item.instanceColor) item.instanceColor.needsUpdate = true;
    item.computeBoundingSphere();
  }, [solids]);
  return <instancedMesh ref={mesh} args={[undefined, undefined, solids.length]}>
    <boxGeometry />
    <meshLambertMaterial />
  </instancedMesh>;
}
