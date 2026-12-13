import { useMemo } from 'react';
import { Color, DoubleSide, ShapeUtils, Vector2 } from 'three';
import { surfaceColors, type SceneArea, type ScenePoint } from './twinGeometry';

function sceneMesh(areas: SceneArea[]) {
  const points: number[] = [];
  const colors: number[] = [];
  const borders: number[] = [];
  const vertex = (point: ScenePoint, height: number, color: Color) => {
    points.push(point[0], height, point[1]);
    colors.push(color.r, color.g, color.b);
  };
  const panel = (shape: ScenePoint[], height: number, color: Color, raised: boolean) => {
    const vectors = shape.map(([x, z]) => new Vector2(x, z));
    const wall = color.clone().multiplyScalar(.73);
    for (const face of ShapeUtils.triangulateShape(vectors, [])) {
      for (const index of face) {
        const p = vectors[index];
        vertex([p.x, p.y], height, color);
      }
    }
    for (let i = 0; i < shape.length; i++) {
      const a = shape[i], b = shape[(i + 1) % shape.length];
      borders.push(a[0], height + .00035, a[1], b[0], height + .00035, b[1]);
      if (!raised) continue;
      vertex(a, height, wall); vertex(a, -.003, wall); vertex(b, height, wall);
      vertex(b, height, wall); vertex(a, -.003, wall); vertex(b, -.003, wall);
    }
  };
  for (const [index, area] of areas.entries()) {
    const raised = area.kind === 'obstacle' || area.kind === 'wall';
    panel(area.points, (raised ? area.kind === 'wall' ? .042 : .062 : .0003) + index * .00019,
      new Color(surfaceColors[area.kind]), raised);
  }
  return { points: new Float32Array(points), colors: new Float32Array(colors), borders: new Float32Array(borders) };
}

export function SceneArchitecture({ areas }: { areas: SceneArea[] }) {
  const mesh = useMemo(() => sceneMesh(areas), [areas]);
  return <>
    <mesh position={[.5, -.016, .5]}>
      <boxGeometry args={[1, .03, 1]} />
      <meshLambertMaterial color="#9da7ab" />
    </mesh>
    {!areas.length && <gridHelper args={[1, 12, '#a5b6bc', '#a5b6bc']} position={[.5, 0, .5]} />}
    {areas.length > 0 && <>
      <mesh>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[mesh.points, 3]} />
          <bufferAttribute attach="attributes-color" args={[mesh.colors, 3]} />
        </bufferGeometry>
        <meshBasicMaterial side={DoubleSide} vertexColors />
      </mesh>
      <lineSegments>
        <bufferGeometry><bufferAttribute attach="attributes-position" args={[mesh.borders, 3]} /></bufferGeometry>
        <lineBasicMaterial color="#f7f3db" transparent opacity={.48} />
      </lineSegments>
    </>}
  </>;
}
