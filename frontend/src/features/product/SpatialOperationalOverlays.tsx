import { useLayoutEffect, useMemo, useRef } from 'react';
import { Color, DoubleSide, InstancedMesh, Object3D, ShapeUtils, Vector2 } from 'three';
import type { Incident } from './operationalArchive';
import type { Shape } from './operations';
import { shapeRoleFor, type PassageGateConfig } from './passageAnalytics';
import type { SpatialPlane } from './spatialScene';

const MAX_POSTS = 48;
const MAX_INCIDENTS = 64;

const roleColors = {
  entry: new Color('#1da87a'),
  midpoint: new Color('#e49a20'),
  exit: new Color('#655cf6'),
  restricted: new Color('#d94a5c'),
  default: new Color('#2c8cde'),
};

function centroidOf(shape: Shape): [number, number] {
  const n = shape.points.length || 1;
  return [
    shape.points.reduce((sum, pt) => sum + pt[0], 0) / n,
    shape.points.reduce((sum, pt) => sum + pt[1], 0) / n,
  ];
}

export function SpatialOperationalOverlays({
  shapes,
  gates,
  incidents,
  revision,
  currentSeconds,
  plane,
  showGeometry,
  showIncidents,
}: {
  shapes: readonly Shape[];
  gates?: PassageGateConfig | null;
  incidents?: readonly Incident[];
  revision?: number | null;
  currentSeconds: number;
  plane: SpatialPlane;
  showGeometry: boolean;
  showIncidents: boolean;
}) {
  const postsRef = useRef<InstancedMesh>(null);
  const incidentsRef = useRef<InstancedMesh>(null);
  const scratch = useMemo(() => new Object3D(), []);
  const colorScratch = useMemo(() => new Color(), []);

  const geometryBuffers = useMemo(() => {
    const fillPositions: number[] = [];
    const fillColors: number[] = [];
    const borderPositions: number[] = [];
    const borderColors: number[] = [];
    const posts: Array<{ pos: [number, number, number]; color: Color }> = [];

    if (showGeometry) {
      for (const [idx, shape] of shapes.entries()) {
        const role = shapeRoleFor(shape.id, gates);
        const color =
          role !== ''
            ? roleColors[role]
            : shape.kind === 'zone' && shape.restricted
              ? roleColors.restricted
              : roleColors.default;

        const projected: Array<[number, number, number]> = [];
        for (const [u, v] of shape.points) {
          const hit = plane.project({ u, v });
          if (hit) projected.push(hit);
        }
        if (projected.length < 2) continue;

        if (shape.kind === 'line') {
          const [a, b] = projected;
          const y = 0.012 + idx * 0.0005;
          borderPositions.push(a[0], y, a[2], b[0], y, b[2]);
          borderColors.push(color.r, color.g, color.b, color.r, color.g, color.b);
          // Raised double-rail line marker so counting gates remain crisp over fills.
          borderPositions.push(a[0], y + 0.016, a[2], b[0], y + 0.016, b[2]);
          borderColors.push(color.r, color.g, color.b, color.r, color.g, color.b);
          posts.push({ pos: a, color }, { pos: b, color });
        } else if (projected.length >= 3) {
          const y = 0.004 + idx * 0.0004;
          const poly2 = projected.map(([x, , z]) => new Vector2(x, z));
          for (const face of ShapeUtils.triangulateShape(poly2, [])) {
            for (const vertexIdx of face) {
              const pt = poly2[vertexIdx];
              fillPositions.push(pt.x, y, pt.y);
              fillColors.push(color.r, color.g, color.b);
            }
          }
          for (let i = 0; i < projected.length; i++) {
            const a = projected[i];
            const b = projected[(i + 1) % projected.length];
            borderPositions.push(a[0], y + 0.002, a[2], b[0], y + 0.002, b[2]);
            borderColors.push(color.r, color.g, color.b, color.r, color.g, color.b);
          }
        }
      }
    }

    return {
      fillPositions: new Float32Array(fillPositions),
      fillColors: new Float32Array(fillColors),
      borderPositions: new Float32Array(borderPositions),
      borderColors: new Float32Array(borderColors),
      posts: posts.slice(0, MAX_POSTS),
    };
  }, [shapes, gates, plane, showGeometry]);

  const incidentPins = useMemo(() => {
    if (!showIncidents || !incidents?.length) return [];
    const byName = new Map(shapes.map(shape => [shape.name, shape]));
    const filtered = incidents.filter(inc => revision == null || inc.revision === revision);
    const pins: Array<{ pos: [number, number, number]; active: boolean; critical: boolean }> = [];

    for (const inc of filtered.slice(0, MAX_INCIDENTS)) {
      const shape = byName.get(inc.shape);
      const [u, v] = shape ? centroidOf(shape) : [0.5, 0.5];
      const hit = plane.project({ u, v });
      if (!hit) continue;
      const active = Math.abs(inc.time - currentSeconds) <= 2.5;
      const critical = /capacity|restricted/i.test(inc.type);
      pins.push({ pos: hit, active, critical });
    }
    return pins;
  }, [incidents, shapes, revision, currentSeconds, plane, showIncidents]);

  useLayoutEffect(() => {
    const posts = postsRef.current;
    if (posts) {
      let count = 0;
      for (const item of geometryBuffers.posts) {
        scratch.position.set(item.pos[0], 0.018, item.pos[2]);
        scratch.scale.set(0.01, 0.036, 0.01);
        scratch.updateMatrix();
        posts.setMatrixAt(count, scratch.matrix);
        posts.setColorAt(count, item.color);
        count += 1;
      }
      posts.count = count;
      posts.instanceMatrix.needsUpdate = true;
      if (posts.instanceColor) posts.instanceColor.needsUpdate = true;
    }

    const pins = incidentsRef.current;
    if (pins) {
      let count = 0;
      for (const item of incidentPins) {
        scratch.position.set(item.pos[0], item.active ? 0.07 : 0.045, item.pos[2]);
        const scale = item.active ? 0.019 : 0.011;
        scratch.scale.set(scale, scale * 1.4, scale);
        scratch.updateMatrix();
        pins.setMatrixAt(count, scratch.matrix);
        colorScratch.set(item.critical ? '#ff5c6c' : item.active ? '#ffca45' : '#655cf6');
        pins.setColorAt(count, colorScratch);
        count += 1;
      }
      pins.count = count;
      pins.instanceMatrix.needsUpdate = true;
      if (pins.instanceColor) pins.instanceColor.needsUpdate = true;
    }
  }, [geometryBuffers.posts, incidentPins, scratch, colorScratch]);

  return (
    <>
      {geometryBuffers.fillPositions.length > 0 && (
        <mesh>
          <bufferGeometry>
            <bufferAttribute attach="attributes-position" args={[geometryBuffers.fillPositions, 3]} />
            <bufferAttribute attach="attributes-color" args={[geometryBuffers.fillColors, 3]} />
          </bufferGeometry>
          <meshBasicMaterial side={DoubleSide} vertexColors transparent opacity={0.22} depthWrite={false} />
        </mesh>
      )}
      {geometryBuffers.borderPositions.length > 0 && (
        <lineSegments>
          <bufferGeometry>
            <bufferAttribute attach="attributes-position" args={[geometryBuffers.borderPositions, 3]} />
            <bufferAttribute attach="attributes-color" args={[geometryBuffers.borderColors, 3]} />
          </bufferGeometry>
          <lineBasicMaterial vertexColors transparent opacity={0.94} />
        </lineSegments>
      )}
      <instancedMesh ref={postsRef} args={[undefined, undefined, MAX_POSTS]} frustumCulled={false}>
        <cylinderGeometry args={[1, 1, 1, 8]} />
        <meshBasicMaterial />
      </instancedMesh>
      <instancedMesh ref={incidentsRef} args={[undefined, undefined, MAX_INCIDENTS]} frustumCulled={false}>
        <octahedronGeometry args={[1, 0]} />
        <meshBasicMaterial />
      </instancedMesh>
    </>
  );
}
