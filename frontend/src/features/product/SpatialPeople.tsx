import { useFrame, useThree } from '@react-three/fiber';
import { useLayoutEffect, useMemo, useRef, type RefObject } from 'react';
import { Color, Matrix4, Object3D, type InstancedMesh, type Sphere } from 'three';
import { MARKER_LIMIT, type SpatialViewFrame } from './spatialScene';
import { liveArrivalPose, personPose, presentationProgress, type PersonAnchor } from './spatialPeopleModel';

const topColors = ['#238c86', '#b96954', '#4281a9', '#8f7297', '#e1ac57', '#6f9a74', '#5c687f'].map(value => new Color(value));
const trousers = ['#343f53', '#434955', '#2d535c'].map(value => new Color(value));
const skinColors = ['#dfaa7c', '#956449', '#ecc5a4', '#b6805a'].map(value => new Color(value));
const focus = new Color('#ffd16c');
const snapshotShirt = new Color('#9baebf');
const snapshotPants = new Color('#647787');
const snapshotHead = new Color('#d4dbdc');
const snapshotFocus = new Color('#bfb493');
const parts = 5;

export function SpatialPeople({ anchors, frame, height, selected, bounds, media, counts, select }: {
  anchors: PersonAnchor[]; frame: SpatialViewFrame | null; height: number; selected: number | null; bounds: Sphere;
  media?: RefObject<HTMLVideoElement | null>; counts: RefObject<HTMLSpanElement | null>; select: (id: number) => void;
}) {
  const body = useRef<InstancedMesh>(null);
  const heads = useRef<InstancedMesh>(null);
  const shadows = useRef<InstancedMesh>(null);
  const ids = useRef<number[]>([]);
  const matrices = useMemo(() => ({ root: new Object3D(), part: new Object3D(), combined: new Matrix4() }), []);
  const invalidate = useThree(state => state.invalidate);
  const dirty = useRef(true);
  useLayoutEffect(() => {
    dirty.current = true;
    invalidate();
  }, [anchors, frame, height, selected, invalidate]);
  useFrame(({ gl }) => {
    const limbs = body.current, faces = heads.current, shade = shadows.current;
    if (!limbs || !faces || !shade || !dirty.current) return;
    const isLive = Boolean(frame?.liveStatus);
    const dense = anchors.length > 340;
    const seconds = (frame?.decodedMediaUs ?? 0) / 1_000_000;
    const fraction = isLive ? presentationProgress(frame) : (media?.current?.seeking ? null : presentationProgress(frame));
    const continuingLiveMotion = isLive && frame?.liveStatus === 'fresh' && Boolean(frame.motion)
      && fraction !== null && fraction < 1;
    dirty.current = continuingLiveMotion;
    const { root, part, combined } = matrices;
    let animatedCount = 0, snapshotCount = 0;
    ids.current.length = 0;
    if (fraction !== null) for (const anchor of anchors) {
      const { id, position, previous } = anchor;
      const { x, z, dx, dz, animated, snapshot } = isLive
        ? liveArrivalPose(anchor, fraction)
        : personPose(anchor, fraction);
      animatedCount += Number(animated);
      snapshotCount += Number(snapshot);
      const index = ids.current.length;
      ids.current.push(id);
      const displacement = Math.hypot(dx, dz);
      const moving = displacement > height * .03;
      const headingX = moving ? dx : previous ? position[0] - previous[0] : 0;
      const headingZ = moving ? dz : previous ? position[2] - previous[2] : 0;
      const strength = moving ? Math.min(1, displacement / (height * .23)) : 0;
      const walk = strength * Math.sin((seconds * 1.65 + id * .137) * Math.PI * 2);
      const picked = selected === id;
      root.position.set(x, .003 * height, z);
      root.scale.setScalar(height * (picked ? 1.13 : 1));
      root.rotation.y = Math.atan2(headingX, headingZ);
      root.updateMatrix();
      const shirt = snapshot ? picked ? snapshotFocus : snapshotShirt : picked ? focus : topColors[id % topColors.length];
      const pants = snapshot ? snapshotPants : picked ? focus : trousers[id % trousers.length];
      const piece = (slot: number, px: number, py: number, pz: number, sx: number, sy: number, sz: number,
        swing: number, color: Color) => {
        part.position.set(px, py, pz);
        part.rotation.set(swing, 0, 0);
        part.scale.set(sx, sy, sz);
        part.updateMatrix();
        const i = index * parts + slot;
        limbs.setMatrixAt(i, combined.multiplyMatrices(root.matrix, part.matrix));
        limbs.setColorAt(i, color);
      };
      piece(0, 0, .605, 0, .28, .32, .16, 0, shirt);
      for (const side of [-1, 1]) {
        const leg = side * walk * .49;
        const arm = -side * walk * .39;
        piece(side < 0 ? 1 : 2, side * .077, .43 - .212 * Math.cos(leg), -.21 * Math.sin(leg),
          .107, .43, .115, leg, pants);
        piece(side < 0 ? 3 : 4, side * .179, .72 - .14 * Math.cos(arm), -.14 * Math.sin(arm),
          .071, .29, .079, arm, shirt);
      }
      part.position.set(0, .878, 0);
      part.scale.set(.118, .125, .109);
      part.rotation.set(0, 0, 0);
      part.updateMatrix();
      faces.setMatrixAt(index, combined.multiplyMatrices(root.matrix, part.matrix));
      faces.setColorAt(index, snapshot ? snapshotHead : picked ? focus : skinColors[id % skinColors.length]);
      if (!dense || picked) {
        part.position.set(root.position.x + height * .077, height * .055, root.position.z - height * .05);
        part.scale.set(height * .21, height * .14, 1);
        part.rotation.x = -Math.PI / 2;
        part.updateMatrix();
        shade.setMatrixAt(dense ? 0 : index, part.matrix);
      }
    }
    limbs.count = ids.current.length * parts;
    faces.count = ids.current.length;
    shade.count = dense ? Number(selected !== null && ids.current.includes(selected)) : ids.current.length;
    for (const item of [limbs, faces, shade]) {
      item.instanceMatrix.needsUpdate = true;
      if (item.instanceColor) item.instanceColor.needsUpdate = true;
    }
    const dataset = gl.domElement.dataset;
    const observation = frame?.selection?.[0] ?? frame?.lastObserved;
    const observed = observation?.observation.tracks.length;
    dataset.spatialMarkers = String(ids.current.length);
    dataset.spatialObserved = String(observed ?? '');
    dataset.spatialAnimated = String(animatedCount);
    dataset.spatialSnapshots = String(snapshotCount);
    dataset.spatialPose = String(fraction ?? '');
    dataset.spatialStatus = frame?.liveStatus ?? frame?.status ?? 'loading';
    if (continuingLiveMotion) invalidate();
    if (counts.current) {
      const time = observation && (observation.media_us / 1_000_000).toFixed(2);
      const source = observed === undefined ? 'Observed identities —'
        : `${frame?.selection ? 'Observed' : 'Last observed'} identities ${observed} at ${time} s`;
      const caption = `${source} · Animated ${animatedCount} · Last-observed snapshots ${snapshotCount} · Rendered ${ids.current.length}`;
      if (counts.current.textContent !== caption) counts.current.textContent = caption;
    }
  });
  return <>
    <instancedMesh ref={shadows} args={[undefined, undefined, MARKER_LIMIT]} frustumCulled={false} boundingSphere={bounds}>
      <circleGeometry args={[1, 7]} />
      <meshBasicMaterial color="#263443" transparent opacity={.24} depthWrite={false} />
    </instancedMesh>
    <instancedMesh ref={body} args={[undefined, undefined, MARKER_LIMIT * parts]} frustumCulled={false} boundingSphere={bounds}
      onClick={event => {
        if (event.delta > 4 || event.instanceId === undefined) return;
        const id = ids.current[Math.floor(event.instanceId / parts)];
        if (id === undefined) return;
        event.stopPropagation();
        select(id);
      }}>
      <boxGeometry />
      <meshLambertMaterial />
    </instancedMesh>
    <instancedMesh ref={heads} args={[undefined, undefined, MARKER_LIMIT]} frustumCulled={false} boundingSphere={bounds}
      onClick={event => {
        if (event.delta > 4 || event.instanceId === undefined) return;
        const id = ids.current[event.instanceId];
        if (id === undefined) return;
        event.stopPropagation();
        select(id);
      }}>
      <icosahedronGeometry args={[1, 0]} />
      <meshLambertMaterial />
    </instancedMesh>
  </>;
}
