import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  Color, DoubleSide, DynamicDrawUsage, MOUSE, Object3D, Spherical, TOUCH, Vector3,
  type BufferAttribute, type BufferGeometry, type InstancedMesh, type PerspectiveCamera,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { makeSpatialPlane, MARKER_LIMIT, trackChords, TRAIL_LIMIT, type GroundPosition, type SpatialViewFrame } from './spatialScene';
import './spatialRenderer.css';

type Command = 'top' | 'reset' | 'closer' | 'farther' | 'left' | 'right' | 'up' | 'down';
type Marker = { id: number; position: GroundPosition };

function CameraControls({ center, extent, pan, command }: {
  center: Vector3; extent: number; pan: boolean; command: { action: Command } | null;
}) {
  const { camera, gl, invalidate, size } = useThree();
  const controls = useRef<OrbitControls | null>(null);
  const handled = useRef<typeof command>(null);
  const initialDistance = extent * Math.max(2.35, 1.75 * size.height / Math.max(1, size.width));
  useEffect(() => {
    const item = new OrbitControls(camera, gl.domElement);
    controls.current = item;
    item.enableDamping = false;
    item.minDistance = extent * .13;
    item.maxDistance = extent * 24;
    item.maxPolarAngle = Math.PI / 2.005;
    const change = () => invalidate();
    item.addEventListener('change', change);
    return () => {
      item.removeEventListener('change', change);
      item.dispose();
      controls.current = null;
    };
  }, [camera, gl, invalidate, extent]);
  useEffect(() => {
    const item = controls.current;
    if (!item) return;
    item.mouseButtons.LEFT = pan ? MOUSE.PAN : MOUSE.ROTATE;
    item.touches.ONE = pan ? TOUCH.PAN : TOUCH.ROTATE;
  }, [pan, extent]);
  useEffect(() => {
    const item = controls.current;
    if (!item) return;
    const perspective = camera as PerspectiveCamera;
    perspective.near = extent / 1000;
    perspective.far = extent * 100;
    perspective.updateProjectionMatrix();
    item.target.copy(center);
    camera.position.copy(center).add(new Vector3(1, 1.15, 1.2).setLength(initialDistance));
    item.update();
    item.saveState();
    invalidate();
  }, [camera, center, extent, initialDistance, invalidate]);
  useEffect(() => {
    const item = controls.current;
    if (!item || !command || command === handled.current) return;
    handled.current = command;
    const offset = camera.position.clone().sub(item.target);
    const { action } = command;
    if (action === 'reset') item.reset();
    else if (action === 'top') {
      item.target.copy(center);
      camera.position.copy(center).add(new Vector3(0, initialDistance, 0));
    } else if (action === 'closer' || action === 'farther') {
      camera.position.copy(item.target).add(offset.multiplyScalar(action === 'closer' ? .8 : 1.25));
    } else if (pan) {
      const right = new Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
      const up = new Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
      const movement = action === 'left' || action === 'right' ? right : up;
      movement.multiplyScalar(offset.length() * (action === 'left' || action === 'down' ? -.06 : .06));
      camera.position.add(movement);
      item.target.add(movement);
    } else {
      const angle = new Spherical().setFromVector3(offset);
      if (action === 'left' || action === 'right') angle.theta += action === 'left' ? -.12 : .12;
      else angle.phi += action === 'up' ? -.12 : .12;
      angle.phi = Math.max(.005, Math.min(item.maxPolarAngle, angle.phi));
      camera.position.copy(item.target).add(offset.setFromSpherical(angle));
    }
    item.update();
    invalidate();
  }, [camera, center, command, initialDistance, invalidate, pan]);
  return null;
}

function Markers({ markers, selected, radius, select }: {
  markers: Marker[]; selected: number | null; radius: number; select: (id: number) => void;
}) {
  const mesh = useRef<InstancedMesh>(null);
  const body = useMemo(() => new Object3D(), []);
  const invalidate = useThree(state => state.invalidate);
  useLayoutEffect(() => {
    const instance = mesh.current;
    if (!instance) return;
    body.rotation.x = -Math.PI / 2;
    instance.count = markers.length;
    const normal = new Color('#2588cf');
    const picked = new Color('#d98524');
    markers.forEach(({ id, position }, index) => {
      body.position.set(...position);
      body.scale.setScalar(id === selected ? radius * 1.5 : radius);
      body.updateMatrix();
      instance.setMatrixAt(index, body.matrix);
      instance.setColorAt(index, id === selected ? picked : normal);
    });
    instance.instanceMatrix.needsUpdate = true;
    if (instance.instanceColor) instance.instanceColor.needsUpdate = true;
    instance.computeBoundingSphere();
    invalidate();
  }, [body, markers, radius, selected, invalidate]);
  return <instancedMesh ref={mesh} args={[undefined, undefined, MARKER_LIMIT]}
    onClick={event => {
      if (event.delta > 4 || event.instanceId === undefined || !markers[event.instanceId]) return;
      event.stopPropagation();
      select(markers[event.instanceId].id);
    }}>
    <circleGeometry args={[1, 10]} />
    <meshBasicMaterial />
  </instancedMesh>;
}

function Lines({ vertices, color, capacity }: { vertices: Float32Array; color: string; capacity: number }) {
  const geometry = useRef<BufferGeometry>(null);
  const attribute = useRef<BufferAttribute>(null);
  const buffer = useMemo(() => new Float32Array(capacity), [capacity]);
  const invalidate = useThree(state => state.invalidate);
  useLayoutEffect(() => {
    buffer.set(vertices);
    if (attribute.current) attribute.current.needsUpdate = true;
    geometry.current?.setDrawRange(0, vertices.length / 3);
    invalidate();
  }, [buffer, vertices, invalidate]);
  return <lineSegments frustumCulled={false}>
    <bufferGeometry ref={geometry}>
      <bufferAttribute ref={attribute} attach="attributes-position" args={[buffer, 3]} usage={DynamicDrawUsage} />
    </bufferGeometry>
    <lineBasicMaterial color={color} />
  </lineSegments>;
}

const footprintTriangles = new Uint16Array([0, 1, 2, 0, 2, 3]);

function Presentation({ frame, markerCount, chords, contextStatus }: {
  frame: SpatialViewFrame | null; markerCount: number; chords: number;
  contextStatus: (lost: boolean) => void;
}) {
  const { gl, invalidate } = useThree();
  useEffect(() => {
    const node = gl.domElement;
    const lost = (event: Event) => { event.preventDefault(); contextStatus(true); };
    const restored = () => { contextStatus(false); invalidate(); };
    node.addEventListener('webglcontextlost', lost);
    node.addEventListener('webglcontextrestored', restored);
    return () => {
      node.removeEventListener('webglcontextlost', lost);
      node.removeEventListener('webglcontextrestored', restored);
    };
  }, [gl, invalidate, contextStatus]);
  useFrame(({ scene, camera }) => {
    if (gl.getContext().isContextLost()) return;
    const start = performance.now();
    gl.render(scene, camera);
    const dataset = gl.domElement.dataset;
    dataset.renderMs = String(performance.now() - start);
    dataset.drawCalls = String(gl.info.render.calls);
    dataset.geometries = String(gl.info.memory.geometries);
    dataset.spatialMarkers = String(markerCount);
    dataset.spatialChords = String(chords);
    dataset.spatialMediaUs = String(frame?.selection?.[0].media_us ?? '');
    dataset.spatialEpoch = String(frame?.selection?.[0].observation.epoch ?? '');
    dataset.spatialPaintMs = frame ? String(performance.now() - frame.presentedAt) : '';
    dataset.cameraPosition = camera.position.toArray().join(',');
  }, 1);
  return null;
}

const noWebGL = <p role="status">WebGL 2 is unavailable. Use the source footage and 2D review.</p>;

export default function SpatialRenderer({ frame }: { frame: SpatialViewFrame | null }) {
  const scene = frame?.historyScene;
  const plane = useMemo(() => scene ? makeSpatialPlane(scene) : null, [scene]);
  const [lost, setLost] = useState(false);
  const [pan, setPan] = useState(false);
  const [command, setCommand] = useState<{ action: Command } | null>(null);
  const [selected, setSelected] = useState<{ id: number; scope: string } | null>(null);
  const [entry, setEntry] = useState('');
  const sample = frame?.selection?.[0];
  const scope = `${scene?.artifact_id}:${plane?.key}:${frame?.generation}:${sample?.observation.epoch}`;
  const activeId = selected?.scope === scope ? selected.id : null;
  const anchors = sample?.observation.tracks;
  const markers = useMemo(() => {
    if (!anchors || !plane) return [];
    return anchors.slice(0, MARKER_LIMIT).flatMap(({ track_id: id, point }) => {
      const position = plane.project(point);
      return position ? [{ id, position }] : [];
    });
  }, [anchors, plane]);
  const outlineJson = JSON.stringify(plane?.outline ?? [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]);
  const geometry = useMemo(() => {
    const outline: GroundPosition[] = JSON.parse(outlineJson);
    const xs = outline.map(p => p[0]), zs = outline.map(p => p[2]);
    const center = new Vector3((Math.min(...xs) + Math.max(...xs)) / 2, 0, (Math.min(...zs) + Math.max(...zs)) / 2);
    return {
      center, extent: Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...zs) - Math.min(...zs)),
      outline: new Float32Array(outline.flatMap((point, i) => [...point, ...outline[(i + 1) % outline.length]])),
      footprint: new Float32Array(outline.flat()),
    };
  }, [outlineJson]);
  const selectedVisible = markers.some(marker => marker.id === activeId);
  const trail = useMemo(() => plane && selectedVisible && frame
    ? trackChords(frame.history, activeId, plane) : new Float32Array(), [plane, selectedVisible, frame, activeId]);
  const select = (id: number) => {
    setSelected({ id, scope });
    setEntry(String(id));
  };
  const move = (action: Command) => setCommand({ action });
  return <div className="m98-renderer">
    <p className="m98-spatial-label">{plane?.label ?? (scene ? 'Calibration unavailable' : 'Waiting for a synchronized observation')}</p>
    <div className="m98-spatial-tools">
      <button className="btn btn-secondary" type="button" onClick={() => setPan(!pan)} aria-pressed={pan}>Pan mode</button>
      <button className="btn btn-secondary" type="button" onClick={() => move('top')}>Top down</button>
      <button className="btn btn-secondary" type="button" onClick={() => move('reset')}>Reset view</button>
      <button className="btn btn-secondary" type="button" aria-label="Zoom in" onClick={() => move('closer')}>+</button>
      <button className="btn btn-secondary" type="button" aria-label="Zoom out" onClick={() => move('farther')}>−</button>
      <form onSubmit={event => { event.preventDefault(); select(Number(entry)); }}>
        <label>Track ID <input type="number" min="1" value={entry} onChange={event => setEntry(event.target.value)} /></label>
        <button className="btn btn-secondary" type="submit"
          disabled={!markers.some(marker => marker.id === Number(entry))}>Select track</button>
      </form>
    </div>
    <p id="m98-camera-help">Drag to orbit or pan. Use arrow keys in the viewport, + or − to zoom, T for top down and Home to reset.</p>
    <div className="m98-spatial-viewport" tabIndex={0} role="group" aria-label="Interactive spatial viewport"
      aria-describedby="m98-camera-help" onKeyDown={event => {
        const keys: Record<string, Command> = {
          ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'up', ArrowDown: 'down',
          '+': 'closer', '=': 'closer', '-': 'farther', Home: 'reset', t: 'top', T: 'top',
        };
        if (!keys[event.key]) return;
        event.preventDefault();
        move(keys[event.key]);
      }}>
      <Canvas dpr={[1, 1.5]} frameloop="demand" fallback={noWebGL} camera={{ fov: 43 }} flat
        gl={{ antialias: true, powerPreference: 'high-performance' }}>
        <CameraControls center={geometry.center} extent={geometry.extent} pan={pan} command={command} />
        {plane && <>
          <mesh position-y={-geometry.extent / 8000}>
            <bufferGeometry>
              <bufferAttribute attach="attributes-position" args={[geometry.footprint, 3]} />
              <bufferAttribute attach="index" args={[footprintTriangles, 1]} />
            </bufferGeometry>
            <meshBasicMaterial color="#628cbb" side={DoubleSide} transparent opacity={.14} depthWrite={false} />
          </mesh>
          <Lines vertices={geometry.outline} color="#5a83ad" capacity={24} />
        </>}
        <Lines vertices={trail} color="#f4b452" capacity={6 * (TRAIL_LIMIT - 1)} />
        <Markers markers={markers} selected={activeId} radius={geometry.extent / 112} select={select} />
        <Presentation frame={frame} markerCount={markers.length} chords={trail.length / 6} contextStatus={setLost} />
      </Canvas>
      {lost && <p className="m98-spatial-message" role="status">3D context lost. Source footage and 2D review are still available.</p>}
      {!lost && !sample && <p className="m98-spatial-message">No observation for this frame</p>}
    </div>
    <p>{markers.length.toLocaleString()} observed markers{(anchors?.length ?? 0) > MARKER_LIMIT ? ' · display limited to 1,000' : ''}
      {selectedVisible ? ` · Track ${activeId}` : ''}</p>
  </div>;
}
