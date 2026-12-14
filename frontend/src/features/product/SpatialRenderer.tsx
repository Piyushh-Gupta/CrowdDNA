import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type RefObject } from 'react';
import {
  DoubleSide, DynamicDrawUsage, MOUSE, Sphere, Spherical, TOUCH, Vector3,
  type BufferAttribute, type BufferGeometry, type PerspectiveCamera,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { makeSpatialPlane, MARKER_LIMIT, trackChords, TRAIL_LIMIT, type GroundPosition, type SpatialViewFrame } from './spatialScene';
import { SceneArchitecture } from './SpatialArchitecture';
import { SpatialConcentration, type HeatmapLayerMode } from './SpatialConcentration';
import { SpatialOperationalOverlays } from './SpatialOperationalOverlays';
import { SpatialPeople } from './SpatialPeople';
import { personAnchors } from './spatialPeopleModel';
import type { HeatmapGrids, Incident } from './operationalArchive';
import type { Shape } from './operations';
import type { PassageGateConfig } from './passageAnalytics';
import { NEUTRAL_LAYOUT, type SceneArea } from './twinGeometry';
import './spatialRenderer.css';

type Command = 'top' | 'reset' | 'closer' | 'farther' | 'left' | 'right' | 'up' | 'down';
export interface TwinOptions {
  areas?: SceneArea[];
  title?: string;
  media?: RefObject<HTMLVideoElement | null>;
  onSelect?: (id: number) => void;
  selectedTrack?: number | null;
  shapes?: Shape[];
  gates?: PassageGateConfig | null;
  heatmaps?: HeatmapGrids | null;
  incidents?: Incident[];
  telemetryRevision?: number | null;
  currentSeconds?: number;
}

function CameraControls({ center, extent, pan, command }: {
  center: Vector3; extent: number; pan: boolean; command: { action: Command } | null;
}) {
  const { camera, gl, invalidate, size } = useThree();
  const controls = useRef<OrbitControls | null>(null);
  const handled = useRef<typeof command>(null);
  const initialDistance = extent * Math.max(1.34, 1.55 * size.height / Math.max(1, size.width));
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
    item.target.copy(center).add(new Vector3(.015, 0, .043).multiplyScalar(extent));
    camera.position.copy(item.target).add(new Vector3(.27, 1.36, 1.1).setLength(initialDistance));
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
      camera.position.copy(center).add(new Vector3(0, initialDistance * 1.15, 0));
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

function PathGeometry({ vertices, color, capacity, ribbon = false }: {
  vertices: Float32Array; color: string; capacity: number; ribbon?: boolean;
}) {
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
  const geometryNode = (
    <bufferGeometry ref={geometry}>
      <bufferAttribute ref={attribute} attach="attributes-position" args={[buffer, 3]} usage={DynamicDrawUsage} />
    </bufferGeometry>
  );
  return ribbon ? <mesh frustumCulled={false} renderOrder={2}>
    {geometryNode}<meshBasicMaterial color={color} side={DoubleSide} />
  </mesh> : <lineSegments frustumCulled={false}>{geometryNode}<lineBasicMaterial color={color} /></lineSegments>;
}

const footprintTriangles = new Uint16Array([0, 1, 2, 0, 2, 3]);

function Presentation({ frame, chords, contextStatus }: {
  frame: SpatialViewFrame | null; chords: number;
  contextStatus: (lost: boolean) => void;
}) {
  const { gl, invalidate } = useThree();
  const paintedAt = useRef<number | null>(null);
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
    dataset.spatialChords = String(chords);
    dataset.spatialMediaUs = String(frame?.selection?.[0].media_us ?? '');
    dataset.spatialEpoch = String(frame?.selection?.[0].observation.epoch ?? '');
    if (frame && frame.presentedAt !== paintedAt.current) {
      paintedAt.current = frame.presentedAt;
      dataset.spatialPaintMs = String(performance.now() - frame.presentedAt);
    } else if (!frame) {
      paintedAt.current = null;
      dataset.spatialPaintMs = '';
    }
    dataset.cameraPosition = camera.position.toArray().join(',');
  }, 1);
  return null;
}

const noWebGL = <p role="status">WebGL 2 is unavailable. Use the source footage and 2D review.</p>;

export default function SpatialRenderer({ frame, twin }: { frame: SpatialViewFrame | null; twin?: TwinOptions }) {
  const scene = frame?.historyScene;
  const plane = useMemo(() => scene ? makeSpatialPlane(scene) : null, [scene]);
  const [lost, setLost] = useState(false);
  const [pan, setPan] = useState(false);
  const [command, setCommand] = useState<{ action: Command } | null>(null);
  const [selected, setSelected] = useState<{ id: number; scope: string } | null>(null);
  const [entry, setEntry] = useState('');
  const [people, setPeople] = useState(true);
  const [geometryVisible, setGeometryVisible] = useState(true);
  const [trajectories, setTrajectories] = useState(true);
  const [heatmapMode, setHeatmapMode] = useState<HeatmapLayerMode>('off');
  const [opsGeometryVisible, setOpsGeometryVisible] = useState(true);
  const [incidentsVisible, setIncidentsVisible] = useState(true);
  const [fullscreen, setFullscreen] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const renderer = useRef<HTMLDivElement>(null);
  const figureCounts = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const update = () => setFullscreen(document.fullscreenElement === renderer.current);
    document.addEventListener('fullscreenchange', update);
    return () => document.removeEventListener('fullscreenchange', update);
  }, []);
  useEffect(() => {
    if (!expanded) return;
    const escape = (event: KeyboardEvent) => { if (event.key === 'Escape') setExpanded(false); };
    document.addEventListener('keydown', escape);
    return () => document.removeEventListener('keydown', escape);
  }, [expanded]);
  const sample = frame?.selection?.[0];
  const scope = `${scene?.artifact_id}:${plane?.key}:${frame?.generation}:${(sample ?? frame?.lastObserved)?.observation.epoch}`;
  const activeId = twin?.selectedTrack !== undefined ? twin.selectedTrack : (selected?.scope === scope ? selected.id : null);
  const anchors = sample?.observation.tracks;
  const first = frame?.liveStatus ? sample : (sample ?? frame?.motion?.[0]);
  const next = frame?.liveStatus ? undefined : frame?.motion?.[1];
  const prior = frame?.liveStatus ? frame?.motion?.[0] : frame?.history.at(-2);
  const markers = useMemo(() => personAnchors(first, next, prior, plane), [first, next, prior, plane]);
  const schematic = scene?.plane.mode === 'schematic';
  const areas = twin?.areas ?? NEUTRAL_LAYOUT.areas;
  const outlineJson = JSON.stringify(plane?.outline ?? [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]);
  const geometry = useMemo(() => {
    const outline: GroundPosition[] = JSON.parse(outlineJson);
    const xs = outline.map(p => p[0]), zs = outline.map(p => p[2]);
    const center = new Vector3((Math.min(...xs) + Math.max(...xs)) / 2, 0, (Math.min(...zs) + Math.max(...zs)) / 2);
    return {
      center, extent: Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...zs) - Math.min(...zs)),
      pickBounds: new Sphere(center, Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...zs) - Math.min(...zs))),
      outline: new Float32Array(outline.flatMap((point, i) => [...point, ...outline[(i + 1) % outline.length]])),
      footprint: new Float32Array(outline.flat()),
    };
  }, [outlineJson]);
  const selectedVisible = markers.some(marker => marker.id === activeId);
  const history = frame?.history;
  const trail = useMemo(() => trajectories && plane && selectedVisible && history
    ? trackChords(history, activeId, plane) : new Float32Array(), [plane, selectedVisible, history, activeId, trajectories]);
  const directionalTrail = useMemo(() => {
    const result: number[] = [];
    const y = geometry.extent * .012;
    for (let i = 0; i < trail.length; i += 6) {
      const [a, , b, x, , z] = trail.subarray(i, i + 6);
      const distance = Math.hypot(x - a, z - b);
      if (distance < 1e-6) continue;
      const sideX = (b - z) / distance * geometry.extent * .003,
        sideZ = (x - a) / distance * geometry.extent * .003;
      result.push(a + sideX, y, b + sideZ, a - sideX, y, b - sideZ, x + sideX, y, z + sideZ,
        x + sideX, y, z + sideZ, a - sideX, y, b - sideZ, x - sideX, y, z - sideZ);
      if (i === trail.length - 6) {
        const inset = Math.min(.75, geometry.extent * .018 / distance);
        const tx = x + (a - x) * inset, tz = z + (b - z) * inset;
        result.push(x, y, z, tx + sideX * 2.4, y, tz + sideZ * 2.4, tx - sideX * 2.4, y, tz - sideZ * 2.4);
      }
    }
    return new Float32Array(result);
  }, [trail, geometry.extent]);
  const select = (id: number) => {
    setSelected({ id, scope });
    setEntry(String(id));
    twin?.onSelect?.(id);
  };
  const move = (action: Command) => setCommand({ action });
  const toggleFullscreen = async () => {
    const viewport = renderer.current;
    if (!viewport) return;
    if (expanded) {
      setExpanded(false);
      return;
    }
    try {
      if (document.fullscreenElement === viewport) await document.exitFullscreen();
      else await viewport.requestFullscreen();
    } catch {
      if (!fullscreen) setExpanded(true);
    }
  };
  return <div className={expanded ? 'm98-renderer m98-expanded' : 'm98-renderer'} ref={renderer}>
    <div className="m98-scene-heading">
      <div><h3>{schematic ? twin?.title ?? NEUTRAL_LAYOUT.title : 'Ground-plane view'}</h3>
        <p className="m98-spatial-label">{frame?.calibrationStatus === 'calibration_rejected' ? 'Calibration invalid · schematic fallback' : (plane?.label ?? (scene ? 'Calibration unavailable' : 'Waiting for synchronized footage'))}{frame?.liveClock ? ` · Clock: ${frame.liveClock}` : ''}</p></div>
      <div className="m98-spatial-tools" aria-label="Camera controls">
        <button className="btn btn-secondary" type="button" onClick={() => { setPan(false); move('reset'); }}>Orbit 3D</button>
        <button className="btn btn-secondary" type="button" onClick={() => move('top')}>Top down</button>
        <button className="btn btn-secondary" type="button" onClick={() => setPan(!pan)} aria-pressed={pan}>Pan mode</button>
        <button className="btn btn-secondary" type="button" onClick={() => void toggleFullscreen()}>
          {fullscreen || expanded ? 'Exit fullscreen' : '3D fullscreen'}</button>
      </div>
    </div>
    <p className="m98-visually-hidden" id="m98-camera-help">Drag to orbit or pan. Use arrow keys in the viewport, + or − to zoom, T for top down and Home to reset.</p>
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
        <color attach="background" args={['#7d929d']} />
        <hemisphereLight color="#f7f4ea" groundColor="#596471" intensity={1.6} />
        <directionalLight position={[-.6, 2, .55]} intensity={1.75} color="#fff1da" />
        <directionalLight position={[.9, .65, -.7]} intensity={.65} color="#bfdcff" />
        {plane && schematic && <SceneArchitecture areas={geometryVisible ? areas : []} />}
        {plane && !schematic && <>
          <mesh position-y={-geometry.extent / 8000}>
            <bufferGeometry>
              <bufferAttribute attach="attributes-position" args={[geometry.footprint, 3]} />
              <bufferAttribute attach="index" args={[footprintTriangles, 1]} />
            </bufferGeometry>
            <meshBasicMaterial color="#628cbb" side={DoubleSide} transparent opacity={.14} depthWrite={false} />
          </mesh>
          <PathGeometry vertices={geometry.outline} color="#5a83ad" capacity={24} />
        </>}
        <PathGeometry vertices={directionalTrail} color="#fff2a6" capacity={18 * TRAIL_LIMIT + 9} ribbon />
        {heatmapMode !== 'off' && plane && (
          <SpatialConcentration sample={sample} plane={plane} heatmaps={twin?.heatmaps} mode={heatmapMode} />
        )}
        {plane && ((twin?.shapes?.length ?? 0) > 0 || (twin?.incidents?.length ?? 0) > 0) && (
          <SpatialOperationalOverlays
            shapes={twin?.shapes ?? []}
            gates={twin?.gates}
            incidents={twin?.incidents}
            revision={twin?.telemetryRevision}
            currentSeconds={twin?.currentSeconds ?? (sample ?? frame?.lastObserved)?.observation.seconds ?? 0}
            plane={plane}
            showGeometry={opsGeometryVisible}
            showIncidents={incidentsVisible}
          />
        )}
        <SpatialPeople anchors={people ? markers : []} selected={activeId} frame={frame}
          height={geometry.extent * .068} bounds={geometry.pickBounds} media={twin?.media} counts={figureCounts} select={select} />
        <Presentation frame={frame} chords={trail.length / 6} contextStatus={setLost} />
      </Canvas>
      {lost && <p className="m98-spatial-message" role="status">3D context lost. Source footage and 2D review are still available.</p>}
      {!lost && <span className="m98-presentation-state" data-presentation={frame?.liveStatus ?? frame?.status ?? 'loading'}>
        {frame?.liveStatus === 'fresh' ? 'Live observation'
          : frame?.liveStatus === 'stale' ? 'Stale observation · no extrapolation'
            : frame?.liveStatus === 'paused' ? 'Inference paused'
              : frame?.liveStatus === 'reconnecting' ? 'Reconnecting · new epoch'
                : frame?.liveStatus === 'missing' ? 'Waiting for valid observation'
                  : frame?.status === 'exact' ? 'Analyzed frame' : frame?.status === 'between' ? 'Between observations'
                    : frame?.status === 'missing' ? 'No supported observation' : 'Loading observations'}
      </span>}
      <div className="m98-camera-zoom">
        <button className="btn btn-secondary" type="button" aria-label="Zoom out" onClick={() => move('farther')}>−</button>
        <button className="btn btn-secondary" type="button" aria-label="Zoom in" onClick={() => move('closer')}>+</button>
        <button className="btn btn-secondary" type="button" onClick={() => move('reset')}>Reset view</button>
      </div>
    </div>
    <div className="m98-spatial-tools m98-layer-bar" aria-label="Spatial layers">
      <label><input type="checkbox" checked={people} onChange={event => setPeople(event.target.checked)} /> Pedestrians</label>
      <label><input type="checkbox" checked={trajectories} onChange={event => setTrajectories(event.target.checked)} /> Trajectories</label>
      <label><input type="checkbox" checked={geometryVisible} disabled={!schematic}
        onChange={event => setGeometryVisible(event.target.checked)} /> Scene areas</label>
      <label><input type="checkbox" checked={opsGeometryVisible} disabled={!twin?.shapes?.length}
        onChange={event => setOpsGeometryVisible(event.target.checked)} /> Lines &amp; zones</label>
      <label><input type="checkbox" checked={incidentsVisible} disabled={!twin?.incidents?.length}
        onChange={event => setIncidentsVisible(event.target.checked)} /> Incidents</label>
      <label>Heatmap
        <select aria-label="Heatmap mode" value={heatmapMode}
          disabled={!twin?.heatmaps && !schematic}
          onChange={event => setHeatmapMode(event.target.value as HeatmapLayerMode)}>
          <option value="off">Off</option>
          <option value="concentration">Concentration (footpoints/cell)</option>
          <option value="dwell" disabled={!twin?.heatmaps?.dwell?.some(v => v > 0)}>Dwell (person-s/cell)</option>
        </select>
      </label>
    </div>
    <div className="m98-spatial-tools m98-track-bar">
      <p>{selectedVisible ? `Track ${activeId} selected` : 'Click a pedestrian to inspect its observed path'}
        {(anchors?.length ?? 0) > MARKER_LIMIT ? ' · display limited to 1,000' : ''}.</p>
      <form onSubmit={event => { event.preventDefault(); select(Number(entry)); }}>
        <label>Track ID <input type="number" min="1" value={entry} onChange={event => setEntry(event.target.value)} /></label>
        <button className="btn btn-secondary" type="submit"
          disabled={!people || !markers.some(marker => marker.id === Number(entry))}>Select track</button>
      </form>
    </div>
    <p className="m98-spatial-disclosure"><span ref={figureCounts} />{heatmapMode === 'concentration'
      ? ' · Heatmap: artifact-wide observed footpoints per 24×14 grid cell'
      : heatmapMode === 'dwell'
        ? ' · Heatmap: artifact-wide observed person-seconds per 24×14 grid cell'
        : ''}</p>
    <p className="m98-spatial-disclosure">Muted figures hold their last-observed positions. Human dimensions are symbolic.</p>
  </div>;
}
