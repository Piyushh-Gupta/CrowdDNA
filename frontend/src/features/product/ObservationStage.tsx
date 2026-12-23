import { useEffect, useMemo, useRef, useState, type PointerEvent, type ReactNode } from 'react';
import { faUsers, faFingerprint, faGaugeHigh, faRightLeft } from '@fortawesome/free-solid-svg-icons';
import { apiClient } from '../../api/client';
import { frameEvidence, operationalPath, operationalPut, readTelemetry,
  type Artifact, type GeometryRevision, type HeatmapGrids, type OperationalTelemetry } from './operationalArchive';
import { foot, validPolygon, type Point, type Shape, type Track } from './operations';

export interface Observation {
  sequence: number;
  timestamp_s: number;
  observed_interval_s?: number | null;
  captured_at?: number;
  epoch?: number;
  playback_generation?: number;
  evidence_time_s?: number;
  evidence_frame?: number;
  width: number;
  height: number;
  sequence_step?: number;
  tracks: Track[];
  tracks_truncated?: boolean;
  heatmaps?: HeatmapGrids;
  jpeg?: string;
}

const kpiDefinitions = [
  ['Current occupancy', faUsers, 'green'],
  ['Tracked people', faFingerprint, 'blue'],
  ['Processing FPS', faGaugeHigh, 'violet'],
  ['Crossing count', faRightLeft, 'amber'],
] as const;

function OperationalKpis({ values }: { values: [ReactNode, ReactNode, ReactNode, ReactNode] }) {
  return <div className="metric-grid monitor-metrics">
    {kpiDefinitions.map(([label, icon, tone], index) => {
      const [width, height, , , paths] = icon.icon;
      return <div className="metric-card" key={label}>
        <span className={`metric-icon ${tone}`}>
          <svg className="scms-icon" aria-hidden="true" viewBox={`0 0 ${width} ${height}`}>
            {(typeof paths === 'string' ? [paths] : paths).map(path => <path key={path} d={path} />)}
          </svg>
        </span>
        <div><small>{label}</small><strong>{values[index] ?? '—'}</strong>
          {index === 3 && <em>A → B / B → A</em>}
        </div>
      </div>;
    })}
  </div>;
}

function saveScreenshot(canvas: HTMLCanvasElement) {
  canvas.toBlob(blob => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'crowddna-evidence.png';
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 2000);
  });
}

const layers = ['Tracking', 'Zones', 'Heatmap', 'Dwell heatmap', 'Trajectories', 'Direction'] as const;
type Layer = typeof layers[number];

export function ObservationStage({ observation, fresh, artifact, live = false, recorded = false, showBoxes = true, recordOperations = true, operationalLayout = true, overlayShapes, videoActions, measurements, outlook, kpis, sidebar, fallbackVideo, keepFallbackVideo = false, synchronized = false, sourceOverlay, onTelemetryChange }: {
  observation: Observation | null;
  fresh: boolean;
  artifact?: Artifact;
  live?: boolean;
  recorded?: boolean;
  showBoxes?: boolean;
  recordOperations?: boolean;
  operationalLayout?: boolean;
  overlayShapes?: Shape[];
  videoActions?: ReactNode;
  measurements?: ReactNode;
  outlook?: ReactNode;
  kpis?: [ReactNode, ReactNode, ReactNode];
  sidebar?: ReactNode;
  fallbackVideo?: ReactNode;
  keepFallbackVideo?: boolean;
  synchronized?: boolean;
  sourceOverlay?: (trackingVisible: boolean) => ReactNode;
  onTelemetryChange?: (telemetry: OperationalTelemetry, ready: boolean) => void;
}) {
  const [visible, setVisible] = useState<Layer[]>(['Tracking', 'Zones']);
  const [paused, setPaused] = useState(false);
  const [held, setHeld] = useState<Observation | null>(null);
  const [heldHeatmaps, setHeldHeatmaps] = useState<HeatmapGrids>();
  const [shapes, setShapes] = useState<Shape[]>([]);
  const [drawing, setDrawing] = useState<Shape['kind'] | null>(null);
  const [draft, setDraft] = useState<Point[]>([]);
  const [name, setName] = useState('');
  const [capacity, setCapacity] = useState(0);
  const [restricted, setRestricted] = useState(false);
  const [message, setMessage] = useState('');
  const [telemetry, setTelemetry] = useState<OperationalTelemetry>({});
  const [readVersion, setReadVersion] = useState(0);
  const revisionFloor = useRef(0);
  const [revision, setRevision] = useState<GeometryRevision | null>(null);
  const [ready, setReady] = useState(false);
  useEffect(() => {
    onTelemetryChange?.(telemetry, ready);
  }, [telemetry, ready, onTelemetryChange]);
  const [saving, setSaving] = useState(false);
  const [editing, setEditing] = useState<string | null>(null);
  const [x, setX] = useState('50');
  const [y, setY] = useState('50');
  const [saveNotice, setSaveNotice] = useState('');
  const [history, setHistory] = useState<GeometryRevision[]>([]);
  const canvas = useRef<HTMLCanvasElement>(null);
  const videoOverlay = useRef<HTMLCanvasElement>(null);
  const viewport = useRef<HTMLDivElement>(null);
  const processed = useRef(0);
  const epoch = useRef<number | undefined>(undefined);
  const generation = useRef<number | undefined>(undefined);
  const bitmap = useRef<{ jpeg: string; image: HTMLImageElement } | null>(null);
  const canvasDirtyRef = useRef(false);
  const trails = useRef(new Map<number, Point[]>());
  const previousTime = useRef<number | null>(null);
  const displayPaused = paused && !synchronized;
  const frame = displayPaused ? held : observation;
  const path = artifact ? operationalPath(artifact) : '';
  const pathRef = useRef(path);
  pathRef.current = path;
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);
  const canEdit = Boolean(path && recordOperations);
  const heatmaps = displayPaused ? heldHeatmaps : observation?.heatmaps ?? telemetry.heatmaps;
  const concentration = heatmaps?.concentration;
  const dwell = heatmaps?.dwell;
  const hasConcentration = Boolean(concentration?.some(Boolean));
  const hasDwell = Boolean(dwell?.some(Boolean));

  useEffect(() => {
    revisionFloor.current = 0;
    setTelemetry({});
    setRevision(null);
    setShapes([]);
    setReady(false);
    setPaused(false);
    setHeld(null);
    setHeldHeatmaps(undefined);
    trails.current.clear();
    processed.current = 0;
    epoch.current = undefined;
    generation.current = undefined;
    bitmap.current = null;
    if (canvasDirtyRef.current && canvas.current) {
      canvasDirtyRef.current = false;
      const ctx = canvas.current.getContext('2d');
      ctx?.clearRect(0, 0, canvas.current.width, canvas.current.height);
    }
    previousTime.current = null;
    setHistory([]);
    setSaveNotice('');
    setMessage('');
    setDrawing(null);
    setDraft([]);
    setEditing(null);
    setSaving(false);
  }, [path]);

  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    let timer = 0;
    async function read() {
      try {
        const snapshot = await readTelemetry(path, controller.signal);
        if (controller.signal.aborted || (snapshot.active?.revision ?? 0) < revisionFloor.current) return;
        setTelemetry(snapshot);
        setRevision(prior => prior?.revision === snapshot.active?.revision ? prior : snapshot.active ?? null);
        setShapes(prior => {
          const next = snapshot.active?.shapes ?? [];
          return JSON.stringify(prior) === JSON.stringify(next) ? prior : next;
        });
        setReady(true);
        setSaveNotice('');
      } catch {
        if (!controller.signal.aborted) setSaveNotice('Saved operational measurements could not be loaded.');
      } finally {
        if (live && !controller.signal.aborted) timer = window.setTimeout(read, 1000);
      }
    }
    void read();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [path, live, readVersion]);

  useEffect(() => {
    if (!observation && recorded) return;
    if (!observation || !fresh || observation.tracks_truncated) {
      trails.current.clear();
      previousTime.current = null;
      return;
    }
    if (observation.sequence === processed.current && observation.epoch === epoch.current
        && observation.playback_generation === generation.current) return;
    const step = observation.sequence_step ?? (live ? 1 : 0);
    const gap = observation.timestamp_s - (previousTime.current ?? observation.timestamp_s);
    const maxGap = Math.min(1, Math.max(0.13, (observation.observed_interval_s ?? 0.12) * 1.75));
    if (observation.epoch !== epoch.current || observation.playback_generation !== generation.current
        || (step > 0 && observation.sequence !== processed.current + step)
        || gap <= 0 || gap > maxGap) {
      trails.current.clear();
    }
    previousTime.current = observation.timestamp_s;
    epoch.current = observation.epoch;
    generation.current = observation.playback_generation;
    processed.current = observation.sequence;
    const { width, height, tracks } = observation;
    const points = new Map(tracks.map(row => [row.track_id, foot(row, width, height)]));
    for (const id of trails.current.keys()) if (!points.has(id)) trails.current.delete(id);
    for (const [id, p] of points) {
      const previous = trails.current.get(id);
      trails.current.set(id, [...(previous ?? []).slice(-19), p]);
    }
  }, [observation, fresh, live, recorded]);

  const heatGrid = visible.includes('Dwell heatmap') ? dwell : visible.includes('Heatmap') ? concentration : undefined;
  const heatLayer = useMemo(() => {
    if (!heatGrid?.some(Boolean)) return null;
    const layer = document.createElement('canvas');
    layer.width = 384;
    layer.height = 224;
    const context = layer.getContext('2d');
    if (!context) return null;
    const peak = Math.max(0.001, ...heatGrid);
    const radius = layer.width / 17;
    heatGrid.forEach((value, index) => {
      if (!value) return;
      const x = (index % 24 + 0.5) * layer.width / 24;
      const y = (Math.floor(index / 24) + 0.5) * layer.height / 14;
      const gradient = context.createRadialGradient(x, y, 0, x, y, radius);
      gradient.addColorStop(0, `rgba(255, ${87 - 24 * value / peak}, 64, ${0.65 * value / peak})`);
      gradient.addColorStop(1, 'transparent');
      context.fillStyle = gradient;
      context.fillRect(x - radius, y - radius, 2 * radius, 2 * radius);
    });
    return layer;
  }, [heatGrid]);

  useEffect(() => {
    const overlay = videoOverlay.current;
    if (!overlay) return;
    const context = overlay.getContext('2d');
    if (!context) return;
    context.clearRect(0, 0, overlay.width, overlay.height);
    if (!heatLayer || frame?.jpeg) return;
    context.drawImage(heatLayer, 0, 0);
  }, [heatLayer, fallbackVideo, frame?.jpeg]);

  useEffect(() => {
    const node = canvas.current;
    const clearCanvas = () => {
      if (!node) return;
      const ctx = node.getContext('2d');
      if (ctx) {
        ctx.clearRect(0, 0, node.width, node.height);
      }
    };
    if (!frame?.jpeg) {
      bitmap.current = null;
      if (canvasDirtyRef.current) {
        canvasDirtyRef.current = false;
        clearCanvas();
      }
      return;
    }
    const jpeg = frame.jpeg;
    let active = true;
    let paint = 0;
    const cached = bitmap.current?.jpeg === jpeg ? bitmap.current.image : null;
    if (!cached) {
      bitmap.current = null;
    }
    const image = cached ?? new Image();
    const draw = () => {
      paint = window.requestAnimationFrame(() => {
        const node = canvas.current;
        const context = node?.getContext('2d');
        if (!active || !node || !context) return;
        if (node.width !== image.naturalWidth) node.width = image.naturalWidth;
        if (node.height !== image.naturalHeight) node.height = image.naturalHeight;
        const { width: w, height: h } = node;
        const px = (point: Point): [number, number] => [point[0] * w, point[1] * h];
        context.drawImage(image, 0, 0);
        canvasDirtyRef.current = true;
        node.dataset.paintedLayers = visible.join(',');
        if (!fresh && !displayPaused) return;
        if (heatLayer) context.drawImage(heatLayer, 0, 0, w, h);
        if (visible.includes('Tracking') && showBoxes) {
          const dense = frame.tracks.length > 25;
          context.save();
          context.strokeStyle = dense ? 'rgba(115, 238, 85, 0.85)' : '#81ee53';
          context.lineWidth = dense ? 1.25 : 1.9;
          context.font = '600 11px "JetBrains Mono", monospace';
          for (const box of frame.tracks) {
            const x = box.x * w / frame.width;
            const y = box.y * h / frame.height;
            const bw = box.w * w / frame.width;
            const bh = box.h * h / frame.height;
            context.strokeRect(x, y, bw, bh);
            if (!dense) {
              const tag = `#${box.track_id}`;
              const tw = context.measureText(tag).width + 8;
              const py = Math.max(0, y - 16);
              context.fillStyle = 'rgba(18, 20, 15, 0.74)';
              context.fillRect(x, py, tw, 15);
              context.fillStyle = '#b9ff89';
              context.fillText(tag, x + 4, py + 11.5);
            }
          }
          // Compact top-left live count chip on video stage
          const chipText = dense
            ? `${frame.tracks.length} tracked (dense labels auto-hidden)`
            : `${frame.tracks.length} tracked`;
          const cw = context.measureText(chipText).width + 16;
          context.fillStyle = 'rgba(18, 20, 15, 0.76)';
          context.fillRect(10, 10, cw, 22);
          context.strokeStyle = 'rgba(115, 238, 85, 0.65)';
          context.lineWidth = 1;
          context.strokeRect(10, 10, cw, 22);
          context.fillStyle = '#e6ffda';
          context.fillText(chipText, 18, 25);
          context.restore();
        }
        if (!displayPaused && (visible.includes('Trajectories') || visible.includes('Direction'))) {
          for (const tail of trails.current.values()) {
            if (tail.length < 2) continue;
            context.strokeStyle = '#70e8c6';
            context.lineWidth = 2;
            const end = px(tail[tail.length - 1]);
            if (visible.includes('Trajectories')) {
              context.beginPath();
              context.moveTo(...px(tail[0]));
              for (const p of tail.slice(1)) context.lineTo(...px(p));
              context.stroke();
            }
            if (visible.includes('Direction')) {
              const start = px(tail[Math.max(0, tail.length - 5)]);
              const angle = Math.atan2(end[1] - start[1], end[0] - start[0]);
              if (Math.hypot(end[0] - start[0], end[1] - start[1]) < 4) continue;
              context.beginPath();
              context.moveTo(...start);
              context.lineTo(...end);
              context.lineTo(end[0] - 10 * Math.cos(angle - 0.45), end[1] - 10 * Math.sin(angle - 0.45));
              context.moveTo(...end);
              context.lineTo(end[0] - 10 * Math.cos(angle + 0.45), end[1] - 10 * Math.sin(angle + 0.45));
              context.stroke();
            }
          }
        }
        const paths = visible.includes('Zones') ? (overlayShapes ?? shapes) : [];
        for (const shape of [...paths, ...(drawing && draft.length ? [{ kind: 'draft', points: draft }] : [])]) {
          context.beginPath();
          context.moveTo(...px(shape.points[0]));
          for (const p of shape.points.slice(1)) context.lineTo(...px(p));
          context.strokeStyle = shape.kind === 'zone' && 'restricted' in shape && shape.restricted ? '#ff7467' : '#5588f1';
          context.lineWidth = 3;
          if (shape.kind === 'zone') {
            context.closePath();
            context.fillStyle = '#5588f126';
            context.fill();
          }
          context.stroke();
          for (const p of shape.points) {
            context.fillStyle = context.strokeStyle;
            context.fillRect(p[0] * w - 3, p[1] * h - 3, 6, 6);
          }
        }
        if (live && frame.captured_at && !displayPaused) {
          node.dataset.displayMs = String(Math.max(0, Date.now() - frame.captured_at * 1000));
          node.dataset.observation = String(frame.sequence);
        }
      });
    };
    if (cached) draw();
    else {
      image.onload = () => {
        if (!active) return;
        bitmap.current = { jpeg, image };
        draw();
      };
      image.src = `data:image/jpeg;base64,${jpeg}`;
    }
    return () => { active = false; window.cancelAnimationFrame(paint); };
  }, [frame, visible, drawing, draft, shapes, overlayShapes, showBoxes, fresh, displayPaused, live, heatLayer]);

  async function revise(next: Shape[]) {
    const expectedPath = path;
    if (!expectedPath) return null;
    setSaving(true);
    try {
      const saved = await operationalPut<GeometryRevision>(expectedPath + '/geometry', {
        expected_revision: revision?.revision ?? null, shapes: next,
      });
      if (!mountedRef.current || pathRef.current !== expectedPath) return null;
      if (saved.revision !== revision?.revision) {
        revisionFloor.current = saved.revision;
        setTelemetry({});
        setRevision(saved);
        setShapes(saved.shapes);
      }
      setReadVersion(version => version + 1);
      setMessage(`Geometry revision ${saved.revision} saved.`);
      return saved;
    } catch (error) {
      if (!mountedRef.current || pathRef.current !== expectedPath) return null;
      setMessage(error instanceof Error ? error.message : 'Geometry could not be saved.');
      return null;
    } finally {
      if (mountedRef.current && pathRef.current === expectedPath) {
        setSaving(false);
      }
    }
  }

  async function addShape(points: Point[]) {
    const id = editing ?? crypto.randomUUID();
    const label = name.trim() || `${drawing === 'line' ? 'Line' : 'Zone'} ${shapes.length + 1}`;
    let shape: Shape;
    if (drawing === 'line' && points.length === 2 && Math.hypot(points[0][0] - points[1][0], points[0][1] - points[1][1]) >= 0.016) {
      shape = { id, name: label, kind: 'line', points: [points[0], points[1]] };
    } else if (drawing === 'zone' && validPolygon(points)) {
      shape = { id, name: label, kind: 'zone', points, capacity, restricted };
    } else {
      setMessage('Use distinct endpoints or a simple polygon with at least three vertices.');
      return;
    }
    if (!await revise(editing ? shapes.map(prior => prior.id === editing ? shape : prior) : [...shapes, shape])) return;
    setDrawing(null);
    setDraft([]);
    setName('');
    setEditing(null);
  }

  function addPoint(event: PointerEvent<HTMLCanvasElement>) {
    if (!drawing || saving || !frame?.jpeg) return;
    const bounds = event.currentTarget.getBoundingClientRect();
    const point: Point = [(event.clientX - bounds.left) / bounds.width, (event.clientY - bounds.top) / bounds.height];
    addVertex(point);
  }

  function addVertex(point: Point) {
    setDraft([...draft, point].slice(0, drawing === 'line' ? 2 : 24));
  }

  function prepare(kind: Shape['kind'], shape?: Shape) {
    setEditing(shape?.id ?? null);
    setDrawing(kind);
    setDraft(shape ? [...shape.points] : []);
    setName(shape?.name ?? '');
    setCapacity(shape?.kind === 'zone' ? shape.capacity : 0);
    setRestricted(shape?.kind === 'zone' && shape.restricted);
  }

  async function bookmark() {
    const expectedPath = path;
    if (!expectedPath || !frame?.jpeg) return;
    setSaving(true);
    try {
      const id = crypto.randomUUID();
      await operationalPut(expectedPath + '/bookmarks', { id, expected_revision: revision?.revision ?? null,
        frame: frame.evidence_frame ?? frame.sequence, time: frame.evidence_time_s ?? frame.timestamp_s, epoch: frame.epoch ?? 0 });
      if (!mountedRef.current || pathRef.current !== expectedPath) return;
      setMessage('Bookmark saved. Attaching frame evidence…');
      const jpeg = await frameEvidence(frame.jpeg);
      if (!mountedRef.current || pathRef.current !== expectedPath) return;
      await operationalPut(expectedPath + '/incidents/' + id + '/evidence', jpeg);
      if (!mountedRef.current || pathRef.current !== expectedPath) return;
      setReadVersion(version => version + 1);
      setMessage('Bookmark and frame evidence saved.');
    } catch (error) {
      if (!mountedRef.current || pathRef.current !== expectedPath) return;
      setMessage(error instanceof Error ? error.message : 'Bookmark could not be completed.');
    } finally {
      if (mountedRef.current && pathRef.current === expectedPath) {
        setSaving(false);
      }
    }
  }

  async function fullscreen() {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await viewport.current?.requestFullscreen();
    } catch {
      setSaveNotice('Native fullscreen is unavailable in this browser context.');
    }
  }

  async function loadHistory() {
    const expectedPath = path;
    if (!expectedPath) return;
    try {
      const data = await apiClient.get<{ revisions?: GeometryRevision[] }>(expectedPath + '?history=true');
      if (!mountedRef.current || pathRef.current !== expectedPath) return;
      setHistory(data.revisions ?? []);
      setMessage(data.revisions?.length ? 'Geometry history loaded.' : 'There are no saved revisions.');
    } catch {
      if (!mountedRef.current || pathRef.current !== expectedPath) return;
      setMessage('Geometry history could not be loaded.');
    }
  }

  const heatmap = visible.includes('Heatmap') || visible.includes('Dwell heatmap');
  const alerts = telemetry.alerts ?? telemetry.incidents?.filter(row => row.origin === 'server' && /capacity|restricted/i.test(row.type)) ?? [];
  const zones = shapes.filter(shape => shape.kind === 'zone');
  const crossings = telemetry.run?.metrics.filter(metric => shapes.some(shape => shape.id === metric.shape_id && shape.kind === 'line'));
  const crossingValues = crossings?.length
    ? `${crossings.reduce((sum, row) => sum + row.forward, 0)} / ${crossings.reduce((sum, row) => sum + row.reverse, 0)}`
    : null;
  return <section className={operationalLayout ? 'm96-stage live-grid' : 'surface-panel live-panel m96-stage'} aria-label="Observation workspace">
    {operationalLayout && alerts[0] && fresh && <div className="live-capacity-alert" role="status">
      <strong>{alerts[0].type}</strong> · {alerts[0].shape} · {alerts[0].time.toFixed(2)} s
    </div>}
    {operationalLayout && <div className="monitor-kpi-area">
      <OperationalKpis values={[...(kpis ?? [null, null, null]), crossingValues]} />
    </div>}
    <div className={operationalLayout ? 'video-panel' : undefined}>
    <div className="m96-stage-heading"><div><strong>{recorded ? 'Recorded footage' : live ? 'Stream preview' : 'Processing preview'}</strong>
      <span role="status">{displayPaused ? 'Display paused' : recorded ? 'Source playback' : live ? fresh ? 'Live / fresh' : frame ? 'STALE' : 'Awaiting first observation' : 'Provisional'}</span></div>
      {operationalLayout && <div className="video-switch" aria-label="Video mode">
        <button type="button" className="video-mode" aria-pressed={!heatmap}
          onClick={() => setVisible(prior => prior.filter(layer => !layer.endsWith('eatmap')))}>{synchronized ? 'Video' : 'Live'}</button>
        <button type="button" className="video-mode" aria-pressed={visible.includes('Heatmap')} disabled={!hasConcentration}
          onClick={() => setVisible(prior => [...prior.filter(layer => !layer.endsWith('eatmap')), 'Heatmap'])}>Heatmap</button>
      </div>}
    </div>
    <div className="m96-viewport" ref={viewport}>
      <div className="m96-frame">
        <canvas ref={canvas} data-testid={live ? 'live-preview' : 'upload-preview'} aria-label="Synchronized frame and overlays"
          aria-hidden={!frame?.jpeg} hidden={!frame?.jpeg} onPointerDown={addPoint} className={drawing ? 'm96-drawing' : ''} />
        {keepFallbackVideo && <div hidden={Boolean(frame?.jpeg)}>{fallbackVideo}</div>}
        {!keepFallbackVideo && !frame?.jpeg && (fallbackVideo ?? <div className="m96-signal"><span>◎</span><p>Waiting for video</p></div>)}
        {!frame?.jpeg && fallbackVideo && heatLayer && (
          <canvas ref={videoOverlay} width={heatLayer.width} height={heatLayer.height}
            className="monitor-video-heatmap" data-painted-layers={visible.join(',')} aria-hidden="true" />
        )}
        {sourceOverlay?.(visible.includes('Tracking'))}
      </div>
    </div>
    <div className="m96-tools control-bar">
      {videoActions}
      {!synchronized && <button type="button" className={`btn btn-secondary btn-sm ${paused ? 'monitor-resume' : 'monitor-pause'}`} disabled={!frame?.jpeg} onClick={() => {
        setHeld(paused ? null : observation);
        setHeldHeatmaps(paused ? undefined : heatmaps);
        setPaused(!paused);
      }}>{paused ? 'Resume preview' : 'Pause preview'}</button>}
      <button type="button" className="btn btn-secondary btn-sm" disabled={!frame?.jpeg && !fallbackVideo} onClick={() => void fullscreen()}>Fullscreen</button>
      <button type="button" className="btn btn-secondary btn-sm" disabled={!frame?.jpeg && !synchronized} onClick={() => {
        if (frame?.jpeg && canvas.current) saveScreenshot(canvas.current);
        else {
          const video = viewport.current?.querySelector('video');
          if (!video?.videoWidth || video.readyState < 2) return;
          const screenshot = document.createElement('canvas');
          screenshot.width = video.videoWidth;
          screenshot.height = video.videoHeight;
          screenshot.getContext('2d')?.drawImage(video, 0, 0);
          saveScreenshot(screenshot);
        }
      }}>Screenshot</button>
      <button type="button" className="btn btn-secondary btn-sm" aria-pressed={!visible.length} onClick={() => setVisible(visible.length ? [] : ['Tracking', 'Zones'])}>Clean video</button>
      {frame && <small>{frame.timestamp_s.toFixed(2)} s {live ? 'session time' : 'source time'}</small>}
    </div>
    {operationalLayout && <details className="overlay-disclosure"><summary>Overlays</summary>
      <div className="m96-tools" aria-label="Preview overlays">{layers.filter(layer => layer !== 'Heatmap').map(layer =>
        <button key={layer} type="button" className="btn btn-secondary btn-sm" disabled={layer === 'Dwell heatmap' ? !hasDwell : !frame?.jpeg} aria-pressed={visible.includes(layer)} onClick={() =>
          setVisible(prior => prior.includes(layer) ? prior.filter(item => item !== layer) :
            [...prior.filter(item => !(layer.endsWith('eatmap') && item.endsWith('eatmap'))), layer])}>{layer}</button>)}</div>
    </details>}
    {!operationalLayout && <div className="m96-tools" aria-label="Preview overlays">
      {layers.map(layer => <button type="button" className="btn btn-secondary btn-sm"
        disabled={layer === 'Heatmap' ? !hasConcentration : layer === 'Dwell heatmap' ? !hasDwell : !frame?.jpeg}
        aria-pressed={visible.includes(layer)} key={layer} onClick={() =>
        setVisible(prior => prior.includes(layer) ? prior.filter(it => it !== layer) : [
          ...prior.filter(item => !(layer.endsWith('eatmap') && item.endsWith('eatmap'))), layer,
        ])}>{layer}</button>)}
    </div>}
    </div>
    {operationalLayout && <aside className="live-side">
      <section className="panel monitor-side-panel"><h2>Recent alerts</h2><p>Operational alerts from server measurements.</p>
        {alerts.length ? <ul className="m96-event-list">{alerts.slice(0, 6).map(row =>
          <li key={row.id}>{row.shape} · {row.type} · {row.time.toFixed(2)} s</li>)}</ul> : <p className="empty-state">No operational alerts.</p>}
      </section>
      <section className="panel monitor-side-panel"><h2>Zone occupancy</h2><p>Current counts within configured zones.</p>
        {zones.length ? <ul className="m96-event-list">{zones.map(zone => <li key={zone.id}>{zone.name} · {
          fresh ? telemetry.run?.metrics.find(metric => metric.shape_id === zone.id)?.occupancy ?? '—' : '—'}</li>)}</ul>
          : <p className="empty-state">No zones configured.</p>}
      </section>
      {sidebar}
    </aside>}
    {saveNotice && <p role="status">{saveNotice}</p>}
    {outlook}
    {path && <details className="m96-geometry">
      <summary>{operationalLayout ? 'Safety geometry · Counting lines and zones (Experimental)' : 'Counting lines and zones (Experimental)'}</summary>
      <div className="geometry-scroll" tabIndex={0} aria-label="Geometry editor">
      {revision && <p>Revision {revision.revision} · {revision.author} · {new Date(revision.created_at * 1000).toLocaleString()}</p>}
      {canEdit && <div className="m96-tools">
        <button type="button" className="btn btn-secondary btn-sm" disabled={!ready || saving || shapes.length >= 12} onClick={() => prepare('line')}>Draw line</button>
        <button type="button" className="btn btn-secondary btn-sm" disabled={!ready || saving || shapes.length >= 12} onClick={() => prepare('zone')}>Draw zone</button>
        <button type="button" className="btn btn-secondary btn-sm" disabled={!ready || saving || !frame || (!fresh && !paused)} onClick={() => void bookmark()}>Bookmark frame</button>
      </div>}
      <button type="button" className="btn btn-secondary btn-sm" disabled={!revision} onClick={() => void loadHistory()}>Geometry history</button>
      {!!history.length && <ol aria-label="Saved geometry revisions">{history.map(row =>
        <li key={row.revision}>Revision {row.revision} · {row.author} · {row.shapes.map(shape => shape.name).join(', ') || 'Empty geometry'}
          {canEdit && row.revision !== revision?.revision && <button type="button" className="btn btn-secondary btn-sm"
            disabled={saving} onClick={() => void revise(row.shapes)}>Restore revision {row.revision}</button>}</li>)}</ol>}
      {canEdit && drawing && <fieldset className="m96-editor" disabled={saving}>
        <legend>{editing ? 'Edit' : 'Draw'} {drawing}</legend>
        <p>Choose points on the video or enter coordinates from its top-left corner.</p>
        <label>Name <input value={name} maxLength={48} onChange={event => setName(event.target.value)} /></label>
        <label>Horizontal (%) <input type="number" min="0" max="100" step="0.1" value={x} onChange={event => setX(event.target.value)} /></label>
        <label>Vertical (%) <input type="number" min="0" max="100" step="0.1" value={y} onChange={event => setY(event.target.value)} /></label>
        <button type="button" className="btn btn-secondary btn-sm"
          disabled={!x || !y || !Number.isFinite(Number(x)) || !Number.isFinite(Number(y)) || Number(x) < 0 || Number(x) > 100 ||
            Number(y) < 0 || Number(y) > 100 || draft.length >= (drawing === 'line' ? 2 : 24)}
          onClick={() => addVertex([Number(x) / 100, Number(y) / 100])}>Add coordinate</button>
        <ol aria-label="Geometry vertices">{draft.map(([horizontal, vertical], i) =>
          <li key={i}>{(100 * horizontal).toFixed(1)}%, {(100 * vertical).toFixed(1)}%
            <button type="button" className="btn btn-secondary btn-sm" aria-label={`Remove vertex ${i + 1}`}
              onClick={() => setDraft(draft.filter((_, index) => index !== i))}>Remove</button></li>)}</ol>
        {drawing === 'zone' && <>
          <label>Capacity (0 disables) <input type="number" min="0" max="10000" value={capacity} onChange={event => setCapacity(Math.floor(Math.max(0, Math.min(10000, event.target.valueAsNumber || 0))))} /></label>
          <label><input type="checkbox" checked={restricted} onChange={event => setRestricted(event.target.checked)} /> Restricted zone</label>
        </>}
        <button type="button" className="btn btn-primary btn-sm" disabled={drawing === 'line' ? draft.length !== 2 : draft.length < 3}
          onClick={() => void addShape(draft)}>{drawing === 'line' ? 'Save line' : 'Save polygon'}</button>
        <button type="button" className="btn btn-secondary btn-sm" onClick={() => setDraft(draft.slice(0, -1))}>Undo point</button>
        <button type="button" className="btn btn-secondary btn-sm" onClick={() => { setDrawing(null); setDraft([]); }}>Cancel drawing</button>
      </fieldset>}
      {message && <p role="status">{message}</p>}
      {revision && shapes.length > 0 && <p>{telemetry.run
        ? `${telemetry.run.observations} analyzed observations${telemetry.run.omitted_incidents ? ` · ${telemetry.run.omitted_incidents} events beyond retention` : ''}`
        : 'Waiting for server measurements'}</p>}
      {shapes.map(shape => {
        const value = telemetry.run?.metrics.find(metric => metric.shape_id === shape.id);
        return <div className="m96-shape" key={shape.id}><strong>{shape.name}</strong><span>{shape.kind === 'line'
          ? `A → B ${value?.forward ?? '—'} · B → A ${value?.reverse ?? '—'}`
          : `Occupancy ${(fresh || !live) ? value?.occupancy ?? '—' : '—'} · ${value?.person_seconds.toFixed(1) ?? '—'} person-s · ${value?.entries_60s ?? '—'} entries / ${value?.exits_60s ?? '—'} exits in last source minute`}</span>
          {canEdit && <div className="m96-tools">
            <button type="button" className="btn btn-secondary btn-sm" disabled={saving} onClick={() => prepare(shape.kind, shape)}>Edit {shape.name}</button>
            <button type="button" className="btn btn-secondary btn-sm" disabled={saving}
              onClick={() => void revise(shapes.filter(item => item !== shape))}>Remove {shape.name}</button>
          </div>}</div>;
      })}
      {Boolean(telemetry.incidents?.length) && <ul className="m96-event-list">{telemetry.incidents?.slice(0, 6).map(row => <li key={row.id}>{row.time.toFixed(2)} s · {row.shape} · {row.type}</li>)}</ul>}
      </div>
    </details>}
    {measurements}
  </section>;
}
