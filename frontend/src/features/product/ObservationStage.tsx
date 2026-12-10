import { useEffect, useRef, useState, type PointerEvent } from 'react';
import { apiClient } from '../../api/client';
import { frameEvidence, operationalPath, operationalPut, readTelemetry,
  type Artifact, type GeometryRevision, type OperationalTelemetry } from './operationalArchive';
import { foot, validPolygon, type Point, type Shape, type Track } from './operations';

export interface Observation {
  sequence: number;
  timestamp_s: number;
  observed_interval_s?: number | null;
  captured_at?: number;
  epoch?: number;
  width: number;
  height: number;
  sequence_step?: number;
  tracks: Track[];
  tracks_truncated?: boolean;
  jpeg?: string;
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

export function ObservationStage({ observation, fresh, artifact, live = false, recorded = false, showBoxes = true, recordOperations = true }: {
  observation: Observation | null;
  fresh: boolean;
  artifact?: Artifact;
  live?: boolean;
  recorded?: boolean;
  showBoxes?: boolean;
  recordOperations?: boolean;
}) {
  const [visible, setVisible] = useState<Layer[]>(['Tracking', 'Zones']);
  const [paused, setPaused] = useState(false);
  const [held, setHeld] = useState<Observation | null>(null);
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
  const [saving, setSaving] = useState(false);
  const [editing, setEditing] = useState<string | null>(null);
  const [x, setX] = useState('50');
  const [y, setY] = useState('50');
  const [saveNotice, setSaveNotice] = useState('');
  const [history, setHistory] = useState<GeometryRevision[]>([]);
  const canvas = useRef<HTMLCanvasElement>(null);
  const viewport = useRef<HTMLDivElement>(null);
  const processed = useRef(0);
  const epoch = useRef<number | undefined>(undefined);
  const bitmap = useRef<{ jpeg: string; image: HTMLImageElement } | null>(null);
  const trails = useRef(new Map<number, Point[]>());
  const previousTime = useRef<number | null>(null);
  const frame = paused ? held : observation;
  const path = artifact ? operationalPath(artifact) : '';
  const canEdit = Boolean(path && recordOperations);
  const concentration = telemetry.grids?.concentration;
  const dwell = telemetry.grids?.dwell;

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
    if (!observation || !fresh || observation.tracks_truncated) {
      trails.current.clear();
      previousTime.current = null;
      return;
    }
    if (observation.sequence === processed.current && observation.epoch === epoch.current) return;
    const step = observation.sequence_step ?? (live ? 1 : 0);
    const gap = observation.timestamp_s - (previousTime.current ?? observation.timestamp_s);
    const maxGap = Math.min(1, Math.max(0.13, (observation.observed_interval_s ?? 0.12) * 1.75));
    if (observation.epoch !== epoch.current || (step > 0 && observation.sequence !== processed.current + step)
        || gap <= 0 || gap > maxGap) {
      trails.current.clear();
    }
    previousTime.current = observation.timestamp_s;
    epoch.current = observation.epoch;
    processed.current = observation.sequence;
    const { width, height, tracks } = observation;
    const points = new Map(tracks.map(row => [row.track_id, foot(row, width, height)]));
    for (const id of trails.current.keys()) if (!points.has(id)) trails.current.delete(id);
    for (const [id, p] of points) {
      const previous = trails.current.get(id);
      trails.current.set(id, [...(previous ?? []).slice(-19), p]);
    }
  }, [observation, fresh, live]);

  useEffect(() => {
    if (!frame?.jpeg) {
      bitmap.current = null;
      return;
    }
    const jpeg = frame.jpeg;
    let active = true;
    let paint = 0;
    const cached = bitmap.current?.jpeg === jpeg ? bitmap.current.image : null;
    const image = cached ?? new Image();
    const draw = () => {
      paint = window.requestAnimationFrame(() => {
        const node = canvas.current;
        const context = node?.getContext('2d');
        if (!active || !node || !context) return;
        node.width = image.naturalWidth;
        node.height = image.naturalHeight;
        const { width: w, height: h } = node;
        const px = (point: Point): [number, number] => [point[0] * w, point[1] * h];
        context.drawImage(image, 0, 0);
        node.dataset.paintedLayers = visible.join(',');
        if (!fresh && !paused) return;
        if ((visible.includes('Heatmap') || visible.includes('Dwell heatmap')) && !paused) {
          const grid = (visible.includes('Dwell heatmap') ? dwell : concentration) ?? [];
          const peak = Math.max(0.001, ...grid);
          grid.forEach((value, index) => {
            if (!value) return;
            const x = (index % 24 + 0.5) * w / 24;
            const y = (Math.floor(index / 24) + 0.5) * h / 14;
            const radius = w / 17;
            const gradient = context.createRadialGradient(x, y, 0, x, y, radius);
            gradient.addColorStop(0, `rgba(255, ${170 - 100 * value / peak}, 12, ${0.65 * value / peak})`);
            gradient.addColorStop(1, 'transparent');
            context.fillStyle = gradient;
            context.fillRect(x - radius, y - radius, 2 * radius, 2 * radius);
          });
        }
        if (visible.includes('Tracking') && showBoxes) {
          const dense = frame.tracks.length > 25;
          context.save();
          context.strokeStyle = dense ? 'rgba(248, 191, 53, 0.86)' : '#ffcf4d';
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
              context.fillStyle = '#ffdb76';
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
          context.strokeStyle = 'rgba(248, 191, 53, 0.6)';
          context.lineWidth = 1;
          context.strokeRect(10, 10, cw, 22);
          context.fillStyle = '#fef3c7';
          context.fillText(chipText, 18, 25);
          context.restore();
        }
        if (!paused && (visible.includes('Trajectories') || visible.includes('Direction'))) {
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
        const paths = visible.includes('Zones') ? shapes : [];
        for (const shape of [...paths, ...(drawing && draft.length ? [{ kind: 'draft', points: draft }] : [])]) {
          context.beginPath();
          context.moveTo(...px(shape.points[0]));
          for (const p of shape.points.slice(1)) context.lineTo(...px(p));
          context.strokeStyle = shape.kind === 'zone' && 'restricted' in shape && shape.restricted ? '#ff7467' : '#ffcb39';
          context.lineWidth = 3;
          if (shape.kind === 'zone') {
            context.closePath();
            context.fillStyle = '#ffcb3926';
            context.fill();
          }
          context.stroke();
          for (const p of shape.points) {
            context.fillStyle = context.strokeStyle;
            context.fillRect(p[0] * w - 3, p[1] * h - 3, 6, 6);
          }
        }
        if (live && frame.captured_at && !paused) {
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
  }, [frame, visible, drawing, draft, shapes, showBoxes, fresh, paused, live, concentration, dwell]);

  async function revise(next: Shape[]) {
    setSaving(true);
    try {
      const saved = await operationalPut<GeometryRevision>(path + '/geometry', {
        expected_revision: revision?.revision ?? null, shapes: next,
      });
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
      setMessage(error instanceof Error ? error.message : 'Geometry could not be saved.');
      return null;
    } finally {
      setSaving(false);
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
    if (!frame?.jpeg) return;
    setSaving(true);
    try {
      const id = crypto.randomUUID();
      await operationalPut(path + '/bookmarks', { id, expected_revision: revision?.revision ?? null,
        frame: frame.sequence, time: frame.timestamp_s, epoch: frame.epoch ?? 0 });
      setMessage('Bookmark saved. Attaching frame evidence…');
      const jpeg = await frameEvidence(frame.jpeg);
      await operationalPut(path + '/incidents/' + id + '/evidence', jpeg);
      setReadVersion(version => version + 1);
      setMessage('Bookmark and frame evidence saved.');
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Bookmark could not be completed.');
    } finally {
      setSaving(false);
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
    try {
      const data = await apiClient.get<{ revisions?: GeometryRevision[] }>(path + '?history=true');
      setHistory(data.revisions ?? []);
      setMessage(data.revisions?.length ? 'Geometry history loaded.' : 'There are no saved revisions.');
    } catch {
      setMessage('Geometry history could not be loaded.');
    }
  }

  return <section className="surface-panel live-panel m96-stage" aria-label="Observation workspace">
    <div className="m96-stage-heading"><strong>{recorded ? 'Recorded footage' : live ? 'Stream preview' : 'Processing preview'}</strong>
      <span role="status">{paused ? 'Display paused' : recorded ? 'Source playback' : live ? fresh ? 'Live / fresh' : frame ? 'STALE' : 'Awaiting first observation' : 'Provisional'}</span></div>
    <div className="m96-viewport" ref={viewport}>
      <div className="m96-frame">
        <canvas ref={canvas} data-testid={live ? 'live-preview' : 'upload-preview'} aria-label="Synchronized frame and overlays"
          aria-hidden={!frame?.jpeg} hidden={!frame?.jpeg} onPointerDown={addPoint} className={drawing ? 'm96-drawing' : ''} />
        {!frame?.jpeg && <div className="m96-signal"><span>◎</span><p>Waiting for video</p></div>}
      </div>
    </div>
    <div className="m96-tools">
      <button type="button" className="btn btn-secondary btn-sm" disabled={!frame?.jpeg} onClick={() => { setHeld(paused ? null : observation); setPaused(!paused); }}>{paused ? 'Resume preview' : 'Pause preview'}</button>
      <button type="button" className="btn btn-secondary btn-sm" disabled={!frame?.jpeg} onClick={() => void fullscreen()}>Fullscreen</button>
      <button type="button" className="btn btn-secondary btn-sm" disabled={!frame?.jpeg} onClick={() => { if (canvas.current) saveScreenshot(canvas.current); }}>Screenshot</button>
      <button type="button" className="btn btn-secondary btn-sm" aria-pressed={!visible.length} onClick={() => setVisible(visible.length ? [] : ['Tracking', 'Zones'])}>Clean video</button>
      {frame && <small>{frame.timestamp_s.toFixed(2)} s {live ? 'session time' : 'source time'}</small>}
    </div>
    <div className="m96-tools" aria-label="Preview overlays">
      {layers.map(layer => <button type="button" className="btn btn-secondary btn-sm" aria-pressed={visible.includes(layer)} key={layer} onClick={() =>
        setVisible(prior => prior.includes(layer) ? prior.filter(it => it !== layer) : [
          ...prior.filter(item => !(layer.endsWith('eatmap') && item.endsWith('eatmap'))), layer,
        ])}>{layer}</button>)}
    </div>
    {saveNotice && <p role="status">{saveNotice}</p>}
    {path && <details className="m96-geometry">
      <summary>Counting lines and zones (Experimental)</summary>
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
    </details>}
  </section>;
}
