import { useEffect, useRef, useState, type KeyboardEvent, type MouseEvent, type PointerEvent, type RefObject } from 'react';
import type { SpatialFrame } from './spatialPlayback';
import type { Track } from './operations';
import { MAX_SCENE_AREAS, MAX_SCENE_POINTS, SURFACES, surfaceColors,
  type SceneArea, type SceneLayout, type ScenePoint } from './twinGeometry';

export function hitTestTrackBox(boxes: readonly Track[], x: number, y: number): Track | undefined {
  let best: Track | undefined;
  let bestArea = Infinity;
  for (const box of boxes) {
    if (x >= box.x && x <= box.x + box.w && y >= box.y && y <= box.y + box.h) {
      const area = box.w * box.h;
      if (area < bestArea) {
        bestArea = area;
        best = box;
      }
    }
  }
  return best;
}

const pointString = (points: ScenePoint[]) => points.map(point => point.map(value => value * 1000).join(',')).join(' ');
const unit = (value: number) => Math.max(0, Math.min(1, Math.round(value * 10_000) / 10_000));

interface DraftProps {
  layout: SceneLayout;
  selectedArea: string | null;
  setLayout: (layout: SceneLayout) => void;
  selectArea: (id: string | null) => void;
}

export function SceneFootageOverlay({ layout, selectedArea, setLayout, selectArea, editing, width, height, exact, motion,
  media, trackId, showTracks = true, onSelectTrack }: DraftProps & {
  editing: boolean; width: number; height: number; exact?: SpatialFrame; trackId?: number; showTracks?: boolean;
  media?: RefObject<HTMLVideoElement | null>; motion?: readonly [SpatialFrame, SpatialFrame];
  onSelectTrack?: (id: number) => void;
}) {
  const svg = useRef<SVGGElement>(null);
  const trackCanvas = useRef<HTMLCanvasElement>(null);
  const motionMarker = useRef<SVGCircleElement>(null);
  const drag = useRef<{ id: string; index: number; pointer: number } | null>(null);
  const selected = layout.areas.find(area => area.id === selectedArea);
  const box = exact?.boxes.find(item => item.track_id === trackId);
  useEffect(() => {
    const canvas = trackCanvas.current;
    const context = canvas?.getContext('2d');
    if (!canvas || !context) return;
    context.clearRect(0, 0, canvas.width, canvas.height);
    if (editing || !showTracks || !exact?.boxes.length) return;
    context.save();
    context.strokeStyle = exact.boxes.length > 40 ? 'rgba(116, 232, 128, 0.52)' : 'rgba(116, 232, 128, 0.72)';
    context.lineWidth = exact.boxes.length > 40 ? 1.25 : 1.75;
    for (const item of exact.boxes) {
      if (item.track_id === trackId) continue;
      context.strokeRect(item.x, item.y, item.w, item.h);
    }
    context.restore();
  }, [editing, showTracks, exact, trackId, width, height]);
  useEffect(() => {
    const video = media?.current, marker = motionMarker.current;
    if (!video || !marker || editing || exact || !motion || trackId === undefined) return;
    const [first, next] = motion;
    const a = first.observation.tracks.find(track => track.track_id === trackId)?.point;
    const b = next.observation.tracks.find(track => track.track_id === trackId)?.point;
    if (!a || !b) return;
    const place = (seconds: number) => {
      const progress = (seconds * 1e6 - first.media_us) / (next.media_us - first.media_us);
      const visible = progress > 0 && progress < 1 && !video.seeking;
      marker.setAttribute('visibility', visible ? 'visible' : 'hidden');
      if (visible) marker.setAttribute('transform',
        `translate(${(a.u + (b.u - a.u) * progress) * 1000} ${(a.v + (b.v - a.v) * progress) * 1000})`);
    };
    place(video.currentTime);
    let callback = video.requestVideoFrameCallback(function paint(_, metadata) {
      place(metadata.mediaTime);
      callback = video.requestVideoFrameCallback(paint);
    });
    return () => {
      video.cancelVideoFrameCallback(callback);
      marker.setAttribute('visibility', 'hidden');
    };
  }, [media, motion, trackId, exact, editing]);
  const coordinate = (event: PointerEvent<SVGElement>): ScenePoint | undefined => {
    const transform = typeof svg.current?.getScreenCTM === 'function' ? svg.current.getScreenCTM() : null;
    if (!transform) return;
    const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(transform.inverse());
    if (p.x < 0 || p.y < 0 || p.x > 1000 || p.y > 1000) return;
    return [unit(p.x / 1000), unit(p.y / 1000)];
  };
  const updatePoints = (id: string, index: number, point: ScenePoint) => {
    setLayout({ ...layout, areas: layout.areas.map(area => area.id === id
      ? { ...area, points: area.points.map((vertex, i) => i === index ? point : vertex) } : area) });
  };
  const move = (event: KeyboardEvent<SVGCircleElement>, index: number, point: ScenePoint) => {
    if (!selected || !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
    event.preventDefault();
    const step = event.shiftKey ? .02 : .005;
    const x = event.key === 'ArrowLeft' ? -step : event.key === 'ArrowRight' ? step : 0;
    const y = event.key === 'ArrowUp' ? -step : event.key === 'ArrowDown' ? step : 0;
    updatePoints(selected.id, index, [unit(point[0] + x), unit(point[1] + y)]);
  };
  const handleOverlayClick = (event: MouseEvent<SVGSVGElement>) => {
    if (editing || !onSelectTrack || !exact?.boxes.length) return;
    const point = coordinate(event as unknown as PointerEvent<SVGElement>);
    let px: number;
    let py: number;
    if (point) {
      px = point[0] * width;
      py = point[1] * height;
    } else {
      const rect = event.currentTarget.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      px = ((event.clientX - rect.left) / rect.width) * width;
      py = ((event.clientY - rect.top) / rect.height) * height;
    }
    const hit = hitTestTrackBox(exact.boxes, px, py);
    if (hit) {
      event.stopPropagation();
      onSelectTrack(hit.track_id);
    }
  };

  return <div className={editing ? 'twin-source-overlay is-editing' : 'twin-source-overlay'}>
    {!editing && <canvas ref={trackCanvas} width={width} height={height}
      style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }} aria-hidden="true" />}
    <svg viewBox={`0 0 ${width} ${height}`}
      data-testid="scene-footage-overlay"
      aria-label={editing ? 'Scene geometry over source footage' : 'Selected identity on source footage'}
      style={!editing && onSelectTrack && exact?.boxes.length ? { pointerEvents: 'all', cursor: 'pointer' } : undefined}
      onClick={handleOverlayClick}
      onPointerDown={event => {
        if (!editing || !selected || selected.points.length >= MAX_SCENE_POINTS || event.button !== 0) return;
        const point = coordinate(event);
        if (point) setLayout({ ...layout, areas: layout.areas.map(area => area.id === selected.id
          ? { ...area, points: [...area.points, point] } : area) });
      }}
      onPointerMove={event => {
        const active = drag.current;
        if (active?.pointer !== event.pointerId) return;
        const point = coordinate(event);
        if (point) updatePoints(active.id, active.index, point);
      }}
      onLostPointerCapture={() => { drag.current = null; }}>
      <g ref={svg} transform={`scale(${width / 1000} ${height / 1000})`}>
      {editing && layout.areas.map(area => (
        <polygon key={area.id} data-area={area.name} points={pointString(area.points)}
          fill={surfaceColors[area.kind]} fillOpacity={area.id === selectedArea ? .37 : .16}
          stroke={area.id === selectedArea ? '#f7df8a' : '#fff'} vectorEffect="non-scaling-stroke"
          onPointerDown={event => {
            if (area.id === selectedArea || selected && selected.points.length < 3) return;
            event.stopPropagation();
            selectArea(area.id);
          }} />
      ))}
      {editing && selected?.points.map((point, i) => (
        <circle key={i} cx={point[0] * 1000} cy={point[1] * 1000} r={11} fill="#f7df8a" stroke="#28292b"
          tabIndex={0} aria-label={`Move vertex ${i + 1}`} onKeyDown={event => move(event, i, point)}
          onPointerDown={event => {
            event.stopPropagation();
            event.currentTarget.setPointerCapture(event.pointerId);
            drag.current = { id: selected.id, index: i, pointer: event.pointerId };
          }} />
      ))}
      {box && !editing && <rect x={box.x / width * 1000} y={box.y / height * 1000}
        width={box.w / width * 1000} height={box.h / height * 1000} fill="rgba(255, 209, 119, 0.08)" stroke="#ffd177"
        strokeWidth={3} vectorEffect="non-scaling-stroke" data-selected-track-id={box.track_id} />}
      {!editing && trackId !== undefined && <circle ref={motionMarker} r={16} fill="none" stroke="#ffd177"
        strokeWidth={2.5} strokeDasharray="4 3" vectorEffect="non-scaling-stroke" visibility="hidden">
        <title>Selected identity between observations</title>
      </circle>}
      </g>
    </svg>
  </div>;
}

export function SceneEditor({ layout, selectedArea, setLayout, selectArea, busy, save, cancel }: DraftProps & {
  busy: boolean; save: () => void; cancel: () => void;
}) {
  const [insertKind, setInsertKind] = useState<SceneArea['kind']>('path');
  const selected = layout.areas.find(area => area.id === selectedArea);
  const amend = (changes: Partial<SceneArea>) => setLayout({ ...layout,
    areas: layout.areas.map(area => area.id === selectedArea ? { ...area, ...changes } : area) });
  return <fieldset className="twin-editor" disabled={busy}>
    <legend>Edit scene layout</legend>
    <label>Scene name <input maxLength={64} value={layout.title}
      onChange={event => setLayout({ ...layout, title: event.target.value })} /></label>
    <div className="twin-edit-tools">
      <label>Area type <select value={insertKind} onChange={event => setInsertKind(event.target.value as SceneArea['kind'])}>
        {SURFACES.map(kind => <option key={kind}>{kind}</option>)}
      </select></label>
      <button type="button" className="btn btn-secondary" disabled={layout.areas.length >= MAX_SCENE_AREAS} onClick={() => {
        const id = crypto.randomUUID();
        setLayout({ ...layout, areas: [...layout.areas, { id, kind: insertKind, name: `New ${insertKind}`, points: [], zone: false }] });
        selectArea(id);
      }}>Add area</button>
    </div>
    {layout.areas.length > 0 && <label>Selected area <select value={selectedArea ?? ''} onChange={event => selectArea(event.target.value || null)}>
      <option value="">Choose an area</option>
      {layout.areas.map(area => <option key={area.id} value={area.id}>{area.name}</option>)}
    </select></label>}
    {selected && <>
      <label>Area name <input maxLength={48} value={selected.name} onChange={event => amend({ name: event.target.value })} /></label>
      <label><input type="checkbox" checked={selected.zone} onChange={event => amend({ zone: event.target.checked })} /> Show observed occupancy</label>
      <p>Click the footage to add corners. Drag a handle or move it with the arrow keys.</p>
      <div className="twin-edit-tools">
        <button className="btn btn-secondary" type="button" disabled={!selected.points.length}
          onClick={() => amend({ points: selected.points.slice(0, -1) })}>Undo corner</button>
        <button className="btn btn-secondary" type="button" onClick={() => {
          setLayout({ ...layout, areas: layout.areas.filter(area => area.id !== selected.id) });
          selectArea(null);
        }}>Remove area</button>
      </div>
    </>}
    <div className="twin-edit-tools">
      <button type="button" className="btn btn-primary" onClick={save}
        disabled={!layout.title.trim() || layout.areas.some(area => area.points.length < 3 || !area.name.trim())}>Save scene layout</button>
      <button type="button" className="btn btn-secondary" onClick={cancel}>Cancel</button>
    </div>
  </fieldset>;
}
