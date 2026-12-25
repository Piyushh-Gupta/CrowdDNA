import { useEffect, useState } from 'react';
import { validCountingLine, validPolygon, type Point } from '../product/operations';
import { listFloors, listOperationalEvents, listVenues } from '../venues/api';
import type { Floor, OperationalEvent, Venue } from '../venues/types';
import type { GateDirection, QueueDefinitionPayload } from './api';
import { shapeLabels, type QueueDraft, type ShapeRole, type Sketch } from './geometry';

interface EditorProps {
  draft: QueueDraft;
  onChange: (draft: QueueDraft) => void;
  sketch: Sketch | null;
  setSketch: (value: Sketch | null) => void;
  addPoint: (point: Point) => void;
  save: (value: QueueDefinitionPayload) => void;
  cancel: () => void;
  busy: boolean;
}

const directionKeys = { entry_gate: 'entry_direction', exit_gate: 'exit_direction', service_gate: 'service_direction' } as const;

export function QueueDefinitionEditor({ draft, onChange, sketch, setSketch, addPoint, save, cancel, busy }: EditorProps) {
  const [venues, setVenues] = useState<Venue[]>([]);
  const [options, setOptions] = useState<{ venue: string; floors: Floor[]; events: OperationalEvent[] } | null>(null);
  const [error, setError] = useState('');
  const [x, setX] = useState('');
  const [y, setY] = useState('');
  const floors = options?.venue === draft.venue_id ? options.floors : [];
  const events = options?.venue === draft.venue_id
    ? options.events.filter(event => !draft.floor_id || !event.floor_id || event.floor_id === draft.floor_id) : [];

  useEffect(() => {
    const controller = new AbortController();
    void listVenues(controller.signal).then(rows => {
      if (!controller.signal.aborted) setVenues(rows);
    }).catch(() => { if (!controller.signal.aborted) setError('Venue choices are unavailable.'); });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!draft.venue_id) return;
    const controller = new AbortController();
    const venue = draft.venue_id;
    void Promise.all([listFloors(venue, controller.signal), listOperationalEvents(venue, {}, controller.signal)])
      .then(([venueFloors, venueEvents]) => {
        if (!controller.signal.aborted) setOptions({ venue, floors: venueFloors, events: venueEvents });
      }).catch(() => { if (!controller.signal.aborted) setError('Floor and event choices are unavailable.'); });
    return () => controller.abort();
  }, [draft.venue_id]);

  function edit(role: ShapeRole) {
    setX('');
    setY('');
    setSketch({ role, points: [...(draft[role]?.points ?? [])] });
  }

  function keepShape() {
    if (!sketch) return;
    const { role, points } = sketch;
    const name = shapeLabels[role];
    const id = draft[role]?.id ?? crypto.randomUUID();
    if (role === 'region' && validPolygon(points)) {
      onChange({ ...draft, region: { id, name, points, kind: 'zone', capacity: 0, restricted: false } });
    } else if (role !== 'region' && validCountingLine(points)) {
      onChange({ ...draft, [role]: { id, name, points, kind: 'line' } });
    } else return;
    setSketch(null);
  }

  const horizontal = Number(x);
  const vertical = Number(y);
  const coordinateReady = x !== '' && y !== '' && horizontal >= 0 && horizontal <= 100 && vertical >= 0 && vertical <= 100;
  const canKeep = sketch && (sketch.role === 'region' ? validPolygon(sketch.points) : validCountingLine(sketch.points));
  return <form className="queue-editor" aria-label="Queue definition editor" onSubmit={event => {
    event.preventDefault();
    if (!busy && !sketch && draft.region && draft.entry_gate && draft.exit_gate && draft.name.trim()) {
      save({ ...draft, name: draft.name.trim(), region: draft.region, entry_gate: draft.entry_gate,
        exit_gate: draft.exit_gate, service_gate: draft.service_gate ?? null });
    }
  }}>
    <fieldset disabled={busy}>
      <legend>Queue definition</legend>
      <p>Saved geometry takes effect when the next camera session starts. Existing sessions keep their original revision.</p>
      <div className="queue-form-grid">
        <label>Queue name<input required maxLength={80} value={draft.name} onChange={e => onChange({ ...draft, name: e.target.value })} /></label>
        <label>Venue<select value={draft.venue_id ?? ''} onChange={e => onChange({ ...draft, venue_id: e.target.value || null, floor_id: null, event_id: null })}>
          <option value="">No venue</option>{venues.map(venue => <option key={venue.id} value={venue.id}>{venue.name}</option>)}
        </select></label>
        <label>Floor<select disabled={!draft.venue_id} value={draft.floor_id ?? ''} onChange={e => onChange({ ...draft, floor_id: e.target.value || null, event_id: null })}>
          <option value="">No floor</option>{floors.map(floor => <option key={floor.id} value={floor.id}>{floor.name}</option>)}
        </select></label>
        <label>Event<select disabled={!draft.venue_id} value={draft.event_id ?? ''} onChange={e => onChange({ ...draft, event_id: e.target.value || null })}>
          <option value="">No event</option>{events.map(event => <option key={event.id} value={event.id}>{event.name}</option>)}
        </select></label>
      </div>
      {error && <p className="queue-notice" role="status">{error}</p>}
      <ul className="queue-geometry-list">
        {(Object.keys(shapeLabels) as ShapeRole[]).map(role => <li key={role}>
          <div><strong>{shapeLabels[role]}</strong><small>{draft[role]
            ? `${draft[role].points.length} points` : role === 'service_gate' ? 'Optional' : 'Required'}</small></div>
          <button className="btn btn-secondary btn-sm" type="button" onClick={() => edit(role)}>
            {draft[role] ? 'Edit' : 'Draw'} {shapeLabels[role].toLowerCase()}
          </button>
          {role !== 'region' && draft[role] && <label>{shapeLabels[role]} direction
            <select value={draft[directionKeys[role]] ?? 'forward'} onChange={e => onChange({ ...draft, [directionKeys[role]]: e.target.value as GateDirection })}>
              <option value="forward">Forward (left to right of A→B)</option>
              <option value="reverse">Reverse (right to left of A→B)</option>
            </select>
          </label>}
          {role === 'service_gate' && draft.service_gate && <button className="btn btn-secondary btn-sm" type="button"
            onClick={() => { onChange({ ...draft, service_gate: null, service_direction: 'forward' }); if (sketch?.role === role) setSketch(null); }}>
            Remove service gate
          </button>}
        </li>)}
      </ul>
      {sketch && <fieldset className="queue-sketch-form">
        <legend>{shapeLabels[sketch.role]} vertices</legend>
        <p>Click the footage or add coordinates measured from its top-left corner. A is the first gate endpoint.</p>
        <div className="queue-inline">
          <label>Horizontal (%)<input type="number" min={0} max={100} step={0.1} value={x} onChange={event => setX(event.target.value)} /></label>
          <label>Vertical (%)<input type="number" min={0} max={100} step={0.1} value={y} onChange={event => setY(event.target.value)} /></label>
          <button type="button" className="btn btn-secondary btn-sm"
            disabled={!coordinateReady || sketch.points.length >= (sketch.role === 'region' ? 24 : 2)}
            onClick={() => addPoint([horizontal / 100, vertical / 100])}>Add coordinate</button>
        </div>
        <ol aria-label="Draft vertices">{sketch.points.map(([px, py], index) => <li key={index}>
          {sketch.role === 'region' ? '' : index === 0 ? 'A · ' : 'B · '}{(100 * px).toFixed(1)}%, {(100 * py).toFixed(1)}%
          <button className="btn btn-secondary btn-sm" type="button" aria-label={`Remove vertex ${index + 1}`}
            onClick={() => setSketch({ ...sketch, points: sketch.points.filter((_, i) => i !== index) })}>Remove</button>
        </li>)}</ol>
        <div className="queue-inline">
          <button className="btn btn-secondary btn-sm" type="button" disabled={!sketch.points.length}
            onClick={() => setSketch({ ...sketch, points: [] })}>Clear points</button>
          <button className="btn btn-secondary btn-sm" type="button" onClick={() => setSketch(null)}>Cancel drawing</button>
          <button className="btn btn-primary btn-sm" type="button" disabled={!canKeep} onClick={keepShape}>Use geometry</button>
        </div>
      </fieldset>}
      <div className="queue-inline">
        <button className="btn btn-primary" type="submit"
          disabled={Boolean(sketch || !draft.name.trim() || !draft.region || !draft.entry_gate || !draft.exit_gate)}>Save queue revision</button>
        <button className="btn btn-secondary" type="button" onClick={cancel}>Cancel edit</button>
      </div>
    </fieldset>
  </form>;
}
