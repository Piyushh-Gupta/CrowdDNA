import { useState, type ReactNode } from 'react';
import { useQuery } from '@tanstack/react-query';
import { listFloorplanRevisions, listFloors, listVenues } from '../venues/api';
import type { LayoutRef, Position, ScenarioDraft, SimulationLayout, SimulationParameters } from './api';
import { SimulationLayoutView } from './SimulationLayoutView';
import { parameterFields, pointGroups } from './simulationFields';

const positionText = ([x, y]: Position) => `${x}, ${y} m`;

function ReferenceFields({ initial, account, onChange }: {
  initial: LayoutRef | null; account: string; onChange: (value: LayoutRef | null) => void;
}) {
  const [venue, setVenue] = useState(initial?.venue_id ?? '');
  const [floor, setFloor] = useState(initial?.floor_id ?? '');
  const [revision, setRevision] = useState(initial?.revision_id ?? '');
  const venues = useQuery({ queryKey: ['simulation', account, 'venues'], queryFn: ({ signal }) => listVenues(signal) });
  const floors = useQuery({ queryKey: ['simulation', account, 'floors', venue], enabled: Boolean(venue),
    queryFn: ({ signal }) => listFloors(venue, signal) });
  const revisions = useQuery({ queryKey: ['simulation', account, 'floorplan-revisions', venue, floor], enabled: Boolean(venue && floor),
    queryFn: ({ signal }) => listFloorplanRevisions(venue, floor, signal) });

  return <details className="sim-reference">
    <summary>Floorplan reference {revision && '· revision pinned'}</summary>
    <p>Reference a retained floorplan revision for context. Enter the assumed dimensions and simulation geometry separately.</p>
    <div className="sim-input-grid">
      <label>Reference venue<select value={venue} onChange={event => { setVenue(event.target.value); setFloor(''); setRevision(''); onChange(null); }}>
        <option value="">No venue reference</option>
        {venue && !venues.data?.some(row => row.id === venue) && <option value={venue}>Saved venue</option>}
        {venues.data?.map(row => <option key={row.id} value={row.id}>{row.name}</option>)}
      </select></label>
      <label>Reference floor<select value={floor} disabled={!venue} onChange={event => { setFloor(event.target.value); setRevision(''); onChange(null); }}>
        <option value="">Select floor</option>
        {floor && !floors.data?.some(row => row.id === floor) && <option value={floor}>Saved floor</option>}
        {floors.data?.map(row => <option key={row.id} value={row.id}>{row.name}</option>)}
      </select></label>
      <label>Floorplan revision<select value={revision} disabled={!floor} onChange={event => {
        const value = event.target.value;
        setRevision(value);
        onChange(value ? { venue_id: venue, floor_id: floor, revision_id: value } : null);
      }}>
        <option value="">No revision selected</option>
        {revision && !revisions.data?.some(row => row.id === revision) && <option value={revision}>Saved revision</option>}
        {revisions.data?.map(row => <option key={row.id} value={row.id}>Revision {row.revision_number}</option>)}
      </select></label>
    </div>
    {(venues.isError || floors.isError || revisions.isError) && <p role="status">Some floorplan references could not be loaded.</p>}
  </details>;
}

type GeometryKind = (typeof pointGroups)[number]['key'] | 'obstacles';

function GeometryEditor({ layout, onChange }: { layout: SimulationLayout; onChange: (layout: SimulationLayout) => void }) {
  const [kind, setKind] = useState<GeometryKind>('entrances');
  const [x, setX] = useState('');
  const [y, setY] = useState('');
  const [pending, setPending] = useState<Position | null>(null);
  const limit = kind === 'obstacles' ? 12 : 4;
  const available = layout[kind].length < limit;

  function place(point: Position) {
    if (!available) return;
    if (kind !== 'obstacles') {
      onChange({ ...layout, [kind]: [...layout[kind], point] });
    } else if (!pending) {
      setPending(point);
    } else if (Math.hypot(point[0] - pending[0], point[1] - pending[1]) >= .5) {
      onChange({ ...layout, obstacles: [...layout.obstacles, [pending, point]] });
      setPending(null);
    }
  }

  function coordinatesValid(px: number, py: number) {
    return Number.isFinite(px) && Number.isFinite(py) && px >= 0 && py >= 0 && px <= layout.width_m && py <= layout.height_m;
  }

  return <fieldset className="sim-geometry">
    <legend>Schematic geometry</legend>
    <div className="sim-input-grid">
      <label>Width (m)<input required type="number" min={4} max={100} step="any" value={layout.width_m || ''}
        onChange={event => { setPending(null); onChange({ ...layout, width_m: Number(event.target.value) }); }} /></label>
      <label>Height (m)<input required type="number" min={4} max={100} step="any" value={layout.height_m || ''}
        onChange={event => { setPending(null); onChange({ ...layout, height_m: Number(event.target.value) }); }} /></label>
      <label>Geometry type<select value={kind} onChange={event => { setKind(event.target.value as GeometryKind); setPending(null); }}>
        {pointGroups.map(group => <option key={group.key} value={group.key}>{group.label}</option>)}
        <option value="obstacles">Obstacle segment</option>
      </select></label>
    </div>
    <SimulationLayoutView layout={layout} label="Schematic geometry editor" pendingObstacle={pending} onPlace={place} />
    <p>Place points on the schematic or enter coordinates. Place obstacle endpoints at least 0.5 m apart.</p>
    {pending && <p role="status">First obstacle endpoint at {positionText(pending)}. Add its second endpoint.</p>}
    {!available && <p role="status">This type has reached its limit of {limit}.</p>}
    <div className="sim-inline sim-coordinates">
      <label>Geometry x (m)<input type="number" min={0} max={layout.width_m} step="any" value={x} onChange={event => setX(event.target.value)} /></label>
      <label>Geometry y (m)<input type="number" min={0} max={layout.height_m} step="any" value={y} onChange={event => setY(event.target.value)} /></label>
      <button className="btn btn-secondary btn-sm" type="button" disabled={!available || !x || !y || !coordinatesValid(Number(x), Number(y))}
        onClick={() => { place([Number(x), Number(y)]); setX(''); setY(''); }}>Add coordinate</button>
      {pending && <button className="btn btn-secondary btn-sm" type="button" onClick={() => setPending(null)}>Discard endpoint</button>}
    </div>
    <ul className="sim-geometry-list" aria-label="Saved geometry coordinates">
      {pointGroups.flatMap(group => layout[group.key].map((point, index) => <li key={`${group.key}-${index}`}>
        <span><strong>{group.label} {index + 1}</strong> · {positionText(point)}</span>
        <button type="button" className="btn btn-secondary btn-sm" aria-label={`Remove ${group.label.toLowerCase()} ${index + 1}`}
          onClick={() => onChange({ ...layout, [group.key]: layout[group.key].filter((_, i) => i !== index) })}>Remove</button>
      </li>))}
      {layout.obstacles.map(([first, second], index) => <li key={`obstacle-${index}`}>
        <span><strong>Obstacle {index + 1}</strong> · {positionText(first)} to {positionText(second)}</span>
        <button type="button" className="btn btn-secondary btn-sm" aria-label={`Remove obstacle ${index + 1}`}
          onClick={() => onChange({ ...layout, obstacles: layout.obstacles.filter((_, i) => i !== index) })}>Remove</button>
      </li>)}
    </ul>
  </fieldset>;
}

export function ScenarioEditor({ initial, heading, account, busy, footer, onSave }: {
  initial: ScenarioDraft; heading: string; account: string; busy: boolean; footer: ReactNode; onSave: (draft: ScenarioDraft) => void;
}) {
  const [draft, setDraft] = useState(initial);
  const [error, setError] = useState('');
  const layout = draft.config.layout;
  const parameters = draft.config.parameters;
  return <form className="sim-editor" aria-label={heading} onSubmit={event => {
    event.preventDefault();
    if (!draft.name.trim() || !layout.entrances.length || !layout.exits.length) {
      setError('Provide a scenario name, at least one entrance, and at least one exit.');
      return;
    }
    setError('');
    onSave({ ...draft, name: draft.name.trim() });
  }}>
    <fieldset disabled={busy}>
      <legend>{heading}</legend>
      <label>Scenario name<input required value={draft.name} maxLength={100} onChange={event => setDraft({ ...draft, name: event.target.value })} /></label>
      <div className="sim-input-grid">
        {(Object.keys(parameterFields) as (keyof SimulationParameters)[]).map(key => {
          const { label, ...bounds } = parameterFields[key];
          return <label key={key}>{label}<input required type="number" {...bounds} value={Number.isFinite(parameters[key]) ? parameters[key] : ''}
            onChange={event => setDraft({ ...draft, config: { ...draft.config, parameters: { ...parameters, [key]: event.target.valueAsNumber } } })} /></label>;
        })}
      </div>
      <GeometryEditor layout={layout} onChange={value => setDraft({ ...draft, config: { ...draft.config, layout: value } })} />
      <ReferenceFields initial={initial.layout_ref} account={account} onChange={value => setDraft({ ...draft, layout_ref: value })} />
      {error && <p role="alert">{error}</p>}
      <div className="sim-inline"><button type="submit" className="btn btn-primary">Save scenario</button>{footer}</div>
    </fieldset>
  </form>;
}
