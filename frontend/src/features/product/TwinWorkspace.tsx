import { useState, type FormEvent } from 'react';
import type { SpatialFrame } from './spatialPlayback';
import { insideSceneArea, presetLabels, readSceneLayout, SCENE_PRESETS, type SceneArea, type ScenePreset } from './twinGeometry';
import './twinWorkspace.css';

export function TwinMetrics({ exact, peak, total, zones }: {
  exact?: SpatialFrame; peak?: number | null; total?: number | null; zones: SceneArea[];
}) {
  const occupied = exact && zones.filter(area =>
    exact.observation.tracks.some(({ point }) => insideSceneArea(area, point.u, point.v))).length;
  const cards = [
    { label: 'Current count', value: exact?.count, detail: 'At this analyzed frame', tone: 'teal' },
    { label: 'Tracked identities', value: exact?.observation.tracks.length, detail: 'Observed at this frame', tone: 'blue' },
    { label: 'Peak count', value: peak, detail: 'Saved analysis', tone: 'amber' },
    zones.length ? { label: 'Occupied zones', value: occupied, detail: 'Schematic zone overlay', tone: 'plum' }
      : { label: 'Analyzed frames', value: total, detail: 'Saved analysis', tone: 'plum' },
  ];
  return <div className="twin-metrics">
    {cards.map(({ label, value, detail, tone }) => <div className="panel twin-metric" data-tone={tone} key={label}>
      <small>{label}</small><strong>{value?.toLocaleString() ?? '—'}</strong><span>{detail}</span>
    </div>)}
  </div>;
}

export function TwinInspector({ exact, zones, selected }: {
  exact?: SpatialFrame; zones: SceneArea[]; selected: { id: number; epoch: number; generation: number } | null;
}) {
  const found = exact?.observation.tracks.find(track => track.track_id === selected?.id);
  return <div className="twin-inspector">
    <section aria-label="Schematic zone occupancy">
      <h3>Zone occupancy</h3>
      <p>Observed tracks in schematic zones</p>
      {!zones.length && <p>No schematic zones configured.</p>}
      {zones.map(area => {
        const count = exact?.observation.tracks.filter(({ point }) => insideSceneArea(area, point.u, point.v)).length;
        return <div className="twin-zone" key={area.zone}>
          <span>{area.zone}</span><meter aria-label={area.zone} value={count ?? 0} max={Math.max(1, exact?.observation.tracks.length ?? 0)} />
          <strong>{count ?? '—'}</strong>
        </div>;
      })}
    </section>
    <section aria-label="Selected track">
      <h3>Selected track</h3>
      {selected ? <>
        <strong>Track {selected.id}</strong>
        <p>{found ? `Observed at ${exact?.observation.seconds.toFixed(2)} s · Epoch ${selected.epoch}`
          : 'No matching observation at this frame.'}</p>
      </> : <p>Select a pedestrian or enter an observed track ID.</p>}
    </section>
  </div>;
}

export function TwinLayoutEditor({ preset, areas, setLayout }: {
  preset: ScenePreset; areas: SceneArea[]; setLayout: (preset: ScenePreset, areas: SceneArea[]) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const [status, setStatus] = useState('');
  const apply = (event: FormEvent) => {
    event.preventDefault();
    try {
      setLayout(preset, readSceneLayout(draft ?? JSON.stringify(areas)));
      setDraft(null);
      setStatus('Schematic layout applied for this review.');
    } catch (error) {
      setStatus(error instanceof Error ? error.message : 'Invalid scene layout.');
    }
  };
  return <details className="twin-layout">
    <summary>Scene layout</summary>
    <form onSubmit={apply}>
      <label>Environment <select value={preset} onChange={event => {
        const next = event.target.value as ScenePreset;
        setLayout(next, SCENE_PRESETS[next]);
        setDraft(null);
        setStatus('');
      }}>
        {Object.entries(presetLabels).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
      </select></label>
      <label>Scene geometry
        <textarea rows={7} spellCheck={false} maxLength={24_000} value={draft ?? JSON.stringify(areas, null, 2)}
          onChange={event => setDraft(event.target.value)} />
      </label>
      <p>Use image-normalized x and z coordinates, widths and depths. Optional angle is in radians. Zone names enable schematic occupancy.</p>
      <button type="submit" className="btn btn-secondary">Apply scene geometry</button>
      {status && <p role="status">{status}</p>}
    </form>
  </details>;
}
