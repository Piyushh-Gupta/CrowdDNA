import type { SpatialFrame } from './spatialPlayback';
import { insideSceneArea, type SceneArea } from './twinGeometry';
import './twinWorkspace.css';

export function TwinMetrics({ exact, last, peak, total, zones }: {
  exact?: SpatialFrame; last?: SpatialFrame; peak?: number | null; total?: number | null; zones: SceneArea[];
}) {
  const evidence = exact ?? last;
  const detail = exact ? `Analyzed frame · ${(exact.media_us / 1e6).toFixed(2)} s`
    : last ? `Last observed · ${(last.media_us / 1e6).toFixed(2)} s` : 'Awaiting an observation';
  const occupied = evidence && zones.filter(area =>
    evidence.observation.tracks.some(({ point }) => insideSceneArea(area, point.u, point.v))).length;
  const cards = [
    { label: exact ? 'Current count' : 'Observed count', value: evidence?.count, detail, tone: 'teal' },
    { label: 'Tracked identities', value: evidence?.observation.tracks.length, detail, tone: 'blue' },
    { label: 'Peak count', value: peak, detail: 'Saved analysis', tone: 'amber' },
    zones.length ? { label: 'Occupied scene areas', value: occupied, detail, tone: 'plum' }
      : { label: 'Analyzed frames', value: total, detail: 'Saved analysis', tone: 'plum' },
  ];
  return <div className="twin-metrics">
    {cards.map(({ label, value, detail, tone }) => <div className="panel twin-metric" data-tone={tone} key={label}>
      <small>{label}</small><strong>{value?.toLocaleString() ?? '—'}</strong><span>{detail}</span>
    </div>)}
  </div>;
}

export function TwinInspector({ exact, last, motion, zones, selected }: {
  exact?: SpatialFrame; last?: SpatialFrame; zones: SceneArea[]; selected: { id: number; epoch: number; generation: number } | null;
  motion?: readonly [SpatialFrame, SpatialFrame];
}) {
  const evidence = exact ?? last;
  const found = exact?.observation.tracks.find(track => track.track_id === selected?.id);
  const between = !exact && motion?.every(row => row.observation.tracks.some(track => track.track_id === selected?.id));
  const snapshot = !exact && !between && motion?.[0].observation.tracks.some(track => track.track_id === selected?.id);
  return <div className="twin-inspector">
    <section aria-label="Schematic zone occupancy">
      <h3>Zone occupancy</h3>
      <p>{evidence ? `${exact ? 'Observed' : 'Last observed'} at ${(evidence.media_us / 1e6).toFixed(2)} s · schematic areas`
        : 'Observed tracks in schematic areas'}</p>
      {!zones.length && <p>No schematic zones configured.</p>}
      {zones.map(area => {
        const count = evidence?.observation.tracks.filter(({ point }) => insideSceneArea(area, point.u, point.v)).length;
        return <div className="twin-zone" key={area.id}>
          <span>{area.name}</span><meter aria-label={area.name} value={count ?? 0} max={Math.max(1, evidence?.observation.tracks.length ?? 0)} />
          <strong>{count ?? '—'}</strong>
        </div>;
      })}
    </section>
    <section aria-label="Selected track">
      <h3>Selected track</h3>
      {selected ? <>
        <strong>Track {selected.id}</strong>
        <p>{found && exact ? `Observed at ${(exact.media_us / 1e6).toFixed(2)} s · Epoch ${selected.epoch}`
          : between ? 'Animated between two matched observations.'
            : snapshot && motion ? `Last-observed snapshot at ${(motion[0].media_us / 1e6).toFixed(2)} s`
              : 'No matching observation at this frame.'}</p>
      </> : <p>Select a pedestrian or enter an observed track ID.</p>}
    </section>
  </div>;
}
