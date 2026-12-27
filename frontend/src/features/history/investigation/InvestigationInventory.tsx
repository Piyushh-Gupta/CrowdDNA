import { useCallback, useState } from 'react';
import { loadCameras } from '../../cameras/api';
import { listFloors, listOperationalEvents, listVenues } from '../../venues/api';
import {
  listInvestigationArtifacts, listInvestigationEvents, type ArtifactKind,
  type InvestigationArtifact, type InvestigationEvent, type InventoryFilters,
} from './api';
import { useInvestigationQuery } from './useInvestigationQuery';

interface SearchForm {
  search: string;
  kind: ArtifactKind | '';
  camera_id: string;
  venue_id: string;
  floor_id: string;
  event_id: string;
  severity: string;
  from: string;
  to: string;
}
const empty = { search: '', kind: '', camera_id: '', venue_id: '', floor_id: '', event_id: '', severity: '', from: '', to: '' } as const;
const loadAvailableCameras = (signal: AbortSignal) => loadCameras(undefined, signal);
const localDate = (timestamp: number | null) => timestamp == null ? '—' : new Date(timestamp * 1000).toLocaleString();

export function InvestigationInventory({ open, openEvent, compare }: {
  open: (record: InvestigationArtifact) => void;
  openEvent: (record: InvestigationEvent) => void;
  compare?: (record: InvestigationArtifact) => void;
}) {
  const [mode, setMode] = useState<'artifacts' | 'events'>('artifacts');
  const [form, setForm] = useState<SearchForm>(empty);
  const [query, setQuery] = useState<InventoryFilters>({});
  const [offset, setOffset] = useState(0);
  const [invalid, setInvalid] = useState('');
  const cameras = useInvestigationQuery(loadAvailableCameras)?.data?.cameras ?? [];
  const venues = useInvestigationQuery(listVenues)?.data ?? [];
  const venue = form.venue_id;
  const loadPlacement = useCallback((signal: AbortSignal) => Promise.all([
    listFloors(venue, signal), listOperationalEvents(venue, {}, signal),
  ]), [venue]);
  const placement = useInvestigationQuery(venue ? loadPlacement : null);
  const floors = placement?.data?.[0] ?? [];
  const events = (placement?.data?.[1] ?? []).filter(row => !form.floor_id || !row.floor_id || form.floor_id === row.floor_id);
  const loadArtifacts = useCallback((signal: AbortSignal) => listInvestigationArtifacts(query, offset, signal), [query, offset]);
  const loadEvents = useCallback((signal: AbortSignal) => listInvestigationEvents(query, offset, signal), [query, offset]);
  const artifacts = useInvestigationQuery(mode === 'artifacts' ? loadArtifacts : null);
  const historyEvents = useInvestigationQuery(mode === 'events' ? loadEvents : null);
  const current = mode === 'artifacts' ? artifacts : historyEvents;

  function setField<K extends keyof SearchForm>(key: K, value: SearchForm[K]) {
    setForm(old => ({ ...old, [key]: value, ...(key === 'venue_id' ? { floor_id: '', event_id: '' }
      : key === 'floor_id' ? { event_id: '' } : {}) }));
  }

  function search() {
    const { from, to, kind, ...rest } = form;
    const from_ts = from ? new Date(from).getTime() / 1000 : undefined;
    const to_ts = to ? new Date(to).getTime() / 1000 : undefined;
    if ((from_ts !== undefined && !Number.isFinite(from_ts)) || (to_ts !== undefined && !Number.isFinite(to_ts)) ||
        (from_ts !== undefined && to_ts !== undefined && from_ts > to_ts)) {
      setInvalid('Choose a valid date range.');
      return;
    }
    setInvalid('');
    setQuery({ ...rest, search: rest.search.trim(), kind: kind || undefined, from_ts, to_ts });
    setOffset(0);
  }

  return <section className="panel inv-inventory" aria-label="Investigation inventory">
    <div className="panel-heading"><div><h2>Evidence inventory</h2><p>Search recordings, completed uploads and historical events.</p></div>
      <div className="inv-actions" aria-label="Inventory type">
        <button type="button" className="btn btn-secondary btn-sm" aria-pressed={mode === 'artifacts'}
          onClick={() => { setMode('artifacts'); setOffset(0); }}>Artifacts</button>
        <button type="button" className="btn btn-secondary btn-sm" aria-pressed={mode === 'events'}
          onClick={() => { setMode('events'); setOffset(0); }}>Events</button>
      </div>
    </div>
    <form className="inv-filters" onSubmit={event => { event.preventDefault(); search(); }}>
      <label>Search evidence<input value={form.search} maxLength={160} onChange={event => setField('search', event.target.value)} /></label>
      <label>Artifact type<select value={form.kind} onChange={event => setField('kind', event.target.value as SearchForm['kind'])}>
        <option value="">All artifacts</option><option value="job">Upload</option><option value="live">Camera session</option>
      </select></label>
      <label>Camera<select value={form.camera_id} onChange={event => setField('camera_id', event.target.value)}>
        <option value="">All cameras</option>{cameras.map(row => <option key={row.id} value={row.id}>{row.display_name}</option>)}
      </select></label>
      <label>Venue<select value={form.venue_id} onChange={event => setField('venue_id', event.target.value)}>
        <option value="">All venues</option>{venues.map(row => <option key={row.id} value={row.id}>{row.name}</option>)}
      </select></label>
      <label>Floor<select disabled={!venue} value={form.floor_id} onChange={event => setField('floor_id', event.target.value)}>
        <option value="">All floors</option>{floors.map(row => <option key={row.id} value={row.id}>{row.name}</option>)}
      </select></label>
      <label>Operational event<select disabled={!venue} value={form.event_id} onChange={event => setField('event_id', event.target.value)}>
        <option value="">All operational events</option>{events.map(row => <option key={row.id} value={row.id}>{row.name}</option>)}
      </select></label>
      <label>Severity<select value={form.severity} onChange={event => setField('severity', event.target.value)}>
        <option value="">Any severity</option><option value="info">Info</option><option value="warning">Warning</option><option value="critical">Critical</option>
      </select></label>
      <label>From (local time)<input type="datetime-local" value={form.from} onChange={event => setField('from', event.target.value)} /></label>
      <label>To (local time)<input type="datetime-local" value={form.to} onChange={event => setField('to', event.target.value)} /></label>
      <div className="inv-actions"><button className="btn btn-primary btn-sm" type="submit">Search</button>
        <button className="btn btn-secondary btn-sm" type="button" onClick={() => { setInvalid(''); setForm(empty); setQuery({}); setOffset(0); }}>Clear filters</button></div>
    </form>
    {invalid && <p role="alert">{invalid}</p>}
    {current?.error && <p role="alert">{current.error}</p>}
    {!current && <p role="status">Loading evidence…</p>}
    {mode === 'artifacts' && artifacts?.data && (artifacts.data.artifacts.length ?
      <div className="inv-scroll"><table><thead><tr><th scope="col">Artifact</th><th scope="col">Recorded</th><th scope="col">Footage</th><th scope="col">Action</th></tr></thead>
        <tbody>{artifacts.data.artifacts.map(row => <tr key={`${row.kind}:${row.id}`}>
          <td><strong>{row.title}</strong><small>{row.kind === 'job' ? 'Upload' : 'Camera session'} · {row.camera_name ?? row.status}</small></td>
          <td>{localDate(row.created_at)}</td><td className="inv-state">{row.media_state}</td>
          <td><div className="inv-actions"><button className="btn btn-secondary btn-sm" type="button" onClick={() => open(row)}>Investigate</button>
            {compare && <button className="btn btn-secondary btn-sm" type="button" onClick={() => compare(row)}>Compare</button>}</div></td>
        </tr>)}</tbody>
      </table></div> : <p className="empty-state">No artifacts match these filters.</p>)}
    {mode === 'events' && <div role="note" aria-label="Event search coverage">
      <p><small>{historyEvents?.data?.search_coverage?.disclosure
        ?? 'Global event search covers indexed alert incidents, operational geometry events, and retained queue measurement events. Experimental retrospective anomalies are computed only when opening an individual artifact.'}</small></p>
      {historyEvents?.data?.search_coverage && <p><small>
        Included: {historyEvents.data.search_coverage.included_sources.map(item => item.label).join(', ')}
        {' · '}Excluded: {historyEvents.data.search_coverage.excluded_sources.map(item => item.label).join(', ')}
      </small></p>}
    </div>}
    {mode === 'events' && historyEvents?.data && (historyEvents.data.events.length ?
      <div className="inv-scroll"><table><thead><tr><th scope="col">Event</th><th scope="col">Severity</th><th scope="col">Time</th><th scope="col">Action</th></tr></thead>
        <tbody>{historyEvents.data.events.map(row => <tr key={`${row.kind}:${row.id}`}>
          <td><strong>{row.title}</strong><small>{row.kind}{row.evidence_classification && ` · ${row.evidence_classification.replaceAll('_', ' ')}`}{row.queue_id && row.queue_revision != null && ` · queue rev ${row.queue_revision}`}</small></td>
          <td>{row.severity ?? '—'}</td><td>{row.occurred_at != null ? localDate(row.occurred_at) : row.source_time_s == null ? '—' : `${row.source_time_s.toFixed(2)} s source`}</td>
          <td><button className="btn btn-secondary btn-sm" type="button" onClick={() => openEvent(row)}>Open event</button></td>
        </tr>)}</tbody>
      </table></div> : <p className="empty-state">No events match these filters.</p>)}
    <div className="inv-actions inv-pagination" aria-label="Inventory pagination">
      <button className="btn btn-secondary btn-sm" type="button" disabled={!offset} onClick={() => setOffset(Math.max(0, offset - (current?.data?.limit ?? 25)))}>Previous page</button>
      <button className="btn btn-secondary btn-sm" type="button" disabled={!current?.data?.has_more} onClick={() => setOffset(offset + (current?.data?.limit ?? 25))}>Next page</button>
      <span>Page {Math.floor(offset / (current?.data?.limit ?? 25)) + 1}</span>
    </div>
  </section>;
}
