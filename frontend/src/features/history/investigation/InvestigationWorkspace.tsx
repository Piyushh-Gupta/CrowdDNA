import { useCallback, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { useAuth } from '../../../providers/AuthProvider';
import {
  evidenceBundleUrl, investigationDetail, monitoringEvidenceLink, predictiveEvidenceLink, seekEvidence, type ArtifactRef,
  type InvestigationDetail, type InvestigationEvent, type ObservationPoint,
} from './api';
import { InvestigationInventory } from './InvestigationInventory';
import { InvestigationNotes } from './InvestigationNotes';
import { EventEvidence, InvestigationPlayback, ObservationTimeline } from './InvestigationPlayback';
import { useInvestigationQuery } from './useInvestigationQuery';
import './investigation.css';

function observedBasisSet(detail: InvestigationDetail): Set<string> {
  const bases = new Set(
    detail.timeline.filter(row => row.valid && row.occupancy_basis).map(row => row.occupancy_basis!),
  );
  for (const item of detail.comparison?.observed_bases ?? []) bases.add(item);
  for (const item of detail.measurement_provenance?.observed_bases ?? []) bases.add(item);
  return bases;
}

function comparisonRejectionReason(current: InvestigationDetail, peer: InvestigationDetail): string {
  const a = current.comparison;
  const b = peer.comparison;
  const reasons = Array.from(
    new Set([a?.withheld_reason, b?.withheld_reason].filter((item): item is string => Boolean(item))),
  );
  if (reasons.length) return reasons.join(' ');
  const currentBases = observedBasisSet(current);
  const peerBases = observedBasisSet(peer);
  if (currentBases.size > 1 || peerBases.size > 1 || current.measurement_provenance?.mixed_basis || peer.measurement_provenance?.mixed_basis) {
    return 'Comparison withheld: one or both windows mix multiple occupancy measurement bases.';
  }
  if (!a || !b || a.available === false || b.available === false) {
    return 'Comparison withheld: one or both artifacts lack verified occupancy measurement provenance.';
  }
  const sameScope = current.artifact.kind === peer.artifact.kind && (current.artifact.kind === 'job'
    || (current.artifact.camera_id != null && current.artifact.camera_id === peer.artifact.camera_id));
  if (!sameScope) return 'Comparison withheld: artifacts belong to different artifact types or cameras.';
  if (a.counting_mode !== b.counting_mode) {
    return `Comparison withheld: incompatible counting modes (${a.counting_mode ?? 'unknown'} vs ${b.counting_mode ?? 'unknown'}).`;
  }
  if (a.occupancy_basis !== b.occupancy_basis) {
    return `Comparison withheld: incompatible occupancy measurement bases (${a.occupancy_basis ?? 'unknown'} vs ${b.occupancy_basis ?? 'unknown'}).`;
  }
  return 'Comparison withheld: these artifacts lack a shared measurement scope, counting mode, or observation provenance.';
}

function Comparison({ current, peer, clear }: { current: InvestigationDetail; peer: InvestigationDetail; clear: () => void }) {
  const a = current.comparison;
  const b = peer.comparison;
  const currentBases = observedBasisSet(current);
  const peerBases = observedBasisSet(peer);
  const sameScope = current.artifact.kind === peer.artifact.kind && (current.artifact.kind === 'job'
    || (current.artifact.camera_id != null && current.artifact.camera_id === peer.artifact.camera_id));
  const supported = Boolean(
    a && b && a.available !== false && b.available !== false
    && currentBases.size <= 1 && peerBases.size <= 1
    && !current.measurement_provenance?.mixed_basis && !peer.measurement_provenance?.mixed_basis
    && a.compatibility_key && a.compatibility_key === b.compatibility_key && sameScope
    && a.value_kind && a.value_kind === b.value_kind && a.unit && a.unit === b.unit
    && a.scope_kind && a.scope_kind === b.scope_kind
    && a.counting_mode && a.counting_mode === b.counting_mode
    && a.occupancy_basis && a.occupancy_basis === b.occupancy_basis
    && a.coverage && a.coverage === b.coverage,
  );
  return <section className="panel" aria-label="Historical comparison">
    <div className="panel-heading"><div><h2>Historical comparison</h2><p>Observed values from each artifact’s first retained window.</p></div>
      <button className="btn btn-secondary btn-sm" type="button" onClick={clear}>Clear comparison</button></div>
    {supported ? <><p>{a!.value_kind!.replaceAll('_', ' ')} · {a!.unit} · {a!.scope_kind} · {a!.counting_mode!.replaceAll('_', ' ')} · basis: {a!.occupancy_basis!.replaceAll('_', ' ')}</p>
      <div className="inv-scroll"><table><thead><tr><th scope="col">Artifact</th><th scope="col">Observed samples</th><th scope="col">Mean</th><th scope="col">Peak</th></tr></thead>
        <tbody>{[current, peer].map(item => {
          const values = item.timeline.filter(row => row.valid && row.occupancy != null).map(row => row.occupancy!);
          return <tr key={`${item.artifact.kind}:${item.artifact.id}`}><td>{item.artifact.title}</td><td>{values.length}</td>
            <td>{values.length ? (values.reduce((sum, count) => sum + count, 0) / values.length).toFixed(1) : '—'}</td>
            <td>{values.length ? Math.max(...values) : '—'}</td></tr>;
        })}</tbody></table></div>
      </> : <p role="status">{comparisonRejectionReason(current, peer)}</p>}
  </section>;
}

function Review({ artifact, focusedEvent, comparison, canWrite, setEvent, clearComparison }: {
  artifact: ArtifactRef; focusedEvent: InvestigationEvent | null; comparison: ArtifactRef | null;
  canWrite: boolean; setEvent: (event: InvestigationEvent) => void; clearComparison: () => void;
}) {
  const { kind, id } = artifact;
  const video = useRef<HTMLVideoElement>(null);
  const [starts, setStarts] = useState<(number | undefined)[]>([undefined]);
  const [activePoint, setActivePoint] = useState<ObservationPoint | null>(null);
  const [seekNotice, setSeekNotice] = useState('');
  const load = useCallback((signal: AbortSignal) => investigationDetail({ kind, id }, undefined, signal), [kind, id]);
  const first = useInvestigationQuery(load);
  const start = starts.at(-1);
  const loadPage = useCallback((signal: AbortSignal) => investigationDetail({ kind, id }, start, signal), [kind, id, start]);
  const next = useInvestigationQuery(start != null ? loadPage : null);
  const primary = first?.data;
  const page = start == null ? primary : next?.data;
  const otherKind = comparison?.kind;
  const otherId = comparison?.id;
  const loadPeer = useCallback((signal: AbortSignal) => {
    if (!otherKind || !otherId) return Promise.resolve(null);
    return investigationDetail({ kind: otherKind, id: otherId }, undefined, signal);
  }, [otherKind, otherId]);
  const peer = useInvestigationQuery(otherKind && otherId ? loadPeer : null);

  if (first?.error) return <p className="panel" role="alert">{first.error}</p>;
  if (!primary) return <p className="panel" role="status">Loading investigation…</p>;
  const selected = primary.artifact;
  const mapped = primary.media.state === 'ready' && primary.media.mapping_state === 'verified';
  const matchesFocusedEvent = (event: InvestigationEvent) => event.kind === focusedEvent?.kind && event.id === focusedEvent?.id;
  const eventEvidence = focusedEvent && (page?.events.find(matchesFocusedEvent)
    ?? primary.events.find(matchesFocusedEvent) ?? focusedEvent);
  const operation = primary.linked_evidence.operational_url ? monitoringEvidenceLink(selected) : null;
  const prediction = primary.linked_evidence.predictive_url ? predictiveEvidenceLink(selected) : null;
  const playbackDetail = page && page !== primary ? {
    ...primary, geometry_revisions: [...primary.geometry_revisions, ...page.geometry_revisions],
    gate_revisions: [...primary.gate_revisions, ...page.gate_revisions],
  } : primary;

  function seek(time: number | null) {
    if (!mapped || !seekEvidence(video.current, time)) setSeekNotice('No verified video position is available for this evidence.');
    else setSeekNotice(`Moved to ${time!.toFixed(2)} s in the recording.`);
  }

  return <div className="inv-review" data-testid="investigation-detail">
    <section className="panel">
      <div className="panel-heading"><div><h2>{selected.title}</h2><p>{selected.kind === 'job' ? 'Upload' : 'Camera session'} · {selected.status}</p></div>
        <div className="inv-actions" aria-label="Evidence bundle exports">
          {(['json', 'csv', 'pdf'] as const).map(format => <a key={format} className="btn btn-secondary btn-sm" download
            href={evidenceBundleUrl(artifact, format, start)}>Export {format.toUpperCase()}</a>)}
        </div>
      </div>
      {[selected.camera_name, selected.venue_name, selected.floor_name, selected.event_name].filter(Boolean).join(' · ')}
      {primary.limitations.length > 0 && <details><summary>Evidence limitations</summary><ul>{primary.limitations.map(note => <li key={note}>{note}</li>)}</ul></details>}
    </section>
    <div className="inv-review-grid">
      <InvestigationPlayback detail={playbackDetail} video={video} />
      {page ? <ObservationTimeline detail={page} selected={activePoint} select={point => {
        setActivePoint(point);
        if (point.media_time_s != null && point.valid) seek(point.media_time_s);
        else setSeekNotice(`Selected ${point.source_time_s.toFixed(2)} s source time. No verified video position.`);
      }} openPrevious={starts.length > 1 ? () => setStarts(value => value.slice(0, -1)) : undefined}
        openNext={page.has_more && page.next_start_s != null && (start == null || page.next_start_s > start)
          ? () => setStarts(value => [...value, page.next_start_s!]) : undefined} />
        : <p className="panel" role={next?.error ? 'alert' : 'status'}>{next?.error ?? 'Loading observations…'}</p>}
    </div>
    {seekNotice && <p role="status">{seekNotice}</p>}
    {eventEvidence && <EventEvidence event={eventEvidence} detail={primary} seek={seek} />}
    <div className="inv-review-grid">
      <section className="panel" aria-label="Event markers and linked evidence">
        <h2>Event markers and linked evidence</h2>
        <div className="inv-actions">
          {operation && <Link className="btn btn-secondary btn-sm" to={operation}>Open monitoring evidence</Link>}
          {prediction && <Link className="btn btn-secondary btn-sm" to={prediction}>Experimental predictive evidence</Link>}
        </div>
        {selected.camera_id && primary.linked_evidence.queue_reports.length > 0 && <ul className="inv-list">{primary.linked_evidence.queue_reports.map(queue =>
          <li key={`${queue.queue_id}:${queue.revision}`}><Link to={`/queues?${new URLSearchParams({ camera: selected.camera_id!, queue: queue.queue_id,
            session: queue.session_id, revision: String(queue.revision) })}`}>{queue.definition.name} · revision {queue.revision}</Link></li>)}</ul>}
        {(page?.events ?? primary.events).length ? <ul className="inv-list inv-event-markers">{(page?.events ?? primary.events).map(event => <li key={`${event.kind}:${event.id}`}>
          <button className="btn btn-secondary btn-sm" type="button" onClick={() => setEvent(event)}>{event.title}</button>
          <span>{event.source_time_s != null ? `${event.source_time_s.toFixed(2)} s source` : 'Source time unavailable'}</span>
        </li>)}</ul> : <p className="empty-state">No event markers for this evidence window.</p>}
      </section>
      <InvestigationNotes artifact={artifact} point={activePoint} canWrite={canWrite} mapped={mapped} seek={seek} />
    </div>
    {comparison && (peer?.data ? <Comparison current={primary} peer={peer.data} clear={clearComparison} />
      : <section className="panel"><p role={peer?.error ? 'alert' : 'status'}>{peer?.error ?? 'Loading comparison…'}</p>
        <button className="btn btn-secondary btn-sm" type="button" onClick={clearComparison}>Clear comparison</button></section>)}
  </div>;
}

export default function InvestigationWorkspace() {
  const { account } = useAuth();
  const [params, update] = useSearchParams();
  const [comparison, setComparison] = useState<ArtifactRef | null>(null);
  const [focusedEvent, setFocusedEvent] = useState<InvestigationEvent | null>(null);
  const kind = params.get('kind');
  const id = params.get('id');
  const artifact = id && (kind === 'job' || kind === 'live') ? { kind, id } as ArtifactRef : null;
  const pairedEvent = focusedEvent && focusedEvent.artifact_id === artifact?.id && focusedEvent.artifact_kind === artifact?.kind ? focusedEvent : null;

  function select(ref: ArtifactRef | null) {
    setComparison(null);
    update(ref ? { kind: ref.kind, id: ref.id } : {}, { replace: true });
  }

  return <div className="inv-workspace" data-testid="investigation-workspace">
    <header className="inv-heading"><div><h2>Historical investigation</h2><p>Review camera sessions, uploads and their recorded evidence.</p></div>
      <Link to="/history?view=archive" className="btn btn-secondary">Job archive</Link></header>
    <InvestigationInventory open={row => { setFocusedEvent(null); select(row); }} openEvent={event => {
      setFocusedEvent(event);
      select(event.artifact_id && event.artifact_kind ? { kind: event.artifact_kind, id: event.artifact_id } : null);
    }} compare={artifact ? peer => { if (peer.id !== artifact.id || peer.kind !== artifact.kind) setComparison(peer); } : undefined} />
    {artifact && <Review key={`${artifact.kind}:${artifact.id}`} artifact={artifact} focusedEvent={pairedEvent} comparison={comparison}
      setEvent={setFocusedEvent} canWrite={account?.role === 'admin' || account?.role === 'operator'} clearComparison={() => setComparison(null)} />}
    {!artifact && focusedEvent && <EventEvidence event={focusedEvent} />}
  </div>;
}
