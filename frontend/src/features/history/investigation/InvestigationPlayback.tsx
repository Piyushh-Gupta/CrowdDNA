import { useState, type RefObject } from 'react';
import { Link } from 'react-router-dom';
import { buildUrl } from '../../../api/client';
import { useSpatialPlayback, type SpatialSelection } from '../../product/spatialPlayback';
import { internalEvidencePath, predictiveEvidenceLink, type InvestigationDetail, type InvestigationEvent, type ObservationPoint } from './api';

const mediaNames = {
  ready: 'Footage ready', missing: 'Recording missing', expired: 'Recording expired', corrupt: 'Recording corrupt', unavailable: 'Recording unavailable',
} as const;

export function InvestigationPlayback({ detail, video }: { detail: InvestigationDetail; video: RefObject<HTMLVideoElement | null> }) {
  const [frame, setFrame] = useState<SpatialSelection | null>(null);
  const [overlay, setOverlay] = useState(true);
  const [broken, setBroken] = useState(false);
  const mediaUrl = internalEvidencePath(detail.media.url);
  const mapped = detail.media.mapping_state === 'verified';
  const showVideo = detail.media.state === 'ready' && mediaUrl && !broken;
  useSpatialPlayback(video, showVideo && mapped && overlay ? detail.artifact : undefined, selection => setFrame(selection));
  const exact = overlay && mapped && showVideo ? frame?.[0] : undefined;
  const exactRevision = exact?.observation.geometry_revision;
  const geometry = exactRevision != null ? detail.geometry_revisions.find(row => row.revision === exactRevision && !row.unavailable) : undefined;
  const gateConfiguration = geometry && exact?.observation.gate_revision != null ? detail.gate_revisions.find(row =>
    row.revision === exactRevision && row.gate_revision === exact.observation.gate_revision && !row.unavailable)?.gates : null;
  const dimensions = frame?.[1].image_size;

  return <section className="panel inv-playback" aria-label="Investigation playback">
    <div className="panel-heading"><div><h2>Source footage</h2><p>{mediaNames[detail.media.state]}</p></div>
      {showVideo && mapped && <label className="inv-toggle"><input type="checkbox" checked={overlay}
        onChange={event => { setFrame(null); setOverlay(event.target.checked); }} /> Frozen overlays</label>}
    </div>
    {showVideo ? <div className="inv-media">
      <video ref={video} aria-label="Investigation source video" controls preload="metadata" src={buildUrl(mediaUrl)}
        onError={() => { setBroken(true); setFrame(null); }} />
      {exact && dimensions && <svg viewBox={`0 0 ${dimensions.width} ${dimensions.height}`} aria-label="Exact historical frame overlays"
        preserveAspectRatio="none" role="img" className="inv-media-overlay">
        {geometry?.shapes.map(shape => {
          const points = shape.points.map(([x, y]) => `${x * dimensions.width},${y * dimensions.height}`).join(' ');
          const role = gateConfiguration?.entry_ids.includes(shape.id) ? 'Entry' : gateConfiguration?.midpoint_ids.includes(shape.id) ? 'Midpoint'
            : gateConfiguration?.exit_ids.includes(shape.id) ? 'Exit' : '';
          return shape.kind === 'zone' ? <polygon key={shape.id} points={points}><title>{shape.name}</title></polygon>
            : <polyline key={shape.id} points={points}><title>{role ? `${role} · ${shape.name}` : shape.name}</title></polyline>;
        })}
        {exact.boxes.map(box => <rect key={box.track_id} x={box.x} y={box.y} width={box.w} height={box.h} />)}
      </svg>}
    </div> : <div className="inv-media-empty" role="status">{broken ? 'The recording could not be decoded.' : mediaNames[detail.media.state]}.</div>}
    {showVideo && <p>{mapped ? exact
      ? `Exact observation at ${exact.analysis_seconds.toFixed(2)} s${geometry ? ` · geometry revision ${geometry.revision}` : ' · historical geometry unresolved'}`
      : 'Overlays appear only on exact, verified observations.' : 'Playback is available without verified timestamp alignment.'}</p>}
  </section>;
}

export function ObservationTimeline({ detail, selected, select, openNext, openPrevious }: {
  detail: InvestigationDetail; selected: ObservationPoint | null; select: (point: ObservationPoint) => void;
  openNext?: () => void; openPrevious?: () => void;
}) {
  const observedBases = Array.from(new Set(
    detail.timeline.filter(point => point.valid && point.occupancy_basis).map(point => point.occupancy_basis!),
  ));
  const mixedBasis = detail.measurement_provenance?.mixed_basis || observedBases.length > 1;
  const provenanceParts = [
    detail.source_clock && `clock: ${detail.source_clock.replaceAll('_', ' ')}`,
    detail.counting_mode && `mode: ${detail.counting_mode.replaceAll('_', ' ')}`,
  ].filter(Boolean);

  return <section className="panel" aria-label="Observation timeline">
    <div className="panel-heading"><div><h2>Observation timeline</h2>
      <p>Source time and observed occupancy.{provenanceParts.length ? ` (${provenanceParts.join(' · ')})` : ''}</p>
      {mixedBasis && <p role="status"><small>Mixed measurement bases in window; continuity breaks mark basis transitions.</small></p>}
    </div></div>
    {detail.timeline.length ? <div className="inv-scroll inv-observations"><table>
      <thead><tr><th scope="col">Source time</th><th scope="col">Occupancy</th><th scope="col">Basis</th><th scope="col">Alignment</th></tr></thead>
      <tbody>{detail.timeline.map((point, index) => <tr key={`${point.epoch}:${point.source_frame_index}:${index}`}
        data-continuity-break={point.gap_before ? 'true' : undefined}>
        <td><button className="btn btn-secondary btn-sm" type="button" aria-pressed={selected === point} onClick={() => select(point)}>
          {point.source_time_s.toFixed(2)} s</button>{point.gap_before && <small>
            {point.basis_transition
              ? `Continuity break · ${point.basis_transition.replace('->', ' → ').replaceAll('_', ' ')}`
              : 'Continuity break'}
          </small>}</td>
        <td>{point.valid ? point.occupancy ?? '—' : 'Unavailable'}</td>
        <td>{point.valid && point.occupancy_basis ? point.occupancy_basis.replaceAll('_', ' ') : '—'}</td>
        <td>{point.media_time_s != null && detail.media.mapping_state === 'verified' ? 'Verified' : 'Source time only'}</td>
      </tr>)}</tbody>
    </table></div> : <p className="empty-state">No authoritative observations in this window.</p>}
    {(openNext || openPrevious) && <div className="inv-actions inv-pagination" aria-label="Observation pagination">
      <button type="button" className="btn btn-secondary btn-sm" disabled={!openPrevious} onClick={openPrevious}>Earlier observations</button>
      <button type="button" className="btn btn-secondary btn-sm" disabled={!openNext} onClick={openNext}>Later observations</button>
    </div>}
  </section>;
}

export function EventEvidence({ event, detail, seek }: { event: InvestigationEvent; detail?: InvestigationDetail; seek?: (time: number | null) => void }) {
  const queue = detail?.linked_evidence.queue_reports.find(row => row.queue_id === event.queue_id && row.revision === event.queue_revision);
  const queueLink = detail?.artifact.camera_id && queue
    ? `/queues?${new URLSearchParams({ camera: detail.artifact.camera_id, queue: queue.queue_id, session: queue.session_id, revision: String(queue.revision) })}` : null;
  const anomaly = event.kind === 'anomaly' && detail?.linked_evidence.predictive_url ? predictiveEvidenceLink(detail.artifact) : null;
  return <section className="panel" aria-label="Selected event evidence">
    <h2>{event.title}</h2><p>{event.kind}{event.severity && ` · ${event.severity}`}{event.source_time_s != null && ` · ${event.source_time_s.toFixed(2)} s source`}</p>
    {event.evidence_classification && <p>{event.evidence_classification.replaceAll('_', ' ')}</p>}
    {event.queue_id && event.queue_revision != null && <p>Queue revision {event.queue_revision}</p>}
    {event.kind === 'anomaly' && <p>Experimental predictive evidence.</p>}
    <div className="inv-actions">
      {event.media_time_s != null && detail?.media.mapping_state === 'verified' && seek &&
        <button type="button" className="btn btn-secondary btn-sm" onClick={() => seek(event.media_time_s)}>Seek event in recording</button>}
      {event.incident_id && <Link className="btn btn-secondary btn-sm" to={`/logs?incident=${encodeURIComponent(event.incident_id)}`}>Open incident</Link>}
      {queueLink && <Link className="btn btn-secondary btn-sm" to={queueLink}>Open measured queue session</Link>}
      {anomaly && <Link className="btn btn-secondary btn-sm" to={anomaly}>Open predictive evidence</Link>}
    </div>
  </section>;
}
