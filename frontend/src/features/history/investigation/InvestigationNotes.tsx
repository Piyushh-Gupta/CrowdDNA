import { useCallback, useState } from 'react';
import {
  createEvidenceAnnotation, listEvidenceAnnotations, removeEvidenceAnnotation, replaceEvidenceAnnotation,
  type ArtifactRef, type EvidenceAnnotation, type EvidenceAnnotationInput, type EvidenceAnchorInput,
  type ObservationPoint,
} from './api';
import { useInvestigationQuery } from './useInvestigationQuery';

export function InvestigationNotes({ artifact, point, canWrite, mapped, seek }: {
  artifact: ArtifactRef; point: ObservationPoint | null; canWrite: boolean; mapped: boolean;
  seek: (mediaSeconds: number | null) => void;
}) {
  const { kind, id } = artifact;
  const [refresh, setRefresh] = useState(0);
  const load = useCallback((signal: AbortSignal) => listEvidenceAnnotations({ kind, id }, signal), [kind, id]);
  const query = useInvestigationQuery(load, refresh);
  const [editing, setEditing] = useState<EvidenceAnnotation | null>(null);
  const [annotationType, setAnnotationType] = useState<EvidenceAnnotation['kind']>('note');
  const [text, setText] = useState('');
  const [timestamp, setTimestamp] = useState('');
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [remove, setRemove] = useState<string | null>(null);
  const annotations = query?.data?.annotations ?? [];

  function reselect(row?: EvidenceAnnotation) {
    setEditing(row ?? null);
    setAnnotationType(row?.kind ?? 'note');
    setText(row?.text ?? '');
    setTimestamp(row?.anchor ? String(row.anchor.source_timestamp_s) : '');
  }

  async function mutate(task: () => Promise<unknown>, success: string) {
    setBusy(true);
    setMessage('');
    setError('');
    try { await task(); setRefresh(value => value + 1); setMessage(success); }
    catch (cause) { setError(cause instanceof Error ? cause.message : 'The annotation could not be saved.'); }
    finally { setBusy(false); }
  }

  function save() {
    if (busy || !text.trim()) return;
    let anchor: EvidenceAnchorInput | undefined;
    if (annotationType === 'bookmark') {
      const source_timestamp_s = Number(timestamp);
      if (timestamp === '' || !Number.isFinite(source_timestamp_s) || source_timestamp_s < 0) return;
      const original = editing?.anchor;
      const source = point?.source_time_s === source_timestamp_s ? point : null;
      anchor = { source_timestamp_s,
        source_frame_index: source?.source_frame_index ?? (original?.source_timestamp_s === source_timestamp_s ? original.source_frame_index : undefined),
        epoch: source?.epoch ?? (original?.source_timestamp_s === source_timestamp_s ? original.epoch : undefined),
      };
    }
    const payload: EvidenceAnnotationInput = { kind: annotationType, text: text.trim(), anchor };
    void mutate(async () => {
      if (editing) await replaceEvidenceAnnotation(artifact, editing, payload);
      else await createEvidenceAnnotation(artifact, payload);
      reselect();
    }, annotationType === 'bookmark' ? 'Bookmark saved.' : 'Investigation note saved.');
  }

  return <section className="panel" aria-label="Investigation notes and bookmarks">
    <h2>Notes and bookmarks</h2>
    {query?.error && <p role="alert">{query.error}</p>}
    {error && <p role="alert">{error}</p>}{message && <p role="status">{message}</p>}
    {canWrite && <form className="inv-notes" onSubmit={event => { event.preventDefault(); save(); }}>
      <div className="inv-actions">
        <label>Annotation type<select value={annotationType} onChange={event => {
          const value = event.target.value as EvidenceAnnotation['kind'];
          setAnnotationType(value);
          if (!editing && value === 'bookmark' && point) setTimestamp(String(point.source_time_s));
        }}><option value="note">Note</option><option value="bookmark">Bookmark</option></select></label>
        {annotationType === 'bookmark' && <>
          <label>Bookmark source time (s)<input type="number" min={0} step="any" required value={timestamp} onChange={event => setTimestamp(event.target.value)} /></label>
          <button type="button" className="btn btn-secondary btn-sm" disabled={!point} onClick={() => { if (point) setTimestamp(String(point.source_time_s)); }}>Use selected observation</button>
        </>}
      </div>
      <label>Investigation text<textarea required rows={3} maxLength={2000} value={text} onChange={event => setText(event.target.value)} /></label>
      <div className="inv-actions">
        <button type="submit" className="btn btn-primary btn-sm" disabled={busy || !text.trim()}>{editing ? 'Save annotation changes' : annotationType === 'bookmark' ? 'Save bookmark' : 'Save note'}</button>
        {editing && <button type="button" className="btn btn-secondary btn-sm" disabled={busy} onClick={() => reselect()}>Cancel annotation edit</button>}
      </div>
    </form>}
    {annotations.length ? <ul className="inv-list">{annotations.map(row => <li key={row.id}>
      <div><strong>{row.kind === 'note' ? 'Note' : 'Bookmark'}</strong> · {new Date(row.updated_at * 1000).toLocaleString()} · {row.updated_by}</div>
      <p className="inv-note-text">{row.text}</p>
      {row.anchor && <p>{row.anchor.source_timestamp_s.toFixed(2)} s source · {row.anchor.provenance === 'exact_observation' ? 'Exact observation' : 'Operator position'}</p>}
      <div className="inv-actions">
        {mapped && row.anchor?.media_us != null && row.anchor.provenance === 'exact_observation' &&
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => seek(row.anchor!.media_us! / 1e6)}>Seek bookmark</button>}
        {canWrite && <>
          <button type="button" className="btn btn-secondary btn-sm" disabled={busy} onClick={() => reselect(row)}>Edit annotation</button>
          <button type="button" className="btn btn-secondary btn-sm" disabled={busy} onClick={() => setRemove(remove === row.id ? null : row.id)}>Delete annotation</button>
          {remove === row.id && <button type="button" className="btn btn-secondary btn-sm" disabled={busy} onClick={() => {
            void mutate(async () => { await removeEvidenceAnnotation(artifact, row); setRemove(null); if (editing?.id === row.id) reselect(); }, 'Annotation deleted.');
          }}>Confirm deletion</button>}
        </>}
      </div>
    </li>)}</ul> : <p className="empty-state">No saved annotations.</p>}
  </section>;
}
