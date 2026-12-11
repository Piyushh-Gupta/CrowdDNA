import { useEffect, useState } from 'react';
import { apiClient } from '../../api/client';
import { ObservationStage, type Observation } from './ObservationStage';

interface Preview extends Observation {
  detections: number | null;
  active_tracks: number | null;
  findings: { name: string; state: string; explanation: string }[];
}

export function UploadProgress({ jobId }: { jobId: string }) {
  const [rows, setRows] = useState<Preview[]>([]);
  const [notice, setNotice] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    let timer = 0;
    let after = 0;
    async function load() {
      try {
        const row = await apiClient.get<Preview | null>(`/jobs/${encodeURIComponent(jobId)}/progress?after=${after}`, controller.signal);
        if (controller.signal.aborted) return;
        setNotice('');
        if (row) {
          after = row.sequence;
          setRows(previous => [...previous.slice(-89, -1), ...previous.slice(-1).map(previousRow => ({
            ...previousRow, jpeg: undefined, tracks: [], heatmaps: undefined,
          })), row].slice(-90));
        }
      } catch {
        if (!controller.signal.aborted) setNotice('Preview temporarily unavailable. The job can continue in the background.');
      } finally {
        if (!controller.signal.aborted) timer = window.setTimeout(load, 500);
      }
    }
    void load();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [jobId]);

  const current = rows.at(-1) ?? null;
  const peak = Math.max(1, ...rows.map(row => row.active_tracks ?? 0));
  return <div data-testid="upload-progress">
    <ObservationStage observation={current} fresh={Boolean(current) && !notice} recordOperations={false}
      kpis={[null, current?.active_tracks, null]} sidebar={<section className="panel monitor-side-panel">
      <h2>Provisional findings</h2>
      <p>Counts and explanations update as sampled frames finish. The completed analysis contains the full record.</p>
      {notice && <p role="status">{notice}</p>}
      {current && <>
        <dl className="m96-counts"><div><dt>Active tracks</dt><dd>{current.active_tracks ?? '—'}</dd></div>
          <div><dt>Detections</dt><dd>{current.detections ?? '—'}</dd></div></dl>
        <h3>Tracked people over source time</h3>
        <div className="m96-minichart" role="img" aria-label={`Provisional samples, peak ${peak} tracked people`}>
          {rows.map(row => <span key={row.sequence} title={`${row.timestamp_s.toFixed(2)} s · ${row.active_tracks ?? 'Unavailable'}`} style={{ height: `${Math.max(2, 100 * (row.active_tracks ?? 0) / peak)}%` }} />)}
        </div>
        <p>{rows[0].timestamp_s.toFixed(2)}–{current.timestamp_s.toFixed(2)} s source time</p>
        {current.findings.map((finding, index) => <details key={`${finding.name}-${index}`}><summary>{finding.name} · {finding.state}</summary><p>{finding.explanation}</p></details>)}
      </>}
    </section>} />
  </div>;
}
