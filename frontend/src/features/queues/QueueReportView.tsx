import { useState, type RefObject } from 'react';
import type { QueueEvent, QueueSample, QueueSessionReport } from './api';

const number = (value: number | null | undefined, digits = 0) => value == null ? '—' : value.toFixed(digits);

export function QueueCards({ sample }: { sample: QueueSample | null | undefined }) {
  const fields = [
    ['Observed occupancy', number(sample?.valid ? sample.occupancy : null), 'Visible tracked people inside the region'],
    ['Estimated queue length', number(sample?.valid ? sample.estimated_queue_length : null), 'Visible count used as a queue-length estimate'],
    ['Exit throughput', number(sample?.throughput_per_min, 1), 'Directed exits per minute of observation time'],
    ['Mean observed wait', number(sample?.observed_wait_mean_s, 1), 'Seconds across complete waiting trajectories'],
  ];
  return <div className="queue-kpi-grid" aria-label="Queue measurements">{fields.map(([label, value, description]) =>
    <section className="metric-card queue-kpi" key={label} aria-label={label}>
      <h3>{label}</h3><strong>{value}</strong><p>{description}</p>
    </section>)}
  </div>;
}

const timelineFields = {
  occupancy: ['Observed occupancy', 'people'],
  throughput_per_min: ['Exit throughput', 'exits/min'],
  observed_wait_mean_s: ['Mean observed wait', 'seconds'],
} as const;
type TimelineMetric = keyof typeof timelineFields;

function makePaths(samples: QueueSample[], field: TimelineMetric, maxSeconds: number, maxValue: number) {
  if (!samples.length) return [];
  const paths: string[][] = [];
  let segment: string[] | null = null;
  const t0 = samples[0].timestamp_s;
  for (const row of samples) {
    const value = row[field];
    if (!row.valid || value == null) {
      segment = null;
      continue;
    }
    if (!segment || row.gap_before) {
      segment = [];
      paths.push(segment);
    }
    segment.push(`${(48 + ((row.timestamp_s - t0) / maxSeconds) * 576).toFixed(2)},${(180 - (value / maxValue) * 150).toFixed(2)}`);
  }
  return paths;
}

const reportLabel = (report: QueueSessionReport) => `${new Date(report.started_at * 1000).toLocaleDateString()} / rev ${report.definition.revision}`;

export function QueueTrendChart({ report, comparison }: { report: QueueSessionReport; comparison?: QueueSessionReport | null }) {
  const [metric, setMetric] = useState<TimelineMetric>('occupancy');
  const series = [report, ...(comparison ? [comparison] : [])];
  const maxSeconds = Math.max(1, ...series.map(({ series: rows }) =>
    (rows.at(-1)?.timestamp_s ?? 0) - (rows[0]?.timestamp_s ?? 0)));
  const maxValue = Math.max(1, ...series.flatMap(item => item.series.map(row => row.valid ? row[metric] ?? 0 : 0)));
  const currentData = series.map(item => makePaths(item.series, metric, maxSeconds, maxValue));
  return <section className="panel queue-chart" aria-label="Queue trends">
    <div className="panel-heading">
      <div><h2>Queue trends</h2><p>Elapsed from the first retained sample in each session.</p></div>
      <label>Chart measurement<select value={metric} onChange={event => setMetric(event.target.value as TimelineMetric)}>
        {Object.entries(timelineFields).map(([key, [label]]) => <option key={key} value={key}>{label}</option>)}
      </select></label>
    </div>
    {comparison && report.definition.revision !== comparison.definition.revision &&
      <p role="status">The sessions used different geometry revisions. Interpret the series with their original queue definitions.</p>}
    {currentData.some(paths => paths.length) ? <>
      <svg className="queue-chart-svg" viewBox="0 0 650 218" role="img" aria-label={`${timelineFields[metric][0]} by elapsed session time`}>
        {[0, 1, 2, 3].map(tick => {
          const y = 180 - tick * 50;
          return <g key={tick}><line className="queue-grid-line" x1={48} x2={624} y1={y} y2={y} />
            <text x="40" y={y + 4} textAnchor="end">{(maxValue * tick / 3).toFixed(maxValue < 10 ? 1 : 0)}</text></g>;
        })}
        {[0, 1, 2, 3].map(tick => <text key={tick} x={48 + tick * 192} y="200" textAnchor="middle">{number(maxSeconds * tick / 3, maxSeconds < 12 ? 1 : 0)} s</text>)}
        <text x="48" y="19">{timelineFields[metric][1]}</text>
        {currentData.map((paths, index) => <g className={index === 0 ? 'queue-primary-series' : 'queue-comparison-series'} key={series[index].session_id}>
          {paths.map((points, segmentIndex) => {
            const [x, y] = points[0].split(',');
            return points.length > 1 ? <polyline key={segmentIndex} points={points.join(' ')} />
              : <circle key={segmentIndex} cx={x} cy={y} r="3" />;
          })}
        </g>)}
      </svg>
      <ul className="queue-legend"><li><span />Selected session · {reportLabel(report)}</li>
        {comparison && <li><span />Comparison · {reportLabel(comparison)}</li>}
      </ul>
    </> : <p className="empty-state">This measurement needs more supported observations.</p>}
  </section>;
}

const eventNames: Record<QueueEvent['kind'], string> = {
  arrival: 'Arrival', service: 'Service', exit: 'Exit', wait_observed: 'Observed wait', wait_censored: 'Censored wait',
};

export function QueueEvidenceDetails({ report, video }: { report: QueueSessionReport; video: RefObject<HTMLVideoElement | null> }) {
  const [shown, setShown] = useState(20);
  const [seekNotice, setSeekNotice] = useState('');
  const summary = report.summary;
  const clockLabel = report.clock === 'session_source_aligned' ? 'Source-aligned session time'
    : report.clock === 'session_receipt' ? 'Capture-receipt session time' : 'Session time';
  return <div className="queue-evidence-details">
    <section className="panel" aria-label="Operational definitions and wait evidence">
      <h2>Flow and waits</h2>
      <dl className="queue-measurement-list">
        <div><dt>Directed arrivals</dt><dd>{number(summary?.arrivals)} · {number(summary?.arrival_rate_per_min, 1)} per min</dd></div>
        <div><dt>Directed service</dt><dd>{report.definition.service_gate ? `${number(summary?.services)} · ${number(summary?.service_rate_per_min, 1)} per min` : 'Service gate unavailable'}</dd></div>
        <div><dt>Directed exits</dt><dd>{number(summary?.exits)} · {number(summary?.throughput_per_min, 1)} per min</dd></div>
        <div><dt>Observed waits</dt><dd>{number(summary?.observed_wait_count)}</dd></div>
        <div><dt>Incomplete or censored</dt><dd>{number(summary?.censored_wait_count)} closed · {number(summary?.active_wait_count)} open</dd></div>
        <div><dt>Estimated wait</dt><dd>Unavailable</dd></div>
        <div><dt>Queue growth <span className="queue-experimental">Experimental</span></dt><dd>{number(summary?.growth_per_min, 1)} people/min</dd></div>
        <div><dt>Measurement clock</dt><dd>{clockLabel}</dd></div>
      </dl>
      <p>Observed waits require a continuous track from the entry gate to {report.definition.service_gate ? 'the service gate' : 'the exit gate'}. Incomplete and censored tracks are excluded from the mean.</p>
      <p>Measurements use this camera’s observed tracks and image-space geometry. Counts from different cameras can overlap.</p>
    </section>
    <section className="panel queue-events" aria-label="Queue evidence events">
      <h2>Queue evidence events</h2>
      {report.limits.events_truncated === true && <p role="status">Showing the most recent retained events. Session totals include earlier evidence.</p>}
      {report.events.length ? <>
        <div className="queue-event-scroll"><table><thead><tr><th scope="col">Session time</th><th scope="col">Event</th><th scope="col">Evidence</th></tr></thead>
          <tbody>{report.events.slice(-shown).toReversed().map(event => <tr key={event.id}>
            <td>{number(event.timestamp_s, 2)} s</td>
            <td>{eventNames[event.kind]}{event.wait_s != null && ` · ${number(event.wait_s, 1)} s`}
              <small>Epoch {event.epoch} · track {event.track_id}{event.reason && ` · ${event.reason.replaceAll('_', ' ')}`}</small></td>
            <td>{event.media_us != null && report.recording_available
              ? <button className="btn btn-secondary btn-sm" type="button" onClick={() => {
                const target = video.current;
                const seconds = event.media_us! / 1e6;
                if (target && Number.isFinite(target.duration) && seconds >= 0 && seconds <= target.duration) {
                  target.currentTime = seconds;
                  setSeekNotice(`Recording moved to ${number(seconds, 2)} s.`);
                } else setSeekNotice('The matched recording frame is unavailable.');
              }}>Seek video</button> : 'No synced frame'}</td>
          </tr>)}</tbody></table></div>
        {shown < report.events.length && <button className="btn btn-secondary btn-sm" type="button" onClick={() => setShown(shown + 20)}>Show earlier events</button>}
        {seekNotice && <p role="status">{seekNotice}</p>}
      </> : <p className="empty-state">No queue events have been observed in this session.</p>}
    </section>
  </div>;
}
