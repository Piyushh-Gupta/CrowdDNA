import { useEffect, useMemo, useRef, useState } from 'react';
import type { Position, SimulationFrame, SimulationRun, SimulationSummary } from './api';
import { SimulationLayoutView } from './SimulationLayoutView';

const displayNumber = (value: number | null, digits = 2) => value == null ? '—' : Number(value.toFixed(digits)).toLocaleString();

export function SimulationStatus({ status }: { status: SimulationRun['status'] }) {
  const label = { queued: 'Queued', running: 'Running', completed: 'Completed', failed: 'Failed', cancelled: 'Cancelled' }[status];
  return <span className={`sim-status sim-status-${status}`}>{label}</span>;
}

const summaryRows: { key: keyof SimulationSummary; label: string; multiplier?: number }[] = [
  { key: 'spawned_total', label: 'Arrived' },
  { key: 'exited_total', label: 'Exited' },
  { key: 'remaining', label: 'Remaining' },
  { key: 'peak_occupancy', label: 'Peak occupancy' },
  { key: 'peak_density_people_per_m2', label: 'Peak density (people/m²)' },
  { key: 'average_exit_rate_per_minute', label: 'Exit rate (people/min)' },
  { key: 'peak_queue_length', label: 'Peak queue length' },
  { key: 'mean_service_wait_s', label: 'Mean service wait (s)' },
  { key: 'mean_slow_fraction', label: 'Mean slow share (%)', multiplier: 100 },
];

function metricValue(summary: SimulationSummary, row: typeof summaryRows[number]) {
  const value = summary[row.key];
  return displayNumber(value == null ? null : value * (row.multiplier ?? 1));
}

export function RunComparison({ current, comparison }: { current: SimulationRun; comparison: SimulationRun }) {
  if (!current.result || !comparison.result) return <p role="status">Both runs must finish before comparison.</p>;
  const first = current.result.summary;
  const second = comparison.result.summary;
  return <section className="panel" aria-label="Simulation comparison">
    <h2>Run comparison</h2>
    <p>These synthetic summaries use each run’s full window. Check the inputs when comparing different durations or layouts.</p>
    <div className="sim-scroll"><table>
      <thead><tr><th>Measure</th><th>{current.scenario_name} · rev {current.scenario_revision}</th><th>{comparison.scenario_name} · rev {comparison.scenario_revision}</th></tr></thead>
      <tbody>
        <tr><th scope="row">Seed</th><td>{current.seed}</td><td>{comparison.seed}</td></tr>
        <tr><th scope="row">Population</th><td>{current.config.parameters.population}</td><td>{comparison.config.parameters.population}</td></tr>
        <tr><th scope="row">Duration (s)</th><td>{current.config.parameters.duration_s}</td><td>{comparison.config.parameters.duration_s}</td></tr>
        <tr><th scope="row">Layout (m)</th><td>{current.config.layout.width_m} × {current.config.layout.height_m}</td>
          <td>{comparison.config.layout.width_m} × {comparison.config.layout.height_m}</td></tr>
        <tr><th scope="row">Arrivals per second</th><td>{current.config.parameters.arrival_rate_per_s}</td><td>{comparison.config.parameters.arrival_rate_per_s}</td></tr>
        <tr><th scope="row">Desired speed (m/s)</th><td>{current.config.parameters.desired_speed_mps}</td><td>{comparison.config.parameters.desired_speed_mps}</td></tr>
        <tr><th scope="row">Service time (s)</th><td>{current.config.parameters.service_time_s}</td><td>{comparison.config.parameters.service_time_s}</td></tr>
        {summaryRows.map(row => <tr key={row.key}><th scope="row">{row.label}</th><td>{metricValue(first, row)}</td><td>{metricValue(second, row)}</td></tr>)}
      </tbody>
    </table></div>
  </section>;
}

function TrajectoryChart({ frames, position }: { frames: SimulationFrame[]; position: number }) {
  const width = 540;
  const bottom = 120;
  const left = 30;
  const right = width - 20;
  const maxCount = Math.max(1, ...frames.map(frame => Math.max(frame.occupancy, frame.queue_length)));
  const maxTime = Math.max(1, frames.at(-1)?.time_s ?? 1);
  const x = (time: number) => left + time / maxTime * (right - left);
  const y = (count: number) => bottom - count / maxCount * 94;
  const series = (key: 'occupancy' | 'queue_length') => frames.map(frame => `${x(frame.time_s)},${y(frame[key])}`).join(' ');

  return <section className="sim-chart" aria-label="Synthetic occupancy and queue chart">
    <h3>Occupancy and queue</h3>
    <svg viewBox={`0 0 ${width} 146`} role="img" aria-label="Synthetic occupancy and queue length by simulation time">
      <path className="sim-axis" d={`M ${left} 18 V ${bottom} H ${right}`} />
      <text x={left - 5} y={29} textAnchor="end">{maxCount}</text>
      <text x={left - 5} y={bottom} textAnchor="end">0</text>
      <text x={left} y={139}>0 s</text><text x={right} y={139} textAnchor="end">{maxTime} s</text>
      <polyline className="sim-occupancy-line" points={series('occupancy')} />
      <polyline className="sim-queue-line" points={series('queue_length')} />
      <line className="sim-playhead" x1={x(position)} x2={x(position)} y1={18} y2={bottom} />
    </svg>
    <p><span className="sim-occupancy-key">●</span> Occupancy <span className="sim-queue-key">●</span> Queue length</p>
  </section>;
}

function trace(frames: SimulationFrame[], index: number, selected: number | null): Position[] {
  if (selected == null) return [];
  const points: Position[] = [];
  for (let i = index; i >= 0 && points.length < 50; i--) {
    const agent = frames[i].agents.find(row => row.id === selected);
    if (!agent) break;
    points.push([agent.x_m, agent.y_m]);
  }
  return points.reverse();
}

export function SimulationResultView({ run }: { run: SimulationRun }) {
  const result = run.result;
  const frames = useMemo(() => result?.frames ?? [], [result]);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [agent, setAgent] = useState<number | null>(null);
  const cursor = useRef(0);
  const frame = frames[index];
  const end = Math.max(0, frames.length - 1);

  useEffect(() => {
    if (!playing) return;
    const sourceStart = frames[cursor.current]?.time_s;
    if (sourceStart == null) return;
    const origin = performance.now();
    let animation = 0;
    const update = (now: number) => {
      const target = sourceStart + (now - origin) * speed / 1000;
      let next = cursor.current;
      while (next < end && frames[next + 1].time_s <= target) next++;
      if (next !== cursor.current) {
        cursor.current = next;
        setIndex(next);
      }
      if (next === end) setPlaying(false);
      else animation = requestAnimationFrame(update);
    };
    animation = requestAnimationFrame(update);
    return () => cancelAnimationFrame(animation);
  }, [playing, speed, frames, end]);

  if (!result || !frame) return <p role="status">No retained simulation samples are available.</p>;
  const agents = frame.agents.some(row => row.id === agent) || agent == null ? frame.agents : [{ id: agent }, ...frame.agents];

  return <>
    <div className="sim-result-grid">
      <section className="panel" aria-label="Simulation playback">
        <div className="sim-heading"><h2>2D playback</h2><span className="sim-tag">Synthetic</span></div>
        <p>Assumed layout {run.config.layout.width_m} × {run.config.layout.height_m} m</p>
        <SimulationLayoutView layout={run.config.layout} label="Simulated crowd layout" frame={frame}
          selectedAgent={agent} trail={trace(frames, index, agent)} />
        <p className="sim-legend"><span className="sim-entrance">●</span> Entrance <span className="sim-exit">●</span> Exit
          <span className="sim-service">●</span> Service point</p>
        <div className="sim-inline sim-play-controls">
          <button type="button" className="btn btn-primary btn-sm" disabled={end === 0} onClick={() => {
            if (!playing && index === end) { cursor.current = 0; setIndex(0); }
            setPlaying(!playing);
          }}>{playing ? 'Pause simulation playback' : 'Play simulation'}</button>
          <output data-testid="simulation-time">{frame.time_s.toFixed(2)} s</output>
          <label>Playback speed<select value={speed} onChange={event => setSpeed(Number(event.target.value))}>
            <option value={.5}>0.5×</option><option value={1}>1×</option><option value={2}>2×</option>
          </select></label>
        </div>
        <label>Simulation timeline<input type="range" min={0} max={end} value={index} onChange={event => {
          cursor.current = Number(event.target.value);
          setPlaying(false); setIndex(cursor.current);
        }} aria-valuetext={`${frame.time_s.toFixed(2)} seconds`} /></label>
        <label>Pedestrian trail<select value={agent ?? ''} onChange={event => setAgent(event.target.value ? Number(event.target.value) : null)}>
          <option value="">No pedestrian selected</option>
          {agents.map(row => <option key={row.id} value={row.id}>Pedestrian {row.id}</option>)}
        </select></label>
        <dl className="sim-stats" aria-label="Synthetic frame measures">
          <div><dt>Occupancy</dt><dd>{frame.occupancy}</dd></div>
          <div><dt>Density (people/m²)</dt><dd>{displayNumber(frame.density_people_per_m2)}</dd></div>
          <div><dt>Queue length</dt><dd>{frame.queue_length}</dd></div>
          <div><dt>Exited</dt><dd>{frame.exits_total}</dd></div>
          <div><dt>Mean speed (m/s)</dt><dd>{displayNumber(frame.mean_speed_mps)}</dd></div>
          <div><dt>Slow share (%)</dt><dd>{displayNumber(frame.slow_fraction == null ? null : 100 * frame.slow_fraction)}</dd></div>
        </dl>
      </section>
      <section className="panel" aria-label="Synthetic run metrics">
        <h2>Run metrics</h2>
        <dl className="sim-stats">{summaryRows.map(row => <div key={row.key}><dt>{row.label}</dt><dd>{metricValue(result.summary, row)}</dd></div>)}</dl>
        <TrajectoryChart frames={frames} position={frame.time_s} />
        <details><summary>Model and assumptions</summary>
          <p>{result.engine}</p>
          <ul>{result.assumptions.map(assumption => <li key={assumption}>{assumption}</li>)}</ul>
        </details>
      </section>
    </div>
  </>;
}
