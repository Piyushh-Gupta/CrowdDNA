import { useAuth } from '../../../providers/AuthProvider';
import { useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { apiClient, buildUrl } from '../../../api/client';
import type { CombinedDiagnosticReport } from '../../../api/types';
import { SubBar } from '../../../components/layout/SubBar';
import { MetricCard } from '../../../components/ui/MetricCard';
import { endpoint, loadLiveSessions, sessionPath, type LiveSnapshot, type LiveSource, type Measurement } from '../api';
import { LiveRecordingList } from '../components/LiveRecordingList';
import './live.css';

const activeStates = new Set(['connecting', 'streaming', 'reconnecting', 'stopping']);
const exports = ['json', 'csv', 'mot', 'mp4', 'pdf'];

function useLiveSnapshots(id: string, onFrame: (value: LiveSnapshot) => void) {
  const [connected, setConnected] = useState(false);
  const [serverFresh, setServerFresh] = useState(false);
  useEffect(() => {
    if (!id || typeof WebSocket === 'undefined') return;
    let active = true;
    let timer: number | undefined;
    let socket: WebSocket | undefined;
    const connect = () => {
      const url = new URL(buildUrl(sessionPath(id) + '/ws'), window.location.href);
      url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
      socket = new WebSocket(url);
      socket.onopen = () => { if (active) setConnected(true); };
      socket.onmessage = (message) => {
        if (!active) return;
        const payload = JSON.parse(message.data);
        if (payload.type === 'snapshot') {
          setServerFresh(Boolean(payload.observation?.fresh));
          onFrame(payload);
        } else {
          setServerFresh(Boolean(payload.fresh));
        }
      };
      socket.onclose = () => {
        if (!active) return;
        setConnected(false);
        setServerFresh(false);
        timer = window.setTimeout(connect, 1200);
      };
    };
    connect();
    return () => {
      active = false;
      window.clearTimeout(timer);
      socket?.close();
    };
  }, [id, onFrame]);
  return { connected: Boolean(id) && connected, serverFresh };
}

function Preview({ frame, showBoxes, fresh }: { frame: Measurement | null; showBoxes: boolean; fresh: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [displayMs, setDisplayMs] = useState<number | null>(null);
  useEffect(() => {
    if (!frame?.jpeg) return;
    let active = true;
    let paint = 0;
    const bitmap = new Image();
    bitmap.onload = () => {
      paint = window.requestAnimationFrame(() => {
        if (!active || !canvas.current) return;
        const context = canvas.current.getContext('2d');
        if (!context) return;
        canvas.current.width = bitmap.width;
        canvas.current.height = bitmap.height;
        context.drawImage(bitmap, 0, 0);
        if (showBoxes && fresh) {
          context.lineWidth = Math.max(2, bitmap.width / 700);
          context.strokeStyle = '#febc43';
          context.fillStyle = '#febc43';
          context.font = `${Math.max(12, bitmap.width / 86)}px sans-serif`;
          for (const box of frame.tracks) {
            context.strokeRect(box.x, box.y, box.w, box.h);
            context.fillText(String(box.track_id), box.x, Math.max(14, box.y - 3));
          }
        }
        const latency = Math.max(0, Date.now() - frame.captured_at * 1000);
        canvas.current.dataset.displayMs = String(latency);
        canvas.current.dataset.observation = String(frame.observation);
        setDisplayMs(latency);
      });
    };
    bitmap.src = 'data:image/jpeg;base64,' + frame.jpeg;
    return () => { active = false; window.cancelAnimationFrame(paint); };
  }, [frame, showBoxes, fresh]);
  return (
    <div className="live-preview">
      <canvas ref={canvas} data-testid="live-preview" aria-label="Live frame with synchronized track overlays" />
      {!frame?.jpeg && <span className="live-preview-empty">Awaiting a live frame</span>}
      {frame?.jpeg && <span className="live-preview-caption">{fresh ? 'Fresh observation' : 'Observation stale'} · {displayMs?.toFixed(0) ?? '—'} ms to display</span>}
    </div>
  );
}

function RollingChart({ rows }: { rows: Measurement[] }) {
  const end = rows.at(-1)?.timestamp_s ?? 0;
  const start = Math.max(0, end - 30);
  const shown = rows.filter((row) => row.timestamp_s >= start && row.fresh && row.estimated_count !== null);
  if (shown.length === 0) return <p>Count history appears after fresh observations arrive.</p>;
  const maxCount = Math.max(1, ...shown.map((row) => row.estimated_count ?? 0));
  const points = shown.map((row) => [
    10 + (row.timestamp_s - start) / Math.max(1, end - start) * 580,
    102 - (row.estimated_count ?? 0) / maxCount * 92,
  ].join(',')).join(' ');
  return (
    <>
      <svg viewBox="0 0 600 113" className="live-chart" role="img" aria-label="Rolling headcount chart">
        <polyline points={points} fill="none" stroke="currentColor" strokeWidth="2" />
      </svg>
      <p className="live-muted">Last 30 seconds · {shown.length} plotted observations · peak {maxCount}</p>
    </>
  );
}

export function LiveMonitorPage() {
  const viewer = useAuth().account?.role === "viewer";
  const [params] = useSearchParams();
  const archivedId = params.get('session');
  const [sources, setSources] = useState<LiveSource[]>([]);
  const [source, setSource] = useState('');
  const [mode, setMode] = useState('discrete_tracking');
  const [sampling, setSampling] = useState('fixed');
  const [interval, setInterval] = useState(3);
  const [timeout, setTimeoutSeconds] = useState(8);
  const [loop, setLoop] = useState(false);
  const [record, setRecord] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(60);
  const [calibration, setCalibration] = useState('');
  const [notifications, setNotifications] = useState(false);
  const [persistence, setPersistence] = useState(1);
  const [hysteresis, setHysteresis] = useState(1);
  const [cooldown, setCooldown] = useState(15);
  const [current, setCurrent] = useState<LiveSnapshot | null>(null);
  const [history, setHistory] = useState<LiveSnapshot[]>([]);
  const [observations, setObservations] = useState<Measurement[]>([]);
  const [frame, setFrame] = useState<Measurement | null>(null);
  const [archivedReport, setArchivedReport] = useState<CombinedDiagnosticReport | null>(null);
  const [showBoxes, setShowBoxes] = useState(true);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const chartRef = useRef<number>(0);
  const lastFrame = useRef<number>(0);
  const observerSession = useRef('');
  const operation = useRef(false);
  const inFlight = useRef<string>('');

  useEffect(() => {
    const controller = new AbortController();
    apiClient.get<LiveSource[]>(endpoint + '/sources', controller.signal).then((available) => {
      setSources(available);
      setSource((prior) => prior || available[0]?.id || '');
    }).catch((cause: Error) => { if (!controller.signal.aborted) setError(cause.message); });
    loadLiveSessions(controller.signal).then((sessions) => {
      setHistory(sessions);
      if (!archivedId) {
        setCurrent((prior) => prior ?? sessions.find((session) => activeStates.has(session.state)) ?? null);
      }
    }).catch(() => {});
    return () => controller.abort();
  }, [archivedId]);

  useEffect(() => {
    if (!archivedId) {
      setArchivedReport(null);
      return;
    }
    const controller = new AbortController();
    apiClient.get<LiveSnapshot>(sessionPath(archivedId), controller.signal).then(setCurrent).catch((cause: Error) => {
      if (!controller.signal.aborted) setError(cause.message);
    });
    apiClient.get<{ observations: Measurement[] }>(sessionPath(archivedId) + '/chart', controller.signal)
      .then((data) => setObservations(data.observations)).catch(() => {});
    apiClient.get<CombinedDiagnosticReport>(sessionPath(archivedId) + '/report', controller.signal)
      .then(setArchivedReport).catch(() => {});
    return () => controller.abort();
  }, [archivedId]);

  const [receive] = useState(() => (snapshot: LiveSnapshot) => {
    setCurrent(snapshot);
    if (observerSession.current !== snapshot.id) {
      observerSession.current = snapshot.id;
      chartRef.current = lastFrame.current = 0;
    }
    const observation = snapshot.observation;
    if (!observation) {
      setFrame((prior) => (prior ? { ...prior, fresh: false } : null));
      return;
    }
    if (observation.observation <= lastFrame.current) return;
    lastFrame.current = observation.observation;
    setFrame(observation);
    if (observation.timestamp_s - chartRef.current >= 0.2 || chartRef.current === 0) {
      chartRef.current = observation.timestamp_s;
      setObservations((rows) => [...rows.slice(-179), { ...observation, jpeg: undefined, tracks: [] }]);
    }
  });

  const active = Boolean(current && activeStates.has(current.state));
  const socketId = current && active ? current.id : '';
  const { connected, serverFresh } = useLiveSnapshots(socketId, receive);
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!active) return;
    const tick = window.setInterval(() => setNow(Date.now()), 250);
    return () => window.clearInterval(tick);
  }, [active]);
  const age = frame ? Math.max(0, now - frame.captured_at * 1000) : null;
  const fresh = Boolean(frame?.fresh && connected && serverFresh && active && age !== null
    && age <= (current?.config.stale_after_s ?? 1) * 1000);
  const data = fresh ? frame : null;

  async function action(type: 'start' | 'stop' | 'reconnect') {
    if (operation.current) return;
    operation.current = true;
    setBusy(true);
    setError('');
    try {
      let id = current?.id;
      if (type === 'start') {
        setFrame(null);
        setObservations([]);
        chartRef.current = lastFrame.current = 0;
        const settings = {
          source_id: source, counting_mode: mode, sampling, interval, timeout_s: timeout,
          replay_loop: loop, recording: record, record_seconds: recordSeconds,
          calibration: calibration.trim() ? JSON.parse(calibration) : null,
          persistence_s: persistence, hysteresis_s: hysteresis, cooldown_s: cooldown,
          experimental_notifications: sampling === 'fixed' && notifications,
        };
        const created = await apiClient.post<LiveSnapshot>(endpoint + '/sessions', settings);
        id = created.id;
        inFlight.current = id;
      }
      if (id) setCurrent(await apiClient.post<LiveSnapshot>(sessionPath(id) + '/' + type, {}));
      if (type === 'stop') loadLiveSessions().then(setHistory).catch(() => {});
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to control the stream.');
      if (type === 'start' && inFlight.current) {
        apiClient.delete(sessionPath(inFlight.current)).catch(() => {});
      }
    } finally {
      inFlight.current = '';
      operation.current = false;
      setBusy(false);
    }
  }

  const status = current?.state ?? 'ready';
  const events = current?.events.slice(-20).reverse() ?? [];
  const dropped = current?.metrics.dropped_frames;
  const expired = current?.metrics.expired_before_analysis;
  const overwritten = dropped == null ? '—' : dropped - (expired ?? 0);
  return (
    <div className="live-page" data-testid="live-monitor-page">
      <SubBar breadcrumbs={['CrowdDNA', 'Live Monitor']} title="Live Telemetry & Spatial Monitor"
        stationName={current?.source.id ?? 'Local workstation'}
        runtimeInfo={current?.metadata.detector_device?.toUpperCase() ?? 'Awaiting session'}
        syncInfo={status} />
      {error && <div className="callout callout-warning" role="alert">{error}</div>}
      <section className="surface-panel live-panel live-controls">
        <h2>Stream connection</h2>
        <div className="live-fields">
          <label>Source<select value={source} onChange={(e) => setSource(e.target.value)} disabled={viewer || active}>
            {!sources.length && <option value="">No sources enrolled</option>}
            {sources.map((item) => <option key={item.id} value={item.id}>{item.id} · {item.kind}</option>)}
          </select></label>
          <label>Counting mode<select value={mode} onChange={(e) => setMode(e.target.value)} disabled={viewer || active}>
            <option value="discrete_tracking">Discrete tracking</option><option value="hybrid">Hybrid</option>
            <option value="standalone_density">Standalone density</option>
          </select></label>
          <label>Sampling<select value={sampling} onChange={(e) => setSampling(e.target.value)} disabled={viewer || active}>
            <option value="adaptive">Adaptive (experimental)</option><option value="fixed">Fixed</option>
          </select></label>
          <label>Frame interval<input type="number" min="1" max="30" value={interval}
            onChange={(e) => setInterval(e.target.valueAsNumber || 1)} disabled={viewer || active} /></label>
          <label>Timeout (seconds)<input type="number" min="1" max="30" value={timeout}
            onChange={(e) => setTimeoutSeconds(e.target.valueAsNumber || 1)} disabled={viewer || active} /></label>
        </div>
        {sampling === 'adaptive' && <p className="live-muted">
          Adaptive sampling failed the dense hybrid count and indicator parity checks. Notifications are disabled.
        </p>}
        <div className="live-actions">
          <label><input type="checkbox" checked={loop} onChange={(e) => setLoop(e.target.checked)} disabled={viewer || active} /> Loop replay</label>
          <label><input type="checkbox" checked={record} onChange={(e) => setRecord(e.target.checked)} disabled={viewer || active} /> Record analyzed frames</label>
          {record && <label>Recording limit (s) <input type="number" min="1" max="1800" value={recordSeconds}
            onChange={(e) => setRecordSeconds(e.target.valueAsNumber || 1)} disabled={viewer || active} /></label>}
          <label><input type="checkbox" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} /> Show track boxes</label>
          <button className="btn btn-primary" disabled={viewer || active || busy || !source} onClick={() => void action('start')}>Start</button>
          <button className="btn btn-secondary" disabled={viewer || !active || busy || status === 'stopping'} onClick={() => void action('reconnect')}>Reconnect</button>
          <button className="btn btn-secondary" disabled={viewer || !active || busy || status === 'stopping'} onClick={() => void action('stop')}>Stop</button>
        </div>
        <details>
          <summary>Calibration and observation settings</summary>
          <label><input type="checkbox" checked={sampling === 'fixed' && notifications}
            disabled={viewer || active || sampling !== 'fixed'} onChange={(e) => setNotifications(e.target.checked)} /> Enable experimental notifications</label>
          <label>Surveyed ground control points<textarea value={calibration} onChange={(e) => setCalibration(e.target.value)}
            placeholder='{"image_points":[[0,0],[1920,0],[1920,1080],[0,1080]],"world_points_m":[[0,0],[10,0],[10,5],[0,5]]}'
            disabled={viewer || active} rows={3} /></label>
          <p className="live-muted">Leave blank for image-space measurements. Use four ordered full-frame corners and surveyed ground-plane coordinates for metric density.</p>
          <div className="live-fields">
            <label>Persistence (s)<input type="number" min="0" max="30" value={persistence} disabled={viewer || active} onChange={(e) => setPersistence(e.target.valueAsNumber || 0)} /></label>
            <label>Hysteresis (s)<input type="number" min="0" max="30" value={hysteresis} disabled={viewer || active} onChange={(e) => setHysteresis(e.target.valueAsNumber || 0)} /></label>
            <label>Cooldown (s)<input type="number" min="0" max="300" value={cooldown} disabled={viewer || active} onChange={(e) => setCooldown(e.target.valueAsNumber || 0)} /></label>
          </div>
        </details>
      </section>
      <div className="live-pair">
        <Preview frame={frame} showBoxes={showBoxes} fresh={fresh} />
        <section className="surface-panel live-panel" aria-label="Current measurements">
          <h2>Current measurements</h2>
          <div className="live-kpis">
            <MetricCard label="Real-time Headcount" value={data?.estimated_count ?? '—'} />
            <MetricCard label="Active tracks" value={data?.active_tracks ?? '—'} />
            <MetricCard label="Flow Alignment Order" value={data?.window?.mean_flow_order_param?.toFixed(2) ?? '—'} />
            <MetricCard label="BBox union coverage" value={data?.regions[0]?.bbox_union_coverage_proxy != null ? (100 * data.regions[0].bbox_union_coverage_proxy).toFixed(1) + '%' : '—'} />
          </div>
          {data?.insight && (
            <div style={{ marginTop: '10px', padding: '10px 12px', borderRadius: '8px', borderLeft: '3px solid var(--color-amber, #FEAE0F)', background: 'rgba(15,23,42,0.04)' }} data-testid="live-observation-insight">
              <div style={{ fontSize: '13.5px', fontWeight: 600 }}>{data.insight.headline}</div>
              <div className="live-muted" style={{ marginTop: '2px' }}>{data.insight.what_changed} · {data.insight.temporal_status}</div>
              <div className="live-muted" style={{ marginTop: '2px' }}>{data.insight.caveat}</div>
            </div>
          )}
          <p>{data?.density_mode === 'PHYSICAL' ? `${data.physical_density_m2 ?? '—'} pedestrians/m²` : 'Image-space measurements · physical calibration required'}</p>
          <p className="live-muted">Analyzed {current?.metrics.analyzed_fps ?? '—'} FPS · capture {current?.metrics.receipt_fps ?? '—'} FPS · interval {current?.metrics.effective_interval ?? '—'} · planned skips {current?.metrics.sampling_skips ?? '—'} · overload drops {overwritten} · expired {expired ?? '—'}</p>
          <p className="live-muted">Capture to result {frame?.latency_ms ?? '—'} ms · freshness {fresh ? `${age?.toFixed(0)} ms` : 'Unavailable'} · RAM {current?.metrics.rss_mib?.toFixed(0) ?? '—'} MiB · VRAM {current?.metrics.vram_mib?.toFixed(0) ?? '—'} MiB</p>
          {data?.observed_interval_s != null && <p className="live-muted">Last observation interval {data.observed_interval_s.toFixed(3)} s</p>}
          {(current?.config.counting_mode ?? mode) !== 'discrete_tracking' && (
            <p className="live-muted">CSRNet {data?.density_map_count?.toFixed(2) ?? '—'} ·
              {data?.density_observed_at ? ` captured ${new Date(data.density_observed_at * 1000).toLocaleTimeString()}` : ' awaiting a fresh estimate'}</p>
          )}
        </section>
      </div>
      <div className="live-pair">
        <section className="surface-panel live-panel"><h2>Rolling headcount</h2><RollingChart rows={observations} /></section>
        <section className="surface-panel live-panel"><h2>Experimental crowd observations</h2>
          <p className="live-muted">Independent behavioral validation is pending.</p>
          <ul className="live-list">{events.map((entry, i) => (
            <li key={`${entry.captured_at ?? entry.at}-${i}`}><time>{new Date(1000 * (entry.captured_at ?? entry.at ?? 0)).toLocaleTimeString()}</time>
              {entry.indicator ? <details><summary>{entry.indicator.name} · {entry.indicator.state}</summary>
                <p>{entry.indicator.explanation}</p></details> : <span>{entry.state} {entry.detail ?? ''}</span>}</li>
          ))}</ul>
        </section>
      </div>
      {data && <section className="surface-panel live-panel"><h2>Indicator evidence</h2>
        {data.indicators.map((indicator) => <details key={indicator.indicator_id}>
          <summary>{indicator.name} · {indicator.state}</summary><p>{indicator.explanation}</p>
          <p className="live-muted">{String(indicator.metadata?.evidence_level ?? indicator.validation_status ?? '')}</p>
        </details>)}
      </section>}
      {current?.recording.enabled && <section className="surface-panel live-panel"><h2>Recording</h2>
        <p>{current.recording.limited_reason ?? (current.recording.exports_ready ? 'Recording ready' : 'Recording analyzed observations')}</p>
        {current.recording.exports_ready && <div className="live-actions">{exports.map((ext) => (
          <a className="btn btn-secondary" key={ext} href={buildUrl(sessionPath(current.id) + '/export/' + ext)} download>{ext.toUpperCase()}</a>
        ))}</div>}
      </section>}
      {archivedReport && <section className="surface-panel live-panel" data-testid="live-recording-report"><h2>Recording Intelligence Summary</h2>
        <p>{archivedReport.executive_summary}</p>
        <p className="live-muted">{archivedReport.significant_intervals.length} episode(s) · Mean {archivedReport.quantitative_findings.mean_selected_headcount.toFixed(1)} · Peak {archivedReport.quantitative_findings.peak_selected_headcount} · {archivedReport.epistemic_notice}</p>
      </section>}
      <LiveRecordingList sessions={history} />
    </div>
  );
}

export default LiveMonitorPage;
