import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { apiClient } from '../../api/client';
import { useAuth } from '../../providers/AuthProvider';
import { controlCameraSession, loadCameras, type ManagedCamera } from '../cameras/api';
import { sessionPath, type LiveSnapshot } from '../live/api';
import type { Point } from '../product/operations';
import {
  listQueues, persistQueue, queueExportUrl, queueReport, queueRevisions, queueSessions, retireQueue,
  type QueueDefinition, type QueueDefinitionPayload, type QueueSessionRef,
} from './api';
import { QueueAlerts } from './QueueAlerts';
import { QueueDefinitionEditor } from './QueueDefinitionEditor';
import { QueueLiveFootage, QueueRecordedFootage } from './QueueFootage';
import { QueueCards, QueueEvidenceDetails, QueueTrendChart } from './QueueReportView';
import { makeQueueDraft, type QueueDraft, type QueueShapes, type Sketch } from './geometry';
import './queues.css';

const labelError = (error: unknown, fallback: string) => error instanceof Error ? error.message : fallback;
const sessionKey = (item: QueueSessionRef) => `${item.session_id}:${item.revision}`;
const liveCameraPoll = 4000;

function useWorkspaceQuery<T>(load: ((signal: AbortSignal) => Promise<T>) | null, interval = 0, refresh = 0) {
  const [result, setResult] = useState<{ load: typeof load; data?: T; error?: string } | null>(null);
  useEffect(() => {
    if (!load) return;
    const controller = new AbortController();
    let timer: number | undefined;
    const fetchResult = () => void load(controller.signal).then(data => {
      if (!controller.signal.aborted) setResult({ load, data });
    }).catch(error => {
      if (!controller.signal.aborted) setResult({ load, error: labelError(error, 'Unable to load queue evidence.') });
    }).finally(() => {
      if (interval && !controller.signal.aborted) timer = window.setTimeout(fetchResult, interval);
    });
    fetchResult();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [load, interval, refresh]);
  return result?.load === load ? result : null;
}

function useReport(queueId: string | undefined, row: QueueSessionRef | undefined) {
  const session_id = row?.session_id;
  const revision = row?.revision;
  const fetchReport = useCallback(async (signal: AbortSignal) => {
    if (!queueId || !session_id || revision == null) return null;
    return queueReport(queueId, { session_id, revision }, signal);
  }, [queueId, session_id, revision]);
  return useWorkspaceQuery(session_id ? fetchReport : null, row?.status === 'active' ? 2200 : 0);
}

function sessionLabel(row: QueueSessionRef) {
  const date = new Date(row.started_at * 1000).toLocaleString();
  return `${date} · rev ${row.revision} · ${row.status}`;
}

function CameraQueues({ camera, canEdit, queueId, onQueueChange, refreshCamera, initialSession }: {
  camera: ManagedCamera; canEdit: boolean; queueId: string; onQueueChange: (id: string) => void;
  refreshCamera: () => void; initialSession: string;
}) {
  const [sessionRef, setSessionRef] = useState(initialSession);
  const [comparisonRef, setComparisonRef] = useState('');
  const [edit, setEdit] = useState<{ draft: QueueDraft; saved?: QueueDefinition } | null>(null);
  const [sketch, setSketch] = useState<Sketch | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [reload, setReload] = useState(0);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [retireOpen, setRetireOpen] = useState(false);
  const [lastTask, setLastTask] = useState<QueueDefinition | null>(null);
  const video = useRef<HTMLVideoElement>(null);
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  const { id: cameraId } = camera;
  const activeSessionId = camera.diagnostics.active_session_id;
  const fetchQueues = useCallback((signal: AbortSignal) => listQueues(cameraId, signal), [cameraId]);
  const queueResult = useWorkspaceQuery(fetchQueues, 5000, reload);
  const serverQueues = queueResult?.data?.queues ?? [];
  const queues = lastTask && !serverQueues.some(row => row.id === lastTask.id && row.revision >= lastTask.revision)
    ? [lastTask, ...serverQueues.filter(row => row.id !== lastTask.id)] : serverQueues;
  const definition = queues.find(row => row.id === queueId) ?? (queueId ? undefined : queues[0]);
  const selectedQueue = definition?.id;
  const needsSourceReview = Boolean(definition && definition.source_id !== camera.source_id);

  const fetchSessions = useCallback(async (signal: AbortSignal) => selectedQueue
    ? queueSessions(selectedQueue, signal) : null, [selectedQueue]);
  const sessionResult = useWorkspaceQuery(selectedQueue ? fetchSessions : null, activeSessionId ? 2600 : 5000, reload);
  const sessions = sessionResult?.data?.sessions ?? [];
  const primary = sessionRef
    ? sessions.find(row => sessionKey(row) === sessionRef)
    : sessions.find(row => row.session_id === activeSessionId);
  const compare = primary && sessions.find(row => sessionKey(row) === comparisonRef && sessionKey(row) !== sessionKey(primary));
  const primaryResult = useReport(selectedQueue, primary);
  const compareResult = useReport(selectedQueue, compare || undefined);
  const report = primaryResult?.data;

  const fetchRevisions = useCallback(async (signal: AbortSignal) => selectedQueue
    ? queueRevisions(selectedQueue, signal) : null, [selectedQueue]);
  const revisions = useWorkspaceQuery(historyOpen && selectedQueue ? fetchRevisions : null, 5500, reload);

  const backupId = !activeSessionId && !sessionRef ? camera.last_session_id : null;
  const fetchBackup = useCallback(async (signal: AbortSignal) => backupId
    ? apiClient.get<LiveSnapshot>(sessionPath(backupId), signal) : null, [backupId]);
  const backup = useWorkspaceQuery(backupId ? fetchBackup : null)?.data;
  const isHistorical = Boolean(sessionRef) && primary?.status !== 'active';
  const editingDifferentSource = Boolean(edit && isHistorical && report && report.definition.source_id !== camera.source_id);
  const archiveId = report?.recording_available && isHistorical && !editingDifferentSource ? report.session_id
    : backup?.recording.exports_ready && backup.source.id === camera.source_id ? backup.id : null;
  const liveId = !isHistorical || editingDifferentSource ? activeSessionId : null;
  const shapes: QueueShapes = edit?.draft ?? report?.definition ?? (!sessionRef && !needsSourceReview ? definition : undefined) ?? {};

  function clearEdit() { setEdit(null); setSketch(null); }

  function selectQueue(id: string) {
    clearEdit();
    setSessionRef('');
    setComparisonRef('');
    setHistoryOpen(false);
    setRetireOpen(false);
    onQueueChange(id);
  }

  function addPoint(point: Point) {
    setSketch(prior => prior && prior.points.length < (prior.role === 'region' ? 24 : 2)
      ? { ...prior, points: [...prior.points, point] } : prior);
  }

  async function perform(task: () => Promise<unknown>, success: string) {
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await task();
      setNotice(success);
      setReload(value => value + 1);
    } catch (cause) {
      setError(labelError(cause, 'Unable to update the queue workspace.'));
    } finally {
      setBusy(false);
    }
  }

  async function save(payload: QueueDefinitionPayload) {
    if (!edit) return;
    await perform(async () => {
      const saved = await persistQueue(payload, edit.saved);
      if (!mounted.current) return;
      setLastTask(saved);
      selectQueue(saved.id);
    }, 'Queue revision saved for the next camera session.');
  }

  function control(action: 'start' | 'stop' | 'pause' | 'resume') {
    void perform(async () => {
      await controlCameraSession(camera.id, action);
      if (action === 'start') setSessionRef('');
      refreshCamera();
    }, { start: 'Camera starting.', stop: 'Camera stopping.', pause: 'Camera paused.', resume: 'Camera resumed.' }[action]);
  }

  return <>
    <section className="panel queue-toolbar" aria-label="Queue selection and camera controls">
      <div className="queue-inline">
        <label>Queue<select aria-label="Queue definition" disabled={!queues.length || busy}
          value={definition?.id ?? ''} onChange={event => selectQueue(event.target.value)}>
          {!definition && <option value="">{queueResult == null ? 'Loading queues…' : 'Select a queue'}</option>}
          {queues.map(row => <option key={row.id} value={row.id}>{row.name}{row.retired ? ' (retired)' : ''}</option>)}
        </select></label>
        {canEdit && <button type="button" className="btn btn-primary btn-sm" disabled={busy || Boolean(edit)}
          onClick={() => { setEdit({ draft: makeQueueDraft(camera.id) }); setRetireOpen(false); }}>
          New queue
        </button>}
        {canEdit && definition && !definition.retired && <>
          <button type="button" className="btn btn-secondary btn-sm" disabled={busy || Boolean(edit)}
            onClick={() => setEdit({ draft: makeQueueDraft(camera.id, definition), saved: definition })}>Edit queue</button>
          <button type="button" className="btn btn-secondary btn-sm" disabled={busy || Boolean(edit)}
            onClick={() => setRetireOpen(!retireOpen)} aria-expanded={retireOpen}>Retire queue</button>
        </>}
      </div>
      {retireOpen && definition && <div className="queue-inline">
        <p>Retire {definition.name} for future sessions and keep its recorded history?</p>
        <button type="button" className="btn btn-secondary btn-sm" disabled={busy} onClick={() => {
          void perform(async () => {
            await retireQueue(definition);
            if (!mounted.current) return;
            setLastTask(null);
            setRetireOpen(false);
          }, 'Queue retired for future sessions.');
        }}>Confirm retirement</button>
      </div>}
      <div className="queue-inline">
        <span className="queue-status">Camera {camera.status}</span>
        {canEdit && (activeSessionId ? <>
          {camera.source_kind !== 'replay' && (camera.status === 'paused' || camera.status === 'streaming' || camera.status === 'stale') &&
            <button type="button" className="btn btn-secondary btn-sm" disabled={busy} onClick={() => control(camera.status === 'paused' ? 'resume' : 'pause')}>
              {camera.status === 'paused' ? 'Resume camera' : 'Pause camera'}
            </button>}
          <button type="button" className="btn btn-secondary btn-sm" disabled={busy} onClick={() => control('stop')}>Stop camera</button>
        </> : <button type="button" className="btn btn-secondary btn-sm" disabled={busy || !camera.enabled || !camera.source_available}
          onClick={() => control('start')}>Start camera</button>)}
      </div>
      {queueResult?.error && <p role="alert">{queueResult.error}</p>}
      {sessionResult?.error && <p role="alert">{sessionResult.error}</p>}
      {needsSourceReview && <p role="status" className="queue-notice">The camera source changed. Review the queue on the new footage and save a revision before measuring it in another session.</p>}
      {notice && <p role="status">{notice}</p>}{error && <p role="alert">{error}</p>}
    </section>

    {definition && <section className="panel queue-toolbar" aria-label="Queue session selection">
      <div className="queue-inline">
        <label>Queue session<select aria-label="Queue session" value={sessionRef} onChange={event => {
          setSessionRef(event.target.value); setComparisonRef('');
        }}>
          <option value="">Current camera session</option>
          {sessions.map(row => <option key={sessionKey(row)} value={sessionKey(row)}>{sessionLabel(row)}</option>)}
        </select></label>
        <label>Compare session<select aria-label="Compare session" value={comparisonRef} disabled={!primary}
          onChange={event => setComparisonRef(event.target.value)}>
          <option value="">No comparison</option>
          {sessions.filter(row => !primary || sessionKey(row) !== sessionKey(primary)).map(row =>
            <option value={sessionKey(row)} key={sessionKey(row)}>{sessionLabel(row)}</option>)}
        </select></label>
        <button className="btn btn-secondary btn-sm" type="button" aria-expanded={historyOpen}
          onClick={() => setHistoryOpen(!historyOpen)}>Definition history</button>
        {primary && report && <>
          <a className="btn btn-secondary btn-sm" href={queueExportUrl(definition.id, primary, 'csv')} download>Export CSV</a>
          <a className="btn btn-secondary btn-sm" href={queueExportUrl(definition.id, primary, 'json')} download>Export JSON</a>
        </>}
      </div>
      {primaryResult?.error && <p role="alert">{primaryResult.error}</p>}
      {compareResult?.error && <p role="alert">{compareResult.error}</p>}
      {historyOpen && <div className="queue-history" aria-label="Queue definition history">
        {revisions?.error ? <p role="alert">{revisions.error}</p> : revisions?.data ? <ol>{revisions.data.revisions.map(row => <li key={row.revision}>
          Revision {row.revision} · {row.name} · {new Date(row.created_at * 1000).toLocaleString()} · {row.created_by}{row.retired && ' · Retired'}
        </li>)}</ol> : <p role="status">Loading definition history…</p>}
      </div>}
      <p className="queue-footage-state" role="status">
        {report ? `Revision ${report.definition.revision} · ${report.status} session${report.summary?.timestamp_s != null ? ` · last measurement ${report.summary.timestamp_s.toFixed(2)} s` : ''}`
          : primary ? 'Loading queue measurements…' : 'No measured queue session selected.'}
      </p>
      {report?.summary && report.status === 'active' && ((report.runtime_state ?? camera.status) !== 'streaming' || !camera.diagnostics.fresh) &&
        <p className="queue-notice" role="status">Last observed measurements. Current camera observations are unavailable.</p>}
      {report?.measurement_status === 'insufficient_data' && <p role="status">More supported observations are needed.</p>}
    </section>}

    <QueueCards sample={report?.summary} />

    <div className="queue-layout">
      <section className="panel queue-footage" aria-label="Queue camera evidence">
        <div className="panel-heading"><div><h2>Camera evidence</h2><p>{camera.display_name}</p></div>
          {report && <Link className="btn btn-secondary btn-sm" to={`/monitoring?source=camera&session=${encodeURIComponent(report.session_id)}`}>
            Open in Monitoring
          </Link>}
        </div>
        {edit && <p className="queue-notice">Draft geometry over camera evidence. Saved session metrics use their recorded revision.</p>}
        {editingDifferentSource && <p className="queue-notice">The historical recording came from another source. Use footage from the current source to draw this revision.</p>}
        {!edit && liveId && !report && definition && !needsSourceReview &&
          <p className="queue-notice">Showing the saved definition. The active session may have started before this revision.</p>}
        {archiveId ? <QueueRecordedFootage key={archiveId} id={archiveId} video={video} shapes={shapes} sketch={sketch} addPoint={addPoint} />
          : liveId ? <QueueLiveFootage key={liveId} id={liveId} staleAfterS={camera.config.stale_after_s} shapes={shapes} sketch={sketch} addPoint={addPoint} />
          : <div className="queue-footage-empty">{isHistorical ? 'No retained recording for this session.' : 'Start the camera for live editing or select an available recording.'}</div>}
        {(archiveId || liveId) && <ul className="queue-legend queue-geometry-legend">
          <li><span />Region</li><li><span />Entry</li><li><span />Exit</li>{shapes.service_gate && <li><span />Service</li>}
        </ul>}
      </section>
      {edit ? <section className="panel"><QueueDefinitionEditor draft={edit.draft}
        onChange={draft => setEdit({ ...edit, draft })} sketch={sketch} setSketch={setSketch} addPoint={addPoint}
        save={value => void save(value)} busy={busy} cancel={clearEdit} /></section>
        : report ? <QueueTrendChart report={report} comparison={compareResult?.data} />
          : <section className="panel"><h2>Queue trends</h2>
            <p>{definition ? 'Queue measurements appear after a camera session starts using this definition.'
              : 'Define a queue region and entry and exit gates to measure visible queue occupancy and flow.'}</p>
          </section>}
    </div>

    {report && <QueueEvidenceDetails key={`${report.session_id}:${report.definition.revision}`} report={report} video={video} />}
    {definition && <QueueAlerts key={definition.id} definition={definition} camera={camera} canEdit={canEdit} />}
  </>;
}

export default function QueueWorkspace() {
  const { account } = useAuth();
  const [search, setSearch] = useSearchParams();
  const [reload, setReload] = useState(0);
  const fetchCameras = useCallback((signal: AbortSignal) => loadCameras(undefined, signal), []);
  const data = useWorkspaceQuery(fetchCameras, liveCameraPoll, reload);
  const cameras = data?.data?.cameras ?? [];
  const cameraId = search.get('camera') ?? '';
  const camera = cameras.find(row => row.id === cameraId) ?? (cameraId ? undefined : cameras[0]);
  const queueId = search.get('queue') ?? '';
  const initialSession = search.get('session') && search.get('revision') ? `${search.get('session')}:${search.get('revision')}` : '';
  const canEdit = Boolean(camera && account && (account.role === 'admin' || (account.role === 'operator' && camera.owner_username === account.username)));
  return <div className="queue-workspace" data-testid="queue-workspace">
    <header className="queue-head">
      <div><h2>Queue intelligence</h2><p>Review visible queue occupancy, flow and waiting with camera-linked evidence.</p></div>
      <label>Camera<select aria-label="Queue camera" value={camera?.id ?? ''} disabled={!cameras.length}
        onChange={event => setSearch({ camera: event.target.value }, { replace: true })}>
        {!camera && <option value="">{data ? 'Select a camera' : 'Loading cameras…'}</option>}
        {cameras.map(row => <option value={row.id} key={row.id}>{row.display_name}</option>)}
      </select></label>
    </header>
    {data?.error && <p role="alert">{data.error}</p>}
    {!camera && data?.data && <section className="panel"><h2>Managed camera required</h2>
      <p>Select an authorized camera to open its queues, or enroll a source from Camera management.</p>
      <Link className="btn btn-primary btn-sm" to="/cameras">Open cameras</Link>
    </section>}
    {camera && <CameraQueues key={camera.id} camera={camera} canEdit={canEdit} queueId={queueId}
      initialSession={initialSession} onQueueChange={queue => setSearch({ camera: camera.id, queue }, { replace: true })}
      refreshCamera={() => setReload(value => value + 1)} />}
  </div>;
}
