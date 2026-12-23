import { useAuth } from '../../../providers/AuthProvider';
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { apiClient, buildUrl } from '../../../api/client';
import type { CombinedDiagnosticReport } from '../../../api/types';
import { SubBar } from '../../../components/layout/SubBar';
import { MetricCard } from '../../../components/ui/MetricCard';
import { endpoint, loadLiveDiagnostics, loadLiveSessions, sessionPath, type LiveDiagnosticsResponse, type LiveSnapshot, type LiveSource, type Measurement } from '../api';
import { LiveRecordingList } from '../components/LiveRecordingList';
import { ObservationStage } from '../../product/ObservationStage';
import { resolveHistoricalOverlays } from '../../product/historicalOverlays';
import {
  operationalPath,
  readSnapshotHistory,
  type OperationalSnapshotHistory,
  type OperationalTelemetry,
} from '../../product/operationalArchive';
import type { PassageGateConfig, SelectedTrackIdentity } from '../../product/passageAnalytics';
import { PassageWorkspace } from '../../product/PassageWorkspace';
import { useSpatialPlayback, type SpatialFrame } from '../../product/spatialPlayback';
import { useSpatialPanel } from '../../product/SpatialPanel';
import { SceneEditor, SceneFootageOverlay } from '../../product/SceneLayoutEditor';
import '../../product/twinWorkspace.css';
import './live.css';

const activeStates = new Set(['connecting', 'streaming', 'reconnecting', 'paused', 'stopping']);
const TERMINAL_SESSION_STATES = new Set(['stopped', 'completed', 'failed']);
const MAX_RECONNECT_ATTEMPTS = 5;
const exports = ['json', 'csv', 'mot', 'mp4', 'pdf'];

function useLiveSnapshots(id: string, onFrame: (value: LiveSnapshot) => void) {
  const [connected, setConnected] = useState(false);
  const [serverFresh, setServerFresh] = useState(false);
  useEffect(() => {
    setConnected(false);
    setServerFresh(false);
    if (!id || typeof WebSocket === 'undefined') return;
    let active = true;
    let attempt = 0;
    let terminal = false;
    let timer: number | undefined;
    let currentSocket: WebSocket | undefined;

    const connect = () => {
      if (!active) return;
      let socketDisposed = false;
      const url = new URL(buildUrl(sessionPath(id) + '/ws'), window.location.href);
      url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
      const socket = new WebSocket(url);
      currentSocket = socket;

      socket.onopen = () => {
        if (!active || socketDisposed) return;
        attempt = 0;
        setConnected(true);
      };
      socket.onmessage = (message) => {
        if (!active || socketDisposed) return;
        let payload: (LiveSnapshot & { type?: string; fresh?: boolean }) | null = null;
        try {
          payload = JSON.parse(String(message.data)) as LiveSnapshot & { type?: string; fresh?: boolean };
        } catch {
          return;
        }
        if (!payload || typeof payload !== 'object') return;
        if (payload.id && payload.id !== id) return;
        if (payload.type === 'snapshot') {
          if (payload.id !== id) return;
          if (TERMINAL_SESSION_STATES.has(payload.state)) terminal = true;
          setServerFresh(Boolean(payload.observation?.fresh));
          onFrame(payload);
        } else {
          if (typeof payload.state === 'string' && TERMINAL_SESSION_STATES.has(payload.state)) {
            terminal = true;
          }
          setServerFresh(Boolean(payload.fresh));
        }
      };
      socket.onclose = (event: CloseEvent) => {
        if (!active || socketDisposed) return;
        socketDisposed = true;
        setConnected(false);
        setServerFresh(false);
        if (terminal || event.code === 1008) return;
        if (attempt >= MAX_RECONNECT_ATTEMPTS) return;
        attempt += 1;
        const delayMs = Math.min(10000, 1200 * 2 ** (attempt - 1));
        timer = window.setTimeout(() => {
          if (active) connect();
        }, delayMs);
      };
    };
    connect();
    return () => {
      active = false;
      window.clearTimeout(timer);
      if (currentSocket) {
        currentSocket.onopen = null;
        currentSocket.onmessage = null;
        currentSocket.onerror = null;
        currentSocket.onclose = null;
        currentSocket.close();
      }
    };
  }, [id, onFrame]);
  return { connected: Boolean(id) && connected, serverFresh: Boolean(id) && serverFresh };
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

export function LiveMonitorPage({ sourcePicker }: { sourcePicker?: ReactNode } = {}) {
  const { account } = useAuth();
  const viewer = account?.role === "viewer";
  const [params] = useSearchParams();
  const archivedId = params.get('session');
  const sourceKind = params.get('source');
  const [sources, setSources] = useState<LiveSource[]>([]);
  const [source, setSource] = useState('');
  const [sourceRefresh, setSourceRefresh] = useState(0);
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
  const [liveDiag, setLiveDiag] = useState<LiveDiagnosticsResponse | null>(null);
  const [observations, setObservations] = useState<Measurement[]>([]);
  const [frame, setFrame] = useState<Measurement | null>(null);
  const [archivedReport, setArchivedReport] = useState<CombinedDiagnosticReport | null>(null);
  const [showBoxes, setShowBoxes] = useState(true);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [archiveFrame, setArchiveFrame] = useState<{ id: string; frame: SpatialFrame } | null>(null);
  const [archiveTime, setArchiveTime] = useState(0);
  const chartRef = useRef<number>(0);
  const lastFrame = useRef<number>(0);
  const observerSession = useRef('');
  const operation = useRef(false);
  const inFlight = useRef<string>('');
  const expectedViewRef = useRef<{ gen: number; archivedId: string | null }>({
    gen: 0,
    archivedId: archivedId ?? null,
  });
  const prevArchivedIdRef = useRef<string | null>(archivedId ?? null);
  const mountedRef = useRef(true);
  const actionControllerRef = useRef<AbortController | null>(null);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      operation.current = false;
      inFlight.current = '';
      actionControllerRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    const nextArchivedId = archivedId ?? null;
    if (prevArchivedIdRef.current !== nextArchivedId) {
      prevArchivedIdRef.current = nextArchivedId;
      expectedViewRef.current = {
        gen: expectedViewRef.current.gen + 1,
        archivedId: nextArchivedId,
      };
      actionControllerRef.current?.abort();
      operation.current = false;
      inFlight.current = '';
      setBusy(false);
      setError('');
      observerSession.current = '';
      chartRef.current = 0;
      lastFrame.current = 0;
      setFrame(null);
      setObservations([]);
      setArchivedReport(null);
      setArchiveFrame(null);
      setArchiveTime(0);
      setCurrent((prior) => {
        if (nextArchivedId) return prior?.id === nextArchivedId ? prior : null;
        return null;
      });
    }
    const viewGen = expectedViewRef.current.gen;
    const controller = new AbortController();
    apiClient.get<LiveSource[]>(endpoint + '/sources', controller.signal).then((available) => {
      if (controller.signal.aborted || expectedViewRef.current.gen !== viewGen) return;
      const matching = available.filter(item => {
        if (sourceKind === 'camera') return item.kind !== 'replay';
        if (sourceKind === 'local') return item.kind === 'webcam';
        return !sourceKind || item.kind === sourceKind;
      });
      setSources(matching);
      setSource(prior => matching.some(item => item.id === prior) ? prior : matching[0]?.id ?? '');
    }).catch((cause: Error) => {
      if (!controller.signal.aborted && expectedViewRef.current.gen === viewGen) setError(cause.message);
    });
    loadLiveSessions(controller.signal).then((sessions) => {
      if (controller.signal.aborted || expectedViewRef.current.gen !== viewGen) return;
      setHistory(sessions);
      if (!nextArchivedId) {
        setCurrent((prior) => prior ?? sessions.find((session) => activeStates.has(session.state)) ?? null);
      }
    }).catch(() => {});
    if (!viewer) {
      loadLiveDiagnostics(controller.signal).then(d => {
        if (!controller.signal.aborted && expectedViewRef.current.gen === viewGen && d?.admission) setLiveDiag(d);
      }).catch(() => {});
    }
    return () => controller.abort();
  }, [archivedId, sourceKind, sourceRefresh, viewer]);

  const completedArchiveId = current && !activeStates.has(current.state) && current.recording?.exports_ready
    ? current.id : null;
  const effectiveArchiveId = archivedId ?? completedArchiveId;
  useEffect(() => {
    if (!effectiveArchiveId) {
      setArchivedReport(null);
      setArchiveFrame(null);
      setArchiveTime(0);
      return;
    }
    const viewGen = expectedViewRef.current.gen;
    const targetArchivedId = archivedId ?? null;
    const controller = new AbortController();
    setArchivedReport(null);
    setArchiveFrame(null);
    setArchiveTime(0);
    if (archivedId) {
      setFrame(null);
      setObservations([]);
      apiClient.get<LiveSnapshot>(sessionPath(effectiveArchiveId), controller.signal).then((snap) => {
        if (
          controller.signal.aborted ||
          expectedViewRef.current.gen !== viewGen ||
          expectedViewRef.current.archivedId !== targetArchivedId
        ) {
          return;
        }
        setCurrent(snap);
      }).catch((cause: Error) => {
        if (!controller.signal.aborted && expectedViewRef.current.gen === viewGen) setError(cause.message);
      });
    }
    apiClient.get<{ observations: Measurement[] }>(sessionPath(effectiveArchiveId) + '/chart', controller.signal)
      .then((data) => {
        if (
          controller.signal.aborted ||
          expectedViewRef.current.gen !== viewGen ||
          expectedViewRef.current.archivedId !== targetArchivedId
        ) {
          return;
        }
        setObservations(data.observations);
      }).catch(() => {});
    apiClient.get<CombinedDiagnosticReport>(sessionPath(effectiveArchiveId) + '/report', controller.signal)
      .then((reportData) => {
        if (
          controller.signal.aborted ||
          expectedViewRef.current.gen !== viewGen ||
          expectedViewRef.current.archivedId !== targetArchivedId
        ) {
          return;
        }
        setArchivedReport(reportData);
      }).catch(() => {});
    return () => controller.abort();
  }, [effectiveArchiveId, archivedId]);

  const [receive] = useState(() => (snapshot: LiveSnapshot) => {
    if (expectedViewRef.current.archivedId && expectedViewRef.current.archivedId !== snapshot.id) return;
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
  const preview = frame ? {
    ...frame, sequence: frame.observation, width: current?.metadata.width || 1, height: current?.metadata.height || 1,
    observed_interval_s: (current?.metrics.effective_interval ?? interval) / (current?.metadata.source_fps || 25),
  } : null;
  const archivedPlayback = Boolean(effectiveArchiveId && current?.id === effectiveArchiveId && current.recording?.exports_ready);
  const archiveVideo = useRef<HTMLVideoElement>(null);
  const [selectedTrack, setSelectedTrack] = useState<SelectedTrackIdentity | null>(null);
  const [telemetry, setTelemetry] = useState<OperationalTelemetry>({});
  const [opsHistory, setOpsHistory] = useState<OperationalSnapshotHistory | null>(null);
  const [telemetryReady, setTelemetryReady] = useState(false);
  const [gates, setGates] = useState<PassageGateConfig | null>(null);
  const [livePassageTick, setLivePassageTick] = useState(0);
  const [archiveMediaTick, setArchiveMediaTick] = useState(0);
  const lastPassagePoll = useRef(0);
  useEffect(() => {
    setSelectedTrack(null);
    setGates(null);
    setTelemetry({});
    setOpsHistory(null);
    setTelemetryReady(false);
    setLivePassageTick(0);
    setArchiveMediaTick(0);
    lastPassagePoll.current = 0;
  }, [current?.id]);
  const telemetryRev = telemetry.active?.revision;
  useEffect(() => {
    if (!archivedPlayback || !current?.id) return;
    const controller = new AbortController();
    readSnapshotHistory(operationalPath({ kind: 'live', id: current.id }), controller.signal)
      .then(snap => {
        if (!controller.signal.aborted) setOpsHistory(snap);
      })
      .catch(() => {
        if (!controller.signal.aborted) setOpsHistory(null);
      });
    return () => controller.abort();
  }, [archivedPlayback, current?.id, telemetryRev, archiveMediaTick]);
  const handleTelemetry = useCallback((nextTelemetry: OperationalTelemetry, ready: boolean) => {
    setTelemetry(nextTelemetry);
    setTelemetryReady(ready);
  }, []);
  const maxSpatialGap = current?.metadata.source_fps && (current.metrics.effective_interval ?? current.config.interval)
    ? 1.75 * (current.metrics.effective_interval ?? current.config.interval ?? 3) / current.metadata.source_fps
    : 0.25;
  const archivedSelection = archiveFrame?.id === current?.id ? archiveFrame?.frame : undefined;
  const observedGeoRev = archivedPlayback ? (archivedSelection?.observation.geometry_revision ?? null) : null;
  const observedGateRev = archivedPlayback ? (archivedSelection?.observation.gate_revision ?? null) : null;
  const {
    overlayRevision,
    shapes: overlayShapes,
    gates: overlayGates,
    missingGeometryRevision,
    missingGateRevision,
  } = useMemo(
    () =>
      resolveHistoricalOverlays({
        archivedPlayback,
        archivedSelection,
        opsHistory,
        activeRevision: telemetry.active?.revision,
        activeShapes: telemetry.active?.shapes,
        activeGates: gates,
      }),
    [archivedPlayback, archivedSelection, opsHistory, telemetry.active?.revision, telemetry.active?.shapes, gates],
  );
  const overlayIncidents = useMemo(
    () => (archivedPlayback && opsHistory?.incidents ? opsHistory.incidents : telemetry.incidents),
    [archivedPlayback, opsHistory?.incidents, telemetry.incidents],
  );
  const spatial = useSpatialPanel(
    maxSpatialGap,
    current?.id,
    {
      media: archivedPlayback ? archiveVideo : undefined,
      selectedTrack: selectedTrack?.track_id ?? null,
      shapes: overlayShapes,
      gates: overlayGates,
      heatmaps: telemetry.heatmaps,
      incidents: overlayIncidents,
      telemetryRevision: overlayRevision,
      currentSeconds: archivedPlayback ? archiveTime : (frame?.timestamp_s ?? 0),
      onSelect: id => setSelectedTrack({
        track_id: id,
        epoch: archivedPlayback ? archiveFrame?.frame.observation.epoch : frame?.epoch,
      }),
    },
    'live',
    `${current?.id ?? 'idle'}:${archivedPlayback}`,
  );
  const {
    publish: publishSpatial,
    publishLive: publishLiveSpatial,
    open: spatialOpen,
    frame: spatialFrame,
    editor: sceneEditor,
    panel: spatialPanel,
  } = spatial;
  const sceneWidth = spatialFrame?.historyScene?.image_size.width ?? current?.metadata.width;
  const sceneHeight = spatialFrame?.historyScene?.image_size.height ?? current?.metadata.height;
  const sceneSize = useMemo(
    () => (sceneWidth && sceneHeight ? { width: sceneWidth, height: sceneHeight } : undefined),
    [sceneWidth, sceneHeight],
  );
  const editableScene = Boolean(
    current && spatialOpen && (
      spatialFrame?.historyScene?.plane.mode === 'schematic'
      || (!archivedPlayback && current.metadata.plane?.mode !== 'ground_plane')
    ),
  );
  useEffect(() => {
    if (!current || archivedPlayback) return;
    publishLiveSpatial(current, frame, fresh);
  }, [current, frame, fresh, archivedPlayback, publishLiveSpatial]);
  useEffect(() => {
    if (!archivedPlayback) return;
    // Clear live status immediately on archive transition until <video> decodes its first verified frame.
    publishSpatial(null, 0, { mediaUs: 0, interval: null, waiting: true });
  }, [archivedPlayback, publishSpatial]);
  const liveObservationId = frame?.observation;
  useEffect(() => {
    if (!current?.id || archivedPlayback || !spatialOpen || liveObservationId === undefined) return;
    const nowMs = Date.now();
    if (nowMs - lastPassagePoll.current >= 1500) {
      lastPassagePoll.current = nowMs;
      setLivePassageTick(v => v + 1);
    }
  }, [current?.id, archivedPlayback, spatialOpen, liveObservationId]);
  useSpatialPlayback(archiveVideo, archivedPlayback && current ? { kind: 'live', id: current.id } : undefined,
    (selected, _media, generation, decoded) => {
      setArchiveFrame(selected && current ? { id: current.id, frame: selected[0] } : null);
      publishSpatial(selected, generation, decoded);
      if (spatialOpen && decoded) setArchiveTime(decoded.mediaUs / 1e6);
    });
  const effectiveInterval = current?.metrics.effective_interval ?? interval;
  const liveExactFrame = useMemo<SpatialFrame | undefined>(() => {
    if (archivedPlayback || !frame || !sceneSize) return undefined;
    return {
      sequence: frame.observation,
      media_us: Math.round(frame.timestamp_s * 1_000_000),
      analysis_seconds: frame.timestamp_s,
      count: frame.estimated_count,
      boxes: fresh ? frame.tracks : [],
      observation: {
        ordinal: frame.source_frame_index ?? frame.observation,
        epoch: frame.epoch ?? 0,
        seconds: frame.timestamp_s,
        sample_step: effectiveInterval,
        valid: fresh && (frame.valid ?? frame.estimated_count !== null),
        tracks: [],
      },
    };
  }, [archivedPlayback, frame, fresh, sceneSize, effectiveInterval]);
  const activeOverlayFrame = archivedPlayback ? archivedSelection : liveExactFrame;
  const activeOverlayEpoch = archivedPlayback ? archivedSelection?.observation.epoch : frame?.epoch;

  const validSessionSettings = Number.isInteger(interval) && interval >= 1 && interval <= 30 &&
    timeout >= 1 && timeout <= 30 && (!record || (Number.isInteger(recordSeconds) && recordSeconds >= 1 && recordSeconds <= 1800)) &&
    persistence >= 0 && persistence <= 30 && hysteresis >= 0 && hysteresis <= 30 && cooldown >= 0 && cooldown <= 300;

  async function action(type: 'start' | 'stop' | 'reconnect' | 'pause' | 'resume') {
    if (operation.current) return;
    operation.current = true;
    const viewGen = expectedViewRef.current.gen;
    actionControllerRef.current?.abort();
    const controller = new AbortController();
    actionControllerRef.current = controller;
    setBusy(true);
    setError('');
    let createdId = '';
    try {
      let id = current?.id;
      if (type === 'start') {
        setFrame(null);
        setObservations([]);
        setArchivedReport(null);
        setArchiveFrame(null);
        setArchiveTime(0);
        chartRef.current = lastFrame.current = 0;
        const settings = {
          source_id: source, counting_mode: mode, sampling, interval, timeout_s: timeout,
          replay_loop: loop, recording: record, record_seconds: recordSeconds,
          calibration: calibration.trim() ? JSON.parse(calibration) : null,
          persistence_s: persistence, hysteresis_s: hysteresis, cooldown_s: cooldown,
          experimental_notifications: sampling === 'fixed' && notifications,
        };
        const created = await apiClient.post<LiveSnapshot>(endpoint + '/sessions', settings);
        if (!mountedRef.current || controller.signal.aborted || expectedViewRef.current.gen !== viewGen) {
          apiClient.delete(sessionPath(created.id)).catch(() => {});
          return;
        }
        id = created.id;
        createdId = id;
        inFlight.current = id;
      }
      if (id) {
        const updated = await apiClient.post<LiveSnapshot>(sessionPath(id) + '/' + type, {});
        if (!mountedRef.current || controller.signal.aborted || expectedViewRef.current.gen !== viewGen) return;
        setCurrent(updated);
      }
      if (type === 'stop') {
        loadLiveSessions(controller.signal)
          .then((sessions) => {
            if (mountedRef.current && !controller.signal.aborted && expectedViewRef.current.gen === viewGen) {
              setHistory(sessions);
            }
          })
          .catch(() => {});
      }
    } catch (cause) {
      if (mountedRef.current && !controller.signal.aborted && expectedViewRef.current.gen === viewGen) {
        setError(cause instanceof Error ? cause.message : 'Unable to control the stream.');
      }
      const cleanupId = createdId || inFlight.current;
      if (type === 'start' && cleanupId) {
        apiClient.delete(sessionPath(cleanupId)).catch(() => {});
      }
    } finally {
      if (mountedRef.current && expectedViewRef.current.gen === viewGen) {
        inFlight.current = '';
        operation.current = false;
        if (!controller.signal.aborted) {
          setBusy(false);
        }
      }
    }
  }

  const status = current?.state ?? 'ready';
  const events = current?.events.slice(-20).reverse() ?? [];
  const dropped = current?.metrics.dropped_frames;
  const expired = current?.metrics.expired_before_analysis;
  const overwritten = dropped == null ? '—' : dropped - (expired ?? 0);
  const streamActions = <>
    <button className="btn btn-secondary" disabled={viewer || !active || busy || status === 'stopping' || status === 'paused'} onClick={() => void action('reconnect')}>Reconnect</button>
            {current?.source.kind !== 'replay' && active && <button className="btn btn-secondary"
              disabled={viewer || busy || status === 'stopping'} onClick={() => void action(status === 'paused' ? 'resume' : 'pause')}>
              {status === 'paused' ? 'Resume inference' : 'Pause inference'}
            </button>}
            <button className="btn btn-secondary monitor-stop" disabled={viewer || !active || busy || status === 'stopping'} onClick={() => void action('stop')}>Stop</button>
  </>;
  const outlook = <section className="panel live-outlook"><h2>Live occupancy outlook</h2><RollingChart rows={observations} /></section>;
  const measurements = (
    <section className="live-measurements" aria-label="Current measurements">
      {!sourcePicker && <div className="live-kpis">
        <MetricCard label="Real-time Headcount" value={data?.estimated_count ?? '—'} />
        <MetricCard label="Active tracks" value={data?.active_tracks ?? '—'} />
      </div>}
          <details className="m96-disclosure live-telemetry" open={!sourcePicker || undefined}><summary>Observation details</summary>
          {data?.insight && (
            <div style={{ marginTop: '10px', padding: '10px 12px', borderRadius: '8px', border: '1px solid var(--color-border-subtle)', borderLeft: '3px solid var(--color-primary)', background: 'var(--color-surface)' }} data-testid="live-observation-insight">
              <div style={{ fontSize: '13.5px', fontWeight: 600 }}>{data.insight.headline}</div>
              <div className="live-muted" style={{ marginTop: '2px' }}>{data.insight.what_changed} · {data.insight.temporal_status}</div>
              <div className="live-muted" style={{ marginTop: '2px' }}>{data.insight.caveat}</div>
            </div>
          )}
          <p>Flow Alignment Order {data?.window?.mean_flow_order_param?.toFixed(2) ?? '—'} · BBox union coverage {data?.regions[0]?.bbox_union_coverage_proxy != null ? (100 * data.regions[0].bbox_union_coverage_proxy).toFixed(1) + '%' : '—'}</p>
          <p>{data?.density_mode === 'PHYSICAL' ? `${data.physical_density_m2 ?? '—'} pedestrians/m²` : 'Image-space measurements · physical calibration required'}</p>
          <p className="live-muted">Analyzed {current?.metrics.analyzed_fps ?? '—'} FPS · capture {current?.metrics.receipt_fps ?? '—'} FPS · interval {current?.metrics.effective_interval ?? '—'} · planned skips {current?.metrics.sampling_skips ?? '—'} · overload drops {overwritten} · expired {expired ?? '—'}</p>
          <p className="live-muted">
            Capture to result {frame?.latency_ms ?? '—'} ms · inference {current?.metrics.inference_ms ?? '—'} ms · scheduler wait {current?.metrics.scheduler_wait_ms ?? '—'} ms · freshness {fresh ? `${age?.toFixed(0)} ms` : 'Unavailable'} · Shared system CPU {current?.metrics.cpu_pct ?? '—'}% · Shared process RAM {current?.metrics.rss_mib?.toFixed(0) ?? '—'} MiB · Shared process VRAM {current?.metrics.vram_mib != null ? `${current.metrics.vram_mib.toFixed(0)} MiB` : 'Unavailable'}
          </p>
          {liveDiag?.admission && (
            <p className="live-muted" data-testid="live-admission-diagnostics">
              Admission: {liveDiag.admission.active_live_sessions}/{liveDiag.admission.configured_max_live_sessions} active live ({liveDiag.admission.mode}) · queue {liveDiag.scheduler?.queue_depth ?? 0} · offline {liveDiag.admission.offline_excluded ? 'excluded' : 'idle'}
            </p>
          )}
          {data?.observed_interval_s != null && <p className="live-muted">Last observation interval {data.observed_interval_s.toFixed(3)} s</p>}
          {(current?.config.counting_mode ?? mode) !== 'discrete_tracking' && (
            <p className="live-muted">CSRNet {data?.density_map_count?.toFixed(2) ?? '—'} ·
              {data?.density_observed_at ? ` captured ${new Date(data.density_observed_at * 1000).toLocaleTimeString()}` : ' awaiting a fresh estimate'}</p>
          )}
          </details>
        </section>
  );
  return (
    <div className="live-page" data-testid="live-monitor-page">
      {!sourcePicker && <SubBar breadcrumbs={['CrowdDNA', 'Live Monitor']} title="Live Telemetry & Spatial Monitor"
        stationName={current?.source?.id ?? 'Local workstation'}
        runtimeInfo={current?.metadata.detector_device?.toUpperCase() ?? 'Awaiting session'}
        syncInfo={status} />}
      {error && <div className="callout callout-warning" role="alert">{error}</div>}
      <section className="surface-panel live-panel live-controls source-panel">
        {sourcePicker && <div className="panel-heading"><div><h2>Camera source</h2><p>Choose an enrolled source and start monitoring.</p></div></div>}
        <div className="live-fields source-config">
          {sourcePicker}
          <label>Source<select value={source} onChange={(e) => setSource(e.target.value)} disabled={viewer || active}>
            {!sources.length && <option value="">No sources enrolled</option>}
            {sources.map((item) => <option key={item.id} value={item.id}>{item.id} · {item.kind}</option>)}
          </select></label>
          <div className="live-actions" style={{ justifyContent: 'flex-end' }}>
            <button className="btn btn-primary" disabled={viewer || active || busy || !source || !validSessionSettings} onClick={() => void action('start')}>Start</button>
            {!sourcePicker && streamActions}
          </div>
        </div>
        {!validSessionSettings && <p className="callout callout-warning" role="status">Enter values within the displayed session setting ranges.</p>}
        {sampling === 'adaptive' && <p className="callout callout-warning">
          Adaptive sampling failed the dense hybrid count and indicator parity checks. Notifications are disabled.
        </p>}
        <details className="m96-disclosure">
          <summary>Calibration and observation settings</summary>
          <div className="live-options">
            <label>Counting mode<select value={mode} onChange={(e) => setMode(e.target.value)} disabled={viewer || active}>
            <option value="discrete_tracking">Discrete tracking (YOLOv8s + BoT-SORT)</option><option value="hybrid">Hybrid (YOLOv8s + CSRNet)</option>
            <option value="standalone_density">Standalone density (CSRNet)</option>
          </select></label>
          <label>Sampling<select value={sampling} onChange={(e) => setSampling(e.target.value)} disabled={viewer || active}>
            <option value="fixed">Fixed (operational)</option><option value="adaptive">Adaptive (experimental, parity failed)</option>
          </select></label>
          </div>
        <div className="live-actions" style={{ justifyContent: 'space-between', paddingTop: '2px' }}>
          <div className="live-actions">
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', fontSize: '13px' }}><input type="checkbox" checked={loop} onChange={(e) => setLoop(e.target.checked)} disabled={viewer || active} /> Loop replay</label>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', fontSize: '13px' }}><input type="checkbox" checked={record} onChange={(e) => setRecord(e.target.checked)} disabled={viewer || active} /> Record analyzed frames</label>
            {record && <label style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', fontSize: '13px' }}>Limit (s) <input type="number" min="1" max="1800" value={recordSeconds} style={{ width: '74px' }}
              onChange={(e) => setRecordSeconds(e.target.valueAsNumber || 1)} disabled={viewer || active} /></label>}
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', fontSize: '13px' }}><input type="checkbox" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} /> Show track boxes</label>
          </div>
        </div>
          <div className="live-actions" aria-label="Fixed sampling presets" style={{ marginBottom: '8px' }}>
            <button type="button" className="btn btn-secondary btn-sm" disabled={viewer || active}
              onClick={() => { setMode('discrete_tracking'); setSampling('fixed'); setInterval(3); }}>Fixed tracking</button>
            <button type="button" className="btn btn-secondary btn-sm" disabled={viewer || active}
              onClick={() => { setMode('hybrid'); setSampling('fixed'); setInterval(3); }}>Fixed density-assisted</button>
          </div>
          <p className="live-muted">Both presets analyze every third frame, matching verified fixed cadence. Use Upload video when complete frame-accurate offline processing is required.</p>
          <div className="live-options">
            <label>Frame interval<input type="number" min="1" max="30" value={interval}
              onChange={(e) => setInterval(e.target.valueAsNumber || 1)} disabled={viewer || active} /></label>
            <label>Timeout (seconds)<input type="number" min="1" max="30" value={timeout}
              onChange={(e) => setTimeoutSeconds(e.target.valueAsNumber || 1)} disabled={viewer || active} /></label>
            <label>Persistence (s)<input type="number" min="0" max="30" value={persistence} disabled={viewer || active} onChange={(e) => setPersistence(e.target.valueAsNumber || 0)} /></label>
            <label>Hysteresis (s)<input type="number" min="0" max="30" value={hysteresis} disabled={viewer || active} onChange={(e) => setHysteresis(e.target.valueAsNumber || 0)} /></label>
            <label>Cooldown (s)<input type="number" min="0" max="300" value={cooldown} disabled={viewer || active} onChange={(e) => setCooldown(e.target.valueAsNumber || 0)} /></label>
            <label style={{ flexDirection: 'row', alignItems: 'center', gap: '8px', gridColumn: '1 / -1' }}><input type="checkbox" checked={sampling === 'fixed' && notifications}
              disabled={viewer || active || sampling !== 'fixed'} onChange={(e) => setNotifications(e.target.checked)} /> Enable experimental notifications</label>
            <label style={{ gridColumn: '1 / -1' }}>Surveyed ground control points<textarea value={calibration} onChange={(e) => setCalibration(e.target.value)}
              placeholder='{"image_points":[[0,0],[1920,0],[1920,1080],[0,1080]],"world_points_m":[[0,0],[10,0],[10,5],[0,5]]}'
              disabled={viewer || active} rows={3} /></label>
          </div>
          <p className="live-muted">Leave blank for image-space measurements. Supply verified ground-plane control points for metric density (ped/m²).</p>
        </details>
      </section>
      {sourcePicker && <section className="panel camera-workspace">
        <div className="panel-heading"><div><h2>Camera workspace</h2><p>{liveDiag?.admission ? `Configured concurrent live capacity: ${liveDiag.admission.configured_max_live_sessions} (${liveDiag.admission.active_live_sessions} active).` : 'Bounded live inference capacity.'}</p></div>
          <button type="button" className="text-button" onClick={() => setSourceRefresh(value => value + 1)}>Refresh sources</button>
        </div>
        <div className="camera-list">
          {current ? <div className="camera-card active" aria-live="polite"><span className="camera-state">{status}</span>
            <b>{current.source?.id ?? current.id.slice(0, 8)}</b><small>{current.source?.kind ?? 'live'}</small></div> :
            <p>No source connected.</p>}
        </div>
      </section>}
      {!sourcePicker && measurements}
      <div className={spatialOpen ? 'twin-open' : undefined}>
      <div className={spatialOpen ? 'twin-grid' : undefined}>
        <div className={spatialOpen ? 'twin-camera' : undefined}>
          <ObservationStage key={`${current?.id ?? 'idle'}:${archivedPlayback}`} live={!archivedPlayback} recorded={archivedPlayback}
            synchronized={archivedPlayback && spatialOpen}
            onTelemetryChange={handleTelemetry}
            overlayShapes={archivedPlayback ? overlayShapes : undefined}
            operationalLayout={Boolean(sourcePicker)} fresh={fresh} showBoxes={showBoxes} recordOperations={!viewer}
            artifact={current ? { kind: 'live', id: current.id } : undefined} observation={archivedPlayback ? null : preview}
            fallbackVideo={archivedPlayback && current ? <video ref={archiveVideo} className="monitor-video-fallback" controls preload="auto"
              src={buildUrl(sessionPath(current.id) + '/export/mp4')} aria-label="Archived live recording"
              onLoadedData={() => setArchiveMediaTick(v => v + 1)}
              onTimeUpdate={event => setArchiveTime(event.currentTarget.currentTime)} /> : undefined}
            sourceOverlay={spatialOpen && sceneSize ? tracking => <SceneFootageOverlay {...sceneEditor}
              editing={editableScene && sceneEditor.editing && !sceneEditor.saving} width={sceneSize.width}
              height={sceneSize.height} exact={activeOverlayFrame} motion={archivedPlayback ? spatialFrame?.motion : undefined}
              media={archivedPlayback ? archiveVideo : undefined}
              trackId={tracking ? (selectedTrack?.epoch === undefined || activeOverlayEpoch === selectedTrack.epoch ? selectedTrack?.track_id : undefined) : undefined}
              showTracks={archivedPlayback ? tracking : false}
              onSelectTrack={id => setSelectedTrack({ track_id: id, epoch: activeOverlayEpoch })} /> : undefined}
            videoActions={<>{sourcePicker && streamActions}
              {editableScene && !viewer && <button type="button" className="btn btn-secondary btn-sm"
                disabled={!sceneEditor.ready || sceneEditor.editing} onClick={() => {
                  if (archivedPlayback) archiveVideo.current?.pause();
                  sceneEditor.begin();
                }}>Edit scene layout</button>}</>}
            kpis={archivedPlayback ? [archivedSelection?.count, archivedSelection?.boxes.length, null]
              : [data?.estimated_count, data?.active_tracks, current?.metrics.analyzed_fps?.toFixed(1)]}
            measurements={sourcePicker ? measurements : undefined} outlook={sourcePicker ? outlook : undefined} />
          {editableScene && sceneEditor.editing && <SceneEditor {...sceneEditor} busy={sceneEditor.saving}
            save={() => void sceneEditor.save()} />}
          {editableScene && sceneEditor.status && <p role="status">{sceneEditor.status}</p>}
          {archivedPlayback && (missingGeometryRevision || missingGateRevision) && (
            <p className="live-muted" role="status">
              Authoritative historical {missingGeometryRevision ? 'geometry' : 'gate'} revision metadata is unavailable for this frame; active overlays are withheld.
            </p>
          )}
        </div>
        {current && spatialPanel}
      </div>
      </div>
      {spatialOpen && current && (
        <PassageWorkspace
          artifact={{ kind: 'live', id: current.id }}
          shapes={telemetry.active?.shapes ?? []}
          revision={telemetry.active?.revision}
          observationRevision={observedGeoRev}
          observationGateRevision={observedGateRev}
          revisions={opsHistory?.revisions}
          gateRevisions={opsHistory?.gate_revisions}
          telemetryReady={telemetryReady}
          refreshToken={archivedPlayback ? archiveMediaTick : livePassageTick}
          liveActive={!archivedPlayback}
          canEdit={!viewer}
          currentTime={archivedPlayback ? archiveTime : (frame?.timestamp_s ?? 0)}
          selectedTrack={selectedTrack}
          incidents={telemetry.incidents}
          onSelectTrack={setSelectedTrack}
          onSeek={sec => { if (archivedPlayback && archiveVideo.current) archiveVideo.current.currentTime = sec; }}
          onGatesSaved={setGates}
        />
      )}
      <div className={sourcePicker ? undefined : "live-pair"}>
        {!sourcePicker && outlook}
        <details className="surface-panel live-panel m96-disclosure" open={!sourcePicker || undefined}><summary>Experimental crowd observations</summary>
          <p className="live-muted">Independent behavioral validation is pending.</p>
          <ul className="live-list">{events.map((entry, i) => (
            <li key={`${entry.captured_at ?? entry.at}-${i}`}><time>{new Date(1000 * (entry.captured_at ?? entry.at ?? 0)).toLocaleTimeString()}</time>
              {entry.indicator ? <details><summary>{entry.indicator.name} · {entry.indicator.state}</summary>
                <p>{entry.indicator.explanation}</p></details> : <span>{entry.state} {entry.detail ?? ''}</span>}</li>
          ))}</ul>
        </details>
      </div>
      {data && <details className="m96-disclosure"><summary>Indicator evidence</summary>
        {data.indicators.map((indicator) => <details key={indicator.indicator_id}>
          <summary>{indicator.name} · {indicator.state}</summary><p>{indicator.explanation}</p>
          <p className="live-muted">{String(indicator.metadata?.evidence_level ?? indicator.validation_status ?? '')}</p>
        </details>)}
      </details>}
      {current?.recording?.enabled && <section className="surface-panel live-panel"><h2>Recording</h2>
        <p>{current.recording?.limited_reason ?? (current.recording?.exports_ready ? 'Recording ready' : 'Recording analyzed observations')}</p>
        {current.recording?.exports_ready && (sourcePicker ?
          <Link className="btn btn-secondary" to={`/reports?session=${current.id}`}>Reports and downloads</Link> :
          <div className="live-actions">{exports.map(ext =>
            <a className="btn btn-secondary" key={ext} href={buildUrl(sessionPath(current.id) + '/export/' + ext)} download>{ext.toUpperCase()}</a>
          )}</div>)}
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
