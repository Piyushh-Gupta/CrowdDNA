import { useState } from 'react';
import { Link } from 'react-router-dom';
import type { IndicatorDTO } from '../../../api/types';
import {
  ACTIVE_CAMERA_STATUSES,
  controlCameraSession,
  type ManagedCamera,
} from '../../cameras/api';
import { useTileSessionSocket } from '../hooks/useTileSessionSocket';
import { WallTileCanvas } from './WallTileCanvas';

export interface CameraWallTileProps {
  tileIndex: number;
  camera: ManagedCamera | null;
  cameras: ManagedCamera[];
  isPinned: boolean;
  isFocused: boolean;
  showBoxes: boolean;
  showLabels: boolean;
  canControl: boolean;
  availableSlots: number;
  assignDisabled?: boolean;
  onAssignCamera: (tileIndex: number, cameraId: string) => void;
  onTogglePin: (cameraId: string) => void;
  onToggleFocus: (tileIndex: number, cameraId: string | null) => void;
  onActionCompleted: () => void;
}

const SEVERITY_RANK: Record<string, number> = {
  CRITICAL: 4,
  HIGH: 3,
  ELEVATED: 2,
  NORMAL: 1,
};

const SCIENTIFIC_RANK: Record<string, number> = {
  CALIBRATION_REQUIRED: 3,
  INSUFFICIENT_DATA: 2,
  UNAVAILABLE: 1,
};

function summarizeIndicators(
  indicators: IndicatorDTO[] | undefined,
  fresh: boolean,
): { label: string; tone: string } {
  if (!fresh || !indicators || indicators.length === 0) {
    return { label: '—', tone: 'neutral' };
  }

  let bestIndicator: IndicatorDTO | null = null;
  let bestSeverityRank = 0;
  let bestSciIndicator: IndicatorDTO | null = null;
  let bestScientificRank = 0;

  for (const ind of indicators) {
    const rank = SEVERITY_RANK[ind.state] ?? 0;
    if (rank > bestSeverityRank) {
      bestSeverityRank = rank;
      bestIndicator = ind;
    }
    const sciRank = SCIENTIFIC_RANK[ind.state] ?? 0;
    if (sciRank > bestScientificRank) {
      bestScientificRank = sciRank;
      bestSciIndicator = ind;
    }
  }

  if (bestSeverityRank >= 2 && bestIndicator) {
    const tone =
      bestIndicator.state === 'CRITICAL'
        ? 'critical'
        : bestIndicator.state === 'HIGH' || bestIndicator.state === 'ELEVATED'
          ? 'warning'
          : 'safe';
    return {
      label: `${bestIndicator.name} · ${bestIndicator.state} (Experimental)`,
      tone,
    };
  }

  if (bestSciIndicator) {
    return {
      label: `${bestSciIndicator.name} · ${bestSciIndicator.state} (Experimental)`,
      tone: 'neutral',
    };
  }

  if (bestIndicator) {
    return {
      label: `${bestIndicator.name} · ${bestIndicator.state} (Experimental)`,
      tone: 'safe',
    };
  }

  const fallback = indicators[0];
  return {
    label: `${fallback.name} · ${fallback.state} (Experimental)`,
    tone: 'neutral',
  };
}

function resolveFreshnessLabel(
  camera: ManagedCamera,
  fresh: boolean,
  reconnecting: boolean,
  exhausted: boolean,
  snapState: string | undefined,
): string {
  if (camera.diagnostics.session_state === 'stopping') return 'Stopping';
  if (camera.status === 'paused' || snapState === 'paused') return 'Paused';
  if (camera.status === 'failed' || snapState === 'failed') return 'Failed';
  if (camera.status === 'disabled') return 'Disabled';
  if (camera.status === 'registered') return 'Registered';
  if (camera.status === 'unmonitored') return 'Stopped';
  if (exhausted) return 'Disconnected';
  if (fresh) return 'Fresh';
  if (reconnecting || camera.status === 'reconnecting') return 'Reconnecting';
  if (camera.status === 'connecting' || snapState === 'connecting') return 'Connecting';
  return 'Stale';
}

export function CameraWallTile({
  tileIndex,
  camera,
  cameras,
  isPinned,
  isFocused,
  showBoxes,
  showLabels,
  canControl,
  availableSlots,
  assignDisabled = false,
  onAssignCamera,
  onTogglePin,
  onToggleFocus,
  onActionCompleted,
}: CameraWallTileProps) {
  const [busyState, setBusyState] = useState<{ cameraId: string; action: string } | null>(null);
  const busyAction = camera && busyState?.cameraId === camera.id ? busyState.action : '';
  const [actionError, setActionError] = useState<{ cameraId: string; message: string } | null>(null);

  const isStopping = camera?.diagnostics.session_state === 'stopping';
  const nonStreamableStatus =
    !camera ||
    camera.status === 'registered' ||
    camera.status === 'unmonitored' ||
    camera.status === 'disabled' ||
    camera.status === 'failed';
  const nonStreamableSession =
    isStopping ||
    camera?.diagnostics.session_state === 'stopped' ||
    camera?.diagnostics.session_state === 'completed' ||
    camera?.diagnostics.session_state === 'failed';

  const socketSessionId =
    camera?.diagnostics.active_session_id && !nonStreamableStatus && !nonStreamableSession
      ? camera.diagnostics.active_session_id
      : null;

  const socket = useTileSessionSocket(socketSessionId, camera?.config.stale_after_s ?? 1.0);
  const snap = socketSessionId ? socket.snapshot : null;
  const fresh = Boolean(socketSessionId && socket.effectiveFresh);

  async function handleControl(action: 'start' | 'stop' | 'pause' | 'resume' | 'reconnect') {
    if (!camera) return;
    setBusyState({ cameraId: camera.id, action });
    setActionError(null);
    try {
      await controlCameraSession(camera.id, action);
      onActionCompleted();
    } catch (cause) {
      setActionError({
        cameraId: camera.id,
        message: cause instanceof Error ? cause.message : `Unable to ${action} camera session.`,
      });
    } finally {
      setBusyState(prev => (prev?.cameraId === camera.id ? null : prev));
    }
  }

  const tileError = camera && actionError?.cameraId === camera.id ? actionError.message : null;
  const badgeStatus = isStopping ? 'stopping' : camera?.status ?? 'unmonitored';

  if (!camera) {
    return (
      <article className="panel wall-tile wall-tile-empty" data-testid={`wall-tile-${tileIndex}`}>
        <header className="wall-tile-head">
          <div className="wall-tile-title-wrap">
            <h3 className="wall-tile-heading">Unassigned tile</h3>
            <select
              className="form-select wall-tile-select"
              aria-label="Tile camera assignment"
              value=""
              onChange={e => onAssignCamera(tileIndex, e.target.value)}
            >
              <option value="">Unassigned tile</option>
              {cameras.map(item => (
                <option key={item.id} value={item.id}>
                  {item.display_name} ({item.status})
                </option>
              ))}
            </select>
          </div>
          <div className="wall-tile-head-actions">
            {isFocused && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                aria-pressed={isFocused}
                onClick={() => onToggleFocus(tileIndex, null)}
              >
                Exit focus
              </button>
            )}
          </div>
        </header>
        <div className="wall-tile-stage">
          <div className="wall-tile-placeholder tone-neutral" role="status">
            <strong>Empty display slot</strong>
            <span>Assign an enrolled camera from the selector above.</span>
          </div>
        </div>
      </article>
    );
  }

  const isActive = ACTIVE_CAMERA_STATUSES.has(camera.status);
  const isPaused = camera.status === 'paused' || snap?.state === 'paused';
  const sessionId =
    snap?.id ??
    camera.diagnostics.active_session_id ??
    camera.diagnostics.session_id ??
    camera.last_session_id;

  const estimatedCount =
    fresh && snap?.observation?.estimated_count != null ? snap.observation.estimated_count : '—';
  const activeTracks =
    fresh && snap?.observation?.active_tracks != null ? snap.observation.active_tracks : '—';
  const indicatorSummary = summarizeIndicators(snap?.observation?.indicators, fresh);

  const analyzedFps = snap?.metrics?.analyzed_fps ?? camera.diagnostics.analyzed_fps;
  const sourceFps = snap?.metadata?.source_fps ?? camera.diagnostics.source_fps;
  const fpsDisplay = `${analyzedFps != null ? `${analyzedFps.toFixed(1)} FPS` : '—'} / ${sourceFps != null ? `${sourceFps} FPS` : '—'}`;

  const latencyMs = fresh ? (snap?.observation?.latency_ms ?? camera.diagnostics.latency_ms) : null;
  const freshnessLabel = resolveFreshnessLabel(
    camera,
    fresh,
    socket.reconnecting,
    socket.exhausted,
    snap?.state,
  );
  const latencyDisplay = `${latencyMs != null ? `${Math.round(latencyMs)} ms` : '—'} · ${freshnessLabel}`;

  const recordingEnabled = snap?.recording?.enabled ?? camera.diagnostics.recording_enabled;
  const exportsReady = snap?.recording?.exports_ready ?? camera.diagnostics.recording_exports_ready;
  const recordingText = exportsReady
    ? 'Recording ready'
    : recordingEnabled
      ? 'Recording on'
      : 'Recording off';

  const startDisabled =
    !camera.enabled ||
    !camera.source_available ||
    isActive ||
    isStopping ||
    availableSlots <= 0 ||
    busyAction !== '';

  const startTitle = !camera.enabled
    ? 'Camera is disabled'
    : !camera.source_available
      ? 'Enrolled source is unavailable'
      : isStopping
        ? 'Session is stopping'
        : isActive
          ? 'Monitoring is already active'
          : availableSlots <= 0
            ? 'Concurrent limit reached (0 slots available)'
            : 'Start monitoring';

  const monitoringSource = camera.source_kind === 'webcam' ? 'local' : camera.source_kind;
  const liveMonitoringHref = sessionId
    ? `/monitoring?source=${encodeURIComponent(monitoringSource)}&session=${encodeURIComponent(sessionId)}`
    : `/monitoring?source=${encodeURIComponent(monitoringSource)}`;

  return (
    <article
      className={`panel wall-tile ${isPinned ? 'is-pinned' : ''} ${isFocused ? 'is-focused' : ''}`}
      data-testid={`wall-tile-${tileIndex}`}
    >
      <header className="wall-tile-head">
        <div className="wall-tile-title-wrap">
          <h3 className="wall-tile-heading">{camera.display_name}</h3>
          <select
            className="form-select wall-tile-select"
            aria-label="Tile camera assignment"
            value={camera.id}
            disabled={assignDisabled}
            title={assignDisabled ? 'Clear search or status filters to reassign tile slots' : undefined}
            onChange={e => onAssignCamera(tileIndex, e.target.value)}
          >
            <option value="">Unassigned tile</option>
            {cameras.map(item => (
              <option key={item.id} value={item.id}>
                {item.display_name} ({item.status})
              </option>
            ))}
          </select>
          <span className="wall-tile-meta">
            {camera.source_id} ({camera.source_kind})
            {camera.location ? ` · ${camera.location}` : ''}
          </span>
        </div>

        <div className="wall-tile-head-actions">
          <span className={`cam-pill ${badgeStatus}`}>{badgeStatus}</span>
          <button
            type="button"
            className={`btn btn-secondary btn-sm ${isPinned ? 'is-active' : ''}`}
            aria-pressed={isPinned}
            onClick={() => onTogglePin(camera.id)}
          >
            {isPinned ? 'Pinned' : 'Pin'}
          </button>
          <button
            type="button"
            className={`btn btn-secondary btn-sm ${isFocused ? 'is-active' : ''}`}
            aria-pressed={isFocused}
            onClick={() => onToggleFocus(tileIndex, camera.id)}
          >
            {isFocused ? 'Exit focus' : 'Focus'}
          </button>
        </div>
      </header>

      <WallTileCanvas
        key={`${camera.id}:${socketSessionId ?? 'none'}`}
        snapshot={snap}
        fresh={fresh}
        showBoxes={showBoxes}
        showLabels={showLabels}
        cameraName={camera.display_name}
        status={camera.status}
        sessionState={snap?.state ?? camera.diagnostics.session_state}
        socketReconnecting={socket.reconnecting}
        socketExhausted={socket.exhausted}
        lastError={socket.socketError ?? camera.diagnostics.last_error ?? camera.last_error}
      />

      {tileError && (
        <div className="callout callout-critical wall-tile-error" role="alert">
          {tileError}
        </div>
      )}

      <div className="wall-tile-telemetry">
        <div className="wall-telemetry-cell">
          <small>Estimated count</small>
          <strong>{estimatedCount}</strong>
        </div>
        <div className="wall-telemetry-cell">
          <small>Active tracks</small>
          <strong>{activeTracks}</strong>
        </div>
        <div className="wall-telemetry-cell">
          <small>Indicators (experimental)</small>
          <strong className={`wall-indicator-${indicatorSummary.tone}`} title={indicatorSummary.label}>
            {indicatorSummary.label}
          </strong>
        </div>
        <div className="wall-telemetry-cell">
          <small>Analyzed / Source FPS</small>
          <strong>{fpsDisplay}</strong>
        </div>
        <div className="wall-telemetry-cell">
          <small>Latency / Freshness</small>
          <strong>{latencyDisplay}</strong>
        </div>
        <div className="wall-telemetry-cell">
          <small>Recording</small>
          <strong>
            {recordingText}
            {exportsReady && sessionId && (
              <>
                {' · '}
                <Link to={`/reports?session=${encodeURIComponent(sessionId)}`}>Report</Link>
              </>
            )}
          </strong>
        </div>
      </div>

      <footer className="wall-tile-footer">
        {canControl && (
          <div className="wall-tile-controls">
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={startDisabled}
              title={startTitle}
              onClick={() => void handleControl('start')}
            >
              {busyAction === 'start' ? 'Starting…' : 'Start'}
            </button>
            {isActive && (
              <>
                {isPaused ? (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={isStopping || busyAction !== ''}
                    onClick={() => void handleControl('resume')}
                  >
                    {busyAction === 'resume' ? 'Resuming…' : 'Resume'}
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={isStopping || camera.source_kind === 'replay' || busyAction !== ''}
                    title={
                      camera.source_kind === 'replay'
                        ? 'Pause is supported for camera streams only'
                        : 'Pause stream'
                    }
                    onClick={() => void handleControl('pause')}
                  >
                    {busyAction === 'pause' ? 'Pausing…' : 'Pause'}
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={isStopping || busyAction !== ''}
                  onClick={() => void handleControl('reconnect')}
                >
                  {busyAction === 'reconnect' ? 'Reconnecting…' : 'Reconnect'}
                </button>
                <button
                  type="button"
                  className="btn btn-danger btn-sm"
                  disabled={isStopping || busyAction !== ''}
                  onClick={() => void handleControl('stop')}
                >
                  {busyAction === 'stop' ? 'Stopping…' : 'Stop'}
                </button>
              </>
            )}
          </div>
        )}

        <div className="wall-tile-links">
          {socket.exhausted && socketSessionId && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={socket.retry}
            >
              Retry stream
            </button>
          )}
          <Link className="btn btn-secondary btn-sm" to={liveMonitoringHref}>
            Live &amp; 3D Workspace
          </Link>
          <Link className="btn btn-secondary btn-sm" to="/cameras">
            Configure
          </Link>
        </div>
      </footer>
    </article>
  );
}
