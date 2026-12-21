import { useCallback, useEffect, useRef, useState } from 'react';
import { buildUrl } from '../../../api/client';
import { sessionPath, type LiveSnapshot } from '../../live/api';

const MAX_RECONNECT_ATTEMPTS = 5;
const BASE_RECONNECT_MS = 1000;
const MAX_RECONNECT_MS = 10000;
const FRESHNESS_TICK_MS = 250;
const TERMINAL_SESSION_STATES = new Set(['stopped', 'completed', 'failed']);

interface SnapshotWirePayload extends LiveSnapshot {
  type: 'snapshot';
  version?: number;
}

interface HeartbeatWirePayload {
  type: 'heartbeat';
  id?: string;
  version?: number;
  state?: string;
  age_ms?: number | null;
  fresh?: boolean;
}

type TileSocketWirePayload = SnapshotWirePayload | HeartbeatWirePayload;

export interface TileSessionSocketState {
  connected: boolean;
  reconnecting: boolean;
  reconnectAttempt: number;
  exhausted: boolean;
  socketError: string | null;
  snapshot: LiveSnapshot | null;
  serverFresh: boolean;
  effectiveFresh: boolean;
  retry: () => void;
}

interface InternalSocketState {
  sessionId: string | null;
  connected: boolean;
  reconnecting: boolean;
  reconnectAttempt: number;
  exhausted: boolean;
  socketError: string | null;
  snapshot: LiveSnapshot | null;
  serverFresh: boolean;
  obsReceivedAtMs: number | null;
  obsAgeMs: number;
  heartbeatReceivedAtMs: number | null;
  heartbeatAgeMs: number | null;
}

function createEmptyState(sessionId: string | null): InternalSocketState {
  return {
    sessionId,
    connected: false,
    reconnecting: false,
    reconnectAttempt: 0,
    exhausted: false,
    socketError: null,
    snapshot: null,
    serverFresh: false,
    obsReceivedAtMs: null,
    obsAgeMs: 0,
    heartbeatReceivedAtMs: null,
    heartbeatAgeMs: null,
  };
}

export function useTileSessionSocket(
  sessionId?: string | null,
  staleAfterS = 1.0,
): TileSessionSocketState {
  const activeSessionId = sessionId ? sessionId : null;
  const [state, setState] = useState<InternalSocketState>(() => createEmptyState(activeSessionId));
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const [retryNonce, setRetryNonce] = useState(0);

  const attemptRef = useRef(0);
  const terminalRef = useRef(false);
  const lastSeqRef = useRef<number | null>(null);
  const lastVersionRef = useRef<number | null>(null);
  const lastEpochRef = useRef<number | null>(null);
  const boundSessionRef = useRef<string | null>(activeSessionId);

  useEffect(() => {
    const sessionChanged = boundSessionRef.current !== activeSessionId;
    if (sessionChanged) {
      boundSessionRef.current = activeSessionId;
      lastSeqRef.current = null;
      lastVersionRef.current = null;
      lastEpochRef.current = null;
    }
    attemptRef.current = 0;
    terminalRef.current = false;

    if (!activeSessionId || typeof WebSocket === 'undefined') {
      setState(createEmptyState(null));
      return;
    }

    const expectedSessionId = activeSessionId;
    let disposed = false;
    let reconnectTimer: number | undefined;
    let currentSocket: WebSocket | undefined;

    setState(prev =>
      sessionChanged || prev.sessionId !== expectedSessionId
        ? createEmptyState(expectedSessionId)
        : {
            ...prev,
            connected: false,
            reconnecting: false,
            reconnectAttempt: 0,
            exhausted: false,
            socketError: null,
          },
    );

    const connect = () => {
      if (disposed || typeof WebSocket === 'undefined') return;
      let socketDisposed = false;
      const wsUrl = new URL(buildUrl(`${sessionPath(expectedSessionId)}/ws`), window.location.href);
      wsUrl.protocol = wsUrl.protocol === 'https:' ? 'wss:' : 'ws:';

      const socket = new WebSocket(wsUrl.toString());
      currentSocket = socket;

      socket.onopen = () => {
        if (disposed || socketDisposed) return;
        attemptRef.current = 0;
        const now = Date.now();
        setNowMs(now);
        setState(prev => ({
          ...prev,
          sessionId: expectedSessionId,
          connected: true,
          reconnecting: false,
          reconnectAttempt: 0,
          exhausted: false,
          socketError: null,
        }));
      };

      socket.onmessage = (event: MessageEvent) => {
        if (disposed || socketDisposed) return;
        let payload: TileSocketWirePayload | null = null;
        try {
          payload = JSON.parse(String(event.data)) as TileSocketWirePayload;
        } catch {
          return;
        }
        if (!payload || typeof payload !== 'object') return;
        if (payload.id && payload.id !== expectedSessionId) return;
        if (payload.type === 'snapshot' && payload.id !== expectedSessionId) return;

        const now = Date.now();

        if (payload.type === 'snapshot') {
          const obs = payload.observation;
          const seq = typeof obs?.observation === 'number' ? obs.observation : null;
          const version = typeof payload.version === 'number' ? payload.version : null;
          const epoch = typeof obs?.epoch === 'number' ? obs.epoch : null;

          const versionIncreased =
            version != null && lastVersionRef.current != null && version > lastVersionRef.current;
          const epochIncreased =
            epoch != null && lastEpochRef.current != null && epoch > lastEpochRef.current;

          if (
            seq != null &&
            lastSeqRef.current != null &&
            seq < lastSeqRef.current &&
            !versionIncreased &&
            !epochIncreased
          ) {
            return;
          }

          if (seq != null) lastSeqRef.current = seq;
          if (version != null) lastVersionRef.current = version;
          if (epoch != null) lastEpochRef.current = epoch;

          if (TERMINAL_SESSION_STATES.has(payload.state)) {
            terminalRef.current = true;
          }

          setNowMs(now);
          setState(prev => ({
            ...prev,
            sessionId: expectedSessionId,
            snapshot: payload,
            serverFresh: Boolean(obs?.fresh),
            obsReceivedAtMs: obs ? now : prev.obsReceivedAtMs,
            obsAgeMs: obs ? Math.max(0, obs.age_ms ?? 0) : prev.obsAgeMs,
            heartbeatReceivedAtMs: null,
            heartbeatAgeMs: null,
          }));
          return;
        }

        if (payload.type === 'heartbeat') {
          if (typeof payload.version === 'number') {
            if (lastVersionRef.current == null || payload.version > lastVersionRef.current) {
              lastVersionRef.current = payload.version;
            }
          }
          if (typeof payload.state === 'string' && TERMINAL_SESSION_STATES.has(payload.state)) {
            terminalRef.current = true;
          }

          setNowMs(now);
          setState(prev => {
            const nextSnapshot =
              prev.snapshot && typeof payload.state === 'string' && prev.snapshot.state !== payload.state
                ? { ...prev.snapshot, state: payload.state }
                : prev.snapshot;
            const hasHeartbeatAge = typeof payload.age_ms === 'number';
            return {
              ...prev,
              sessionId: expectedSessionId,
              snapshot: nextSnapshot,
              serverFresh: Boolean(payload.fresh),
              heartbeatReceivedAtMs: hasHeartbeatAge ? now : prev.heartbeatReceivedAtMs,
              heartbeatAgeMs: hasHeartbeatAge ? Math.max(0, payload.age_ms ?? 0) : prev.heartbeatAgeMs,
            };
          });
        }
      };

      socket.onerror = () => {
        if (disposed || socketDisposed) return;
        setState(prev => ({
          ...prev,
          sessionId: expectedSessionId,
          socketError: 'Stream WebSocket connection error.',
        }));
      };

      socket.onclose = (event: CloseEvent) => {
        if (disposed || socketDisposed) return;
        socketDisposed = true;

        if (terminalRef.current || event.code === 1008) {
          setState(prev => ({
            ...prev,
            sessionId: expectedSessionId,
            connected: false,
            reconnecting: false,
            serverFresh: false,
            socketError:
              event.code === 1008
                ? 'Stream closed by server (unauthorized or expired).'
                : prev.socketError,
          }));
          return;
        }

        if (attemptRef.current >= MAX_RECONNECT_ATTEMPTS) {
          setState(prev => ({
            ...prev,
            sessionId: expectedSessionId,
            connected: false,
            reconnecting: false,
            exhausted: true,
            serverFresh: false,
            socketError: prev.socketError ?? 'Stream connection lost after maximum reconnect attempts.',
          }));
          return;
        }

        const nextAttempt = attemptRef.current + 1;
        attemptRef.current = nextAttempt;
        const delayMs = Math.min(MAX_RECONNECT_MS, BASE_RECONNECT_MS * 2 ** (nextAttempt - 1));

        setState(prev => ({
          ...prev,
          sessionId: expectedSessionId,
          connected: false,
          reconnecting: true,
          reconnectAttempt: nextAttempt,
          exhausted: false,
          serverFresh: false,
        }));

        reconnectTimer = window.setTimeout(() => {
          if (!disposed) {
            connect();
          }
        }, delayMs);
      };
    };

    connect();

    return () => {
      disposed = true;
      if (reconnectTimer !== undefined) {
        window.clearTimeout(reconnectTimer);
      }
      if (currentSocket) {
        currentSocket.onopen = null;
        currentSocket.onmessage = null;
        currentSocket.onerror = null;
        currentSocket.onclose = null;
        currentSocket.close();
      }
    };
  }, [activeSessionId, retryNonce]);

  const isBound = activeSessionId !== null && state.sessionId === activeSessionId;
  const shouldTickFreshness = Boolean(
    isBound && state.connected && state.serverFresh && state.snapshot?.state === 'streaming',
  );

  useEffect(() => {
    if (!shouldTickFreshness) return;
    const timer = window.setInterval(() => {
      setNowMs(Date.now());
    }, FRESHNESS_TICK_MS);
    return () => window.clearInterval(timer);
  }, [shouldTickFreshness]);

  const retry = useCallback(() => {
    if (!activeSessionId || typeof WebSocket === 'undefined') return;
    setRetryNonce(n => n + 1);
  }, [activeSessionId]);

  if (!isBound) {
    return {
      connected: false,
      reconnecting: false,
      reconnectAttempt: 0,
      exhausted: false,
      socketError: null,
      snapshot: null,
      serverFresh: false,
      effectiveFresh: false,
      retry,
    };
  }

  const obs = state.snapshot?.observation ?? null;
  const thresholdMs = Math.max(0.2, staleAfterS) * 1000;
  const referenceAgeMs =
    state.heartbeatReceivedAtMs != null && state.heartbeatAgeMs != null
      ? Math.max(0, nowMs - state.heartbeatReceivedAtMs) + state.heartbeatAgeMs
      : state.obsReceivedAtMs != null
        ? Math.max(0, nowMs - state.obsReceivedAtMs) + state.obsAgeMs
        : Number.POSITIVE_INFINITY;

  const effectiveFresh = Boolean(
    state.connected &&
      state.serverFresh &&
      obs?.fresh &&
      state.snapshot?.state === 'streaming' &&
      obs.captured_at != null &&
      referenceAgeMs <= thresholdMs,
  );

  return {
    connected: state.connected,
    reconnecting: state.reconnecting,
    reconnectAttempt: state.reconnectAttempt,
    exhausted: state.exhausted,
    socketError: state.socketError,
    snapshot: state.snapshot,
    serverFresh: state.serverFresh,
    effectiveFresh,
    retry,
  };
}
