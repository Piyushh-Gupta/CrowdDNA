import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { ApiError } from '../../../api/errors';
import { useAuth } from '../../../providers/AuthProvider';
import {
  ACTIVE_CAMERA_STATUSES,
  loadCameras,
  type CameraFilters,
  type CameraListResponse,
  type ManagedCamera,
} from '../../cameras/api';
import { listFloors, listOperationalEvents, listVenues } from '../../venues/api';
import type { Floor, OperationalEvent, Venue } from '../../venues/types';
import { CameraWallTile } from '../components/CameraWallTile';
import './wall.css';

type WallLayout = '1x1' | '1x2' | '2x2';
type StatusQuickFilter = 'all' | 'active' | 'registered' | 'issues';

const POLL_INTERVAL_MS = 3000;

const LAYOUT_TILE_COUNT: Record<WallLayout, number> = {
  '1x1': 1,
  '1x2': 2,
  '2x2': 4,
};

function sortCamerasForDefaultWall(cameras: ManagedCamera[]): ManagedCamera[] {
  const active: ManagedCamera[] = [];
  const rest: ManagedCamera[] = [];
  for (const cam of cameras) {
    if (ACTIVE_CAMERA_STATUSES.has(cam.status) || cam.diagnostics.session_state === 'stopping') {
      active.push(cam);
    } else {
      rest.push(cam);
    }
  }
  return [...active, ...rest];
}

function matchesQuickFilter(camera: ManagedCamera, filter: StatusQuickFilter): boolean {
  if (filter === 'all') return true;
  if (filter === 'active') {
    return (
      ACTIVE_CAMERA_STATUSES.has(camera.status) ||
      camera.diagnostics.session_state === 'stopping'
    );
  }
  if (filter === 'registered') {
    return camera.status === 'registered';
  }
  return camera.status === 'stale' || camera.status === 'failed';
}

export function MultiCameraWallPage() {
  const { account } = useAuth();
  const isViewer = account?.role === 'viewer';
  const canControl = account?.role === 'admin' || account?.role === 'operator';

  const [data, setData] = useState<CameraListResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [permissionError, setPermissionError] = useState('');
  const [refreshTick, setRefreshTick] = useState(0);

  const [layout, setLayout] = useState<WallLayout>('2x2');
  const [preFocusLayout, setPreFocusLayout] = useState<WallLayout>('2x2');
  const [focusedTile, setFocusedTile] = useState<{ tileIndex: number; cameraId: string | null } | null>(
    null,
  );
  const [pinnedId, setPinnedId] = useState<string | null>(null);
  const [tileCameraIds, setTileCameraIds] = useState<Array<string | null>>([null, null, null, null]);
  const initializedSlotsRef = useRef(false);

  const [searchParams, setSearchParams] = useSearchParams();
  const [venues, setVenues] = useState<Venue[]>([]);
  const [venueFloors, setVenueFloors] = useState<Floor[]>([]);
  const [venueEvents, setVenueEvents] = useState<OperationalEvent[]>([]);
  const [venueFilter, setVenueFilter] = useState(() => searchParams.get('venue_id') ?? '');
  const [floorFilter, setFloorFilter] = useState(() => searchParams.get('floor_id') ?? '');
  const [eventFilter, setEventFilter] = useState(() => searchParams.get('event_id') ?? '');

  const [showBoxes, setShowBoxes] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState<StatusQuickFilter>('all');

  const pollControllerRef = useRef<AbortController | null>(null);

  // Defensive venue option fetch before main wall camera inventory fetch
  useEffect(() => {
    const controller = new AbortController();
    listVenues(controller.signal)
      .then((list) => {
        if (!controller.signal.aborted) setVenues(list);
      })
      .catch(() => {
        if (!controller.signal.aborted) setVenues([]);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!venueFilter) {
      setVenueFloors([]);
      setVenueEvents([]);
      return;
    }
    const controller = new AbortController();
    Promise.allSettled([
      listFloors(venueFilter, controller.signal),
      listOperationalEvents(venueFilter, undefined, controller.signal),
    ]).then(([floorsRes, eventsRes]) => {
      if (controller.signal.aborted) return;
      setVenueFloors(floorsRes.status === 'fulfilled' ? floorsRes.value : []);
      setVenueEvents(eventsRes.status === 'fulfilled' ? eventsRes.value : []);
    });
    return () => controller.abort();
  }, [venueFilter]);

  const updateVenueScope = useCallback(
    (patch: { venue_id?: string; floor_id?: string; event_id?: string }) => {
      const nextVenue = patch.venue_id !== undefined ? patch.venue_id : venueFilter;
      const nextFloor = patch.floor_id !== undefined ? patch.floor_id : floorFilter;
      const nextEvent = patch.event_id !== undefined ? patch.event_id : eventFilter;
      setVenueFilter(nextVenue);
      setFloorFilter(nextFloor);
      setEventFilter(nextEvent);
      initializedSlotsRef.current = false;

      const params = new URLSearchParams(searchParams);
      if (nextVenue) params.set('venue_id', nextVenue);
      else params.delete('venue_id');
      if (nextFloor) params.set('floor_id', nextFloor);
      else params.delete('floor_id');
      if (nextEvent) params.set('event_id', nextEvent);
      else params.delete('event_id');
      setSearchParams(params, { replace: true });
    },
    [venueFilter, floorFilter, eventFilter, searchParams, setSearchParams],
  );

  const fetchCameras = useCallback((signal: AbortSignal, silent: boolean) => {
    if (!silent) setLoading(true);
    const scopeFilters: CameraFilters | undefined =
      venueFilter || floorFilter || eventFilter
        ? {
            venue_id: venueFilter || undefined,
            floor_id: floorFilter || undefined,
            event_id: eventFilter || undefined,
          }
        : undefined;
    loadCameras(scopeFilters, signal)
      .then(payload => {
        if (signal.aborted) return;
        setData(payload);
        setError('');
        setPermissionError('');

        const validIds = new Set(payload.cameras.map(cam => cam.id));
        if (!initializedSlotsRef.current && payload.cameras.length > 0) {
          initializedSlotsRef.current = true;
          const ordered = sortCamerasForDefaultWall(payload.cameras);
          setTileCameraIds([
            ordered[0]?.id ?? null,
            ordered[1]?.id ?? null,
            ordered[2]?.id ?? null,
            ordered[3]?.id ?? null,
          ]);
        } else {
          setTileCameraIds(prev => prev.map(id => (id && validIds.has(id) ? id : null)));
        }
        setPinnedId(prev => (prev && validIds.has(prev) ? prev : null));
      })
      .catch(cause => {
        if (signal.aborted) return;
        if (cause instanceof ApiError && cause.statusCode === 403) {
          setPermissionError(cause.message || 'Permission denied for camera wall.');
        } else {
          setError(cause instanceof Error ? cause.message : 'Unable to load camera inventory.');
        }
      })
      .finally(() => {
        if (!signal.aborted) setLoading(false);
      });
  }, [venueFilter, floorFilter, eventFilter]);

  useEffect(() => {
    pollControllerRef.current?.abort();
    pollControllerRef.current = null;
    const controller = new AbortController();
    fetchCameras(controller.signal, data !== null);
    return () => controller.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fetchCameras, refreshTick]);

  const cameras = useMemo(() => data?.cameras ?? [], [data?.cameras]);

  const hasActiveCameras = useMemo(
    () =>
      cameras.some(
        cam =>
          ACTIVE_CAMERA_STATUSES.has(cam.status) || cam.diagnostics.session_state === 'stopping',
      ),
    [cameras],
  );

  useEffect(() => {
    if (!hasActiveCameras) return;
    const timer = window.setInterval(() => {
      pollControllerRef.current?.abort();
      const controller = new AbortController();
      pollControllerRef.current = controller;
      fetchCameras(controller.signal, true);
    }, POLL_INTERVAL_MS);

    return () => {
      window.clearInterval(timer);
      pollControllerRef.current?.abort();
      pollControllerRef.current = null;
    };
  }, [hasActiveCameras, fetchCameras]);

  const cameraById = useMemo(() => {
    const map = new Map<string, ManagedCamera>();
    for (const cam of cameras) {
      map.set(cam.id, cam);
    }
    return map;
  }, [cameras]);

  const filterActive = search.trim() !== '' || statusFilter !== 'all';

  const filteredCameras = useMemo(() => {
    const needle = search.trim().toLowerCase();
    const matched = cameras.filter(cam => {
      if (!matchesQuickFilter(cam, statusFilter)) return false;
      if (!needle) return true;
      const haystack = `${cam.display_name} ${cam.source_id} ${cam.location} ${cam.tags.join(' ')}`.toLowerCase();
      return haystack.includes(needle);
    });

    if (pinnedId) {
      const pinnedIndex = matched.findIndex(cam => cam.id === pinnedId);
      if (pinnedIndex > 0) {
        const [pinned] = matched.splice(pinnedIndex, 1);
        matched.unshift(pinned);
      }
    }
    return matched;
  }, [cameras, search, statusFilter, pinnedId]);

  const effectiveLayout: WallLayout = focusedTile ? '1x1' : layout;
  const visibleTileCount = LAYOUT_TILE_COUNT[effectiveLayout];

  const displayedSlots = useMemo<Array<{ tileIndex: number; camera: ManagedCamera | null }>>(() => {
    if (focusedTile) {
      const focusedCamera = focusedTile.cameraId ? (cameraById.get(focusedTile.cameraId) ?? null) : null;
      return [{ tileIndex: focusedTile.tileIndex, camera: focusedCamera }];
    }

    if (filterActive) {
      const slots: Array<{ tileIndex: number; camera: ManagedCamera | null }> = [];
      const count = Math.min(visibleTileCount, Math.max(1, filteredCameras.length));
      for (let i = 0; i < count; i += 1) {
        slots.push({ tileIndex: i, camera: filteredCameras[i] ?? null });
      }
      return slots;
    }

    const slots: Array<{ tileIndex: number; camera: ManagedCamera | null }> = [];
    for (let i = 0; i < visibleTileCount; i += 1) {
      const assignedId = tileCameraIds[i];
      slots.push({
        tileIndex: i,
        camera: assignedId ? (cameraById.get(assignedId) ?? null) : null,
      });
    }
    return slots;
  }, [focusedTile, filterActive, visibleTileCount, filteredCameras, tileCameraIds, cameraById]);

  const handleLayoutChange = (nextLayout: WallLayout) => {
    setFocusedTile(null);
    setLayout(nextLayout);
    setPreFocusLayout(nextLayout);
  };

  const handleAssignCamera = (tileIndex: number, cameraId: string) => {
    const nextId = cameraId || null;
    setTileCameraIds(prev => {
      const next = [...prev];
      next[tileIndex] = nextId;
      return next;
    });
    if (focusedTile && focusedTile.tileIndex === tileIndex) {
      setFocusedTile({ tileIndex, cameraId: nextId });
    }
  };

  const handleTogglePin = (cameraId: string) => {
    if (pinnedId === cameraId) {
      setPinnedId(null);
      return;
    }
    setPinnedId(cameraId);
    setTileCameraIds(slots => {
      const next = [...slots];
      const existingIdx = next.indexOf(cameraId);
      if (existingIdx > 0) {
        const displaced = next[0];
        next[0] = cameraId;
        next[existingIdx] = displaced;
      } else if (existingIdx === -1) {
        next[0] = cameraId;
      }
      return next;
    });
    if (focusedTile && focusedTile.cameraId === cameraId) {
      setFocusedTile({ tileIndex: 0, cameraId });
    }
  };

  const handleToggleFocus = (tileIndex: number, cameraId: string | null) => {
    if (focusedTile) {
      setFocusedTile(null);
      setLayout(preFocusLayout);
      return;
    }
    setPreFocusLayout(layout);
    setFocusedTile({ tileIndex, cameraId });
    setLayout('1x1');
  };

  const admission = data?.admission ?? null;
  const resources = data?.resources ?? null;
  const availableSlots = admission?.available_live_slots ?? 0;

  return (
    <div className="wall-page" data-testid="multi-camera-wall-page">
      <div className="wall-head">
        <div>
          <h2>Multi-Camera Monitoring Wall</h2>
          <p>
            Monitor multiple enrolled cameras concurrently within server admission limits with per-tile live WebSocket feeds and explicit freshness safeguards.
          </p>
        </div>
        <div className="wall-head-actions">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setRefreshTick(t => t + 1)}
          >
            Refresh wall
          </button>
          <Link
            to={venueFilter ? `/cameras?venue_id=${encodeURIComponent(venueFilter)}` : '/cameras'}
            className="btn btn-secondary btn-sm"
          >
            Manage Cameras
          </Link>
        </div>
      </div>

      {isViewer ? (
        <section className="callout callout-info" role="status" data-testid="wall-shared-resources">
          <strong>Read-only viewer access:</strong> You can observe authorized camera feeds and telemetry. Operators control live sessions; administrators manage camera configuration.
        </section>
      ) : (
        admission &&
        resources && (
          <section className="panel wall-shared-banner" data-testid="wall-shared-resources">
            <div className="wall-shared-copy">
              <h3>Shared Resources &amp; Admission Capacity</h3>
              <p>
                Shared host CPU / Shared process RAM / Shared process VRAM (not per-camera).{' '}
                {admission.offline_excluded
                  ? 'Offline jobs excluded while live active.'
                  : 'Offline inference jobs idle.'}
              </p>
            </div>
            <div className="wall-shared-metrics">
              <span>
                Active slots:{' '}
                <strong>
                  {admission.active_live_sessions} / {admission.configured_max_live_sessions}
                </strong>{' '}
                (
                {admission.mode === 'experimental_two_stream'
                  ? 'Experimental 2-stream cap (2)'
                  : 'Single-stream default (1)'}
                )
              </span>
              <span>
                Shared host CPU:{' '}
                <strong>{resources.cpu_pct != null ? `${resources.cpu_pct}%` : 'Unavailable'}</strong>
              </span>
              <span>
                Shared process RAM:{' '}
                <strong>
                  {resources.rss_mib != null ? `${resources.rss_mib.toFixed(0)} MiB` : 'Unavailable'}
                </strong>
              </span>
              <span>
                Shared process VRAM:{' '}
                <strong>
                  {resources.vram_allocated_mib != null
                    ? `${resources.vram_allocated_mib.toFixed(0)} MiB`
                    : 'Unavailable'}
                </strong>
              </span>
              <span>
                GPU utilization:{' '}
                <strong>
                  {resources.gpu_utilization_pct != null
                    ? `${resources.gpu_utilization_pct}%`
                    : 'Unavailable'}
                </strong>
              </span>
            </div>
          </section>
        )
      )}

      {permissionError && (
        <div className="callout callout-critical" role="alert">
          <strong>Permission denied:</strong> {permissionError}
        </div>
      )}

      {error && (
        <div className="callout callout-warning" role="alert">
          {error}
        </div>
      )}

      <section className="panel wall-toolbar" aria-label="Wall layout and filter controls">
        <div className="wall-toolbar-row">
          <div className="wall-layout-group" role="group" aria-label="Wall layout">
            <button
              type="button"
              className="btn btn-secondary btn-sm wall-layout-btn"
              aria-pressed={effectiveLayout === '1x1' && !focusedTile}
              onClick={() => handleLayoutChange('1x1')}
            >
              1×1 Single
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm wall-layout-btn"
              aria-pressed={effectiveLayout === '1x2'}
              onClick={() => handleLayoutChange('1x2')}
            >
              1×2 Dual
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm wall-layout-btn"
              aria-pressed={effectiveLayout === '2x2'}
              onClick={() => handleLayoutChange('2x2')}
            >
              2×2 Quad
            </button>
            {focusedTile && (
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => handleToggleFocus(focusedTile.tileIndex, focusedTile.cameraId)}
              >
                Exit focus
              </button>
            )}
          </div>

          {effectiveLayout === '2x2' && (
            <span className="wall-capacity-note">
              4 display tiles · 2×2 view does not expand backend inference capacity
            </span>
          )}

          <div className="wall-overlay-toggles">
            <label className="wall-check">
              <input
                type="checkbox"
                checked={showBoxes}
                onChange={e => setShowBoxes(e.target.checked)}
              />
              <span>Bounding boxes</span>
            </label>
            <label className="wall-check">
              <input
                type="checkbox"
                checked={showLabels}
                onChange={e => setShowLabels(e.target.checked)}
              />
              <span>Track IDs</span>
            </label>
          </div>
        </div>

        <div className="wall-search-row">
          <input
            type="search"
            className="form-control wall-search-input"
            placeholder="Search cameras by name, source, location, tag"
            aria-label="Search cameras by name, source, location, tag"
            value={search}
            onChange={e => setSearch(e.target.value)}
          />
          <select
            className="form-select"
            aria-label="Filter wall by venue"
            value={venueFilter}
            onChange={e =>
              updateVenueScope({ venue_id: e.target.value, floor_id: '', event_id: '' })
            }
          >
            <option value="">All venues</option>
            {venues.map(v => (
              <option key={v.id} value={v.id}>{v.name}</option>
            ))}
          </select>
          <select
            className="form-select"
            aria-label="Filter wall by floor"
            disabled={!venueFilter}
            value={floorFilter}
            onChange={e => updateVenueScope({ floor_id: e.target.value })}
          >
            <option value="">All floors</option>
            {venueFloors.map(f => (
              <option key={f.id} value={f.id}>L{f.level_order} · {f.name}</option>
            ))}
          </select>
          <select
            className="form-select"
            aria-label="Filter wall by operational event"
            disabled={!venueFilter}
            value={eventFilter}
            onChange={e => updateVenueScope({ event_id: e.target.value })}
          >
            <option value="">All events</option>
            {venueEvents.map(ev => (
              <option key={ev.id} value={ev.id}>{ev.name} ({ev.status})</option>
            ))}
          </select>
          <div className="wall-quick-filters" role="group" aria-label="Status quick filter">
            {(
              [
                ['all', 'All'],
                ['active', 'Active / Streaming'],
                ['registered', 'Registered'],
                ['issues', 'Stale / Failed'],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                type="button"
                className="btn btn-secondary btn-sm wall-filter-btn"
                aria-pressed={statusFilter === value}
                onClick={() => setStatusFilter(value)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </section>

      {loading && !data ? (
        <section className="panel" aria-busy="true">
          <div className="empty-state">Loading multi-camera wall…</div>
        </section>
      ) : cameras.length === 0 ? (
        <section className="panel">
          <div className="empty-state">
            No enrolled cameras available in your scope.{' '}
            <Link to="/cameras">Register or inspect cameras</Link>.
          </div>
        </section>
      ) : filterActive && filteredCameras.length === 0 ? (
        <section className="panel">
          <div className="empty-state">No cameras match the active search or status filter.</div>
        </section>
      ) : (
        <section
          className={`wall-grid layout-${effectiveLayout}`}
          aria-label="Camera wall grid"
        >
          {displayedSlots.map(slot => (
            <CameraWallTile
              key={slot.tileIndex}
              tileIndex={slot.tileIndex}
              camera={slot.camera}
              cameras={cameras}
              isPinned={Boolean(slot.camera && pinnedId === slot.camera.id)}
              isFocused={Boolean(focusedTile)}
              showBoxes={showBoxes}
              showLabels={showLabels}
              canControl={canControl}
              availableSlots={availableSlots}
              assignDisabled={filterActive}
              onAssignCamera={handleAssignCamera}
              onTogglePin={handleTogglePin}
              onToggleFocus={handleToggleFocus}
              onActionCompleted={() => setRefreshTick(t => t + 1)}
            />
          ))}
        </section>
      )}
    </div>
  );
}

export default MultiCameraWallPage;
