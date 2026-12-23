import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { ApiError } from '../../../api/errors';
import { useAuth } from '../../../providers/AuthProvider';
import { loadCameras, type ManagedCamera } from '../../cameras/api';
import {
  assignCameraToFloor,
  bindEventSession,
  createFloor,
  createOperationalEvent,
  createVenue,
  deleteFloor,
  deleteVenue,
  getVenueMonitoring,
  listFloorplanRevisions,
  listFloors,
  listOperationalEvents,
  listVenueAssignments,
  listVenues,
  saveFloorplanRevision,
  transitionOperationalEvent,
  unassignCameraFromFloor,
  unbindEventSession,
  updateFloor,
  updateVenue,
  uploadFloorplanImage,
} from '../api';
import { FloorplanEditorCanvas } from '../components/FloorplanEditorCanvas';
import { VenueAssignmentsPanel } from '../components/VenueAssignmentsPanel';
import { VenueFormsPanel } from '../components/VenueFormsPanel';
import { VenueMonitoringPanel } from '../components/VenueMonitoringPanel';
import type {
  EventStatus,
  Floor,
  FloorCreatePayload,
  FloorUpdatePayload,
  FloorplanRevision,
  FloorplanRevisionCreatePayload,
  OperationalEvent,
  OperationalEventCreatePayload,
  Venue,
  VenueAssignment,
  VenueAssignmentCreatePayload,
  VenueCreatePayload,
  VenueMonitoringSnapshot,
  VenueUpdatePayload,
} from '../types';
import './venues.css';

export function VenueManagementPage() {
  const { account } = useAuth();
  const isAdmin = account?.role === 'admin';
  const isOperator = account?.role === 'operator';
  const isViewer = account?.role === 'viewer';

  const [searchParams, setSearchParams] = useSearchParams();
  const initialVenueId = searchParams.get('venue_id') ?? '';
  const initialFloorId = searchParams.get('floor_id') ?? '';
  const initialEventId = searchParams.get('event_id') ?? '';

  const [venues, setVenues] = useState<Venue[]>([]);
  const [selectedVenueId, setSelectedVenueId] = useState<string>(initialVenueId);
  const [floors, setFloors] = useState<Floor[]>([]);
  const [selectedFloorId, setSelectedFloorId] = useState<string>(initialFloorId);
  const [selectedEventId, setSelectedEventId] = useState<string>(initialEventId);
  const [revisions, setRevisions] = useState<FloorplanRevision[]>([]);
  const [events, setEvents] = useState<OperationalEvent[]>([]);
  const [assignments, setAssignments] = useState<VenueAssignment[]>([]);
  const [monitoring, setMonitoring] = useState<VenueMonitoringSnapshot | null>(null);
  const [cameras, setCameras] = useState<ManagedCamera[]>([]);

  const [loadingVenues, setLoadingVenues] = useState(true);
  const [loadingMonitoring, setLoadingMonitoring] = useState(false);
  const [busyKey, setBusyKey] = useState('');
  const [uploadingFloorplan, setUploadingFloorplan] = useState(false);
  const [savingRevision, setSavingRevision] = useState(false);

  const [error, setError] = useState('');
  const [permissionError, setPermissionError] = useState('');
  const [conflictError, setConflictError] = useState('');
  const [notice, setNotice] = useState('');
  const [refreshTick, setRefreshTick] = useState(0);
  const [monitoringLoadedAtMs, setMonitoringLoadedAtMs] = useState<number | null>(null);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const autoSelectedVenueRef = useRef<string>('');

  const handleApiFailure = useCallback((cause: unknown, fallbackMessage: string) => {
    if (cause instanceof ApiError) {
      if (cause.statusCode === 403) {
        setPermissionError(cause.message || 'Permission denied for this venue operation.');
        return;
      }
      if (cause.statusCode === 409) {
        setConflictError(
          cause.message ||
            'Revision or version conflict detected. Refresh to load the latest state before retrying.',
        );
        return;
      }
      setError(cause.message || fallbackMessage);
      return;
    }
    setError(cause instanceof Error ? cause.message : fallbackMessage);
  }, []);

  const clearBanners = useCallback(() => {
    setError('');
    setPermissionError('');
    setConflictError('');
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setLoadingVenues(true);

    Promise.allSettled([
      listVenues(controller.signal),
      loadCameras(undefined, controller.signal),
    ])
      .then(([venuesRes, camerasRes]) => {
        if (controller.signal.aborted) return;
        if (venuesRes.status === 'fulfilled') {
          const list = venuesRes.value;
          setVenues(list);
          setSelectedVenueId((prev) => {
            if (prev && list.some((v) => v.id === prev)) return prev;
            return list[0]?.id ?? '';
          });
          setError('');
          setPermissionError('');
        } else {
          handleApiFailure(venuesRes.reason, 'Unable to load venues.');
        }

        if (camerasRes.status === 'fulfilled') {
          setCameras(camerasRes.value.cameras);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingVenues(false);
      });

    return () => controller.abort();
  }, [refreshTick, handleApiFailure]);

  useEffect(() => {
    const next = new URLSearchParams(searchParams);
    if (selectedVenueId) next.set('venue_id', selectedVenueId);
    else next.delete('venue_id');
    if (selectedFloorId) next.set('floor_id', selectedFloorId);
    else next.delete('floor_id');
    if (selectedEventId) next.set('event_id', selectedEventId);
    else next.delete('event_id');
    if (next.toString() !== searchParams.toString()) {
      setSearchParams(next, { replace: true });
    }
  }, [selectedVenueId, selectedFloorId, selectedEventId, searchParams, setSearchParams]);

  useEffect(() => {
    if (!selectedVenueId) {
      setFloors([]);
      setEvents([]);
      setAssignments([]);
      setMonitoring(null);
      setMonitoringLoadedAtMs(null);
      setSelectedFloorId('');
      setSelectedEventId('');
      autoSelectedVenueRef.current = '';
      return;
    }

    const controller = new AbortController();
    setLoadingMonitoring(true);

    Promise.allSettled([
      listFloors(selectedVenueId, controller.signal),
      listOperationalEvents(selectedVenueId, undefined, controller.signal),
      listVenueAssignments(selectedVenueId, undefined, controller.signal),
      getVenueMonitoring(
        selectedVenueId,
        {
          floor_id: selectedFloorId || undefined,
          event_id: selectedEventId || undefined,
        },
        controller.signal,
      ),
    ])
      .then(([floorsRes, eventsRes, assignRes, monitorRes]) => {
        if (controller.signal.aborted) return;

        if (floorsRes.status === 'fulfilled') {
          const list = floorsRes.value;
          setFloors(list);
          const isInitialVenueLoad = autoSelectedVenueRef.current !== selectedVenueId;
          autoSelectedVenueRef.current = selectedVenueId;
          setSelectedFloorId((prev) => {
            if (isInitialVenueLoad) {
              if (prev && list.some((f) => f.id === prev)) return prev;
              return list[0]?.id ?? '';
            }
            if (prev === '' || list.some((f) => f.id === prev)) return prev;
            return list[0]?.id ?? '';
          });
        } else {
          handleApiFailure(floorsRes.reason, 'Unable to load venue floors.');
        }

        if (eventsRes.status === 'fulfilled') {
          setEvents(eventsRes.value);
          setSelectedEventId((prev) =>
            prev && eventsRes.value.some((ev) => ev.id === prev) ? prev : '',
          );
        }

        if (assignRes.status === 'fulfilled') {
          setAssignments(assignRes.value);
        }

        if (monitorRes.status === 'fulfilled') {
          setMonitoring(monitorRes.value);
          setMonitoringLoadedAtMs(Date.now());
        } else {
          setMonitoring(null);
          setMonitoringLoadedAtMs(null);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingMonitoring(false);
      });

    return () => controller.abort();
  }, [selectedVenueId, selectedFloorId, selectedEventId, refreshTick, handleApiFailure]);

  const hasActiveAssignedCameras = useMemo(
    () => (monitoring?.summary.active_monitoring_cameras ?? 0) > 0,
    [monitoring],
  );

  useEffect(() => {
    if (!hasActiveAssignedCameras) return;
    setNowMs(Date.now());
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [hasActiveAssignedCameras]);

  useEffect(() => {
    if (!selectedVenueId || !hasActiveAssignedCameras) return;
    let active = true;
    let timerId: number | null = null;
    let controller: AbortController | null = null;

    const schedule = () => {
      if (!active || document.visibilityState === 'hidden') return;
      timerId = window.setTimeout(() => {
        if (!active || document.visibilityState === 'hidden') return;
        controller = new AbortController();
        getVenueMonitoring(
          selectedVenueId,
          {
            floor_id: selectedFloorId || undefined,
            event_id: selectedEventId || undefined,
          },
          controller.signal,
        )
          .then((snap) => {
            if (!active || controller?.signal.aborted) return;
            setMonitoring(snap);
            setMonitoringLoadedAtMs(Date.now());
          })
          .catch(() => undefined)
          .finally(() => {
            controller = null;
            schedule();
          });
      }, 5000);
    };

    const onVisibility = () => {
      if (document.visibilityState === 'hidden') {
        if (timerId != null) {
          window.clearTimeout(timerId);
          timerId = null;
        }
        controller?.abort();
      } else if (timerId == null && controller == null) {
        schedule();
      }
    };

    document.addEventListener('visibilitychange', onVisibility);
    schedule();
    return () => {
      active = false;
      document.removeEventListener('visibilitychange', onVisibility);
      if (timerId != null) window.clearTimeout(timerId);
      controller?.abort();
    };
  }, [selectedVenueId, selectedFloorId, selectedEventId, hasActiveAssignedCameras]);

  useEffect(() => {
    if (!selectedVenueId || !selectedFloorId) {
      setRevisions([]);
      return;
    }
    const controller = new AbortController();
    listFloorplanRevisions(selectedVenueId, selectedFloorId, controller.signal)
      .then((list) => {
        if (!controller.signal.aborted) setRevisions(list);
      })
      .catch((cause) => {
        if (!controller.signal.aborted) {
          setRevisions([]);
          handleApiFailure(cause, 'Unable to load floorplan revisions.');
        }
      });
    return () => controller.abort();
  }, [selectedVenueId, selectedFloorId, refreshTick, handleApiFailure]);

  const selectedVenue = useMemo(
    () => venues.find((v) => v.id === selectedVenueId) ?? null,
    [venues, selectedVenueId],
  );

  const selectedFloor = useMemo(
    () => floors.find((f) => f.id === selectedFloorId) ?? null,
    [floors, selectedFloorId],
  );

  async function handleCreateVenue(payload: VenueCreatePayload) {
    clearBanners();
    setBusyKey('venue:create');
    try {
      const created = await createVenue(payload);
      setSelectedVenueId(created.id);
      setSelectedFloorId('');
      setSelectedEventId('');
      setNotice(`Registered venue "${created.name}".`);
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to create venue.');
    } finally {
      setBusyKey('');
    }
  }

  async function handleUpdateVenue(venueId: string, payload: VenueUpdatePayload) {
    clearBanners();
    setBusyKey('venue:update');
    try {
      const updated = await updateVenue(venueId, payload);
      setNotice(`Updated venue "${updated.name}" (v${updated.version}).`);
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to update venue.');
    } finally {
      setBusyKey('');
    }
  }

  async function handleDeleteVenue(venue: Venue) {
    clearBanners();
    setBusyKey('venue:delete');
    try {
      await deleteVenue(venue.id);
      setNotice(`Removed venue "${venue.name}".`);
      setSelectedVenueId('');
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to delete venue.');
    } finally {
      setBusyKey('');
    }
  }

  async function handleCreateFloor(venueId: string, payload: FloorCreatePayload) {
    clearBanners();
    setBusyKey('floor:create');
    try {
      const created = await createFloor(venueId, payload);
      setSelectedFloorId(created.id);
      setNotice(`Added floor "${created.name}".`);
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to create floor.');
    } finally {
      setBusyKey('');
    }
  }

  async function handleUpdateFloor(
    venueId: string,
    floorId: string,
    payload: FloorUpdatePayload,
  ) {
    clearBanners();
    setBusyKey('floor:update');
    try {
      const updated = await updateFloor(venueId, floorId, payload);
      setNotice(`Updated floor "${updated.name}".`);
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to update floor.');
    } finally {
      setBusyKey('');
    }
  }

  async function handleDeleteFloor(venueId: string, floor: Floor) {
    clearBanners();
    setBusyKey('floor:delete');
    try {
      await deleteFloor(venueId, floor.id);
      setNotice(`Deleted floor "${floor.name}".`);
      setSelectedFloorId('');
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to delete floor.');
    } finally {
      setBusyKey('');
    }
  }

  async function handleUploadFloorplan(
    file: File,
    note: string,
    expectedRevisionId: string | null,
  ) {
    if (!selectedVenueId || !selectedFloorId) return;
    clearBanners();
    setUploadingFloorplan(true);
    try {
      const rev = await uploadFloorplanImage(
        selectedVenueId,
        selectedFloorId,
        file,
        note,
        expectedRevisionId,
      );
      setNotice(
        `Uploaded floorplan image for ${selectedFloor?.name ?? 'floor'} (Revision #${rev.revision_number}).`,
      );
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to upload floorplan image.');
    } finally {
      setUploadingFloorplan(false);
    }
  }

  async function handleSaveRevision(payload: FloorplanRevisionCreatePayload) {
    if (!selectedVenueId || !selectedFloorId) return;
    clearBanners();
    setSavingRevision(true);
    try {
      const created = await saveFloorplanRevision(selectedVenueId, selectedFloorId, payload);
      setNotice(
        `Committed immutable floorplan Revision #${created.revision_number}: ${created.note || 'Annotations updated'}`,
      );
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to save floorplan revision.');
    } finally {
      setSavingRevision(false);
    }
  }

  async function handleCreateEvent(venueId: string, payload: OperationalEventCreatePayload) {
    clearBanners();
    setBusyKey('event:create');
    try {
      const created = await createOperationalEvent(venueId, payload);
      setNotice(`Scheduled event "${created.name}".`);
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to schedule event.');
    } finally {
      setBusyKey('');
    }
  }

  async function handleTransitionEvent(
    venueId: string,
    event: OperationalEvent,
    nextStatus: Exclude<EventStatus, 'planned'>,
  ) {
    clearBanners();
    setBusyKey(`event:${event.id}`);
    try {
      const updated = await transitionOperationalEvent(
        venueId,
        event.id,
        nextStatus,
        event.version,
      );
      setNotice(`Event "${updated.name}" transitioned to ${updated.status}.`);
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to transition operational event.');
    } finally {
      setBusyKey('');
    }
  }

  async function handleAssignCamera(floorId: string, payload: VenueAssignmentCreatePayload) {
    if (!selectedVenueId) return;
    clearBanners();
    setBusyKey('assign:create');
    try {
      await assignCameraToFloor(selectedVenueId, floorId, payload);
      setNotice('Assigned camera to venue floor.');
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to assign camera.');
    } finally {
      setBusyKey('');
    }
  }

  async function handleUnassignCamera(floorId: string, assignmentId: string) {
    if (!selectedVenueId) return;
    clearBanners();
    setBusyKey(`assign:del:${assignmentId}`);
    try {
      await unassignCameraFromFloor(selectedVenueId, floorId, assignmentId);
      setNotice('Unassigned camera from floor (historical record preserved).');
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to unassign camera.');
    } finally {
      setBusyKey('');
    }
  }

  async function handleBindEventSession(
    eventId: string,
    sessionId: string,
    cameraId?: string | null,
  ) {
    if (!selectedVenueId) return;
    clearBanners();
    setBusyKey(`bind:${eventId}`);
    try {
      await bindEventSession(selectedVenueId, eventId, sessionId, cameraId);
      setNotice(`Bound live session "${sessionId}" to event.`);
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to bind live session.');
    } finally {
      setBusyKey('');
    }
  }

  async function handleUnbindEventSession(eventId: string, sessionId: string) {
    if (!selectedVenueId) return;
    clearBanners();
    setBusyKey(`unbind:${eventId}:${sessionId}`);
    try {
      await unbindEventSession(selectedVenueId, eventId, sessionId);
      setNotice(`Cleared session "${sessionId}" from event.`);
      setRefreshTick((n) => n + 1);
    } catch (cause) {
      handleApiFailure(cause, 'Unable to unbind live session.');
    } finally {
      setBusyKey('');
    }
  }

  const scopeQuery = useMemo(() => {
    const params = new URLSearchParams();
    if (selectedVenueId) params.set('venue_id', selectedVenueId);
    if (selectedFloorId) params.set('floor_id', selectedFloorId);
    if (selectedEventId) params.set('event_id', selectedEventId);
    const qs = params.toString();
    return qs ? `?${qs}` : '';
  }, [selectedVenueId, selectedFloorId, selectedEventId]);

  const activeEventsCount = useMemo(
    () => events.filter((ev) => ev.status === 'active').length,
    [events],
  );

  return (
    <div className="venue-page" data-testid="venue-management-page">
      <div className="venue-head">
        <div>
          <h2>Venue, Floorplan &amp; Event Management</h2>
          <p>
            Configure physical venues, immutable floorplan annotation revisions, scheduled
            operational events, and camera-to-floor assignments.
          </p>
        </div>
        <div className="venue-head-actions">
          <Link className="btn btn-secondary btn-sm" to={`/wall${scopeQuery}`}>
            Open Camera Wall
          </Link>
          <Link className="btn btn-secondary btn-sm" to={`/cameras${scopeQuery}`}>
            Open Cameras
          </Link>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setRefreshTick((n) => n + 1)}
          >
            Refresh
          </button>
        </div>
      </div>

      {isViewer && (
        <div className="callout callout-info" role="status">
          Read-only viewer scope: you can inspect venues, floorplan revisions, operational events,
          and per-camera monitoring. Mutation controls are disabled.
        </div>
      )}

      {isOperator && (
        <div className="callout callout-info" role="status">
          Operator scope: you can transition owned events (active/completed) and bind live session
          IDs. Venue, floor, and floorplan CRUD require administrator access.
        </div>
      )}

      {permissionError && (
        <div className="callout callout-critical" role="alert">
          <strong>Permission denied:</strong> {permissionError}
        </div>
      )}

      {conflictError && (
        <div className="callout callout-warning" role="alert">
          <strong>Conflict (409):</strong> {conflictError}
        </div>
      )}

      {error && (
        <div className="callout callout-warning" role="alert">
          {error}
        </div>
      )}

      {notice && (
        <div className="callout callout-info" role="status">
          {notice}
        </div>
      )}

      <section className="panel venue-scope-bar" aria-label="Venue selection and filters">
        <label className="field">
          <span>Active venue</span>
          <select
            className="form-select"
            aria-label="Select venue"
            value={selectedVenueId}
            onChange={(e) => {
              setSelectedVenueId(e.target.value);
              setSelectedFloorId('');
              setSelectedEventId('');
            }}
          >
            {venues.length === 0 && <option value="">No venues registered</option>}
            {venues.map((v) => (
              <option key={v.id} value={v.id}>
                {v.name} ({v.venue_type})
              </option>
            ))}
          </select>
        </label>

        <label className="field">
          <span>Monitoring floor scope</span>
          <select
            className="form-select"
            aria-label="Scope by floor"
            value={selectedFloorId}
            onChange={(e) => setSelectedFloorId(e.target.value)}
          >
            <option value="">All floors</option>
            {floors.map((f) => (
              <option key={f.id} value={f.id}>
                L{f.level_order} · {f.name}
              </option>
            ))}
          </select>
        </label>

        <label className="field">
          <span>Monitoring event scope</span>
          <select
            className="form-select"
            aria-label="Scope by operational event"
            value={selectedEventId}
            onChange={(e) => setSelectedEventId(e.target.value)}
          >
            <option value="">All events</option>
            {events.map((ev) => (
              <option key={ev.id} value={ev.id}>
                {ev.name} ({ev.status})
              </option>
            ))}
          </select>
        </label>
      </section>

      <div className="venue-kpi-grid">
        <div className="metric-card">
          <div>
            <small>Registered Venues</small>
            <strong>{venues.length}</strong>
            <em>{selectedVenue ? selectedVenue.name : 'None selected'}</em>
          </div>
        </div>
        <div className="metric-card">
          <div>
            <small>Venue Floors</small>
            <strong>{floors.length}</strong>
            <em>{selectedFloor ? `Active: ${selectedFloor.name}` : 'No floor selected'}</em>
          </div>
        </div>
        <div className="metric-card">
          <div>
            <small>Operational Events</small>
            <strong>{events.length}</strong>
            <em>{activeEventsCount} currently active</em>
          </div>
        </div>
        <div className="metric-card">
          <div>
            <small>Assigned Cameras</small>
            <strong>{assignments.length}</strong>
            <em>Per-camera monitoring only</em>
          </div>
        </div>
      </div>

      {loadingVenues && venues.length === 0 ? (
        <section className="panel" aria-busy="true">
          <div className="empty-state">Loading venues and floorplan workspaces…</div>
        </section>
      ) : (
        <>
          <div className="venue-main-grid">
            <FloorplanEditorCanvas
              floor={selectedFloor}
              revisions={revisions}
              cameras={cameras}
              canEdit={isAdmin}
              saving={savingRevision}
              uploading={uploadingFloorplan}
              onUploadFloorplan={handleUploadFloorplan}
              onSaveRevision={handleSaveRevision}
            />

            <VenueFormsPanel
              account={account}
              selectedVenue={selectedVenue}
              floors={floors}
              selectedFloorId={selectedFloorId}
              events={events}
              busyKey={busyKey}
              onSelectFloor={setSelectedFloorId}
              onCreateVenue={handleCreateVenue}
              onUpdateVenue={handleUpdateVenue}
              onDeleteVenue={handleDeleteVenue}
              onCreateFloor={handleCreateFloor}
              onUpdateFloor={handleUpdateFloor}
              onDeleteFloor={handleDeleteFloor}
              onCreateEvent={handleCreateEvent}
              onTransitionEvent={handleTransitionEvent}
            />
          </div>

          {selectedVenue && (
            <>
              <VenueAssignmentsPanel
                account={account}
                venueId={selectedVenue.id}
                floors={floors}
                events={events}
                cameras={cameras}
                assignments={assignments}
                busyKey={busyKey}
                onAssignCamera={handleAssignCamera}
                onUnassignCamera={handleUnassignCamera}
                onBindEventSession={handleBindEventSession}
                onUnbindEventSession={handleUnbindEventSession}
              />

              <VenueMonitoringPanel
                venueId={selectedVenue.id}
                floorId={selectedFloorId || undefined}
                eventId={selectedEventId || undefined}
                snapshot={monitoring}
                loading={loadingMonitoring}
                nowMs={nowMs}
                snapshotLoadedAtMs={monitoringLoadedAtMs}
                onRefresh={() => setRefreshTick((n) => n + 1)}
              />
            </>
          )}
        </>
      )}
    </div>
  );
}

export default VenueManagementPage;
