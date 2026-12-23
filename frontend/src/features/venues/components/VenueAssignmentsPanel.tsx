import { useEffect, useState, type FormEvent } from 'react';
import type { Account } from '../../../providers/AuthProvider';
import type { ManagedCamera } from '../../cameras/api';
import type {
  Floor,
  OperationalEvent,
  VenueAssignment,
  VenueAssignmentCreatePayload,
} from '../types';

interface VenueAssignmentsPanelProps {
  account: Account | null;
  venueId: string;
  floors: Floor[];
  events: OperationalEvent[];
  cameras: ManagedCamera[];
  assignments: VenueAssignment[];
  busyKey: string;
  onAssignCamera: (floorId: string, payload: VenueAssignmentCreatePayload) => Promise<void>;
  onUnassignCamera: (floorId: string, assignmentId: string) => Promise<void>;
  onBindEventSession: (eventId: string, sessionId: string, cameraId?: string | null) => Promise<void>;
  onUnbindEventSession: (eventId: string, sessionId: string) => Promise<void>;
}

export function VenueAssignmentsPanel({
  account,
  venueId,
  floors,
  events,
  cameras,
  assignments,
  busyKey,
  onAssignCamera,
  onUnassignCamera,
  onBindEventSession,
  onUnbindEventSession,
}: VenueAssignmentsPanelProps) {
  const isAdmin = account?.role === 'admin';
  const isOperator = account?.role === 'operator';
  const canBindAny = isAdmin || isOperator;

  const [floorId, setFloorId] = useState('');
  const [eventId, setEventId] = useState('');
  const [cameraId, setCameraId] = useState('');
  const [label, setLabel] = useState('');
  const [notes, setNotes] = useState('');

  const [bindEventId, setBindEventId] = useState('');
  const [bindCameraId, setBindCameraId] = useState('');
  const [sessionIdDraft, setSessionIdDraft] = useState('');

  useEffect(() => {
    if (floors.length > 0 && (!floorId || !floors.some((f) => f.id === floorId))) {
      setFloorId(floors[0].id);
    } else if (floors.length === 0) {
      setFloorId('');
    }
  }, [floors, floorId]);

  useEffect(() => {
    if (cameras.length > 0 && (!cameraId || !cameras.some((c) => c.id === cameraId))) {
      setCameraId(cameras[0].id);
    } else if (cameras.length === 0) {
      setCameraId('');
    }
  }, [cameras, cameraId]);

  useEffect(() => {
    if (events.length > 0 && (!bindEventId || !events.some((ev) => ev.id === bindEventId))) {
      setBindEventId(events[0].id);
    } else if (events.length === 0) {
      setBindEventId('');
    }
  }, [events, bindEventId]);

  const floorById = new Map(floors.map((f) => [f.id, f]));
  const eventById = new Map(events.map((e) => [e.id, e]));
  const cameraById = new Map(cameras.map((c) => [c.id, c]));

  async function handleAssignSubmit(e: FormEvent) {
    e.preventDefault();
    if (!venueId || !floorId || !cameraId) return;
    await onAssignCamera(floorId, {
      camera_id: cameraId,
      event_id: eventId || null,
      label: label.trim(),
      notes: notes.trim(),
    });
    setLabel('');
    setNotes('');
  }

  async function handleBindSubmit(e: FormEvent) {
    e.preventDefault();
    if (!bindEventId || !sessionIdDraft.trim()) return;
    await onBindEventSession(bindEventId, sessionIdDraft.trim(), bindCameraId || null);
    setSessionIdDraft('');
  }

  function canOperateEvent(ev: OperationalEvent): boolean {
    if (isAdmin) return true;
    return isOperator && ev.owner_username === account?.username;
  }

  const selectedBindEvent = events.find((ev) => ev.id === bindEventId) ?? null;
  const canBindSelectedEvent = selectedBindEvent ? canOperateEvent(selectedBindEvent) : false;

  return (
    <section
      className="panel"
      aria-label="Camera assignments and session binding"
      data-testid="venue-assignments-panel"
    >
      <div className="panel-heading">
        <div>
          <h3>Camera-to-Floor Assignments &amp; Live Session Binding ({assignments.length})</h3>
          <p>
            Link registered cameras to venue floors and operational events, and bind or clear live
            session IDs on operational events.
          </p>
        </div>
      </div>

      {isAdmin && (
        <form className="venue-subform" onSubmit={(e) => void handleAssignSubmit(e)}>
          <h4>Assign Camera to Floor / Event</h4>
          <div className="venue-assign-grid">
            <label className="field">
              <span>Floor</span>
              <select
                className="form-select"
                aria-label="Assignment floor"
                value={floorId}
                onChange={(e) => setFloorId(e.target.value)}
              >
                {floors.length === 0 && <option value="">No floors available</option>}
                {floors.map((f) => (
                  <option key={f.id} value={f.id}>
                    L{f.level_order} · {f.name}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>Camera</span>
              <select
                className="form-select"
                aria-label="Assignment camera"
                value={cameraId}
                onChange={(e) => setCameraId(e.target.value)}
              >
                {cameras.length === 0 && <option value="">No cameras available</option>}
                {cameras.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.display_name} ({c.source_id})
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>Operational event (optional)</span>
              <select
                className="form-select"
                aria-label="Assignment event"
                value={eventId}
                onChange={(e) => setEventId(e.target.value)}
              >
                <option value="">Standing venue assignment</option>
                {events.map((ev) => (
                  <option key={ev.id} value={ev.id}>
                    {ev.name} ({ev.status})
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>Placement label (optional)</span>
              <input
                type="text"
                className="form-control"
                placeholder="e.g. Gate A overhead"
                value={label}
                onChange={(e) => setLabel(e.target.value)}
              />
            </label>
          </div>
          <div className="venue-btn-row">
            <input
              type="text"
              className="form-control"
              placeholder="Assignment notes (optional)"
              aria-label="Assignment notes"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
            />
            <button
              type="submit"
              className="btn btn-primary btn-sm"
              disabled={!floorId || !cameraId || busyKey !== ''}
            >
              Assign camera
            </button>
          </div>
        </form>
      )}

      {assignments.length === 0 ? (
        <div className="empty-state">No camera assignments configured for this venue yet.</div>
      ) : (
        <div className="table-container">
          <table className="venue-table">
            <thead>
              <tr>
                <th>Camera</th>
                <th>Floor</th>
                <th>Event</th>
                <th>Label / Latest Session</th>
                {isAdmin && <th>Actions</th>}
              </tr>
            </thead>
            <tbody>
              {assignments.map((row) => {
                const cam = cameraById.get(row.camera_id);
                const floor = floorById.get(row.floor_id);
                const event = row.event_id ? eventById.get(row.event_id) : undefined;
                return (
                  <tr key={row.id}>
                    <td>
                      <strong>{row.camera_name || cam?.display_name || row.camera_id}</strong>
                      <small className="venue-sub-text">
                        {row.camera_deleted
                          ? 'Camera deleted (historical record preserved)'
                          : `${row.source_id ?? cam?.source_id ?? ''} · ${cam?.status ?? (row.camera_enabled ? 'enabled' : 'disabled')}`}
                      </small>
                    </td>
                    <td>{floor ? `L${floor.level_order} · ${floor.name}` : row.floor_id}</td>
                    <td>{event ? `${event.name} (${event.status})` : 'Standing'}</td>
                    <td>
                      <span>{row.label || '—'}</span>
                      <small className="venue-sub-text">
                        Session: {row.last_session_id ?? 'Unbound'}
                      </small>
                    </td>
                    {isAdmin && (
                      <td>
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          disabled={busyKey !== ''}
                          onClick={() => void onUnassignCamera(row.floor_id, row.id)}
                        >
                          Unassign
                        </button>
                      </td>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Event Live Session Binding */}
      {events.length > 0 && (
        <div className="venue-subform" style={{ marginTop: '12px' }}>
          <h4>Event Live Session Binding</h4>
          {canBindAny && (
            <form className="venue-assign-grid" onSubmit={(e) => void handleBindSubmit(e)}>
              <label className="field">
                <span>Operational event</span>
                <select
                  className="form-select"
                  aria-label="Session binding event"
                  value={bindEventId}
                  onChange={(e) => setBindEventId(e.target.value)}
                >
                  {events.map((ev) => (
                    <option key={ev.id} value={ev.id}>
                      {ev.name} ({ev.status})
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Camera (optional)</span>
                <select
                  className="form-select"
                  aria-label="Session binding camera"
                  value={bindCameraId}
                  onChange={(e) => setBindCameraId(e.target.value)}
                >
                  <option value="">Auto-resolve from session</option>
                  {cameras.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.display_name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Live session ID</span>
                <input
                  type="text"
                  className="form-control"
                  aria-label="Live session ID to bind"
                  placeholder="UUID of active live session"
                  value={sessionIdDraft}
                  onChange={(e) => setSessionIdDraft(e.target.value)}
                />
              </label>
              <div className="venue-btn-row" style={{ alignSelf: 'end' }}>
                <button
                  type="submit"
                  className="btn btn-secondary btn-sm"
                  disabled={
                    busyKey !== '' ||
                    !bindEventId ||
                    !sessionIdDraft.trim() ||
                    !canBindSelectedEvent
                  }
                >
                  Bind session
                </button>
              </div>
            </form>
          )}

          {events.some((ev) => (ev.bound_sessions ?? []).length > 0) ? (
            <ul className="venue-item-list">
              {events.flatMap((ev) =>
                (ev.bound_sessions ?? []).map((binding) => (
                  <li key={`${ev.id}:${binding.session_id}`} className="venue-item-row">
                    <div className="venue-event-copy">
                      <strong>
                        {ev.name} ← <code>{binding.session_id}</code>
                      </strong>
                      <small>
                        State: {binding.state ?? 'bound'} · Bound by {binding.bound_by}
                      </small>
                    </div>
                    {canOperateEvent(ev) && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={busyKey !== ''}
                        onClick={() => void onUnbindEventSession(ev.id, binding.session_id)}
                      >
                        Clear session
                      </button>
                    )}
                  </li>
                )),
              )}
            </ul>
          ) : (
            <p className="venue-muted-note">No live sessions currently bound to events.</p>
          )}
        </div>
      )}
    </section>
  );
}

export default VenueAssignmentsPanel;
