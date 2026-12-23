import { useEffect, useState, type FormEvent } from 'react';
import type { Account } from '../../../providers/AuthProvider';
import type {
  EventStatus,
  Floor,
  FloorCreatePayload,
  FloorUpdatePayload,
  OperationalEvent,
  OperationalEventCreatePayload,
  Venue,
  VenueCreatePayload,
  VenueType,
  VenueUpdatePayload,
} from '../types';

interface VenueFormsPanelProps {
  account: Account | null;
  selectedVenue: Venue | null;
  floors: Floor[];
  selectedFloorId: string;
  events: OperationalEvent[];
  busyKey: string;
  onSelectFloor: (floorId: string) => void;
  onCreateVenue: (payload: VenueCreatePayload) => Promise<void>;
  onUpdateVenue: (venueId: string, payload: VenueUpdatePayload) => Promise<void>;
  onDeleteVenue: (venue: Venue) => Promise<void>;
  onCreateFloor: (venueId: string, payload: FloorCreatePayload) => Promise<void>;
  onUpdateFloor: (venueId: string, floorId: string, payload: FloorUpdatePayload) => Promise<void>;
  onDeleteFloor: (venueId: string, floor: Floor) => Promise<void>;
  onCreateEvent: (venueId: string, payload: OperationalEventCreatePayload) => Promise<void>;
  onTransitionEvent: (
    venueId: string,
    event: OperationalEvent,
    nextStatus: Exclude<EventStatus, 'planned'>,
  ) => Promise<void>;
}

const VENUE_TYPES: VenueType[] = [
  'stadium',
  'transit_station',
  'airport',
  'mall',
  'plaza',
  'campus',
  'event_hall',
  'corridor',
  'other',
];

const NEXT_STATUS_BY_CURRENT: Record<EventStatus, Array<Exclude<EventStatus, 'planned'>>> = {
  planned: ['active', 'cancelled'],
  active: ['completed'],
  completed: [],
  cancelled: [],
};

function toLocalDateTimeInput(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function defaultDateRange(): { startsAt: string; endsAt: string } {
  const start = new Date();
  start.setMinutes(0, 0, 0);
  const end = new Date(start.getTime() + 4 * 60 * 60 * 1000);
  return {
    startsAt: toLocalDateTimeInput(start),
    endsAt: toLocalDateTimeInput(end),
  };
}

function formatEpoch(epochSeconds: number | null): string {
  if (epochSeconds == null) return 'Unscheduled';
  return new Date(epochSeconds * 1000).toLocaleString();
}

export function VenueFormsPanel({
  account,
  selectedVenue,
  floors,
  selectedFloorId,
  events,
  busyKey,
  onSelectFloor,
  onCreateVenue,
  onUpdateVenue,
  onDeleteVenue,
  onCreateFloor,
  onUpdateFloor,
  onDeleteFloor,
  onCreateEvent,
  onTransitionEvent,
}: VenueFormsPanelProps) {
  const isAdmin = account?.role === 'admin';
  const isOperator = account?.role === 'operator';
  const currentUsername = account?.username ?? '';

  const [venueMode, setVenueMode] = useState<'none' | 'create' | 'edit'>('none');
  const [venueName, setVenueName] = useState('');
  const [venueType, setVenueType] = useState<VenueType>('transit_station');
  const [venueAddress, setVenueAddress] = useState('');
  const [venueTimezone, setVenueTimezone] = useState('UTC');
  const [venueDescription, setVenueDescription] = useState('');
  const [venueOwner, setVenueOwner] = useState('');

  const [floorMode, setFloorMode] = useState<'none' | 'create' | 'edit'>('none');
  const [editingFloorId, setEditingFloorId] = useState('');
  const [floorName, setFloorName] = useState('');
  const [floorOrder, setFloorOrder] = useState('0');
  const [floorDescription, setFloorDescription] = useState('');

  const [showEventForm, setShowEventForm] = useState(false);
  const [eventName, setEventName] = useState('');
  const [eventFloorId, setEventFloorId] = useState('');
  const [eventStartsAt, setEventStartsAt] = useState(() => defaultDateRange().startsAt);
  const [eventEndsAt, setEventEndsAt] = useState(() => defaultDateRange().endsAt);
  const [eventDescription, setEventDescription] = useState('');

  useEffect(() => {
    if (venueMode === 'edit' && selectedVenue) {
      setVenueName(selectedVenue.name);
      setVenueType(selectedVenue.venue_type);
      setVenueAddress(selectedVenue.address);
      setVenueTimezone(selectedVenue.timezone);
      setVenueDescription(selectedVenue.description);
      setVenueOwner(selectedVenue.owner_username);
    }
  }, [venueMode, selectedVenue]);

  function openCreateVenue() {
    setVenueMode('create');
    setVenueName('');
    setVenueType('transit_station');
    setVenueAddress('');
    setVenueTimezone('UTC');
    setVenueDescription('');
    setVenueOwner('');
  }

  function openCreateFloor() {
    setFloorMode('create');
    setEditingFloorId('');
    setFloorName('');
    setFloorOrder(String(floors.length));
    setFloorDescription('');
  }

  function openEditFloor(floor: Floor) {
    setFloorMode('edit');
    setEditingFloorId(floor.id);
    setFloorName(floor.name);
    setFloorOrder(String(floor.level_order));
    setFloorDescription(floor.description);
  }

  async function handleVenueSubmit(e: FormEvent) {
    e.preventDefault();
    if (!venueName.trim()) return;
    if (venueMode === 'create') {
      await onCreateVenue({
        name: venueName.trim(),
        venue_type: venueType,
        address: venueAddress.trim(),
        timezone: venueTimezone.trim() || 'UTC',
        description: venueDescription.trim(),
        owner_username: venueOwner.trim() || undefined,
      });
      setVenueMode('none');
    } else if (venueMode === 'edit' && selectedVenue) {
      await onUpdateVenue(selectedVenue.id, {
        expected_version: selectedVenue.version,
        name: venueName.trim(),
        venue_type: venueType,
        address: venueAddress.trim(),
        timezone: venueTimezone.trim() || 'UTC',
        description: venueDescription.trim(),
        owner_username: venueOwner.trim() || undefined,
      });
      setVenueMode('none');
    }
  }

  async function handleFloorSubmit(e: FormEvent) {
    e.preventDefault();
    if (!selectedVenue || !floorName.trim()) return;
    const order = Number(floorOrder) || 0;
    if (floorMode === 'create') {
      await onCreateFloor(selectedVenue.id, {
        name: floorName.trim(),
        level_order: order,
        description: floorDescription.trim(),
      });
      setFloorMode('none');
    } else if (floorMode === 'edit' && editingFloorId) {
      const target = floors.find((f) => f.id === editingFloorId);
      await onUpdateFloor(selectedVenue.id, editingFloorId, {
        expected_version: target?.version,
        name: floorName.trim(),
        level_order: order,
        description: floorDescription.trim(),
      });
      setFloorMode('none');
    }
  }

  async function handleEventSubmit(e: FormEvent) {
    e.preventDefault();
    if (!selectedVenue || !eventName.trim()) return;
    await onCreateEvent(selectedVenue.id, {
      name: eventName.trim(),
      floor_id: eventFloorId || null,
      starts_at: eventStartsAt ? Math.floor(new Date(eventStartsAt).getTime() / 1000) : null,
      ends_at: eventEndsAt ? Math.floor(new Date(eventEndsAt).getTime() / 1000) : null,
      description: eventDescription.trim(),
    });
    setEventName('');
    setEventDescription('');
    setShowEventForm(false);
  }

  function allowedTransitions(event: OperationalEvent): Array<Exclude<EventStatus, 'planned'>> {
    const candidates = NEXT_STATUS_BY_CURRENT[event.status] ?? [];
    if (isAdmin) return candidates;
    if (isOperator && event.owner_username === currentUsername) {
      return candidates.filter((next) => next === 'active' || next === 'completed');
    }
    return [];
  }

  return (
    <div className="venue-forms-stack">
      {/* Venue Summary & CRUD */}
      <section className="panel" aria-label="Venue details and lifecycle">
        <div className="panel-heading">
          <div>
            <h3>{selectedVenue ? selectedVenue.name : 'Venue Configuration'}</h3>
            <p>
              {selectedVenue
                ? `${selectedVenue.venue_type} · ${selectedVenue.address || 'No address'} · ${selectedVenue.timezone}`
                : 'Select or register a venue to manage floors, floorplans, and events.'}
            </p>
          </div>
          {isAdmin && (
            <div className="venue-btn-row">
              <button type="button" className="btn btn-primary btn-sm" onClick={openCreateVenue}>
                New venue
              </button>
              {selectedVenue && (
                <>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => setVenueMode(venueMode === 'edit' ? 'none' : 'edit')}
                  >
                    Edit venue
                  </button>
                  <button
                    type="button"
                    className="btn btn-danger btn-sm"
                    disabled={busyKey !== ''}
                    onClick={() => void onDeleteVenue(selectedVenue)}
                  >
                    Delete venue
                  </button>
                </>
              )}
            </div>
          )}
        </div>

        {selectedVenue && (
          <div className="venue-meta-row">
            <span className="venue-pill status-active">{selectedVenue.venue_type}</span>
            <span>Owner: <strong>{selectedVenue.owner_username}</strong></span>
            <span>Version: <strong>v{selectedVenue.version}</strong></span>
          </div>
        )}

        {isAdmin && venueMode !== 'none' && (
          <form className="venue-subform" onSubmit={(e) => void handleVenueSubmit(e)}>
            <h4>{venueMode === 'create' ? 'Create Venue' : 'Edit Venue'}</h4>
            <div className="venue-two-col">
              <label className="field">
                <span>Venue name</span>
                <input
                  type="text"
                  className="form-control"
                  required
                  value={venueName}
                  onChange={(e) => setVenueName(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Venue type</span>
                <select
                  className="form-select"
                  value={venueType}
                  onChange={(e) => setVenueType(e.target.value as VenueType)}
                >
                  {VENUE_TYPES.map((vt) => (
                    <option key={vt} value={vt}>
                      {vt}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Address</span>
                <input
                  type="text"
                  className="form-control"
                  value={venueAddress}
                  onChange={(e) => setVenueAddress(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Timezone</span>
                <input
                  type="text"
                  className="form-control"
                  value={venueTimezone}
                  onChange={(e) => setVenueTimezone(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Owner username (optional)</span>
                <input
                  type="text"
                  className="form-control"
                  placeholder="Defaults to current admin"
                  value={venueOwner}
                  onChange={(e) => setVenueOwner(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Description</span>
                <input
                  type="text"
                  className="form-control"
                  value={venueDescription}
                  onChange={(e) => setVenueDescription(e.target.value)}
                />
              </label>
            </div>
            <div className="venue-btn-row">
              <button type="submit" className="btn btn-primary btn-sm" disabled={busyKey !== ''}>
                Save venue
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setVenueMode('none')}
              >
                Cancel
              </button>
            </div>
          </form>
        )}
      </section>

      {/* Floors List & CRUD */}
      <section className="panel" aria-label="Venue floors">
        <div className="panel-heading">
          <div>
            <h3>Floors ({floors.length})</h3>
            <p>Select a floor to inspect or annotate its floorplan revision.</p>
          </div>
          {isAdmin && selectedVenue && (
            <button type="button" className="btn btn-secondary btn-sm" onClick={openCreateFloor}>
              Add floor
            </button>
          )}
        </div>

        {isAdmin && floorMode !== 'none' && (
          <form className="venue-subform" onSubmit={(e) => void handleFloorSubmit(e)}>
            <h4>{floorMode === 'create' ? 'Add Floor' : 'Edit Floor'}</h4>
            <div className="venue-two-col">
              <label className="field">
                <span>Floor name</span>
                <input
                  type="text"
                  className="form-control"
                  required
                  value={floorName}
                  onChange={(e) => setFloorName(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Level order</span>
                <input
                  type="number"
                  className="form-control"
                  value={floorOrder}
                  onChange={(e) => setFloorOrder(e.target.value)}
                />
              </label>
            </div>
            <label className="field">
              <span>Description</span>
              <input
                type="text"
                className="form-control"
                value={floorDescription}
                onChange={(e) => setFloorDescription(e.target.value)}
              />
            </label>
            <div className="venue-btn-row">
              <button type="submit" className="btn btn-primary btn-sm" disabled={busyKey !== ''}>
                Save floor
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setFloorMode('none')}
              >
                Cancel
              </button>
            </div>
          </form>
        )}

        {floors.length === 0 ? (
          <div className="empty-state">No floors registered for this venue yet.</div>
        ) : (
          <ul className="venue-item-list">
            {floors.map((floor) => {
              const isSelected = floor.id === selectedFloorId;
              return (
                <li
                  key={floor.id}
                  className={`venue-item-row ${isSelected ? 'is-selected' : ''}`}
                >
                  <button
                    type="button"
                    className="venue-item-select"
                    onClick={() => onSelectFloor(floor.id)}
                  >
                    <strong>
                      L{floor.level_order} · {floor.name}
                    </strong>
                    <small>
                      {floor.active_revision_id ? 'Floorplan active' : 'No floorplan uploaded'} · v
                      {floor.version}
                    </small>
                  </button>
                  {isAdmin && (
                    <div className="venue-btn-row">
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => openEditFloor(floor)}
                      >
                        Edit
                      </button>
                      {selectedVenue && (
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          disabled={busyKey !== ''}
                          onClick={() => void onDeleteFloor(selectedVenue.id, floor)}
                        >
                          Delete
                        </button>
                      )}
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </section>

      {/* Operational Events & Lifecycle */}
      <section className="panel" aria-label="Operational events">
        <div className="panel-heading">
          <div>
            <h3>Operational Events ({events.length})</h3>
            <p>Lifecycle: planned → active → completed / cancelled.</p>
          </div>
          {isAdmin && selectedVenue && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => setShowEventForm((v) => !v)}
            >
              {showEventForm ? 'Close form' : 'Schedule event'}
            </button>
          )}
        </div>

        {isAdmin && showEventForm && (
          <form className="venue-subform" onSubmit={(e) => void handleEventSubmit(e)}>
            <h4>Schedule Operational Event</h4>
            <div className="venue-two-col">
              <label className="field">
                <span>Event name</span>
                <input
                  type="text"
                  className="form-control"
                  required
                  value={eventName}
                  onChange={(e) => setEventName(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Scope floor (optional)</span>
                <select
                  className="form-select"
                  value={eventFloorId}
                  onChange={(e) => setEventFloorId(e.target.value)}
                >
                  <option value="">All venue floors</option>
                  {floors.map((f) => (
                    <option key={f.id} value={f.id}>
                      L{f.level_order} · {f.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Starts at</span>
                <input
                  type="datetime-local"
                  className="form-control"
                  value={eventStartsAt}
                  onChange={(e) => setEventStartsAt(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Ends at</span>
                <input
                  type="datetime-local"
                  className="form-control"
                  value={eventEndsAt}
                  onChange={(e) => setEventEndsAt(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Description</span>
                <input
                  type="text"
                  className="form-control"
                  value={eventDescription}
                  onChange={(e) => setEventDescription(e.target.value)}
                />
              </label>
            </div>
            <div className="venue-btn-row">
              <button type="submit" className="btn btn-primary btn-sm" disabled={busyKey !== ''}>
                Create event
              </button>
            </div>
          </form>
        )}

        {events.length === 0 ? (
          <div className="empty-state">No operational events scheduled for this venue.</div>
        ) : (
          <ul className="venue-item-list">
            {events.map((ev) => {
              const transitions = allowedTransitions(ev);
              return (
                <li key={ev.id} className="venue-item-row">
                  <div className="venue-event-copy">
                    <div className="venue-event-title">
                      <strong>{ev.name}</strong>
                      <span className={`venue-pill status-${ev.status}`}>{ev.status}</span>
                    </div>
                    <small>
                      Owner: {ev.owner_username} · {formatEpoch(ev.starts_at)} →{' '}
                      {formatEpoch(ev.ends_at)}
                    </small>
                    {ev.description && <small>{ev.description}</small>}
                  </div>
                  {transitions.length > 0 && selectedVenue && (
                    <div className="venue-btn-row">
                      {transitions.map((targetStatus) => (
                        <button
                          key={targetStatus}
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={busyKey !== ''}
                          onClick={() => void onTransitionEvent(selectedVenue.id, ev, targetStatus)}
                        >
                          Mark {targetStatus}
                        </button>
                      ))}
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </div>
  );
}

export default VenueFormsPanel;
