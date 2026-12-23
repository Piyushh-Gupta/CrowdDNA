import { apiClient, buildUrl } from '../../api/client';
import { requestInterceptor, responseInterceptor } from '../../api/interceptors';
import {
  EMPTY_FLOORPLAN_ANNOTATIONS,
  FOV_DISCLAIMER,
  type EventStatus,
  type Floor,
  type FloorCreatePayload,
  type FloorUpdatePayload,
  type FloorplanAnnotations,
  type FloorplanCameraMarker,
  type FloorplanRevision,
  type FloorplanRevisionCreatePayload,
  type OperationalEvent,
  type OperationalEventCreatePayload,
  type OperationalEventUpdatePayload,
  type Venue,
  type VenueAssignment,
  type VenueAssignmentCreatePayload,
  type VenueCreatePayload,
  type VenueMonitoringSnapshot,
  type VenueUpdatePayload,
} from './types';

function unwrapList<T>(payload: T[] | Record<string, unknown>, key: string): T[] {
  if (Array.isArray(payload)) return payload;
  const candidate = payload?.[key];
  return Array.isArray(candidate) ? (candidate as T[]) : [];
}

async function putJson<T>(path: string, data: unknown, signal?: AbortSignal): Promise<T> {
  const url = buildUrl(path);
  const config = requestInterceptor({
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
    signal,
  });
  const response = await fetch(url, config);
  return responseInterceptor<T>(response);
}

export function normalizeAnnotations(raw?: Partial<FloorplanAnnotations> | null): FloorplanAnnotations {
  const zones = Array.isArray(raw?.zones) ? raw.zones : EMPTY_FLOORPLAN_ANNOTATIONS.zones;
  const markers: FloorplanCameraMarker[] = Array.isArray(raw?.camera_markers)
    ? raw.camera_markers.map((m) => ({
        ...m,
        fov: m.fov
          ? {
              heading_deg: Number(m.fov.heading_deg ?? 0),
              spread_deg: Number(m.fov.spread_deg ?? 60),
              radius_norm: Number(m.fov.radius_norm ?? 0.15),
              disclaimer: FOV_DISCLAIMER,
            }
          : null,
        fov_disclaimer: FOV_DISCLAIMER,
      }))
    : [];
  return {
    zones,
    camera_markers: markers,
    scale_reference: typeof raw?.scale_reference === 'string' ? raw.scale_reference : '',
    fov_disclaimer: raw?.fov_disclaimer ?? FOV_DISCLAIMER,
    portals: Array.isArray(raw?.portals) ? raw.portals : undefined,
    counting_lines: Array.isArray(raw?.counting_lines) ? raw.counting_lines : undefined,
  };
}

export async function listVenues(signal?: AbortSignal): Promise<Venue[]> {
  const res = await apiClient.get<Venue[] | { venues: Venue[] }>('/api/venues', signal);
  return unwrapList<Venue>(res, 'venues');
}

export function createVenue(payload: VenueCreatePayload, signal?: AbortSignal): Promise<Venue> {
  return apiClient.post<Venue>('/api/venues', payload, undefined, signal);
}

export function updateVenue(
  venueId: string,
  payload: VenueUpdatePayload,
  signal?: AbortSignal,
): Promise<Venue> {
  return apiClient.patch<Venue>(`/api/venues/${encodeURIComponent(venueId)}`, payload, signal);
}

export function deleteVenue(venueId: string, signal?: AbortSignal): Promise<void> {
  return apiClient.delete<void>(`/api/venues/${encodeURIComponent(venueId)}`, signal);
}

export async function listFloors(venueId: string, signal?: AbortSignal): Promise<Floor[]> {
  const res = await apiClient.get<Floor[] | { floors: Floor[] }>(
    `/api/venues/${encodeURIComponent(venueId)}/floors`,
    signal,
  );
  return unwrapList<Floor>(res, 'floors');
}

export function createFloor(
  venueId: string,
  payload: FloorCreatePayload,
  signal?: AbortSignal,
): Promise<Floor> {
  return apiClient.post<Floor>(
    `/api/venues/${encodeURIComponent(venueId)}/floors`,
    payload,
    undefined,
    signal,
  );
}

export function updateFloor(
  venueId: string,
  floorId: string,
  payload: FloorUpdatePayload,
  signal?: AbortSignal,
): Promise<Floor> {
  return apiClient.patch<Floor>(
    `/api/venues/${encodeURIComponent(venueId)}/floors/${encodeURIComponent(floorId)}`,
    payload,
    signal,
  );
}

export function deleteFloor(venueId: string, floorId: string, signal?: AbortSignal): Promise<void> {
  return apiClient.delete<void>(
    `/api/venues/${encodeURIComponent(venueId)}/floors/${encodeURIComponent(floorId)}`,
    signal,
  );
}

export async function uploadFloorplanImage(
  venueId: string,
  floorId: string,
  file: File,
  note?: string,
  expectedRevisionId?: string | null,
  signal?: AbortSignal,
): Promise<FloorplanRevision> {
  const formData = new FormData();
  formData.append('file', file);
  if (note?.trim()) {
    formData.append('note', note.trim());
  }
  if (expectedRevisionId) {
    formData.append('expected_revision_id', expectedRevisionId);
  }
  const url = buildUrl(
    `/api/venues/${encodeURIComponent(venueId)}/floors/${encodeURIComponent(floorId)}/floorplan`,
  );
  const config = requestInterceptor({
    method: 'POST',
    body: formData,
    signal,
  });
  const response = await fetch(url, config);
  return responseInterceptor<FloorplanRevision>(response);
}

export async function listFloorplanRevisions(
  venueId: string,
  floorId: string,
  signal?: AbortSignal,
): Promise<FloorplanRevision[]> {
  const res = await apiClient.get<FloorplanRevision[] | { revisions: FloorplanRevision[] }>(
    `/api/venues/${encodeURIComponent(venueId)}/floors/${encodeURIComponent(floorId)}/floorplan/revisions`,
    signal,
  );
  return unwrapList<FloorplanRevision>(res, 'revisions').map((rev) => ({
    ...rev,
    annotations: normalizeAnnotations(rev.annotations),
  }));
}

export function saveFloorplanRevision(
  venueId: string,
  floorId: string,
  payload: FloorplanRevisionCreatePayload,
  signal?: AbortSignal,
): Promise<FloorplanRevision> {
  const sanitizedPayload: FloorplanRevisionCreatePayload = {
    expected_revision_id: payload.expected_revision_id,
    zones: payload.zones,
    camera_markers: payload.camera_markers.map((marker) => ({
      camera_id: marker.camera_id,
      x: marker.x,
      y: marker.y,
      label: marker.label,
      fov: marker.fov
        ? {
            heading_deg: marker.fov.heading_deg,
            spread_deg: marker.fov.spread_deg,
            radius_norm: marker.fov.radius_norm,
            disclaimer: FOV_DISCLAIMER,
          }
        : null,
      fov_disclaimer: FOV_DISCLAIMER,
    })),
    counting_lines: (payload.counting_lines ?? []).map((line) => ({
      id: line.id,
      label: line.label,
      x1: line.x1,
      y1: line.y1,
      x2: line.x2,
      y2: line.y2,
      direction_deg: Number(line.direction_deg ?? 0),
    })),
    scale_reference: payload.scale_reference,
    note: payload.note,
  };
  return putJson<FloorplanRevision>(
    `/api/venues/${encodeURIComponent(venueId)}/floors/${encodeURIComponent(floorId)}/floorplan/annotations`,
    sanitizedPayload,
    signal,
  );
}

export async function listOperationalEvents(
  venueId: string,
  filters?: { status?: EventStatus | ''; floor_id?: string },
  signal?: AbortSignal,
): Promise<OperationalEvent[]> {
  const params = new URLSearchParams();
  if (filters?.status) params.set('status', filters.status);
  if (filters?.floor_id) params.set('floor_id', filters.floor_id);
  const qs = params.toString();
  const res = await apiClient.get<OperationalEvent[] | { events: OperationalEvent[] }>(
    qs
      ? `/api/venues/${encodeURIComponent(venueId)}/events?${qs}`
      : `/api/venues/${encodeURIComponent(venueId)}/events`,
    signal,
  );
  return unwrapList<OperationalEvent>(res, 'events');
}

export function createOperationalEvent(
  venueId: string,
  payload: OperationalEventCreatePayload,
  signal?: AbortSignal,
): Promise<OperationalEvent> {
  return apiClient.post<OperationalEvent>(
    `/api/venues/${encodeURIComponent(venueId)}/events`,
    payload,
    undefined,
    signal,
  );
}

export function updateOperationalEvent(
  venueId: string,
  eventId: string,
  payload: OperationalEventUpdatePayload,
  signal?: AbortSignal,
): Promise<OperationalEvent> {
  return apiClient.patch<OperationalEvent>(
    `/api/venues/${encodeURIComponent(venueId)}/events/${encodeURIComponent(eventId)}`,
    payload,
    signal,
  );
}

export function transitionOperationalEvent(
  venueId: string,
  eventId: string,
  status: Exclude<EventStatus, 'planned'>,
  expectedVersion?: number,
  signal?: AbortSignal,
): Promise<OperationalEvent> {
  return apiClient.post<OperationalEvent>(
    `/api/venues/${encodeURIComponent(venueId)}/events/${encodeURIComponent(eventId)}/transition`,
    expectedVersion !== undefined ? { status, expected_version: expectedVersion } : { status },
    undefined,
    signal,
  );
}

export function bindEventSession(
  venueId: string,
  eventId: string,
  sessionId: string,
  cameraId?: string | null,
  signal?: AbortSignal,
): Promise<OperationalEvent> {
  return apiClient.post<OperationalEvent>(
    `/api/venues/${encodeURIComponent(venueId)}/events/${encodeURIComponent(eventId)}/sessions`,
    cameraId ? { session_id: sessionId, camera_id: cameraId } : { session_id: sessionId },
    undefined,
    signal,
  );
}

export function unbindEventSession(
  venueId: string,
  eventId: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<void> {
  return apiClient.delete<void>(
    `/api/venues/${encodeURIComponent(venueId)}/events/${encodeURIComponent(eventId)}/sessions/${encodeURIComponent(sessionId)}`,
    signal,
  );
}

export async function listVenueAssignments(
  venueId: string,
  filters?: { floor_id?: string; include_historical?: boolean },
  signal?: AbortSignal,
): Promise<VenueAssignment[]> {
  const params = new URLSearchParams();
  if (filters?.floor_id) params.set('floor_id', filters.floor_id);
  if (filters?.include_historical) params.set('include_historical', 'true');
  const qs = params.toString();
  const res = await apiClient.get<VenueAssignment[] | { assignments: VenueAssignment[] }>(
    qs
      ? `/api/venues/${encodeURIComponent(venueId)}/cameras?${qs}`
      : `/api/venues/${encodeURIComponent(venueId)}/cameras`,
    signal,
  );
  return unwrapList<VenueAssignment>(res, 'assignments');
}

export function assignCameraToFloor(
  venueId: string,
  floorId: string,
  payload: VenueAssignmentCreatePayload,
  signal?: AbortSignal,
): Promise<VenueAssignment> {
  return apiClient.post<VenueAssignment>(
    `/api/venues/${encodeURIComponent(venueId)}/floors/${encodeURIComponent(floorId)}/cameras`,
    payload,
    undefined,
    signal,
  );
}

export function unassignCameraFromFloor(
  venueId: string,
  floorId: string,
  targetId: string,
  signal?: AbortSignal,
): Promise<VenueAssignment> {
  return apiClient.delete<VenueAssignment>(
    `/api/venues/${encodeURIComponent(venueId)}/floors/${encodeURIComponent(floorId)}/cameras/${encodeURIComponent(targetId)}`,
    signal,
  );
}

export function getVenueMonitoring(
  venueId: string,
  filters?: { floor_id?: string; event_id?: string },
  signal?: AbortSignal,
): Promise<VenueMonitoringSnapshot> {
  const params = new URLSearchParams();
  if (filters?.floor_id) params.set('floor_id', filters.floor_id);
  if (filters?.event_id) params.set('event_id', filters.event_id);
  const qs = params.toString();
  return apiClient.get<VenueMonitoringSnapshot>(
    qs
      ? `/api/venues/${encodeURIComponent(venueId)}/monitoring?${qs}`
      : `/api/venues/${encodeURIComponent(venueId)}/monitoring`,
    signal,
  );
}
