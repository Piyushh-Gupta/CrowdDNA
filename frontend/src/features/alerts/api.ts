import { apiClient, buildUrl } from '../../api/client';
import { requestInterceptor, responseInterceptor } from '../../api/interceptors';
import type {
  AlertAnalyticsSummary,
  AlertIncident,
  AlertRule,
  AlertRuleCreatePayload,
  IncidentLifecycleStatus,
  IncidentListResponse,
  NotificationPreferences,
  NotificationsResponse,
} from './types';

function qs(params: Record<string, string | number | boolean | null | undefined>): string {
  const search = new URLSearchParams();
  for (const [key, val] of Object.entries(params)) {
    if (val === undefined || val === null || val === '') continue;
    search.set(key, String(val));
  }
  const encoded = search.toString();
  return encoded ? `?${encoded}` : '';
}

export function listAlertRules(
  filters: { camera_id?: string; venue_id?: string; enabled?: boolean } = {},
  signal?: AbortSignal,
): Promise<AlertRule[]> {
  return apiClient.get<AlertRule[]>(`/api/alerts/rules${qs(filters)}`, signal);
}

export function createAlertRule(payload: AlertRuleCreatePayload): Promise<AlertRule> {
  return apiClient.post<AlertRule>('/api/alerts/rules', payload);
}

export function updateAlertRule(
  ruleId: string,
  payload: Record<string, unknown>,
): Promise<AlertRule> {
  return apiClient.patch<AlertRule>(`/api/alerts/rules/${encodeURIComponent(ruleId)}`, payload);
}

export function deleteAlertRule(ruleId: string): Promise<void> {
  return apiClient.delete(`/api/alerts/rules/${encodeURIComponent(ruleId)}`);
}

export interface IncidentFilters {
  status?: string;
  severity?: string;
  classification?: string;
  camera_id?: string;
  venue_id?: string;
  session_id?: string;
  search?: string;
  sort?: 'newest' | 'oldest' | 'severity' | 'occurrences';
  limit?: number;
  offset?: number;
}

export function listIncidents(
  filters: IncidentFilters = {},
  signal?: AbortSignal,
): Promise<IncidentListResponse> {
  return apiClient.get<IncidentListResponse>(
    `/api/alerts/incidents${qs({
      status: filters.status,
      severity: filters.severity,
      classification: filters.classification,
      camera_id: filters.camera_id,
      venue_id: filters.venue_id,
      session_id: filters.session_id,
      search: filters.search,
      sort: filters.sort ?? 'newest',
      limit: filters.limit ?? 100,
      offset: filters.offset ?? 0,
    })}`,
    signal,
  );
}

export function getIncident(incidentId: string, signal?: AbortSignal): Promise<AlertIncident> {
  return apiClient.get<AlertIncident>(
    `/api/alerts/incidents/${encodeURIComponent(incidentId)}`,
    signal,
  );
}

export function createManualIncident(payload: {
  title: string;
  description?: string;
  severity: 'info' | 'warning' | 'critical';
  camera_id?: string | null;
  venue_id?: string | null;
  note?: string;
}): Promise<AlertIncident> {
  return apiClient.post<AlertIncident>('/api/alerts/incidents', payload);
}

export function promoteCorrelatedGroup(payload: {
  correlated_group_id: string;
  title: string;
  severity: 'info' | 'warning' | 'critical';
  camera_ids?: string[];
  venue_id?: string | null;
  summary?: string;
  note?: string;
}): Promise<AlertIncident> {
  return apiClient.post<AlertIncident>('/api/alerts/incidents/promote-correlation', payload);
}

export function transitionIncident(
  incidentId: string,
  payload: {
    target_status: IncidentLifecycleStatus;
    resolution_reason?: string;
    note?: string;
  },
): Promise<AlertIncident> {
  return apiClient.post<AlertIncident>(
    `/api/alerts/incidents/${encodeURIComponent(incidentId)}/transition`,
    payload,
  );
}

export function assignIncident(
  incidentId: string,
  payload: { assigned_to: string | null; note?: string },
): Promise<AlertIncident> {
  return apiClient.post<AlertIncident>(
    `/api/alerts/incidents/${encodeURIComponent(incidentId)}/assign`,
    payload,
  );
}

export function addIncidentNote(incidentId: string, note: string): Promise<AlertIncident> {
  return apiClient.post<AlertIncident>(
    `/api/alerts/incidents/${encodeURIComponent(incidentId)}/notes`,
    { note },
  );
}

export function getIncidentAnalytics(
  filters: { camera_id?: string; venue_id?: string } = {},
  signal?: AbortSignal,
): Promise<AlertAnalyticsSummary> {
  return apiClient.get<AlertAnalyticsSummary>(`/api/alerts/incidents/analytics${qs(filters)}`, signal);
}

export function exportIncidentsUrl(
  format: 'csv' | 'json',
  filters: IncidentFilters = {},
): string {
  return buildUrl(
    `/api/alerts/incidents/export${qs({
      format,
      status: filters.status,
      severity: filters.severity,
      classification: filters.classification,
      camera_id: filters.camera_id,
      venue_id: filters.venue_id,
      search: filters.search,
    })}`,
  );
}

export function listNotifications(
  unreadOnly = false,
  signal?: AbortSignal,
): Promise<NotificationsResponse> {
  return apiClient.get<NotificationsResponse>(
    `/api/alerts/notifications${qs({ unread_only: unreadOnly ? true : undefined, limit: 40 })}`,
    signal,
  );
}

export function markNotificationRead(notificationId: string): Promise<{ marked_read: number }> {
  return apiClient.post<{ marked_read: number }>(
    `/api/alerts/notifications/${encodeURIComponent(notificationId)}/read`,
  );
}

export function markAllNotificationsRead(): Promise<{ marked_read: number }> {
  return apiClient.post<{ marked_read: number }>('/api/alerts/notifications/read-all');
}

export function getNotificationPreferences(signal?: AbortSignal): Promise<NotificationPreferences> {
  return apiClient.get<NotificationPreferences>('/api/alerts/preferences', signal);
}

export async function updateNotificationPreferences(
  payload: NotificationPreferences,
): Promise<NotificationPreferences> {
  const url = buildUrl('/api/alerts/preferences');
  const cleanBody = {
    min_severity: payload.min_severity,
    enabled_classifications: payload.enabled_classifications,
    include_experimental: payload.include_experimental,
    muted_camera_ids: payload.muted_camera_ids,
    muted_venue_ids: payload.muted_venue_ids,
    quiet_hours_enabled: payload.quiet_hours_enabled,
    desktop_badge_enabled: payload.desktop_badge_enabled,
  };
  const config = requestInterceptor({
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(cleanBody),
  });
  const res = await fetch(url, config);
  return responseInterceptor<NotificationPreferences>(res);
}
