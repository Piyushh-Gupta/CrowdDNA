import { apiClient } from '../../api/client';
import type {
  AccountRole,
  AdminAccountsResponse,
  AdminActionName,
  AdminActionResponse,
  AdminAuditLogsQuery,
  AdminAuditLogsResponse,
  AdminOverviewResponse,
  CreateAdminAccountPayload,
  UpdateAccountRoleResponse,
} from './types';

export function getAdminOverview(signal?: AbortSignal): Promise<AdminOverviewResponse> {
  return apiClient.get<AdminOverviewResponse>('/api/admin/overview', signal);
}

export function listAdminAccounts(signal?: AbortSignal): Promise<AdminAccountsResponse> {
  return apiClient.get<AdminAccountsResponse>('/api/admin/accounts', signal);
}

export function createAdminAccount(
  payload: CreateAdminAccountPayload,
  signal?: AbortSignal,
): Promise<void> {
  return apiClient.post<void>('/api/admin/accounts', payload, undefined, signal);
}

export function updateAdminAccountRole(
  username: string,
  role: AccountRole,
  signal?: AbortSignal,
): Promise<UpdateAccountRoleResponse> {
  return apiClient.patch<UpdateAccountRoleResponse>(
    `/api/admin/accounts/${encodeURIComponent(username)}/role`,
    { role },
    signal,
  );
}

export function revokeAdminAccountSessions(username: string, signal?: AbortSignal): Promise<void> {
  return apiClient.delete<void>(`/api/admin/accounts/${encodeURIComponent(username)}/sessions`, signal);
}

export function listAdminAuditLogs(
  query: AdminAuditLogsQuery = {},
  signal?: AbortSignal,
): Promise<AdminAuditLogsResponse> {
  const params = new URLSearchParams({
    search: query.search ?? '',
    event: query.event ?? '',
    actor: query.actor ?? '',
    limit: String(query.limit ?? 25),
    offset: String(query.offset ?? 0),
  });
  return apiClient.get<AdminAuditLogsResponse>(`/api/admin/audit-logs?${params.toString()}`, signal);
}

export function runAdminAction(
  action: AdminActionName,
  targetId?: string,
  signal?: AbortSignal,
): Promise<AdminActionResponse> {
  const payload = targetId ? { target_id: targetId } : {};
  return apiClient.post<AdminActionResponse>(
    `/api/admin/actions/${encodeURIComponent(action)}`,
    payload,
    undefined,
    signal,
  );
}
