export type OverallHealthStatus = 'healthy' | 'degraded' | 'critical';
export type DatabaseHealthStatus = 'healthy' | 'degraded' | 'unavailable';
export type DependencyStatus = 'available' | 'unavailable';
export type AccountRole = 'admin' | 'operator' | 'viewer';
export type AdminActionName =
  | 'prune_expired_sessions'
  | 'cancel_offline_job'
  | 'stop_camera_session'
  | 'db_checkpoint';

export interface AdminRetentionCandidate {
  kind: string;
  id: string;
  modified_at: number;
}

export interface AdminApplicationOverview {
  api_version: string;
  engine_version: string;
  uptime_s: number | null;
  started_at: number | null;
  requests: number;
  request_errors: number;
  mean_response_ms: number | null;
  active_ws_connections: number;
  selected_device: string;
}

export interface AdminDatabaseOverview {
  status: DatabaseHealthStatus;
  integrity?: string | null;
  quick_check?: string | null;
  latency_ms: number | null;
  size_bytes?: number | null;
  file_size_bytes?: number | null;
  schema_versions: Record<string, number>;
  counts: {
    users: number;
    active_sessions: number;
    cameras: number;
    incidents: number;
    audit_entries: number;
  };
}

export interface AdminStorageOverview {
  used_bytes: number | null;
  quota_bytes: number;
  available_bytes: number | null;
  minimum_free_bytes: number;
  disk_total_bytes: number | null;
  disk_free_bytes: number | null;
  utilization_pct: number | null;
  jobs_dir_accessible: boolean;
  live_dir_accessible: boolean;
  floorplan_dir_accessible: boolean;
  retention_candidates: AdminRetentionCandidate[];
}

export interface AdminResourcesOverview {
  resource_scope: string;
  system_cpu_pct: number | null;
  process_rss_mib: number | null;
  ram_total_mib: number | null;
  ram_available_mib: number | null;
  gpu_name: string | null;
  process_vram_allocated_mib: number | null;
  process_vram_reserved_mib: number | null;
  gpu_utilization_pct: number | null;
  cuda_available: boolean;
}

export interface AdminDependencyStatus {
  name: string;
  status: DependencyStatus;
  version: string | null;
  detail: string;
}

export interface AdminModelCheckpoint {
  id: string;
  name: string;
  path: string;
  available: boolean;
  size_mb: number | null;
  role: string;
}

export interface AdminActiveOfflineJob {
  job_id: string;
  status: string;
  source_filename: string | null;
  progress_pct: number | null;
  created_at: number | string | null;
}

export interface AdminWorkersOverview {
  offline_jobs: {
    status: string;
    worker_alive: boolean;
    pending: number;
    processing: number;
    completed: number;
    failed: number;
    cancelled: number;
    capacity: number;
    active_jobs: AdminActiveOfflineJob[];
  };
  live_inference: {
    status: string;
    active_sessions: number;
    max_live: number;
    experimental_ceiling: number;
    scheduler_queued: number;
    scheduler_turns: number;
    rejected_live: number;
    rejected_offline: number;
    last_rejection_reason: string | null;
  };
  recordings: {
    status: string;
    active_recordings: number;
    completed_recordings: number;
    total_dropped_frames: number;
    quota_exhausted_warnings: number;
  };
  simulation: {
    status: string;
    worker_available: boolean;
    solver_installed: boolean;
    active_run_id: string | null;
    queued: number;
    running: number;
    completed: number;
    failed: number;
  };
}

export interface AdminCameraHealth {
  id: string;
  display_name: string;
  owner_username: string;
  enabled: boolean;
  state: string;
  source_kind: string;
  source_id: string;
  enrolled_source_present: boolean;
  fresh: boolean;
  age_ms: number | null;
  source_fps: number | null;
  analyzed_fps: number | null;
  dropped_frames: number | null;
  recording_enabled: boolean;
  last_observed_at: number | null;
  last_error: string | null;
}

export interface AdminActionableError {
  category: string;
  severity: 'warning' | 'critical';
  source_id: string;
  message: string;
  timestamp: number | null;
  action_hint: string;
}

export interface AdminOverviewResponse {
  checked_at: number;
  overall_status: OverallHealthStatus;
  degraded_reasons: string[];
  application: AdminApplicationOverview;
  database: AdminDatabaseOverview;
  storage: AdminStorageOverview;
  resources: AdminResourcesOverview;
  dependencies: AdminDependencyStatus[];
  models: AdminModelCheckpoint[];
  deployed_model_loaded: boolean;
  workers: AdminWorkersOverview;
  cameras: AdminCameraHealth[];
  errors: AdminActionableError[];
}

export interface AdminAccountSummaryItem {
  username: string;
  role: AccountRole;
  active_sessions: number;
  last_session_expires_at: number | null;
  owned_artifacts: number;
}

export interface AdminAccountsResponse {
  accounts: AdminAccountSummaryItem[];
  summary: {
    total: number;
    admin: number;
    operator: number;
    viewer: number;
    active_sessions: number;
  };
}

export interface CreateAdminAccountPayload {
  username: string;
  role: AccountRole;
  password: string;
}

export interface UpdateAccountRoleResponse {
  username: string;
  role: AccountRole;
  sessions_revoked: number;
}

export interface AdminAuditLogItem {
  id: number | string;
  recorded_at: number;
  actor: string | null;
  event: string;
  target: string | null;
}

export interface AdminAuditLogsResponse {
  items: AdminAuditLogItem[];
  total: number;
  limit: number;
  offset: number;
  has_more: boolean;
}

export interface AdminAuditLogsQuery {
  search?: string;
  event?: string;
  actor?: string;
  limit?: number;
  offset?: number;
}

export interface AdminActionResponse {
  action: AdminActionName | string;
  status: string;
  detail: string;
  affected_count: number;
}
