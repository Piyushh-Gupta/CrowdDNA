export type AlertRuleScope = 'camera' | 'venue' | 'floor' | 'event' | 'global';
export type AlertMetricKind =
  | 'estimated_count'
  | 'active_tracks'
  | 'zone_occupancy'
  | 'experimental_indicator'
  | 'predictive_anomaly'
  | 'queue_occupancy';
export type AlertOperator = 'gt' | 'gte' | 'lt' | 'lte' | 'state_in';
export type AlertSeverity = 'info' | 'warning' | 'critical';
export type IncidentLifecycleStatus =
  | 'open'
  | 'acknowledged'
  | 'investigating'
  | 'resolved'
  | 'dismissed';
export type EvidenceClassification =
  | 'validated_measurement_rule'
  | 'experimental_indicator'
  | 'correlated_temporal_evidence'
  | 'operator_confirmed_incident';

export interface AlertRule {
  id: string;
  version: number;
  name: string;
  description: string;
  enabled: boolean;
  scope_kind: AlertRuleScope;
  camera_id: string | null;
  venue_id: string | null;
  floor_id: string | null;
  event_id: string | null;
  zone_id: string | null;
  queue_id?: string | null;
  zone_name: string;
  metric_kind: AlertMetricKind;
  operator: AlertOperator;
  threshold_value: number | null;
  threshold_states: string[];
  indicator_id: string | null;
  severity: AlertSeverity;
  persistence_s: number;
  hysteresis_delta: number;
  cooldown_s: number;
  dedup_window_s: number;
  requires_calibration: boolean;
  experimental_notice: string | null;
  owner_username: string;
  created_by: string;
  updated_by: string;
  created_at: number;
  updated_at: number;
}

export interface AlertRuleCreatePayload {
  name: string;
  description?: string;
  enabled?: boolean;
  scope_kind: AlertRuleScope;
  camera_id?: string | null;
  venue_id?: string | null;
  floor_id?: string | null;
  event_id?: string | null;
  zone_id?: string | null;
  queue_id?: string | null;
  zone_name?: string;
  metric_kind: AlertMetricKind;
  operator: AlertOperator;
  threshold_value?: number | null;
  threshold_states?: string[];
  indicator_id?: string | null;
  severity: AlertSeverity;
  persistence_s?: number;
  hysteresis_delta?: number;
  cooldown_s?: number;
  dedup_window_s?: number;
  requires_calibration?: boolean;
}

export interface IncidentDrilldown {
  monitoring_url: string | null;
  analytics_url: string | null;
  report_url: string | null;
  wall_url: string | null;
  venue_url: string | null;
  ops_evidence_url: string | null;
}

export interface IncidentAuditEntry {
  id: number;
  action: string;
  actor: string;
  from_status: string | null;
  to_status: string | null;
  note: string;
  metadata: Record<string, unknown>;
  recorded_at: number;
}

export interface AlertIncident {
  id: string;
  source_kind: string;
  ops_kind: string | null;
  ops_artifact: string | null;
  ops_incident_id: string | null;
  ops_run_id: string | null;
  rule_id: string | null;
  rule_version: number | null;
  correlated_group_id: string | null;
  dedup_key: string | null;
  occurrence_count: number;
  evidence_classification: EvidenceClassification;
  status: IncidentLifecycleStatus;
  severity: AlertSeverity;
  title: string;
  summary: string;
  resolution_reason: string;
  owner_username: string;
  assigned_to: string | null;
  camera_id: string | null;
  camera_name: string | null;
  session_id: string | null;
  job_id: string | null;
  venue_id: string | null;
  venue_name: string | null;
  floor_id: string | null;
  event_id: string | null;
  zone_id: string | null;
  zone_name: string | null;
  geometry_revision: number | null;
  frame_index: number | null;
  timestamp_s: number | null;
  captured_at: number | null;
  calibrated: boolean | null;
  metric_kind: string | null;
  metric_value: number | null;
  observed_state: string | null;
  evidence_details: Record<string, unknown>;
  acknowledged_at: number | null;
  resolved_at: number | null;
  first_response_s: number | null;
  resolution_s: number | null;
  created_by: string;
  updated_by: string;
  created_at: number;
  updated_at: number;
  last_seen_at: number;
  experimental_notice: string | null;
  drilldown: IncidentDrilldown;
  audit_trail?: IncidentAuditEntry[];
}

export interface IncidentListResponse {
  total: number;
  limit: number;
  offset: number;
  disclosures: string[];
  items: AlertIncident[];
}

export interface AlertAnalyticsSummary {
  total_incidents: number;
  open_count: number;
  acknowledged_count: number;
  investigating_count: number;
  resolved_count: number;
  dismissed_count: number;
  by_severity: Record<string, number>;
  by_classification: Record<string, number>;
  response_sample_count: number;
  resolved_sample_count: number;
  mean_ack_s: number | null;
  median_ack_s: number | null;
  p95_ack_s: number | null;
  mean_resolve_s: number | null;
  median_resolve_s: number | null;
  disclosures: string[];
}

export interface NotificationItem {
  id: string;
  incident_id: string;
  severity: AlertSeverity;
  evidence_classification: EvidenceClassification;
  title: string;
  summary: string;
  read: boolean;
  created_at: number;
  read_at: number | null;
  incident_status: IncidentLifecycleStatus;
  camera_id: string | null;
  venue_id: string | null;
  experimental_notice: string | null;
}

export interface NotificationsResponse {
  unread_count: number;
  items: NotificationItem[];
}

export interface NotificationPreferences {
  username?: string;
  min_severity: AlertSeverity;
  enabled_classifications: EvidenceClassification[];
  include_experimental: boolean;
  muted_camera_ids: string[];
  muted_venue_ids: string[];
  quiet_hours_enabled: boolean;
  desktop_badge_enabled: boolean;
  updated_at?: number | null;
}
