import type { ManagedCamera } from '../cameras/api';

export const FOV_DISCLAIMER =
  'Manual visual operator reference — not measured spatial coverage' as const;

export const VENUE_MONITORING_NOTICE =
  'Per-camera observations remain isolated in each camera\'s calibration frame; occupancy is never summed across cameras and floorplan overlays do not measure physical spatial overlap.';

export type VenueType =
  | 'stadium'
  | 'transit_station'
  | 'airport'
  | 'mall'
  | 'plaza'
  | 'campus'
  | 'event_hall'
  | 'corridor'
  | 'other';

export type EventStatus = 'planned' | 'active' | 'completed' | 'cancelled';

export type FloorplanZoneKind =
  | 'entry'
  | 'exit'
  | 'concourse'
  | 'queue'
  | 'restricted'
  | 'staging'
  | 'corridor'
  | 'other';

export type FloorplanPortalKind = 'entrance' | 'exit' | 'emergency_exit';

export type CalibrationStatus = 'calibrated_ground_plane' | 'uncalibrated_image_space';

export interface Venue {
  id: string;
  version: number;
  name: string;
  venue_type: VenueType;
  address: string;
  timezone: string;
  description: string;
  tags: string[];
  owner_username: string;
  created_by: string;
  updated_by: string;
  created_at: number;
  updated_at: number;
}

export interface VenueCreatePayload {
  name: string;
  venue_type?: VenueType;
  address?: string;
  timezone?: string;
  description?: string;
  tags?: string[];
  owner_username?: string;
}

export interface VenueUpdatePayload extends Partial<VenueCreatePayload> {
  expected_version?: number;
}

export interface Floor {
  id: string;
  venue_id: string;
  version: number;
  name: string;
  level_order: number;
  description: string;
  active_revision_id: string | null;
  created_by: string;
  updated_by: string;
  created_at: number;
  updated_at: number;
}

export interface FloorCreatePayload {
  name: string;
  level_order: number;
  description?: string;
}

export interface FloorUpdatePayload extends Partial<FloorCreatePayload> {
  expected_version?: number;
}

export type NormalizedTuplePoint = [number, number];

export interface FloorplanFovCone {
  heading_deg: number;
  spread_deg: number;
  radius_norm: number;
  disclaimer: typeof FOV_DISCLAIMER;
}

export interface FloorplanCameraMarker {
  camera_id: string;
  x: number;
  y: number;
  label: string;
  fov: FloorplanFovCone | null;
  fov_disclaimer?: string;
  camera_deleted?: boolean;
}

export interface FloorplanZonePolygon {
  id: string;
  name: string;
  kind: FloorplanZoneKind;
  points: NormalizedTuplePoint[];
  capacity: number;
  restricted: boolean;
  color: string;
  notes: string;
}

export interface FloorplanPortal {
  id: string;
  label: string;
  kind: FloorplanPortalKind;
  x: number;
  y: number;
  notes?: string;
}

export interface FloorplanCountingLine {
  id: string;
  label: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  direction_deg?: number;
}

export interface FloorplanAnnotations {
  zones: FloorplanZonePolygon[];
  camera_markers: FloorplanCameraMarker[];
  scale_reference: string;
  fov_disclaimer?: string;
  portals?: FloorplanPortal[];
  counting_lines?: FloorplanCountingLine[];
}

export const EMPTY_FLOORPLAN_ANNOTATIONS: FloorplanAnnotations = {
  zones: [],
  camera_markers: [],
  scale_reference: '',
  fov_disclaimer: FOV_DISCLAIMER,
};

export interface FloorplanImageMeta {
  id: string;
  media_type: string;
  width_px: number;
  height_px: number;
  byte_size: number;
  sha256: string;
  original_filename: string | null;
  uploaded_by: string;
  uploaded_at: number;
  image_url: string;
}

export interface FloorplanRevision {
  id: string;
  floor_id: string;
  revision_number: number;
  image_id: string | null;
  image: FloorplanImageMeta | null;
  annotations: FloorplanAnnotations;
  parent_revision_id: string | null;
  change_kind: string;
  note: string;
  created_by: string;
  created_at: number;
  fov_disclaimer?: string;
}

export interface FloorplanRevisionCreatePayload {
  expected_revision_id: string | null;
  zones: FloorplanZonePolygon[];
  camera_markers: FloorplanCameraMarker[];
  counting_lines?: FloorplanCountingLine[];
  scale_reference: string;
  note: string;
}

export interface BoundEventSession {
  session_id: string;
  venue_id: string;
  floor_id: string | null;
  camera_id: string | null;
  bound_by: string;
  bound_at: number;
  state?: string;
}

export interface OperationalEvent {
  id: string;
  venue_id: string;
  floor_id: string | null;
  version: number;
  name: string;
  description: string;
  status: EventStatus;
  starts_at: number | null;
  ends_at: number | null;
  activated_at: number | null;
  completed_at: number | null;
  expected_attendance: number | null;
  owner_username: string;
  created_by: string;
  updated_by: string;
  created_at: number;
  updated_at: number;
  bound_sessions?: BoundEventSession[];
}

export interface OperationalEventCreatePayload {
  name: string;
  floor_id?: string | null;
  description?: string;
  starts_at?: number | null;
  ends_at?: number | null;
  expected_attendance?: number | null;
}

export interface OperationalEventUpdatePayload extends Partial<OperationalEventCreatePayload> {
  expected_version?: number;
}

export interface VenueAssignment {
  id: string;
  venue_id: string;
  floor_id: string;
  camera_id: string;
  camera_name: string;
  camera_name_snapshot: string;
  camera_deleted: boolean;
  source_id: string | null;
  source_kind: string | null;
  camera_enabled: boolean;
  camera_owner: string | null;
  last_session_id: string | null;
  event_id: string | null;
  label: string;
  notes: string;
  active: boolean;
  assigned_by: string;
  assigned_at: number;
  unassigned_by: string | null;
  unassigned_at: number | null;
}

export interface VenueAssignmentCreatePayload {
  camera_id: string;
  event_id?: string | null;
  label?: string;
  notes?: string;
}

export interface VenueMonitoringCalibration {
  calibrated: boolean;
  frame: 'per_camera_ground_plane' | 'uncalibrated_image_pixels' | 'camera_deleted';
  ground_control: {
    image_points: [number, number][];
    world_points_m: [number, number][];
  } | null;
}

export interface VenueMonitoringObservation {
  estimated_count?: number | null;
  fresh?: boolean;
  age_ms?: number | null;
  captured_at?: number | null;
  density_mode?: string | null;
}

export interface VenueMonitoringCameraEntry {
  assignment_id: string;
  floor_id: string;
  event_id: string | null;
  camera_id: string;
  camera_name: string;
  camera_deleted: boolean;
  label: string;
  camera: ManagedCamera | null;
  calibration: VenueMonitoringCalibration;
  latest_observation: VenueMonitoringObservation | null;
}

export interface VenueMonitoringSummary {
  total_floors: number;
  assigned_cameras: number;
  deleted_cameras: number;
  calibrated_cameras: number;
  uncalibrated_cameras: number;
  active_monitoring_cameras: number;
  active_events: number;
}

export interface VenueMonitoringSnapshot {
  venue: Venue;
  notice: string;
  fov_disclaimer: string;
  aggregation_policy: string;
  summation_prohibited: boolean;
  floors: Floor[];
  events: OperationalEvent[];
  active_events: OperationalEvent[];
  cameras: VenueMonitoringCameraEntry[];
  summary: VenueMonitoringSummary;
}
