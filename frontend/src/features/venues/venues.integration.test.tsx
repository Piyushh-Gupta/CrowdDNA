import '@testing-library/jest-dom/vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient, ApiError } from '../../api/client';
import { setCsrf } from '../../api/interceptors';
import type { CameraListResponse, ManagedCamera } from '../cameras/api';
import { AuthProvider, type Account } from '../../providers/AuthProvider';
import { ThemeProvider } from '../../providers/ThemeProvider';
import { VenueManagementPage } from './pages';
import {
  FOV_DISCLAIMER,
  VENUE_MONITORING_NOTICE,
  type Floor,
  type FloorCreatePayload,
  type FloorplanRevision,
  type FloorplanRevisionCreatePayload,
  type OperationalEvent,
  type OperationalEventCreatePayload,
  type Venue,
  type VenueAssignment,
  type VenueAssignmentCreatePayload,
  type VenueCreatePayload,
  type VenueMonitoringSnapshot,
} from './types';

function makeAdminAccount(): Account {
  return {
    username: 'admin-int',
    role: 'admin',
    expires_at: Math.floor(Date.now() / 1000) + 600,
    csrf: 'csrf-integration-token',
  };
}

function makeCamera(id: string, displayName: string, sourceId: string, calibrated: boolean): ManagedCamera {
  return {
    id,
    version: 1,
    display_name: displayName,
    source_id: sourceId,
    source_kind: 'replay',
    source_available: true,
    location: 'Main Bowl',
    tags: ['gate'],
    description: '',
    enabled: true,
    status: 'streaming',
    connectivity_status: 'reachable',
    config: {
      counting_mode: 'discrete_tracking',
      sampling: 'fixed',
      interval: 3,
      stale_after_s: 1.0,
      gap_reset_s: 2.0,
      timeout_s: 8.0,
      retries: 3,
      replay_loop: false,
      recording: false,
      record_seconds: 60,
      experimental_notifications: false,
      persistence_s: 1.0,
      hysteresis_s: 1.0,
      cooldown_s: 15.0,
      calibration: calibrated
        ? {
            image_points: [
              [0, 0],
              [100, 0],
              [100, 100],
              [0, 100],
            ],
            world_points_m: [
              [0, 0],
              [5, 0],
              [5, 5],
              [0, 5],
            ],
          }
        : null,
    },
    owner_username: 'admin-int',
    created_by: 'admin-int',
    updated_by: 'admin-int',
    created_at: 1_760_000_000,
    updated_at: 1_760_000_100,
    last_session_id: `sess-${id}`,
    last_observed_at: 1_760_000_200,
    last_error: null,
    last_test: null,
    diagnostics: {
      session_id: `sess-${id}`,
      active_session_id: `sess-${id}`,
      session_state: 'streaming',
      source_fps: 25,
      analyzed_fps: 8.2,
      receipt_fps: 25,
      fresh: true,
      age_ms: 35,
      latency_ms: 48,
      inference_ms: 25,
      scheduler_wait_ms: 4,
      captured_frames: 150,
      analyzed_frames: 50,
      dropped_frames: 0,
      overwritten_before_analysis: 0,
      expired_before_analysis: 0,
      last_observed_at: 1_760_000_200,
      last_error: null,
      recording_enabled: false,
      recording_exports_ready: false,
    },
  };
}

const DATA_SVG_URL =
  'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600"></svg>';

describe('M9.10 Venue Management End-to-End Integration', () => {
  beforeEach(() => {
    setCsrf('csrf-integration-token');
    vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue({
      x: 0,
      y: 0,
      left: 0,
      top: 0,
      right: 1000,
      bottom: 1000,
      width: 1000,
      height: 1000,
      toJSON: () => ({}),
    });
  });

  afterEach(() => {
    setCsrf(null);
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('completes venue/floor creation, image upload, zone+FoV annotation, historical read-only switch, event lifecycle, non-summed monitoring, and 409 error surfacing', async () => {
    const camNorth = makeCamera('cam-north', 'North Gate', 'gate_north.mp4', true);
    const camSouth = makeCamera('cam-south', 'South Gate', 'gate_south.mp4', false);
    const cameraList: CameraListResponse = {
      schema_version: 1,
      cameras: [camNorth, camSouth],
      summary: {
        total: 2,
        enabled: 2,
        disabled: 0,
        active_monitoring: 2,
        streaming: 2,
        stale: 0,
        failed: 0,
        registered: 0,
        unmonitored: 0,
      },
      admission: null,
      scheduler: null,
      resources: null,
    };

    const state = {
      venues: [] as Venue[],
      floorsByVenue: new Map<string, Floor[]>(),
      revisionsByFloor: new Map<string, FloorplanRevision[]>(),
      eventsByVenue: new Map<string, OperationalEvent[]>(),
      assignmentsByVenue: new Map<string, VenueAssignment[]>(),
      conflictOnDeleteVenue: false,
    };

    const buildMonitoring = (venueId: string): VenueMonitoringSnapshot => {
      const venue = state.venues.find((v) => v.id === venueId)!;
      const floors = state.floorsByVenue.get(venueId) ?? [];
      const events = state.eventsByVenue.get(venueId) ?? [];
      const assignments = state.assignmentsByVenue.get(venueId) ?? [];
      const cameras = assignments.map((assign) => {
        const isNorth = assign.camera_id === 'cam-north';
        const cam = isNorth ? camNorth : camSouth;
        return {
          assignment_id: assign.id,
          floor_id: assign.floor_id,
          event_id: assign.event_id,
          camera_id: assign.camera_id,
          camera_name: cam.display_name,
          camera_deleted: false,
          label: assign.label,
          camera: cam,
          calibration: isNorth
            ? {
                calibrated: true,
                frame: 'per_camera_ground_plane' as const,
                ground_control: cam.config.calibration,
              }
            : {
                calibrated: false,
                frame: 'uncalibrated_image_pixels' as const,
                ground_control: null,
              },
          latest_observation: {
            estimated_count: isNorth ? 14 : 9,
            fresh: true,
            age_ms: 35,
            captured_at: 1_760_000_200,
            density_mode: isNorth ? 'METRIC_GROUND_PLANE' : 'IMAGE_SPACE_PROXY',
          },
        };
      });
      return {
        venue,
        notice: VENUE_MONITORING_NOTICE,
        fov_disclaimer: FOV_DISCLAIMER,
        aggregation_policy: 'per_camera_isolated',
        summation_prohibited: true,
        floors,
        events,
        active_events: events.filter((e) => e.status === 'active'),
        cameras,
        summary: {
          total_floors: floors.length,
          assigned_cameras: cameras.length,
          deleted_cameras: 0,
          calibrated_cameras: cameras.filter((c) => c.calibration.calibrated).length,
          uncalibrated_cameras: cameras.filter((c) => !c.calibration.calibrated).length,
          active_monitoring_cameras: cameras.length,
          active_events: events.filter((e) => e.status === 'active').length,
        },
      };
    };

    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAdminAccount() as never;
      if (url.startsWith('/api/cameras')) return cameraList as never;
      if (url === '/api/venues') return { schema_version: 1, venues: state.venues } as never;

      const floorsMatch = url.match(/^\/api\/venues\/([^/]+)\/floors$/);
      if (floorsMatch) return (state.floorsByVenue.get(floorsMatch[1]) ?? []) as never;

      const revMatch = url.match(/^\/api\/venues\/([^/]+)\/floors\/([^/]+)\/floorplan\/revisions$/);
      if (revMatch) return (state.revisionsByFloor.get(revMatch[2]) ?? []) as never;

      const eventsMatch = url.match(/^\/api\/venues\/([^/]+)\/events/);
      if (eventsMatch) return (state.eventsByVenue.get(eventsMatch[1]) ?? []) as never;

      const assignMatch = url.match(/^\/api\/venues\/([^/]+)\/cameras/);
      if (assignMatch) return (state.assignmentsByVenue.get(assignMatch[1]) ?? []) as never;

      const monMatch = url.match(/^\/api\/venues\/([^/]+)\/monitoring/);
      if (monMatch) return buildMonitoring(monMatch[1]) as never;

      throw new Error(`Unexpected GET ${url}`);
    });

    vi.spyOn(apiClient, 'post').mockImplementation(async (url: string, body: unknown) => {
      if (url === '/api/venues') {
        const payload = body as VenueCreatePayload;
        const created: Venue = {
          id: 'venue-1',
          version: 1,
          name: payload.name,
          venue_type: payload.venue_type ?? 'other',
          address: payload.address ?? '',
          timezone: payload.timezone ?? 'UTC',
          description: payload.description ?? '',
          tags: [],
          owner_username: 'admin-int',
          created_by: 'admin-int',
          updated_by: 'admin-int',
          created_at: 1_760_000_000,
          updated_at: 1_760_000_000,
        };
        state.venues = [created, ...state.venues];
        return created as never;
      }

      const floorPost = url.match(/^\/api\/venues\/([^/]+)\/floors$/);
      if (floorPost) {
        const payload = body as FloorCreatePayload;
        const created: Floor = {
          id: 'floor-1',
          venue_id: floorPost[1],
          version: 1,
          name: payload.name,
          level_order: payload.level_order,
          description: payload.description ?? '',
          active_revision_id: null,
          created_by: 'admin-int',
          updated_by: 'admin-int',
          created_at: 1_760_000_010,
          updated_at: 1_760_000_010,
        };
        state.floorsByVenue.set(floorPost[1], [created]);
        return created as never;
      }

      const eventPost = url.match(/^\/api\/venues\/([^/]+)\/events$/);
      if (eventPost) {
        const payload = body as OperationalEventCreatePayload;
        const created: OperationalEvent = {
          id: 'event-1',
          venue_id: eventPost[1],
          floor_id: payload.floor_id ?? null,
          version: 1,
          name: payload.name,
          description: payload.description ?? '',
          status: 'planned',
          starts_at: payload.starts_at ?? null,
          ends_at: payload.ends_at ?? null,
          activated_at: null,
          completed_at: null,
          expected_attendance: payload.expected_attendance ?? null,
          owner_username: 'admin-int',
          created_by: 'admin-int',
          updated_by: 'admin-int',
          created_at: 1_760_000_020,
          updated_at: 1_760_000_020,
          bound_sessions: [],
        };
        const list = state.eventsByVenue.get(eventPost[1]) ?? [];
        state.eventsByVenue.set(eventPost[1], [created, ...list]);
        return created as never;
      }

      const transitionPost = url.match(/^\/api\/venues\/([^/]+)\/events\/([^/]+)\/transition$/);
      if (transitionPost) {
        const [, venueId, eventId] = transitionPost;
        const { status } = body as { status: OperationalEvent['status'] };
        const events = state.eventsByVenue.get(venueId) ?? [];
        const updated = events.map((ev) =>
          ev.id === eventId ? { ...ev, status, version: ev.version + 1 } : ev,
        );
        state.eventsByVenue.set(venueId, updated);
        return updated.find((ev) => ev.id === eventId) as never;
      }

      const assignPost = url.match(/^\/api\/venues\/([^/]+)\/floors\/([^/]+)\/cameras$/);
      if (assignPost) {
        const [, venueId, floorId] = assignPost;
        const payload = body as VenueAssignmentCreatePayload;
        const cam = payload.camera_id === 'cam-north' ? camNorth : camSouth;
        const created: VenueAssignment = {
          id: `assign-${payload.camera_id}`,
          venue_id: venueId,
          floor_id: floorId,
          camera_id: payload.camera_id,
          camera_name: cam.display_name,
          camera_name_snapshot: cam.display_name,
          camera_deleted: false,
          source_id: cam.source_id,
          source_kind: cam.source_kind,
          camera_enabled: true,
          camera_owner: 'admin-int',
          last_session_id: cam.last_session_id,
          event_id: payload.event_id ?? null,
          label: payload.label ?? '',
          notes: payload.notes ?? '',
          active: true,
          assigned_by: 'admin-int',
          assigned_at: 1_760_000_050,
          unassigned_by: null,
          unassigned_at: null,
        };
        const existing = state.assignmentsByVenue.get(venueId) ?? [];
        state.assignmentsByVenue.set(venueId, [...existing, created]);
        return created as never;
      }

      throw new Error(`Unexpected POST ${url}`);
    });

    vi.spyOn(apiClient, 'delete').mockImplementation(async (url: string) => {
      if (url === '/api/venues/venue-1' && state.conflictOnDeleteVenue) {
        throw new ApiError(
          'Stop bound active live sessions before deleting this venue.',
          'CONFLICT',
          409,
        );
      }
      return undefined as never;
    });

    const fetchMock = vi.fn().mockImplementation(async (url: string, init?: RequestInit) => {
      const floorMatch = url.match(/\/api\/venues\/([^/]+)\/floors\/([^/]+)\/floorplan/);
      if (floorMatch && init?.method === 'POST') {
        const [, venueId, floorId] = floorMatch;
        const rev1: FloorplanRevision = {
          id: 'rev-1',
          floor_id: floorId,
          revision_number: 1,
          image_id: 'img-1',
          image: {
            id: 'img-1',
            media_type: 'image/png',
            width_px: 800,
            height_px: 600,
            byte_size: 2048,
            sha256: 'sha1',
            original_filename: 'concourse.png',
            uploaded_by: 'admin-int',
            uploaded_at: 1_760_000_030,
            image_url: DATA_SVG_URL,
          },
          annotations: {
            zones: [],
            camera_markers: [],
            scale_reference: '',
            fov_disclaimer: FOV_DISCLAIMER,
          },
          parent_revision_id: null,
          change_kind: 'image_upload',
          note: 'Initial blueprint',
          created_by: 'admin-int',
          created_at: 1_760_000_030,
          fov_disclaimer: FOV_DISCLAIMER,
        };
        state.revisionsByFloor.set(floorId, [rev1]);
        state.floorsByVenue.set(
          venueId,
          (state.floorsByVenue.get(venueId) ?? []).map((f) =>
            f.id === floorId ? { ...f, active_revision_id: rev1.id } : f,
          ),
        );
        return new Response(JSON.stringify(rev1), {
          status: 201,
          headers: { 'Content-Type': 'application/json' },
        });
      }

      if (floorMatch && init?.method === 'PUT') {
        const [, venueId, floorId] = floorMatch;
        const payload = JSON.parse(String(init.body)) as FloorplanRevisionCreatePayload;
        const existing = state.revisionsByFloor.get(floorId) ?? [];
        const rev2: FloorplanRevision = {
          id: 'rev-2',
          floor_id: floorId,
          revision_number: 2,
          image_id: 'img-1',
          image: existing[0].image,
          annotations: {
            zones: payload.zones,
            camera_markers: payload.camera_markers,
            scale_reference: payload.scale_reference,
            fov_disclaimer: FOV_DISCLAIMER,
          },
          parent_revision_id: payload.expected_revision_id,
          change_kind: 'annotations_update',
          note: payload.note,
          created_by: 'admin-int',
          created_at: 1_760_000_040,
          fov_disclaimer: FOV_DISCLAIMER,
        };
        state.revisionsByFloor.set(floorId, [rev2, ...existing]);
        state.floorsByVenue.set(
          venueId,
          (state.floorsByVenue.get(venueId) ?? []).map((f) =>
            f.id === floorId ? { ...f, active_revision_id: rev2.id } : f,
          ),
        );
        return new Response(JSON.stringify(rev2), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }

      throw new Error(`Unexpected fetch ${init?.method ?? 'GET'} ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(
      <ThemeProvider>
        <AuthProvider>
          <MemoryRouter initialEntries={['/venues']}>
            <VenueManagementPage />
          </MemoryRouter>
        </AuthProvider>
      </ThemeProvider>,
    );

    // 1. Create venue
    fireEvent.click(await screen.findByRole('button', { name: /New venue/i }));
    fireEvent.change(screen.getByLabelText('Venue name'), { target: { value: 'Central Arena' } });
    fireEvent.change(screen.getByLabelText('Venue type'), { target: { value: 'stadium' } });
    fireEvent.change(screen.getByLabelText('Address'), { target: { value: '500 Plaza Way' } });
    fireEvent.click(screen.getByRole('button', { name: /Save venue/i }));

    expect(await screen.findByText(/Registered venue "Central Arena"\./i)).toBeInTheDocument();

    // 2. Create floor (wait for post-create venue list refresh)
    fireEvent.click(await screen.findByRole('button', { name: /Add floor/i }));
    fireEvent.change(screen.getByLabelText('Floor name'), { target: { value: 'Main Concourse' } });
    fireEvent.change(screen.getByLabelText('Level order'), { target: { value: '1' } });
    fireEvent.click(screen.getByRole('button', { name: /Save floor/i }));

    expect(await screen.findByText(/Added floor "Main Concourse"\./i)).toBeInTheDocument();

    // 3. Upload floorplan image -> creates Rev #1
    const fileInput = await screen.findByLabelText('Upload floorplan image');
    fireEvent.change(fileInput, {
      target: { files: [new File(['png'], 'concourse.png', { type: 'image/png' })] },
    });
    fireEvent.click(screen.getByRole('button', { name: /Upload floorplan/i }));

    expect(
      await screen.findByText(/Uploaded floorplan image for Main Concourse \(Revision #1\)\./i),
    ).toBeInTheDocument();
    expect(await screen.findByTestId('fov-disclaimer')).toHaveTextContent(FOV_DISCLAIMER);

    // 4. Add a 3-vertex zone and a camera marker with manual FoV cone disclaimer
    const svg = screen.getByTestId('floorplan-svg');
    fireEvent.click(screen.getByRole('button', { name: /Draw zone/i }));
    fireEvent.pointerDown(svg, { button: 0, clientX: 100, clientY: 100 });
    fireEvent.pointerDown(svg, { button: 0, clientX: 400, clientY: 100 });
    fireEvent.pointerDown(svg, { button: 0, clientX: 400, clientY: 400 });
    fireEvent.click(screen.getByRole('button', { name: /Finish zone/i }));

    fireEvent.click(screen.getByRole('button', { name: /Place camera pin/i }));
    fireEvent.pointerDown(svg, { button: 0, clientX: 250, clientY: 250 });

    const fovToggle = screen.getByLabelText(/Show symbolic FoV cone/i);
    fireEvent.click(fovToggle);
    expect(await screen.findByTestId('fov-cone-cam-north')).toBeInTheDocument();
    expect(screen.getByTestId('fov-disclaimer')).toHaveTextContent(
      /Manual visual operator reference — not measured spatial coverage.*Active FoV cones are visual operator aids only\./i,
    );

    fireEvent.change(screen.getByLabelText('Revision change summary'), {
      target: { value: 'Added zone and North Gate FoV cone' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Save new revision/i }));

    expect(
      await screen.findByText(/Committed immutable floorplan Revision #2:/i),
    ).toBeInTheDocument();

    // 5. Switch back to older revision (Rev #1) -> read-only mode, no rev-2 marker/zone
    const revSelector = await screen.findByLabelText('Floorplan revision selector');
    fireEvent.change(revSelector, { target: { value: 'rev-1' } });
    expect(await screen.findByTestId('historical-revision-banner')).toHaveTextContent(
      /Historical Revision #1 \(Read-only\)/i,
    );
    expect(screen.queryByTestId('fov-cone-cam-north')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Save new revision/i })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Return to current revision/i }));
    expect(await screen.findByTestId('fov-cone-cam-north')).toBeInTheDocument();

    // 6. Create and transition operational event lifecycle: planned -> active -> completed
    fireEvent.click(screen.getByRole('button', { name: /Schedule event/i }));
    fireEvent.change(screen.getByLabelText('Event name'), {
      target: { value: 'Championship Final' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Create event/i }));
    expect(await screen.findByText(/Scheduled event "Championship Final"\./i)).toBeInTheDocument();

    fireEvent.click(await screen.findByRole('button', { name: /Mark active/i }));
    expect(
      await screen.findByText(/Event "Championship Final" transitioned to active\./i),
    ).toBeInTheDocument();

    fireEvent.click(await screen.findByRole('button', { name: /Mark completed/i }));
    expect(
      await screen.findByText(/Event "Championship Final" transitioned to completed\./i),
    ).toBeInTheDocument();

    // 7. Assign both cameras and verify VenueMonitoringPanel renders per-camera counts (never summed!)
    fireEvent.change(screen.getByLabelText('Assignment camera'), {
      target: { value: 'cam-north' },
    });
    fireEvent.change(screen.getByPlaceholderText('e.g. Gate A overhead'), {
      target: { value: 'North Turnstiles' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Assign camera/i }));
    expect(await screen.findByText('Assigned camera to venue floor.')).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Assignment camera'), {
      target: { value: 'cam-south' },
    });
    fireEvent.change(screen.getByPlaceholderText('e.g. Gate A overhead'), {
      target: { value: 'South Concourse' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Assign camera/i }));

    const monitorPanel = await screen.findByTestId('venue-monitoring-panel');
    await waitFor(() => {
      expect(within(monitorPanel).getByText('North Gate')).toBeInTheDocument();
      expect(within(monitorPanel).getByText('South Gate')).toBeInTheDocument();
    });
    expect(within(monitorPanel).getByTestId('venue-scientific-notice')).toHaveTextContent(
      VENUE_MONITORING_NOTICE,
    );
    expect(within(monitorPanel).getByText('Calibrated ground plane')).toBeInTheDocument();
    expect(within(monitorPanel).getByText('Uncalibrated image space')).toBeInTheDocument();
    expect(within(monitorPanel).getByText('14')).toBeInTheDocument();
    expect(within(monitorPanel).getByText('9')).toBeInTheDocument();
    // Never summed (14 + 9 = 23 must never appear in the monitoring panel)
    expect(within(monitorPanel).queryByText(/\b23\b/)).not.toBeInTheDocument();

    // 8. Surface 409 Conflict cleanly when deleting a venue with active live session
    state.conflictOnDeleteVenue = true;
    fireEvent.click(screen.getByRole('button', { name: /Delete venue/i }));
    const conflictAlert = await screen.findByText(
      /Stop bound active live sessions before deleting this venue\./i,
    );
    expect(conflictAlert.closest('[role="alert"]')).toHaveTextContent(/Conflict \(409\):/i);
  });
});
