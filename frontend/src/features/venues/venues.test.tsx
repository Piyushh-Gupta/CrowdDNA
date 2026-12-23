import '@testing-library/jest-dom/vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient, ApiError } from '../../api/client';
import { setCsrf } from '../../api/interceptors';
import type { CameraListResponse, ManagedCamera } from '../cameras/api';
import { CameraManagementPage } from '../cameras/pages';
import { ProductShell } from '../product/Product';
import { MultiCameraWallPage } from '../wall/pages';
import { AuthProvider, type Account } from '../../providers/AuthProvider';
import { ThemeProvider } from '../../providers/ThemeProvider';
import {
  FOV_DISCLAIMER,
  VENUE_MONITORING_NOTICE,
  type Floor,
  type FloorplanRevision,
  type OperationalEvent,
  type Venue,
  type VenueAssignment,
  type VenueMonitoringSnapshot,
} from './types';
import { VenueManagementPage } from './pages';

function makeAccount(role: Account['role'], username?: string): Account {
  return {
    username: username ?? (role === 'admin' ? 'admin-user' : role === 'operator' ? 'op-a' : 'viewer-a'),
    role,
    expires_at: Math.floor(Date.now() / 1000) + 600,
    csrf: 'csrf-venue-token',
  };
}

const sampleVenues: Venue[] = [
  {
    id: 'venue-1',
    version: 1,
    name: 'Central Terminal',
    venue_type: 'transit_station',
    address: '100 Main Concourse',
    timezone: 'UTC',
    description: 'Main rail concourse',
    tags: ['rail'],
    owner_username: 'admin-user',
    created_by: 'admin-user',
    updated_by: 'admin-user',
    created_at: 1_760_000_000,
    updated_at: 1_760_000_100,
  },
];

const sampleFloors: Floor[] = [
  {
    id: 'floor-1',
    venue_id: 'venue-1',
    version: 1,
    name: 'Main Concourse',
    level_order: 1,
    description: 'Ticket hall and gates',
    active_revision_id: 'rev-2',
    created_by: 'admin-user',
    updated_by: 'admin-user',
    created_at: 1_760_000_010,
    updated_at: 1_760_000_120,
  },
];

const sampleRevisions: FloorplanRevision[] = [
  {
    id: 'rev-2',
    floor_id: 'floor-1',
    revision_number: 2,
    image_id: 'img-1',
    image: {
      id: 'img-1',
      media_type: 'image/png',
      width_px: 800,
      height_px: 600,
      byte_size: 1024,
      sha256: 'abc',
      original_filename: 'concourse.png',
      uploaded_by: 'admin-user',
      uploaded_at: 1_760_000_050,
      image_url:
        'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600"></svg>',
    },
    annotations: {
      zones: [
        {
          id: 'zone-1',
          name: 'Concourse Queue',
          kind: 'queue',
          points: [
            [0.1, 0.1],
            [0.3, 0.1],
            [0.3, 0.3],
          ],
          capacity: 0,
          restricted: false,
          color: '#38bdf8',
          notes: '',
        },
      ],
      camera_markers: [
        {
          camera_id: 'cam-1',
          label: 'North Gate',
          x: 0.4,
          y: 0.5,
          fov: {
            heading_deg: 90,
            spread_deg: 60,
            radius_norm: 0.16,
            disclaimer: FOV_DISCLAIMER,
          },
          fov_disclaimer: FOV_DISCLAIMER,
        },
      ],
      scale_reference: 'Schematic grid',
      fov_disclaimer: FOV_DISCLAIMER,
      portals: [
        {
          id: 'portal-1',
          label: 'East Emergency Exit',
          kind: 'emergency_exit',
          x: 0.85,
          y: 0.25,
        },
      ],
      counting_lines: [
        {
          id: 'line-1',
          label: 'Turnstile Line A',
          x1: 0.2,
          y1: 0.7,
          x2: 0.5,
          y2: 0.7,
          direction_deg: 0,
        },
      ],
    },
    parent_revision_id: 'rev-1',
    change_kind: 'annotations_update',
    note: 'Added turnstile line and FoV pin',
    created_by: 'admin-user',
    created_at: 1_760_000_120,
    fov_disclaimer: FOV_DISCLAIMER,
  },
  {
    id: 'rev-1',
    floor_id: 'floor-1',
    revision_number: 1,
    image_id: 'img-1',
    image: {
      id: 'img-1',
      media_type: 'image/png',
      width_px: 800,
      height_px: 600,
      byte_size: 1024,
      sha256: 'abc',
      original_filename: 'concourse.png',
      uploaded_by: 'admin-user',
      uploaded_at: 1_760_000_050,
      image_url:
        'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600"></svg>',
    },
    annotations: {
      zones: [],
      camera_markers: [],
      scale_reference: '',
      fov_disclaimer: FOV_DISCLAIMER,
    },
    parent_revision_id: null,
    change_kind: 'image_upload',
    note: 'Initial floorplan upload',
    created_by: 'admin-user',
    created_at: 1_760_000_050,
    fov_disclaimer: FOV_DISCLAIMER,
  },
];

const sampleEvents: OperationalEvent[] = [
  {
    id: 'event-1',
    venue_id: 'venue-1',
    floor_id: 'floor-1',
    version: 1,
    name: 'Evening Commuter Peak',
    description: 'Gate A and B monitoring',
    status: 'planned',
    starts_at: 1_760_010_000,
    ends_at: 1_760_020_000,
    activated_at: null,
    completed_at: null,
    expected_attendance: 2000,
    owner_username: 'op-a',
    created_by: 'admin-user',
    updated_by: 'admin-user',
    created_at: 1_760_000_020,
    updated_at: 1_760_000_020,
    bound_sessions: [
      {
        session_id: 'sess-existing',
        venue_id: 'venue-1',
        floor_id: 'floor-1',
        camera_id: 'cam-1',
        bound_by: 'op-a',
        bound_at: 1_760_000_025,
      },
    ],
  },
  {
    id: 'event-2',
    venue_id: 'venue-1',
    floor_id: 'floor-1',
    version: 1,
    name: 'Night Maintenance',
    description: 'Owned by another operator',
    status: 'active',
    starts_at: 1_760_030_000,
    ends_at: 1_760_040_000,
    activated_at: 1_760_030_000,
    completed_at: null,
    expected_attendance: null,
    owner_username: 'op-other',
    created_by: 'admin-user',
    updated_by: 'admin-user',
    created_at: 1_760_000_030,
    updated_at: 1_760_000_030,
    bound_sessions: [],
  },
];

const sampleCameras: ManagedCamera[] = [
  {
    id: 'cam-1',
    version: 1,
    display_name: 'North Gate',
    source_id: 'rtsp_north',
    source_kind: 'rtsp',
    source_available: true,
    location: 'Concourse A',
    tags: ['entry'],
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
      calibration: null,
    },
    owner_username: 'op-a',
    created_by: 'admin-user',
    updated_by: 'admin-user',
    created_at: 1_760_000_000,
    updated_at: 1_760_000_100,
    last_session_id: 'sess-north',
    last_observed_at: 1_760_000_200,
    last_error: null,
    last_test: null,
    diagnostics: {
      session_id: 'sess-north',
      active_session_id: 'sess-north',
      session_state: 'streaming',
      source_fps: 25,
      analyzed_fps: 8.4,
      receipt_fps: 25,
      fresh: true,
      age_ms: 40,
      latency_ms: 55,
      inference_ms: 30,
      scheduler_wait_ms: 5,
      captured_frames: 200,
      analyzed_frames: 70,
      dropped_frames: 0,
      overwritten_before_analysis: 0,
      expired_before_analysis: 0,
      last_observed_at: 1_760_000_200,
      last_error: null,
      recording_enabled: false,
      recording_exports_ready: false,
    },
  },
];

const sampleCameraResponse: CameraListResponse = {
  schema_version: 1,
  cameras: sampleCameras,
  summary: {
    total: 1,
    enabled: 1,
    disabled: 0,
    active_monitoring: 1,
    streaming: 1,
    stale: 0,
    failed: 0,
    registered: 0,
    unmonitored: 0,
  },
  admission: null,
  scheduler: null,
  resources: null,
};

const sampleAssignments: VenueAssignment[] = [
  {
    id: 'assign-1',
    venue_id: 'venue-1',
    floor_id: 'floor-1',
    camera_id: 'cam-1',
    camera_name: 'North Gate',
    camera_name_snapshot: 'North Gate',
    camera_deleted: false,
    source_id: 'rtsp_north',
    source_kind: 'rtsp',
    camera_enabled: true,
    camera_owner: 'op-a',
    last_session_id: 'sess-north',
    event_id: 'event-1',
    label: 'Gate A overhead',
    notes: 'Primary gate',
    active: true,
    assigned_by: 'admin-user',
    assigned_at: 1_760_000_040,
    unassigned_by: null,
    unassigned_at: null,
  },
];

const sampleMonitoring: VenueMonitoringSnapshot = {
  venue: sampleVenues[0],
  notice: VENUE_MONITORING_NOTICE,
  fov_disclaimer: FOV_DISCLAIMER,
  aggregation_policy: 'per_camera_isolated',
  summation_prohibited: true,
  floors: sampleFloors,
  events: sampleEvents,
  active_events: [],
  cameras: [
    {
      assignment_id: 'assign-1',
      floor_id: 'floor-1',
      event_id: 'event-1',
      camera_id: 'cam-1',
      camera_name: 'North Gate',
      camera_deleted: false,
      label: 'Gate A overhead',
      camera: sampleCameras[0],
      calibration: {
        calibrated: true,
        frame: 'per_camera_ground_plane',
        ground_control: {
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
        },
      },
      latest_observation: {
        estimated_count: 19,
        fresh: true,
        age_ms: 42,
        captured_at: 1_760_000_200,
        density_mode: 'METRIC_GROUND_PLANE',
      },
    },
    {
      assignment_id: 'assign-2',
      floor_id: 'floor-1',
      event_id: null,
      camera_id: 'cam-2',
      camera_name: 'South Annex',
      camera_deleted: false,
      label: 'Annex entrance',
      camera: {
        ...sampleCameras[0],
        id: 'cam-2',
        display_name: 'South Annex',
        source_id: 'rtsp_south',
        status: 'stale',
        diagnostics: {
          ...sampleCameras[0].diagnostics,
          session_id: null,
          fresh: false,
          age_ms: null,
          analyzed_fps: null,
          last_observed_at: null,
          last_error: 'Camera calibration homography not configured.',
        },
      },
      calibration: {
        calibrated: false,
        frame: 'uncalibrated_image_pixels',
        ground_control: null,
      },
      latest_observation: null,
    },
  ],
  summary: {
    total_floors: 1,
    assigned_cameras: 2,
    deleted_cameras: 0,
    calibrated_cameras: 1,
    uncalibrated_cameras: 1,
    active_monitoring_cameras: 2,
    active_events: 1,
  },
};

function setupVenueApiMock(
  role: Account['role'],
  username?: string,
  monitoringOverride?: VenueMonitoringSnapshot,
) {
  return vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
    if (url.endsWith('/api/auth/session')) return makeAccount(role, username) as never;
    if (url.endsWith('/api/cameras/sources')) return [] as never;
    if (url.startsWith('/api/cameras')) return sampleCameraResponse as never;
    if (url === '/api/venues') return { schema_version: 1, venues: sampleVenues } as never;
    if (url === '/api/venues/venue-1/floors') return sampleFloors as never;
    if (url === '/api/venues/venue-1/floors/floor-1/floorplan/revisions') {
      return sampleRevisions as never;
    }
    if (url.startsWith('/api/venues/venue-1/events')) {
      return (monitoringOverride?.events ?? sampleEvents) as never;
    }
    if (url.startsWith('/api/venues/venue-1/cameras')) return sampleAssignments as never;
    if (url.startsWith('/api/venues/venue-1/monitoring')) {
      return (monitoringOverride ?? sampleMonitoring) as never;
    }
    throw new Error(`Unexpected GET ${url}`);
  });
}

function renderVenuesPage(initialEntry = '/venues') {
  return render(
    <ThemeProvider>
      <AuthProvider>
        <MemoryRouter initialEntries={[initialEntry]}>
          <VenueManagementPage />
        </MemoryRouter>
      </AuthProvider>
    </ThemeProvider>,
  );
}

describe('M9.10 Venue, Floorplan & Event Management Frontend', () => {
  beforeEach(() => {
    setCsrf('csrf-venue-token');
  });

  afterEach(() => {
    setCsrf(null);
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('renders /venues workspace, sidebar navigation link, floorplan FoV disclaimer, and non-summation monitoring panel', async () => {
    setupVenueApiMock('admin');

    render(
      <ThemeProvider>
        <AuthProvider>
          <MemoryRouter initialEntries={['/venues']}>
            <ProductShell>
              <Routes>
                <Route path="/venues" element={<VenueManagementPage />} />
              </Routes>
            </ProductShell>
          </MemoryRouter>
        </AuthProvider>
      </ThemeProvider>,
    );

    const navLink = await screen.findByRole('link', { name: 'Venues' });
    expect(navLink).toHaveAttribute('href', '/venues');

    expect(await screen.findByTestId('fov-disclaimer')).toHaveTextContent(FOV_DISCLAIMER);
    expect(await screen.findByTestId('fov-cone-cam-1')).toBeInTheDocument();
    expect(screen.getByLabelText('Camera pin North Gate')).toBeInTheDocument();
    expect(screen.getByLabelText('Portal East Emergency Exit (emergency_exit)')).toBeInTheDocument();

    const monitoringPanel = screen.getByTestId('venue-monitoring-panel');
    expect(within(monitoringPanel).getByTestId('venue-scientific-notice')).toHaveTextContent(
      VENUE_MONITORING_NOTICE,
    );
    expect(within(monitoringPanel).getByText('Calibrated ground plane')).toBeInTheDocument();
    expect(within(monitoringPanel).getByText('Uncalibrated image space')).toBeInTheDocument();
    expect(within(monitoringPanel).getByText('19')).toBeInTheDocument();
    expect(within(monitoringPanel).getAllByText('Unavailable (stale)').length).toBeGreaterThanOrEqual(1);
    expect(within(monitoringPanel).getAllByText('—').length).toBeGreaterThanOrEqual(1);

    const wallLink = within(monitoringPanel).getByRole('link', { name: /Open in Camera Wall/i });
    expect(wallLink).toHaveAttribute('href', '/wall?venue_id=venue-1&floor_id=floor-1');
    const camsLink = within(monitoringPanel).getByRole('link', { name: /View Filtered Cameras/i });
    expect(camsLink).toHaveAttribute('href', '/cameras?venue_id=venue-1&floor_id=floor-1');
  });

  it('supports admin venue/floor/event CRUD, multipart floorplan upload with CSRF, keyboard nudging, and immutable revision PUT save', async () => {
    setupVenueApiMock('admin');
    const postSpy = vi.spyOn(apiClient, 'post').mockImplementation(async (url: string) => {
      if (url === '/api/venues') {
        return { ...sampleVenues[0], id: 'venue-2', name: 'East Arena' } as never;
      }
      if (url.endsWith('/floors')) {
        return { ...sampleFloors[0], id: 'floor-2', name: 'Upper Deck', level_order: 2 } as never;
      }
      if (url.endsWith('/events')) {
        return { ...sampleEvents[0], id: 'event-3', name: 'Match Day' } as never;
      }
      return {} as never;
    });

    const fetchMock = vi.fn().mockImplementation(async (_url: string, init?: RequestInit) => {
      if (init?.method === 'PUT') {
        return new Response(JSON.stringify({ ...sampleRevisions[0], id: 'rev-3', revision_number: 3 }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      return new Response(JSON.stringify(sampleRevisions[0]), {
        status: 201,
        headers: { 'Content-Type': 'application/json' },
      });
    });
    vi.stubGlobal('fetch', fetchMock);

    renderVenuesPage();
    const pin = await screen.findByLabelText('Camera pin North Gate');

    // Keyboard nudging: ArrowRight (+0.005) and Shift+ArrowDown (+0.02)
    fireEvent.pointerDown(pin, { pointerId: 1, button: 0 });
    expect(screen.getByText(/Position: \(0\.400, 0\.500\)/)).toBeInTheDocument();

    fireEvent.keyDown(pin, { key: 'ArrowRight' });
    expect(screen.getByText(/Position: \(0\.405, 0\.500\)/)).toBeInTheDocument();

    fireEvent.keyDown(pin, { key: 'ArrowDown', shiftKey: true });
    expect(screen.getByText(/Position: \(0\.405, 0\.520\)/)).toBeInTheDocument();

    // Save immutable revision via PUT .../floorplan/annotations
    fireEvent.change(screen.getByLabelText('Revision change summary'), {
      target: { value: 'Nudged North Gate pin' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Save new revision/i }));

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    const [putUrl, putInit] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(putUrl).toContain('/api/venues/venue-1/floors/floor-1/floorplan/annotations');
    expect(putInit.method).toBe('PUT');
    expect(putInit.credentials).toBe('include');
    expect((putInit.headers as Headers).get('X-CrowdDNA-CSRF')).toBe('csrf-venue-token');
    const savedBody = JSON.parse(String(putInit.body));
    expect(savedBody.expected_revision_id).toBe('rev-2');
    expect(savedBody.note).toBe('Nudged North Gate pin');

    // Multipart floorplan upload sends FormData with X-CrowdDNA-CSRF and credentials: 'include'
    const file = new File(['png-bytes'], 'concourse.png', { type: 'image/png' });
    fireEvent.change(screen.getByLabelText('Upload floorplan image'), {
      target: { files: [file] },
    });
    fireEvent.click(screen.getByRole('button', { name: /Upload floorplan/i }));

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    const [uploadUrl, uploadInit] = fetchMock.mock.calls[1] as [string, RequestInit];
    expect(uploadUrl).toContain('/api/venues/venue-1/floors/floor-1/floorplan');
    expect(uploadInit.method).toBe('POST');
    expect(uploadInit.credentials).toBe('include');
    expect(uploadInit.body).toBeInstanceOf(FormData);
    expect((uploadInit.headers as Headers).get('X-CrowdDNA-CSRF')).toBe('csrf-venue-token');

    // Admin venue create
    fireEvent.click(screen.getByRole('button', { name: /New venue/i }));
    fireEvent.change(screen.getByLabelText('Venue name'), { target: { value: 'East Arena' } });
    fireEvent.click(screen.getByRole('button', { name: /Save venue/i }));

    await waitFor(() =>
      expect(postSpy).toHaveBeenCalledWith(
        '/api/venues',
        expect.objectContaining({ name: 'East Arena' }),
        undefined,
        undefined,
      ),
    );
  });

  it('enforces read-only mode when browsing a historical floorplan revision', async () => {
    setupVenueApiMock('admin');
    renderVenuesPage();

    const revSelect = await screen.findByLabelText('Floorplan revision selector');
    fireEvent.change(revSelect, { target: { value: 'rev-1' } });

    expect(await screen.findByTestId('historical-revision-banner')).toHaveTextContent(
      /Historical Revision #1 \(Read-only\)/i,
    );
    expect(screen.queryByRole('button', { name: /Save new revision/i })).not.toBeInTheDocument();
    expect(
      screen.queryByRole('toolbar', { name: /Floorplan annotation tools/i }),
    ).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Return to current revision/i }));
    expect(await screen.findByRole('button', { name: /Save new revision/i })).toBeInTheDocument();
  });

  it('enforces RBAC: viewer is strictly read-only; operator can transition owned events and bind sessions while admin CRUD stays hidden', async () => {
    const getSpy = setupVenueApiMock('viewer');
    const { unmount } = renderVenuesPage();

    expect(await screen.findByText(/Read-only viewer scope/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /New venue/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Add floor/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Schedule event/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Assign camera/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Bind session/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Save new revision/i })).not.toBeInTheDocument();
    unmount();
    getSpy.mockRestore();

    setupVenueApiMock('operator', 'op-a');
    const postSpy = vi.spyOn(apiClient, 'post').mockResolvedValue({
      ...sampleEvents[0],
      status: 'active',
    } as never);

    renderVenuesPage();
    expect(await screen.findByText(/Operator scope:/i)).toBeInTheDocument();

    expect(screen.queryByRole('button', { name: /New venue/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Add floor/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Assign camera/i })).not.toBeInTheDocument();

    const markActiveButtons = await screen.findAllByRole('button', { name: /Mark active/i });
    expect(markActiveButtons).toHaveLength(1);
    expect(screen.queryByRole('button', { name: /Mark completed/i })).not.toBeInTheDocument();

    fireEvent.click(markActiveButtons[0]);
    await waitFor(() =>
      expect(postSpy).toHaveBeenCalledWith(
        '/api/venues/venue-1/events/event-1/transition',
        { status: 'active', expected_version: 1 },
        undefined,
        undefined,
      ),
    );

    const sessionInput = screen.getByLabelText('Live session ID to bind');
    fireEvent.change(sessionInput, { target: { value: 'sess-new' } });
    fireEvent.click(screen.getByRole('button', { name: /Bind session/i }));

    await waitFor(() =>
      expect(postSpy).toHaveBeenCalledWith(
        '/api/venues/venue-1/events/event-1/sessions',
        { session_id: 'sess-new' },
        undefined,
        undefined,
      ),
    );
  });

  it('surfaces 403 permission denied and 409 revision conflict banners cleanly', async () => {
    setupVenueApiMock('admin');
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            detail: 'Floorplan revision conflict; reload before saving annotations.',
            error: 'Conflict',
            status_code: 409,
          }),
          { status: 409, headers: { 'Content-Type': 'application/json' } },
        ),
      ),
    );
    vi.spyOn(apiClient, 'delete').mockRejectedValueOnce(
      new ApiError('Forbidden for this venue', 'FORBIDDEN', 403),
    );

    renderVenuesPage();
    await screen.findByLabelText('Revision change summary');

    fireEvent.change(screen.getByLabelText('Revision change summary'), {
      target: { value: 'Stale revision attempt' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Save new revision/i }));

    expect(await screen.findByText(/Conflict \(409\):/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Delete venue/i }));
    expect(await screen.findByText(/Permission denied:/i)).toBeInTheDocument();
  });

  it('integrates venue/floor/event filters with URL params in /cameras and /wall defensively', async () => {
    const getSpy = setupVenueApiMock('admin');

    const { unmount } = render(
      <ThemeProvider>
        <AuthProvider>
          <MemoryRouter initialEntries={['/cameras?venue_id=venue-1']}>
            <CameraManagementPage />
          </MemoryRouter>
        </AuthProvider>
      </ThemeProvider>,
    );

    await waitFor(() =>
      expect(getSpy).toHaveBeenCalledWith('/api/cameras?venue_id=venue-1', expect.any(AbortSignal)),
    );
    expect(await screen.findByLabelText('Filter by venue')).toHaveValue('venue-1');
    fireEvent.change(screen.getByLabelText('Filter by floor'), { target: { value: 'floor-1' } });
    await waitFor(() =>
      expect(getSpy).toHaveBeenCalledWith(
        '/api/cameras?venue_id=venue-1&floor_id=floor-1',
        expect.any(AbortSignal),
      ),
    );
    unmount();

    render(
      <ThemeProvider>
        <AuthProvider>
          <MemoryRouter initialEntries={['/wall?venue_id=venue-1']}>
            <MultiCameraWallPage />
          </MemoryRouter>
        </AuthProvider>
      </ThemeProvider>,
    );

    await waitFor(() =>
      expect(getSpy).toHaveBeenCalledWith('/api/cameras?venue_id=venue-1', expect.any(AbortSignal)),
    );
    expect(await screen.findByLabelText('Filter wall by venue')).toHaveValue('venue-1');
  });

  it('keeps All floors selected, gates stale counts to em-dash, hides active->cancelled, and submits counting_lines', async () => {
    const mockSnap: VenueMonitoringSnapshot = {
      venue: sampleVenues[0],
      notice: VENUE_MONITORING_NOTICE,
      fov_disclaimer: FOV_DISCLAIMER,
      aggregation_policy: 'per_camera_isolated',
      summation_prohibited: true,
      floors: sampleFloors,
      events: [{ ...sampleEvents[0], status: 'active' }],
      active_events: [{ ...sampleEvents[0], status: 'active' }],
      cameras: [
        {
          assignment_id: 'assign-stale',
          floor_id: 'floor-1',
          event_id: 'event-1',
          camera_id: 'cam-1',
          camera_name: 'Stale Gate Cam',
          camera_deleted: false,
          label: 'Concourse',
          camera: {
            ...sampleCameras[0],
            status: 'stale',
            diagnostics: {
              ...sampleCameras[0].diagnostics,
              fresh: false,
              age_ms: 2500,
            },
          },
          calibration: { calibrated: false, frame: 'uncalibrated_image_pixels', ground_control: null },
          latest_observation: { estimated_count: 42, fresh: false, age_ms: 2500 },
        },
      ],
      summary: {
        total_floors: 1,
        assigned_cameras: 1,
        deleted_cameras: 0,
        calibrated_cameras: 0,
        uncalibrated_cameras: 1,
        active_monitoring_cameras: 0,
        active_events: 1,
      },
    };
    setupVenueApiMock('admin', undefined, mockSnap);
    const putRev: FloorplanRevision = {
      ...sampleRevisions[0],
      id: 'rev-3',
      revision_number: 3,
    };
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(putRev), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
    vi.stubGlobal('fetch', fetchMock);

    renderVenuesPage();
    await screen.findByText('Stale Gate Cam');

    // Stale count 42 must never be displayed as current count.
    expect(screen.queryByText('42')).not.toBeInTheDocument();
    expect(screen.getAllByText('Unavailable (stale)').length).toBeGreaterThanOrEqual(1);

    // Active events must only offer 'Mark completed', never invalid 'Mark cancelled'.
    expect(screen.getByRole('button', { name: 'Mark completed' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Mark cancelled' })).not.toBeInTheDocument();

    // Selecting "All floors" must remain selected and not snap back to floor-1.
    const floorScope = screen.getByLabelText('Scope by floor') as HTMLSelectElement;
    expect(floorScope.value).toBe('floor-1');
    fireEvent.change(floorScope, { target: { value: '' } });
    await waitFor(() => expect(floorScope.value).toBe(''));
    expect(floorScope.value).toBe('');

    // Re-select floor-1 and verify counting_lines array is submitted on PUT revision.
    fireEvent.change(floorScope, { target: { value: 'floor-1' } });
    await screen.findByLabelText('Revision change summary');
    fireEvent.change(screen.getByLabelText('Revision change summary'), {
      target: { value: 'Preserve counting lines' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Save new revision/i }));
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    const [putUrl, putInit] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(putUrl).toContain('/api/venues/venue-1/floors/floor-1/floorplan/annotations');
    expect(putInit.method).toBe('PUT');
    const parsedBody = JSON.parse(String(putInit.body));
    expect(Array.isArray(parsedBody.counting_lines)).toBe(true);
    expect(parsedBody.counting_lines.length).toBeGreaterThan(0);
  });
});
