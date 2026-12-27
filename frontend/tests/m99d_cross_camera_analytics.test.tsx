import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../src/api/client';
import type { CameraListResponse, ManagedCamera } from '../src/features/cameras/api';
import { CrossCameraCoveragePanel } from '../src/features/crossCamera/components/CrossCameraCoveragePanel';
import { CrossCameraTimelinePanel } from '../src/features/crossCamera/components/CrossCameraTimelinePanel';
import { AnalyticsPage } from '../src/features/analytics/pages/index';
import { ProductEvents } from '../src/features/product/Product';
import { AuthProvider, type Account } from '../src/providers/AuthProvider';
import { ThemeProvider } from '../src/providers/ThemeProvider';

function makeAccount(role: Account['role']): Account {
  return {
    username: role === 'admin' ? 'admin' : role === 'operator' ? 'operator-a' : 'viewer-a',
    role,
    expires_at: Math.floor(Date.now() / 1000) + 300,
    csrf: 'csrf-token',
  };
}

const baseCameraConfig: ManagedCamera['config'] = {
  counting_mode: 'discrete_tracking',
  sampling: 'fixed',
  interval: 3,
  stale_after_s: 1.0,
  gap_reset_s: 2.0,
  timeout_s: 8.0,
  retries: 3,
  replay_loop: false,
  recording: true,
  record_seconds: 60,
  experimental_notifications: false,
  persistence_s: 1.0,
  hysteresis_s: 1.0,
  cooldown_s: 15.0,
  calibration: null,
};

function makeCamera(overrides: Partial<ManagedCamera> & { id: string; display_name: string }): ManagedCamera {
  return {
    version: 1,
    source_id: 'rtsp_north',
    source_kind: 'rtsp',
    source_available: true,
    location: 'North Concourse',
    tags: ['entry'],
    description: '',
    enabled: true,
    status: 'unmonitored',
    connectivity_status: 'reachable',
    config: { ...baseCameraConfig },
    owner_username: 'operator-a',
    created_by: 'admin',
    updated_by: 'admin',
    created_at: 1_760_000_000,
    updated_at: 1_760_000_100,
    last_session_id: 'sess-cam-1',
    last_observed_at: 1_760_001_000,
    last_error: null,
    last_test: null,
    diagnostics: {
      session_id: 'sess-cam-1',
      active_session_id: null,
      session_state: 'stopped',
      source_fps: 25,
      analyzed_fps: 8.1,
      receipt_fps: 25.0,
      fresh: false,
      age_ms: null,
      latency_ms: null,
      inference_ms: null,
      scheduler_wait_ms: null,
      captured_frames: 200,
      analyzed_frames: 68,
      dropped_frames: 2,
      overwritten_before_analysis: 2,
      expired_before_analysis: 0,
      last_observed_at: 1_760_001_000,
      last_error: null,
      recording_enabled: true,
      recording_exports_ready: true,
    },
    ...overrides,
  };
}

const sampleCameras: ManagedCamera[] = [
  makeCamera({ id: 'cam-1', display_name: 'North Gate RTSP', source_id: 'rtsp_north', source_kind: 'rtsp', location: 'North Concourse' }),
  makeCamera({ id: 'cam-2', display_name: 'Kiosk Webcam', source_id: 'usb_cam_1', source_kind: 'webcam', location: 'East Kiosk' }),
];

const sampleCameraList: CameraListResponse = {
  schema_version: 1,
  cameras: sampleCameras,
  summary: {
    total: 2,
    enabled: 2,
    disabled: 0,
    active_monitoring: 0,
    streaming: 0,
    stale: 0,
    failed: 0,
    registered: 0,
    unmonitored: 2,
  },
  admission: null,
  scheduler: null,
  resources: null,
};

const sampleAvailableCameras = [
  { id: 'cam-1', display_name: 'North Gate RTSP', location: 'North Concourse', tags: ['entry'], status: 'unmonitored' },
  { id: 'cam-2', display_name: 'Kiosk Webcam', location: 'East Kiosk', tags: ['kiosk'], status: 'unmonitored' },
];

const sampleTimelinePayload = {
  events: [
    {
      event_id: 'ev-1',
      category: 'zone_alert',
      severity: 'warning',
      event_type: 'Capacity exceeded',
      source_kind: 'camera_live',
      camera_id: 'cam-1',
      camera_name: 'North Gate RTSP',
      camera_deleted: false,
      artifact_kind: 'live',
      artifact_id: 'sess-cam-1',
      session_state: 'stopped',
      occurred_at_unix: 1_760_001_010,
      clock_provenance: 'wall_clock_receipt',
      stream_time_s: 12.4,
      frame: 18,
      epoch: 1,
      revision: 1,
      experimental: false,
      summary: 'Capacity exceeded · North Turnstile',
      note: 'Zone occupancy threshold exceeded',
      incident_path: '/api/operations/live/sess-cam-1/incidents/inc-1',
      drilldown: {
        monitoring_url: '/monitoring?source=rtsp&session=sess-cam-1',
        wall_url: '/wall?camera=cam-1',
        report_url: '/reports?session=sess-cam-1',
        analytics_url: '/analytics?kind=live&artifact=sess-cam-1',
      },
    },
    {
      event_id: 'ev-2',
      category: 'experimental_indicator',
      severity: 'critical',
      event_type: 'experimental_crowd_observation',
      source_kind: 'camera_live',
      camera_id: 'cam-2',
      camera_name: 'Kiosk Webcam',
      camera_deleted: false,
      artifact_kind: 'live',
      artifact_id: 'sess-cam-2',
      session_state: 'stopped',
      occurred_at_unix: 1_760_001_012,
      clock_provenance: 'wall_clock_receipt',
      stream_time_s: 14.0,
      frame: 22,
      epoch: 1,
      revision: 1,
      experimental: true,
      summary: 'High Local Occupancy · CRITICAL',
      note: null,
      incident_path: null,
      drilldown: {
        monitoring_url: '/monitoring?source=local&session=sess-cam-2',
        wall_url: '/wall?camera=cam-2',
        report_url: '/reports?session=sess-cam-2',
        analytics_url: '/analytics?kind=live&artifact=sess-cam-2',
      },
    },
  ],
  total: 2,
  available_cameras: sampleAvailableCameras,
  clock_provenance_notes: [
    'wall_clock_receipt / checkpoint_ingest_time events reflect local workstation receipt clocks.',
  ],
};

const sampleCorrelationsPayload = {
  window_s: 30,
  groups: [
    {
      correlation_id: 'corr-1',
      rule_id: 'R1_multi_camera_temporal_window',
      rule_name: 'Multi-Camera Temporal Alert Co-occurrence',
      classification: 'correlated_temporal_evidence',
      window_start_unix: 1_760_001_010,
      window_end_unix: 1_760_001_012,
      span_s: 2.0,
      camera_ids: ['cam-1', 'cam-2'],
      camera_names: ['North Gate RTSP', 'Kiosk Webcam'],
      shared_location: null,
      shared_tags: [],
      evidence_note: 'Observed 2 events across 2 cameras within 2.0s. Temporal co-occurrence only.',
      clock_provenance_summary: { counts: { wall_clock_receipt: 2 }, includes_replay_aligned: false },
      members: [
        {
          event_id: 'ev-1',
          camera_id: 'cam-1',
          camera_name: 'North Gate RTSP',
          camera_deleted: false,
          category: 'zone_alert',
          severity: 'warning',
          event_type: 'Capacity exceeded',
          artifact_id: 'sess-cam-1',
          occurred_at_unix: 1_760_001_010,
          clock_provenance: 'wall_clock_receipt',
          stream_time_s: 12.4,
          experimental: false,
          summary: 'Capacity exceeded · North Turnstile',
          drilldown: {
            monitoring_url: '/monitoring?source=rtsp&session=sess-cam-1',
            wall_url: '/wall?camera=cam-1',
            report_url: '/reports?session=sess-cam-1',
            analytics_url: '/analytics?kind=live&artifact=sess-cam-1',
          },
        },
        {
          event_id: 'ev-2',
          camera_id: 'cam-2',
          camera_name: 'Kiosk Webcam',
          camera_deleted: false,
          category: 'experimental_indicator',
          severity: 'critical',
          event_type: 'experimental_crowd_observation',
          artifact_id: 'sess-cam-2',
          occurred_at_unix: 1_760_001_012,
          clock_provenance: 'wall_clock_receipt',
          stream_time_s: 14.0,
          experimental: true,
          summary: 'High Local Occupancy · CRITICAL',
          drilldown: {
            monitoring_url: '/monitoring?source=local&session=sess-cam-2',
            wall_url: '/wall?camera=cam-2',
            report_url: '/reports?session=sess-cam-2',
            analytics_url: '/analytics?kind=live&artifact=sess-cam-2',
          },
        },
      ],
    },
  ],
  excluded_offline_count: 2,
  stale_excluded_count: 1,
  clock_provenance_summary: 'Correlations evaluate live wall-clock/receipt and session-aligned replay events only; offline jobs are excluded.',
  limitations: ['Correlations represent temporal co-occurrence evidence only, never confirmed shared physical incidents.'],
};

const sampleCoveragePayload = {
  coverage_basis: 'observed_monitoring_availability',
  label: 'Observed Monitoring Availability (Temporal)',
  window_start: 1_760_000_000,
  window_end: 1_760_002_000,
  window_duration_s: 2000,
  available_cameras: sampleAvailableCameras,
  scientific_disclosures: [
    'Per-camera counts are reported independently; CrowdDNA does not sum multi-camera counts into global unique occupancy because overlapping fields of view cannot be deduplicated without Re-ID.',
  ],
  cameras: [
    {
      camera_id: 'cam-1',
      camera_name: 'North Gate RTSP',
      camera_deleted: false,
      location: 'North Concourse',
      tags: ['entry'],
      source_kind: 'rtsp',
      status: 'unmonitored',
      availability_pct: 84.5,
      monitored_span_s: 1690,
      downtime_or_unmonitored_s: 310,
      freshness_pct: 92.3,
      freshness_basis: 'recorded_frame_level',
      captured_frames: 400,
      analyzed_frames: 136,
      dropped_frames: 4,
      overwritten_before_analysis: 2,
      expired_before_analysis: 0,
      yield_pct: 34.0,
      observation_gaps: 1,
      max_gap_s: 4.5,
      total_gap_s: 4.5,
      session_count: 2,
      failed_sessions: 0,
      reconnect_events: 1,
      avg_analyzed_fps: 8.1,
      source_fps: 25.0,
      event_counts_by_severity: { critical: 0, warning: 1, info: 0 },
      latest_fresh_count: 14,
      peak_observed_count: 22,
      mean_observed_count: 15.2,
      last_observed_at: 1_760_001_010,
      drilldown: {
        monitoring_url: '/monitoring?source=rtsp&session=sess-cam-1',
        wall_url: '/wall?camera=cam-1',
        report_url: '/reports?session=sess-cam-1',
        analytics_url: '/analytics?kind=live&artifact=sess-cam-1',
      },
    },
    {
      camera_id: 'cam-2',
      camera_name: 'Kiosk Webcam',
      camera_deleted: false,
      location: 'East Kiosk',
      tags: ['kiosk'],
      source_kind: 'webcam',
      status: 'unmonitored',
      availability_pct: 40.0,
      monitored_span_s: 800,
      downtime_or_unmonitored_s: 1200,
      freshness_pct: null,
      freshness_basis: 'unavailable_unrecorded',
      captured_frames: 120,
      analyzed_frames: 40,
      dropped_frames: 1,
      overwritten_before_analysis: 0,
      expired_before_analysis: 0,
      yield_pct: 33.3,
      observation_gaps: 0,
      max_gap_s: null,
      total_gap_s: 0,
      session_count: 1,
      failed_sessions: 0,
      reconnect_events: 0,
      avg_analyzed_fps: 4.2,
      source_fps: 15.0,
      event_counts_by_severity: { critical: 1, warning: 0, info: 0 },
      latest_fresh_count: null,
      peak_observed_count: null,
      mean_observed_count: null,
      last_observed_at: 1_760_001_012,
      drilldown: {
        monitoring_url: '/monitoring?source=local&session=sess-cam-2',
        wall_url: '/wall?camera=cam-2',
        report_url: '/reports?session=sess-cam-2',
        analytics_url: '/analytics?kind=live&artifact=sess-cam-2',
      },
    },
  ],
};

function renderWithShell(ui: React.ReactNode, initialEntries: string[] = ['/']) {
  return render(
    <ThemeProvider>
      <AuthProvider>
        <MemoryRouter initialEntries={initialEntries}>{ui}</MemoryRouter>
      </AuthProvider>
    </ThemeProvider>,
  );
}

function mockCrossCameraApis(role: Account['role'] = 'operator', extraGet?: (url: string) => unknown) {
  return vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
    if (url.endsWith('/api/auth/session')) return makeAccount(role) as never;
    if (url.startsWith('/api/cameras')) return sampleCameraList as never;
    if (url.startsWith('/api/cross-camera/events')) return sampleTimelinePayload as never;
    if (url.startsWith('/api/cross-camera/correlations')) return sampleCorrelationsPayload as never;
    if (url.startsWith('/api/cross-camera/coverage')) return sampleCoveragePayload as never;
    if (extraGet) return extraGet(url) as never;
    return [] as never;
  });
}

describe('M9.9D Cross-Camera Analytics, Correlation, Coverage & Exports UI', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('renders CrossCameraTimelinePanel with filters, query parameter updates, evidence disclosures, drill-downs, and exports', async () => {
    const getSpy = mockCrossCameraApis('operator');

    renderWithShell(<CrossCameraTimelinePanel />);

    expect(await screen.findAllByText(/Capacity exceeded · North Turnstile/i)).not.toHaveLength(0);
    expect(screen.getAllByText(/High Local Occupancy · CRITICAL/i).length).toBeGreaterThanOrEqual(1);

    // Correlated Temporal Evidence disclosure + excluded offline count (never confirmed_shared_incident)
    expect(screen.getAllByText(/Correlated Temporal Evidence/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByText(/confirmed_shared_incident/i)).not.toBeInTheDocument();
    expect(screen.getByText(/Excluded offline events:\s*2/i)).toBeInTheDocument();

    // Drill-down links including normalized webcam -> local
    const links = screen.getAllByRole('link');
    const hrefs = links.map((el) => el.getAttribute('href') || '');
    expect(hrefs.some((h) => h.includes('/monitoring?source=local&session=sess-cam-2'))).toBe(true);
    expect(hrefs.some((h) => h.includes('/monitoring?source=rtsp&session=sess-cam-1'))).toBe(true);
    expect(hrefs.some((h) => h.startsWith('/wall'))).toBe(true);
    expect(hrefs.some((h) => h.includes('/reports?session=sess-cam-1'))).toBe(true);

    // Export CSV and JSON links
    expect(hrefs.some((h) => h.includes('/api/cross-camera/export') && h.includes('format=csv'))).toBe(true);
    expect(hrefs.some((h) => h.includes('/api/cross-camera/export') && h.includes('format=json'))).toBe(true);

    // Updating camera, severity, category, and time-window controls updates API query parameters
    const cameraGroup = screen.getByRole('group', { name: /Filter by cameras/i });
    const camCheckbox = within(cameraGroup).getByRole('checkbox', { name: /North Gate RTSP/i });
    fireEvent.click(camCheckbox);
    fireEvent.change(screen.getByLabelText(/Severity/i), { target: { value: 'critical' } });
    fireEvent.change(screen.getByLabelText(/Category/i), { target: { value: 'experimental_indicator' } });
    fireEvent.change(screen.getByLabelText(/Time window/i), { target: { value: '1h' } });

    await waitFor(() => {
      const eventCalls = getSpy.mock.calls
        .map((call) => String(call[0]))
        .filter((url) => url.startsWith('/api/cross-camera/events'));
      expect(eventCalls.some((url) =>
        url.includes('camera_ids=cam-1') &&
        url.includes('severity=critical') &&
        url.includes('category=experimental_indicator') &&
        url.includes('start_at=') &&
        url.includes('end_at='),
      )).toBe(true);
    });
  });

  it('preserves ops_incidents edit/delete for operator and enforces viewer read-only controls in ProductEvents alongside cross-camera timeline access', async () => {
    const incidentRows = [
      {
        kind: 'live' as const,
        artifact: 'sess-cam-1',
        id: '11111111-1111-1111-1111-111111111111',
        revision: 1,
        frame: 18,
        epoch: 1,
        shape: 'Lobby Zone',
        type: 'zone_capacity_exceeded',
        time: 6.4,
        track: 4,
        note: 'Initial note',
        created_at: 1_760_001_005,
        origin: 'server' as const,
      },
    ];

    // Operator can edit investigation note and delete retained incident alongside cross-camera timeline access
    mockCrossCameraApis('operator', (url) => {
      if (url.startsWith('/api/operations/incidents')) return incidentRows;
      return [];
    });
    const fetchSpy = vi.fn().mockResolvedValue(new Response(null, { status: 204 }));
    vi.stubGlobal('fetch', fetchSpy);
    const deleteSpy = vi.spyOn(apiClient, 'delete').mockResolvedValue(undefined as never);
    vi.spyOn(window, 'confirm').mockReturnValue(true);

    const { unmount } = renderWithShell(<ProductEvents />, ['/logs']);
    expect(await screen.findByText(/zone_capacity_exceeded · Lobby Zone/i)).toBeInTheDocument();
    expect(await screen.findAllByText(/Capacity exceeded · North Turnstile/i)).not.toHaveLength(0);

    const noteInput = screen.getByPlaceholderText(/Add investigation note/i);
    fireEvent.change(noteInput, { target: { value: 'Verified gate surge' } });
    fireEvent.click(screen.getByRole('button', { name: /Save note/i }));
    await waitFor(() => expect(fetchSpy).toHaveBeenCalled());
    expect(String(fetchSpy.mock.calls[0][0])).toContain('/api/operations/live/sess-cam-1/incidents/11111111-1111-1111-1111-111111111111');

    await waitFor(() => expect(screen.getByRole('button', { name: /Delete incident/i })).toBeEnabled());
    fireEvent.click(screen.getByRole('button', { name: /Delete incident/i }));
    await waitFor(() =>
      expect(deleteSpy).toHaveBeenCalledWith('/api/operations/live/sess-cam-1/incidents/11111111-1111-1111-1111-111111111111'),
    );
    unmount();

    // Viewer gets read-only controls (no note edit or delete buttons) while viewing cross-camera timeline
    vi.restoreAllMocks();
    mockCrossCameraApis('viewer', (url) => {
      if (url.startsWith('/api/operations/incidents')) return incidentRows;
      return [];
    });
    renderWithShell(<ProductEvents />, ['/logs']);
    expect(await screen.findByText(/zone_capacity_exceeded · Lobby Zone/i)).toBeInTheDocument();
    expect(await screen.findAllByText(/Capacity exceeded · North Turnstile/i)).not.toHaveLength(0);
    expect(screen.queryByRole('button', { name: /Save note/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Delete incident/i })).not.toBeInTheDocument();
    expect(screen.getByText('Initial note')).toBeInTheDocument();
  });

  it('toggles AnalyticsPage between Single-Session Deep Dive and Cross-Camera Coverage & Comparison with honest unrecorded freshness and non-aggregation notices', async () => {
    vi.spyOn(apiClient, 'listJobs').mockResolvedValue([
      {
        job_id: 'job-single-1',
        status: 'completed',
        created_at: '2026-12-09T10:00:00Z',
        source_filename: 'gate_clip.mp4',
        counting_mode: 'discrete_tracking',
        result: {
          has_mot_predictions: true,
          output_video_path: 'out.mp4',
          peak_count: 18,
          timeline: [
            { frame_index: 1, timestamp_s: 0.5, pedestrian_count: 12, active_tracks: 11, predictions: [], indicators: [] },
            { frame_index: 2, timestamp_s: 1.0, pedestrian_count: 18, active_tracks: 16, predictions: [], indicators: [] },
          ],
        },
      },
    ] as never);
    mockCrossCameraApis('operator', (url) => {
      if (url.startsWith('/api/live/sessions')) return [];
      return [];
    });

    const { unmount } = renderWithShell(<AnalyticsPage />, ['/analytics']);

    expect(await screen.findByRole('heading', { name: /Occupancy over time/i })).toBeInTheDocument();
    const toggleCrossBtn = screen.getByRole('button', { name: /Cross-Camera Coverage & Comparison/i });
    const toggleSingleBtn = screen.getByRole('button', { name: /Single-Session Deep Dive/i });

    fireEvent.click(toggleCrossBtn);

    expect(await screen.findAllByText(/Observed Monitoring Availability/i)).not.toHaveLength(0);
    expect(await screen.findAllByText('North Gate RTSP')).not.toHaveLength(0);
    expect(screen.getAllByText('Kiosk Webcam').length).toBeGreaterThanOrEqual(1);

    // Recorded frame-level freshness vs Unavailable (unrecorded) (never fabricated 0%)
    expect(screen.getAllByText(/84\.5%/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/92\.3%/).length).toBeGreaterThanOrEqual(1);
    const cam2Card = screen.getAllByText('Kiosk Webcam')[0].closest('article') ?? screen.getAllByText('Kiosk Webcam')[0].closest('tr');
    expect(cam2Card).not.toBeNull();
    expect(within(cam2Card as HTMLElement).getAllByText(/Unavailable \(unrecorded\)/i).length).toBeGreaterThanOrEqual(1);
    expect(within(cam2Card as HTMLElement).queryByText(/^0(?:\.0)?%$/)).not.toBeInTheDocument();

    // Gap / downtime / FPS comparison & non-aggregation / non-ReID notices
    expect(screen.getAllByText(/4\.5\s*s/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/5m 10s|310\s*s/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/8\.1\s*\/\s*25|8\.1\s*FPS/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/global unique occupancy|cross-camera headcount|never summed|never aggregates unique people/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Re-Identification|ReID/i).length).toBeGreaterThanOrEqual(1);

    // Working export links
    const exportLinks = screen.getAllByRole('link').map((a) => a.getAttribute('href') || '');
    expect(exportLinks.some((h) => h.includes('/api/cross-camera/export') && h.includes('format=csv'))).toBe(true);
    expect(exportLinks.some((h) => h.includes('/api/cross-camera/export') && h.includes('format=json'))).toBe(true);

    // Toggle back cleanly to Single-Session Deep Dive
    fireEvent.click(toggleSingleBtn);
    expect(await screen.findByRole('heading', { name: /Occupancy over time/i })).toBeInTheDocument();
    unmount();

    // Direct ?view=cross-camera route entry opens Cross-Camera Coverage & Comparison immediately
    const viewRender = renderWithShell(<AnalyticsPage />, ['/analytics?view=cross-camera']);
    expect(await screen.findAllByText('North Gate RTSP')).not.toHaveLength(0);
    expect(screen.getAllByText(/Observed Monitoring Availability/i).length).toBeGreaterThanOrEqual(1);
    viewRender.unmount();

    // Switching from /analytics?job_id=job-1 to Cross-Camera Coverage & Comparison must not snap back
    const jobRender = renderWithShell(<AnalyticsPage />, ['/analytics?job_id=job-1']);
    expect(await screen.findByRole('heading', { name: /Occupancy over time/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Cross-Camera Coverage & Comparison/i }));
    expect(await screen.findAllByText('North Gate RTSP')).not.toHaveLength(0);
    jobRender.unmount();

    renderWithShell(<CrossCameraCoveragePanel />, ['/analytics']);
    expect(await screen.findAllByText('North Gate RTSP')).not.toHaveLength(0);
  });
});
