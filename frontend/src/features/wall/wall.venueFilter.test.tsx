import '@testing-library/jest-dom/vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, useLocation } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../../api/client';
import { setCsrf } from '../../api/interceptors';
import type { CameraListResponse, ManagedCamera } from '../cameras/api';
import type { Floor, OperationalEvent, Venue } from '../venues/types';
import { AuthProvider, type Account } from '../../providers/AuthProvider';
import { ThemeProvider } from '../../providers/ThemeProvider';
import { MultiCameraWallPage } from './pages';

function LocationProbe() {
  const location = useLocation();
  return <div data-testid="wall-location-probe">{`${location.pathname}${location.search}`}</div>;
}

function makeOperatorAccount(): Account {
  return {
    username: 'op-wall',
    role: 'operator',
    expires_at: Math.floor(Date.now() / 1000) + 600,
    csrf: 'csrf-wall-token',
  };
}

function makeRegisteredCamera(id: string, displayName: string, sourceId: string): ManagedCamera {
  return {
    id,
    version: 1,
    display_name: displayName,
    source_id: sourceId,
    source_kind: 'replay',
    source_available: true,
    location: 'Concourse',
    tags: ['wall'],
    description: '',
    enabled: true,
    status: 'registered',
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
    owner_username: 'op-wall',
    created_by: 'admin',
    updated_by: 'admin',
    created_at: 1_760_000_000,
    updated_at: 1_760_000_000,
    last_session_id: null,
    last_observed_at: null,
    last_error: null,
    last_test: null,
    diagnostics: {
      session_id: null,
      active_session_id: null,
      session_state: null,
      source_fps: 25,
      analyzed_fps: null,
      receipt_fps: null,
      fresh: false,
      age_ms: null,
      latency_ms: null,
      inference_ms: null,
      scheduler_wait_ms: null,
      captured_frames: 0,
      analyzed_frames: 0,
      dropped_frames: 0,
      overwritten_before_analysis: 0,
      expired_before_analysis: 0,
      last_observed_at: null,
      last_error: null,
      recording_enabled: false,
      recording_exports_ready: false,
    },
  };
}

const venuesFixture: Venue[] = [
  {
    id: 'venue-1',
    version: 1,
    name: 'North Station',
    venue_type: 'transit_station',
    address: '10 Rail Way',
    timezone: 'UTC',
    description: '',
    tags: [],
    owner_username: 'op-wall',
    created_by: 'admin',
    updated_by: 'admin',
    created_at: 1_760_000_000,
    updated_at: 1_760_000_000,
  },
  {
    id: 'venue-2',
    version: 1,
    name: 'Expo Hall',
    venue_type: 'event_hall',
    address: '20 Expo Blvd',
    timezone: 'UTC',
    description: '',
    tags: [],
    owner_username: 'op-wall',
    created_by: 'admin',
    updated_by: 'admin',
    created_at: 1_760_000_000,
    updated_at: 1_760_000_000,
  },
];

const floorsByVenue: Record<string, Floor[]> = {
  'venue-1': [
    {
      id: 'floor-1',
      venue_id: 'venue-1',
      version: 1,
      name: 'Main Concourse',
      level_order: 0,
      description: '',
      active_revision_id: null,
      created_by: 'admin',
      updated_by: 'admin',
      created_at: 1_760_000_000,
      updated_at: 1_760_000_000,
    },
  ],
  'venue-2': [
    {
      id: 'floor-2a',
      venue_id: 'venue-2',
      version: 1,
      name: 'Exhibition Floor',
      level_order: 1,
      description: '',
      active_revision_id: null,
      created_by: 'admin',
      updated_by: 'admin',
      created_at: 1_760_000_000,
      updated_at: 1_760_000_000,
    },
  ],
};

const eventsByVenue: Record<string, OperationalEvent[]> = {
  'venue-1': [
    {
      id: 'event-1',
      venue_id: 'venue-1',
      floor_id: 'floor-1',
      version: 1,
      name: 'Evening Rush',
      description: '',
      status: 'active',
      starts_at: null,
      ends_at: null,
      activated_at: null,
      completed_at: null,
      expected_attendance: null,
      owner_username: 'op-wall',
      created_by: 'admin',
      updated_by: 'admin',
      created_at: 1_760_000_000,
      updated_at: 1_760_000_000,
      bound_sessions: [],
    },
  ],
  'venue-2': [
    {
      id: 'event-2a',
      venue_id: 'venue-2',
      floor_id: 'floor-2a',
      version: 1,
      name: 'Keynote Opening',
      description: '',
      status: 'planned',
      starts_at: null,
      ends_at: null,
      activated_at: null,
      completed_at: null,
      expected_attendance: null,
      owner_username: 'op-wall',
      created_by: 'admin',
      updated_by: 'admin',
      created_at: 1_760_000_000,
      updated_at: 1_760_000_000,
      bound_sessions: [],
    },
  ],
};

const cam1 = makeRegisteredCamera('cam-1', 'North Turnstile', 'gate_north.mp4');
const cam2 = makeRegisteredCamera('cam-2', 'Expo Main Stage', 'expo_stage.mp4');

function cameraResponse(cameras: ManagedCamera[]): CameraListResponse {
  return {
    schema_version: 1,
    cameras,
    summary: {
      total: cameras.length,
      enabled: cameras.length,
      disabled: 0,
      active_monitoring: 0,
      streaming: 0,
      stale: 0,
      failed: 0,
      registered: cameras.length,
      unmonitored: 0,
    },
    admission: null,
    scheduler: null,
    resources: null,
  };
}

function renderWall(initialEntry: string) {
  return render(
    <ThemeProvider>
      <AuthProvider>
        <MemoryRouter initialEntries={[initialEntry]}>
          <LocationProbe />
          <MultiCameraWallPage />
        </MemoryRouter>
      </AuthProvider>
    </ThemeProvider>,
  );
}

describe('M9.10 Multi-Camera Wall Venue/Floor/Event Filter', () => {
  beforeEach(() => {
    setCsrf('csrf-wall-token');
  });

  afterEach(() => {
    setCsrf(null);
    vi.restoreAllMocks();
  });

  it('initializes dropdowns from URL params, updates loadCameras and URL search params on selection', async () => {
    const getSpy = vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeOperatorAccount() as never;
      if (url === '/api/venues') return { schema_version: 1, venues: venuesFixture } as never;

      const floorsMatch = url.match(/^\/api\/venues\/([^/]+)\/floors$/);
      if (floorsMatch) return (floorsByVenue[floorsMatch[1]] ?? []) as never;

      const eventsMatch = url.match(/^\/api\/venues\/([^/]+)\/events$/);
      if (eventsMatch) return (eventsByVenue[eventsMatch[1]] ?? []) as never;

      if (url.startsWith('/api/cameras?venue_id=venue-1&floor_id=floor-1&event_id=event-1')) {
        return cameraResponse([cam1]) as never;
      }
      if (url.startsWith('/api/cameras?venue_id=venue-2&floor_id=floor-2a&event_id=event-2a')) {
        return cameraResponse([cam2]) as never;
      }
      if (url.startsWith('/api/cameras?venue_id=venue-2&floor_id=floor-2a')) {
        return cameraResponse([cam2]) as never;
      }
      if (url.startsWith('/api/cameras?venue_id=venue-2')) {
        return cameraResponse([cam2]) as never;
      }
      if (url === '/api/cameras') {
        return cameraResponse([cam1, cam2]) as never;
      }
      throw new Error(`Unexpected GET ${url}`);
    });

    renderWall('/wall?venue_id=venue-1&floor_id=floor-1&event_id=event-1');

    // Initial loadCameras call uses URL venue_id, floor_id, and event_id
    await waitFor(() =>
      expect(getSpy).toHaveBeenCalledWith(
        '/api/cameras?venue_id=venue-1&floor_id=floor-1&event_id=event-1',
        expect.any(AbortSignal),
      ),
    );

    const venueSelect = await screen.findByLabelText('Filter wall by venue');
    const floorSelect = screen.getByLabelText('Filter wall by floor');
    const eventSelect = screen.getByLabelText('Filter wall by operational event');

    await waitFor(() => {
      expect(venueSelect).toHaveValue('venue-1');
      expect(floorSelect).toHaveValue('floor-1');
      expect(eventSelect).toHaveValue('event-1');
    });

    // Selecting venue-2 clears floor/event, updates URL, and triggers scoped loadCameras
    fireEvent.change(venueSelect, { target: { value: 'venue-2' } });
    await waitFor(() =>
      expect(getSpy).toHaveBeenCalledWith('/api/cameras?venue_id=venue-2', expect.any(AbortSignal)),
    );
    expect(screen.getByTestId('wall-location-probe')).toHaveTextContent('/wall?venue_id=venue-2');

    // Wait for venue-2 floors & events to populate, then select floor and event
    await screen.findByRole('option', { name: /Exhibition Floor/i });
    fireEvent.change(floorSelect, { target: { value: 'floor-2a' } });
    await waitFor(() =>
      expect(getSpy).toHaveBeenCalledWith(
        '/api/cameras?venue_id=venue-2&floor_id=floor-2a',
        expect.any(AbortSignal),
      ),
    );
    expect(screen.getByTestId('wall-location-probe')).toHaveTextContent(
      '/wall?venue_id=venue-2&floor_id=floor-2a',
    );

    fireEvent.change(eventSelect, { target: { value: 'event-2a' } });
    await waitFor(() =>
      expect(getSpy).toHaveBeenCalledWith(
        '/api/cameras?venue_id=venue-2&floor_id=floor-2a&event_id=event-2a',
        expect.any(AbortSignal),
      ),
    );
    expect(screen.getByTestId('wall-location-probe')).toHaveTextContent(
      '/wall?venue_id=venue-2&floor_id=floor-2a&event_id=event-2a',
    );

    // Clearing venue scope resets URL and calls unscoped /api/cameras
    fireEvent.change(venueSelect, { target: { value: '' } });
    await waitFor(() =>
      expect(getSpy).toHaveBeenCalledWith('/api/cameras', expect.any(AbortSignal)),
    );
    expect(screen.getByTestId('wall-location-probe')).toHaveTextContent('/wall');
  });

  it('remains fully functional when /api/venues returns an empty list', async () => {
    const getSpy = vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeOperatorAccount() as never;
      if (url === '/api/venues') return { schema_version: 1, venues: [] } as never;
      if (url === '/api/cameras') return cameraResponse([cam1, cam2]) as never;
      throw new Error(`Unexpected GET ${url}`);
    });

    renderWall('/wall');

    await waitFor(() =>
      expect(getSpy).toHaveBeenCalledWith('/api/cameras', expect.any(AbortSignal)),
    );

    const venueSelect = await screen.findByLabelText('Filter wall by venue');
    const floorSelect = screen.getByLabelText('Filter wall by floor');
    const eventSelect = screen.getByLabelText('Filter wall by operational event');

    expect(venueSelect).toHaveValue('');
    expect(floorSelect).toBeDisabled();
    expect(eventSelect).toBeDisabled();
    expect(await screen.findByText('North Turnstile')).toBeInTheDocument();
    expect(screen.getByText('Expo Main Stage')).toBeInTheDocument();

    // Search & quick filters still operate normally without any venues
    fireEvent.change(screen.getByLabelText('Search cameras by name, source, location, tag'), {
      target: { value: 'Expo' },
    });
    expect(screen.getByText('Expo Main Stage')).toBeInTheDocument();
    expect(screen.queryByText('North Turnstile')).not.toBeInTheDocument();
  });
});
