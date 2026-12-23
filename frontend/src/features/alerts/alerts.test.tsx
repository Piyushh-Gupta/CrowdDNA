import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../../api/client';
import { AuthProvider, type Account } from '../../providers/AuthProvider';
import { ThemeProvider } from '../../providers/ThemeProvider';
import { ProductEvents, ProductShell } from '../product/Product';
import * as alertsApi from './api';
import { AlertRulesPanel } from './components/AlertRulesPanel';
import { IncidentAnalyticsPanel } from './components/IncidentAnalyticsPanel';
import { IncidentInboxPanel } from './components/IncidentInboxPanel';
import type { AlertIncident, AlertRule } from './types';

function makeAccount(role: Account['role']): Account {
  return {
    username: role === 'admin' ? 'admin' : role === 'operator' ? 'operator-a' : 'viewer-a',
    role,
    expires_at: Math.floor(Date.now() / 1000) + 3600,
    csrf: 'csrf-token',
  };
}

function renderWithAuth(
  node: React.ReactNode,
  initialEntries: string[] = ['/logs?tab=inbox'],
) {
  return render(
    <ThemeProvider>
      <AuthProvider>
        <MemoryRouter initialEntries={initialEntries}>{node}</MemoryRouter>
      </AuthProvider>
    </ThemeProvider>,
  );
}

const sampleIncidents: AlertIncident[] = [
  {
    id: 'inc-exp-1',
    source_kind: 'rule_trigger',
    ops_kind: null,
    ops_artifact: null,
    ops_incident_id: null,
    ops_run_id: null,
    rule_id: 'rule-1',
    rule_version: 1,
    correlated_group_id: null,
    dedup_key: 'rule-1:cam-1:scene',
    occurrence_count: 3,
    evidence_classification: 'experimental_indicator',
    status: 'open',
    severity: 'warning',
    title: 'Experimental Concentration Elevation',
    summary: 'Experimental indicator HIGH triggered rule.',
    resolution_reason: '',
    owner_username: 'operator-a',
    assigned_to: null,
    camera_id: 'cam-1',
    camera_name: 'Concourse North',
    session_id: 'sess-1',
    job_id: null,
    venue_id: 'venue-1',
    venue_name: 'Central Concourse',
    floor_id: null,
    event_id: null,
    zone_id: null,
    zone_name: 'Gate A',
    geometry_revision: 1,
    frame_index: 42,
    timestamp_s: 12.5,
    captured_at: 1_760_000_100,
    calibrated: false,
    metric_kind: 'experimental_indicator',
    metric_value: null,
    observed_state: 'HIGH',
    evidence_details: {},
    acknowledged_at: null,
    resolved_at: null,
    first_response_s: null,
    resolution_s: null,
    created_by: 'system',
    updated_by: 'system',
    created_at: 1_760_000_100,
    updated_at: 1_760_000_110,
    last_seen_at: 1_760_000_110,
    experimental_notice:
      'Experimental indicator alert: behavioral risk classifications remain unvalidated against external human ground truth.',
    drilldown: {
      monitoring_url: '/monitoring?session=sess-1',
      analytics_url: '/analytics?session=sess-1',
      report_url: '/reports?session=sess-1',
      wall_url: '/wall?camera=cam-1',
      venue_url: '/venues?venue=venue-1',
      ops_evidence_url: null,
    },
    audit_trail: [
      {
        id: 1,
        action: 'triggered',
        actor: 'system',
        from_status: null,
        to_status: 'open',
        note: 'Initial trigger',
        metadata: {},
        recorded_at: 1_760_000_100,
      },
    ],
  },
  {
    id: 'inc-corr-1',
    source_kind: 'correlated_promotion',
    ops_kind: null,
    ops_artifact: null,
    ops_incident_id: null,
    ops_run_id: null,
    rule_id: null,
    rule_version: null,
    correlated_group_id: 'corr-1',
    dedup_key: null,
    occurrence_count: 1,
    evidence_classification: 'correlated_temporal_evidence',
    status: 'acknowledged',
    severity: 'critical',
    title: 'Concurrent Gate Surge',
    summary: 'Correlated across two camera timestamps.',
    resolution_reason: '',
    owner_username: 'operator-a',
    assigned_to: 'operator-a',
    camera_id: 'cam-1',
    camera_name: 'Concourse North',
    session_id: null,
    job_id: null,
    venue_id: null,
    venue_name: null,
    floor_id: null,
    event_id: null,
    zone_id: null,
    zone_name: null,
    geometry_revision: null,
    frame_index: null,
    timestamp_s: null,
    captured_at: 1_760_000_200,
    calibrated: null,
    metric_kind: null,
    metric_value: null,
    observed_state: null,
    evidence_details: {},
    acknowledged_at: 1_760_000_220,
    resolved_at: null,
    first_response_s: 20,
    resolution_s: null,
    created_by: 'operator-a',
    updated_by: 'operator-a',
    created_at: 1_760_000_200,
    updated_at: 1_760_000_220,
    last_seen_at: 1_760_000_200,
    experimental_notice: null,
    drilldown: {
      monitoring_url: '/wall?camera=cam-1',
      analytics_url: null,
      report_url: null,
      wall_url: '/wall?camera=cam-1',
      venue_url: null,
      ops_evidence_url: null,
    },
    audit_trail: [],
  },
];

describe('M9.11 Alerts & Incident Management UI', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('distinguishes experimental and correlated evidence, validates resolution reason, and enforces viewer read-only mode in IncidentInboxPanel', async () => {
    let activeRole: Account['role'] = 'operator';
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount(activeRole) as never;
      if (url.startsWith('/api/cameras')) {
        return { cameras: [{ id: 'cam-1', display_name: 'Concourse North' }] } as never;
      }
      if (url.startsWith('/api/venues')) {
        return { venues: [{ id: 'venue-1', name: 'Central Concourse' }] } as never;
      }
      return [] as never;
    });
    vi.spyOn(alertsApi, 'listIncidents').mockResolvedValue({
      total: 2,
      limit: 100,
      offset: 0,
      disclosures: ['Experimental indicator alert: unvalidated against ground truth.'],
      items: sampleIncidents,
    });
    vi.spyOn(alertsApi, 'getIncident').mockImplementation(async (id: string) => {
      return sampleIncidents.find((i) => i.id === id) ?? sampleIncidents[0];
    });
    const transitionSpy = vi.spyOn(alertsApi, 'transitionIncident').mockResolvedValue({
      ...sampleIncidents[0],
      status: 'resolved',
      resolution_reason: 'Cleared crowd flow',
      resolution_s: 45,
    });

    const { unmount } = renderWithAuth(<IncidentInboxPanel />);

    expect(await screen.findAllByText(/Experimental Concentration Elevation/i)).not.toHaveLength(0);
    expect(screen.getAllByText(/Experimental indicator \(Unvalidated\)/i).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/Correlated temporal evidence/i).length).toBeGreaterThan(0);

    // Resolving without a reason shows validation notice without calling API
    const resolveBtn = await screen.findByRole('button', { name: /^Resolve$/i });
    fireEvent.click(resolveBtn);
    expect(screen.getByText(/Provide a resolution reason/i)).toBeInTheDocument();
    expect(transitionSpy).not.toHaveBeenCalled();

    // Provide resolution reason and resolve
    fireEvent.change(screen.getByLabelText(/Resolution \/ dismissal reason/i), {
      target: { value: 'Cleared crowd flow' },
    });
    fireEvent.click(screen.getByRole('button', { name: /^Resolve$/i }));
    await waitFor(() =>
      expect(transitionSpy).toHaveBeenCalledWith('inc-exp-1', {
        target_status: 'resolved',
        resolution_reason: 'Cleared crowd flow',
      }),
    );
    unmount();

    // Viewer sees strictly read-only drawer
    activeRole = 'viewer';
    renderWithAuth(<IncidentInboxPanel />);
    expect(await screen.findByText(/Read-only viewer role/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /^Resolve$/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Log confirmed incident/i })).not.toBeInTheDocument();
  });

  it('creates alert rules and surfaces experimental notice on experimental_indicator selection', async () => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
      if (url.startsWith('/api/cameras')) {
        return { cameras: [{ id: 'cam-1', display_name: 'Concourse North' }] } as never;
      }
      if (url.startsWith('/api/venues')) {
        return { venues: [] } as never;
      }
      return [] as never;
    });
    const rule: AlertRule = {
      id: 'rule-1',
      version: 1,
      name: 'Concourse Occupancy',
      description: '',
      enabled: true,
      scope_kind: 'camera',
      camera_id: 'cam-1',
      venue_id: null,
      floor_id: null,
      event_id: null,
      zone_id: null,
      zone_name: '',
      metric_kind: 'estimated_count',
      operator: 'gte',
      threshold_value: 20,
      threshold_states: [],
      indicator_id: null,
      severity: 'warning',
      persistence_s: 2,
      hysteresis_delta: 2,
      cooldown_s: 30,
      dedup_window_s: 60,
      requires_calibration: false,
      experimental_notice: null,
      owner_username: 'operator-a',
      created_by: 'operator-a',
      updated_by: 'operator-a',
      created_at: 1_760_000_000,
      updated_at: 1_760_000_000,
    };
    vi.spyOn(alertsApi, 'listAlertRules').mockResolvedValue([rule]);
    const createSpy = vi.spyOn(alertsApi, 'createAlertRule').mockResolvedValue(rule);

    renderWithAuth(<AlertRulesPanel />);
    expect(await screen.findByText('Concourse Occupancy')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Create alert rule/i }));
    fireEvent.change(screen.getByLabelText(/Metric/i), {
      target: { value: 'experimental_indicator' },
    });
    expect(
      screen.getByText(/unvalidated against external human ground truth/i),
    ).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/Rule name/i), {
      target: { value: 'Experimental Queue Check' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Save rule/i }));
    await waitFor(() => expect(createSpy).toHaveBeenCalled());
  });

  it('displays dashes when analytics response samples are empty and saves notification preferences', async () => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
      return [] as never;
    });
    vi.spyOn(alertsApi, 'getIncidentAnalytics').mockResolvedValue({
      total_incidents: 0,
      open_count: 0,
      acknowledged_count: 0,
      investigating_count: 0,
      resolved_count: 0,
      dismissed_count: 0,
      by_severity: { critical: 0, warning: 0, info: 0 },
      by_classification: {},
      response_sample_count: 0,
      resolved_sample_count: 0,
      mean_ack_s: null,
      median_ack_s: null,
      p95_ack_s: null,
      mean_resolve_s: null,
      median_resolve_s: null,
      disclosures: ['Response-time metrics omit incidents without logged transitions.'],
    });
    vi.spyOn(alertsApi, 'getNotificationPreferences').mockResolvedValue({
      username: 'operator-a',
      updated_at: 1_760_000_000,
      min_severity: 'warning',
      enabled_classifications: ['validated_measurement_rule', 'operator_confirmed_incident'],
      include_experimental: false,
      muted_camera_ids: [],
      muted_venue_ids: [],
      quiet_hours_enabled: false,
      desktop_badge_enabled: true,
    });
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(
        JSON.stringify({
          username: 'operator-a',
          updated_at: 1_760_000_500,
          min_severity: 'warning',
          enabled_classifications: ['validated_measurement_rule', 'operator_confirmed_incident'],
          include_experimental: true,
          muted_camera_ids: [],
          muted_venue_ids: [],
          quiet_hours_enabled: false,
          desktop_badge_enabled: true,
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      ),
    );

    renderWithAuth(<IncidentAnalyticsPanel />);
    await screen.findByText('Total incidents');
    expect(screen.getAllByText('—').length).toBeGreaterThanOrEqual(3);

    fireEvent.click(screen.getByLabelText(/Opt in to experimental indicator notifications/i));
    fireEvent.click(screen.getByRole('button', { name: /Save preferences/i }));
    await waitFor(() => expect(fetchSpy).toHaveBeenCalled());
    const sentBody = JSON.parse(String(fetchSpy.mock.calls[0][1]?.body ?? '{}'));
    expect(sentBody).not.toHaveProperty('username');
    expect(sentBody).not.toHaveProperty('updated_at');
    expect(sentBody.include_experimental).toBe(true);
  });

  it('renders NotificationBell unread badge and opens deep-linked incident in ProductEvents', async () => {
    vi.spyOn(alertsApi, 'listNotifications').mockResolvedValue({
      unread_count: 1,
      items: [
        {
          id: 'notif-1',
          incident_id: 'inc-exp-1',
          severity: 'warning',
          evidence_classification: 'experimental_indicator',
          title: 'Experimental Concentration Elevation',
          summary: 'Zone Gate A elevation persisted.',
          read: false,
          created_at: 1_760_000_100,
          read_at: null,
          incident_status: 'open',
          camera_id: 'cam-1',
          venue_id: null,
          experimental_notice: null,
        },
      ],
    });
    vi.spyOn(alertsApi, 'markAllNotificationsRead').mockResolvedValue({ marked_read: 1 });
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
      return [] as never;
    });
    vi.spyOn(alertsApi, 'listIncidents').mockResolvedValue({
      total: 1,
      limit: 100,
      offset: 0,
      disclosures: [],
      items: [sampleIncidents[0]],
    });
    vi.spyOn(alertsApi, 'getIncident').mockResolvedValue(sampleIncidents[0]);

    renderWithAuth(
      <Routes>
        <Route
          path="/logs"
          element={
            <ProductShell>
              <ProductEvents />
            </ProductShell>
          }
        />
      </Routes>,
      ['/logs?incident=inc-exp-1'],
    );

    expect(await screen.findByTestId('notification-unread-badge')).toHaveTextContent('1');
    expect(await screen.findByTestId('incident-inbox-panel')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Notifications \(1 unread\)/i }));
    expect(await screen.findByText(/Zone Gate A elevation persisted/i)).toBeInTheDocument();
  });
});
