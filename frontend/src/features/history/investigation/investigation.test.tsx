import { fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import * as cameras from '../../cameras/api';
import * as venues from '../../venues/api';
import * as investigation from './api';
import type { InvestigationDetail, InvestigationEvent } from './api';
import InvestigationWorkspace from './InvestigationWorkspace';

vi.mock('../../../providers/AuthProvider', () => ({ useAuth: () => ({ account: { role: 'viewer' } }) }));
vi.mock('../../product/spatialPlayback', () => ({ useSpatialPlayback: () => undefined }));

const summary: InvestigationEvent = {
  id: 'event-1', kind: 'incident', title: 'Recorded threshold event', severity: 'warning',
  artifact_kind: 'live', artifact_id: 'session-1', occurred_at: 100, source_time_s: 4,
  media_time_s: null, evidence_classification: 'validated_measurement_rule', details: {},
  incident_id: 'event-1', queue_id: null, queue_revision: null,
};

function archive(events: InvestigationEvent[]): InvestigationDetail {
  return {
    artifact: {
      id: 'session-1', kind: 'live', title: 'Retained recording', status: 'stopped', created_at: 90,
      ended_at: 110, camera_id: 'camera-1', venue_id: null, floor_id: null, event_id: null, media_state: 'ready',
    },
    media: { state: 'ready', mapping_state: 'verified', url: '/api/live/sessions/session-1/export/mp4' },
    timeline: [], geometry_revisions: [], gate_revisions: [], events,
    linked_evidence: { queue_reports: [], predictive_url: null, operational_url: null },
    comparison: null, limitations: [], has_more: false, next_start_s: null,
  };
}

async function openEvent(events: InvestigationEvent[]) {
  const paging = { limit: 25, offset: 0, has_more: false };
  vi.spyOn(cameras, 'loadCameras').mockResolvedValue({
    schema_version: 1, cameras: [], admission: null, scheduler: null, resources: null,
    summary: { total: 0, enabled: 0, disabled: 0, active_monitoring: 0,
      streaming: 0, stale: 0, failed: 0, registered: 0, unmonitored: 0 },
  });
  vi.spyOn(venues, 'listVenues').mockResolvedValue([]);
  vi.spyOn(investigation, 'listInvestigationArtifacts').mockResolvedValue({ ...paging, artifacts: [] });
  vi.spyOn(investigation, 'listInvestigationEvents').mockResolvedValue({ ...paging, events: [summary] });
  vi.spyOn(investigation, 'investigationDetail').mockResolvedValue(archive(events));
  vi.spyOn(investigation, 'listEvidenceAnnotations').mockResolvedValue({ annotations: [] });

  render(<MemoryRouter><InvestigationWorkspace /></MemoryRouter>);
  fireEvent.click(screen.getByRole('button', { name: 'Events' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Open event' }));
  return screen.findByRole('region', { name: 'Selected event evidence' });
}

afterEach(() => vi.restoreAllMocks());

it('seeks to the verified media position for the selected inventory event', async () => {
  const evidence = await openEvent([
    { ...summary, kind: 'queue', media_time_s: 9 },
    { ...summary, media_time_s: 3.25 },
  ]);
  const video = screen.getByLabelText<HTMLVideoElement>('Investigation source video');
  Object.defineProperty(video, 'duration', { value: 20 });
  fireEvent.click(within(evidence).getByRole('button', { name: 'Seek event in recording' }));

  expect(video.currentTime).toBe(3.25);
});

it('keeps the inventory evidence without offering a seek when the event is absent from detail', async () => {
  const evidence = await openEvent([{ ...summary, id: 'event-2', media_time_s: 9 }]);

  expect(within(evidence).getByText('Recorded threshold event')).toBeVisible();
  expect(within(evidence).getByRole('link', { name: 'Open incident' })).toHaveAttribute('href', '/logs?incident=event-1');
  expect(within(evidence).queryByRole('button', { name: 'Seek event in recording' })).not.toBeInTheDocument();
});

it('displays event search coverage disclosure and queue event provenance in inventory mode', async () => {
  const paging = { limit: 25, offset: 0, has_more: false };
  const queueEvent: InvestigationEvent = {
    id: 'queue-ev-1', kind: 'queue', title: 'North Queue · Wait observed', severity: 'info',
    artifact_kind: 'live', artifact_id: 'session-1', occurred_at: 120, source_time_s: 6.5,
    media_time_s: null, evidence_classification: 'queue_measurement', details: { wait_s: 4.2 },
    incident_id: null, queue_id: 'queue-1', queue_revision: 3,
  };
  vi.spyOn(cameras, 'loadCameras').mockResolvedValue({
    schema_version: 1, cameras: [], admission: null, scheduler: null, resources: null,
    summary: { total: 0, enabled: 0, disabled: 0, active_monitoring: 0,
      streaming: 0, stale: 0, failed: 0, registered: 0, unmonitored: 0 },
  });
  vi.spyOn(venues, 'listVenues').mockResolvedValue([]);
  vi.spyOn(investigation, 'listInvestigationArtifacts').mockResolvedValue({ ...paging, artifacts: [] });
  vi.spyOn(investigation, 'listInvestigationEvents').mockResolvedValue({
    ...paging,
    events: [queueEvent],
    search_coverage: {
      exhaustive: false,
      included_sources: [
        { source: 'alert_incidents', label: 'Persisted alert incidents', description: 'Alerts' },
        { source: 'queue_measurements', label: 'Retained queue measurement events', description: 'Queues' },
      ],
      excluded_sources: [
        { source: 'retrospective_anomalies', label: 'Unindexed retrospective anomalies', description: 'Per-artifact only' },
      ],
      disclosure: 'Global event search is not exhaustive across unindexed retrospective anomalies.',
    },
  });

  render(<MemoryRouter><InvestigationWorkspace /></MemoryRouter>);
  fireEvent.click(screen.getByRole('button', { name: 'Events' }));

  const coverage = await screen.findByRole('note', { name: 'Event search coverage' });
  expect(within(coverage).getByText(/not exhaustive across unindexed retrospective anomalies/i)).toBeVisible();
  expect(within(coverage).getByText(/Retained queue measurement events/i)).toBeVisible();
  expect(await screen.findByText('North Queue · Wait observed')).toBeVisible();
  expect(screen.getByText(/queue rev 3/i)).toBeVisible();
});

it('shows per-point occupancy basis, highlights continuity breaks, and rejects cross-basis comparisons', async () => {
  const paging = { limit: 25, offset: 0, has_more: false };
  const primaryArtifact = {
    id: 'session-1', kind: 'live' as const, title: 'Primary Session', status: 'completed', created_at: 90,
    ended_at: 110, camera_id: 'camera-1', venue_id: null, floor_id: null, event_id: null, media_state: 'ready' as const,
  };
  const peerArtifact = {
    ...primaryArtifact, id: 'session-2', title: 'Peer Session',
  };
  const primaryDetail: InvestigationDetail = {
    ...archive([]),
    artifact: primaryArtifact,
    source_clock: 'session_receipt',
    counting_mode: 'hybrid',
    measurement_provenance: {
      source_clock: 'session_receipt',
      counting_mode: 'hybrid',
      observed_bases: ['active_tracks', 'density_assisted'],
      basis_transitions: [{ source_time_s: 2.0, source_frame_index: 2, from_basis: 'active_tracks', to_basis: 'density_assisted' }],
      mixed_basis: true,
    },
    timeline: [
      {
        source_frame_index: 1, source_time_s: 1.0, media_time_s: 0.0, epoch: 1,
        occupancy: 5, occupancy_basis: 'active_tracks', valid: true, gap_before: true, geometry_revision: 1,
      },
      {
        source_frame_index: 2, source_time_s: 2.0, media_time_s: 1.0, epoch: 1,
        occupancy: 14, occupancy_basis: 'density_assisted', basis_transition: 'active_tracks->density_assisted',
        valid: true, gap_before: true, geometry_revision: 1,
      },
    ],
    comparison: {
      available: false,
      withheld_reason: 'Comparison withheld: window mixes multiple occupancy measurement bases (active_tracks, density_assisted).',
      counting_mode: 'hybrid',
      observed_bases: ['active_tracks', 'density_assisted'],
      compatibility_key: null,
    },
  };
  const peerDetail: InvestigationDetail = {
    ...archive([]),
    artifact: peerArtifact,
    source_clock: 'session_receipt',
    counting_mode: 'discrete_tracking',
    timeline: [
      {
        source_frame_index: 1, source_time_s: 1.0, media_time_s: 0.0, epoch: 1,
        occupancy: 6, occupancy_basis: 'active_tracks', valid: true, gap_before: true, geometry_revision: 1,
      },
    ],
    comparison: {
      available: true,
      value_kind: 'estimated_occupancy',
      unit: 'people',
      scope_kind: 'scene',
      counting_mode: 'discrete_tracking',
      coverage: 'retained_observation_window',
      occupancy_basis: 'active_tracks',
      observed_bases: ['active_tracks'],
      compatibility_key: 'live:camera-1:src:discrete_tracking:active_tracks',
    },
  };

  vi.spyOn(cameras, 'loadCameras').mockResolvedValue({
    schema_version: 1, cameras: [], admission: null, scheduler: null, resources: null,
    summary: { total: 0, enabled: 0, disabled: 0, active_monitoring: 0,
      streaming: 0, stale: 0, failed: 0, registered: 0, unmonitored: 0 },
  });
  vi.spyOn(venues, 'listVenues').mockResolvedValue([]);
  vi.spyOn(investigation, 'listInvestigationArtifacts').mockResolvedValue({
    ...paging, artifacts: [primaryArtifact, peerArtifact],
  });
  vi.spyOn(investigation, 'listInvestigationEvents').mockResolvedValue({ ...paging, events: [] });
  vi.spyOn(investigation, 'investigationDetail').mockImplementation(async ref => (
    ref.id === 'session-1' ? primaryDetail : peerDetail
  ));
  vi.spyOn(investigation, 'listEvidenceAnnotations').mockResolvedValue({ annotations: [] });

  render(<MemoryRouter><InvestigationWorkspace /></MemoryRouter>);
  const investigateButtons = await screen.findAllByRole('button', { name: 'Investigate' });
  fireEvent.click(investigateButtons[0]);

  const timeline = await screen.findByRole('region', { name: 'Observation timeline' });
  expect(within(timeline).getByRole('columnheader', { name: 'Basis' })).toBeVisible();
  expect(within(timeline).getByText('active tracks')).toBeVisible();
  expect(within(timeline).getByText('density assisted')).toBeVisible();
  expect(within(timeline).getByText(/Continuity break · active tracks → density assisted/i)).toBeVisible();

  const compareButtons = screen.getAllByRole('button', { name: 'Compare' });
  fireEvent.click(compareButtons[1]);

  const comparison = await screen.findByRole('region', { name: 'Historical comparison' });
  expect(within(comparison).getByRole('status')).toHaveTextContent(/mixes multiple occupancy measurement bases/i);
});
