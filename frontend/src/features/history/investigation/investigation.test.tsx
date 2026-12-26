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
