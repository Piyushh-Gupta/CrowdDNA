import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import * as alerts from '../alerts/api';
import type { AlertRule } from '../alerts/types';
import * as cameras from '../cameras/api';
import * as venues from '../venues/api';
import * as queue from './api';
import type { QueueDefinition, QueueSample, QueueSessionRef, QueueSessionReport } from './api';
import QueueWorkspace from './QueueWorkspace';

const auth = vi.hoisted(() => ({ role: 'admin' }));
vi.mock('../../providers/AuthProvider', () => ({ useAuth: () => ({ account: { username: 'owner', role: auth.role } }) }));

const camera = (id: string): cameras.ManagedCamera => ({
  id, version: 1, display_name: `Camera ${id}`, source_id: `source-${id}`, source_kind: 'replay', source_available: true,
  location: '', tags: [], description: '', enabled: true, status: 'registered', connectivity_status: 'unverified',
  config: cameras.DEFAULT_CAMERA_CONFIG, owner_username: 'owner', created_by: 'owner', updated_by: 'owner',
  created_at: 100, updated_at: 100, last_session_id: null, last_observed_at: null,
  last_error: null, last_test: null,
  diagnostics: { session_id: null, active_session_id: null, session_state: null, source_fps: null, analyzed_fps: null,
    receipt_fps: null, fresh: false, age_ms: null, latency_ms: null, inference_ms: null, scheduler_wait_ms: null,
    captured_frames: 0, analyzed_frames: 0, dropped_frames: 0, expired_before_analysis: 0, overwritten_before_analysis: 0,
    last_observed_at: null, last_error: null, recording_enabled: true, recording_exports_ready: false },
});

const definition: QueueDefinition = {
  id: 'queue-a', camera_id: 'a', source_id: 'source-a', name: 'North queue', revision: 2,
  venue_id: null, floor_id: null, event_id: null, created_at: 100, created_by: 'owner', retired: false,
  entry_direction: 'forward', exit_direction: 'reverse', service_direction: 'forward',
  region: { kind: 'zone', name: 'Queue region', id: 'zone', capacity: 0, restricted: false, points: [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]] },
  entry_gate: { kind: 'line', name: 'Entry gate', id: 'entry', points: [[0.1, 0.1], [0.3, 0.1]] },
  exit_gate: { kind: 'line', name: 'Exit gate', id: 'exit', points: [[0.8, 0.1], [0.8, 0.3]] },
  service_gate: null,
};
const original = { ...definition, revision: 1, region: { ...definition.region, points: [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8]] as const } };
const session: QueueSessionRef = { session_id: 'old', revision: 1, status: 'finished', recording_available: true, started_at: 100, updated_at: 140 };
const prior: QueueSessionRef = { ...session, session_id: 'newer', revision: 2, recording_available: false, started_at: 200, updated_at: 240 };
const sample: QueueSample = {
  epoch: 1, source_frame_index: 22, timestamp_s: 4, media_us: null, valid: true, gap_before: true, occupancy: 2,
  estimated_queue_length: 2, arrivals: 2, services: null, exits: 1, arrival_rate_per_min: null, service_rate_per_min: null,
  throughput_per_min: null, connected_span_s: 4, growth_per_min: null, observed_wait_count: 1, observed_wait_mean_s: 3,
  censored_wait_count: 1, active_wait_count: 0, estimated_wait_s: null,
};
const report = (row: QueueSessionRef): QueueSessionReport => ({
  ...row, definition: row.revision === 1 ? original : definition,
  summary: sample, clock: 'source_time', measurement_status: 'observed', limits: {}, series: [sample],
  events: [{ id: 'censor', kind: 'wait_censored', timestamp_s: 4, media_us: null, epoch: 1,
    source_frame_index: 22, track_id: 2, wait_s: null, reason: 'observation_gap' }],
});

function open(path = '/queues') {
  return render(<MemoryRouter initialEntries={[path]}><QueueWorkspace /></MemoryRouter>);
}

function draw(label: string, vertices: [number, number][]) {
  fireEvent.click(screen.getByRole('button', { name: `Draw ${label}` }));
  for (const [x, y] of vertices) {
    fireEvent.change(screen.getByLabelText('Horizontal (%)'), { target: { value: String(x) } });
    fireEvent.change(screen.getByLabelText('Vertical (%)'), { target: { value: String(y) } });
    fireEvent.click(screen.getByRole('button', { name: 'Add coordinate' }));
  }
  fireEvent.click(screen.getByRole('button', { name: 'Use geometry' }));
}

beforeEach(() => {
  auth.role = 'admin';
  vi.spyOn(cameras, 'loadCameras').mockResolvedValue({ cameras: [camera('a'), camera('b')] } as cameras.CameraListResponse);
  vi.spyOn(queue, 'listQueues').mockImplementation(async id => ({ queues: id === 'a' ? [definition] : [] }));
  vi.spyOn(queue, 'queueSessions').mockResolvedValue({ sessions: [prior, session] });
  vi.spyOn(queue, 'queueReport').mockImplementation(async (_id, row) => report(row.revision === 1 ? session : prior));
  vi.spyOn(queue, 'queueRevisions').mockResolvedValue({ revisions: [definition, original] });
  vi.spyOn(alerts, 'listAlertRules').mockResolvedValue([]);
  vi.spyOn(venues, 'listVenues').mockResolvedValue([]);
});
afterEach(() => vi.restoreAllMocks());

describe('M9.13 queue intelligence', () => {
  it('submits keyboard-drawn camera geometry through queue enrollment', async () => {
    vi.spyOn(queue, 'listQueues').mockResolvedValue({ queues: [] });
    const persist = vi.spyOn(queue, 'persistQueue').mockImplementation(async payload => ({ ...definition, ...payload }));
    open();

    fireEvent.click(await screen.findByRole('button', { name: 'New queue' }));
    fireEvent.change(screen.getByLabelText('Queue name'), { target: { value: 'Entrance queue' } });
    draw('queue region', [[10, 10], [80, 10], [80, 90]]);
    draw('entry gate', [[20, 20], [45, 20]]);
    draw('exit gate', [[65, 20], [65, 65]]);
    fireEvent.change(screen.getByLabelText('Exit gate direction'), { target: { value: 'reverse' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save queue revision' }));

    await waitFor(() => expect(persist).toHaveBeenCalledWith(expect.objectContaining({
      name: 'Entrance queue', camera_id: 'a', service_gate: null, service_direction: 'forward', exit_direction: 'reverse',
      region: expect.objectContaining({ kind: 'zone', points: [[0.1, 0.1], [0.8, 0.1], [0.8, 0.9]] }),
    }), undefined));
    expect(await screen.findByText('Queue revision saved for the next camera session.')).toBeVisible();
  });

  it('keeps archived geometry and exports pinned to the measured revision', async () => {
    open('/queues?camera=a&queue=queue-a');
    const sessionSelect = await screen.findByLabelText('Queue session');
    await within(sessionSelect).findByRole('option', { name: /rev 1/ });
    fireEvent.change(sessionSelect, { target: { value: 'old:1' } });
    const video = await screen.findByLabelText('Queue evidence recording');
    fireEvent.loadedMetadata(video);
    expect(screen.getByRole('img', { name: 'Queue geometry over footage' }).querySelector('polygon'))
      .toHaveAttribute('points', '200,200 800,200 800,800');
    expect(screen.getByRole('link', { name: 'Export CSV' })).toHaveAttribute('href', expect.stringContaining('/old.csv?revision=1'));
    expect(screen.getByRole('link', { name: 'Export JSON' })).toHaveAttribute('href', expect.stringContaining('/old.json?revision=1'));
    expect(screen.getByText('No synced frame')).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Seek video' })).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Compare session'), { target: { value: 'newer:2' } });
    expect(await screen.findByText(/sessions used different geometry revisions/)).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Definition history' }));
    expect(await screen.findByText(/Revision 2 · North queue/)).toBeVisible();
  });

  it('discards a delayed queue response after the camera selection changes', async () => {
    let lateResponse!: (data: QueueSessionReport) => void;
    vi.spyOn(queue, 'queueReport').mockReturnValue(new Promise(resolve => { lateResponse = resolve; }));
    open();
    const sessionSelect = await screen.findByLabelText('Queue session');
    await within(sessionSelect).findByRole('option', { name: /rev 1/ });
    fireEvent.change(sessionSelect, { target: { value: 'old:1' } });
    await waitFor(() => expect(queue.queueReport).toHaveBeenCalled());
    fireEvent.change(screen.getByLabelText('Queue camera'), { target: { value: 'b' } });
    await act(async () => lateResponse(report(session)));

    expect(screen.queryByLabelText('Queue evidence recording')).not.toBeInTheDocument();
    expect(screen.queryByRole('link', { name: 'Export CSV' })).not.toBeInTheDocument();
    expect(within(screen.getByLabelText('Queue camera evidence')).getByText('Camera b')).toBeVisible();
  });

  it('withholds old-source video from the editor while preserving its historical evidence', async () => {
    vi.spyOn(cameras, 'loadCameras').mockResolvedValue({
      cameras: [{ ...camera('a'), source_id: 'replacement-source' }],
    } as cameras.CameraListResponse);
    open('/queues?camera=a&queue=queue-a');
    const sessionSelect = await screen.findByLabelText('Queue session');
    await within(sessionSelect).findByRole('option', { name: /rev 1/ });
    fireEvent.change(sessionSelect, { target: { value: 'old:1' } });
    expect(await screen.findByLabelText('Queue evidence recording')).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Edit queue' }));
    expect(screen.queryByLabelText('Queue evidence recording')).not.toBeInTheDocument();
    expect(screen.getByText(/historical recording came from another source/)).toBeVisible();
  });

  it('identifies a paused run’s retained readings as last observed', async () => {
    const base = camera('a');
    vi.spyOn(cameras, 'loadCameras').mockResolvedValue({ cameras: [{ ...base, status: 'paused',
      diagnostics: { ...base.diagnostics, active_session_id: session.session_id, session_state: 'paused' } }],
    } as cameras.CameraListResponse);
    vi.spyOn(queue, 'queueSessions').mockResolvedValue({ sessions: [{ ...session, status: 'active' }] });
    vi.spyOn(queue, 'queueReport').mockResolvedValue({ ...report(session), status: 'active', runtime_state: 'paused' });
    open('/queues?camera=a&queue=queue-a');
    expect(await screen.findByText('Last observed measurements. Current camera observations are unavailable.')).toBeVisible();
    expect(screen.getByText(/last measurement 4.00 s/)).toBeVisible();
  });

  it('creates only camera queue occupancy thresholds and withholds viewer mutations', async () => {
    const mutate = vi.spyOn(alerts, 'createAlertRule').mockResolvedValue({} as AlertRule);
    const view = open();
    await screen.findByText(/camera settings make queue alerts ineligible/);
    fireEvent.change(screen.getByLabelText('Rule name'), { target: { value: 'Queue occupancy threshold' } });
    fireEvent.change(screen.getByLabelText('People at or above'), { target: { value: '6' } });
    fireEvent.click(screen.getByRole('button', { name: 'Add queue threshold' }));
    await waitFor(() => expect(mutate).toHaveBeenCalledWith(expect.objectContaining({
      camera_id: 'a', queue_id: 'queue-a', scope_kind: 'camera', metric_kind: 'queue_occupancy', threshold_value: 6,
    })));
    view.unmount();
    auth.role = 'viewer';
    open();
    await screen.findByText('Queue thresholds');
    expect(screen.queryByRole('button', { name: 'New queue' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Start camera' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Add queue threshold' })).not.toBeInTheDocument();
  });
});
