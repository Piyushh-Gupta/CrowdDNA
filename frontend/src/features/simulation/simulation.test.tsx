import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { QueryProvider } from '../../providers/QueryProvider';
import * as venueApi from '../venues/api';
import * as api from './api';
import type { Scenario, SimulationRun, SimulationResult } from './api';
import { newScenario } from './simulationFields';
import SimulationWorkspace from './SimulationWorkspace';

const account = vi.hoisted(() => ({ username: 'review-operator', role: 'operator', expires_at: 1, csrf: 'test-token' }));
vi.mock('../../providers/AuthProvider', () => ({ useAuth: () => ({ account }) }));

const scenario: Scenario = {
  ...newScenario(), id: 'scenario-one', name: 'Hall layout', revision: 1,
  created_at: 1, updated_at: 1, artifact_kind: 'synthetic_simulation',
};

const result: SimulationResult = {
  evidence_kind: 'synthetic_simulation', engine: 'PySocialForce', assumptions: ['Assumed rectangle'],
  frames: [
    { time_s: 0, agents: [{ id: 1, x_m: .75, y_m: 4 }], occupancy: 1, density_people_per_m2: .01,
      arrivals_total: 1, exits_total: 0, served_total: 0, queue_length: 0, mean_speed_mps: 1.3, slow_fraction: 0 },
    { time_s: .5, agents: [{ id: 1, x_m: 1.4, y_m: 4 }], occupancy: 1, density_people_per_m2: .01,
      arrivals_total: 1, exits_total: 0, served_total: 0, queue_length: 0, mean_speed_mps: 1.3, slow_fraction: 0 },
  ],
  summary: { spawned_total: 1, exited_total: 0, remaining: 1, peak_occupancy: 1, peak_density_people_per_m2: .01,
    average_exit_rate_per_minute: 0, peak_queue_length: 0, mean_service_wait_s: null, mean_slow_fraction: 0 },
};

function retainedRun(source: Scenario, id = 'retained-run'): SimulationRun {
  return { id, scenario_id: source.id, scenario_name: source.name, scenario_revision: source.revision,
    config: source.config, layout_ref: source.layout_ref, seed: source.config.parameters.seed, sweep: null,
    status: 'completed', created_at: 2, started_at: 2, finished_at: 3, error: null, result, artifact_kind: 'synthetic_simulation' };
}

function mount(scenarios: Scenario[], runs: SimulationRun[]) {
  vi.spyOn(venueApi, 'listVenues').mockResolvedValue([]);
  vi.spyOn(api, 'simulationScenarios').mockImplementation(async () => ({ items: [...scenarios] }));
  vi.spyOn(api, 'simulationRuns').mockImplementation(async () => ({ items: [...runs] }));
  vi.spyOn(api, 'simulationRun').mockImplementation(async id => {
    const item = runs.find(run => run.id === id);
    if (!item) throw new Error('No retained run.');
    return item;
  });
  render(<QueryProvider><SimulationWorkspace /></QueryProvider>);
}

const change = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
const click = (label: string) => fireEvent.click(screen.getByRole('button', { name: label }));

afterEach(() => {
  vi.restoreAllMocks();
  account.role = 'operator';
});

it('saves explicit geometry and the full-size seed, then displays authorized retained playback and exports', async () => {
  const scenarios: Scenario[] = [];
  const runs: SimulationRun[] = [];
  const save = vi.spyOn(api, 'saveScenario').mockImplementation(async draft => {
    const saved = { ...scenario, ...draft };
    scenarios.push(saved);
    return saved;
  });
  const start = vi.spyOn(api, 'startSimulation').mockImplementation(async saved => {
    const completed = retainedRun(saved);
    runs.push(completed);
    return { ...completed, status: 'queued', result: null };
  });
  mount(scenarios, runs);
  click('New scenario');
  change('Scenario name', 'Hall layout');
  change('Random seed', '4294967295');
  change('Geometry type', 'service_points');
  change('Geometry x (m)', '6');
  change('Geometry y (m)', '4');
  click('Add coordinate');
  click('Save scenario');
  await screen.findByRole('button', { name: 'Run simulation' });
  expect(save.mock.calls[0][0].config).toMatchObject({
    layout: { service_points: [[6, 4]] }, parameters: { seed: 4_294_967_295 },
  });

  click('Run simulation');
  const layout = await screen.findByRole('img', { name: 'Simulated crowd layout' });
  expect(start.mock.calls[0][0]).toMatchObject({ id: 'scenario-one', revision: 1 });
  change('Simulation timeline', '1');
  expect(screen.getByTestId('simulation-time')).toHaveTextContent('0.50 s');
  expect(layout.querySelector('[data-agent-id="1"]')).toHaveAttribute('cx', '1.4');
  expect(screen.getByRole('link', { name: 'Export JSON' }).getAttribute('href')).toMatch(/\/api\/simulation\/runs\/retained-run\/export\.json$/);
  expect(screen.getByRole('link', { name: 'Export CSV' }).getAttribute('href')).toMatch(/\/api\/simulation\/runs\/retained-run\/export\.csv$/);
});

it('refreshes cached queued sweep variants for same-session comparison', async () => {
  const runs: SimulationRun[] = [];
  const start = vi.spyOn(api, 'startSweep').mockImplementation(async (saved, parameter, values) => {
    const items = values.map((value, i) => {
      const base = retainedRun({ ...saved, config: { ...saved.config, parameters: { ...saved.config.parameters, [parameter]: value } } }, `variant-${i}`);
      return { ...base, sweep: { id: 'shared-sweep', parameter, value } };
    });
    runs.push(...items);
    return { items: items.map(item => ({ ...item, status: 'queued', result: null })) };
  });
  mount([scenario], runs);
  fireEvent.click(await screen.findByRole('button', { name: 'Parameter sweep' }));
  change('Sweep parameter', 'desired_speed_mps');
  change('Sweep values', '1, 1');
  click('Start sweep');
  expect(screen.getByRole('alert')).toHaveTextContent('two to four distinct');
  expect(start).not.toHaveBeenCalled();

  change('Sweep values', '1, 1.5');
  click('Start sweep');
  const peers = await screen.findByRole('combobox', { name: 'Compare with run' }, { timeout: 3000 });
  expect(start).toHaveBeenCalledWith(scenario, 'desired_speed_mps', [1, 1.5]);
  expect(peers.querySelector('optgroup')).toHaveAttribute('label', 'Same parameter sweep');
  fireEvent.change(peers, { target: { value: 'variant-1' } });
  const comparison = await screen.findByRole('region', { name: 'Simulation comparison' });
  const speedRow = within(comparison).getByRole('row', { name: /Desired speed/ });
  expect(within(speedRow).getAllByRole('cell').map(cell => cell.textContent)).toEqual(['1', '1.5']);
  const seedRow = within(comparison).getByRole('row', { name: /Seed/ });
  expect(within(seedRow).getAllByRole('cell').map(cell => cell.textContent)).toEqual(['17', '17']);
});

it('shows retained data to a viewer without presenting write actions', async () => {
  account.role = 'viewer';
  mount([scenario], [retainedRun(scenario)]);
  fireEvent.click(await screen.findByRole('button', { name: 'Open run' }));
  await waitFor(() => expect(screen.getByRole('link', { name: 'Export JSON' })).toBeVisible());
  for (const label of ['New scenario', 'Run simulation', 'Edit scenario', 'Delete run', 'Cancel run']) {
    expect(screen.queryByRole('button', { name: label })).not.toBeInTheDocument();
  }
});
