import { apiClient, buildUrl } from '../../api/client';
import { requestInterceptor, responseInterceptor } from '../../api/interceptors';

export type Position = [number, number];

export interface SimulationLayout {
  width_m: number;
  height_m: number;
  entrances: Position[];
  exits: Position[];
  obstacles: [Position, Position][];
  service_points: Position[];
}

export interface SimulationParameters {
  population: number;
  duration_s: number;
  seed: number;
  arrival_rate_per_s: number;
  desired_speed_mps: number;
  service_time_s: number;
}

export type SweepParameter = Exclude<keyof SimulationParameters, 'seed'>;

export interface SimulationConfig {
  layout: SimulationLayout;
  parameters: SimulationParameters;
}

export interface LayoutRef {
  venue_id: string;
  floor_id: string;
  revision_id: string;
}

export interface ScenarioDraft {
  name: string;
  config: SimulationConfig;
  layout_ref: LayoutRef | null;
}

export interface Scenario extends ScenarioDraft {
  id: string;
  revision: number;
  created_at: number;
  updated_at: number;
  artifact_kind: 'synthetic_simulation';
}

export interface SimulationFrame {
  time_s: number;
  agents: { id: number; x_m: number; y_m: number }[];
  occupancy: number;
  density_people_per_m2: number;
  arrivals_total: number;
  exits_total: number;
  served_total: number;
  queue_length: number;
  mean_speed_mps: number | null;
  slow_fraction: number | null;
}

export interface SimulationSummary {
  spawned_total: number;
  exited_total: number;
  remaining: number;
  peak_occupancy: number;
  peak_density_people_per_m2: number;
  average_exit_rate_per_minute: number;
  peak_queue_length: number;
  mean_service_wait_s: number | null;
  mean_slow_fraction: number | null;
}

export interface SimulationResult {
  evidence_kind: 'synthetic_simulation';
  engine: string;
  assumptions: string[];
  frames: SimulationFrame[];
  summary: SimulationSummary;
}

export interface SimulationRun {
  id: string;
  scenario_id: string;
  scenario_name: string;
  scenario_revision: number;
  config: SimulationConfig;
  layout_ref: LayoutRef | null;
  seed: number;
  sweep: { id: string; parameter: SweepParameter; value: number } | null;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  error: string | null;
  result: SimulationResult | null;
  artifact_kind: 'synthetic_simulation';
}

const root = '/api/simulation';
const scenarios = `${root}/scenarios`;
const runs = `${root}/runs`;
const scenarioPath = (id: string) => `${scenarios}/${encodeURIComponent(id)}`;
const runPath = (id: string) => `${runs}/${encodeURIComponent(id)}`;
const runFrom = (scenario: Scenario) => ({ scenario_id: scenario.id, expected_revision: scenario.revision });

export const simulationScenarios = (signal?: AbortSignal) => apiClient.get<{ items: Scenario[] }>(`${scenarios}?limit=128`, signal);
export const simulationRuns = (signal?: AbortSignal) => apiClient.get<{ items: SimulationRun[] }>(runs, signal);
export const simulationRun = (id: string, signal?: AbortSignal) => apiClient.get<SimulationRun>(runPath(id), signal);

export async function saveScenario(draft: ScenarioDraft, previous?: Scenario) {
  if (!previous) return apiClient.post<Scenario>(scenarios, draft);
  const request = requestInterceptor({
    method: 'PUT', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...draft, expected_revision: previous.revision }),
  });
  return responseInterceptor<Scenario>(await fetch(buildUrl(scenarioPath(previous.id)), request));
}

export const removeScenario = (scenario: Scenario) =>
  apiClient.delete<void>(`${scenarioPath(scenario.id)}?expected_revision=${scenario.revision}`);
export const startSimulation = (scenario: Scenario) => apiClient.post<SimulationRun>(runs, runFrom(scenario));
export const startSweep = (scenario: Scenario, parameter: SweepParameter, values: number[]) =>
  apiClient.post<{ items: SimulationRun[] }>(`${root}/sweeps`, { ...runFrom(scenario), parameter, values });
export const cancelSimulation = (id: string) => apiClient.post<SimulationRun>(`${runPath(id)}/cancel`);
export const removeSimulation = (id: string) => apiClient.delete<void>(runPath(id));
export const simulationExportUrl = (id: string, format: 'csv' | 'json') => buildUrl(`${runPath(id)}/export.${format}`);
