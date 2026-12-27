import type { ScenarioDraft, SweepParameter } from './api';

export const parameterFields = {
  population: { label: 'Population', min: 1, max: 80, step: 1 },
  duration_s: { label: 'Duration (s)', min: 5, max: 60, step: 1 },
  seed: { label: 'Random seed', min: 0, max: 4_294_967_295, step: 1 },
  arrival_rate_per_s: { label: 'Arrivals per second', min: .05, max: 12, step: 'any' },
  desired_speed_mps: { label: 'Desired speed (m/s)', min: .3, max: 2.5, step: 'any' },
  service_time_s: { label: 'Service time (s)', min: 0, max: 15, step: 'any' },
} as const;

export const sweepFields: SweepParameter[] = [
  'population', 'duration_s', 'arrival_rate_per_s', 'desired_speed_mps', 'service_time_s',
];

export const pointGroups = [
  { key: 'entrances', label: 'Entrance', className: 'sim-entrance' },
  { key: 'exits', label: 'Exit', className: 'sim-exit' },
  { key: 'service_points', label: 'Service point', className: 'sim-service' },
] as const;

export function newScenario(): ScenarioDraft {
  return {
    name: '', layout_ref: null,
    config: {
      layout: { width_m: 12, height_m: 8, entrances: [[.75, 4]], exits: [[11.25, 4]], obstacles: [], service_points: [] },
      parameters: { population: 18, duration_s: 25, seed: 17, arrival_rate_per_s: 1.5, desired_speed_mps: 1.3, service_time_s: 0 },
    },
  };
}
