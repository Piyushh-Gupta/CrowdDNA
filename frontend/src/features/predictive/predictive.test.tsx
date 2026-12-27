import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../../api/client';
import { AuthProvider, type Account } from '../../providers/AuthProvider';
import { ThemeProvider } from '../../providers/ThemeProvider';
import { AnalyticsPage } from '../analytics/pages';
import * as predApi from './api';
import { PredictiveAnalyticsPanel } from './components/PredictiveAnalyticsPanel';
import type { PredictiveAnalysisResponse, PredictiveEvaluationReport } from './types';

function makeAccount(role: Account['role']): Account {
  return {
    username: role === 'admin' ? 'admin' : role === 'operator' ? 'operator-a' : 'viewer-a',
    role,
    expires_at: Math.floor(Date.now() / 1000) + 3600,
    csrf: 'csrf-token',
  };
}

function renderWithAuth(ui: React.ReactNode, initialEntries = ['/analytics?view=predictive']) {
  return render(
    <ThemeProvider>
      <AuthProvider>
        <MemoryRouter initialEntries={initialEntries}>{ui}</MemoryRouter>
      </AuthProvider>
    </ThemeProvider>,
  );
}

const sampleEval: PredictiveEvaluationReport = {
  methodology_version: 'deployed_native_cadence_v1',
  generated_at: 1_760_000_000,
  ground_truth_sources: ['MOT20-01', 'MOT20-02', 'PETS2009-S2L1'],
  detector_estimate_sources: [],
  step_s: 5.0,
  horizons_s: [5.0, 10.0, 15.0],
  total_evaluation_windows: 960,
  methodology_notes: ['Chronological holdout evaluated at deployment cadence.'],
  limitations: ['Validates short-horizon pedestrian count extrapolation only.'],
  aggregate_by_model: {
    damped_holt_conformal: {
      total_samples: 320,
      mean_mae: 10.9,
      mean_rmse: 12.7,
      mean_smape_pct: 16.0,
      mean_pi80_coverage_pct: 71.4,
      mean_pi95_coverage_pct: 83.8,
    },
    last_value_persistence: {
      total_samples: 320,
      mean_mae: 11.7,
      mean_rmse: 13.2,
      mean_smape_pct: 16.0,
      mean_pi80_coverage_pct: 73.7,
      mean_pi95_coverage_pct: 84.4,
    },
  },
  results: [{
    model_name: 'damped_holt_conformal',
    split_kind: 'chronological_holdout',
    input_kind: 'ground_truth_counts',
    observation_fps: 25,
    observation_sample_stride: 3,
    interval_method: 'walk_forward_conformal_quantile_sqrt_h',
    sequence_id: 'MOT20-01',
    horizon_s: 5,
    n_samples: 20,
    mae: 3.2,
    rmse: 4.6,
    smape_pct: 5.2,
    pi80_coverage_pct: 71.4,
    pi95_coverage_pct: 83.8,
  }],
};

const sampleAnalysis: PredictiveAnalysisResponse = {
  source_kind: 'job',
  evidence_kind: 'job',
  artifact_id: 'job-1',
  camera_id: null,
  zone_id: null,
  calibrated: false,
  experimental_notice:
    'EXPERIMENTAL PREDICTIVE ANALYTICS — Short-horizon statistical extrapolations and anomaly indicators reflect recent observed trends only.',
  contiguous_observations: 20,
  gap_count: 0,
  stale_or_invalid_dropped: 0,
  occupancy_basis: 'density_assisted',
  observed_occupancy_bases: ['density_assisted'],
  basis_transition_count: 0,
  historical_summary: {
    count_observations: 20,
    mean_occupancy: 14.5,
    peak_occupancy: 28,
    min_occupancy: 9,
    latest_occupancy: 28,
    latest_rate_of_change_per_s: 1.2,
    span_s: 19,
    mean_stagnant_ratio: 0.25,
    physical_calibrated: 0,
  },
  history: [
    {
      index: 0,
      timestamp_s: 0,
      occupancy: 10,
      occupancy_basis: 'density_assisted',
      active_tracks: 10,
      raw_detections: 10,
      rate_of_change_per_s: null,
      rolling_mean: null,
      rolling_std: null,
      ema: 10,
      rolling_median: null,
      rolling_mad: null,
      robust_z: null,
      stagnant_ratio: 0.15,
      counterflow_ratio: 0.05,
      flow_order_param: 0.85,
      bbox_coverage_proxy: 0.12,
      physical_density_m2: null,
      mean_speed_mps: null,
      gap_before: false,
      valid: true,
    },
    {
      index: 1,
      timestamp_s: 19,
      occupancy: 28,
      occupancy_basis: 'density_assisted',
      active_tracks: 28,
      raw_detections: 28,
      rate_of_change_per_s: 1.2,
      rolling_mean: 12,
      rolling_std: 1.5,
      ema: 22,
      rolling_median: 11,
      rolling_mad: 1.0,
      robust_z: 3.6,
      stagnant_ratio: 0.52,
      counterflow_ratio: 0.1,
      flow_order_param: 0.65,
      bbox_coverage_proxy: 0.31,
      physical_density_m2: null,
      mean_speed_mps: null,
      gap_before: false,
      valid: true,
    },
  ],
  forecast: {
    status: 'EXPERIMENTAL',
    model_name: 'last_value_persistence',
    scope_kind: 'scene',
    scope_id: null,
    horizon_s: 15,
    step_s: 5,
    origin_timestamp_s: 19,
    origin_occupancy: 28,
    recent_slope_per_s: 1.1,
    contiguous_points: 20,
    occupancy_basis: 'density_assisted',
    basis_transition_count: 0,
    residual_mae: 1.8,
    residual_rmse: 2.3,
    interval_method: 'walk_forward_persistence_empirical_quantile_sqrt_steps',
    unavailable_reason: null,
    limitations: ['Extrapolation reflects recent movement trend only.'],
    points: [
      {
        horizon_s: 5,
        target_timestamp_s: 24,
        predicted_occupancy: 28,
        lower_80: 25,
        upper_80: 31,
        lower_95: 23,
        upper_95: 33,
        persistence_baseline: 28,
        damped_trend_baseline: 31.5,
      },
      {
        horizon_s: 15,
        target_timestamp_s: 34,
        predicted_occupancy: 28,
        lower_80: 24,
        upper_80: 32,
        lower_95: 21,
        upper_95: 35,
        persistence_baseline: 28,
        damped_trend_baseline: 34,
      },
    ],
  },
  anomalies: [
    {
      anomaly_id: 'anom-1',
      kind: 'occupancy_surge',
      severity: 'warning',
      evidence_classification: 'experimental_indicator',
      start_timestamp_s: 15,
      end_timestamp_s: 19,
      peak_timestamp_s: 19,
      duration_s: 4,
      metric_name: 'occupancy',
      metric_unit: 'pedestrians',
      observed_value: 28,
      baseline_median: 11,
      baseline_mad: 1,
      robust_z: 3.6,
      calibrated: false,
      explanation: 'Observed occupancy reached 28.0 vs causal baseline median 11.0 (z=3.60) for 4.0s.',
      limitations: ['Reflects image-space pedestrian count fluctuations only.'],
    },
  ],
  disclosures: ['Spatial calibration is unavailable; image-space proxy mode.'],
};

describe('M9.12 Predictive Intelligence & Anomaly UI', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders separated historical vs experimental forecast curves, anomalies, and MOT20 benchmark table', async () => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
      if (url.startsWith('/api/live/sessions')) return [] as never;
      if (url.startsWith('/api/cameras')) return { cameras: [] } as never;
      return [] as never;
    });
    vi.spyOn(apiClient, 'listJobs').mockResolvedValue([
      {
        job_id: 'job-1',
        status: 'completed',
        created_at: '2026-12-09T10:00:00Z',
        source_filename: 'mot20_sample.mp4',
      } as never,
    ]);
    vi.spyOn(predApi, 'getPredictiveEvaluation').mockResolvedValue(sampleEval);
    vi.spyOn(predApi, 'analyzePredictive').mockResolvedValue(sampleAnalysis);

    renderWithAuth(<PredictiveAnalyticsPanel />);

    expect(
      await screen.findByRole('heading', {
        name: /Historical Observations vs Short-Horizon Forecast/i,
      }),
    ).toBeInTheDocument();
    expect(screen.getByText('HISTORICAL OBSERVATIONS')).toBeInTheDocument();
    expect(screen.getByText('EXPERIMENTAL FORECAST (+15s)')).toBeInTheDocument();
    expect(screen.getByText('Last-value persistence forecast')).toBeInTheDocument();
    expect(screen.getByText('Model: last_value_persistence (default)')).toBeInTheDocument();
    expect(screen.getByText('Basis: density_assisted')).toBeInTheDocument();
    expect(screen.getByText(/Observed occupancy reached 28.0/i)).toBeInTheDocument();
    expect(screen.getByText('Historical upload observations')).toBeInTheDocument();
    fireEvent.click(screen.getByText('Results by dataset, horizon, input and split'));
    expect(screen.getByText('Ground-truth counts')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Re-run benchmark/i })).toBeInTheDocument();
  });

  it('renders INSUFFICIENT_DATA fail-closed forecast banner and hides benchmark rerun for viewer', async () => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('viewer') as never;
      if (url.startsWith('/api/live/sessions')) return [] as never;
      if (url.startsWith('/api/cameras')) return { cameras: [] } as never;
      return [] as never;
    });
    vi.spyOn(apiClient, 'listJobs').mockResolvedValue([
      {
        job_id: 'job-short',
        status: 'completed',
        created_at: '2026-12-09T10:00:00Z',
        source_filename: 'short_clip.mp4',
      } as never,
    ]);
    vi.spyOn(predApi, 'getPredictiveEvaluation').mockResolvedValue(sampleEval);
    vi.spyOn(predApi, 'analyzePredictive').mockResolvedValue({
      ...sampleAnalysis,
      contiguous_observations: 3,
      forecast: {
        ...sampleAnalysis.forecast,
        status: 'INSUFFICIENT_DATA',
        contiguous_points: 3,
        unavailable_reason: 'Need at least 8 contiguous valid observations (currently 3).',
        points: [],
      },
      anomalies: [],
    });

    renderWithAuth(<AnalyticsPage />);

    expect(await screen.findByText(/Forecast withheld \(INSUFFICIENT_DATA\)/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Re-run benchmark/i })).not.toBeInTheDocument();

    // Switching back to Single-session deep dive works cleanly
    fireEvent.click(screen.getByRole('button', { name: /Single-session deep dive/i }));
    await waitFor(() =>
      expect(screen.queryByTestId('predictive-analytics-panel')).not.toBeInTheDocument(),
    );
  });

  it('clears obsolete analysis at selection time and discards a delayed response from another source', async () => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
      if (url.startsWith('/api/live/sessions')) return [] as never;
      if (url.startsWith('/api/cameras')) return { cameras: [{ id: 'camera-1', display_name: 'Plaza entrance' }] } as never;
      return [] as never;
    });
    vi.spyOn(apiClient, 'listJobs').mockResolvedValue(['job-1', 'job-delayed'].map((job_id) => ({
      job_id,
      status: 'completed',
    }) as never));
    vi.spyOn(predApi, 'getPredictiveEvaluation').mockResolvedValue(sampleEval);
    let resolveOld!: (value: PredictiveAnalysisResponse) => void;
    let resolveCamera!: (value: PredictiveAnalysisResponse) => void;
    const oldResponse = new Promise<PredictiveAnalysisResponse>((resolve) => { resolveOld = resolve; });
    const cameraResponse = new Promise<PredictiveAnalysisResponse>((resolve) => { resolveCamera = resolve; });
    const analyze = vi.spyOn(predApi, 'analyzePredictive').mockImplementation(({ job_id }) => {
      if (job_id === 'job-delayed') return oldResponse;
      return job_id === 'job-1' ? Promise.resolve(sampleAnalysis) : cameraResponse;
    });

    renderWithAuth(<PredictiveAnalyticsPanel />);
    expect(await screen.findByText('28 peds')).toBeInTheDocument();
    const selector = screen.getByRole('combobox', { name: 'Observation artifact' });
    fireEvent.change(selector, { target: { value: 'job:job-delayed' } });
    expect(screen.queryByText('28 peds')).not.toBeInTheDocument();
    await waitFor(() => expect(analyze).toHaveBeenCalledWith(expect.objectContaining({ job_id: 'job-delayed' }), expect.anything()));
    fireEvent.change(selector, { target: { value: 'camera:camera-1' } });

    await act(async () => resolveCamera({
      ...sampleAnalysis,
      source_kind: 'live',
      evidence_kind: 'stale',
      forecast: { ...sampleAnalysis.forecast, status: 'UNAVAILABLE', unavailable_reason: 'Live observations have expired.' },
    }));
    expect(await screen.findByText('Stale observations')).toBeInTheDocument();
    expect(screen.queryByText('EXPERIMENTAL FORECAST (+15s)')).not.toBeInTheDocument();
    await act(async () => resolveOld({ ...sampleAnalysis, artifact_id: 'job-delayed' }));
    expect(screen.getByText('Stale observations')).toBeInTheDocument();
    expect(screen.queryByText('Historical upload observations')).not.toBeInTheDocument();
    expect(analyze.mock.calls.find(([query]) => query.job_id === 'job-delayed')?.[1]?.aborted).toBe(true);
  });

  it('validates horizon/step combinations inline, exposes experimental Holt, and surfaces basis switches', async () => {
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/api/auth/session')) return makeAccount('operator') as never;
      if (url.startsWith('/api/live/sessions')) return [] as never;
      if (url.startsWith('/api/cameras')) return { cameras: [] } as never;
      return [] as never;
    });
    vi.spyOn(apiClient, 'listJobs').mockResolvedValue([
      {
        job_id: 'job-basis',
        status: 'completed',
        created_at: '2026-12-09T10:00:00Z',
        source_filename: 'basis_switch.mp4',
      } as never,
    ]);
    vi.spyOn(predApi, 'getPredictiveEvaluation').mockResolvedValue(sampleEval);
    const analyze = vi.spyOn(predApi, 'analyzePredictive').mockImplementation(async (params) => ({
      ...sampleAnalysis,
      occupancy_basis: 'active_tracks',
      observed_occupancy_bases: ['density_assisted', 'active_tracks'],
      basis_transition_count: 1,
      forecast: {
        ...sampleAnalysis.forecast,
        model_name: params.model_name ?? 'last_value_persistence',
        occupancy_basis: 'active_tracks',
        basis_transition_count: 1,
      },
    }));

    renderWithAuth(<PredictiveAnalyticsPanel />);
    expect(await screen.findByText('Basis switches: 1')).toBeInTheDocument();
    expect(screen.getByText(/Observed bases: density_assisted → active_tracks/i)).toBeInTheDocument();
    expect(analyze).toHaveBeenCalledWith(
      expect.objectContaining({ model_name: 'last_value_persistence', horizon_s: 15, step_s: 5 }),
      expect.anything(),
    );

    const callCountBeforeInvalid = analyze.mock.calls.length;
    const stepSelect = screen.getByRole('combobox', { name: /Forecast step/i });
    fireEvent.change(stepSelect, { target: { value: '10' } });
    expect(await screen.findByRole('alert')).toHaveTextContent(/exact integer multiple/i);
    expect(analyze.mock.calls.length).toBe(callCountBeforeInvalid);

    fireEvent.change(stepSelect, { target: { value: '1' } });
    expect(await screen.findByRole('alert')).toHaveTextContent(/between 1 and 12/i);
    expect(analyze.mock.calls.length).toBe(callCountBeforeInvalid);

    fireEvent.change(stepSelect, { target: { value: '5' } });
    await waitFor(() => expect(analyze).toHaveBeenCalledTimes(2));
    const persistenceInput = screen.getByLabelText(/Persistence \(s\)/i);
    const callCountBeforeEmpty = analyze.mock.calls.length;
    fireEvent.change(persistenceInput, { target: { value: '' } });
    expect(await screen.findByRole('alert')).toHaveTextContent(/required/i);
    expect(analyze.mock.calls.length).toBe(callCountBeforeEmpty);

    fireEvent.change(persistenceInput, { target: { value: '1.5' } });
    const modelSelect = screen.getByRole('combobox', { name: /Forecast model/i });
    fireEvent.change(modelSelect, { target: { value: 'damped_holt_conformal' } });

    await waitFor(() =>
      expect(analyze).toHaveBeenCalledWith(
        expect.objectContaining({ model_name: 'damped_holt_conformal', horizon_s: 15, step_s: 5 }),
        expect.anything(),
      ),
    );
    expect(await screen.findByText('Model: damped_holt_conformal (experimental)')).toBeInTheDocument();
    expect(screen.getByText(/Damped Holt extrapolation \(experimental\)/i)).toBeInTheDocument();
  });
});
