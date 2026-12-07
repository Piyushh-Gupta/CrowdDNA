import { describe, expect, it, vi, afterEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { apiClient } from '../src/api/client';
import type { IndicatorDTO } from '../src/api/types';
import { buildIndicatorExplanation } from '../src/features/dashboard/components/indicatorCatalog';
import { ModelCenterPage } from '../src/features/models/pages/index';

describe('M6 Scientific Evidence & Model Validation UI', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('indicatorCatalog exposes M6 formula versions, evidence levels, and whatCannotBeConcluded warnings', () => {
    const ind: IndicatorDTO = {
      indicator_id: 'IND_DIVERGENCE',
      name: 'Directional Flow Disorder (Polar Proxy)',
      state: 'CRITICAL',
      value: 0.91,
      unit: 'index',
      region_id: 'global_scene',
      timestamp_s: 4.0,
      window_duration_s: 3.0,
      explanation: 'Polar disorder is 0.91.',
      confidence: 0.98,
      confidence_semantics: 'DATA_SUFFICIENCY_RATIO',
      validation_status: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
      evidence: { disorder_index: 0.91, flow_order_param: 0.09 },
      metadata: {
        formula_version: 'm6.v2.polar_disorder_with_axial_audit',
        threshold_version: 'm5.default.0.40_0.60_0.80',
        evidence_level: 'REFERENCE_MEASUREMENT_EVALUATED',
        human_validation_status: 'PENDING_INDEPENDENT_HUMAN_ANNOTATIONS',
      },
    };

    const profile = buildIndicatorExplanation(ind, null);
    expect(profile.evidenceLevel).toBe('REFERENCE_MEASUREMENT_EVALUATED');
    expect(profile.formulaVersion).toBe('m6.v2.polar_disorder_with_axial_audit');
    expect(profile.whatCannotBeConcluded).toMatch(/calm two-way bidirectional street/i);
    expect(profile.confidenceExplanation).toMatch(/Velocity-history sufficiency ratio/i);
    expect(profile.confidenceExplanation).not.toMatch(/Static rule score/i);

    const occInd: IndicatorDTO = {
      ...ind,
      indicator_id: 'IND_OCCUPANCY',
      name: 'High Local Occupancy',
      unit: 'ratio',
      value: 0.48,
      evidence: { bbox_union_coverage_proxy: 0.48, bbox_coverage_proxy: 0.72, pedestrian_count: 25 },
      metadata: { formula_version: 'm6.v2.union_bbox_coverage', threshold_version: 'm6.union.0.28_0.45_0.62', evidence_level: 'REFERENCE_MEASUREMENT_EVALUATED' },
    };
    const occProfile = buildIndicatorExplanation(occInd, null);
    expect(occProfile.observedEvidence).toMatch(/48\.00%.*non-overlapping bbox union/i);
    expect(occProfile.observedEvidence).toMatch(/72\.00%/);
    expect(occProfile.whatCannotBeConcluded).toMatch(/human body silhouette occupancy/i);
  });

  it('ModelCenterPage displays stored M6 validation matrix and pending human annotation gate honestly', async () => {
    vi.spyOn(apiClient, 'getSystemDiagnostics').mockResolvedValue({
      device: {
        python_version: '3.11.0',
        torch_version: '2.11.0+cu128',
        cuda_build: '12.8',
        cuda_available: true,
        gpu_name: 'NVIDIA GeForce RTX 5050 Laptop GPU',
        compute_capability: [12, 0],
        requested_device: 'auto',
        selected_device: 'cuda',
        reason: 'CUDA device verified',
      },
      checkpoints: [],
      samples: [],
      persisted_job_count: 5,
      max_file_size_mb: 200,
      frame_sample_rate: 3,
      confidence_threshold: 0.12,
      detector_model: 'yolov8s.pt',
      detector_imgsz: 1600,
      tracker_type: 'botsort',
    });
    vi.spyOn(apiClient, 'getReady').mockResolvedValue({ status: 'ready', model_loaded: false, device: 'cuda' });
    vi.spyOn(apiClient, 'getVersion').mockResolvedValue({ api_version: '1.0.0', engine_version: '1.0.0' });
    vi.spyOn(apiClient, 'getSystemValidation').mockResolvedValue({
      manifest_available: true,
      schema_version: 'm6.validation_summary.v1',
      reproducibility: { git_commit: '2060916a4faa' },
      human_behavioural_validation_gate: { status: 'PENDING_INDEPENDENT_HUMAN_ANNOTATIONS' },
      controlled_heldout_metrics: {
        IND_OCCUPANCY: { f1: 0.885 },
      },
      spatial_calibration_pets2009: {
        independent_checkpoint_error: { mean_error_m: 0.241 },
        metric_velocity_validation_mps: { speed_mae_mps: 0.142 },
      },
      indicator_validation_records: {
        IND_OCCUPANCY: {
          indicator_id: 'IND_OCCUPANCY',
          evidence_level: 'REFERENCE_MEASUREMENT_EVALUATED',
          achieved_dimensions: ['mathematical_correctness', 'trajectory_reference_evaluated'],
          formula_version: 'm6.v1.cov_with_union_audit',
          threshold_version: 'm5.default.0.35_0.55_0.75',
          dataset_coverage: ['MOT20-01', 'MOT20-05'],
          evaluation_methodology: 'Trajectory reference + controlled scenarios',
          sample_size: { controlled_heldout_frames: 600 },
          reported_metrics: {},
          human_validation_status: 'PENDING_INDEPENDENT_HUMAN_ANNOTATIONS',
          last_evaluation_provenance: 'm6 cli',
        },
        IND_COMBINED_CONGESTION: {
          indicator_id: 'IND_COMBINED_CONGESTION',
          evidence_level: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
          achieved_dimensions: ['mathematical_correctness'],
          formula_version: 'm6.v2.union_renormalized_composite',
          threshold_version: 'm6.union.0.35_0.60_0.80',
          dataset_coverage: ['Controlled mechanics only'],
          evaluation_methodology: 'Component mechanics check',
          sample_size: { controlled_heldout_frames: 3000 },
          reported_metrics: {},
          human_validation_status: 'PENDING_INDEPENDENT_HUMAN_ANNOTATIONS',
          last_evaluation_provenance: 'm6 cli',
        },
      },
    });

    render(
      <MemoryRouter>
        <ModelCenterPage />
      </MemoryRouter>
    );

    const card = await screen.findByTestId('m6-scientific-validation-card');
    expect(card).toBeInTheDocument();
    await waitFor(() => {
      expect(card).toHaveTextContent(/REFERENCE_MEASUREMENT_EVALUATED/);
      expect(card).toHaveTextContent(/UNVALIDATED_EXPERIMENTAL_HEURISTIC/);
      expect(card).toHaveTextContent(/Tsai Camera Projection Consistency/i);
      expect(card).toHaveTextContent(/0\.885/);
      expect(card).toHaveTextContent(/PENDING_INDEPENDENT_HUMAN_ANNOTATIONS/);
      expect(card).toHaveTextContent(/0\.241m/);
    });
  });
});
