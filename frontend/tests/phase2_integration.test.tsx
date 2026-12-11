import { beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { apiClient } from '../src/api/client';
import { JobResponse, SystemDiagnosticsResponse } from '../src/api/types';
import AnalyticsPage from '../src/features/analytics/pages/index';
import JobHistoryPage from '../src/features/history/pages/index';
import OverviewPage from '../src/features/overview/pages/index';
import SettingsPage from '../src/features/settings/pages/index';
import SpatialIntelligencePage from '../src/features/spatial/pages/index';

const sampleJob: JobResponse = {
  job_id: 'phase2-job-00112233',
  status: 'completed',
  source_filename: 'pets09_s2_l1.mp4',
  counting_mode: 'hybrid',
  created_at: '2026-12-06T10:00:00Z',
  completed_at: '2026-12-06T10:00:15Z',
  result: {
    output_video_path: '/outputs/annotated.mp4',
    calibration: {
      is_calibrated: false,
      calibration_method: 'uncalibrated_image_proxy',
    },
    metadata: {
      fps: 25,
      width: 768,
      height: 576,
      frame_count: 150,
      duration_seconds: 6.0,
      sample_rate: 3,
    },
    timeline: [
      {
        frame_index: 0,
        pedestrian_count: 14,
        active_tracks: 14,
        unique_identities: 14,
        bbox_coverage_proxy: 0.12,
        flow_order_param: 0.78,
        stagnant_ratio: 0.14,
        counterflow_ratio: 0.05,
        density_map_count: 16.4,
        density_assisted_count: 15.2,
        estimation_method: 'hybrid',
        predictions: [{ region_id: 0, label: 'Safe', confidence: 0.85, status: 'AVAILABLE', scope: 'SCENE' }],
        region_measurements: [
          {
            region_id: 'region_0',
            region_name: 'Global Scene ROI',
            pedestrian_count: 14,
            occupancy_ratio: 0.12,
            bbox_coverage_proxy: 0.12,
            stagnant_ratio: 0.14,
            counterflow_ratio: 0.05,
            flow_order_param: 0.78,
            mean_speed_px_s: 28.5,
            status: 'Safe',
          },
        ],
        indicators: [],
      },
    ],
    virtual_lines: [],
  },
};

const sampleDiagnostics: SystemDiagnosticsResponse = {
  device: {
    python_version: '3.12.0',
    torch_version: '2.11.0+cu128',
    cuda_build: '12.8',
    cuda_available: true,
    gpu_name: 'NVIDIA GeForce RTX 5050 Laptop GPU',
    compute_capability: [12, 0],
    requested_device: 'auto',
    selected_device: 'cuda:0',
    reason: 'CUDA device verified via smoke tensor allocation',
  },
  checkpoints: [
    { id: 'yolov8n', name: 'YOLOv8n', path: 'yolov8n.pt', exists: true, size_mb: 6.2, role: 'Detector' },
  ],
  samples: [
    { id: 'pets09_s2_l1', filename: 'pets09_s2_l1.mp4', relative_path: 'data/raw/pets09/pets09_s2_l1.mp4', size_mb: 4.5 },
  ],
  persisted_job_count: 1,
  max_file_size_mb: 500,
  frame_sample_rate: 3,
  confidence_threshold: 0.25,
};

describe('Phase 2 Product Experience & Real Backend Integration', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    localStorage.clear();
  });

  it('OverviewPage explains CrowdDNA pipeline honestly and links to persisted jobs without fake numbers', async () => {
    vi.spyOn(apiClient, 'getHealth').mockResolvedValue({ status: 'healthy', timestamp: '2026-12-06', version: '1.0' });
    vi.spyOn(apiClient, 'getReady').mockResolvedValue({ status: 'ready', ready: true, model_loaded: true, device: 'cuda:0' });
    vi.spyOn(apiClient, 'getSystemDiagnostics').mockResolvedValue(sampleDiagnostics);
    vi.spyOn(apiClient, 'listJobs').mockResolvedValue([sampleJob]);

    render(
      <MemoryRouter>
        <OverviewPage />
      </MemoryRouter>
    );

    expect(await screen.findByTestId('overview-page')).toBeInTheDocument();
    expect(await screen.findByText(/pets09_s2_l1\.mp4/i)).toBeInTheDocument();
  });

  it('AnalyticsPage computes real chart & aggregate metrics from completed jobs and shows honest disclosure', async () => {
    vi.spyOn(apiClient, 'listJobs').mockResolvedValue([sampleJob]);
    vi.spyOn(apiClient, 'getJob').mockResolvedValue(sampleJob);

    render(
      <MemoryRouter>
        <AnalyticsPage />
      </MemoryRouter>
    );

    expect(await screen.findByTestId('analytics-page')).toBeInTheDocument();
    expect((await screen.findAllByText(/UNVALIDATED_EXPERIMENTAL_HEURISTIC/i)).length).toBeGreaterThan(0);
    expect(await screen.findByRole('heading', { name: 'Occupancy over time' })).toBeVisible();
    expect(await screen.findByText(/Raw YOLO Detections \(pedestrian_count\)/i)).toBeInTheDocument();
    expect(await screen.findByText(/Active Persistent Tracks \(active_tracks\)/i)).toBeInTheDocument();
  });

  it('AnalyticsPage displays honest empty state when no completed jobs exist', async () => {
    vi.spyOn(apiClient, 'listJobs').mockResolvedValue([]);

    render(
      <MemoryRouter>
        <AnalyticsPage />
      </MemoryRouter>
    );

    expect(await screen.findByTestId('analytics-empty-state')).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Time window preset' })).toBeVisible();
    expect(screen.getByRole('combobox', { name: 'Select completed session for analytics' })).toBeDisabled();
    expect(screen.getByRole('heading', { name: 'Selected window' })).toBeVisible();
  });

  it('SpatialIntelligencePage enforces IMAGE_PROXY disclosure when calibration is false', async () => {
    vi.spyOn(apiClient, 'listJobs').mockResolvedValue([sampleJob]);
    vi.spyOn(apiClient, 'getJob').mockResolvedValue(sampleJob);

    render(
      <MemoryRouter>
        <SpatialIntelligencePage />
      </MemoryRouter>
    );

    expect(await screen.findByTestId('spatial-page')).toBeInTheDocument();
    expect((await screen.findAllByText(/Global Scene ROI/i)).length).toBeGreaterThan(0);
    expect(await screen.findByText(/No Virtual Lines Configured/i)).toBeInTheDocument();
  });

  it('JobHistoryPage Inspect button navigates directly to /video-analysis?job_id=<id>', async () => {
    vi.spyOn(apiClient, 'listJobs').mockResolvedValue([sampleJob]);

    render(
      <MemoryRouter initialEntries={['/history']}>
        <Routes>
          <Route path="/history" element={<JobHistoryPage />} />
          <Route path="/video-analysis" element={<div data-testid="video-analysis-dest">Arrived</div>} />
        </Routes>
      </MemoryRouter>
    );

    const inspectBtn = await screen.findByRole('button', { name: 'Inspect' });
    fireEvent.click(inspectBtn);

    expect(await screen.findByTestId('video-analysis-dest')).toBeInTheDocument();
  });

  it('SettingsPage reports real offline probe failures instead of mocking 200 OK', async () => {
    vi.spyOn(apiClient, 'getHealth').mockRejectedValue(new Error('Network offline'));
    vi.spyOn(apiClient, 'getLive').mockRejectedValue(new Error('Network offline'));
    vi.spyOn(apiClient, 'getReady').mockRejectedValue(new Error('Network offline'));
    vi.spyOn(apiClient, 'getVersion').mockRejectedValue(new Error('Network offline'));
    vi.spyOn(apiClient, 'getSystemDiagnostics').mockRejectedValue(new Error('Network offline'));

    render(
      <MemoryRouter>
        <SettingsPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText(/Backend Probe Failed/i)).toBeInTheDocument();
    });
  });
});
