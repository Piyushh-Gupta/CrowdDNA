import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import JobHistoryPage from '../src/features/history/pages';
import ModelCenterPage from '../src/features/models/pages';
import LiveMonitorPage from '../src/features/live/pages';
import SettingsPage from '../src/features/settings/pages';
import { apiClient } from '../src/api/client';
import type { JobResponse } from '../src/api/types';

describe('Command Center Frontend Suite', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  describe('JobHistoryPage Integration Tests', () => {
    const mockJobs: JobResponse[] = [
      {
        job_id: 'job-history-test-01',
        status: 'completed',
        created_at: '2026-11-14T12:00:00Z',
        started_at: '2026-11-14T12:00:01Z',
        completed_at: '2026-11-14T12:00:10Z',
        result: {
          output_video_path: '/tmp/test.mp4',
          timeline: [
            { frame_index: 0, predictions: [], pedestrian_count: 14 },
            { frame_index: 1, predictions: [], pedestrian_count: 22 },
          ],
          metadata: { fps: 30, width: 1920, height: 1080, frame_count: 60, duration_seconds: 2.0, sample_rate: 1 },
        },
      },
      {
        job_id: 'job-history-test-02',
        status: 'running',
        created_at: '2026-11-14T12:05:00Z',
        started_at: '2026-11-14T12:05:01Z',
      },
    ];

    it('renders job history and displays list of jobs', async () => {
      vi.spyOn(apiClient, 'listJobs').mockResolvedValue(mockJobs);

      render(
        <MemoryRouter>
          <JobHistoryPage />
        </MemoryRouter>
      );

      expect(screen.getByTestId('job-history-page')).toBeInTheDocument();
      expect(await screen.findByTestId('job-row-job-history-test-01')).toBeInTheDocument();
      expect(screen.getByTestId('job-row-job-history-test-02')).toBeInTheDocument();
      expect(screen.getByText('22 peds')).toBeInTheDocument();
    });

    it('filters jobs by search query', async () => {
      vi.spyOn(apiClient, 'listJobs').mockResolvedValue(mockJobs);

      render(
        <MemoryRouter>
          <JobHistoryPage />
        </MemoryRouter>
      );

      await screen.findByTestId('job-row-job-history-test-01');

      const searchInput = screen.getByTestId('history-search-input');
      fireEvent.change(searchInput, { target: { value: 'test-02' } });

      expect(screen.queryByTestId('job-row-job-history-test-01')).toBeNull();
      expect(screen.getByTestId('job-row-job-history-test-02')).toBeInTheDocument();
    });

    it('renders empty state when no jobs exist', async () => {
      vi.spyOn(apiClient, 'listJobs').mockResolvedValue([]);

      render(
        <MemoryRouter>
          <JobHistoryPage />
        </MemoryRouter>
      );

      expect(await screen.findByTestId('history-empty-state')).toBeInTheDocument();
      expect(screen.getByText(/No Analysis Jobs Found/i)).toBeInTheDocument();
    });
  });

  describe('ModelCenterPage Integration Tests', () => {
    it('renders model center with hardware and model architectures', () => {
      render(
        <MemoryRouter>
          <ModelCenterPage />
        </MemoryRouter>
      );

      expect(screen.getByTestId('model-center-page')).toBeInTheDocument();
      expect(screen.getByText(/Intel Core i7-14650HX/i)).toBeInTheDocument();
      expect(screen.getByText(/NVIDIA GeForce RTX 5050 Laptop GPU/i)).toBeInTheDocument();
      expect(screen.getByText(/Safe CPU Fallback Active/i)).toBeInTheDocument();
      expect(screen.getByText(/YOLOv8n Pedestrian Detector/i)).toBeInTheDocument();
      expect(screen.getByText(/ByteTrack Multi-Object Tracker/i)).toBeInTheDocument();
      expect(screen.getByText(/CSRNet Continuous Density Estimator/i)).toBeInTheDocument();
      expect(screen.getByText(/Fruin LoS & Traceable Indicators/i)).toBeInTheDocument();
    });
  });

  describe('LiveMonitorPage Integration Tests', () => {
    it('renders live monitor with HUD canvas and key metrics', () => {
      render(
        <MemoryRouter>
          <LiveMonitorPage />
        </MemoryRouter>
      );

      expect(screen.getByTestId('live-monitor-page')).toBeInTheDocument();
      expect(screen.getByText(/Live Telemetry & Spatial Monitor/i)).toBeInTheDocument();
      expect(screen.getByText(/Real-time Headcount/i)).toBeInTheDocument();
      expect(screen.getByText(/Fruin Level of Service/i)).toBeInTheDocument();
      expect(screen.getByText(/Flow Alignment Order/i)).toBeInTheDocument();
    });
  });

  describe('SettingsPage Integration Tests', () => {
    it('renders settings page with server diagnostics and preferences', async () => {
      vi.spyOn(apiClient, 'getHealth').mockResolvedValue({ status: 'healthy', timestamp: '2026-11-14', version: '1.0' });
      vi.spyOn(apiClient, 'getReady').mockResolvedValue({ status: 'ready', ready: true, model_loaded: true, device: 'cpu' });
      vi.spyOn(apiClient, 'getVersion').mockResolvedValue({ api_version: '1.0', engine_version: '1.0' });

      render(
        <MemoryRouter>
          <SettingsPage />
        </MemoryRouter>
      );

      expect(await screen.findByTestId('settings-page')).toBeInTheDocument();
      expect(await screen.findByText(/Device: cpu/i)).toBeInTheDocument();
      expect(screen.getByText(/Local Product Settings & Diagnostics/i)).toBeInTheDocument();
      expect(screen.getByText(/Pipeline & Perception Preferences/i)).toBeInTheDocument();
      expect(screen.getByText(/Local Storage & Provenance Audit/i)).toBeInTheDocument();
    });
  });
});
