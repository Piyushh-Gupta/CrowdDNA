import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../src/api/client';
import { ProductEvents, ProductReports } from '../src/features/product/Product';
import SettingsPage from '../src/features/settings/pages';
import { ThemeProvider, useTheme } from '../src/providers/ThemeProvider';

function ThemeProbe() {
  const { dark, toggle } = useTheme();
  return (
    <button type="button" onClick={toggle}>
      {dark ? 'dark' : 'light'}
    </button>
  );
}

describe('M9.6 Visual Acceptance Closure Frontend Checks', () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.removeAttribute('data-theme');
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('defaults ThemeProvider to light mode and toggles cleanly', () => {
    render(
      <ThemeProvider>
        <ThemeProbe />
      </ThemeProvider>,
    );
    const btn = screen.getByRole('button', { name: 'light' });
    expect(document.documentElement.getAttribute('data-theme')).toBe('light');
    fireEvent.click(btn);
    expect(screen.getByRole('button', { name: 'dark' })).toBeInTheDocument();
    expect(document.documentElement.getAttribute('data-theme')).toBe('dark');
  });

  it('auto-selects completed session in ProductReports and renders KPIs and exports', async () => {
    const jobSummary = {
      job_id: 'job-r1',
      status: 'completed' as const,
      created_at: '2026-12-09T10:00:00Z',
      source_filename: 'MOT20-05-30s.mp4',
      counting_mode: 'hybrid' as const,
      result: {
        has_mot_predictions: true,
        output_video_path: 'annotated.mp4',
        peak_count: 145,
        timeline: [],
      },
    };
    const reportPayload = {
      artifact_id: 'job-r1',
      source_type: 'offline_job',
      generated_at: '2026-12-09T10:01:00Z',
      source_metadata: {},
      analysis_configuration: {},
      executive_summary: 'Observed up to 145 tracked pedestrians in image space.',
      quantitative_findings: {
        analyzed_frames: 250,
        expected_duration_s: 30,
        observed_span_s: 29.8,
        sampling_gaps: 0,
        insufficient_frames: 0,
        empty_frames: 0,
        counting_mode: 'hybrid',
        calibration_mode: 'MODE_A',
        mean_selected_headcount: 112.4,
        peak_selected_headcount: 145,
        peak_selected_s: 14.2,
        note_occupancy_vs_unique: 'Instantaneous occupancy differs from cumulative unique IDs.',
      },
      chronological_narrative: ['Steady moderate occupancy transitioning to peak dense interval.'],
      significant_intervals: [],
      spatial_findings: {
        available: true,
        grid_rows: 2,
        grid_cols: 2,
        coordinate_regime: 'IMAGE_PROXY',
        cells: [],
        hotspots: ['Center corridor'],
        dominant_flow_description: 'Bidirectional movement along central corridor.',
        region_summaries: [],
        virtual_lines: [],
        findings: [],
        limitations: ['Image-plane coordinates only.'],
      },
      chart_insights: [],
      selected_evidence_frames: [],
      possible_explanations: [],
      investigation_recommendations: ['Verify peak interval footage manually.'],
      reliability_and_limitations: ['Dense scenes exhibit occlusion undercounting.'],
      epistemic_notice: 'Experimental heuristic notice: independent validation pending.',
    };

    vi.spyOn(apiClient, 'listJobs').mockResolvedValue([jobSummary] as never);
    vi.spyOn(apiClient, 'getJob').mockResolvedValue(jobSummary as never);
    vi.spyOn(apiClient, 'get').mockImplementation(async (url: string) => {
      if (url.endsWith('/sessions')) return [] as never;
      if (url.endsWith('/report')) return reportPayload as never;
      if (url.endsWith('/telemetry')) return {} as never;
      return [] as never;
    });

    render(
      <MemoryRouter>
        <ProductReports />
      </MemoryRouter>,
    );

    await waitFor(() => expect(screen.getByRole('button', { name: 'Generate report' })).toBeEnabled());
    fireEvent.click(screen.getByText('Report findings and scientific evidence'));
    expect(await screen.findByText(/Observed up to 145 tracked pedestrians/i)).toBeVisible();
    expect(screen.getByText('112.4')).toBeVisible();
    expect(screen.getByRole('heading', { name: 'Generated reports' })).toBeVisible();
    expect(screen.queryByRole('link', { name: 'PDF' })).not.toBeInTheDocument();
  });

  it('filters Events across line crossings, zone alerts, and bookmarks', async () => {
    vi.spyOn(apiClient, 'get').mockResolvedValue([
      {
        kind: 'live',
        artifact: 's1',
        id: 'inc-1',
        revision: 1,
        frame: 12,
        epoch: 1,
        shape: 'North Gate Line',
        type: 'line_crossing',
        time: 4.5,
        track: 7,
        note: '',
        created_at: 100,
        origin: 'server',
      },
      {
        kind: 'live',
        artifact: 's1',
        id: 'inc-2',
        revision: 1,
        frame: 24,
        epoch: 1,
        shape: 'Lobby Zone',
        type: 'zone_capacity_exceeded',
        time: 9.0,
        note: '',
        created_at: 101,
        origin: 'server',
      },
      {
        kind: 'live',
        artifact: 's1',
        id: 'inc-3',
        revision: 1,
        frame: 30,
        epoch: 1,
        shape: 'Scene note',
        type: 'operator_bookmark',
        time: 12.0,
        note: 'Inspect pause',
        created_at: 102,
        origin: 'operator',
      },
    ] as never);

    render(
      <MemoryRouter>
        <ProductEvents />
      </MemoryRouter>,
    );

    await screen.findByText(/North Gate Line/i);
    fireEvent.click(screen.getByRole('button', { name: 'Line Crossings (Exp.)' }));
    expect(screen.getByText(/North Gate Line/i)).toBeVisible();
    expect(screen.queryByText(/Lobby Zone/i)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Bookmarks' }));
    await waitFor(() => expect(screen.getByText(/Scene note/i)).toBeVisible());
    expect(screen.queryByText(/North Gate Line/i)).not.toBeInTheDocument();
  });

  it('displays updated YOLOv8s + BoT-SORT model options in SettingsPage', async () => {
    vi.spyOn(apiClient, 'getHealth').mockResolvedValue({ status: 'healthy', timestamp: '2026-12-09', version: '1.0' });
    vi.spyOn(apiClient, 'getReady').mockResolvedValue({ status: 'ready', ready: true, model_loaded: true, device: 'cpu' });
    vi.spyOn(apiClient, 'getVersion').mockResolvedValue({ api_version: '1.0', engine_version: '1.0' });

    render(
      <MemoryRouter>
        <SettingsPage />
      </MemoryRouter>,
    );

    expect(await screen.findByTestId('settings-page')).toBeInTheDocument();
    expect(screen.getAllByRole('option', { name: /YOLOv8s \+ BoT-SORT/i }).length).toBeGreaterThanOrEqual(2);
    expect(screen.queryByText(/YOLOv8n \+ ByteTrack/i)).not.toBeInTheDocument();
  });
});
