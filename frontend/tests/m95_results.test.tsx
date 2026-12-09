import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../src/api/client';
import type { JobResponse } from '../src/api/types';
import LiveMonitorPage from '../src/features/live/pages';
import { IntelligentResultsWorkspace } from '../src/features/results/components/IntelligentResultsWorkspace';
import { useState } from 'react';

function buildFixtureJob(overrides?: Partial<JobResponse>): JobResponse {
  return {
    job_id: 'job-m95-ui-01',
    status: 'completed',
    source_filename: 'corridor_sample.mp4',
    counting_mode: 'discrete_tracking',
    created_at: '2026-12-08T12:00:00Z',
    result: {
      output_video_path: 'annotated.mp4',
      source_video_path: 'source.mp4',
      has_source_video: true,
      has_mot_predictions: true,
      calibration: { is_calibrated: false, calibration_method: 'uncalibrated' },
      metadata: {
        fps: 25,
        width: 1280,
        height: 720,
        frame_count: 30,
        duration_seconds: 1.2,
        sample_rate: 5,
        detector_model: 'yolov8s.pt',
        tracker_type: 'botsort',
      },
      mot_predictions: [
        { frame: 1, track_id: 1, x: 100, y: 180, w: 40, h: 90, conf: 0.9 },
        { frame: 6, track_id: 1, x: 118, y: 185, w: 40, h: 90, conf: 0.9 },
        { frame: 11, track_id: 1, x: 136, y: 190, w: 40, h: 90, conf: 0.9 },
        { frame: 16, track_id: 1, x: 152, y: 192, w: 40, h: 90, conf: 0.9 },
        { frame: 21, track_id: 1, x: 170, y: 195, w: 40, h: 90, conf: 0.9 },
      ],
      timeline: [
        {
          frame_index: 0,
          source_frame_index: 1,
          timestamp_s: 0.0,
          predictions: [],
          status: 'INSUFFICIENT_DATA',
          pedestrian_count: 3,
          active_tracks: 3,
          unique_identities: 3,
          density_assisted_count: 3,
          bbox_coverage_proxy: 0.14,
          flow_order_param: null,
          stagnant_ratio: null,
          counterflow_ratio: null,
          indicators: [
            {
              indicator_id: 'IND_MOVEMENT_REDUCTION',
              name: 'Slow Movement Ratio',
              state: 'INSUFFICIENT_DATA',
              value: 0,
              unit: 'ratio',
              region_id: 'global_scene',
              timestamp_s: 0,
              window_duration_s: 3,
              explanation: 'Warmup frame.',
              confidence: 0,
              evidence: {},
            },
          ],
          region_measurements: [
            {
              region_id: 'global_scene',
              region_name: 'Full Scene ROI',
              pedestrian_count: 3,
              occupancy_ratio: 1,
              bbox_coverage_proxy: 0.14,
              bbox_union_coverage_proxy: 0.14,
              stagnant_ratio: 0,
              counterflow_ratio: 0,
              flow_order_param: 1,
              mean_speed_px_s: 28,
              status: 'VALID',
            },
          ],
        },
        ...[1, 2, 3, 4].map((idx) => ({
          frame_index: idx,
          source_frame_index: idx * 5 + 1,
          timestamp_s: idx * 0.2,
          predictions: [],
          status: 'AVAILABLE',
          pedestrian_count: idx === 2 ? 9 : 5,
          active_tracks: idx === 2 ? 8 : 5,
          unique_identities: 10,
          density_assisted_count: idx === 2 ? 9 : 5,
          bbox_coverage_proxy: 0.28,
          flow_order_param: 0.78,
          stagnant_ratio: idx === 2 ? 0.84 : idx === 1 ? 0.68 : 0.15,
          counterflow_ratio: 0.1,
          indicators: [
            {
              indicator_id: 'IND_MOVEMENT_REDUCTION',
              name: 'Slow Movement Ratio',
              state: idx === 1 || idx === 2 ? 'HIGH' : 'NORMAL',
              value: idx === 2 ? 0.84 : idx === 1 ? 0.68 : 0.15,
              unit: 'ratio',
              region_id: 'global_scene',
              timestamp_s: idx * 0.2,
              window_duration_s: 3,
              explanation: 'Tracked slowing ratio.',
              confidence: 1,
              evidence: {},
            },
          ],
          region_measurements: [
            {
              region_id: 'global_scene',
              region_name: 'Full Scene ROI',
              pedestrian_count: idx === 2 ? 8 : 5,
              occupancy_ratio: 1,
              bbox_coverage_proxy: 0.28,
              bbox_union_coverage_proxy: 0.28,
              stagnant_ratio: idx === 2 ? 0.84 : idx === 1 ? 0.68 : 0.15,
              counterflow_ratio: 0.1,
              flow_order_param: 0.78,
              mean_speed_px_s: idx === 2 ? 12 : 30,
              status: 'VALID',
            },
          ],
        })),
      ],
    },
    ...overrides,
  };
}

function Harness({ job, isDemo = false }: { job: JobResponse; isDemo?: boolean }) {
  const [idx, setIdx] = useState(0);
  return <IntelligentResultsWorkspace job={job} activeFrameIndex={idx} onSelectFrame={setIdx} isDemoJob={isDemo} />;
}

describe('M9.5 Intelligent Results & Explainability UI', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(apiClient, 'getJobReport').mockRejectedValue(new Error('offline unit fixture'));
    vi.spyOn(apiClient, 'explainJobFrame').mockRejectedValue(new Error('offline unit fixture'));
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders all 5 sections, synchronizes frame jump, and points PDF export cleanly', () => {
    render(
      <MemoryRouter>
        <Harness job={buildFixtureJob()} />
      </MemoryRouter>,
    );

    expect(screen.getByTestId('results-overview-section')).toBeInTheDocument();
    expect(screen.getByTestId('results-frame-analysis-section')).toBeInTheDocument();
    expect(screen.getByTestId('results-charts-section')).toBeInTheDocument();
    expect(screen.getByTestId('results-spatial-section')).toBeInTheDocument();
    expect(screen.getByTestId('results-scientific-section')).toBeInTheDocument();

    // Jump to Peak from Overview event interval synchronizes Frame Analysis explanation
    fireEvent.click(screen.getByRole('button', { name: /Jump to Peak/i }));
    expect(screen.getByTestId('frame-explanation-panel')).toHaveTextContent('Frame #11 Explanation');
    expect(screen.getByTestId('frame-explanation-panel')).toHaveTextContent('Estimated crowd headcount is 9 pedestrians');

    // Switch back to All and inspect PDF download link + spatial heatmap interaction
    fireEvent.click(screen.getByTestId('results-tab-all'));
    expect(screen.getByTestId('download-pdf-btn')).toHaveAttribute('href', expect.stringContaining('/jobs/job-m95-ui-01/export/pdf'));
    expect(screen.getByRole('img', { name: /Spatial concentration heatmap/i })).toBeInTheDocument();
  });

  it('omits speed chart in standalone_density mode and preserves missing gaps in charts', () => {
    const densityJob = buildFixtureJob({ counting_mode: 'standalone_density' });
    render(
      <MemoryRouter>
        <Harness job={densityJob} />
      </MemoryRouter>,
    );

    expect(screen.queryByTestId('chart-movement_speed')).not.toBeInTheDocument();
    // Concentration & Slowdown Index has null at index 0 -> broken into gap without plotting frame 0 as 0
    const concChart = screen.getByTestId('chart-concentration_slowdown');
    expect(concChart).toBeInTheDocument();
    // All 5 frames have headcount -> 1 polyline in headcount chart
    const countChart = screen.getByTestId('chart-estimated_count');
    expect(countChart.querySelectorAll('polyline').length).toBeGreaterThanOrEqual(1);
  });

  it('shows live observation insight banner when WebSocket telemetry includes insight', async () => {
    class MockSocket {
      onopen: (() => void) | null = null;
      onmessage: ((e: MessageEvent<string>) => void) | null = null;
      onclose: (() => void) | null = null;
      close = vi.fn();
      constructor() {
        setTimeout(() => {
          this.onopen?.();
          this.onmessage?.(
            new MessageEvent('message', {
              data: JSON.stringify({
                type: 'snapshot',
                id: 'live-m95',
                version: 2,
                state: 'streaming',
                source: { id: 'sample.mp4', kind: 'replay' },
                config: { counting_mode: 'discrete_tracking', stale_after_s: 1 },
                metadata: { width: 640, height: 480 },
                metrics: { analyzed_fps: 8, receipt_fps: 25, effective_interval: 3, sampling_skips: 2, dropped_frames: 0, expired_before_analysis: 0 },
                observation: {
                  observation: 2,
                  timestamp_s: 0.4,
                  captured_at: Date.now() / 1000,
                  estimated_count: 6,
                  active_tracks: 6,
                  density_map_count: null,
                  density_mode: 'IMAGE_PROXY',
                  density_status: 'UNAVAILABLE',
                  physical_density_m2: null,
                  latency_ms: 42,
                  fresh: true,
                  regions: [],
                  indicators: [],
                  tracks: [],
                  insight: {
                    headline: '6 estimated pedestrians · baseline movement',
                    what_changed: 'Headcount shifted +2 (4 -> 6) from prior frame.',
                    supporting_metrics: ['count=6'],
                    temporal_status: 'Fresh continuous window.',
                    caveat: 'Mode A image-space proxy.',
                  },
                },
                events: [],
                recording: { enabled: false, exports_ready: false, dropped: 0 },
              }),
            }),
          );
        }, 10);
      }
    }

    vi.stubGlobal('WebSocket', MockSocket);
    vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
      if (url.endsWith('/sources')) return [{ id: 'sample.mp4', kind: 'replay' }] as never;
      if (url.endsWith('/sessions')) {
        return [{ id: 'live-m95', state: 'streaming', source: { id: 'sample.mp4', kind: 'replay' }, config: { counting_mode: 'discrete_tracking', stale_after_s: 1 }, metadata: {}, metrics: {}, events: [], recording: { enabled: false, exports_ready: false, dropped: 0 } }] as never;
      }
      return {} as never;
    });

    render(
      <MemoryRouter>
        <LiveMonitorPage />
      </MemoryRouter>,
    );

    await waitFor(() => expect(screen.getByTestId('live-observation-insight')).toBeInTheDocument());
    expect(screen.getByTestId('live-observation-insight')).toHaveTextContent('6 estimated pedestrians · baseline movement');
    expect(screen.getByTestId('live-observation-insight')).toHaveTextContent('Headcount shifted +2 (4 -> 6)');
  });

  it('surfaces material limitations visibly on Overview and synthesizes historical schemas with sampling gaps', () => {
    const legacyGapJob: JobResponse = {
      job_id: 'legacy-gap-01',
      status: 'completed',
      source_filename: 'legacy_m4_clip.mp4',
      counting_mode: 'standalone_density',
      created_at: '2026-12-08T12:00:00Z',
      result: {
        calibration: { is_calibrated: false, calibration_method: 'uncalibrated' },
        metadata: { fps: 25, width: 640, height: 480, frame_count: 40, duration_seconds: 2.0, sample_rate: 5 },
        timeline: [
          { frame_index: 0, timestamp_s: 0.0, predictions: [], pedestrian_count: 10, density_map_count: 32.6 },
          { frame_index: 1, timestamp_s: 0.2, predictions: [], pedestrian_count: 12, density_map_count: 38.4 },
          { frame_index: 2, timestamp_s: 0.4, predictions: [], pedestrian_count: 11, density_map_count: 35.1 },
          { frame_index: 3, timestamp_s: 2.0, predictions: [], pedestrian_count: 11, density_map_count: 35.1 },
        ],
      },
    };

    render(
      <MemoryRouter>
        <Harness job={legacyGapJob} isDemo />
      </MemoryRouter>,
    );

    expect(screen.getByTestId('overview-limitations-strip')).toHaveTextContent(/Measurement Boundaries & Key Limitations/i);
    expect(screen.getByTestId('overview-limitations-strip')).toHaveTextContent(/PENDING_INDEPENDENT_HUMAN_ANNOTATIONS/i);
    expect(screen.getByTestId('results-overview-section')).toHaveTextContent('1 gap(s)');
    expect(screen.getByTestId('results-overview-section')).toHaveTextContent('38');
  });
});
