import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import type { JobResponse, TimelineEntryDTO } from '../src/api/types';
import { AnalysisSummaryHero } from '../src/features/dashboard/components/AnalysisSummaryHero';
import { CrowdIntelligenceCard } from '../src/features/dashboard/components/CrowdIntelligenceCard';
import { RegionRiskBreakdown } from '../src/features/dashboard/components/RegionRiskBreakdown';

const sampleTimelineEntry: TimelineEntryDTO = {
  frame_index: 18,
  status: 'CALIBRATION_REQUIRED',
  scope: 'SCENE',
  pedestrian_count: 2,
  active_tracks: 2,
  unique_identities: 6,
  bbox_coverage_proxy: 0.0103,
  flow_order_param: 0.89,
  stagnant_ratio: 0.0,
  counterflow_ratio: 0.0,
  density_mode: 'IMAGE_PROXY',
  predictions: [
    {
      region_id: 0,
      label: 'Safe',
      confidence: 0.85,
      status: 'CALIBRATION_REQUIRED',
      scope: 'SCENE',
    },
  ],
  indicators: [
    {
      indicator_id: 'IND_OCCUPANCY',
      name: 'High Local Occupancy',
      state: 'NORMAL',
      value: 0.0103,
      unit: 'ratio',
      region_id: 'global_scene',
      timestamp_s: 2.0,
      window_duration_s: 3.0,
      explanation: 'Region global_scene bbox coverage proxy is 0.01.',
      confidence: 0.9,
      evidence: {
        bbox_coverage_proxy: 0.0103,
        pedestrian_count: 2,
        persistence_frames: 0,
      },
    },
  ],
};

const sampleJob: JobResponse = {
  job_id: 'interp-job-1234',
  status: 'completed',
  source_filename: 'pets09_s2l1_real_sample.mp4',
  counting_mode: 'discrete_tracking',
  created_at: '2026-12-06T12:00:00Z',
  completed_at: '2026-12-06T12:00:06Z',
  result: {
    output_video_path: 'data/jobs/interp-job-1234/annotated.mp4',
    calibration: { is_calibrated: false },
    metadata: {
      fps: 25,
      width: 768,
      height: 576,
      frame_count: 125,
      duration_seconds: 5.0,
      sample_rate: 18,
    },
    timeline: [sampleTimelineEntry],
  },
};

describe('Results Experience & Scientific Interpretability', () => {
  it('AnalysisSummaryHero highlights key findings, mode, limitations, and peak frame jump', () => {
    const jumpSpy = vi.fn();
    render(
      <MemoryRouter>
        <AnalysisSummaryHero job={sampleJob} onJumpToFrame={jumpSpy} />
      </MemoryRouter>
    );

    expect(screen.getByTestId('analysis-summary-hero')).toBeInTheDocument();
    expect(screen.getByText(/pets09_s2l1_real_sample\.mp4/i)).toBeInTheDocument();
    expect(screen.getByText(/UNVALIDATED_EXPERIMENTAL_HEURISTIC/i)).toBeInTheDocument();
    expect(screen.getByText(/MODE A: IMAGE PROXY/i)).toBeInTheDocument();

    fireEvent.click(screen.getByTestId('jump-peak-frame-btn'));
    expect(jumpSpy).toHaveBeenCalledWith(0);
  });

  it('CrowdIntelligenceCard provides 6-section structured evidence explaining formulas, persistence_frames=0, and confidence origin', () => {
    render(
      <CrowdIntelligenceCard
        activeFrameEntry={sampleTimelineEntry}
        frameIndex={0}
        fps={25}
        metadata={sampleJob.result?.metadata}
      />
    );

    expect(screen.getByText(/A\. PER-FRAME OBSERVED MEASUREMENTS/i)).toBeInTheDocument();
    expect(screen.getByText(/B\. Derived Crowd-Flow Indicators/i)).toBeInTheDocument();

    fireEvent.click(screen.getByText('Explain Evidence ▼'));

    const drawer = screen.getByTestId('evidence-drawer-IND_OCCUPANCY');
    expect(drawer).toBeInTheDocument();
    expect(drawer).toHaveTextContent(/1\. PLAIN-LANGUAGE EXPLANATION/i);
    expect(drawer).toHaveTextContent(/2\. OBSERVED EVIDENCE IN THIS ANALYSIS/i);
    expect(drawer).toHaveTextContent(/persistence_frames is 0 because the indicator is currently in NORMAL/i);
    expect(drawer).toHaveTextContent(/3\. CALCULATION & METHODOLOGY/i);
    expect(drawer).toHaveTextContent(/bbox_union_coverage_proxy = area\(union_i/i);
    expect(drawer).toHaveTextContent(/5\. LIMITATIONS, ASSUMPTIONS & CONFIDENCE PROVENANCE/i);
    expect(drawer).toHaveTextContent(/6\. Traceable Technical Details/i);
  });

  it('RegionRiskBreakdown gates risk label and confidence fail-closed when CALIBRATION_REQUIRED', () => {
    render(
      <RegionRiskBreakdown
        activeFrameEntry={sampleTimelineEntry}
        frameIndex={0}
        fps={25}
        isCalibrated={false}
        modelName="RandomForest"
      />
    );

    expect(screen.getByTestId('scene-risk-label')).toHaveTextContent('CALIBRATION_REQUIRED');
    expect(screen.getByTestId('scene-risk-confidence')).toHaveTextContent(
      /Unavailable \(Calibration Required\)/i
    );
    expect(screen.getByTestId('uncalibrated-warning')).toHaveTextContent(
      /Fail-closed gating withholds/i
    );
  });
});
