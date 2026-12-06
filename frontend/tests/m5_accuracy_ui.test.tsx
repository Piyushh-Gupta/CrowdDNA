import { describe, expect, it } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import type { JobResponse, TimelineEntryDTO } from '../src/api/types';
import { AnalysisSummaryHero } from '../src/features/dashboard/components/AnalysisSummaryHero';
import { CrowdIntelligenceCard } from '../src/features/dashboard/components/CrowdIntelligenceCard';
import { OutputVideoCard } from '../src/features/dashboard/components/OutputVideoCard';
import { RegionRiskBreakdown } from '../src/features/dashboard/components/RegionRiskBreakdown';
import { RiskTimeline } from '../src/features/dashboard/components/RiskTimeline';
import {
  computeRenderedVideoRect,
  getConfidenceColor,
  getTrackIdColor,
} from '../src/features/dashboard/components/VideoPlayerWithCanvas';
import { getFrameRisk } from '../src/features/dashboard/components/riskUtils';

const entryWithExactTimestamps: TimelineEntryDTO = {
  frame_index: 85,
  source_frame_index: 425,
  timestamp_s: 17.0,
  status: 'CALIBRATION_REQUIRED',
  scope: 'SCENE',
  pedestrian_count: 42,
  active_tracks: 42,
  unique_identities: 98,
  bbox_coverage_proxy: 0.24,
  flow_order_param: 0.61,
  stagnant_ratio: 0.12,
  counterflow_ratio: 0.08,
  density_mode: 'IMAGE_PROXY',
  predictions: [
    {
      region_id: 0,
      label: 'CALIBRATION_REQUIRED',
      confidence: 0.0,
      status: 'CALIBRATION_REQUIRED',
      scope: 'SCENE',
    },
  ],
  indicators: [
    {
      indicator_id: 'IND_OCCUPANCY',
      name: 'High Local Occupancy',
      state: 'NORMAL',
      value: 0.24,
      unit: 'ratio',
      region_id: 'global_scene',
      timestamp_s: 17.0,
      window_duration_s: 3.0,
      explanation: 'Region global_scene bbox coverage proxy is 0.24.',
      confidence: 1.0,
      confidence_semantics: 'DATA_SUFFICIENCY_RATIO',
      validation_status: 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
      evidence_quality: 'FULL_WINDOW',
      evidence: { bbox_coverage_proxy: 0.24, pedestrian_count: 42 },
    },
  ],
};

const m5Job: JobResponse = {
  job_id: 'm5-job-425',
  status: 'completed',
  source_filename: 'MOT20-01.mp4',
  counting_mode: 'discrete_tracking',
  created_at: '2026-12-06T16:00:00Z',
  result: {
    output_video_path: 'data/jobs/m5-job-425/annotated.mp4',
    has_mot_predictions: true,
    calibration: { is_calibrated: false },
    metadata: {
      fps: 25,
      width: 1920,
      height: 1080,
      frame_count: 429,
      duration_seconds: 17.16,
      sample_rate: 5,
      effective_fps: 5.0,
      analyzed_frames: 86,
      detector_model: 'yolov8s.pt',
      detector_imgsz: 1600,
      detector_conf: 0.12,
      tracker_type: 'botsort',
    },
    timeline: [entryWithExactTimestamps],
  },
};

describe('M5 Accuracy, Source Timestamps & Fail-Closed Gating UI', () => {
  it('renders exact source frame index and 17.00s timestamp instead of sample-compressed 3.40s', () => {
    render(
      <RegionRiskBreakdown
        activeFrameEntry={entryWithExactTimestamps}
        frameIndex={85}
        fps={25}
        isCalibrated={false}
      />
    );
    expect(screen.getByText(/Frame #425 \(17\.00s\)/i)).toBeInTheDocument();
    expect(screen.getByTestId('scene-risk-label')).toHaveTextContent('CALIBRATION_REQUIRED');
    expect(screen.getByTestId('scene-risk-confidence')).toHaveTextContent(
      /Unavailable \(Calibration Required\)/i
    );
  });

  it('RiskTimeline & getFrameRisk treat CALIBRATION_REQUIRED as Unavailable rather than Safe', () => {
    expect(getFrameRisk(entryWithExactTimestamps)).toBe('Unavailable');
    render(
      <RiskTimeline
        timeline={[entryWithExactTimestamps]}
        fps={25}
        activeFrameIndex={0}
        onSelectFrame={() => {}}
      />
    );
    expect(screen.getByTestId('active-frame-risk-badge')).toHaveTextContent('Frame #425: Unavailable');
  });

  it('AnalysisSummaryHero shows BoT-SORT / yolov8s provenance, gates risk regime, and links MOT export', () => {
    render(
      <MemoryRouter>
        <AnalysisSummaryHero job={m5Job} onJumpToFrame={() => {}} />
      </MemoryRouter>
    );
    expect(screen.getByText(/yolov8s\.pt@1600 \+ BoT-SORT/i)).toBeInTheDocument();
    expect(screen.getByText(/Risk Classification Gated \(Calibration Required\)/i)).toBeInTheDocument();
    const motLink = screen.getByRole('link', { name: /Export MOT \(\.txt\)/i });
    expect(motLink).toHaveAttribute('href', expect.stringContaining('/jobs/m5-job-425/export/mot'));
  });

  it('OutputVideoCard includes MOT Tracks export link and CrowdIntelligenceCard labels Data Sufficiency', () => {
    render(
      <>
        <OutputVideoCard
          outputVideoPath="annotated.mp4"
          jobId="m5-job-425"
          timeline={[entryWithExactTimestamps]}
          fps={25}
          activeFrameIndex={0}
        />
        <CrowdIntelligenceCard
          activeFrameEntry={entryWithExactTimestamps}
          frameIndex={85}
          fps={25}
          metadata={m5Job.result?.metadata}
        />
      </>
    );

    const motBtn = screen.getByRole('link', { name: /MOT Tracks \(\.txt\)/i });
    expect(motBtn).toHaveAttribute('href', expect.stringContaining('/jobs/m5-job-425/export/mot'));
    expect(screen.getByText(/YOLOV8S\.PT \+ BoT-SORT/i)).toBeInTheDocument();
    expect(screen.getByText(/BoT-SORT IDs/i)).toBeInTheDocument();
  });

  it('displays legacy notice and unavailable MOT export state for pre-M5 jobs lacking MOT tracks', () => {
    const legacyJob: JobResponse = {
      job_id: 'legacy-m4-job',
      status: 'completed',
      source_filename: 'old_m4_run.mp4',
      counting_mode: 'discrete_tracking',
      created_at: '2026-12-01T00:00:00Z',
      result: {
        output_video_path: 'data/jobs/legacy-m4-job/annotated.mp4',
        has_mot_predictions: false,
        calibration: { is_calibrated: false },
        metadata: {
          fps: 25,
          width: 1920,
          height: 1080,
          frame_count: 429,
          duration_seconds: 17.16,
          sample_rate: 5,
        },
        timeline: [
          {
            frame_index: 0,
            pedestrian_count: 11,
            active_tracks: 11,
            unique_identities: 11,
            predictions: [{ region_id: 0, label: 'Congesting', confidence: 0.7, status: 'CALIBRATION_REQUIRED', scope: 'SCENE' }],
          },
        ],
      },
    };

    render(
      <MemoryRouter>
        <AnalysisSummaryHero job={legacyJob} />
        <OutputVideoCard
          outputVideoPath="annotated.mp4"
          jobId="legacy-m4-job"
          timeline={legacyJob.result?.timeline}
          fps={25}
          hasMotTracks={false}
        />
      </MemoryRouter>
    );

    expect(screen.getByTestId('legacy-job-notice')).toBeInTheDocument();
    expect(screen.getByTestId('mot-export-unavailable')).toBeInTheDocument();
    expect(screen.getByTestId('video-mot-unavailable')).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: /Export MOT/i })).not.toBeInTheDocument();
  });

  it('distinguishes raw YOLO detections, active tracks, CSRNet integral, final hybrid estimate, and standalone density', () => {
    const hybridEntry: TimelineEntryDTO = {
      ...entryWithExactTimestamps,
      frame_index: 0,
      source_frame_index: 1,
      timestamp_s: 0.0,
      pedestrian_count: 30,
      active_tracks: 27,
      unique_identities: 27,
      density_map_count: 36.66,
      density_assisted_count: 37,
      estimation_method: 'DENSITY_ASSISTED_HYBRID',
    };
    const hybridJob: JobResponse = {
      ...m5Job,
      job_id: 'hybrid-semantics-job',
      counting_mode: 'hybrid',
      result: {
        ...m5Job.result!,
        timeline: [hybridEntry],
      },
    };

    const { rerender } = render(
      <MemoryRouter>
        <AnalysisSummaryHero job={hybridJob} />
        <CrowdIntelligenceCard
          activeFrameEntry={hybridEntry}
          frameIndex={0}
          fps={25}
          metadata={hybridJob.result?.metadata}
        />
      </MemoryRouter>
    );

    expect(screen.getByText(/1\. FINAL HYBRID HEADCOUNT ESTIMATE/i)).toBeInTheDocument();
    expect(screen.getByText(/Active tracks peak: 27 • Raw YOLO peak: 30/i)).toBeInTheDocument();
    expect(screen.getByTestId('telemetry-ped-count')).toHaveTextContent('30');
    expect(screen.getByTestId('telemetry-active-tracks')).toHaveTextContent('27');
    expect(screen.getByTestId('telemetry-unique-ids')).toHaveTextContent('27');
    expect(screen.getByTestId('telemetry-density-breakdown')).toHaveTextContent(
      /Density-Estimated Headcount \(CSRNet\): 36\.7 heads/i
    );
    expect(screen.getByTestId('telemetry-density-breakdown')).toHaveTextContent(/Final Hybrid Headcount: 37/i);

    const standaloneEntry: TimelineEntryDTO = {
      ...hybridEntry,
      estimation_method: 'STANDALONE_DENSITY',
    };
    rerender(
      <MemoryRouter>
        <CrowdIntelligenceCard
          activeFrameEntry={standaloneEntry}
          frameIndex={0}
          fps={25}
          metadata={hybridJob.result?.metadata}
        />
      </MemoryRouter>
    );
    expect(screen.getByTestId('telemetry-density-breakdown')).toHaveTextContent(/Standalone Density Headcount: 37/i);
  });

  it('supports Track ID, Detection Confidence, and Experimental Indicator visualization modes + toggles cleanly', () => {
    expect(getTrackIdColor(1)).toBe(getTrackIdColor(1));
    expect(getTrackIdColor(1)).not.toBe(getTrackIdColor(2));
    expect(getConfidenceColor(0.85).tier).toBe('high');
    expect(getConfidenceColor(0.32).tier).toBe('medium');
    expect(getConfidenceColor(0.14).tier).toBe('low');
    expect(getConfidenceColor(null).tier).toBe('na');

    // Pillarboxed wide container (MOT20-05 1654x1080 inside 1100x560)
    const pillar = computeRenderedVideoRect(1100, 560, 1654, 1080, 'contain');
    expect(pillar.offsetY).toBe(0);
    expect(pillar.renderedH).toBeCloseTo(560, 1);
    expect(pillar.renderedW).toBeCloseTo(560 * (1654 / 1080), 1);
    expect(pillar.offsetX).toBeCloseTo((1100 - pillar.renderedW) / 2, 1);

    // Letterboxed tall container (1920x1080 inside 500x600)
    const letter = computeRenderedVideoRect(500, 600, 1920, 1080, 'contain');
    expect(letter.offsetX).toBe(0);
    expect(letter.renderedW).toBeCloseTo(500, 1);
    expect(letter.renderedH).toBeCloseTo(500 / (1920 / 1080), 1);
    expect(letter.offsetY).toBeCloseTo((600 - letter.renderedH) / 2, 1);

    const { rerender } = render(
      <OutputVideoCard
        outputVideoPath="annotated.mp4"
        jobId="m5-job-425"
        timeline={[entryWithExactTimestamps]}
        fps={25}
        metadata={m5Job.result?.metadata}
        motPredictions={[
          { frame: 425, track_id: 1, x: 20, y: 30, w: 60, h: 120, conf: 0.72 },
          { frame: 425, track_id: 2, x: 120, y: 30, w: 60, h: 120, conf: 0.21 },
        ]}
        hasSourceVideo={true}
        activeFrameIndex={0}
      />
    );

    const videoEl = screen.getByTestId('output-video-player');
    expect(videoEl).toHaveAttribute('src', expect.stringContaining('/jobs/m5-job-425/video/source'));
    expect(screen.getByRole('link', { name: /Download MP4/i })).toHaveAttribute(
      'href',
      expect.stringContaining('/jobs/m5-job-425/video')
    );

    const modeSelect = screen.getByTestId('overlay-mode-select') as HTMLSelectElement;
    expect(modeSelect.value).toBe('track_id');
    expect(screen.getByTestId('overlay-source-distinction')).toHaveTextContent(
      /Clean Unannotated Source Stream/i
    );
    expect(screen.getByTestId('visualization-legend')).toHaveTextContent(/Track ID Palette/i);

    fireEvent.change(modeSelect, { target: { value: 'confidence' } });
    expect(screen.getByTestId('visualization-legend')).toHaveTextContent(/Detection Confidence Legend/i);
    expect(screen.getByTestId('visualization-legend')).toHaveTextContent(/0\.25–0\.49/i);

    fireEvent.change(modeSelect, { target: { value: 'indicators' } });
    expect(screen.getByTestId('visualization-legend')).toHaveTextContent(/Experimental Crowd Indicators/i);

    const boxToggle = screen.getByTestId('toggle-boxes') as HTMLInputElement;
    const idToggle = screen.getByTestId('toggle-track-ids') as HTMLInputElement;
    expect(boxToggle.disabled).toBe(false);
    expect(boxToggle.checked).toBe(true);
    expect(idToggle.checked).toBe(true);
    fireEvent.click(boxToggle);
    fireEvent.click(idToggle);
    expect(boxToggle.checked).toBe(false);
    expect(idToggle.checked).toBe(false);

    // Without clean source video, player falls back to baked MP4 & disables duplicate Canvas boxes
    rerender(
      <OutputVideoCard
        outputVideoPath="annotated.mp4"
        jobId="m5-job-425"
        timeline={[entryWithExactTimestamps]}
        fps={25}
        metadata={m5Job.result?.metadata}
        hasSourceVideo={false}
        activeFrameIndex={0}
      />
    );
    expect(screen.getByTestId('output-video-player')).toHaveAttribute(
      'src',
      expect.stringContaining('/jobs/m5-job-425/video')
    );
    expect((screen.getByTestId('toggle-boxes') as HTMLInputElement).disabled).toBe(true);
    expect((screen.getByTestId('toggle-track-ids') as HTMLInputElement).disabled).toBe(true);
    expect(screen.getByTestId('overlay-source-distinction')).toHaveTextContent(/prevent duplicate boxes/i);
  });
});
