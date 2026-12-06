import { describe, it, expect } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { CrowdIntelligenceCard } from '../src/features/dashboard/components/CrowdIntelligenceCard';
import type { TimelineEntryDTO, IndicatorDTO } from '../src/api/types';

describe('CrowdIntelligenceCard M3 Indicator Tests (Remediated)', () => {
  it('does NOT generate synthetic indicators when backend payload lacks indicators (INSUFFICIENT_DATA)', () => {
    const entryWithoutIndicators: TimelineEntryDTO = {
      frame_index: 10,
      predictions: [],
      status: 'INSUFFICIENT_DATA',
      scope: 'SCENE',
      pedestrian_count: 5,
      active_tracks: 4,
      unique_identities: 8,
      bbox_coverage_proxy: 0.12,
      flow_order_param: 0.85,
      stagnant_ratio: 0.10,
      density_mode: 'IMAGE_PROXY',
      indicators: [],
      region_measurements: [],
    };

    render(
      <CrowdIntelligenceCard
        activeFrameEntry={entryWithoutIndicators}
        frameIndex={10}
        fps={25}
      />
    );

    expect(screen.getByTestId('crowd-intelligence-card')).toBeInTheDocument();
    expect(screen.getByTestId('no-indicators-state')).toBeInTheDocument();
    expect(screen.getByTestId('indicator-status-badge')).toHaveTextContent('INSUFFICIENT_DATA');

    // Prove NO synthetic indicators are generated
    expect(screen.queryByTestId('indicators-list')).not.toBeInTheDocument();
    expect(screen.queryByText('High Local Occupancy')).not.toBeInTheDocument();
    expect(screen.queryByText('Sustained Movement Reduction')).not.toBeInTheDocument();
    expect(screen.queryByText('Counter-Flow Intensity')).not.toBeInTheDocument();
    expect(screen.queryByText('Combined Congestion Warning')).not.toBeInTheDocument();
  });

  it('renders UNAVAILABLE state when status is UNAVAILABLE and indicators are empty', () => {
    const entryUnavailable: TimelineEntryDTO = {
      frame_index: 0,
      predictions: [],
      status: 'UNAVAILABLE',
      scope: 'SCENE',
      indicators: [],
      region_measurements: [],
    };

    render(
      <CrowdIntelligenceCard
        activeFrameEntry={entryUnavailable}
        frameIndex={0}
        fps={25}
      />
    );

    expect(screen.getByTestId('indicator-status-badge')).toHaveTextContent('UNAVAILABLE');
    expect(screen.queryByTestId('indicators-list')).not.toBeInTheDocument();
  });

  it('renders genuine backend indicators with evidence drawer when indicators are provided', () => {
    const genuineIndicators: IndicatorDTO[] = [
      {
        indicator_id: 'IND_HIGH_DENSITY',
        name: 'High Local Density',
        state: 'CRITICAL',
        value: 4.25,
        unit: 'ped/m²',
        region_id: 'corridor_gate',
        timestamp_s: 2.5,
        window_duration_s: 3.0,
        explanation: 'Local physical density exceeds crowd safety critical threshold (4.0 ped/m²).',
        confidence: 0.95,
        evidence: {
          density_ped_m2: 4.25,
          active_pedestrians: 18,
          calibrated_area_m2: 4.24,
        },
      },
    ];

    const entryWithIndicators: TimelineEntryDTO = {
      frame_index: 25,
      predictions: [],
      status: 'AVAILABLE',
      scope: 'SCENE',
      pedestrian_count: 18,
      active_tracks: 16,
      unique_identities: 22,
      bbox_coverage_proxy: 0.45,
      flow_order_param: 0.62,
      stagnant_ratio: 0.35,
      density_mode: 'PHYSICAL',
      indicators: genuineIndicators,
      region_measurements: [],
    };

    render(
      <CrowdIntelligenceCard
        activeFrameEntry={entryWithIndicators}
        frameIndex={25}
        fps={10}
      />
    );

    expect(screen.getByTestId('indicators-list')).toBeInTheDocument();
    expect(screen.getByText('High Local Density')).toBeInTheDocument();
    expect(screen.getByText('CRITICAL')).toBeInTheDocument();
    expect(screen.getByText('Value: 4.25 ped/m²')).toBeInTheDocument();

    // Test evidence drawer expansion
    const explainButton = screen.getByText('Explain Evidence ▼');
    fireEvent.click(explainButton);

    expect(screen.getByTestId('evidence-drawer-IND_HIGH_DENSITY')).toBeInTheDocument();
    expect(screen.getAllByText(/4\.25/).length).toBeGreaterThanOrEqual(1);
  });

  it('renders dashes instead of fabricated numbers when telemetry fields are null', () => {
    const emptyTelemetryEntry: TimelineEntryDTO = {
      frame_index: 1,
      predictions: [],
      status: 'UNAVAILABLE',
      scope: 'SCENE',
      pedestrian_count: null,
      active_tracks: null,
      unique_identities: null,
      bbox_coverage_proxy: null,
      flow_order_param: null,
      stagnant_ratio: null,
      indicators: [],
      region_measurements: [],
    };

    render(
      <CrowdIntelligenceCard
        activeFrameEntry={emptyTelemetryEntry}
        frameIndex={1}
        fps={25}
      />
    );

    expect(screen.getByTestId('telemetry-ped-count')).toHaveTextContent('—');
    expect(screen.getByTestId('telemetry-active-tracks')).toHaveTextContent('—');
    expect(screen.getByTestId('telemetry-unique-ids')).toHaveTextContent('—');
    expect(screen.getByTestId('telemetry-coverage-proxy')).toHaveTextContent('—');
    expect(screen.getByTestId('telemetry-flow-order')).toHaveTextContent('—');
    expect(screen.getByTestId('telemetry-stagnant-ratio')).toHaveTextContent('—');
  });
});
