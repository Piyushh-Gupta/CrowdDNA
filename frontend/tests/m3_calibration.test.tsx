import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import { CalibrationBanner } from '../src/features/dashboard/components/CalibrationBanner';
import type { CalibrationStatusDTO, ModelInfoDTO } from '../src/api/types';

describe('CalibrationBanner M3 Component Tests', () => {
  it('renders calibrated state with physical metric details and model info', () => {
    const calibration: CalibrationStatusDTO = {
      is_calibrated: true,
      calibrated_area_m2: 125.4,
      reprojection_error_m: 0.038,
      calibration_method: 'PlanarHomography4Point',
    };

    const modelInfo: ModelInfoDTO = {
      name: 'CrowdDNA-M3-Baseline',
      version: '3.0.0',
      tier: 1,
      backend: 'xgboost',
      is_calibrated: true,
    };

    render(<CalibrationBanner calibration={calibration} modelInfo={modelInfo} />);

    expect(screen.getByTestId('calibration-banner')).toBeInTheDocument();
    expect(screen.getByTestId('calibration-status-heading')).toHaveTextContent(
      'Metric Camera Calibration Active'
    );
    expect(screen.getByTestId('calibration-badge')).toHaveTextContent('CALIBRATED');
    expect(screen.getByTestId('calibrated-details')).toHaveTextContent('PlanarHomography4Point');
    expect(screen.getByTestId('calibrated-details')).toHaveTextContent('125.4 m²');
    expect(screen.getByTestId('calibrated-details')).toHaveTextContent('3.8 cm');
    expect(screen.getByTestId('model-info-chips')).toHaveTextContent('CrowdDNA-M3-Baseline');
    expect(screen.getByTestId('model-info-chips')).toHaveTextContent('Tier 1 (xgboost)');
    expect(screen.getByTestId('model-info-chips')).toHaveTextContent('Metric Ground Calibrated');
  });

  it('renders uncalibrated fallback state with clear warning and disabled metrics', () => {
    const calibration: CalibrationStatusDTO = {
      is_calibrated: false,
    };

    render(<CalibrationBanner calibration={calibration} modelInfo={null} />);

    expect(screen.getByTestId('calibration-banner')).toBeInTheDocument();
    expect(screen.getByTestId('calibration-status-heading')).toHaveTextContent(
      'Optical Geometry: Uncalibrated (Pixel Mode)'
    );
    expect(screen.getByTestId('calibration-badge')).toHaveTextContent('UNCALIBRATED');
    expect(screen.getByTestId('uncalibrated-details')).toHaveTextContent(
      'Ground-plane homography is not configured'
    );
  });

  it('defaults to uncalibrated if calibration prop is null or undefined', () => {
    render(<CalibrationBanner calibration={null} modelInfo={null} />);

    expect(screen.getByTestId('calibration-banner')).toBeInTheDocument();
    expect(screen.getByTestId('calibration-badge')).toHaveTextContent('UNCALIBRATED');
  });
});
