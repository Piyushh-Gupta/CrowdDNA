import type { FC } from 'react';
import type { CalibrationStatusDTO, ModelInfoDTO } from '../../../api/types';

export interface CalibrationBannerProps {
  calibration?: CalibrationStatusDTO | null;
  modelInfo?: ModelInfoDTO | null;
}

export const CalibrationBanner: FC<CalibrationBannerProps> = ({
  calibration,
  modelInfo,
}) => {
  const isCalibrated = calibration?.is_calibrated ?? false;

  return (
    <div
      className="glass-panel"
      data-testid="calibration-banner"
      style={{
        padding: 'var(--space-4) var(--space-6)',
        display: 'flex',
        flexDirection: 'column',
        gap: 'var(--space-3)',
        borderRadius: 'var(--radius-md)',
        borderLeft: isCalibrated
          ? '4px solid var(--risk-safe, #10b981)'
          : '4px solid var(--risk-congesting, #f59e0b)',
        background: isCalibrated
          ? 'rgba(16, 185, 129, 0.05)'
          : 'rgba(245, 158, 11, 0.05)',
      }}
    >
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 'var(--space-2)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{ fontSize: '18px' }} aria-hidden="true">
            {isCalibrated ? '📐' : '⚠️'}
          </span>
          <span
            style={{
              fontWeight: 600,
              fontSize: '14px',
              color: isCalibrated ? 'var(--risk-safe, #10b981)' : '#f59e0b',
            }}
            data-testid="calibration-status-heading"
          >
            {isCalibrated
              ? 'Metric Camera Calibration Active'
              : 'Optical Geometry: Uncalibrated (Pixel Mode)'}
          </span>
          <span
            className={`badge-risk ${isCalibrated ? 'badge-risk-safe' : 'badge-risk-congesting'}`}
            style={{ fontSize: '11px', padding: '2px 8px' }}
            data-testid="calibration-badge"
          >
            {isCalibrated ? 'CALIBRATED' : 'UNCALIBRATED'}
          </span>
        </div>

        {modelInfo && (
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '12px',
              fontSize: '12px',
              color: 'var(--text-secondary)',
            }}
            data-testid="model-info-chips"
          >
            <span>
              Model: <strong style={{ color: 'var(--text-primary)' }}>{modelInfo.name}</strong> ({modelInfo.version})
            </span>
            <span
              style={{
                background: 'rgba(255, 255, 255, 0.08)',
                padding: '2px 6px',
                borderRadius: '4px',
              }}
            >
              Tier {modelInfo.tier} ({modelInfo.backend})
            </span>
            {modelInfo.is_calibrated && (
              <span
                style={{
                  background: 'rgba(16, 185, 129, 0.15)',
                  color: 'var(--risk-safe, #10b981)',
                  padding: '2px 6px',
                  borderRadius: '4px',
                }}
              >
                Metric Ground Calibrated
              </span>
            )}
          </div>
        )}
      </div>

      <div style={{ fontSize: '12px', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
        {isCalibrated ? (
          <div
            style={{
              display: 'flex',
              gap: '20px',
              flexWrap: 'wrap',
              marginTop: '2px',
            }}
            data-testid="calibrated-details"
          >
            {calibration?.calibration_method && (
              <span>
                Method:{' '}
                <strong style={{ color: 'var(--text-primary)' }}>
                  {calibration.calibration_method}
                </strong>
              </span>
            )}
            {calibration?.calibrated_area_m2 != null && (
              <span>
                Ground Plane Area:{' '}
                <strong style={{ color: 'var(--text-primary)' }}>
                  {calibration.calibrated_area_m2.toFixed(1)} m²
                </strong>
              </span>
            )}
            {calibration?.reprojection_error_m != null && (
              <span>
                Reprojection Error:{' '}
                <strong style={{ color: 'var(--text-primary)' }}>
                  {(calibration.reprojection_error_m * 100).toFixed(1)} cm
                </strong>
              </span>
            )}
            <span style={{ color: 'var(--risk-safe, #10b981)' }}>
              ✓ Real-world density (ped/m²) and flow velocity (m/s) enabled.
            </span>
          </div>
        ) : (
          <div data-testid="uncalibrated-details">
            Ground-plane homography is not configured for this camera. Physical density (ped/m²) and velocity
            (m/s) are approximate. Predictions operate under relative image-space heuristics.
          </div>
        )}
      </div>
    </div>
  );
};
