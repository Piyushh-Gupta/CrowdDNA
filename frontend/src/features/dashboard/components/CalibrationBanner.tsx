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
      className="card"
      data-testid="calibration-banner"
      style={{
        padding: '14px 18px',
        display: 'flex',
        flexDirection: 'column',
        gap: '10px',
        borderLeft: isCalibrated
          ? '4px solid var(--color-status-safe-border, #10B981)'
          : '4px solid #FEAE0F',
        backgroundColor: isCalibrated
          ? 'var(--color-status-safe-bg)'
          : 'var(--color-status-warning-bg)',
      }}
    >
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '8px',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
          <span
            style={{
              fontWeight: 700,
              fontSize: '14px',
              color: isCalibrated ? 'var(--color-status-safe-text)' : 'var(--color-status-warning-text)',
            }}
            data-testid="calibration-status-heading"
          >
            {isCalibrated
              ? 'Metric Camera Calibration Active'
              : 'Optical Geometry: Uncalibrated (Pixel Mode)'}
          </span>
          <span
            className={`badge ${isCalibrated ? 'badge-safe' : 'badge-warning'}`}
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
              gap: '10px',
              flexWrap: 'wrap',
              fontSize: '12px',
              color: 'var(--color-text-secondary)',
            }}
            data-testid="model-info-chips"
          >
            <span>
              Model: <strong style={{ color: 'var(--color-ink)' }}>{modelInfo.name}</strong> ({modelInfo.version})
            </span>
            <span className="badge badge-neutral">
              Tier {modelInfo.tier} ({modelInfo.backend})
            </span>
            {modelInfo.is_calibrated && (
              <span className="badge badge-safe">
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
