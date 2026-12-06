import React from 'react';

interface MetricCardProps {
  label: string;
  value: string | number;
  unit?: string;
  subtext?: string;
  trendText?: string;
  trendType?: 'positive' | 'negative' | 'neutral' | 'warning';
  accentPercent?: number;
  accentColor?: string;
}

export const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  unit,
  subtext,
  trendText,
  trendType = 'neutral',
  accentPercent = 100,
  accentColor = '#FEAE0F',
}) => {
  return (
    <div className="kpi-card">
      <div className="kpi-label">
        <span>{label}</span>
        {trendText && (
          <span
            className="badge"
            style={{
              backgroundColor:
                trendType === 'warning'
                  ? 'var(--color-status-warning-bg)'
                  : trendType === 'positive'
                  ? 'var(--color-status-safe-bg)'
                  : trendType === 'negative'
                  ? 'var(--color-status-critical-bg)'
                  : 'var(--color-surface-raised)',
              color:
                trendType === 'warning'
                  ? 'var(--color-status-warning-text)'
                  : trendType === 'positive'
                  ? 'var(--color-status-safe-text)'
                  : trendType === 'negative'
                  ? 'var(--color-status-critical-text)'
                  : 'var(--color-ink)',
              border: 'none',
              padding: '2px 6px',
            }}
          >
            {trendText}
          </span>
        )}
      </div>

      <div className="kpi-value-row">
        <span className="kpi-value">{value}</span>
        {unit && <span className="kpi-unit">{unit}</span>}
      </div>

      {subtext && <div className="kpi-subtext">{subtext}</div>}

      <div className="kpi-accent-bar">
        <div
          className="kpi-accent-fill"
          style={{
            width: `${Math.min(100, Math.max(0, accentPercent))}%`,
            backgroundColor: accentColor,
          }}
        />
      </div>
    </div>
  );
};
