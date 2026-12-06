import React from 'react';

interface SubBarProps {
  breadcrumbs: string[];
  title: string;
  stationName?: string;
  runtimeInfo?: string;
  syncInfo?: string;
  actions?: React.ReactNode;
}

export const SubBar: React.FC<SubBarProps> = ({
  breadcrumbs,
  title,
  stationName,
  runtimeInfo,
  syncInfo,
  actions,
}) => {
  const telemetryItems = [
    stationName ? { label: 'STATION', val: stationName } : null,
    runtimeInfo ? { label: 'RUNTIME', val: runtimeInfo } : null,
    syncInfo ? { label: 'STATUS', val: syncInfo } : null,
  ].filter(Boolean) as Array<{ label: string; val: string }>;

  return (
    <div className="sub-bar">
      <div className="sub-bar-title-group">
        <div className="sub-bar-breadcrumbs">
          {breadcrumbs.map((crumb, idx) => (
            <React.Fragment key={crumb}>
              <span>{crumb}</span>
              {idx < breadcrumbs.length - 1 && <span aria-hidden="true">/</span>}
            </React.Fragment>
          ))}
        </div>
        <h1 className="sub-bar-heading">{title}</h1>
        {telemetryItems.length > 0 && (
          <div className="sub-bar-telemetry">
            {telemetryItems.map((item, idx) => (
              <React.Fragment key={item.label}>
                <span>
                  {item.label}: <strong>{item.val}</strong>
                </span>
                {idx < telemetryItems.length - 1 && <span aria-hidden="true">•</span>}
              </React.Fragment>
            ))}
          </div>
        )}
      </div>
      {actions && (
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '8px' }}>
          {actions}
        </div>
      )}
    </div>
  );
};
