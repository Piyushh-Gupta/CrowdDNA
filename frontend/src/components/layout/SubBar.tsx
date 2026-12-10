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
  const summaryBits = [stationName, runtimeInfo, syncInfo].filter(Boolean) as string[];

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
        <h2 className="sub-bar-heading">{title}</h2>
        {summaryBits.length > 0 && (
          <div className="sub-bar-telemetry">
            {summaryBits.map((bit, idx) => (
              <React.Fragment key={`${bit}-${idx}`}>
                <span>{bit}</span>
                {idx < summaryBits.length - 1 && <span aria-hidden="true">·</span>}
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
