import React from 'react';

export type StatusVariant =
  | 'safe'
  | 'warning'
  | 'critical'
  | 'info'
  | 'neutral'
  | 'dark';

interface StatusBadgeProps {
  status: string;
  variant?: StatusVariant;
  showDot?: boolean;
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({
  status,
  variant,
  showDot = true,
}) => {
  let badgeClass = 'badge badge-neutral';
  let dotColor = '#5C5852';

  const normalized = (variant || status).toLowerCase();

  if (
    variant === 'safe' ||
    normalized.includes('safe') ||
    normalized.includes('completed') ||
    normalized.includes('healthy') ||
    normalized.includes('alive') ||
    normalized.includes('ready') ||
    normalized.includes('calibrated') ||
    normalized.includes('cuda')
  ) {
    badgeClass = 'badge badge-safe';
    dotColor = '#10B981';
  } else if (
    variant === 'warning' ||
    normalized.includes('warning') ||
    normalized.includes('congesting') ||
    normalized.includes('running') ||
    normalized.includes('elevated') ||
    normalized.includes('heuristic') ||
    normalized.includes('proxy')
  ) {
    badgeClass = 'badge badge-warning';
    dotColor = '#D97706';
  } else if (
    variant === 'critical' ||
    normalized.includes('critical') ||
    normalized.includes('failed') ||
    normalized.includes('offline') ||
    normalized.includes('missing')
  ) {
    badgeClass = 'badge badge-critical';
    dotColor = '#EF4444';
  } else if (
    variant === 'info' ||
    normalized.includes('queued') ||
    normalized.includes('info') ||
    normalized.includes('physical')
  ) {
    badgeClass = 'badge badge-info';
    dotColor = '#0284C7';
  } else if (variant === 'dark') {
    badgeClass = 'badge badge-dark';
    dotColor = '#FEAE0F';
  }

  return (
    <span className={badgeClass}>
      {showDot && (
        <span
          style={{
            width: '6px',
            height: '6px',
            backgroundColor: dotColor,
            display: 'inline-block',
          }}
          aria-hidden="true"
        />
      )}
      {status}
    </span>
  );
};
