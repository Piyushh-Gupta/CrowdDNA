import type { TimelineEntryDTO } from '../../../api/types';

export type RiskLevel = 'Safe' | 'Congesting' | 'Critical' | 'Unavailable';

/**
 * Determine the peak risk classification for a frame.
 * Priority: Critical (Red) > Congesting (Amber) > Safe (Green).
 * If status is UNAVAILABLE / INSUFFICIENT_DATA or predictions are missing,
 * returns 'Unavailable' rather than misleadingly defaulting to 'Safe'.
 */
export function getFrameRisk(entry?: TimelineEntryDTO): RiskLevel {
  if (!entry) {
    return 'Unavailable';
  }
  if (
    entry.status &&
    (entry.status === 'UNAVAILABLE' ||
      entry.status === 'INSUFFICIENT_DATA' ||
      entry.status === 'MODEL_ERROR')
  ) {
    return 'Unavailable';
  }
  if (!entry.predictions || entry.predictions.length === 0) {
    return 'Unavailable';
  }
  const labels = entry.predictions.map((p) => p.label.toLowerCase());
  if (labels.some((l) => l.includes('critical') || l.includes('severe'))) return 'Critical';
  if (labels.some((l) => l.includes('congesting'))) return 'Congesting';
  return 'Safe';
}
