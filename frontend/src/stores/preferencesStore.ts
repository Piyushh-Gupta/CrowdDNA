import type { CountingModeType } from '../api/types';

export type OverlayVisualizationMode = 'track_id' | 'confidence' | 'indicators';

export interface CrowdDNAPreferences {
  defaultCountingMode: CountingModeType;
  autoScrubVideo: boolean;
  showOverlayHud: boolean;
  visualizationMode: OverlayVisualizationMode;
  showBoundingBoxes: boolean;
  showTrackIds: boolean;
}

const PREFS_STORAGE_KEY = 'crowddna_preferences_v1';

export const DEFAULT_PREFERENCES: CrowdDNAPreferences = {
  defaultCountingMode: 'discrete_tracking',
  autoScrubVideo: true,
  showOverlayHud: true,
  visualizationMode: 'track_id',
  showBoundingBoxes: true,
  showTrackIds: true,
};

export function loadPreferences(): CrowdDNAPreferences {
  try {
    const raw = localStorage.getItem(PREFS_STORAGE_KEY);
    if (!raw) return DEFAULT_PREFERENCES;
    const parsed = JSON.parse(raw) as Partial<CrowdDNAPreferences>;
    const validMode =
      parsed.defaultCountingMode === 'discrete_tracking' ||
      parsed.defaultCountingMode === 'standalone_density' ||
      parsed.defaultCountingMode === 'hybrid'
        ? parsed.defaultCountingMode
        : DEFAULT_PREFERENCES.defaultCountingMode;

    const validVizMode: OverlayVisualizationMode =
      parsed.visualizationMode === 'track_id' ||
      parsed.visualizationMode === 'confidence' ||
      parsed.visualizationMode === 'indicators'
        ? parsed.visualizationMode
        : DEFAULT_PREFERENCES.visualizationMode;

    return {
      defaultCountingMode: validMode,
      autoScrubVideo:
        typeof parsed.autoScrubVideo === 'boolean'
          ? parsed.autoScrubVideo
          : DEFAULT_PREFERENCES.autoScrubVideo,
      showOverlayHud:
        typeof parsed.showOverlayHud === 'boolean'
          ? parsed.showOverlayHud
          : DEFAULT_PREFERENCES.showOverlayHud,
      visualizationMode: validVizMode,
      showBoundingBoxes:
        typeof parsed.showBoundingBoxes === 'boolean'
          ? parsed.showBoundingBoxes
          : DEFAULT_PREFERENCES.showBoundingBoxes,
      showTrackIds:
        typeof parsed.showTrackIds === 'boolean'
          ? parsed.showTrackIds
          : DEFAULT_PREFERENCES.showTrackIds,
    };
  } catch {
    return DEFAULT_PREFERENCES;
  }
}

export function savePreferences(prefs: CrowdDNAPreferences): void {
  localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(prefs));
}
