import type { CountingModeType } from '../api/types';

export interface CrowdDNAPreferences {
  defaultCountingMode: CountingModeType;
  autoScrubVideo: boolean;
  showOverlayHud: boolean;
}

const PREFS_STORAGE_KEY = 'crowddna_preferences_v1';

export const DEFAULT_PREFERENCES: CrowdDNAPreferences = {
  defaultCountingMode: 'discrete_tracking',
  autoScrubVideo: true,
  showOverlayHud: true,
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
    };
  } catch {
    return DEFAULT_PREFERENCES;
  }
}

export function savePreferences(prefs: CrowdDNAPreferences): void {
  localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(prefs));
}
