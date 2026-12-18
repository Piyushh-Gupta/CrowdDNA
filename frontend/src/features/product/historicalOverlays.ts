import type { OperationalSnapshotHistory } from './operationalArchive';
import type { Shape } from './operations';
import type { PassageGateConfig } from './passageAnalytics';

export interface HistoricalOverlayResolution {
  overlayRevision: number | null;
  shapes: Shape[] | undefined;
  gates: PassageGateConfig | null;
  missingGeometryRevision: boolean;
  missingGateRevision: boolean;
}

/**
 * Resolve geometry shapes and gate configs for live vs archived review.
 *
 * In archived playback, missing or unresolved authoritative historical
 * revisions withhold overlays cleanly instead of substituting active state.
 */
export function resolveHistoricalOverlays({
  archivedPlayback,
  archivedSelection,
  opsHistory,
  activeRevision,
  activeShapes,
  activeGates,
}: {
  archivedPlayback: boolean;
  archivedSelection?: {
    observation?: {
      geometry_revision?: number | null;
      gate_revision?: number | null;
    };
  } | null;
  opsHistory?: Pick<OperationalSnapshotHistory, 'revisions' | 'gate_revisions'> | null;
  activeRevision?: number | null;
  activeShapes?: Shape[];
  activeGates: PassageGateConfig | null;
}): HistoricalOverlayResolution {
  if (!archivedPlayback) {
    return {
      overlayRevision: activeRevision ?? null,
      shapes: activeShapes,
      gates: activeGates,
      missingGeometryRevision: false,
      missingGateRevision: false,
    };
  }

  const observedGeoRev = archivedSelection?.observation?.geometry_revision ?? null;
  const observedGateRev = archivedSelection?.observation?.gate_revision ?? null;
  if (observedGeoRev == null) {
    return {
      overlayRevision: null,
      shapes: [],
      gates: null,
      missingGeometryRevision: false,
      missingGateRevision: observedGateRev != null,
    };
  }

  const matchedGeo = opsHistory?.revisions?.find(item => item.revision === observedGeoRev);
  if (!matchedGeo) {
    return {
      overlayRevision: observedGeoRev,
      shapes: [],
      gates: null,
      missingGeometryRevision: true,
      missingGateRevision: observedGateRev != null,
    };
  }

  const matchedGate =
    observedGateRev != null
      ? opsHistory?.gate_revisions?.find(
          item => item.revision === observedGeoRev && item.gate_revision === observedGateRev,
        )
      : undefined;

  return {
    overlayRevision: observedGeoRev,
    shapes: matchedGeo.shapes,
    gates: matchedGate ?? null,
    missingGeometryRevision: false,
    missingGateRevision: observedGateRev != null && !matchedGate,
  };
}
