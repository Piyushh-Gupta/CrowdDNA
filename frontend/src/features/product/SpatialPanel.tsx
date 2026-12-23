import { Component, lazy, Suspense, useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import type { LiveSnapshot, Measurement } from '../live/api';
import { advanceLiveSpatialView, advanceSpatialView, type SpatialViewFrame } from './spatialScene';
import type { DecodedSpatialFrame, SpatialSelection } from './spatialPlayback';
import type { TwinOptions } from './SpatialRenderer';
import type { Artifact } from './operationalArchive';
import { useSceneLayout } from './useSceneLayout';

const SpatialRenderer = lazy(() => import('./SpatialRenderer'));

class RendererBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    return this.state.failed
      ? <p role="status">3D is unavailable on this device. Source footage and 2D review remain available.</p>
      : this.props.children;
  }
}

/** Keep the existing playhead as the only producer for the optional spatial view. */
export function useSpatialPanel(
  maxGap: number,
  artifactId?: string | null,
  twin?: TwinOptions,
  kind: Artifact['kind'] = 'job',
  resetKey?: string,
) {
  const effectiveResetKey = resetKey ?? artifactId ?? '';
  const [openId, setOpenId] = useState<string | null>(null);
  const [sample, setSample] = useState<{ id: string; resetKey: string; frame: SpatialViewFrame } | null>(null);
  const openRef = useRef(false);
  useEffect(() => {
    setOpenId(null);
    setSample(null);
  }, [artifactId, effectiveResetKey]);
  const open = Boolean(artifactId && artifactId === openId);
  openRef.current = open;
  const editor = useSceneLayout(artifactId ? { kind, id: artifactId } : undefined, open);
  const frame = sample?.id === artifactId && sample?.resetKey === effectiveResetKey ? sample?.frame ?? null : null;
  const publish = useCallback((selection: SpatialSelection | null, generation: number, decoded?: DecodedSpatialFrame) => {
    // Keep only the latest authorized sample when the optional panel is closed.
    if (!artifactId) return;
    const at = performance.now();
    setSample(previous => ({
      id: artifactId,
      resetKey: effectiveResetKey,
      frame: advanceSpatialView(
        previous?.id === artifactId && previous.resetKey === effectiveResetKey ? previous.frame : null,
        selection,
        generation,
        maxGap,
        at,
        openRef.current,
        decoded,
      ),
    }));
  }, [artifactId, effectiveResetKey, maxGap]);
  const publishLive = useCallback((snapshot: LiveSnapshot, measurement: Measurement | null, fresh: boolean) => {
    const at = performance.now();
    setSample(previous => ({
      id: snapshot.id,
      resetKey: effectiveResetKey,
      frame: advanceLiveSpatialView(
        previous?.id === snapshot.id && previous.resetKey === effectiveResetKey ? previous.frame : null,
        snapshot,
        measurement,
        fresh,
        at,
      ),
    }));
  }, [effectiveResetKey]);
  const panel = <section key={effectiveResetKey} className="panel m98-spatial-panel" aria-label="Spatial view">
    <button className="btn btn-secondary" type="button" aria-expanded={open} onClick={() => {
      if (open) setSample(prior => prior && {
        ...prior, frame: { ...prior.frame, history: prior.frame.selection ? [prior.frame.selection[0]] : [] },
      });
      setOpenId(open ? null : artifactId ?? null);
    }}>{open ? 'Close 3D view' : 'Open 3D view'}</button>
    {open && <RendererBoundary>
      <Suspense fallback={<p role="status">Loading spatial view…</p>}>
        <SpatialRenderer frame={frame} twin={twin && { ...twin, ...editor.layout }} />
      </Suspense>
    </RendererBoundary>}
  </section>;
  return { panel, publish, publishLive, open, frame, editor };
}
