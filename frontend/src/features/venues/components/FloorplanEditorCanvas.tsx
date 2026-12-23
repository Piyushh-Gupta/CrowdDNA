import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from 'react';
import { buildUrl } from '../../../api/client';
import type { ManagedCamera } from '../../cameras/api';
import {
  EMPTY_FLOORPLAN_ANNOTATIONS,
  FOV_DISCLAIMER,
  type Floor,
  type FloorplanAnnotations,
  type FloorplanCameraMarker,
  type FloorplanCountingLine,
  type FloorplanPortal,
  type FloorplanPortalKind,
  type FloorplanRevision,
  type FloorplanRevisionCreatePayload,
  type FloorplanZoneKind,
  type FloorplanZonePolygon,
  type NormalizedTuplePoint,
} from '../types';

type EditorTool = 'select' | 'add_camera' | 'add_zone' | 'add_portal' | 'add_line';

type SelectedEntity =
  | { kind: 'camera'; camera_id: string }
  | { kind: 'zone'; id: string }
  | { kind: 'portal'; id: string }
  | { kind: 'line'; id: string }
  | null;

type DragTarget =
  | { kind: 'camera'; camera_id: string; pointerId: number }
  | { kind: 'portal'; id: string; pointerId: number }
  | { kind: 'line_p1'; id: string; pointerId: number }
  | { kind: 'line_p2'; id: string; pointerId: number }
  | { kind: 'zone_vertex'; id: string; index: number; pointerId: number };

interface FloorplanEditorCanvasProps {
  floor: Floor | null;
  revisions: FloorplanRevision[];
  cameras: ManagedCamera[];
  canEdit: boolean;
  saving: boolean;
  uploading: boolean;
  onUploadFloorplan: (
    file: File,
    note: string,
    expectedRevisionId: string | null,
  ) => Promise<void>;
  onSaveRevision: (payload: FloorplanRevisionCreatePayload) => Promise<void>;
}

const ZONE_COLORS: Record<FloorplanZoneKind, string> = {
  entry: '#1da87a',
  exit: '#2c8cde',
  concourse: '#655cf6',
  queue: '#38bdf8',
  restricted: '#d94a5c',
  staging: '#e49a20',
  corridor: '#159b9e',
  other: '#64748b',
};

const PORTAL_COLORS: Record<FloorplanPortalKind, string> = {
  entrance: '#1da87a',
  exit: '#2c8cde',
  emergency_exit: '#d94a5c',
};

function clampUnit(value: number): number {
  if (!Number.isFinite(value)) return 0.5;
  return Math.max(0, Math.min(1, Math.round(value * 10_000) / 10_000));
}

function normalizeDeg(deg: number): number {
  if (!Number.isFinite(deg)) return 0;
  return ((Math.round(deg) % 360) + 360) % 360;
}

function cloneAnnotations(annotations?: FloorplanAnnotations | null): FloorplanAnnotations {
  const source = annotations ?? EMPTY_FLOORPLAN_ANNOTATIONS;
  return {
    zones: source.zones.map((zone) => ({
      ...zone,
      points: zone.points.map(([x, y]) => [x, y] as NormalizedTuplePoint),
    })),
    camera_markers: source.camera_markers.map((marker) => ({
      ...marker,
      fov: marker.fov ? { ...marker.fov, disclaimer: FOV_DISCLAIMER } : null,
      fov_disclaimer: FOV_DISCLAIMER,
    })),
    scale_reference: source.scale_reference ?? '',
    fov_disclaimer: FOV_DISCLAIMER,
    portals: source.portals ? source.portals.map((p) => ({ ...p })) : [],
    counting_lines: source.counting_lines ? source.counting_lines.map((l) => ({ ...l })) : [],
  };
}

function resolveFloorplanSrc(imageUrl: string): string {
  if (
    imageUrl.startsWith('http://') ||
    imageUrl.startsWith('https://') ||
    imageUrl.startsWith('data:') ||
    imageUrl.startsWith('blob:')
  ) {
    return imageUrl;
  }
  return buildUrl(imageUrl);
}

function compassToPoint(cx: number, cy: number, deg: number, radius: number): { x: number; y: number } {
  const rad = ((deg - 90) * Math.PI) / 180;
  return {
    x: cx + Math.cos(rad) * radius,
    y: cy + Math.sin(rad) * radius,
  };
}

function buildFovConePath(
  cx: number,
  cy: number,
  headingDeg: number,
  spreadDeg: number,
  radiusNorm: number,
): string {
  const r = Math.max(30, Math.min(450, radiusNorm * 1000));
  const clampedAngle = Math.max(10, Math.min(180, spreadDeg));
  const half = clampedAngle / 2;
  const p1 = compassToPoint(cx, cy, headingDeg - half, r);
  const p2 = compassToPoint(cx, cy, headingDeg + half, r);
  const largeArc = clampedAngle > 180 ? 1 : 0;
  return `M ${cx.toFixed(1)} ${cy.toFixed(1)} L ${p1.x.toFixed(1)} ${p1.y.toFixed(1)} A ${r.toFixed(1)} ${r.toFixed(1)} 0 ${largeArc} 1 ${p2.x.toFixed(1)} ${p2.y.toFixed(1)} Z`;
}

export function FloorplanEditorCanvas({
  floor,
  revisions,
  cameras,
  canEdit,
  saving,
  uploading,
  onUploadFloorplan,
  onSaveRevision,
}: FloorplanEditorCanvasProps) {
  const sortedRevisions = useMemo(
    () => [...revisions].sort((a, b) => b.revision_number - a.revision_number),
    [revisions],
  );

  const currentRevision = useMemo(
    () =>
      sortedRevisions.find((rev) => rev.id === floor?.active_revision_id) ??
      sortedRevisions[0] ??
      null,
    [sortedRevisions, floor?.active_revision_id],
  );

  const [selectedRevisionId, setSelectedRevisionId] = useState<string>('');
  const activeRevision = useMemo(() => {
    if (selectedRevisionId) {
      const found = sortedRevisions.find((rev) => rev.id === selectedRevisionId);
      if (found) return found;
    }
    return currentRevision;
  }, [selectedRevisionId, sortedRevisions, currentRevision]);

  const isHistoricalView = Boolean(
    activeRevision && currentRevision && activeRevision.id !== currentRevision.id,
  );
  const isReadOnly = !canEdit || isHistoricalView;

  const [draft, setDraft] = useState<FloorplanAnnotations>(() =>
    cloneAnnotations(activeRevision?.annotations),
  );
  const [tool, setTool] = useState<EditorTool>('select');
  const [selected, setSelected] = useState<SelectedEntity>(null);
  const [cameraToPlaceId, setCameraToPlaceId] = useState<string>('');
  const [portalKindToPlace, setPortalKindToPlace] = useState<FloorplanPortalKind>('entrance');
  const [zoneKindToPlace, setZoneKindToPlace] = useState<FloorplanZoneKind>('concourse');
  const [pendingLineStart, setPendingLineStart] = useState<NormalizedTuplePoint | null>(null);
  const [activeZoneId, setActiveZoneId] = useState<string | null>(null);
  const [scaleReference, setScaleReference] = useState('');
  const [changeNote, setChangeNote] = useState('');
  const [uploadNote, setUploadNote] = useState('');
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [localError, setLocalError] = useState('');

  const svgRef = useRef<SVGSVGElement | null>(null);
  const dragRef = useRef<DragTarget | null>(null);

  const activeRevisionId = activeRevision?.id ?? '';

  useEffect(() => {
    setDraft(cloneAnnotations(activeRevision?.annotations));
    setScaleReference(activeRevision?.annotations?.scale_reference ?? '');
    setSelected(null);
    setPendingLineStart(null);
    setActiveZoneId(null);
    setLocalError('');
    if (isHistoricalView) {
      setTool('select');
    }
    // Reset draft only when floor or selected revision ID actually changes (not parent re-fetches of same revision).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [floor?.id, activeRevisionId, isHistoricalView]);

  useEffect(() => {
    setSelectedRevisionId('');
  }, [floor?.id]);

  useEffect(() => {
    if (cameras.length === 0) {
      setCameraToPlaceId('');
      return;
    }
    if (!cameraToPlaceId || !cameras.some((cam) => cam.id === cameraToPlaceId)) {
      setCameraToPlaceId(cameras[0].id);
    }
  }, [cameras, cameraToPlaceId]);

  const anyFovConeVisible = useMemo(
    () => draft.camera_markers.some((marker) => marker.fov !== null),
    [draft.camera_markers],
  );

  const selectedCameraMarker = useMemo(
    () =>
      selected?.kind === 'camera'
        ? draft.camera_markers.find((m) => m.camera_id === selected.camera_id) ?? null
        : null,
    [selected, draft.camera_markers],
  );

  const selectedZone = useMemo(
    () =>
      selected?.kind === 'zone' ? draft.zones.find((z) => z.id === selected.id) ?? null : null,
    [selected, draft.zones],
  );

  const selectedPortal = useMemo(
    () =>
      selected?.kind === 'portal'
        ? (draft.portals ?? []).find((p) => p.id === selected.id) ?? null
        : null,
    [selected, draft.portals],
  );

  const selectedLine = useMemo(
    () =>
      selected?.kind === 'line'
        ? (draft.counting_lines ?? []).find((l) => l.id === selected.id) ?? null
        : null,
    [selected, draft.counting_lines],
  );

  function getNormalizedPoint(clientX: number, clientY: number): NormalizedTuplePoint | null {
    const svg = svgRef.current;
    if (!svg) return null;
    const ctm = typeof svg.getScreenCTM === 'function' ? svg.getScreenCTM() : null;
    if (ctm) {
      try {
        const transformed = new DOMPoint(clientX, clientY).matrixTransform(ctm.inverse());
        return [clampUnit(transformed.x / 1000), clampUnit(transformed.y / 1000)];
      } catch {
        // Fall through to bounding rect
      }
    }
    const rect = svg.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      return [
        clampUnit((clientX - rect.left) / rect.width),
        clampUnit((clientY - rect.top) / rect.height),
      ];
    }
    return [0.5, 0.5];
  }

  function updateCameraMarker(cameraId: string, patch: Partial<FloorplanCameraMarker>) {
    setDraft((prev) => ({
      ...prev,
      camera_markers: prev.camera_markers.map((marker) =>
        marker.camera_id === cameraId ? { ...marker, ...patch } : marker,
      ),
    }));
  }

  function updatePortal(id: string, patch: Partial<FloorplanPortal>) {
    setDraft((prev) => ({
      ...prev,
      portals: (prev.portals ?? []).map((portal) =>
        portal.id === id ? { ...portal, ...patch } : portal,
      ),
    }));
  }

  function updateLine(id: string, patch: Partial<FloorplanCountingLine>) {
    setDraft((prev) => ({
      ...prev,
      counting_lines: (prev.counting_lines ?? []).map((line) =>
        line.id === id ? { ...line, ...patch } : line,
      ),
    }));
  }

  function updateZone(id: string, patch: Partial<FloorplanZonePolygon>) {
    setDraft((prev) => ({
      ...prev,
      zones: prev.zones.map((zone) => (zone.id === id ? { ...zone, ...patch } : zone)),
    }));
  }

  function handleSvgPointerDown(event: PointerEvent<SVGSVGElement>) {
    if (isReadOnly || event.button !== 0) return;
    const pt = getNormalizedPoint(event.clientX, event.clientY);
    if (!pt) return;

    if (tool === 'add_camera') {
      const targetCam = cameras.find((c) => c.id === cameraToPlaceId) ?? cameras[0];
      if (!targetCam) {
        setLocalError('Register at least one camera before placing camera pins.');
        return;
      }
      setLocalError('');
      const existing = draft.camera_markers.find((m) => m.camera_id === targetCam.id);
      if (existing) {
        updateCameraMarker(targetCam.id, { x: pt[0], y: pt[1] });
      } else {
        const newMarker: FloorplanCameraMarker = {
          camera_id: targetCam.id,
          label: targetCam.display_name,
          x: pt[0],
          y: pt[1],
          fov: null,
          fov_disclaimer: FOV_DISCLAIMER,
        };
        setDraft((prev) => ({
          ...prev,
          camera_markers: [...prev.camera_markers, newMarker],
        }));
      }
      setSelected({ kind: 'camera', camera_id: targetCam.id });
      setTool('select');
      return;
    }

    if (tool === 'add_portal') {
      setLocalError('');
      const zoneKind: FloorplanZoneKind =
        portalKindToPlace === 'entrance'
          ? 'entry'
          : portalKindToPlace === 'exit'
            ? 'exit'
            : 'restricted';
      const labelPrefix =
        portalKindToPlace === 'emergency_exit'
          ? 'Emergency Exit'
          : portalKindToPlace === 'exit'
            ? 'Exit'
            : 'Entrance';
      const d = 0.025;
      const newZone: FloorplanZonePolygon = {
        id: crypto.randomUUID(),
        name: `${labelPrefix} ${draft.zones.length + 1}`,
        kind: zoneKind,
        points: [
          [clampUnit(pt[0]), clampUnit(pt[1] - d)],
          [clampUnit(pt[0] + d), clampUnit(pt[1] + d)],
          [clampUnit(pt[0] - d), clampUnit(pt[1] + d)],
        ],
        capacity: 0,
        restricted: portalKindToPlace === 'emergency_exit',
        color: PORTAL_COLORS[portalKindToPlace],
        notes: `Portal (${portalKindToPlace})`,
      };
      setDraft((prev) => ({
        ...prev,
        zones: [...prev.zones, newZone],
      }));
      setSelected({ kind: 'zone', id: newZone.id });
      setTool('select');
      return;
    }

    if (tool === 'add_line') {
      setLocalError('');
      if (!pendingLineStart) {
        setPendingLineStart(pt);
        return;
      }
      if (Math.hypot(pt[0] - pendingLineStart[0], pt[1] - pendingLineStart[1]) < 0.016) {
        setLocalError('Counting line points are too close together. Pick a wider endpoint.');
        return;
      }
      const newLine: FloorplanCountingLine = {
        id: `line-${crypto.randomUUID()}`,
        label: `Counting Line ${(draft.counting_lines ?? []).length + 1}`,
        x1: pendingLineStart[0],
        y1: pendingLineStart[1],
        x2: pt[0],
        y2: pt[1],
        direction_deg: 0,
      };
      setDraft((prev) => ({
        ...prev,
        counting_lines: [...(prev.counting_lines ?? []), newLine],
      }));
      setPendingLineStart(null);
      setSelected({ kind: 'line', id: newLine.id });
      setTool('select');
      return;
    }

    if (tool === 'add_zone') {
      setLocalError('');
      const existingActive = activeZoneId
        ? draft.zones.find((z) => z.id === activeZoneId)
        : null;
      if (existingActive) {
        updateZone(existingActive.id, {
          points: [...existingActive.points, pt],
        });
        setSelected({ kind: 'zone', id: existingActive.id });
      } else {
        const newZone: FloorplanZonePolygon = {
          id: crypto.randomUUID(),
          name: `Zone ${draft.zones.length + 1}`,
          kind: zoneKindToPlace,
          points: [pt],
          capacity: 0,
          restricted: zoneKindToPlace === 'restricted',
          color: ZONE_COLORS[zoneKindToPlace],
          notes: '',
        };
        setDraft((prev) => ({
          ...prev,
          zones: [...prev.zones, newZone],
        }));
        setActiveZoneId(newZone.id);
        setSelected({ kind: 'zone', id: newZone.id });
      }
    }
  }

  function handleSvgPointerMove(event: PointerEvent<SVGSVGElement>) {
    const activeDrag = dragRef.current;
    if (!activeDrag || activeDrag.pointerId !== event.pointerId || isReadOnly) return;
    const pt = getNormalizedPoint(event.clientX, event.clientY);
    if (!pt) return;

    if (activeDrag.kind === 'camera') {
      updateCameraMarker(activeDrag.camera_id, { x: pt[0], y: pt[1] });
    } else if (activeDrag.kind === 'portal') {
      updatePortal(activeDrag.id, { x: pt[0], y: pt[1] });
    } else if (activeDrag.kind === 'line_p1') {
      updateLine(activeDrag.id, { x1: pt[0], y1: pt[1] });
    } else if (activeDrag.kind === 'line_p2') {
      updateLine(activeDrag.id, { x2: pt[0], y2: pt[1] });
    } else if (activeDrag.kind === 'zone_vertex') {
      setDraft((prev) => ({
        ...prev,
        zones: prev.zones.map((zone) =>
          zone.id === activeDrag.id
            ? {
                ...zone,
                points: zone.points.map((vertex, idx) =>
                  idx === activeDrag.index ? pt : vertex,
                ),
              }
            : zone,
        ),
      }));
    }
  }

  function handleSvgPointerUp(event: PointerEvent<SVGSVGElement>) {
    if (dragRef.current?.pointerId === event.pointerId) {
      dragRef.current = null;
    }
  }

  function startDrag(event: PointerEvent<SVGElement>, target: DragTarget) {
    if (isReadOnly) return;
    event.stopPropagation();
    if (typeof event.currentTarget.setPointerCapture === 'function') {
      try {
        event.currentTarget.setPointerCapture(event.pointerId);
      } catch {
        // Ignore capture failures in headless DOMs
      }
    }
    dragRef.current = target;
  }

  function nudgeFromKey(
    event: KeyboardEvent<SVGElement>,
    onDelta: (dx: number, dy: number) => void,
  ) {
    if (isReadOnly) return;
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
    event.preventDefault();
    const step = event.shiftKey ? 0.02 : 0.005;
    const dx = event.key === 'ArrowLeft' ? -step : event.key === 'ArrowRight' ? step : 0;
    const dy = event.key === 'ArrowUp' ? -step : event.key === 'ArrowDown' ? step : 0;
    onDelta(dx, dy);
  }

  async function handleUploadSubmit() {
    if (!uploadFile) {
      setLocalError('Select a PNG, JPEG, or WebP floorplan image file first.');
      return;
    }
    setLocalError('');
    await onUploadFloorplan(
      uploadFile,
      uploadNote.trim() || `Uploaded ${uploadFile.name}`,
      currentRevision?.id ?? null,
    );
    setUploadFile(null);
    setUploadNote('');
  }

  async function handleSaveRevisionClick() {
    if (!currentRevision) {
      setLocalError('Upload a floorplan image before saving an annotation revision.');
      return;
    }
    const invalidZone = draft.zones.find((z) => z.points.length < 3);
    if (invalidZone) {
      setLocalError(`Zone "${invalidZone.name}" needs at least 3 vertices before saving.`);
      return;
    }
    if (!changeNote.trim()) {
      setLocalError('Enter a brief change summary for the new immutable revision.');
      return;
    }
    setLocalError('');
    await onSaveRevision({
      expected_revision_id: currentRevision.id,
      zones: draft.zones,
      camera_markers: draft.camera_markers,
      counting_lines: draft.counting_lines ?? [],
      scale_reference: scaleReference.trim(),
      note: changeNote.trim(),
    });
    setChangeNote('');
    setActiveZoneId(null);
    setTool('select');
  }

  if (!floor) {
    return (
      <section className="panel venue-floorplan-panel" aria-label="Floorplan editor">
        <div className="empty-state">
          Create or select a floor to upload a floorplan and manage annotations.
        </div>
      </section>
    );
  }

  const imageUrl = activeRevision?.image?.image_url ?? null;
  const portals = draft.portals ?? [];
  const countingLines = draft.counting_lines ?? [];

  return (
    <section
      className="panel venue-floorplan-panel"
      aria-label="Interactive floorplan editor"
      data-testid="floorplan-editor-panel"
    >
      <div className="panel-heading">
        <div>
          <h3>Floorplan Workspace — {floor.name}</h3>
          <p>
            Lightweight 2D SVG overlay in normalized [0..1] image coordinates. Use pointer drag or
            keyboard Arrow keys (Shift+Arrow for coarse nudging).
          </p>
        </div>
        <div className="venue-rev-bar">
          {sortedRevisions.length > 0 && (
            <label className="venue-inline-field">
              <span>Revision</span>
              <select
                className="form-select"
                aria-label="Floorplan revision selector"
                value={activeRevision?.id ?? ''}
                onChange={(e) => setSelectedRevisionId(e.target.value)}
              >
                {sortedRevisions.map((rev) => {
                  const isCurrent = rev.id === currentRevision?.id;
                  return (
                    <option key={rev.id} value={rev.id}>
                      Rev #{rev.revision_number} — {rev.note || rev.change_kind}
                      {isCurrent ? ' (Current)' : ' (Historical)'}
                    </option>
                  );
                })}
              </select>
            </label>
          )}
          {isHistoricalView && currentRevision && (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => setSelectedRevisionId(currentRevision.id)}
            >
              Return to current revision
            </button>
          )}
        </div>
      </div>

      {isHistoricalView && activeRevision && (
        <div className="callout callout-warning" role="status" data-testid="historical-revision-banner">
          <strong>Historical Revision #{activeRevision.revision_number} (Read-only):</strong>{' '}
          Created by {activeRevision.created_by}. Past revisions are immutable; switch to the
          current revision to edit markers.
        </div>
      )}

      {!isHistoricalView && !canEdit && (
        <div className="callout callout-info" role="status">
          Read-only floorplan inspection. Only administrators can upload floorplans or commit new
          revisions.
        </div>
      )}

      {localError && (
        <div className="callout callout-critical" role="alert">
          {localError}
        </div>
      )}

      {canEdit && !isHistoricalView && (
        <div className="venue-upload-bar">
          <label className="venue-inline-field">
            <span>Floorplan image</span>
            <input
              type="file"
              className="form-control"
              aria-label="Upload floorplan image"
              accept="image/png,image/jpeg,image/webp"
              onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
            />
          </label>
          <label className="venue-inline-field">
            <span>Upload note</span>
            <input
              type="text"
              className="form-control"
              placeholder="e.g. Initial concourse blueprint"
              value={uploadNote}
              onChange={(e) => setUploadNote(e.target.value)}
            />
          </label>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={uploading || !uploadFile}
            onClick={() => void handleUploadSubmit()}
          >
            {uploading ? 'Uploading…' : 'Upload floorplan'}
          </button>
        </div>
      )}

      {!imageUrl ? (
        <div className="empty-state">
          No floorplan image uploaded for {floor.name} yet.
        </div>
      ) : (
        <>
          {!isReadOnly && (
            <div className="venue-editor-toolbar" role="toolbar" aria-label="Floorplan annotation tools">
              <div className="venue-tool-group">
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  aria-pressed={tool === 'select'}
                  onClick={() => {
                    setPendingLineStart(null);
                    setActiveZoneId(null);
                    setTool('select');
                  }}
                >
                  Select / Drag
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  aria-pressed={tool === 'add_camera'}
                  onClick={() => {
                    setPendingLineStart(null);
                    setActiveZoneId(null);
                    setTool('add_camera');
                  }}
                >
                  Place camera pin
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  aria-pressed={tool === 'add_zone'}
                  onClick={() => {
                    setPendingLineStart(null);
                    setTool('add_zone');
                  }}
                >
                  Draw zone
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  aria-pressed={tool === 'add_portal'}
                  onClick={() => {
                    setPendingLineStart(null);
                    setActiveZoneId(null);
                    setTool('add_portal');
                  }}
                >
                  Place portal
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  aria-pressed={tool === 'add_line'}
                  onClick={() => {
                    setPendingLineStart(null);
                    setActiveZoneId(null);
                    setTool('add_line');
                  }}
                >
                  Draw counting line
                </button>
              </div>

              {tool === 'add_camera' && (
                <label className="venue-inline-field">
                  <span>Camera</span>
                  <select
                    className="form-select"
                    aria-label="Camera to place"
                    value={cameraToPlaceId}
                    onChange={(e) => setCameraToPlaceId(e.target.value)}
                  >
                    {cameras.map((cam) => (
                      <option key={cam.id} value={cam.id}>
                        {cam.display_name} ({cam.source_id})
                      </option>
                    ))}
                  </select>
                </label>
              )}

              {tool === 'add_portal' && (
                <label className="venue-inline-field">
                  <span>Portal type</span>
                  <select
                    className="form-select"
                    aria-label="Portal type"
                    value={portalKindToPlace}
                    onChange={(e) => setPortalKindToPlace(e.target.value as FloorplanPortalKind)}
                  >
                    <option value="entrance">Entrance</option>
                    <option value="exit">Exit</option>
                    <option value="emergency_exit">Emergency Exit</option>
                  </select>
                </label>
              )}

              {tool === 'add_zone' && (
                <div className="venue-tool-group">
                  <label className="venue-inline-field">
                    <span>Zone type</span>
                    <select
                      className="form-select"
                      aria-label="Zone type"
                      value={zoneKindToPlace}
                      onChange={(e) => setZoneKindToPlace(e.target.value as FloorplanZoneKind)}
                    >
                      <option value="entry">Entry</option>
                      <option value="exit">Exit</option>
                      <option value="concourse">Concourse</option>
                      <option value="queue">Queue</option>
                      <option value="restricted">Restricted</option>
                      <option value="staging">Staging</option>
                      <option value="corridor">Corridor</option>
                      <option value="other">Other</option>
                    </select>
                  </label>
                  {activeZoneId && (
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => {
                        setActiveZoneId(null);
                        setTool('select');
                      }}
                    >
                      Finish zone
                    </button>
                  )}
                </div>
              )}

              {tool === 'add_line' && (
                <span className="venue-tool-hint">
                  {pendingLineStart
                    ? 'Click floorplan to set counting-line end point.'
                    : 'Click floorplan to set counting-line start point.'}
                </span>
              )}
            </div>
          )}

          <div className="venue-fov-disclaimer" role="note" data-testid="fov-disclaimer">
            <strong>Symbolic FoV Disclaimer:</strong> {FOV_DISCLAIMER}.
            {anyFovConeVisible ? ' Active FoV cones are visual operator aids only.' : ''}
          </div>

          <div className="venue-floorplan-layout">
            <div className="venue-floorplan-canvas-wrap">
              <img
                src={resolveFloorplanSrc(imageUrl)}
                alt={`${floor.name} floorplan`}
                className="venue-floorplan-img"
                draggable={false}
              />
              <svg
                ref={svgRef}
                className={`venue-floorplan-svg ${isReadOnly ? 'is-readonly' : ''}`}
                viewBox="0 0 1000 1000"
                preserveAspectRatio="none"
                role="img"
                aria-label={`Floorplan annotations for ${floor.name}`}
                data-testid="floorplan-svg"
                onPointerDown={handleSvgPointerDown}
                onPointerMove={handleSvgPointerMove}
                onPointerUp={handleSvgPointerUp}
                onLostPointerCapture={() => {
                  dragRef.current = null;
                }}
              >
                {/* Zones */}
                {draft.zones.map((zone) => {
                  const isSelected = selected?.kind === 'zone' && selected.id === zone.id;
                  const fill = zone.color || ZONE_COLORS[zone.kind] || '#655cf6';
                  const ptsAttr = zone.points
                    .map(([x, y]) => `${(x * 1000).toFixed(1)},${(y * 1000).toFixed(1)}`)
                    .join(' ');
                  const first = zone.points[0];
                  return (
                    <g key={zone.id}>
                      {zone.points.length >= 2 && (
                        <polygon
                          points={ptsAttr}
                          fill={fill}
                          fillOpacity={isSelected ? 0.34 : 0.18}
                          stroke={isSelected ? '#ffd166' : fill}
                          strokeWidth={isSelected ? 3 : 2}
                          vectorEffect="non-scaling-stroke"
                          tabIndex={isReadOnly ? undefined : 0}
                          role={isReadOnly ? undefined : 'button'}
                          aria-label={`Zone ${zone.name}`}
                          onFocus={() => {
                            if (tool === 'select') setSelected({ kind: 'zone', id: zone.id });
                          }}
                          onPointerDown={(e) => {
                            if (tool !== 'select') return;
                            e.stopPropagation();
                            setSelected({ kind: 'zone', id: zone.id });
                          }}
                        />
                      )}
                      {first && (
                        <text
                          x={first[0] * 1000 + 8}
                          y={first[1] * 1000 - 8}
                          className="venue-svg-label"
                        >
                          {zone.name}
                        </text>
                      )}
                      {!isReadOnly &&
                        isSelected &&
                        zone.points.map(([vx, vy], idx) => (
                          <circle
                            key={`${zone.id}-v-${idx}`}
                            cx={vx * 1000}
                            cy={vy * 1000}
                            r={9}
                            fill="#ffd166"
                            stroke="#172033"
                            strokeWidth={2}
                            tabIndex={0}
                            role="button"
                            aria-label={`Zone ${zone.name} vertex ${idx + 1}`}
                            onFocus={() => setSelected({ kind: 'zone', id: zone.id })}
                            onPointerDown={(e) =>
                              startDrag(e, {
                                kind: 'zone_vertex',
                                id: zone.id,
                                index: idx,
                                pointerId: e.pointerId,
                              })
                            }
                            onKeyDown={(e) =>
                              nudgeFromKey(e, (dx, dy) => {
                                updateZone(zone.id, {
                                  points: zone.points.map((pt, i) =>
                                    i === idx
                                      ? [clampUnit(pt[0] + dx), clampUnit(pt[1] + dy)]
                                      : pt,
                                  ),
                                });
                              })
                            }
                          />
                        ))}
                    </g>
                  );
                })}

                {/* Optional Counting Lines */}
                {countingLines.map((line) => {
                  const isSelected = selected?.kind === 'line' && selected.id === line.id;
                  const x1 = line.x1 * 1000;
                  const y1 = line.y1 * 1000;
                  const x2 = line.x2 * 1000;
                  const y2 = line.y2 * 1000;
                  const mx = (x1 + x2) / 2;
                  const my = (y1 + y2) / 2;
                  return (
                    <g key={line.id}>
                      <line
                        x1={x1}
                        y1={y1}
                        x2={x2}
                        y2={y2}
                        stroke={isSelected ? '#ffd166' : '#f59e0b'}
                        strokeWidth={isSelected ? 4 : 3}
                        strokeDasharray="8 4"
                        vectorEffect="non-scaling-stroke"
                        tabIndex={isReadOnly ? undefined : 0}
                        role={isReadOnly ? undefined : 'button'}
                        aria-label={`Counting line ${line.label}`}
                        onFocus={() => {
                          if (tool === 'select') setSelected({ kind: 'line', id: line.id });
                        }}
                        onPointerDown={(e) => {
                          if (tool !== 'select') return;
                          e.stopPropagation();
                          setSelected({ kind: 'line', id: line.id });
                        }}
                      />
                      <text x={mx} y={my - 10} textAnchor="middle" className="venue-svg-label">
                        {line.label}
                      </text>
                      {!isReadOnly && (
                        <>
                          <circle
                            cx={x1}
                            cy={y1}
                            r={8}
                            fill="#f59e0b"
                            stroke="#172033"
                            strokeWidth={2}
                            tabIndex={0}
                            role="button"
                            aria-label={`Counting line ${line.label} start point`}
                            onFocus={() => setSelected({ kind: 'line', id: line.id })}
                            onPointerDown={(e) => {
                              setSelected({ kind: 'line', id: line.id });
                              startDrag(e, { kind: 'line_p1', id: line.id, pointerId: e.pointerId });
                            }}
                            onKeyDown={(e) =>
                              nudgeFromKey(e, (dx, dy) =>
                                updateLine(line.id, {
                                  x1: clampUnit(line.x1 + dx),
                                  y1: clampUnit(line.y1 + dy),
                                }),
                              )
                            }
                          />
                          <circle
                            cx={x2}
                            cy={y2}
                            r={8}
                            fill="#f59e0b"
                            stroke="#172033"
                            strokeWidth={2}
                            tabIndex={0}
                            role="button"
                            aria-label={`Counting line ${line.label} end point`}
                            onFocus={() => setSelected({ kind: 'line', id: line.id })}
                            onPointerDown={(e) => {
                              setSelected({ kind: 'line', id: line.id });
                              startDrag(e, { kind: 'line_p2', id: line.id, pointerId: e.pointerId });
                            }}
                            onKeyDown={(e) =>
                              nudgeFromKey(e, (dx, dy) =>
                                updateLine(line.id, {
                                  x2: clampUnit(line.x2 + dx),
                                  y2: clampUnit(line.y2 + dy),
                                }),
                              )
                            }
                          />
                        </>
                      )}
                    </g>
                  );
                })}

                {pendingLineStart && (
                  <circle
                    cx={pendingLineStart[0] * 1000}
                    cy={pendingLineStart[1] * 1000}
                    r={7}
                    fill="#f59e0b"
                    stroke="#ffffff"
                    strokeWidth={2}
                  />
                )}

                {/* Optional Portal Symbols */}
                {portals.map((portal) => {
                  const isSelected = selected?.kind === 'portal' && selected.id === portal.id;
                  const px = portal.x * 1000;
                  const py = portal.y * 1000;
                  const color = PORTAL_COLORS[portal.kind];
                  return (
                    <g key={portal.id}>
                      <rect
                        x={px - 10}
                        y={py - 10}
                        width={20}
                        height={20}
                        rx={4}
                        fill={color}
                        stroke={isSelected ? '#ffd166' : '#ffffff'}
                        strokeWidth={isSelected ? 3 : 2}
                        tabIndex={isReadOnly ? undefined : 0}
                        role={isReadOnly ? undefined : 'button'}
                        aria-label={`Portal ${portal.label} (${portal.kind})`}
                        onFocus={() => {
                          if (!isReadOnly) setSelected({ kind: 'portal', id: portal.id });
                        }}
                        onPointerDown={(e) => {
                          setSelected({ kind: 'portal', id: portal.id });
                          startDrag(e, { kind: 'portal', id: portal.id, pointerId: e.pointerId });
                        }}
                        onKeyDown={(e) =>
                          nudgeFromKey(e, (dx, dy) =>
                            updatePortal(portal.id, {
                              x: clampUnit(portal.x + dx),
                              y: clampUnit(portal.y + dy),
                            }),
                          )
                        }
                      />
                      <text x={px} y={py + 24} textAnchor="middle" className="venue-svg-label">
                        {portal.label}
                      </text>
                    </g>
                  );
                })}

                {/* Camera Pins + Orientation + Optional Symbolic FoV Cones */}
                {draft.camera_markers.map((marker) => {
                  const isSelected =
                    selected?.kind === 'camera' && selected.camera_id === marker.camera_id;
                  const cx = marker.x * 1000;
                  const cy = marker.y * 1000;
                  const headingDeg = marker.fov?.heading_deg ?? 0;
                  const heading = compassToPoint(cx, cy, headingDeg, 32);
                  return (
                    <g key={marker.camera_id}>
                      {marker.fov && (
                        <path
                          d={buildFovConePath(
                            cx,
                            cy,
                            marker.fov.heading_deg,
                            marker.fov.spread_deg,
                            marker.fov.radius_norm,
                          )}
                          fill="rgba(101, 92, 246, 0.2)"
                          stroke="#655cf6"
                          strokeWidth={2}
                          strokeDasharray="6 4"
                          vectorEffect="non-scaling-stroke"
                          data-testid={`fov-cone-${marker.camera_id}`}
                        >
                          <title>{FOV_DISCLAIMER}</title>
                        </path>
                      )}
                      {marker.fov && (
                        <line
                          x1={cx}
                          y1={cy}
                          x2={heading.x}
                          y2={heading.y}
                          stroke={isSelected ? '#ffd166' : '#655cf6'}
                          strokeWidth={3}
                          vectorEffect="non-scaling-stroke"
                        />
                      )}
                      <circle
                        cx={cx}
                        cy={cy}
                        r={12}
                        fill={marker.camera_deleted ? '#64748b' : '#655cf6'}
                        stroke={isSelected ? '#ffd166' : '#ffffff'}
                        strokeWidth={isSelected ? 3.5 : 2.5}
                        tabIndex={isReadOnly ? undefined : 0}
                        role="button"
                        aria-label={`Camera pin ${marker.label || marker.camera_id}`}
                        data-testid={`camera-pin-${marker.camera_id}`}
                        onFocus={() => {
                          if (!isReadOnly) setSelected({ kind: 'camera', camera_id: marker.camera_id });
                        }}
                        onPointerDown={(e) => {
                          setSelected({ kind: 'camera', camera_id: marker.camera_id });
                          startDrag(e, {
                            kind: 'camera',
                            camera_id: marker.camera_id,
                            pointerId: e.pointerId,
                          });
                        }}
                        onKeyDown={(e) =>
                          nudgeFromKey(e, (dx, dy) =>
                            updateCameraMarker(marker.camera_id, {
                              x: clampUnit(marker.x + dx),
                              y: clampUnit(marker.y + dy),
                            }),
                          )
                        }
                      />
                      <text x={cx} y={cy - 18} textAnchor="middle" className="venue-svg-label">
                        {marker.label || marker.camera_id}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>

            <aside className="venue-editor-inspector" aria-label="Floorplan annotation inspector">
              <div className="venue-inspector-counts">
                <span>Cameras: <strong>{draft.camera_markers.length}</strong></span>
                <span>Zones: <strong>{draft.zones.length}</strong></span>
                <span>Portals: <strong>{portals.length}</strong></span>
                <span>Lines: <strong>{countingLines.length}</strong></span>
              </div>

              {selectedCameraMarker && (
                <div className="venue-inspector-card">
                  <h4>Camera Pin: {selectedCameraMarker.label || selectedCameraMarker.camera_id}</h4>
                  <p className="venue-coords">
                    Position: ({selectedCameraMarker.x.toFixed(3)}, {selectedCameraMarker.y.toFixed(3)})
                  </p>
                  <label className="field">
                    <span>Label</span>
                    <input
                      type="text"
                      className="form-control"
                      disabled={isReadOnly}
                      value={selectedCameraMarker.label}
                      onChange={(e) =>
                        updateCameraMarker(selectedCameraMarker.camera_id, {
                          label: e.target.value,
                        })
                      }
                    />
                  </label>
                  <label className="venue-check">
                    <input
                      type="checkbox"
                      disabled={isReadOnly}
                      checked={selectedCameraMarker.fov !== null}
                      onChange={(e) =>
                        updateCameraMarker(selectedCameraMarker.camera_id, {
                          fov: e.target.checked
                            ? {
                                heading_deg: 0,
                                spread_deg: 60,
                                radius_norm: 0.15,
                                disclaimer: FOV_DISCLAIMER,
                              }
                            : null,
                        })
                      }
                    />
                    <span>Show symbolic FoV cone</span>
                  </label>
                  <small className="venue-muted-note">{FOV_DISCLAIMER}</small>
                  {selectedCameraMarker.fov && (
                    <>
                      <label className="field">
                        <span>Orientation ({selectedCameraMarker.fov.heading_deg}°)</span>
                        <input
                          type="range"
                          min={0}
                          max={359}
                          disabled={isReadOnly}
                          value={selectedCameraMarker.fov.heading_deg}
                          onChange={(e) =>
                            updateCameraMarker(selectedCameraMarker.camera_id, {
                              fov: {
                                ...selectedCameraMarker.fov!,
                                heading_deg: normalizeDeg(Number(e.target.value)),
                              },
                            })
                          }
                        />
                      </label>
                      <div className="venue-two-col">
                        <label className="field">
                          <span>Cone angle (°)</span>
                          <input
                            type="number"
                            className="form-control"
                            min={10}
                            max={180}
                            disabled={isReadOnly}
                            value={selectedCameraMarker.fov.spread_deg}
                            onChange={(e) =>
                              updateCameraMarker(selectedCameraMarker.camera_id, {
                                fov: {
                                  ...selectedCameraMarker.fov!,
                                  spread_deg: Number(e.target.value) || 60,
                                },
                              })
                            }
                          />
                        </label>
                        <label className="field">
                          <span>Cone radius</span>
                          <input
                            type="number"
                            className="form-control"
                            min={0.05}
                            max={0.6}
                            step={0.02}
                            disabled={isReadOnly}
                            value={selectedCameraMarker.fov.radius_norm}
                            onChange={(e) =>
                              updateCameraMarker(selectedCameraMarker.camera_id, {
                                fov: {
                                  ...selectedCameraMarker.fov!,
                                  radius_norm: Number(e.target.value) || 0.15,
                                },
                              })
                            }
                          />
                        </label>
                      </div>
                    </>
                  )}
                  {!isReadOnly && (
                    <button
                      type="button"
                      className="btn btn-danger btn-sm"
                      onClick={() => {
                        setDraft((prev) => ({
                          ...prev,
                          camera_markers: prev.camera_markers.filter(
                            (m) => m.camera_id !== selectedCameraMarker.camera_id,
                          ),
                        }));
                        setSelected(null);
                      }}
                    >
                      Remove pin
                    </button>
                  )}
                </div>
              )}

              {selectedPortal && (
                <div className="venue-inspector-card">
                  <h4>Portal: {selectedPortal.label}</h4>
                  <p className="venue-coords">
                    Position: ({selectedPortal.x.toFixed(3)}, {selectedPortal.y.toFixed(3)})
                  </p>
                  {!isReadOnly && (
                    <button
                      type="button"
                      className="btn btn-danger btn-sm"
                      onClick={() => {
                        setDraft((prev) => ({
                          ...prev,
                          portals: (prev.portals ?? []).filter((p) => p.id !== selectedPortal.id),
                        }));
                        setSelected(null);
                      }}
                    >
                      Remove portal
                    </button>
                  )}
                </div>
              )}

              {selectedLine && (
                <div className="venue-inspector-card">
                  <h4>Counting Line: {selectedLine.label}</h4>
                  <p className="venue-coords">
                    P1 ({selectedLine.x1.toFixed(3)}, {selectedLine.y1.toFixed(3)}) → P2 (
                    {selectedLine.x2.toFixed(3)}, {selectedLine.y2.toFixed(3)})
                  </p>
                  <label className="field">
                    <span>Label</span>
                    <input
                      type="text"
                      className="form-control"
                      disabled={isReadOnly}
                      value={selectedLine.label}
                      onChange={(e) => updateLine(selectedLine.id, { label: e.target.value })}
                    />
                  </label>
                  {!isReadOnly && (
                    <button
                      type="button"
                      className="btn btn-danger btn-sm"
                      onClick={() => {
                        setDraft((prev) => ({
                          ...prev,
                          counting_lines: (prev.counting_lines ?? []).filter(
                            (l) => l.id !== selectedLine.id,
                          ),
                        }));
                        setSelected(null);
                      }}
                    >
                      Remove counting line
                    </button>
                  )}
                </div>
              )}

              {selectedZone && (
                <div className="venue-inspector-card">
                  <h4>Zone: {selectedZone.name}</h4>
                  <p className="venue-coords">Vertices: {selectedZone.points.length}</p>
                  <label className="field">
                    <span>Zone name</span>
                    <input
                      type="text"
                      className="form-control"
                      disabled={isReadOnly}
                      value={selectedZone.name}
                      onChange={(e) => updateZone(selectedZone.id, { name: e.target.value })}
                    />
                  </label>
                  <label className="field">
                    <span>Zone kind</span>
                    <select
                      className="form-select"
                      disabled={isReadOnly}
                      value={selectedZone.kind}
                      onChange={(e) => {
                        const kind = e.target.value as FloorplanZoneKind;
                        updateZone(selectedZone.id, {
                          kind,
                          color: ZONE_COLORS[kind],
                          restricted: kind === 'restricted',
                        });
                      }}
                    >
                      <option value="entry">Entry</option>
                      <option value="exit">Exit</option>
                      <option value="concourse">Concourse</option>
                      <option value="queue">Queue</option>
                      <option value="restricted">Restricted</option>
                      <option value="staging">Staging</option>
                      <option value="corridor">Corridor</option>
                      <option value="other">Other</option>
                    </select>
                  </label>
                  {!isReadOnly && (
                    <div className="venue-btn-row">
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={selectedZone.points.length === 0}
                        onClick={() =>
                          updateZone(selectedZone.id, {
                            points: selectedZone.points.slice(0, -1),
                          })
                        }
                      >
                        Undo vertex
                      </button>
                      <button
                        type="button"
                        className="btn btn-danger btn-sm"
                        onClick={() => {
                          setDraft((prev) => ({
                            ...prev,
                            zones: prev.zones.filter((z) => z.id !== selectedZone.id),
                          }));
                          if (activeZoneId === selectedZone.id) setActiveZoneId(null);
                          setSelected(null);
                        }}
                      >
                        Remove zone
                      </button>
                    </div>
                  )}
                </div>
              )}

              {!selected && (
                <p className="venue-muted-note">
                  Select a pin, portal, counting line, or zone on the floorplan to inspect or
                  edit its properties.
                </p>
              )}

              {!isReadOnly && currentRevision && (
                <div className="venue-save-revision">
                  <h4>Commit New Immutable Revision</h4>
                  <label className="field">
                    <span>Scale reference (optional)</span>
                    <input
                      type="text"
                      className="form-control"
                      placeholder="e.g. Schematic concourse grid"
                      value={scaleReference}
                      onChange={(e) => setScaleReference(e.target.value)}
                    />
                  </label>
                  <label className="field">
                    <span>Change summary</span>
                    <input
                      type="text"
                      className="form-control"
                      aria-label="Revision change summary"
                      placeholder="e.g. Positioned North Gate pin and emergency exit"
                      value={changeNote}
                      onChange={(e) => setChangeNote(e.target.value)}
                    />
                  </label>
                  <div className="venue-btn-row">
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      disabled={saving}
                      onClick={() => void handleSaveRevisionClick()}
                    >
                      {saving ? 'Saving revision…' : 'Save new revision'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={saving}
                      onClick={() => {
                        setDraft(cloneAnnotations(activeRevision?.annotations));
                        setSelected(null);
                        setLocalError('');
                      }}
                    >
                      Discard edits
                    </button>
                  </div>
                </div>
              )}
            </aside>
          </div>
        </>
      )}
    </section>
  );
}

export default FloorplanEditorCanvas;
