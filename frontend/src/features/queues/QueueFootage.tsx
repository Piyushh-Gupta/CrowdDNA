import { useState, type PointerEvent, type RefObject } from 'react';
import { buildUrl } from '../../api/client';
import { sessionPath } from '../live/api';
import { footagePoint, type Point } from '../product/operations';
import { useTileSessionSocket } from '../wall/hooks/useTileSessionSocket';
import { shapeLabels, type QueueShapes, type ShapeRole, type Sketch } from './geometry';

interface FootageLayers {
  shapes: QueueShapes;
  sketch?: Sketch | null;
  addPoint?: (point: Point) => void;
}

const svgPoints = (points: readonly Point[]) => points.map(([x, y]) => `${x * 1000},${y * 1000}`).join(' ');

function QueueShapeOverlay({ shapes, sketch, addPoint }: FootageLayers) {
  const pointer = (event: PointerEvent<SVGSVGElement>) => {
    if (!sketch || !addPoint || event.button !== 0) return;
    const point = footagePoint(event.currentTarget.getBoundingClientRect(), event.clientX, event.clientY);
    if (point) addPoint(point);
  };

  return <svg className={`queue-overlay${sketch ? ' queue-overlay-edit' : ''}`} role="img"
    aria-label={sketch ? `Draw ${shapeLabels[sketch.role].toLowerCase()} over footage` : 'Queue geometry over footage'}
    viewBox="0 0 1000 1000" preserveAspectRatio="none" onPointerDown={pointer}>
    {(Object.keys(shapeLabels) as ShapeRole[]).map(role => {
      const shape = shapes[role];
      if (!shape || sketch?.role === role) return null;
      const points = svgPoints(shape.points);
      return shape.kind === 'zone'
        ? <polygon key={role} className={`queue-shape queue-${role}`} points={points}>
          <title>{shapeLabels[role]}</title>
        </polygon>
        : <g key={role} className={`queue-shape queue-${role}`}>
          <title>{shapeLabels[role]}</title>
          <polyline points={points} />
          {shape.points.map(([x, y], i) => <circle key={i} cx={x * 1000} cy={y * 1000} r="8" data-endpoint={i ? 'B' : 'A'} />)}
        </g>;
    })}
    {sketch && <g className="queue-sketch">
      {sketch.role === 'region' && sketch.points.length > 2
        ? <polygon points={svgPoints(sketch.points)} />
        : <polyline points={svgPoints(sketch.points)} />}
      {sketch.points.map(([x, y], i) => <circle key={i} cx={x * 1000} cy={y * 1000} r="8" />)}
    </g>}
  </svg>;
}

export function QueueLiveFootage({ id, staleAfterS, ...layers }: FootageLayers & { id: string; staleAfterS: number }) {
  const socket = useTileSessionSocket(id, staleAfterS);
  const jpeg = socket.snapshot?.observation?.jpeg;
  return <>
    <p className="queue-footage-state" role="status">
      {socket.effectiveFresh ? 'Live camera evidence' : jpeg ? 'Last delivered camera frame' : 'Awaiting camera evidence'}
      {socket.snapshot?.observation && ` · ${socket.snapshot.observation.timestamp_s.toFixed(2)} s session time`}
    </p>
    {jpeg ? <div className="queue-media">
      <img src={`data:image/jpeg;base64,${jpeg}`} alt="Managed camera preview" />
      <QueueShapeOverlay {...layers} />
    </div> : <div className="queue-footage-empty">{socket.socketError ?? 'Waiting for a frame from the camera.'}</div>}
    {socket.exhausted && <button className="btn btn-secondary btn-sm" type="button" onClick={socket.retry}>Reconnect preview</button>}
  </>;
}

export function QueueRecordedFootage({ id, video, ...layers }: FootageLayers & { id: string; video: RefObject<HTMLVideoElement | null> }) {
  const [error, setError] = useState(false);
  const [loaded, setLoaded] = useState(false);
  return <>
    <p className="queue-footage-state">Historical recording</p>
    <div className="queue-media" hidden={error}>
      <video ref={video} src={buildUrl(`${sessionPath(id)}/export/mp4`)} controls preload="metadata"
        aria-label="Queue evidence recording" onLoadedMetadata={() => setLoaded(true)} onError={() => setError(true)} />
      {loaded && <QueueShapeOverlay {...layers} />}
    </div>
    {error && <div className="queue-footage-empty" role="status">The retained video is unavailable.</div>}
  </>;
}
