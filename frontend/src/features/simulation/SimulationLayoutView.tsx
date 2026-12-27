import type { PointerEvent } from 'react';
import type { Position, SimulationFrame, SimulationLayout } from './api';
import { pointGroups } from './simulationFields';

interface Props {
  layout: SimulationLayout;
  label: string;
  frame?: SimulationFrame;
  selectedAgent?: number | null;
  trail?: Position[];
  pendingObstacle?: Position | null;
  onPlace?: (point: Position) => void;
}

export function SimulationLayoutView({ layout, label, frame, selectedAgent, trail, pendingObstacle, onPlace }: Props) {
  const width = Math.max(1, layout.width_m || 1);
  const height = Math.max(1, layout.height_m || 1);
  const marker = Math.min(width, height) * 0.025;
  const placePoint = (event: PointerEvent<SVGSVGElement>) => {
    if (!onPlace || event.button !== 0) return;
    const svg = event.currentTarget;
    const transform = svg.getScreenCTM();
    if (!transform) return;
    const screen = svg.createSVGPoint();
    screen.x = event.clientX;
    screen.y = event.clientY;
    const { x, y } = screen.matrixTransform(transform.inverse());
    if (x < 0 || y < 0 || x > width || y > height) return;
    onPlace([Number(x.toFixed(2)), Number(y.toFixed(2))]);
  };

  return <svg className={`sim-layout${onPlace ? ' sim-layout-edit' : ''}`} role="img" aria-label={label}
    viewBox={`0 0 ${width} ${height}`} onPointerDown={onPlace ? placePoint : undefined}>
    <rect className="sim-layout-surface" width={width} height={height} />
    {layout.obstacles.map(([[x1, y1], [x2, y2]], i) => <line key={i} className="sim-obstacle" {...{ x1, y1, x2, y2 }} />)}
    {pointGroups.map(group => layout[group.key].map(([x, y], i) => <circle key={`${group.key}-${i}`}
      className={group.className} cx={x} cy={y} r={marker * 1.45}><title>{group.label} {i + 1}</title></circle>))}
    {pendingObstacle && <circle className="sim-obstacle-draft" cx={pendingObstacle[0]} cy={pendingObstacle[1]} r={marker} />}
    {trail && trail.length > 1 && <polyline className="sim-trail" points={trail.map(point => point.join(',')).join(' ')} />}
    {frame?.agents.map(agent => <circle key={agent.id} className={agent.id === selectedAgent ? 'sim-agent selected' : 'sim-agent'}
      data-agent-id={agent.id} cx={agent.x_m} cy={agent.y_m} r={marker}><title>Synthetic pedestrian {agent.id}</title></circle>)}
  </svg>;
}
