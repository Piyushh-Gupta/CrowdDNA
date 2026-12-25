import type { Point } from '../product/operations';
import type { QueueDefinition, QueueDefinitionPayload, QueueGeometry } from './api';

export const shapeLabels = {
  region: 'Queue region',
  entry_gate: 'Entry gate',
  exit_gate: 'Exit gate',
  service_gate: 'Service gate',
} as const;

export type ShapeRole = keyof QueueGeometry;
export type QueueShapes = Partial<QueueGeometry>;
export type QueueDraft = Omit<QueueDefinitionPayload, keyof QueueGeometry> & QueueShapes;
export interface Sketch { role: ShapeRole; points: Point[] }

export function makeQueueDraft(cameraId: string, definition?: QueueDefinition): QueueDraft {
  const empty: QueueDraft = {
    camera_id: cameraId, name: '', venue_id: null, floor_id: null, event_id: null,
    entry_direction: 'forward', exit_direction: 'forward', service_direction: 'forward',
  };
  if (!definition) return empty;
  return {
    ...empty, name: definition.name, venue_id: definition.venue_id, floor_id: definition.floor_id,
    event_id: definition.event_id, region: definition.region, entry_gate: definition.entry_gate,
    exit_gate: definition.exit_gate, service_gate: definition.service_gate, entry_direction: definition.entry_direction,
    exit_direction: definition.exit_direction, service_direction: definition.service_direction,
  };
}
