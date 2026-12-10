import { describe, expect, it } from 'vitest';
import { validPolygon } from '../src/features/product/operations';

describe('geometry editor validation', () => {
  it('rejects intersecting polygons and accepts a concave zone', () => {
    expect(validPolygon([[0.1, 0.1], [0.8, 0.8], [0.8, 0.2], [0.1, 0.8]])).toBe(false);
    expect(validPolygon([[0.1, 0.1], [0.6, 0.1], [0.5, 0.3], [0.6, 0.6], [0.1, 0.6]])).toBe(true);
  });
});
