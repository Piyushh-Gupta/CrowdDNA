import { describe, expect, it } from 'vitest';
import type { SpatialFrame, SpatialScene, SpatialSelection } from './spatialPlayback';
import { advanceSpatialView, makeSpatialPlane, trackChords } from './spatialScene';

const basic: SpatialScene = {
  schema_version: 1, artifact_id: 'example', artifact_kind: 'job',
  image_size: { width: 640, height: 360 }, plane: { mode: 'schematic' },
};

function sample(ordinal: number, scene = basic, epoch = 1, visible = true): SpatialSelection {
  const row: SpatialFrame = {
    media_us: ordinal * 40_000, analysis_seconds: ordinal * .04, sequence: ordinal, count: 1, boxes: [],
    observation: { ordinal, seconds: ordinal * .04, epoch, sample_step: 3, valid: true,
      tracks: visible ? [{ track_id: 7, point: { u: ordinal / 100, v: .4 } }] : [] },
  };
  return [row, scene];
}

describe('spatial renderer evidence', () => {
  it('keeps image positions dimensionless and rejects off-image samples', () => {
    const plane = makeSpatialPlane(basic)!;
    expect(plane.label).toBe('Schematic · image coordinates');
    expect(plane.project({ u: .3, v: .7 })).toEqual([.3, 0, .7]);
    expect(plane.project({ u: -.01, v: .7 })).toBeNull();
  });

  it('projects trusted controls and ignores points outside their ground footprint', () => {
    const plane = makeSpatialPlane({
      ...basic, plane: { mode: 'ground_plane', calibration_revision: 'verified', image_size: basic.image_size,
        image_controls: [{ u: .25, v: .25 }, { u: .75, v: .25 }, { u: 1, v: .75 }, { u: 0, v: .75 }],
        ground_controls: [{ x_m: 0, y_m: 0 }, { x_m: 10, y_m: 0 }, { x_m: 10, y_m: 8 }, { x_m: 0, y_m: 8 }],
      },
    })!;
    const middle = plane.project({ u: .5, v: .5 })!;
    expect(middle[0]).toBeCloseTo(5);
    expect(middle[1]).toBe(0);
    expect(middle[2]).toBeCloseTo(-16 / 3);
    expect(plane.project({ u: .1, v: .3 })).toBeNull();
  });

  it('keeps only supported adjacent chords and breaks on absent identities, seeks, epochs and windows', () => {
    const plane = makeSpatialPlane(basic)!;
    let view = advanceSpatialView(null, sample(1), 0, .21, 0);
    view = advanceSpatialView(view, null, 0, .21, 1);
    view = advanceSpatialView(view, sample(4), 0, .21, 2);
    expect(trackChords(view.history, 7, plane)).toHaveLength(6);
    view = advanceSpatialView(view, sample(7, basic, 1, false), 0, .21, 3);
    view = advanceSpatialView(view, sample(10), 0, .21, 4);
    expect(trackChords(view.history, 7, plane)).toHaveLength(6);
    view = advanceSpatialView(view, sample(16), 0, .21, 5);
    expect(view.history).toHaveLength(1);
    view = advanceSpatialView(view, sample(19, { ...basic }), 0, .21, 6);
    expect(view.history).toHaveLength(1);
    view = advanceSpatialView(view, sample(22, basic, 2), 0, .21, 7);
    expect(view.history).toHaveLength(1);
    view = advanceSpatialView(view, sample(25, basic, 2), 1, .21, 8);
    expect(view.history).toHaveLength(1);
  });
});
