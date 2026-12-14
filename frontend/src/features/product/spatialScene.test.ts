import { describe, expect, it } from 'vitest';
import type { LiveSnapshot, Measurement } from '../live/api';
import type { SpatialFrame, SpatialScene, SpatialSelection } from './spatialPlayback';
import { advanceLiveSpatialView, advanceSpatialView, buildLiveSpatialScene, makeSpatialPlane, trackChords } from './spatialScene';
import { personAnchors, personPose, presentationProgress } from './spatialPeopleModel';
import { insideSceneArea, NEUTRAL_LAYOUT, type SceneArea } from './twinGeometry';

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

  it('presents movement only within a continuous source-clock interval for the same identity', () => {
    const [start, scene] = sample(1);
    const [next] = sample(4);
    const plane = makeSpatialPlane(scene)!;
    const exact = advanceSpatialView(null, [start, scene, next], 0, .2, 0);
    const intermediate = advanceSpatialView(exact, null, 0, .2, 1, true, { mediaUs: 100_000,
      interval: [start, scene, next], waiting: false });
    expect(intermediate.status).toBe('between');
    expect(intermediate.selection).toBeNull();
    expect(intermediate.lastObserved).toBe(start);
    expect(presentationProgress(intermediate)).toBeCloseTo(.5);
    expect(personAnchors(start, next, undefined, plane)[0]?.next).toEqual([.04, 0, .4]);
    expect(presentationProgress(exact)).toBe(0);
    expect(presentationProgress({ ...intermediate, decodedMediaUs: 160_000 })).toBeNull();
    expect(advanceSpatialView(exact, null, 1, .2, 1).motion).toBeUndefined();
    expect(advanceSpatialView(exact, null, 1, .2, 1).lastObserved).toBeUndefined();
  });

  it('keeps unmatched identities at the first endpoint and animates only matched identities', () => {
    const [start, scene] = sample(1);
    const [next] = sample(4);
    start.observation.tracks.push({ track_id: 8, point: { u: .3, v: .4 } });
    next.observation.tracks.push({ track_id: 9, point: { u: .8, v: .4 } });
    const anchors = personAnchors(start, next, undefined, makeSpatialPlane(scene));
    expect(anchors.map(anchor => anchor.id)).toEqual([7, 8]);
    for (const [mediaUs, expected] of [[80_000, .02], [120_000, .03]]) {
      const frame = advanceSpatialView(null, null, 0, .2, 0, true, { mediaUs,
        interval: [start, scene, next], waiting: false });
      const progress = presentationProgress(frame)!;
      expect(personPose(anchors[0], progress).x).toBeCloseTo(expected);
      expect(personPose(anchors[0], progress).animated).toBe(true);
      expect(personPose(anchors[1], progress)).toEqual({ x: .3, z: .4, dx: 0, dz: 0, animated: false, snapshot: true });
    }
    expect(personPose(anchors[1], 0).snapshot).toBe(false);
  });

  it('clears previously rendered poses on seek or when the decoded time no longer has a valid bracket', () => {
    const [start, scene] = sample(1);
    const [next] = sample(4);
    const supported = advanceSpatialView(null, null, 0, .2, 0, true, {
      mediaUs: 80_000, interval: [start, scene, next], waiting: false,
    });
    const seeking = advanceSpatialView(supported, null, 1, .2, 1, true, {
      mediaUs: 90_000, interval: null, waiting: true,
    });
    expect(seeking.lastObserved).toBeUndefined();
    expect(presentationProgress(seeking)).toBeNull();
    expect(presentationProgress({ ...supported, decodedMediaUs: 170_000 })).toBeNull();
  });

  it('breaks animation across an invalid row, changed epoch, source ordinal gap, or overlong interval', () => {
    const [start, scene] = sample(1);
    const [next] = sample(4);
    for (const end of [sample(7)[0], sample(4, basic, 2)[0], { ...next, media_us: 500_000 },
      { ...next, observation: { ...next.observation, valid: false } }]) {
      expect(advanceSpatialView(null, [start, scene, end], 0, .2, 0).motion).toBeUndefined();
    }
  });

  it('keeps historical metrics timestamped while dropping unsupported poses', () => {
    const [start, scene] = sample(1);
    const [next] = sample(7);
    const exact = advanceSpatialView(null, [start, scene], 0, .2, 0);
    const missing = advanceSpatialView(exact, null, 0, .2, 1, true, { mediaUs: 100_000,
      interval: [start, scene, next], waiting: false });
    expect(missing.status).toBe('missing');
    expect(missing.motion).toBeUndefined();
    expect(missing.lastObserved?.media_us).toBe(40_000);
    expect(presentationProgress(missing)).toBeNull();
  });

  it('uses the edited polygon footprint and starts unknown views with neutral geometry', () => {
    const zone: SceneArea = { id: 'example', name: 'Concourse', kind: 'platform', zone: true,
      points: [[.2, .2], [.8, .2], [.8, .4], [.4, .4], [.4, .8], [.2, .8]] };
    expect(insideSceneArea(zone, .3, .7)).toBe(true);
    expect(insideSceneArea(zone, .65, .65)).toBe(false);
    expect(NEUTRAL_LAYOUT.areas).toEqual([]);
  });

  it('tracks continuous live observations, rejects extrapolation across gaps/epochs/stale states, and clamps live motion', () => {
    const snap: LiveSnapshot = {
      id: '11111111-1111-1111-1111-111111111111',
      state: 'streaming',
      source: { id: 'cam1', kind: 'rtsp' },
      config: { counting_mode: 'discrete_tracking', stale_after_s: 1, interval: 3 },
      metadata: { width: 100, height: 100, source_fps: 25, timestamp_origin: 'frame_receipt' },
      metrics: { effective_interval: 3 },
      observation: null,
      events: [],
      recording: { enabled: false, exports_ready: false, dropped: 0 },
    };
    const scene = buildLiveSpatialScene(snap)!;
    expect(scene.clock).toBe('session_receipt');

    const m = (obs: number, ordinal: number, ts: number, epoch: number, x: number, valid = true): Measurement => ({
      observation: obs, source_frame_index: ordinal, epoch, timestamp_s: ts, observed_interval_s: 0.12,
      captured_at: 100 + ts, estimated_count: 1, active_tracks: 1, density_map_count: null,
      density_mode: 'IMAGE_PROXY', density_status: null, physical_density_m2: null,
      latency_ms: 30, fresh: true, valid, regions: [], indicators: [],
      tracks: [{ frame: ordinal, track_id: 9, x, y: 20, w: 20, h: 40, conf: 0.9 }],
    });

    const f1 = advanceLiveSpatialView(null, snap, m(1, 1, 0.0, 1, 10), true, 1000);
    expect(f1.status).toBe('exact');
    expect(f1.liveStatus).toBe('fresh');
    expect(f1.motion).toBeUndefined();

    // Consecutive same-epoch observation establishes bounded transition pair without gaps
    const f2 = advanceLiveSpatialView(f1, snap, m(2, 4, 0.12, 1, 20), true, 1120);
    expect(f2.status).toBe('exact');
    expect(f2.motion).toHaveLength(2);
    expect(f2.history).toHaveLength(2);
    expect(presentationProgress(f2, 1120)).toBe(0);
    expect(presentationProgress(f2, 1170)).toBeGreaterThan(0);
    expect(presentationProgress(f2, 1170)).toBeLessThan(1);
    expect(presentationProgress(f2, 5000)).toBe(1);

    // Epoch switch clears trail and breaks motion
    const f3 = advanceLiveSpatialView(f2, snap, m(3, 7, 0.24, 2, 30), true, 1240);
    expect(f3.motion).toBeUndefined();
    expect(f3.history).toHaveLength(1);

    // Stale feed stops animation immediately and refuses extrapolated progress
    const stale = advanceLiveSpatialView(f3, snap, null, false, 2000);
    expect(stale.liveStatus).toBe('stale');
    expect(stale.status).toBe('missing');
    expect(stale.motion).toBeUndefined();
    expect(presentationProgress(stale, 2050)).toBeNull();

    // Reconnecting / paused clears history cleanly
    const reconnecting = advanceLiveSpatialView(f3, { ...snap, state: 'reconnecting' }, null, false, 2100);
    expect(reconnecting.liveStatus).toBe('reconnecting');
    expect(reconnecting.history).toEqual([]);
  });

  it('matches backend footpoints duplicate-ID exclusion, non-finite rejection, and fail-closed calibration', () => {
    const rogueGround = {
      mode: 'ground_plane' as const,
      calibration_revision: '22222222-2222-2222-2222-222222222222',
      image_size: { width: 100, height: 100 },
      image_controls: [{ u: 0, v: 0 }, { u: 1, v: 0 }, { u: 1, v: 1 }, { u: 0, v: 1 }],
      ground_controls: [{ x_m: 0, y_m: 0 }, { x_m: 10, y_m: 0 }, { x_m: 10, y_m: 5 }, { x_m: 0, y_m: 5 }],
    };
    const proxySnap: LiveSnapshot = {
      id: '33333333-3333-3333-3333-333333333333',
      state: 'streaming',
      source: { id: 'cam2', kind: 'rtsp' },
      config: { counting_mode: 'discrete_tracking', stale_after_s: 1, interval: 3 },
      metadata: { width: 100, height: 100, source_fps: 25, calibration: 'IMAGE_PROXY', plane: rogueGround },
      metrics: { effective_interval: 3 },
      observation: null,
      events: [],
      recording: { enabled: false, exports_ready: false, dropped: 0 },
    };
    expect(buildLiveSpatialScene(proxySnap)?.plane).toEqual({ mode: 'schematic' });

    // Degenerate collinear homography under PHYSICAL calibration must fail closed to schematic
    const degenerateSnap: LiveSnapshot = {
      ...proxySnap,
      metadata: {
        ...proxySnap.metadata,
        calibration: 'PHYSICAL',
        plane: {
          ...rogueGround,
          ground_controls: [{ x_m: 0, y_m: 0 }, { x_m: 5, y_m: 0 }, { x_m: 10, y_m: 0 }, { x_m: 15, y_m: 0 }],
        },
      },
    };
    expect(buildLiveSpatialScene(degenerateSnap)?.plane).toEqual({ mode: 'schematic' });

    const obs: Measurement = {
      observation: 1, source_frame_index: 1, epoch: 1, timestamp_s: 0.0, captured_at: 10,
      estimated_count: 1, active_tracks: 1, density_map_count: null, density_mode: 'IMAGE_PROXY',
      density_status: null, physical_density_m2: null, latency_ms: 15, fresh: true, valid: true,
      regions: [], indicators: [],
      tracks: [
        { frame: 1, track_id: 7, x: 10, y: 10, w: 20, h: 40, conf: 0.9 },
        { frame: 1, track_id: 7, x: 30, y: 10, w: 20, h: 40, conf: 0.8 }, // Duplicate ID 7 -> exclude ALL occurrences
        { frame: 1, track_id: 8, x: 40, y: 20, w: 20, h: 40, conf: 0 }, // Non-positive conf -> excluded
        { frame: 1, track_id: 9, x: Number.NaN, y: 20, w: 20, h: 40, conf: 0.9 }, // Non-finite coord -> excluded
        { frame: 1, track_id: 10, x: 50, y: 20, w: 20, h: 40, conf: 0.85 }, // Valid unique ID
      ],
    };
    const res = advanceLiveSpatialView(null, proxySnap, obs, true, 100);
    expect(res.calibrationStatus).toBe('image_proxy');
    expect(res.selection?.[0].observation.tracks.map(t => t.track_id)).toEqual([10]);
    expect(res.selection?.[0].boxes.map(b => b.track_id)).toEqual([10]);
  });
});
