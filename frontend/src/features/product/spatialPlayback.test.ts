import { act, renderHook } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { SpatialPlayback, useSpatialPlayback, type SpatialFrame, type SpatialWindow } from './spatialPlayback';

function page(start: number, ticks: number[]): SpatialWindow {
  return {
    scene: { schema_version: 1, artifact_id: 'fixture', artifact_kind: 'job', image_size: { width: 640, height: 360 },
      plane: { mode: 'schematic' } },
    start_us: start, end_us: start + 1_000_000,
    frames: ticks.map((tick, i): SpatialFrame => ({
      media_us: tick, sequence: i + 1, analysis_seconds: tick / 1_000_000, count: 1, boxes: [],
      observation: { ordinal: i + 1, epoch: 1, seconds: tick / 1_000_000, sample_step: 3, valid: true, tracks: [] },
    })),
  };
}

describe('spatial playback', () => {
  it('matches actual presentation ticks and clears an unobserved frame', async () => {
    const controller = new SpatialPlayback(async start => page(start, [0, 110_000, 370_000]), () => {});
    expect(controller.frameAt(0)).toBeNull();
    await Promise.resolve();
    expect(controller.frameAt(110_001)?.[0].media_us).toBe(110_000);
    expect(controller.frameAt(120_000)).toBeNull();
  });

  it('aborts seeks and discards a stale response even if the loader ignores cancellation', async () => {
    const requests: { start: number; signal: AbortSignal; resolve: (result: SpatialWindow) => void }[] = [];
    const controller = new SpatialPlayback((start, signal) => new Promise(resolve => {
      requests.push({ start, signal, resolve });
    }), () => {});
    controller.frameAt(8_000_000);
    controller.seek();
    expect(requests[0].signal.aborted).toBe(true);
    controller.frameAt(0);
    requests[1].resolve(page(0, [0]));
    requests[0].resolve(page(requests[0].start, [8_000_000]));
    await Promise.resolve();
    expect(controller.frameAt(0)?.[0].media_us).toBe(0);
    expect(controller.frameAt(8_000_000)).toBeNull();
    expect(requests).toHaveLength(3);
  });

  it('evicts the oldest window after two cached pages', async () => {
    const starts: number[] = [];
    const controller = new SpatialPlayback(async start => {
      starts.push(start);
      return page(start, [start + 2]);
    }, () => {});
    for (const tick of [2, 1_000_002, 2_000_002]) {
      controller.frameAt(tick);
      await Promise.resolve();
    }
    expect(controller.frameAt(1_000_002)?.[0].media_us).toBe(1_000_002);
    expect(controller.frameAt(2)).toBeNull();
    expect(starts).toEqual([0, 1_000_000, 2_000_000, 0]);
  });

  it('prefetches the next window and resolves a bracket across its boundary', async () => {
    const starts: number[] = [];
    const controller = new SpatialPlayback(async start => {
      starts.push(start);
      return page(start, start === 0 ? [0, 940_000] : [1_060_000]);
    }, () => {}, 250_000);
    controller.frameAt(0);
    await Promise.resolve();
    expect(controller.frameAt(940_000)?.[0].media_us).toBe(940_000);
    await Promise.resolve();
    expect(starts).toEqual([0, 1_000_000]);
    expect(controller.frameAt(1_020_000)).toBeNull();
    const interval = controller.intervalAt(1_020_000);
    expect([interval?.[0].media_us, interval?.[2].media_us]).toEqual([940_000, 1_060_000]);
    expect(controller.frameAt(940_000)?.[2]?.media_us).toBe(1_060_000);
  });

  it('publishes distinct decoded timestamps within one bracket and discards callbacks from before a seek', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(page(0, [0, 120_000])))));
    const video = document.createElement('video');
    let pending!: VideoFrameRequestCallback;
    video.requestVideoFrameCallback = handler => { pending = handler; return 1; };
    video.cancelVideoFrameCallback = vi.fn();
    const publish = vi.fn();
    const hook = renderHook(() => useSpatialPlayback({ current: video }, { kind: 'job', id: 'fixture' }, publish));
    try {
      const decode = (mediaTime: number) => act(async () => { pending(0, { mediaTime } as VideoFrameCallbackMetadata); });
      await decode(0);
      await decode(.04);
      await decode(.08);
      await decode(.08);
      const intervals = publish.mock.calls.map(args => args[3]).filter(decoded => decoded?.interval);
      expect(intervals.map(decoded => decoded.mediaUs)).toEqual([40_000, 80_000]);
      const fromBeforeSeek = pending;
      act(() => { video.dispatchEvent(new Event('seeking')); });
      publish.mockClear();
      act(() => { fromBeforeSeek(0, { mediaTime: .08 } as VideoFrameCallbackMetadata); });
      expect(publish).not.toHaveBeenCalled();
    } finally {
      hook.unmount();
      vi.unstubAllGlobals();
    }
  });
});
