import { afterEach, describe, expect, it, vi } from 'vitest';
import { operationalPut, readTelemetry } from '../src/features/product/operationalArchive';

afterEach(() => vi.unstubAllGlobals());

describe('operational archive presentation transport', () => {
  it('reads server-derived geometry and metrics without posting measurements', async () => {
    const send = vi.fn<typeof fetch>().mockImplementation(async () => Response.json({
      run: { observations: 73, metrics: [{ shape_id: 'gate', forward: 2 }] },
    }));
    vi.stubGlobal('fetch', send);
    const telemetry = await readTelemetry('/api/operations/job/test', new AbortController().signal);
    expect(telemetry.run?.metrics[0].forward).toBe(2);
    expect(send.mock.calls[0][0]).toContain('/telemetry');
    expect(send.mock.calls[0][1]?.method).toBe('GET');
  });

  it('writes only the operator bookmark reference', async () => {
    const send = vi.fn<typeof fetch>().mockImplementation(async () => new Response(null, { status: 204 }));
    vi.stubGlobal('fetch', send);
    await operationalPut('/api/operations/job/test/bookmarks', { id: 'test-id', frame: 5, time: 1, epoch: 0 });
    expect(send.mock.calls[0][1]?.method).toBe('PUT');
    expect(JSON.parse(send.mock.calls[0][1]?.body as string)).toEqual({ id: 'test-id', frame: 5, time: 1, epoch: 0 });
  });
});
