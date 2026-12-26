import { useEffect, useState } from 'react';

export function useInvestigationQuery<T>(load: ((signal: AbortSignal) => Promise<T>) | null, refresh = 0) {
  const [result, setResult] = useState<{ load: typeof load; data?: T; error?: string } | null>(null);
  useEffect(() => {
    if (!load) return;
    const controller = new AbortController();
    void load(controller.signal).then(data => {
      if (!controller.signal.aborted) setResult({ load, data });
    }).catch(cause => {
      if (!controller.signal.aborted) setResult({ load, error: cause instanceof Error ? cause.message : 'Unable to load evidence.' });
    });
    return () => controller.abort();
  }, [load, refresh]);
  return result?.load === load ? result : null;
}
