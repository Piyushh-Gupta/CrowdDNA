import { useEffect, useRef, useState } from 'react';
import type { Artifact } from './operationalArchive';
import { getSceneLayout, NEUTRAL_LAYOUT, saveSceneLayout, type SceneLayout } from './twinGeometry';

export function useSceneLayout(artifact: Artifact | undefined, open: boolean) {
  const id = artifact?.id, kind = artifact?.kind;
  const [loaded, setLoaded] = useState<{ id: string; kind: Artifact['kind']; layout: SceneLayout }>();
  const [draft, setDraft] = useState<SceneLayout | null>(null);
  const [selectedArea, setSelectedArea] = useState<string | null>(null);
  const [status, setStatus] = useState('');
  const [saving, setSaving] = useState(false);
  const requestRef = useRef<AbortController | null>(null);
  const layout = loaded?.id === id && loaded?.kind === kind ? loaded?.layout : undefined;
  useEffect(() => {
    setDraft(null);
    setSelectedArea(null);
    setStatus('');
    setSaving(false);
    return () => {
      requestRef.current?.abort();
      requestRef.current = null;
    };
  }, [id, kind, open]);
  useEffect(() => {
    if (!open || !id || !kind || layout) return;
    const request = new AbortController();
    void getSceneLayout({ kind, id }, request.signal).then(saved => {
      if (!request.signal.aborted) setLoaded({ id, kind, layout: saved ?? NEUTRAL_LAYOUT });
    }).catch(() => {
      if (!request.signal.aborted) setStatus('Saved layout could not be loaded. Reopen the 3D view to retry.');
    });
    return () => request.abort();
  }, [open, id, kind, layout]);
  const save = async () => {
    if (!draft || !id || !kind || requestRef.current) return;
    const request = new AbortController();
    requestRef.current = request;
    setSaving(true);
    try {
      const result = await saveSceneLayout({ kind, id }, draft, request.signal);
      if (request.signal.aborted) return;
      setLoaded({ id, kind, layout: result });
      setDraft(null);
      setStatus('Scene layout saved.');
    } catch (error) {
      if (!request.signal.aborted) setStatus(error instanceof Error ? error.message : 'Unable to save scene layout.');
    } finally {
      if (requestRef.current === request) requestRef.current = null;
      if (!request.signal.aborted) setSaving(false);
    }
  };
  const begin = () => {
    if (!layout) return;
    setDraft(layout);
    setSelectedArea(null);
    setStatus('');
  };
  return {
    layout: draft ?? layout ?? NEUTRAL_LAYOUT, ready: Boolean(layout), editing: Boolean(draft),
    selectedArea, selectArea: setSelectedArea, setLayout: setDraft, begin, save,
    cancel: () => setDraft(null), status, saving,
  };
}
