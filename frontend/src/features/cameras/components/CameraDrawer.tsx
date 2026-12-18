import { useState, type FormEvent } from 'react';
import {
  DEFAULT_CAMERA_CONFIG,
  type CameraCreatePayload,
  type CameraSessionConfig,
  type CameraUpdatePayload,
  type EnrolledSourceInfo,
  type ManagedCamera,
} from '../api';

interface CameraDrawerProps {
  mode: 'create' | 'edit';
  initialCamera?: ManagedCamera;
  sources: EnrolledSourceInfo[];
  defaultOwner: string;
  activeSessionBlocking: boolean;
  saving: boolean;
  error: string;
  onClose: () => void;
  onSubmit: (payload: CameraCreatePayload | CameraUpdatePayload) => void;
}

export function CameraDrawer({
  mode,
  initialCamera,
  sources,
  defaultOwner,
  activeSessionBlocking,
  saving,
  error,
  onClose,
  onSubmit,
}: CameraDrawerProps) {
  const [displayName, setDisplayName] = useState(initialCamera?.display_name ?? '');
  const [sourceId, setSourceId] = useState(initialCamera?.source_id ?? sources[0]?.id ?? '');
  const [location, setLocation] = useState(initialCamera?.location ?? '');
  const [tagsInput, setTagsInput] = useState((initialCamera?.tags ?? []).join(', '));
  const [description, setDescription] = useState(initialCamera?.description ?? '');
  const [ownerUsername, setOwnerUsername] = useState(initialCamera?.owner_username ?? defaultOwner);
  const [enabled, setEnabled] = useState(initialCamera?.enabled ?? true);
  const [config, setConfig] = useState<CameraSessionConfig>(initialCamera?.config ?? DEFAULT_CAMERA_CONFIG);

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const tags = tagsInput
      .split(',')
      .map(t => t.trim())
      .filter(Boolean);
    if (mode === 'create') {
      const payload: CameraCreatePayload = {
        display_name: displayName.trim(),
        source_id: sourceId,
        location: location.trim(),
        tags,
        description: description.trim(),
        enabled,
        owner_username: ownerUsername.trim() || defaultOwner,
        config,
      };
      onSubmit(payload);
      return;
    }
    const payload: CameraUpdatePayload = {
      expected_version: initialCamera?.version,
      display_name: displayName.trim(),
      location: location.trim(),
      tags,
      description: description.trim(),
      ...(activeSessionBlocking
        ? {}
        : {
            source_id: sourceId,
            enabled,
            owner_username: ownerUsername.trim() || defaultOwner,
            config,
          }),
    };
    onSubmit(payload);
  }

  return (
    <div className="cam-drawer-backdrop" role="presentation" onClick={event => { if (event.target === event.currentTarget) onClose(); }}>
      <aside className="cam-drawer panel" role="dialog" aria-modal="true" aria-labelledby="cam-drawer-title">
        <div className="panel-heading">
          <div>
            <h2 id="cam-drawer-title">{mode === 'create' ? 'Register camera' : `Edit ${initialCamera?.display_name}`}</h2>
            <p>
              {mode === 'edit' && activeSessionBlocking
                ? 'Active monitoring session lock: stop the camera before modifying source, owner, enable state, or inference settings.'
                : 'Bind metadata and validated SessionConfig settings to an enrolled workstation source.'}
            </p>
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={onClose}>Close</button>
        </div>

        {error && <div className="callout callout-critical" role="alert">{error}</div>}

        <form onSubmit={handleSubmit} className="cam-drawer-form">
          <div className="cam-form-grid">
            <label className="field">
              <span>Display name</span>
              <input
                className="form-control"
                aria-label="Display name"
                required
                maxLength={120}
                value={displayName}
                onChange={e => setDisplayName(e.target.value)}
              />
            </label>
            <label className="field">
              <span>Enrolled source</span>
              <select
                className="form-select"
                aria-label="Enrolled source"
                disabled={activeSessionBlocking}
                value={sourceId}
                onChange={e => setSourceId(e.target.value)}
              >
                {sources.map(src => (
                  <option key={src.id} value={src.id}>
                    {src.id} ({src.kind} · {src.width}×{src.height} @ {src.fps} FPS)
                  </option>
                ))}
                {sourceId && !sources.some(src => src.id === sourceId) && (
                  <option value={sourceId}>{sourceId} (unavailable in env)</option>
                )}
              </select>
            </label>
            <label className="field">
              <span>Location</span>
              <input
                className="form-control"
                aria-label="Location"
                maxLength={160}
                value={location}
                onChange={e => setLocation(e.target.value)}
              />
            </label>
            <label className="field">
              <span>Owner account</span>
              <input
                className="form-control"
                aria-label="Owner account"
                disabled={activeSessionBlocking}
                maxLength={64}
                value={ownerUsername}
                onChange={e => setOwnerUsername(e.target.value)}
              />
            </label>
          </div>

          <label className="field">
            <span>Tags (comma-separated)</span>
            <input
              className="form-control"
              aria-label="Tags"
              placeholder="entry, north, perimeter"
              value={tagsInput}
              onChange={e => setTagsInput(e.target.value)}
            />
          </label>

          <label className="field">
            <span>Description</span>
            <textarea
              className="form-control"
              aria-label="Description"
              rows={2}
              maxLength={500}
              value={description}
              onChange={e => setDescription(e.target.value)}
            />
          </label>

          <label className="cam-checkbox">
            <input
              type="checkbox"
              disabled={activeSessionBlocking}
              checked={enabled}
              onChange={e => setEnabled(e.target.checked)}
            />
            <span>Camera enabled for monitoring and connection checks</span>
          </label>

          <fieldset className="cam-config-fieldset" disabled={activeSessionBlocking}>
            <legend>Persistent Inference &amp; Recording Configuration (SessionConfig)</legend>
            <div className="cam-form-grid">
              <label className="field">
                <span>Counting mode</span>
                <select
                  className="form-select"
                  value={config.counting_mode}
                  onChange={e => setConfig(prev => ({ ...prev, counting_mode: e.target.value as CameraSessionConfig['counting_mode'] }))}
                >
                  <option value="discrete_tracking">Discrete tracking (YOLOv8s + BoT-SORT)</option>
                  <option value="hybrid">Hybrid (tracking + CSRNet)</option>
                  <option value="standalone_density">Standalone CSRNet density</option>
                </select>
              </label>
              <label className="field">
                <span>Sampling cadence</span>
                <select
                  className="form-select"
                  value={config.sampling}
                  onChange={e => {
                    const nextSampling = e.target.value as 'fixed' | 'adaptive';
                    setConfig(prev => ({
                      ...prev,
                      sampling: nextSampling,
                      experimental_notifications: nextSampling === 'fixed' ? prev.experimental_notifications : false,
                    }));
                  }}
                >
                  <option value="fixed">Fixed stride</option>
                  <option value="adaptive">Adaptive pacing</option>
                </select>
              </label>
              <label className="field">
                <span>Frame interval (stride)</span>
                <input
                  type="number"
                  min={1}
                  max={30}
                  className="form-control"
                  value={config.interval}
                  onChange={e => setConfig(prev => ({ ...prev, interval: Math.max(1, Math.min(30, Number(e.target.value) || 3)) }))}
                />
              </label>
              <label className="field">
                <span>Stale timeout (s)</span>
                <input
                  type="number"
                  min={0.25}
                  max={10}
                  step={0.25}
                  className="form-control"
                  value={config.stale_after_s}
                  onChange={e => setConfig(prev => ({ ...prev, stale_after_s: Number(e.target.value) || 1.0 }))}
                />
              </label>
              <label className="field">
                <span>Recording duration cap (s)</span>
                <input
                  type="number"
                  min={1}
                  max={1800}
                  className="form-control"
                  value={config.record_seconds}
                  onChange={e => setConfig(prev => ({ ...prev, record_seconds: Math.max(1, Math.min(1800, Number(e.target.value) || 60)) }))}
                />
              </label>
              <label className="field">
                <span>Reconnect retries</span>
                <input
                  type="number"
                  min={0}
                  max={10}
                  className="form-control"
                  value={config.retries}
                  onChange={e => setConfig(prev => ({ ...prev, retries: Math.max(0, Math.min(10, Number(e.target.value) || 0)) }))}
                />
              </label>
            </div>
            <div className="cam-checkbox-row">
              <label className="cam-checkbox">
                <input
                  type="checkbox"
                  checked={config.recording}
                  onChange={e => setConfig(prev => ({ ...prev, recording: e.target.checked }))}
                />
                <span>Record session &amp; exports</span>
              </label>
              <label className="cam-checkbox">
                <input
                  type="checkbox"
                  checked={config.replay_loop}
                  onChange={e => setConfig(prev => ({ ...prev, replay_loop: e.target.checked }))}
                />
                <span>Loop replay source</span>
              </label>
              <label className="cam-checkbox">
                <input
                  type="checkbox"
                  disabled={config.sampling !== 'fixed'}
                  checked={config.experimental_notifications}
                  onChange={e => setConfig(prev => ({ ...prev, experimental_notifications: e.target.checked }))}
                />
                <span>Experimental alerts (fixed only)</span>
              </label>
            </div>
          </fieldset>

          <div className="cam-drawer-actions">
            <button type="button" className="btn btn-secondary" onClick={onClose}>Cancel</button>
            <button type="submit" className="btn btn-primary" disabled={saving || !sourceId}>
              {saving ? 'Saving…' : 'Save camera'}
            </button>
          </div>
        </form>
      </aside>
    </div>
  );
}
