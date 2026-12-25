import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { createAlertRule, listAlertRules, updateAlertRule } from '../alerts/api';
import type { AlertRule } from '../alerts/types';
import type { ManagedCamera } from '../cameras/api';
import type { QueueDefinition } from './api';

export function QueueAlerts({ definition, camera, canEdit }: {
  definition: QueueDefinition; camera: ManagedCamera; canEdit: boolean;
}) {
  const [rules, setRules] = useState<AlertRule[]>([]);
  const [refresh, setRefresh] = useState(0);
  const [error, setError] = useState('');
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState('');
  const [count, setCount] = useState('');
  const [seconds, setSeconds] = useState('3');
  const [editRule, setEditRule] = useState<AlertRule | null>(null);
  const allowed = camera.config.sampling === 'fixed' && camera.config.experimental_notifications;

  useEffect(() => {
    const controller = new AbortController();
    void listAlertRules({ camera_id: camera.id }, controller.signal).then(rows => {
      if (!controller.signal.aborted) setRules(rows.filter(row => row.metric_kind === 'queue_occupancy' && row.queue_id === definition.id));
    }).catch(cause => { if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : 'Unable to load queue alerts.'); });
    return () => controller.abort();
  }, [camera.id, definition.id, refresh]);

  async function mutate(action: () => Promise<unknown>, done: string) {
    setBusy(true);
    setMessage('');
    setError('');
    try {
      await action();
      setMessage(done);
      setRefresh(value => value + 1);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to update the queue alert.');
    } finally {
      setBusy(false);
    }
  }

  function setFields(rule: AlertRule | null) {
    setEditRule(rule);
    setName(rule?.name ?? '');
    setCount(rule?.threshold_value != null ? String(rule.threshold_value) : '');
    setSeconds(rule ? String(rule.persistence_s) : '3');
  }

  return <section className="panel queue-alerts" aria-label="Queue thresholds">
    <div className="panel-heading"><div><h2>Queue thresholds</h2>
      <p>Real-world queue accuracy remains unverified. Threshold alerts require fixed sampling and experimental notifications on the camera.</p>
    </div><Link className="btn btn-secondary btn-sm" to="/logs?tab=inbox">Open event logs</Link></div>
    {!allowed && <p role="status" className="queue-notice">The saved camera settings make queue alerts ineligible for its next session.</p>}
    {error && <p role="alert">{error}</p>}{message && <p role="status">{message}</p>}
    {canEdit && !definition.retired && <form className="queue-inline" onSubmit={event => {
      event.preventDefault();
      if (!name.trim() || count === '' || seconds === '') return;
      const values = { name: name.trim(), threshold_value: Number(count), persistence_s: Number(seconds) };
      void mutate(async () => {
        if (editRule) await updateAlertRule(editRule.id, { ...values, expected_version: editRule.version });
        else await createAlertRule({ ...values, scope_kind: 'camera', camera_id: camera.id, queue_id: definition.id,
          metric_kind: 'queue_occupancy', operator: 'gte', severity: 'warning' });
        setFields(null);
      }, editRule ? 'Queue threshold updated.' : 'Experimental queue threshold saved.');
    }}>
      <label>Rule name<input required maxLength={80} value={name} onChange={event => setName(event.target.value)} /></label>
      <label>People at or above<input type="number" required min={1} max={10000} step={1} value={count} onChange={event => setCount(event.target.value)} /></label>
      <label>Persistence (seconds)<input type="number" required min={0} max={60} step={0.5} value={seconds} onChange={event => setSeconds(event.target.value)} /></label>
      <button type="submit" className="btn btn-primary btn-sm" disabled={busy}>{editRule ? 'Save threshold changes' : 'Add queue threshold'}</button>
      {editRule && <button type="button" className="btn btn-secondary btn-sm" onClick={() => setFields(null)}>Cancel rule edit</button>}
    </form>}
    {rules.length ? <ul className="queue-geometry-list" aria-label="Saved queue thresholds">{rules.map(rule => <li key={rule.id}>
      <div><strong>{rule.name}</strong><small>{rule.operator} {rule.threshold_value} people for {rule.persistence_s} s · {rule.enabled ? 'Enabled' : 'Disabled'}</small></div>
      <span className="queue-experimental">Experimental</span>
      {canEdit && !definition.retired && <>
        <button className="btn btn-secondary btn-sm" type="button" disabled={busy} onClick={() => setFields(rule)}>Edit threshold</button>
        <button className="btn btn-secondary btn-sm" type="button" disabled={busy} onClick={() => {
          void mutate(() => updateAlertRule(rule.id, { expected_version: rule.version, enabled: !rule.enabled }),
            rule.enabled ? 'Queue threshold disabled.' : 'Queue threshold enabled.');
        }}>{rule.enabled ? 'Disable' : 'Enable'} threshold</button>
      </>}
    </li>)}</ul> : <p className="empty-state">No saved thresholds for this queue.</p>}
  </section>;
}
