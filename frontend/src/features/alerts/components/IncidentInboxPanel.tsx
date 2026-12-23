import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { apiClient } from '../../../api/client';
import { useAuth } from '../../../providers/AuthProvider';
import { loadCameras } from '../../cameras/api';
import {
  addIncidentNote,
  assignIncident,
  createManualIncident,
  exportIncidentsUrl,
  getIncident,
  listIncidents,
  transitionIncident,
} from '../api';
import type {
  AlertIncident,
  AlertSeverity,
  EvidenceClassification,
  IncidentLifecycleStatus,
} from '../types';

const CLASSIFICATION_LABELS: Record<EvidenceClassification, string> = {
  validated_measurement_rule: 'Validated measurement rule',
  experimental_indicator: 'Experimental indicator (Unvalidated)',
  correlated_temporal_evidence: 'Correlated temporal evidence',
  operator_confirmed_incident: 'Operator confirmed incident',
};

const STATUS_LABELS: Record<IncidentLifecycleStatus, string> = {
  open: 'Open',
  acknowledged: 'Acknowledged',
  investigating: 'Investigating',
  resolved: 'Resolved',
  dismissed: 'Dismissed',
};

function formatUnixTime(ts: number | null | undefined): string {
  if (ts == null || !Number.isFinite(ts) || ts <= 0) return '—';
  return new Date(ts * 1000).toLocaleString();
}

function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return '—';
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  return `${Math.floor(seconds / 60)}m ${(seconds % 60).toFixed(0)}s`;
}

export interface IncidentInboxPanelProps {
  initialIncidentId?: string;
  initialCameraId?: string;
  refreshToken?: number;
}

export function IncidentInboxPanel({
  initialIncidentId = '',
  initialCameraId = '',
  refreshToken = 0,
}: IncidentInboxPanelProps) {
  const { account } = useAuth();
  const canWrite = account?.role === 'admin' || account?.role === 'operator';

  const [items, setItems] = useState<AlertIncident[]>([]);
  const [total, setTotal] = useState(0);
  const [disclosures, setDisclosures] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [actionMsg, setActionMsg] = useState('');
  const [pendingAction, setPendingAction] = useState(false);

  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [severityFilter, setSeverityFilter] = useState('');
  const [classificationFilter, setClassificationFilter] = useState('');
  const [cameraFilter, setCameraFilter] = useState(initialCameraId);
  const [venueFilter, setVenueFilter] = useState('');
  const [sort, setSort] = useState<'newest' | 'oldest' | 'severity' | 'occurrences'>('newest');

  const [cameras, setCameras] = useState<Array<{ id: string; display_name: string }>>([]);
  const [venues, setVenues] = useState<Array<{ id: string; name: string }>>([]);

  const [selectedId, setSelectedId] = useState(initialIncidentId);
  const selectedIdRef = useRef(selectedId);
  selectedIdRef.current = selectedId;
  const [detail, setDetail] = useState<AlertIncident | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  const [resolutionReason, setResolutionReason] = useState('');
  const [assigneeInput, setAssigneeInput] = useState('');
  const [noteInput, setNoteInput] = useState('');

  const [createOpen, setCreateOpen] = useState(false);
  const [manualTitle, setManualTitle] = useState('');
  const [manualDesc, setManualDesc] = useState('');
  const [manualSeverity, setManualSeverity] = useState<AlertSeverity>('warning');
  const [manualCameraId, setManualCameraId] = useState(initialCameraId);
  const [manualVenueId, setManualVenueId] = useState('');

  useEffect(() => {
    if (initialIncidentId) setSelectedId(initialIncidentId);
  }, [initialIncidentId]);

  useEffect(() => {
    const controller = new AbortController();
    loadCameras({}, controller.signal)
      .then((res) => {
        setCameras(
          Array.isArray(res?.cameras)
            ? res.cameras.map((c) => ({ id: c.id, display_name: c.display_name }))
            : [],
        );
      })
      .catch(() => {});
    apiClient
      .get<{ venues?: Array<{ id: string; name: string }> }>('/api/venues', controller.signal)
      .then((res) => {
        setVenues(Array.isArray(res?.venues) ? res.venues : []);
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);

  const currentFilters = useMemo(
    () => ({
      search: search.trim() || undefined,
      status: statusFilter || undefined,
      severity: severityFilter || undefined,
      classification: classificationFilter || undefined,
      camera_id: cameraFilter || undefined,
      venue_id: venueFilter || undefined,
      sort,
    }),
    [search, statusFilter, severityFilter, classificationFilter, cameraFilter, venueFilter, sort],
  );

  const reloadList = useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true);
      setError('');
      try {
        const res = await listIncidents(currentFilters, signal);
        setItems(res.items ?? []);
        setTotal(res.total ?? 0);
        setDisclosures(res.disclosures ?? []);
        const activeId = selectedIdRef.current;
        if (!activeId && res.items.length > 0) {
          setSelectedId(res.items[0].id);
        } else if (activeId && res.items.length > 0 && !res.items.some((x) => x.id === activeId)) {
          setSelectedId(res.items[0].id);
        }
      } catch (err) {
        if (!signal?.aborted) {
          setError(err instanceof Error ? err.message : 'Unable to load alert incidents.');
        }
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [currentFilters],
  );

  useEffect(() => {
    const controller = new AbortController();
    void reloadList(controller.signal);
    return () => controller.abort();
  }, [reloadList, refreshToken]);

  const loadSelectedDetail = useCallback(async (id: string, signal?: AbortSignal) => {
    if (!id) {
      setDetail(null);
      return;
    }
    setDetailLoading(true);
    try {
      const full = await getIncident(id, signal);
      setDetail(full);
      setAssigneeInput(full.assigned_to ?? '');
    } catch (err) {
      if (!signal?.aborted) {
        setDetail(null);
        setActionMsg(err instanceof Error ? err.message : 'Could not load incident details.');
      }
    } finally {
      if (!signal?.aborted) setDetailLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadSelectedDetail(selectedId, controller.signal);
    return () => controller.abort();
  }, [selectedId, loadSelectedDetail, refreshToken]);

  async function handleTransition(target: IncidentLifecycleStatus) {
    if (!detail) return;
    if ((target === 'resolved' || target === 'dismissed') && !resolutionReason.trim()) {
      setActionMsg('Provide a resolution reason before resolving or dismissing.');
      return;
    }
    setPendingAction(true);
    setActionMsg('');
    try {
      const updated = await transitionIncident(detail.id, {
        target_status: target,
        resolution_reason: resolutionReason.trim() || undefined,
      });
      setDetail(updated);
      setResolutionReason('');
      setActionMsg(`Incident moved to ${STATUS_LABELS[updated.status]}.`);
      await reloadList();
    } catch (err) {
      setActionMsg(err instanceof Error ? err.message : 'Lifecycle transition failed.');
    } finally {
      setPendingAction(false);
    }
  }

  async function handleAssign() {
    if (!detail) return;
    setPendingAction(true);
    setActionMsg('');
    try {
      const updated = await assignIncident(detail.id, {
        assigned_to: assigneeInput.trim() || null,
      });
      setDetail(updated);
      setActionMsg(
        updated.assigned_to ? `Assigned to ${updated.assigned_to}.` : 'Incident unassigned.',
      );
      await reloadList();
    } catch (err) {
      setActionMsg(err instanceof Error ? err.message : 'Assignment failed.');
    } finally {
      setPendingAction(false);
    }
  }

  async function handleAddNote() {
    if (!detail || !noteInput.trim()) return;
    setPendingAction(true);
    setActionMsg('');
    try {
      const updated = await addIncidentNote(detail.id, noteInput.trim());
      setDetail(updated);
      setNoteInput('');
      setActionMsg('Investigation note recorded.');
      await reloadList();
    } catch (err) {
      setActionMsg(err instanceof Error ? err.message : 'Failed to save note.');
    } finally {
      setPendingAction(false);
    }
  }

  async function handleCreateManual(event: React.FormEvent) {
    event.preventDefault();
    if (!manualTitle.trim()) return;
    setPendingAction(true);
    setActionMsg('');
    try {
      const created = await createManualIncident({
        title: manualTitle.trim(),
        description: manualDesc.trim(),
        severity: manualSeverity,
        camera_id: manualCameraId || null,
        venue_id: manualVenueId || null,
      });
      setManualTitle('');
      setManualDesc('');
      setCreateOpen(false);
      setSelectedId(created.id);
      setDetail(created);
      setActionMsg('Confirmed operator incident recorded.');
      await reloadList();
    } catch (err) {
      setActionMsg(err instanceof Error ? err.message : 'Failed to create incident.');
    } finally {
      setPendingAction(false);
    }
  }

  return (
    <div className="alerts-shell" data-testid="incident-inbox-panel">
      <div className="alerts-subnav">
        <div>
          <h2 style={{ margin: '0 0 2px' }}>Alert &amp; Incident Inbox</h2>
          <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--muted)' }}>
            Unified triage across rule triggers, geometry events, correlated evidence, and operator
            incidents ({total} visible).
          </p>
        </div>
        <div className="alerts-actions-bar">
          {canWrite && (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => setCreateOpen((v) => !v)}
            >
              {createOpen ? 'Cancel manual incident' : 'Log confirmed incident'}
            </button>
          )}
          <a
            className="btn btn-secondary btn-sm"
            href={exportIncidentsUrl('csv', currentFilters)}
            download
          >
            Export CSV
          </a>
          <a
            className="btn btn-secondary btn-sm"
            href={exportIncidentsUrl('json', currentFilters)}
            download
          >
            Export JSON
          </a>
        </div>
      </div>

      {disclosures.length > 0 && (
        <div className="alerts-disclosure" role="note">
          <strong>Scientific &amp; Operational Boundary:</strong> {disclosures[0]}
        </div>
      )}

      {createOpen && canWrite && (
        <form className="panel alerts-drawer" onSubmit={(e) => void handleCreateManual(e)}>
          <h3 style={{ margin: 0 }}>Log Operator-Confirmed Incident</h3>
          <div className="alerts-form-grid">
            <label className="alerts-field">
              Incident title
              <input
                type="text"
                required
                value={manualTitle}
                onChange={(e) => setManualTitle(e.target.value)}
                placeholder="e.g. Gate B queue spillback"
              />
            </label>
            <label className="alerts-field">
              Severity
              <select
                value={manualSeverity}
                onChange={(e) => setManualSeverity(e.target.value as AlertSeverity)}
              >
                <option value="info">Info</option>
                <option value="warning">Warning</option>
                <option value="critical">Critical</option>
              </select>
            </label>
            <label className="alerts-field">
              Camera (optional)
              <select value={manualCameraId} onChange={(e) => setManualCameraId(e.target.value)}>
                <option value="">None / site-wide</option>
                {cameras.map((cam) => (
                  <option key={cam.id} value={cam.id}>
                    {cam.display_name}
                  </option>
                ))}
              </select>
            </label>
            <label className="alerts-field">
              Venue (optional)
              <select value={manualVenueId} onChange={(e) => setManualVenueId(e.target.value)}>
                <option value="">None</option>
                {venues.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.name}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <label className="alerts-field">
            Observation summary
            <textarea
              rows={2}
              value={manualDesc}
              onChange={(e) => setManualDesc(e.target.value)}
              placeholder="Document observed conditions and evidence location"
            />
          </label>
          <div className="alerts-actions-bar">
            <button type="submit" className="btn btn-primary btn-sm" disabled={pendingAction}>
              Create confirmed incident
            </button>
          </div>
        </form>
      )}

      <section className="panel" aria-label="Incident filters">
        <div className="alerts-filter-grid">
          <label className="alerts-field">
            Search incidents
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Title, zone, or summary"
            />
          </label>
          <label className="alerts-field">
            Status
            <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
              <option value="">All statuses</option>
              <option value="open">Open</option>
              <option value="acknowledged">Acknowledged</option>
              <option value="investigating">Investigating</option>
              <option value="resolved">Resolved</option>
              <option value="dismissed">Dismissed</option>
            </select>
          </label>
          <label className="alerts-field">
            Severity
            <select value={severityFilter} onChange={(e) => setSeverityFilter(e.target.value)}>
              <option value="">All severities</option>
              <option value="critical">Critical</option>
              <option value="warning">Warning</option>
              <option value="info">Info</option>
            </select>
          </label>
          <label className="alerts-field">
            Evidence class
            <select
              value={classificationFilter}
              onChange={(e) => setClassificationFilter(e.target.value)}
            >
              <option value="">All evidence classes</option>
              <option value="validated_measurement_rule">Validated rule</option>
              <option value="experimental_indicator">Experimental indicator</option>
              <option value="correlated_temporal_evidence">Correlated evidence</option>
              <option value="operator_confirmed_incident">Operator confirmed</option>
            </select>
          </label>
          <label className="alerts-field">
            Camera
            <select value={cameraFilter} onChange={(e) => setCameraFilter(e.target.value)}>
              <option value="">All cameras</option>
              {cameras.map((cam) => (
                <option key={cam.id} value={cam.id}>
                  {cam.display_name}
                </option>
              ))}
            </select>
          </label>
          <label className="alerts-field">
            Venue
            <select value={venueFilter} onChange={(e) => setVenueFilter(e.target.value)}>
              <option value="">All venues</option>
              {venues.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.name}
                </option>
              ))}
            </select>
          </label>
          <label className="alerts-field">
            Sort order
            <select
              value={sort}
              onChange={(e) =>
                setSort(e.target.value as 'newest' | 'oldest' | 'severity' | 'occurrences')
              }
            >
              <option value="newest">Newest first</option>
              <option value="severity">Highest severity</option>
              <option value="occurrences">Most occurrences</option>
              <option value="oldest">Oldest first</option>
            </select>
          </label>
        </div>
      </section>

      {error && (
        <p className="field-error" role="alert">
          {error}
        </p>
      )}
      {actionMsg && (
        <p className="status-banner" role="status">
          {actionMsg}
        </p>
      )}

      <div className="alerts-split">
        <section className="panel" aria-label="Incident queue">
          {loading ? (
            <div className="empty-state">Loading authorized incidents…</div>
          ) : items.length === 0 ? (
            <div className="empty-state">
              No incidents match the active filters. Confirmed rules and operational zone alerts
              appear here when fresh, supported conditions persist.
            </div>
          ) : (
            <div className="alerts-list">
              {items.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={`alerts-row ${selectedId === item.id ? 'is-selected' : ''}`}
                  onClick={() => setSelectedId(item.id)}
                >
                  <div className="alerts-row-head">
                    <h3 className="alerts-row-title">{item.title}</h3>
                    <div className="alerts-badges">
                      <span className={`alerts-badge sev-${item.severity}`}>{item.severity}</span>
                      <span className="alerts-badge">{STATUS_LABELS[item.status]}</span>
                      {item.occurrence_count > 1 && (
                        <span className="alerts-badge">×{item.occurrence_count}</span>
                      )}
                    </div>
                  </div>
                  <p className="alerts-row-summary">{item.summary || 'No additional summary.'}</p>
                  <div className="alerts-badges">
                    <span className={`alerts-badge cls-${item.evidence_classification}`}>
                      {CLASSIFICATION_LABELS[item.evidence_classification]}
                    </span>
                    {item.camera_name && (
                      <span className="alerts-badge">{item.camera_name}</span>
                    )}
                    {item.venue_name && <span className="alerts-badge">{item.venue_name}</span>}
                    {item.assigned_to && (
                      <span className="alerts-badge">Assignee: {item.assigned_to}</span>
                    )}
                    <span style={{ fontSize: '0.72rem', color: 'var(--muted)' }}>
                      {formatUnixTime(item.created_at)}
                    </span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </section>

        <aside className="alerts-drawer" aria-label="Incident investigation workspace">
          {!selectedId || (!detail && !detailLoading) ? (
            <div className="empty-state">Select an incident from the inbox to inspect evidence.</div>
          ) : detailLoading || !detail ? (
            <div className="empty-state">Loading incident evidence &amp; audit trail…</div>
          ) : (
            <>
              <div className="alerts-row-head">
                <div>
                  <h3 style={{ margin: '0 0 4px' }}>{detail.title}</h3>
                  <div className="alerts-badges">
                    <span className={`alerts-badge sev-${detail.severity}`}>{detail.severity}</span>
                    <span className="alerts-badge">{STATUS_LABELS[detail.status]}</span>
                    <span className={`alerts-badge cls-${detail.evidence_classification}`}>
                      {CLASSIFICATION_LABELS[detail.evidence_classification]}
                    </span>
                  </div>
                </div>
              </div>

              {detail.experimental_notice && (
                <div className="alerts-disclosure" role="note">
                  {detail.experimental_notice}
                </div>
              )}

              <p className="alerts-row-summary">{detail.summary}</p>

              <div className="alerts-kv-grid">
                <div className="alerts-kv">
                  <small>Camera / Context</small>
                  <strong>{detail.camera_name ?? detail.camera_id ?? 'Site / Unbound'}</strong>
                </div>
                <div className="alerts-kv">
                  <small>Zone &amp; Geometry</small>
                  <strong>
                    {detail.zone_name ?? 'Scene'}
                    {detail.geometry_revision != null ? ` (rev ${detail.geometry_revision})` : ''}
                  </strong>
                </div>
                <div className="alerts-kv">
                  <small>Frame / Stream time</small>
                  <strong>
                    {detail.frame_index ?? '—'} /{' '}
                    {detail.timestamp_s != null ? `${detail.timestamp_s.toFixed(1)}s` : '—'}
                  </strong>
                </div>
                <div className="alerts-kv">
                  <small>First response / Resolve</small>
                  <strong>
                    {formatDuration(detail.first_response_s)} /{' '}
                    {formatDuration(detail.resolution_s)}
                  </strong>
                </div>
              </div>

              <div className="alerts-actions-bar">
                {detail.drilldown.monitoring_url && (
                  <Link className="btn btn-secondary btn-sm" to={detail.drilldown.monitoring_url}>
                    Open monitoring
                  </Link>
                )}
                {detail.drilldown.analytics_url && (
                  <Link className="btn btn-secondary btn-sm" to={detail.drilldown.analytics_url}>
                    Open analytics
                  </Link>
                )}
                {detail.drilldown.report_url && (
                  <Link className="btn btn-secondary btn-sm" to={detail.drilldown.report_url}>
                    Open report
                  </Link>
                )}
                {detail.drilldown.venue_url && (
                  <Link className="btn btn-secondary btn-sm" to={detail.drilldown.venue_url}>
                    Open venue
                  </Link>
                )}
              </div>

              {canWrite ? (
                <>
                  <div className="alerts-actions-bar">
                    {detail.status === 'open' && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={pendingAction}
                        onClick={() => void handleTransition('acknowledged')}
                      >
                        Acknowledge
                      </button>
                    )}
                    {(detail.status === 'open' || detail.status === 'acknowledged') && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={pendingAction}
                        onClick={() => void handleTransition('investigating')}
                      >
                        Start investigation
                      </button>
                    )}
                    {(detail.status === 'resolved' || detail.status === 'dismissed') && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={pendingAction}
                        onClick={() => void handleTransition('open')}
                      >
                        Reopen incident
                      </button>
                    )}
                  </div>

                  {detail.status !== 'resolved' && detail.status !== 'dismissed' && (
                    <div style={{ display: 'grid', gap: '8px' }}>
                      <label className="alerts-field">
                        Resolution / dismissal reason
                        <input
                          type="text"
                          value={resolutionReason}
                          onChange={(e) => setResolutionReason(e.target.value)}
                          placeholder="Required to resolve or dismiss"
                        />
                      </label>
                      <div className="alerts-actions-bar">
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          disabled={pendingAction}
                          onClick={() => void handleTransition('resolved')}
                        >
                          Resolve
                        </button>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={pendingAction}
                          onClick={() => void handleTransition('dismissed')}
                        >
                          Dismiss
                        </button>
                      </div>
                    </div>
                  )}

                  <div className="alerts-filter-grid">
                    <label className="alerts-field">
                      Assign operator username
                      <input
                        type="text"
                        value={assigneeInput}
                        onChange={(e) => setAssigneeInput(e.target.value)}
                        placeholder="Leave blank to unassign"
                      />
                    </label>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={pendingAction}
                      onClick={() => void handleAssign()}
                    >
                      Save assignee
                    </button>
                  </div>

                  <div style={{ display: 'grid', gap: '8px' }}>
                    <label className="alerts-field">
                      Add investigation note
                      <textarea
                        rows={2}
                        value={noteInput}
                        onChange={(e) => setNoteInput(e.target.value)}
                        placeholder="Document field observation or verification outcome"
                      />
                    </label>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={pendingAction || !noteInput.trim()}
                      onClick={() => void handleAddNote()}
                    >
                      Save note
                    </button>
                  </div>
                </>
              ) : (
                <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--muted)' }}>
                  Read-only viewer role: incident transitions, assignments, and edits are restricted
                  to operators and administrators.
                </p>
              )}

              <div>
                <h4 style={{ margin: '0 0 8px' }}>Investigation audit trail</h4>
                {!detail.audit_trail || detail.audit_trail.length === 0 ? (
                  <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--muted)' }}>
                    No audit actions logged yet.
                  </p>
                ) : (
                  <ul className="alerts-audit-list">
                    {detail.audit_trail.map((entry) => (
                      <li key={entry.id} className="alerts-audit-item">
                        <div style={{ display: 'flex', justifyContent: 'space-between', gap: '8px' }}>
                          <strong>
                            {entry.action}
                            {entry.to_status ? ` → ${entry.to_status}` : ''}
                          </strong>
                          <span style={{ color: 'var(--muted)' }}>
                            {entry.actor} · {formatUnixTime(entry.recorded_at)}
                          </span>
                        </div>
                        {entry.note && <div style={{ marginTop: '4px' }}>{entry.note}</div>}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
