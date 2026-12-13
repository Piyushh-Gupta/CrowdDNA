import { useEffect, useMemo, useRef, useState } from 'react';
import type { Artifact, Incident } from './operationalArchive';
import type { Shape } from './operations';
import {
  assignShapeGateRole,
  autoAssignOrderedLineGates,
  directionalBalanceLabel,
  fetchPassageReport,
  nearestSeriesIndex,
  passageCsvUrl,
  savePassageGates,
  segmentedLinePaths,
  shapeRoleFor,
  type PassageFilters,
  type PassageGateConfig,
  type PassageGateRole,
  type PassageReport,
  type PassageTrackRecord,
} from './passageAnalytics';

const CHART_W = 640;
const CHART_H = 164;
const PAD_X = 28;
const PAD_Y = 16;
const EMPTY_SERIES: PassageReport['series'] = [];

export function PassageWorkspace({
  artifact,
  shapes,
  revision,
  canEdit,
  currentTime,
  selectedTrackId,
  incidents,
  onSelectTrack,
  onSeek,
  onGatesSaved,
}: {
  artifact: Artifact;
  shapes: readonly Shape[];
  revision?: number | null;
  canEdit: boolean;
  currentTime: number;
  selectedTrackId?: number | null;
  incidents?: readonly Incident[];
  onSelectTrack: (trackId: number | null, epoch?: number) => void;
  onSeek: (seconds: number) => void;
  onGatesSaved?: (gates: PassageGateConfig) => void;
}) {
  const [report, setReport] = useState<PassageReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [filters, setFilters] = useState<PassageFilters>({});
  const [draftGates, setDraftGates] = useState<PassageGateConfig>({
    revision: revision ?? null,
    entry_ids: [],
    midpoint_ids: [],
    exit_ids: [],
  });
  const [savingGates, setSavingGates] = useState(false);
  const [gateStatus, setGateStatus] = useState('');
  const [gateVersion, setGateVersion] = useState(0);
  const abortRef = useRef<AbortController | null>(null);
  const gatesSavedRef = useRef(onGatesSaved);
  gatesSavedRef.current = onGatesSaved;
  const { kind: artifactKind, id: artifactId } = artifact;
  const { zoneId, direction, tripStatus, trackId } = filters;

  useEffect(() => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setLoading(true);
    setError('');
    fetchPassageReport(
      { kind: artifactKind, id: artifactId },
      { zoneId, direction, tripStatus, trackId },
      controller.signal,
    )
      .then(data => {
        if (controller.signal.aborted) return;
        setReport(data);
        setDraftGates(data.gates);
        gatesSavedRef.current?.(data.gates);
      })
      .catch(cause => {
        if (controller.signal.aborted) return;
        setError(cause instanceof Error ? cause.message : 'Passage analytics could not be loaded.');
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [artifactKind, artifactId, revision, gateVersion, zoneId, direction, tripStatus, trackId]);

  const series = report?.series ?? EMPTY_SERIES;
  const maxOccupancy = useMemo(
    () => Math.max(1, ...series.map(pt => (pt.valid && pt.occupancy !== null ? pt.occupancy : 0))),
    [series],
  );
  const maxPassage = useMemo(
    () => Math.max(1, ...series.map(pt => pt.midpoint_passages)),
    [series],
  );
  const maxFlow = useMemo(
    () => Math.max(1, ...series.map(pt => Math.max(pt.a_to_b, pt.b_to_a))),
    [series],
  );

  const occupancyChart = useMemo(
    () => segmentedLinePaths(series, CHART_W, CHART_H, PAD_X, PAD_Y, maxOccupancy, pt => pt.occupancy),
    [series, maxOccupancy],
  );

  const activeIndex = useMemo(() => nearestSeriesIndex(series, currentTime), [series, currentTime]);
  const activePoint = activeIndex >= 0 ? series[activeIndex] : undefined;
  const playheadX = activeIndex >= 0 ? occupancyChart.xScale(activeIndex) : null;

  const selectedTrackRecord: PassageTrackRecord | undefined = useMemo(() => {
    if (selectedTrackId == null || !report) return undefined;
    return report.tracks.find(row => row.track_id === selectedTrackId);
  }, [report, selectedTrackId]);

  const dirtyGates = Boolean(
    report && (
      JSON.stringify(draftGates.entry_ids) !== JSON.stringify(report.gates.entry_ids) ||
      JSON.stringify(draftGates.midpoint_ids) !== JSON.stringify(report.gates.midpoint_ids) ||
      JSON.stringify(draftGates.exit_ids) !== JSON.stringify(report.gates.exit_ids)
    ),
  );

  async function persistGates(next?: { entry_ids: string[]; midpoint_ids: string[]; exit_ids: string[] }) {
    if (!revision) return;
    const payload = next ?? {
      entry_ids: draftGates.entry_ids,
      midpoint_ids: draftGates.midpoint_ids,
      exit_ids: draftGates.exit_ids,
    };
    setSavingGates(true);
    setGateStatus('');
    try {
      const saved = await savePassageGates(artifact, { expected_revision: revision, ...payload });
      setDraftGates(saved);
      onGatesSaved?.(saved);
      setGateStatus(`Gate roles saved for revision ${saved.revision}.`);
      setGateVersion(v => v + 1);
    } catch (cause) {
      setGateStatus(cause instanceof Error ? cause.message : 'Unable to save gate roles.');
    } finally {
      setSavingGates(false);
    }
  }

  function handleChartClick(clientX: number, target: SVGSVGElement) {
    if (!series.length) return;
    const rect = target.getBoundingClientRect();
    const rel = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const idx = Math.round(rel * (series.length - 1));
    const pt = series[idx];
    if (!pt) return;
    onSeek(pt.media_us != null ? pt.media_us / 1e6 : pt.seconds);
  }

  const summary = report?.summary;
  const lineShapes = shapes.filter(shape => shape.kind === 'line');
  const exportHref = passageCsvUrl(artifact, filters);

  return (
    <section className="m98d-workspace" aria-label="Spatial passage intelligence">
      <div className="m98d-header">
        <div>
          <h3>Spatial &amp; Passage Intelligence</h3>
          <p className="m98d-sub">
            Derived strictly from analyzed observations{summary ? ` · Clock: ${summary.clock}` : ''}{summary?.revision ? ` · Geometry rev ${summary.revision}` : ''}
            {summary ? ` · Coverage ${summary.valid_coverage_pct}%` : ''}
          </p>
        </div>
        <div className="m98d-actions">
          {summary?.peak_occupancy_time_s != null && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onSeek(
                summary.peak_occupancy_media_us != null ? summary.peak_occupancy_media_us / 1e6 : summary.peak_occupancy_time_s!,
              )}
            >
              Peak occupancy ({summary.peak_occupancy} @ {summary.peak_occupancy_time_s.toFixed(1)}s)
            </button>
          )}
          {summary?.peak_passage_time_s != null && summary.total_midpoint_passages > 0 && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onSeek(
                summary.peak_passage_media_us != null ? summary.peak_passage_media_us / 1e6 : summary.peak_passage_time_s!,
              )}
            >
              Peak passage ({summary.peak_passage_time_s.toFixed(1)}s)
            </button>
          )}
          <a
            className="btn btn-primary btn-sm"
            href={exportHref}
            download={`crowddna-${artifact.kind}-${artifact.id}-passage.csv`}
          >
            Export Passage CSV
          </a>
        </div>
      </div>

      {error && <div className="callout callout-warning" role="alert">{error}</div>}

      <div className="metric-grid m98d-kpis">
        <div className="metric-card">
          <div className="m98d-kpi-copy">
            <small>Observed Occupancy</small>
            <strong>{summary ? `${summary.mean_occupancy.toFixed(1)} avg · ${summary.peak_occupancy} peak` : '—'}</strong>
            <em>{summary?.peak_occupancy_time_s != null ? `Peak at ${summary.peak_occupancy_time_s.toFixed(2)} s` : 'No valid observations'}</em>
          </div>
        </div>
        <div className="metric-card">
          <div className="m98d-kpi-copy">
            <small>Midpoint Passages</small>
            <strong>{summary ? summary.total_midpoint_passages : '—'}</strong>
            <em>{summary ? `A → B ${summary.forward_passages} · B → A ${summary.reverse_passages}` : 'Configure lines to count crossings'}</em>
          </div>
        </div>
        <div className="metric-card">
          <div className="m98d-kpi-copy">
            <small>Passage Rate</small>
            <strong>{summary?.passage_rate_per_min != null ? `${summary.passage_rate_per_min.toFixed(1)} / min` : '—'}</strong>
            <em>{summary ? `Over ${summary.observed_duration_s.toFixed(1)} s valid span` : 'Awaiting timeline'}</em>
          </div>
        </div>
        <div className="metric-card">
          <div className="m98d-kpi-copy">
            <small>Complete Trips</small>
            <strong>{summary ? `${summary.complete_trips} complete · ${summary.partial_trips} partial` : '—'}</strong>
            <em>{summary ? directionalBalanceLabel(summary.directional_balance) : 'Contiguous epochs only'}</em>
          </div>
        </div>
      </div>

      {summary && (summary.gate_mode !== 'configured' || summary.configured_roles.length < 2) && (
        <p className="m98d-notice" role="status">
          Complete trips require ≥ 2 sequential configured gate roles (e.g. Entry and Exit) without gaps or epoch resets. Unseen journeys are never inferred.
        </p>
      )}

      {/* Configurable Gate Roles & Zone Summary */}
      <div className="m98d-grid">
        <div className="surface-panel m98d-card">
          <div className="m98d-card-head">
            <div>
              <h4>Entry / Midpoint / Exit Gates</h4>
              <p>Assign passage roles to active revision lines or zones.</p>
            </div>
            {canEdit && revision && lineShapes.length >= 2 && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={savingGates}
                onClick={() => {
                  const preset = autoAssignOrderedLineGates(shapes);
                  setDraftGates({ revision, ...preset });
                  void persistGates(preset);
                }}
              >
                Auto-assign lines
              </button>
            )}
          </div>
          {!shapes.length ? (
            <p className="empty-state">Draw counting lines or zones in Geometry above to enable gate roles and trip tracking.</p>
          ) : (
            <div className="m98d-gates-list">
              {shapes.map(shape => {
                const role = shapeRoleFor(shape.id, draftGates);
                return (
                  <div className="m98d-gate-row" key={shape.id}>
                    <div>
                      <strong>{shape.name}</strong>
                      <small>{shape.kind === 'line' ? 'Counting line' : `Zone${shape.restricted ? ' · Restricted' : ''}`}</small>
                    </div>
                    <select
                      aria-label={`Gate role for ${shape.name}`}
                      value={role}
                      disabled={!canEdit || !revision || savingGates}
                      onChange={event => {
                        const nextRole = event.target.value as PassageGateRole | '';
                        const updated = assignShapeGateRole(draftGates, shape.id, nextRole);
                        setDraftGates({ revision: revision ?? null, ...updated });
                      }}
                    >
                      <option value="">Unassigned</option>
                      <option value="entry">Entry gate</option>
                      <option value="midpoint">Midpoint gate</option>
                      <option value="exit">Exit gate</option>
                    </select>
                  </div>
                );
              })}
              {canEdit && revision && (
                <div className="m98d-gate-actions">
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={!dirtyGates || savingGates}
                    onClick={() => void persistGates()}
                  >
                    {savingGates ? 'Saving gates…' : 'Save gate roles'}
                  </button>
                  {gateStatus && <span className="m98d-status" role="status">{gateStatus}</span>}
                </div>
              )}
            </div>
          )}
        </div>

        <div className="surface-panel m98d-card">
          <div className="m98d-card-head">
            <div>
              <h4>Zone &amp; Line Measurements</h4>
              <p>Authoritative server totals for active geometry revision.</p>
            </div>
          </div>
          {!report?.zones.length && !report?.lines.length ? (
            <p className="empty-state">No zones or lines configured for this revision.</p>
          ) : (
            <div className="m98d-shape-metrics">
              {report?.zones.map(zone => (
                <div className="m98d-shape-chip" key={zone.id}>
                  <strong>{zone.name}{zone.role ? ` (${zone.role})` : ''}</strong>
                  <span>Peak {zone.peak_occupancy} · {zone.entries} entries / {zone.exits} exits · {zone.person_seconds.toFixed(1)} person-s</span>
                </div>
              ))}
              {report?.lines.map(line => (
                <div className="m98d-shape-chip" key={line.id}>
                  <strong>{line.name}{line.role ? ` (${line.role})` : ''}</strong>
                  <span>{line.total} total · A → B {line.forward} · B → A {line.reverse}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Synchronized Charts */}
      <div className="m98d-grid">
        <div className="surface-panel m98d-card">
          <div className="m98d-card-head">
            <div>
              <h4>Occupancy &amp; Midpoint Passages</h4>
              <p>
                {activePoint
                  ? `At ${activePoint.seconds.toFixed(2)}s: ${activePoint.valid ? `${activePoint.occupancy} people · ${activePoint.midpoint_passages} crossings` : 'Invalid / unavailable observation'}`
                  : 'Click timeline to seek footage & 3D scene'}
              </p>
            </div>
          </div>
          {!series.length ? (
            <p className="empty-state">{loading ? 'Evaluating observations…' : 'No timeline observations available.'}</p>
          ) : (
            <svg
              className="m98d-chart"
              viewBox={`0 0 ${CHART_W} ${CHART_H}`}
              role="img"
              aria-label="Synchronized occupancy and midpoint passage chart"
              onClick={event => handleChartClick(event.clientX, event.currentTarget)}
            >
              {occupancyChart.gapIntervals.map((gap, i) => (
                <rect
                  key={i}
                  x={Math.min(gap.startX, gap.endX)}
                  y={PAD_Y}
                  width={Math.max(3, Math.abs(gap.endX - gap.startX))}
                  height={CHART_H - PAD_Y * 2}
                  className="m98d-chart-gap"
                />
              ))}
              {series.map((pt, idx) => {
                if (pt.midpoint_passages <= 0) return null;
                const x = occupancyChart.xScale(idx);
                const barH = (pt.midpoint_passages / maxPassage) * (CHART_H - PAD_Y * 2) * 0.65;
                return (
                  <rect
                    key={idx}
                    x={x - 2}
                    y={CHART_H - PAD_Y - barH}
                    width={4}
                    height={barH}
                    className="m98d-chart-bar"
                  />
                );
              })}
              {occupancyChart.paths.map((d, i) => (
                <path key={i} d={d} fill="none" className="m98d-chart-line" />
              ))}
              {playheadX !== null && (
                <line x1={playheadX} y1={PAD_Y} x2={playheadX} y2={CHART_H - PAD_Y} className="m98d-chart-playhead" />
              )}
            </svg>
          )}
          <div className="m98d-chart-legend">
            <span><i className="m98d-swatch line" /> Occupancy</span>
            <span><i className="m98d-swatch bar" /> Midpoint crossings</span>
            <span><i className="m98d-swatch gap" /> Unobserved / gap break</span>
          </div>
        </div>

        <div className="surface-panel m98d-card">
          <div className="m98d-card-head">
            <div>
              <h4>Directional Flow (A → B vs B → A)</h4>
              <p>{summary ? directionalBalanceLabel(summary.directional_balance) : 'Click timeline to jump to crossing events'}</p>
            </div>
          </div>
          {!series.length ? (
            <p className="empty-state">{loading ? 'Loading directional series…' : 'No flow observations.'}</p>
          ) : (
            <svg
              className="m98d-chart"
              viewBox={`0 0 ${CHART_W} ${CHART_H}`}
              role="img"
              aria-label="Synchronized directional flow chart"
              onClick={event => handleChartClick(event.clientX, event.currentTarget)}
            >
              <line x1={PAD_X} y1={CHART_H / 2} x2={CHART_W - PAD_X} y2={CHART_H / 2} className="m98d-chart-zero" />
              {series.map((pt, idx) => {
                const x = occupancyChart.xScale(idx);
                const halfH = (CHART_H - PAD_Y * 2) / 2;
                const up = pt.a_to_b > 0 ? (pt.a_to_b / maxFlow) * halfH : 0;
                const down = pt.b_to_a > 0 ? (pt.b_to_a / maxFlow) * halfH : 0;
                return (
                  <g key={idx}>
                    {up > 0 && <rect x={x - 2} y={CHART_H / 2 - up} width={4} height={up} className="m98d-chart-fwd" />}
                    {down > 0 && <rect x={x - 2} y={CHART_H / 2} width={4} height={down} className="m98d-chart-rev" />}
                  </g>
                );
              })}
              {playheadX !== null && (
                <line x1={playheadX} y1={PAD_Y} x2={playheadX} y2={CHART_H - PAD_Y} className="m98d-chart-playhead" />
              )}
            </svg>
          )}
          <div className="m98d-chart-legend">
            <span><i className="m98d-swatch fwd" /> A → B ({summary?.forward_passages ?? 0})</span>
            <span><i className="m98d-swatch rev" /> B → A ({summary?.reverse_passages ?? 0})</span>
            {Boolean(incidents?.length) && <span>{incidents?.length} operational incidents</span>}
          </div>
        </div>
      </div>

      {/* Track Inspector & Filtering */}
      <div className="surface-panel m98d-card">
        <div className="m98d-card-head">
          <div>
            <h4>Track Journeys &amp; Passage Explorer</h4>
            <p>Click a row to select that identity across footage and 3D scene.</p>
          </div>
          <div className="m98d-filters" aria-label="Filter passage tracks">
            <select
              aria-label="Filter by trip status"
              value={filters.tripStatus ?? ''}
              onChange={event => setFilters(prev => ({ ...prev, tripStatus: event.target.value as PassageFilters['tripStatus'] }))}
            >
              <option value="">All trips</option>
              <option value="complete">Complete only</option>
              <option value="partial">Partial only</option>
            </select>
            <select
              aria-label="Filter by direction"
              value={filters.direction ?? ''}
              onChange={event => setFilters(prev => ({ ...prev, direction: event.target.value as PassageFilters['direction'] }))}
            >
              <option value="">All directions</option>
              <option value="A → B">A → B</option>
              <option value="B → A">B → A</option>
              <option value="mixed">Mixed</option>
              <option value="none">No crossing</option>
            </select>
            <select
              aria-label="Filter by zone"
              value={filters.zoneId ?? ''}
              onChange={event => setFilters(prev => ({ ...prev, zoneId: event.target.value }))}
            >
              <option value="">All zones</option>
              {report?.zones.map(zone => (
                <option key={zone.id} value={zone.id}>{zone.name}</option>
              ))}
            </select>
            <input
              aria-label="Filter track ID"
              type="search"
              placeholder="Track #"
              value={filters.trackId ?? ''}
              onChange={event => setFilters(prev => ({ ...prev, trackId: event.target.value }))}
            />
          </div>
        </div>

        {selectedTrackRecord && (
          <div className="m98d-track-detail" data-testid="selected-track-passage-detail">
            <div>
              <strong>Inspecting Track #{selectedTrackRecord.track_id} (Epoch {selectedTrackRecord.epoch})</strong>
              <span className={`m98d-pill ${selectedTrackRecord.trip_status}`}>{selectedTrackRecord.trip_status}</span>
              <span> · Direction: {selectedTrackRecord.direction}</span>
              <span> · Window: {selectedTrackRecord.first_time_s.toFixed(2)}s – {selectedTrackRecord.last_time_s.toFixed(2)}s ({selectedTrackRecord.duration_s.toFixed(2)}s)</span>
              {selectedTrackRecord.gates_crossed.length > 0 && (
                <span> · Gates: {selectedTrackRecord.gates_crossed.join(' → ')}</span>
              )}
              {selectedTrackRecord.zones_visited.length > 0 && (
                <span> · Zones: {selectedTrackRecord.zones_visited.join(', ')}</span>
              )}
              {selectedTrackRecord.gap_interrupted && (
                <span className="m98d-pill gap">Gap / epoch break</span>
              )}
            </div>
            <div className="m98d-detail-actions">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => onSeek(
                  selectedTrackRecord.first_media_us != null
                    ? selectedTrackRecord.first_media_us / 1e6
                    : selectedTrackRecord.first_time_s,
                )}
              >
                Seek to start
              </button>
              <button type="button" className="btn btn-secondary btn-sm" onClick={() => onSelectTrack(null)}>
                Clear selection
              </button>
            </div>
          </div>
        )}

        {!report?.tracks.length ? (
          <p className="empty-state">{loading ? 'Loading track passages…' : 'No tracks match the active filters.'}</p>
        ) : (
          <div className="m98d-table-wrap">
            <table className="m98d-table">
              <thead>
                <tr>
                  <th>Track</th>
                  <th>Trip</th>
                  <th>Direction</th>
                  <th>Entry</th>
                  <th>Midpoint</th>
                  <th>Exit</th>
                  <th>Duration</th>
                  <th>Zones</th>
                </tr>
              </thead>
              <tbody>
                {report.tracks.slice(0, 120).map(row => {
                  const active = row.track_id === selectedTrackId;
                  return (
                    <tr
                      key={`${row.epoch}-${row.track_id}-${row.segment_index}`}
                      className={active ? 'is-selected' : undefined}
                      onClick={() => onSelectTrack(row.track_id, row.epoch)}
                    >
                      <td>
                        <strong>#{row.track_id}</strong>
                        {row.segment_index > 0 && <small> seg {row.segment_index + 1}</small>}
                        {row.gap_interrupted && <span className="m98d-pill gap">gap</span>}
                      </td>
                      <td><span className={`m98d-pill ${row.trip_status}`}>{row.trip_status}</span></td>
                      <td>{row.direction}</td>
                      <td>{row.entry_time_s != null ? `${row.entry_time_s.toFixed(2)}s` : '—'}</td>
                      <td>{row.midpoint_time_s != null ? `${row.midpoint_time_s.toFixed(2)}s` : '—'}</td>
                      <td>{row.exit_time_s != null ? `${row.exit_time_s.toFixed(2)}s` : '—'}</td>
                      <td>{row.duration_s.toFixed(2)}s ({row.observed_samples})</td>
                      <td>{row.zones_visited.join(', ') || '—'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            {report.tracks.length > 120 && (
              <p className="m98d-table-note">Showing 120 of {report.tracks.length} matching track segments. Export CSV for complete records.</p>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
