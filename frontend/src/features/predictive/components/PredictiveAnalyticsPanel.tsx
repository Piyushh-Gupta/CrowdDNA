import { useEffect, useMemo, useState } from 'react';
import { apiClient, type JobResponse } from '../../../api/client';
import { useAuth } from '../../../providers/AuthProvider';
import { loadCameras } from '../../cameras/api';
import { loadLiveSessions, type LiveSnapshot } from '../../live/api';
import { analyzePredictive, getPredictiveEvaluation, rerunPredictiveEvaluation, type PredictiveAnalyzeQuery } from '../api';
import '../predictive.css';
import type { ForecastModelName, PredictiveAnalysisResponse, PredictiveEvaluationReport } from '../types';

function formatOpt(val: number | null | undefined, digits = 1, suffix = ''): string {
  if (val == null || !Number.isFinite(val)) return '—';
  return `${val.toFixed(digits)}${suffix}`;
}

function validateQueryParameters(
  horizonRaw: string,
  stepRaw: string,
  zRaw: string,
  persistenceRaw: string,
): string | null {
  if (!horizonRaw.trim() || !stepRaw.trim() || !zRaw.trim() || !persistenceRaw.trim()) {
    return 'All numeric forecast and anomaly parameters are required.';
  }
  const horizon = Number(horizonRaw);
  const step = Number(stepRaw);
  const z = Number(zRaw);
  const persistence = Number(persistenceRaw);

  if (!Number.isFinite(horizon) || horizon <= 0 || !Number.isFinite(step) || step <= 0) {
    return 'Forecast horizon and step size must be positive numbers.';
  }
  const ratio = horizon / step;
  const steps = Math.round(ratio);
  if (Math.abs(ratio - steps) > 1e-6) {
    return `Forecast horizon (${horizon}s) must be an exact integer multiple of step size (${step}s).`;
  }
  if (steps < 1 || steps > 12) {
    return `Forecast step count (${steps}) must be between 1 and 12 (choose a larger step size or shorter horizon).`;
  }
  if (!Number.isFinite(z) || z < 1.5 || z > 6.0) {
    return 'Anomaly robust Z threshold must be between 1.5 and 6.0.';
  }
  if (!Number.isFinite(persistence) || persistence < 0 || persistence > 60) {
    return 'Persistence duration must be between 0 and 60 seconds.';
  }
  return null;
}

const evidenceLabels: Record<PredictiveAnalysisResponse['evidence_kind'], string> = {
  job: 'Historical upload observations',
  recording: 'Historical recording observations',
  live: 'Live observations',
  stale: 'Stale observations',
  unavailable: 'Observations unavailable',
};

type AnalysisState = { query: PredictiveAnalyzeQuery; refresh: number } & (
  { response: PredictiveAnalysisResponse; checkedAt: number } | { error: string }
);

export function PredictiveAnalyticsPanel({ initialJobId, initialSessionId }: { initialJobId?: string; initialSessionId?: string } = {}) {
  const { account } = useAuth();
  const canWrite = account?.role === 'admin' || account?.role === 'operator';

  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [sessions, setSessions] = useState<LiveSnapshot[]>([]);
  const [cameras, setCameras] = useState<Array<{ id: string; display_name: string }>>([]);

  const [sourceRef, setSourceRef] = useState('');
  const [horizonS, setHorizonS] = useState('15');
  const [stepS, setStepS] = useState('5');
  const [modelName, setModelName] = useState<ForecastModelName>('last_value_persistence');
  const [zThreshold, setZThreshold] = useState('2.8');
  const [persistenceS, setPersistenceS] = useState('1.5');
  const [zoneId, setZoneId] = useState('');
  const [refresh, setRefresh] = useState(0);

  const [analysisState, setAnalysisState] = useState<AnalysisState | null>(null);
  const [evaluation, setEvaluation] = useState<PredictiveEvaluationReport | null>(null);
  const [evalBusy, setEvalBusy] = useState(false);
  const [evaluationError, setEvaluationError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      apiClient.listJobs(controller.signal).catch(() => []),
      loadLiveSessions(controller.signal).catch(() => []),
      loadCameras({}, controller.signal).catch(() => ({ cameras: [] })),
    ]).then(([jobList, sessList, camRes]) => {
      if (controller.signal.aborted) return;
      const doneJobs = Array.isArray(jobList)
        ? jobList.filter((j) => j.status === 'completed')
        : [];
      const recs = Array.isArray(sessList) ? sessList : [];
      const cams = Array.isArray(camRes?.cameras)
        ? camRes.cameras.map((c) => ({ id: c.id, display_name: c.display_name }))
        : [];
      setJobs(doneJobs);
      setSessions(recs);
      setCameras(cams);
      if (initialJobId && doneJobs.some(job => job.job_id === initialJobId)) setSourceRef(`job:${initialJobId}`);
      else if (initialSessionId && recs.some(session => session.id === initialSessionId)) setSourceRef(`session:${initialSessionId}`);
      else if (initialJobId || initialSessionId) setSourceRef('');
      else if (doneJobs.length > 0) setSourceRef(`job:${doneJobs[0].job_id}`);
      else if (recs.length > 0) setSourceRef(`session:${recs[0].id}`);
      else if (cams.length > 0) setSourceRef(`camera:${cams[0].id}`);
    });
    return () => controller.abort();
  }, [initialJobId, initialSessionId]);

  useEffect(() => {
    const controller = new AbortController();
    void getPredictiveEvaluation(controller.signal).then((report) => {
      if (!controller.signal.aborted) setEvaluation(report);
    }).catch((error: unknown) => {
      if (!controller.signal.aborted) {
        setEvaluationError(error instanceof Error ? error.message : 'Benchmark unavailable.');
      }
    });
    return () => controller.abort();
  }, []);

  const validationError = useMemo(
    () => validateQueryParameters(horizonS, stepS, zThreshold, persistenceS),
    [horizonS, stepS, zThreshold, persistenceS],
  );

  const query = useMemo<PredictiveAnalyzeQuery | null>(() => {
    if (validationError) return null;
    const [kind, id] = sourceRef.split(':');
    if (!id) return null;
    return {
      job_id: kind === 'job' ? id : undefined,
      session_id: kind === 'session' ? id : undefined,
      camera_id: kind === 'camera' ? id : undefined,
      zone_id: zoneId.trim() || undefined,
      horizon_s: Number(horizonS),
      step_s: Number(stepS),
      model_name: modelName,
      z_threshold: Number(zThreshold),
      persistence_s: Number(persistenceS),
    };
  }, [sourceRef, horizonS, stepS, modelName, zThreshold, persistenceS, zoneId, validationError]);

  useEffect(() => {
    if (!query) return;
    const controller = new AbortController();
    void analyzePredictive(query, controller.signal).then((response) => {
      if (!controller.signal.aborted) setAnalysisState({ query, refresh, response, checkedAt: Date.now() });
    }).catch((error: unknown) => {
      if (!controller.signal.aborted) {
        setAnalysisState({ query, refresh, error: error instanceof Error ? error.message : 'Unable to compute predictive analysis.' });
      }
    });
    return () => controller.abort();
  }, [query, refresh]);

  const current = analysisState?.query === query && analysisState.refresh === refresh ? analysisState : null;
  const analysis = current && 'response' in current ? current.response : null;
  const error = current && 'error' in current ? current.error : '';
  const loading = Boolean(query && !current);
  const withholdForecast = analysis?.evidence_kind === 'stale' || analysis?.evidence_kind === 'unavailable';

  const chartSvg = useMemo(() => {
    if (!analysis || analysis.history.length === 0) return null;
    const hist = analysis.history.slice(-80);
    const pred = withholdForecast ? [] : analysis.forecast.points;
    const w = 780;
    const h = 250;
    const padX = 48;
    const padY = 24;
    const innerW = w - padX * 2;
    const innerH = h - padY * 2;

    const minT = hist[0].timestamp_s;
    const maxHistT = hist[hist.length - 1].timestamp_s;
    const maxPredT = pred.length > 0 ? pred[pred.length - 1].target_timestamp_s : maxHistT;
    const maxT = Math.max(minT + 1.0, maxPredT);

    let maxVal = 1.0;
    for (const pt of hist) maxVal = Math.max(maxVal, pt.occupancy);
    for (const fp of pred) maxVal = Math.max(maxVal, fp.upper_95, fp.upper_80, fp.predicted_occupancy);

    const xOf = (t: number) => padX + ((t - minT) / (maxT - minT)) * innerW;
    const yOf = (v: number) => padY + innerH - (v / maxVal) * innerH;

    const originX = xOf(maxHistT);
    const histPath = hist.map((p, index) => {
      const command = !index || p.gap_before ? 'M' : 'L';
      return `${command}${xOf(p.timestamp_s).toFixed(1)},${yOf(p.occupancy).toFixed(1)}`;
    }).join(' ');

    const originPt = `${originX.toFixed(1)},${yOf(hist[hist.length - 1].occupancy).toFixed(1)}`;
    const predLine =
      pred.length > 0
        ? [originPt, ...pred.map((p) => `${xOf(p.target_timestamp_s).toFixed(1)},${yOf(p.predicted_occupancy).toFixed(1)}`)].join(' ')
        : '';
    const persistenceLine =
      pred.length > 0
        ? [originPt, ...pred.map((p) => `${xOf(p.target_timestamp_s).toFixed(1)},${yOf(p.persistence_baseline).toFixed(1)}`)].join(' ')
        : '';

    let band95 = '';
    let band80 = '';
    if (pred.length > 0) {
      const upper95 = [originPt, ...pred.map((p) => `${xOf(p.target_timestamp_s).toFixed(1)},${yOf(p.upper_95).toFixed(1)}`)];
      const lower95 = [...pred].reverse().map((p) => `${xOf(p.target_timestamp_s).toFixed(1)},${yOf(p.lower_95).toFixed(1)}`);
      band95 = [...upper95, ...lower95].join(' ');

      const upper80 = [originPt, ...pred.map((p) => `${xOf(p.target_timestamp_s).toFixed(1)},${yOf(p.upper_80).toFixed(1)}`)];
      const lower80 = [...pred].reverse().map((p) => `${xOf(p.target_timestamp_s).toFixed(1)},${yOf(p.lower_80).toFixed(1)}`);
      band80 = [...upper80, ...lower80].join(' ');
    }

    return {
      w,
      h,
      padX,
      padY,
      innerW,
      innerH,
      originX,
      maxHistT,
      maxT,
      minT,
      maxVal,
      histPath,
      predLine,
      persistenceLine,
      band95,
      band80,
      hist,
      xOf,
      yOf,
    };
  }, [analysis, withholdForecast]);

  return (
    <div className="pred-shell" data-testid="predictive-analytics-panel">
      <div className="pred-banner" role="note">
        <strong>Scientific &amp; Epistemic Notice:</strong>{' '}
        {analysis?.experimental_notice ??
          'EXPERIMENTAL PREDICTIVE ANALYTICS — Short-horizon statistical extrapolations and anomaly indicators reflect recent observed trends only. They are NOT confirmed future incidents, causal models, or certified crowd-safety recommendations.'}
      </div>

      <section className="panel" aria-label="Predictive source & horizon controls">
        <div className="pred-toolbar">
          <label className="pred-field">
            Observation artifact
            <select value={sourceRef} onChange={(e) => { setSourceRef(e.target.value); setZoneId(''); }}>
              <option value="">Select upload, session, or camera</option>
              {jobs.map((j) => (
                <option key={j.job_id} value={`job:${j.job_id}`}>
                  Upload: {j.source_filename || j.job_id.slice(0, 8)}
                </option>
              ))}
              {sessions.map((s) => (
                <option key={s.id} value={`session:${s.id}`}>
                  {s.recording?.exports_ready ? 'Recording' : 'Session'}: {s.source.id} ({s.id.slice(0, 8)})
                </option>
              ))}
              {cameras.map((c) => (
                <option key={c.id} value={`camera:${c.id}`}>
                  Camera: {c.display_name}
                </option>
              ))}
            </select>
          </label>
          <label className="pred-field">
            Forecast horizon
            <select value={horizonS} onChange={(e) => setHorizonS(e.target.value)}>
              <option value="5">+5s horizon</option>
              <option value="10">+10s horizon</option>
              <option value="15">+15s horizon</option>
              <option value="20">+20s horizon</option>
              <option value="25">+25s horizon</option>
              <option value="30">+30s horizon</option>
            </select>
          </label>
          <label className="pred-field">
            Forecast step
            <select value={stepS} onChange={(e) => setStepS(e.target.value)}>
              <option value="1">1s steps</option>
              <option value="2">2s steps</option>
              <option value="5">5s steps</option>
              <option value="10">10s steps</option>
            </select>
          </label>
          <label className="pred-field">
            Forecast model
            <select value={modelName} onChange={(e) => setModelName(e.target.value as ForecastModelName)}>
              <option value="last_value_persistence">Last-value persistence (default)</option>
              <option value="damped_holt_conformal">Damped Holt (experimental)</option>
            </select>
          </label>
          <label className="pred-field">
            Anomaly robust Z threshold
            <input
              type="number"
              min="1.5"
              max="6"
              step="0.1"
              value={zThreshold}
              onChange={(e) => setZThreshold(e.target.value)}
            />
          </label>
          <label className="pred-field">
            Persistence (s)
            <input
              type="number"
              min="0"
              max="60"
              step="0.5"
              value={persistenceS}
              onChange={(e) => setPersistenceS(e.target.value)}
            />
          </label>
          <label className="pred-field">
            Zone scope (optional)
            <input
              type="text"
              value={zoneId}
              onChange={(e) => setZoneId(e.target.value)}
              placeholder="Scene-wide if empty"
            />
          </label>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={!query || loading}
            onClick={() => setRefresh((value) => value + 1)}
          >
            Refresh observations
          </button>
        </div>
      </section>

      {(validationError || error) && (
        <p className="field-error" role="alert">
          {validationError ?? error}
        </p>
      )}

      {modelName === 'damped_holt_conformal' && (
        <p className="caption" style={{ margin: 0 }}>
          Experimental model selected: damped Holt showed higher pooled chronological holdout error than last-value persistence in MOT20/PETS2009 benchmarks.
        </p>
      )}

      {!sourceRef ? (
        <section className="panel empty-state">
          Run an offline analysis or record a live session to explore short-horizon trend
          extrapolation and baseline anomaly detection.
        </section>
      ) : loading && !analysis ? (
        <section className="panel empty-state">Computing causal temporal features…</section>
      ) : (
        analysis && (
          <>
            <section className="panel" aria-label="Observation provenance">
              <div className="panel-heading">
                <div>
                  <h3>{evidenceLabels[analysis.evidence_kind]}</h3>
                  {current && 'checkedAt' in current && (
                    <p className="caption">Checked at {new Date(current.checkedAt).toLocaleTimeString()}</p>
                  )}
                </div>
                <div className="alerts-badges">
                  <span className="alerts-badge">
                    {analysis.forecast.model_name === 'last_value_persistence'
                      ? 'Model: last_value_persistence (default)'
                      : 'Model: damped_holt_conformal (experimental)'}
                  </span>
                  {(analysis.occupancy_basis ?? analysis.forecast.occupancy_basis) && (
                    <span className="alerts-badge">
                      Basis: {analysis.occupancy_basis ?? analysis.forecast.occupancy_basis}
                    </span>
                  )}
                  {(analysis.basis_transition_count ?? analysis.forecast.basis_transition_count ?? 0) > 0 && (
                    <span className="alerts-badge sev-warning">
                      Basis switches: {analysis.basis_transition_count ?? analysis.forecast.basis_transition_count}
                    </span>
                  )}
                </div>
              </div>
              {(analysis.evidence_kind === 'stale' || analysis.evidence_kind === 'unavailable') && (
                <p>{analysis.forecast.unavailable_reason ?? 'Current predictive telemetry is unavailable.'}</p>
              )}
              {analysis.zone_id && <p>Zone {analysis.zone_id}</p>}
              {(analysis.observed_occupancy_bases?.length ?? 0) > 1 && (
                <p className="caption">
                  Observed bases: {analysis.observed_occupancy_bases?.join(' → ')}. Forecast and anomaly baselines reset at each basis switch.
                </p>
              )}
              {analysis.disclosures
                .filter((disclosure) => disclosure !== analysis.experimental_notice)
                .map((disclosure, index) => (
                  <p key={`${index}-${disclosure}`} className="caption" style={{ margin: '4px 0 0' }}>
                    {disclosure}
                  </p>
                ))}
            </section>
            <div className="pred-kpis">
              <div className="pred-kpi">
                <small>Last observed occupancy</small>
                <strong>{formatOpt(analysis.historical_summary.latest_occupancy, 0, ' peds')}</strong>
              </div>
              <div className="pred-kpi">
                <small>Trend slope (dN/dt)</small>
                <strong>{formatOpt(withholdForecast ? null : analysis.forecast.recent_slope_per_s, 2, ' /s')}</strong>
              </div>
              <div className="pred-kpi">
                <small>Contiguous valid points</small>
                <strong>{analysis.contiguous_observations}</strong>
              </div>
              <div className="pred-kpi">
                <small>Detected anomaly episodes</small>
                <strong>{analysis.anomalies.length}</strong>
              </div>
              <div className="pred-kpi">
                <small>Forecast status</small>
                <strong>{withholdForecast ? 'UNAVAILABLE' : analysis.forecast.status}</strong>
              </div>
            </div>

            <section className="panel" aria-label="Historical vs short-horizon forecast chart">
              <div className="panel-heading">
                <div>
                  <h3>Historical Observations vs Short-Horizon Forecast</h3>
                  <p>
                    The shaded area after the forecast origin shows experimental predictions.
                  </p>
                </div>
                <span className="alerts-badge">
                  {analysis.calibrated ? 'Calibrated stream' : 'Image-space proxy'}
                </span>
              </div>

              {analysis.forecast.status === 'INSUFFICIENT_DATA' && (
                <div className="pred-banner" style={{ marginBottom: '12px' }}>
                  <strong>Forecast withheld (INSUFFICIENT_DATA):</strong>{' '}
                  {analysis.forecast.unavailable_reason}
                </div>
              )}

              {chartSvg ? (
                <div className="pred-chart-wrap">
                  <div className="pred-chart-labels">
                    <span>HISTORICAL OBSERVATIONS</span>
                    {chartSvg.predLine && (
                      <span className="pred-forecast-label">
                        EXPERIMENTAL FORECAST (+{analysis.forecast.horizon_s}s)
                      </span>
                    )}
                  </div>
                  <svg
                    viewBox={`0 0 ${chartSvg.w} ${chartSvg.h}`}
                    role="img"
                    aria-label="Observed occupancy timeline separated from dashed short-horizon forecast band"
                    style={{ width: '100%', height: 'auto', minWidth: '520px' }}
                  >
                    <rect
                      x={chartSvg.padX}
                      y={chartSvg.padY}
                      width={Math.max(0, chartSvg.originX - chartSvg.padX)}
                      height={chartSvg.innerH}
                      fill="rgba(101, 92, 246, 0.05)"
                    />
                    <rect
                      x={chartSvg.originX}
                      y={chartSvg.padY}
                      width={Math.max(0, chartSvg.padX + chartSvg.innerW - chartSvg.originX)}
                      height={chartSvg.innerH}
                      fill="rgba(228, 154, 32, 0.07)"
                    />
                    {chartSvg.band95 && (
                      <polygon points={chartSvg.band95} fill="rgba(228, 154, 32, 0.16)" />
                    )}
                    {chartSvg.band80 && (
                      <polygon points={chartSvg.band80} fill="rgba(228, 154, 32, 0.28)" />
                    )}

                    <line
                      x1={chartSvg.originX}
                      y1={chartSvg.padY}
                      x2={chartSvg.originX}
                      y2={chartSvg.padY + chartSvg.innerH}
                      stroke="var(--text)"
                      strokeDasharray="4 4"
                      strokeWidth="1.5"
                    />

                    <path
                      fill="none"
                      stroke="var(--primary)"
                      strokeWidth="2.5"
                      d={chartSvg.histPath}
                    />
                    {chartSvg.persistenceLine && analysis.forecast.model_name !== 'last_value_persistence' && (
                      <polyline
                        fill="none"
                        stroke="var(--muted)"
                        strokeDasharray="3 3"
                        strokeWidth="1.5"
                        points={chartSvg.persistenceLine}
                      />
                    )}
                    {chartSvg.predLine && (
                      <polyline
                        className="pred-line-forecast"
                        fill="none"
                        stroke="var(--amber)"
                        strokeDasharray="6 4"
                        strokeWidth="2.5"
                        points={chartSvg.predLine}
                      />
                    )}

                    {analysis.anomalies.map((anom) => (
                      <circle
                        key={anom.anomaly_id}
                        cx={chartSvg.xOf(anom.peak_timestamp_s)}
                        cy={chartSvg.yOf(
                          anom.metric_name === 'occupancy'
                            ? anom.observed_value
                            : (chartSvg.hist.find((h) => Math.abs(h.timestamp_s - anom.peak_timestamp_s) < 0.6)?.occupancy ?? 0),
                        )}
                        r="5"
                        fill="var(--red)"
                      />
                    ))}
                  </svg>
                  <div className="pred-legend">
                    <span>
                      <span className="pred-legend-dot" style={{ background: 'var(--primary)' }} />
                      Observed occupancy
                    </span>
                    {chartSvg.predLine && (
                      <>
                        <span>
                          <span className="pred-legend-dot" style={{ borderTop: '2px dashed var(--amber)' }} />
                          {analysis.forecast.model_name === 'last_value_persistence'
                            ? 'Last-value persistence forecast'
                            : 'Damped Holt extrapolation (experimental)'}
                        </span>
                        {analysis.forecast.model_name !== 'last_value_persistence' && (
                          <span>
                            <span className="pred-legend-dot" style={{ borderTop: '2px dashed var(--muted)' }} />
                            Persistence baseline
                          </span>
                        )}
                        <span>
                          <span className="pred-legend-dot" style={{ background: 'rgba(228,154,32,0.35)', height: '10px' }} />
                          Nominal 80% / 95% prediction intervals
                        </span>
                      </>
                    )}
                    <span>
                      <span className="pred-legend-dot" style={{ background: 'var(--red)', borderRadius: '50%', height: '8px', width: '8px' }} />
                      Anomaly peak
                    </span>
                  </div>
                </div>
              ) : (
                <div className="empty-state">No valid contiguous observations available in this artifact.</div>
              )}
            </section>

            <section className="panel" aria-label="Explainable temporal anomalies">
              <div className="panel-heading">
                <div>
                  <h3>Detected Temporal Anomalies</h3>
                  <p>
                    Baseline-relative statistical deviations exceeding z &ge; {zThreshold} for at
                    least {persistenceS}s.
                  </p>
                </div>
              </div>
              {withholdForecast || analysis.history.length === 0 ? (
                <div className="empty-state">Anomaly analysis requires available observations.</div>
              ) : analysis.anomalies.length === 0 ? (
                <div className="empty-state">
                  No sustained anomalies detected above baseline thresholds in the observed interval.
                </div>
              ) : (
                <div className="pred-anom-list">
                  {analysis.anomalies.map((anom) => (
                    <article key={anom.anomaly_id} className="pred-anom-card">
                      <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px' }}>
                        <strong>
                          {anom.kind.replace(/_/g, ' ')} ({anom.start_timestamp_s.toFixed(1)}s –{' '}
                          {anom.end_timestamp_s.toFixed(1)}s)
                        </strong>
                        <div className="alerts-badges">
                          <span className={`alerts-badge sev-${anom.severity}`}>{anom.severity}</span>
                          <span className="alerts-badge cls-experimental_indicator">
                            Experimental indicator
                          </span>
                        </div>
                      </div>
                      <p style={{ margin: 0, fontSize: '0.82rem' }}>{anom.explanation}</p>
                      <small style={{ color: 'var(--muted)' }}>
                        Baseline median: {anom.baseline_median} · MAD: {anom.baseline_mad} · z:{' '}
                        {anom.robust_z} · {anom.limitations[0]}
                      </small>
                    </article>
                  ))}
                </div>
              )}
            </section>
          </>
        )
      )}

      {evaluationError && <p className="field-error" role="alert">{evaluationError}</p>}
      {evaluation && (
        <section className="panel" aria-label="Reproducible offline predictive benchmark">
          <div className="panel-heading">
            <div>
              <h3>Offline Forecast Benchmark</h3>
              <p>
                Chronological ground-truth summary. Sources include {evaluation.ground_truth_sources.join(', ')}.
                Interval coverage is the empirical share of holdout observations within each nominal interval.
              </p>
              <p>
                {evaluation.detector_estimate_sources.length
                  ? `Detector-estimate results are listed separately for ${evaluation.detector_estimate_sources.join(', ')}.`
                  : 'Detector-estimate results are unavailable in this report.'}
              </p>
            </div>
            {canWrite && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={evalBusy}
                onClick={() => {
                  setEvalBusy(true);
                  setEvaluationError('');
                  void rerunPredictiveEvaluation()
                    .then((updated) => setEvaluation(updated))
                    .catch((error: unknown) => setEvaluationError(
                      error instanceof Error ? error.message : 'Unable to rerun the benchmark.',
                    ))
                    .finally(() => setEvalBusy(false));
                }}
              >
                {evalBusy ? 'Benchmarking…' : 'Re-run benchmark'}
              </button>
            )}
          </div>
          <div className="table-container">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Samples</th>
                  <th>Mean MAE (ped)</th>
                  <th>Mean RMSE (ped)</th>
                  <th>sMAPE (%)</th>
                  <th>Empirical PI80 coverage</th>
                  <th>Empirical PI95 coverage</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(evaluation.aggregate_by_model).map(([modelName, stats]) => (
                  <tr key={modelName}>
                    <td className="mono-value">
                      {modelName}{' '}
                      {modelName === 'last_value_persistence' && (
                        <span className="alerts-badge">default</span>
                      )}
                      {modelName === 'damped_holt_conformal' && (
                        <span className="alerts-badge">experimental</span>
                      )}
                    </td>
                    <td>{stats.total_samples ?? '—'}</td>
                    <td>{formatOpt(stats.mean_mae, 3)}</td>
                    <td>{formatOpt(stats.mean_rmse, 3)}</td>
                    <td>{formatOpt(stats.mean_smape_pct, 2, '%')}</td>
                    <td>{formatOpt(stats.mean_pi80_coverage_pct, 1, '%')}</td>
                    <td>{formatOpt(stats.mean_pi95_coverage_pct, 1, '%')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {evaluation.results.length > 0 && (
            <details>
              <summary>Results by dataset, horizon, input and split</summary>
              <div className="table-container">
                <table className="data-table" aria-label="Per-dataset forecast metrics">
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th>Input</th>
                      <th>Split</th>
                      <th>Horizon</th>
                      <th>Model</th>
                      <th>Samples</th>
                      <th>MAE (ped)</th>
                      <th>RMSE (ped)</th>
                      <th>sMAPE</th>
                      <th>Empirical PI80 coverage</th>
                      <th>Empirical PI95 coverage</th>
                    </tr>
                  </thead>
                  <tbody>
                    {evaluation.results.map((result) => (
                      <tr key={`${result.sequence_id}:${result.input_kind}:${result.split_kind}:${result.horizon_s}:${result.model_name}`}>
                        <td>{result.sequence_id}</td>
                        <td>{result.input_kind === 'ground_truth_counts' ? 'Ground-truth counts' : 'Detector estimates'}</td>
                        <td>{result.split_kind === 'chronological_holdout' ? 'Chronological holdout' : 'Leave one sequence out'}</td>
                        <td>+{result.horizon_s}s</td>
                        <td className="mono-value">{result.model_name}</td>
                        <td>{result.n_samples}</td>
                        <td>{formatOpt(result.mae, 3)}</td>
                        <td>{formatOpt(result.rmse, 3)}</td>
                        <td>{formatOpt(result.smape_pct, 2, '%')}</td>
                        <td>{formatOpt(result.pi80_coverage_pct, 1, '%')}</td>
                        <td>{formatOpt(result.pi95_coverage_pct, 1, '%')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          )}
          <p className="caption" style={{ marginTop: '10px' }}>
            {evaluation.limitations.join(' ')}
          </p>
        </section>
      )}
    </div>
  );
}
