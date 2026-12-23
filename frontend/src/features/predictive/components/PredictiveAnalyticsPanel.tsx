import { useCallback, useEffect, useMemo, useState } from 'react';
import { apiClient, type JobResponse } from '../../../api/client';
import { useAuth } from '../../../providers/AuthProvider';
import { loadCameras } from '../../cameras/api';
import { loadLiveSessions, type LiveSnapshot } from '../../live/api';
import { analyzePredictive, getPredictiveEvaluation, rerunPredictiveEvaluation } from '../api';
import '../predictive.css';
import type { PredictiveAnalysisResponse, PredictiveEvaluationReport } from '../types';

function formatOpt(val: number | null | undefined, digits = 1, suffix = ''): string {
  if (val == null || !Number.isFinite(val)) return '—';
  return `${val.toFixed(digits)}${suffix}`;
}

export function PredictiveAnalyticsPanel() {
  const { account } = useAuth();
  const canWrite = account?.role === 'admin' || account?.role === 'operator';

  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [sessions, setSessions] = useState<LiveSnapshot[]>([]);
  const [cameras, setCameras] = useState<Array<{ id: string; display_name: string }>>([]);

  const [sourceRef, setSourceRef] = useState('');
  const [horizonS, setHorizonS] = useState('15');
  const [zThreshold, setZThreshold] = useState('2.8');
  const [persistenceS, setPersistenceS] = useState('1.5');
  const [zoneId, setZoneId] = useState('');

  const [analysis, setAnalysis] = useState<PredictiveAnalysisResponse | null>(null);
  const [evaluation, setEvaluation] = useState<PredictiveEvaluationReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [evalBusy, setEvalBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      apiClient.listJobs(controller.signal).catch(() => []),
      loadLiveSessions(controller.signal).catch(() => []),
      loadCameras({}, controller.signal).catch(() => ({ cameras: [] })),
      getPredictiveEvaluation(controller.signal).catch(() => null),
    ]).then(([jobList, sessList, camRes, evalData]) => {
      if (controller.signal.aborted) return;
      const doneJobs = Array.isArray(jobList)
        ? jobList.filter((j) => j.status === 'completed')
        : [];
      const recs = Array.isArray(sessList)
        ? sessList.filter((s) => Boolean(s?.recording?.exports_ready))
        : [];
      const cams = Array.isArray(camRes?.cameras)
        ? camRes.cameras.map((c) => ({ id: c.id, display_name: c.display_name }))
        : [];
      setJobs(doneJobs);
      setSessions(recs);
      setCameras(cams);
      if (evalData) setEvaluation(evalData);
      if (doneJobs.length > 0) setSourceRef(`job:${doneJobs[0].job_id}`);
      else if (recs.length > 0) setSourceRef(`session:${recs[0].id}`);
      else if (cams.length > 0) setSourceRef(`camera:${cams[0].id}`);
    });
    return () => controller.abort();
  }, []);

  const runAnalysis = useCallback(async (signal?: AbortSignal) => {
    if (!sourceRef) {
      setAnalysis(null);
      return;
    }
    const [kind, id] = sourceRef.split(':');
    if (!kind || !id) return;
    setLoading(true);
    setError('');
    try {
      const res = await analyzePredictive(
        {
          job_id: kind === 'job' ? id : undefined,
          session_id: kind === 'session' ? id : undefined,
          camera_id: kind === 'camera' ? id : undefined,
          zone_id: zoneId.trim() || undefined,
          horizon_s: Number(horizonS),
          step_s: 5,
          z_threshold: Number(zThreshold),
          persistence_s: Number(persistenceS),
        },
        signal,
      );
      if (!signal?.aborted) setAnalysis(res);
    } catch (err) {
      if (!signal?.aborted) {
        setAnalysis(null);
        setError(err instanceof Error ? err.message : 'Unable to compute predictive analysis.');
      }
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, [sourceRef, horizonS, zThreshold, persistenceS, zoneId]);

  useEffect(() => {
    const controller = new AbortController();
    void runAnalysis(controller.signal);
    return () => controller.abort();
  }, [runAnalysis]);

  const chartSvg = useMemo(() => {
    if (!analysis || analysis.history.length === 0) return null;
    const hist = analysis.history.slice(-80);
    const pred = analysis.forecast.points ?? [];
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
    const histLine = hist.map((p) => `${xOf(p.timestamp_s).toFixed(1)},${yOf(p.occupancy).toFixed(1)}`).join(' ');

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
      histLine,
      predLine,
      persistenceLine,
      band95,
      band80,
      hist,
      xOf,
      yOf,
    };
  }, [analysis]);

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
            <select value={sourceRef} onChange={(e) => setSourceRef(e.target.value)}>
              <option value="">Select job, live recording, or camera</option>
              {jobs.map((j) => (
                <option key={j.job_id} value={`job:${j.job_id}`}>
                  Upload: {j.source_filename || j.job_id.slice(0, 8)}
                </option>
              ))}
              {sessions.map((s) => (
                <option key={s.id} value={`session:${s.id}`}>
                  Live recording: {s.source.id} ({s.id.slice(0, 8)})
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
              <option value="30">+30s horizon</option>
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
              max="30"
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
        </div>
      </section>

      {error && (
        <p className="field-error" role="alert">
          {error}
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
            <div className="pred-kpis">
              <div className="pred-kpi">
                <small>Latest occupancy</small>
                <strong>{formatOpt(analysis.historical_summary.latest_occupancy, 0, ' peds')}</strong>
              </div>
              <div className="pred-kpi">
                <small>Trend slope (dN/dt)</small>
                <strong>{formatOpt(analysis.forecast.recent_slope_per_s, 2, ' /s')}</strong>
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
                <strong>{analysis.forecast.status}</strong>
              </div>
            </div>

            <section className="panel" aria-label="Historical vs short-horizon forecast chart">
              <div className="panel-heading">
                <div>
                  <h3>Historical Observations vs Short-Horizon Forecast</h3>
                  <p>
                    Observed frames appear on the left; shaded experimental predictions appear strictly
                    to the right of the forecast origin boundary.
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
                    <text
                      x={chartSvg.padX + 8}
                      y={chartSvg.padY + 14}
                      fontSize="11"
                      fill="var(--muted)"
                      fontWeight="700"
                    >
                      HISTORICAL OBSERVATIONS
                    </text>
                    {analysis.forecast.points.length > 0 && (
                      <text
                        x={Math.min(chartSvg.originX + 8, chartSvg.w - 170)}
                        y={chartSvg.padY + 14}
                        fontSize="11"
                        fill="var(--amber)"
                        fontWeight="700"
                      >
                        EXPERIMENTAL FORECAST (+{analysis.forecast.horizon_s}s)
                      </text>
                    )}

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

                    <polyline
                      fill="none"
                      stroke="var(--primary)"
                      strokeWidth="2.5"
                      points={chartSvg.histLine}
                    />
                    {chartSvg.persistenceLine && (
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
                    <span>
                      <span className="pred-legend-dot" style={{ borderTop: '2px dashed var(--amber)' }} />
                      Damped Holt extrapolation
                    </span>
                    <span>
                      <span className="pred-legend-dot" style={{ background: 'rgba(228,154,32,0.35)', height: '10px' }} />
                      Conformal 80% / 95% residual intervals
                    </span>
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
              {analysis.anomalies.length === 0 ? (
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

      {evaluation && (
        <section className="panel" aria-label="Reproducible offline predictive benchmark">
          <div className="panel-heading">
            <div>
              <h3>Offline Ground-Truth Benchmark (Chronological &amp; LOSO Splits)</h3>
              <p>
                Sources: {evaluation.ground_truth_sources.join(', ')} ({evaluation.total_evaluation_windows}{' '}
                evaluation windows).
              </p>
            </div>
            {canWrite && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={evalBusy}
                onClick={() => {
                  setEvalBusy(true);
                  void rerunPredictiveEvaluation()
                    .then((updated) => setEvaluation(updated))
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
                  <th>PI80 Cov.</th>
                  <th>PI95 Cov.</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(evaluation.aggregate_by_model).map(([modelName, stats]) => (
                  <tr key={modelName}>
                    <td className="mono-value">{modelName}</td>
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
          <p className="caption" style={{ marginTop: '10px' }}>
            {evaluation.limitations.join(' ')}
          </p>
        </section>
      )}
    </div>
  );
}
