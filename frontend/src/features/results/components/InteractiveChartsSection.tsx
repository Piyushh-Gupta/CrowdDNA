import { useMemo, useState, type FC, type MouseEvent } from 'react';
import type { CombinedDiagnosticReport, TemporalEpisode, TimelineEntryDTO } from '../../../api/types';

export interface InteractiveChartsSectionProps {
  timeline: TimelineEntryDTO[];
  fps: number;
  sampleRate?: number;
  activeFrameIndex: number;
  onSelectFrame: (idx: number) => void;
  report: CombinedDiagnosticReport;
  isCalibrated: boolean;
  countingMode: string;
}

interface SeriesSpec {
  key: string;
  label: string;
  color: string;
  dashed?: boolean;
  values: Array<number | null>;
}

interface ChartConfig {
  id: string;
  title: string;
  unit: string;
  yMax?: number;
  series: SeriesSpec[];
}

function buildSegments(
  times: number[],
  values: Array<number | null>,
  tMin: number,
  tMax: number,
  yMin: number,
  yMax: number,
  width: number,
  height: number,
  padX: number,
  padY: number,
): string[] {
  const segments: string[] = [];
  let current: string[] = [];
  const tSpan = Math.max(0.001, tMax - tMin);
  const ySpan = Math.max(0.001, yMax - yMin);

  for (let i = 0; i < times.length; i++) {
    const val = values[i];
    if (val == null || !Number.isFinite(val)) {
      if (current.length > 0) {
        segments.push(current.join(' '));
        current = [];
      }
      continue;
    }
    const x = padX + ((times[i] - tMin) / tSpan) * (width - 2 * padX);
    const y = height - padY - ((val - yMin) / ySpan) * (height - 2 * padY);
    current.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  }
  if (current.length > 0) segments.push(current.join(' '));
  return segments;
}

function findNearestIndex(times: number[], targetT: number): number {
  let best = 0;
  let bestDist = Infinity;
  for (let i = 0; i < times.length; i++) {
    const d = Math.abs(times[i] - targetT);
    if (d < bestDist) {
      bestDist = d;
      best = i;
    }
  }
  return best;
}

function episodeBand(
  ep: TemporalEpisode,
  tMin: number,
  tMax: number,
  width: number,
  padX: number,
): { x: number; w: number } | null {
  if (ep.end_s < tMin || ep.onset_s > tMax) return null;
  const span = Math.max(0.001, tMax - tMin);
  const start = Math.max(tMin, ep.onset_s);
  const end = Math.min(tMax, Math.max(start + 0.05, ep.end_s));
  const x = padX + ((start - tMin) / span) * (width - 2 * padX);
  const w = Math.max(3, ((end - start) / span) * (width - 2 * padX));
  return { x, w };
}

export const InteractiveChartsSection: FC<InteractiveChartsSectionProps> = ({
  timeline,
  fps,
  sampleRate = 1,
  activeFrameIndex,
  onSelectFrame,
  report,
  isCalibrated,
  countingMode,
}) => {
  const [zoomStartPct, setZoomStartPct] = useState(0);
  const [zoomEndPct, setZoomEndPct] = useState(100);
  const [showCompareTracks, setShowCompareTracks] = useState(true);

  const safeFps = fps > 0 ? fps : 25;
  const effFps = safeFps / Math.max(1, sampleRate);

  const fullTimes = useMemo(
    () =>
      timeline.map((e, i) =>
        typeof e.timestamp_s === 'number' && Number.isFinite(e.timestamp_s)
          ? e.timestamp_s
          : (e.frame_index ?? i) / effFps,
      ),
    [timeline, effFps],
  );

  const startIdx = Math.floor((Math.max(0, Math.min(90, zoomStartPct)) / 100) * Math.max(0, timeline.length - 1));
  const endIdx = Math.max(
    startIdx,
    Math.ceil((Math.max(zoomStartPct + 5, Math.min(100, zoomEndPct)) / 100) * Math.max(0, timeline.length - 1)),
  );
  const slice = useMemo(() => timeline.slice(startIdx, endIdx + 1), [timeline, startIdx, endIdx]);
  const times = useMemo(() => fullTimes.slice(startIdx, endIdx + 1), [fullTimes, startIdx, endIdx]);

  const charts: ChartConfig[] = useMemo(() => {
    const indVal = (e: TimelineEntryDTO, id: string): number | null => {
      const item = e.indicators?.find((i) => i.indicator_id === id);
      if (!item || item.state === 'INSUFFICIENT_DATA' || item.state === 'UNAVAILABLE' || item.state === 'CALIBRATION_REQUIRED') {
        return null;
      }
      return Number.isFinite(item.value) ? item.value : null;
    };

    const countSeries: SeriesSpec[] = [
      {
        key: 'selected',
        label: 'Selected Headcount',
        color: 'var(--color-chart-count)',
        values: slice.map((e) =>
          countingMode === 'standalone_density'
            ? (e.density_assisted_count ?? e.density_map_count ?? e.active_tracks ?? e.pedestrian_count ?? null)
            : (e.density_assisted_count ?? e.active_tracks ?? e.pedestrian_count ?? null),
        ),
      },
    ];
    if (showCompareTracks && slice.some((e) => typeof e.active_tracks === 'number')) {
      countSeries.push({
        key: 'tracks',
        label: 'Active Tracks',
        color: '#2563EB',
        dashed: true,
        values: slice.map((e) => e.active_tracks ?? null),
      });
    }
    if (slice.some((e) => typeof e.density_map_count === 'number')) {
      countSeries.push({
        key: 'csrnet',
        label: 'CSRNet Map',
        color: '#D97706',
        values: slice.map((e) => e.density_map_count ?? null),
      });
    }

    const list: ChartConfig[] = [
      {
        id: 'estimated_count',
        title: 'Estimated Crowd Headcount',
        unit: 'pedestrians',
        series: countSeries,
      },
      {
        id: 'occupancy_accumulation',
        title: 'Occupancy Coverage & Net Accumulation',
        unit: '% image / slope',
        series: [
          {
            key: 'union_cov',
            label: 'Box Union Coverage (%)',
            color: '#059669',
            values: slice.map((e) => {
              const cov = e.region_measurements?.[0]?.bbox_union_coverage_proxy ?? e.bbox_coverage_proxy;
              return cov != null ? cov * 100 : null;
            }),
          },
          {
            key: 'accum',
            label: 'Accumulation (ped/s)',
            color: '#0284C7',
            dashed: true,
            values: slice.map((e) => indVal(e, 'IND_ACCUMULATION')),
          },
        ],
      },
    ];

    if (countingMode !== 'standalone_density') {
      list.push({
        id: 'movement_speed',
        title: 'Movement Speed',
        unit: isCalibrated ? 'm/s' : 'px/s',
        series: [
          {
            key: 'speed',
            label: isCalibrated ? 'Ground Speed (m/s)' : 'Image Speed (px/s)',
            color: '#2563EB',
            values: slice.map((e) =>
              isCalibrated ? (e.mean_speed_mps ?? null) : (e.region_measurements?.[0]?.mean_speed_px_s ?? null),
            ),
          },
        ],
      });
    }

    list.push(
      {
        id: 'counterflow_disorder',
        title: 'Counterflow & Directional Disorder',
        unit: 'ratio (0-1)',
        yMax: 1.05,
        series: [
          {
            key: 'disorder',
            label: 'Directional Disorder (1 - Phi)',
            color: '#7C3AED',
            values: slice.map((e) => indVal(e, 'IND_DIVERGENCE')),
          },
          {
            key: 'counterflow',
            label: 'Opposing Counterflow',
            color: '#DB2777',
            dashed: true,
            values: slice.map((e) => e.counterflow_ratio ?? null),
          },
        ],
      },
      {
        id: 'concentration_slowdown',
        title: 'Concentration & Slowdown Index',
        unit: 'index (0-1)',
        yMax: 1.05,
        series: [
          {
            key: 'bottleneck',
            label: 'Concentration-Slowdown',
            color: '#DC2626',
            values: slice.map((e) => indVal(e, 'IND_BOTTLENECK')),
          },
          {
            key: 'stagnation',
            label: 'Slow Fraction (<5 px/s)',
            color: '#EA580C',
            dashed: true,
            values: slice.map((e) => e.stagnant_ratio ?? null),
          },
        ],
      },
      {
        id: 'instability_congestion',
        title: 'Flow Instability & Experimental Congestion',
        unit: 'score (0-1)',
        yMax: 1.05,
        series: [
          {
            key: 'combined',
            label: 'Experimental Congestion',
            color: '#B45309',
            values: slice.map((e) => indVal(e, 'IND_COMBINED_CONGESTION')),
          },
          {
            key: 'instab',
            label: 'Flow Instability (CV)',
            color: '#4F46E5',
            dashed: true,
            values: slice.map((e) => indVal(e, 'IND_FLOW_INSTABILITY')),
          },
        ],
      },
      {
        id: 'sufficiency_gaps',
        title: 'Observation Data Sufficiency',
        unit: '% valid',
        yMax: 105,
        series: [
          {
            key: 'sufficiency',
            label: 'Valid Indicators (%)',
            color: '#0D9488',
            values: slice.map((e) => {
              const inds = e.indicators ?? [];
              if (!inds.length) return e.status === 'AVAILABLE' || e.status === 'EMPTY_SCENE' ? 100 : 0;
              const valid = inds.filter((i) => !['INSUFFICIENT_DATA', 'CALIBRATION_REQUIRED', 'UNAVAILABLE'].includes(i.state)).length;
              return (100 * valid) / inds.length;
            }),
          },
        ],
      },
    );
    return list;
  }, [slice, showCompareTracks, countingMode, isCalibrated]);

  const width = 560;
  const height = 150;
  const padX = 28;
  const padY = 16;
  const tMin = times[0] ?? 0;
  const tMax = Math.max(tMin + 0.1, times[times.length - 1] ?? tMin + 1);
  const clampedActive = Math.max(0, Math.min(activeFrameIndex, Math.max(0, timeline.length - 1)));
  const activeTime = fullTimes[clampedActive] ?? tMin;

  const handleSvgClick = (e: MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || times.length === 0) return;
    const relX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const targetT = tMin + relX * (tMax - tMin);
    const localIdx = findNearestIndex(times, targetT);
    onSelectFrame(startIdx + localIdx);
  };

  const insightById = new Map(report.chart_insights.map((c) => [c.chart_id, c]));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }} data-testid="results-charts-section">
      {/* Synchronized Controls Bar */}
      <div className="card" style={{ padding: '12px 16px', display: 'flex', flexWrap: 'wrap', gap: '16px', alignItems: 'center', justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', gap: '12px', alignItems: 'center', flexWrap: 'wrap' }}>
          <span style={{ fontSize: '13px', fontWeight: 700 }}>Timeline Graphs &amp; Trends</span>
          <span className="caption">Click any chart to seek · Gaps represent missing/warmup samples (never zero-filled)</span>
        </div>
        <div style={{ display: 'flex', gap: '12px', alignItems: 'center', flexWrap: 'wrap' }}>
          <label style={{ fontSize: '12px', display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
            <input type="checkbox" checked={showCompareTracks} onChange={(e) => setShowCompareTracks(e.target.checked)} />
            Compare active tracks
          </label>
          <label style={{ fontSize: '12px', display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
            Zoom start {zoomStartPct}%
            <input
              type="range"
              min={0}
              max={85}
              value={zoomStartPct}
              onChange={(e) => setZoomStartPct(Math.min(Number(e.target.value), zoomEndPct - 10))}
            />
          </label>
          <label style={{ fontSize: '12px', display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
            end {zoomEndPct}%
            <input
              type="range"
              min={15}
              max={100}
              value={zoomEndPct}
              onChange={(e) => setZoomEndPct(Math.max(Number(e.target.value), zoomStartPct + 10))}
            />
          </label>
          {(zoomStartPct > 0 || zoomEndPct < 100) && (
            <button type="button" className="btn btn-outline btn-sm" onClick={() => { setZoomStartPct(0); setZoomEndPct(100); }}>
              Reset Zoom
            </button>
          )}
        </div>
      </div>

      <div className="grid-2" style={{ gap: '14px' }}>
        {charts.map((chart) => {
          const allVals = chart.series.flatMap((s) => s.values.filter((v): v is number => v != null));
          const supported = allVals.length > 0;
          const insight = insightById.get(chart.id);
          if (!supported) {
            return (
              <section key={chart.id} className="card" style={{ padding: '16px 18px' }} data-testid={`chart-${chart.id}`}>
                <h4 style={{ margin: '0 0 6px', fontSize: '14px' }}>{chart.title}</h4>
                <p className="caption" style={{ margin: 0 }}>
                  {insight?.unavailable_reason || `No valid measurements available for ${chart.title}.`}
                </p>
              </section>
            );
          }

          const rawMin = Math.min(...allVals);
          const rawMax = chart.yMax ?? Math.max(...allVals, rawMin + 1);
          const yMin = rawMin < 0 ? rawMin * 1.1 : 0;
          const yMax = rawMax <= yMin ? yMin + 1 : rawMax * 1.08;
          const cursorX = padX + ((activeTime - tMin) / Math.max(0.001, tMax - tMin)) * (width - 2 * padX);

          return (
            <section key={chart.id} className="card" style={{ padding: '16px 18px' }} data-testid={`chart-${chart.id}`}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '6px', gap: '8px', flexWrap: 'wrap' }}>
                <h4 style={{ margin: 0, fontSize: '14px' }}>{chart.title}</h4>
                <span className="badge badge-neutral">{chart.unit}</span>
              </div>

              <svg
                viewBox={`0 0 ${width} ${height}`}
                style={{ width: '100%', height: 'auto', cursor: 'crosshair', display: 'block', background: 'var(--color-surface)', border: '1px solid var(--color-border-subtle)', borderRadius: '8px' }}
                role="img"
                aria-label={`${chart.title} interactive chart`}
                onClick={handleSvgClick}
              >
                {report.significant_intervals.slice(0, 4).map((ep) => {
                  const band = episodeBand(ep, tMin, tMax, width, padX);
                  return band ? (
                    <rect key={ep.episode_id} x={band.x} y={padY} width={band.w} height={height - 2 * padY} fill="rgba(254, 174, 15, 0.16)" />
                  ) : null;
                })}

                {chart.series.map((s) =>
                  buildSegments(times, s.values, tMin, tMax, yMin, yMax, width, height, padX, padY).map((pts, segIdx) => (
                    <polyline
                      key={`${s.key}-${segIdx}`}
                      fill="none"
                      stroke={s.color}
                      strokeWidth="2"
                      strokeDasharray={s.dashed ? '4,3' : undefined}
                      points={pts}
                    />
                  )),
                )}

                {activeTime >= tMin && activeTime <= tMax && (
                  <line x1={cursorX} y1={padY} x2={cursorX} y2={height - padY} stroke="#EF4444" strokeWidth="1.5" strokeDasharray="3,2" />
                )}
              </svg>

              <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', marginTop: '6px', fontSize: '11px' }}>
                {chart.series.map((s) => (
                  <span key={s.key} style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                    <span style={{ width: '10px', height: '3px', background: s.color, display: 'inline-block' }} />
                    {s.label}
                  </span>
                ))}
              </div>
              {insight && (
                <>
                  <p style={{ margin: '6px 0 2px', fontSize: '12.5px' }}>{insight.interpretation}</p>
                  <p className="caption" style={{ margin: 0 }}>{insight.limitation}</p>
                </>
              )}
            </section>
          );
        })}
      </div>
    </div>
  );
};
