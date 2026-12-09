import type {
  ChartSeriesInsight,
  CombinedDiagnosticReport,
  FrameExplanation,
  IndicatorDTO,
  JobResponse,
  MeasurementCitation,
  MotPredictionDTO,
  SpatialAnalysisSummary,
  SpatialCellSummary,
  TemporalEpisode,
  TimelineEntryDTO,
} from '../../api/types';

const UNAVAILABLE = new Set(['INSUFFICIENT_DATA', 'CALIBRATION_REQUIRED', 'UNAVAILABLE']);
const ALERT_RANK: Record<string, number> = { NORMAL: 0, ELEVATED: 1, HIGH: 2, CRITICAL: 3 };

function entryCount(e: TimelineEntryDTO, countingMode = 'discrete_tracking'): number {
  const raw =
    countingMode === 'standalone_density'
      ? (e.density_assisted_count ?? e.density_map_count ?? e.active_tracks ?? e.pedestrian_count ?? 0)
      : (e.density_assisted_count ?? e.active_tracks ?? e.pedestrian_count ?? 0);
  return Math.max(0, Math.round(raw));
}

function stepAnalysis(
  timeline: TimelineEntryDTO[],
  fps: number,
  sampleRate: number,
): { nominalDt: number; weights: number[]; gaps: number } {
  let nominalDt = Math.max(1, sampleRate) / Math.max(1e-6, fps > 0 ? fps : 30);
  const times = timeline.map((e, i) => entryTime(e, i, fps, sampleRate));
  const deltas: number[] = [];
  for (let i = 1; i < times.length; i++) {
    const dt = times[i] - times[i - 1];
    if (dt > 0) deltas.push(dt);
  }
  if (deltas.length > 0) {
    deltas.sort((a, b) => a - b);
    nominalDt = Math.max(1e-3, deltas[Math.floor(deltas.length / 2)]);
  }
  const weights: number[] = [];
  let gaps = 0;
  for (let i = 0; i < times.length; i++) {
    if (i + 1 < times.length) {
      const dt = Math.max(0, times[i + 1] - times[i]);
      if (dt > 1.8 * nominalDt) gaps += 1;
      weights.push(Math.min(dt > 0 ? dt : nominalDt, 2.0 * nominalDt));
    } else {
      weights.push(nominalDt);
    }
  }
  return { nominalDt, weights, gaps };
}

function weightedMean(values: Array<number | null>, weights: number[]): number | null {
  let num = 0;
  let den = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v != null && Number.isFinite(v)) {
      num += v * (weights[i] ?? 1);
      den += weights[i] ?? 1;
    }
  }
  return den > 0 ? Number((num / den).toFixed(4)) : null;
}

function entryTime(e: TimelineEntryDTO, index: number, fps: number, sampleRate: number): number {
  if (typeof e.timestamp_s === 'number' && Number.isFinite(e.timestamp_s)) return e.timestamp_s;
  const eff = (fps > 0 ? fps : 30) / Math.max(1, sampleRate);
  return Number(((e.frame_index ?? index) / eff).toFixed(3));
}

function entrySrcFrame(e: TimelineEntryDTO, index: number, sampleRate: number): number {
  return e.source_frame_index ?? (e.frame_index ?? index) * Math.max(1, sampleRate) + 1;
}

export function synthesizeFrameExplanation(
  timeline: TimelineEntryDTO[],
  index: number,
  fps: number,
  sampleRate: number,
  isCalibrated: boolean,
  countingMode: string,
): FrameExplanation | null {
  if (!timeline.length) return null;
  const idx = Math.max(0, Math.min(index, timeline.length - 1));
  const cur = timeline[idx];
  const prev = idx > 0 ? timeline[idx - 1] : null;
  const ts = entryTime(cur, idx, fps, sampleRate);
  const srcFrame = entrySrcFrame(cur, idx, sampleRate);
  const sel = entryCount(cur, countingMode);
  const raw = cur.pedestrian_count ?? null;
  const tracks = cur.active_tracks ?? null;
  const unionCov = cur.region_measurements?.[0]?.bbox_union_coverage_proxy ?? cur.bbox_coverage_proxy ?? null;
  const stag = cur.stagnant_ratio ?? null;
  const order = cur.flow_order_param ?? null;
  const speedPx = cur.region_measurements?.[0]?.mean_speed_px_s ?? null;
  const speedMps = cur.mean_speed_mps ?? null;
  const densityMap = cur.density_map_count ?? null;

  const nominalDt = Math.max(0.03, Math.max(1, sampleRate) / (fps > 0 ? fps : 30));
  const prevTs = prev ? entryTime(prev, idx - 1, fps, sampleRate) : null;
  const dtPrev = prevTs != null ? ts - prevTs : null;
  const hasGap = dtPrev != null && dtPrev > 1.8 * nominalDt;

  const inds = cur.indicators ?? [];
  const insufficientCount = inds.filter((i) => UNAVAILABLE.has(i.state)).length;
  let temporalSufficiency: FrameExplanation['temporal_sufficiency'] = 'SUFFICIENT';
  if (cur.status === 'EMPTY_SCENE' || (sel === 0 && (raw ?? 0) === 0 && (tracks ?? 0) === 0)) {
    temporalSufficiency = 'EMPTY_SCENE';
  } else if (cur.status === 'UNAVAILABLE' || cur.status === 'DETECTOR_ERROR' || cur.status === 'MODEL_ERROR') {
    temporalSufficiency = 'UNAVAILABLE';
  } else if (cur.status === 'INSUFFICIENT_DATA' || (order == null && stag == null) || insufficientCount >= 3) {
    temporalSufficiency = 'WARMUP_OR_GAP';
  }

  const activeAlerts = inds
    .filter((i) => i.state === 'ELEVATED' || i.state === 'HIGH' || i.state === 'CRITICAL')
    .sort((a, b) => (ALERT_RANK[b.state] ?? 0) - (ALERT_RANK[a.state] ?? 0));

  const citations: MeasurementCitation[] = [
    { metric: 'selected_headcount', value: String(sel), unit: `pedestrians (${cur.estimation_method || countingMode})`, scope: 'scene' },
  ];
  if (raw != null) citations.push({ metric: 'raw_detections', value: String(raw), unit: 'boxes', scope: 'scene' });
  if (tracks != null) citations.push({ metric: 'active_tracks', value: String(tracks), unit: 'tracks', scope: 'scene' });
  if (densityMap != null) citations.push({ metric: 'density_map_count', value: densityMap.toFixed(1), unit: 'CSRNet integral', scope: 'scene' });
  if (unionCov != null) citations.push({ metric: 'bbox_union_coverage', value: (unionCov * 100).toFixed(1), unit: '% image area', scope: 'scene' });
  if (stag != null) citations.push({ metric: 'stagnant_ratio', value: (stag * 100).toFixed(1), unit: '% slow', scope: 'scene' });
  if (order != null) citations.push({ metric: 'flow_order_param', value: order.toFixed(2), unit: '0-1 order', scope: 'scene' });
  if (isCalibrated && speedMps != null) {
    citations.push({ metric: 'mean_speed_mps', value: speedMps.toFixed(2), unit: 'm/s', scope: 'scene' });
  } else if (speedPx != null) {
    citations.push({ metric: 'mean_speed_px_s', value: speedPx.toFixed(1), unit: 'px/s (image proxy)', scope: 'scene' });
  }

  let whatHappening = `Estimated crowd headcount is ${sel} pedestrians`;
  if (temporalSufficiency === 'EMPTY_SCENE') {
    whatHappening = `No pedestrians were detected in source frame #${srcFrame} (${ts.toFixed(2)}s).`;
  } else if (temporalSufficiency === 'UNAVAILABLE') {
    whatHappening = `Measurements unavailable on source frame #${srcFrame} (${ts.toFixed(2)}s) due to status '${cur.status}'.`;
  } else {
    if (tracks != null && tracks !== sel) whatHappening += ` (${tracks} active tracks)`;
    const desc: string[] = [];
    if (stag != null) desc.push(stag >= 0.6 ? `${(stag * 100).toFixed(0)}% moving slowly` : `${((1 - stag) * 100).toFixed(0)}% moving above cutoff`);
    if (order != null) desc.push(order >= 0.7 ? `aligned direction (${order.toFixed(2)})` : `mixed directions (${order.toFixed(2)})`);
    if (activeAlerts.length > 0) desc.push(`${activeAlerts[0].name} at ${activeAlerts[0].state}`);
    whatHappening += desc.length ? `: ${desc.join(', ')}.` : '.';
  }

  let whatChanged = 'Initial sampled observation; frame-to-frame delta begins on the next observation.';
  if (prev) {
    const prevSel = entryCount(prev, countingMode);
    const dCount = sel - prevSel;
    const pieces = [
      dCount === 0 ? 'headcount unchanged' : dCount > 0 ? `headcount increased +${dCount} (${prevSel} -> ${sel})` : `headcount decreased ${dCount} (${prevSel} -> ${sel})`,
    ];
    if (stag != null && prev.stagnant_ratio != null && Math.abs(stag - prev.stagnant_ratio) >= 0.05) {
      const ds = (stag - prev.stagnant_ratio) * 100;
      pieces.push(`slow fraction ${ds > 0 ? 'rose' : 'fell'} ${Math.abs(ds).toFixed(1)} pp`);
    }
    whatChanged = `Compared with the prior sample: ${pieces.join('; ')}.`;
  }

  const whyItMatters =
    temporalSufficiency === 'EMPTY_SCENE'
      ? 'Confirms clear passage with zero detected occupancy.'
      : temporalSufficiency === 'WARMUP_OR_GAP'
      ? 'Temporal window history is incomplete; accumulation and instability metrics are omitted rather than zero-filled.'
      : activeAlerts.length > 0
      ? `Elevated indicator state (${activeAlerts.map((a) => a.name).slice(0, 2).join(', ')}) highlights an interval worth visual inspection to separate normal crossing/waiting from slowing.`
      : 'Counts and kinematics remain near baseline thresholds without persistent crowding indicators.';

  const limitations: string[] = [];
  if (!isCalibrated) limitations.push('Mode A uncalibrated camera: spatial coverage and speeds are pixel proxies, not physical m² or m/s.');
  if (temporalSufficiency === 'WARMUP_OR_GAP') limitations.push('Incomplete temporal window history (warmup or gap).');
  if (sel >= 45) limitations.push('Dense scenes (>=45 pedestrians) experience detector occlusion undercounting and foreground speed bias.');
  limitations.push('Behavioral indicator thresholds are experimental heuristics pending independent human consensus labels.');

  const samplingNote =
    `Sample #${idx + 1} of ${timeline.length} (source frame #${srcFrame} at ${ts.toFixed(2)}s)` +
    (hasGap && dtPrev != null ? ` · Gap detected (+${dtPrev.toFixed(2)}s)` : '');

  return {
    frame_index: cur.frame_index ?? idx,
    source_frame_index: srcFrame,
    timestamp_s: ts,
    what_happening: whatHappening,
    what_changed: whatChanged,
    supporting_measurements: citations,
    why_it_matters: whyItMatters,
    limitations,
    sampling_note: samplingNote,
    temporal_sufficiency: temporalSufficiency,
    regime_note: isCalibrated ? 'Mode B PHYSICAL calibration' : 'Mode A IMAGE_PROXY (uncalibrated)',
    epistemic_statements: [
      { category: 'measured_fact', statement: whatHappening },
      { category: 'supported_interpretation', statement: whyItMatters },
      {
        category: 'possible_cause',
        statement: activeAlerts.length > 0 ? 'May reflect normal crossing/queuing or localized slowing; verify visually.' : 'Consistent with normal passage.',
      },
      { category: 'unknown', statement: limitations[0] },
    ],
  };
}

function buildClientSpatial(
  timeline: TimelineEntryDTO[],
  mot: MotPredictionDTO[],
  width: number,
  height: number,
  fps: number,
  sampleRate: number,
  isCalibrated: boolean,
): SpatialAnalysisSummary {
  const nRows = 4;
  const nCols = 6;
  const coordRegime = isCalibrated ? 'PHYSICAL' : 'IMAGE_PROXY';
  const regionSummaries = timeline[0]?.region_measurements?.length
    ? [
        {
          region_id: timeline[0].region_measurements[0].region_id,
          region_name: timeline[0].region_measurements[0].region_name,
          mean_count: Number((timeline.reduce((a, t) => a + (t.region_measurements?.[0]?.pedestrian_count ?? 0), 0) / Math.max(1, timeline.length)).toFixed(1)),
          peak_count: Math.max(...timeline.map((t) => t.region_measurements?.[0]?.pedestrian_count ?? 0), 0),
          peak_union_coverage_pct: Number((Math.max(...timeline.map((t) => (t.region_measurements?.[0]?.bbox_union_coverage_proxy ?? t.bbox_coverage_proxy ?? 0) * 100), 0)).toFixed(1)),
        },
      ]
    : [];

  if (!mot.length || width <= 0 || height <= 0) {
    return {
      available: regionSummaries.length > 0,
      grid_rows: 0,
      grid_cols: 0,
      coordinate_regime: coordRegime,
      cells: [],
      hotspots: [],
      dominant_flow_description: 'Per-track trajectory vectors require MOT bounding-box predictions.',
      region_summaries: regionSummaries,
      virtual_lines: [],
      findings: regionSummaries.length ? [`Full scene ROI peaked at ${regionSummaries[0].peak_count} tracked pedestrians.`] : ['No spatial ROI measurements stored.'],
      limitations: ['Directional grid unavailable without per-frame MOT tracks.'],
    };
  }

  const frames = new Set<number>();
  const occByCell = new Map<string, number[]>();
  const frameCellCount = new Map<string, number>();
  const tracks = new Map<number, Array<{ f: number; x: number; y: number }>>();

  for (const p of mot) {
    const cx = Math.max(0, Math.min(width - 0.001, p.x + 0.5 * p.w));
    const cy = Math.max(0, Math.min(height - 0.001, p.y + p.h));
    const c = Math.min(nCols - 1, Math.max(0, Math.floor((cx / width) * nCols)));
    const r = Math.min(nRows - 1, Math.max(0, Math.floor((cy / height) * nRows)));
    frames.add(p.frame);
    const fk = `${p.frame}:${r}:${c}`;
    frameCellCount.set(fk, (frameCellCount.get(fk) ?? 0) + 1);
    const list = tracks.get(p.track_id) ?? [];
    list.push({ f: p.frame, x: cx, y: cy });
    tracks.set(p.track_id, list);
  }
  for (const [fk, cnt] of frameCellCount.entries()) {
    const [, r, c] = fk.split(':');
    const ck = `${r}:${c}`;
    const arr = occByCell.get(ck) ?? [];
    arr.push(cnt);
    occByCell.set(ck, arr);
  }

  const dxCell = new Map<string, number[]>();
  const dyCell = new Map<string, number[]>();
  for (const pts of tracks.values()) {
    pts.sort((a, b) => a.f - b.f);
    for (let i = 1; i < pts.length; i++) {
      const df = pts[i].f - pts[i - 1].f;
      if (df <= 0 || df > Math.max(2, sampleRate * 2)) continue;
      const dt = df / (fps > 0 ? fps : 25);
      const vx = (pts[i].x - pts[i - 1].x) / dt;
      const vy = (pts[i].y - pts[i - 1].y) / dt;
      const c = Math.min(nCols - 1, Math.max(0, Math.floor((pts[i].x / width) * nCols)));
      const r = Math.min(nRows - 1, Math.max(0, Math.floor((pts[i].y / height) * nRows)));
      const ck = `${r}:${c}`;
      dxCell.set(ck, [...(dxCell.get(ck) ?? []), vx]);
      dyCell.set(ck, [...(dyCell.get(ck) ?? []), vy]);
    }
  }

  const totalF = Math.max(1, frames.size);
  const cells: SpatialCellSummary[] = [];
  for (let r = 0; r < nRows; r++) {
    for (let c = 0; c < nCols; c++) {
      const ck = `${r}:${c}`;
      const counts = occByCell.get(ck) ?? [];
      const vxs = dxCell.get(ck) ?? [];
      const vys = dyCell.get(ck) ?? [];
      const vert = r === 0 ? 'Upper' : r === nRows - 1 ? 'Lower' : 'Middle';
      const horz = c < 2 ? 'Left' : c >= 4 ? 'Right' : 'Center';
      const mdx = vxs.length ? Number((vxs.reduce((a, b) => a + b, 0) / vxs.length).toFixed(1)) : null;
      const mdy = vys.length ? Number((vys.reduce((a, b) => a + b, 0) / vys.length).toFixed(1)) : null;
      cells.push({
        row: r,
        col: c,
        label: `${vert}-${horz} (R${r + 1},C${c + 1})`,
        mean_occupancy: Number((counts.reduce((a, b) => a + b, 0) / totalF).toFixed(2)),
        peak_occupancy: counts.length ? Math.max(...counts) : 0,
        mean_dx_px_s: mdx,
        mean_dy_px_s: mdy,
        mean_speed_px_s: mdx != null && mdy != null ? Number(Math.hypot(mdx, mdy).toFixed(1)) : null,
        sample_vectors: vxs.length,
      });
    }
  }
  const top = [...cells].sort((a, b) => b.mean_occupancy - a.mean_occupancy).filter((c) => c.peak_occupancy > 0).slice(0, 3);
  return {
    available: true,
    grid_rows: nRows,
    grid_cols: nCols,
    coordinate_regime: coordRegime,
    cells,
    hotspots: top.map((c) => `${c.label}: avg ${c.mean_occupancy.toFixed(2)} tracks/frame, peak ${c.peak_occupancy}`),
    dominant_flow_description: top.length ? `Concentration peaked around ${top[0].label} (${top[0].peak_occupancy} tracks max).` : 'Minimal track movement observed.',
    region_summaries: regionSummaries,
    virtual_lines: [],
    findings: top.length ? [`Top spatial cell: ${top[0].label}.`] : ['Uniformly sparse occupancy.'],
    limitations: ['2D footpoint heatmap reflects image coordinates unless calibrated.'],
  };
}

export function synthesizeReportFromJob(job: JobResponse): CombinedDiagnosticReport {
  const result = job.result;
  const timeline = result?.timeline ?? [];
  const meta = result?.metadata;
  const fps = meta?.fps && meta.fps > 0 ? meta.fps : 25;
  const sampleRate = Math.max(1, meta?.sample_rate ?? 1);
  const isCalibrated = Boolean(result?.calibration?.is_calibrated);
  const countingMode = String(job.counting_mode || 'discrete_tracking');
  const { nominalDt, weights, gaps } = stepAnalysis(timeline, fps, sampleRate);

  const episodes: TemporalEpisode[] = [];
  const series = new Map<string, Array<{ idx: number; ind: IndicatorDTO }>>();
  timeline.forEach((entry, idx) => {
    (entry.indicators ?? []).forEach((ind) => {
      const key = `${ind.indicator_id}::${ind.region_id || 'global_scene'}`;
      const list = series.get(key) ?? [];
      list.push({ idx, ind });
      series.set(key, list);
    });
  });

  let epId = 1;
  const sortedKeys = Array.from(series.keys()).sort();
  for (const key of sortedKeys) {
    const items = series.get(key) ?? [];
    const [iid, rid] = key.split('::');
    let seg: Array<{ idx: number; ind: IndicatorDTO }> = [];
    const gapTolerance = 1;
    let misses = 0;

    const flush = (rec: boolean, recS: number | null) => {
      if (seg.length === 0 || (seg.length < 2 && timeline.length >= 5)) {
        seg = [];
        return;
      }
      const first = seg[0];
      const last = seg[seg.length - 1];
      const peak = seg.reduce((best, cur) =>
        (ALERT_RANK[cur.ind.state] ?? 0) > (ALERT_RANK[best.ind.state] ?? 0) ||
        ((ALERT_RANK[cur.ind.state] ?? 0) === (ALERT_RANK[best.ind.state] ?? 0) && cur.ind.value > best.ind.value)
          ? cur
          : best,
      );
      const onsetS = entryTime(timeline[first.idx], first.idx, fps, sampleRate);
      const peakS = entryTime(timeline[peak.idx], peak.idx, fps, sampleRate);
      const endS = entryTime(timeline[last.idx], last.idx, fps, sampleRate);
      const dur = Number(Math.max(0, endS - onsetS).toFixed(2));
      episodes.push({
        episode_id: `EP-${String(epId++).padStart(3, '0')}`,
        indicator_id: iid,
        indicator_name: peak.ind.name,
        category: 'Crowd Behaviour',
        peak_state: peak.ind.state,
        onset_frame: entrySrcFrame(timeline[first.idx], first.idx, sampleRate),
        onset_sample_index: first.idx,
        onset_s: Number(onsetS.toFixed(2)),
        peak_frame: entrySrcFrame(timeline[peak.idx], peak.idx, sampleRate),
        peak_sample_index: peak.idx,
        peak_s: Number(peakS.toFixed(2)),
        end_frame: entrySrcFrame(timeline[last.idx], last.idx, sampleRate),
        end_sample_index: last.idx,
        end_s: Number(endS.toFixed(2)),
        duration_s: dur,
        recovered: rec,
        recovery_s: recS != null ? Number(recS.toFixed(2)) : null,
        peak_value: Number(peak.ind.value.toFixed(3)),
        unit: peak.ind.unit,
        affected_regions: [rid || 'global_scene'],
        supporting_observations: seg.length,
        validation_status: peak.ind.validation_status || 'UNVALIDATED_EXPERIMENTAL_HEURISTIC',
        evidence_level: String(peak.ind.metadata?.evidence_level || 'IMPLEMENTATION_VERIFIED'),
        summary: `${peak.ind.name} reached ${peak.ind.state} (${peak.ind.value.toFixed(2)} ${peak.ind.unit}) across ${seg.length} observations.`,
        caveat: 'Experimental heuristic requiring visual verification.',
      });
      seg = [];
    };

    items.forEach((item) => {
      const st = item.ind.state || 'NORMAL';
      if (st === 'ELEVATED' || st === 'HIGH' || st === 'CRITICAL') {
        seg.push(item);
        misses = 0;
      } else if (seg.length) {
        if (misses < gapTolerance && st === 'NORMAL') {
          misses += 1;
        } else {
          flush(st === 'NORMAL', st === 'NORMAL' ? entryTime(timeline[item.idx], item.idx, fps, sampleRate) : null);
          misses = 0;
        }
      }
    });
    if (seg.length) flush(false, null);
  }
  episodes.sort((a, b) => (ALERT_RANK[b.peak_state] ?? 0) - (ALERT_RANK[a.peak_state] ?? 0) || a.onset_s - b.onset_s || b.duration_s - a.duration_s);

  let peakIdx = 0;
  let peakVal = -1;
  let emptyFrames = 0;
  let insufficientFrames = 0;
  let maxUnique = 0;
  let hasUnique = false;
  const selVals: Array<number | null> = [];
  timeline.forEach((e, i) => {
    const c = entryCount(e, countingMode);
    selVals.push(c);
    if (c > peakVal) {
      peakVal = c;
      peakIdx = i;
    }
    if (c === 0) emptyFrames += 1;
    if (e.status === 'INSUFFICIENT_DATA' || (e.flow_order_param == null && e.stagnant_ratio == null)) insufficientFrames += 1;
    if (typeof e.unique_identities === 'number') {
      hasUnique = true;
      maxUnique = Math.max(maxUnique, e.unique_identities);
    }
  });
  const meanSel = timeline.length ? Number((weightedMean(selVals, weights) ?? 0).toFixed(2)) : 0;
  const peakS = timeline.length ? entryTime(timeline[peakIdx], peakIdx, fps, sampleRate) : 0;
  const peakFrame = timeline.length ? entrySrcFrame(timeline[peakIdx], peakIdx, sampleRate) : 1;

  const spatial = buildClientSpatial(
    timeline,
    result?.mot_predictions ?? [],
    meta?.width ?? 0,
    meta?.height ?? 0,
    fps,
    sampleRate,
    isCalibrated,
  );

  const summarize = (
    chartId: string,
    title: string,
    unit: string,
    vals: Array<number | null>,
    limitation: string,
    unavailableReason?: string,
  ): ChartSeriesInsight => {
    const validIdx = vals.map((v, i) => (v != null && Number.isFinite(v) ? i : -1)).filter((i) => i >= 0);
    if (validIdx.length === 0) {
      return {
        chart_id: chartId,
        title,
        unit,
        supported: false,
        unavailable_reason: unavailableReason || `${title} measurements unavailable for this artifact.`,
        valid_points: 0,
        missing_points: vals.length,
        interpretation: `${title} is unavailable due to insufficient temporal history or unsupported pipeline mode.`,
        limitation,
      };
    }
    const validVals = validIdx.map((i) => vals[i] as number);
    const mn = Math.min(...validVals);
    const pkI = validIdx.reduce((best, cur) => ((vals[cur] as number) > (vals[best] as number) ? cur : best), validIdx[0]);
    const pk = vals[pkI] as number;
    const mean = Number((weightedMean(vals, weights) ?? mn).toFixed(2));
    const pFrame = entrySrcFrame(timeline[pkI], pkI, sampleRate);
    const pSec = Number(entryTime(timeline[pkI], pkI, fps, sampleRate).toFixed(2));
    return {
      chart_id: chartId,
      title,
      unit,
      supported: true,
      valid_points: validIdx.length,
      missing_points: vals.length - validIdx.length,
      min_value: Number(mn.toFixed(2)),
      mean_value: mean,
      peak_value: Number(pk.toFixed(2)),
      peak_s: pSec,
      peak_frame: pFrame,
      interpretation: `Averaged ${mean.toFixed(2)} ${unit} across ${validIdx.length} valid observations (peaked at ${pk.toFixed(2)} on frame #${pFrame} @ ${pSec}s).`,
      limitation,
    };
  };

  const indSerie = (id: string) =>
    timeline.map((e) => {
      const ind = (e.indicators ?? []).find((x) => x.indicator_id === id);
      return ind && !UNAVAILABLE.has(ind.state) && Number.isFinite(ind.value) ? ind.value : null;
    });

  const chartInsights: ChartSeriesInsight[] = [
    summarize(
      'estimated_count',
      'Estimated Crowd Headcount',
      'pedestrians',
      selVals,
      'Reflects simultaneous frame headcount rather than cumulative unique visitors.',
    ),
    summarize(
      'occupancy_accumulation',
      'Spatial Coverage & Slow Ratio',
      '%',
      timeline.map((e) => {
        const cov = e.region_measurements?.[0]?.bbox_union_coverage_proxy ?? e.bbox_coverage_proxy ?? null;
        return cov != null ? cov * 100 : null;
      }),
      'Box union coverage measures screen-area fraction rather than metric m² crowd density.',
    ),
    countingMode === 'standalone_density'
      ? {
          chart_id: 'movement_speed',
          title: 'Mean Pedestrian Speed',
          unit: 'px/s',
          supported: false,
          unavailable_reason: 'Hidden in standalone_density mode because CSRNet estimates static headcount without per-object trajectories.',
          valid_points: 0,
          missing_points: timeline.length,
          interpretation: 'Speed chart omitted in standalone_density mode without object trajectories.',
          limitation: 'Switch to discrete_tracking or hybrid mode for pedestrian speed curves.',
        }
      : summarize(
          'movement_speed',
          isCalibrated ? 'Mean Physical Speed' : 'Mean Image-Plane Speed',
          isCalibrated ? 'm/s' : 'px/s',
          timeline.map((e) => (isCalibrated ? (e.mean_speed_mps ?? null) : (e.region_measurements?.[0]?.mean_speed_px_s ?? null))),
          isCalibrated ? 'Planar homography projection assumes flat ground.' : 'Uncalibrated Mode A speed depends on camera distance and perspective.',
        ),
    summarize(
      'directional_alignment',
      'Flow Directional Alignment',
      'order (0-1)',
      timeline.map((e) => e.flow_order_param ?? null),
      'Order parameter collapses near 0 for equal opposing walkways despite orderly lanes.',
    ),
    summarize(
      'counterflow_disorder',
      'Counterflow & Directional Disorder',
      'ratio (0-1)',
      indSerie('IND_DIVERGENCE'),
      'Polar disorder triggers elevated values on steady opposing streams.',
    ),
    summarize(
      'concentration_slowdown',
      'Concentration & Slowdown Index',
      'index (0-1)',
      indSerie('IND_BOTTLENECK'),
      'Measures visual overlap x slow fraction without physical wall geometry.',
    ),
    summarize(
      'instability_congestion',
      'Flow Instability & Composite Congestion (Experimental)',
      'score (0-1)',
      indSerie('IND_COMBINED_CONGESTION'),
      'EXPERIMENTAL HEURISTIC (32.79% M6 precision): unweighted blend pending human consensus labels.',
    ),
  ];

  const peakExpl = synthesizeFrameExplanation(timeline, peakIdx, fps, sampleRate, isCalibrated, countingMode);
  const limitations = [
    'All 8 behavioral indicators remain experimental heuristics pending independent human consensus labels (PENDING_INDEPENDENT_HUMAN_ANNOTATIONS).',
    isCalibrated ? 'Mode B physical projection assumes flat planar ground geometry.' : 'Mode A pixel proxies depend on camera perspective and exclude physical density/pressure.',
  ];
  if (Math.max(0, peakVal) >= 45) {
    limitations.push('Dense scenes (>=45 pedestrians) experience YOLOv8s occlusion undercounting and foreground speed bias.');
  }

  return {
    artifact_id: job.job_id,
    source_type: 'offline_job',
    generated_at: new Date().toISOString(),
    source_metadata: {
      source_filename: job.source_filename || 'video',
      width: meta?.width ?? 0,
      height: meta?.height ?? 0,
      fps,
      duration_seconds: meta?.duration_seconds ?? 0,
      sample_rate: sampleRate,
    },
    analysis_configuration: {
      counting_mode: countingMode,
      calibration_method: result?.calibration?.calibration_method || 'uncalibrated',
      is_calibrated: isCalibrated,
    },
    executive_summary:
      emptyFrames === timeline.length
        ? `Zero pedestrians detected across ${timeline.length} sampled frames.`
        : `Across ${timeline.length} sampled frames under ${countingMode}, simultaneous headcount averaged ${meanSel.toFixed(1)} and peaked at ${Math.max(0, peakVal)} pedestrians (frame #${peakFrame}).`,
    quantitative_findings: {
      analyzed_frames: timeline.length,
      expected_duration_s: meta?.duration_seconds ?? 0,
      observed_span_s: timeline.length > 1 ? Number((entryTime(timeline[timeline.length - 1], timeline.length - 1, fps, sampleRate) - entryTime(timeline[0], 0, fps, sampleRate)).toFixed(2)) : 0,
      sampling_gaps: gaps,
      insufficient_frames: insufficientFrames,
      empty_frames: emptyFrames,
      counting_mode: countingMode,
      calibration_mode: isCalibrated ? 'PHYSICAL' : 'IMAGE_PROXY',
      mean_selected_headcount: meanSel,
      peak_selected_headcount: Math.max(0, peakVal),
      peak_selected_frame: peakFrame,
      peak_selected_s: Number(peakS.toFixed(2)),
      cumulative_unique_identities: hasUnique ? maxUnique : null,
      note_occupancy_vs_unique: `Peak simultaneous headcount is ${Math.max(0, peakVal)}, distinct from cumulative unique IDs (${hasUnique ? maxUnique : 'N/A'}).`,
    },
    chronological_narrative: [
      `Analyzed ${timeline.length} sampled observations (${insufficientFrames} warmup/incomplete window frames, ${gaps} gap(s) above ${nominalDt.toFixed(2)}s nominal cadence).`,
    ],
    significant_intervals: episodes,
    spatial_findings: spatial,
    chart_insights: chartInsights,
    selected_evidence_frames: peakExpl
      ? [{ role: 'Peak Headcount', sample_index: peakIdx, source_frame_index: peakFrame, timestamp_s: Number(peakS.toFixed(2)), explanation: peakExpl }]
      : [],
    possible_explanations: [
      episodes.length ? 'Elevated indicators may reflect crossing flows, queuing, or localized slowing; inspect timeline frames to verify.' : 'Routine passage without sustained elevated indicators.',
    ],
    investigation_recommendations: [
      isCalibrated ? 'Review any highlighted interval frames alongside video overlay.' : 'Provide Mode B calibration points if physical ped/m² or m/s metrics are required.',
    ],
    reliability_and_limitations: limitations,
    epistemic_notice: 'Measured counts reflect direct detector/tracker outputs; behavioral states are non-safety heuristics requiring visual review.',
  };
}
