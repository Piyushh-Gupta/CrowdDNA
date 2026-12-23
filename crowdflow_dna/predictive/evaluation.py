"""Reproducible leakage-free chronological and cross-sequence forecasting benchmark over MOT20 & PETS2009 GT."""

from __future__ import annotations

from collections import defaultdict
import configparser
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from crowdflow_dna.predictive.forecaster import damped_holt_extrapolate
from crowdflow_dna.predictive.schemas import (
    BaselineModelComparison,
    PredictiveEvaluationReport,
)


def _load_mot_gt_counts(gt_path: Path, *, fps: float, max_frames: int | None = None, step_s: float = 1.0) -> tuple[list[float], list[float]]:
    """Aggregate official pedestrian counts per sampled timestamp from a ground-truth MOT file."""
    frame_counts: dict[int, int] = defaultdict(int)
    min_frame = 10**9
    max_frame = 0
    with gt_path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.strip().split(",")
            if len(parts) < 7:
                continue
            try:
                frame_idx = int(parts[0])
                conf = float(parts[6])
                cls_id = int(parts[7]) if len(parts) >= 8 and parts[7].lstrip("-").isdigit() else 1
            except ValueError:
                continue
            if conf <= 0:
                continue
            if len(parts) >= 8 and cls_id != 1 and cls_id in {2, 7, 8, 12}:
                continue
            frame_counts[frame_idx] += 1
            min_frame = min(min_frame, frame_idx)
            max_frame = max(max_frame, frame_idx)

    if max_frame < min_frame:
        return [], []
    if max_frames is not None:
        max_frame = min(max_frame, min_frame + max_frames - 1)

    stride = max(1, int(round(fps * step_s)))
    ts_vals: list[float] = []
    y_vals: list[float] = []
    for f in range(min_frame, max_frame + 1, stride):
        ts_vals.append(round((f - min_frame) / fps, 4))
        y_vals.append(float(frame_counts.get(f, 0)))
    return ts_vals, y_vals


def discover_authentic_sequences(workspace_root: Path | None = None) -> dict[str, tuple[list[float], list[float]]]:
    """Discover real MOT20 and PETS2009 ground-truth sequences on local disk without downloading."""
    root = workspace_root or Path.cwd()
    sequences: dict[str, tuple[list[float], list[float]]] = {}

    mot_candidates = [
        Path(r"C:\Users\piyus\Downloads\MOT20\MOT20\train"),
        root / "data" / "raw" / "mot20" / "train",
    ]
    for base in mot_candidates:
        if not base.is_dir():
            continue
        for seq_dir in sorted(base.iterdir()):
            seq_name = seq_dir.name
            if seq_name in sequences:
                continue
            gt_path = seq_dir / "gt" / "gt.txt"
            ini_path = seq_dir / "seqinfo.ini"
            if gt_path.is_file() and ini_path.is_file():
                parser = configparser.ConfigParser()
                parser.read(ini_path, encoding="utf-8")
                fps = float(parser["Sequence"].get("frameRate", "25")) if "Sequence" in parser else 25.0
                seq_len = int(parser["Sequence"].get("seqLength", "0")) if "Sequence" in parser else None
                ts, ys = _load_mot_gt_counts(gt_path, fps=fps, max_frames=seq_len or None, step_s=1.0)
                if len(ys) >= 16:
                    sequences[seq_name] = (ts, ys)

    pets_gt = root / "data" / "raw" / "pets2009" / "gt" / "gt.txt"
    if pets_gt.is_file():
        ts, ys = _load_mot_gt_counts(pets_gt, fps=7.0, step_s=1.0)
        if len(ys) >= 16:
            sequences["PETS2009-S2L1"] = (ts, ys)

    return sequences


def _smape(y_true: list[float], y_pred: list[float]) -> float | None:
    if not y_true:
        return None
    terms: list[float] = []
    for yt, yp in zip(y_true, y_pred):
        denom = abs(yt) + abs(yp)
        terms.append(0.0 if denom < 1e-9 else (200.0 * abs(yt - yp) / denom))
    return round(statistics.fmean(terms), 2)


def _ols_damped_pred(ts_hist: list[float], y_hist: list[float], k_steps: int, step_s: float) -> float:
    tail_t = ts_hist[-min(len(ts_hist), 10) :]
    tail_y = y_hist[-min(len(y_hist), 10) :]
    t_end = tail_t[-1]
    xs = [t - t_end for t in tail_t]
    mx = statistics.fmean(xs)
    my = statistics.fmean(tail_y)
    den = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, tail_y)) / den if den > 1e-9 else 0.0
    level = my - slope * mx
    phi = 0.85
    accum = sum((phi**j) * step_s for j in range(1, k_steps + 1))
    return max(0.0, level + slope * accum)


def _fit_ridge_ar(
    train_sequences: list[tuple[list[float], list[float]]],
    *,
    lags: int = 5,
    k_steps: int = 5,
    l2: float = 5.0,
) -> tuple[np.ndarray, float] | None:
    """Fit a regularized linear autoregressive model on lag differences predicting delta y_{t+k} - y_t."""
    X_rows: list[list[float]] = []
    y_targets: list[float] = []
    for _, ys in train_sequences:
        if len(ys) <= lags + k_steps:
            continue
        for idx in range(lags, len(ys) - k_steps):
            y_cur = ys[idx]
            diffs = [ys[idx - j] - ys[idx - j - 1] for j in range(lags)]
            slope_recent = (ys[idx] - ys[idx - lags + 1]) / max(1, lags - 1)
            X_rows.append([1.0, *diffs, slope_recent])
            y_targets.append(ys[idx + k_steps] - y_cur)
    if len(X_rows) < 20:
        return None
    X = np.asarray(X_rows, dtype=np.float64)
    y = np.asarray(y_targets, dtype=np.float64)
    reg = np.eye(X.shape[1], dtype=np.float64) * l2
    reg[0, 0] = 0.0  # Do not penalize intercept
    weights = np.linalg.solve(X.T @ X + reg, X.T @ y)
    # Estimate training residual std for empirical prediction interval
    res = np.abs(y - X @ weights)
    q80 = float(np.quantile(res, 0.80))
    return weights, max(1.0, q80)


def _score_model_on_series(
    model_name: str,
    split_kind: str,
    sequence_id: str,
    ts_vals: list[float],
    y_vals: list[float],
    *,
    horizon_s: float,
    step_s: float = 1.0,
    min_train_fraction: float = 0.5,
    ridge_model: tuple[np.ndarray, float] | None = None,
) -> BaselineModelComparison:
    k_steps = max(1, int(round(horizon_s / step_s)))
    start_idx = max(10, int(len(y_vals) * min_train_fraction))
    end_idx = len(y_vals) - k_steps
    if end_idx <= start_idx:
        return BaselineModelComparison(
            model_name=model_name,
            split_kind=split_kind,  # type: ignore[arg-type]
            sequence_id=sequence_id,
            horizon_s=horizon_s,
            n_samples=0,
            mae=None,
            rmse=None,
            smape_pct=None,
            pi80_coverage_pct=None,
            pi95_coverage_pct=None,
        )

    y_true: list[float] = []
    y_pred: list[float] = []
    cov80_hits = 0
    cov95_hits = 0
    prior_errors: list[float] = []

    for idx in range(start_idx, end_idx):
        hist_t = ts_vals[: idx + 1]
        hist_y = y_vals[: idx + 1]
        target = y_vals[idx + k_steps]

        if model_name == "last_value_persistence":
            pred = max(0.0, hist_y[-1])
        elif model_name == "damped_linear_trend":
            pred = _ols_damped_pred(hist_t, hist_y, k_steps, step_s)
        elif model_name == "damped_holt_conformal":
            preds, _, _ = damped_holt_extrapolate(hist_t, hist_y, horizon_steps=k_steps, step_s=step_s)
            pred = preds[-1]
        elif model_name == "ridge_ar_lags" and ridge_model is not None:
            weights, _ = ridge_model
            lags = 5
            diffs = [hist_y[-1 - j] - hist_y[-2 - j] for j in range(lags)]
            slope_recent = (hist_y[-1] - hist_y[-lags]) / max(1, lags - 1)
            feat = np.asarray([1.0, *diffs, slope_recent], dtype=np.float64)
            pred = max(0.0, hist_y[-1] + float(feat @ weights))
        else:
            pred = max(0.0, hist_y[-1])

        # Causal conformal width estimated strictly from earlier residuals in the held-out stream
        if len(prior_errors) >= 5:
            s_err = sorted(prior_errors)
            w80 = s_err[min(len(s_err) - 1, int(0.80 * (len(s_err) - 1)))]
            w95 = s_err[min(len(s_err) - 1, int(0.95 * (len(s_err) - 1)))]
        else:
            w80 = max(2.0, 0.15 * max(hist_y[-1], 1.0))
            w95 = max(3.5, 0.25 * max(hist_y[-1], 1.0))

        if target >= max(0.0, pred - w80) and target <= pred + w80:
            cov80_hits += 1
        if target >= max(0.0, pred - w95) and target <= pred + w95:
            cov95_hits += 1

        # Record realized error only AFTER horizon k_steps would have elapsed in online order
        y_true.append(target)
        y_pred.append(pred)
        if idx - start_idx >= k_steps:
            lag_idx = idx - k_steps - start_idx
            prior_errors.append(abs(y_true[lag_idx] - y_pred[lag_idx]))

    n = len(y_true)
    abs_errs = [abs(a - b) for a, b in zip(y_true, y_pred)]
    sq_errs = [(a - b) ** 2 for a, b in zip(y_true, y_pred)]
    return BaselineModelComparison(
        model_name=model_name,
        split_kind=split_kind,  # type: ignore[arg-type]
        sequence_id=sequence_id,
        horizon_s=horizon_s,
        n_samples=n,
        mae=round(statistics.fmean(abs_errs), 3),
        rmse=round(math.sqrt(statistics.fmean(sq_errs)), 3),
        smape_pct=_smape(y_true, y_pred),
        pi80_coverage_pct=round(100.0 * cov80_hits / n, 1),
        pi95_coverage_pct=round(100.0 * cov95_hits / n, 1),
    )


def run_predictive_benchmark(
    *,
    workspace_root: Path | None = None,
    output_path: Path | None = None,
    horizons_s: tuple[float, ...] = (5.0, 10.0, 15.0),
) -> PredictiveEvaluationReport:
    """Run reproducible chronological holdout & leave-one-sequence-out benchmarks on real GT data."""
    sequences = discover_authentic_sequences(workspace_root)
    results: list[BaselineModelComparison] = []
    step_s = 1.0

    # 1. Within-sequence chronological 50%/50% holdout for statistical baselines
    for seq_id, (ts_vals, y_vals) in sorted(sequences.items()):
        for h_s in horizons_s:
            for model in ("last_value_persistence", "damped_linear_trend", "damped_holt_conformal"):
                row = _score_model_on_series(
                    model,
                    "chronological_holdout",
                    seq_id,
                    ts_vals,
                    y_vals,
                    horizon_s=h_s,
                    step_s=step_s,
                )
                if row.n_samples > 0:
                    results.append(row)

    # 2. Cross-sequence Leave-One-Sequence-Out (LOSO) evaluation comparing ML Ridge AR lags vs baselines
    seq_items = sorted(sequences.items())
    if len(seq_items) >= 2:
        for seq_id, (ts_vals, y_vals) in seq_items:
            train_others = [pair for sid, pair in seq_items if sid != seq_id]
            for h_s in horizons_s:
                k_steps = max(1, int(round(h_s / step_s)))
                ridge = _fit_ridge_ar(train_others, lags=5, k_steps=k_steps)
                if ridge is not None:
                    row = _score_model_on_series(
                        "ridge_ar_lags",
                        "leave_one_sequence_out",
                        seq_id,
                        ts_vals,
                        y_vals,
                        horizon_s=h_s,
                        step_s=step_s,
                        ridge_model=ridge,
                    )
                    if row.n_samples > 0:
                        results.append(row)

    # Aggregate weighted averages across sequences per model
    by_model: dict[str, list[BaselineModelComparison]] = defaultdict(list)
    for row in results:
        by_model[row.model_name].append(row)

    aggregate: dict[str, dict[str, float | int | None]] = {}
    for m_name, rows in sorted(by_model.items()):
        tot_n = sum(r.n_samples for r in rows)
        if tot_n == 0:
            continue
        aggregate[m_name] = {
            "total_samples": tot_n,
            "mean_mae": round(sum((r.mae or 0.0) * r.n_samples for r in rows) / tot_n, 3),
            "mean_rmse": round(sum((r.rmse or 0.0) * r.n_samples for r in rows) / tot_n, 3),
            "mean_smape_pct": round(sum((r.smape_pct or 0.0) * r.n_samples for r in rows) / tot_n, 2),
            "mean_pi80_coverage_pct": round(
                sum((r.pi80_coverage_pct or 0.0) * r.n_samples for r in rows) / tot_n, 1
            ),
            "mean_pi95_coverage_pct": round(
                sum((r.pi95_coverage_pct or 0.0) * r.n_samples for r in rows) / tot_n, 1
            ),
        }

    report = PredictiveEvaluationReport(
        generated_at=time.time(),
        ground_truth_sources=sorted(sequences.keys()),
        step_s=step_s,
        horizons_s=list(horizons_s),
        total_evaluation_windows=sum(r.n_samples for r in results),
        methodology_notes=[
            "Evaluated exclusively on authentic MOT20 and PETS2009 pedestrian ground-truth trajectories sampled at 1.0 Hz.",
            "Chronological holdout uses the trailing 50% of each sequence as strict future evaluation windows with causal online conformal residual intervals.",
            "Leave-one-sequence-out (LOSO) trains the Ridge autoregressive lag model strictly on held-in sequences and evaluates on the unseen target sequence.",
            "No synthetic risk labels or circular threshold-derived labels are used.",
        ],
        limitations=[
            "Ground-truth sequences validate count-horizon forecasting accuracy only; real-world panic, injury, and behavioral warning validity remain unverified without external human annotations.",
            "Existing GNN/TCN/XGBoost classifiers output experimental categorical flow regimes tied to unvalidated Fruin thresholds and are not repurposed as validated predictors.",
        ],
        aggregate_by_model=aggregate,
        results=results,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
    return report
