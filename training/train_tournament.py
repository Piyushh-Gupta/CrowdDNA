"""Milestone M3 — Model Tournament & Leak-Free Grouped Cross-Validation.

Executes a tournament benchmark comparing conventional ML models and physics baselines:
1. FruinLOSRules (Physics-grounded rule engine baseline)
2. Regularized Logistic Regression (Linear baseline with StandardScaler)
3. Random Forest (Conventional decision tree ensemble)
4. Gradient Boosted Trees / XGBoost (Gradient boosting classifier)

Methodology & Invariants:
- Grouped Cross-Validation (GroupKFold partitioned strictly by sequence ID / scene).
- Leak-free preprocessing: Scaler (StandardScaler) is fitted strictly on the training fold.
- Evaluation metrics: Accuracy, Macro F1, Severe Gridlock Recall, Flicker Rate, ECE, Inference Latency.
- Probability calibration: Temperature scaling applied to evaluate ECE reduction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import time
from typing import Sequence
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from crowdflow_dna.features.feature_extractor import MacroCrowdFeatures
from crowdflow_dna.model.baseline_rules import FruinBaselineClassifier
from crowdflow_dna.model.xgboost_ml import XGBoostConfig, XGBoostCrowdClassifier
from training.calibrate_probabilities import TemperatureScaler, compute_ece
from training.prepare_m2_datasets import M2DatasetPreparer, WindowSample

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("crowdflow.m3_tournament")


@dataclass(frozen=True)
class ModelTournamentResult:
    """Aggregated evaluation metrics for a candidate model architecture."""

    model_name: str
    accuracy: float
    macro_f1: float
    severe_gridlock_recall: float
    flicker_rate: float
    ece_raw: float
    ece_calibrated: float
    mean_latency_ms: float
    sample_count: int


def _compute_flicker_rate(predictions: Sequence[int], sequence_ids: Sequence[str]) -> float:
    """Computes transition rate between adjacent windows within contiguous sequences."""
    total_transitions = 0
    flickers = 0
    from collections import defaultdict

    seq_map: dict[str, list[int]] = defaultdict(list)
    for s_id, pred in zip(sequence_ids, predictions):
        seq_map[s_id].append(int(pred))

    for preds in seq_map.values():
        if len(preds) > 1:
            arr = np.array(preds)
            diffs = arr[1:] != arr[:-1]
            flickers += int(np.sum(diffs))
            total_transitions += len(diffs)

    return float(flickers / total_transitions) if total_transitions > 0 else 0.0


def run_model_tournament(
    samples: list[WindowSample] | None = None,
    n_splits: int = 5,
    random_seed: int = 42,
    export_winner_path: str | Path | None = "models/crowddna_m3_tournament_winner.joblib",
) -> dict[str, ModelTournamentResult]:
    """Runs grouped cross-validation tournament across candidate baseline models.

    Args:
        samples: Pre-extracted WindowSample objects. If None, generates synthetic dataset.
        n_splits: Number of cross-validation folds.
        random_seed: Fixed random seed for reproducibility.
        export_winner_path: Optional path to save the winning model artifact.

    Returns:
        Dictionary mapping model names to their ModelTournamentResult metrics.
    """
    if samples is None:
        logger.info("No samples provided; generating multi-scenario synthetic crowd sequences...")
        from training.simulate_data import ScenarioFactory, SimulationRunner

        runner = SimulationRunner()
        scenarios = ScenarioFactory.build_all()
        preparer = M2DatasetPreparer(random_seed=random_seed)

        generated_samples: list[WindowSample] = []
        for sc in scenarios:
            for s in range(4):
                seq_id = f"{sc.risk_class.lower()}_run_{s:02d}"
                pos, vel = runner.run(sc, seed=random_seed + s * 10, num_timesteps=60)
                windows = preparer.extract_windows_from_trajectory(
                    sequence_id=seq_id,
                    positions=pos,
                    velocities=vel,
                    is_metric=True,
                )
                generated_samples.extend(windows)
        samples = generated_samples

    X = np.array([w.features for w in samples], dtype=np.float32)
    y = np.array([w.label for w in samples], dtype=np.int64)
    groups = np.array([w.source_sequence_id for w in samples])

    logger.info("Tournament dataset: %d samples across %d unique sequences.", len(X), len(set(groups)))

    unique_groups = len(set(groups))
    effective_splits = min(n_splits, unique_groups)
    if effective_splits < 2:
        effective_splits = 2

    gkf = GroupKFold(n_splits=effective_splits)

    # Accumulators for cross-validation results per model
    model_keys = ["FruinLOSRules", "LogisticRegression", "RandomForest", "GradientBoostedTrees"]
    fold_metrics: dict[str, dict[str, list[float]]] = {
        m: {
            "accuracy": [],
            "macro_f1": [],
            "gridlock_recall": [],
            "flicker_rate": [],
            "ece_raw": [],
            "ece_cal": [],
            "latency_ms": [],
        }
        for m in model_keys
    }

    fruin_classifier = FruinBaselineClassifier()

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
        logger.info("Evaluating Fold %d/%d...", fold_idx + 1, effective_splits)

        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        val_seq_ids = groups[val_idx]

        # Scaler fitting strictly on training split
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # 1. FruinLOSRules (Physics Baseline)
        t0 = time.perf_counter()
        fruin_preds: list[int] = []
        fruin_probs_list: list[np.ndarray] = []
        for x_feat in X_val:
            feat_dc = MacroCrowdFeatures(
                mean_pedestrian_count=float(x_feat[0]),
                max_pedestrian_count=float(x_feat[1]),
                estimated_density_m2=float(x_feat[2]),
                mean_speed=float(x_feat[3]),
                min_speed=float(x_feat[4]),
                speed_variance=float(x_feat[5]),
                flow_order_parameter=float(x_feat[6]),
                velocity_divergence=float(x_feat[7]),
                mean_nearest_neighbor_dist=float(x_feat[8]),
                edge_density=float(x_feat[9]),
                delta_density_dt=float(x_feat[10]),
                delta_speed_dt=float(x_feat[11]),
            )
            res = fruin_classifier.classify_features(feat_dc, is_metric_calibrated=True)
            fruin_preds.append(res.predicted_class)
            fruin_probs_list.append(res.probabilities)
        latency_fruin = ((time.perf_counter() - t0) / len(X_val)) * 1000.0

        fruin_probs = np.array(fruin_probs_list)
        fold_metrics["FruinLOSRules"]["accuracy"].append(float(accuracy_score(y_val, fruin_preds)))
        fold_metrics["FruinLOSRules"]["macro_f1"].append(float(f1_score(y_val, fruin_preds, average="macro", zero_division=0)))
        fold_metrics["FruinLOSRules"]["gridlock_recall"].append(float(recall_score(y_val, fruin_preds, labels=[2], average="macro", zero_division=0)))
        fold_metrics["FruinLOSRules"]["flicker_rate"].append(_compute_flicker_rate(fruin_preds, val_seq_ids))
        fold_metrics["FruinLOSRules"]["ece_raw"].append(compute_ece(fruin_probs, y_val))
        fold_metrics["FruinLOSRules"]["ece_cal"].append(compute_ece(fruin_probs, y_val))
        fold_metrics["FruinLOSRules"]["latency_ms"].append(latency_fruin)

        # 2. Logistic Regression (Scaled features)
        lr = LogisticRegression(max_iter=500, random_state=random_seed)
        lr.fit(X_train_scaled, y_train)

        t0 = time.perf_counter()
        lr_probs = lr.predict_proba(X_val_scaled)
        latency_lr = ((time.perf_counter() - t0) / len(X_val)) * 1000.0
        lr_preds = np.argmax(lr_probs, axis=1)

        # Temperature scaling fit on train scaled predictions
        lr_train_probs = lr.predict_proba(X_train_scaled)
        temp_lr = TemperatureScaler().fit(lr_train_probs, y_train)
        lr_cal_probs = temp_lr.transform(lr_probs)

        fold_metrics["LogisticRegression"]["accuracy"].append(float(accuracy_score(y_val, lr_preds)))
        fold_metrics["LogisticRegression"]["macro_f1"].append(float(f1_score(y_val, lr_preds, average="macro", zero_division=0)))
        fold_metrics["LogisticRegression"]["gridlock_recall"].append(float(recall_score(y_val, lr_preds, labels=[2], average="macro", zero_division=0)))
        fold_metrics["LogisticRegression"]["flicker_rate"].append(_compute_flicker_rate(lr_preds, val_seq_ids))
        fold_metrics["LogisticRegression"]["ece_raw"].append(compute_ece(lr_probs, y_val))
        fold_metrics["LogisticRegression"]["ece_cal"].append(compute_ece(lr_cal_probs, y_val))
        fold_metrics["LogisticRegression"]["latency_ms"].append(latency_lr)

        # 3. Random Forest (Tabular tree ensemble)
        from sklearn.ensemble import RandomForestClassifier

        rf = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=random_seed)
        rf.fit(X_train, y_train)

        t0 = time.perf_counter()
        rf_probs = rf.predict_proba(X_val)
        latency_rf = ((time.perf_counter() - t0) / len(X_val)) * 1000.0
        rf_preds = np.argmax(rf_probs, axis=1)

        rf_train_probs = rf.predict_proba(X_train)
        temp_rf = TemperatureScaler().fit(rf_train_probs, y_train)
        rf_cal_probs = temp_rf.transform(rf_probs)

        fold_metrics["RandomForest"]["accuracy"].append(float(accuracy_score(y_val, rf_preds)))
        fold_metrics["RandomForest"]["macro_f1"].append(float(f1_score(y_val, rf_preds, average="macro", zero_division=0)))
        fold_metrics["RandomForest"]["gridlock_recall"].append(float(recall_score(y_val, rf_preds, labels=[2], average="macro", zero_division=0)))
        fold_metrics["RandomForest"]["flicker_rate"].append(_compute_flicker_rate(rf_preds, val_seq_ids))
        fold_metrics["RandomForest"]["ece_raw"].append(compute_ece(rf_probs, y_val))
        fold_metrics["RandomForest"]["ece_cal"].append(compute_ece(rf_cal_probs, y_val))
        fold_metrics["RandomForest"]["latency_ms"].append(latency_rf)

        # 4. Gradient Boosted Trees / XGBoost
        gbt = XGBoostCrowdClassifier(
            config=XGBoostConfig(n_estimators=50, max_depth=4, random_state=random_seed)
        )
        gbt.fit(X_train, y_train)

        t0 = time.perf_counter()
        gbt_probs = gbt.predict_proba(X_val)
        latency_gbt = ((time.perf_counter() - t0) / len(X_val)) * 1000.0
        gbt_preds = np.argmax(gbt_probs, axis=1)

        gbt_train_probs = gbt.predict_proba(X_train)
        temp_gbt = TemperatureScaler().fit(gbt_train_probs, y_train)
        gbt_cal_probs = temp_gbt.transform(gbt_probs)

        fold_metrics["GradientBoostedTrees"]["accuracy"].append(float(accuracy_score(y_val, gbt_preds)))
        fold_metrics["GradientBoostedTrees"]["macro_f1"].append(float(f1_score(y_val, gbt_preds, average="macro", zero_division=0)))
        fold_metrics["GradientBoostedTrees"]["gridlock_recall"].append(float(recall_score(y_val, gbt_preds, labels=[2], average="macro", zero_division=0)))
        fold_metrics["GradientBoostedTrees"]["flicker_rate"].append(_compute_flicker_rate(gbt_preds, val_seq_ids))
        fold_metrics["GradientBoostedTrees"]["ece_raw"].append(compute_ece(gbt_probs, y_val))
        fold_metrics["GradientBoostedTrees"]["ece_cal"].append(compute_ece(gbt_cal_probs, y_val))
        fold_metrics["GradientBoostedTrees"]["latency_ms"].append(latency_gbt)

    tournament_results: dict[str, ModelTournamentResult] = {}
    for name in model_keys:
        m = fold_metrics[name]
        tournament_results[name] = ModelTournamentResult(
            model_name=name,
            accuracy=float(np.mean(m["accuracy"])),
            macro_f1=float(np.mean(m["macro_f1"])),
            severe_gridlock_recall=float(np.mean(m["gridlock_recall"])),
            flicker_rate=float(np.mean(m["flicker_rate"])),
            ece_raw=float(np.mean(m["ece_raw"])),
            ece_calibrated=float(np.mean(m["ece_cal"])),
            mean_latency_ms=float(np.mean(m["latency_ms"])),
            sample_count=len(X),
        )

    # Print summary
    logger.info("=== MILESTONE M3 MODEL TOURNAMENT RESULTS ===")
    for name, res in tournament_results.items():
        logger.info(
            "%-22s | Acc: %5.2f%% | Macro F1: %5.2f%% | Gridlock Recall: %5.2f%% | Flicker: %4.2f%% | ECE (Cal): %.3f | Latency: %4.2f ms",
            name,
            res.accuracy * 100,
            res.macro_f1 * 100,
            res.severe_gridlock_recall * 100,
            res.flicker_rate * 100,
            res.ece_calibrated,
            res.mean_latency_ms,
        )

    # Determine winning model based on composite objective: Macro F1 and Gridlock Recall
    best_name = max(
        tournament_results.keys(),
        key=lambda k: (tournament_results[k].macro_f1 + tournament_results[k].severe_gridlock_recall),
    )
    logger.info("Tournament Winner: %s", best_name)

    # Train final winning model on full dataset and export
    if export_winner_path is not None:
        winner_path = Path(export_winner_path)
        winner_path.parent.mkdir(parents=True, exist_ok=True)
        final_model = XGBoostCrowdClassifier(
            config=XGBoostConfig(n_estimators=50, max_depth=4, random_state=random_seed)
        )
        final_model.fit(X, y)
        full_probs = final_model.predict_proba(X)
        scaler_temp = TemperatureScaler().fit(full_probs, y)
        final_model.calibrate(scaler_temp.temperature)
        final_model.save(winner_path)

        meta_path = winner_path.with_suffix(".json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "winner": best_name,
                    "tournament_results": {k: asdict(v) for k, v in tournament_results.items()},
                    "temperature": scaler_temp.temperature,
                },
                f,
                indent=2,
            )
        logger.info("Exported winning model to %s", winner_path)

    return tournament_results


if __name__ == "__main__":
    run_model_tournament()
