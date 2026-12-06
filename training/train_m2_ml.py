"""Training pipeline script for ConventionalCrowdClassifier (Random Forest)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from crowdflow_dna.model.baseline_ml import ConventionalCrowdClassifier, MLModelConfig
from training.prepare_m2_datasets import M2DatasetPreparer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("crowdflow.train_m2_ml")


def train_conventional_model(
    output_path: str = "models/crowddna_rf_v1.joblib",
    n_estimators: int = 50,
    max_depth: int = 6,
    random_seed: int = 42,
) -> dict[str, float]:
    """Trains and exports the Random Forest crowd classifier baseline."""
    logger.info("Initializing synthetic trajectory data preparation...")
    preparer = M2DatasetPreparer(random_seed=random_seed)

    # Generate synthetic diverse trajectory sequences for training
    from training.simulate_data import ScenarioFactory, SimulationRunner

    runner = SimulationRunner()
    scenarios = ScenarioFactory.build_all()  # Safe, Congesting, Critical

    all_windows = []
    seq_counter = 0

    for sc in scenarios:
        # Run 5 simulations per scenario to generate training windows
        for s in range(5):
            seq_id = f"{sc.risk_class.lower()}_{s:03d}"
            pos, vel = runner.run(sc, seed=random_seed + s, num_timesteps=60)
            windows = preparer.extract_windows_from_trajectory(
                sequence_id=seq_id,
                positions=pos,
                velocities=vel,
                split="train" if s < 4 else "test",
                is_metric=True,
            )
            all_windows.extend(windows)
            seq_counter += 1

    train_windows = [w for w in all_windows if w.split == "train"]
    test_windows = [w for w in all_windows if w.split == "test"]

    X_train = np.array([w.features for w in train_windows], dtype=np.float32)
    y_train = np.array([w.label for w in train_windows], dtype=np.int64)

    X_test = np.array([w.features for w in test_windows], dtype=np.float32)
    y_test = np.array([w.label for w in test_windows], dtype=np.int64)

    logger.info(
        "Extracted %d train windows and %d test windows across %d sequences.",
        len(X_train),
        len(X_test),
        seq_counter,
    )

    clf = ConventionalCrowdClassifier(
        config=MLModelConfig(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_seed,
        )
    )
    clf.fit(X_train, y_train)

    train_preds = clf.model.predict(X_train)
    test_preds = clf.model.predict(X_test)

    from sklearn.metrics import accuracy_score, f1_score

    train_acc = float(accuracy_score(y_train, train_preds))
    test_acc = float(accuracy_score(y_test, test_preds))
    test_f1 = float(f1_score(y_test, test_preds, average="macro", zero_division=0))

    metrics = {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "test_macro_f1": test_f1,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
    }
    logger.info("Training complete. Metrics: %s", metrics)

    out_file = Path(output_path)
    clf.save(out_file)

    meta_file = out_file.with_suffix(".json")
    with open(meta_file, "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    train_conventional_model()
