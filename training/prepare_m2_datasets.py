"""M2 dataset preparation, sliding-window generation, and leakage-free splitting module."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from crowdflow_dna.features.feature_extractor import (
    CrowdFeatureExtractor,
)
from crowdflow_dna.model.baseline_rules import FruinBaselineClassifier, FruinConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WindowSample:
    """A single 10-frame sliding window sample ready for model training."""
    window_id: str
    source_sequence_id: str
    start_frame: int
    end_frame: int
    features: np.ndarray        # shape (12,) float32
    label: int                  # 0: Safe, 1: Congesting, 2: Severe Gridlock
    label_name: str             # "Safe", "Congesting", "Severe Gridlock"
    split: str                  # "train", "val", "test"


class M2DatasetPreparer:
    """Generates leakage-free sliding window dataset partitions from trajectories."""

    def __init__(
        self,
        window_size: int = 10,
        stride: int = 5,
        measurement_area_m2: float = 100.0,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        random_seed: int = 42,
    ) -> None:
        self.window_size = window_size
        self.stride = stride
        self.feature_extractor = CrowdFeatureExtractor(measurement_area_m2=measurement_area_m2)
        self.classifier = FruinBaselineClassifier(FruinConfig(temporal_smoothing_window=1))
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.random_seed = random_seed

    def split_sequence_ids(self, sequence_ids: Sequence[str]) -> dict[str, str]:
        """Assigns each unique sequence_id to train, val, or test partition.

        Guarantees zero frame overlap across splits.
        """
        rng = np.random.default_rng(self.random_seed)
        unique_ids = sorted(list(set(sequence_ids)))
        rng.shuffle(unique_ids)

        n = len(unique_ids)
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)

        splits: dict[str, str] = {}
        for i, seq_id in enumerate(unique_ids):
            if i < n_train:
                splits[seq_id] = "train"
            elif i < n_train + n_val:
                splits[seq_id] = "val"
            else:
                splits[seq_id] = "test"

        return splits

    def extract_windows_from_trajectory(
        self,
        sequence_id: str,
        positions: np.ndarray,      # (T, N, 2)
        velocities: np.ndarray,     # (T, N, 2)
        split: str = "train",
        is_metric: bool = True,
    ) -> list[WindowSample]:
        """Decomposes a full trajectory sequence into 10-frame sliding windows."""
        T = len(positions)
        samples: list[WindowSample] = []

        if T < self.window_size:
            return samples

        for start in range(0, T - self.window_size + 1, self.stride):
            end = start + self.window_size
            pos_win = [positions[t] for t in range(start, end)]
            vel_win = [velocities[t] for t in range(start, end)]

            features = self.feature_extractor.extract_from_window(
                pos_win, vel_win, is_metric_calibrated=is_metric
            )
            pred = self.classifier.classify_features(features, is_metric_calibrated=is_metric)

            sample = WindowSample(
                window_id=f"{sequence_id}_w{start:04d}_{end:04d}",
                source_sequence_id=sequence_id,
                start_frame=start,
                end_frame=end,
                features=features.to_array(),
                label=pred.predicted_class,
                label_name=pred.label,
                split=split,
            )
            samples.append(sample)

        return samples
