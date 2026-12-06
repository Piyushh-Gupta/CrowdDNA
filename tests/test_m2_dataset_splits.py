"""Unit tests for leakage-free M2 dataset splitting and sliding window generation."""

import numpy as np
from training.prepare_m2_datasets import M2DatasetPreparer


def test_leakage_free_sequence_splitting() -> None:
    preparer = M2DatasetPreparer(train_ratio=0.7, val_ratio=0.15, random_seed=42)
    sequence_ids = [f"run_{i:03d}" for i in range(100)]
    
    splits = preparer.split_sequence_ids(sequence_ids)
    assert len(splits) == 100
    
    train_ids = [s for s, sp in splits.items() if sp == "train"]
    val_ids = [s for s, sp in splits.items() if sp == "val"]
    test_ids = [s for s, sp in splits.items() if sp == "test"]
    
    assert len(train_ids) == 70
    assert len(val_ids) == 15
    assert len(test_ids) == 15
    
    # Crucial assertion: completely disjoint sets!
    assert set(train_ids).isdisjoint(set(val_ids))
    assert set(train_ids).isdisjoint(set(test_ids))
    assert set(val_ids).isdisjoint(set(test_ids))


def test_sliding_window_decomposition() -> None:
    preparer = M2DatasetPreparer(window_size=10, stride=5)
    
    # Create 30 timesteps of 4 pedestrians
    T = 30
    positions = np.zeros((T, 4, 2), dtype=np.float32)
    velocities = np.ones((T, 4, 2), dtype=np.float32) * 1.2
    
    windows = preparer.extract_windows_from_trajectory(
        sequence_id="seq_test_01",
        positions=positions,
        velocities=velocities,
        split="test",
        is_metric=True,
    )
    
    # With T=30, window=10, stride=5: starts are 0, 5, 10, 15, 20 (5 windows)
    assert len(windows) == 5
    assert windows[0].start_frame == 0
    assert windows[0].end_frame == 10
    assert windows[0].features.shape == (12,)
    assert windows[0].split == "test"
    assert windows[0].source_sequence_id == "seq_test_01"
