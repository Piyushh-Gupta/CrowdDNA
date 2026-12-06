"""Unit tests for the scientific statistical testing subsystem.

Verifies:
1. ExpectedCalibrationError (ECE) computation, uniform and quantile binning.
2. BlockBootstrapper confidence intervals for Macro F1, Severe Recall, and ECE.
3. SubsampledMcNemarTest with Edwards' correction, exact binomial, and multi-offset testing.
"""

from __future__ import annotations

import numpy as np
import pytest

from crowdflow_dna.evaluation.statistical_tests import (
    BlockBootstrapper,
    ExpectedCalibrationError,
    SubsampledMcNemarTest,
)


class TestExpectedCalibrationError:
    """Tests for ExpectedCalibrationError (ECE) and MCE diagnostics."""

    def test_perfect_calibration_produces_zero_ece(self) -> None:
        """Verifies that completely accurate confidences yield near-zero ECE."""
        calc = ExpectedCalibrationError(num_bins=5)
        # 100 samples with 1.0 confidence on correct predictions
        y_true = np.zeros(100, dtype=int)
        y_prob = np.zeros((100, 3))
        y_prob[:, 0] = 1.0  # Class 0 with 100% confidence, 100% accurate

        res = calc.compute(y_true, y_prob)
        assert res.ece == 0.0
        assert res.mce == 0.0

    def test_overconfident_uncalibrated_produces_high_ece(self) -> None:
        """Verifies that 100% confidence on completely incorrect predictions yields ECE ~ 1.0."""
        calc = ExpectedCalibrationError(num_bins=5)
        y_true = np.zeros(100, dtype=int)
        y_prob = np.zeros((100, 3))
        y_prob[:, 1] = 0.99  # Class 1 with 99% confidence, but true is Class 0 (0% accurate)

        res = calc.compute(y_true, y_prob)
        assert res.ece >= 0.98
        assert res.mce >= 0.98

    def test_1d_binary_confidence_support(self) -> None:
        """Verifies 1D confidence array evaluation."""
        calc = ExpectedCalibrationError(num_bins=5)
        y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        # Confidences: 0.8 for positives (all correct), 0.2 for negatives (all correct)
        # Accuracies: (0.8 >= 0.5) == 1 (correct), (0.2 >= 0.5) == 0 (correct)
        confidences = np.array([0.8, 0.8, 0.8, 0.8, 0.2, 0.2, 0.2, 0.2])

        res = calc.compute(y_true, confidences)
        assert res.ece <= 0.3
        assert len(res.bin_counts) == 5

    def test_quantile_strategy_partitions_bins(self) -> None:
        """Verifies quantile binning execution."""
        calc = ExpectedCalibrationError(num_bins=4, strategy="quantile")
        rng = np.random.RandomState(42)
        y_true = rng.randint(0, 3, size=200)
        y_prob = rng.dirichlet(alpha=[1, 1, 1], size=200)

        res = calc.compute(y_true, y_prob)
        assert res.ece >= 0.0
        assert len(res.bin_edges) == 5

    def test_invalid_arguments_raise_errors(self) -> None:
        """Verifies error handling on invalid parameters or inputs."""
        with pytest.raises(ValueError, match="num_bins must be >= 2"):
            ExpectedCalibrationError(num_bins=1)

        with pytest.raises(ValueError, match="strategy must be 'uniform' or 'quantile'"):
            ExpectedCalibrationError(strategy="invalid_strat")

        calc = ExpectedCalibrationError()
        with pytest.raises(ValueError, match="empty targets"):
            calc.compute([], np.array([]))

        with pytest.raises(ValueError, match="Length mismatch"):
            calc.compute([0, 1], np.array([[0.5, 0.5]]))


class TestBlockBootstrapper:
    """Tests for temporal block bootstrapping and confidence interval estimation."""

    def test_bootstrap_point_estimate_and_intervals(self) -> None:
        """Verifies point estimate alignment and valid confidence interval bounds."""
        boot = BlockBootstrapper(block_size=5, n_bootstraps=100, confidence_level=0.95, random_seed=42)
        rng = np.random.RandomState(42)

        # Generate synthetic correlated sequence
        y_true = np.repeat([0, 1, 2], 30)  # 90 samples
        noise = rng.choice([0, 1], size=90, p=[0.85, 0.15])
        y_pred = np.where(noise == 0, y_true, (y_true + 1) % 3)

        res = boot.bootstrap_metric(
            metric_name="accuracy",
            metric_fn=lambda yt, yp: float(np.mean(yt == yp)),
            y_true=y_true,
            y_pred=y_pred,
        )

        assert res.metric_name == "accuracy"
        assert 0.0 <= res.ci_lower <= res.point_estimate <= res.ci_upper <= 1.0
        assert res.standard_error >= 0.0
        assert res.n_bootstraps == 100
        assert res.block_size == 5

    def test_deterministic_reproducibility(self) -> None:
        """Verifies identical results given identical random seeds."""
        y_true = [0, 0, 1, 1, 2, 2] * 10
        y_pred = [0, 1, 1, 1, 2, 0] * 10

        boot1 = BlockBootstrapper(block_size=4, n_bootstraps=50, random_seed=1337)
        boot2 = BlockBootstrapper(block_size=4, n_bootstraps=50, random_seed=1337)

        res1 = boot1.bootstrap_metric("acc", lambda yt, yp: float(np.mean(yt == yp)), y_true, y_pred)
        res2 = boot2.bootstrap_metric("acc", lambda yt, yp: float(np.mean(yt == yp)), y_true, y_pred)

        assert res1.point_estimate == res2.point_estimate
        assert res1.ci_lower == res2.ci_lower
        assert res1.ci_upper == res2.ci_upper
        assert res1.standard_error == res2.standard_error

    def test_sequence_aware_block_bootstrapping(self) -> None:
        """Verifies blocks are sampled strictly within distinct sequence boundaries."""
        boot = BlockBootstrapper(block_size=5, n_bootstraps=50, random_seed=42)
        y_true = [0] * 20 + [1] * 20
        y_pred = [0] * 20 + [1] * 20
        seq_ids = ["seq_A"] * 20 + ["seq_B"] * 20

        res = boot.bootstrap_metric(
            "macro_f1",
            metric_fn=lambda yt, yp: float(np.mean(yt == yp)),
            y_true=y_true,
            y_pred=y_pred,
            sequence_ids=seq_ids,
        )
        assert res.point_estimate == 1.0
        assert res.ci_lower == 1.0
        assert res.ci_upper == 1.0

    def test_evaluate_standard_suite(self) -> None:
        """Verifies standard evaluation suite returns all four key validation metrics."""
        boot = BlockBootstrapper(block_size=4, n_bootstraps=40, random_seed=42)
        rng = np.random.RandomState(42)
        n = 60
        y_true = rng.randint(0, 3, size=n)
        y_pred = rng.randint(0, 3, size=n)
        y_prob = rng.dirichlet(alpha=[1, 1, 1], size=n)

        suite = boot.evaluate_standard_suite(
            y_true=y_true,
            y_pred=y_pred,
            y_prob=y_prob,
            severe_class_index=2,
        )

        assert "macro_f1" in suite
        assert "severe_recall" in suite
        assert "accuracy" in suite
        assert "ece" in suite
        for name, res in suite.items():
            assert res.ci_lower <= res.ci_upper


class TestSubsampledMcNemarTest:
    """Tests for temporally subsampled McNemar hypothesis testing."""

    def test_identical_models_yield_p_one(self) -> None:
        """Verifies identical predictions produce p_value=1.0 and zero significance."""
        tester = SubsampledMcNemarTest(subsample_stride=10)
        y_true = np.array([0, 1, 2] * 30)
        y_pred = np.array([0, 1, 2] * 30)

        res = tester.test(y_true, y_pred, y_pred)
        assert res.p_value == 1.0
        assert res.statistic == 0.0
        assert res.is_significant is False
        assert res.contingency_table["a_correct_b_wrong"] == 0
        assert res.contingency_table["b_correct_a_wrong"] == 0

    def test_subsampling_reduces_sample_count(self) -> None:
        """Verifies keyframe subsampling accurately downsamples observation count."""
        stride = 15
        tester = SubsampledMcNemarTest(subsample_stride=stride)
        n_total = 300
        y_true = np.zeros(n_total, dtype=int)
        y_pred_a = np.zeros(n_total, dtype=int)
        y_pred_b = np.zeros(n_total, dtype=int)

        res = tester.test(y_true, y_pred_a, y_pred_b)
        assert res.n_total == 300
        assert res.n_subsampled == 20  # 300 / 15 = 20
        assert res.subsample_stride == 15

    def test_exact_binomial_when_discordant_small(self) -> None:
        """Verifies exact binomial method is used when discordant pairs < 25."""
        tester = SubsampledMcNemarTest(subsample_stride=5)
        # Subsampled count will be 10 samples (50 / 5)
        y_true = np.zeros(50, dtype=int)
        # Model A correct on all, Model B wrong on subsampled points
        y_pred_a = np.zeros(50, dtype=int)
        y_pred_b = np.ones(50, dtype=int)

        res = tester.test(y_true, y_pred_a, y_pred_b)
        assert res.method == "exact_binomial"
        assert res.contingency_table["a_correct_b_wrong"] == 10
        assert res.contingency_table["b_correct_a_wrong"] == 0
        # 10 vs 0 is statistically significant under binomial(10, 0.5)
        assert res.p_value < 0.01
        assert res.is_significant is True

    def test_asymptotic_corrected_when_discordant_large(self) -> None:
        """Verifies Edwards' corrected chi2 when discordant pairs >= 25."""
        tester = SubsampledMcNemarTest(subsample_stride=2, continuity_correction=True, alpha=0.01)
        # 200 samples total -> 100 subsampled
        y_true = np.zeros(200, dtype=int)
        y_pred_a = np.zeros(200, dtype=int)  # 100% correct
        # Model B: first 80 incorrect, rest correct -> discordant = 40 in subsampled
        y_pred_b = np.array([1] * 80 + [0] * 120)

        res = tester.test(y_true, y_pred_a, y_pred_b)
        assert res.method == "asymptotic_corrected"
        assert res.contingency_table["a_correct_b_wrong"] == 40
        assert res.contingency_table["b_correct_a_wrong"] == 0
        assert res.p_value < 0.0001
        assert res.is_significant is True

    def test_multi_offset_stability_check(self) -> None:
        """Verifies multi_offset_test runs across phase shifts."""
        tester = SubsampledMcNemarTest(subsample_stride=10)
        rng = np.random.RandomState(42)
        n = 300
        y_true = rng.randint(0, 3, size=n)
        y_pred_a = y_true.copy()  # Model A accurate
        y_pred_b = (y_true + 1) % 3  # Model B completely wrong

        summary = tester.multi_offset_test(y_true, y_pred_a, y_pred_b, max_offsets=4)
        assert summary["offsets_tested"] == 4
        assert summary["robust_significance"] is True
        assert summary["median_p_value"] < 0.01
