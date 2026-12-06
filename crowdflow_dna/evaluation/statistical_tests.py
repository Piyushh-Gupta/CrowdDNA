"""Scientific statistical testing subsystem for CrowdDNA M3 evaluation.

Provides rigorous statistical methods tailored for temporally autocorrelated video data:
1. ExpectedCalibrationError (ECE): Measures reliability of probability forecasts.
2. BlockBootstrapper: Generates empirical 95% confidence intervals for F1, recall,
   and ECE while preserving temporal autocorrelation structure.
3. SubsampledMcNemarTest: Executes McNemar's test on temporally subsampled keyframes
   to prevent false statistical significance caused by frame autocorrelation.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, recall_score

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CalibrationResult:
    """Results of Expected Calibration Error (ECE) computation.

    Attributes:
        ece: Expected Calibration Error (weighted average difference).
        mce: Maximum Calibration Error across non-empty bins.
        bin_accuracies: Mean accuracy per bin.
        bin_confidences: Mean confidence per bin.
        bin_counts: Number of samples falling into each bin.
        bin_edges: Edges of confidence bins in [0, 1].
    """

    ece: float
    mce: float
    bin_accuracies: list[float]
    bin_confidences: list[float]
    bin_counts: list[int]
    bin_edges: list[float]


class ExpectedCalibrationError:
    """Calculates Expected Calibration Error (ECE) and reliability diagrams.

    Formulation:
        ECE = sum_{m=1}^M (|B_m| / N) * |acc(B_m) - conf(B_m)|
        MCE = max_{m: |B_m| > 0} |acc(B_m) - conf(B_m)|
    """

    def __init__(self, num_bins: int = 10, strategy: str = "uniform") -> None:
        """Initializes the ECE calculator.

        Args:
            num_bins: Number of confidence bins (default: 10).
            strategy: 'uniform' for equal-width bins, or 'quantile' for equal-count bins.
        """
        if num_bins < 2:
            raise ValueError(f"num_bins must be >= 2, got {num_bins}")
        if strategy not in {"uniform", "quantile"}:
            raise ValueError(f"strategy must be 'uniform' or 'quantile', got '{strategy}'")

        self.num_bins = num_bins
        self.strategy = strategy

    def compute(
        self,
        y_true: Sequence[int] | np.ndarray,
        y_prob: np.ndarray,
    ) -> CalibrationResult:
        """Computes ECE and MCE from ground truth and predicted probabilities.

        Args:
            y_true: 1D array of integer ground truth labels (N,).
            y_prob: 2D array of class probabilities (N, K) or 1D array of confidences (N,).

        Returns:
            CalibrationResult instance.
        """
        targets = np.asarray(y_true, dtype=np.int64)
        probs = np.asarray(y_prob, dtype=np.float64)

        if len(targets) == 0:
            raise ValueError("Cannot compute ECE on empty targets.")
        if len(targets) != len(probs):
            raise ValueError(
                f"Length mismatch: y_true has {len(targets)} samples, y_prob has {len(probs)}"
            )

        if probs.ndim == 2:
            confidences = np.max(probs, axis=1)
            predictions = np.argmax(probs, axis=1)
            accuracies = (predictions == targets).astype(np.float64)
        elif probs.ndim == 1:
            # Binary probability vector: p represents P(Y=1)
            # Predicted class is 1 if p >= 0.5, else 0
            # Confidence is the probability of the predicted class: max(p, 1 - p)
            predictions = (probs >= 0.5).astype(np.int64)
            confidences = np.maximum(probs, 1.0 - probs)
            accuracies = (predictions == targets).astype(np.float64)
        else:
            raise ValueError(f"Expected 1D or 2D probability array, got ndim={probs.ndim}")

        # Clip confidences to [0, 1] for numerical safety
        confidences = np.clip(confidences, 0.0, 1.0)
        n_total = len(targets)

        if self.strategy == "uniform":
            bin_edges = np.linspace(0.0, 1.0, self.num_bins + 1)
        else:
            quantiles = np.linspace(0.0, 1.0, self.num_bins + 1)
            bin_edges = np.percentile(confidences, quantiles * 100.0)
            bin_edges[0] = 0.0
            bin_edges[-1] = 1.0

        bin_accs: list[float] = []
        bin_confs: list[float] = []
        bin_counts: list[int] = []

        ece = 0.0
        mce = 0.0

        for i in range(self.num_bins):
            low = bin_edges[i]
            high = bin_edges[i + 1]

            if i == self.num_bins - 1:
                in_bin = (confidences >= low) & (confidences <= high)
            else:
                in_bin = (confidences >= low) & (confidences < high)

            count = int(np.sum(in_bin))
            bin_counts.append(count)

            if count > 0:
                acc_m = float(np.mean(accuracies[in_bin]))
                conf_m = float(np.mean(confidences[in_bin]))
                gap = abs(acc_m - conf_m)

                bin_accs.append(round(acc_m, 4))
                bin_confs.append(round(conf_m, 4))
                ece += (count / n_total) * gap
                mce = max(mce, gap)
            else:
                bin_accs.append(0.0)
                bin_confs.append(0.0)

        return CalibrationResult(
            ece=float(round(ece, 4)),
            mce=float(round(mce, 4)),
            bin_accuracies=bin_accs,
            bin_confidences=bin_confs,
            bin_counts=bin_counts,
            bin_edges=[float(round(x, 4)) for x in bin_edges],
        )


@dataclass(frozen=True)
class BootstrapResult:
    """Results of empirical block bootstrapping for a metric.

    Attributes:
        metric_name: Name of evaluated metric.
        point_estimate: Metric computed on the full, original sequence.
        ci_lower: Lower bound of empirical confidence interval (e.g. 2.5th percentile).
        ci_upper: Upper bound of empirical confidence interval (e.g. 97.5th percentile).
        confidence_level: Nominal confidence level (e.g. 0.95).
        standard_error: Empirical bootstrap standard deviation.
        n_bootstraps: Number of bootstrap resamples drawn.
        block_size: Size of contiguous temporal blocks sampled.
    """

    metric_name: str
    point_estimate: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    standard_error: float
    n_bootstraps: int
    block_size: int


class BlockBootstrapper:
    """Generates empirical confidence intervals using Moving Block Bootstrapping.

    In video crowd analysis, consecutive frames violate the i.i.d. assumption due to
    temporal autocorrelation. Standard bootstrapping produces artificially narrow
    confidence intervals. Moving block bootstrapping samples contiguous blocks of length L
    with replacement to preserve short-range temporal dependence.
    """

    def __init__(
        self,
        block_size: int = 10,
        n_bootstraps: int = 500,
        confidence_level: float = 0.95,
        random_seed: int = 42,
    ) -> None:
        """Initializes the BlockBootstrapper.

        Args:
            block_size: Number of consecutive samples in each resampled block.
                Note: In crowd flow dynamics, temporal autocorrelation decay
                times frequently range from 15 to 60 seconds (approx. 450 to 1,800
                frames at 30 fps). When block_size is short (e.g. 10 frames = 0.33s),
                temporal persistence is under-sampled, resulting in artificially
                narrow empirical confidence intervals. For production validation on
                continuous CCTV streams, block_size should ideally span the estimated
                autocorrelation persistence length (e.g., minimum 50-100 frames).
            n_bootstraps: Number of bootstrap iterations to run.
            confidence_level: Target confidence interval coverage (default: 0.95).
            random_seed: Seed for reproducible pseudo-random sampling.
        """
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if n_bootstraps < 10:
            raise ValueError(f"n_bootstraps must be >= 10, got {n_bootstraps}")
        if not (0.0 < confidence_level < 1.0):
            raise ValueError(f"confidence_level must be between 0 and 1, got {confidence_level}")

        if block_size < 30:
            logger.info(
                "BlockBootstrapper: block_size=%d is shorter than typical crowd congestion "
                "autocorrelation decay (15-60s). Confidence intervals reflect short-term local persistence.",
                block_size,
            )

        self.block_size = block_size
        self.n_bootstraps = n_bootstraps
        self.confidence_level = confidence_level
        self.random_seed = random_seed

    def bootstrap_metric(
        self,
        metric_name: str,
        metric_fn: Callable[..., float],
        y_true: Sequence[int] | np.ndarray,
        y_pred: Sequence[int] | np.ndarray,
        sequence_ids: Sequence[str] | None = None,
        y_prob: np.ndarray | None = None,
    ) -> BootstrapResult:
        """Computes empirical confidence interval for an arbitrary evaluation metric.

        Args:
            metric_name: Descriptive name for the metric.
            metric_fn: Callable accepting (y_true_boot, y_pred_boot, [y_prob_boot]) and returning float.
            y_true: True integer labels.
            y_pred: Predicted integer labels.
            sequence_ids: Optional sequence identifier for each sample. When provided,
                blocks are drawn strictly within sequence boundaries.
            y_prob: Optional predicted class probabilities (N, K) to resample in lockstep.

        Returns:
            BootstrapResult with empirical point estimate and confidence bounds.
        """
        targets = np.asarray(y_true)
        predictions = np.asarray(y_pred)
        n_samples = len(targets)

        if n_samples == 0:
            raise ValueError("Cannot run bootstrap on empty data.")
        if len(targets) != len(predictions):
            raise ValueError("Length mismatch between targets and predictions.")

        probs = np.asarray(y_prob) if y_prob is not None else None
        if probs is not None and len(probs) != n_samples:
            raise ValueError("Length mismatch between targets and probabilities.")

        if probs is not None:
            point_est = float(metric_fn(targets, predictions, probs))
        else:
            point_est = float(metric_fn(targets, predictions))
        rng = np.random.RandomState(self.random_seed)

        # Build list of valid contiguous block start indices
        if sequence_ids is not None:
            seq_arr = np.asarray(sequence_ids)
            valid_blocks: list[np.ndarray] = []
            for s_id in np.unique(seq_arr):
                indices = np.where(seq_arr == s_id)[0]
                n_seq = len(indices)
                if n_seq <= self.block_size:
                    valid_blocks.append(indices)
                else:
                    for start in range(n_seq - self.block_size + 1):
                        valid_blocks.append(indices[start : start + self.block_size])
        else:
            valid_blocks = []
            if n_samples <= self.block_size:
                valid_blocks.append(np.arange(n_samples))
            else:
                for start in range(n_samples - self.block_size + 1):
                    valid_blocks.append(np.arange(start, start + self.block_size))

        if not valid_blocks:
            valid_blocks = [np.arange(n_samples)]

        num_blocks_needed = int(np.ceil(n_samples / self.block_size))
        boot_values: list[float] = []

        for _ in range(self.n_bootstraps):
            chosen_block_idxs = rng.choice(len(valid_blocks), size=num_blocks_needed, replace=True)
            resampled_idxs = np.concatenate([valid_blocks[idx] for idx in chosen_block_idxs])[:n_samples]

            b_true = targets[resampled_idxs]
            b_pred = predictions[resampled_idxs]
            if probs is not None:
                b_prob = probs[resampled_idxs]
                val = float(metric_fn(b_true, b_pred, b_prob))
            else:
                val = float(metric_fn(b_true, b_pred))
            boot_values.append(val)

        boot_arr = np.asarray(boot_values)
        alpha = 1.0 - self.confidence_level
        lower_pct = (alpha / 2.0) * 100.0
        upper_pct = (1.0 - alpha / 2.0) * 100.0

        ci_lower = float(np.percentile(boot_arr, lower_pct))
        ci_upper = float(np.percentile(boot_arr, upper_pct))
        se = float(np.std(boot_arr, ddof=1)) if len(boot_arr) > 1 else 0.0

        return BootstrapResult(
            metric_name=metric_name,
            point_estimate=round(point_est, 4),
            ci_lower=round(ci_lower, 4),
            ci_upper=round(ci_upper, 4),
            confidence_level=self.confidence_level,
            standard_error=round(se, 4),
            n_bootstraps=self.n_bootstraps,
            block_size=self.block_size,
        )

    def evaluate_standard_suite(
        self,
        y_true: Sequence[int] | np.ndarray,
        y_pred: Sequence[int] | np.ndarray,
        y_prob: np.ndarray | None = None,
        sequence_ids: Sequence[str] | None = None,
        severe_class_index: int = 2,
    ) -> dict[str, BootstrapResult]:
        """Computes confidence intervals for the core M3 validation metrics suite.

        Evaluates:
        - macro_f1
        - severe_gridlock_recall
        - accuracy
        - expected_calibration_error (if y_prob provided)

        Args:
            y_true: True integer labels.
            y_pred: Predicted integer labels.
            y_prob: Optional predicted class probabilities (N, K).
            sequence_ids: Optional sequence identifiers.
            severe_class_index: Class label corresponding to severe risk (default: 2).

        Returns:
            Dictionary mapping metric name to BootstrapResult.
        """
        results: dict[str, BootstrapResult] = {}

        # 1. Macro F1
        results["macro_f1"] = self.bootstrap_metric(
            metric_name="macro_f1",
            metric_fn=lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
            y_true=y_true,
            y_pred=y_pred,
            sequence_ids=sequence_ids,
        )

        # 2. Severe Condition Recall
        results["severe_recall"] = self.bootstrap_metric(
            metric_name="severe_recall",
            metric_fn=lambda yt, yp: recall_score(
                yt, yp, labels=[severe_class_index], average=None, zero_division=0
            )[0] if severe_class_index in yt else 0.0,
            y_true=y_true,
            y_pred=y_pred,
            sequence_ids=sequence_ids,
        )

        # 3. Overall Accuracy
        results["accuracy"] = self.bootstrap_metric(
            metric_name="accuracy",
            metric_fn=lambda yt, yp: accuracy_score(yt, yp),
            y_true=y_true,
            y_pred=y_pred,
            sequence_ids=sequence_ids,
        )

        # 4. Expected Calibration Error (if probabilities supplied)
        if y_prob is not None:
            ece_calc = ExpectedCalibrationError()

            def compute_ece_sample(yt: np.ndarray, yp: np.ndarray, ypr: np.ndarray) -> float:
                # yt, yp, and ypr are properly aligned across resampled blocks
                return ece_calc.compute(yt, ypr).ece

            results["ece"] = self.bootstrap_metric(
                metric_name="ece",
                metric_fn=compute_ece_sample,
                y_true=y_true,
                y_pred=y_pred,
                sequence_ids=sequence_ids,
                y_prob=y_prob,
            )

        return results


@dataclass(frozen=True)
class McNemarResult:
    """Results of Subsampled McNemar's paired test between two models.

    Attributes:
        statistic: Test statistic (chi-square or exact difference).
        p_value: Two-sided p-value testing null hypothesis of equal error rates.
        is_significant: Whether p_value < alpha (default: 0.01).
        contingency_table: 2x2 contingency table:
            'both_correct': count where both Model A and Model B are correct.
            'a_correct_b_wrong': count where Model A is correct and Model B is wrong.
            'b_correct_a_wrong': count where Model B is correct and Model A is wrong.
            'both_wrong': count where both models are wrong.
        n_total: Total input observations before subsampling.
        n_subsampled: Effective observations after temporal keyframe subsampling.
        subsample_stride: Stride used to temporally subsample frames.
        method: Statistical test method applied ('asymptotic_corrected' or 'exact_binomial').
    """

    statistic: float
    p_value: float
    is_significant: bool
    contingency_table: dict[str, int]
    n_total: int
    n_subsampled: int
    subsample_stride: int
    method: str


class SubsampledMcNemarTest:
    """Executes McNemar's test on temporally subsampled keyframes.

    In dense continuous video streams (e.g. 30 fps), adjacent frame predictions
    have high temporal autocorrelation. Naive application of McNemar's test on all
    frames yields artificial sample size inflation and deflated p-values (Type I error).
    Temporally subsampling keyframes (spacing >= stride frames or seconds) restores
    statistical independence.
    """

    def __init__(
        self,
        subsample_stride: int = 15,
        alpha: float = 0.01,
        continuity_correction: bool = True,
    ) -> None:
        """Initializes the SubsampledMcNemarTest.

        Args:
            subsample_stride: Interval between keyframes (e.g. 15 frames = 0.5s-1.5s).
            alpha: Significance threshold for hypothesis rejection (default: 0.01).
            continuity_correction: If True, applies Edwards' continuity correction to chi2.
        """
        if subsample_stride < 1:
            raise ValueError(f"subsample_stride must be >= 1, got {subsample_stride}")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}")

        self.subsample_stride = subsample_stride
        self.alpha = alpha
        self.continuity_correction = continuity_correction

    def test(
        self,
        y_true: Sequence[int] | np.ndarray,
        y_pred_a: Sequence[int] | np.ndarray,
        y_pred_b: Sequence[int] | np.ndarray,
        offset: int = 0,
    ) -> McNemarResult:
        """Executes the subsampled McNemar test between Model A and Model B.

        Args:
            y_true: Ground truth target labels.
            y_pred_a: Predicted labels from Model A.
            y_pred_b: Predicted labels from Model B.
            offset: Starting index offset for subsampling (0 <= offset < stride).

        Returns:
            McNemarResult instance.
        """
        yt = np.asarray(y_true)
        ya = np.asarray(y_pred_a)
        yb = np.asarray(y_pred_b)
        n_total = len(yt)

        if n_total == 0:
            raise ValueError("Cannot run McNemar test on empty data.")
        if not (len(ya) == n_total and len(yb) == n_total):
            raise ValueError("Length mismatch between targets and model predictions.")

        eff_offset = offset % self.subsample_stride
        sub_indices = np.arange(eff_offset, n_total, self.subsample_stride)

        yt_sub = yt[sub_indices]
        ya_sub = ya[sub_indices]
        yb_sub = yb[sub_indices]
        n_sub = len(yt_sub)

        correct_a = ya_sub == yt_sub
        correct_b = yb_sub == yt_sub

        # Contingency table
        # b: A correct, B wrong
        # c: B correct, A wrong
        both_correct = int(np.sum(correct_a & correct_b))
        a_correct_b_wrong = int(np.sum(correct_a & (~correct_b)))
        b_correct_a_wrong = int(np.sum((~correct_a) & correct_b))
        both_wrong = int(np.sum((~correct_a) & (~correct_b)))

        b = a_correct_b_wrong
        c = b_correct_a_wrong
        discordant = b + c

        if discordant == 0:
            # Models agree on all subsampled predictions
            return McNemarResult(
                statistic=0.0,
                p_value=1.0,
                is_significant=False,
                contingency_table={
                    "both_correct": both_correct,
                    "a_correct_b_wrong": 0,
                    "b_correct_a_wrong": 0,
                    "both_wrong": both_wrong,
                },
                n_total=n_total,
                n_subsampled=n_sub,
                subsample_stride=self.subsample_stride,
                method="exact_binomial",
            )

        if discordant < 25:
            # Small sample size: use exact two-sided binomial test
            method = "exact_binomial"
            # Under H0, b ~ Binomial(n=b+c, p=0.5)
            # Two-sided p-value: sum of probabilities <= P(X = min(b, c))
            k_min = min(b, c)
            p_val = float(2.0 * stats.binom.cdf(k_min, discordant, 0.5))
            p_val = min(1.0, max(0.0, p_val))
            statistic = float(abs(b - c))
        else:
            # Asymptotic chi-square test with df=1
            if self.continuity_correction:
                method = "asymptotic_corrected"
                chi2_stat = float(((abs(b - c) - 1.0) ** 2) / discordant)
            else:
                method = "asymptotic_uncorrected"
                chi2_stat = float(((b - c) ** 2) / discordant)

            p_val = float(stats.chi2.sf(chi2_stat, df=1))
            statistic = chi2_stat

        is_sig = bool(p_val < self.alpha)

        return McNemarResult(
            statistic=round(statistic, 4),
            p_value=float(p_val),
            is_significant=is_sig,
            contingency_table={
                "both_correct": both_correct,
                "a_correct_b_wrong": b,
                "b_correct_a_wrong": c,
                "both_wrong": both_wrong,
            },
            n_total=n_total,
            n_subsampled=n_sub,
            subsample_stride=self.subsample_stride,
            method=method,
        )

    def multi_offset_test(
        self,
        y_true: Sequence[int] | np.ndarray,
        y_pred_a: Sequence[int] | np.ndarray,
        y_pred_b: Sequence[int] | np.ndarray,
        max_offsets: int = 5,
    ) -> dict[str, Any]:
        """Runs McNemar test across multiple subsampling phase offsets.

        Ensures conclusions are robust and not sensitive to an arbitrary keyframe start point.

        Args:
            y_true: Ground truth targets.
            y_pred_a: Predictions from Model A.
            y_pred_b: Predictions from Model B.
            max_offsets: Maximum number of distinct offsets to evaluate.

        Returns:
            Dictionary with median_p_value, all_results, and robust_significance bool.
        """
        n_offsets = min(self.subsample_stride, max_offsets)
        results = [self.test(y_true, y_pred_a, y_pred_b, offset=o) for o in range(n_offsets)]

        p_vals = [r.p_value for r in results]
        median_p = float(np.median(p_vals))
        all_sig = all(r.is_significant for r in results)

        return {
            "median_p_value": median_p,
            "min_p_value": min(p_vals),
            "max_p_value": max(p_vals),
            "robust_significance": all_sig,
            "offsets_tested": n_offsets,
            "individual_results": results,
        }
