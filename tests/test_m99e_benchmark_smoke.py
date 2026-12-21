"""Deterministic unit and CLI smoke tests for the M9.9E multi-camera benchmark & soak harness."""

from __future__ import annotations

import builtins
import os
import shutil
import subprocess
import sys
from typing import Any

import pytest

from crowdflow_dna.benchmark import multicam_soak


def test_summarize_series_handles_empty_invalid_single_and_multi() -> None:
    """Verify percentile, mean, min/max, and NaN/None filtering."""
    empty = multicam_soak.summarize_series([])
    assert empty == {
        "count": 0,
        "min": None,
        "mean": None,
        "p50": None,
        "p95": None,
        "max": None,
    }

    only_invalid = multicam_soak.summarize_series([None, float("nan"), float("inf"), float("-inf")])
    assert only_invalid["count"] == 0
    assert only_invalid["mean"] is None

    single = multicam_soak.summarize_series([42.5])
    assert single == {
        "count": 1,
        "min": 42.5,
        "mean": 42.5,
        "p50": 42.5,
        "p95": 42.5,
        "max": 42.5,
    }

    # [10, 20, 30, 40, 50] -> p50=30.0, p95 = 40 + 0.8*(50-40) = 48.0
    multi = multicam_soak.summarize_series([50, None, 10, 40.0, float("nan"), 20, 30])
    assert multi == {
        "count": 5,
        "min": 10.0,
        "mean": 30.0,
        "p50": 30.0,
        "p95": 48.0,
        "max": 50.0,
    }


def test_compute_drift_post_warmup_vs_fallback_and_missing_vram() -> None:
    """Verify post-warmup leak drift calculations and deterministic no-warmup fallback."""
    empty_drift = multicam_soak.compute_drift([], warmup_s=120.0)
    assert empty_drift["sample_count"] == 0
    assert empty_drift["post_warmup_sample_count"] == 0
    assert empty_drift["warmup_applied"] is False
    assert empty_drift["used_warmup_fallback"] is False
    assert empty_drift["metrics"]["tree_rss_mib"]["count"] == 0
    assert empty_drift["metrics"]["tree_rss_mib"]["delta_first_to_last"] is None

    samples = [
        {"elapsed_s": 0.0, "tree_rss_mib": 100.0, "process_rss_mib": 90.0, "vram_allocated_mib": 100.0},
        {"elapsed_s": 60.0, "tree_rss_mib": 900.0, "process_rss_mib": 850.0, "vram_allocated_mib": 900.0},
        {"elapsed_s": 120.0, "tree_rss_mib": 500.0, "process_rss_mib": 400.0, "vram_allocated_mib": None},
        {"elapsed_s": 180.0, "tree_rss_mib": 520.0, "process_rss_mib": 410.0, "vram_allocated_mib": None},
        {"elapsed_s": 240.0, "tree_rss_mib": 530.0, "process_rss_mib": 430.0, "vram_allocated_mib": None},
    ]
    post = multicam_soak.compute_drift(samples, warmup_s=120.0)
    assert post["warmup_applied"] is True
    assert post["used_warmup_fallback"] is False
    assert post["sample_count"] == 5
    assert post["post_warmup_sample_count"] == 3

    tree_stats = post["metrics"]["tree_rss_mib"]
    assert tree_stats == {
        "count": 3,
        "first": 500.0,
        "median": 520.0,
        "last": 530.0,
        "delta_first_to_last": 30.0,
        "delta_median_to_last": 10.0,
    }
    proc_stats = post["metrics"]["process_rss_mib"]
    assert proc_stats == {
        "count": 3,
        "first": 400.0,
        "median": 410.0,
        "last": 430.0,
        "delta_first_to_last": 30.0,
        "delta_median_to_last": 20.0,
    }
    vram_stats = post["metrics"]["vram_allocated_mib"]
    assert vram_stats["count"] == 0
    assert vram_stats["first"] is None
    assert vram_stats["delta_first_to_last"] is None

    # No samples >= warmup_s -> deterministic fallback over all samples
    short_samples = [
        {"elapsed_s": 5.0, "tree_rss_mib": 300.0, "process_rss_mib": 250.0, "vram_allocated_mib": 512.0},
        {"elapsed_s": 15.0, "tree_rss_mib": 310.0, "process_rss_mib": 255.0, "vram_allocated_mib": 514.0},
        {"elapsed_s": 25.0, "tree_rss_mib": 330.0, "process_rss_mib": 265.0, "vram_allocated_mib": 520.0},
    ]
    fallback = multicam_soak.compute_drift(short_samples, warmup_s=120.0)
    assert fallback["warmup_applied"] is False
    assert fallback["used_warmup_fallback"] is True
    assert fallback["post_warmup_sample_count"] == 3
    assert fallback["metrics"]["vram_allocated_mib"]["delta_first_to_last"] == 8.0
    assert fallback["metrics"]["vram_allocated_mib"]["delta_median_to_last"] == 6.0


def test_process_tree_stats_live_and_missing_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify process tree telemetry on self PID and clean None fallback on error/missing psutil."""
    none_stats = multicam_soak.process_tree_stats(None)
    assert none_stats["process_rss_mib"] is None
    assert none_stats["tree_rss_mib"] is None
    assert none_stats["child_count"] is None
    assert none_stats["ffmpeg_child_count"] is None

    self_stats = multicam_soak.process_tree_stats(os.getpid())
    assert self_stats["root_pid"] == os.getpid()
    assert self_stats["process_rss_mib"] is not None and self_stats["process_rss_mib"] > 0
    assert self_stats["tree_rss_mib"] is not None
    assert self_stats["tree_rss_mib"] >= self_stats["process_rss_mib"]

    real_import = builtins.__import__

    def _no_psutil(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "psutil":
            raise ImportError("psutil disabled for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_psutil)
    fallback = multicam_soak.process_tree_stats(os.getpid())
    assert fallback["process_rss_mib"] is None
    assert fallback["tree_rss_mib"] is None


def test_query_nvidia_smi_parsing_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify nvidia-smi CSV parsing and non-fabricating fallback when missing or failing."""
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert multicam_soak.query_nvidia_smi() == {
        "nvidia_smi_memory_used_mib": None,
        "nvidia_smi_gpu_util_pct": None,
    }

    monkeypatch.setattr(shutil, "which", lambda _name: "nvidia-smi")

    def _raise_timeout(*_args: Any, **_kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=1.0)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    assert multicam_soak.query_nvidia_smi() == {
        "nvidia_smi_memory_used_mib": None,
        "nvidia_smi_gpu_util_pct": None,
    }

    def _nonzero(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["nvidia-smi"], returncode=1, stdout="", stderr="err")

    monkeypatch.setattr(subprocess, "run", _nonzero)
    assert multicam_soak.query_nvidia_smi() == {
        "nvidia_smi_memory_used_mib": None,
        "nvidia_smi_gpu_util_pct": None,
    }

    def _na_output(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout="[N/A], 12\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _na_output)
    assert multicam_soak.query_nvidia_smi() == {
        "nvidia_smi_memory_used_mib": None,
        "nvidia_smi_gpu_util_pct": 12.0,
    }

    def _valid_output(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout="2450, 37\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _valid_output)
    assert multicam_soak.query_nvidia_smi() == {
        "nvidia_smi_memory_used_mib": 2450.0,
        "nvidia_smi_gpu_util_pct": 37.0,
    }


def test_cli_parse_args_and_help_invocation() -> None:
    """Verify dry CLI argument parsing and subprocess --help without live GPU or MediaMTX."""
    bench_args = multicam_soak.parse_args(
        ["benchmark", "--duration", "12", "--warmup", "3", "--output", "out.json", "--recording"]
    )
    assert bench_args.command == "benchmark"
    assert bench_args.duration == 12.0
    assert bench_args.warmup == 3.0
    assert bench_args.output == "out.json"
    assert bench_args.recording is True

    soak_args = multicam_soak.parse_args(["soak", "--soak-seconds", "60", "--sample-interval", "5"])
    assert soak_args.command == "soak"
    assert soak_args.soak_seconds == 60.0
    assert soak_args.sample_interval == 5.0
    assert soak_args.recording is False

    probe_args = multicam_soak.parse_args(["failure-probes", "--output", "fail.json"])
    assert probe_args.command == "failure-probes"
    assert probe_args.output == "fail.json"

    proc = subprocess.run(
        [sys.executable, "-m", "crowdflow_dna.benchmark.multicam_soak", "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "benchmark" in proc.stdout
    assert "soak" in proc.stdout
    assert "failure-probes" in proc.stdout
