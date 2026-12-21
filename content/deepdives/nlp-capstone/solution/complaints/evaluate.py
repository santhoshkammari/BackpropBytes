"""Uncertainty and paired tests: a score without an interval is a guess."""
from __future__ import annotations

import math

import numpy as np


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval for the mean of values."""
    rng = np.random.default_rng(seed)
    a = np.asarray(values, dtype=float)
    means = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_diff_ci(a_correct: list[int], b_correct: list[int], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean(a - b) and its 95% interval, resampling the same items for both models."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a_correct), np.asarray(b_correct)
    d = a - b
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def mcnemar_p(a_only: int, b_only: int) -> float:
    """Exact two-sided McNemar p-value for paired 0/1 outcomes."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)
