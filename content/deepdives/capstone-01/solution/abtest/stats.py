"""Hypothesis tests, and the corrections that keep them honest.

A p-value is not the probability that the treatment works. It is the
probability of data at least this extreme if nothing were going on.
Report the effect and its interval next to it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats as sps

from .metrics import newcombe_diff_ci


@dataclass(frozen=True)
class TestResult:
    name: str
    statistic: float
    pvalue: float
    effect: float
    lo: float
    hi: float

    @property
    def significant(self) -> bool:
        return self.pvalue < 0.05


def welch(a: Sequence[float], b: Sequence[float]) -> TestResult:
    """Welch's t-test for two means: no equal-variance assumption.

    The interval is built by hand so it does not depend on the SciPy version.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    se = np.sqrt(va + vb)
    diff = a.mean() - b.mean()
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))
    crit = sps.t.ppf(0.975, df)
    res = sps.ttest_ind(a, b, equal_var=False)
    return TestResult("Welch t-test", float(res.statistic), float(res.pvalue),
                      float(diff), float(diff - crit * se), float(diff + crit * se))


def two_prop(k1: int, n1: int, k0: int, n0: int) -> TestResult:
    """Two-proportion z-test (pooled under H0) with a Newcombe interval."""
    p1, p0 = k1 / n1, k0 / n0
    pooled = (k1 + k0) / (n1 + n0)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
    z = (p1 - p0) / se
    lo, hi = newcombe_diff_ci(k1, n1, k0, n0)
    return TestResult("two-proportion z-test", float(z), float(2 * sps.norm.sf(abs(z))),
                      float(p1 - p0), lo, hi)


def mann_whitney(a: Sequence[float], b: Sequence[float]) -> TestResult:
    """Rank test: does a random a tend to beat a random b? Not a mean test."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    res = sps.mannwhitneyu(a, b, alternative="two-sided")
    return TestResult("Mann-Whitney U", float(res.statistic), float(res.pvalue),
                      float(np.median(a) - np.median(b)), float("nan"), float("nan"))


def srm_pvalue(counts: Sequence[int], expected: Sequence[float]) -> float:
    """Sample-ratio-mismatch check: are the arm sizes what we planned?"""
    return float(sps.chisquare(np.asarray(counts, dtype=float), np.asarray(expected, dtype=float)).pvalue)


def benjamini_hochberg(pvalues: Sequence[float]) -> np.ndarray:
    """Adjusted p-values that control the false discovery rate."""
    p = np.asarray(pvalues, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.clip(adjusted, 0, 1)
    return out


def aa_false_positive_rate(values: Sequence[float], n_splits: int = 200, seed: int = 0) -> float:
    """Split one arm in half many times; count p < 0.05. Should be near 5%."""
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_splits):
        mask = rng.random(a.size) < 0.5
        hits += sps.ttest_ind(a[mask], a[~mask], equal_var=False).pvalue < 0.05
    return hits / n_splits
