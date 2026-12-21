"""Estimator tests: the numbers must match a slow, obvious version."""
from __future__ import annotations

import numpy as np

from abtest.metrics import (bootstrap_mean_diff, logsumexp, newcombe_diff_ci, percentile_ci,
                            wilson_ci, welford)
from abtest.stats import aa_false_positive_rate, benjamini_hochberg, two_prop


def test_welford_matches_numpy() -> None:
    rng = np.random.default_rng(1)
    x = rng.lognormal(3, 1.5, 5000)
    mean, var = welford(x)
    assert np.isclose(mean, x.mean())
    assert np.isclose(var, x.var(ddof=1))


def test_logsumexp_survives_huge_values() -> None:
    x = np.array([1000.0, 999.0, 998.0])
    assert np.isclose(logsumexp(x), 1000 + np.log1p(np.exp(-1) + np.exp(-2)))
    assert np.isclose(logsumexp(np.array([-1000.0, -1001.0])), -1000 + np.log1p(np.exp(-1)))


def test_bootstrap_is_seeded_and_centred() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([0.0, 0.0, 1.0])
    one = bootstrap_mean_diff(a, b, n_resamples=500, seed=3, batch=64)
    two = bootstrap_mean_diff(a, b, n_resamples=500, seed=3, batch=64)
    assert np.array_equal(one, two)
    assert one.shape == (500,)
    assert np.isclose(one.mean(), a.mean() - b.mean(), atol=0.05)


def test_wilson_and_newcombe() -> None:
    lo, hi = wilson_ci(0, 10)
    assert np.isclose(lo, 0.0, atol=1e-9) and np.isclose(hi, 0.2775, atol=1e-3)
    lo, hi = newcombe_diff_ci(50, 500, 40, 500)
    assert lo < 0.02 < hi


def test_two_prop_matches_hand_z() -> None:
    res = two_prop(120, 1000, 100, 1000)
    p = 220 / 2000
    z = (0.12 - 0.10) / np.sqrt(p * (1 - p) * (2 / 1000))
    assert np.isclose(res.statistic, z)


def test_benjamini_hochberg_known_values() -> None:
    out = benjamini_hochberg([0.01, 0.04, 0.03, 0.002])
    assert np.allclose(out, [0.02, 0.04, 0.04, 0.008])


def test_aa_rate_is_about_five_percent() -> None:
    rng = np.random.default_rng(0)
    rate = aa_false_positive_rate(rng.lognormal(3, 1, 6000), n_splits=200, seed=0)
    assert 0.01 <= rate <= 0.10
