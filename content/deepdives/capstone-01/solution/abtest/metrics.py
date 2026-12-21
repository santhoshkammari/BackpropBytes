"""Estimators with honest uncertainty.

Three habits live here:
- one-pass mean and variance (Welford) instead of E[x^2] - E[x]^2,
- a bootstrap that resamples users, not rows,
- intervals for proportions that behave at small counts (Wilson, Newcombe).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

Z95 = 1.959963984540054


def welford(values: Iterable[float]) -> tuple[float, float]:
    """Mean and sample variance in one pass, without catastrophic cancellation."""
    n = 0
    mean = 0.0
    m2 = 0.0
    for x in values:
        n += 1
        delta = float(x) - mean
        mean += delta / n
        m2 += delta * (float(x) - mean)
    return mean, (m2 / (n - 1) if n > 1 else float("nan"))


def logsumexp(values: np.ndarray) -> float:
    """log(sum(exp(x))), stable: shift by the max so nothing overflows."""
    x = np.asarray(values, dtype=float)
    m = float(x.max())
    return m + float(np.log(np.exp(x - m).sum()))


def bootstrap_mean_diff(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 4000, seed: int = 0, batch: int = 500
) -> np.ndarray:
    """Bootstrap distribution of mean(a) - mean(b), resampling each arm.

    Index arrays are the big objects: (batch, n) integers. Draw them in
    batches and keep only the n_resamples means, or memory explodes.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_resamples)
    for start in range(0, n_resamples, batch):
        k = min(batch, n_resamples - start)
        ia = rng.integers(0, a.size, size=(k, a.size))
        ib = rng.integers(0, b.size, size=(k, b.size))
        out[start:start + k] = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return out


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def wilson_ci(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Score interval for one proportion: good coverage even for small counts."""
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(centre - half), float(centre + half)


def newcombe_diff_ci(k1: int, n1: int, k0: int, n0: int, z: float = Z95) -> tuple[float, float]:
    """Newcombe's hybrid score interval for p1 - p0 (method 10)."""
    l1, u1 = wilson_ci(k1, n1, z)
    l0, u0 = wilson_ci(k0, n0, z)
    p1, p0 = k1 / n1, k0 / n0
    diff = p1 - p0
    lo = diff - np.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2)
    hi = diff + np.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)
    return float(lo), float(hi)


@dataclass(frozen=True)
class Metric:
    name: str
    control: float
    treatment: float
    diff: float
    lo: float
    hi: float

    @property
    def relative(self) -> float:
        return self.diff / self.control if self.control else float("nan")

    @property
    def significant(self) -> bool:
        return self.lo > 0 or self.hi < 0
