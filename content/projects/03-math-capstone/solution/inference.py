"""M5: is the difference real? A paired design, two tests, effect size, interval, many tests."""
import numpy as np
from scipy import stats


def repeated_holdout(X, y, predict_base, predict_alt, repeats=5, seed=0):
    """Ten paired MSE differences, base minus alt, from five 50/50 splits (Dietterich's 5x2 idea)."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(repeats):
        idx = rng.permutation(len(y))
        A, B = idx[: len(y) // 2], idx[len(y) // 2:]
        for tr, te in ((A, B), (B, A)):
            base = predict_base(X[tr], y[tr], X[te])
            alt = predict_alt(X[tr], y[tr], X[te])
            diffs.append(np.mean((base - y[te]) ** 2) - np.mean((alt - y[te]) ** 2))
    return np.array(diffs)


def sign_flip_p(diffs, rng, B=100_000):
    """Two-sided permutation test: under the null each pair's sign is exchangeable."""
    null = np.abs((rng.choice([-1, 1], (B, len(diffs))) * diffs).mean(1))
    return float((null >= abs(diffs.mean())).mean())


def cohens_d(diffs):
    return float(diffs.mean() / diffs.std(ddof=1))


def bootstrap_ci(diffs, rng, level=0.95, B=10_000):
    means = rng.choice(diffs, (B, len(diffs)), replace=True).mean(1)
    return tuple(np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2]))


def bh(p):
    """Benjamini-Hochberg adjusted p-values, returned in the input order."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def power(delta, sd, n, alpha=0.05):
    """Approximate power of a two-sided paired t-test (normal approximation)."""
    return float(stats.norm.cdf(abs(delta) * np.sqrt(n) / sd - stats.norm.ppf(1 - alpha / 2)))


def n_for_power(delta, sd, target=0.8, alpha=0.05):
    """Pairs needed for `target` power at the observed effect size."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(target)
    return int(np.ceil((z * sd / abs(delta)) ** 2))
