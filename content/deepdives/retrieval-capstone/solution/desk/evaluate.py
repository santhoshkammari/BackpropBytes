"""Honest numbers: per-query metrics, paired bootstrap intervals, slices."""
import math
from collections import defaultdict

import numpy as np


def recall_at_k(ranked, gold, k=10):
    return float(gold in ranked[:k])


def mrr(ranked, gold):
    for r, i in enumerate(ranked, 1):
        if i == gold:
            return 1.0 / r
    return 0.0


def ndcg_at_k(ranked, gains, k=10):
    dcg = sum(gains.get(i, 0) / math.log2(r + 2) for r, i in enumerate(ranked[:k]))
    ideal = sum(g / math.log2(r + 2) for r, g in enumerate(sorted(gains.values(), reverse=True)[:k]))
    return dcg / ideal if ideal else 0.0


def bootstrap_ci(values, n=2000, seed=0, stat=np.mean):
    v = np.asarray(values, dtype=float)
    if not len(v):
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    samples = stat(v[rng.integers(0, len(v), size=(n, len(v)))], axis=1)
    return float(stat(v)), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def paired_bootstrap(a, b, n=2000, seed=0):
    """Mean(a - b) with a 95% interval; rows are the same queries in both lists."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    samples = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def slice_table(rows, key, metric):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r[metric])
    return {g: (len(v), float(np.mean(v))) for g, v in sorted(groups.items())}


def kappa(a, b):
    """Cohen's kappa: agreement beyond chance, for two label lists."""
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
