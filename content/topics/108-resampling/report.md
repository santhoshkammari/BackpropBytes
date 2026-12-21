# 108 — Resampling

**Part:** 03 Mathematical Foundations
**Section:** Statistical Inference & Experimentation
**Status:** done
**Method:** plug-in principle → bootstrap → bootstrap CIs → permutation tests → failure modes; facts cross-checked across sources, seeded examples actually run.

## What we are looking at

Resampling answers "how much would this statistic wobble if I had drawn another sample?" without a formula for the statistic's distribution. The observed sample stands in for the population (the plug-in principle) and the computer draws the "other samples" from it.

The two workhorses:

- **Bootstrap**: resample the data **with replacement** to approximate the *sampling distribution* of an estimator → standard error, bias, confidence intervals.
- **Permutation test**: shuffle the **labels** (without replacement) to get the distribution of a test statistic *under H0* → p-value.

Both are Monte Carlo: they trade a hard exact formula for many cheap recomputations. Both are exact only in special cases; both are asymptotically justified by the same idea.

## The plug-in principle

Let `F` be the unknown population cdf and `θ = T(F)` the parameter (e.g. the mean is `T(F) = ∫ x dF(x)`). The empirical cdf `F̂` puts mass `1/n` on each `x_i`, so `θ̂ = T(F̂)` is the estimate.

The bootstrap world replaces `F` by `F̂` and draws `x* ~ F̂`. One idea, two uses:

- **Sampling distribution**: the distribution of `T(F̂*) − T(F̂)` mimics that of `T(F̂) − T(F)`.
- **Null distribution**: impose H0 on `F̂` (e.g. by permuting labels) and look at `T(F̂*)`.

Efron (1979) introduced the bootstrap this way: a computer-age replacement for the jackknife and the delta method.

## Bootstrap

### Algorithm

For `b = 1..B`:

1. Draw `n` items from `x` with replacement: `x*_b`.
2. Compute `θ*_b = T(x*_b)`.

The `B` values form the **bootstrap distribution**.

With replacement is the point: drawing from `F̂` means every item has probability `1/n` on every draw. Without replacement you would only ever see permutations of the same data, which carries no information about sampling variability.

### What lands in a resample

`P(a given item is never drawn) = (1 − 1/n)^n → e⁻¹ ≈ 0.368`.

So asymptotically about **63.2%** of the items appear at least once and **36.8%** are left out. The limit is the e⁻¹ number; at `n = 10` the fraction is 65.1%, at `n = 100` it is 63.4%, at `n = 1000` it is 63.23%.

The number of *distinct* resamples is the number of size-`n` multisets from `n` items, `C(2n−1, n)`:

| n | distinct resamples |
|---:|---:|
| 5 | 126 |
| 10 | 92,378 |
| 20 | 68,923,264,410 (6.89×10¹⁰) |
| 30 | 59,132,290,782,430,712 (5.91×10¹⁶) |

So beyond `n = 10` you cannot enumerate; `B` is a Monte Carlo choice.

### Choosing B

- **SE and bias**: `B = 1,000–2,000` is plenty; the Monte Carlo error of an SE shrinks like `B^{-1/2}`.
- **CI tails and BCa**: 10,000+ is safer, because only about `αB` points sit in a tail and the BCa levels depend on tail counts.
- `scipy.stats.bootstrap` defaults: `n_resamples=9999`, `confidence_level=0.95`, `method='BCa'`.
- Taking `B` so that `αB` is an integer (`B = 999` or `1999` at `α = 0.05`) makes the percentile endpoints land on order statistics instead of interpolating between them. Convenience, not a requirement.

### The bootstrap distribution

- `SE_boot = SD(θ*_1..θ*_B)` (with `ddof=1`).
- `bias_boot = mean(θ*) − θ̂`.
- It is centered near `θ̂`, **not** near `θ`. It estimates the *shape* of the sampling distribution, not its center.

## Bootstrap confidence intervals

Write `q_p` for the `p`-quantile of the bootstrap replicates.

### Percentile

`[q_{α/2}, q_{1−α/2}]` for a `1−α` interval.

- First-order accurate: coverage error `O(n^{-1/2})`, the same order as the normal interval.
- Transformation-respecting and range-preserving: if you bootstrap `log θ` and map back, you get the same interval.
- Weak for biased statistics: the interval inherits the estimator's bias.

### Basic (reverse percentile)

`[2θ̂ − q_{1−α/2}, 2θ̂ − q_{α/2}]`.

From the pivot `θ* − θ̂ ≈ θ̂ − θ`. It mirrors the percentile interval, so it corrects skewness in the opposite direction. Not range-preserving (a proportion interval can leave [0, 1]).

### Bootstrap-t (studentized)

`t*_b = (θ*_b − θ̂) / σ̂*_b`, then `[θ̂ − q_{1−α/2}(t*)·σ̂, θ̂ − q_{α/2}(t*)·σ̂]`.

- Second-order accurate: coverage error `O(n^{-1})`.
- Needs `σ̂*_b` for every resample → a nested bootstrap (each outer resample needs its own inner resamples) → expensive.
- Not transformation-invariant, not range-preserving. Works well for location parameters, less well for correlations.

### BCa (bias-corrected and accelerated)

Uses the same replicates at **adjusted levels**:

```
α1 = Φ( z0 + (z0 + z(α/2))   / (1 − a·(z0 + z(α/2))) )
α2 = Φ( z0 + (z0 + z(1−α/2)) / (1 − a·(z0 + z(1−α/2))) )
```

with `z(p) = Φ⁻¹(p)` the standard normal quantile and

- `z0 = Φ⁻¹( #{θ*_b < θ̂} / B )` — the **bias correction**, really a median-bias measure: it shifts the level when the bootstrap distribution sits off-center.
- `a = Σ d_i³ / (6·(Σ d_i²)^{3/2})`, with `d_i = θ̂_(·) − θ̂_(i)` from the jackknife (θ̂_(i) = estimate with x_i left out, θ̂_(·) = their average) — the **acceleration**, estimating how fast the SE changes with θ.

The interval is `[q_{α1}, q_{α2}]`.

- If `z0 = a = 0` then `α1 = α/2`, `α2 = 1 − α/2`, and BCa is exactly the percentile interval.
- Second-order accurate `O(n^{-1})`, transformation-respecting, range-preserving.
- Default method in `scipy.stats.bootstrap`; available in R as `boot.ci(type = "bca")`.

### Accuracy order in one line

percentile `O(n^{-1/2})` (first order) · BCa and bootstrap-t `O(n^{-1})` (second order).

### Worked example (seeded, actually run)

20 draws from Exp(1), seed 0, θ = mean, `B = 2000`:

- `θ̂ = 1.3528`, bootstrap mean `1.3497`, `SE = 0.3247`, bias `−0.0031`
- percentile `[0.7539, 2.0540]`
- basic `[0.6516, 1.9518]`
- BCa `[0.8467, 2.1866]`

The data are right-skewed; BCa moves both endpoints up relative to the percentile interval. That is the bias correction (`z0 > 0`) and acceleration doing their job.

## Permutation tests

### Idea

Test `H0`: the labels carry no information (both groups come from the same distribution). Under H0 the labels are **exchangeable**, so every relabeling of the pooled data is equally likely. Compare the observed statistic to its distribution over relabelings.

### Algorithm (two independent groups)

1. Pool the `n1 + n2` values.
2. For `b = 1..B`: shuffle the labels, split into groups of size `n1` and `n2`, recompute `d*_b`.
3. `p = (b + 1) / (B + 1)` where `b = #{|d*_b| ≥ |d_obs|}` for a two-sided test.

### Why the +1

Phipson & Smyth (2010): the naive `p = b/B` is invalid and can be exactly 0. Under H0 the observed labeling is itself one of `B+1` equally likely labelings, so it is counted too: `(b+1)/(B+1)`.

Consequence: the smallest p you can report is `1/(B+1)`. With `B = 999` that is `0.001`, no matter how extreme the data; to claim `p < 0.001` you need `B ≥ 9999`.

### Exact test

If you enumerate every split, `C(n1+n2, n1)`, you get the exact permutation p-value: 10 items split 5/5 → `C(10,5) = 252` labelings. Monte Carlo is for when that number explodes.

### Variants

- **Paired data**: permute the signs of the differences, or swap within each pair.
- **One-sided**: count `d* ≥ d_obs` instead of `|d*| ≥ |d_obs|`.
- **Any statistic**: difference in means, medians, t-statistic, correlation, ...
- The test is exact in the sense that its rejection probability under H0 is ≤ α, averaged over the randomization.

### Worked example (seeded, actually run)

Group A ~ Exp(1), 8 values; group B ~ Exp(2), 8 values: means `0.632` vs `1.533`, observed difference `0.901`. With `B = 5000` permutations, `b = 755`, so `p = 756/5001 = 0.1512`. Minimum possible p: `0.0002`.

## Bootstrap vs permutation

Good (2000): *"Permutations test hypotheses concerning distributions; bootstraps test hypotheses concerning parameters."*

- Bootstrap: estimates the sampling distribution of `θ̂` → SE, CI. You can also test H0 by resampling under a fitted null model.
- Permutation: builds the null distribution of a statistic by reshuffling → p-value, exact under exchangeability and with no parametric assumption.
- They answer different questions: "how uncertain is θ̂?" vs "is this pattern beyond what relabeling produces?".

## When resampling fails

### Dependence

i.i.d. is the bootstrap's assumption. For time series and clustered data, resample the right unit:

- **Block bootstrap** (Künsch 1989): resample contiguous blocks to keep local dependence.
- **Stationary bootstrap** (Politis & Romano 1994): random block lengths, gives a stationary resample.
- **Cluster bootstrap** for grouped data: resample clusters, not rows.

Permutation tests need care too: shuffling a time series destroys autocorrelation.

### Heavy tails

With infinite variance the bootstrap of the mean is inconsistent (Athreya 1987). Check for extreme values before trusting a mean's bootstrap CI.

### Non-smooth statistics

Statistics driven by a few extreme order statistics (`max`, `min`, extreme quantiles) are the classic failure: the bootstrap cannot create values beyond the sample. The median works but converges slowly.

### Small n and discrete data

Few distinct resamples, coarse bootstrap distribution, jumpy percentile intervals. For small `n` and discrete `θ`, the set of possible `θ*` is finite.

### Permutation specifics

Exchangeability must hold under H0: unequal variances break the plain pooled permutation test. Tiny groups cap the exact p at `1/C(n, n1)` and the Monte Carlo p at `1/(B+1)`.

### Everywhere

Resampling does not fix multiplicity, peeking, or a biased sample. It quantifies uncertainty conditional on the data you have.

## Practice

Python:

```python
import numpy as np
from scipy import stats
x = np.random.default_rng(0).exponential(1.0, 20)
res = stats.bootstrap((x,), np.mean, n_resamples=9999, method='BCa')
res.standard_error, res.confidence_interval
stats.permutation_test((a, b), lambda x, y: y.mean() - x.mean(), n_resamples=9999)
```

R: `boot()` + `boot.ci(type = c("perc", "basic", "stud", "bca", "norm"))`.

Rules of thumb:

- Set a seed and report `B`.
- Resample the right unit (row, block, cluster).
- Prefer BCa or bootstrap-t when the statistic is skewed; percentile when nearly pivotal.
- Never report `p = 0` from a permutation test.

## Sources

- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of Statistics* 7(1), 1–26.
- Efron, B. (1987). Better bootstrap confidence intervals. *JASA* 82(397), 171–185.
- Efron, B. & Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- DiCiccio, T. & Efron, B. (1996). Bootstrap confidence intervals. *Statistical Science* 11(3), 189–228.
- Davison, A. & Hinkley, D. (1997). *Bootstrap Methods and Their Application*. Cambridge University Press.
- Helwig, N. (2017). Bootstrap Confidence Intervals (course slides). University of Minnesota.
- Fisher, R. A. (1935). *The Design of Experiments*. Oliver & Boyd.
- Pitman, E. (1937). Significance tests which may be applied to samples from any populations. *J. R. Stat. Soc. Suppl.* 4, 119–130.
- Phipson, B. & Smyth, G. (2010). Permutation p-values should never be zero. *Statistical Applications in Genetics and Molecular Biology* 9(1), Article 39.
- Good, P. (2000). *Permutation Tests*. 2nd ed., Springer.
- Künsch, H. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17(3), 1217–1241.
- Politis, D. & Romano, J. (1994). The stationary bootstrap. *JASA* 89(428), 1303–1313.
- Athreya, K. (1987). Bootstrap of the mean in the infinite variance case. *Annals of Statistics* 15(2), 724–731.
- Singh, K. (1981). On the asymptotic accuracy of Efron's bootstrap. *Annals of Statistics* 9(6), 1187–1195.
- Bickel, P. & Freedman, D. (1981). Some asymptotic theory for the bootstrap. *Annals of Statistics* 9(6), 1196–1217.
- SciPy docs: `scipy.stats.bootstrap`, `scipy.stats.permutation_test`.
