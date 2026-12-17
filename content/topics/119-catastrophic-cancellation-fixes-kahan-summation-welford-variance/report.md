# 119 — Catastrophic cancellation; fixes: Kahan summation, Welford variance

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The stable implementations. Kahan (compensated) summation: `sum = 0, c = 0; y = x − c; t = sum + y; c = (t − sum) − y; sum = t;` — the correction term c recovers the low-order bits lost in each addition, making the error independent of the number of terms at the cost of four operations per addition. Watch out: `-ffast-math` may simplify c to zero and silently remove the correction. Pairwise/blocking: add in a tree, or sum blocks and then sum the block totals; error grows with the logarithm of the count instead of linearly and vectorises well. Welford's online algorithm (1962): M_k = M_{k−1} + (x_k − M_{k−1})/k and S_k = S_{k−1} + (x_k − M_{k−1})(x_k − M_k), σ² = S_k/k, s² = S_k/(k−1); the deviations stay small so the subtraction stays safe, m2 can never become negative, and the same idea extends to covariance and chunk-merging. Welford is better than the naive mean because the running mean stays at input magnitude instead of growing without bound. The naive alternative overflows DBL_MAX and loses mantissa bits. Kahan is the mean's complement — apply it to the sum, use Welford for the variance. Non-associativity: (a+b)+c ≠ a+(b+c), so thread counts change results and parallel reductions must be fixed. Conclusion: never trust the textbook formulas; use the compensated or incremental implementations.

## Deep reads

### Source 1: Geodesic — Kahan code, Welford code, pairwise/blocking, non-associativity
**URL:** https://geodesicpartners.co.uk/qd-numerical-stability
**Author:** Dylan (Geodesic, Quant Developer HFT course)
- "Kahan (compensated) summation keeps a running correction for the bits lost at each step: double sum = 0, c = 0; c accumulates the lost low-order bits; for double x : xs { double y = x − c; double t = sum + y; c = (t − sum) − y; sum = t; }"
- "The error becomes independent of the number of terms, at the cost of four operations per addition instead of one."
- "Note that -ffast-math may algebraically simplify c to zero and silently remove the correction."
- "Pairwise or blocked summation: add in a tree, or sum blocks and then sum the block totals. Error grows with the logarithm of the count instead of linearly, and it vectorises well."
- "Welford's method updates the mean and the sum of squared deviations from the current mean, one observation at a time: struct RunningStats { int64_t n = 0; double mean = 0, m2 = 0; void add(double x) { ++n; double d = x - mean; mean += d / n; m2 += d * (x - mean); } double variance() const { return n > 1 ? m2 / (n - 1) : 0.0; } }"
- "Every subtraction is between numbers close to each other only when the deviation is small, so the result keeps its precision. m2 can never become negative. The same idea extends to covariance, and to combining statistics computed on separate chunks or threads."
- "Floating-point addition is not associative: (a + b) + c and a + (b + c) can differ. A parallel or vectorised sum gives slightly different results from a sequential one, and different thread counts give different results."

### Source 2: Wikipedia — Welford's online algorithm, M2, two-pass, Chan pairwise
**URL:** https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance
**Author:** Wikipedia editors
- "Welford's online algorithm: class WelfordVariance { def __init__(self): self.mean = 0.0; self.count = 0; self.M2 = 0.0; def add_variable(self, x): self.count += 1; old_mean = self.mean; self.mean += (x - self.mean) / self.count; self.M2 += (x - old_mean) * (x - self.mean); def get_variance(self): return self.M2 / self.count; def get_sample_variance(self): return self.M2 / (self.count - 1) }."
- "A better quantity for updating is the sum of squares of differences from the current mean, here denoted M2,n: M2,n = M2,n−1 + (x_n − x̄_{n−1})(x_n − x̄_n). σ²_n = M2,n / n; s²_n = M2,n / (n−1)."
- "This algorithm is much less prone to loss of precision due to catastrophic cancellation, but might not be as efficient because of the division operation inside the loop."
- "For a particularly robust two-pass algorithm for computing the variance, one can first compute and subtract an estimate of the mean, and then use this algorithm on the residuals."
- "Chan et al. generalized them into a 'pairwise algorithm' which computes the variance of a set by partitioning it into two subsets, computing their second order statistics recursively, and then combining them with an updating rule."

### Source 3: nullbuffer — why Welford is stable, overflow, Kahan as complement
**URL:** https://nullbuffer.com/articles/welford_algorithm.html
**Author:** nullbuffer
- "The proposed way of computing the running average is more numerically stable. In this case numerical stability refers to a potential loss of precision: in the second method, the intermediate result (sum) will tend to grow without bound, which means we will eventually lose low-end precision."
- "In the first method since we are looking at the relative values, the intermediate result should stay of a roughly similar magnitude from the input data meaning that it will retain precision better."
- "Overflow: sum += x; navg = sum / i; in the above code suppose we have large numbers, then the value of their sum may exceed DBL_MAX causing overflow which is not the case in the other approach."
- "NOTE: In this discussion we are not considering the potential loss of precision introduced by adding two numbers that differ in magnitude by the significant digits available (e.g. 1 + 1e-12), in these cases Kahan summation algorithm can be used to compensate for these errors."
- "As the numbers grow larger, the exponent ... begins to increase, which means that the significant digits begin to move away from the binary-point."

## The single fact

The fixes: Kahan's correction term c recovers lost bits (error independent of term count); Welford's M₂ recursion keeps deviations small (m₂ can never go negative); and non-associativity makes thread counts change results, so fixed reduction orders are mandatory.

## Source list

1. `geodesic-fixes.md` — Kahan loop, -ffast-math caveat, Welford code, pairing/blocking, non-associativity
2. `wiki-welford.md` — M₂ recurrence, σ², s², two-pass alternative, Chan pairwise
3. `nullbuffer.md` — why Welford stays stable (means stay near input magnitude), overflow of naive, Kahan as complement
