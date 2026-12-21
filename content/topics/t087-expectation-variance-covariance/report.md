# 087 — Expectation, variance & covariance

**Part:** Mathematical Foundations > Probability: Axioms → Random Variables → Expectation → Limit Theorems
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Three numbers summarize a random variable and a pair of them: the mean `E[X]` (where the distribution balances), the variance `Var(X)` (how far it spreads from that point) and the covariance `Cov(X,Y)` (how two variables move together). Everything downstream in ML uses them: MSE is a variance plus a squared bias, PCA is an eigendecomposition of a covariance matrix, batch-norm divides by a standard deviation, and the noise in a mini-batch gradient has variance `σ²/B`.

The section's long read (`content/book/ch02/04-probability-statistics.md`, "Expectation, Variance, and Friends") covers the same ground compactly. These notes go deeper on each of the eight syllabus points, keep one running example, and end with where each object appears in ML.

## The running example

`X` takes 1, 2, 3, 4 with probabilities 0.1, 0.2, 0.3, 0.4.

| x | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| p(x) | 0.1 | 0.2 | 0.3 | 0.4 |
| x·p(x) | 0.1 | 0.4 | 0.9 | 1.6 |
| x²·p(x) | 0.1 | 0.8 | 2.7 | 6.4 |

- `E[X] = 0.1 + 0.4 + 0.9 + 1.6 = 3.0`
- `E[X²] = 0.1 + 0.8 + 2.7 + 6.4 = 10.0`
- `Var(X) = E[X²] − (E[X])² = 10.0 − 9.0 = 1.0`
- `sd(X) = 1.0`
- median `= 3` (the CDF is 0.1, 0.3, 0.6, 1.0; 3 is the first value at or above 0.5), mode `= 4`.
- `E[1/X] = 0.1·1 + 0.2·0.5 + 0.3·(1/3) + 0.4·0.25 = 0.4`, which is **not** `1/E[X] = 0.333…`.

A second, joint example: `X ∈ {0,1}`, `Y ∈ {0,2}`.

| P(X,Y) | Y = 0 | Y = 2 | P(X) |
|---|---|---|---|
| X = 0 | 0.4 | 0.1 | 0.5 |
| X = 1 | 0.1 | 0.4 | 0.5 |
| P(Y) | 0.5 | 0.5 | 1 |

- `E[X] = 0.5`, `E[Y] = 1.0`
- `E[XY] = 1·2·0.4 = 0.8`
- `Cov(X,Y) = 0.8 − 0.5·1.0 = 0.3`
- `Var(X) = 0.5 − 0.25 = 0.25`, `Var(Y) = 2.0 − 1.0 = 1.0`
- `ρ = 0.3 / (0.5·1.0) = 0.6`
- `P(X=1, Y=2) = 0.4` but `P(X=1)·P(Y=2) = 0.25`, so `X` and `Y` are dependent.

---

## 1. Expectation & balance point ⭐

**Definition.** For a discrete `X` with PMF `p(x)`, `E[X] = Σ_x x·p(x)`, summing over the support. For a continuous `X` with density `f(x)`, `E[X] = ∫ x·f(x) dx`. The expectation is also called the mean or expected value, written `μ_X` or just `μ`.

**Balance point.** Put a weight of mass `p(x)` at each position `x` on a massless beam. The torque of a weight around a pivot `c` is `(x − c)·p(x)`; the beam balances when the torques sum to zero:

```
Σ (x − c) p(x) = 0  ⇔  Σ x p(x) = c Σ p(x) = c  ⇔  c = E[X]
```

So `E[X]` is exactly the center of mass of the distribution. It need not be a value the variable can take: a fair die has `E[X] = 3.5`, and a coin paying 1 or 0 has expectation 0.5. The physical reading also explains the tail behavior: a heavy right tail moves the pivot right, away from where most of the probability sits. The **median** is the different "center" that splits the mass in half and does not move with the tail.

**Properties that follow from the definition**

- `E[c] = c` for a constant.
- `E[aX + b] = a·E[X] + b` (affine maps of the values).
- `E[X] ≥ 0` when `X ≥ 0` almost surely; if `X ≥ 0` and `E[X] = 0` then `X = 0` a.s.
- Monotonicity: `X ≤ Y` a.s. ⇒ `E[X] ≤ E[Y]`.

**Existence.** The sum or integral must converge absolutely: `Σ |x| p(x) < ∞` or `∫ |x| f(x) dx < ∞`. If it does not, the expectation is undefined, not zero. The standard Cauchy distribution `f(x) = 1/(π(1+x²))` has ∫|x|f(x)dx = ∞: its "mean" is undefined even though symmetry suggests 0. The St. Petersburg game (payout `2^k` with probability `2^-k`) has `E = Σ 1 = ∞`: no finite fair entry price exists. Both are warnings that `E[X]` is a summary, not a property every distribution has.

**Where it misleads.** The mean is sensitive to outliers and to tail shape. For income, the mean is pulled up by a few large values while the median is the typical value. In ML, a mean loss can hide a long tail of catastrophic errors, which is why quantiles and worst-case slices sit next to it in evaluation.

*Sources: Berkeley Stat 20 notes (weighted average, balance point); Emory Math Center "Expected Value and Center of Mass"; Stigler, Stat 244 notes ch. 2; D. Joyce, Math 217 notes; Blitzstein & Hwang, Introduction to Probability ch. 4.*

## 2. Weighted averages

`E[X]` is the weighted average of the values of `X`, with weights `p(x)` that are non-negative and sum to 1. Three everyday forms:

1. **Grouped data.** If a sample has `c_k` copies of value `x_k` among `n` observations, the sample mean is `Σ x_k (c_k/n)`: the relative frequencies are the weights. As `n` grows the weights approach `p(x_k)` and the sample mean approaches `E[X]` (law of large numbers, topic 88).
2. **Weighted mean of group means.** For groups of sizes `n_g` with means `x̄_g`, the overall mean is `Σ (n_g/n) x̄_g`. This is why a macro-average over classes differs from a micro-average over examples.
3. **General weights.** For any non-negative weights `w_k` not necessarily summing to 1, the weighted mean is `(Σ w_k x_k)/(Σ w_k)`. Sample weights, class weights and importance weights all have this form.

**LOTUS (law of the unconscious statistician).** To average a function of `X` you do not need the distribution of `g(X)`:

```
E[g(X)] = Σ_x g(x) p(x)          E[g(X)] = ∫ g(x) f(x) dx
```

This is the formula that computes `E[X²]`, `E[1/X]`, `E[log p(X)]` (cross-entropy) and `E[ℓ(Y, f(X))]` (risk) directly from the known distribution of `X`.

**Importance sampling.** If you can sample from `q` but want an expectation under `p`, then

```
E_p[g(X)] = E_q[ g(X) · p(X)/q(X) ]
```

provided `q(x) > 0` wherever `p(x)g(x) ≠ 0`. The ratio `p/q` is a weight, and the estimator is a weighted average of samples from `q`. This is the same identity used in off-policy RL and in reweighting a biased evaluation set.

**Pitfall.** `E[g(X)] ≠ g(E[X])` in general. With the running example, `E[1/X] = 0.4` but `1/E[X] = 0.333`. Equality holds for affine `g` and, in one direction, for convex `g` by Jensen: `g(E[X]) ≤ E[g(X)]` for convex `g` (see §5).

*Sources: Stat 20 notes; Stigler ch. 2; probability4datascience §4.2 slides (LOTUS); D. Joyce Math 217 continuous expectation notes.*

## 3. Continuous expectation

For a continuous `X` with density `f`:

```
E[X] = ∫_{-∞}^{∞} x f(x) dx        E[g(X)] = ∫_{-∞}^{∞} g(x) f(x) dx
```

The sum became an integral and `p(x)` became `f(x)dx`, the probability of an infinitesimal interval. The density itself is not a probability and may exceed 1; only the integral over an interval is a probability.

**Worked cases**

- `X ~ Uniform(a,b)`, `f = 1/(b−a)` on `[a,b]`: `E[X] = (1/(b−a))·(b²−a²)/2 = (a+b)/2`, the midpoint by symmetry. `E[X²] = (a²+ab+b²)/3`, so `Var(X) = (b−a)²/12`.
- `X ~ Exponential(λ)`, `f = λe^{-λx}` on `x ≥ 0`: integration by parts gives `E[X] = 1/λ`; twice gives `E[X²] = 2/λ²`, so `Var(X) = 1/λ²`. The rate parameter has units 1/time, so the mean has units of time.
- `X ~ Normal(μ, σ²)`: `E[X] = μ` and `E[(X−μ)²] = σ²` by the standard Gaussian integral.
- `X ~ Beta(α,β)`: `E[X] = α/(α+β)`; the Beta is the distribution of a probability, so its mean is a natural point estimate.

**Tail-sum formula.** For `X ≥ 0`, `E[X] = ∫_0^∞ P(X > x) dx`. Useful when the CDF is easier than the density, and in ML for expected stopping times and expected returns.

**Why absolute convergence matters here too.** `∫ x f(x) dx` is an improper integral; it exists only when both `∫_{-∞}^0` and `∫_0^∞` are finite. The Cauchy density is the standard counterexample: it is symmetric, so the principal value is 0, but the expectation does not exist.

**Discrete and continuous are one idea.** With `F` the CDF, the Lebesgue–Stieltjes integral `∫ x dF(x)` covers both cases (and mixtures): the sum weights jumps of `F`, the integral weights its smooth part.

*Sources: MIT OCW 18.05, reading 6a "Expectation, Variance and Standard Deviation for Continuous Random Variables"; D. Joyce, Math 217 continuous notes; dlsun Introduction to Probability, lessons 37–38; probability4datascience §4.2.*

## 4. Linearity of expectation

For random variables `X, Y` with finite expectations and constants `a, b, c`:

```
E[aX + bY + c] = a·E[X] + b·E[Y] + c
```

More generally `E[Σ a_i X_i] = Σ a_i E[X_i]`, and for a countable family the same holds when the expectations exist.

**Proof (discrete).**

```
E[X+Y] = Σ_ω (X(ω)+Y(ω)) P(ω)
       = Σ_ω X(ω)P(ω) + Σ_ω Y(ω)P(ω)
       = E[X] + E[Y]
```

Nothing was assumed about independence. This is the whole point: linearity is a property of the sum over outcomes, not of the joint distribution.

**Indicator variables.** For an event `A`, let `I_A = 1` if `A` happens and 0 otherwise. Then `E[I_A] = P(A)`. If `N = Σ I_{A_i}` counts events, `E[N] = Σ P(A_i)`, with no independence needed.

**Three classic consequences**

- **Binomial mean.** `X = Σ_{i=1}^n I_i` with `I_i ~ Bernoulli(p)` gives `E[X] = np`, even though the `I_i` are independent here (the argument would not need it).
- **Fixed points of a random permutation.** `E[# fixed points] = n·(1/n) = 1` for every `n`, though the indicators are dependent. (And for `n ≥ 2`, `Var = 1`: `E[G²] = 1 + 2·C(n,2)/(n(n−1)) = 2`.)
- **Coupon collector.** Time to collect all `n` coupons is a sum of geometrics with success probabilities `(n−k+1)/n`, so `E[T] = n·H_n`, e.g. `5.5` for `n = 3`.

**ML use.** The mini-batch gradient is `(1/B) Σ ∇ℓ_i`, so `E[gradient] = ∇L`: an unbiased estimate of the full gradient. The sample mean is unbiased for the same reason. This is why linearity is the first tool in any learning-theory proof.

**What linearity does NOT give.** `E[XY] = E[X]E[Y]` requires independence (or at least zero covariance). `Var(X+Y) = Var(X)+Var(Y)` requires zero covariance, not just linearity of `E`. In the joint example, `E[XY] = 0.8 ≠ 0.5 = E[X]E[Y]`.

*Sources: MIT 6.1200J lecture 22; MIT 6.042J §18.5 (Lehman, Leighton & Meyer); Brilliant "Linearity of Expectation"; Markov Labs reference.*

## 5. Variance & distance from center ⭐

**Definition.**

```
Var(X) = E[(X − μ)²] = σ²        sd(X) = σ = √Var(X)
```

Variance is the mean squared distance from the mean. Squaring makes deviations positive and penalizes far values more; the standard deviation returns to the original units.

**Basic properties**

- `Var(X) ≥ 0`, with equality iff `X` is constant a.s.
- `Var(aX + b) = a² Var(X)`: shifts do not matter, scaling squares.
- `Var(X) = E[X²] − (E[X])²` (see §6).
- `Var(X) = Cov(X,X)` (see §7).

**The mean is the best constant predictor.** For any constant `c`:

```
E[(X−c)²] = E[((X−μ)+(μ−c))²]
          = Var(X) + 2(μ−c)E[X−μ] + (μ−c)²
          = Var(X) + (μ−c)²
```

minimized at `c = μ`. So the mean minimizes mean squared error among constants, which is why `E[Y]` is the constant baseline in regression. The median minimizes `E|X−c|` instead; for heavy tails it is the better summary.

**Jensen's inequality.** For convex `g`, `g(E[X]) ≤ E[g(X)]`. Taking `g(x)=x²` gives `(E[X])² ≤ E[X²]`, exactly `Var(X) ≥ 0`. Taking `g(x)=−log x` gives `−log E[X] ≤ E[−log X]`, the AM–GM-flavored inequality behind the maximum-entropy and KL arguments.

**Variance of a sum.**

```
Var(X+Y) = Var(X) + Var(Y) + 2Cov(X,Y)
```

If `X ⟂ Y`, `Cov = 0` and variances add. For `n` i.i.d. draws, `Var(X̄) = σ²/n`; the standard error is `σ/√n`. Averaging cuts noise linearly in the variance but only as `1/√n` in the standard deviation.

**Chebyshev preview.** `P(|X−μ| ≥ t) ≤ σ²/t²`. It is loose but assumption-free, and it is the bridge to topic 88's concentration inequalities.

**Bias–variance.** For an estimator `θ̂` of `θ`:

```
E[(θ̂ − θ)²] = Var(θ̂) + (E[θ̂] − θ)²  =  variance + bias²
```

The same identity for predictions: `E[(Y − f̂(X))²] = σ²_noise + bias² + variance over training sets`. More flexible models trade bias down for variance up; regularisation trades the other way.

*Sources: Siegrist, Probability, Mathematical Statistics and Stochastic Processes §4.3 (LibreTexts); MIT 18.440 lecture 10; Grinstead & Snell §6.2; Aldridge MATH1710 lecture 10.*

## 6. Variance shortcut formula

```
Var(X) = E[X²] − (E[X])²
```

**Proof.** Let `μ = E[X]`. Expand the square and use linearity:

```
Var(X) = E[(X−μ)²]
       = E[X² − 2μX + μ²]
       = E[X²] − 2μE[X] + μ²
       = E[X²] − 2μ² + μ²
       = E[X²] − μ²
```

The shortcut is one pass over the values (accumulate `Σ x p`, `Σ x² p`) instead of two (first the mean, then the squared deviations). For the running example: `10.0 − 3.0² = 1.0`.

**Common distributions**

- Bernoulli(p): `E=p`, `E[X²]=p`, `Var = p(1−p)`.
- Binomial(n,p): `Var = np(1−p)`.
- Poisson(λ): `E[X²] = λ + λ²`, `Var = λ` (mean equals variance).
- Geometric(p): `Var = (1−p)/p²`.
- Uniform(a,b): `(b−a)²/12`.
- Exponential(λ): `1/λ²`.
- Fair die: `91/6 − (7/2)² = 35/12 ≈ 2.917`.

**Population vs sample.** For data, `(1/n)Σ(x_i−x̄)²` is the population-style variance (`np.var`, `ddof=0`). The unbiased estimator of the population variance is `s² = (1/(n−1))Σ(x_i−x̄)²` (`np.var(ddof=1)`, `np.cov`).

Why `n−1`: `Σ(x_i−x̄)² = Σ(x_i−μ)² − n(x̄−μ)²`, so taking expectations gives `nσ² − n(σ²/n) = (n−1)σ²`. Dividing by `n` leaves `((n−1)/n)σ²`, biased low; dividing by `n−1` is unbiased. The data were centered at `x̄`, which had to be estimated, so one degree of freedom is gone.

**Numerical warning.** `E[X²] − μ²` subtracts two large, close numbers when the mean is large relative to the spread, and loses digits. Use Welford's online update (`delta = x−mean; mean += delta/n; M2 += delta·(x−mean)`) or shift the data by a known center before squaring.

*Sources: Stat 20 notes; Cornell CS 2800 lecture 16; dlsun lesson 28; Binh Ho "Bessel's correction"; Emory Math Center "Bessel's Correction"; Gundersen blog.*

## 7. Covariance ⭐

**Definition.** For jointly distributed `X, Y` with finite second moments:

```
Cov(X,Y) = E[(X−E[X])(Y−E[Y])] = E[XY] − E[X]E[Y]
```

The sign tells the direction of linear co-movement: positive when both tend to be above their means together, negative when one is above while the other is below. The magnitude is in the units of `X` times the units of `Y`, so it is not comparable across problems.

**Properties (bilinear and symmetric)**

- `Cov(X,Y) = Cov(Y,X)`, and `Cov(X,X) = Var(X)`.
- `Cov(aX+b, cY+d) = ac·Cov(X,Y)`: shifts vanish, scales multiply.
- `Cov(X+Y, Z) = Cov(X,Z) + Cov(Y,Z)`.
- `Var(Σ a_i X_i) = Σ_i a_i² Var(X_i) + 2Σ_{i<j} a_i a_j Cov(X_i,X_j)`.

The joint example: `Cov = 0.8 − 0.5 = 0.3`; also `Var(X+Y) = 0.25 + 1.0 + 2·0.3 = 1.85`, which matches the direct computation `E[(X+Y)²] − 1.5² = 4.1 − 2.25`.

**Independence ⇒ zero covariance, not conversely.** If `X ⟂ Y`, then `E[XY] = E[X]E[Y]` and `Cov = 0`. The converse fails: let `X` be uniform on `{−1,0,1}` and `Y = X²`. Then `E[X] = 0` and `E[XY] = E[X³] = 0`, so `Cov = 0`, yet `Y` is determined by `X`. Same for `X ~ N(0,1)`, `Y = X²`. Zero covariance only rules out a *linear* relationship. For a jointly Gaussian pair, zero covariance does imply independence.

**Covariance matrix.** For a random vector `X = (X₁,…,X_d)` with mean `μ`:

```
Σ = E[(X−μ)(X−μ)^T]        Σ_ij = Cov(X_i, X_j)
```

`Σ` is symmetric and positive semidefinite: for any `a`, `a^TΣa = E[(a^T(X−μ))²] = Var(a^TX) ≥ 0`. Diagonal entries are variances, off-diagonal entries are covariances. It is the object a multivariate Gaussian is parameterized by, the object PCA diagonalizes (eigenvectors = directions, eigenvalues = variance along them), and the object whitening turns into the identity (`Σ^{-1/2}(X−μ)`).

**Sample covariance.** `(1/(n−1))Σ(x_i−x̄)(y_i−ȳ)`, used by `np.cov` and `pandas.DataFrame.cov`; `corr` normalizes it.

*Sources: MIT 6.436J lecture 6; UCSD Math 180B covariance notes; Sharpe, "Correlation and linear least squares prediction"; Encyclopedia of Mathematics, "Covariance matrix"; Columbia PCA notes (Hsu); Clinical Biostats "Mixed moments and covariance".*

## 8. Correlation ⭐

```
ρ(X,Y) = Corr(X,Y) = Cov(X,Y) / (σ_X σ_Y),     σ_X, σ_Y > 0
```

**Properties**

- Unit-free and in `[−1, 1]`.
- `ρ(aX+b, cY+d) = sign(ac)·ρ(X,Y)`: invariant to shifts and to positive rescaling.
- `|ρ| = 1` iff `Y = aX + b` a.s. with `a ≠ 0`; `ρ = 1` for `a > 0`, `ρ = −1` for `a < 0`.
- `ρ` is the cosine of the angle between centered `X` and `Y` in the `L²` inner product `⟨U,V⟩ = E[UV]`.
- `ρ²` is the fraction of `Var(Y)` explained by the best linear predictor of `Y` from `X`.

**The bound.** Let `U = (X−μ_X)/σ_X`, `V = (Y−μ_Y)/σ_Y`, both with mean 0 and variance 1. Then `0 ≤ E[(U ± V)²] = 2 ± 2ρ`, so `−1 ≤ ρ ≤ 1`. Equality forces `U = ±V` a.s., i.e. a perfect line.

**What it does not say.** `ρ = 0` means no *linear* trend; `X` and `X²` can be perfectly dependent with `ρ = 0`. `ρ ≠ 0` does not mean causation, and it can be produced by a confounder. Range restriction changes it: a correlation in a selected subgroup can differ wildly from the full population. Grouping can flip its sign (Simpson's paradox / ecological fallacy). Anscombe's quartet makes the point visually: four datasets with the same means, variances, `r ≈ 0.816` and regression line, but completely different shapes. Always plot.

**Correlation matrix.** `R = D^{-1/2} Σ D^{-1/2}` where `D = diag(Σ)`. Diagonal is 1, entries are pairwise correlations. It is the covariance matrix of standardized features.

**Alternatives.** Spearman's rank correlation replaces values by ranks and captures any monotone relationship; distance correlation and mutual information capture nonlinear dependence. Mutual information is the topic 92 relative.

*Sources: UCSD Math 180B §3–5; Sharpe notes; J-Kit "Correlation is not causation"; Kovashikawa "Zero correlation does not imply independence"; Wikipedia "Anscombe's quartet"; LeetML "Zero correlation does not imply independence".*

---

## Friends: the rest of the summary toolkit

**Moments.** Raw moments `m_k = E[X^k]`; central moments `μ_k = E[(X−μ)^k]`. `μ_2 = Var`, `μ_3/σ³ = skewness`, `μ_4/σ⁴ = kurtosis` (excess kurtosis subtracts the Gaussian's 3). The Gaussian has skewness 0 and excess kurtosis 0.

**Moment generating function.** `M_X(t) = E[e^{tX}]`; when it is finite around `t=0`, `M'(0) = E[X]`, `M''(0) = E[X²]`, so `Var = M''(0) − M'(0)²`. It also identifies distributions (uniquely when it exists in a neighborhood of 0). The characteristic function `E[e^{itX}]` always exists and is the heavy-tail-safe version.

**Conditional expectation.** `E[X|Y]` is a random variable (a function of `Y`). Tower property: `E[X] = E[E[X|Y]]`. Law of total variance:

```
Var(X) = E[Var(X|Y)] + Var(E[X|Y])
```

Within-group spread plus between-group spread. It is the exact identity behind the bias–variance decomposition and behind the EM algorithm's E-step.

**Median, mode, quantiles.** The median minimizes `E|X−c|` and is robust to tails; the mode is the most likely value (for continuous distributions, the density maximum); quantiles give `P(X ≤ q_t) = t`.

**Geometry.** Square-integrable random variables form a Hilbert space with inner product `E[UV]`. Expectation is the projection onto constants, `E[X]` is the closest constant to `X`, and `Cov` is the inner product of centered variables. `ρ` is the cosine. Regression is projection onto the span of a feature.

## Where this lands in ML

- **Loss functions.** Cross-entropy is `E[−log p_model(Y|X)]`; MSE is `E[(Y−f(X))²]`. Both are expectations over the data distribution, approximated by the empirical average.
- **Gradient noise.** For a mini-batch of `B` i.i.d. examples, `Var(ĝ) = σ²/B`. Doubling the batch halves the variance, i.e. divides the standard deviation by √2.
- **Normalization.** BatchNorm and LayerNorm compute exactly `(x−μ)/σ` per feature/example, then learn a scale and shift.
- **PCA and whitening.** Eigendecomposition of `Σ`; trace is total variance; whitening divides by eigenvalues.
- **Gaussian models.** The log-density is `−½ log det Σ − ½ (x−μ)^T Σ^{-1} (x−μ)`: covariance inverse weights the squared distance (Mahalanobis), which is why correlated features are not double-counted.
- **Bias–variance.** The U-curve of generalization error is the `bias² + variance` identity read against model complexity.
- **Estimators.** `E[θ̂] − θ` is bias, `Var(θ̂)` is spread; MSE combines them. `n−1` vs `n` is the smallest instance of the tradeoff.

## Pitfalls checklist

- `E[g(X)] ≠ g(E[X])` (except affine `g`; inequality direction by Jensen for convex/concave).
- `Var(X+Y) = Var(X)+Var(Y)` only when `Cov = 0`.
- `Cov = 0` does not mean independent.
- Correlation is not causation, and not even all dependence.
- Covariance is unit-dependent; correlation is not.
- The mean may not exist (Cauchy, St. Petersburg); always ask about the tail.
- Use `n−1` for the unbiased sample variance; know which divisor your library uses.
- `E[X²] − μ²` can cancel catastrophically in floating point; shift or use Welford.
- A sample average is not the expectation; it is an estimator with its own variance `σ²/n`.

## Sources

**Primary texts (the canonical treatments)**

- Kolmogorov, *Foundations of the Theory of Probability* (1933): the axioms, random variables, expectation as integral.
- Feller, *An Introduction to Probability Theory and Its Applications*, Vol. I (ch. IX–X: expectation and variance, including the St. Petersburg example) and Vol. II (conditional expectation, martingales).
- Billingsley, *Probability and Measure*: `∫ X dP`, absolute integrability, the standard construction.
- Durrett, *Probability: Theory and Examples*: expectation, covariance, laws of large numbers.
- Casella & Berger, *Statistical Inference*: moments, the `n−1` correction, MSE decomposition.
- Blitzstein & Hwang, *Introduction to Probability*: center of mass, linearity, variance, covariance.

**Open notes actually read for this report**

- Berkeley Stat 20, Expected Value and Variance: https://stat20.berkeley.edu/fall-2026/3-generalization/05-ev-se/notes.html
- Emory Math Center, Expected Value and Center of Mass: https://mathcenter.oxford.emory.edu/site/math117/expectedValueAndCenterOfMass
- Emory Math Center, Bessel's Correction: https://mathcenter.oxford.emory.edu/site/math117/besselCorrection
- Stigler, Stat 244 ch. 2 notes: https://www.stat.uchicago.edu/~stigler/Stat244/ch2withfigs.pdf
- probability4datascience, §3.4 Expectation slides: https://probability4datascience.com/files/Slides/ch03_sec04_expectation.pdf
- probability4datascience, §4.2 Expectation and Variance slides: https://probability4datascience.com/files/Slides/ch04_sec02_expectation.pdf
- dlsun, Introduction to Probability, Variance: https://dlsun.github.io/probability/variance.html
- dlsun, Expected Value of Continuous Random Variables: https://dlsun.github.io/probability/ev-continuous.html
- dlsun, LOTUS for Continuous Random Variables: https://dlsun.github.io/probability/lotus-continuous.html
- MIT OCW 18.05, reading 6a: https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_class06-prep-a.pdf
- MIT OCW 18.440, lecture 10 (variance): https://ocw.mit.edu/courses/18-440-probability-and-random-variables-spring-2014/2937276069c34885c7da6c1e66cf9e0d_MIT18_440S14_Lecture10.pdf
- MIT OCW 6.436J, lecture 6 (covariance and correlation): https://ocw.mit.edu/courses/6-436j-fundamentals-of-probability-fall-2018/f6a391ad22d454dea0903bb72eb58728_MIT6_436JF18_lec06.pdf
- MIT OCW 6.1200J, lecture 22 (linearity): https://ocw.mit.edu/courses/6-1200j-mathematics-for-computer-science-spring-2024/mit6_1200j_s24_lec22.pdf
- MIT 6.042J, §18.5 Linearity of Expectation: https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/mit6_042js15_session32.pdf
- UCSD Math 180B, covariance and bivariate normal: https://mathweb.ucsd.edu/~pfitz/downloads/courses/winter21/math180b/cov_normal.pdf
- Sharpe, Correlation and linear least squares prediction: https://mathweb.ucsd.edu/~msharpe/correlation.pdf
- Clinical Biostats, Cauchy–Schwarz bound for covariance: https://www.clinicalbiostats.com/tutorials/graduate-statistics-theory-1/the-cauchy-schwarz-bound-for-covariance
- Aldridge, MATH1710 lecture 10: https://mpaldridge.github.io/math1710/L10-expectation.html
- Binh Ho, Bessel's correction: https://callmequant.github.io/notes/bessel-correction
- Gundersen, Proof of Bessel's correction: https://gregorygundersen.com/blog/2019/01/11/bessel
- Siegrist, §4.3 Variance (LibreTexts): https://stats.libretexts.org/Bookshelves/Probability_Theory/Probability_Mathematical_Statistics_and_Stochastic_Processes_(Siegrist)/04%3A_Expected_Value/4.03%3A_Variance
- Grinstead & Snell, §6.2 Variance of Discrete Random Variables: https://stats.libretexts.org/Bookshelves/Probability_Theory/Introductory_Probability_%28Grinstead_and_Snell%29/06%3A_Expected_Value_and_Variance/6.02%3A_Variance_of_Discrete_Random_Variables
- Hsu, Columbia, PCA notes: https://www.cs.columbia.edu/~djhsu/AML/lectures/notes-pca.pdf
- MIT OCW 18.650, PCA lecture: https://ocw.mit.edu/courses/18-650-statistics-for-applications-fall-2016/d85e1a9d113142ade8ce5e4f5ef0b4e8_MIT18_650F16_PCA.pdf
- Encyclopedia of Mathematics, Covariance matrix: https://encyclopediaofmath.org/wiki/Covariance_matrix
- Wikipedia, Anscombe's quartet: https://en.wikipedia.org/wiki/Anscombe%27s_quartet
- Clinical Biostats, Proving the law of total variance: https://www.clinicalbiostats.com/tutorials/graduate-statistics-theory-1/proving-the-law-of-total-variance
- MIT OCW 15.097, lecture 4 (bias–variance): https://ocw.mit.edu/courses/15-097-prediction-machine-learning-and-statistics-spring-2012/dec694eb34799f6bea2e91b1c06551a0_MIT15_097S12_lec04.pdf
- Stanford Encyclopedia of Philosophy, The St. Petersburg Paradox: https://plato.stanford.edu/entries/paradox-stpetersburg
- Wikipedia, St. Petersburg paradox: https://en.wikipedia.org/wiki/St._Petersburg_paradox
- probability.app, Cauchy distribution: https://probability.app/distributions/cauchy
- NIST, Cauchy distribution: https://www.itl.nist.gov/div898/handbook/eda/section3/eda3663.htm
