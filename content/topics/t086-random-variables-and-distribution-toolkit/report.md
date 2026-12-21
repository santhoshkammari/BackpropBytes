# 086 — Random variables & the distribution toolkit

**Part:** 03 Mathematical Foundations > Probability: Axioms → Random Variables → Expectation → Limit Theorems
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## What we are looking at

The step where probability stops being about events and becomes about numbers you can do algebra on. A random variable turns outcomes into values; a distribution says how the values are spread; the PMF, PDF, CDF, quantile and moments are five views of that one object; and the toolkit is the short list of distributions that keep showing up in ML.

The checklist this covers (from `content/syllabus/03.md`): random variables and function types, PMF/PDF/CDF/quantiles/moments, joint and marginal distributions, continuous density, Bernoulli and Binomial, Poisson and Geometric, Categorical, Uniform and Exponential, Gaussian, Beta/Gamma/Dirichlet, and ML system connections.

---

## 1. A random variable is a function, not a variable

Given a probability space (Ω, 𝓕, P), a random variable is a function X: Ω → ℝ such that for every Borel set B the preimage X⁻¹(B) is an event in 𝓕 (Wikipedia: https://en.wikipedia.org/wiki/Random_variable). That last condition is the whole point: it lets us ask for P(X ∈ B) and get a number.

Two pieces to keep apart:

- X maps outcomes to numbers: X(ω).
- The **distribution** of X is the pushforward measure: P_X(B) = P(X⁻¹(B)) = P({ω : X(ω) ∈ B}).

So "X ~ F" is shorthand for "the pushforward of P under X is F". Once F exists we never need Ω again, which is why ML talks about distributions over numbers, vectors and tokens and never about sample spaces.

**Indicator variables are the bridge.** For an event A, 1_A(ω) = 1 if ω ∈ A and 0 otherwise, and 1_A ~ Bernoulli(P(A)). Every event question becomes an expectation of an indicator, and every classifier output is an indicator's probability.

**Types, by range and by CDF:**

- **Discrete:** values in a countable set (coins, counts, tokens); described by a PMF.
- **Continuous:** values in ℝ or an interval with a density; the CDF is continuous and usually differentiable.
- **Mixed:** both, e.g. a zero-inflated count: a point mass at 0 plus a continuous part elsewhere. The CDF handles all three uniformly; the PMF/PDF split does not.

A **random vector** X: Ω → ℝ^d is just d random variables on the same Ω. That is the object behind joint distributions (section 3).

---

## 2. Five views of one distribution

| Object | Symbol | Applies to | Must satisfy | Answers |
|---|---|---|---|---|
| PMF | p_X(x) = P(X = x) | discrete | p ≥ 0, ∑ p = 1 | exact probability of a value |
| PDF | f_X(x) | continuous | f ≥ 0, ∫ f = 1 | density; probability is an area |
| CDF | F_X(x) = P(X ≤ x) | every distribution | non-decreasing, right-continuous, limits 0 and 1 | probability of at most x |
| Quantile | Q(p) = inf{x : F(x) ≥ p} | every distribution | generalized inverse of F | where the p-fraction sits |
| Moments | E[Xⁿ], Var, MGF | when they exist | finite integrals/sums | location, spread, shape |

### 2.1 PMF

p_X(x) = P(X = x), non-negative and summing to 1 over the countable support (Wikipedia: https://en.wikipedia.org/wiki/Probability_mass_function). Bernoulli, Binomial, Poisson, Geometric and Categorical all live here. A PMF value **is** a probability, so it is always ≤ 1.

### 2.2 PDF

For a continuous X with CDF F, the density is f = F′ where F is differentiable, and F(x) = ∫₋∞ˣ f(t) dt. Then

P(a < X ≤ b) = F(b) − F(a) = ∫ₐᵇ f(x) dx.

Key points (Wikipedia: https://en.wikipedia.org/wiki/Probability_density_function):

- **f(x) is not a probability and can exceed 1.** Uniform(0, ½) has f(x) = 2 on (0, ½). The only requirement is ∫ f = 1.
- **P(X = x) = 0** for every x, so P(a ≤ X ≤ b) = P(a < X < b): endpoints do not matter.
- The density has units of probability per unit of x, so it changes when units change. A PMF has no units.
- Two densities can differ on a set of measure zero and describe the same distribution.

### 2.3 CDF

F_X(x) = P(X ≤ x) is defined for every distribution, discrete, continuous or mixed (Wikipedia: https://en.wikipedia.org/wiki/Cumulative_distribution_function). Properties:

- Non-decreasing, right-continuous, F(−∞) = 0, F(+∞) = 1.
- P(a < X ≤ b) = F(b) − F(a).
- Discrete X: a staircase, and the jump at x has size p(x).
- Continuous X: smooth (if the density exists).

The CDF is the canonical encoding: two distributions with the same CDF are the same distribution, and the CDF exists even when no PMF or PDF does.

### 2.4 Quantile

Q(p) = inf{x : F(x) ≥ p}, the generalized inverse of F (Wikipedia: https://en.wikipedia.org/wiki/Quantile_function). For continuous strictly increasing F it is simply F⁻¹. The median is Q(½), the quartiles Q(¼) and Q(¾), the percentiles Q(p/100).

Why it matters in code:

- **Inverse-transform sampling:** if U ~ Uniform(0,1), then Q(U) has CDF F, because P(Q(U) ≤ x) = P(U ≤ F(x)) = F(x). One uniform source plus a quantile function samples any distribution.
- **Exponential example:** F(x) = 1 − e^(−λx) gives Q(p) = −ln(1 − p)/λ (at p = ½, Q = ln 2 / λ).
- **Robust summaries:** median and quantiles do not blow up with outliers the way the mean does. Box plots, P50/P95 latency and percentile metrics are all this object.
- **Empirical quantiles:** sort the sample and read the p-th value (with an interpolation convention; numpy defaults to linear).

### 2.5 Moments

- E[X] = ∑ x p(x) (discrete) or ∫ x f(x) dx (continuous), when the sum or integral converges absolutely.
- The n-th **raw** moment is E[Xⁿ]; the n-th **central** moment is E[(X − μ)ⁿ].
- **Variance** is the second central moment: Var(X) = E[(X − μ)²] = E[X²] − μ². The shortcut form is what code uses (one pass over sums).
- **Skewness** = E[((X − μ)/σ)³] (asymmetry); **kurtosis** = E[((X − μ)/σ)⁴] (tail weight; excess kurtosis subtracts 3).
- **Moment-generating function** M(t) = E[e^(tX)], when it exists around 0: M⁽ⁿ⁾(0) = E[Xⁿ], and it uniquely determines the distribution. The characteristic function φ(t) = E[e^(itX)] always exists and does the same job.
- Moments do not always pin down a distribution (the log-normal is the classic warning), but the MGF does when it exists.

Memory hook: mean = balance point, variance = moment of inertia, MGF = the whole moment list packed into one function.

---

## 3. Joint and marginal distributions

For two random variables on the same Ω, the joint distribution describes them together:

- Discrete: p(x, y) = P(X = x, Y = y), with ∑ p = 1.
- Continuous: f(x, y) ≥ 0 with ∫∫ f = 1, and P((X, Y) ∈ A) = ∫∫_A f.
- Joint CDF: F(x, y) = P(X ≤ x, Y ≤ y).

From the joint you get everything else:

- **Marginal:** p_X(x) = ∑_y p(x, y), or f_X(x) = ∫ f(x, y) dy. "Ignore a variable" = sum or integrate it out.
- **Conditional:** p(y | x) = p(x, y) / p_X(x), defined when p_X(x) > 0. Bayes' theorem follows from it.
- **Independence:** X ⊥ Y iff p(x, y) = p_X(x) p_Y(y) for all x, y; equivalently p(y | x) = p_Y(y). Uncorrelated (Cov = 0) is weaker than independent.
- **Sums:** if Z = X + Y with X ⊥ Y, then p_Z(z) = ∑_k p_X(k) p_Y(z − k), or f_Z(z) = ∫ f_X(t) f_Y(z − t) dt. This convolution is why sums of Bernoullis are Binomial, sums of Poissons are Poisson and sums of normals are normal (Wikipedia: https://en.wikipedia.org/wiki/Relationships_among_probability_distributions).
- **Covariance:** Cov(X, Y) = E[(X − μ_X)(Y − μ_Y)] = E[XY] − μ_X μ_Y, and Var(X + Y) = Var X + Var Y + 2 Cov(X, Y). Correlation is Cov / (σ_X σ_Y).

ML view: a dataset is a joint sample of (features, label); the model learns a conditional p(y | x) or a marginal p(x); naive Bayes assumes features are independent given the class; the marginal likelihood p(x) is the denominator in Bayes.

---

## 4. Continuous density and change of variables

If Y = g(X) with g strictly monotone and differentiable, then

f_Y(y) = f_X(g⁻¹(y)) · |d/dy g⁻¹(y)|.

Push forward by the inverse map, then multiply by how much the map stretches space (the Jacobian). In d dimensions,

f_Y(y) = f_X(g⁻¹(y)) · |det J_{g⁻¹}(y)|.

Examples:

- **Log-normal:** X ~ Normal(μ, σ²) and Y = e^X, so f_Y(y) = (1/(yσ√(2π))) exp(−(ln y − μ)²/(2σ²)) for y > 0.
- **Affine:** Y = aX + b gives f_Y(y) = (1/|a|) f_X((y − b)/a). Location shifts, scale stretches.
- **Reparameterization trick:** z = μ + σ·ε with ε ~ Normal(0, 1) is exactly the affine case. It moves the randomness into ε and makes the path z(μ, σ) differentiable, which is what a VAE needs for gradients.
- **Inverse-transform sampling** is the special case g = Q: U ~ Uniform(0,1) → X = Q(U).

The Jacobian factor is the origin of the log-determinant term in normalizing flows:

log p_Y(y) = log p_X(g⁻¹(y)) + log |det J_{g⁻¹}(y)|.

---

## 5. The distribution toolkit

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Distributions grouped by support: 0 or 1 for Bernoulli; 0 to n for Binomial; counts for Poisson; trials for Geometric; 0 to 1 for Beta and Uniform; non-negative for Exponential and Gamma; the real line for Normal; the simplex for Dirichlet.">
<text class="h" x="20" y="22">The toolkit, grouped by what X can be</text>
<text class="s m" x="20" y="36">support</text>
<text class="s m" x="150" y="36">distribution</text>
<rect class="bx" x="150" y="44" width="120" height="26" rx="4"/><text class="s" x="210" y="62" text-anchor="middle">Bernoulli(p)</text>
<text class="s mono" x="20" y="62">{0, 1}</text>
<rect class="bx" x="150" y="78" width="120" height="26" rx="4"/><text class="s" x="210" y="96" text-anchor="middle">Binomial(n, p)</text>
<text class="s mono" x="20" y="96">{0, …, n}</text>
<rect class="bx" x="150" y="112" width="120" height="26" rx="4"/><text class="s" x="210" y="130" text-anchor="middle">Poisson(λ)</text>
<text class="s mono" x="20" y="130">ℕ, counts</text>
<rect class="bx" x="150" y="146" width="120" height="26" rx="4"/><text class="s" x="210" y="164" text-anchor="middle">Geometric(p)</text>
<text class="s mono" x="20" y="164">ℕ⁺, trials</text>
<rect class="bxa" x="150" y="180" width="120" height="26" rx="4"/><text class="s" x="210" y="198" text-anchor="middle">Beta(α, β)</text>
<rect class="bxa" x="290" y="180" width="120" height="26" rx="4"/><text class="s" x="350" y="198" text-anchor="middle">Uniform(0, 1)</text>
<text class="s mono" x="20" y="198">[0, 1]</text>
<rect class="bxa" x="150" y="214" width="120" height="26" rx="4"/><text class="s" x="210" y="232" text-anchor="middle">Exponential(λ)</text>
<rect class="bxa" x="290" y="214" width="120" height="26" rx="4"/><text class="s" x="350" y="232" text-anchor="middle">Gamma(α, β)</text>
<text class="s mono" x="20" y="232">[0, ∞)</text>
<rect class="bxa" x="150" y="248" width="120" height="26" rx="4"/><text class="s" x="210" y="266" text-anchor="middle">Normal(μ, σ²)</text>
<text class="s mono" x="20" y="266">ℝ</text>
<rect class="bxa" x="150" y="282" width="120" height="26" rx="4"/><text class="s" x="210" y="300" text-anchor="middle">Dirichlet(α)</text>
<text class="s mono" x="20" y="300">simplex</text>
<text class="s m" x="20" y="324">top four: discrete (PMF) · bottom four: continuous (PDF) · CDF covers all</text>
</svg>
<figcaption>One toolkit, organized by support: the same eight rows also tell you whether to reach for a PMF or a PDF.</figcaption>
</figure>

| Distribution | Support | PMF / PDF | Mean | Variance | ML use |
|---|---|---|---|---|---|
| Bernoulli(p) | {0, 1} | p if x = 1, else 1 − p | p | p(1 − p) | binary label, dropout mask, one token yes/no |
| Binomial(n, p) | {0, …, n} | C(n, k) pᵏ (1 − p)ⁿ⁻ᵏ | np | np(1 − p) | successes in n trials, pass@k counts |
| Categorical(p) | {1, …, K} | p_k | p (one-hot mean) | p_k(1 − p_k) per coordinate | next token, class label; softmax output |
| Geometric(p) | {1, 2, …} | (1 − p)ᵏ⁻¹ p | 1/p | (1 − p)/p² | wait for first success, stop token |
| Poisson(λ) | ℕ | e^(−λ) λᵏ / k! | λ | λ | counts, clicks, arrivals; Poisson regression |
| Uniform(a, b) | [a, b] | 1/(b − a) | (a + b)/2 | (b − a)²/12 | init, seeds, inverse-transform input |
| Exponential(λ) | [0, ∞) | λ e^(−λx) | 1/λ | 1/λ² | inter-arrival times, time to event |
| Normal(μ, σ²) | ℝ | (1/(σ√(2π))) e^(−(x−μ)²/(2σ²)) | μ | σ² | noise, latents, init, CLT limit |
| Beta(α, β) | [0, 1] | x^(α−1)(1−x)^(β−1) / B(α, β) | α/(α+β) | αβ/((α+β)²(α+β+1)) | prior over a probability, smoothing |
| Gamma(α, β) | [0, ∞) | β^α x^(α−1) e^(−βx) / Γ(α) | α/β | α/β² | wait for α events, precision prior, Poisson conjugate |
| Dirichlet(α) | simplex | (1/B(α)) ∏ x_k^(α_k−1) | α_k/α₀ | α_k(α₀−α_k)/(α₀²(α₀+1)) | prior over class probabilities, topic models |

Parameterizations to pin down before using a formula: Gamma is shape α and **rate** β here; Geometric counts **trials** (support 1, 2, …), and the "failures before success" version has support 0, 1, … with mean (1 − p)/p; Exponential is rate λ, so scipy's `scale` is 1/λ.

### 5.1 Relations worth knowing

- Bernoulli = Binomial(1, p) = Categorical(K = 2).
- Sum of n independent Bernoulli(p) = Binomial(n, p).
- Binomial(n, p) → Poisson(λ) when n → ∞, p → 0 and np → λ (rare events). Rule of thumb: n ≥ 20 and p ≤ 0.05.
- Sums of independent Poissons are Poisson (λ₁ + λ₂).
- The Geometric is the discrete counterpart of the Exponential; both are memoryless.
- Exponential = Gamma(1, λ), and the sum of k iid Exponential(λ) is Gamma(k, λ) (Erlang).
- Beta(1, 1) = Uniform(0, 1).
- If X ~ Gamma(α₁, 1) and Y ~ Gamma(α₂, 1) are independent, then X/(X + Y) ~ Beta(α₁, α₂).
- Sums of independent normals are normal; standardized Binomials approach Normal (De Moivre–Laplace), and the CLT explains why.
- Beta is the conjugate prior for Bernoulli/Binomial: Beta(α, β) plus s successes and f failures gives Beta(α + s, β + f) (Wikipedia: https://en.wikipedia.org/wiki/Conjugate_prior).
- Dirichlet is the conjugate prior for Categorical/Multinomial: α_k + count_k.
- Gamma is the conjugate prior for the Poisson rate: λ ~ Gamma(α, β) with counts x₁…x_n gives Gamma(α + ∑x, β + n).

### 5.2 ML system connections

- **Language modeling:** each token ~ Categorical(softmax(logits)); the likelihood is a product of PMFs; cross-entropy is the average negative log PMF, and perplexity is exp(cross-entropy).
- **Binary classification:** label ~ Bernoulli(σ(z)); binary cross-entropy is its negative log-likelihood.
- **Regression:** y = f(x) + ε with ε ~ Normal(0, σ²); mean squared error is the negative log-likelihood up to constants.
- **Counts and rates:** Poisson regression with a log link; event-rate models.
- **Latents and generative models:** Gaussian latents in VAEs, Gaussian diffusion transitions, normalizing flows (change of variables).
- **Bayesian updates:** Beta/Dirichlet counts, calibration curves, Thompson sampling (draw from the Beta posterior).
- **Evaluation:** a metric across seeds is a random variable; report mean ± std, and the CLT justifies the interval.

---

## 6. Common confusions

- "The PDF value is a probability" → no: it is a density, and area is probability.
- "P(X = x) > 0 for continuous X" → no: it is 0.
- "The PMF can exceed 1" → no: it is a probability. The PDF can.
- "Variance is E[X²]" → no: subtract μ².
- "Geometric mean is 1/(1 − p)" → check the parameterization: trials gives 1/p, failures gives (1 − p)/p.
- "Independent and uncorrelated are the same" → independence implies zero correlation, not the reverse (they coincide for joint normals).
- "The CDF is only for continuous variables" → no: it is universal.

---

## Sources

- Wikipedia: Random variable, Probability mass function, Probability density function, Cumulative distribution function, Quantile function, Expected value, Variance, Joint probability distribution, Marginal distribution, Relationships among probability distributions, Conjugate prior, and the individual distribution pages (Bernoulli, Binomial, Categorical, Geometric, Poisson, Uniform, Exponential, Normal, Beta, Gamma, Dirichlet).
- scipy.stats reference: https://docs.scipy.org/doc/scipy/reference/stats.html
- The long read in this section: `content/book/ch02/04-probability-statistics.md`.
- Further reading: Casella & Berger, *Statistical Inference*; Bishop, *Pattern Recognition and Machine Learning*; Goodfellow, Bengio & Courville, *Deep Learning*.
