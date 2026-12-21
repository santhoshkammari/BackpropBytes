# 084 — The Topic I Kept Putting Off

**Part:** 03 Mathematical Foundations
**Section:** Probability: Axioms → Random Variables → Expectation → Limit Theorems
**Status:** done
**Method:** long read first (`notes/probability-statistics.html`), then primary sources and reference pages, then every number recomputed in numpy/scipy before it went in.

## Why this one came last

I could train a model and tune it without ever knowing what a probability was. Then someone asked why a fraud detector with 99.5% accuracy was useless, and I had no answer.

The detector flagged 0.5% of transactions as fraud and was right 99.5% of the time on each class. Fraud is 0.1% of traffic. Out of 100,000 transactions: 100 are fraud and the model catches 99 or 100; 99,900 are clean and it flags about 500 of them. So ~600 alerts contain ~100 real frauds: **precision ≈ 17%**. Accuracy was high because almost everything is clean. The number that looked like a result was hiding a base rate.

That is the whole reason for this branch: probability is the language that turns "the model is 99.5% accurate" into "the model is wrong five times out of six when it says fraud".

## The map: four moves

The whole probability branch is one pipeline, and every topic in it is one box:

| Move | Object | Question it answers | Section |
|---|---|---|---|
| 1 | Events and axioms | What can happen, and what rules must probabilities obey? | Events, axioms & conditioning |
| 2 | Random variables and distributions | How do I turn outcomes into numbers and describe them? | Random variables & the distribution toolkit |
| 3 | Expectation and variance | What is the average and how wide is the spread? | Expectation, variance & covariance |
| 4 | Limit theorems and concentration | What happens to averages as data grows? | Limit theorems & concentration |

Everything in ML is a chain of these moves. A loss is an expectation. A training run is a sample average. An error bar is a CLT. A generalization claim is a concentration inequality.

## Running example: the spam filter

Three emails, each spam or not. Observed features: contains "free", has an attachment, sender is in contacts.

- 45% of email is spam: `P(spam) = 0.45`.
- Half of all email contains "free": `P(free) = 0.50`.
- 40% of email is both spam and contains "free": `P(spam ∩ free) = 0.40`.

From those three numbers the whole branch unfolds. Every concept below stays only if it changes what the filter says.

## 1. Events, axioms & conditioning

### Sample space and events

The **sample space** `Ω` is the set of all possible outcomes of an experiment. For one email: `Ω = {spam, not spam}`. For three emails: all `2³ = 8` label combinations. An **event** is a subset of `Ω`: "at least one email is spam" is one event (7 outcomes), "all three are spam" is another (1 outcome).

Technically we also fix a **σ-algebra** `F` of events (closed under complement and countable union) and a probability measure `P: F → [0, 1]`. The triple `(Ω, F, P)` is a **probability space**. The σ-algebra is bookkeeping: on an uncountable `Ω` (all infinite coin sequences, all real numbers) some subsets cannot be assigned a probability consistently, so we only promise to measure the well-behaved ones. For finite examples it is the power set and you can ignore it.

### Kolmogorov's three axioms

For events `A, B, A₁, A₂, …`:

1. **Non-negativity:** `P(A) ≥ 0`.
2. **Normalization:** `P(Ω) = 1`.
3. **σ-additivity:** if `A₁, A₂, …` are pairwise disjoint, `P(∪ᵢ Aᵢ) = Σᵢ P(Aᵢ)`.

That is the entire foundation (Kolmogorov, *Foundations of the Theory of Probability*, 1933). Every other rule is a theorem:

- `P(∅) = 0` (take `A₁ = Ω`, the rest empty in axiom 3).
- `P(Aᶜ) = 1 − P(A)` (since `A ∪ Aᶜ = Ω` and they are disjoint).
- `A ⊆ B ⇒ P(A) ≤ P(B)` (monotonicity, from `P(B) = P(A) + P(B∖A)`).
- `0 ≤ P(A) ≤ 1`.
- finite additivity, the addition rule, Bayes, total probability, all of it.

The axioms deliberately say nothing about what probability *means*. Long-run frequency, degree of belief, and physical propensity all satisfy them. That split - same math, different interpretation - is why MLE (frequentist) and MAP (Bayesian) can share one likelihood.

### The addition rule

For any two events:

```
P(A ∪ B) = P(A) + P(B) − P(A ∩ B)
```

Proof: `A ∪ B` splits into the disjoint pieces `A∖B`, `B∖A`, `A∩B`; apply axiom 3 and count `A∩B` once instead of twice. For three events, inclusion-exclusion continues: `− P(A∩B) − P(A∩C) − P(B∩C) + P(A∩B∩C)`.

Spam: `P(spam ∪ free) = 0.45 + 0.50 − 0.40 = 0.55`.

Dropping the negative terms gives **Boole's inequality** (the union bound): `P(∪ᵢ Aᵢ) ≤ Σᵢ P(Aᵢ)`. It looks trivial and it is the workhorse of generalization bounds: if each of `n` bad events has probability `δ/n`, none happens with probability `1 − δ`.

### Conditional probability: definition first, intuition second

```
P(A | B) = P(A ∩ B) / P(B),   defined when P(B) > 0
```

Intuition: `B` becomes the new universe. The denominator rescales the areas so that `P(B | B) = 1`. It is a definition, not a theorem, and it is the most useful definition in the branch.

Spam: `P(spam | free) = 0.40 / 0.50 = 0.80`. Knowing the email contains "free" moves spam belief from 0.45 to 0.80.

`P(A | B)` is **not** `P(B | A)`. `P(free | spam)` is high because spammers love the word; `P(spam | free)` is the question the filter actually asks. Swapping them is the **prosecutor's fallacy**, and mixing them up is behind most bad probabilistic arguments, from courtrooms to "the test is 99% accurate, so a positive means 99% sick".

### The multiplication rule and the chain rule

Rearrange the definition:

```
P(A ∩ B) = P(A | B) · P(B) = P(B | A) · P(A)
```

For `n` events, the **chain rule** follows by applying it repeatedly:

```
P(A₁ ∩ … ∩ Aₙ) = P(A₁) · P(A₂ | A₁) · P(A₃ | A₁ ∩ A₂) · … · P(Aₙ | A₁ ∩ … ∩ Aₙ₋₁)
```

This is an identity, not an assumption, and it is literally the GPT objective: `P(token₁, …, tokenₙ) = Π P(tokenᵢ | token₁…tokenᵢ₋₁)`. Autoregressive models are the chain rule turned into an architecture. Naive Bayes goes the other way and *assumes* the conditionals factor simply.

### Independence is a modelling assumption, not a fact

Events `A` and `B` are **independent** when

```
P(A ∩ B) = P(A) · P(B)      equivalently P(A | B) = P(A) when P(B) > 0
```

`A` and `B` are **conditionally independent given C** when `P(A ∩ B | C) = P(A | C) · P(B | C)`.

- Two coin flips are independent. The second flip does not know about the first.
- Naive Bayes assumes the features are conditionally independent given the label: `P(free, attachment, contacts | spam) = P(free | spam) · P(attachment | spam) · P(contacts | spam)`. That assumption is false - spam words and spam attachments co-occur - but the classifier can still rank well even when the probability estimates are badly calibrated.
- **Pairwise independence does not imply mutual independence.** Let `X₁, X₂` be two fair coins and `X₃ = X₁ XOR X₂`. Any pair is independent, but the triple is not: learning two fixes the third.
- Independent random variables multiply: `f(x, y) = f_X(x) · f_Y(y)`, and then `E[XY] = E[X] E[Y]`.

**IID** = independent and identically distributed. Nearly every limit theorem below needs it (or something close), and nearly every ML dataset pretends to satisfy it.

### Law of total probability

If `B₁, …, Bₙ` is a **partition** of `Ω` (disjoint, together everything), then

```
P(A) = Σᵢ P(A | Bᵢ) · P(Bᵢ)
```

It is just "split `A` by which part of the partition you are in, then add the pieces". Marginalization is the same move on distributions: `P(X = x) = Σ_y P(X = x, Y = y)`.

Medical test: `P(+) = P(+ | sick) P(sick) + P(+ | healthy) P(healthy) = 0.99·0.001 + 0.05·0.999 = 0.05094`.

In ML it appears whenever a latent variable is summed out: EM, mixture models, VAEs (with an integral), hidden Markov models (forward algorithm), and the evidence in Bayes' theorem.

### Bayes preview: flipping the conditional

```
P(θ | D) = P(D | θ) · P(θ) / P(D)
```

Four characters, in ML notation:

| Term | Name | Meaning |
|---|---|---|
| `P(θ)` | **prior** | what you believed before the data |
| `P(D \| θ)` | **likelihood** | how well a parameter explains the data |
| `P(θ \| D)` | **posterior** | belief after the data |
| `P(D)` | **evidence** | normalizer, `= Σ_θ P(D \| θ) P(θ)` |

The spam filter's base rate is the prior. The medical test example makes the consequence concrete: with 1 in 1,000 prevalence, 99% sensitivity and 95% specificity,

```
P(sick | +) = 0.99·0.001 / 0.05094 ≈ 0.0194
```

Under 2%. Out of 100,000 people: 100 sick, 99 of whom test positive; 99,900 healthy, 4,995 of whom test positive; 99/5,094 ≈ 1.9%. The false alarms swamp the true ones because the healthy group is 999× bigger. **Base rate fallacy** is ignoring that.

Two interpretations, same formula:

- **Frequentist:** probability is a long-run frequency; `θ` is fixed and unknown, and we reason about the procedure (confidence intervals, p-values).
- **Bayesian:** probability is a state of knowledge; `θ` gets a distribution and the posterior is the answer.

The interpretation changes what you *do* with `P(θ | D)`, not how you compute it. Conjugate priors (Beta-Bernoulli, Gaussian-Gaussian, Gamma-Poisson, Dirichlet-Categorical) keep the arithmetic as simple as adding counts, which is why they survive in modern tooling.

## 2. Random variables & the distribution toolkit

### A random variable is a function

A **random variable** `X` is a measurable function from the sample space to numbers:

```
X : Ω → ℝ,   ω ↦ X(ω)
```

The randomness is in `ω`, not in `X`. Once the outcome is fixed, `X` is a number. For the spam filter, `X(ω) = 1` if the email is spam and `0` otherwise - an **indicator**, the simplest random variable and the one behind `E[1_A] = P(A)`.

- **Discrete:** takes countably many values (number of spam in a batch, class label).
- **Continuous:** takes a continuum (a predicted probability in `[0,1]`, a loss in `[0, ∞)`).
- **Mixed:** a spike at zero plus a continuous part (many real-world losses).
- **Vector-valued:** `X = (X₁, …, X_d)` - an embedding is a random vector, and a whole image is a random tensor.

A function of a random variable is another random variable (`X²`, `softmax(X)`), which is why LOTUS below works.

### PMF, PDF, CDF, quantiles, moments

| Object | Discrete | Continuous |
|---|---|---|
| **PMF** `p(x)` | `P(X = x)`, `Σ_x p(x) = 1` | - |
| **PDF** `f(x)` | - | `f(x) ≥ 0`, `∫ f = 1`, `P(a ≤ X ≤ b) = ∫_a^b f` |
| **CDF** `F(x) = P(X ≤ x)` | `Σ_{x' ≤ x} p(x')` | `∫_{-∞}^x f(t) dt` |

The **CDF** is the universal one: it exists for every distribution, is non-decreasing and right-continuous, goes 0 → 1, and uniquely determines the distribution. The **quantile function** is its inverse:

```
Q(p) = inf{ x : F(x) ≥ p }
```

and it powers **inverse-transform sampling**: if `U ~ Uniform(0,1)` then `Q(U)` has distribution `F`. That is how a random number generator becomes a sampler for anything.

**Moments** summarize shape: the k-th moment `E[X^k]`, the k-th central moment `E[(X − μ)^k]`. First central moment is 0, second is variance, third standardised is skewness, fourth is kurtosis. Moments do not always exist - the Cauchy distribution has no mean - and on an unbounded support they do not always determine the distribution either.

### Joint, marginal, conditional

For two random variables:

- **Joint:** `P(X = x, Y = y)` or density `f(x, y)`. The complete description.
- **Marginal:** sum/integrate the other one out: `P(X = x) = Σ_y P(X = x, Y = y)`.
- **Conditional:** `P(Y = y | X = x) = P(X = x, Y = y) / P(X = x)`.

`X` and `Y` are independent iff the joint is the product of the marginals: `f(x, y) = f_X(x) f_Y(y)`.

This split is the discriminative/generative divide in ML: `P(Y | X)` is a classifier (logistic regression, a neural net), `P(X, Y)` is a generative model (naive Bayes, VAE, diffusion), and `P(X)` alone is a density model.

### Continuous density: a density is not a probability

`f(x)` is probability *per unit length*, not probability. Consequences:

- It can exceed 1. `Uniform(0, 0.5)` has `f(x) = 2` on its support.
- `P(X = x) = 0` for every single point, so `P(a ≤ X ≤ b) = P(a < X < b)`.
- Probabilities are **areas** under the curve, which is why the Gaussian's peak value is not a probability.

This is the source of a dozen confusions ("the density at x is 2, so the probability is 2?"). For a discrete variable, `p(x)` really is the probability of a point; for a continuous one only intervals have probability.

### The toolkit

Every distribution below is a modelling assumption with a mean, a variance, and a reason it shows up:

| Family | Support | Mean | Variance | Why it is in an ML stack |
|---|---|---|---|---|
| **Bernoulli(p)** | `{0,1}` | `p` | `p(1−p)` | one binary label; its NLL is binary cross-entropy |
| **Binomial(n, p)** | `{0..n}` | `np` | `np(1−p)` | count of successes in n trials; eval accuracy counts |
| **Categorical(p₁..p_K)** | `{1..K}` | `p` vector | `p_i(1−p_i)` | softmax output; its NLL is categorical cross-entropy |
| **Poisson(λ)** | `{0,1,2,…}` | `λ` | `λ` | event counts per interval; word counts |
| **Geometric(p)** | `{1,2,…}` | `1/p` | `(1−p)/p²` | trials until first success; memoryless, discrete analogue of exponential |
| **Uniform(a, b)** | `[a,b]` | `(a+b)/2` | `(b−a)²/12` | random init, uninformative prior, inverse-transform sampling |
| **Exponential(λ)** | `[0,∞)` | `1/λ` | `1/λ²` | waiting time; memoryless; continuous analogue of geometric |
| **Gaussian(μ, σ²)** | `ℝ` | `μ` | `σ²` | noise model, weight init, CLT limit, VAE latents, GPs |
| **Beta(α, β)** | `[0,1]` | `α/(α+β)` | `αβ/((α+β)²(α+β+1))` | distribution over probabilities; conjugate prior for Bernoulli |
| **Gamma(k, θ)** | `(0,∞)` | `kθ` | `kθ²` | positive quantities; conjugate prior for Poisson rate and precision |
| **Dirichlet(α)** | simplex | `α_i/α₀` | `α_i(α₀−α_i)/(α₀²(α₀+1))` | distribution over distributions; conjugate prior for Categorical (LDA) |

Relatives worth knowing: **Multinomial** (counts across K categories), **Student-t** (heavy-tailed Gaussian, robust regression and small-sample tests), **Chi-squared** (sum of squared standard normals, goodness-of-fit), **Multivariate Gaussian** (correlated continuous features, GMMs, VAE latents, GPs).

### The Gaussian, and why it keeps showing up

```
f(x) = 1/√(2πσ²) · exp(−(x−μ)²/(2σ²))
```

Why everywhere:

1. **CLT:** sums of many small independent effects converge to Gaussian, so measurement noise, heights, and mini-batch gradient averages do.
2. **Maximum entropy:** among distributions with a fixed mean and variance, the Gaussian has the largest entropy - the least informative choice given only those two numbers.
3. **Algebra:** sums of Gaussians are Gaussian; it is the only stable distribution with finite variance; the conjugate prior for a Gaussian mean is Gaussian.
4. **Least squares:** assuming Gaussian noise turns MLE into MSE.

The **68–95–99.7 rule** (exactly 68.27%, 95.45%, 99.73% within 1, 2, 3 standard deviations) is a Gaussian-only fact. Do not apply it to a skewed distribution - use Chebyshev, which is distribution-free but much weaker.

In `d` dimensions the multivariate Gaussian has a covariance matrix `Σ`, and the exponent `(x−μ)ᵀΣ⁻¹(x−μ)` is the **Mahalanobis distance**: Euclidean distance after stretching and rotating space so the cloud becomes a sphere. PCA is the eigendecomposition of `Σ`.

### Beta, Gamma, Dirichlet: distributions over parameters

The prior in a Bayesian model is a distribution over the *parameters* of another distribution:

- **Beta(α, β)** lives on `[0, 1]`: a distribution over a probability. `α` and `β` behave like pseudo-counts of successes and failures. Beta-Bernoulli conjugacy: prior `Beta(α, β)` plus `k` successes in `n` trials gives posterior `Beta(α+k, β+n−k)`.
- **Gamma** lives on the positive reals: conjugate prior for a Poisson rate, and (as the inverse-Gamma) for a Gaussian variance.
- **Dirichlet** lives on the probability simplex: conjugate prior for the Categorical. In LDA, the topic-word distributions are Dirichlet, which is where the model gets its name.

The pattern to remember: **the likelihood decides the loss, the prior decides the regularizer, and conjugacy decides whether you get a formula or an inference algorithm.**

### ML system connections

Where each piece actually shows up:

- **Outputs.** Sigmoid → Bernoulli; softmax → Categorical; linear + Gaussian noise → regression.
- **Losses.** `−log` of the likelihood: BCE for binary, cross-entropy for multiclass, MSE for Gaussian regression.
- **Sampling.** Inverse-CDF for simple distributions; top-k / top-p / temperature reshape a Categorical before sampling tokens.
- **Noise.** Gaussian noise on gradients gives SGD; Gaussian latents give VAEs; Gaussian process priors give GPs.
- **Evaluation.** Test accuracy is a sample average; its uncertainty is the CLT; its worst-case behavior on rare classes is a base-rate problem.
- **Regularization.** Weight decay is a Gaussian prior (MAP); L1 is a Laplace prior.

## 3. Expectation, variance & covariance

### Expectation is the balance point

```
E[X] = Σ_x x · p(x)          (discrete)
E[X] = ∫ x · f(x) dx         (continuous)
```

Picture a distribution as a mass distribution on the number line: `E[X]` is where it balances. It is a weighted average, with probabilities as weights. `E[X]` need not be a value `X` can take (`E[dice] = 3.5`), and it need not exist: `E[|X|]` is the condition for absolute integrability, and the Cauchy distribution fails it.

**LOTUS** (law of the unconscious statistician): for any function `g`,

```
E[g(X)] = Σ_x g(x) p(x)   or   ∫ g(x) f(x) dx
```

You never need the distribution of `g(X)` to compute its expectation. That is why `E[X²]` is easy even when the distribution of `X²` is ugly.

### Linearity of expectation (the free lunch)

```
E[aX + bY + c] = a E[X] + b E[Y] + c
```

It holds **always**, with no independence assumption. That is why expected mini-batch loss equals the average of per-example expected losses, and why indicator variables decompose complicated counts so well: `E[1_A] = P(A)`, so the expected number of successes is the sum of their probabilities.

Jensen's inequality gives the other direction for convex functions: `E[g(X)] ≥ g(E[X])` for convex `g` (and reverses for concave). In ML it is why `E[log X] ≤ log E[X]` and why ELBO bounds work.

### Variance: distance from the center

```
Var(X) = E[(X − μ)²] = σ²
```

The **shortcut formula**:

```
Var(X) = E[X²] − (E[X])²
```

(expand the square, use linearity). Properties:

- `Var(aX + b) = a² Var(X)` - shifts do nothing, scaling squares.
- `Var(X + Y) = Var(X) + Var(Y) + 2 Cov(X, Y)`; for independent variables the covariance term is 0.
- For iid samples, `Var(X̄_n) = σ²/n` - averaging divides the variance by n, so the standard deviation shrinks like `1/√n`. That `1/√n` is the price of precision everywhere: error bars, Monte Carlo, batch size.

Standard deviation `σ = √Var` is in the original units, which is why we report it instead of variance.

For an estimator `θ̂` of `θ`, the mean squared error decomposes:

```
E[(θ̂ − θ)²] = Bias(θ̂)² + Var(θ̂)
```

That is the bias-variance tradeoff in one line. The MLE of the Gaussian variance uses `1/n` and is biased low; the unbiased estimator uses `1/(n−1)`. Neither dominates in MSE everywhere, but the unbiased one is the default for a reason.

### Covariance

```
Cov(X, Y) = E[(X − E[X])(Y − E[Y])] = E[XY] − E[X] E[Y]
```

- Positive: they move together; negative: opposite; zero: no *linear* co-movement.
- `Cov(X, X) = Var(X)`.
- Bilinear and symmetric: `Cov(aX + b, cY + d) = ac Cov(X, Y)`.
- Independent ⇒ `Cov = 0`, but **not** the reverse. Let `X ~ Uniform(−1, 1)` and `Y = X²`. `Cov(X, Y) = E[X³] − E[X]E[X²] = 0`, yet `Y` is perfectly determined by `X`.

The **covariance matrix** `Σ` of a random vector has `Σ_ij = Cov(X_i, X_j)`. It is symmetric and positive semi-definite, with variances on the diagonal. It encodes the shape of the data cloud; PCA diagonalizes it, and whitening multiplies by `Σ^{-1/2}` to make the cloud a sphere - a preprocessing step that often speeds up optimization.

### Correlation

```
ρ(X, Y) = Cov(X, Y) / (σ_X σ_Y) ∈ [−1, 1]
```

Cauchy-Schwarz gives the range. It is scale-free, so it fixes covariance's dependence on units. `ρ = ±1` iff `Y = aX + b` with probability 1 (a linear relationship).

Limits to remember:

- Pearson `ρ` measures **linear** association. `Y = X²` with symmetric `X` has `ρ = 0` while being perfectly dependent. Anscombe's quartet is four datasets with identical correlation and completely different shapes - always plot.
- For monotone but nonlinear relationships use Spearman (rank correlation) or Kendall's tau.
- **Correlation is not causation.** A confounder can create it (ice-cream sales and drowning), and the sign can even flip within subgroups (Simpson's paradox).

## 4. Limit theorems & concentration

### Law of large numbers

Let `X₁, X₂, …` be iid with finite mean `μ`, and `X̄_n = (1/n) Σ Xᵢ`.

- **Weak law** (Khinchin, 1929): `X̄_n → μ` in probability, i.e. `P(|X̄_n − μ| > ε) → 0` for every `ε > 0`.
- **Strong law** (Kolmogorov, 1930): `X̄_n → μ` almost surely, i.e. `P(limₙ X̄_n = μ) = 1`.

The strong law implies the weak one. The difference: the weak law says a large sample is *probably* close; the strong law says the whole sequence eventually stays close with probability 1.

With finite variance there is a one-line proof via Chebyshev:

```
P(|X̄_n − μ| ≥ ε) ≤ Var(X̄_n)/ε² = σ²/(n ε²) → 0
```

What it buys ML:

- **Monte Carlo:** if an integral is `E[f(X)]`, sample and average. MCMC, importance sampling, and every simulation rest on this.
- **Empirical risk:** training loss is a sample average of the true risk. The law says they converge as the data grows.
- **Gambling/casinos:** the long-run average is predictable even when each round is not.

What it does not say: nothing about short runs (gambler's fallacy), nothing when the mean is infinite (Cauchy: the sample mean of `n` Cauchy variables is still Cauchy, so it never converges), and nothing about selection bias - the average of a biased sample converges to the wrong number.

### Central limit theorem

Lindeberg–Lévy: if `X₁, X₂, …` are iid with mean `μ` and finite variance `σ² > 0`, then

```
√n (X̄_n − μ) / σ  →d  N(0, 1)
```

equivalently, for large `n`, `X̄_n ≈ N(μ, σ²/n)`.

- The LLN says *where* the average goes. The CLT says *how it wobbles on the way*: the residual `X̄_n − μ` is roughly Gaussian with standard deviation `σ/√n`.
- It is distribution-free in the limit: the original distribution can be exponential, Bernoulli, or wildly skewed.
- The Berry–Esseen theorem bounds the error: with finite third moment, the CDF error is `O(1/√n)`.
- The approximation is only in the center. Tails converge much more slowly - never use the CLT to estimate extreme quantiles.
- Finite variance is required. Without it, the limit is a stable distribution (e.g. Cauchy is stable with α = 1), not a Gaussian.

What it buys ML:

- **Error bars.** `σ/√n` gives confidence intervals for a metric; to halve the error, quadruple the data.
- **SGD noise.** A mini-batch gradient is an average of `b` per-example gradients, so it is approximately Gaussian around the true gradient with covariance `Σ/b`. Doubling the batch halves the variance (not the standard deviation).
- **Weight init.** Initial pre-activations are sums over inputs; by CLT they are approximately Gaussian, which is where `1/√fan_in` scaling comes from.
- **Asymptotic normality of estimators.** `√n (θ̂ − θ) → N(0, I(θ)^{-1})` for MLE, which is where standard errors of model parameters come from.
- **Bootstrap.** The resampling distribution of a statistic is approximately the sampling distribution - CLT again, without formulas.

### Concentration: Markov → Chebyshev → Hoeffding

The CLT is asymptotic. Concentration inequalities are finite-sample, worst-case guarantees.

**Markov's inequality:** for `X ≥ 0` and `a > 0`,

```
P(X ≥ a) ≤ E[X]/a
```

**Chebyshev's inequality:** apply Markov to `(X − μ)²`:

```
P(|X − μ| ≥ kσ) ≤ 1/k²
```

For `k = 2` at most 25% lies outside 2σ (the Gaussian gives 4.6%); for `k = 3` at most 11.1% (Gaussian: 0.27%). It is loose, but it assumes nothing except a mean and variance, and it proves the weak law.

**Hoeffding's inequality:** for independent `Xᵢ ∈ [aᵢ, bᵢ]` and `Sₙ = Σ Xᵢ`,

```
P(|Sₙ − E[Sₙ]| ≥ t) ≤ 2 exp(−2t² / Σᵢ (bᵢ − aᵢ)²)
```

For `n` Bernoulli(p) variables: `P(|X̄ − p| ≥ ε) ≤ 2 exp(−2nε²)` - exponentially small, versus Chebyshev's `p(1−p)/(nε²)`. That exponential rate is why learning bounds and A/B tests need far fewer samples than Chebyshev would suggest. The Chernoff bound (optimize the exponential moment) is sharper still.

Chaining these with the union bound gives the basic generalization bound: with high probability, every hypothesis's test risk is within `O(√(log|H|/n))` of its training risk - the formal version of "don't trust a model evaluated on 10 examples".

### What each theorem buys an ML system

| Result | Buys |
|---|---|
| Axioms & conditioning | Bayes, calibration, precision/recall, base-rate sanity checks |
| LLN | Monte Carlo, evaluation, empirical risk ≈ true risk |
| CLT | error bars, SGD noise, init scales, asymptotic normality, bootstrap |
| Chebyshev | distribution-free tail bounds, weak law, sample-size sanity checks |
| Hoeffding / Chernoff | exponential tail bounds, generalization, experiment sizing |

### When they fail

- **Heavy tails.** Cauchy: no mean, so no LLN, no CLT. Financial losses and some gradients are closer to this than to Gaussian.
- **Infinite variance.** CLT fails; stable laws replace it. The average still converges by the LLN if the mean exists, but error bars from `σ/√n` are wrong.
- **Dependence.** Time series, network data, and anything with shared users break iid. The effective sample size is smaller than `n`.
- **Rare events.** The CLT is a center approximation; the tail is where disasters live.
- **Small n.** "n ≥ 30 so it's normal" is a rule of thumb with no theorem behind it.

## The five derivations that connect this branch to ML

1. **Bernoulli NLL is binary cross-entropy.** `−log Π p^{y}(1−p)^{1−y} = −Σ [y log p + (1−y) log(1−p)]`.
2. **Gaussian NLL is MSE.** `−log Π (2πσ²)^{-1/2} exp(−(y−ŷ)²/(2σ²)) = Σ (y−ŷ)²/(2σ²) + const`.
3. **Categorical NLL is cross-entropy.** `−log Π softmax(z)_{y_i} = −Σ log p_y`. Equivalently `H(p, q) = H(p) + KL(p‖q)`.
4. **MAP with a prior is regularized MLE.** Gaussian prior → `−λ Σ w²` (L2 / weight decay); Laplace prior → `−λ Σ |w|` (L1 / sparsity).
5. **CLT gives SGD noise.** A batch gradient is a mean of `b` samples, so `g_b ≈ g + N(0, Σ/b)`, and the noise-to-signal ratio falls like `1/√b`.

Each one is a place where a "design choice" in a model turns out to be a probability statement. That is the reason this branch sits in the middle of the curriculum.

## Self-check

1. **Why is `P(A|B)` undefined when `P(B) = 0`?** Because the definition divides by `P(B)`; there is no consistent way to condition on an impossible event.
2. **`P(spam) = 0.45`, `P(free) = 0.5`, `P(spam ∩ free) = 0.4`. What is `P(spam | free)`?** `0.4/0.5 = 0.8`.
3. **A test is 99% sensitive and 95% specific, disease prevalence 0.1%. A positive result: what is the chance of disease?** `0.99·0.001 / (0.99·0.001 + 0.05·0.999) ≈ 0.0194`, about 2%.
4. **A density has `f(0) = 2`. Is that an error?** No. Densities are not probabilities; `Uniform(0, 0.5)` has density 2 and all probabilities are still ≤ 1.
5. **Why does the chain rule make autoregressive models exact?** `P(x₁..xₙ) = Π P(xᵢ | x_{<i})` is an identity for any joint distribution; the model only has to estimate each conditional.
6. **`E[X + Y]` needs independence?** No. Linearity always holds. Independence is only needed for `E[XY] = E[X]E[Y]` and for `Var(X + Y) = Var(X) + Var(Y)`.
7. **What is the difference between the LLN and the CLT?** The LLN says the average converges to `μ`; the CLT says the scaled fluctuation is Gaussian with variance `σ²/n`.
8. **Why does the CLT justify double-batch = half gradient variance?** The gradient is an average over the batch, so its variance is `Σ/b`; doubling `b` halves it (and reduces standard deviation by `√2`).
9. **Chebyshev says at most 25% lies outside 2σ. Why is that useful when the Gaussian says 4.6%?** Because Chebyshev needs only a finite variance - no distributional assumption - so it is valid for any data and any bounded-loss argument.
10. **`Cov(X, Y) = 0`. Are they independent?** No. `X ~ Uniform(−1, 1)`, `Y = X²` has zero covariance and perfect dependence.

## Sources

Primary sources and where each claim can be checked:

- Kolmogorov, A. *Grundbegriffe der Wahrscheinlichkeitsrechnung* (1933); English: *Foundations of the Theory of Probability*, Chelsea, 1950 - the axioms, §I–II.
- Feller, W. *An Introduction to Probability Theory and Its Applications*, vol. I (1968) and vol. II (1971) - conditioning, distributions, laws of large numbers, CLT.
- Billingsley, P. *Probability and Measure*, 3rd ed. (1995) - measure-theoretic axioms, §27 for the CLT.
- Durrett, R. *Probability: Theory and Examples*, 5th ed. (2019) - ch. 2 laws of large numbers, ch. 3 central limit theorems.
- Casella, G. and Berger, R. *Statistical Inference*, 2nd ed. (2002) - expectation, variance, distributions, MLE.
- Blitzstein, J. and Hwang, J. *Introduction to Probability*, 2nd ed. (2019) - conditional probability, Bayes, random variables.
- Jaynes, E. T. *Probability Theory: The Logic of Science* (2003) - the Bayesian interpretation and the maximum-entropy argument for the Gaussian.
- Wasserman, L. *All of Statistics* (2004) - LLN, CLT, convergence, the bootstrap.
- Shalev-Shwartz, S. and Ben-David, S. *Understanding Machine Learning* (2014) - concentration and generalization.
- Bernoulli, J. *Ars Conjectandi* (1713) - first law of large numbers (Bernoulli trials).
- Chebyshev, P. (1867) - the inequality; Markov, A. (1884) - the proof from Markov's inequality.
- Khinchin, A. (1929) - weak law for iid finite mean; Kolmogorov, A. (1930, 1933) - strong law.
- Hoeffding, W. "Probability Inequalities for Sums of Bounded Random Variables", *JASA* 58 (1963) - the bounded-difference bound.

Reference pages consulted while writing (all cross-checked against the primary sources above or recomputed): Wikipedia - *Probability axioms*, *Sample space*, *Event (probability theory)*, *Conditional probability*, *Independence (probability theory)*, *Law of total probability*, *Bayes' theorem*, *Chain rule (probability)*, *Random variable*, *Probability distribution*, *Cumulative distribution function*, *Probability mass function*, *Probability density function*, *Joint probability distribution*, *Marginal distribution*, *Quantile function*, *Moment (mathematics)*, *Law of the unconscious statistician*, *Bernoulli distribution*, *Binomial distribution*, *Poisson distribution*, *Geometric distribution*, *Categorical distribution*, *Continuous uniform distribution*, *Exponential distribution*, *Normal distribution*, *Beta distribution*, *Gamma distribution*, *Dirichlet distribution*, *Expected value*, *Variance*, *Covariance*, *Correlation*, *Law of total expectation*, *Jensen's inequality*, *Markov's inequality*, *Chebyshev's inequality*, *Hoeffding's inequality*, *Law of the iterated logarithm*, *Convergence of random variables*, *Law of large numbers*, *Central limit theorem*, *Maximum likelihood estimation*, *Cross-entropy*, *Likelihood function*, *Prior probability*, *Posterior probability*, *Regularization (mathematics)*, *Stochastic gradient descent*, *Monte Carlo method*, *Probability interpretations*, *Mixture distribution*, *Softmax function*, *Kullback–Leibler divergence*, *Entropy (information theory)*, *Exponential family*, *Sufficient statistic*, *Bias of an estimator*, *Consistency (statistics)*, *Fisher information*, *P-value*, *Importance sampling*, *Inverse transform sampling*, *Bootstrapping (statistics)*.

Local companion read: `notes/probability-statistics.html` (the long read in this section) - same running example, more prose; this report is the map, the read is the walk-through.

## What is still missing

This page is the map. The four boxes have their own topics:

- **85** - Events, axioms & conditioning
- **86** - Random variables & the distribution toolkit
- **87** - Expectation, variance & covariance
- **88** - Limit theorems & concentration

Next after this branch: information theory (entropy, KL, mutual information), then estimation and Bayesian inference.
