# 107 — Estimation & confidence intervals

**Part:** 03 Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Given data from a model with an unknown parameter θ, estimation answers two questions: *what single value should we report* (point estimation) and *what range of values is compatible with the data* (interval estimation). The first half of this note builds the vocabulary for judging an estimator (bias, variance, consistency, efficiency) and the two workhorse constructions (method of moments, maximum likelihood). The second half covers sufficiency, the asymptotic machinery that makes large-sample inference work, and the delta method. Then the starred topic: confidence intervals, what their coverage guarantee actually says, and how Wald, score and likelihood-ratio intervals differ.

The section's long read, [Nice to know: Mathematical Foundations](../../book/ch02/08-nice-to-know.md), already sketches sufficient statistics and exponential families; this note makes those precise and adds the inference layer.

The one-sentence map:

> A point estimate is a guess. An interval estimate is a guess plus an honest measure of how wrong it can be. Asymptotics tells us how both behave as data grows.

---

## 1. Point vs interval estimation

### Source: Britannica — "Point estimation"
**URL:** https://www.britannica.com/science/point-estimation
- **Fact:** Point estimation finds an approximate value of a population parameter from a random sample; the accuracy of one approximation is unknown, but probabilistic statements about accuracy over many experiments can be constructed. [checked]
- **Fact:** Desirable properties of a point estimate: consistency (more data, more accuracy), unbiasedness (average over samples equals the parameter), and efficiency (smallest variance among consistent unbiased estimates). [checked]

### Source: SAGE Encyclopedia of Survey Research Methods — "Interval Estimate"
**URL:** https://sk.sagepub.com/ency/edvol/survey/chpt/interval-estimate
- **Fact:** An interval estimate reports a range instead of one number, e.g. a poll estimate of 43% with a 3-point margin of error gives (0.40, 0.46). [checked]
- **Fact:** The width is driven by the confidence level, sample size, sampling design and population variability; a wider interval is less informative. [checked]
- **Fact:** The confidence coefficient quantifies the probability that the procedure produces an interval containing the true value. [checked]

### Source: NIST/SEMATECH e-Handbook 7.1.4 — "What are confidence intervals?"
**URL:** https://www.itl.nist.gov/div898/handbook/prc/section1/prc14.htm
- **Fact:** A 95% confidence interval means that if the same population were sampled repeatedly and intervals made each time, about 95% of the resulting intervals would bracket the true parameter. [checked]
- **Fact:** Confidence intervals can be one-sided (an upper or lower bound) or two-sided. [checked]

### The distinction that matters

- An **estimator** is a statistic: a function T(X₁,…,Xₙ) of the data, with no unknown parameter plugged in. An **estimate** is the number T(x) on one observed sample.
- A **point estimator** returns one value. It is right with probability essentially zero for a continuous parameter, and it reports nothing about its own error.
- An **interval estimator** is a pair of statistics [L(X), U(X)] with L ≤ U. Before the data it is a random interval; after the data it is fixed, and it either covers θ or does not.
- Point estimates are compared by their sampling distribution (bias, variance, MSE). Interval estimates are compared by **coverage** and **length**: an interval that covers 95% of the time but is very wide is valid and useless.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Six samples from one population. Each row shows a point estimate as a dot and a 95 percent interval as a bar around it. The true value is a vertical line. Five bars cross the line and one misses it.">
<line class="gr dash" x1="240" y1="34" x2="240" y2="212"/>
<text class="s m" x="240" y="26" text-anchor="middle">true θ</text>
<text class="s m" x="20" y="58">sample 1</text>
<line class="lw" x1="130" y1="54" x2="215" y2="54"/>
<circle class="fw" cx="176" cy="54" r="4"/>
<text class="s m" x="20" y="88">sample 2</text>
<line class="lo" x1="190" y1="84" x2="265" y2="84"/>
<circle class="fo" cx="225" cy="84" r="4"/>
<text class="s m" x="20" y="118">sample 3</text>
<line class="lo" x1="205" y1="114" x2="300" y2="114"/>
<circle class="fo" cx="255" cy="114" r="4"/>
<text class="s m" x="20" y="148">sample 4</text>
<line class="lo" x1="170" y1="144" x2="285" y2="144"/>
<circle class="fo" cx="230" cy="144" r="4"/>
<text class="s m" x="20" y="178">sample 5</text>
<line class="lo" x1="215" y1="174" x2="350" y2="174"/>
<circle class="fo" cx="280" cy="174" r="4"/>
<text class="s m" x="20" y="208">sample 6</text>
<line class="lo" x1="195" y1="204" x2="255" y2="204"/>
<circle class="fo" cx="218" cy="204" r="4"/>
<line class="lo" x1="20" y1="238" x2="55" y2="238"/>
<text class="s m" x="62" y="242">covers θ</text>
<line class="lw" x1="160" y1="238" x2="195" y2="238"/>
<text class="s m" x="202" y="242">misses θ</text>
<circle class="fm" cx="310" cy="238" r="4"/>
<text class="s m" x="320" y="242">point estimate</text>
</svg>
<figcaption>The point estimate is one dot; the interval is the bar around it. The 95% is a property of the bars, not of any one bar.</figcaption>
</figure>

---

## 2. Judging an estimator: bias, variance, consistency, efficiency

### Sources
- HSM University, STAT-252 Lesson 2, "Point estimation": https://hsmuniversity.org/us/course/stat-252-mathematical-statistics
- Wikipedia, "Bias of an estimator": https://en.wikipedia.org/wiki/Bias_of_an_estimator
- Wikipedia, "Estimator": https://en.wikipedia.org/wiki/Estimator
- Britannica, "Point estimation": https://www.britannica.com/science/point-estimation

### Bias and variance

For an estimator T of θ:

- **Bias:** b(θ) = Eθ[T] − θ. Unbiased if b(θ) = 0 for all θ.
- **Variance:** Varθ(T) = Eθ[(T − EθT)²].
- **Mean squared error:** MSEθ(T) = Eθ[(T − θ)²].

- **Fact (decomposition):** MSE(T) = Var(T) + b(θ)². [checked]

Proof in one line:

E[(T − θ)²] = E[((T − ET) + (ET − θ))²] = Var(T) + b(θ)² + 2b(θ)E[T − ET] = Var(T) + b(θ)².

- **Fact:** Unbiasedness is not the same as small error. An estimator with a little bias and much smaller variance can beat every unbiased one in MSE; this is the bias–variance tradeoff, and it is the reason regularization and shrinkage work. [checked]

A clean example: for X̄ estimating a normal mean μ with known σ², the scaled estimator T_c = cX̄ has

MSE(T_c) = c²σ²/n + (c − 1)²μ².

This is minimized at c* = μ² / (μ² + σ²/n) < 1. Shrinking toward zero beats the unbiased X̄ whenever μ is small relative to the noise. The same tradeoff appears as ridge regression, k-NN (small k: low bias, high variance), and James–Stein.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Stacked bars of mean squared error for three estimators. A has variance 4 and bias 0, so MSE 4. B has variance 1 and bias 1, so MSE 2. C has variance 0.5 and bias 2, so MSE 4.5. B has the smallest MSE even though it is biased.">
<text class="s m" x="150" y="30" text-anchor="middle">0</text>
<text class="s m" x="180" y="30" text-anchor="middle">1</text>
<text class="s m" x="210" y="30" text-anchor="middle">2</text>
<text class="s m" x="240" y="30" text-anchor="middle">3</text>
<text class="s m" x="270" y="30" text-anchor="middle">4</text>
<text class="s h" x="140" y="62" text-anchor="end">A</text>
<rect class="bxa" x="150" y="46" width="120" height="26"/>
<text class="s" x="280" y="64">MSE = 4</text>
<text class="s h" x="140" y="102" text-anchor="end">B</text>
<rect class="bxa" x="150" y="86" width="30" height="26"/>
<rect class="bxw" x="180" y="86" width="30" height="26"/>
<text class="s" x="220" y="104">MSE = 2</text>
<text class="s h" x="140" y="142" text-anchor="end">C</text>
<rect class="bxa" x="150" y="126" width="15" height="26"/>
<rect class="bxw" x="165" y="126" width="120" height="26"/>
<text class="s" x="295" y="144">MSE = 4.5</text>
<line class="ln" x1="150" y1="162" x2="330" y2="162"/>
<rect class="bxa" x="150" y="192" width="26" height="16"/>
<text class="s m" x="184" y="205">variance</text>
<rect class="bxw" x="260" y="192" width="26" height="16"/>
<text class="s m" x="294" y="205">bias²</text>
</svg>
<figcaption>B is biased but wins on MSE: a small bias bought a large variance cut. C shows the opposite failure, where bias dominates.</figcaption>
</figure>

Concretely: A has variance 4 and bias 0, so MSE 4; B has variance 1 and bias 1, so MSE 2; C has variance 0.5 and bias 2, so MSE 4.5. B wins even though it is the only biased estimator of the three.

### Consistency

- **Definition:** T_n is (weakly) consistent for θ if T_n →P θ: for every ε > 0, P(|T_n − θ| > ε) → 0. Strong consistency replaces convergence in probability with almost-sure convergence. [checked]
- **Sufficient condition:** if MSE(T_n) → 0 then T_n →P θ (Markov's inequality). Since MSE = Var + bias², it is enough that bias → 0 and Var → 0. [checked]
- **Warning:** consistency is a statement about the sequence, not about your one sample. It also does not mean every larger sample is closer. A consistent estimator can be badly biased at n = 20.
- **Invariance:** if T_n is consistent for θ and g is continuous at θ, then g(T_n) is consistent for g(θ) (continuous mapping theorem). [checked]
- **Counterexample to the converse:** consistency does not imply finite MSE; an estimator can converge to θ while having infinite variance.

### Efficiency

- **Relative efficiency** of T₁ to T₂ (both unbiased): e = Var(T₂)/Var(T₁). T₁ is better when e > 1.
- **Absolute efficiency** uses the Cramér–Rao lower bound (CRLB): e(T) = CRLB / Var(T) ≤ 1 for unbiased T.
- **Cramér–Rao:** for iid data and a regular model, any unbiased T of g(θ) has

  Var(T) ≥ [g′(θ)]² / (n I(θ)),

  where I(θ) is the Fisher information in one observation. [checked]
- **Efficient** means Var(T) = CRLB. **Asymptotically efficient** means the ratio tends to 1 as n → ∞.
- **UMVUE:** an unbiased estimator with minimum variance for every θ. It need not attain the CRLB; the CRLB is a lower bound, not a guarantee that a sharp estimator exists. [checked]
- **Asymptotic relative efficiency (ARE):** compare variances of √n(T_n − θ) in the limit. For a normal sample, the sample median has ARE 2/π ≈ 0.637 relative to the mean (its asymptotic variance is πσ²/(2n) versus σ²/n), so the mean is the better estimator there. [checked]
- **Caveat:** "efficient" is only meaningful inside a class (unbiased, regular, asymptotic). A biased estimator can have lower MSE than the CRLB for unbiased ones; the bound does not apply to it.

### Fisher information, in three forms

For a one-observation model f(x; θ) with score U(θ) = ∂ log f / ∂θ:

I(θ) = E[U²] = Var(U) = −E[∂U/∂θ] = −E[∂² log f / ∂θ²].

The three forms agree under the regularity conditions that allow differentiating under the integral. For n iid observations, I_n(θ) = n I(θ). [checked]

---

## 3. Method of moments (MoM)

### Sources
- MIT OCW 18.443, Lecture 3 notes: https://ocw.mit.edu/courses/18-443-statistics-for-applications-spring-2015/f215f0fe4537a33b3b61743af707078f_MIT18_443S15_LEC3.pdf
- Encyclopedia of Mathematics, "Moments, method of": https://encyclopediaofmath.org/wiki/Moments,_method_of_(in_probability_theory)
- HSM University, STAT-252 Lesson 4: https://hsmuniversity.org/us/course/stat-252-mathematical-statistics/lesson-4-the-method-of-moments

### The recipe

Let θ = (θ₁,…,θ_k). Population moments are functions of θ: μ′_j(θ) = Eθ[X^j]. Sample moments are m_j = (1/n) Σᵢ Xᵢ^j. The MoM estimator solves

μ′_j(θ̂) = m_j,  j = 1, …, k.

- **Fact:** Karl Pearson introduced the method in the 1890s; it is the oldest general estimation recipe. [checked]
- **Fact:** It is consistent when the moment map is continuous and one-to-one (identifiable) with a continuous inverse, because m_j → μ′_j by the law of large numbers and then the continuous mapping theorem. [checked]
- **Fact:** MoM estimators are asymptotically normal under differentiability, by the central limit theorem plus the delta method. [checked]
- **Fact:** They are generally not asymptotically efficient; their variance need not be minimal. [checked]
- **Fact:** MoM is not unique: matching different moments gives different estimators (Poisson: mean gives λ̂ = X̄, variance gives λ̂ = S²). [checked]
- **Fact:** MoM can return values outside the parameter space (negative variance estimates) because it ignores the likelihood and the parameter constraints. [checked]

### Examples

- **Normal:** μ̂ = X̄, σ̂² = (1/n) Σ (Xᵢ − X̄)². Coincides with the MLE, and the variance estimator is biased (n in the denominator).
- **Exponential(rate λ):** E[X] = 1/λ, so λ̂ = 1/X̄. Coincides with the MLE.
- **Gamma(α, β):** α̂ = X̄²/S̃², β̂ = X̄/S̃², with S̃² the biased sample variance.
- **Uniform(0, θ):** θ̂ = 2X̄. The variance is θ²/(3n), while the MLE (the sample maximum) has variance about θ²/n². Same data, enormously different precision: matching a moment is cheap, not smart.

### Generalized method of moments (GMM)

When there are more moment conditions than parameters, no exact solution exists; minimize a quadratic form of the sample moments instead. This is the econometric bridge from MoM to MLE and is the basis of Hansen's GMM. [checked]

---

## 4. Maximum likelihood estimation (MLE)

### Sources
- R. A. Fisher, "On the mathematical foundations of theoretical statistics", Phil. Trans. R. Soc. A 222 (1922): https://doi.org/10.1098/rsta.1922.0009
- Stanford Stats 200, Lecture 14: https://web.stanford.edu/class/stats200/Lecture14.pdf
- MIT OCW 18.443, Lecture 3 notes: https://ocw.mit.edu/courses/18-443-statistics-for-applications-fall-2006/03b407da8a94b3fe22d987453807ca46_lecture3.pdf
- Charles Geyer, "Likelihood inference" notes: https://www.stat.umn.edu/geyer/5421/notes/likelihood.pdf
- HSM University, STAT-252 Lesson 6: https://hsmuniversity.org/ca/course/stat-252-mathematical-statistics/lesson-6-properties-of-maximum-likelihood-estimators

### Definition

For observed x and model f(x; θ):

L(θ) = f(x; θ),  ℓ(θ) = log L(θ),  θ̂_MLE = argmax_θ ℓ(θ).

- **Fact:** If the likelihood is smooth and the maximum is interior, the MLE solves the score equation U(θ̂) = 0. [checked]
- **Fact:** Fisher proposed the method in 1912 and gave the foundational theory in 1922. [checked]
- **Fact (invariance/equivariance):** if θ̂ is the MLE of θ and g is any function, then g(θ̂) is the MLE of g(θ). For a non-injective g, g(θ̂) maximizes the profile likelihood. This is why MLE is the default in modern statistics: it is parameterization-free. [checked]

### The three large-sample properties

Under regularity (the support does not depend on θ, θ is interior, enough smoothness, finite positive information):

1. **Consistency:** θ̂_n →P θ.
2. **Asymptotic normality:** √n(θ̂_n − θ) →d N(0, I(θ)⁻¹).
3. **Asymptotic efficiency:** θ̂_n attains the Cramér–Rao bound in the limit; no regular estimator does better asymptotically.

[checked]

- **Fact:** For an iid sample, I_n(θ) = n I₁(θ), so the standard error is approximately 1/√(n I₁(θ̂)).
- **Fact:** The MLE achieves the CRLB exactly in finite samples for exponential families in natural parameterization: the sufficient statistic is efficient for its mean.
- **Fact:** Asymptotic normality plus Slutsky gives Wald intervals θ̂ ± z SE, and the profile likelihood gives the LR interval.

### The why, in three lines

- **Consistency:** (1/n)ℓ(θ) → E_{θ₀}[log f(X; θ)] by the LLN. That limit is the negative KL divergence from f(·; θ) to f(·; θ₀) plus a constant, and KL ≥ 0 with equality only at θ = θ₀ (Jensen). The truth is the unique maximizer, and Wald (1949) supplied the uniformity needed to upgrade pointwise convergence to convergence of the argmax.
- **Normality:** Taylor expand the score at θ₀: 0 = ℓ′(θ̂) ≈ ℓ′(θ₀) + (θ̂ − θ₀)ℓ″(θ₀). Then

  √n(θ̂ − θ₀) ≈ [n^(−1/2)ℓ′(θ₀)] / [−n^(−1)ℓ″(θ₀)].

  The numerator is a sum of iid scores (mean 0, variance I) so it goes to N(0, I) by the CLT; the denominator goes to I by the LLN; Slutsky divides them.
- **Efficiency:** the asymptotic variance I⁻¹ is exactly the CRLB.

### Where it breaks

- **Support depends on θ:** X ~ Uniform(0, θ). The MLE is X_(n); it is consistent but √n(θ − X_(n)) does not converge to a normal. Instead n(θ − X_(n)) → Exponential with mean θ: a rate-1/n estimator with an exponential limit. [checked]
- **Boundary:** for a binomial p when all trials succeed, p̂ = 1 sits on the edge; the normal approximation degenerates and the Wald interval collapses to a point.
- **Non-identifiability:** mixture models with label switching, or θ₁ and θ₂ giving the same distribution.
- **Singular information:** if I(θ₀) = 0 or the model is overparameterized, the inverse does not exist.
- **Misspecification:** the MLE still converges, but to the KL minimizer θ*, and the sandwich covariance

  Σ = [E∇²ℓ]⁻¹ Var(∇ℓ) [E∇²ℓ]⁻¹

  replaces I⁻¹. This is the robust (Huber/White) variance. [checked]

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two log-likelihood curves with the same maximum but different curvature. The narrow curve gives a small standard error and a tight confidence interval; the flat curve gives a large standard error and a wide interval.">
<path class="ln" d="M60,196.7 L80,186.1 L100,172.7 L120,157.0 L140,139.6 L160,121.8 L180,105.3 L200,91.9 L220,83.1 L240,80.0 L260,83.1 L280,91.9 L300,105.3 L320,121.8 L340,139.6 L360,157.0 L380,172.7 L400,186.1 L420,196.7"/>
<path class="la" d="M60,220.0 L80,220.0 L100,220.0 L120,219.9 L140,218.9 L160,213.8 L180,195.9 L200,155.9 L220,104.8 L240,80.0 L260,104.8 L280,155.9 L300,195.9 L320,213.8 L340,218.9 L360,219.9 L380,220.0 L400,220.0 L420,220.0"/>
<line class="gr dash" x1="240" y1="60" x2="240" y2="225"/>
<text class="s m" x="240" y="32" text-anchor="middle">θ̂ (same for both)</text>
<text class="s ac" x="252" y="62">sharp: small SE</text>
<text class="s m" x="330" y="170">flat: large SE</text>
<line class="ln" x1="60" y1="225" x2="430" y2="225"/>
<text class="s m" x="60" y="244">θ</text>
<text class="s m" x="430" y="244" text-anchor="end">ℓ(θ)</text>
</svg>
<figcaption>The estimate is where the curve peaks; the standard error comes from how sharply it curves. Same peak, very different confidence.</figcaption>
</figure>

---

## 5. Sufficiency and sufficient statistics

### Sources
- MIT OCW 18.655, Lecture 6 notes: https://ocw.mit.edu/courses/18-655-mathematical-statistics-spring-2016/bbbca14a2009e47add8c7ea2a49daa41_MIT18_655S16_LecNote6.pdf
- Encyclopedia of Mathematics, "Sufficient statistic": https://encyclopediaofmath.org/wiki/Sufficient_statistic
- Berkeley STAT 210A reader, "Sufficiency": https://stat210a.berkeley.edu/fall-2026/reader/sufficiency.html
- HSM University, STAT-252 Lesson 7: https://hsmuniversity.org/ca/course/stat-252-mathematical-statistics/lesson-7-sufficiency-the-rao-blackwell-theorem-and-the-cramer-rao-bound

### Definition

T(X) is sufficient for θ if the conditional distribution of X given T(X) = t does not depend on θ. Once T is known, the rest of the data is a draw from a known distribution: it cannot say anything more about θ. [checked]

### Factorization theorem

T is sufficient for θ if and only if the joint density splits as

f(x; θ) = g(T(x); θ) · h(x),

with h free of θ. [checked]

- **Fact:** Fisher and Neyman proved it for the standard cases; Halmos and Savage (1949) extended it to general dominated families. [checked]
- **Examples:** Bernoulli: T = ΣXᵢ. Poisson: T = ΣXᵢ. Normal with both parameters: T = (X̄, S²). Uniform(0, θ): T = X_(n). Exponential family f = h(x) exp(η(θ)ᵀT(x) − A(θ)): T(x) = Σᵢ t(xᵢ).

### Minimal sufficiency

- **Definition:** T is minimal sufficient if it is a function of every other sufficient statistic; it achieves the greatest possible data reduction. [checked]
- **Fact (Lehmann–Scheffé criterion):** T is minimal sufficient if f(x; θ)/f(y; θ) is free of θ exactly when T(x) = T(y). [checked]
- Sufficient statistics are only defined up to one-to-one transformations: X̄ is as sufficient as ΣXᵢ.

### Completeness and UMVUE

- **Definition:** T is complete if Eθ[g(T)] = 0 for all θ implies g(T) = 0 almost surely (in Pθ).
- **Fact (Lehmann–Scheffé):** if T is a complete sufficient statistic and W = E[φ(T)] is unbiased for τ(θ), then φ(T) is the unique UMVUE of τ(θ). [checked]
- **Fact (Rao–Blackwell):** if T is sufficient and W is any unbiased estimator, then E[W | T] is unbiased and Var(E[W | T]) ≤ Var(W); the inequality is strict unless W is already a function of T. [checked]
- **Fact (Basu):** a complete sufficient statistic is independent of every ancillary statistic (one whose distribution does not depend on θ). [checked]

### Why sufficiency matters for the rest of this note

- The likelihood depends on the data only through a sufficient statistic, so the MLE is always a function of it.
- A sufficient statistic carries all the Fisher information; conditioning on it cannot lose information.
- Exponential families are exactly the families with a finite-dimensional sufficient statistic that does not depend on θ (under mild conditions), which is why their MLEs reduce to moment matching: ∇A(η) = E[T] and the MLE solves ∇A(η̂) = T̄.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="The data splits into a sufficient statistic, which holds everything about theta, and a remainder whose distribution given the statistic does not depend on theta. Conditioning an estimator on the sufficient statistic never increases its variance.">
<defs><marker id="d107c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="80" width="130" height="60" rx="5"/>
<text class="s mono" x="85" y="106" text-anchor="middle">x₁ … xₙ</text>
<text class="s m" x="85" y="126" text-anchor="middle">the data</text>
<rect class="bxa" x="220" y="30" width="180" height="52" rx="5"/>
<text class="s mono" x="310" y="52" text-anchor="middle">T(X) sufficient</text>
<text class="s m" x="310" y="70" text-anchor="middle">everything about θ</text>
<rect class="bx" x="220" y="140" width="180" height="52" rx="5"/>
<text class="s mono" x="310" y="162" text-anchor="middle">remainder</text>
<text class="s m" x="310" y="180" text-anchor="middle">given T: no θ left</text>
<path class="ln" d="M150,98 C180,90 190,68 218,58" marker-end="url(#d107c)"/>
<path class="ln" d="M150,122 C180,130 190,152 218,164" marker-end="url(#d107c)"/>
<text class="s ok" x="20" y="214">Rao–Blackwell: E[W | T] is never worse than W</text>
</svg>
<figcaption>Sufficiency is data compression with a guarantee: the remainder is pure noise about θ.</figcaption>
</figure>

---

## 6. Asymptotics and the delta method

### Sources
- Wikipedia, "Delta method": https://en.wikipedia.org/wiki/Delta_method
- MIT OCW 18.465, "The delta method and asymptotics of some estimators": https://ocw.mit.edu/courses/18-465-topics-in-statistics-nonparametrics-and-robustness-spring-2005/11b322ac770ab24cabb34a45a6365d94_delta_asympt.pdf
- Rice University, "Taylor approximation and the delta method": https://www.stat.rice.edu/~dobelman/notes_papers/math/TaylorAppDeltaMethod.pdf
- Stanford STATS 300B, "Basics of asymptotic normality": https://web.stanford.edu/class/stats300b/Slides/03-asymptotic-normality-basics.pdf
- Berkeley Stat 135, "Computing standard errors: delta method and bootstrap": https://stat135.berkeley.edu/spring-2026/lectures/lecture-8.html

### The asymptotic vocabulary

- **Convergence in probability:** X_n →P X if P(|X_n − X| > ε) → 0 for every ε > 0.
- **Convergence in distribution:** X_n →d X if the CDFs converge at every continuity point of the limit CDF. It says nothing about the underlying probability space.
- **Almost sure:** X_n → X a.s. if P(lim X_n = X) = 1. Almost sure implies probability; probability implies distribution.
- **Slutsky's theorem:** if X_n →d X and Y_n →P c (a constant), then X_n + Y_n →d X + c, X_nY_n →d cX, and X_n/Y_n →d X/c (c ≠ 0).
- **Continuous mapping theorem:** if X_n → X and g is continuous at the support of X, then g(X_n) → g(X).
- **O_p / o_p notation:** X_n = O_p(a_n) means X_n/a_n is bounded in probability; X_n = o_p(a_n) means X_n/a_n →P 0.

- **Fact:** Many estimators are "√n-consistent and asymptotically normal": √n(T_n − θ) →d N(0, σ²(θ)). The variance of the limit is called the asymptotic variance; the variance of T_n is approximately σ²/n. [checked]

### The delta method

The delta method is the chain rule for asymptotic distributions: if an estimator is asymptotically normal, a smooth function of it is too, and the variance is rescaled by the squared derivative.

**Theorem (univariate).** Let √n(T_n − θ) →d N(0, σ²) and let g be differentiable at θ with g′(θ) ≠ 0. Then

√n(g(T_n) − g(θ)) →d N(0, σ² [g′(θ)]²).

**Proof.** Taylor (or the mean value theorem): g(T_n) = g(θ) + g′(θ̃_n)(T_n − θ) with θ̃_n between T_n and θ. Since T_n →P θ, θ̃_n →P θ, and continuity of g′ gives g′(θ̃_n) →P g′(θ). Multiply by √n and apply Slutsky. ∎ [checked]

**Multivariate.** If √n(T_n − θ) →d N(0, Σ) and g: R^p → R is differentiable with gradient ∇g(θ), then

√n(g(T_n) − g(θ)) →d N(0, ∇g(θ)ᵀ Σ ∇g(θ)).

For vector-valued g, the Jacobian J replaces the gradient: asymptotic covariance J Σ Jᵀ. [checked]

**Practical form.** SE(g(T_n)) ≈ |g′(θ̂)| · SE(T_n), and the plug-in estimate replaces θ by θ̂. The Wald interval for g(θ) is g(θ̂) ± z · SE(g(θ̂)).

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A smooth increasing curve g. Around theta the curve is replaced by its tangent line. The spread of the estimator on the x axis maps to a spread on the y axis scaled by the absolute slope of the tangent.">
<line class="ln" x1="50" y1="210" x2="430" y2="210"/>
<line class="ln" x1="50" y1="210" x2="50" y2="40"/>
<path class="la" d="M50,195 C120,190 165,170 200,145 C240,116 300,88 420,62"/>
<line class="ln dash" x1="135" y1="179" x2="260" y2="116"/>
<line class="gr dash" x1="190" y1="210" x2="190" y2="151"/>
<line class="gr dash" x1="280" y1="210" x2="280" y2="102"/>
<line class="gr dash" x1="50" y1="151" x2="190" y2="151"/>
<line class="gr dash" x1="50" y1="106" x2="280" y2="106"/>
<circle class="fa" cx="190" cy="151" r="4"/>
<circle class="fa" cx="280" cy="102" r="4"/>
<circle class="fm" cx="280" cy="106" r="4"/>
<text class="s m" x="190" y="228" text-anchor="middle">θ</text>
<text class="s m" x="280" y="228" text-anchor="middle">θ̂</text>
<text class="s m" x="36" y="155" text-anchor="end">g(θ)</text>
<text class="s m" x="36" y="110" text-anchor="end">g(θ̂)</text>
<text class="s ac" x="300" y="40">g</text>
<text class="s m" x="300" y="120">tangent</text>
<text class="s m" x="120" y="248">spread × |g′(θ)| ⇒ new spread</text>
</svg>
<figcaption>Linearize at the truth: the estimator's spread is stretched by the slope. Curvature is the error term the method ignores.</figcaption>
</figure>

### Examples and refinements

- **Log of a proportion.** p̂ = k/n, √n(p̂ − p) → N(0, p(1 − p)). With g(p) = log p:

  SE(log p̂) ≈ √((1 − p̂)/(n p̂)).

  This is why relative risk and odds ratios are reported on the log scale: the log interval is asymmetric after exponentiation, which respects the fact that a ratio cannot be negative.

- **Variance-stabilizing transformations.** Choose g so that g′(θ)² σ²(θ) is constant.
  - Bernoulli: g(p) = arcsin(√p), g′ = 1/(2√(p(1 − p))), asymptotic variance 1/4. So SE ≈ 1/(2√n) for every p. [checked]
  - Poisson: g(λ) = √λ, same result, asymptotic variance 1/4.
  - These make Wald intervals behave near boundaries, where the raw-scale interval is worst.

- **Second-order delta method.** If g′(θ) = 0 and g″(θ) ≠ 0, the first-order term vanishes:

  n(g(X_n) − g(θ)) → (σ² g″(θ)/2) · χ²₁.

  The limit is chi-square, not normal. Example: estimating θ² when θ̂ is symmetric around 0; or a likelihood-ratio statistic, which is a second-order expansion of the log-likelihood. [checked]

- **Bias correction.** The second-order expansion also gives E[g(X_n)] ≈ g(θ) + ½ g″(θ) σ²/n. This is how you correct a transformed estimator's bias (e.g. the bias of log S², or of the odds ratio). [checked]

- **Delta method for the MLE.** MLE efficiency plus the delta method gives, for any smooth τ = g(θ), √n(τ̂ − τ) → N(0, ∇g(θ)ᵀ I(θ)⁻¹ ∇g(θ)). This is how standard errors for functions of fitted parameters (predicted probabilities, elasticities, ratios) are produced.

- **Fieller's theorem.** For a ratio of means or coefficients where the denominator can be near zero, the delta method breaks down (the ratio's variance explodes). Fieller inverts a test on the denominator instead and gives a possibly unbounded confidence set. [checked]

---

## 7. Confidence intervals ⭐

### Sources
- J. Neyman, "Outline of a Theory of Statistical Estimation Based on the Classical Theory of Probability", Phil. Trans. R. Soc. A 236 (1937): https://doi.org/10.1098/rsta.1937.0005
- NIST/SEMATECH e-Handbook 7.1.4: https://www.itl.nist.gov/div898/handbook/prc/section1/prc14.htm
- Greenland et al., "Statistical tests, P values, confidence intervals, and power: a guide to misinterpretations", Eur. J. Epidemiol. 31 (2016): https://link.springer.com/article/10.1007/s10654-016-0149-3
- Brown, Cai & DasGupta, "Interval Estimation for a Binomial Proportion", Statistical Science 16(2) (2001): https://doi.org/10.1214/ss/1009213286
- Agresti & Coull, "Approximate is better than 'exact' for interval estimation of binomial proportions", The American Statistician 52 (1998): https://doi.org/10.1080/00031305.1998.10480550

### Definition (Neyman)

A 100(1 − α)% confidence interval for θ is a pair of statistics L(X) ≤ U(X) such that

Pθ(L(X) ≤ θ ≤ U(X)) ≥ 1 − α   for every θ.

- **Fact:** The probability statement is about the random interval, over repeated sampling, not about a particular realized interval. [checked]
- **Fact:** If the inequality holds exactly, the interval is exact; if it holds strictly, it is conservative. [checked]
- **Fact:** Neyman gave the first thorough general account in 1937; the theory grew out of his 1934 work. [checked]

### The pivot machine

The standard construction is a **pivotal quantity**: Q(X, θ) whose distribution does not depend on θ. Find numbers a, b with P(a ≤ Q ≤ b) = 1 − α, then solve a ≤ Q(X, θ) ≤ b for θ.

| Setting | Pivot | Exact 95% interval |
|---|---|---|
| Normal mean, σ known | (X̄ − μ)/(σ/√n) ~ N(0,1) | X̄ ± 1.96 σ/√n |
| Normal mean, σ unknown | (X̄ − μ)/(S/√n) ~ t_{n−1} | X̄ ± t_{n−1,0.975} S/√n |
| Normal variance | (n−1)S²/σ² ~ χ²_{n−1} | [(n−1)S²/χ²_{0.975}, (n−1)S²/χ²_{0.025}] |
| Ratio of normal variances | (S₁²/σ₁²)/(S₂²/σ₂²) ~ F | invert the F quantiles |
| Binomial p | exact (Clopper–Pearson) | Beta quantiles (see below) |

- **Fact:** With n = 5 the t multiplier is 2.78, not 1.96. Using 1.96 makes the interval too narrow and the realized coverage about 0.89 instead of 0.95. [checked]
- **Fact:** A realized interval either contains θ or does not; the 95% describes the procedure. [checked]

### Asymptotic intervals: Wald, score, likelihood ratio

All three invert a test of H₀: θ = θ₀, and are first-order equivalent. They differ in where they evaluate the likelihood:

- **Wald:** θ̂ ± z_{1−α/2} SE(θ̂). Uses the curvature at the estimate. Simple, symmetric, not invariant to reparameterization, and can leave the parameter space (the 3/20 example: [−0.006, 0.306]).
- **Score (Rao):** invert U(θ₀)² / I(θ₀) ≤ z². Uses the likelihood slope and curvature at the null. For a proportion this gives the Wilson interval, which stays inside [0, 1] and behaves near the boundary.
- **Likelihood ratio (Wilks):** {θ : 2[ℓ(θ̂) − ℓ(θ)] ≤ χ²_{1,1−α}}. Uses the actual likelihood shape; invariant to reparameterization; generally the best small-sample coverage of the three. Its profile version handles nuisance parameters by maximizing them out at each θ. For 95%, χ²₁ = 3.84, so the cutoff is 1.92 log-likelihood units below the peak.

[checked]

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A skewed log-likelihood curve. The likelihood ratio interval cuts the curve at a horizontal level below the peak, so it is asymmetric. The Wald interval is symmetric around the peak. Numbers are not shown.">
<line class="ln" x1="40" y1="230" x2="440" y2="230"/>
<line class="ln" x1="40" y1="230" x2="40" y2="40"/>
<path class="la" d="M40,222 C110,214 180,130 220,72 C250,34 310,32 430,46"/>
<line class="gr dash" x1="220" y1="60" x2="220" y2="230"/>
<line class="ln dash" x1="165" y1="140" x2="330" y2="140"/>
<text class="s m" x="220" y="52" text-anchor="middle">θ̂</text>
<text class="s m" x="336" y="136">ℓmax − 1.92</text>
<rect class="bxa" x="170" y="248" width="100" height="14"/>
<text class="s m" x="285" y="260">Wald: symmetric</text>
<rect class="bxo" x="165" y="268" width="165" height="14"/>
<text class="s m" x="340" y="280">LR: curve cut</text>
<text class="s m" x="30" y="234" text-anchor="end">θ</text>
</svg>
<figcaption>Wald trusts the quadratic approximation at the peak; the likelihood-ratio interval follows the curve and turns asymmetric when the likelihood is skewed.</figcaption>
</figure>

### The binomial proportion: a cautionary tale

- **Wald:** p̂ ± z√(p̂(1 − p̂)/n). For 3 successes in 20 trials: [−0.006, 0.306]. It crosses 0, which is impossible, and its coverage can be far below 95% near 0 or 1. [checked]
- **Wilson (score):** [0.052, 0.360] for the same data. [checked]
- **Clopper–Pearson (exact):**

  [Beta(α/2; k, n−k+1), Beta(1−α/2; k+1, n−k)],

  giving [0.032, 0.379] for 3/20. It is conservative (coverage ≥ 95%, often more). [checked]
- **Likelihood ratio:** [0.040, 0.344]. [checked]
- **Rule of three:** with 0 successes in n trials, the 95% upper bound is about 3/n (from 1 − (1 − p)^n = 0.05). [checked]
- **Fact:** Brown, Cai and DasGupta (2001) showed that the Wald interval has erratic coverage and that Wilson or a slightly widened score interval is preferable in practice; Agresti–Coull adds pseudo-successes to the score interval. [checked]

### What a confidence interval is not

From Greenland et al. (2016) and the NIST handbook:

- **Not** "there is a 95% probability that θ is in this interval." After the data, θ is fixed and the interval is fixed; the probability is 0 or 1. The 95% is the procedure's long-run coverage. A Bayesian credible interval *does* make the probability statement, but it needs a prior.
- **Not** "95% of the data lie in the interval." That is a tolerance or prediction interval.
- **Not** "a future estimate will fall in this interval with probability 95%." That is a prediction interval for a new observation, with a different (wider) width.
- **Not** "a 95% chance the study will replicate." Coverage and replication probability are different things.
- **Not** a significance test at exactly 5% when intervals from two groups overlap. Two 95% intervals can overlap while the difference is significant, because the interval for a difference is not the overlap of the two intervals.

### Duality with tests

- **Fact:** θ₀ lies inside the 1 − α confidence interval exactly when the two-sided test of H₀: θ = θ₀ is not rejected at level α. So "the interval excludes 0" and "p < 0.05" are the same statement for a two-sided test. [checked]
- This is why the interval is more informative than the p-value: it shows every null value that would not be rejected, and the width shows the precision.
- One-sided intervals correspond to one-sided tests.

### Length, coverage and planning

- **Fact:** Width scales like 1/√n. Quadrupling the sample size halves the interval, holding confidence and variability fixed. [checked]
- The confidence level trades off with width: 99% intervals are wider than 95% intervals on the same data.
- Coverage can exceed the nominal level (conservative) or fall below it (invalid). Always check coverage by simulation when you use an approximate interval in a new regime. [checked]
- For a mean, the expected width is a function of σ; planning a study means choosing n so that the half-width is below a target.
- **Multiple intervals:** with many parameters, each at 95%, the chance that all are simultaneously covered is lower than 95%. Bonferroni gives simultaneous coverage ≥ 1 − α by using α/k for k intervals; Scheffé and Tukey give sharper simultaneous intervals in regression and ANOVA settings. [checked]

### Which interval should you use?

- **Mean, normal-ish data, small n:** t interval.
- **Proportion:** Wilson or Clopper–Pearson; never Wald at the boundary.
- **Variance, ratios:** exact χ² and F, or log-transform first.
- **Nonlinear function of an MLE (ratio, product, predicted probability):** delta method on a good scale, or profile likelihood.
- **Skewed likelihood, nuisance parameters, regression coefficients:** profile likelihood or bootstrap (BCa). This is the bridge to the next topic, resampling.
- **ML metrics (accuracy, F1, AUC):** Wald on accuracy is the same bad binomial interval. Use Wilson for a proportion, bootstrap for F1/AUC, and report paired differences rather than overlapping intervals.

---

## What is still missing

- A worked numerical demo of coverage simulation for Wald vs Wilson vs Clopper–Pearson across p and n.
- Longer treatment of asymptotic theory: U-statistics, empirical process conditions, contiguity.
- The Bayesian interval story belongs to topics 96–97; here the credible interval is only a contrast.
- Bootstrap intervals (percentile, BCa) belong to topic 108.

## Next targets

- 108 Resampling: bootstrap, jackknife, permutation.
- 109 Hypothesis testing: the duality in the other direction.
- 111 Power, effect size and multiple testing: the width and multiplicity threads above.

## Primary references

- Casella, G. & Berger, R. L., *Statistical Inference*, 2nd ed., Duxbury, 2002.
- Lehmann, E. L. & Casella, G., *Theory of Point Estimation*, 2nd ed., Springer, 1998.
- van der Vaart, A. W., *Asymptotic Statistics*, Cambridge University Press, 1998.
- Wasserman, L., *All of Statistics*, Springer, 2004.
- Fisher, R. A., "On the mathematical foundations of theoretical statistics", Phil. Trans. R. Soc. A 222 (1922): https://doi.org/10.1098/rsta.1922.0009
- Neyman, J., "Outline of a Theory of Statistical Estimation Based on the Classical Theory of Probability", Phil. Trans. R. Soc. A 236 (1937): https://doi.org/10.1098/rsta.1937.0005
- Wilks, S. S., "The large-sample distribution of the likelihood ratio for testing composite hypotheses", Ann. Math. Statist. 9 (1938): https://doi.org/10.1214/aoms/1177732360
- Rao, C. R., "Information and accuracy attainable in the estimation of statistical parameters", Bull. Calcutta Math. Soc. 37 (1945): 81–91.
- Cramér, H., *Mathematical Methods of Statistics*, Princeton University Press, 1946.
