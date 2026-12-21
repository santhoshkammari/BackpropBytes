# 095 — Fisher information & efficiency

**Part:** 03 Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

How much does one observation tell you about a parameter? Fisher information is the
single number (or matrix) that answers this. It is the variance of the score, the
expected negative Hessian of the log-likelihood, and the curvature of the KL
divergence between neighbouring distributions — three views of one object. It is
also the metric on the space of distributions, and it is the denominator of the
Cramér–Rao bound, which says no unbiased estimator can have variance below
`1/I(θ)`. An estimator that reaches the bound is called *efficient*, and the
maximum-likelihood estimator is asymptotically efficient: as `n → ∞` its
variance approaches `I_n(θ)⁻¹ = (n I(θ))⁻¹`.

In the arc of this section (MLE → MAP → full posterior), Fisher is the local
quantity that links the three. MLE finds the peak `θ̂`, Fisher measures the
curvature there, MAP adds a prior to the same curvature, and the full posterior
concentrates as `N(θ̂, (nI)⁻¹)` (the Bernstein–von Mises theorem). Every method
that follows inherits from `I`.

---

## Likelihood & probabilistic models

A statistical model is a family of probability densities on a sample space
`X`:

```
p_θ(x),   θ ∈ Θ ⊆ R^d
```

- The **likelihood** is the same function read as a function of `θ` with the
  data `x` fixed: `L(θ) = p_θ(x)`.
- The **log-likelihood** is `ℓ(θ) = log p_θ(x)`.
- The **maximum-likelihood estimator** (MLE) is `θ̂ = argmax_θ ℓ(θ)`.
- A **regular model** is one where, near the true parameter, the support of
  `p_θ` does not depend on `θ`, the density is twice differentiable in `θ`,
  and the Fisher information exists, is finite, and is positive definite.

Regularity is not a formality: the whole `1/I` story fails for `Uniform(0, θ)`
because the support moves with the parameter. That case is worked below.

## The score function

The **score** is the gradient of the log-likelihood with respect to the
parameter:

```
s(θ; x) = ∇_θ ℓ(θ; x) = ∇_θ log p_θ(x)
```

Its most important property is that it has **mean zero at the true parameter**:

```
E_θ[s(θ; X)] = ∫ p_θ(x) ∇_θ log p_θ(x) dx
             = ∫ ∇_θ p_θ(x) dx
             = ∇_θ ∫ p_θ(x) dx
             = ∇_θ 1 = 0
```

(The swap of derivative and integral is exactly what the regularity conditions
buy.) So the score is a zero-mean random vector, and its covariance is a
well-defined, parameter-dependent object. That covariance *is* the Fisher
information. A useful way to read the score: it tells you which way to move `θ`
to increase the likelihood of the data you saw, and its spread across possible
datasets tells you how noisy that direction is.

## Fisher information (scalar)

For a one-parameter model:

```
I(θ) = E_θ[ (∂_θ ℓ)² ] = Var_θ( s(θ; X) ) = −E_θ[ ∂²_θ ℓ ]
```

The last equality is the most useful one in practice:

```
E[∂²_θ ℓ] = ∫ p_θ ∂²_θ log p_θ dx
          = ∫ ∂²_θ p_θ dx − ∫ p_θ (∂_θ log p_θ)² dx
          = 0 − E[(∂_θ ℓ)²]
```

so `E[∂²ℓ] = −I(θ)` and hence `I(θ) = −E[∂²ℓ]`. The expected negative Hessian
needs no squared score, which is why it is the form implemented in software:
autodiff gives the Hessian of the loss directly.

**Additivity.** For `n` iid observations `X_1, …, X_n`:

```
I_n(θ) = n · I(θ)
```

because the log-likelihood is a sum, so the score is a sum of independent
zero-mean terms, and variances add. This is why sample size enters every bound
as `1/n`.

**Location families.** If `p_θ(x) = φ(x − θ)` then the Fisher information is
the same for every `θ`: the score is `−φ'(x−θ)/φ(x−θ)` and the integral over
`x` is shift-invariant. The parameter shifts the distribution, it does not
reshape it. (This is the fact behind "the CRB for a location parameter is
`1/I` everywhere".)

## Fisher information matrix

For a vector parameter `θ ∈ R^d`, the Fisher information is a `d × d` matrix:

```
F(θ)_{ij} = E_θ[ s_i s_j ] = Cov_θ( s_i, s_j ) = −E_θ[ ∂²ℓ / ∂θ_i ∂θ_j ]
```

Properties that follow straight from the definition:

- **Symmetric and positive semi-definite**: it is a covariance, i.e. the
  expectation of the outer product `s sᵀ`.
- **Additive for iid data**: `F_n(θ) = n F(θ)`.
- **Transforms as a tensor**: under `η = g(θ)`,
  `F_η = Jᵀ F_θ J` with `J = ∂θ/∂η`. The matrix changes; the bound does not.
- **Exponential families**: if `p_θ(x) = h(x) exp(θᵀT(x) − A(θ))` then
  `F(θ) = ∇²A(θ) = Cov_θ(T(X))`. The Fisher is the Hessian of the log-partition,
  which is the covariance of the sufficient statistic.

## The three faces of Fisher

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three equivalent expressions for the Fisher information: the variance of the score, the expected negative Hessian of the log-likelihood, and the second-order term in the KL divergence between nearby distributions. All three compute the same matrix.">
<text class="h" x="20" y="22">One matrix, three ways to compute it</text>
<rect class="bxa" x="30" y="42" width="420" height="46" rx="6"/>
<text class="mono" x="240" y="64" text-anchor="middle">F = E[ s sᵀ ]</text>
<text class="s m" x="240" y="80" text-anchor="middle">variance of the score (needs data)</text>
<text class="s m" x="240" y="106" text-anchor="middle">≡</text>
<rect class="bxa" x="30" y="116" width="420" height="46" rx="6"/>
<text class="mono" x="240" y="138" text-anchor="middle">F = −E[ ∇²ℓ ]</text>
<text class="s m" x="240" y="154" text-anchor="middle">expected negative Hessian (autodiff)</text>
<text class="s m" x="240" y="180" text-anchor="middle">≡</text>
<rect class="bxa" x="30" y="190" width="420" height="46" rx="6"/>
<text class="mono" x="240" y="212" text-anchor="middle">KL(p‖p+d) = ½ dᵀF d + O(d³)</text>
<text class="s m" x="240" y="228" text-anchor="middle">curvature of the divergence (geometry)</text>
</svg>
<figcaption>The first form defines it, the second computes it, the third explains why it is a metric.</figcaption>
</figure>

### Face 1: variance of the score
`F = E[s sᵀ]`. This is the definition, and it is what makes Fisher a *covariance*:
PSD, and zero exactly in the directions where the parameter does not move the
distribution.

### Face 2: expected negative Hessian
`F = −E[∇²ℓ]`. At the MLE `∇ℓ = 0`, so the second-order Taylor expansion of the
log-likelihood around `θ̂` is

```
ℓ(θ) ≈ ℓ(θ̂) − ½ (θ − θ̂)ᵀ J(θ̂) (θ − θ̂),   J(θ̂) = −∇²ℓ(θ̂)
```

i.e. the likelihood is locally Gaussian with precision `J(θ̂)` (the **observed**
information). The Fisher `F` is the expectation of `J` over datasets. For a
canonical-link GLM (logistic regression, Poisson regression) the Hessian does
not depend on the response `y`, so `J(θ) = F(θ)` exactly, not just in
expectation.

### Face 3: curvature of KL
For a small parameter step `d`:

```
KL( p_θ ‖ p_{θ+d} ) = ½ dᵀ F(θ) d + O(‖d‖³)
```

because the first-order term vanishes (`E[∇ℓ] = 0`) and the second-order term is
the score covariance. So the Fisher matrix is the (Riemannian) metric of the
statistical manifold: `ds² = dθᵀ F dθ`. This is the Fisher–Rao metric, and it is
what makes natural gradient a gradient in distribution space rather than
parameter space.

## Reparameterization and Jeffreys prior

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="The same model in two parameterizations. On the left, the parameter theta with Fisher matrix F. A smooth map eta of theta with Jacobian J moves to the right. In eta coordinates the Fisher matrix becomes J transpose times F times J.">
<text class="h" x="20" y="22">The number changes, the bound does not</text>
<rect class="bx" x="24" y="52" width="176" height="62" rx="6"/>
<text class="mono" x="112" y="78" text-anchor="middle">θ-space</text>
<text class="mono" x="112" y="100" text-anchor="middle">F_θ = I(p)</text>
<rect class="bx" x="280" y="52" width="176" height="62" rx="6"/>
<text class="mono" x="368" y="78" text-anchor="middle">η-space</text>
<text class="mono" x="368" y="100" text-anchor="middle">F_η = JᵀF_θJ</text>
<path class="la" d="M200,72 H280" marker-end="url(#f95a)"/>
<text class="s ac" x="240" y="64" text-anchor="middle">η = g(θ)</text>
<text class="s m" x="240" y="112" text-anchor="middle">J = ∂θ/∂η</text>
<path class="ln dash" d="M280,136 H200" marker-end="url(#f95b)"/>
<text class="s m" x="240" y="152" text-anchor="middle">keep the bound: F_η⁻¹ = J⁻¹F_θ⁻¹J⁻ᵀ</text>
<text class="s" x="24" y="186">Bernoulli: I(p) = 1/(p(1−p)) = 4 at p = 0.5; in logit η it is p(1−p) = 0.25.</text>
<text class="s" x="24" y="202">Same model, same data, different number. The CRB in each scale is consistent.</text>
<defs><marker id="f95a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="f95b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Fisher information is a tensor: reparameterizing mixes it with the Jacobian, and the Cramér–Rao bound transforms consistently with it.</figcaption>
</figure>

Under a smooth reparameterization `η = g(θ)`, the score chain rule gives
`s_η = Jᵀ s_θ` with `J = ∂θ/∂η`, hence `F_η = Jᵀ F_θ J`. The determinant picks up
`|det J|²`, which is exactly what makes the **Jeffreys prior**

```
π(θ) ∝ sqrt( det F(θ) )
```

invariant: `π(η) = π(θ) |det J|` is the usual change-of-variables rule. For a
Bernoulli, Jeffreys is `Beta(1/2, 1/2)`; for a Normal with unknown mean and
scale, `π(μ, σ) ∝ 1/σ²`.

Chentsov's theorem sharpens the "natural metric" claim: up to a scale factor,
the Fisher–Rao metric is the *only* Riemannian metric on statistical models that
is invariant under sufficient statistics (equivalently, under Markov morphisms).
So the metric is not one choice among many; it is the choice.

## Efficiency and the Cramér–Rao bound

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Two sampling distributions for an estimator of theta, centred on the true value. The narrow one, the efficient estimator, has standard deviation one over root n I. The wide one, the sample median, has standard deviation root pi over two times larger, so its efficiency is two over pi about 0.64.">
<text class="h" x="20" y="22">The bound, and who meets it</text>
<path class="ln" d="M40,190 H440"/>
<text class="s m" x="240" y="212" text-anchor="middle">θ̂</text>
<text class="s m" x="150" y="212" text-anchor="middle">θ (true)</text>
<path class="ln" d="M150,190 V34"/>
<path class="la" d="M60,190 C100,190 108,60 150,60 C192,60 200,190 240,190"/>
<path class="lo dash" d="M30,190 C80,190 100,150 150,150 C200,150 220,190 270,190"/>
<text class="s ac" x="150" y="50" text-anchor="middle">efficient: sd = 1/√(nI)</text>
<text class="s ok" x="290" y="120">median: sd = √(π/2) × wider</text>
<text class="s m" x="290" y="140">efficiency 2/π ≈ 0.64</text>
<text class="s m" x="290" y="160">needs π/2 ≈ 1.57× more data</text>
</svg>
<figcaption>The bound fixes the narrowest possible spread for an unbiased estimator; the median is wider by exactly the factor that gives 2/π efficiency for a Normal.</figcaption>
</figure>

For any **unbiased** estimator `θ̂` of `θ` (scalar):

```
Var_θ(θ̂) ≥ 1 / I(θ)
```

For a `d`-dimensional estimator, `Cov(θ̂) ⪰ F(θ)⁻¹` in the positive-semidefinite
order. The proof is one Cauchy–Schwarz: `θ̂ − θ` has mean 0, `s` has mean 0, and
`Cov(θ̂, s) = E[(θ̂ − θ) sᵀ] = ∇_θ E[θ̂]ᵀ = I` (for unbiased estimators), so
`I = Cov(θ̂, s) ⪯ Cov(θ̂)^{1/2} F^{1/2}` and `Cov(θ̂) ⪰ F⁻¹`.

For a **biased** estimator with bias `b(θ) = E[θ̂] − θ`:

```
MSE(θ̂) = Var + b² ≥ (1 + b'(θ))² / I(θ)
```

so the bound can be beaten in MSE by a biased estimator that trades small bias
for a large variance reduction. This is the loophole that explains
superefficiency (below) and why regularized estimators can win at finite `n`.

**Attainment.** Equality needs `s(θ; x) = F(θ) (θ̂(x) − θ)` for almost every
`x`, i.e. the score must be linear in the estimator. That happens for
exponential families with `θ̂ = T(x)` in natural coordinates. Example: a
Gaussian location model with known `σ`, where `θ̂ = x̄` attains
`Var = σ²/n = 1/(nI)` exactly. Outside exponential families the bound is
usually strict.

Other bounds generalize the CRB when it is loose or the regularity fails:

- **Chapman–Robbins** (1951) drops unbiasedness and gives an MSE bound valid
  for any estimator, recovering the CRB as the near-zero-bias limit.
- **Barankin** (1949) uses several comparison points at once and can be much
  tighter than the CRB.
- **van Trees** gives a Bayesian version with a prior, and **Hájek–Le Cam**
  gives the asymptotic minimax version for regular estimators.
- In nonparametric and semiparametric models the same idea survives, with
  `F` replaced by the projection onto the tangent space of the model.

## MLE is asymptotically efficient

Under regularity, `√n(θ̂_MLE − θ) → N(0, I(θ)⁻¹)`. So the MLE reaches the bound
in the limit, and its **efficiency**

```
e(θ̂) = (1/I(θ)) / Var(θ̂)
```

tends to 1. The same statement in Bayesian clothes is the Bernstein–von Mises
theorem: with a prior that is positive and continuous near the truth, the
posterior concentrates as `N(θ̂, I_n(θ̂)⁻¹)`.

Two caveats every practitioner should know:

- **Superefficiency is a measure-zero trick.** Hodges' estimator (use the MLE
  unless it is near 0, otherwise shrink to 0) has strictly smaller asymptotic
  variance *at* `θ = 0`, yet equals `1/(nI)` everywhere else. General results
  say a superefficient estimator can beat the bound only on a Lebesgue-null set
  of parameter values, which is why statisticians restrict attention to
  *regular* estimators. The bound is still the right benchmark.
- **Misspecification changes the answer.** If the model is wrong, the MLE
  converges to the KL minimizer `θ*`, and the asymptotic covariance is the
  sandwich `A⁻¹ B A⁻¹` with `A = E[−∇²ℓ]` and `B = E[∇ℓ ∇ℓᵀ]`. The Fisher `A`
  is only half the story; `B` is the other half. This is why robust standard
  errors are larger than naive ones.

Efficiency is also used comparatively: for a Normal sample, the median has
`ARE = 2/π ≈ 0.637` relative to the mean, i.e. the median needs `π/2 ≈ 1.57`
times as many observations.

## Worked numbers (all verified by computation)

| Model | `I(θ)` | A value |
|---|---|---|
| Bernoulli(p) | `1/(p(1−p))` | 4 at p = .5; 6.25 at p = .2 |
| Normal, mean known σ | `1/σ²` | σ = 2 → 0.25 |
| Normal, scale known μ | `2/σ²` | σ = 2 → 0.5; cross term 0 |
| Poisson(λ) | `1/λ` | λ = 4 → 0.25 |
| Exponential(rate λ) | `1/λ²` | λ = 2 → 0.25 |
| Bernoulli, natural η | `p(1−p)` | 0.25 at p = .5 |
| Logistic regression, one x | `x² p(1−p)` | x = 1, p = .5 → 0.25 |

The CRB numbers follow `sd ≥ 1/√(nI)`:

- Normal, `n = 25`, `σ = 2`: `I_n = 6.25`, `sd ≥ 0.4`.
- Bernoulli, `n = 100`, `p = .5`: `I_n = 400`, `sd ≥ 0.05`.
- Poisson, `n = 100`, `λ = 4`: `I_n = 25`, `sd ≥ 0.2`.

The KL–Fisher link checks numerically too: `KL(.5‖.6) = 0.02041` while
`½·I(.5)·(0.1)² = 0.02`; the gap is the `O(d³)` term.

```python
import sympy as sp
p, x = sp.symbols("p x", positive=True)
ll = x * sp.log(p) + (1 - x) * sp.log(1 - p)          # Bernoulli log-lik
score = sp.diff(ll, p)
E = lambda f: sp.simplify(f.subs(x, 1) * p + f.subs(x, 0) * (1 - p))
print(E(score), E(score**2), -E(sp.diff(ll, p, 2)))
# 0   -1/(p*(p-1))   -1/(p*(p-1))   -> score has mean 0, I = 1/(p(1-p))
```

**The regularity failure, concretely.** For `Uniform(0, θ)`, naively
`I(θ) = 1/θ²` (from `ℓ = −log θ`), which would give the CRB `θ²/n`. But the MLE
is `θ̂ = max(X_i)` with `Var = θ² n / ((n+1)²(n+2)) ≈ θ²/n²`, far *below* the
"bound". The support depends on `θ`, the derivative cannot be moved inside the
integral, and the bound does not apply. Never apply the CRB without checking
that the support is fixed.

## Where it shows up in ML

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Fisher information as a hub with six uses: natural gradient uses its inverse, K-FAC approximates it per layer as a Kronecker product, elastic weight consolidation uses its diagonal as a Laplace posterior precision, score matching minimizes the Fisher divergence, policy gradient methods precondition with the policy Fisher, and the Cramér-Rao bound gives uncertainty.">
<text class="h" x="20" y="22">One matrix, many uses</text>
<rect class="bxa" x="190" y="130" width="100" height="40" rx="8"/>
<text class="mono" x="240" y="155" text-anchor="middle">F(θ)</text>
<rect class="bx" x="20" y="44" width="170" height="42" rx="5"/>
<text class="s mono" x="105" y="61" text-anchor="middle">natural gradient</text>
<text class="s m" x="105" y="78" text-anchor="middle">Δθ = −η F⁻¹∇h</text>
<rect class="bx" x="290" y="44" width="170" height="42" rx="5"/>
<text class="s mono" x="375" y="61" text-anchor="middle">K-FAC</text>
<text class="s m" x="375" y="78" text-anchor="middle">F_layer ≈ A ⊗ G</text>
<rect class="bx" x="20" y="128" width="170" height="42" rx="5"/>
<text class="s mono" x="105" y="145" text-anchor="middle">EWC</text>
<text class="s m" x="105" y="162" text-anchor="middle">Laplace precision diag F</text>
<rect class="bx" x="290" y="128" width="170" height="42" rx="5"/>
<text class="s mono" x="375" y="145" text-anchor="middle">score matching</text>
<text class="s m" x="375" y="162" text-anchor="middle">min Fisher divergence</text>
<rect class="bx" x="20" y="212" width="170" height="42" rx="5"/>
<text class="s mono" x="105" y="229" text-anchor="middle">policy gradient</text>
<text class="s m" x="105" y="246" text-anchor="middle">NPG, TRPO preconditioner</text>
<rect class="bx" x="290" y="212" width="170" height="42" rx="5"/>
<text class="s mono" x="375" y="229" text-anchor="middle">uncertainty</text>
<text class="s m" x="375" y="246" text-anchor="middle">Cramér–Rao, Wald, score test</text>
<path class="ln" d="M190,145 H105 V86" marker-end="url(#f95c)"/>
<path class="ln" d="M290,145 H375 V86" marker-end="url(#f95c)"/>
<path class="ln" d="M190,150 H105" marker-end="url(#f95c)"/>
<path class="ln" d="M290,150 H375" marker-end="url(#f95c)"/>
<path class="ln" d="M190,162 H105 V212" marker-end="url(#f95c)"/>
<path class="ln" d="M290,162 H375 V212" marker-end="url(#f95c)"/>
<defs><marker id="f95c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Fisher started as a bound for estimators; it is now also the preconditioner, the regularizer and the training objective.</figcaption>
</figure>

### Natural gradient
Amari (1998): steepest descent in distribution space, not parameter space,

```
θ ← θ − η F(θ)⁻¹ ∇_θ h(θ)
```

The `F⁻¹` cancels the Jacobian of any reparameterization, so the update is
invariant: `F_η⁻¹ ∇_η h = J⁻¹ F_θ⁻¹ ∇_θ h` transforms back to the same step in
`θ`. Martens (2014/2020) works out the equivalence: the natural gradient is the
solution of `min_Δ h(θ+Δ)` subject to `½ ΔᵀFΔ ≤ ε`, which is also what TRPO
does for policies. Pascanu & Bengio (2014) and Ollivier (2013) connect it to
Riemannian metrics for neural nets.

### K-FAC
For a layer with input `a` and output gradient `g`, the Fisher block is
approximated as

```
F_layer ≈ E[a aᵀ] ⊗ E[g gᵀ] = A ⊗ G
```

and because `(A ⊗ G)⁻¹ = A⁻¹ ⊗ G⁻¹`, inverting the block costs two small
inversions instead of one huge one. This is the most successful structured
Fisher approximation in deep learning (Martens & Grosse, 2015).

### EWC
Elastic Weight Consolidation (Kirkpatrick et al., 2017) treats the Fisher
diagonal as the precision of a Laplace posterior centred on the old task's
optimum:

```
L(θ) = L_B(θ) + Σ_i (λ/2) F_i (θ_i − θ*_{A,i})²
```

The paper's own justification: the Fisher is the second derivative of the loss
near a minimum, is computable from first derivatives, and is PSD. Big `F_i`
means task A cared about that weight, so moving it is expensive.

### Empirical Fisher is not Fisher
The "empirical Fisher" `F̂ = (1/N) Σ ∇ℓ_i ∇ℓ_iᵀ` replaces the expectation over `y` with the sampled gradient. It equals the true Fisher only when each per-sample score has mean zero (well-specified model at the truth); otherwise it is a different matrix, and it is not invariant to reparameterization. Kunstner, Balles & Hennig (2019) show it can be a poor substitute for natural gradient and recommend the true Fisher or the generalized Gauss–Newton matrix instead. In practice, this is the single most common confusion about Fisher in ML code.

### Score matching and diffusion
Here "score" means `∇_x log p(x)`, the gradient with respect to the *data*, not the parameter. The Fisher divergence

```
J(p‖q) = ½ ∫ p(x) ‖∇ log p(x) − ∇ log q(x)‖² dx
```

is the same construction with `x` in place of `θ`. Hyvärinen (2005) shows that `½ E_p‖s_θ‖² + tr(∇s_θ)` estimates it up to a constant using integration by parts, so you never need the normalizing constant of `p`. Vincent (2011) connects it to denoising autoencoders; Song & Ermon (2019) and Song et al. (2021) turn `s_θ ≈ ∇ log p_t` into diffusion/score-based generative models, where the reverse SDE is driven by the score. Same word, same math, different variable.

### Policy gradient
The policy Fisher `F = E_{a∼π_θ}[∇ log π_θ ∇ log π_θᵀ]` is the Hessian of the KL divergence between `π_θ` and `π_{θ+d}`. Natural policy gradient (Kakade, 2001) uses `F⁻¹∇J`; TRPO constrains the step with `½ ΔᵀFΔ ≤ ε`; PPO approximates the same trust region with clipping.

### Tests and uncertainty
- **Wald:** `(θ̂ − θ₀)ᵀ F(θ̂) (θ̂ − θ₀) ~ χ²_d`.
- **Score (Rao):** `s(θ₀)ᵀ F(θ₀)⁻¹ s(θ₀) ~ χ²_d`.
- **Likelihood ratio (Wilks):** `2(ℓ(θ̂) − ℓ(θ₀)) ~ χ²_d`.

All three are asymptotically equivalent, and all three are built from `F` or its inverse. Confidence intervals `θ̂ ± z √(F⁻¹)` are the everyday use. **Observed vs expected** information (Efron & Hinkley, 1978) is a real choice: the observed `J(θ̂) = −∇²ℓ(θ̂)` is data-dependent and usually preferred for intervals, the expected `F(θ)` is what the theory is stated in, and the two agree asymptotically.

### Elsewhere
- **Quantum Fisher information**: the SLD-bound `I_Q` replaces `I` in the quantum CRB, `Var(θ̂) ≥ 1/(ν I_Q)`; the parameter is encoded in a state, not a density (Nielsen, 2013).
- **Experimental design**: choose measurements to maximize `det F` (D-optimal), minimize `tr F⁻¹` (A-optimal), or maximize the smallest eigenvalue (E-optimal).
- **Fisher kernel**: the feature map `x ↦ ∇_θ log p(x|θ)` embeds data at the Fisher metric (Jaakkola & Haussler, 1998).
- **Pruning, quantization, federated learning**: rank weights or channels by a Fisher-based importance, the same idea as EWC.

## Information geometry

The set of distributions `{p_θ}` is a manifold with metric `F`. Amari's α-connections add two flat families that mirror Taylor series: the exponential family is `e`-flat (its natural coordinates are straight lines), the mixture family is `m`-flat, and the KL divergence is the potential that generates both. The Fisher metric is the Hessian of that potential, which is why the three faces above coincide. In this language, MLE is the `m`-projection of the empirical distribution onto the model, and the EM algorithm is an alternating `e`/`m` projection. That is the geometric content of "MLE is efficient": the projection is orthogonal with respect to the metric that defines the bound.

## Deep reads

### Source 1: Ly, Marsman, Verhagen, Grasman, Wagenmakers — *A Tutorial on Fisher Information* (arXiv:1705.01064)
**URL:** https://arxiv.org/abs/1705.01064

- The pedagogical treatment I used for the definitions: score, Fisher as `Var(score)`, the multi-parameter FIM, additivity, and the regularity conditions in Appendix E (support independent of `θ`, differentiability, finite positive information).
- Insists on the distinction between the Fisher information *of a model* and the *observed* information of a dataset.
- Worked examples (Bernoulli, Normal, Poisson, Exponential) cross-checked against sympy.

### Source 2: Martens — *New Insights and Perspectives on the Natural Gradient Method* (JMLR 2020, arXiv:1412.1193)
**URL:** https://arxiv.org/abs/1412.1193

- Sections 5–6: `F = E[∇log p ∇log pᵀ] = −E[H log p]`, the natural gradient `F⁻¹∇h`, and the KL/steepest-descent interpretation.
- Section 8: the Generalized Gauss–Newton matrix; for a log-likelihood loss it equals the Fisher.
- Section 11: the empirical Fisher, and why it differs from the true one.

### Source 3: Kunstner, Balles, Hennig — *Limitations of the Empirical Fisher Approximation* (arXiv:1905.12558)
**URL:** https://arxiv.org/abs/1905.12558

- The empirical Fisher is only a sensible approximation when the per-sample scores vanish at the parameters where it is evaluated.
- Natural gradient with the empirical Fisher loses the reparameterization invariance that defines natural gradient.

### Source 4: Polyanskiy & Wu — *Information Theory: From Coding to Learning*, Ch. 29
**URL:** https://people.lids.mit.edu/yp/homepage/data/itbook-export.pdf

- Derives the Cramér–Rao bound from the Hammersley–Chapman–Robbins bound, defines `I(θ)`, proves additivity for iid samples, and works the location-family example where `I` is constant.
- Reminds you that the CRB is a theorem about unbiased estimators, not about estimators in general.

### Source 5: Amari & Nagaoka — *Methods of Information Geometry*
**URL:** https://doi.org/10.1090/mmono/191

- The Fisher–Rao metric as the unique invariant metric (Chentsov), α-connections, and the duality between exponential and mixture families.

### Source 6: Kirkpatrick et al. — *Overcoming Catastrophic Forgetting in Neural Networks* (PNAS 2017, arXiv:1612.00796)
**URL:** https://arxiv.org/abs/1612.00796

- Equation (3): the EWC penalty. The paper states the three properties it relies on: Fisher = second derivative near a minimum, computable from first derivatives, PSD.
- Uses a diagonal Fisher (a Laplace Gaussian posterior) because the full one is intractable.

### Source 7: Martens & Grosse — *Optimizing Neural Networks with Kronecker-factored Approximate Curvature* (ICML 2015, arXiv:1503.05671)
**URL:** https://arxiv.org/abs/1503.05671

- Approximates each layer block of the Fisher as `A ⊗ G`; the inverse is `A⁻¹ ⊗ G⁻¹`.
- Only several times more expensive than SGD per step, and much faster in wall-clock when it converges.

### Source 8: Fisher's originals and the classical statistics
- Fisher 1922, *On the mathematical foundations of theoretical statistics*, Phil. Trans. R. Soc. A, DOI [10.1098/rsta.1922.0009](https://doi.org/10.1098/rsta.1922.0009).
- Fisher 1925, *Theory of statistical estimation*, Proc. Cambridge Philos. Soc., DOI [10.1017/S0305004100009580](https://doi.org/10.1017/S0305004100009580).
- Rao 1945, *Information and accuracy attainable in the estimation of statistical parameters* (reprint DOI [10.1007/978-1-4612-0919-5_16](https://doi.org/10.1007/978-1-4612-0919-5_16)).
- Cramér 1946, *Mathematical Methods of Statistics*.
- Jeffreys 1946, *An invariant form for the prior probability in estimation problems*, DOI [10.1098/rspa.1946.0056](https://doi.org/10.1098/rspa.1946.0056).
- Kullback & Leibler 1951, DOI [10.1214/aoms/1177729694](https://doi.org/10.1214/aoms/1177729694).
- Chapman & Robbins 1951, DOI [10.1214/aoms/1177729548](https://doi.org/10.1214/aoms/1177729548).
- Barankin 1949, DOI [10.1214/aoms/1177729943](https://doi.org/10.1214/aoms/1177729943).
- Efron & Hinkley 1978, *Assessing the accuracy of the MLE: observed versus expected Fisher information*, Biometrika, DOI [10.1093/biomet/65.3.457](https://doi.org/10.1093/biomet/65.3.457).
- Amari 1998, *Natural gradient works efficiently in learning*, Neural Computation, DOI [10.1162/089976698300017746](https://doi.org/10.1162/089976698300017746).
- Gassiat & Stoltz 2024, *The van Trees inequality in the spirit of Hájek and Le Cam*, arXiv:2402.06431.
- Nielsen 2013, *On the Cramér–Rao bound and quantum information*, arXiv:1301.3578.

### Goldmines (Wikipedia, read for orientation only)
[Fisher information](https://en.wikipedia.org/wiki/Fisher_information),
[Score (statistics)](https://en.wikipedia.org/wiki/Score_(statistics)),
[Observed information](https://en.wikipedia.org/wiki/Observed_information),
[Cramér–Rao bound](https://en.wikipedia.org/wiki/Cram%C3%A9r%E2%80%93Rao_bound),
[Efficiency (statistics)](https://en.wikipedia.org/wiki/Efficiency_(statistics)),
[Fisher information metric](https://en.wikipedia.org/wiki/Fisher_information_metric),
[Jeffreys prior](https://en.wikipedia.org/wiki/Jeffreys_prior),
[Natural gradient](https://en.wikipedia.org/wiki/Natural_gradient),
[Hodges' estimator](https://en.wikipedia.org/wiki/Hodges%27_estimator).

## Points

- **One object, three formulas.** `E[ssᵀ] = −E[∇²ℓ] = ∇² KL`. The first defines, the second computes, the third explains the geometry.
- **Additivity is the whole `n` story.** `I_n = nI`, so the bound shrinks as `1/n` and the MLE's variance does too.
- **It is a tensor, not a scalar.** Reparameterize and the number changes (`4` vs `0.25` for a Bernoulli), but `F⁻¹` transforms consistently and the CRB statement is invariant.
- **The CRB needs unbiasedness and regularity.** A biased estimator can beat it in MSE, and `Uniform(0,θ)` beats it outright because the support moves.
- **Efficiency = distance to the bound.** `e = (1/I)/Var`. The mean of a Normal is exactly efficient; the median is at `2/π`.
- **MLE is asymptotically efficient, but only in the regular, well-specified case.** Misspecified models give the sandwich, and superefficiency lives on a measure-zero set.
- **In ML, Fisher is a preconditioner, a regularizer and an objective.** Natural gradient, K-FAC, EWC, score matching and NPG all use it; the empirical Fisher is the usual trap.
