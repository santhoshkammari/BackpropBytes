# 148 — Generalized Linear Models

**Part:** 04 Classical Machine Learning
**Section:** Linear, Probabilistic, Neighbor & Kernel Models
**Status:** done
**Started:** 2026-12-21
**Method:** syllabus map → deep reads (Wikipedia, statsmodels, R docs) → worked numbers → diagrams

## What we are looking at

A generalized linear model (GLM) is one idea wearing many costumes: keep the linear
predictor `η = Xβ` from linear regression, but let the response come from any
exponential-family distribution and connect its mean to `η` through a link function.
That single change turns least squares into logistic regression, Poisson regression for
counts, Gamma regression for skewed positive outcomes, and the rest of the family.
This note follows the 12 syllabus subtopics: why linear regression is not enough, the
exponential family, the three GLM components, canonical links, linear regression as a
GLM, Bernoulli/logistic, Poisson with offsets and overdispersion, Gamma, deviance,
the statsmodels formula API, the unification viewpoint, and diagnostics/limits.

The whole framework is from Nelder and Wedderburn, "Generalized Linear Models",
*Journal of the Royal Statistical Society A* 135(3):370–384, 1972
(doi:10.2307/2344614).

## The bigger picture: beyond linear regression

Ordinary least squares assumes

- `y = Xβ + ε` with `ε ~ N(0, σ²I)`,
- constant variance,
- `y` can be any real number.

Real targets break those assumptions:

| Target | Example | What breaks in OLS |
|---|---|---|
| Binary 0/1 | churn, fraud, click | fitted values leave [0, 1]; variance is `p(1−p)`, not constant |
| Counts | claims per year, complaints per day | negative predictions; variance grows with the mean |
| Positive skewed | insurance claim size, income, wait times | errors are multiplicative, variance grows with `μ²` |
| Proportions | success rate out of `m` trials | bounded mean, variance depends on `m` |

The GLM answer is not to abandon the linear predictor but to (1) choose a distribution
that matches the data's range and variance, and (2) model a transformed mean,
`g(μ) = Xβ`, so the linear part lives on an unrestricted scale. The book's chapter 5
(`content/book/ch05/01-linear-models.md`) draws the same map: linear regression,
logistic regression and Poisson regression are three rows of one table, fit by the
same engine.

## Exponential family distributions

A distribution belongs to the exponential family when its density can be written

```
f(y | θ) = h(y) · exp( θ·T(y) − A(θ) )
```

- `θ` — the **natural parameter** (a single number for the one-parameter cases here),
- `T(y)` — the **sufficient statistic** (usually `y` itself),
- `A(θ)` — the **log-partition function** (also called the cumulant function `b(θ)`).

`A(θ)` is a normalizer, and that is all it needs to be: the derivatives of the
log-partition give the moments of the sufficient statistic.

```
μ = E[T(y)] = A′(θ)
Var[T(y)] = A″(θ)
```

Intuition: differentiate `log ∫ h(y) e^{θT(y)} dy = A(θ)` once and the `T(y)` factor
falls out; differentiate twice and `T(y)²` appears, giving the variance.

For GLMs we use the **exponential dispersion family** (EDM), which adds a scale
parameter `φ`:

```
f(y | θ, φ) = exp( (y·θ − b(θ)) / φ + c(y, φ) )
μ = b′(θ),  Var(y) = φ · b″(θ) = φ · V(μ)
```

`V(μ)` is the **variance function**: it says how the variance grows with the mean.
`φ` is the dispersion (for the Gaussian, `φ = σ²`; for the Gamma, `φ = 1/shape`; for
the Poisson and Bernoulli it is fixed at 1).

<figure class="dg">
<svg viewBox="0 0 480 196" role="img" aria-label="The natural parameter theta feeds the cumulant function b. Its first derivative is the mean mu, its second derivative is the variance phi times V of mu.">
<defs><marker id="r148a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="24">Moments fall out of b(θ)</text>
<rect class="bxa" x="14" y="52" width="96" height="46" rx="5"/>
<text x="62" y="80" text-anchor="middle">θ</text>
<rect class="bx" x="138" y="52" width="120" height="46" rx="5"/>
<text x="198" y="72" text-anchor="middle">b(θ)</text>
<text class="s m" x="198" y="88" text-anchor="middle">log-partition</text>
<rect class="bxo" x="288" y="30" width="160" height="46" rx="5"/>
<text x="368" y="50" text-anchor="middle">μ = b′(θ)</text>
<text class="s m" x="368" y="66" text-anchor="middle">mean</text>
<rect class="bxo" x="288" y="108" width="160" height="46" rx="5"/>
<text x="368" y="128" text-anchor="middle">Var = φ·b″(θ)</text>
<text class="s m" x="368" y="144" text-anchor="middle">= φ·V(μ)</text>
<path class="ln" d="M110,75 H136" marker-end="url(#r148a)"/>
<path class="ln" d="M258,66 C272,66 270,53 286,53" marker-end="url(#r148a)"/>
<path class="ln" d="M258,84 C272,84 270,131 286,131" marker-end="url(#r148a)"/>
<text class="s m" x="240" y="180" text-anchor="middle">differentiate b once for the mean, twice for the variance</text>
</svg>
<figcaption>θ enters through the cumulant b; one derivative gives the mean, two give the variance.</figcaption>
</figure>

Examples of families in this form:

| Distribution | `θ` | `b(θ)` | `μ = b′(θ)` | `V(μ)` |
|---|---|---|---|---|
| Gaussian `N(μ, σ²)` | `μ` | `θ²/2` | `θ` | `1` |
| Bernoulli `Bern(π)` | `log(π/(1−π))` | `log(1 + e^θ)` | `e^θ/(1+e^θ) = π` | `π(1−π)` |
| Poisson `Pois(λ)` | `log λ` | `e^θ` | `e^θ = λ` | `λ` |
| Gamma (shape `k`) | `−1/μ` | `−log(−θ)` | `−1/θ = μ` | `μ²` |

The table is the point: every GLM is one choice from the right-hand columns.

## GLM components and structure

A GLM is three components:

1. **Random component** — the response `y_i` are independent draws from an
   exponential-family distribution with mean `μ_i`.
2. **Systematic component** — the linear predictor `η = Xβ` (features times
   coefficients, plus an intercept column of ones).
3. **Link function** — a monotone, differentiable `g` with

```
g(μ) = η        μ = g⁻¹(η)
```

<figure class="dg">
<svg viewBox="0 0 480 170" role="img" aria-label="Three GLM components in a row: the random component says y comes from an exponential family with mean mu, the link maps mu to eta, and the systematic component builds eta from X and beta.">
<defs><marker id="r148b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="24">Three components, one model</text>
<rect class="bxa" x="14" y="42" width="146" height="54" rx="5"/>
<text x="87" y="63" text-anchor="middle">Random</text>
<text class="s m" x="87" y="81" text-anchor="middle">y ~ exponential family</text>
<rect class="bxa" x="174" y="42" width="132" height="54" rx="5"/>
<text x="240" y="63" text-anchor="middle">Link</text>
<text class="s m" x="240" y="81" text-anchor="middle">g(μ) = η</text>
<rect class="bxa" x="320" y="42" width="146" height="54" rx="5"/>
<text x="393" y="63" text-anchor="middle">Systematic</text>
<text class="s m" x="393" y="81" text-anchor="middle">η = Xβ</text>
<path class="ln" d="M160,69 H172" marker-end="url(#r148b)"/>
<path class="ln" d="M306,69 H318" marker-end="url(#r148b)"/>
<text class="s m" x="240" y="124" text-anchor="middle">the link is invertible: μ = g⁻¹(η)</text>
<text class="s m" x="240" y="144" text-anchor="middle">fit by maximum likelihood, usually with IRLS</text>
</svg>
<figcaption>The random component says what y looks like, the link ties its mean to the linear predictor, and the systematic component builds that predictor from X and β.</figcaption>
</figure>

### Canonical links

Every exponential family has a link that falls out of its own math: the one that sets
`η = θ`, i.e. `g(μ) = θ(μ)`. It is called the **canonical link** (or natural link).

| Family | `V(μ)` | Canonical link `g(μ)` | `μ` range |
|---|---|---|---|
| Gaussian | `1` | identity: `μ` | any real |
| Binomial/Bernoulli | `μ(1−μ)` | logit: `log(μ/(1−μ))` | `[0, 1]` |
| Poisson | `μ` | log: `log μ` | `(0, ∞)` |
| Gamma | `μ²` | inverse: `1/μ` | `(0, ∞)` |
| Inverse Gaussian | `μ³` | `1/μ²` | `(0, ∞)` |

Why care about canonical links?

- The score equation simplifies to `Xᵀ(y − μ) = 0` — the same "residuals orthogonal
  to the columns" condition as OLS.
- The observed and expected information agree, so Newton's method and Fisher scoring
  coincide, and IRLS converges quadratically near the optimum.
- `Xᵀy = Xᵀμ̂` at the MLE means the fitted totals match the observed totals for each
  column (including the intercept: `Σy_i = Σμ̂_i`).

But canonical is not mandatory. Probit and complementary log-log for binary data,
and log for Gamma, are common non-canonical choices that can fit better when the
data-generating process suggests them. The cost is a slightly messier optimization,
not a different framework.

## Fitting: maximum likelihood and IRLS

For GLMs the coefficients are the maximum-likelihood estimate:

```
ℓ(β) = Σ_i [ (y_i·θ_i − b(θ_i))/φ + c(y_i, φ) ]
∂ℓ/∂β = Xᵀ (y − μ) / (φ·V(μ)·g′(μ))
```

There is no closed form for the non-Gaussian cases, so we iterate. **Iteratively
reweighted least squares (IRLS)**, also called Fisher scoring, is Newton's method
with the expected information. At iteration `t`:

```
η  = Xβ_t
μ  = g⁻¹(η)
z  = η + (y − μ)·g′(μ)          working response
W  = diag( 1 / (φ·V(μ_i)·g′(μ_i)²) )
β_{t+1} = (XᵀWX)⁻¹ XᵀW z
```

The line `β_{t+1} = (XᵀWX)⁻¹XᵀWz` is literally a weighted least-squares solve, so each
GLM iteration is an OLS problem with updated weights. For a canonical link,
`g′(μ) = 1/V(μ)`, so `W = V(μ)/φ` and `z = η + (y − μ)/V(μ)`.

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="IRLS loop: start from beta zero, compute eta, then mu, then weights W and working response z, then solve a weighted least squares problem for a new beta; repeat until beta stops moving.">
<defs><marker id="r148c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="170" y="12" width="140" height="34" rx="5"/>
<text x="240" y="34" text-anchor="middle">start β₀</text>
<rect class="bx" x="170" y="70" width="140" height="34" rx="5"/>
<text x="240" y="92" text-anchor="middle">η = Xβ</text>
<rect class="bx" x="170" y="128" width="140" height="34" rx="5"/>
<text x="240" y="150" text-anchor="middle">μ = g⁻¹(η)</text>
<rect class="bx" x="170" y="186" width="140" height="34" rx="5"/>
<text x="240" y="208" text-anchor="middle">W, z from μ</text>
<rect class="bxo" x="150" y="244" width="180" height="34" rx="5"/>
<text x="240" y="266" text-anchor="middle">β ← (XᵀWX)⁻¹XᵀWz</text>
<path class="ln" d="M240,46 V68" marker-end="url(#r148c)"/>
<path class="ln" d="M240,104 V126" marker-end="url(#r148c)"/>
<path class="ln" d="M240,162 V184" marker-end="url(#r148c)"/>
<path class="ln" d="M240,220 V242" marker-end="url(#r148c)"/>
<path class="la" d="M150,261 H60 V87 H168" marker-end="url(#r148c)"/>
<text class="s m" x="88" y="180" text-anchor="middle">repeat</text>
<text class="s m" x="88" y="198" text-anchor="middle">until it stops</text>
<text class="s m" x="330" y="180" text-anchor="middle">stop when</text>
<text class="s m" x="330" y="198" text-anchor="middle">|Δβ| is small</text>
</svg>
<figcaption>IRLS: each pass turns the GLM into a weighted least-squares problem, then the weights and working response are updated from the new fit.</figcaption>
</figure>

**Dispersion.** For Gaussian and Gamma models `φ` is unknown and is estimated from
the fit, usually

```
φ̂ = Pearson χ² / (n − p) = Σ (y_i − μ̂_i)² / V(μ̂_i) / (n − p)
```

or the deviance divided by `n − p`. For Bernoulli and Poisson, `φ = 1`. Crucially,
`φ` scales the standard errors (`Cov(β̂) = φ̂·(XᵀWX)⁻¹`) but does not change `β̂`.

## Linear regression as a GLM

Take the Gaussian family with the identity link:

- `y ~ N(μ, σ²)`, `V(μ) = 1`, `φ = σ²`,
- `g(μ) = μ`, so `η = μ`,
- `W = diag(1/σ²) = I/σ²`, `z = η + (y − μ) = y`.

The IRLS update becomes

```
β = (XᵀX)⁻¹Xᵀy
```

in a single iteration: OLS is the maximum-likelihood GLM for a Gaussian response.
The only wrinkle is the variance estimate: the MLE is `σ̂² = RSS/n`, while OLS reports
the unbiased `s² = RSS/(n − p)`.

This is not a curiosity. It means every diagnostic and every piece of intuition about
linear regression carries into the GLM family, and every GLM reduces to weighted OLS
at each iteration.

## Bernoulli and logistic GLM

For binary `y ∈ {0, 1}`:

- `μ = π = P(y = 1)`, `V(μ) = π(1 − π)`,
- canonical link: `logit`, `g(π) = log(π/(1−π))`, inverse `π = σ(η) = 1/(1 + e^{−η})`,
- log-likelihood: `Σ [y log π + (1−y) log(1−π)]` — exactly log-loss / cross-entropy.

IRLS specializes to

```
z = η + (y − π)/(π(1−π))
W = diag(π_i(1−π_i))
β ← (XᵀWX)⁻¹XᵀWz
```

which is the classic "weighted least squares with weights `p(1−p)`" algorithm.

**Reading coefficients.** On the logit scale, a one-unit increase in `x_j` adds `β_j` to
the log-odds, so

```
e^{β_j} = odds ratio
```

Example: `β_j = 0.693` → `e^{0.693} ≈ 2` → the odds of the event double per unit.

**Grouped binomial.** When `y_i` is "`k_i` successes out of `m_i` trials", the same
model applies with `μ_i = k_i/m_i` and weights `m_i`; `V(μ) = μ(1−μ)` for the
proportion. In statsmodels pass `endog` as `(successes, failures)` or as proportions
with `freq_weights`.

**A known failure mode: separation.** If a feature perfectly predicts the outcome,
the likelihood keeps increasing as the coefficient goes to infinity; the MLE does not
exist. Symptoms: huge coefficients, convergence warnings, probabilities pinned at 0/1.
Fixes: L2 regularization, Firth's penalized likelihood, or dropping the offending
feature.

## Poisson regression for counts

For `y ∈ {0, 1, 2, …}`:

- `y ~ Poisson(μ)`, `V(μ) = μ`,
- canonical link: `log`, so `η = log μ` and `μ = e^{η}`,
- log-likelihood: `Σ [y log μ − μ − log(y!)]`.

Coefficients are multiplicative on the mean:

```
e^{β_j} = rate ratio (incidence rate ratio, IRR)
```

`β_j = 0.2` → `e^{0.2} ≈ 1.22` → counts are 22% higher per unit of `x_j`.
The intercept is the log of the baseline mean.

The score is `Xᵀ(y − μ)`, and at the MLE `Xᵀy = Xᵀμ̂`: observed and fitted totals agree.
Predicted counts are means and need not be integers.

### Exposure and offset handling

Some counts come with different amounts of opportunity: 30 claims in 10 years is not
the same as 30 claims in 1 year. Model the rate `λ_i = μ_i / t_i`:

```
log λ_i = x_iᵀβ
log μ_i = log t_i + x_iᵀβ
```

`log t_i` is an **offset**: a predictor whose coefficient is fixed at 1, not estimated.
In code:

```python
smf.glm("claims ~ age + bmi + smoker + offset(log_exposure)", data=df,
        family=sm.families.Poisson()).fit()
# R: glm(claims ~ age + bmi + smoker + offset(log(exposure)),
#        family = poisson(link = "log"), data = df)
```

Without the offset, a dataset where exposure varies estimates a mean count per row,
not a rate, and the coefficient on exposure-related features absorbs the exposure
effect.

### Overdispersion in Poisson

The Poisson model assumes `Var(y) = μ`. Real counts are often noisier because of
unmodeled heterogeneity or clustering:

```
Pearson φ̂ = (1/(n − p)) Σ (y_i − μ̂_i)²/μ̂_i ≫ 1
```

Three common responses:

1. **Quasi-Poisson** (`family = quasipoisson` in R, or `fit(scale="X2")` in
   statsmodels): keep `β̂`, estimate `φ` from the Pearson χ², multiply standard
   errors by `√φ`. The coefficients are unchanged; only inference widens.
2. **Negative binomial**: a real likelihood with `Var = μ + μ²/k`. AIC comparisons
   become possible, and the extra parameter `k` captures the overdispersion. In
   statsmodels: `sm.families.NegativeBinomial(alpha=1/k)`.
3. **Weights / robust SEs**: cluster-robust standard errors when the cause is
   correlated observations.

Worked number: Pearson χ² = 420 with `n − p = 180` → `φ̂ = 2.33`, `√φ̂ ≈ 1.53`: the
Poisson standard errors were about 35% too small.

Also watch for **excess zeros** (zero-inflated Poisson or negative binomial) and for
underdispersion (`φ < 1`), which is rarer but appears in tightly clustered counting
processes.

## Gamma regression for skewed outcomes

For positive, right-skewed continuous `y` (claim size, cost, wait time):

- `y ~ Gamma(shape k, scale s)`, `μ = k·s`, `Var = k·s² = μ²/k`,
- `V(μ) = μ²`, `φ = 1/k`,
- canonical link: inverse `g(μ) = 1/μ`, but **log** is often preferred in practice
  because it guarantees `μ > 0` and gives multiplicative coefficients.

With the log link, `e^{β_j}` is the multiplicative change in the mean outcome per
unit of `x_j` — the same reading as Poisson, but for a continuous positive target.
With the inverse link, `μ = 1/η`, so a unit increase in `x` acts on the reciprocal of
the mean, which is less intuitive but is the canonical choice.

Worked number: mean claim `μ = 1000`, shape `k = 2` → `Var = μ²/k = 500,000`,
SD ≈ 707. The variance is not constant: at `μ = 2000` it is 2,000,000.

**Tweedie extension.** The family `V(μ) = μ^p` interpolates the whole table:
`p = 0` Gaussian, `p = 1` Poisson, `p = 2` Gamma, `p = 3` inverse Gaussian.
`1 < p < 2` gives the compound Poisson–Gamma, which models "zero or a positive
amount" in one distribution — a natural fit for total insurance claims.
`sm.families.Tweedie(var_power=1.5, link=Log())`.

## Deviance and model badness

The saturated model has one parameter per observation and fits the data perfectly;
its log-likelihood `ℓ_sat` is the best achievable. The **deviance** measures how far
a model is from that ceiling:

```
D = 2 ( ℓ_sat − ℓ_model ) = Σ d_i
d_i = 2 [ ℓ(y_i; y_i) − ℓ(y_i; μ_i) ]
```

With dispersion, the scaled deviance is `D/φ`. Unit deviances:

| Family | `d_i` |
|---|---|
| Gaussian | `(y − μ)²` |
| Poisson | `2 [ y log(y/μ) − (y − μ) ]` |
| Binomial | `2 [ y log(y/μ) + (m − y) log((m − y)/(m − μ)) ]` |
| Gamma | `2 [ −log(y/μ) + (y − μ)/μ ]` |

Worked number (Poisson): `y = 5`, `μ = 2` → `d = 2[5·log(2.5) − 3] ≈ 3.16`.

Why deviance instead of RSS:

- It is twice a log-likelihood ratio, so it has a χ² approximation for nested models:
  `ΔD = D₁ − D₂ ~ χ²_{p₂ − p₁}`. This gives the analysis-of-deviance table
  (`anova(fit1, fit2, test="Chisq")` in R, `res.compare_lr_test` in statsmodels).
- For Poisson and binomial (`φ = 1`) the approximation is asymptotically exact.
- `AIC = −2ℓ + 2k = D + 2k` (up to a constant when `φ` is known), so AIC compares
  non-nested models too.
- A pseudo-R²: `1 − D_model/D_null` (McFadden's version), where `D_null` is the
  intercept-only deviance.
- Deviance residuals `r_i = sign(y_i − μ_i)·√d_i` are the residual analogue for
  diagnostic plots.

<figure class="dg">
<svg viewBox="0 0 480 176" role="img" aria-label="A line of log-likelihood from the null model to the saturated model, with the fitted model in between. The residual deviance is from fitted to saturated; the null deviance is from null to saturated; the explained part is from null to fitted.">
<defs><marker id="r148d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="24">Deviance is distance from perfect fit</text>
<path class="ln" d="M40,96 H440"/>
<path class="gr" d="M70,84 V108"/>
<path class="gr" d="M230,84 V108"/>
<path class="gr" d="M410,84 V108"/>
<text class="s m" x="70" y="126" text-anchor="middle">null</text>
<text class="s m" x="230" y="126" text-anchor="middle">fitted</text>
<text class="s m" x="410" y="126" text-anchor="middle">saturated</text>
<path class="la" d="M232,52 H408" marker-end="url(#r148d)"/>
<text class="s" x="320" y="44" text-anchor="middle">D = 2(ℓ_sat − ℓ_model)</text>
<path class="lo" d="M72,68 H228" marker-end="url(#r148d)"/>
<text class="s" x="150" y="60" text-anchor="middle">explained</text>
<text class="s m" x="240" y="154" text-anchor="middle">pseudo-R² = 1 − D_model / D_null</text>
</svg>
<figcaption>The null model sits far from the saturated ceiling; the fitted model's deviance is what remains unexplained.</figcaption>
</figure>

## Statsmodels formula API

`statsmodels` exposes both a matrix API and an R-style formula API. Formula is
usually faster to read and handles offsets, interactions and categorical variables:

```python
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

df["log_exposure"] = np.log(df["exposure"])
fit = smf.glm(
    "claims ~ age + bmi + C(smoker) + offset(log_exposure)",
    data=df,
    family=sm.families.Poisson(),
).fit()

fit.summary()
fit.params, fit.conf_int(), fit.deviance, fit.aic
```

The same model without the formula sugar:

```python
X = sm.add_constant(df[["age", "bmi"]])
sm.GLM(df["claims"], X, family=sm.families.Poisson(),
       offset=df["log_exposure"]).fit()
```

Useful pieces:

- Families: `sm.families.Gaussian()`, `Binomial()`, `Poisson()`, `Gamma()`,
  `InverseGaussian()`, `NegativeBinomial(alpha=...)`, `Tweedie(var_power=...)`.
- Default links are canonical (`Poisson` → `Log`, `Binomial` → `Logit`,
  `Gaussian` → `Identity`, `Gamma` → `InversePower`); override with
  `family=sm.families.Poisson(link=sm.families.links.Identity())`.
- `fit(scale="X2")` estimates the dispersion from the Pearson χ² (quasi-likelihood
  standard errors).
- Results: `params`, `bse`, `pvalues`, `conf_int()`, `fittedvalues`, `resid_deviance`,
  `resid_pearson`, `llf`, `deviance`, `pearson_chi2`, `df_resid`, `aic`,
  `compare_lr_test(other)`.

R's equivalent:

```r
fit <- glm(claims ~ age + bmi + smoker + offset(log(exposure)),
           family = poisson(link = "log"), data = df)
summary(fit)          # coefficients, SEs, deviance, AIC
anova(fit, test = "Chisq")
predict(fit, type = "response")
```

## GLM unification perspective

Everything above is one framework with three knobs:

| Model | Random component | Link |
|---|---|---|
| Linear regression | Gaussian | identity |
| Logistic regression | Bernoulli/Binomial | logit |
| Poisson regression | Poisson | log |
| Gamma regression | Gamma | inverse or log |
| Probit regression | Bernoulli | probit |
| Multinomial logit | Categorical | softmax (an extension) |

Once a new model appears, the question becomes: what is `y`'s distribution and
range, and what is a natural scale for its mean? Not "which unrelated algorithm do I
learn next?". The same IRLS engine, the same deviance, the same diagnostics apply.

Extensions that build on the GLM idea:

- **GAM** (generalized additive models): `η = Σ f_j(x_j)` with smooth `f_j`, fit by
  penalized likelihood.
- **GLMM**: add random effects, `η = Xβ + Zu`.
- **GEE**: marginal models with correlated observations, quasi-likelihood.
- **Regularized GLM**: `ℓ(β) − λ‖β‖₁` (lasso logistic regression, etc.).
- **Neural networks**: a softmax output layer with cross-entropy is a multinomial
  GLM head; the difference is that the features are learned instead of fixed.

## Diagnostics and limitations

GLM diagnostics work on residuals that account for the variance function:

- **Pearson residual**: `(y − μ)/√V(μ)`.
- **Deviance residual**: `sign(y − μ)·√d_i` (better behaved, used in R's default plots).
- **Working residual**: `(y − μ)·g′(μ)` (the one IRLS uses).
- **Leverage / hat matrix**: `H = W^{1/2}X(XᵀWX)⁻¹XᵀW^{1/2}`.
- **Cook's distance**: influence of each point on the coefficients.

Checks to run:

1. **Residuals vs fitted** — curvature means the link or the functional form is
   wrong; a funnel means the variance function is wrong.
2. **QQ / half-normal plot** (with simulated envelopes for non-Gaussian families) —
   checks the distributional assumption.
3. **Scale-location** — checks constant variance on the right scale.
4. **Residuals vs leverage / Cook's distance** — finds influential points.
5. **Pearson χ²/df** — overdispersion or underdispersion.
6. **Link test** (`η²` added as a predictor) — tests link misspecification.
7. **Zero counts** — proportion of zeros vs the model's prediction.

Limitations and when to reach for something else:

- The distribution must be specified; the mean–variance relation is assumed, not
  learned. If it is clearly wrong, use quasi-likelihood, a different family, or a
  more flexible model.
- GLMs model the mean only; they say nothing about quantiles or tail risk. Use
  quantile regression for that.
- Observations are assumed independent. Repeated measures, clustering, spatial or
  time correlation need GEE, mixed models, or robust/cluster standard errors.
- Separation in logistic regression means no finite MLE.
- Overdispersion in Poisson is the rule rather than the exception in messy data.
- Interactions and nonlinearities must be written by hand (or learned by a GAM /
  tree model).
- `φ` estimates and Wald tests are approximate in small samples; prefer likelihood
  ratio tests there.
- Predictions are on the mean scale: `μ̂ = g⁻¹(Xβ̂)`, and uncertainty should be
  computed on the link scale then transformed.

## Sources

- Wikipedia: Generalized linear model — https://en.wikipedia.org/wiki/Generalized_linear_model
- Wikipedia: Exponential family — https://en.wikipedia.org/wiki/Exponential_family
- Wikipedia: Exponential dispersion model — https://en.wikipedia.org/wiki/Exponential_dispersion_model
- Wikipedia: Variance function — https://en.wikipedia.org/wiki/Variance_function
- Wikipedia: Link function — https://en.wikipedia.org/wiki/Link_function
- Wikipedia: Logistic regression — https://en.wikipedia.org/wiki/Logistic_regression
- Wikipedia: Poisson regression — https://en.wikipedia.org/wiki/Poisson_regression
- Wikipedia: Iteratively reweighted least squares — https://en.wikipedia.org/wiki/Iteratively_reweighted_least_squares
- Wikipedia: Deviance (statistics) — https://en.wikipedia.org/wiki/Deviance_(statistics)
- Wikipedia: Quasi-likelihood — https://en.wikipedia.org/wiki/Quasi-likelihood
- Wikipedia: Overdispersion — https://en.wikipedia.org/wiki/Overdispersion
- statsmodels GLM docs — https://www.statsmodels.org/stable/glm.html
- statsmodels formula example — https://www.statsmodels.org/stable/examples/notebooks/generated/glm_formula.html
- R `glm` documentation — https://stat.ethz.ch/R-manual/R-devel/library/stats/html/glm.html
- R `family` documentation — https://stat.ethz.ch/R-manual/R-devel/library/stats/html/family.html
- Nelder & Wedderburn (1972), JRSS A 135(3):370–384 — https://doi.org/10.2307/2344614

## Takeaways

- A GLM = exponential-family response + linear predictor + link. Everything else
  (IRLS, deviance, diagnostics) follows.
- `μ = b′(θ)` and `Var = φ·V(μ)`: the family's cumulant function generates both the
  mean and the variance function.
- The canonical link makes the score `Xᵀ(y − μ) = 0` and IRLS equal to Newton's
  method.
- Linear, logistic and Poisson regression are one engine with different families and
  links.
- Dispersion `φ` changes standard errors, not coefficients.
- Deviance is the GLM replacement for RSS: `D = 2(ℓ_sat − ℓ_model)`, χ² for nested
  models, AIC for non-nested.
- Poisson needs an offset for exposure and a fix (quasi, negative binomial) when
  overdispersed.
- Gamma handles positive skewed targets with `V(μ) = μ²`; Tweedie interpolates
  Poisson and Gamma.
- Diagnostics are residuals on the right variance scale, plus an overdispersion
  check.
- If the mean-only, independence or distribution assumptions fail, move to
  quasi-likelihood, GEE/GLMM, GAM, or quantile regression.
