# 114 — Generalized linear models

**Part:** 03 Mathematical Foundations · **Section:** Regression, Causality & Time Series
**Status:** done

A linear model says `Y = Xβ + ε`, with `ε ~ N(0, σ²)`: the mean can be any real number and the variance is the same everywhere. Real responses are not like that. A probability lives in `(0, 1)`, a count is `0, 1, 2, …` and its variance usually grows with its mean, and a rate is a count divided by exposure. A **generalized linear model** (GLM) keeps the linear predictor `η = Xβ` but lets it predict a *transformed* mean, and lets the variance follow the mean.

Nelder and Wedderburn (1972) unified linear, logistic and Poisson regression under three components:

1. **Random component:** `Y` comes from an exponential family (normal, binomial, Poisson, gamma, inverse Gaussian, negative binomial with fixed shape), with mean `μ` and variance `φ V(μ)`.
2. **Systematic component:** `η = Xβ`, the linear predictor.
3. **Link function:** a monotone `g` with `g(μ) = η`, so `μ = g⁻¹(Xβ)`.

Everything below is a consequence of those three lines: the likelihood, the fitting algorithm, the standard errors, the deviance and the model-selection criteria.

## 1. Exponential family and link functions

### 1.1 The exponential dispersion family

For a scalar response, write the density (or mass function) as

```
f(y; θ, φ) = exp{ (y·θ − b(θ)) / a(φ) + c(y, φ) }
```

`θ` is the **natural** (canonical) parameter, `φ` the **dispersion**, and `a(φ) = φ/w` with `w` a known weight (for example the number of binomial trials). `b(θ)` is the log-partition function: it is fixed by the requirement that the density integrates to 1.

Differentiate `∫ f dy = 1` once and twice with respect to `θ`:

```
E[Y] = b′(θ) = μ
Var[Y] = a(φ)·b″(θ) = φ·V(μ)
```

So the mean is the first derivative and the variance is the second derivative times the dispersion. `V(μ) = b″(θ(μ))` is the **variance function**, and it is the only thing the fitting algorithm needs to know about the distribution.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A density in exponential-family form. Differentiating once gives the mean, the first derivative of b of theta; differentiating twice gives the variance, a of phi times the second derivative of b of theta.">
<text class="h" x="20" y="22">The family gives the mean and the variance</text>
<rect class="bxa" x="20" y="34" width="440" height="38" rx="6"/>
<text class="s mono" x="240" y="58" text-anchor="middle">f(y; θ, φ) = exp{ (yθ − b(θ))/a(φ) + c(y, φ) }</text>
<path class="ln" d="M240,72 V86 H125 V96" marker-end="url(#r1a)"/>
<path class="ln" d="M240,72 V86 H355 V96" marker-end="url(#r1a)"/>
<rect class="bx" x="20" y="96" width="210" height="48" rx="6"/>
<text class="mono" x="125" y="117" text-anchor="middle">μ = E[Y] = b′(θ)</text>
<text class="s m" x="125" y="135" text-anchor="middle">mean</text>
<rect class="bx" x="250" y="96" width="210" height="48" rx="6"/>
<text class="mono" x="355" y="117" text-anchor="middle">Var[Y] = a(φ)·b″(θ)</text>
<text class="s m" x="355" y="135" text-anchor="middle">variance</text>
<text class="s" x="20" y="175">V(μ) = b″(θ) is the variance function: Bernoulli → μ(1−μ), Poisson → μ, Gamma → μ².</text>
<text class="s" x="20" y="200">The canonical link is η = θ: logit for Bernoulli, log for Poisson, identity for Normal.</text>
<text class="s m" x="20" y="225">Bernoulli: b(θ) = log(1 + eᶿ) → μ = 1/(1 + e⁻ᶿ), V(μ) = μ(1−μ).</text>
<defs><marker id="r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>One exponential-family formula; its first two derivatives give everything a GLM needs: the mean and the variance function.</figcaption>
</figure>

Worked examples:

- **Bernoulli.** `f(y; p) = pʸ(1−p)¹⁻ʸ = exp{ y·log(p/(1−p)) + log(1−p) }`. So `θ = logit p`, `b(θ) = log(1 + eθ)`, `μ = b′(θ) = 1/(1 + e⁻θ) = p`, and `V(μ) = b″(θ) = p(1−p)`. The canonical link is the logit.
- **Poisson.** `f(y; μ) = μʸe⁻μ/y! = exp{ y·log μ − μ − log y! }`. So `θ = log μ`, `b(θ) = eθ`, `μ = eθ`, `V(μ) = μ`, and `φ = 1`. The canonical link is the log.
- **Normal.** `θ = μ`, `b(θ) = θ²/2`, `a(φ) = σ²`, `V(μ) = 1`. The canonical link is the identity.
- **Gamma.** `θ = −1/μ`, `b(θ) = −log(−θ)`, `V(μ) = μ²`, canonical link `1/μ`.

The usual cast of families and links:

| Family | Mean μ | Variance V(μ) | Canonical link | Typical use |
|---|---|---|---|---|
| Normal | μ | 1 | identity | continuous, constant variance |
| Bernoulli / Binomial | p | p(1−p) | logit | binary / proportions |
| Poisson | μ | μ | log | counts, rates |
| Negative binomial | μ | μ + μ²/θ | log | overdispersed counts |
| Gamma | μ | μ² | inverse | positive continuous, scale |
| Inverse Gaussian | μ | μ³ | 1/μ² | positive, skewed |

### 1.2 Link functions

The link is a modelling choice, not part of the distribution. It must be monotone and differentiable and must map the mean's range into the real line, because `Xβ` can be any real number:

- `logit p = log(p/(1−p))` maps `(0, 1)` to `ℝ`. It is the canonical binomial link.
- `log μ` maps `(0, ∞)` to `ℝ`. It is the canonical count link.
- `identity` maps `ℝ` to `ℝ`. It is canonical for the normal mean.

The **canonical** link has a practical payoff: `θ = η`, so `Xᵀy` is sufficient for `β` and Fisher scoring equals Newton–Raphson (the observed and expected information coincide; McCullagh & Nelder 1989, §2.4–2.5). Non-canonical links are still perfectly valid models:

- **probit:** `Φ⁻¹(p)`; same shape as logit, slightly different tails. Common in econometrics and with latent Gaussian stories.
- **complementary log-log:** `log(−log(1−p))`; arises when the binary outcome is "any event happened" under a Poisson process with rate `exp(Xβ)`. Asymmetric.
- **identity for binary data:** the *linear probability model*. Easy to interpret, but it can predict `p < 0` or `p > 1`.
- **log for counts:** always positive means; with an offset it is the rate model.

The **offset** is a known term with coefficient fixed at 1: `η = Xβ + o`. It is the link-scale version of "divide by exposure" (`log t` for counts) and is treated in §6.

### 1.3 Why the exponential family, and what the dispersion does

Membership in the family buys three things: sufficient statistics of fixed dimension, moments from derivatives of `b`, and a likelihood whose score equations under the canonical link are just `Xᵀ(y − μ) = 0`. It also makes the **IRLS** algorithm exact Newton for canonical links.

The dispersion `φ` is part of the answer:

- **Known, φ = 1:** Bernoulli, binomial, Poisson. The variance is fully determined by the mean.
- **Estimated:** normal (`σ²`), gamma (shape), inverse Gaussian, quasi-Poisson and quasi-binomial (`φ̂` from Pearson's statistic), and negative binomial (its shape `θ` is estimated too).

Ignoring `φ` is harmless for the coefficients but not for the standard errors: multiplying `φ̂` by `(XᵀWX)⁻¹` widens them by `√φ̂`. That is exactly what "quasi-likelihood" does.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Three rows show a mean space on the left, an arrow labelled with the link, and the real line on the right. Normal: identity. Bernoulli: logit from the interval zero to one. Poisson: log from positive numbers. Below each is the inverse link.">
<text class="h" x="20" y="22">A link maps the mean to the whole real line</text>
<text class="s m" x="20" y="53">Normal</text>
<rect class="bx" x="95" y="36" width="120" height="34" rx="5"/>
<text class="mono" x="155" y="57" text-anchor="middle">μ ∈ ℝ</text>
<path class="ln" d="M215,53 H275" marker-end="url(#r2a)"/>
<text class="s mono" x="245" y="45" text-anchor="middle">identity</text>
<rect class="bxa" x="285" y="36" width="175" height="34" rx="5"/>
<text class="mono" x="372" y="57" text-anchor="middle">η = μ ∈ ℝ</text>
<text class="s m" x="95" y="88">g⁻¹(η) = η</text>
<text class="s m" x="20" y="133">Bernoulli</text>
<rect class="bx" x="95" y="116" width="120" height="34" rx="5"/>
<text class="mono" x="155" y="137" text-anchor="middle">μ ∈ (0, 1)</text>
<path class="ln" d="M215,133 H275" marker-end="url(#r2a)"/>
<text class="s mono" x="245" y="125" text-anchor="middle">logit</text>
<rect class="bxa" x="285" y="116" width="175" height="34" rx="5"/>
<text class="mono" x="372" y="137" text-anchor="middle">η = logit(μ) ∈ ℝ</text>
<text class="s m" x="95" y="168">p = 1/(1 + e⁻η)</text>
<text class="s m" x="20" y="213">Poisson</text>
<rect class="bx" x="95" y="196" width="120" height="34" rx="5"/>
<text class="mono" x="155" y="217" text-anchor="middle">μ &gt; 0</text>
<path class="ln" d="M215,213 H275" marker-end="url(#r2a)"/>
<text class="s mono" x="245" y="205" text-anchor="middle">log</text>
<rect class="bxa" x="285" y="196" width="175" height="34" rx="5"/>
<text class="mono" x="372" y="217" text-anchor="middle">η = log μ ∈ ℝ</text>
<text class="s m" x="95" y="248">μ = eη</text>
<path class="gr" d="M20,270 H460"/>
<text class="s m" x="20" y="292">The link stretches a bounded or positive mean over the whole line;</text>
<text class="s m" x="20" y="306">the canonical link is the one the family itself provides.</text>
<defs><marker id="r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>The same linear predictor can serve any response once a link puts the mean on the real line.</figcaption>
</figure>

## 2. Fitting: maximum likelihood and IRLS

The log-likelihood is `ℓ(β) = Σ [(yᵢθᵢ − b(θᵢ))/aᵢ(φ) + c(yᵢ, φ)]`. The chain rule gives the score

```
U(β) = ∂ℓ/∂β = Xᵀ diag(dμ/dη)·(y − μ) / (φV(μ)) = Xᵀ W (dη/dμ)(y − μ) / φ
```

with `W = diag[(dμ/dη)² / V(μ)]`. The expected information is

```
I(β) = Xᵀ W X / φ
```

The MLE solves `U(β) = 0`. There is generally no closed form, so we iterate. Newton–Raphson uses the observed information `J = −∂²ℓ/∂β∂βᵀ`; Fisher scoring uses its expectation `I`. For a canonical link `J = I`.

Both are the same weighted least squares in disguise. At the current `β`, form

```
working response  z = η + (y − μ)·(dη/dμ)
working weights   W = diag[(dμ/dη)² / V(μ)]
```

then solve `(XᵀWX) β⁺ = XᵀWz`, i.e. `β⁺ = (XᵀWX)⁻¹XᵀWz`. Repeat until the deviance stops changing. This is **iteratively reweighted least squares (IRLS)**.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A loop of four steps: start with beta, compute eta and mu, compute weights W and working response z, solve the weighted least squares for a new beta, and repeat until the deviance stops moving.">
<text class="h" x="20" y="22">IRLS: each loop is one weighted least squares fit</text>
<rect class="bxa" x="140" y="40" width="200" height="44" rx="6"/>
<text class="mono" x="240" y="67" text-anchor="middle">β (start: 0 or OLS)</text>
<rect class="bx" x="330" y="120" width="130" height="76" rx="6"/>
<text class="mono" x="395" y="151" text-anchor="middle">η = Xβ</text>
<text class="mono" x="395" y="173" text-anchor="middle">μ = g⁻¹(η)</text>
<rect class="bx" x="140" y="240" width="200" height="52" rx="6"/>
<text class="s mono" x="240" y="262" text-anchor="middle">W = diag((dμ/dη)²/V(μ))</text>
<text class="s mono" x="240" y="280" text-anchor="middle">z = η + (y−μ)·dη/dμ</text>
<rect class="bx" x="20" y="120" width="130" height="76" rx="6"/>
<text class="s mono" x="85" y="151" text-anchor="middle">β ← (XᵀWX)⁻¹XᵀWz</text>
<text class="s m" x="85" y="173" text-anchor="middle">solve the WLS</text>
<path class="ln" d="M340,62 H395 V112" marker-end="url(#r3a)"/>
<path class="ln" d="M395,196 V266 H348" marker-end="url(#r3a)"/>
<path class="ln" d="M140,266 H85 V204" marker-end="url(#r3a)"/>
<path class="ln" d="M85,120 V62 H132" marker-end="url(#r3a)"/>
<text class="s m" x="240" y="165" text-anchor="middle">repeat until</text>
<text class="s m" x="240" y="183" text-anchor="middle">deviance stops moving</text>
<text class="s m" x="20" y="310">W and z are rebuilt from the current μ; the next β is their weighted least squares solution.</text>
<defs><marker id="r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Every GLM fit is a sequence of weighted least squares problems, with weights and a working response updated from the current mean.</figcaption>
</figure>

Once converged, the large-sample covariance is

```
Var(β̂) ≈ φ̂ (XᵀŴX)⁻¹
```

so `SE(β̂ⱼ)` is the square root of the j-th diagonal entry. This is the same sandwich centre as in linear regression; the difference is that the weights depend on `μ`, and `φ̂` appears for families that have one.

Practical notes:

- Convergence is quadratic for canonical links with a good start. For non-canonical links, Fisher scoring and Newton can differ.
- The deviance decreases monotonically for canonical links; with bad starts or separation (binary data) it can wander. `max_iter` and `tol` matter.
- With a saturated model, `φ̂ = Pearson χ²/(n − p)` is the usual moment estimate, and it is what R's `summary.glm` uses for families other than binomial and Poisson (R fixes `φ = 1` for those two).

## 3. Logistic regression inference ⭐

The binary model is `Yᵢ ~ Bernoulli(pᵢ)` and `logit pᵢ = xᵢᵀβ`. The log-likelihood is

```
ℓ(β) = Σ [ yᵢ·xᵢᵀβ − log(1 + e^{xᵢᵀβ}) ]
```

with score `Xᵀ(y − p)` and Hessian `−Xᵀ diag(p(1−p)) X`. Since the logit is canonical, IRLS is Newton–Raphson, and the Fisher information `Xᵀ diag(p(1−p)) X` is the observed information. The MLE is the root of `Xᵀ(y − p) = 0`.

### 3.1 Three asymptotically equivalent tests

For a single coefficient, or a block of them:

- **Wald.** `z = β̂/SE(β̂)`, `z² ~ χ²(1)` under `H₀: β = 0`. The confidence interval is `β̂ ± z₁₋α/₂·SE`, and for the odds ratio `exp(β̂ ± z₁₋α/₂·SE)`. It needs only the full-model fit. It is the default in most summaries, and it is the least reliable when `|β̂|` is large: the likelihood is flat there, the SE is inflated, and the test loses power. Sparse data makes it worse.
- **Likelihood ratio (LRT).** Fit the reduced model and the full model, then `LR = 2(ℓ_full − ℓ_reduced) = D_reduced − D_full ~ χ²(Δp)`. Usually the recommended test for a predictor (Hosmer, Lemeshow & Sturdivant 2013). It requires both fits.
- **Score (Rao).** Evaluate the score and information under `H₀` only: `S = U(β̂₀)ᵀ I(β̂₀)⁻¹ U(β̂₀)`. You fit only the null model, which is convenient when the full model is unstable. In R: `anova(model, test = "Rao")`.

All three are asymptotically `χ²` and agree in large samples. They differ in small samples and near separation. A **profile-likelihood** confidence interval is often the best small-sample answer: it inverts the LRT instead of using the quadratic Wald approximation.

### 3.2 Worked example: a 2 × 2 table

Exposed: 20 cases and 380 non-cases. Unexposed: 6 cases and 594 non-cases.

```
OR  = (20 × 594) / (380 × 6) = 5.21
log OR = 1.651
SE  = √(1/20 + 1/380 + 1/6 + 1/594) = 0.470
z   = 1.651 / 0.470 = 3.51      p = 0.00045
95% CI for OR = exp(1.651 ± 1.96 × 0.470) = (2.07, 13.09)
```

The saturated logistic model with one binary predictor returns exactly `β̂ = log OR` and this `SE`, because for a 2 × 2 table the MLE is the empirical log odds and the information is the sum of reciprocal cell counts.

### 3.3 What goes wrong

- **Separation.** If a predictor (or a combination) perfectly splits the outcomes, the likelihood keeps rising as the coefficient goes to infinity: the MLE does not exist, software reports a huge coefficient and an even huger SE. *Complete* separation means a hyperplane with all 0s on one side and all 1s on the other; *quasi-complete* separation allows ties on the boundary. Remedies: drop or combine the offending variable, use exact logistic regression, or use **Firth's penalized likelihood** (Jeffreys prior), which pulls estimates back toward zero and gives finite SEs.
- **Sparse data and the rule of ten.** The old rule of thumb is at least 10 events per predictor variable (EPV), not 10 observations (Peduzzi et al. 1996). It is a heuristic; simulation work finds 5–9 EPV often acceptable and 20 EPV safer when the goal is stable out-of-sample discrimination.
- **Non-convergence** from multicollinearity, too many predictors, or empty cells; inspect the design and scale the predictors.
- **Pseudo-R².** There is no `R²` for binary outcomes. McFadden's `1 − ℓ_model/ℓ_null`, Cox–Snell and Nagelkerke are common; none is a proportion of variance explained, and they are not comparable across datasets.
- **Absolute fit.** The residual deviance of a binary logistic model is *not* `χ²`-distributed: each observation has its own parameter in the saturated model, so the usual deviance test is uninformative. Use calibration (Hosmer–Lemeshow with `G` risk groups and `G − 2` df; calibration slope and intercept; Brier score) and discrimination (AUC / C-statistic) instead. AUC ignores calibration, so report both.
- **Case-control sampling.** Logistic regression is still valid when cases are oversampled: the slope coefficients are the same, only the intercept is shifted (Prentice & Pyke 1979). That is why it is the standard tool in case-control epidemiology. The odds ratio comes out correctly; the absolute risks do not.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A log-likelihood curve peaked at beta hat, with zero to its left. The Wald test uses the horizontal distance from zero to beta hat. The likelihood ratio test uses the vertical drop from the peak to the curve at zero. The score test uses the slope at zero.">
<text class="h" x="20" y="22">One curve, three tests of β = 0</text>
<path class="ln" d="M60,250 H450"/>
<path class="ln" d="M60,250 V60"/>
<text class="s m" x="455" y="268">β</text>
<text class="s m" x="45" y="65" text-anchor="end">ℓ(β)</text>
<path class="la" d="M100,223 L120,198 L140,175 L160,155 L180,138 L200,123 L220,111 L240,102 L260,95 L280,91 L300,90 L320,91 L340,95 L360,102 L380,111 L400,123 L420,138 L440,155"/>
<path class="gr dash" d="M160,155 V250"/>
<path class="gr dash" d="M300,90 V250"/>
<path class="gr dash" d="M300,90 H170"/>
<path class="ln" d="M170,90 V149" marker-end="url(#r4a)" marker-start="url(#r4a)"/>
<text class="s ac" x="178" y="118">LRT = 2(ℓ̂ − ℓ₀)</text>
<path class="ln" d="M160,235 H300" marker-end="url(#r4a)" marker-start="url(#r4a)"/>
<text class="s ac" x="230" y="228" text-anchor="middle">Wald</text>
<path class="lw dash" d="M90,220 L230,90"/>
<text class="s wa" x="70" y="225">score</text>
<text class="s mono m" x="160" y="270" text-anchor="middle">0</text>
<text class="s mono m" x="300" y="270" text-anchor="middle">β̂</text>
<text class="s m" x="20" y="292">All three test the same null; they agree asymptotically and differ in small samples.</text>
<defs><marker id="r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Wald measures how far β̂ is from 0, the LRT how much likelihood the peak gains, the score how steep the curve is at 0.</figcaption>
</figure>

## 4. Odds ratios and interpretation

For a probability `p`, the **odds** are `p/(1−p)`, and the **odds ratio** between two conditions is `OR = odds₁/odds₀`. In a logistic model,

```
logit p(x) = β₀ + β₁x
⇒ odds(x + 1) / odds(x) = e^{β₁}
```

So `e^{β₁}` is the multiplicative change in the odds for a one-unit increase in `x`, holding the other predictors fixed. For a continuous predictor, a change of `c` units multiplies the odds by `e^{cβ₁}`. For a categorical predictor, `e^{β}` compares that level with the reference level. With an interaction, `e^{β₁}` is the OR only at the reference value of the interacting variable.

What it does **not** mean:

- It is not a risk ratio. Going from `p = 0.4` to `p = 0.8` doubles the risk (RR = 2) but multiplies the odds by `(0.8/0.2)/(0.4/0.6) = 6`. The OR exaggerates the RR when the outcome is common. It is a good approximation to the RR only when the outcome is rare (`p < 0.1` roughly).
- It is not an additive change in probability. `e^{β} = 2` means "twice the odds", not "twice the probability" and not "+20 percentage points".

Two subtleties worth remembering:

- **Non-collapsibility.** Unlike the risk ratio or a mean difference, the odds ratio is not collapsible: adding a predictor that is *not* a confounder can still change the marginal OR. So "the OR moved after adjustment" is not by itself evidence of confounding. It is a property of the measure, not a bug.
- **Symmetry.** OR is symmetric: `OR(A, B) = OR(B, A)`, and `OR = 1` means independence in a 2 × 2 table. The direction matters only for interpretation: `OR = 5.21` is the same as `OR = 0.19` with the exposure reversed.

## 5. Poisson and negative-binomial regression

### 5.1 Poisson regression

`Yᵢ ~ Poisson(μᵢ)`, `log μᵢ = xᵢᵀβ`. The canonical link is the log, and `V(μ) = μ`. Because `μ > 0`, the mean is always positive. The coefficient is a **rate ratio**:

```
e^{β_j} = μ(x + 1)/μ(x)
```

the multiplicative change in the expected count for a one-unit increase in `x_j`. The Poisson log-likelihood is concave in `β`, so Newton/IRLS converges reliably.

The restrictive assumption is `Var[Y] = E[Y] = μ`. Real counts often have extra variation (heterogeneous units, clustering, omitted predictors), which is overdispersion.

### 5.2 Negative-binomial regression

The negative binomial is the Poisson with a gamma-distributed mean:

```
Y | λ ~ Poisson(λ),   λ ~ Gamma(shape = θ, scale = μ/θ)
⇒ E[Y] = μ,   Var[Y] = μ + μ²/θ
```

As `θ → ∞`, `μ²/θ → 0` and the model becomes Poisson. `θ` is a shape (inverse-dispersion) parameter estimated from the data. This is the **NB2** parameterization (`Var = μ + αμ²`, `α = 1/θ`), the default in R's `MASS::glm.nb` (which reports `theta`) and in statsmodels (`NegativeBinomial(alpha=...)`). **NB1** (`Var = φμ`, linear) exists too but is less common.

NB is not just "quasi-Poisson with a nicer hat":

- Quasi-Poisson keeps the Poisson coefficients and only rescales the SEs: `Var = φμ`.
- NB changes the weights, so the coefficients can change; it also provides a genuine likelihood, so AIC, BIC and LRTs are available.
- NB handles extra Poisson heterogeneity, but not excess zeros. Zero-inflated or hurdle models are a separate fix.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Variance against the mean. Poisson is the straight line variance equals mu. Quasi-Poisson is a steeper straight line. Negative binomial curves bend upward, more sharply for smaller theta.">
<text class="h" x="20" y="22">Variance grows with the mean</text>
<path class="ln" d="M60,250 H450"/>
<path class="ln" d="M60,250 V60"/>
<text class="s m" x="455" y="268">μ</text>
<text class="s m" x="45" y="65" text-anchor="end">Var</text>
<text class="s m" x="60" y="268" text-anchor="middle">0</text>
<text class="s m" x="294" y="268" text-anchor="middle">6</text>
<text class="s m" x="450" y="268" text-anchor="middle">10</text>
<text class="s m" x="52" y="250" text-anchor="end">0</text>
<text class="s m" x="52" y="155" text-anchor="end">6</text>
<text class="s m" x="52" y="92" text-anchor="end">10</text>
<path class="la" d="M60,250 L450,92"/>
<path class="lw" d="M60,250 L294,60"/>
<path class="lo" d="M60,250 L98,227 L136,187 L174,131 L212,60"/>
<path class="ln dash" d="M60,250 L136,214 L212,166 L288,106 L330,70"/>
<path class="la" d="M300,170 H320"/>
<text class="s" x="328" y="174">Poisson</text>
<path class="lw" d="M300,192 H320"/>
<text class="s" x="328" y="196">quasi-Poisson</text>
<path class="ln dash" d="M300,214 H320"/>
<text class="s" x="328" y="218">NB θ = 10</text>
<path class="lo" d="M300,236 H320"/>
<text class="s" x="328" y="240">NB θ = 2</text>
<text class="s m" x="20" y="290">NB: Var = μ + μ²/θ → Poisson as θ → ∞.</text>
</svg>
<figcaption>Poisson fixes the variance at the mean; a dispersion factor tilts the line; the negative binomial bends it upward, and more so for small θ.</figcaption>
</figure>

## 6. Offset terms and exposure

Counts are often observed for different amounts of exposure: person-years, area, population, number of trials. Let `Yᵢ` be the count and `tᵢ` the exposure. If the underlying rate is `λᵢ` and `log λᵢ = xᵢᵀβ`, then

```
μᵢ = tᵢ·λᵢ
log μᵢ = xᵢᵀβ + log tᵢ
```

`log tᵢ` is a predictor whose coefficient is **fixed at 1**, not estimated. In R: `glm(y ~ x + offset(log(t)), family = poisson)`. In statsmodels: `GLM(y, X, family=Poisson(), offset=np.log(t)).fit()`.

Equivalently, fit the rate `y/t` with `t` as a prior weight: the Poisson score equations for `y` with mean `tλ` are the same as the weighted score equations for `y/t` with mean `λ`, so the coefficient estimates and SEs agree.

Example: 10 deaths in 1,000 person-years and 30 deaths in 3,000 person-years. The counts differ threefold, but both rates are `0.010` per person-year, so the rate ratio is `1.00`, not `3`.

Common mistakes:

- Using `t` instead of `log t` as the offset. The offset is on the link scale.
- Putting exposure in as an ordinary covariate: then its coefficient is estimated (a different model) instead of being fixed at 1.
- Zero or negative exposure. `log 0` is `−∞`.
- Forgetting that the offset shifts the intercept: the intercept is now a log rate at `x = 0`, not a log count.

Offsets are not unique to Poisson: a binomial model with `offset(log(days))` models events per day, a negative-binomial model uses the same `log t`, and in survival/incidence-density sampling an offset for person-time is standard.

## 7. Overdispersion

**Overdispersion** means the data vary more than the assumed model allows: `Var[Y] > φV(μ)`, or for Poisson/binomial, `Var[Y] > V(μ)`. **Underdispersion** is the opposite.

**Diagnosis.**

```
Pearson χ² = Σ (yᵢ − μ̂ᵢ)² / V(μ̂ᵢ)
φ̂ = Pearson χ² / (n − p)
```

`φ̂ ≫ 1` (a common rule of thumb is `> 1.5`) and `deviance/(n − p) ≫ 1` suggest overdispersion. For counts you can also compare the sample mean and variance within covariate groups, or run a formal test: Cameron–Trivedi's regression test (`(y − μ)² − y` on `μ`, test the slope) or the score test used by `glm.nb` (`odTest` in R). For binomial data, overdispersion is only identifiable with `n > 1` trials or replicated covariate patterns; with pure 0/1 data, `φ` is not identifiable and quasi-binomial just rescales the SEs.

**Causes.** Omitted covariates, unmodeled heterogeneity, clustering or repeated measures on the same unit, excess zeros, the wrong distribution, or a mean model that is too simple.

**Consequences.** For Poisson/binomial, the coefficient estimates stay consistent under a correct mean model (quasi-likelihood), but the SEs are too small, the `z` values are too large, the p-values are too optimistic, and the confidence and prediction intervals are too narrow. Model selection with AIC on the undispersed fit is also misleading.

**Remedies.**

- **Quasi-Poisson / quasi-binomial:** `Var = φV(μ)`, with `φ̂` estimated from Pearson's statistic. Same coefficients as Poisson/binomial, SEs multiplied by `√φ̂`. No likelihood, so no AIC.
- **Negative binomial:** a full parametric model for extra Poisson variance; gives a likelihood and different weights.
- **Beta-binomial** for overdispersed proportions.
- **GEE** with robust sandwich SEs, or a mixed model, when the extra variation is clustering.
- Add the missing predictors or interactions, or use a zero-inflated/hurdle model for excess zeros.

Underdispersion is rarer (bounded or competing counts) and is handled by the same quasi-likelihood rescaling; NB cannot represent it because `θ` must be positive.

## 8. Deviance and likelihood-ratio tests

The **deviance** is the likelihood-ratio statistic against the saturated model, which has one parameter per observation and fits the data exactly:

```
D(y, μ̂) = 2 [ ℓ(y; y) − ℓ(y; μ̂) ] = Σ d(yᵢ, μ̂ᵢ)
D = −2 log L(model) / L(saturated)
```

It is the GLM analogue of the residual sum of squares. Unit deviances:

- **Poisson:** `d(y, μ) = 2[ y log(y/μ) − (y − μ) ]`, with `0 log 0 = 0`.
- **Binomial(n, p):** `d(y, n, p) = 2[ y log(y/(np)) + (n − y) log((n − y)/(n(1 − p))) ]`.
- **Normal:** `d(y, μ) = (y − μ)²/σ²`, so the deviance is `RSS/σ²`.

The **residual deviance** is `D(y, μ̂)` for the fitted model, with `n − p` degrees of freedom. The **null deviance** is the same with only an intercept. They are printed in every `glm` summary.

For nested models `M₀ ⊂ M₁` with `Δp` extra parameters, Wilks' theorem gives

```
ΔD = D₀ − D₁ = 2(ℓ₁ − ℓ₀) ~ χ²(Δp)   under H₀: M₀ is true
```

This is the **likelihood-ratio test**, and `ΔD` is exactly the drop in deviance. It is used for a single coefficient (`Δp = 1`), a block (a factor with several levels), or a whole model vs the null.

Caveats:

- The absolute deviance is only approximately `χ²` when each `μᵢ` is large enough. With binary data the approximation fails; use calibration/discrimination checks instead. With Poisson counts, `μᵢ ≥ 5` is a common rough guide for the goodness-of-fit test.
- If `φ` is estimated (normal, gamma, quasi, NB), compare `ΔD/Δp` against `φ̂` or use an `F` test, not a raw `χ²`.
- Deviance is additive over observations but not comparable across non-nested models or different responses. Use AIC/BIC or cross-validation there.
- **Deviance residuals** `r_Di = sign(yᵢ − μ̂ᵢ)·√d(yᵢ, μ̂ᵢ)` are the natural residual for residual plots. Pearson residuals `(yᵢ − μ̂ᵢ)/√V(μ̂ᵢ)` are also common; both are noisy for binary data.

## 9. Model selection: AIC and BIC

Adding parameters almost always increases the maximized likelihood, so comparing `ℓ̂` alone overfits. Information criteria subtract a penalty:

```
AIC  = −2ℓ̂ + 2k
BIC  = −2ℓ̂ + k·log n
AICc = AIC + 2k(k+1)/(n − k − 1)
```

Here `k` is the number of estimated parameters (including the intercept, any dispersion, and `θ` for NB) and `n` the number of independent observations. **Lower is better.**

- **AIC** (Akaike 1974) targets predictive performance: it estimates the expected Kullback–Leibler distance to the truth. It is not consistent: as `n → ∞` it keeps some extra parameters with positive probability. Good when the goal is prediction.
- **BIC** (Schwarz 1978) is a large-sample approximation to the Bayes factor and is consistent: it picks the true model if the true model is in the candidate set. For `n > e² ≈ 7.4` it penalizes more heavily than AIC, and the difference grows with `n`.
- **AICc** corrects AIC's small-sample tendency to overfit; use it when `n/k` is small (say `n/k < 40`).

Comparison quantities:

```
Δᵢ = AICᵢ − AIC_min
relative likelihood = exp(−Δᵢ/2)
AIC weight wᵢ = exp(−Δᵢ/2) / Σⱼ exp(−Δⱼ/2)
```

A common rough guide: `Δ ≤ 2` substantial support, `4–7` considerably less, `> 10` essentially none (Burnham & Anderson 2002). The weights are only relative to the candidate set; a set of bad models still has a best member.

Worked example, `n = 100`:

| Model | ℓ̂ | k | AIC | BIC |
|---|---|---|---|---|
| Small | −100 | 2 | 204 | 209.2 |
| Large | −97 | 4 | 202 | 212.4 |

AIC prefers the larger model (`202 < 204`); BIC prefers the smaller (`209.2 < 212.4`). The extra two parameters buy 3 log-likelihood units; AIC charges 4 for them, BIC charges `2 log 100 ≈ 9.2`. That is the whole AIC-vs-BIC argument in one line.

Rules that keep AIC/BIC honest:

- Compare only models fitted to the same observations and the same response. Log-transforming `y` changes the likelihood by the Jacobian; the AIC difference is then meaningless.
- Count `k` consistently: intercept, every dummy, every variance/shape parameter. Different software counts dispersion differently.
- AIC is not defined for quasi-likelihood models (no likelihood). Use the same family for comparison, or accept that cross-family comparisons (Poisson vs NB) are only informal.
- For nested models, an LRT is more powerful and gives a p-value; AIC/BIC also compare non-nested models, which the LRT cannot do.
- If prediction is the goal, cross-validation is the more direct check. AIC/BIC are in-sample estimates with asymptotic justification.

## 10. Interview checklist

- Write the three GLM components and one example of each.
- From `f = exp{(yθ − b(θ))/a(φ)}`, derive `E[Y]` and `Var[Y]`.
- Give `V(μ)` and the canonical link for normal, Bernoulli, Poisson, gamma.
- Write the IRLS update and say why it is Newton for canonical links.
- In logistic regression: interpret `β`, `e^β`, `SE`, a Wald CI, and the LRT.
- Explain why `e^β` is not a risk ratio, and when it approximates one.
- Explain an offset and write the rate model.
- Diagnose overdispersion from a summary, then name two fixes and their trade-offs.
- Define deviance, give the Poisson unit deviance, and state the LRT degrees of freedom.
- Compare AIC and BIC: formula, goal, penalty, and when each is appropriate.

## Sources

Primary:

- J. A. Nelder and R. W. M. Wedderburn (1972), "Generalized Linear Models", *JRSS A* 135(3): 370–384. [doi:10.2307/2344614](https://doi.org/10.2307/2344614)
- R. W. M. Wedderburn (1974), "Quasi-likelihood functions, generalized linear models, and the Gauss–Newton method", *Biometrika* 61(3): 439–447. [doi:10.1093/biomet/61.3.439](https://doi.org/10.1093/biomet/61.3.439)
- P. McCullagh and J. A. Nelder (1989), *Generalized Linear Models*, 2nd ed., Chapman & Hall/CRC. ISBN 0-412-31760-5.
- A. Agresti (2015), *Foundations of Linear and Generalized Linear Models*, Wiley. ISBN 978-1-118-73034-8.
- D. W. Hosmer, S. Lemeshow and R. X. Sturdivant (2013), *Applied Logistic Regression*, 3rd ed., Wiley. ISBN 978-0-470-58247-3.
- A. Gelman and J. Hill (2007), *Data Analysis Using Regression and Multilevel/Hierarchical Models*, Cambridge University Press. ISBN 978-0-521-68689-1.
- A. C. Cameron and P. K. Trivedi (2013), *Regression Analysis of Count Data*, 2nd ed., Cambridge University Press. ISBN 978-1-107-01312-6.
- J. M. Hilbe (2011), *Negative Binomial Regression*, 2nd ed., Cambridge University Press. ISBN 978-0-521-19772-8.
- H. Akaike (1974), "A new look at the statistical model identification", *IEEE Transactions on Automatic Control* 19(6): 716–723. [doi:10.1109/TAC.1974.1100705](https://doi.org/10.1109/TAC.1974.1100705)
- G. Schwarz (1978), "Estimating the dimension of a model", *Annals of Statistics* 6(2): 461–464. [doi:10.1214/aos/1176344136](https://doi.org/10.1214/aos/1176344136)
- K. P. Burnham and D. R. Anderson (2002), *Model Selection and Multimodel Inference*, 2nd ed., Springer. ISBN 978-0-387-95364-9.
- D. Firth (1993), "Bias reduction of maximum likelihood estimates", *Biometrika* 80(1): 27–38. [doi:10.1093/biomet/80.1.27](https://doi.org/10.1093/biomet/80.1.27)
- P. Peduzzi, J. Concato, E. Kemper, T. R. Holford and A. R. Feinstein (1996), "A simulation study of the number of events per variable in logistic regression analysis", *Journal of Clinical Epidemiology* 49(12): 1373–1379. [doi:10.1016/S0895-4356(96)00236-3](https://doi.org/10.1016/S0895-4356(96)00236-3)
- R. L. Prentice and R. Pyke (1979), "Logistic disease incidence models and case-control studies", *Biometrika* 66(2): 403–411. [doi:10.1093/biomet/66.2.403](https://doi.org/10.1093/biomet/66.2.403)
- D. W. Hosmer and S. Lemeshow (1980), "Goodness of fit tests for the multiple logistic regression model", *Communications in Statistics A* 9(10): 1043–1069. [doi:10.1080/03610928008827941](https://doi.org/10.1080/03610928008827941)
- D. McFadden (1974), "Conditional logit analysis of qualitative choice behavior", in P. Zarembka (ed.), *Frontiers in Econometrics*, Academic Press, 105–142.
- J. M. Ver Hoef and P. L. Boveng (2007), "Quasi-Poisson vs. negative binomial regression: how should we model overdispersed count data?", *Ecology* 88(11): 2766–2772. [doi:10.1890/07-0043.1](https://doi.org/10.1890/07-0043.1)
- A. C. Cameron and P. K. Trivedi (1990), "Regression-based tests for overdispersion in the Poisson model", *Journal of Econometrics* 46(3): 347–364. [doi:10.1016/0304-4076(90)90014-K](https://doi.org/10.1016/0304-4076(90)90014-K)
- E. L. Frome (1983), "The analysis of rates using Poisson regression models", *Biometrics* 39(3): 665–674. [doi:10.2307/2531094](https://doi.org/10.2307/2531094)
- B. Jørgensen (1987), "Exponential dispersion models", *JRSS B* 49(2): 127–162.

Secondary and software:

- Wikipedia: [Generalized linear model](https://en.wikipedia.org/wiki/Generalized_linear_model), [Exponential family](https://en.wikipedia.org/wiki/Exponential_family), [Logistic regression](https://en.wikipedia.org/wiki/Logistic_regression), [Poisson regression](https://en.wikipedia.org/wiki/Poisson_regression), [Deviance](https://en.wikipedia.org/wiki/Deviance_(statistics)), [Overdispersion](https://en.wikipedia.org/wiki/Overdispersion), [Odds ratio](https://en.wikipedia.org/wiki/Odds_ratio), [AIC](https://en.wikipedia.org/wiki/Akaike_information_criterion), [BIC](https://en.wikipedia.org/wiki/Bayesian_information_criterion), [Separation](https://en.wikipedia.org/wiki/Separation_(statistics)), [Hosmer–Lemeshow test](https://en.wikipedia.org/wiki/Hosmer%E2%80%93Lemeshow_test).
- statsmodels GLM docs: <https://www.statsmodels.org/stable/glm.html>
- R `glm` manual: <https://stat.ethz.ch/R-manual/R-devel/library/stats/html/glm.html>
- UVA Library, "Getting started with negative binomial regression modeling": <https://data.library.virginia.edu/getting-started-with-negative-binomial-regression-modeling/>
