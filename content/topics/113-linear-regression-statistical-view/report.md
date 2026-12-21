# 113 — Linear regression (statistical view)

**Part:** 03 Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** read the NIST handbook, Wikipedia math pages, R and statsmodels docs → derive every formula → check the numbers with a small script

## What we are looking at

Linear regression fits y ≈ Xβ. The machine-learning view stops at the fit. The statistical view treats β̂ as a random variable and asks the next questions: how far off can it be, which coefficients are real, and how wide is a new prediction? Standard errors, t-tests, confidence and prediction intervals, VIF, robust covariance matrices and influence measures all come from that one shift.

Simple linear regression (one predictor) is the special case p = 2. Everything below holds for p predictors.

## The model

y = Xβ + ε, with y (n×1), X (n×p), β (p×1), ε (n×1). When the model has an intercept, the first column of X is all ones, and p counts the intercept.

The classical (Gauss–Markov) assumptions:

1. **Linearity in the parameters:** E[y | X] = Xβ.
2. **Mean-zero errors:** E[ε | X] = 0.
3. **Full rank:** X has rank p (no exact linear dependence between columns, n ≥ p).
4. **Spherical errors:** Var(ε | X) = σ²I (equal variance, no correlation).

For exact tests and intervals, one more:

5. **Normality:** ε | X ~ N(0, σ²I).

What is *not* assumed: the predictors need not be fixed, random or normal, and the errors need not be normal for OLS to be unbiased or BLUE.

## Least squares

Minimize the residual sum of squares

RSS(β) = (y − Xβ)ᵀ(y − Xβ) = yᵀy − 2βᵀXᵀy + βᵀXᵀXβ.

The gradient is −2Xᵀ(y − Xβ), so the minimum solves the **normal equations**

XᵀXβ = Xᵀy  ⟹  β̂ = (XᵀX)⁻¹Xᵀy.

The Hessian 2XᵀX is positive definite when X has full rank, so the minimum is unique.

The same quantities in projector form, with H = X(XᵀX)⁻¹Xᵀ:

- ŷ = Xβ̂ = Hy, e = y − ŷ = My, M = I − H.
- H and M are symmetric and idempotent, MH = 0, trace(H) = p, trace(M) = n − p.
- Xᵀe = 0: residuals are orthogonal to every column of X. With an intercept this gives Σeᵢ = 0.
- RSS = eᵀe = yᵀMy.
- E[β̂ | X] = β and Var(β̂ | X) = σ²(XᵀX)⁻¹.
- Cov(β̂, e) = 0 under spherical errors.
- Var(e | X) = σ²M, so each residual has variance σ²(1 − hᵢᵢ), not σ².
- s² = RSS/(n − p) is unbiased for σ²: E[s² | X] = σ².

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="A vector y is projected onto the plane spanned by the columns of X. The fitted vector y-hat lies in the plane. The residual e goes from y-hat to y and is perpendicular to the plane.">
<defs><marker id="t113r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<polygon class="bx" points="60,232 300,232 370,152 130,152"/>
<path class="ln" d="M60,232 H300"/>
<path class="ln" d="M60,232 L130,152"/>
<text class="s m" x="132" y="172">column space of X</text>
<path class="la" d="M60,232 L300,80" marker-end="url(#t113r1a)"/>
<text class="s ac" x="307" y="86">y</text>
<path class="lo" d="M60,232 L300,168"/>
<text class="s ok" x="168" y="216">ŷ = Hy</text>
<path class="lw" d="M300,168 V80" marker-end="url(#t113r1a)"/>
<text class="s wa" x="307" y="128">e = My</text>
<path class="ln" d="M300,168 H288 V156 H300"/>
<text class="s" x="60" y="276">e is orthogonal to every column: Xᵀe = 0</text>
<text class="s m" x="60" y="294">‖y‖² = ‖ŷ‖² + ‖e‖²; centred: TSS = ESS + RSS</text>
</svg>
<figcaption>Least squares splits y into the part the columns can explain (ŷ) and the part they cannot (e). The normal equations say the leftover is perpendicular to the plane.</figcaption>
</figure>

## Gauss–Markov: OLS is BLUE

Under assumptions 1–4, β̂ is the **best linear unbiased estimator** (BLUE): among all estimators that are linear in y and unbiased, it has the smallest variance for every linear combination of the coefficients.

Proof sketch. Any linear estimator is β̃ = Ay. Unbiased for every β means AX = I. Write A = (XᵀX)⁻¹Xᵀ + C, so AX = I forces CX = 0. Then

Var(β̃) = σ²AAᵀ = σ²[(XᵀX)⁻¹ + CCᵀ],

because the cross terms XᵀCᵀ = (CX)ᵀ vanish. Hence Var(β̃) − Var(β̂) = σ²CCᵀ, which is positive semidefinite. Equality holds only when C = 0.

"Best" is only within the unbiased linear family. Biased estimators can have lower MSE: ridge regression and the James–Stein estimator are the standard counterexamples.

Normality (assumption 5) adds more:

- β̂ ~ N(β, σ²(XᵀX)⁻¹).
- RSS/σ² ~ χ²(n − p), independent of β̂.
- Exact t and F distributions, hence exact tests and intervals.
- OLS is also the maximum-likelihood estimator, since the Gaussian log-likelihood is −n/2·log(2πσ²) − RSS/(2σ²).

## Reading the coefficients

βⱼ is the expected change in y for a one-unit increase in xⱼ **with the other predictors held fixed**.

That phrase is real arithmetic, not a thought experiment. The Frisch–Waugh–Lovell theorem makes it literal: regress y on the other columns and keep the residual r_y; regress xⱼ on the other columns and keep the residual rⱼ; then

β̂ⱼ = (rⱼᵀr_y)/(rⱼᵀrⱼ).

So βⱼ uses only the variation of xⱼ that the other predictors cannot explain. That is why a coefficient can differ from the marginal correlation, and why its standard error grows when xⱼ is predictable from the others.

- **Intercept:** predicted y when every predictor is 0. Often outside the data range, so it is a baseline, not a meaningful quantity. Centering the predictors makes it the prediction at their means.
- **No intercept:** the model is forced through the origin; R² then uses the uncentered TSS and is not comparable with the usual one.
- **Units:** rescaling xⱼ by c divides βⱼ and its SE by c; t does not change. Standardizing predictors makes coefficients comparable in standard-deviation units.
- **Sign flips:** with correlated predictors a coefficient can have the opposite sign to corr(y, xⱼ). This is suppression, not a bug: the partial effect is different from the marginal one.
- **Dummy variables:** the coefficient is the mean difference against the reference level, adjusted for the other terms.

## Standard errors, t-tests, F-tests

From Var(β̂ | X) = σ²(XᵀX)⁻¹ and s² for σ²:

SE(β̂ⱼ) = s·√[(XᵀX)⁻¹ⱼⱼ],  tⱼ = β̂ⱼ/SEⱼ ~ t(n − p) under H₀: βⱼ = 0.

The p-value is 2·P(T ≥ |tⱼ|). A 95% confidence interval for one coefficient is β̂ⱼ ± t₀.₉₇₅(n − p)·SEⱼ.

The **overall F-test** compares the model with the intercept-only model:

F = ((TSS − RSS)/(p − 1)) / (RSS/(n − p)) = (R²/(p − 1)) / ((1 − R²)/(n − p)),

which is F(p − 1, n − p) under the null that all slopes are 0. For nested models, F = ((RSS₀ − RSS₁)/(p₁ − p₀)) / (RSS₁/(n − p₁)). With one slope, F = t².

R² = 1 − RSS/TSS is the share of variance explained. Adj R² = 1 − (1 − R²)(n − 1)/(n − p) charges one degree of freedom per parameter; adding a predictor always weakly raises R² but can lower Adj R².

Worked example (verified numerically): x = 1…6, y = 2, 4, 5, 4, 5, 7, so n = 6, p = 2.

| term | estimate | SE | t | p |
|---|---|---|---|---|
| intercept | 1.800 | 0.818 | 2.20 | 0.093 |
| x | 0.771 | 0.210 | 3.67 | 0.021 |

s = 0.878, R² = 0.771, Adj R² = 0.714, F = 13.5 on (1, 4), p = 0.021, TSS = 13.5, RSS = 3.086, ESS = 10.414.

Read the p-value for what it is: under H₀ it is uniform, so 5% of true nulls fall below 0.05. It is not P(H₀ is true), not the size of the effect, and not the probability that the result replicates. Testing many coefficients at once reintroduces the multiple-comparisons problem.

## Confidence vs prediction intervals

At a new point x₀ (a row vector with a 1 for the intercept):

- the **mean** response is E[y | x₀] = x₀ᵀβ, estimated by x₀ᵀβ̂, with variance σ²·x₀ᵀ(XᵀX)⁻¹x₀;
- a **new observation** is y₀ = x₀ᵀβ + ε₀, with the extra term ε₀ of variance σ².

With t = t₀.₉₇₅(n − p):

CI for the mean: x₀ᵀβ̂ ± t·s·√(x₀ᵀ(XᵀX)⁻¹x₀)
PI for a new y:   x₀ᵀβ̂ ± t·s·√(1 + x₀ᵀ(XᵀX)⁻¹x₀)

The PI is always wider, and the difference matters:

- The extra 1 is the new error. As n grows, the CI shrinks to a point while the PI converges to ±z·σ.
- Both are narrowest at the centre of the design and widen as x₀ moves away. The formula keeps widening far outside the data, but it assumes the linear model still holds there.
- For the mean of m future observations at x₀, use 1/m instead of 1 inside the square root.
- Both are conditional on the model. A wrong functional form or a new regime breaks them, and no t quantile fixes that.

For x₀ = 7 in the example: ŷ = 7.2, 95% CI [4.93, 9.47], 95% PI [3.87, 10.53], with t(0.975, 4) = 2.776.

<figure class="dg">
<svg viewBox="0 0 460 320" role="img" aria-label="A regression line on x from 0 to 8. A narrow band is the 95 percent confidence interval for the mean and a wide band is the 95 percent prediction interval for a new observation. Both are narrowest near the middle and widen at the ends. At x equal to 7 the fit is 7.2, the confidence interval is 4.93 to 9.47 and the prediction interval is 3.87 to 10.53.">
<text class="h" x="20" y="22">Two 95% intervals at the same x</text>
<text class="s m" x="440" y="22" text-anchor="end">narrow = mean, wide = new y</text>
<path class="ln" d="M70,270 H410"/>
<path class="ln" d="M70,270 V40"/>
<polygon class="bx" points="70.0,171.6 91.2,167.5 112.5,163.0 133.8,158.1 155.0,152.7 176.2,146.8 197.5,140.4 218.8,133.3 240.0,125.6 261.2,117.3 282.5,108.4 303.8,99.0 325.0,89.1 346.2,78.8 367.5,68.1 388.8,57.2 410.0,46.0 410.0,188.5 388.8,192.0 367.5,195.9 346.2,200.0 325.0,204.5 303.8,209.4 282.5,214.8 261.2,220.7 240.0,227.1 218.8,234.2 197.5,241.9 176.2,250.2 155.0,259.1 133.8,268.5 112.5,268.5 91.2,268.5 70.0,268.5"/>
<polygon class="bxo" points="70.0,192.0 91.2,189.5 112.5,186.9 133.8,183.9 155.0,180.5 176.2,176.4 197.5,171.3 218.8,164.7 240.0,156.5 261.2,146.9 282.5,136.2 303.8,124.8 325.0,113.0 346.2,100.8 367.5,88.5 388.8,76.0 410.0,63.4 410.0,171.0 388.8,173.2 367.5,175.5 346.2,178.0 325.0,180.6 303.8,183.6 282.5,187.0 261.2,191.1 240.0,196.2 218.8,202.8 197.5,211.0 176.2,220.6 155.0,231.3 133.8,242.7 112.5,254.5 91.2,266.7 70.0,268.5"/>
<path class="la" d="M70,235.5 L410,117.2"/>
<circle class="fa" cx="112.5" cy="231.7" r="3"/>
<circle class="fa" cx="155.0" cy="193.3" r="3"/>
<circle class="fa" cx="197.5" cy="174.2" r="3"/>
<circle class="fa" cx="240.0" cy="193.3" r="3"/>
<circle class="fa" cx="282.5" cy="174.2" r="3"/>
<circle class="fa" cx="325.0" cy="135.8" r="3"/>
<path class="ln dash" d="M367.5,68.1 V195.9"/>
<path class="lo" d="M367.5,88.5 V175.5"/>
<text class="s m" x="374" y="72">PI</text>
<text class="s ok" x="374" y="94">CI</text>
<text class="s m" x="360" y="128" text-anchor="end">ŷ = 7.2</text>
<text class="s m" x="70" y="286" text-anchor="middle">0</text>
<text class="s m" x="112.5" y="286" text-anchor="middle">1</text>
<text class="s m" x="155" y="286" text-anchor="middle">2</text>
<text class="s m" x="197.5" y="286" text-anchor="middle">3</text>
<text class="s m" x="240" y="286" text-anchor="middle">4</text>
<text class="s m" x="282.5" y="286" text-anchor="middle">5</text>
<text class="s m" x="325" y="286" text-anchor="middle">6</text>
<text class="s m" x="367.5" y="286" text-anchor="middle">7</text>
<text class="s m" x="410" y="286" text-anchor="middle">8</text>
<text class="s m" x="62" y="274" text-anchor="end">0</text>
<text class="s m" x="62" y="235.7" text-anchor="end">2</text>
<text class="s m" x="62" y="197.3" text-anchor="end">4</text>
<text class="s m" x="62" y="159" text-anchor="end">6</text>
<text class="s m" x="62" y="120.7" text-anchor="end">8</text>
<text class="s m" x="62" y="82.3" text-anchor="end">10</text>
<text class="s m" x="62" y="44" text-anchor="end">12</text>
<text class="s" x="20" y="310">x = 7: CI [4.93, 9.47] · PI [3.87, 10.53]</text>
</svg>
<figcaption>Both bands use the same t quantile and the same leverage term; the prediction interval adds one more σ² for the new observation, so it stays wide even with lots of data.</figcaption>
</figure>

## Multicollinearity and VIF

**Exact collinearity** means rank(X) < p: XᵀX is singular and β̂ is not unique. Software drops a column or uses a generalized inverse. Typical causes: all k dummies plus an intercept, duplicated columns, a computed column that is a sum of others.

**Near-collinearity** means the columns are almost linearly dependent: XᵀX is nearly singular. Then:

- β̂ is still unbiased, but its variance explodes.
- Standard errors inflate, intervals widen, and t-statistics shrink even when the predictors jointly matter (the overall F can stay large while every t is small).
- Signs flip between samples.
- Prediction can still be good if new data keeps the same collinearity pattern. Extrapolating outside it is dangerous.

The variance inflation factor for predictor j is

VIFⱼ = 1/(1 − Rⱼ²),

where Rⱼ² comes from regressing xⱼ on the other predictors. Since Var(β̂ⱼ) = σ²/(SSTⱼ(1 − Rⱼ²)), the SE is multiplied by √VIFⱼ.

A small check (n = 200, x₂ = x₁ + noise with SD 0.15): corr(x₁, x₂) = 0.987, VIF = 39.4, √VIF = 6.3, and the SE of x₁ is 0.038 alone but 0.232 in the joint model, about six times wider.

Rules of thumb: VIF > 10 (√VIF > 3.2) is usually called high; some fields flag > 5. VIF is one predictor at a time; the condition number of the scaled design matrix covers the joint case.

- **Detect:** correlation matrix (pairwise only, so it misses combined dependence), VIF, condition number, eigenvalues of the correlation matrix.
- **Fix:** drop or combine variables on theory, use PCA/PLS, use ridge (β̂λ = (XᵀX + λI)⁻¹Xᵀy, trading bias for variance), get more or better-spread data, or design the experiment to be orthogonal.

"Unstable coefficients" is not the same as "bad model": fitted values can be stable while coefficients trade off against each other.

<figure class="dg">
<svg viewBox="0 0 440 300" role="img" aria-label="A curve of the standard error multiplier against the R squared of one predictor on the others. It is 1 at R squared 0, 3.16 at R squared 0.9 and 10 at R squared 0.99. The example with correlation 0.987 sits at a multiplier of about 6.3, which is a VIF of 39.">
<text class="h" x="20" y="26">How collinearity inflates the SE</text>
<path class="ln" d="M70,270 H390"/>
<path class="ln" d="M70,270 V40"/>
<path class="la" d="M70,270 L230,259.4 L326,238.4 L358,214.7 L374,181.3 L383.6,114.9 L386.8,40"/>
<path class="gr dash" d="M70,214.7 H390"/>
<text class="s m" x="386" y="206" text-anchor="end">VIF = 10</text>
<circle class="fw" cx="381.9" cy="135.1" r="4"/>
<text class="s wa" x="372" y="160" text-anchor="end">corr 0.987: VIF 39</text>
<text class="s m" x="70" y="288" text-anchor="middle">0</text>
<text class="s m" x="230" y="288" text-anchor="middle">0.5</text>
<text class="s m" x="358" y="288" text-anchor="middle">0.9</text>
<text class="s m" x="230" y="300" text-anchor="middle">R² of xⱼ on the other predictors</text>
<text class="s m" x="64" y="274" text-anchor="end">1</text>
<text class="s m" x="64" y="218" text-anchor="end">3.2</text>
<text class="s m" x="64" y="44" text-anchor="end">10</text>
<text class="s m" x="20" y="48">√VIF</text>
</svg>
<figcaption>The SE multiplier is √VIF. It is gentle until R² is close to 1, then explodes: a predictor that is 99% explainable by the others has an SE ten times larger.</figcaption>
</figure>

## Heteroskedasticity and robust standard errors

Homoskedasticity says Var(εᵢ) = σ² for every i. Heteroskedasticity says Var(εᵢ) = σᵢ². OLS stays unbiased and consistent, but Var(β̂) is no longer σ²(XᵀX)⁻¹.

Consequences:

- The usual SEs are biased, usually too small when the variance grows with x, so t-statistics look better than they are.
- t and F tests lose their exact distributions.
- OLS is no longer efficient; weighted least squares (GLS with the right weights) is better if the shape is known.

**Detect:**

- Plot residuals against fitted values (a funnel), against each predictor, and √|standardized residuals| against fitted.
- Breusch–Pagan: regress eᵢ² on X, LM = n·R² ~ χ²(one df per slope term).
- White test: regress eᵢ² on X, its squares and cross-products (many df when p is large).
- Goldfeld–Quandt: order by a suspected variable, fit two halves, F = RSS₂/RSS₁.
- Park test: log eᵢ² on log xⱼ.

**Robust covariance** (White, 1980). The sandwich estimator is

V_HC0 = (XᵀX)⁻¹ Xᵀ diag(eᵢ²) X (XᵀX)⁻¹,

with the variants:

- HC1 = n/(n − p)·HC0 (small-sample correction),
- HC2 = diag(eᵢ²/(1 − hᵢᵢ)),
- HC3 = diag(eᵢ²/(1 − hᵢᵢ)²),

where HC2 and HC3 replace eᵢ² by an estimate of σᵢ², since Var(eᵢ) = σᵢ²(1 − hᵢᵢ). HC3 is the default in R's sandwich::vcovHC, and Long and Ervin (2000) recommended it for small samples.

Trade-offs: robust SEs are asymptotic and can be noisy in small samples, especially for coefficients attached to high-leverage points. The t-test with robust SEs uses a normal or a t approximation with a corrected df; for joint tests use the Wald statistic (Rb)ᵀ(RVRᵀ)⁻¹(Rb) ~ χ²(q).

If the variance shape is known, use WLS with weights wᵢ ∝ 1/σᵢ²; feasible GLS estimates the shape from eᵢ². For serial correlation use Newey–West (HAC) covariance. Note that robust SEs do not fix a wrong mean model: a funnel can also come from a missing nonlinear term.

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Two residual plots. On the left, constant variance: dots stay inside a fixed band, so the usual standard error is right. On the right, the spread grows with the fitted value, so the usual standard error is too small and HC3 is needed.">
<text class="h" x="30" y="26">Constant variance</text>
<text class="h" x="245" y="26">Variance grows</text>
<path class="ln" d="M30,240 H215"/>
<path class="ln" d="M30,240 V50"/>
<path class="gr dash" d="M30,148 H215"/>
<path class="gr dash" d="M30,122 H215"/>
<path class="gr dash" d="M30,174 H215"/>
<circle class="fa" cx="45" cy="138" r="3"/>
<circle class="fa" cx="60" cy="160" r="3"/>
<circle class="fa" cx="76" cy="144" r="3"/>
<circle class="fa" cx="92" cy="156" r="3"/>
<circle class="fa" cx="108" cy="134" r="3"/>
<circle class="fa" cx="124" cy="162" r="3"/>
<circle class="fa" cx="140" cy="142" r="3"/>
<circle class="fa" cx="156" cy="152" r="3"/>
<circle class="fa" cx="172" cy="136" r="3"/>
<circle class="fa" cx="190" cy="158" r="3"/>
<circle class="fa" cx="205" cy="146" r="3"/>
<text class="s m" x="8" y="150">e</text>
<text class="s m" x="30" y="262">fitted</text>
<text class="s ok" x="120" y="290" text-anchor="middle">usual SE is right</text>
<path class="ln" d="M245,240 H430"/>
<path class="ln" d="M245,240 V50"/>
<path class="gr dash" d="M245,148 H430"/>
<path class="gr dash" d="M245,138 L430,82"/>
<path class="gr dash" d="M245,158 L430,214"/>
<circle class="fa" cx="255" cy="146" r="3"/>
<circle class="fa" cx="268" cy="140" r="3"/>
<circle class="fa" cx="280" cy="156" r="3"/>
<circle class="fa" cx="294" cy="136" r="3"/>
<circle class="fa" cx="308" cy="164" r="3"/>
<circle class="fa" cx="322" cy="132" r="3"/>
<circle class="fa" cx="336" cy="172" r="3"/>
<circle class="fa" cx="350" cy="126" r="3"/>
<circle class="fa" cx="364" cy="180" r="3"/>
<circle class="fa" cx="378" cy="116" r="3"/>
<circle class="fa" cx="392" cy="192" r="3"/>
<circle class="fa" cx="406" cy="104" r="3"/>
<text class="s m" x="238" y="150" text-anchor="end">e</text>
<text class="s m" x="245" y="262">fitted</text>
<text class="s wa" x="337" y="290" text-anchor="middle">usual SE too small → HC3</text>
</svg>
<figcaption>Same regression line, different error variance. When the spread grows, the unweighted formula understates the uncertainty of the coefficients.</figcaption>
</figure>

## Residuals, leverage and influence

Raw residuals do not have equal variance: Var(eᵢ) = σ²(1 − hᵢᵢ). For a point with leverage near 1 the residual is almost forced to 0, which hides bad points.

- **Standardized / internally studentized:** eᵢ/(s√(1 − hᵢᵢ)).
- **Externally studentized (deleted):** r*ᵢ = eᵢ/(s₍ᵢ₎√(1 − hᵢᵢ)) ~ t(n − p − 1), where s₍ᵢ₎ comes from the fit without point i.
- **PRESS:** Σ(eᵢ/(1 − hᵢᵢ))², the leave-one-out prediction error.

Leverage is the diagonal of H:

hᵢᵢ = xᵢᵀ(XᵀX)⁻¹xᵢ.

- It depends only on X, not on y.
- 0 ≤ hᵢᵢ ≤ 1, Σhᵢᵢ = p, so the average is p/n.
- hᵢᵢ = 1 means the point dictates its own fitted value (eᵢ = 0).
- Rules of thumb: flag h > 2p/n, or > 3p/n. In the n = 6 example the endpoints have h = 0.524; average p/n = 0.333 and 2p/n = 0.667.

Influence combines leverage and residual. **Cook's distance**

Dᵢ = eᵢ²/(p·s²) · hᵢᵢ/(1 − hᵢᵢ)²

is the scaled change in all fitted values when i is deleted. A common rule is D > 1 (some use 4/n). It is a flag, not a verdict: read it with the plot and the data.

Related: DFFITSᵢ = r*ᵢ·√(hᵢᵢ/(1 − hᵢᵢ)), cutoff 2√(p/n), and DFBETAS for each coefficient.

The diagnostic plots:

1. **Residuals vs fitted:** a curve means the mean model is wrong; a funnel means heteroskedasticity.
2. **QQ plot:** heavy tails mean outliers or non-normal errors. Check them; do not blindly drop them.
3. **Scale–location:** √|standardized residuals| vs fitted.
4. **Residuals vs leverage**, with Cook's contours.
5. **Residuals vs order** (time): runs mean autocorrelation. Durbin–Watson d = Σ(e_t − e_{t−1})²/Σe_t² ranges 0–4 and is roughly 2(1 − r); 2 means none, near 0 positive, near 4 negative.

Workflow: fix the mean model and the variance first, then look at influence, then decide (correct the data, fit robustly, or report the sensitivity). Never delete points just to raise R².

Example: adding the point (12, 6) gives h = 0.811 and D = 6.55; the slope falls from 0.771 to 0.308. The point is not "wrong", but it decides the answer.

<figure class="dg">
<svg viewBox="0 0 460 320" role="img" aria-label="Scatter of six points from x 1 to 6 with a solid regression line of slope 0.771, and one added point at x 12, y 6. Its leverage is 0.811 and Cook's distance 6.55. The dashed line fitted with that point has slope 0.308.">
<text class="h" x="20" y="24">One point, two very different lines</text>
<path class="ln" d="M70,270 H400"/>
<path class="ln" d="M70,270 V40"/>
<path class="la" d="M70,235.5 L400,43.3"/>
<path class="lw dash" d="M70,207.4 L400,130.8"/>
<circle class="fa" cx="95.4" cy="231.7" r="3.5"/>
<circle class="fa" cx="120.8" cy="193.3" r="3.5"/>
<circle class="fa" cx="146.2" cy="174.2" r="3.5"/>
<circle class="fa" cx="171.5" cy="193.3" r="3.5"/>
<circle class="fa" cx="196.9" cy="174.2" r="3.5"/>
<circle class="fa" cx="222.3" cy="135.8" r="3.5"/>
<circle class="fw" cx="374.6" cy="155" r="5"/>
<path class="lw dash" d="M374.6,155 V58"/>
<text class="s wa" x="368" y="180" text-anchor="end">h = 0.811, D = 6.55</text>
<text class="s ac" x="236" y="118">slope 0.771</text>
<text class="s wa" x="236" y="136">slope 0.308</text>
<text class="s m" x="64" y="274" text-anchor="end">0</text>
<text class="s m" x="120.8" y="288" text-anchor="middle">2</text>
<text class="s m" x="171.5" y="288" text-anchor="middle">4</text>
<text class="s m" x="222.3" y="288" text-anchor="middle">6</text>
<text class="s m" x="273.1" y="288" text-anchor="middle">8</text>
<text class="s m" x="323.8" y="288" text-anchor="middle">10</text>
<text class="s m" x="374.6" y="288" text-anchor="middle">12</text>
<text class="s m" x="64" y="234.7" text-anchor="end">2</text>
<text class="s m" x="64" y="196.3" text-anchor="end">4</text>
<text class="s m" x="64" y="158" text-anchor="end">6</text>
<text class="s m" x="64" y="119.7" text-anchor="end">8</text>
<text class="s m" x="64" y="81.3" text-anchor="end">10</text>
<text class="s m" x="64" y="43" text-anchor="end">12</text>
<text class="s m" x="404" y="286">x</text>
<text class="s m" x="20" y="310">solid: fit without the point · dashed: fit with it</text>
</svg>
<figcaption>High leverage alone is not enough: the added point also has a large residual against the old line, so it moves the slope. Cook's D combines both.</figcaption>
</figure>

## Assumption checklist

| Assumption | Needed for | Symptom | Fix |
|---|---|---|---|
| Linearity in parameters | unbiasedness | curved residual plot | add terms, transform y or x |
| Mean-zero errors | unbiasedness | structure in residuals | better model, instruments |
| Full rank | unique β̂ | software drops a column | remove a redundant column |
| Homoskedasticity | usual SEs, efficiency | funnel in residuals | HC3, WLS |
| Uncorrelated errors | usual SEs | runs over time | Newey–West, time-series model |
| Normality | exact t/F in small samples | heavy QQ tails | bootstrap, robust methods, more data |
| No measurement error in x | no bias | slope too small | errors-in-variables, IV |
| No omitted confounder | causal reading | coefficient moves when adding | include it, IV, causal design |
| No influential point | stability | Cook's D large | verify, robust fit, report both |

## What this is not

- **Not causation.** A small p-value for βⱼ is not evidence that xⱼ causes y: confounders, reverse causation and selection all survive the arithmetic. Topic 115 is the next step.
- **Not immune to p-hacking.** R² and p-values are computed after the model was chosen; the naive t is not valid post-selection inference.
- **Not a substitute for looking at the data.** Units, duplicates, grouping and the range of x all matter before any formula.

## Where it sits

- **114 Generalized linear models:** non-normal y, a mean–variance link, the same inference machinery.
- **115 Causal inference:** regression as adjustment and as an estimator of a causal contrast, with the assumptions made explicit.
- **116 Time series statistics:** correlated errors, which is where Newey–West and Durbin–Watson come in.
- **ML view:** ridge/lasso, cross-validation and boosting optimize prediction; the statistical view explains when a coefficient can be trusted and when only the prediction is.
- **Bayesian:** with a flat prior, the posterior of β is multivariate t with centre β̂ and scale s²(XᵀX)⁻¹, so the classical intervals appear as credible intervals under that prior.

History: least squares was published by Legendre in 1805; Gauss claimed earlier use and published it in 1809 (*Theoria motus*). Gauss proved the optimality result under normality, Markov later relaxed the assumptions, and Aitken extended it to generalized least squares.

## Recall

1. Why is s² = RSS/(n − p) and not RSS/n?
2. Why is the prediction interval wider than the confidence interval, and by how much?
3. A predictor has VIF 25. What does that do to its standard error?
4. A point has h = 0.9 and a tiny residual. Is it influential?
5. When would you prefer HC3 to the usual standard error?

<details><summary>Answers</summary>

1. β̂ consumes p degrees of freedom, so the residuals carry only n − p. Dividing by n would underestimate σ² on average.
2. A new observation adds its own error ε₀ with variance σ². The PI half-width is t·s·√(1 + leverage term) instead of t·s·√(leverage term).
3. It multiplies the variance by 25, so the SE by 5.
4. Not necessarily: influence needs a residual too. h = 0.9 means the point controls its own fit, so its residual is small by construction; Cook's D will show whether deleting it moves anything.
5. Under heteroskedasticity (a funnel or a significant Breusch–Pagan/White test), especially in small samples; HC3 is the usual default.
</details>

## Related

- 114 Generalized linear models
- 115 Causal inference: correlation → graphs → quasi-experiments → ML estimators
- 116 Time series statistics
- 143 Prereq: optimization, probability, statistics
- 047 Linear algebra prereq

## Sources

- NIST/SEMATECH e-Handbook of Statistical Methods, Process Modeling: least squares (4.4.3.1), model validation (4.4.4), prediction (4.5.1).
- Wikipedia: [Ordinary least squares](https://en.wikipedia.org/wiki/Ordinary_least_squares), [Linear regression](https://en.wikipedia.org/wiki/Linear_regression), [Least squares](https://en.wikipedia.org/wiki/Least_squares), [Gauss–Markov theorem](https://en.wikipedia.org/wiki/Gauss%E2%80%93Markov_theorem), [Hat matrix](https://en.wikipedia.org/wiki/Hat_matrix), [Studentized residual](https://en.wikipedia.org/wiki/Studentized_residual), [Cook's distance](https://en.wikipedia.org/wiki/Cook%27s_distance), [Leverage](https://en.wikipedia.org/wiki/Leverage_(statistics)), [Prediction interval](https://en.wikipedia.org/wiki/Prediction_interval), [Confidence and prediction bands](https://en.wikipedia.org/wiki/Confidence_and_prediction_bands), [Multicollinearity](https://en.wikipedia.org/wiki/Multicollinearity), [Heteroskedasticity-consistent standard errors](https://en.wikipedia.org/wiki/Heteroskedasticity-consistent_standard_errors), [Frisch–Waugh–Lovell theorem](https://en.wikipedia.org/wiki/Frisch%E2%80%93Waugh%E2%80%93Lovell_theorem), [Coefficient of determination](https://en.wikipedia.org/wiki/Coefficient_of_determination), [Durbin–Watson statistic](https://en.wikipedia.org/wiki/Durbin%E2%80%93Watson_statistic), [Breusch–Pagan test](https://en.wikipedia.org/wiki/Breusch%E2%80%93Pagan_test), [White test](https://en.wikipedia.org/wiki/White_test), [Weighted least squares](https://en.wikipedia.org/wiki/Weighted_least_squares), [Newey–West estimator](https://en.wikipedia.org/wiki/Newey%E2%80%93West_estimator), [Errors-in-variables models](https://en.wikipedia.org/wiki/Errors-in-variables_models), [Omitted-variable bias](https://en.wikipedia.org/wiki/Omitted-variable_bias).
- R documentation: [summary.lm](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/summary.lm.html), [influence.measures](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/influence.measures.html), [sandwich::vcovHC](https://rdrr.io/cran/sandwich/man/vcovHC.html), [car::vif](https://rdrr.io/cran/car/man/vif.html).
- statsmodels documentation: OLSResults, het_breuschpagan, variance_inflation_factor, OLSInfluence.
- Primary papers: White (1980), *A Heteroskedasticity-Consistent Covariance Matrix Estimator and a Direct Test for Heteroskedasticity*; MacKinnon and White (1985), *Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties*; Long and Ervin (2000), *Using Heteroscedasticity Consistent Standard Errors in the Linear Regression Model*; Cook (1977), *Detection of Influential Observation in Linear Regression*; Breusch and Pagan (1979), *A Simple Test for Heteroscedasticity and Random Coefficient Variation*; Frisch and Waugh (1933), *Partial Time Regressions as Compared with Individual Trends*; Lovell (1963).
