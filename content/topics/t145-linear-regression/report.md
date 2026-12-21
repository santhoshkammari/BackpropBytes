# 145 — Linear regression

**Part:** 04 Classical Machine Learning > Linear, Probabilistic, Neighbor & Kernel Models
**Status:** done
**Prereq:** 03 Mathematical Foundations > Linear Algebra
**Method:** syllabus outline → long reads in this section (`content/book/ch05/01-linear-models.md`) → primary sources (textbooks, papers, library docs) → cross-check on Wikipedia → notes

Linear regression is the smallest complete supervised learning model: a weighted sum, a squared loss, and (usually) a closed-form solution. Nearly every idea that returns later in ML appears here first in a form you can solve with a pencil: a loss function, a design matrix, overfitting, regularization, gradient descent, bias and variance, diagnostics, and the generalized linear model. This note follows the syllabus for the topic, then adds the parts that make it usable in practice.

## 0. Prereq: the linear algebra you actually need

A vector `x ∈ ℝᵈ` is a point, or an arrow from the origin. A matrix `X ∈ ℝⁿˣᵖ` is a stack of rows (examples) or columns (features); both readings matter below.

- **Dot product.** `x·w = Σⱼ xⱼwⱼ = xᵀw = ‖x‖ ‖w‖ cos θ`. It measures alignment. `xᵀw` is the prediction of one example.
- **Matrix-vector product.** `Xw` is a weighted sum of the *columns* of `X`. So every prediction vector lives in the set of all such sums, the **column space** `C(X)`.
- **Rank.** `rank(X)` is the number of linearly independent columns, i.e. the dimension of `C(X)`. If `rank(X)` equals the number of columns, `X` has **full column rank**.
- **Gram matrix.** `XᵀX` is `p×p`, symmetric, and positive semidefinite: `vᵀ(XᵀX)v = ‖Xv‖² ≥ 0`. It is positive *definite* exactly when `X` has full column rank, which is exactly when it is invertible.
- **Projection.** The closest point to `y` in a subspace `V` is the one whose difference `y − ŷ` is orthogonal to `V`. This single fact is the whole geometry of least squares.
- **Transpose and inverse.** `(AB)ᵀ = BᵀAᵀ`, `(AB)⁻¹ = B⁻¹A⁻¹` when both are invertible. We will mostly *avoid* computing inverses.
- **Norm.** `‖v‖² = vᵀv`. The squared norm of the residual is the loss.

If any of this is shaky, the relevant part 03 pages are the better place to spend an hour; the rest of this note assumes it.

## 1. What "Linear" Actually Means

"Linear" in linear regression does **not** mean the fitted curve is a straight line in the inputs. It means the model is linear in its **parameters**:

```text
ŷ = β₀ + β₁x₁ + β₂x₂ + … + βₚxₚ
```

The features `xⱼ` can be anything: `x²`, `log x`, `sin x`, `x₁x₂`, a one-hot indicator. What must be linear is how the unknown `β` enters. A model like

```text
ŷ = β₀ + β₁ x + β₂ x²
```

is still a linear regression: it is a straight line in the transformed feature `(x, x²)`, and can bend in the original `x`. The NIST handbook puts it well: the parameters behave like unknown variables and the features like known coefficients, so the problem is a system of linear equations in `β` (NIST/SEMATECH e-Handbook, §4.1.4.1: https://www.itl.nist.gov/div898/handbook/pmd/section1/pmd141.htm).

The contrast is a model such as

```text
ŷ = β₀ + β₀β₁ x
```

Here the slope is a *product* of two parameters. No choice of `β` makes this linear in `β`, so it is a nonlinear model, even though it is linear in `x` (NIST §4.1.4.1; Wikipedia: https://en.wikipedia.org/wiki/Polynomial_regression). Polynomial regression, splines, and Fourier terms are all "linear models" by this definition; a neural network with one hidden layer is `β₀ + Σ βₖ φ(x; γₖ)`, linear in the outer `β` but not in `γ`.

Two more distinctions worth keeping straight:

- **Affine vs linear.** `β₀ + β₁x` is affine; it becomes linear only when `β₀ = 0`. Most code (and most machine learning) says "linear" for the affine version.
- **Name soup.** A *linear model* in statistics usually means this regression model. The *general linear model* means multivariate responses. A *generalized linear model* (GLM) is the Nelder–Wedderburn framework with a link function. They are three different things that abbreviate to two letters.

## 2. Basic concepts and the prediction rule

The data are `n` pairs `(xᵢ, yᵢ)` with `xᵢ ∈ ℝᵈ` and `yᵢ ∈ ℝ`. The model is

```text
yᵢ = β₀ + β₁xᵢ₁ + … + βₐxᵢₐ + εᵢ = xᵢᵀβ + εᵢ
```

where `xᵢ` has been augmented with a 1 in position 0, `β = (β₀, …, βₐ)` includes the intercept, and `εᵢ` is the error term. In matrix form:

```text
y = Xβ + ε,   X ∈ ℝⁿˣᵖ,   β ∈ ℝᵖ,   y, ε ∈ ℝⁿ
```

with `p = d + 1` when there is an intercept.

**Prediction rule.** For a new example `x`:

```text
ŷ(x) = β̂₀ + β̂₁x₁ + … + β̂ₐxₐ = xᵀβ̂
```

The prediction is the dot product of the feature vector with the learned coefficients. That is the entire inference-time operation: one dot product per example.

**Conditional-mean reading.** If `E[ε | X] = 0`, then `E[y | x] = xᵀβ`: the model is a statement about the average response at each feature value, not about any single response. That is why the same line can be a good summary and a bad individual predictor.

**Vocabulary.** `y` is the response/target/dependent variable; `xⱼ` are predictors/regressors/covariates/features; `β₀` is the intercept; `βⱼ` is the coefficient of feature `j`; `β` is the parameter vector; `β̂` is the estimate; `ŷᵢ` is the fitted value; `eᵢ = yᵢ − ŷᵢ` is the residual. "Explanatory variable" hints at causal intent, "feature" at prediction; the math does not care, but the interpretation does.

Three jobs get confused under one name:

1. **Prediction:** minimize expected out-of-sample error.
2. **Explanation:** estimate effects while holding other variables fixed.
3. **Description:** summarize how `y` co-varies with `X`.

Fitting by least squares is the same computation for all three. What differs is which assumptions you defend, which diagnostics you run, and how much you trust individual coefficients.

## 3. One feature, one line, one coffee shop

Suppose a friend has 12 coffee shops' worth of data: daily foot traffic `x` (people/day) and monthly revenue `y` ($). The cloud of points trends upward. The simplest summary is a line:

```text
ŷ = b₀ + b₁x
```

With one feature, the least-squares estimates have a closed form:

```text
b₁ = Sxy / Sxx = Σ(xᵢ − x̄)(yᵢ − ȳ) / Σ(xᵢ − x̄)²
b₀ = ȳ − b₁ x̄
```

so the line always passes through the point of means `(x̄, ȳ)` (Wikipedia: https://en.wikipedia.org/wiki/Simple_linear_regression). Equivalently, `b₁ = r · s_y / s_x`, where `r` is the Pearson correlation: the slope inherits the sign of the correlation and is rescaled by the ratio of spreads.

A concrete illustration: `x̄ = 400`, `ȳ = 8000`, `s_x = 150`, `s_y = 2500`, `r = 0.8`. Then

```text
b₁ = 0.8 × 2500 / 150 ≈ 13.33   ($ more per extra person per day)
b₀ = 8000 − 13.33 × 400 ≈ 2667
```

The slope is the sentence worth telling a friend: "one more person passing your door per day is associated with about $13 more revenue per month." The intercept is the prediction at zero traffic; no shop in the data has zero traffic, so it is an extrapolation, not a baseline anyone should act on. In simple regression with an intercept, `R² = r²`; here `R² = 0.64`, and the residual standard deviation is roughly `s_y√(1 − r²) = 1500`.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Twelve coffee shop points with an upward least-squares line. Each vertical bar is a residual, the vertical distance from a point to the line.">
<defs><marker id="t145a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M50,230 H300" marker-end="url(#t145a)"/>
<path class="ln" d="M50,230 V30" marker-end="url(#t145a)"/>
<text class="s m" x="296" y="248" text-anchor="end">foot traffic</text>
<text class="s m" x="46" y="24">revenue</text>
<line class="lw" x1="70" y1="202" x2="70" y2="190"/>
<line class="lw" x1="100" y1="178" x2="100" y2="188"/>
<line class="lw" x1="130" y1="167" x2="130" y2="157"/>
<line class="lw" x1="160" y1="139" x2="160" y2="149"/>
<line class="lw" x1="190" y1="140" x2="190" y2="128"/>
<line class="lw" x1="220" y1="110" x2="220" y2="121"/>
<line class="lw" x1="250" y1="112" x2="250" y2="100"/>
<line class="lw" x1="280" y1="82" x2="280" y2="93"/>
<path class="la" d="M55,208 L295,73"/>
<circle class="fm" cx="70" cy="190" r="3.5"/>
<circle class="fm" cx="100" cy="188" r="3.5"/>
<circle class="fm" cx="130" cy="157" r="3.5"/>
<circle class="fm" cx="160" cy="149" r="3.5"/>
<circle class="fm" cx="190" cy="128" r="3.5"/>
<circle class="fm" cx="220" cy="121" r="3.5"/>
<circle class="fm" cx="250" cy="100" r="3.5"/>
<circle class="fm" cx="280" cy="93" r="3.5"/>
<text class="s ac" x="296" y="60" text-anchor="end">ŷ = b₀ + b₁x</text>
<text class="s" x="342" y="130">Residual</text>
<text class="s m" x="342" y="148">e = y − ŷ</text>
<text class="s m" x="342" y="176">Loss = Σ e²</text>
<text class="s m" x="342" y="196">one big miss</text>
<text class="s m" x="342" y="212">costs more than</text>
<text class="s m" x="342" y="228">many small ones</text>
</svg>
<figcaption>Least squares chooses the line that makes the total area of the squared vertical bars as small as possible.</figcaption>
</figure>

## 4. The loss: why we square things

Given a candidate `β`, define the residual vector `e = y − Xβ` and the **residual sum of squares**

```text
RSS(β) = Σᵢ (yᵢ − xᵢᵀβ)² = ‖y − Xβ‖² = (y − Xβ)ᵀ(y − Xβ)
```

The least-squares estimate is `β̂ = argmin_β RSS(β)`. Three reasons for the square, in increasing order of importance:

1. **Sign symmetry.** `(+e)² = (−e)²`, so over- and under-prediction cost the same. Absolute error has this too, so this alone does not justify the square.
2. **Big misses cost more.** Doubling the error quadruples the penalty: `200² = 40,000 = 4 × 100²`. If large errors are disproportionately bad (a wildly wrong forecast is worse than a few slightly wrong ones), this is exactly the behavior you want. It is also exactly the behavior you do *not* want when the "big miss" is one bad measurement: an outlier with twice the error contributes four times as much.
3. **Smoothness and convexity.** `RSS` is a quadratic bowl in `β`: its Hessian `2XᵀX` is positive semidefinite, so every stationary point is a global minimum, and the stationary point is given by a linear system. Absolute error is not differentiable at zero and has no closed-form solution. The bowl is the reason gradient descent "just works" here, and the reason the normal equation exists.

There is also a probabilistic reason: if `ε ~ N(0, σ²I)`, then maximizing the likelihood is exactly minimizing RSS,

```text
log L(β, σ²) = −n/2 log(2πσ²) − ‖y − Xβ‖² / (2σ²)
```

(Wikipedia: https://en.wikipedia.org/wiki/Maximum_likelihood_estimation; https://en.wikipedia.org/wiki/Normal_distribution). So OLS is Gaussian maximum likelihood. Swap the Gaussian for a Laplace distribution and the same argument gives **least absolute deviations** (L1), whose estimate is a conditional median and which is far more robust to outliers (Wikipedia: https://en.wikipedia.org/wiki/Laplace_distribution). **Huber loss** is the compromise: squared for small residuals, linear for large ones (Huber 1964; Wikipedia: https://en.wikipedia.org/wiki/Huber_loss).

<figure class="dg">
<svg viewBox="0 0 460 220" role="img" aria-label="Two bar groups for errors of size 1, 2 and 3. Squared: 1, 4, 9. Absolute: 1, 2, 3. One miss of 3 costs 9, while three misses of 1 cost only 3.">
<text class="h" x="20" y="22">Same errors, two penalties</text>
<text class="s m" x="20" y="50">squared</text>
<rect class="bxa" x="90" y="30" width="30" height="18"/>
<text class="s mono" x="126" y="44">1</text>
<rect class="bxa" x="90" y="56" width="30" height="72"/>
<text class="s mono" x="126" y="98">4</text>
<rect class="bxa" x="90" y="82" width="30" height="126"/>
<text class="s mono" x="126" y="152">9</text>
<text class="s m" x="220" y="50">absolute</text>
<rect class="bx" x="290" y="30" width="30" height="18"/>
<text class="s mono" x="326" y="44">1</text>
<rect class="bx" x="290" y="56" width="30" height="36"/>
<text class="s mono" x="326" y="80">2</text>
<rect class="bx" x="290" y="82" width="30" height="54"/>
<text class="s mono" x="326" y="122">3</text>
<text class="s m" x="20" y="198">bar height = penalty for an error of 1, 2, 3</text>
</svg>
<figcaption>Squaring makes one miss of 3 cost 9 while three misses of 1 cost 3; absolute error is linear and treats a big miss in proportion.</figcaption>
</figure>

Scale matters when reporting: `RSS` is in squared units and grows with `n`; `MSE = RSS/n` is the average squared error; `RMSE = √MSE` is back in the units of `y`; `MAE` is in units of `y` and less sensitive to outliers (Wikipedia: https://en.wikipedia.org/wiki/Mean_squared_error; https://en.wikipedia.org/wiki/Root_mean_square_deviation; https://en.wikipedia.org/wiki/Mean_absolute_error).

## 5. Residuals and model fitting

**Error vs residual.** The *error* `εᵢ` is the unobserved deviation from the true model; the *residual* `eᵢ` is the observed deviation from the *fitted* model. In the location model, errors are deviations from the population mean and residuals from the sample mean (Wikipedia: https://en.wikipedia.org/wiki/Errors_and_residuals). Residuals are what we can see, and they are not independent: `n` residuals from a `p`-parameter fit live in an `(n − p)`-dimensional subspace.

**Where the normal equation comes from.** Differentiate the loss:

```text
RSS(β) = yᵀy − 2βᵀXᵀy + βᵀXᵀXβ
∇RSS = −2Xᵀy + 2XᵀXβ
```

Setting the gradient to zero gives `XᵀXβ = Xᵀy`, the **normal equations**. If `X` has full column rank,

```text
β̂ = (XᵀX)⁻¹Xᵀy
```

(Wikipedia: https://en.wikipedia.org/wiki/Ordinary_least_squares). The Hessian `2XᵀX` is positive definite in that case, so this stationary point is the unique global minimum.

**What the residuals satisfy.** At the optimum, `Xᵀe = 0`: residuals are orthogonal to every column of `X`. With an intercept column of ones this gives `Σeᵢ = 0`. Also `ŷᵀe = (Xβ̂)ᵀe = β̂ᵀXᵀe = 0`, so the residual is orthogonal to the fitted vector. Hence the Pythagorean decomposition

```text
‖y‖² = ‖ŷ‖² + ‖e‖²
```

(or, after centering, `TSS = ESS + RSS` with `TSS = Σ(yᵢ − ȳ)²`, `ESS = Σ(ŷᵢ − ȳ)²`).

**Fitted values and the hat matrix.** Define `H = X(XᵀX)⁻¹Xᵀ`. Then `ŷ = Hy` and `e = (I − H)y`. `H` is symmetric and idempotent (`H² = H`), has rank `p`, and has `p` eigenvalues equal to 1 and `n − p` equal to 0. So `tr(H) = p`, and its diagonal entries `hᵢᵢ` (the leverages) sum to `p` and average `p/n` (Wikipedia: https://en.wikipedia.org/wiki/Projection_matrix; https://en.wikipedia.org/wiki/Leverage_(statistics)). `H` is also called the influence matrix: `hᵢⱼ = ∂ŷᵢ/∂yⱼ`.

**Degrees of freedom and the noise estimate.** The residual vector has `n − p` degrees of freedom. The unbiased estimate of `σ²` is

```text
s² = RSS / (n − p),     RSE = s = √(RSS/(n − p))
```

while `RSS/n` is the maximum-likelihood estimate (biased but smaller MSE). `RSE` is in the units of `y` and is the number usually called "residual standard error" (Wikipedia: https://en.wikipedia.org/wiki/Ordinary_least_squares; https://en.wikipedia.org/wiki/Degrees_of_freedom_(statistics)).

**Goodness of fit.**

```text
R² = 1 − RSS/TSS = ESS/TSS
```

is the fraction of variance explained, equal to `r²` in simple regression with an intercept. Facts worth remembering: `R²` cannot decrease when a column is added, so it rewards kitchen-sink models; adjusted `R²` penalizes parameters:

```text
R̄² = 1 − (1 − R²)(n − 1)/(n − p − 1)
```

where `p` here counts non-intercept predictors (Ezekiel 1930; Wikipedia: https://en.wikipedia.org/wiki/Coefficient_of_determination). `R²` can be negative on new data, or in a no-intercept fit, when the model is worse than predicting the mean. It says nothing about causality, and a high `R²` with bad residuals is still a bad model (NIST §4.4.4: https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd44.htm).

**Residual diagnostics.** Plot `e` against `ŷ`: a curve suggests a missing nonlinear term; a funnel suggests non-constant variance. A QQ plot of `e` checks approximate normality. A scale-location plot (`√|e|` vs `ŷ`) makes the funnel easier to see. Plot `e` against each predictor to catch a missed interaction. Plot `e` against observation order (or the ACF) to catch serial correlation. Plot residuals against leverage to find points that are both unusual and influential.

Three labels that are not synonyms (Wikipedia: https://en.wikipedia.org/wiki/Leverage_(statistics); https://en.wikipedia.org/wiki/Influential_observation; https://en.wikipedia.org/wiki/Cook%27s_distance):

- **Outlier:** unusual `y` for its `x`. Big residual.
- **High leverage:** unusual `x`. `hᵢᵢ` close to 1; the fit is forced near that point.
- **Influential:** removing it changes the coefficients a lot.

Cook's distance combines leverage and residual size,

```text
Dᵢ = eᵢ² / (p s²) · hᵢᵢ / (1 − hᵢᵢ)²
```

with a rough flag at `Dᵢ > 1` (Cook 1977; NIST §4.4.4). Influence is a diagnosis, not an instruction: an influential point may be the most informative one in the data, or a data-entry error. Investigate, don't automatically delete.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Left: a cloud of points with a line fitted to them. Right: the same cloud plus one point far to the upper right, which pivots the dashed line toward it. The extra point has high leverage and is influential.">
<defs><marker id="t145b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">Without it</text>
<text class="h" x="360" y="22" text-anchor="middle">With one far point</text>
<path class="ln" d="M20,200 H220" marker-end="url(#t145b)"/>
<path class="ln" d="M20,200 V40" marker-end="url(#t145b)"/>
<circle class="fm" cx="50" cy="170" r="3.5"/>
<circle class="fm" cx="75" cy="160" r="3.5"/>
<circle class="fm" cx="100" cy="150" r="3.5"/>
<circle class="fm" cx="125" cy="145" r="3.5"/>
<circle class="fm" cx="150" cy="130" r="3.5"/>
<circle class="fm" cx="175" cy="125" r="3.5"/>
<circle class="fm" cx="200" cy="115" r="3.5"/>
<path class="la" d="M30,178 L210,112"/>
<path class="ln" d="M260,200 H460" marker-end="url(#t145b)"/>
<path class="ln" d="M260,200 V40" marker-end="url(#t145b)"/>
<circle class="fm" cx="290" cy="170" r="3.5"/>
<circle class="fm" cx="315" cy="160" r="3.5"/>
<circle class="fm" cx="340" cy="150" r="3.5"/>
<circle class="fm" cx="365" cy="145" r="3.5"/>
<circle class="fm" cx="390" cy="130" r="3.5"/>
<circle class="fm" cx="415" cy="125" r="3.5"/>
<circle class="fm" cx="440" cy="115" r="3.5"/>
<circle class="fw" cx="440" cy="60" r="5"/>
<text class="s wa" x="432" y="50" text-anchor="end">leverage</text>
<path class="la dash" d="M270,185 L450,67"/>
<path class="ln dash" d="M270,178 L450,112"/>
</svg>
<figcaption>The far point has high leverage (unusual x) and is influential: it tilts the fit toward itself, even though the other points say something else.</figcaption>
</figure>

**Anscombe's quartet** is the classic warning: four datasets, each 11 points, with the same means, variances, correlation (`0.816`) and the same least-squares line (`y = 3 + 0.5x`), yet four completely different shapes: linear, curved, outlier-driven, and one leverage point (Anscombe 1973; Wikipedia: https://en.wikipedia.org/wiki/Anscombe%27s_quartet). The Datasaurus dozen extends the joke with thirteen datasets whose summary statistics agree to two decimals while the shapes include a dinosaur (Matejka & Fitzmaurice 2017; Wikipedia: https://en.wikipedia.org/wiki/Datasaurus_dozen). Always plot.

## 6. Design matrices and feature representation

The **design matrix** `X` is `n × p`: one row per observation, one column per feature, `Xᵢⱼ` the value of feature `j` for observation `i` (Wikipedia: https://en.wikipedia.org/wiki/Design_matrix). Everything the model knows is in `X`; the fitting code is blind to whether a column is a raw measurement, a square, or a dummy.

**The intercept column.** With `x₀ = 1`, the model is `ŷ = β₀ + Σⱼ βⱼxⱼ`. Without it, the model is forced through the origin, residuals need not sum to zero, and `R²` has a different (and often misleading) meaning. Most libraries add it for you (`fit_intercept=True` in scikit-learn); if you build `X` yourself, add it yourself.

**Categorical features.** A `k`-level category becomes `k` indicator columns. With an intercept, drop one level (the *reference* level), or `X` becomes rank deficient and the coefficients are not identified: the "dummy variable trap". Without an intercept you can keep all `k`. Dropping a level makes each coefficient "difference from the reference", which is usually the interpretation you want.

**Interactions.** If the effect of `x₁` depends on `x₂`, add the column `x₁x₂`. The model is still linear in `β`; it is just no longer additive in the inputs. With a categorical variable, this gives every group its own slope (or the difference in slopes). Interaction columns are often highly correlated with their parents, which is one reason centering helps.

**Basis expansion.** Polynomials `x, x², …, xᵏ`; splines; `log x`; `sin(kx)`. This is how a linear model bends, and it is the bridge to kernel methods: a kernel is an inner product in an expanded feature space. For polynomials, raw powers are badly conditioned and numerically dangerous; center and scale, or use orthogonal polynomials (Wikipedia: https://en.wikipedia.org/wiki/Polynomial_regression).

**Scaling.** OLS predictions and `t`/`F` statistics are invariant to invertible linear rescaling of the columns, but the *coefficients* are not: `βⱼ` is "per unit of `xⱼ`". Standardizing (`(x − mean)/sd`) makes coefficients comparable and is essential before regularization or gradient descent (Wikipedia: https://en.wikipedia.org/wiki/Feature_scaling).

**Rank is the thing to check.** Duplicated columns, a constant plus its complement, or `x` and `2x` make `X` rank deficient. Then `XᵀX` is singular, the normal equations have infinitely many solutions, and software silently returns one of them (usually the minimum-norm one via SVD). `np.linalg.matrix_rank(X)` and the condition number are the cheap checks.

## 7. The normal equation

The derivation is in §5. The result:

```text
XᵀXβ = Xᵀy
β̂ = (XᵀX)⁻¹Xᵀy      (X full column rank)
```

**Algebraic reading.** `XᵀX` collects feature-feature sums (the Gram matrix); `Xᵀy` collects feature-target sums. If `X` is centered and standardized, `XᵀX/n` is the covariance matrix of features and `Xᵀy/n` the vector of covariances with `y`; the solution is the multivariate slope formula `β = Σ⁻¹σ_xy`. That is the whole "control for other variables" idea in one line.

**Geometric reading.** `ŷ = Xβ̂` is the orthogonal projection of `y` onto the column space `C(X)`: among all linear combinations of the columns, it is the closest to `y`. The residual `e = y − ŷ` is the perpendicular from `y` to the plane. `H = X(XᵀX)⁻¹Xᵀ` is that projection. This is why `Xᵀe = 0`, why `‖y‖² = ‖ŷ‖² + ‖e‖²`, and why "regression" is literally "drop a perpendicular" (Wikipedia: https://en.wikipedia.org/wiki/Ordinary_least_squares; https://en.wikipedia.org/wiki/Linear_least_squares).

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A vector y above a plane that is the column space of X. Its projection y-hat lies in the plane and the residual e, from y-hat to y, is perpendicular to the plane.">
<defs><marker id="t145c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<polygon class="bx" points="40,200 220,200 320,250 140,250"/>
<path class="ln" d="M40,200 L180,190" marker-end="url(#t145c)"/>
<path class="ln" d="M40,200 L180,110" marker-end="url(#t145c)"/>
<path class="lw" d="M180,190 L180,110" marker-end="url(#t145c)"/>
<path class="gr" d="M180,182 L188,182 L188,190"/>
<text class="s" x="186" y="108">y</text>
<text class="s" x="186" y="204">ŷ = Hy</text>
<text class="s wa" x="190" y="150">e = y − ŷ</text>
<text class="s m" x="230" y="235">column space of X</text>
<text class="s m" x="20" y="30">e ⊥ every column of X, so Xᵀe = 0</text>
<text class="s m" x="20" y="50">H = X(XᵀX)⁻¹Xᵀ,  H² = H</text>
</svg>
<figcaption>The fit is a projection: ŷ is the closest point in the column space to y, and the leftover e is perpendicular to it.</figcaption>
</figure>

**Cost.** Forming `XᵀX` is `O(np²)`; inverting it is `O(p³)`. With `n ≫ p`, the first term dominates; with many features, the cube dominates. For `n = 10⁶, p = 10`, this is trivially fast; for `p = 10⁴`, it is not.

**Numerical stability.** The condition number of `XᵀX` is the square of that of `X`: `κ(XᵀX) = κ(X)²` (Golub & Van Loan 2013, *Matrix Computations* §2.7; Wikipedia: https://en.wikipedia.org/wiki/Condition_number). If `κ(X) = 10³`, solving the normal equations can lose about six digits. Squaring is the problem: you turned a mildly ill-conditioned problem into a badly conditioned one. Explicitly inverting also does more work and more damage than solving a linear system.

**What to do instead.** Use a decomposition:

- **QR:** `X = QR` with `Q` orthonormal and `R` upper triangular; solve `Rβ = Qᵀy` by back substitution. Stable and `O(np²)` for tall matrices (Wikipedia: https://en.wikipedia.org/wiki/QR_decomposition).
- **SVD:** `X = UΣVᵀ`; then `β̂ = VΣ⁺Uᵀy`. Rank-revealing, handles rank deficiency, and gives the minimum-norm solution when there are infinitely many (Wikipedia: https://en.wikipedia.org/wiki/Singular_value_decomposition; https://en.wikipedia.org/wiki/Moore%E2%80%93Penrose_inverse).
- **Cholesky on `XᵀX`:** fast but inherits the squared condition number; use only when `XᵀX` is comfortably well conditioned.

`numpy.linalg.lstsq` solves via SVD and returns the minimum-norm solution when `X` is rank deficient (https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html). `sklearn.linear_model.LinearRegression` calls `scipy.linalg.lstsq` on dense data (https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html). Neither computes `(XᵀX)⁻¹`. The normal equation is for understanding and for small, well-conditioned `p`; production code uses the decompositions.

## 8. Gradient descent, and implementation from scratch

The loss is a convex quadratic, so the same answer can be reached iteratively:

```text
∇RSS(β) = 2Xᵀ(Xβ − y)
β ← β − α ∇RSS(β) = β + 2α Xᵀ(y − Xβ)
```

`α` is the learning rate. Too small: many iterations. Too large: overshoot and diverge. For a quadratic, the convergence rate is governed by the condition number of `XᵀX`; standardizing features makes the bowl rounder and convergence much faster (Wikipedia: https://en.wikipedia.org/wiki/Gradient_descent; https://en.wikipedia.org/wiki/Feature_scaling).

Three flavors by how much data goes into one step:

- **Batch:** all `n` examples, exact gradient, `O(np)` per step.
- **Stochastic (SGD):** one example, noisy but cheap step.
- **Mini-batch:** 32 to 512 examples; the practical default.

Gradient descent matters when `p` or `n` makes the closed form impractical, when data arrive in a stream, and as the conceptual bridge to every neural network trained today. For the small dense problems where OLS is exact and cheap, the normal equation (via QR/SVD) is still the right call.

From scratch, the honest short version:

```python
import numpy as np

def fit_linear(X, y, lr=0.01, steps=2000):
    Xb = np.column_stack([np.ones(len(X)), X])   # design matrix: intercept + features
    w = np.zeros(Xb.shape[1])
    for _ in range(steps):
        w -= lr * 2 * Xb.T @ (Xb @ w - y) / len(y)   # gradient of mean squared error
    return w

def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()
```

In practice, call `np.linalg.lstsq(Xb, y, rcond=None)` for the exact answer and use the loop above only when you need the iterative machinery (or you are teaching it).

## 9. More features, more problems: multicollinearity

Multicollinearity means the predictors are linearly dependent, or nearly so (Wikipedia: https://en.wikipedia.org/wiki/Multicollinearity). Perfect dependence → `X` rank deficient → `XᵀX` singular → infinitely many `β̂`. Near dependence → `XᵀX` ill-conditioned → huge coefficient variance even though predictions may be stable.

Symptoms: coefficients with absurd magnitudes or "wrong" signs, large standard errors, individual `t` tests insignificant while the overall `F` test is significant, small data changes flipping the estimates.

**VIF.** For feature `j`, regress `xⱼ` on all the others and take `Rⱼ²`:

```text
VIFⱼ = 1 / (1 − Rⱼ²)
Var(β̂ⱼ) = σ²/((n−1)sⱼ²) × VIFⱼ
```

Rule of thumb: VIF above 10 is serious, above 5 is worth a look (Marquardt 1970; Wikipedia: https://en.wikipedia.org/wiki/Variance_inflation_factor). VIF is 1 when `xⱼ` is orthogonal to the rest, and ∞ when it is exactly predicted by them.

**Condition index.** `κ(X) = σ_max/σ_min`; Belsley, Kuh and Welsch (1980) suggest values above 30 indicate trouble. It is the same information as VIF, seen through the singular values.

**Fixes, in order of honesty:** collect more data; drop one of the redundant variables; combine them (ratio, index, first principal component); center polynomials; impose a prior or penalty (ridge adds `λI`, which makes `XᵀX + λI` invertible). If the goal is prediction, collinearity may not matter. If the goal is interpretation, it is a warning that the data cannot separate the effects.

## 10. Model assumptions and diagnostics ⭐

The Gauss–Markov theorem states that under the following assumptions, OLS is the **best linear unbiased estimator** (BLUE) (Wikipedia: https://en.wikipedia.org/wiki/Gauss%E2%80%93Markov_theorem):

1. **Linearity in parameters:** `y = Xβ + ε`.
2. **Zero-mean errors:** `E[εᵢ] = 0`.
3. **Uncorrelated errors:** `Cov(εᵢ, εⱼ) = 0` for `i ≠ j`.
4. **Homoscedasticity:** `Var(εᵢ) = σ² < ∞` for all `i`.
5. **Full rank:** `X` has full column rank.

Note what is *not* required: normality, and even independence (uncorrelated suffices for BLUE). Normality (or a large sample) is needed for exact `t` and `F` tests. The commonly taught **LINE** checklist (Linearity, Independence, Normality, Equal variance) is stronger than Gauss–Markov because it is aimed at inference, not just estimation.

A sixth assumption, often left implicit: **exogeneity**, `E[ε | X] = 0`. It is stronger than "uncorrelated with X" and it is the one that fails in observational data: omitted confounders, measurement error in `X`, and simultaneity all break it, and none of them shows up in a residual plot. Omitted-variable bias is the classic failure: if a relevant `z` is left out and `z` is correlated with an included `x`, the estimate of `x`'s effect absorbs part of `z`'s (Wikipedia: https://en.wikipedia.org/wiki/Omitted-variable_bias). Measurement error in `x` pulls the slope toward zero, "attenuation bias" or "regression dilution" (Wikipedia: https://en.wikipedia.org/wiki/Errors-in-variables_model). Simpson's paradox is the same arithmetic seen in reverse: a trend can flip when groups are pooled or separated (Wikipedia: https://en.wikipedia.org/wiki/Simpson%27s_paradox).

**The diagnostic loop:**

| Check | Plot / test | If it fails |
|---|---|---|
| Linearity | residual vs fitted; added-variable plots | add `x²`, interactions, spline; transform `y` |
| Equal variance | residual vs fitted; scale-location; Breusch–Pagan or White test | weighted least squares, log/Box–Cox `y`, robust (HC) SEs |
| Normality of errors | QQ plot; histogram | matters mainly for small `n`; robust SEs or bootstrap |
| Independence | residuals vs order; ACF; Durbin–Watson | time-series model, GLS, clustered SEs |
| Constant/zero mean | residual mean; residuals vs each `x` | missing term, wrong functional form |
| Collinearity | VIF, condition index | drop/combine, center, ridge |
| Outliers / influence | residuals vs leverage; Cook's D | investigate, robust regression, sensitivity analysis |

Breusch–Pagan and White tests are the formal versions of "the funnel in the residual plot" (Breusch & Pagan 1979; White 1980). When variance is not constant but you still want OLS coefficients, heteroscedasticity-consistent (HC) standard errors are the common patch (Wikipedia: https://en.wikipedia.org/wiki/Heteroskedasticity-consistent_standard_errors). Weighted least squares is the more efficient fix if you know the variance structure (Wikipedia: https://en.wikipedia.org/wiki/Weighted_least_squares).

Two cautions: a diagnostic is not a verdict (a QQ plot of 20 points is noisy), and fixing the model because of a plot is a form of fitting to the data. Use holdout data or cross-validation to check whether the fix generalizes.

## 11. Inference: what the standard errors buy you

Under normal errors (or asymptotically), `β̂ ~ N(β, σ²(XᵀX)⁻¹)`. Therefore

```text
SE(β̂ⱼ) = s √[(XᵀX)⁻¹ⱼⱼ]
tⱼ = β̂ⱼ / SE(β̂ⱼ) ~ t(n − p)  under H₀: βⱼ = 0
CI₉₅%(βⱼ) = β̂ⱼ ± t_{0.975, n−p} SE(β̂ⱼ)
```

The `t` test asks whether one coefficient differs from zero *given the other columns*. The overall `F` test compares the model to the intercept-only model:

```text
F = [(TSS − RSS)/(p − 1)] / [RSS/(n − p)] ~ F(p − 1, n − p)
```

and the same formula with two nested models compares any smaller model to a larger one (Wikipedia: https://en.wikipedia.org/wiki/F-test; https://en.wikipedia.org/wiki/Student%27s_t-test; https://en.wikipedia.org/wiki/Confidence_interval). The `t` and `F` tests agree in the one-coefficient case: `t² = F`.

A **confidence interval** is for the mean response `E[y | x]`; a **prediction interval** is for a new individual `y`, so it must also carry the noise `σ²` and is always wider (Wikipedia: https://en.wikipedia.org/wiki/Prediction_interval). With `n` large the two converge; with `n` small the difference is large.

Cautions that survive everywhere: a small p-value is not a large effect; many coefficients tested at once inflate false positives (multiplicity); the test assumes the model is correctly specified; and a coefficient is an association unless the design or an identification argument makes it causal. Confidence intervals show the size of the uncertainty that a p-value hides.

## 12. Limitations and the practical workflow

**Where the model fails:** true nonlinearity or interactions it does not contain; outliers (the squared loss has an unbounded influence); heteroscedasticity and autocorrelated errors (wrong SEs); omitted variables and measurement error (biased coefficients); extrapolation far outside the observed range (NIST §4.1.4.1 calls this a main disadvantage); `p` close to or larger than `n` (perfect fit, no generalization); and treating association as causation.

**A workflow that works:**

1. **State the question.** Prediction, explanation, or description. It decides the metrics and the diagnostics.
2. **Inspect the data.** Distributions, missingness, duplicates, the scatter plot of `y` against each `x`. Plot before you fit.
3. **Establish a baseline.** The mean of `y` gives `R² = 0` and a reference RMSE. A linear model that cannot beat it is telling you something.
4. **Split.** Train/validation/test, or use k-fold cross-validation. Never tune and report on the same data (Wikipedia: https://en.wikipedia.org/wiki/Cross-validation_(statistics); https://en.wikipedia.org/wiki/Training,_validation,_and_test_data_sets).
5. **Represent features deliberately.** Add the intercept, encode categories with a reference level, add interactions you can defend, scale inside a pipeline so the scaler sees only training data.
6. **Fit, then diagnose.** Residual plots first, `R²`/RMSE second, coefficient CIs third.
7. **Iterate on the source of the misspecification,** not on the residual plot.
8. **Validate out of sample.** Compare to the baseline, to ridge/lasso, to kNN, and to a tree model. Linear regression is the model to beat, and sometimes it wins.
9. **Report honestly.** Coefficients with units and intervals, `R²` and RMSE with the split used, assumptions checked or acknowledged, and a clear statement of what is causal and what is not.

Linear regression is also a good first model in a pipeline for a reason: it is fast, it is interpretable, it sets the baseline, and its failures are informative.

## 13. Where it sits in the bigger picture

- **Regularization:** ridge is OLS plus λ‖β‖², with the closed form `(XᵀX + λI)⁻¹Xᵀy` (Hoerl & Kennard 1970; Wikipedia: https://en.wikipedia.org/wiki/Ridge_regression); lasso is the L1 version, which can set coefficients exactly to zero (Tibshirani 1996; Wikipedia: https://en.wikipedia.org/wiki/Lasso_(statistics)). Both trade bias for variance.
- **GLMs:** linear regression is the Gaussian family with the identity link (Nelder & Wedderburn 1972; Wikipedia: https://en.wikipedia.org/wiki/Generalized_linear_model). Logistic and Poisson regression are the same machinery with a different distribution and link.
- **Bayesian regression:** a prior on `β` plus the Gaussian likelihood gives a posterior; a Gaussian prior reproduces ridge's point estimate as the posterior mode (Wikipedia: https://en.wikipedia.org/wiki/Bayesian_linear_regression).
- **Nonparametric neighbors:** kNN makes no linear assumption and can fit any shape, but it needs distances to mean something (scaling), it suffers in high dimensions, and it has no coefficients to interpret (Wikipedia: https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm; https://en.wikipedia.org/wiki/Nonparametric_regression). The bias–variance tradeoff appears in both: a line is high bias, low variance; kNN with `k = 1` is the opposite (Wikipedia: https://en.wikipedia.org/wiki/Bias%E2%80%93variance_tradeoff).
- **Neural networks:** a linear layer is the building block, and a one-layer network with identity activation is linear regression. The loss, the gradient, the design matrix and the diagnostics all carry over.

## Recall

1. Why is `ŷ = β₀ + β₁x + β₂x²` still a linear model, while `ŷ = β₀ + β₀β₁x` is not?
2. What does it mean geometrically that `β̂` solves the normal equations?
3. Why does `R²` keep going up when you add a useless feature, and what is the fix?
4. What is the difference between an outlier, a high-leverage point, and an influential point?
5. Why is `κ(XᵀX) = κ(X)²` a practical problem, and what do you do about it?
6. Gauss–Markov says OLS is BLUE. What does BLUE mean, and which assumption is usually the weak link in real data?

<details><summary>Answers</summary>

1. In the first, each `β` enters linearly and separately (the feature `x²` is known); in the second, the slope is the product `β₀β₁`, so no reparameterization makes the model linear in its parameters. Linearity is about parameters, not inputs.
2. `ŷ = Xβ̂` is the orthogonal projection of `y` onto the column space of `X`; the residual `y − ŷ` is perpendicular to every column of `X`, i.e. `Xᵀ(y − Xβ̂) = 0`.
3. Adding a column can only enlarge the column space, so the minimum residual cannot increase; `R² = 1 − RSS/TSS` therefore cannot decrease. Use adjusted `R²`, cross-validated RMSE, or an information criterion when comparing models.
4. Outlier: unusual response `y` for its `x` (large residual). High leverage: unusual `x` (`hᵢᵢ` near 1). Influential: removing it changes the coefficients substantially; it needs both unusual `x` and `y` (or a large residual with moderate leverage). Cook's distance combines them.
5. Solving `XᵀXβ = Xᵀy` amplifies relative error by `κ(X²)` instead of `κ(X)`, so you can lose twice as many digits. Use QR or SVD (`np.linalg.lstsq`), or add a ridge penalty if the problem is genuinely ill-posed.
6. Best Linear Unbiased Estimator: among all estimators that are linear in `y` and unbiased, OLS has the smallest variance. The weak link in observational data is usually exogeneity (`E[ε|X] = 0`), which no residual plot can verify.

</details>

## Sources

Primary texts and papers:
- Legendre (1805). *Nouvelles méthodes pour la détermination des orbites des comètes*. Paris: Firmin Didot.
- Gauss (1809). *Theoria motus corporum coelestium*. Hamburg: Perthes & Besser.
- Galton (1886). "Regression towards mediocrity in hereditary stature." *Journal of the Anthropological Institute* 15: 246–263.
- Ezekiel (1930). *Methods of Correlation Analysis*. Wiley.
- Aitken (1936). "On least squares and linear combination of observations." *Proc. R.S.E.* 55: 42–48.
- Huber (1964). "Robust estimation of a location parameter." *Annals of Mathematical Statistics* 35(1): 73–101.
- Hoerl & Kennard (1970). "Ridge regression: biased estimation for nonorthogonal problems." *Technometrics* 12(1): 55–67.
- Marquardt (1970). "Generalized inverses, ridge regression, biased linear estimation, and nonlinear estimation." *Technometrics* 12(3): 591–612.
- Nelder & Wedderburn (1972). "Generalized linear models." *JRSS A* 135(3): 370–384.
- Anscombe (1973). "Graphs in statistical analysis." *The American Statistician* 27(1): 17–21.
- Cook (1977). "Detection of influential observation in linear regression." *Technometrics* 19(1): 15–18.
- Koenker & Bassett (1978). "Regression quantiles." *Econometrica* 46(1): 33–50.
- Breusch & Pagan (1979). "A simple test for heteroscedasticity and random coefficient variation." *Econometrica* 47(5): 1287–1294.
- Belsley, Kuh & Welsch (1980). *Regression Diagnostics*. Wiley.
- White (1980). "A heteroskedasticity-consistent covariance matrix estimator and a direct test for heteroskedasticity." *Econometrica* 48(4): 817–838.
- Stigler (1986). *The History of Statistics*. Harvard University Press.
- Tibshirani (1996). "Regression shrinkage and selection via the lasso." *JRSS B* 58(1): 267–288.
- Seber & Lee (2003). *Linear Regression Analysis* (2nd ed.). Wiley.
- Hastie, Tibshirani & Friedman (2009). *The Elements of Statistical Learning* (2nd ed.). Springer. https://hastie.su.domains/ElemStatLearn/
- Golub & Van Loan (2013). *Matrix Computations* (4th ed.). Johns Hopkins.
- Harrell (2015). *Regression Modeling Strategies* (2nd ed.). Springer.
- James, Witten, Hastie & Tibshirani (2021). *An Introduction to Statistical Learning* (2nd ed.). Springer. https://www.statlearning.com/
- Matejka & Fitzmaurice (2017). "Same stats, different graphs." CHI 2017.

Reference pages consulted (each fact cross-checked in at least two):
- Wikipedia: Linear regression, Ordinary least squares, Linear least squares, Design matrix, Normal equations, Gauss–Markov theorem, Coefficient of determination, Projection matrix, Leverage (statistics), Cook's distance, Multicollinearity, Variance inflation factor, Polynomial regression, Simple linear regression, Errors and residuals, Anscombe's quartet, Datasaurus dozen, Regression toward the mean, Francis Galton, Adrien-Marie Legendre, Carl Friedrich Gauss, Maximum likelihood estimation, Laplace distribution, Huber loss, Ridge regression, Lasso (statistics), Generalized linear model, Quantile regression, Robust regression, Weighted least squares, Homoscedasticity and heteroscedasticity, Omitted-variable bias, Errors-in-variables model, Simpson's paradox, Extrapolation, Feature scaling, Gradient descent, Condition number, QR decomposition, Singular value decomposition, Moore–Penrose inverse, Prediction interval, F-test, Student's t-test, Cross-validation (statistics), Training, validation, and test data sets, Bias–variance tradeoff, K-nearest neighbors algorithm, Nonparametric regression.
- NIST/SEMATECH e-Handbook of Statistical Methods, §4.1.4.1 and §4.4.4: https://www.itl.nist.gov/div898/handbook/
- scikit-learn `LinearRegression` docs: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html
- NumPy `linalg.lstsq` docs: https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html
