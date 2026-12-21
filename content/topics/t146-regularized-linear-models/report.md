# 146 — Regularized linear models (OLS → Ridge → Lasso → ElasticNet)

**Part:** 04 Classical Machine Learning
**Section:** Linear, Probabilistic, Neighbor & Kernel Models
**Status:** done
**Started:** 2026-12-21
**Method:** primary sources and lecture notes → formulas worked by hand → key claims checked numerically with numpy and scikit-learn

## What we are looking at

Linear regression is a weighted sum with a squared-error loss, and ordinary least squares (OLS) is its unpenalized optimum. It is the workhorse of classical ML, but it has a failure mode: when features are many, correlated, or outnumber the rows, the coefficients that fit best are wild. Regularization adds a penalty on the coefficients, and one knob then controls how much fitting is allowed.

This note follows one thread: what the penalty buys, why the L2 and L1 penalties behave so differently, and how ridge, lasso and elastic net relate.

## 1. Setup and notation

We observe n rows (y_i, x_i), x_i ∈ Rᵖ, and write

```text
y = Xβ + ε,   y ∈ Rⁿ,  X ∈ R^{n×p},  β ∈ Rᵖ,  E[ε] = 0,  Var(ε) = σ² Iₙ
```

The intercept is either a column of ones in X, or handled by centering y and every column of X first. In penalized models it matters which convention you use (§8).

OLS:

```text
β̂_ols = argmin_β ‖y − Xβ‖² = (XᵀX)⁻¹ Xᵀy      when rank(X) = p
```

Two identities are used throughout (full column rank):

```text
Var(β̂_ols) = σ² (XᵀX)⁻¹,     E‖y − Xβ̂_ols‖² = σ² (n − p)
```

When rank(X) < p, XᵀX is singular: any solution of XᵀXβ = Xᵀy is an OLS solution, and the minimum-norm one is X⁺y = Xᵀ(XXᵀ)⁺y.

## 2. What goes wrong with OLS

Three problems, one cause: OLS spends all its freedom on the data.

1. **Variance blow-up under collinearity.** Let λ₁ ≥ … ≥ λ_p ≥ 0 be the eigenvalues of XᵀX with eigenvectors v_j. Then Var(β̂) = σ² Σ_j v_j v_jᵀ / λ_j. A direction with a tiny eigenvalue gets a huge variance. Coefficients of correlated features trade off against each other; individual signs flip with one new data point even though predictions stay stable.
2. **p ≥ n.** Then rank(X) ≤ n < p, XᵀX is singular, and there are infinitely many solutions. When the columns span Rⁿ, some solution has zero residual for any y: the model interpolates the data, noise included.
3. **Prediction error.** For a new point x₀,

```text
E[(y₀ − x₀ᵀβ̂)²] = σ² + σ² x₀ᵀ(XᵀX)⁻¹x₀
```

The second term is the estimation variance at x₀; it explodes when x₀ points in a low-variance direction.

Concrete: with n = 10 rows and p = 9 features plus an intercept (10 parameters), the fit is exact on the training data (max residual ≈ 2·10⁻¹⁴ numerically). In one seeded example the OLS test MSE was 9.29, while ridge with λ = 1 got 2.00 (train MSE 0.13).

## 3. Regularization as a budget constraint

Two equivalent formulations:

```text
penalized:   β̂(λ) = argmin_β ‖y − Xβ‖² + λ P(β)
constrained: argmin_β ‖y − Xβ‖²   subject to   P(β) ≤ t
```

For convex P, the KKT conditions of the constrained problem are exactly the penalized ones,

```text
−2Xᵀ(y − Xβ) + λ ∂P(β) ∋ 0,   λ ≥ 0,   λ (P(β) − t) = 0
```

so λ is the Lagrange multiplier of the budget: the marginal price of allowing more weight. For every λ ≥ 0 there is a t = P(β̂(λ)) (when the solution is unique), and vice versa. λ = 0 is OLS; λ → ∞ gives β = 0 whenever P(0) = 0 and P(β) > 0 otherwise.

Why a penalty can help: bias–variance. In the SVD basis (X = UDVᵀ, θ = Vᵀβ), the ridge estimator is θ̂_j(λ) = d_j²/(d_j² + λ) · θ̂_ols,j, and

```text
MSE(λ) = σ² Σ_j d_j²/(d_j² + λ)²  +  λ² Σ_j θ_j²/(d_j² + λ)²
         \______ variance ______/     \_______ bias² ________/
```

The derivative at λ = 0 is −2σ² Σ_j d_j⁻³ < 0, so some λ > 0 always has lower MSE than OLS (Hoerl & Kennard, 1970) [1]. The gain is largest when singular values are small (a collinear design) or σ² is large.

The family Σ|β_j|^q is the bridge: q = 2 is ridge, q = 1 is lasso, q → 0 approaches best subset. q = 1 is the special member that is both convex and sparsity-producing.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Error against the penalty strength lambda. Variance starts high and falls; bias squared starts at zero and rises; their sum, the test error, is U-shaped with its lowest point at lambda star. At lambda zero the model is plain OLS, and as lambda grows the weights go to zero.">
<defs><marker id="r146a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M80,28 H110"/>
<text class="s" x="116" y="32">variance</text>
<path class="la" d="M196,28 H226"/>
<text class="s" x="232" y="32">bias²</text>
<path class="lw" d="M300,28 H330"/>
<text class="s" x="336" y="32">test error</text>
<path class="ln" d="M60,244 H456" marker-end="url(#r146a)"/>
<path class="ln" d="M60,244 V48" marker-end="url(#r146a)"/>
<text class="s m" x="60" y="262">0</text>
<text class="s m" x="280" y="262" text-anchor="middle">λ*</text>
<text class="s m" x="456" y="262" text-anchor="end">λ (penalty strength)</text>
<text class="s m" x="34" y="150" text-anchor="middle" transform="rotate(-90 34 150)">error</text>
<path class="lo" d="M60,72 C150,120 250,200 440,232"/>
<path class="la" d="M60,238 C180,232 320,190 440,62"/>
<path class="lw" d="M60,72 C140,140 210,168 280,164 C350,160 400,120 440,62"/>
<path class="gr dash" d="M280,164 V244"/>
<circle class="fw" cx="280" cy="164" r="4"/>
<text class="s" x="286" y="180">best test error</text>
<text class="s m" x="64" y="58">OLS</text>
<text class="s m" x="440" y="44" text-anchor="end">β → 0</text>
</svg>
<figcaption>The penalty trades variance for bias: test error is U-shaped, and cross-validation picks the bottom.</figcaption>
</figure>

## 4. Ridge (L2)

### 4.1 Closed form and why it is always solvable

```text
L(β) = ‖y − Xβ‖² + λ‖β‖²
∇L = −2Xᵀ(y − Xβ) + 2λβ = 0   ⇒   (XᵀX + λI)β = Xᵀy
β̂(λ) = (XᵀX + λI)⁻¹ Xᵀy
```

XᵀX is positive semidefinite; adding λI makes every eigenvalue at least λ > 0, so the matrix is positive definite and the minimizer is unique (the objective is strictly convex). This holds for any X, including p > n and duplicated columns.

Useful variants:

- **Dual form:** β̂ = Xᵀ(XXᵀ + λI)⁻¹y, which inverts an n × n matrix instead of a p × p one; better when n < p.
- **Data augmentation:** ridge is OLS of the stacked data [X; √λ I] on [y; 0].
- **Limit:** as λ → 0, β̂(λ) → X⁺y, the minimum-norm least-squares solution. For p > n that is a particular interpolating solution, not "the" OLS.

### 4.2 SVD view: eigenvalue shrinkage and effective degrees of freedom

With X = UDVᵀ (r = rank(X) singular values d_j),

```text
β̂(λ) = Σ_j d_j/(d_j² + λ) · (u_jᵀy) · v_j
β̂_ols = Σ_j 1/d_j          · (u_jᵀy) · v_j
```

So each OLS coordinate is multiplied by the shrinkage factor d_j²/(d_j² + λ) ∈ (0, 1]: closer to 1 for large d_j, closer to 0 for small d_j. Directions the data barely constrains (small d_j, the collinear ones) are shrunk hardest, which is exactly the stability ridge buys.

Fitted values are ŷ = H(λ)y with H(λ) = U D²(D² + λ)⁻¹ Uᵀ, and the effective degrees of freedom are

```text
df(λ) = tr H(λ) = Σ_j d_j²/(d_j² + λ)
```

continuous and decreasing from r at λ = 0 to 0 as λ → ∞. This replaces the integer p of OLS and feeds AIC/BIC and GCV:

```text
GCV(λ) = ‖y − H(λ)y‖² / (n (1 − tr H(λ)/n)²)
```

### 4.3 Bias, variance, MSE

```text
E[β̂(λ)] = β − λ(XᵀX + λI)⁻¹β
Var(β̂(λ)) = σ² (XᵀX + λI)⁻¹ XᵀX (XᵀX + λI)⁻¹
```

Total variance falls with λ and bias² rises; their sum is the U in the figure of §3. In the orthonormal case XᵀX = I everything is uniform: β̂(λ) = β̂_ols/(1 + λ).

### 4.4 Bayesian view

```text
y | β, σ² ~ N(Xβ, σ²I),   β | σ² ~ N(0, (σ²/λ) I)
⇒ β | y, σ² ~ N((XᵀX + λI)⁻¹Xᵀy, σ²(XᵀX + λI)⁻¹)
```

The ridge estimate is both the posterior mean and the MAP estimate (for a Gaussian the two coincide). The penalty is the negative log prior up to constants: λ‖β‖² = −2σ² log p(β) + const. Larger λ means a narrower prior, i.e. a stronger belief that weights are small. A Gaussian prior is smooth and symmetric: it shrinks everything, but it has no point mass at zero.

### 4.5 Geometry and what ridge cannot do

The constraint ‖β‖₂ ≤ t is a ball (a circle in 2D). The solution is where the smallest loss ellipse touches it. A circle has a smooth boundary, so the contact point is generic and both coordinates are nonzero. Formally, β̂(λ) is a continuous function of y, so for each j the event β̂_j = 0 is a hyperplane in y-space: probability zero under a continuous data distribution. Ridge keeps every feature, and it splits weight among correlated ones (for identical columns symmetry forces equal coefficients). That is good for prediction, bad for interpretation.

### 4.6 Computation and extensions

One Cholesky factorization of XᵀX + λI costs O(p³); or compute one SVD and get every λ almost for free (good for a path or GCV). Kernel ridge replaces XXᵀ by a kernel matrix, giving a nonlinear model with the same penalty. Generalized ridge uses a different λ_j per coordinate, which is just a diagonal prior.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Two positive coefficients under three estimators. OLS leaves them at 3 and 2. Ridge with lambda 1 scales both to 1.5 and 1, so neither is zero. Lasso with a budget of 2.2 subtracts the same amount from each and clips at zero, giving 0.8 and exactly 0.">
<text class="s m" x="132" y="26" text-anchor="middle">w₁</text>
<text class="s m" x="188" y="26" text-anchor="middle">w₂</text>
<path class="gr" d="M100,120 H430"/>
<text class="h" x="20" y="104">OLS</text>
<text class="s" x="240" y="96">no penalty</text>
<text class="s mono m" x="240" y="116">(3, 2)</text>
<rect class="bxa" x="110" y="60" width="44" height="60"/>
<rect class="bxa" x="166" y="80" width="44" height="40"/>
<path class="gr" d="M100,220 H430"/>
<text class="h" x="20" y="204">Ridge</text>
<text class="s" x="240" y="196">all shrunk</text>
<text class="s mono m" x="240" y="216">(1.5, 1)</text>
<rect class="bxa" x="110" y="190" width="44" height="30"/>
<rect class="bxa" x="166" y="200" width="44" height="20"/>
<path class="gr" d="M100,320 H430"/>
<text class="h" x="20" y="304">Lasso</text>
<text class="s" x="240" y="296">w₂ exactly 0</text>
<text class="s mono m" x="240" y="316">(0.8, 0)</text>
<rect class="bxa" x="110" y="304" width="44" height="16"/>
<text class="s mono m" x="188" y="312" text-anchor="middle">0</text>
</svg>
<figcaption>Ridge scales every coefficient toward zero; lasso shifts them by a constant and clips, so small ones land exactly on zero.</figcaption>
</figure>

## 5. Lasso (L1)

### 5.1 Objective and KKT

```text
L(β) = ‖y − Xβ‖² + λ‖β‖₁
```

Convex, but not strictly convex when p > n or columns are dependent, so the coefficient vector can be non-unique. The fitted values are still unique: if β₁ and β₂ minimize, the whole segment does too; convexity forces equality in Jensen for both terms, hence Xβ is constant on the segment.

The L1 norm is not differentiable at 0, so use its subdifferential: ∂|β_j| = {sign(β_j)} if β_j ≠ 0 and [−1, 1] if β_j = 0. The optimality condition is

```text
Xᵀ(y − Xβ) = (λ/2) z,   z_j = sign(β_j) if β_j ≠ 0,  |z_j| ≤ 1 otherwise
```

- Active j: x_jᵀ(y − Xβ) = (λ/2) sign(β_j).
- Inactive j: |x_jᵀ(y − Xβ)| ≤ λ/2.

At β = 0 this needs |x_jᵀy| ≤ λ/2 for all j, so with centered data the zero solution is optimal once

```text
λ ≥ λ_max := 2 max_j |x_jᵀy|
```

(With the ½ convention on the loss, λ_max = max_j |x_jᵀy|; see §8 for scaling conventions.)

### 5.2 Soft threshold and coordinate descent

In the orthonormal case XᵀX = I, with z = Xᵀy,

```text
L = const + Σ_j (β_j² − 2β_j z_j + λ|β_j|)   ⇒   β̂_j = S(z_j, λ/2)
S(z, t) = sign(z) (|z| − t)₊
```

Each coordinate solves the 1D problem min_u (u − z)² + λ|u|, whose solution is the proximal operator of (λ/2)|·|, the soft threshold. Note what it does: subtracts a constant λ/2 and clips at 0. Small values are set exactly to zero; large values are shrunk by λ/2.

Coordinate descent applies the same step to one coordinate at a time. With partial residual r_j = y − Σ_{k≠j} x_k β_k and q_j = ‖x_j‖²:

```text
β_j ← S(x_jᵀ r_j, λ/2) / q_j
```

Cyclic passes converge for λ > 0 (the objective is convex with a separable nonsmooth part), and warm starts along a decreasing λ path make the whole path cheap; this is what glmnet does (Friedman, Hastie & Tibshirani, 2010) [4].

### 5.3 Why sparsity: geometry

The L1 ball is a cross-polytope: a diamond in 2D, with vertices ±t e_j (2p vertices in p dimensions). The loss contours are ellipses centered at the OLS point, and the solution is where the smallest one touches the ball. A smooth ball (L2) gives a generic contact point; a polytope has flat faces and sharp corners, and the solution tends to land on a low-dimensional face, where some coordinates are pinned to 0.

The analytic counterpart: at β_j = 0 the subgradient condition is an inequality, |x_jᵀ(y − Xβ)| ≤ λ/2, which holds over a whole interval of λ. For ridge, β_j = 0 requires an exact cancellation, an equality that holds with probability zero. That is the difference between "shrunk" and "eliminated".

One honesty note: in 2D a generic contact can be on an edge where both coordinates are nonzero; sparsity is typical, not guaranteed. The expected number of zeros grows with p and with λ, and the geometry explains why L1 is the convex penalty that produces it.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Two panels with the same best-fit point. On the left the L2 budget is a circle and the loss contour touches it at a smooth point, so both weights are nonzero. On the right the L1 budget is a diamond and the loss contour reaches its corner on the horizontal axis, where the second weight is exactly zero.">
<defs><marker id="r146c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="130" y="28" text-anchor="middle">L2: circle</text>
<text class="h" x="330" y="28" text-anchor="middle">L1: diamond</text>
<path class="ln" d="M40,170 H222" marker-end="url(#r146c)"/>
<path class="ln" d="M130,262 V78" marker-end="url(#r146c)"/>
<text class="s m" x="222" y="188" text-anchor="end">w₁</text>
<text class="s m" x="142" y="84">w₂</text>
<circle class="bxa" cx="130" cy="170" r="60"/>
<circle class="lw" cx="204.8" cy="120.1" r="29.9"/>
<circle class="ln dash" cx="204.8" cy="120.1" r="22"/>
<circle class="ln dash" cx="204.8" cy="120.1" r="15"/>
<circle class="fm" cx="204.8" cy="120.1" r="4"/>
<circle class="fo" cx="179.9" cy="136.7" r="4"/>
<text class="s m" x="198" y="110" text-anchor="end">best fit</text>
<path class="ln" d="M240,170 H422" marker-end="url(#r146c)"/>
<path class="ln" d="M330,262 V78" marker-end="url(#r146c)"/>
<text class="s m" x="422" y="188" text-anchor="end">w₁</text>
<text class="s m" x="342" y="84">w₂</text>
<polygon class="bxa" points="390,170 330,230 270,170 330,110"/>
<circle class="lw" cx="404.8" cy="120.1" r="52"/>
<circle class="ln dash" cx="404.8" cy="120.1" r="40"/>
<circle class="ln dash" cx="404.8" cy="120.1" r="28"/>
<circle class="fm" cx="404.8" cy="120.1" r="4"/>
<circle class="fo" cx="390" cy="170" r="4"/>
<text class="s m" x="440" y="108" text-anchor="end">best fit</text>
<text class="s ok" x="130" y="286" text-anchor="middle">both weights nonzero</text>
<text class="s ok" x="330" y="286" text-anchor="middle">w₂ exactly zero</text>
<text class="s m" x="240" y="304" text-anchor="middle">same loss, same best fit, different budget shape</text>
</svg>
<figcaption>The L2 ball is smooth, so the loss touches it at a generic point; the L1 ball has corners on the axes, so the touch can zero a weight.</figcaption>
</figure>

### 5.4 Bayesian view

```text
p(β_j) = (1/(2b)) exp(−|β_j|/b)   ⇒   λ = 2σ²/b
```

With a Laplace prior the MAP estimate is the lasso. Unlike ridge, the lasso is not the posterior mean: the posterior under a Laplace prior is not Laplace, and it is not available in closed form. Park and Casella (2008) [6] write the Laplace as a scale mixture of normals,

```text
β_j | τ_j² ~ N(0, τ_j²),   τ_j² ~ Exponential(rate λ²/(2σ²))
```

which gives a Gibbs sampler and a fully Bayesian version. The prior's shape is the message: a sharp peak at 0 (most coefficients are zero) plus heavy tails (a few are large).

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Left: a smooth Gaussian density with its parabola-shaped negative log penalty, for ridge. Right: a Laplace density with a sharp peak at zero and a V-shaped negative log penalty, for lasso.">
<text class="h" x="130" y="26" text-anchor="middle">Gaussian prior</text>
<text class="s m" x="130" y="44" text-anchor="middle">ridge (L2)</text>
<path class="gr" d="M30,128 H230"/>
<path class="la" d="M30,128 C80,124 105,96 130,52 C155,96 180,124 230,128"/>
<text class="s m" x="130" y="146" text-anchor="middle">p(β)</text>
<path class="la" d="M30,220 Q130,300 230,220"/>
<text class="s m" x="130" y="314" text-anchor="middle">−log p(β) ∝ β²</text>
<text class="h" x="350" y="26" text-anchor="middle">Laplace prior</text>
<text class="s m" x="350" y="44" text-anchor="middle">lasso (L1)</text>
<path class="gr" d="M250,128 H450"/>
<path class="lw" d="M250,128 C300,124 330,96 350,52 C370,96 400,124 450,128"/>
<text class="s m" x="350" y="146" text-anchor="middle">p(β)</text>
<path class="lw" d="M250,220 L350,260 L450,220"/>
<text class="s m" x="350" y="314" text-anchor="middle">−log p(β) ∝ |β|</text>
</svg>
<figcaption>Ridge is the posterior mean under a Gaussian prior; lasso is the MAP under a Laplace prior, whose sharp peak at zero favors exact zeros.</figcaption>
</figure>

### 5.5 Properties and pitfalls

- **At most min(n, p) nonzeros.** If the active set A had more than n columns, there is a nonzero v with X_A v = 0; moving β_A along v keeps the fit and the KKT conditions fixed, and the L1 term can be reduced until another coordinate hits 0. So a solution with |A| ≤ min(n, p) always exists.
- **Degrees of freedom.** df(λ) = E[# nonzero coefficients] for Gaussian y (Zou, Hastie & Tibshirani, 2007 [9]; Tibshirani & Taylor, 2012 [10]).
- **Path.** The lasso path is piecewise linear in λ (Rosset & Zhu, 2007 [12]); LARS computes it exactly (Efron et al., 2004) [5].
- **Instability.** With duplicated or strongly correlated columns the choice of which one to keep is arbitrary and flips with small data changes. Two identical columns can be split arbitrarily.
- **Selection consistency is not automatic.** It needs conditions such as the irrepresentable condition (Zhao & Yu, 2006 [11]); with correlated features lasso can select the wrong variables.
- **Bias.** The soft threshold shrinks large coefficients too, which motivates nonconvex penalties such as SCAD and MCP (Fan & Li, 2001) and the adaptive lasso (Zou, 2006).

## 6. Elastic net

### 6.1 Objective and parametrizations

```text
L(β) = ‖y − Xβ‖² + λ₁‖β‖₁ + (λ₂/2)‖β‖²
```

It is lasso plus a ridge term. KKT:

```text
Xᵀ(y − Xβ) = (λ₁/2) z + λ₂ β
```

and the coordinate update is

```text
β_j ← S(x_jᵀ r_j, λ₁/2) / (q_j + λ₂)
```

For λ₂ > 0 the objective is strictly convex, so the solution is unique even when p > n. scikit-learn parametrizes the same family as

```text
1/(2n) ‖y − Xβ‖² + α ρ ‖β‖₁ + α(1 − ρ)/2 ‖β‖²
α = a + b,   l1_ratio ρ = a/(a + b)
```

so ρ = 1 is lasso and ρ = 0 is ridge (up to the α scaling). glmnet uses λ and α with the same meaning as α and ρ here.

### 6.2 Grouping effect

If two columns are identical, their coefficients are equal (symmetry, and numerically confirmed to solver tolerance). Zou and Hastie (2005) [3] proved a stronger quantitative version: for correlated columns the difference |β̂_i − β̂_j| is bounded by a term that shrinks as the columns' correlation grows and as λ₂ grows. In words, correlated predictors enter or leave together instead of one being picked arbitrarily. The L1 part can still zero a whole group at once.

### 6.3 Lasso on augmented data

The "naive" elastic net is exactly a lasso on augmented data:

```text
X̃ = [X; √λ₂ I] / √(1 + λ₂),   ỹ = [y; 0] / √(1 + λ₂),   λ̃ = λ₁/(1 + λ₂)
```

(Derive it by multiplying the lasso objective on (X̃, ỹ) by 1 + λ₂.) So it inherits coordinate descent and LARS, and the ridge part makes the augmented design full rank even when X is wide. Zou and Hastie note that this naive solution is shrunk twice, once by the ridge term and once by the lasso term, and rescale it by (1 + λ₂). Libraries expose the objective directly, so check which version you are fitting.

### 6.4 What it fixes and what it costs

Fixes: non-uniqueness, the min(n, p) cap on selected variables (the ridge part allows more than n), and the arbitrary choice among correlated features. Costs: two hyperparameters instead of one, and the L2 part shrinks large coefficients too, so bias grows with λ₂. It is not a free lunch, just a better-behaved compromise.

## 7. Side by side

| | OLS | Ridge | Lasso | Elastic net |
|---|---|---|---|---|
| objective | ‖y−Xβ‖² | + λ‖β‖² | + λ‖β‖₁ | + λ₁‖β‖₁ + (λ₂/2)‖β‖² |
| closed form | yes | yes | no | no |
| can be exactly 0 | no | never | yes | yes |
| unique β̂ | full rank only | always (λ>0) | not always | always (λ₂>0) |
| effective df | p | Σ d²/(d²+λ) | E[#nonzero] | no simple form |
| prior | flat | Gaussian | Laplace | Gaussian + Laplace |
| p > n | no | yes | yes | yes |
| correlated features | unstable | splits | picks one | groups |
| max nonzeros | min(n,p) | p | min(n,p) | p |

## 8. Practical notes

### 8.1 Standardize first

The penalty is not scale-equivariant. Multiply x_j by 100 and its coefficient divides by 100, so its squared penalty shrinks by 10⁴: features in different units are penalized unequally and the choice of λ becomes unit-dependent. Standardize (zero mean, unit standard deviation) before penalizing, then transform back:

```text
β_j^{orig} = β_j^{std}/sd_j,   β_0^{orig} = β_0^{std} − Σ_j β_j^{std} mean_j / sd_j
```

### 8.2 Do not penalize the intercept

Center y and X (or use fit_intercept=True, which centers internally), and leave the intercept out of the penalty. glmnet does the same. Penalizing the intercept makes the model depend on the origin of y, which is usually wrong.

### 8.3 λ conventions differ

| Where | Objective | Meaning of its parameter |
|---|---|---|
| this note | ‖y−Xβ‖² + λ P(β) | λ |
| sklearn Ridge | ‖y−Xβ‖² + α‖β‖² | α = λ |
| sklearn Lasso/ElasticNet | 1/(2n)‖y−Xβ‖² + α P(β) | α = λ/(2n) |
| glmnet | 1/(2n)‖y−Xβ‖² + λ P(β) | λ = α_sklearn |

Consequence: `Ridge(alpha=1)` and `Lasso(alpha=1)` are not the same strength; with n = 100 the lasso's λ corresponds to 100 times the ridge's α for the same penalty.

### 8.4 Choosing λ and l1_ratio

K-fold cross-validation over a decreasing λ path, scoring what you care about; the one-standard-error rule picks the simplest model within one SE of the best. For ridge, GCV or AIC/BIC with df(λ) avoids CV entirely. Put the scaler inside the CV pipeline, or the scaling leaks from validation folds into training.

### 8.5 Paths

Start from λ_max (all coefficients 0), decrease geometrically, warm-start each fit. Plotting coefficient paths against λ (or against the number of nonzeros) shows where each feature enters and is the best diagnostic of stability.

### 8.6 Which one

- Many correlated features, prediction is the goal → ridge.
- p ≫ n and only a few features matter → lasso or elastic net.
- Correlated groups and you still want selection → elastic net.
- Always keep OLS as the λ = 0 baseline.

## 9. Numerically checked claims

With numpy 2.3.5 and scikit-learn 1.8.0:

- Ridge closed form vs `Ridge(fit_intercept=False)`: max |Δ| = 2.8·10⁻¹⁷.
- df formula vs trace of the hat matrix at λ = 3: 7.3481683985424215 vs 7.348168398542421; at λ = 0 it equals rank = 8; at λ = 10⁶ it is 3.3·10⁻⁴.
- Orthonormal lasso = S(z, nα) for sklearn's scaling (n = 40, α = 0.1): max |Δ| = 0.
- Lasso zeroed coefficients while ridge kept all 8.
- Elastic net on two identical columns: −0.08373077 and −0.08373077 (difference 3·10⁻¹⁰).
- n = 10, p = 9 plus intercept: max training residual 1.8·10⁻¹⁴.
- OLS vs ridge test MSE: OLS 9.289 (train 0), ridge λ = 1: 2.002 (train 0.128).

## 10. Sources

1. Hoerl, A. E., and Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. *Technometrics* 12(1), 55–67.
2. Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society B* 58(1), 267–288.
3. Zou, H., and Hastie, T. (2005). Regularization and variable selection via the elastic net. *JRSS B* 67(2), 301–320.
4. Friedman, J., Hastie, T., and Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate descent. *Journal of Statistical Software* 33(1), 1–22.
5. Efron, B., Hastie, T., Johnstone, I., and Tibshirani, R. (2004). Least angle regression. *Annals of Statistics* 32(2), 407–499.
6. Park, T., and Casella, G. (2008). The Bayesian lasso. *Journal of the American Statistical Association* 103(482), 681–686.
7. van Wieringen, W. N. (2026). Lecture notes on ridge regression. arXiv:1509.09169.
8. Hastie, T., Tibshirani, R., and Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed., Springer, ch. 3.
9. Zou, H., Hastie, T., and Tibshirani, R. (2007). On the degrees of freedom of the lasso. *Annals of Statistics* 35(5), 2173–2192.
10. Tibshirani, R. J., and Taylor, J. (2012). Degrees of freedom in lasso problems. *Annals of Statistics* 40(2), 1198–1232.
11. Zhao, P., and Yu, B. (2006). On model selection consistency of lasso. *Journal of Machine Learning Research* 7, 2541–2563.
12. Rosset, S., and Zhu, J. (2007). Piecewise linear regularized solution paths. *Annals of Statistics* 35(3), 1012–1030.
13. scikit-learn developers. *User guide: linear models*. https://scikit-learn.org/stable/modules/linear_model.html
14. Fan, J., and Li, R. (2001). Variable selection via nonconcave penalized likelihood and its oracle properties. *JASA* 96(456), 1348–1360.
15. Zou, H. (2006). The adaptive lasso and its oracle properties. *JASA* 101(476), 1418–1429.
