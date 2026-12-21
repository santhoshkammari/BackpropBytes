# 079 — PCA & relatives

**Part:** 03 Mathematical Foundations
**Section:** Decompositions & Calculus: Eigen → SVD → PCA → Gradients → Autodiff
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Principal component analysis is the eigendecomposition of a covariance matrix wearing a
geometry costume. Rotate the data so the axes line up with the directions of greatest spread,
keep the first few axes, throw the rest away. Everything else in this note is either (a) why
that sentence is true, or (b) what to do when one of its hidden assumptions breaks.

The family around PCA answers the questions plain PCA cannot:

- the structure is nonlinear → **kernel PCA**, t-SNE, UMAP, autoencoders
- the data does not fit in memory → **incremental PCA**, **randomized PCA**
- we want a likelihood, missing data or a generative model → **probabilistic PCA (PPCA)**
- we want interpretable, few-variable components → **sparse PCA**
- the data has gross outliers → **robust PCA**
- we want additive parts, not signed wholes → **NMF**
- we want independent sources, not merely uncorrelated ones → **ICA**
- we have labels → **LDA**, **PLS**
- we have two blocks → **CCA**
- the data is a table of counts → **correspondence analysis**
- we only have distances → **MDS**

## The running example

Six points in 2-D:

| x | y |
|---|---|
| 1 | 1 |
| 2 | 3 |
| 3 | 2 |
| 4 | 5 |
| 5 | 4 |
| 6 | 6 |

Mean `μ = (3.5, 3.5)`. Sample covariance (divide by `n − 1 = 5`):

```
S = [[3.5, 3.1],
     [3.1, 3.5]]
```

Eigenvalues `λ₁ = 6.6`, `λ₂ = 0.4`; eigenvectors `v₁ = (1, 1)/√2`, `v₂ = (1, −1)/√2`.
Total variance `trace(S) = 7`. Explained variance ratio `6.6/7 = 94.3%` and `0.4/7 = 5.7%`.
Singular values `σ₁ = √33 ≈ 5.745`, `σ₂ = √2 ≈ 1.414`, because `λ = σ²/(n − 1)`.

Every number below comes from this example, so the formulas and the pictures agree.

## Deep reads

| Source | What it gave |
|---|---|
| [Mathematics for Machine Learning](https://mml-book.github.io/) (Deisenroth, Faisal, Ong 2020), ch. 10 | The max-variance and projection derivations, Lagrange steps, SVD link, PPCA |
| [Shlens, A Tutorial on PCA](https://arxiv.org/abs/1404.1100) | Covariance matrix as the thing to diagonalize; the four assumptions |
| [CS229 notes](https://cs229.stanford.edu/notes2022fall/main_notes.pdf), PCA section | Standardization first, variance objective, Lagrange remark |
| [Halko, Martinsson, Tropp](https://arxiv.org/abs/0909.4061) | Randomized low-rank approximation, `O(mn log k)` |
| [Wikipedia: PCA](https://en.wikipedia.org/wiki/Principal_component_analysis) | History (Pearson 1901, Hotelling 1933), properties, limitations |
| [Wikipedia: Covariance matrix](https://en.wikipedia.org/wiki/Covariance_matrix) | Correlation relation, estimation, inverse |
| [Wikipedia: Mahalanobis distance](https://en.wikipedia.org/wiki/Mahalanobis_distance) | Definition, square-root form, Gaussian connection |
| [Wikipedia: Kernel PCA](https://en.wikipedia.org/wiki/Kernel_principal_component_analysis) | Gram matrix formulation |
| [Wikipedia: NMF](https://en.wikipedia.org/wiki/Non-negative_matrix_factorization) | Frobenius and KL costs, uniqueness |
| [scikit-learn decomposition docs](https://scikit-learn.org/stable/modules/decomposition.html) | Solver choices, centering vs scaling, whiten |

## 1. Covariance, correlation and Mahalanobis

### Covariance: the inner product of centered columns

For a random vector `x ∈ Rᵖ` with mean `μ`:

```
Σ = E[(x − μ)(x − μ)ᵀ]        Σⱼₖ = Cov(xⱼ, xₖ)
```

For data, with rows as samples:

```
S = 1/(n − 1) · XᵀX          (X already centered)
```

so `Sⱼₖ` is the dot product of centered columns `j` and `k`, divided by `n − 1`. Two variables
covary positively when their centered columns point the same way. The diagonal `Sⱼⱼ` is the
variance of variable `j`; the off-diagonal is the covariance of a pair.

`n − 1` is Bessel's correction: the sample mean is estimated from the same data, so one degree
of freedom is gone and `n − 1` makes `S` unbiased. The maximum-likelihood version divides by
`n`. Eigenvectors do not change; eigenvalues scale by `n/(n − 1)`; explained variance ratios do
not change at all. ML code (MML, the SVD-based path in scikit-learn) often uses `1/n` or works
directly with singular values; statistics code uses `1/(n − 1)`. Always check which one a
library reports.

### Correlation: covariance after standardizing

```
rⱼₖ = Sⱼₖ / √(Sⱼⱼ · Sₖₖ)         R = D^(−1/2) S D^(−1/2),  D = diag(S)
```

`rⱼₖ` is the cosine of the angle between the centered columns. It lies in `[−1, 1]` and is
unitless: multiplying one variable by 1000 changes its covariance with everything, but not
its correlations. The correlation matrix is the covariance matrix of the standardized
variables `zⱼ = (xⱼ − μⱼ)/σⱼ`. That is the whole story of "PCA on the correlation matrix":
it is PCA after putting every feature on the same scale.

The two matrices answer different questions. Covariance PCA keeps the units and lets a
high-variance feature dominate. Correlation PCA gives every feature equal initial weight.
If the features are pixels, words or sensor readings of the same unit, covariance is often
right; if one column is salary and another is age, standardize or the salary column becomes
the first principal component by fiat.

### Mahalanobis: distance after whitening

```
d²(x, μ) = (x − μ)ᵀ Σ⁻¹ (x − μ)
```

This is the Euclidean distance in the metric `Σ⁻¹`, i.e. after rotating to the principal
axes and dividing each coordinate by its standard deviation:

```
Σ = V Λ Vᵀ   ⇒   d² = Σᵢ ((vᵢᵀ(x − μ))² / λᵢ) = ‖Λ^(−1/2) Vᵀ(x − μ)‖²
```

That inner vector is the **whitened** or **Mahalanobis** coordinate of `x`: the PCA score
divided by its standard deviation. In 1-D it reduces to `|z| = |x − μ|/σ`. If `Σ` is diagonal
it is the sum of squared z-scores; the off-diagonal terms are what make it different from
plain z-scoring.

For a Gaussian, `d² ~ χ²ₚ`, so `{x : d² ≤ χ²ₚ(1 − α)}` is a `1 − α` confidence ellipsoid, and
the multivariate normal density is proportional to `exp(−d²/2)`. This is why Mahalanobis is
the right distance for outlier detection and why PCA whitening makes the data look isotropic.

It is also affine-invariant: for any invertible `A`, `d²(Ax, Aμ; AΣAᵀ) = d²(x, μ; Σ)`. Euclidean
distance is not. That invariance is exactly what "account for correlation and scale" means.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Left: an ellipse tilted at 45 degrees, drawn around scattered points, labelled Sigma. Right: after whitening by Sigma to the minus one half, the same points sit in a circle, labelled identity covariance.">
<defs><marker id="p79ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">data space</text>
<text class="h" x="360" y="22" text-anchor="middle">whitened space</text>
<ellipse class="ln" cx="120" cy="130" rx="78" ry="20" transform="rotate(-45 120 130)"/>
<circle class="fa" cx="78" cy="172" r="3"/>
<circle class="fa" cx="100" cy="150" r="3"/>
<circle class="fa" cx="120" cy="130" r="3"/>
<circle class="fa" cx="140" cy="110" r="3"/>
<circle class="fa" cx="162" cy="88" r="3"/>
<circle class="fa" cx="120" cy="130" r="3"/>
<text class="mono m" x="205" y="135">Σ</text>
<path class="la" d="M240,130 H290" marker-end="url(#p79ra)"/>
<text class="s mono ac" x="265" y="118" text-anchor="middle">Σ⁻¹ᐟ²</text>
<circle class="ln" cx="360" cy="130" r="56"/>
<circle class="fo" cx="335" cy="100" r="3"/>
<circle class="fo" cx="352" cy="88" r="3"/>
<circle class="fo" cx="360" cy="130" r="3"/>
<circle class="fo" cx="374" cy="162" r="3"/>
<circle class="fo" cx="392" cy="146" r="3"/>
<circle class="fo" cx="360" cy="130" r="3"/>
<text class="mono m" x="430" y="135">I</text>
<text class="s m" x="120" y="228" text-anchor="middle">tilted, stretched</text>
<text class="s m" x="360" y="228" text-anchor="middle">round, unit variance</text>
</svg>
<figcaption>Mahalanobis distance is ordinary distance after PCA whitening: rotate by Vᵀ, then divide each axis by √λ.</figcaption>
</figure>

## 2. Mean-centering

PCA assumes the origin is the mean. If `X` is not centered, the matrix you diagonalize is the
second moment matrix, not the covariance:

```
(1/n) XᵀX = S_MLE + μμᵀ
```

The first eigenvector now maximizes `wᵀSw + (wᵀμ)²`. When the mean is far from the origin
compared with the spread, that extra term wins and the first "principal component" points at
the mean, not at the structure. The projection then mostly encodes "how far is this point from
the origin", and reconstruction with a few components is dominated by the mean offset.

Centering removes that term, and with it the ambiguity. It is a translation of the coordinate
system, which cannot change the shape of the cloud, so nothing real is lost. Reconstruct as
`x̂ = μ + W Wᵀ(x − μ)`.

Centering is not the same as scaling. Centering makes the origin the mean; scaling makes each
axis unit variance (correlation PCA). Do the first always (unless the origin is meaningful,
e.g. a physical zero in spectra), the second when units differ.

`TruncatedSVD` in scikit-learn deliberately skips centering: it is the SVD of the raw matrix,
which keeps sparse input sparse and is the right thing for LSA on tf-idf. It is not PCA, even
though the two are often spoken of together.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Left: a cloud in the first quadrant with a dashed line from the origin to its mean; the first uncentered component points at the mean. Right: the same cloud shifted so the mean is at the origin; the first component now follows the long axis of the cloud.">
<defs><marker id="p79rb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p79rc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">uncentered</text>
<text class="h" x="360" y="22" text-anchor="middle">centered</text>
<path class="gr" d="M40,220 H220"/>
<path class="gr" d="M40,220 V50"/>
<circle class="fm" cx="90" cy="180" r="4"/>
<circle class="fm" cx="120" cy="150" r="4"/>
<circle class="fm" cx="150" cy="120" r="4"/>
<circle class="fm" cx="180" cy="90" r="4"/>
<circle class="fm" cx="135" cy="105" r="4"/>
<path class="la dash" d="M40,220 L135,105" marker-end="url(#p79rb)"/>
<text class="s ac" x="75" y="150">PC1 ≈ mean</text>
<path class="gr" d="M240,220 H460"/>
<path class="gr" d="M300,220 V50"/>
<circle class="fm" cx="290" cy="190" r="4"/>
<circle class="fm" cx="320" cy="160" r="4"/>
<circle class="fm" cx="350" cy="130" r="4"/>
<circle class="fm" cx="380" cy="100" r="4"/>
<circle class="fm" cx="335" cy="115" r="4"/>
<path class="lo" d="M270,210 L410,70" marker-end="url(#p79rc)"/>
<text class="s ok" x="380" y="150">PC1 = spread</text>
<text class="s m" x="130" y="246" text-anchor="middle">origin is not the mean</text>
<text class="s m" x="350" y="246" text-anchor="middle">origin is the mean</text>
</svg>
<figcaption>Without centering the first component chases the mean; after centering it chases the spread.</figcaption>
</figure>

## 3. The covariance matrix

`S` is the object PCA diagonalizes. Its properties are worth knowing cold:

- **Symmetric:** `S = Sᵀ`, because `Cov(xⱼ, xₖ) = Cov(xₖ, xⱼ)`.
- **Positive semidefinite:** `wᵀSw = Var(wᵀx) ≥ 0` for every `w`. All eigenvalues are `≥ 0`.
- **Diagonal = variances; off-diagonal = covariances.**
- **Trace = total variance:** `tr(S) = Σᵢ λᵢ`.
- **Determinant = generalized variance:** `det(S) = Πᵢ λᵢ`; it is the squared volume of the covariance ellipsoid.
- **Rank ≤ min(n − 1, p):** with `n` samples you cannot estimate more than `n − 1` directions.
- **Spectral decomposition:** `S = V Λ Vᵀ`, `V` orthogonal, `Λ` diagonal with `λ₁ ≥ … ≥ λₚ ≥ 0`.
- **Inverse = precision matrix:** `S⁻¹ = V Λ⁻¹ Vᵀ`; it appears in the Gaussian density, in Mahalanobis distance, in Gaussian graphical models (a zero entry means conditional independence).
- **Condition number:** `κ = λ₁/λₚ`. Large `κ` means the inverse is numerically fragile; truncating small eigenvalues is a form of regularization.

Two practical corollaries. First, `S` is singular whenever `p > n − 1` or two features are
collinear; use a pseudo-inverse or shrinkage instead of `inv(S)`. Second, the eigenvector
sign is arbitrary (`v` and `−v` are both valid); libraries do not agree on it, so compare
subspaces, not individual vectors.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A covariance ellipse for the example: a long axis labelled lambda one equals 6.6 and a short perpendicular axis labelled lambda two equals 0.4. Six points lie near the long axis.">
<defs><marker id="p79rd" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p79re" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">covariance ellipse: S = [[3.5, 3.1], [3.1, 3.5]]</text>
<path class="gr" d="M30,230 H430"/>
<path class="gr" d="M150,250 V50"/>
<ellipse class="ln" cx="150" cy="150" rx="64" ry="16" transform="rotate(-45 150 150)"/>
<path class="la" d="M150,150 L181,119" marker-end="url(#p79re)"/>
<path class="la" d="M150,150 L161,161" marker-end="url(#p79re)"/>
<text class="s mono ac" x="195" y="112">λ₁ = 6.6  (94.3%)</text>
<text class="s mono ac" x="170" y="178">λ₂ = 0.4  (5.7%)</text>
<circle class="fm" cx="87.5" cy="212.5" r="3.5"/>
<circle class="fm" cx="112.5" cy="162.5" r="3.5"/>
<circle class="fm" cx="137.5" cy="187.5" r="3.5"/>
<circle class="fm" cx="162.5" cy="112.5" r="3.5"/>
<circle class="fm" cx="187.5" cy="137.5" r="3.5"/>
<circle class="fm" cx="212.5" cy="87.5" r="3.5"/>
<text class="s m" x="260" y="150">axes = eigenvectors</text>
<text class="s m" x="260" y="170">lengths = √λ</text>
<text class="s m" x="260" y="190">area = π·√det(S)</text>
<text class="s m" x="30" y="264">each axis is a direction; its squared length is the variance along it</text>
</svg>
<figcaption>The covariance matrix draws an ellipse: eigenvectors give the axes, eigenvalues give the squared lengths.</figcaption>
</figure>

## 4. Variance along a direction

For a unit vector `w`, the score is `y = wᵀx` and

```
Var(y) = wᵀ Σ w
```

This single line is the engine of PCA. If `Σ = Σᵢ λᵢ vᵢvᵢᵀ` and `w = Σᵢ cᵢvᵢ`, then

```
wᵀΣw = Σᵢ cᵢ² λᵢ,   with Σᵢ cᵢ² = ‖w‖² = 1
```

so the variance along `w` is a weighted average of the eigenvalues, with weights that are the
squared cosines of the angles between `w` and each eigenvector. It is smallest at `w = vₚ`
(value `λₚ`) and largest at `w = v₁` (value `λ₁`). The ratio `wᵀΣw / wᵀw` is the **Rayleigh
quotient**; the min–max theorem says its stationary values are exactly the eigenvalues.

This also explains why `λᵢ` is called the variance explained by component `i`: it is the
variance of the data projected onto `vᵢ`.

## 5. PCA: finding the best angle

Picture a cloud of points and a line through its center. Rotate the line. The projections onto
the line spread out most when the line points along the long axis of the cloud. That angle is
the first principal component. The second component is the best angle perpendicular to the
first, and so on.

There are two equivalent ways to say "best", and they agree:

1. **Maximize the variance of the projection.** Keep the directions where the data still
   looks spread out.
2. **Minimize the squared reconstruction error.** For each point, the projection is its
   shadow on the line; the error is the perpendicular distance. The line that minimizes the
   total squared distance is the same line.

The equivalence is one line of algebra. For centered `x` and an orthonormal `W`:

```
E‖x − WWᵀx‖² = E‖x‖² − E‖Wᵀx‖²
             = tr(S)   − tr(WᵀSW)
```

`tr(S)` is fixed, so minimizing the left side is maximizing `tr(WᵀSW)`, the retained variance.
The discarded variance is `Σᵢ₌M₊₁ λᵢ`; this is also the exact best rank-`M` approximation error
(Eckart–Young).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Six centered points around a line at 45 degrees. Dashed perpendicular segments drop from each point to its projection on the line. The projections spread far along the line, which is the same as saying the squared residuals are small.">
<defs><marker id="p79rf" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">project on w: keep wᵀx, drop the rest</text>
<path class="gr" d="M40,240 H440"/>
<path class="gr" d="M240,260 V40"/>
<path class="lo" d="M70,230 L230,70" marker-end="url(#p79rf)"/>
<text class="s ok" x="236" y="66">w</text>
<circle class="fa" cx="87.5" cy="212.5" r="4"/>
<circle class="fa" cx="112.5" cy="162.5" r="4"/>
<circle class="fa" cx="137.5" cy="187.5" r="4"/>
<circle class="fa" cx="162.5" cy="112.5" r="4"/>
<circle class="fa" cx="187.5" cy="137.5" r="4"/>
<circle class="fa" cx="212.5" cy="87.5" r="4"/>
<path class="ln dash" d="M112.5,162.5 L125,175"/>
<path class="ln dash" d="M137.5,187.5 L125,175"/>
<path class="ln dash" d="M162.5,112.5 L175,125"/>
<path class="ln dash" d="M187.5,137.5 L175,125"/>
<circle class="fo" cx="87.5" cy="212.5" r="3"/>
<circle class="fo" cx="125" cy="175" r="3"/>
<circle class="fo" cx="125" cy="175" r="3"/>
<circle class="fo" cx="175" cy="125" r="3"/>
<circle class="fo" cx="175" cy="125" r="3"/>
<circle class="fo" cx="212.5" cy="87.5" r="3"/>
<text class="s mono" x="146" y="204">x</text>
<text class="s mono ok" x="180" y="140">wᵀx</text>
<text class="s m" x="20" y="270">max variance of the green dots = min total squared length of the dashed segments</text>
</svg>
<figcaption>Projecting on w keeps the green scores and pays the dashed residuals; the best w makes the scores as spread out as possible.</figcaption>
</figure>

## 6. The PCA optimization problem

For one component:

```
maximize   wᵀ S w
subject to wᵀ w = 1
```

The constraint is not cosmetic. Without it, scaling `w` up scales the objective by the square of the scale, and the maximum is infinite. `wᵀw = 1` says "direction only".

For `M` components, stack them as columns of `W ∈ Rᵖˣᴹ`:

```
maximize   tr(Wᵀ S W)
subject to Wᵀ W = I_M
```

The solution is any orthonormal basis of the top-`M` eigenspace of `S`; the maximum value is
`λ₁ + … + λ_M`. If eigenvalues repeat, the subspace is unique but the individual components
are not. Greedy deflation (find the first, remove it, find the next) gives the same subspace:
after subtracting `λ₁v₁v₁ᵀ`, the top eigenvector of the residual is `v₂`.

## 7. Lagrange multipliers

The constrained problem in section 6 is solved by turning it into an unconstrained one. For
one component:

```
L(w, λ) = wᵀ S w − λ(wᵀ w − 1)
∂L/∂w  = 2S w − 2λ w = 0     ⇒     S w = λ w
∂L/∂λ  = wᵀ w − 1     = 0     ⇒     wᵀ w = 1
```

The stationary condition is exactly the eigenvalue equation. Left-multiplying by `wᵀ` gives

```
wᵀ S w = λ wᵀ w = λ
```

so the multiplier is the variance along `w`, and the best choice is the eigenvector with the
largest `λ`. The same computation for `M` components with `WᵀW = I` uses a symmetric matrix of
multipliers `Λ`:

```
L = tr(WᵀSW) − tr(Λ(WᵀW − I))
∂L/∂W = 2SW − 2WΛ = 0     ⇒     S W = W Λ
```

`Λ` is diagonal at a solution (multiply by `Wᵀ`), and the maximum picks the `M` largest
eigenvalues. This "constraint → Lagrangian → eigenproblem" pattern repeats all over the book:
LDA, CCA, spectral clustering, the SVM dual, and the variational bound for PPCA all end in
some generalized eigenproblem.

A sanity check on second-order conditions: the Hessian in `w` is `2(S − λI)`. At `λ = λ₁`,
`S − λ₁I ⪯ 0` because every other eigenvalue is smaller, so it is a maximum. At `λ = λ₂`, the
direction `v₁` is feasible (orthogonal to `v₂`) and has a larger value, so it is a saddle, not
a maximum.

## 8. PCA from SVD

Eigendecomposing `S` is fine for small `p`, but forming `XᵀX` squares the condition number:
`κ(XᵀX) = κ(X)²`. The SVD works directly on `X` and handles rectangular matrices, so it is
the numerically preferred route. With `X` centered (`n × p`), thin SVD:

```
X = U Σ Vᵀ        U: n × r,  Σ: r × r,  V: p × r,  r = rank(X)
```

Then

```
S = XᵀX/(n − 1) = V Σ² Vᵀ/(n − 1)
⇒  V are the PC directions,  λᵢ = σᵢ²/(n − 1)
```

The **scores** are `T = X V = U Σ`, and `Cov(T) = Σ²/(n − 1) = diag(λ)`. Reconstruction is
`X̂ = T Vᵀ = U_M Σ_M V_Mᵀ`, the truncated SVD, which Eckart–Young says is the best rank-`M`
approximation in Frobenius and spectral norm.

Three practical consequences:

- **Never form `XᵀX` if you can avoid it.** Use `np.linalg.svd(Xc, full_matrices=False)`.
- **When `p ≫ n`, flip the problem.** The nonzero eigenvalues of `XXᵀ` (an `n × n` Gram matrix) equal those of `XᵀX` (a `p × p` matrix). Compute the small one, then recover `V = XᵀUΣ⁻¹`. Cost drops from `O(p³)` to `O(n²p)`. MML §10.5 calls this the high-dimensional trick; it is also why kernel PCA is natural: the kernel matrix is the Gram matrix.
- **SVD does not center.** You must subtract the mean first. `TruncatedSVD` is the exception by design, for sparse data.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="The centered data matrix X of shape 6 by 2 equals U of shape 6 by 2 times Sigma of shape 2 by 2 times V transpose of shape 2 by 2. Sigma holds singular values root 33 and root 2. The scores T equal U Sigma, and lambda equals sigma squared over n minus one gives 6.6 and 0.4.">
<text class="h" x="20" y="20">PCA through the SVD (n = 6, p = 2)</text>
<text class="mono s m" x="55" y="36" text-anchor="middle">X</text>
<rect class="bx" x="30" y="42" width="20" height="20"/><rect class="bx" x="50" y="42" width="20" height="20"/>
<rect class="bx" x="30" y="62" width="20" height="20"/><rect class="bx" x="50" y="62" width="20" height="20"/>
<rect class="bx" x="30" y="82" width="20" height="20"/><rect class="bx" x="50" y="82" width="20" height="20"/>
<rect class="bx" x="30" y="102" width="20" height="20"/><rect class="bx" x="50" y="102" width="20" height="20"/>
<rect class="bx" x="30" y="122" width="20" height="20"/><rect class="bx" x="50" y="122" width="20" height="20"/>
<rect class="bx" x="30" y="142" width="20" height="20"/><rect class="bx" x="50" y="142" width="20" height="20"/>
<text class="s mono m" x="50" y="180" text-anchor="middle">n × p</text>
<text class="l" x="90" y="100" text-anchor="middle">=</text>
<text class="mono s m" x="125" y="36" text-anchor="middle">U</text>
<rect class="bxa" x="110" y="42" width="20" height="20"/><rect class="bxa" x="130" y="42" width="20" height="20"/>
<rect class="bxa" x="110" y="62" width="20" height="20"/><rect class="bxa" x="130" y="62" width="20" height="20"/>
<rect class="bxa" x="110" y="82" width="20" height="20"/><rect class="bxa" x="130" y="82" width="20" height="20"/>
<rect class="bxa" x="110" y="102" width="20" height="20"/><rect class="bxa" x="130" y="102" width="20" height="20"/>
<rect class="bxa" x="110" y="122" width="20" height="20"/><rect class="bxa" x="130" y="122" width="20" height="20"/>
<rect class="bxa" x="110" y="142" width="20" height="20"/><rect class="bxa" x="130" y="142" width="20" height="20"/>
<text class="s mono m" x="130" y="180" text-anchor="middle">n × r</text>
<text class="l" x="170" y="100" text-anchor="middle">·</text>
<text class="mono s m" x="200" y="36" text-anchor="middle">Σ</text>
<rect class="bxw" x="190" y="42" width="20" height="20"/><rect class="bx" x="210" y="42" width="20" height="20"/>
<rect class="bx" x="190" y="62" width="20" height="20"/><rect class="bxw" x="210" y="62" width="20" height="20"/>
<text class="s mono" x="200" y="57" text-anchor="middle">σ₁</text>
<text class="s mono" x="220" y="77" text-anchor="middle">σ₂</text>
<text class="s mono m" x="210" y="180" text-anchor="middle">r × r</text>
<text class="l" x="250" y="100" text-anchor="middle">·</text>
<text class="mono s m" x="290" y="36" text-anchor="middle">Vᵀ</text>
<rect class="bxo" x="270" y="42" width="20" height="20"/><rect class="bxo" x="290" y="42" width="20" height="20"/>
<rect class="bxo" x="270" y="62" width="20" height="20"/><rect class="bxo" x="290" y="62" width="20" height="20"/>
<text class="s mono m" x="290" y="180" text-anchor="middle">r × p</text>
<text class="s mono ok" x="330" y="52">rows of Vᵀ = PCs</text>
<text class="s mono ok" x="330" y="72">T = UΣ = X V</text>
<text class="s mono ac" x="330" y="100">λ = σ² / (n − 1)</text>
<text class="s mono ac" x="330" y="120">λ₁ = 33/5 = 6.6</text>
<text class="s mono ac" x="330" y="140">λ₂ = 2/5 = 0.4</text>
</svg>
<figcaption>The SVD factors the centered data; the right singular vectors are the principal axes and the squared singular values, scaled by n − 1, are the eigenvalues.</figcaption>
</figure>

## 9. Choosing k

There is no single correct `k`; it depends on what the components are for.

- **Explained variance ratio** `rᵢ = λᵢ / Σⱼλⱼ`: keep enough components for 90–95%. Easy, but it rewards high-variance noise.
- **Scree plot**: plot `λᵢ` against `i` and look for the elbow (Cattell 1966). Subjective; there can be several elbows.
- **Kaiser rule**: keep `λᵢ > 1`. Only meaningful on the correlation matrix, where the average eigenvalue is exactly 1.
- **Parallel analysis**: compare against eigenvalues of random data of the same shape; keep components above the random curve. More reliable than the elbow.
- **Reconstruction error**: plot `Σᵢ₌ₖ₊₁ λᵢ`; pick where the curve flattens.
- **Downstream task**: cross-validate the classifier or regressor that consumes the components. The best compression is not always the best representation for the task.
- **Visualization**: `k = 2` or `3` by definition.

The same choices recur in factor analysis and clustering, where they are just as contested.

## 10. Relatives

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="A family map with PCA in the middle. Arrows group variants by what they fix: scale and data size (incremental, randomized), nonlinearity (kernel PCA, t-SNE and UMAP, autoencoder), probabilistic models (PPCA, factor analysis, ICA), structure (sparse, robust, NMF), supervision (LDA, PLS), two blocks (CCA), count data (correspondence analysis) and distances (MDS).">
<defs><marker id="p79rg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="180" y="176" width="120" height="40" rx="6"/>
<text class="h" x="240" y="201" text-anchor="middle">PCA</text>
<rect class="bx" x="20" y="20" width="130" height="34" rx="5"/><text class="s" x="85" y="42" text-anchor="middle">incremental PCA</text>
<rect class="bx" x="170" y="20" width="130" height="34" rx="5"/><text class="s" x="235" y="42" text-anchor="middle">randomized PCA</text>
<rect class="bx" x="320" y="20" width="140" height="34" rx="5"/><text class="s" x="390" y="42" text-anchor="middle">kernel PCA</text>
<rect class="bx" x="20" y="100" width="130" height="34" rx="5"/><text class="s" x="85" y="122" text-anchor="middle">t-SNE / UMAP</text>
<rect class="bx" x="330" y="100" width="130" height="34" rx="5"/><text class="s" x="395" y="122" text-anchor="middle">autoencoder</text>
<rect class="bx" x="20" y="250" width="130" height="34" rx="5"/><text class="s" x="85" y="272" text-anchor="middle">probabilistic PCA</text>
<rect class="bx" x="170" y="250" width="130" height="34" rx="5"/><text class="s" x="235" y="272" text-anchor="middle">factor analysis</text>
<rect class="bx" x="320" y="250" width="140" height="34" rx="5"/><text class="s" x="390" y="272" text-anchor="middle">ICA</text>
<rect class="bx" x="20" y="330" width="130" height="34" rx="5"/><text class="s" x="85" y="352" text-anchor="middle">sparse / robust PCA</text>
<rect class="bx" x="170" y="330" width="130" height="34" rx="5"/><text class="s" x="235" y="352" text-anchor="middle">NMF</text>
<rect class="bx" x="320" y="330" width="140" height="34" rx="5"/><text class="s" x="390" y="352" text-anchor="middle">LDA / CCA / PLS</text>
<path class="ln" d="M150,37 V176 H180" marker-end="url(#p79rg)"/>
<path class="ln" d="M235,54 V176" marker-end="url(#p79rg)"/>
<path class="ln" d="M390,54 V176 H300" marker-end="url(#p79rg)"/>
<path class="ln" d="M85,134 V176 H180" marker-end="url(#p79rg)"/>
<path class="ln" d="M395,134 V176 H300" marker-end="url(#p79rg)"/>
<path class="ln" d="M85,250 V216 H180" marker-end="url(#p79rg)"/>
<path class="ln" d="M235,250 V216" marker-end="url(#p79rg)"/>
<path class="ln" d="M390,250 V216 H300" marker-end="url(#p79rg)"/>
<path class="ln" d="M85,330 V216 H180" marker-end="url(#p79rg)"/>
<path class="ln" d="M235,330 V216" marker-end="url(#p79rg)"/>
<path class="ln" d="M390,330 V216 H300" marker-end="url(#p79rg)"/>
</svg>
<figcaption>Every relative keeps PCA's rotate-and-keep core but changes one assumption: data size, nonlinearity, noise model, sparsity, supervision, or input type.</figcaption>
</figure>

### Kernel PCA

Map `x → Φ(x)` into a high-dimensional feature space and run PCA there, without ever
computing `Φ`. The kernel matrix `Kᵢⱼ = k(xᵢ, xⱼ) = Φ(xᵢ)ᵀΦ(xⱼ)` plays the role of the Gram
matrix `XXᵀ`. Center it in feature space with `H = I − (1/N)11ᵀ`:

```
K_c = H K H
K_c αₖ = λₖ αₖ
tₖ(x) = Σᵢ αₖᵢ k_c(x, xᵢ)      (α normalized so αₖᵀ K_c αₖ = 1)
```

Common kernels: RBF `exp(−γ‖x − y‖²)`, polynomial `(xᵀy + c)^d`, linear (which is PCA).
Cost is `O(N²)` memory and `O(N³)` for a full eigendecomposition (`O(N²k)` with ARPACK),
which is why Nyström approximations exist for large `N`. The catch: there is no explicit
projection matrix in input space, and mapping a point back (the pre-image problem) is hard.
[Schölkopf, Smola & Müller 1998]

### Incremental PCA

For data that does not fit in memory, or a stream. Process batches and update the SVD of the
accumulated matrix instead of recomputing it: constant memory `O(k·p)`, one pass, and
`partial_fit` in scikit-learn. It is approximate and less numerically stable than a full SVD,
but it is the difference between "runs" and "does not run" on a 100 GB matrix.

### Randomized PCA

If you only need the top `k` components of a huge matrix, sketch it: draw a random
`Ω ∈ Rⁿˣ⁽ᵏ⁺ᵖ⁾`, form `Y = XΩ`, get an orthonormal basis `Q = qr(Y)`, then solve the small
problem `QᵀX = U'ΣVᵀ` and set `U = QU'`. With power iterations for slowly decaying spectra,
the error is close to the best rank-`k` approximation with high probability, and the cost is
`O(mn log k)` instead of `O(mnk)` for dense input. [Halko, Martinsson & Tropp 2011] This is
what `svd_solver="randomized"` does in scikit-learn.

### Probabilistic PCA (PPCA)

A latent variable model:

```
z ~ N(0, I_M)
x | z ~ N(W z + μ, σ² I_p)
⇒ x ~ N(μ, W Wᵀ + σ² I_p)
```

The MLE `W` spans the same subspace as the top-`M` PCA eigenvectors (up to an orthogonal
rotation), and `σ²` is the average of the discarded eigenvalues. When `σ² → 0` it reduces to
PCA. The payoff is a likelihood: model selection, EM with missing data, sampling, mixtures of
PPCA, and a Bayesian extension. [Tipping & Bishop 1999; MML §10.7]

### Sparse PCA

Add a cardinality or `ℓ₁` penalty to the loadings:

```
max vᵀ S v   subject to ‖v‖₂ = 1,  ‖v‖₀ ≤ k
```

Non-convex (the `ℓ₀` ball is not convex); solved by elastic-net relaxations with deflation,
thresholding, or semidefinite relaxations. Sparse loadings are easier to name and explain,
at the cost of explained variance. [Zou, Hastie & Tibshirani 2006]

### Robust PCA

Model the matrix as low rank plus sparse gross errors, `M = L + S`, and solve the convex
program

```
min ‖L‖_* + λ‖S‖₁   subject to L + S = M
```

(`‖·‖_*` = nuclear norm, the `ℓ₁` of singular values). Under incoherence of `L` and
sparsity of `S`, it recovers both exactly. Applications: video background subtraction
(stationary background = low rank, moving objects = sparse), image denoising, and
anomaly detection. [Candès, Li, Ma & Wright 2011] This is different from "robust
statistics" for PCA, which usually means estimating the covariance matrix with outlier
resistance.

### NMF

Factor a nonnegative matrix `V ≈ W H` with `W, H ≥ 0` (`V` is `p × n`, `W` is `p × k`, `H` is
`k × n`). Because nothing is negative, there is no cancellation: the reconstruction is an
additive combination of parts, which is why NMF is described as parts-based and PCA as
wholes-based. Two standard costs are Frobenius `‖V − WH‖_F²` and the generalized KL
divergence `D(V‖WH) = Σ (V log(V/WH) − V + WH)`. Lee and Seung's multiplicative updates
descend both; the problem is non-convex with local minima, and the factorization is not
unique (only up to scaling, permutation, and more). [Lee & Seung 1999] Topics in a document
matrix and notes in a spectrogram are the canonical examples.

### ICA

Independent component analysis looks for a linear transform `y = Wx` whose outputs are as
statistically independent as possible, given the model `x = A s` with independent,
non-Gaussian sources `s`. PCA only removes second-order correlation; ICA uses higher-order
statistics (negentropy, kurtosis, likelihood). It is usually run after whitening (which PCA
provides), and it still cannot recover the order or the scale of the sources. The classic
example is the cocktail-party problem: several microphones, several speakers, no labels.
[Hyvärinen, Karhunen & Oja 2001]

### Factor analysis

```
x = Λ f + ε,   f ~ N(0, I_k),   ε ~ N(0, Ψ),   Ψ diagonal
⇒ Cov(x) = Λ Λᵀ + Ψ
```

Each variable gets its own noise variance `Ψᵢ`, unlike PCA (which lumps noise into the components)
and unlike PPCA (which uses one shared `σ²`). The factors are identifiable only up to an
orthogonal rotation, so they are usually rotated for interpretability (varimax). Estimation is
iterative (ML via EM), not just an eigendecomposition. It is the older cousin PCA is often
confused with in social science.

### LDA

Linear discriminant analysis is the supervised counterpart. Maximize between-class scatter
relative to within-class scatter:

```
J(w) = wᵀ S_B w / wᵀ S_W w     ⇒     S_B w = λ S_W w
```

a generalized eigenproblem with at most `C − 1` nonzero directions for `C` classes. PCA asks
"where does the data spread?"; LDA asks "where do the classes separate?". A direction with
small variance but perfect class separation is invisible to PCA and central to LDA.

### CCA

Canonical correlation analysis takes two blocks `X ∈ Rⁿˣᵖ`, `Y ∈ Rⁿˣq` and finds directions
`a, b` maximizing `corr(Xa, Yb)`. It is a generalized eigenproblem, equivalently the SVD of
the normalized cross-covariance `Σ_xx^(−1/2) Σ_xy Σ_yy^(−1/2)`; the singular values are the
canonical correlations. PCA is the one-block version of the same generalized-eigenproblem
pattern. Used for cross-modal matching and for comparing neural representations.

### Correspondence analysis

PCA for contingency tables. Subtract the independence estimate from the table, scale rows
and columns by their marginals, and SVD the result:

```
S = D_r^(−1/2) (P − r cᵀ) D_c^(−1/2) = U Σ Vᵀ
inertia = Σ σᵢ² = χ²/n
```

Row and column coordinates give a biplot of a table of counts. Multiple correspondence
analysis applies it to indicator matrices (survey data, categorical features) and is
essentially PCA of the indicator matrix with a particular scaling.

### MDS

Multidimensional scaling takes only pairwise dissimilarities and finds coordinates that
preserve them. Classical (Torgerson) MDS double-centers the squared distance matrix,

```
B = −½ J D² J,   J = I − (1/n)11ᵀ
B = Q Λ Qᵀ      ⇒     coordinates X = Q₊ Λ₊^(1/2)
```

and then `B` is the Gram matrix of the coordinates (the covariance up to the factor `n − 1`)
if `D` came from Euclidean distances. So classical MDS on Euclidean distances *is* PCA, up
to rotation. Non-metric MDS
generalizes to arbitrary dissimilarities by fitting a monotone relation, minimizing stress.

### t-SNE and UMAP

Neither is PCA, but both are where people go when PCA's linear picture is not enough.
t-SNE turns distances into neighbor probabilities `pᵢⱼ`, models the low-dimensional layout
with a Student-t kernel `qᵢⱼ`, and minimizes `KL(P‖Q)` by gradient descent. UMAP builds a
fuzzy nearest-neighbor graph and optimizes a low-dimensional layout by cross-entropy. Both
preserve local neighborhoods well and global distances poorly: cluster sizes, gaps, and
axes in a t-SNE or UMAP plot are not reliable. Use them to look, not to measure.

### Autoencoders

A linear undercomplete autoencoder with squared error learns the same subspace as PCA
(Baldi & Hornik 1989): encoder `f(x) = Wᵀx`, decoder `g(z) = Wz`, and the optimum `W` spans
the top principal subspace (not necessarily the eigenvectors, because there is no
orthogonality constraint). Nonlinear activations turn it into a manifold learner; denoising,
sparsity, and variational variants add different priors. PCA is the closed-form special case.

### Eigenfaces and PCR

Eigenfaces is PCA on face images: the top components look like ghostly faces, and
recognition is nearest-neighbor in the component space [Turk & Pentland 1991]. Principal
component regression (PCR) regresses `y` on the top PC scores instead of the raw features;
it stabilizes regression under multicollinearity but can throw away a low-variance direction
that predicts `y` well. Partial least squares (PLS) fixes that by choosing components that
maximize covariance with `y` instead of variance of `X` alone.

## 11. Limits and gotchas

- **Linearity.** PCA only sees linear correlations. A circle has zero x–y covariance and equal eigenvalues: PCA sees an isotropic blob and misses the ring. Use kernel PCA, UMAP, or an autoencoder.
- **Scale.** A feature measured in millimeters will dominate one in meters. Standardize when units differ; think twice when they do not.
- **Outliers.** The sample covariance is a quadratic function of the data; one bad point can rotate the first component. Use robust covariance, robust PCA, or clean first.
- **Mean-centering is not optional** for the covariance interpretation. Uncentered PCA is a different objective.
- **Sign and rotation are not identified.** `v` and `−v` are equally valid; repeated eigenvalues give an arbitrary basis. Compare subspaces (principal angles), not vectors.
- **Interpretability.** Components are linear combinations of everything. Sparse PCA or a rotation helps, at a cost.
- **High variance is not signal.** PCA keeps directions of maximum variance, which may be noise. Cross-validate the downstream task.
- **`p ≫ n`.** The sample covariance has rank at most `n − 1`; many eigenvalues are zero and the inverse does not exist. Use SVD, shrinkage (Ledoit–Wolf), PPCA, or regularization.
- **Numerical conditioning.** Form `XᵀX` only when you must; SVD of `X` is safer.
- **Missing data.** Standard PCA needs a complete matrix. Use PPCA/EM, iterative imputation, or a masked loss.
- **Categorical data.** PCA on one-hot columns is not correspondence analysis; use CA/MCA for counts.
- **PCA is not a classifier.** It is unsupervised and can discard exactly the direction that separates classes.
- **Non-Gaussian data.** PCA is optimal for second-order structure only; it does not find independent sources (ICA does).

## 12. Code

PCA by hand, six lines, and the check against the library:

```python
import numpy as np
from sklearn.decomposition import PCA

X = np.array([[1, 1], [2, 3], [3, 2], [4, 5], [5, 4], [6, 6]], float)
Xc = X - X.mean(axis=0)
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)   # centered SVD
lam = s**2 / (len(X) - 1)                            # covariance eigenvalues
T = U * s                                           # scores = Xc @ Vt.T
print(lam, lam / lam.sum())                          # [6.6 0.4] [0.943 0.057]

p = PCA(n_components=2).fit(X)
print(np.allclose(p.explained_variance_, lam))       # True
print(np.allclose(np.abs(p.components_), np.abs(Vt)))  # True up to sign
```

## Sources

- Deisenroth, Faisal & Ong (2020). *Mathematics for Machine Learning*. Cambridge University Press. <https://mml-book.github.io/>
- Shlens, J. (2014). *A Tutorial on Principal Component Analysis*. arXiv:1404.1100. <https://arxiv.org/abs/1404.1100>
- Halko, N., Martinsson, P.-G. & Tropp, J. A. (2011). *Finding Structure with Randomness*. SIAM Review 53(2), 217–288. <https://doi.org/10.1137/090771806>
- Pearson, K. (1901). *On lines and planes of closest fit to systems of points in space*. Philosophical Magazine 2(11), 559–572. <https://doi.org/10.1080/14786440109462720>
- Hotelling, H. (1933). *Analysis of a complex of statistical variables into principal components*. Journal of Educational Psychology 24, 417–441, 498–520. <https://doi.org/10.1037/h0071325>
- Eckart, C. & Young, G. (1936). *The approximation of one matrix by another of lower rank*. Psychometrika 1(3), 211–218. <https://doi.org/10.1007/BF02288367>
- Mahalanobis, P. C. (1936). *On the generalised distance in statistics*. Proceedings of the National Institute of Sciences of India 2(1), 49–55.
- Jolliffe, I. T. & Cadima, J. (2016). *Principal component analysis: a review and recent developments*. Phil. Trans. R. Soc. A 374, 20150202. <https://doi.org/10.1098/rsta.2015.0202>
- Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
- Schölkopf, B., Smola, A. & Müller, K.-R. (1998). *Nonlinear component analysis as a kernel eigenvalue problem*. Neural Computation 10(5), 1299–1319. <https://doi.org/10.1162/089976698300017467>
- Tipping, M. E. & Bishop, C. M. (1999). *Probabilistic principal component analysis*. JRSS-B 61(3), 611–622. <https://doi.org/10.1111/1467-9868.00196>
- Zou, H., Hastie, T. & Tibshirani, R. (2006). *Sparse principal component analysis*. JCGS 15(2), 265–286. <https://doi.org/10.1198/106186006X113430>
- Candès, E. J., Li, X., Ma, Y. & Wright, J. (2011). *Robust principal component analysis?* Journal of the ACM 58(3), 11. <https://doi.org/10.1145/1970392.1970395>
- Lee, D. D. & Seung, H. S. (1999). *Learning the parts of objects by non-negative matrix factorization*. Nature 401, 788–791. <https://doi.org/10.1038/44565>
- McInnes, L., Healy, J. & Melville, J. (2018). *UMAP: Uniform Manifold Approximation and Projection*. arXiv:1802.03426. <https://arxiv.org/abs/1802.03426>
- van der Maaten, L. & Hinton, G. (2008). *Visualizing data using t-SNE*. JMLR 9, 2579–2605.
- Baldi, P. & Hornik, K. (1989). *Neural networks and principal component analysis*. Neural Networks 2(1), 53–58.
- Turk, M. & Pentland, A. (1991). *Eigenfaces for recognition*. Journal of Cognitive Neuroscience 3(1), 71–86.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. (Ch. 12)
- Murphy, K. P. (2012). *Machine Learning: A Probabilistic Perspective*. MIT Press.
- scikit-learn: <https://scikit-learn.org/stable/modules/decomposition.html>
- Wikipedia: [PCA](https://en.wikipedia.org/wiki/Principal_component_analysis), [Covariance matrix](https://en.wikipedia.org/wiki/Covariance_matrix), [Mahalanobis distance](https://en.wikipedia.org/wiki/Mahalanobis_distance), [Kernel PCA](https://en.wikipedia.org/wiki/Kernel_principal_component_analysis), [NMF](https://en.wikipedia.org/wiki/Non-negative_matrix_factorization)
