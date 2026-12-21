# 123 — Regularization toolkit

**Part:** 04 Classical Machine Learning > Generalization: Bias–Variance, Regularization & Optimization
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Regularization** is any change to a learning algorithm that reduces test error, possibly at the cost of higher training error (Goodfellow, Bengio & Courville, [Deep Learning, ch. 7](https://www.deeplearningbook.org/contents/regularization.html)). It is the practical answer to "my model fits the training set and still gets the new data wrong".

The linear-model toolkit is the cleanest place to see it, because every member is a closed-form or convex problem:

- **Ridge** (L2 penalty) shrinks coefficients smoothly toward zero.
- **Lasso** (L1 penalty) shrinks and sets some coefficients exactly to zero.
- **Elastic net** mixes both, to keep lasso's selection while handling correlated features.
- **Weight decay** is the same L2 idea expressed as an optimizer step.
- **Early stopping** limits how far training travels, which acts like L2.
- **Dropout** injects multiplicative noise, which acts like an adaptive L2 penalty.

One idea runs through all of them: **restrict the effective capacity of the hypothesis class** so the fit cannot chase noise. This note builds the geometry first, then each member of the toolkit.

---

## 1. Regularization: geometry, not hand-waving

### The objective

Almost every regularized estimator solves

```
minimize   L(θ)  +  λ · Ω(θ)
```

where `L` is the training loss, `Ω` a penalty that is large for "complex" θ, and `λ ≥ 0` the strength. For a linear model with squared error and a coefficient penalty:

```
J(β) = ‖y − Xβ‖²  +  λ ‖β‖_q^q
```

- `q = 2` → ridge.
- `q = 1` → lasso.
- `q = 1` and `q = 2` together → elastic net.

### The constrained twin

For every `λ` there is a budget `t` such that the penalized problem and

```
minimize   ‖y − Xβ‖²      subject to   Ω(β) ≤ t
```

have the same solution (convex problem, Lagrangian duality: the penalty is the multiplier on the constraint). This twin is where the intuition lives. The loss is a bowl with elliptical level sets centered at the unconstrained optimum `β̂` (the least-squares fit). The constraint is a shape around the origin. The solution is the point where the smallest loss ellipse touches the constraint shape.

### Why corners matter

Two dimensions make the whole story visible ([ESL §3.4.2, Fig. 3.11](https://hastie.su.domains/ElemStatLearn/)):

- The **L2** constraint `β₁² + β₂² ≤ t` is a **circle**. Its boundary is smooth, so the touching point can be anywhere; both coordinates are generically nonzero.
- The **L1** constraint `|β₁| + |β₂| ≤ t` is a **diamond**. Its extreme points are on the axes, at `(t, 0)` and `(0, t)`. An ellipse that touches the diamond generically touches it at a **corner**, where one coordinate is exactly zero.

That is the entire reason lasso selects and ridge does not: it is the geometry of the constraint, not a trick of the solver.

<figure class="dg">
<svg viewBox="0 0 440 480" role="img" aria-label="Two panels. Top: L2 constraint is a circle, and a residual-sum-of-squares ellipse touches it at a smooth point where both coefficients are nonzero. Bottom: L1 constraint is a diamond, and the ellipse touches it at a corner on the horizontal axis, where the second coefficient is exactly zero.">
<text class="h" x="20" y="24">L2 ball: smooth boundary, no zeros</text>
<circle class="la" cx="140" cy="140" r="60"/>
<ellipse class="ln" cx="225" cy="85" rx="65" ry="41" transform="rotate(58 225 85)"/>
<ellipse class="ln" cx="225" cy="85" rx="45" ry="28" transform="rotate(58 225 85)"/>
<ellipse class="ln" cx="225" cy="85" rx="30" ry="19" transform="rotate(58 225 85)"/>
<circle class="fa" cx="190" cy="107" r="4"/>
<text class="s" x="222" y="70">OLS</text>
<text class="s m" x="30" y="230">β₁² + β₂² ≤ t</text>
<text class="s" x="170" y="245">tangent: β₁, β₂ ≠ 0</text>
<text class="h" x="20" y="290">L1 ball: corners on the axes</text>
<path class="la" d="M140,310 L200,370 L140,430 L80,370 Z"/>
<ellipse class="ln" cx="230" cy="335" rx="70" ry="46" transform="rotate(41 230 335)"/>
<ellipse class="ln" cx="230" cy="335" rx="50" ry="33" transform="rotate(41 230 335)"/>
<ellipse class="ln" cx="230" cy="335" rx="32" ry="21" transform="rotate(41 230 335)"/>
<circle class="fa" cx="200" cy="370" r="4"/>
<text class="s" x="228" y="320">OLS</text>
<text class="s m" x="30" y="460">|β₁| + |β₂| ≤ t</text>
<text class="s" x="170" y="470">tangent at corner: β₂ = 0</text>
</svg>
<figcaption>Ridge's circle lets the ellipse touch at a smooth point; lasso's diamond has corners on the axes, so the ellipse often lands there and one coefficient is exactly zero.</figcaption>
</figure>

### Four lenses on the same estimator

The penalty, the constraint, a prior and an algorithm are four views of one object:

| Lens | Ridge | Lasso |
|---|---|---|
| Penalty | `λ‖β‖₂²` | `λ‖β‖₁` |
| Constraint | ball (circle) | cross-polytope (diamond) |
| Bayes prior | Gaussian `N(0, τ²I)` | Laplace `(τ/2)ᵖ e^(−τ‖β‖₁)` |
| Algorithm | gradient descent + weight decay | soft-thresholding / coordinate descent |

Each row is proved in its own section below.

### Why L1 is not just "L2 but pointier": rotational invariance

A subtle but important point ([Ng 2004, ICML](https://doi.org/10.1145/1015330.1015435)): the L2 penalty is **rotationally invariant**; the L1 penalty is not. Rotate the feature space and an L2-regularized solution rotates with it, but an L1 solution changes.

That is a feature, not a bug:

- If features have no individual meaning (only some rotated combination matters), L2 is the honest choice, because L1's preference for coordinate axes is arbitrary under rotation.
- If features are individually meaningful and most are irrelevant, L1 is the right prior. Ng shows that for logistic regression with `L1`, sample complexity grows only **logarithmically** in the number of irrelevant features, while with `L2` it grows **linearly**. L1 can ignore irrelevant coordinates; L2 must spend weight on all of them.

### The bias–variance view

Shrinkage is not free: it adds bias and removes variance. For an estimator `β̂_λ`,

```
E‖β̂_λ − β‖²  =  ‖E β̂_λ − β‖²  +  tr Var(β̂_λ)
                  bias²              variance
```

Ridge provably lowers the variance more than it raises the bias for the right `λ`, which is why it can beat OLS even when OLS is unbiased. No `λ` is optimal for every problem; choose it by cross-validation (see the CV long read).

---

## 2. Why we need it at all

### The failure modes it fixes

**1. Collinearity and rank deficiency.** OLS is

```
β̂ = (XᵀX)⁻¹ Xᵀy
```

and its covariance is `Var(β̂) = σ² (XᵀX)⁻¹`. If two columns are nearly equal, `XᵀX` has a tiny eigenvalue `d_j²` and the variance along that direction is `σ² / d_j²` — enormous. Coefficients can have huge magnitude and opposite signs while predictions stay fine. Hoerl and Kennard opened their 1970 paper with exactly this: least-squares estimates have "a high probability of being unsatisfactory, if not incorrect, if the prediction vectors are not orthogonal", and proposed "adding small positive quantities to the diagonal of X'X" ([Hoerl & Kennard 1970, Technometrics 12(1)](https://www.stat.cmu.edu/technometrics/70-79/VOL-12-01/v1201055.pdf)).

**2. `p ≥ n`: no unique answer.** With more features than rows, `XᵀX` is singular. There are infinitely many `β` that fit the training data perfectly. OLS cannot even be computed without a pseudo-inverse, and the pseudo-inverse's minimum-norm solution is itself a form of regularization. A penalty chooses among the perfect fits, and that choice decides which one generalizes.

**3. Overfitting in flexible models.** The more capacity, the more the fit can memorize. Regularization trades a little training error for a lot of test error, which is exactly the U-shaped validation curve.

**4. Numerical stability.** `XᵀX + λI` is positive definite for every `λ > 0`, even when `XᵀX` is singular. Ridge is always solvable and well-conditioned.

### What it is not

Regularization is not only for small `n`. Even with plenty of data, a bit of shrinkage often wins on test error (bias–variance again), and weight decay/dropout/early stopping are standard in deep nets with millions of examples. Nor is it "cheating": `λ` is a hyperparameter, chosen on held-out data, and the final model is still evaluated on data it never saw.

### The trade-off curve

Training loss only goes down as capacity grows; validation loss is U shaped (high at tiny `λ` because of overfitting, high at large `λ` because of underfitting), and `λ` is chosen at its bottom. This is the same curve the bias–variance long read draws, seen through the regularization knob.

---

## 3. Ridge regression and priors

### The estimator

```
β̂_ridge = argmin ‖y − Xβ‖² + λ‖β‖₂²
        = (XᵀX + λI)⁻¹ Xᵀy
```

Adding `λI` to the diagonal is Hoerl and Kennard's whole idea. As `λ → 0` it becomes OLS; as `λ → ∞` all coefficients go to 0. The intercept is normally not penalized.

### What it does, direction by direction

Take the SVD `X = UDVᵀ` with singular values `d₁ ≥ d₂ ≥ … ≥ 0`. Then

```
β̂_ridge = V (D² + λI)⁻¹ D Uᵀy
        = Σ_j v_j · (d_j / (d_j² + λ)) · (u_jᵀ y)
```

while OLS is `Σ_j v_j · (1/d_j) · (u_jᵀ y)`. So ridge multiplies the j-th OLS component by

```
d_j² / (d_j² + λ)
```

- A direction with **large** `d_j²` (well determined by the data) is barely shrunk.
- A direction with **small** `d_j²` (poorly determined, e.g. collinear columns) is shrunk hard.

This is the precise sense in which ridge "fixes collinearity": it kills exactly the directions the data cannot pin down. The corresponding effective degrees of freedom are ([ESL §3.4.1](https://hastie.su.domains/ElemStatLearn/); [PSU STAT 857 notes](https://online.stat.psu.edu/stat857/node/155)):

```
df(λ) = tr[X(XᵀX + λI)⁻¹Xᵀ] = Σ_j d_j² / (d_j² + λ)
```

with `df(0) = p` and `df(∞) = 0`.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Shrinkage factor d squared over d squared plus lambda plotted against d squared. Curves for lambda 5, 25 and 100 all start at zero and rise toward one; larger lambda shrinks every direction more, and low-variance directions are shrunk hardest.">
<line class="ln" x1="60" y1="210" x2="450" y2="210"/>
<line class="ln" x1="60" y1="210" x2="60" y2="30"/>
<path class="la" d="M60,210 L79,130 L98,103 L136,82 L174,73 L212,68 L288,62 L326,59 L440,58"/>
<path class="lo" d="M60,210 L79,183 L98,164 L136,139 L174,123 L212,112 L288,97 L326,88 L440,82"/>
<path class="lw" d="M60,210 L79,202 L98,195 L136,183 L174,173 L212,164 L288,150 L326,139 L440,130"/>
<text class="s m" x="52" y="214">0</text>
<text class="s m" x="42" y="34">1</text>
<text class="s m" x="52" y="228">0</text>
<text class="s m" x="426" y="228">100</text>
<text class="s m" x="200" y="245">d² (eigenvalue of XᵀX)</text>
<text class="s m" x="66" y="24">shrinkage d²/(d²+λ)</text>
<text class="s ac" x="300" y="45">λ = 5</text>
<text class="s ok" x="300" y="65">λ = 25</text>
<text class="s wa" x="300" y="85">λ = 100</text>
</svg>
<figcaption>Ridge shrinks each SVD direction by d²/(d²+λ): low-variance directions lose almost everything, high-variance ones keep almost all.</figcaption>
</figure>

### The Bayesian view: ridge is a Gaussian prior

Assume

```
y | β  ~  N(Xβ, σ²I)
β      ~  N(0, τ²I)
```

The log posterior is (up to constants)

```
log p(β | y) = −‖y − Xβ‖²/(2σ²) − ‖β‖²/(2τ²) + const
```

Maximizing it is ridge with

```
λ = σ² / τ²
```

So the penalty strength is the noise-to-prior variance ratio: more noise or a tighter prior means more shrinkage. Two extra facts:

- The **posterior mean** equals the ridge estimate, `(XᵀX + λI)⁻¹Xᵀy`, and the posterior covariance is `σ²(XᵀX + λI)⁻¹` (see the [Bayesian linear regression notes](https://www.ccs.neu.edu/home/vip/teach/MLcourse/3_generative_models/lecture_notes/bayesian_ridge_regression.pdf)).
- A Gaussian prior has no spike at zero, so the MAP estimate is **never exactly zero**. Ridge keeps every variable, just small. That is the Bayesian restatement of "smooth boundary, no corners".

---

## 4. Lasso and sparsity

### The estimator

```
β̂_lasso = argmin ‖y − Xβ‖² + λ‖β‖₁
```

Tibshirani's 1996 paper says why it matters: "the lasso ... tends to produce some coefficients that are exactly 0 and hence gives interpretable models", and it "enjoys some of the favourable properties of both subset selection and ridge regression ... interpretable models like subset selection and exhibits the stability of ridge regression" ([Tibshirani 1996, JRSS-B 58(1)](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x)).

### The orthonormal case: soft-thresholding

If `XᵀX = I` (orthonormal design), let `z = Xᵀy`. The problem separates per coordinate and the solution is

```
β̂_j = sign(z_j) · (|z_j| − λ)+
```

where `(a)+ = max(a, 0)`. This is the **soft-threshold** function: shrink by `λ`, and clamp anything inside `[−λ, λ]` to exactly zero. In the same setting ridge gives `β̂_j = z_j / (1 + λ)`, a pure rescale with no zeros.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Soft-threshold function: beta equals zero for z between minus lambda and plus lambda, and equals z minus lambda times the sign of z outside. The dashed identity line shows what unregularized least squares would return.">
<line class="ln" x1="60" y1="130" x2="420" y2="130"/>
<line class="ln" x1="240" y1="10" x2="240" y2="250"/>
<line class="gr dash" x1="80" y1="250" x2="400" y2="10"/>
<path class="la" d="M80,250 L200,130 L280,130 L400,10"/>
<line class="gr dash" x1="200" y1="130" x2="200" y2="110"/>
<line class="gr dash" x1="280" y1="130" x2="280" y2="110"/>
<text class="s m" x="186" y="104">−λ</text>
<text class="s m" x="274" y="104">+λ</text>
<text class="s m" x="244" y="148">0</text>
<text class="s m" x="408" y="146">z</text>
<text class="s m" x="248" y="20">β</text>
<text class="s" x="90" y="40">identity</text>
<text class="s ac" x="300" y="220">β = sign(z)(|z| − λ)+</text>
</svg>
<figcaption>Soft-thresholding: small signals become exactly zero (the flat middle), large ones are shrunk by a constant λ.</figcaption>
</figure>

### The optimality condition

The objective is convex but not differentiable at zero. A subgradient condition characterizes the solution: with residual `r = y − Xβ̂`,

```
x_jᵀ r = λ · sign(β̂_j)     if β̂_j ≠ 0
|x_jᵀ r| ≤ λ              if β̂_j = 0
```

Consequences:

- If `λ ≥ ‖Xᵀy‖∞`, then `β̂ = 0`: this is `λ_max`, where the regularization path starts.
- As `λ` decreases, a variable enters exactly when its correlation with the residual hits `λ`. This is the active-set view that LARS and coordinate descent exploit.

### The Bayesian view: Laplace prior

Take `β_j ~ Laplace(0, τ)`, i.e. `p(β) ∝ exp(−τ‖β‖₁)`, with the same Gaussian likelihood. The negative log posterior is `‖y − Xβ‖²/(2σ²) + τ‖β‖₁`, so the MAP estimate is the lasso with `λ = 2τσ²` ([Tibshirani 1996](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x); [Bayesian lasso notes](http://www2.stat.duke.edu/~rcs46/lectures_2015/14-bayes1/14-bayes3.pdf); Park & Casella, "The Bayesian Lasso", JASA 103(482), 2008).

The Laplace density has a sharp peak at zero, so the posterior mode can sit exactly at zero. Gaussian prior, smooth mode, no zeros; Laplace prior, kink at zero, exact zeros. The geometry and the Bayes view say the same thing.

### Known limitations

Zou and Hastie list them precisely ([Zou & Hastie 2005](https://rss.onlinelibrary.wiley.com/doi/full/10.1111/j.1467-9868.2005.00503.x)):

- **(a) at most `n` variables.** "In the p > n case, the lasso selects at most n variables before it saturates, because of the nature of the convex optimization problem." (A convex combination of `n`-dimensional vectors lives in at most `n` dimensions.)
- **(b) correlated groups.** With a group of highly correlated variables, lasso arbitrarily picks one and drops the rest.
- **(c) not strictly convex.** If columns are duplicated, the solution is not unique.

### Solving it

- **Coordinate descent** ([Friedman, Hastie & Tibshirani 2010, JSS](https://www.jstatsoft.org/article/view/v033i01)): cycle over coordinates, each update is a soft-threshold. Fast, handles sparse `X`, and gives the whole path.
- **Proximal gradient / ISTA–FISTA** ([Beck & Teboulle 2009](https://epubs.siam.org/doi/10.1137/080716542)): gradient step on the smooth loss, then soft-threshold. FISTA adds momentum for an accelerated rate.
- **LARS**: follows the path exactly, one active variable at a time.

---

## 5. Elastic net: balancing L1 and L2

### The estimator

```
β̂_EN = argmin ‖y − Xβ‖² + λ₁‖β‖₁ + λ₂‖β‖₂²
```

Written with a mixing parameter `α` (convention differs: Zou & Hastie set `α = λ₂/(λ₁+λ₂)`, sklearn's `l1_ratio` is the L1 share; here `α = 1` means lasso, `α = 0` ridge):

```
penalty = λ [ α‖β‖₁ + (1 − α)‖β‖₂² ]
```

Zou and Hastie's motivation was the three lasso failures above. Elastic net fixes them:

- **Strict convexity.** The L2 term makes the objective strictly convex when `λ₂ > 0`, so the solution is unique even with duplicated columns or `p > n`.
- **More than `n` variables.** Because it is not limited by the dimension argument, it can select more than `n` variables.
- **Grouping effect.** "The elastic net encourages a grouping effect, where strongly correlated predictors tend to be in or out of the model together" ([Zou & Hastie 2005](https://rss.onlinelibrary.wiley.com/doi/full/10.1111/j.1467-9868.2005.00503.x)). Theorem 1 quantifies it: for `λ₂ > 0`,

```
|β̂_i − β̂_j|  ≤  (‖y‖₁ / λ₂) · √(2(1 − ρ_ij))
```

so the more correlated `i` and `j` are (`ρ_ij → 1`), the closer their coefficients must be. Lasso has no such bound.

### Why not just lasso then ridge?

The naive two-step ("use lasso to select, then ridge on the survivors") is not the elastic net. The lasso step already shrinks the selected coefficients (double shrinkage), and it may have dropped one of a correlated pair before ridge ever sees it. Elastic net does selection and shrinkage in one objective, and the L2 term stabilizes the whole path.

### Solving it

Coordinate descent updates each coordinate with a soft-threshold followed by a rescale by the L2 denominator:

```
β_j ← S( Σ_i x_ij (r_i + x_ij β_j), λ₁ ) / ( Σ_i x_ij² + λ₂ )
```

with `S(z, λ) = sign(z)(|z| − λ)+`. glmnet implements exactly this for the whole path ([Friedman et al. 2010](https://www.jstatsoft.org/article/view/v033i01)).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Bar charts for three correlated predictors. Lasso puts a large coefficient on x1 and zero on x2 and x3. Elastic net splits similar coefficients across all three.">
<text class="h" x="40" y="30">Lasso</text>
<text class="h" x="280" y="30">Elastic net</text>
<line class="ln" x1="40" y1="220" x2="220" y2="220"/>
<line class="ln" x1="280" y1="220" x2="460" y2="220"/>
<rect class="bxa" x="60" y="80" width="30" height="140"/>
<rect class="bx" x="110" y="218" width="30" height="2"/>
<rect class="bx" x="160" y="218" width="30" height="2"/>
<rect class="bxa" x="300" y="150" width="30" height="70"/>
<rect class="bxa" x="350" y="154" width="30" height="66"/>
<rect class="bxa" x="400" y="158" width="30" height="62"/>
<text class="s m" x="66" y="240">x1</text>
<text class="s m" x="116" y="240">x2</text>
<text class="s m" x="166" y="240">x3</text>
<text class="s m" x="306" y="240">x1</text>
<text class="s m" x="356" y="240">x2</text>
<text class="s m" x="406" y="240">x3</text>
<text class="s" x="45" y="275">picks one, drops the rest</text>
<text class="s" x="285" y="275">splits among correlated features</text>
</svg>
<figcaption>With three highly correlated predictors the lasso keeps one; the elastic net's L2 term forces their coefficients to be close, so all three stay.</figcaption>
</figure>

---

## 6. Weight decay in optimization

### The update

Weight decay is a plain multiplicative shrink added to the gradient step:

```
θ ← θ − η ∇L(θ) − η λ θ
  = (1 − ηλ) θ − η ∇L(θ)
```

Each step multiplies every weight by `(1 − ηλ)`. For SGD this is exactly the gradient of `L + (λ/2)‖θ‖²`, i.e. L2 regularization. The term entered neural-network practice through Hanson and Pratt's backprop work on minimal networks ([Hanson & Pratt 1988, NIPS 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC8950981)).

### The catch: Adam is not SGD

With Adam, the gradient is rescaled per parameter by `1/√v̂`, where `v̂` is the running average of squared gradients. Add an L2 penalty `λθ` and it gets rescaled too:

```
θ ← θ − η (∇L(θ) + λθ) / √v̂
```

Now the effective decay depends on the gradient history: parameters with small `v̂` are decayed much more than `λθ` suggests, and the intended "shrink toward zero at rate λ" is gone. Loshchilov and Hutter's point is exactly this: "L2 regularization and weight decay are not identical for adaptive gradient algorithms" ([Loshchilov & Hutter 2019, ICLR](https://arxiv.org/abs/1711.05101)). Their fix, **AdamW**, decouples the shrink from the adaptive step:

```
θ ← θ − η λ θ            (decoupled weight decay)
θ ← θ − η ĝ / √v̂         (Adam step)
```

SGDW does the same for SGD with momentum. For plain SGD the two are equivalent; for adaptive optimizers they are not, and decoupled decay usually generalizes better.

### Practical notes

- Weight decay is not just a penalty: it is a **proximal** step for the L2 constraint, so it can be analyzed as projected-ish shrinkage even when the gradient is noisy.
- Common practice with AdamW: decay only matrix weights, not biases or layer-norm parameters; typical `λ` between 0.01 and 0.1 with a well-tuned learning rate.
- In scale-invariant settings (ReLU networks with normalization), the decay mostly controls the **effective learning rate** (weight norm sets the scale, decay shrinks it, the adaptive step restores it). This is why AdamW's decoupling matters more than the exact `λ`.

---

## 7. Early stopping

### The algorithm

Train, periodically evaluate on a validation set, and stop when validation error has not improved for `patience` evaluations. Keep the parameters from the best checkpoint ([Goodfellow et al., Algorithm 7.1](https://www.deeplearningbook.org/contents/regularization.html)):

```
θ* ← θ_0;  v ← ∞;  j ← 0
while j < patience:
    run training for n steps
    v' ← validation_error(θ)
    if v' < v:  v ← v'; θ* ← θ; j ← 0
    else:       j ← j + 1
return θ*
```

### Why this is regularization

Training time is a hyperparameter, but a special one: "a single run of training tries out many values of the hyperparameter. The only significant cost ... is running the validation set evaluation periodically during training" (Goodfellow §7.8). Limiting the number of steps limits how far the parameters can travel from initialization, which limits effective capacity.

For a simple linear model with quadratic loss and gradient descent, early stopping is **equivalent to L2 regularization**. The derivation in Goodfellow §7.8 goes:

1. Approximate the cost near the optimum as `Ĵ(w) = J(w*) + ½(w − w*)ᵀH(w − w*)`.
2. Gradient descent from `w(0) = 0` gives, in the eigenbasis of `H`,
   ```
   Qᵀ w(τ) = [I − (I − εΛ)^τ] Qᵀ w*
   ```
3. The L2 solution is
   ```
   Qᵀ w̃ = [I − (Λ + αI)⁻¹ α] Qᵀ w*
        = [I − α/(Λ + α)] Qᵀ w*
   ```
4. Matching the two per eigenvalue: `(1 − ελ_i)^τ = α/(λ_i + α)`. For small `ε`, `(1 − ελ)^τ ≈ e^(−τελ) ≈ 1/(1 + τελ)`, so
   ```
   α ≈ 1/(τ ε)
   ```

The number of steps `τ` plays the role of `1/λ`: more steps, weaker regularization. This was made rigorous in continuous time by Yao, Rosasco and Caponnetto ("On early stopping in gradient descent learning", 2007) and by Ali, Kolter and Tibshirani ("A Continuous-Time View of Early Stopping for Least Squares", AISTATS 2019).

### Why people still use it

- It requires no extra penalty term and works with any optimizer, loss, or architecture.
- It automatically adapts `λ` to the run: the validation curve tells you when.
- It is "unobtrusive" (Goodfellow): no change to the training objective.

Costs: you need a validation set (less training data), you have to evaluate periodically, and you must keep a copy of the best weights. Practical patience rules come from Prechelt, "Early stopping — but when?" (Neural Networks 11(4), 1998).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Training loss decreases steadily with steps, while validation loss falls, reaches a minimum, then rises. A dashed vertical line marks the best validation point, and a bracket marks the patience window after it.">
<line class="ln" x1="60" y1="230" x2="450" y2="230"/>
<line class="ln" x1="60" y1="230" x2="60" y2="40"/>
<path class="la" d="M60,80 L100,120 L140,150 L180,170 L220,185 L260,195 L300,203 L360,208 L440,212"/>
<path class="lo" d="M60,90 L100,140 L140,175 L180,195 L220,205 L260,202 L300,192 L340,180 L380,165 L420,150 L440,145"/>
<line class="gr dash" x1="220" y1="205" x2="220" y2="230"/>
<line class="gr" x1="220" y1="45" x2="300" y2="45"/>
<line class="gr" x1="220" y1="45" x2="220" y2="52"/>
<line class="gr" x1="300" y1="45" x2="300" y2="52"/>
<text class="s" x="226" y="40">patience</text>
<text class="s" x="90" y="55">validation</text>
<text class="s" x="90" y="215">training</text>
<text class="s m" x="200" y="248">stop: keep θ*</text>
<text class="s m" x="440" y="248">steps</text>
<text class="s m" x="20" y="35">loss</text>
</svg>
<figcaption>Validation loss bottoms out and then rises while training loss keeps falling; early stopping keeps the bottom checkpoint.</figcaption>
</figure>

---

## 8. Dropout mechanisms

### What it does

Dropout randomly zeroes a fraction of units during training ([Srivastava, Hinton, Krizhevsky, Sutskever & Salakhutdinov 2014, JMLR](https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf)). The abstract's own words: "randomly drop units (along with their connections) from the neural network during training. This prevents units from co-adapting too much."

For a layer with activation `h` and keep probability `q`:

```
train:   m ~ Bernoulli(q)          (mask, per unit, per example)
         h' = m ⊙ h
test:    h' = h                    (then scale weights by q)
```

The mask is resampled for every mini-batch and every example, so no unit can rely on another being present.

### Why it is an ensemble

Goodfellow's framing is the clearest: dropout "trains the ensemble consisting of all subnetworks that can be formed by removing nonoutput units from an underlying base network" (§7.12). A net with `n` units has `2ⁿ` such subnetworks, all sharing weights. At test time you would ideally average their predictions. That is intractable, so the paper uses a cheap approximation: run the full network with weights scaled by the keep probability `q`.

Why does weight scaling approximate the average? For a linear unit, the expected output under the mask is `q · wᵀh`, so scaling by `q` matches the mean. The full-network prediction is the **geometric mean** of the subnetworks' predictions, not the arithmetic mean, and it works well in practice.

### Inverted dropout

Most libraries implement the other convention: divide by `q` **during training**,

```
train:   h' = (m ⊙ h) / q
test:    h' = h
```

Then `E[h'] = h` at train time and the test-time code needs no scaling at all. Same model, different bookkeeping. The original paper scales weights at test time; inverted dropout folds that into training.

<figure class="dg">
<svg viewBox="0 0 520 320" role="img" aria-label="Two small networks. Training: one hidden unit is crossed out by the random mask. Testing: all hidden units are present.">
<text class="h" x="105" y="26">train</text>
<text class="h" x="395" y="26">test</text>
<circle class="bx" cx="60" cy="110" r="13"/>
<circle class="bx" cx="60" cy="190" r="13"/>
<circle class="bx" cx="150" cy="70" r="13"/>
<circle class="bx dash" cx="150" cy="140" r="13"/>
<circle class="bx" cx="150" cy="210" r="13"/>
<circle class="bxa" cx="230" cy="140" r="13"/>
<line class="ln" x1="73" y1="108" x2="137" y2="74"/>
<line class="ln" x1="73" y1="112" x2="137" y2="138"/>
<line class="ln" x1="73" y1="115" x2="137" y2="203"/>
<line class="ln" x1="73" y1="188" x2="137" y2="76"/>
<line class="ln" x1="73" y1="192" x2="137" y2="142"/>
<line class="ln" x1="73" y1="195" x2="137" y2="205"/>
<line class="ln" x1="163" y1="73" x2="217" y2="135"/>
<line class="ln" x1="163" y1="207" x2="217" y2="145"/>
<line class="lw" x1="140" y1="130" x2="160" y2="150"/>
<line class="lw" x1="160" y1="130" x2="140" y2="150"/>
<circle class="bx" cx="330" cy="110" r="13"/>
<circle class="bx" cx="330" cy="190" r="13"/>
<circle class="bx" cx="420" cy="70" r="13"/>
<circle class="bx" cx="420" cy="140" r="13"/>
<circle class="bx" cx="420" cy="210" r="13"/>
<circle class="bxa" cx="490" cy="140" r="13"/>
<line class="ln" x1="343" y1="108" x2="407" y2="74"/>
<line class="ln" x1="343" y1="112" x2="407" y2="138"/>
<line class="ln" x1="343" y1="115" x2="407" y2="203"/>
<line class="ln" x1="343" y1="188" x2="407" y2="76"/>
<line class="ln" x1="343" y1="192" x2="407" y2="142"/>
<line class="ln" x1="343" y1="195" x2="407" y2="205"/>
<line class="ln" x1="433" y1="73" x2="477" y2="135"/>
<line class="ln" x1="433" y1="142" x2="477" y2="140"/>
<line class="ln" x1="433" y1="207" x2="477" y2="145"/>
<text class="s mono" x="65" y="270">h′ = m ⊙ h</text>
<text class="s m" x="65" y="292">m ~ Bernoulli(q)</text>
<text class="s mono" x="355" y="270">h′ = h</text>
<text class="s m" x="355" y="292">weights × q</text>
</svg>
<figcaption>Dropout trains a random subnetwork each step (crossed unit) and at test time uses the full network, with weights scaled by the keep probability in the original recipe.</figcaption>
</figure>

### Dropout as adaptive L2

Wager, Wang and Liang showed dropout is not just ensemble noise: it is "first-order equivalent to an L2 regularizer applied after scaling the features by an estimate of the inverse diagonal Fisher information matrix" ([Wager et al. 2013, NIPS](https://nlp.stanford.edu/projects/DropoutLearning.shtml)). So dropout is a **data-dependent** L2: it penalizes directions the model is uncertain about more heavily than plain weight decay would. That is a cleaner explanation of why it works than "it prevents co-adaptation", and the two views are compatible.

### Gotchas

- Dropout is **off at inference** (or folded into the weights). Leaving it on gives noisy predictions.
- At test time, if you use the paper's convention, you must scale by `q`; with inverted dropout you must not.
- Dropout and batch normalization interact: normalization's noise can make dropout less necessary, and the order matters. Modern transformers often use dropout only in the final head (or small rates) and rely on other regularization.
- Dropout is also a cheap uncertainty estimate: run several stochastic forward passes at test time (Monte Carlo dropout, Gal & Ghahramani 2016).

---

## The toolkit in one table

| Method | Penalty | Bayes prior | Geometry | Effect on coefficients | Best when |
|---|---|---|---|---|---|
| Ridge | `λ‖β‖₂²` | Gaussian | circle | shrink all, none to zero | collinearity, dense signal |
| Lasso | `λ‖β‖₁` | Laplace | diamond | shrink + exact zeros | sparse signal, interpretability |
| Elastic net | `λ₁‖β‖₁ + λ₂‖β‖₂²` | mixture | rounded diamond | zeros + grouping | correlated features, `p ≫ n` |
| Weight decay | `(λ/2)‖θ‖²` | Gaussian | ball | multiplicative shrink per step | neural nets, SGD |
| Early stopping | implicit | implicit | path length | stop before overfit | any iterative trainer |
| Dropout | adaptive | noise | mask | ensemble of subnetworks | deep nets, many parameters |

## Recall

1. Why does the L1 constraint produce exact zeros while L2 does not?
2. What does λ mean in the Bayesian view of ridge, and why does lasso need a different prior?
3. For plain SGD, is weight decay the same as L2? For Adam?
4. Why is early stopping a regularizer, and what does the number of steps play the role of?
5. What are the two test-time conventions for dropout?

<details><summary>Answers</summary>

1. The L1 ball has corners on the axes. The loss ellipses generically touch a corner, where one coordinate is exactly zero. The L2 ball is smooth, so the touch point is generically off the axes.
2. Ridge is the MAP estimate with a Gaussian prior `N(0, τ²I)` and `λ = σ²/τ²` (noise variance over prior variance). Lasso corresponds to a Laplace prior, whose sharp peak at zero allows the mode to be exactly zero.
3. For plain SGD, yes: the L2 gradient is exactly the decay term. For Adam, no: the L2 gradient is rescaled by `1/√v̂`, so the effective decay depends on the gradient history. AdamW decouples the decay from the adaptive step.
4. It limits how far the parameters travel from initialization, bounding effective capacity. For a quadratic loss and gradient descent it is equivalent to L2 with `α ≈ 1/(τ ε)`; the number of steps plays the role of `1/λ`.
5. The original paper trains with a mask and scales weights by the keep probability `q` at test time. Inverted dropout divides by `q` during training and does nothing at test time.
</details>

## Sources

- Goodfellow, Bengio & Courville, *Deep Learning*, ch. 7: https://www.deeplearningbook.org/contents/regularization.html
- Hoerl & Kennard, "Ridge Regression: Biased Estimation for Nonorthogonal Problems", Technometrics 12(1), 1970: https://www.stat.cmu.edu/technometrics/70-79/VOL-12-01/v1201055.pdf
- Tibshirani, "Regression Shrinkage and Selection via the Lasso", JRSS-B 58(1), 1996: https://doi.org/10.1111/j.2517-6161.1996.tb02080.x
- Zou & Hastie, "Regularization and variable selection via the elastic net", JRSS-B 67(2), 2005: https://rss.onlinelibrary.wiley.com/doi/full/10.1111/j.1467-9868.2005.00503.x
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., §3.4: https://hastie.su.domains/ElemStatLearn/
- Srivastava et al., "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", JMLR 15, 2014: https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf
- Loshchilov & Hutter, "Decoupled Weight Decay Regularization", ICLR 2019: https://arxiv.org/abs/1711.05101
- Friedman, Hastie & Tibshirani, "Regularization Paths for Generalized Linear Models via Coordinate Descent", JSS 33(1), 2010: https://www.jstatsoft.org/article/view/v033i01
- Beck & Teboulle, "A Fast Iterative Shrinkage-Thresholding Algorithm", SIAM J. Imaging Sci. 2(1), 2009: https://epubs.siam.org/doi/10.1137/080716542
- Ng, "Feature selection, L1 vs. L2 regularization, and rotational invariance", ICML 2004: https://doi.org/10.1145/1015330.1015435
- Wager, Wang & Liang, "Dropout Training as Adaptive Regularization", NIPS 2013: https://nlp.stanford.edu/projects/DropoutLearning.shtml
- Park & Casella, "The Bayesian Lasso", JASA 103(482), 2008.
- Yao, Rosasco & Caponnetto, "On early stopping in gradient descent learning", Constructive Approximation, 2007.
- Ali, Kolter & Tibshirani, "A Continuous-Time View of Early Stopping for Least Squares", AISTATS 2019.
- Prechelt, "Early stopping — but when?", Neural Networks 11(4), 1998.
- PSU STAT 857 notes on ridge degrees of freedom: https://online.stat.psu.edu/stat857/node/155
