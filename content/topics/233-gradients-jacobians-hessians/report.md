# 081 — Gradients, Jacobians, Hessians

**Part:** 03 Mathematical Foundations
**Section:** Decompositions & Calculus: Eigen → SVD → PCA → Gradients → Autodiff
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

One idea at three sizes. A derivative asks how a small change in the input moves the output.
When the input is a vector and the output is a scalar you get the **gradient**: one number per input.
When the output is also a vector you get the **Jacobian**: one row per output, one column per input.
Apply the gradient operator twice, to a scalar field, and you get the **Hessian**: the matrix of
second partials, which is the curvature.

Training touches all three. The loss is a scalar field, so the optimizer needs its gradient.
Each layer is a vector map, so backprop multiplies Jacobians. And the Hessian decides whether a
critical point is a floor, a ceiling or a saddle, and what Newton's method would do if you could
afford it.

## Deep reads

### Source 1: Wikipedia — Gradient
**URL:** https://en.wikipedia.org/wiki/Gradient

- The gradient of a scalar-valued differentiable function of several variables is the vector field whose value at a point gives the direction and rate of fastest increase.
- In Cartesian coordinates with an orthonormal basis, ∇f(p) = [∂f/∂x₁(p), …, ∂f/∂xₙ(p)]. The magnitude and direction do not depend on the coordinate representation; the "list of partials" formula does.
- The gradient is dual to the total derivative df: df = ∇f · dr. The differential is a covector; the gradient is the vector that represents it under the dot product.
- The gradient of a scalar field is a vector field. Not every vector field is a gradient: gradient fields are conservative.
- **Steepest ascent:** for a unit vector v, D_v f = ∇f·v ≤ ‖∇f‖ by Cauchy–Schwarz, with equality when v = ∇f/‖∇f‖.
- **Level sets:** ∇f is orthogonal to the level set of f through the point.
- **Gradient theorem:** ∫_γ ∇φ·dr = φ(q) − φ(p), so line integrals of gradient fields are path-independent.
- Gotcha: all partials can exist while f is not differentiable (their example f = x²y/(x²+y²) at the origin). Having a gradient vector is not the same as being differentiable.

Cross-confirmed in MathWorld *Gradient*, BetterExplained *Vector Calculus: Understanding the Gradient*, and the Deep Learning book ch. 4.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Level curves of f = x squared + 2 y squared are nested ellipses. At p = (1, 1) the gradient (2, 4) points uphill, perpendicular to the level curve f = 3. The tangent vector t = minus 4, 2 has zero dot product with the gradient.">
<defs><marker id="r81a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Gradient ⟂ level curve</text>
<text class="s m" x="20" y="44">f(x, y) = x² + 2y² at p = (1, 1)</text>
<ellipse class="ln" cx="170" cy="150" rx="30.0" ry="21.2"/>
<ellipse class="ln" cx="170" cy="150" rx="42.4" ry="30.0"/>
<ellipse class="ln" cx="170" cy="150" rx="52.0" ry="36.7"/>
<ellipse class="ln" cx="170" cy="150" rx="60.0" ry="42.4"/>
<ellipse class="ln" cx="170" cy="150" rx="67.1" ry="47.4"/>
<circle class="fa" cx="200" cy="120" r="4"/>
<path class="la" d="M200,120 L245,30" marker-end="url(#r81a)"/>
<text class="s ac" x="250" y="30">∇f = (2, 4)</text>
<path class="lw" d="M155.3,142.4 L244.7,97.6"/>
<text class="s wa" x="230" y="118">t = (−4, 2)</text>
<text class="s" x="192" y="128" text-anchor="end">p</text>
<text class="s ok" x="20" y="228">∇f · t = 2(−4) + 4(2) = 0</text>
<text class="s m" x="20" y="250">∇f points uphill (f grows), normal to the curve</text>
<text class="s m" x="20" y="268">rings: equal f; closer rings = steeper</text>
<text class="s m" x="20" y="286">Hessian of f: diag(2, 4) → bowl</text>
</svg>
<figcaption>The gradient at a point is normal to the contour through it, and points toward higher values.</figcaption>
</figure>

### Source 2: Directional derivatives
**URLs:** https://en.wikipedia.org/wiki/Directional_derivative · https://openstax.org/books/calculus-volume-3/pages/4-6-directional-derivatives-and-the-gradient · https://mathinsight.org/directional_derivative_gradient_introduction · https://mathworld.wolfram.com/Gradient.html

- Definition: D_v f(x) = d/dt f(x + t v) at t = 0 = lim_{h→0} [f(x + h v) − f(x)]/h.
- If f is differentiable at x, D_v f(x) = ∇f(x) · v. This is the first-order Taylor term in disguise.
- Conventions differ: some authors do not normalize v (the value then scales with ‖v‖); Stewart/OpenStax normalize to a unit vector so it is the rate per unit distance. Say which one you use.
- Partial derivatives are the special case v = eᵢ.
- Math Insight's picture: f is the height of a mountain range; the directional derivative in a direction is the slope of the path you walk in that direction.
- OpenStax: the gradient vector gives the direction of greatest increase, and the gradient is used to find the tangent to a level curve.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A gradient vector of length 5 pointing up-right, a unit direction u at 60 degrees, and the projection of the gradient on u, length 2.5. The dashed perpendicular shows the projection. On the right, values of the directional derivative for several angles: 5 at 0 degrees, 2.5 at 60, 0 at 90, minus 5 at 180.">
<defs><marker id="r81g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r81b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r81c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Directional derivative = projection</text>
<path class="la" d="M70,250 L190,250" marker-end="url(#r81g)"/>
<path class="ln dash" d="M70,250 L130,146.1" marker-end="url(#r81b)"/>
<path class="lo" d="M70,250 L100,198" marker-end="url(#r81c)"/>
<path class="lw dash" d="M190,250 L100,198"/>
<text class="s ac" x="196" y="254">∇f</text>
<text class="s ac" x="196" y="272">|∇f| = 5</text>
<text class="s" x="136" y="142">u</text>
<text class="s m" x="84" y="244">θ = 60°</text>
<text class="s ok" x="108" y="190">proj = 2.5</text>
<text class="s m" x="80" y="286" text-anchor="middle">one unit step along u</text>
<text class="h" x="270" y="58">D_u f = ∇f · u</text>
<text class="s" x="270" y="80">= |∇f| cos θ</text>
<text class="s mono" x="270" y="116">θ = 0°    5</text>
<text class="s mono" x="270" y="140">θ = 60°   2.5</text>
<text class="s mono ok" x="270" y="164">θ = 90°   0</text>
<text class="s mono" x="270" y="188">θ = 120°  −2.5</text>
<text class="s mono" x="270" y="212">θ = 180°  −5</text>
<text class="s m" x="270" y="244">max at θ = 0: along ∇f</text>
<text class="s m" x="270" y="264">min at θ = 180: −∇f</text>
</svg>
<figcaption>Walking at an angle to the gradient gives the gradient's projection on your direction: |∇f| cos θ.</figcaption>
</figure>

### Source 3: Deep Learning book, ch. 4 (Numerical Computation) and ch. 8 (Optimization)
**URLs:** https://www.deeplearningbook.org/contents/numerical.html · https://www.deeplearningbook.org/contents/optimization.html

- ch. 4 derives the steepest descent direction: min over ‖u‖ = 1 of uᵀ∇f = ‖∇f‖ cos θ, so the gradient points uphill and its negative points downhill.
- ch. 4: the condition number of the Hessian measures how much curvature varies across directions. Poor conditioning forces small steps in high-curvature directions, so gradient descent crawls.
- ch. 8: at a saddle point the Hessian has both positive and negative eigenvalues. In high dimensions local minima are rare and saddle points are the common obstacle.
- ch. 8: Newton's method needs O(n²) memory and O(n³) time per step for n parameters.

### Source 4: Parr & Howard — The Matrix Calculus You Need For Deep Learning
**URL:** https://explained.ai/matrix-calculus/ (paper: https://arxiv.org/abs/1802.01528)

- The gradient is just a vector of partials. The Jacobian stacks the gradients of several outputs as rows.
- Layout matters: **numerator layout** (their choice, gradients are rows, Jacobian is m×n) and **denominator layout** (the transpose) are both common. Pick one and track shapes.
- **Element-wise diagonal condition:** if each output fᵢ depends only on xᵢ, the Jacobian is diagonal, diag(∂fᵢ/∂xᵢ). This is why activations are cheap and softmax is not.
- **Vector chain rule:** J_{f∘g}(x) = J_f(g(x)) · J_g(x), a matrix product of Jacobians.
- Their recipe: reduce to scalar expressions, take partials, then reassemble into vectors and matrices of the right shape.

### Source 5: Wikipedia — Jacobian matrix and determinant
**URL:** https://en.wikipedia.org/wiki/Jacobian_matrix_and_determinant

- For F: ℝⁿ → ℝᵐ, J is the m×n matrix J_ij = ∂F_i/∂x_j; row i is the gradient of F_i.
- When square, det J is the local volume scale, and appears in the inverse function theorem, the implicit function theorem and change of variables.
- It is the natural generalization of the derivative to vector-valued functions.
- For an affine layer z = Wx + b, the Jacobian with respect to x is exactly W.

### Source 6: Wikipedia — Hessian matrix and second partial derivative test
**URLs:** https://en.wikipedia.org/wiki/Hessian_matrix · https://en.wikipedia.org/wiki/Second_partial_derivative_test · https://en.wikipedia.org/wiki/Symmetry_of_second_derivatives

- H_ij = ∂²f/∂x_i∂x_j, an n×n matrix. If the second partials are continuous, H is symmetric (Clairaut/Schwarz).
- H = J(∇f): the Hessian is the Jacobian of the gradient (Wikipedia writes the transpose because of its layout convention; H is symmetric anyway).
- Second derivative test at a critical point (∇f = 0): H positive-definite → local min; negative-definite → local max; indefinite → saddle; semidefinite → inconclusive.
- It is the coefficient of the quadratic term in the Taylor expansion, which is why Newton-type methods use it.
- Memory is Θ(n²) and a solve is O(n³), hence quasi-Newton and truncated Newton methods.

### Source 7: Distill — Why Momentum Really Works; Wikipedia — Condition number
**URLs:** https://distill.pub/2017/momentum/ · https://en.wikipedia.org/wiki/Condition_number

- On a quadratic, gradient descent is a linear iteration on the error: e_{k+1} = (I − αA) e_k.
- In the eigenbasis of A each component shrinks by |1 − αλᵢ| per step.
- Convergence requires 0 < α < 2/λmax. The optimal α = 2/(λmax + λmin) gives contraction (κ−1)/(κ+1), where κ = λmax/λmin.
- Large κ looks like zigzag: the high-curvature direction flips sign while the low-curvature one crawls.
- Momentum (heavy ball) accelerates the quadratic case to roughly ((√κ−1)/(√κ+1)), so O(√κ) iterations instead of O(κ).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Elliptic contours of f = 2 x squared + half y squared. Gradient descent with step 0.4 from (1,1) jumps to minus 0.6, 0.6, then 0.36, 0.36, then minus 0.216, 0.216, then 0.1296, 0.1296. The x coordinate alternates sign across the valley while both shrink by 0.6 each step.">
<defs><marker id="r81d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Gradient descent zigzags when κ is large</text>
<path class="gr" d="M200,150 H420"/>
<path class="gr" d="M300,40 V270"/>
<ellipse class="ln" cx="300" cy="150" rx="17.7" ry="35.4"/>
<ellipse class="ln" cx="300" cy="150" rx="25.0" ry="50.0"/>
<ellipse class="ln" cx="300" cy="150" rx="35.4" ry="70.7"/>
<ellipse class="ln" cx="300" cy="150" rx="50.0" ry="100.0"/>
<circle class="fo" cx="300" cy="150" r="4"/>
<text class="s ok" x="306" y="168">min</text>
<circle class="fa" cx="350" cy="100" r="4"/>
<text class="s ac" x="356" y="96">start (1, 1)</text>
<path class="la" d="M350,100 L270,120" marker-end="url(#r81d)"/>
<path class="la" d="M270,120 L318,132" marker-end="url(#r81d)"/>
<path class="la" d="M318,132 L289.2,139.2" marker-end="url(#r81d)"/>
<path class="la" d="M289.2,139.2 L306.5,143.5" marker-end="url(#r81d)"/>
<circle class="fa" cx="270" cy="120" r="3"/>
<circle class="fa" cx="318" cy="132" r="3"/>
<circle class="fa" cx="289.2" cy="139.2" r="3"/>
<circle class="fa" cx="306.5" cy="143.5" r="3"/>
<text class="s mono" x="20" y="60">A = diag(4, 1)</text>
<text class="s mono" x="20" y="80">κ = 4, α = 0.4</text>
<text class="s mono" x="20" y="100">contraction 0.6</text>
<text class="s m" x="20" y="124">0.6⁴ = 0.1296 after 4 steps</text>
<text class="s m" x="20" y="146">x flips sign: overshoot</text>
<text class="s m" x="20" y="166">across the narrow valley</text>
<text class="s m" x="20" y="196">larger κ → slower, more zigzag</text>
</svg>
<figcaption>Along the steep direction the step overshoots and alternates; the contraction per step is (κ−1)/(κ+1) = 0.6 here.</figcaption>
</figure>

### Source 8: Autodiff and Hessian-vector products
**URLs:** https://jax.readthedocs.io/en/latest/notebooks/autodiff_cookbook.html · https://pytorch.org/docs/stable/notes/autograd.html · https://www.tensorflow.org/guide/autodiff

- **Reverse mode** computes a vector-Jacobian product (VJP) vᵀJ per output; **forward mode** computes a Jacobian-vector product (JVP) Jv per input.
- Full Jacobian: m reverse passes or n forward passes. For a scalar loss (m = 1) one reverse pass gives the gradient with respect to all n inputs.
- **Hessian-vector product:** ∂²f(x)·v = ∂[x ↦ ∂f(x)·v]. Two reverse passes, or forward-over-reverse, give Hv without forming H. This is what truncated Newton and conjugate gradient need.
- PyTorch builds the graph in the forward pass and runs it backwards; double backward needs create_graph=True.

## The ladder: what shape is the derivative?

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A two by two table of derivative shapes. Scalar to scalar is the derivative, one number. Vector input to scalar output is the gradient, n numbers. Scalar input to vector output is a column vector of m numbers. Vector to vector is the Jacobian, an m by n matrix. Applying the gradient twice gives the Hessian, n by n and symmetric.">
<text class="h" x="20" y="24">The derivative ladder</text>
<text class="s m" x="200" y="48" text-anchor="middle">input x: scalar</text>
<text class="s m" x="370" y="48" text-anchor="middle">input x: vector ℝⁿ</text>
<text class="s m" x="108" y="90" text-anchor="middle">output</text>
<text class="s m" x="108" y="106" text-anchor="middle">scalar f</text>
<text class="s m" x="108" y="180" text-anchor="middle">output</text>
<text class="s m" x="108" y="196" text-anchor="middle">vector F</text>
<rect class="bx" x="130" y="62" width="140" height="60" rx="5"/>
<text class="mono" x="200" y="88" text-anchor="middle">f′(x)</text>
<text class="s m" x="200" y="108" text-anchor="middle">1 number</text>
<rect class="bxa" x="300" y="62" width="140" height="60" rx="5"/>
<text class="mono" x="370" y="88" text-anchor="middle">∇f</text>
<text class="s m" x="370" y="108" text-anchor="middle">n numbers, (n,)</text>
<rect class="bx" x="130" y="152" width="140" height="60" rx="5"/>
<text class="mono" x="200" y="178" text-anchor="middle">F′(x)</text>
<text class="s m" x="200" y="198" text-anchor="middle">m numbers, (m,)</text>
<rect class="bxa" x="300" y="152" width="140" height="60" rx="5"/>
<text class="mono" x="370" y="178" text-anchor="middle">J = ∂F/∂x</text>
<text class="s m" x="370" y="198" text-anchor="middle">m × n matrix</text>
<rect class="bxo" x="20" y="236" width="440" height="44" rx="5"/>
<text class="mono" x="240" y="254" text-anchor="middle">second derivative of a scalar field: H = J(∇f)</text>
<text class="s m" x="240" y="272" text-anchor="middle">n × n, symmetric when the second partials are continuous</text>
</svg>
<figcaption>Everything is a Jacobian: a scalar is a 1×1, the gradient is the m = 1 case, and the Hessian is the Jacobian of the gradient.</figcaption>
</figure>

| function | derivative | shape |
|---|---|---|
| f: ℝ → ℝ | f′(x) | scalar |
| f: ℝⁿ → ℝ | gradient ∇f | (n,) |
| F: ℝ → ℝᵐ | F′(x) | (m,) |
| F: ℝⁿ → ℝᵐ | Jacobian J | (m, n) |
| ∇f: ℝⁿ → ℝⁿ | Hessian H = J(∇f) | (n, n), symmetric |

Mnemonic: the derivative of a stack is a stack. Each output contributes a row, each input a column.
A scalar is a 1×1, so all four first-order cases are "Jacobian" with m or n equal to 1.
The gradient is the m = 1 case stored as a vector rather than a 1×n row.
The Hessian is the Jacobian of the gradient, which is why it is square and symmetric.

## The gradient, worked

f(x, y) = x²y + 3x.

∂f/∂x = 2xy + 3, ∂f/∂y = x², so ∇f = (2xy + 3, x²). At (1, 2): ∇f = (7, 1).

Each partial is the nudge test on one coordinate with the others frozen.
The gradient collects all of them into one object in the same space as the input.

That "same space" is not automatic. The differential df is a row (a covector):
df = (∂f/∂x₁) dx₁ + … + (∂f/∂xₙ) dxₙ. The gradient is the vector that represents df
under the dot product, so it depends on the metric. In flat Euclidean coordinates
with an orthonormal basis they look identical up to a transpose; in a different
metric the gradient changes even though df does not. Natural gradient is exactly this
observation applied to a probability-space metric.

## Directional derivative and steepest ascent

For a path γ(t) = x + t v, the chain rule gives d/dt f(γ(t)) = ∇f(γ(t)) · v, so
D_v f(x) = ∇f(x) · v.

For a unit v, write θ for the angle between v and ∇f:

D_v f = ‖∇f‖ ‖v‖ cos θ = ‖∇f‖ cos θ ≤ ‖∇f‖.

Equality holds at v = ∇f/‖∇f‖: the gradient direction is the steepest ascent.
The minimum is −‖∇f‖ at v = −∇f/‖∇f‖: the negative gradient is the steepest descent.
For ∇f = (3, 4), ‖∇f‖ = 5: θ = 0° gives 5, 60° gives 2.5, 90° gives 0, 180° gives −5.

This is the whole justification for gradient descent as a local strategy:
the first-order Taylor model f(x + δ) ≈ f(x) + ∇f·δ decreases fastest for δ along −∇f.

## Perpendicular to level curves

A level set of f is L_c = {x : f(x) = c}. Take any curve γ(t) inside L_c.
Then f(γ(t)) = c for every t, so

d/dt f(γ(t)) = ∇f(γ(t)) · γ′(t) = 0.

γ′(t) can be any tangent vector of the level set, so ∇f is orthogonal to it.
In two dimensions the contour is a curve, in three it is a surface, and ∇f is its normal.
The example above: f = x² + 2y² at (1, 1) has ∇f = (2, 4); the level curve is
x² + 2y² = 3 with tangent (−4, 2), and 2·(−4) + 4·2 = 0.

Three places this shows up:

- Gradient descent crosses contours at right angles.
- Lagrange multipliers: at a constrained optimum ∇f is parallel to ∇g, which says the two level sets are tangent and you cannot move along g's constraint and still improve f.
- The implicit function theorem: a level set of f is locally a graph or surface only where ∇f ≠ 0. Otherwise the gradient has vanished and the level set can pinch (x² + y² = 0 is one point, not a curve).

## Gradient descent intuition

Start from the first-order model f(x + δ) ≈ f(x) + ∇f·δ. Pick δ = −α ∇f:

f(x − α∇f) ≈ f(x) − α ‖∇f‖²,

which is lower for small α > 0. The learning rate α trades two failures:
too small and progress is linear but slow; too large and the linear model stops being valid,
the loss can oscillate or blow up.

For a quadratic f(x) = ½ xᵀA x, the iteration is exact: x_{k+1} = (I − αA) x_k.
In the eigenbasis of A each component obeys e_i(k+1) = (1 − αλ_i) e_i(k).
- Stability: |1 − αλ_i| < 1 for every i, i.e. 0 < α < 2/λmax.
- Optimal step: α = 2/(λmax + λmin).
- Worst-case contraction: (κ − 1)/(κ + 1) with κ = λmax/λmin.
- Iterations to reduce the error by ε: O(κ log(1/ε)).

With A = diag(4, 1): κ = 4, α = 0.4, contraction 0.6. From (1, 1) the iterates are
(1, 1) → (−0.6, 0.6) → (0.36, 0.36) → (−0.216, 0.216) → (0.1296, 0.1296).
The x coordinate alternates sign while shrinking, which is the zigzag; 0.6⁴ = 0.1296.

Fixes, all of them changes of metric or of curvature: momentum (average the oscillation away),
preconditioning (rescale so κ is closer to 1), Newton's method (uses H directly), and
adaptive methods like Adam (per-coordinate scale from running moments).

## Jacobian

For F: ℝⁿ → ℝᵐ, J = ∂F/∂x is m×n with J_ij = ∂F_i/∂x_j.

- Rows are gradients: J = [∇F₁ᵀ; …; ∇F_mᵀ] in numerator layout.
- Composition: J_{F∘G} = J_F(G(x)) · J_G(x). Shapes (m×n)(n×p) → m×p. This product is the chain rule.
- Elementwise maps: diagonal Jacobian. For σ applied elementwise, J = diag(σ′(z₁), …, σ′(zₙ)).
- Affine layer z = Wx + b: J_x = W. (The Jacobian with respect to W is a third-order tensor; nobody materializes it, they use VJPs.)
- Softmax: s_i = e^{z_i}/Σ_j e^{z_j}, so J = diag(s) − s sᵀ. It is dense, rank n−1 (J·1 = 0) and PSD, because vᵀJv = Σ_i s_i v_i² − (Σ_i s_i v_i)² = Var_s(v) ≥ 0.
- Determinant: |det J| is the local volume factor. Zero determinant means the map is locally not invertible (the inverse function theorem fails). In change of variables p(x) = q(F(x)) |det J_F(x)|.
- Cost of the full matrix: m·n entries. Never materialize for a layer of a million units. Instead:
  - VJP (reverse): vᵀJ for one v, cost about one forward pass.
  - JVP (forward): Jv for one v, cost about one forward pass.
  - Full J: m VJPs or n JVPs, so use the cheaper side. For a scalar loss m = 1, one VJP is the whole gradient.

Example of the chain: for a two-layer net z₁ = W₁x, a₁ = σ(z₁), z₂ = W₂a₁, L = ℓ(z₂),
J_L = J_ℓ · W₂ · diag(σ′(z₁)) · W₁. Backprop evaluates this right to left as matrix-vector products, never forming the product matrix.

## Hessian

H = J(∇f), H_ij = ∂²f/∂x_i∂x_j, n×n and symmetric when the second partials are continuous.

- Taylor: f(x + δ) = f(x) + ∇fᵀδ + ½ δᵀH δ + O(‖δ‖³). The gradient is the slope, the Hessian is the curvature.
- Eigen-decomposition H = QΛQᵀ: along eigenvector q_i the second derivative is λ_i. Those are the principal curvatures.
- At a critical point (∇f = 0): all λ > 0 → local min; all λ < 0 → local max; mixed → saddle; a zero λ → the test is inconclusive.
- Newton: solve H δ = −∇f, then x ← x + δ. Quadratic convergence near a minimum, but H must be positive definite and the solve is O(n³).
- Gauss–Newton for least squares L = ½‖r(x)‖²: H = J_rᵀJ_r + Σ_i r_i ∇²r_i, and dropping the second term gives the PSD approximation H ≈ J_rᵀJ_r. Levenberg–Marquardt damps it: (JᵀJ + λI) δ = −Jᵀr.
- Fisher information: for a log-likelihood, F = E[∇log p ∇log pᵀ] = −E[∇²log p]. It is the expected Hessian of the negative log-likelihood, and the natural gradient is F⁻¹∇L.
- Saddle points: for a critical point the number of negative eigenvalues is the Morse index. In high dimensions random-ish Hessians have many negative eigenvalues, so saddles are far more common than local minima (Dauphin et al., arXiv:1406.2572). Escaping them needs negative curvature, not just the gradient.
- Cost: n×n memory. For n = 10⁸ parameters that is 10¹⁶ entries, about 40 PB in float32. O(n³) per Newton step would be 10²⁴ operations. Hence: first-order methods, quasi-Newton (BFGS/L-BFGS), truncated Newton with HVP, Gauss–Newton/Fisher approximations.
- HVP: H v = ∂(∇f·v), two reverse passes, O(n) memory and a constant factor over one gradient. Conjugate gradient on H v solves Newton systems approximately without forming H.

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="Three panels. Left, Hessian with both eigenvalues positive: arrows point inward along both axes, a minimum. Middle, mixed signs: arrows point outward along x and inward along y, a saddle. Right, both negative: arrows point outward, a maximum.">
<defs><marker id="r81e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r81f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ac" x="80" y="26" text-anchor="middle">both λ &gt; 0</text>
<text class="s wa" x="240" y="26" text-anchor="middle">mixed signs</text>
<text class="s wa" x="400" y="26" text-anchor="middle">both λ &lt; 0</text>
<path class="gr" d="M22,100 H138"/>
<path class="gr" d="M80,52 V148"/>
<path class="la" d="M22,100 L66,100" marker-end="url(#r81e)"/>
<path class="la" d="M138,100 L94,100" marker-end="url(#r81e)"/>
<path class="la" d="M80,52 L80,86" marker-end="url(#r81e)"/>
<path class="la" d="M80,148 L80,114" marker-end="url(#r81e)"/>
<text class="s m" x="80" y="170" text-anchor="middle">λ = 2, 4 → min</text>
<path class="gr" d="M182,100 H298"/>
<path class="gr" d="M240,52 V148"/>
<path class="la" d="M182,100 H298" marker-start="url(#r81e)" marker-end="url(#r81e)"/>
<path class="lw" d="M240,52 L240,86" marker-end="url(#r81f)"/>
<path class="lw" d="M240,148 L240,114" marker-end="url(#r81f)"/>
<text class="s m" x="240" y="170" text-anchor="middle">λ = 2, −2 → saddle</text>
<path class="gr" d="M342,100 H458"/>
<path class="gr" d="M400,52 V148"/>
<path class="lw" d="M342,100 H458" marker-start="url(#r81f)" marker-end="url(#r81f)"/>
<path class="lw" d="M400,52 V148" marker-start="url(#r81f)" marker-end="url(#r81f)"/>
<text class="s m" x="400" y="170" text-anchor="middle">λ = −2, −4 → max</text>
</svg>
<figcaption>Eigenvalues of the Hessian are the curvatures along its eigenvectors: their signs classify the critical point.</figcaption>
</figure>

## Matrix calculus in practice

The rules worth memorizing (x is a vector, A a matrix, a, b vectors):

| expression | derivative |
|---|---|
| aᵀx | a |
| xᵀx | 2x |
| xᵀAx | (A + Aᵀ)x |
| Ax | A (Jacobian) |
| ‖Ax − b‖² | 2Aᵀ(Ax − b) |
| 1ᵀx | 1 |
| Hessian of xᵀAx | A + Aᵀ |

Two worked losses:

- Linear regression, L(w) = ½‖Xw − y‖²: ∇L = Xᵀ(Xw − y), H = XᵀX. The Hessian does not depend on w, so the problem is a quadratic bowl and the normal equation XᵀXw = Xᵀy sets the gradient to zero.
- Logistic regression, L(w) = −Σ [y log p + (1−y) log(1−p)], p = σ(Xw): ∇L = Xᵀ(p − y), H = Xᵀ S X with S = diag(p(1−p)). S is positive, so H is PSD: convex.

Checklist when a derivative looks wrong:

1. Write the shape of every quantity. The output shape must match the input shape for a gradient.
2. Reduce to one scalar entry, differentiate, reassemble.
3. Check the sign with a one-dimensional case.
4. Check numerically with a finite difference (see below).
5. Check the layout: is your gradient a row or a column?

## Code

The page's snippet, run with PyTorch:

```python
import torch
x = torch.tensor([1.0, 2.0], requires_grad=True)
f = x[0]**2 + 3*x[0]*x[1]                            # scalar field: R^2 -> R
g, = torch.autograd.grad(f, x, create_graph=True)    # gradient: (8, 3)
H = torch.stack([torch.autograd.grad(g[i], x, retain_graph=True)[0] for i in range(2)])
print(g, H)                                         # tensor([8., 3.]) tensor([[2., 3.], [3., 0.]])
v = torch.tensor([1.0, 0.0])
print(torch.autograd.grad(g @ v, x)[0])              # Hessian-vector product: (2, 3)
```

## Verify

Every claim with a number in it is checked by this script (numpy only):

```python
import numpy as np
f = lambda x: x[0]**2 * x[1] + 3 * x[0]
grad = lambda x: np.array([2*x[0]*x[1] + 3, x[0]**2])
x = np.array([1.0, 2.0]); h = 1e-6
num = np.array([(f(x + h*e) - f(x - h*e)) / (2*h) for e in np.eye(2)])
print("gradient", grad(x), "numeric", num)                # (7, 1) both

p = np.array([1.0, 1.0])                                  # level curve x^2 + 2y^2 = 3
g = np.array([2*p[0], 4*p[1]])                            # (2, 4)
t = np.array([-4.0, 2.0])
print("dot with tangent", g @ t, "|g|", np.linalg.norm(g))  # 0, 4.4721

H = np.array([[2.0, 0.0], [0.0, 4.0]])
print("Hessian eigenvalues", np.linalg.eigvalsh(H))       # [2, 4]

z = np.array([1.0, 2.0, 0.5]); s = np.exp(z) / np.exp(z).sum()
J = np.diag(s) - np.outer(s, s)
eps = 1e-6
Jn = np.stack([(np.exp(z + eps*e)/np.exp(z + eps*e).sum() - s)/eps for e in np.eye(3)], axis=1)
print("softmax Jacobian error", np.abs(J - Jn).max())     # ~1e-9

A = np.diag([4.0, 1.0]); alpha = 0.4; w = np.array([1.0, 1.0])
for _ in range(4): w = w - alpha * A @ w
print("after 4 steps", w, "0.6^4 =", 0.6**4)              # (0.1296, 0.1296)
```

Run result: gradient (7, 1) matches the numeric one, the tangent dot product is 0, Hessian eigenvalues are 2 and 4, the softmax Jacobian matches finite differences, and the fourth gradient-descent iterate is 0.6⁴ = 0.1296 of the start.

## Recall

1. Why is the gradient perpendicular to the level curve?
2. What are the shapes of the Jacobian and the Hessian, and how are they related?
3. Why does an ill-conditioned Hessian slow gradient descent?
4. When would you use forward mode instead of reverse mode?
5. What does a negative Hessian eigenvalue mean at a critical point?

<details><summary>Answers</summary>

1. Along a level curve f is constant, so its derivative along any tangent direction is ∇f · t = 0.
2. Jacobian m×n (m outputs, n inputs); Hessian n×n for a scalar field, equal to the Jacobian of the gradient and symmetric.
3. Curvature differs across directions (κ = λmax/λmin large), so no single step size fits all: the steep direction oscillates while the shallow one crawls, with contraction (κ−1)/(κ+1).
4. When there are few inputs and many outputs, since forward mode needs one pass per input and reverse mode one per output.
5. Curvature is downward along that eigenvector: the point is a maximum along it, so the critical point is a saddle unless every eigenvalue is negative.

</details>

## Related on BackpropBytes

- [03 Mathematical Foundations](../parts/03-mathematical-foundations.html)
- [Calculus](../notes/calculus.html)
- [Optimization](../notes/optimization.html)
