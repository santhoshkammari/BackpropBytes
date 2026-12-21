# 195 — Optimization theory: landscapes & convexity

**Part:** 05 Deep Learning > Optimization — Optimizers & Learning-Rate Schedules
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## What optimization is

Optimization is choosing the best point from a set: minimize f(x) over x ∈ C. f is the objective (loss, cost, energy), x the decision variables (in ML, the parameters θ), and C the feasible set (here mostly all of Rⁿ). x* is a global minimizer if f(x*) ≤ f(x) for every feasible x, and a local minimizer if the inequality only holds in a neighborhood of x* (Nocedal & Wright: https://link.springer.com/book/10.1007/978-0-387-40065-5; Boyd & Vandenberghe: https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf).

Almost all of machine learning is this problem in disguise. Training minimizes the empirical risk, the average loss over the training set, plus a regularizer:

L(θ) = (1/N) Σᵢ ℓ(f_θ(xᵢ), yᵢ) + λR(θ).

Every optimizer in this part (SGD, momentum, Adam) is a rule for walking downhill on that L. Two properties decide how hard the walk is: whether L is convex, and whether it is smooth (how fast the gradient changes). The rest of this note is what the gradient tells you, what the Taylor expansion promises, what can actually be guaranteed, and what the landscape of a neural net looks like.

## The gradient, read correctly ⭐

For f: Rⁿ → R differentiable, the gradient ∇f(x) is the vector of partial derivatives (∂f/∂xᵢ). Three readings matter:

- **Directional derivative.** For any direction d, the derivative of t ↦ f(x + td) at 0 is ∇f(x)·d. The gradient is the linear functional that turns a direction into a slope (Boyd & Vandenberghe §3.1.3: https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf).
- **Steepest ascent.** Among unit directions ‖d‖ = 1, ∇f·d is largest at d = ∇f/‖∇f‖ and smallest at d = −∇f/‖∇f‖ (Cauchy–Schwarz). So ∇f points uphill and −∇f is the steepest descent direction (Nocedal & Wright: https://link.springer.com/book/10.1007/978-0-387-40065-5).
- **Normal to level sets.** If x(t) stays on the level set f = c, then d/dt f(x(t)) = ∇f·x′(t) = 0: the gradient is orthogonal to every direction along the level curve (MIT 6.7220 Lecture 17: https://ocw.mit.edu/courses/6-7220j-nonlinear-optimization-spring-2025/mit6_7220_s25_lec17.pdf).

What it does not tell you is curvature. The gradient is a first derivative, so it is blind to whether a zero-gradient point is a minimum, a maximum or a saddle. That is the Hessian's job.

In ML the gradient is also the only thing you can afford. Reverse-mode autodiff gives ∇L at about the cost of one forward pass, independent of the number of parameters, while the Hessian is P×P and out of reach (Goodfellow et al., Deep Learning ch. 6: https://www.deeplearningbook.org/contents/numerical.html).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Three level curves of a convex function. At a point on the middle curve the gradient arrow points outward, perpendicular to the curve, and the negative gradient points inward. A dashed tangent line touches the curve at the point.">
<defs><marker id="p195a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p195b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Gradient is normal to the level curve</text>
<ellipse class="gr" cx="240" cy="160" rx="170" ry="85"/>
<ellipse class="gr" cx="240" cy="160" rx="110" ry="55"/>
<ellipse class="gr" cx="240" cy="160" rx="55" ry="27"/>
<path class="ln dash" d="M264,226 L372,172"/>
<circle class="fa" cx="318" cy="199" r="4"/>
<path class="la" d="M318,199 L349,136" marker-end="url(#p195a)"/>
<path class="lo" d="M318,199 L287,262" marker-end="url(#p195b)"/>
<text class="s ac" x="356" y="128">∇f</text>
<text class="s ok" x="252" y="280">−∇f</text>
<text class="s m" x="378" y="170">tangent</text>
<text class="s m" x="304" y="216" text-anchor="end">xₖ</text>
<circle class="fo" cx="303" cy="231" r="3"/>
<text class="s ok" x="296" y="248" text-anchor="end">xₖ₊₁</text>
</svg>
<figcaption>Along a level curve f does not change, so the gradient has no component along it: ∇f points straight across, and −∇f is the steepest descent direction.</figcaption>
</figure>

## Taylor expansion: where updates come from

Every first-order method is a Taylor expansion truncated at some order.

First order: f(x + p) = f(x) + ∇f(x)·p + O(‖p‖²). Pick p to make the linear term as negative as possible while staying small: p = −η∇f(x), which is exactly gradient descent, xₖ₊₁ = xₖ − η∇f(xₖ). Equivalently, GD solves a regularized linear model, xₖ₊₁ = argmin_p f(xₖ) + ∇f(xₖ)·p + ‖p‖²/(2η): a trust region of radius roughly η around the current point.

Second order: f(x + p) = f(x) + ∇f(x)·p + ½pᵀ∇²f(x)p + O(‖p‖³). Minimizing the quadratic gives p = −H⁻¹∇f, which is Newton's method. If H ≻ 0, Newton is locally quadratically convergent, and on a quadratic it lands in one step (MIT 6.7220 Lecture 17: https://ocw.mit.edu/courses/6-7220j-nonlinear-optimization-spring-2025/mit6_7220_s25_lec17.pdf; Cambridge Lecture 15: https://www.damtp.cam.ac.uk/user/hf323/L23-III-OPT/lecture15.pdf). The price is forming and solving with H: O(n³) in the worst case. And H can have negative eigenvalues, so the Newton direction is not always a descent direction; practical Newton adds a line search or a trust region.

The Hessian's eigenvalues give the shape: along eigenvector vᵢ the curvature is λᵢ, so f bends up if λᵢ > 0 and down if λᵢ < 0. A quadratic with eigenvalues 1 and 100 is a long narrow valley; a gradient method zigzags across it while creeping along it.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="At a point x0 on a curve, the first-order model is the tangent line and the second-order model is a parabola matching the curvature. Newton's method jumps from x0 to the bottom of the parabola.">
<path class="gr" d="M60,190 H440"/>
<path class="gr" d="M240,120 V250"/>
<text class="s m" x="446" y="194">x</text>
<text class="s m" x="248" y="130">f</text>
<polyline class="ln" points="96,132.7 114,193.1 132,222.3 150,230 168,224.8 186,213.6 204,201.8 222,193.1 240,190 258,193.1 276,201.8 294,213.6 312,224.8 330,230 348,222.3 366,193.1 384,132.7"/>
<polyline class="ln dash" points="240,188 384,262"/>
<polyline class="la" points="240,140.8 258,170.7 276,194.6 294,212.7 312,224.8 330,231.1 348,231.5 366,226 384,214.6"/>
<circle class="fa" cx="312" cy="224.8" r="4"/>
<circle class="fo" cx="340" cy="232" r="4"/>
<path class="lo dash" d="M316,226 L336,231"/>
<text class="s m" x="306" y="242" text-anchor="end">x₀</text>
<text class="s m" x="120" y="44">1st order: f + ∇f·Δ (tangent)</text>
<text class="s ac" x="120" y="62">2nd order: f + ∇f·Δ + ½ΔᵀHΔ</text>
<text class="s ok" x="350" y="236">Newton: −H⁻¹∇f</text>
</svg>
<figcaption>The tangent is the first-order model; the parabola adds curvature. Newton jumps from x₀ to the parabola's bottom.</figcaption>
</figure>

## What descent guarantees

Assume f is L-smooth: ‖∇f(x) − ∇f(y)‖ ≤ L‖x − y‖. Then f is below its quadratic upper bound,

f(y) ≤ f(x) + ∇f(x)·(y − x) + (L/2)‖y − x‖².

Set y = x − η∇f(x):

f(xₖ₊₁) ≤ f(xₖ) − η(1 − ηL/2)‖∇f(xₖ)‖².

For η ≤ 1/L this is at most f(xₖ) − (η/2)‖∇f(xₖ)‖²: every step lowers the loss by a fixed fraction of the squared gradient norm. This is the descent lemma (Optimization for AI course: https://knoel99.github.io/polytechnique-llga/courses/m1p2-optimization-ai/index.html; Nocedal & Wright: https://link.springer.com/book/10.1007/978-0-387-40065-5).

Summing over K steps and telescoping with f ≥ f*:

min over k < K of ‖∇f(xₖ)‖² ≤ 2(f(x₀) − f*) / (ηK).

So GD reaches an ε-stationary point (‖∇f‖ ≤ ε) in O(1/ε²) iterations for a non-convex smooth f. That is the basic guarantee, and it promises stationarity only, not a minimum.

Add convexity and the rate on function values improves to O(1/K) with η = 1/L. Add Nesterov momentum and it becomes O(1/K²), which is optimal for first-order methods on smooth convex functions (Nesterov: https://link.springer.com/book/10.1007/978-3-319-91578-4; SIAM 2018: https://epubs.siam.org/doi/abs/10.1137/18M1186757). Add strong convexity (μ) or the weaker Polyak–Łojasiewicz condition ½‖∇f‖² ≥ μ(f − f*) and the rate becomes linear, (1 − μ/L)ᴷ (Polyak 1963; Karimi et al. 2016: https://link.springer.com/chapter/10.1007/978-3-319-46128-1_50). PL matters in ML because over-parameterized networks can satisfy it on a region without being convex.

For a quadratic with eigenvalues in [μ, L], GD with the optimal step 2/(L + μ) gives error × ((κ − 1)/(κ + 1))ᴷ with κ = L/μ: the condition number is the whole story (fmin.xyz: https://fmin.xyz/docs/visualizations/condition_number_gd.html). Heavy-ball momentum improves the constant and damps the zigzag (fmin.xyz: https://fmin.xyz/docs/methods/fom/heavy_ball.html).

For stochastic gradients the classical result is Robbins–Monro: with unbiased estimates and step sizes that shrink, SGD converges. With a constant step η and gradient-noise variance σ², the average squared gradient is O(1/K) + O(Lησ²), so a constant step leaves a noise floor of size ~ησ² and η must decay to converge to a stationary point (Robbins & Monro 1951: https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-22/issue-3/A-Stochastic-Approximation-Method/10.1214/aoms/1177729586.full; Bottou, Curtis & Nocedal 2018, Theorem 4.8: https://arxiv.org/abs/1606.04838). For non-smooth convex f, the subgradient method gets O(1/√K), and that is optimal (Cambridge Lecture 8: https://www.damtp.cam.ac.uk/user/hf323/L23-III-OPT/lecture8.pdf).

What the guarantees do not say: they do not say you reach a minimum. GD can converge to a saddle from a measure-zero set of starts, but with a random start and the strict-saddle property it converges to a local minimizer almost surely (Lee et al. 2016: http://proceedings.mlr.press/v49/lee16.pdf), and with perturbations it escapes saddles efficiently (Jin et al. 2017: http://proceedings.mlr.press/v70/jin17a/jin17a.pdf). Also, L is global only for simple losses; for a neural net it changes as you move.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two panels. Left: with step size at most 1 over L, the loss decreases every step. Right: with step size above 2 over L, the iterates overshoot and the loss oscillates with growing amplitude.">
<rect class="bx" x="20" y="40" width="210" height="220" rx="6"/>
<rect class="bx" x="250" y="40" width="210" height="220" rx="6"/>
<text class="h" x="125" y="64" text-anchor="middle">η ≤ 1/L</text>
<text class="h" x="355" y="64" text-anchor="middle">η &gt; 2/L</text>
<path class="gr" d="M40,220 H215"/>
<path class="gr" d="M40,90 V220"/>
<path class="gr" d="M270,220 H445"/>
<path class="gr" d="M270,90 V220"/>
<polyline class="lo" points="50,110 72,132 94,152 116,168 138,180 160,190 182,197 204,202"/>
<circle class="fo" cx="50" cy="110" r="3"/>
<circle class="fo" cx="94" cy="152" r="3"/>
<circle class="fo" cx="138" cy="180" r="3"/>
<circle class="fo" cx="182" cy="197" r="3"/>
<polyline class="lw" points="280,200 305,175 330,212 355,160 380,222 405,135 430,228"/>
<circle class="fw" cx="280" cy="200" r="3"/>
<circle class="fw" cx="330" cy="212" r="3"/>
<circle class="fw" cx="380" cy="222" r="3"/>
<circle class="fw" cx="430" cy="228" r="3"/>
<text class="s m" x="125" y="244" text-anchor="middle">every step lowers f</text>
<text class="s m" x="355" y="244" text-anchor="middle">overshoot: f grows</text>
<text class="s mono m" x="20" y="288">f(xₖ₊₁) ≤ f(xₖ) − (η/2)‖∇f(xₖ)‖² when η ≤ 1/L</text>
</svg>
<figcaption>The descent lemma is a sufficient condition: inside 1/L the loss is guaranteed to fall; past 2/L the sharpest direction flips sign and grows.</figcaption>
</figure>

## The loss landscape

L(θ) for a neural net is a function of millions of parameters; its graph is the loss landscape. The vocabulary:

- **Critical point**: ∇L(θ) = 0. Classified by the Hessian spectrum: all λ > 0 → local minimum, all λ < 0 → local maximum, mixed signs → saddle.
- **Basin**: the set of starting points that flow to a given critical point.
- **Flat or sharp minimum**: low or high curvature at the bottom; "sharpness" usually means λmax of the Hessian.

The interesting empirical facts, in rough order of confidence:

1. **Saddles, not bad minima, are the main obstacle in high dimensions.** Dauphin et al. 2014 argued from random matrix theory and spin-glass models that critical points with many negative-curvature directions dominate, so algorithms stall near saddles rather than at bad local minima (https://proceedings.neurips.cc/paper_files/paper/2014/file/04192426585542c54b96ba14445be996-Paper.pdf). The intuition: for a random Hessian, the chance that all n eigenvalues are positive is tiny, so minima are rare among critical points.
2. **Local minima tend to be good enough.** Spin-glass models of the loss (Choromanska et al. 2015: https://proceedings.mlr.press/v40/Choromanska15.pdf) suggest a landscape like a spherical spin glass: many local minima, but their values are close to the global one and the bad ones are rare. This is a model, not a theorem about real nets.
3. **Over-parameterization gives many equivalent minima.** Permuting hidden units, or rescaling ReLU layers, gives exactly the same function. More strongly, distinct optima are connected by simple paths along which the loss stays nearly constant (mode connectivity, Garipov et al. 2018: https://arxiv.org/abs/1802.10026). So "which minimum" matters less than was feared.
4. **The Hessian spectrum is a bulk near zero plus a few outliers.** In trained nets the bulk is small, a consequence of over-parameterization, and the number of large positive outliers is close to the number of classes (Sagun et al. 2017: https://arxiv.org/abs/1703.00564; Ghorbani et al. 2019: https://icml.cc/virtual/2019/oral/4686).
5. **Flatness and generalization are not settled.** Keskar et al. 2017 found large-batch training lands in sharp minima with worse test error (https://arxiv.org/abs/1609.04836), but Dinh et al. 2017 showed sharpness is not invariant to reparameterization: a ReLU net can be rescaled to make any minimum arbitrarily sharp without changing the function, so raw-parameter flatness cannot be the explanation (http://proceedings.mlr.press/v70/dinh17b.html). A scale-invariant notion of sharpness is needed.
6. **The dynamics do not stay where the quadratic theory says.** Cohen et al. 2021 observed the "edge of stability": full-batch GD on nets pushes λmax(H) up until it hovers just above 2/η, where the quadratic model would diverge; the loss still falls over long timescales while oscillating on short ones (https://arxiv.org/abs/2103.00065).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A one-dimensional slice of a loss landscape. The curve has a local minimum, a local maximum, a flat region and a deeper global minimum. The axes are theta and loss.">
<path class="gr" d="M40,250 H460"/>
<path class="gr" d="M40,60 V250"/>
<text class="s m" x="452" y="268">θ</text>
<text class="s m" x="14" y="64">loss</text>
<polyline class="ln" points="50,80 70,120 90,150 110,168 130,176 150,172 170,155 190,130 210,112 230,118 250,140 270,160 290,170 310,172 330,170 350,180 370,200 390,212 410,205 430,180 450,150"/>
<circle class="fo" cx="130" cy="176" r="4"/>
<circle class="fw" cx="210" cy="112" r="4"/>
<circle class="fm" cx="310" cy="172" r="4"/>
<circle class="fo" cx="390" cy="212" r="4"/>
<text class="s ok" x="130" y="196" text-anchor="middle">local min</text>
<text class="s wa" x="210" y="100" text-anchor="middle">local max</text>
<text class="s m" x="310" y="192" text-anchor="middle">flat region</text>
<text class="s ok" x="390" y="232" text-anchor="middle">global min</text>
<text class="s m" x="40" y="42">one 1D slice of L(θ)</text>
</svg>
<figcaption>A slice hides the geometry: in higher dimensions a point can look like a minimum in this slice and still be a saddle. Minima, maxima and plateaus are all critical points.</figcaption>
</figure>

## Visualizing a landscape you cannot see

You cannot plot a million-dimensional function. The standard methods cut it down:

- **1D interpolation.** Pick θ₀ and θ₁ (init and final weights) and plot α ↦ L(θ₀ + α(θ₁ − θ₀)). Goodfellow et al. 2015 found the loss decreased monotonically along this path for MNIST maxout nets (https://arxiv.org/abs/1412.6544); but the result is model-specific, and later work showed many nets have barriers along linear paths (Vlaar & Frankle 2022: https://proceedings.mlr.press/v162/vlaar22a/vlaar22a.pdf).
- **2D random directions.** Plot L(θ* + αδ₁ + βδ₂) as a contour map with random directions δ₁, δ₂. The catch: for ReLU nets the scale of weights differs by layer, so raw random directions are meaningless (a small change in a big layer is nothing, the same change in a small layer is huge). Li et al. 2018 introduced **filter normalization**: normalize each filter's direction to that filter's weight norm, so a step of size α changes every filter by the same relative amount (paper: https://arxiv.org/abs/1712.09913; code: https://github.com/tomgoldstein/loss-landscape). With it, residual nets show much flatter landscapes than plain nets; without it, every landscape looks sharp and chaotic.
- **Path-based views.** Instead of straight lines, optimize a curve between two minima with a penalty for high loss (Garipov et al. 2018): this gives the mode-connectivity picture above.
- **Spectral views.** Plot the Hessian eigenvalue density, or λmax during training: cheaper than a 2D plot and directly tied to the dynamics and to sharpness.

The lesson: a landscape picture is a projection, and the projection (direction choice, normalization) can change the conclusion. Quote a landscape figure only together with its method.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A contour map of the loss around the trained parameters, drawn over two axes delta one and delta two. Each closed curve is a level set of equal loss, and the trained point sits in the middle where the loss is lowest.">
<defs><marker id="p195c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">2D slice through θ*</text>
<path class="gr" d="M60,250 H440"/>
<path class="gr" d="M60,250 V50"/>
<path class="gr" d="M60,250 H440" marker-end="url(#p195c)"/>
<path class="gr" d="M60,250 V50" marker-end="url(#p195c)"/>
<text class="s m" x="442" y="268">δ₁</text>
<text class="s m" x="36" y="54">δ₂</text>
<path class="gr" d="M240,100 C285,100 310,125 305,155 C300,190 270,205 240,200 C205,195 185,170 190,145 C195,118 215,100 240,100 Z"/>
<path class="gr" d="M240,75 C315,75 360,115 355,160 C350,215 300,240 240,235 C175,230 135,195 140,145 C145,100 185,75 240,75 Z"/>
<path class="la" d="M240,55 C340,55 400,110 395,165 C390,235 320,265 240,260 C150,255 100,210 105,150 C110,90 165,55 240,55 Z"/>
<circle class="fo" cx="240" cy="150" r="5"/>
<text class="s ok" x="252" y="146">θ*</text>
<text class="s m" x="300" y="132">lower loss</text>
<text class="s m" x="320" y="88">higher loss</text>
<text class="s mono m" x="20" y="288">L(θ* + αδ₁ + βδ₂)</text>
</svg>
<figcaption>Each closed curve is a level set of equal loss in a 2D slice; the trained point θ* sits inside. Normalizing the directions first is what makes the picture comparable across layers.</figcaption>
</figure>

## Convex vs. non-convex

**Convex.** f is convex if dom f is convex and f(θx + (1−θ)y) ≤ θf(x) + (1−θ)f(y) for all x, y and θ ∈ [0,1] (Boyd & Vandenberghe §3.1.1: https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf). Equivalent facts:

- the epigraph is a convex set, and every sublevel set {x : f(x) ≤ c} is convex;
- first-order condition: f(y) ≥ f(x) + ∇f(x)·(y − x) for all y (the tangent plane is a global lower bound);
- second-order condition: ∇²f(x) ⪰ 0 wherever it exists;
- any local minimum is global, and if f is strictly convex the minimizer is unique;
- 0 ∈ ∂f(x*) iff x* is a global minimizer (subgradient optimality, also for non-smooth convex f; MIPT lecture: https://mipt24.fmin.xyz/lectures/7.pdf).

Examples: affine functions, quadratics xᵀAx + bᵀx + c with A ⪰ 0, norms, max, hinge loss, logistic loss in the weights of a linear model, negative log-likelihood of an exponential family in its natural parameters, ridge regression, LASSO (least squares + ℓ1).

**Non-convex.** Everything with a product or a composition of different nonlinearities: neural nets, matrix factorization, k-means, GANs, adversarial training. There can be many local minima, saddles, plateaus. Neural-net losses are non-convex in the weights, but some pieces are still convex: for fixed hidden features the loss is convex in the last layer; it is convex in the logits for cross-entropy; and very wide networks behave near-convexly around initialization (the NTK regime).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two panels. Left, convex: the chord between two points stays above the curve, which has one minimum. Right, non-convex: the curve rises above the chord and has two minima, so a local minimum is not global.">
<text class="h" x="125" y="22" text-anchor="middle">convex</text>
<text class="h" x="355" y="22" text-anchor="middle">non-convex</text>
<rect class="bx" x="20" y="32" width="210" height="210" rx="6"/>
<rect class="bx" x="250" y="32" width="210" height="210" rx="6"/>
<path class="ln" d="M40,80 H200"/>
<text class="s m" x="120" y="72" text-anchor="middle">chord</text>
<polyline class="la" points="40,80 60,132.5 80,170 100,192.5 120,200 140,192.5 160,170 180,132.5 200,80"/>
<circle class="fo" cx="120" cy="200" r="4"/>
<text class="s ok" x="125" y="222" text-anchor="middle">one minimum</text>
<text class="s m" x="125" y="240" text-anchor="middle">chord stays above f</text>
<path class="ln" d="M270,120 H440"/>
<text class="s m" x="300" y="112" text-anchor="middle">chord</text>
<polyline class="la" points="270,120 285,150 300,175 315,190 330,175 345,140 360,60 375,140 390,175 405,200 420,180 440,120"/>
<circle class="fo" cx="315" cy="190" r="4"/>
<circle class="fw" cx="405" cy="200" r="4"/>
<text class="s m" x="315" y="212" text-anchor="middle">local min</text>
<text class="s ok" x="405" y="222" text-anchor="middle">global min</text>
<text class="s m" x="355" y="240" text-anchor="middle">f rises above the chord</text>
</svg>
<figcaption>Convexity is a chord test: the segment between any two graph points must stay above the graph. One counterexample (right) is enough to lose it, and with it the local-equals-global guarantee.</figcaption>
</figure>

## What convexity buys you

1. **Stopping rule.** ∇f = 0 certifies global optimality (0 ∈ ∂f for the non-smooth case). In the non-convex case it certifies nothing.
2. **Certificates and duality.** Convex problems have dual bounds; under Slater's condition strong duality holds, so a solver can prove how far it is from optimal. No such bound exists in general for nets.
3. **Optimal rates.** GD O(1/K), accelerated O(1/K²), linear under strong convexity: these match known lower bounds, so first-order methods cannot do better in the worst case (Nesterov: https://link.springer.com/book/10.1007/978-3-319-91578-4; Bubeck 2015: https://arxiv.org/abs/1405.4980).
4. **Robust solvers.** Newton with line search, interior-point methods, simplex: convex problems are solved in practice and in theory (LP, SDP, SOCP). The convex toolbox is why "formulate it convexly" is a winning move whenever possible.
5. **Where ML theory borrows from.** For nets, convexity is used locally: near a minimum the Hessian is PSD, so the problem is locally convex, and over-parameterized nets can satisfy PL on a region, giving the linear rates above without convexity. The convex case is the reference model, not the typical case.

One line to keep: convexity turns "find a stationary point" into "solve the problem". For neural nets you keep the gradient machinery, lose the guarantee, and lean on the empirical landscape.

## Source list

1. Boyd & Vandenberghe, *Convex Optimization* — https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf
2. Nocedal & Wright, *Numerical Optimization* — https://link.springer.com/book/10.1007/978-0-387-40065-5
3. Goodfellow, Bengio & Courville, *Deep Learning*, ch. 6 (numerical computation) — https://www.deeplearningbook.org/contents/numerical.html
4. Nesterov, *Lectures on Convex Optimization* — https://link.springer.com/book/10.1007/978-3-319-91578-4
5. Bubeck, *Convex Optimization: Algorithms and Complexity* (2015) — https://arxiv.org/abs/1405.4980
6. MIT 6.7220 Lecture 17, Hessians, preconditioning and Newton's method — https://ocw.mit.edu/courses/6-7220j-nonlinear-optimization-spring-2025/mit6_7220_s25_lec17.pdf
7. Cambridge III OPT Lecture 15, Newton's method — https://www.damtp.cam.ac.uk/user/hf323/L23-III-OPT/lecture15.pdf
8. Cambridge III OPT Lecture 8, Subgradient method — https://www.damtp.cam.ac.uk/user/hf323/L23-III-OPT/lecture8.pdf
9. MIPT lecture notes, Subgradient and optimality conditions — https://mipt24.fmin.xyz/lectures/7.pdf
10. "Optimization for AI" course, gradient descent convergence and the descent lemma — https://knoel99.github.io/polytechnique-llga/courses/m1p2-optimization-ai/index.html
11. fmin.xyz, Condition number and gradient descent — https://fmin.xyz/docs/visualizations/condition_number_gd.html
12. fmin.xyz, Heavy ball method — https://fmin.xyz/docs/methods/fom/heavy_ball.html
13. Robbins & Monro, A Stochastic Approximation Method (1951) — https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-22/issue-3/A-Stochastic-Approximation-Method/10.1214/aoms/1177729586.full
14. Bottou, Curtis & Nocedal, Optimization Methods for Large-Scale Machine Learning (2018) — https://arxiv.org/abs/1606.04838
15. Karimi, Nutini & Schmidt, Linear Convergence under the Polyak–Łojasiewicz Condition (2016) — https://link.springer.com/chapter/10.1007/978-3-319-46128-1_50
16. Aujol, Dossal & Rondepierre, Optimal Convergence Rates for Nesterov Acceleration (SIAM 2019) — https://epubs.siam.org/doi/abs/10.1137/18M1186757
17. Dauphin et al., Identifying and Attacking the Saddle Point Problem (NeurIPS 2014) — https://proceedings.neurips.cc/paper_files/paper/2014/file/04192426585542c54b96ba14445be996-Paper.pdf
18. Choromanska et al., The Loss Surfaces of Multilayer Networks (AISTATS 2015) — https://proceedings.mlr.press/v40/Choromanska15.pdf
19. Lee et al., Gradient Descent Only Converges to Minimizers (COLT 2016) — http://proceedings.mlr.press/v49/lee16.pdf
20. Jin et al., How to Escape Saddle Points Efficiently (ICML 2017) — http://proceedings.mlr.press/v70/jin17a/jin17a.pdf
21. Ge et al., Escaping From Saddle Points (COLT 2015) — https://proceedings.mlr.press/v40/Ge15.pdf
22. Li et al., Visualizing the Loss Landscape of Neural Nets (NeurIPS 2018) — https://arxiv.org/abs/1712.09913
23. Goodfellow, Vinyals & Saxe, Qualitatively Characterizing Neural Network Optimization Problems (2015) — https://arxiv.org/abs/1412.6544
24. Vlaar & Frankle, What Can Linear Interpolation of Neural Network Loss Landscapes Tell Us? (ICML 2022) — https://proceedings.mlr.press/v162/vlaar22a/vlaar22a.pdf
25. Garipov et al., Loss Surfaces, Mode Connectivity, and Fast Ensembling of DNNs (NeurIPS 2018) — https://arxiv.org/abs/1802.10026
26. Keskar et al., On Large-Batch Training for Deep Learning (ICLR 2017) — https://arxiv.org/abs/1609.04836
27. Dinh et al., Sharp Minima Can Generalize For Deep Nets (ICML 2017) — http://proceedings.mlr.press/v70/dinh17b.html
28. Cohen et al., Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability (ICLR 2021) — https://arxiv.org/abs/2103.00065
29. Sagun et al., Empirical Analysis of the Hessian of Over-Parametrized Neural Networks (2017) — https://arxiv.org/abs/1703.00564
30. Ghorbani, Krishnan & Xiao, An Investigation into Neural Net Optimization via Hessian Eigenvalue Density (ICML 2019) — https://icml.cc/virtual/2019/oral/4686
