# 177 — The Landscape Metaphor

**Part:** 05 Deep Learning · Loss Functions
**Status:** done
**Started:** 2026-12-21
**Method:** define the object → formalize the geometry → look at real networks → decide what the metaphor is good for

## What we are looking at

A loss function is a scalar field over parameter space. Fix the data and the loss, and every parameter vector θ gets one number L(θ). Plot that number as height and you get the "landscape". Training is a walk downhill. The metaphor earns its keep because nearly every optimization fact we use (step size, momentum, saddle points, sharpness, batch norm) is a statement about the geometry of L.

Two layers:
1. **Loss fundamentals** — what L is, where it comes from, and how the choice of L changes the shape.
2. **Landscape geometry** — gradient, Hessian, critical points, conditioning, basins, and what real network landscapes look like.

## Deep reads

### Source 1: Loss functions are likelihoods in disguise

**Where:** Deep Learning (Goodfellow, Bengio, Courville) ch5 §5.5 "Maximum Likelihood Estimation"; Wikipedia "Loss function".

- A loss maps (prediction, target) to a scalar. Training minimizes the empirical risk:

```text
J(θ) = (1/n) Σᵢ L(f(xᵢ; θ), yᵢ)
```

- Maximum likelihood: assume y | x has density p(y | f(x; θ)). Then

```text
argmin_θ -Σᵢ log p(yᵢ | f(xᵢ; θ))  =  argmax_θ Πᵢ p(yᵢ | f(xᵢ; θ))
```

  Minimizing a loss is maximizing likelihood under the noise model that loss implies.
- Every standard loss is a negative log-likelihood of some noise model, and the noise model decides what the model converges to:

| loss | form | noise model | estimates |
| --- | --- | --- | --- |
| squared error | (y − ŷ)² | Gaussian | conditional mean |
| absolute error | \|y − ŷ\| | Laplace | conditional median |
| Huber(δ) | ½e² if \|e\| ≤ δ, else δ(\|e\| − δ/2) | Gaussian core, Laplace tails | between mean and median |
| binary cross-entropy | −[y log p + (1−y) log(1−p)] | Bernoulli | P(y=1 \| x) |
| categorical cross-entropy | −Σₖ yₖ log pₖ | categorical | class distribution |
| quantile (pinball) | q(y−ŷ)⁺ + (1−q)(ŷ−y)⁺ | asymmetric Laplace | q-quantile |

- Consequence: a loss is not a neutral measuring stick. It names a noise model, and the noise model names the estimand. MSE says "outliers are rare"; MAE says "outliers are part of the data".
- Regularization is a second term added to the same landscape. L2 adds a bowl centered at 0; L1 adds a diamond with ridges along the axes, so the optimum lands exactly on sparse coordinates (the subgradient contains 0 there).

### Source 2: A Tiny Prediction Problem

Three houses, predictions from the ch07 long read:

```text
House A: true 200k, predicted 210k, error  +10k
House B: true 350k, predicted 340k, error  -10k
House C: true 180k, predicted 400k, error +220k
```

The losses:

```text
MSE         = (10² + 10² + 220²)/3          = 16,200
MAE         = (10 + 10 + 220)/3             = 80
Huber(δ=15) = (50 + 50 + 3,187.5)/3         = 1,095.83
```

Share of the total coming from House C: 99.6% (MSE), 91.7% (MAE), 97.0% (Huber). Squaring turns an error 22× bigger into a penalty 484× bigger; absolute error keeps the ratio at 22×.

Per-sample gradients with respect to the prediction ŷ (n = 3):

```text
MSE:   2(ŷ − y)/n            → +6.67, −6.67, +146.67
MAE:   sign(ŷ − y)/n         → +0.33, −0.33, +0.33
Huber: clip(ŷ − y, −δ, δ)/n  → +3.33, −3.33, +5.00
```

House C gets 22× the MSE gradient of A but only 1.5× the Huber gradient.

Now the landscape part. Take the simplest model: one constant w for all three houses. The loss over w is a 1-D landscape, and its bottom depends on the loss:

```text
loss          bottom at w =    why
MSE               243.3        the mean of 200, 350, 180
MAE               200.0        the median
Huber δ=15        200.0        δ too small: behaves like MAE
Huber δ=100       240.0        in between
Huber δ→∞         243.3        becomes MSE
```

Same data, same model class, different loss → different optimum. The landscape is not a property of the data; it is a property of the pair (data, loss).

### Source 3: Landscape vocabulary and the quadratic model

**Where:** Deep Learning ch8 "Optimization for Training Deep Models"; Distill, "Why Momentum Really Works" (Goh, 2017).

- Parameters θ ∈ Rᵈ, loss L: Rᵈ → R.
- Gradient g = ∇L(θ): direction of steepest increase; descent uses −g.
- Hessian H = ∇²L(θ): symmetric d×d matrix of second derivatives. Around a point:

```text
L(θ + Δ) ≈ L(θ) + gᵀΔ + ½ ΔᵀHΔ
```

- **Critical point:** g = 0. Classify by the eigenvalues of H:
  - all λᵢ > 0 → local minimum (bowl)
  - all λᵢ < 0 → local maximum (hill)
  - mixed signs → **saddle point** (up in some directions, down in others)

  The number of negative eigenvalues is the *index* of the critical point.
- **Condition number** κ = λmax/λmin. κ = 1 is a circular bowl; large κ is a long narrow valley.
- For a quadratic with eigenvalues λᵢ, gradient descent with step size η converges iff 0 < ηλᵢ < 2 in every direction. So:
  - stability limit: η < 2/λmax
  - optimal step: η* = 2/(λmax + λmin)
  - best rate: ((κ−1)/(κ+1))² per step
  - momentum with optimal parameters: ((√κ−1)/(√κ+1))², i.e. the effective condition number drops from κ to √κ.
- Other terrain features:
  - **plateau** — gradient ≈ 0 over a large region (flat directions, slow progress)
  - **cliff** — loss rises steeply in a thin region; gradients can explode across it
  - **basin** — the region that flows to one minimum
  - **ridge** — a maximum in one direction and a minimum in another

### Source 4: What real network landscapes look like

- **Saddles, not bad minima, are the obstacle.** Dauphin et al. 2014 ("Identifying and attacking the saddle point problem in high-dimensional non-convex optimization", NeurIPS) argue that in high dimension most critical points are saddles, that gradient descent can stall near them, and propose saddle-free Newton. The heuristic: a local minimum needs all d eigenvalues positive, and for a random symmetric Hessian the signs are roughly balanced, so the chance is about 2⁻ᵈ.
- **The Hessian spectrum is mostly zero.** Sagun et al. 2017 ("Empirical Analysis of the Hessian of Over-Parametrized Neural Networks") find a bulk of near-zero eigenvalues plus a few large outliers: many flat directions, an effective dimension far below the parameter count. This is why second-order methods at scale are hard: the matrix is huge but low-rank in curvature.
- **Most minima are good.** Choromanska et al. 2015 ("The Loss Surfaces of Multilayer Networks") use a spin-glass analogy: many local minima exist, but most sit close to the global loss, and larger networks have fewer poor minima. "Stuck in a local minimum" is rarely the real failure mode.
- **Shape depends on architecture.** Li et al. 2018 ("Visualizing the Loss Landscape of Neural Nets", NeurIPS) plot filter-normalized random directions. ResNets with skip connections have smooth, almost convex basins; the same depth without skip connections is chaotic with many sharp local minima. Depth makes it worse, width makes it better, batch norm helps.
- **Batch norm changes geometry, not just scale.** Santurkar et al. 2018 ("How Does Batch Normalization Help Optimization?") show it is not mainly about internal covariate shift: BN makes the loss and its gradients more Lipschitz, so the landscape is smoother and larger steps stay stable.
- **Minima are connected.** Garipov et al. 2018 ("Loss Surfaces, Mode Connectivity, and Fast Ensembling of DNNs", NeurIPS): distinct minima are joined by simple low-loss curves (a polygonal chain with one bend, or a Bezier). Frankle et al. 2020 ("Linear Mode Connectivity and the Lottery Ticket Hypothesis", ICML): linear interpolation stays low-loss when the runs share an early training context; independent runs are unstable. Basins are rooms in one valley, not isolated wells.
- **Sharp versus flat is subtle.** Keskar et al. 2016 ("On Large-Batch Training for Deep Learning") found large batches converge to sharp minima that generalize worse, and proposed sharpness regularization. But Dinh et al. 2017 ("Sharp Minima Can Generalize For Deep Nets", ICML) showed sharpness is not invariant to reparameterization: rescale a ReLU layer and any minimum becomes arbitrarily sharp while the function is unchanged. A sharpness number is meaningless without naming the parameterization and scale. Still, explicitly searching for flat minima (SAM, Foret et al. 2021) improves generalization in practice.
- **Step size sets the curvature you end at.** Cohen et al. 2021 ("Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability", ICLR): during full-batch GD the top Hessian eigenvalue rises until λmax ≈ 2/η and then hovers there, while the loss is non-monotone. The optimizer is not descending a fixed landscape; it rides a stability boundary.
- **More parameters can help after they hurt.** Belkin et al. 2019 ("Reconciling modern machine-learning practice and the classical bias–variance trade-off", PNAS): test loss peaks at the interpolation threshold and falls again after it (double descent). At interpolation the landscape has a whole manifold of zero-loss minima.
- **The landscape always has a global minimum.** Zhang et al. 2017 ("Understanding deep learning requires rethinking generalization", ICLR): networks fit random labels perfectly. Generalization is not about the existence of a good minimum; it is about which minimum the algorithm's implicit bias finds.

<figure class="dg">
<svg viewBox="0 0 480 224" role="img" aria-label="Three critical points in two dimensions. Left: a minimum, level curves are nested ellipses, Hessian positive definite. Middle: a saddle, level curves are hyperbolas in four branches, Hessian has one positive and one negative eigenvalue. Right: a maximum, nested ellipses with Hessian negative definite.">
<text class="h" x="10" y="20">At a critical point, the Hessian's signs decide</text>
<ellipse class="ln" cx="80" cy="110" rx="20" ry="11"/>
<ellipse class="ln" cx="80" cy="110" rx="36" ry="20"/>
<ellipse class="ln" cx="80" cy="110" rx="52" ry="29"/>
<circle class="fo" cx="80" cy="110" r="4"/>
<text class="s" x="80" y="160" text-anchor="middle">minimum</text>
<text class="s m" x="80" y="178" text-anchor="middle">all λ &gt; 0</text>
<path class="ln dash" d="M240,50 L240,170"/>
<path class="ln dash" d="M170,110 L310,110"/>
<path class="ln" d="M205,75 Q240,95 275,75"/>
<path class="ln" d="M205,145 Q240,125 275,145"/>
<path class="ln" d="M215,80 Q195,110 215,140"/>
<path class="ln" d="M265,80 Q285,110 265,140"/>
<circle class="fm" cx="240" cy="110" r="4"/>
<text class="s" x="240" y="160" text-anchor="middle">saddle</text>
<text class="s m" x="240" y="178" text-anchor="middle">λ₁ &gt; 0, λ₂ &lt; 0</text>
<ellipse class="ln" cx="400" cy="110" rx="20" ry="11"/>
<ellipse class="ln" cx="400" cy="110" rx="36" ry="20"/>
<ellipse class="ln" cx="400" cy="110" rx="52" ry="29"/>
<circle class="fw" cx="400" cy="110" r="4"/>
<text class="s" x="400" y="160" text-anchor="middle">maximum</text>
<text class="s m" x="400" y="178" text-anchor="middle">all λ &lt; 0</text>
<text class="s m" x="10" y="212">Level curves of L: ellipses near a min or max, hyperbolas near a saddle.</text>
</svg>
<figcaption>At a critical point the gradient is zero; the sign of each Hessian eigenvalue decides whether that direction curves up or down.</figcaption>
</figure>

### Source 5: The loss sculpts the terrain

- Smoothness classes:
  - MSE is C∞: gradient 2e, Hessian 2, constant curvature. For linear models it has a unique minimum (normal equations), and it is sensitive to outliers.
  - MAE is C0 with a kink at 0: gradient ±1 elsewhere, subgradient [−1, 1] at 0, Hessian 0 almost everywhere. The landscape is piecewise linear with flat facets and sharp creases, so the optimizer keeps full speed near the bottom and oscillates. The optimum can be a whole interval when the median is not unique.
  - Huber is C1: gradient e inside δ and ±δ outside; curvature jumps from 1 to 0 at ±δ. Precise near the bottom, robust far away.
  - Cross-entropy with logits: gradient with respect to the logit is p − y. It saturates as p → y (bounded gradient) but the loss grows like −log p as p → 0 (a log barrier). That barrier is what makes confident mistakes so expensive.
- Regularizers add explicit structure: L2 adds λI to the Hessian (rounder bowl, better conditioning); L1 adds ridge lines where the subgradient can contain 0, producing exact zeros.
- Loss choice also changes the condition number. Squared error on features X has Hessian 2XᵀX; a different loss changes the local curvature near the optimum, so the same optimizer may need a different step size.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="One-dimensional dynamics of gradient descent on a quadratic. Four sequences of w over time: eta-lambda 0.2 decays slowly, 1.0 reaches zero in one step, 1.6 oscillates with shrinking amplitude, 2.05 grows without bound. The update is w next equals (1 minus eta lambda) times w.">
<text class="h" x="10" y="20">Step size on a quadratic: wₜ₊₁ = (1 − ηλ) wₜ</text>
<line class="gr" x1="50" y1="130" x2="430" y2="130"/>
<line class="gr" x1="50" y1="46" x2="50" y2="214"/>
<text class="s m" x="42" y="134" text-anchor="end">0</text>
<text class="s m" x="50" y="226" text-anchor="middle">t = 0</text>
<text class="s m" x="430" y="226" text-anchor="middle">t = 5</text>
<text class="s m" x="14" y="50">w</text>
<polyline class="ln" points="50,50 125,66 200,78.8 275,89 350,97.2 425,103.8"/>
<polyline class="la" points="50,50 125,130 200,130 275,130 350,130 425,130"/>
<polyline class="lw" points="50,50 125,178 200,101.2 275,147.3 350,119.6 425,136.2"/>
<polyline class="ln dash" points="50,50 125,214 200,41.8 275,222.6 350,32.7"/>
<circle class="fm" cx="50" cy="50" r="3.5"/>
<line class="ln" x1="50" y1="244" x2="70" y2="244"/>
<text class="s" x="76" y="248">ηλ = 0.2</text>
<line class="la" x1="150" y1="244" x2="170" y2="244"/>
<text class="s ac" x="176" y="248">1.0</text>
<line class="lw" x1="250" y1="244" x2="270" y2="244"/>
<text class="s wa" x="276" y="248">1.6</text>
<line class="ln dash" x1="350" y1="244" x2="370" y2="244"/>
<text class="s" x="376" y="248">2.05</text>
<text class="s m" x="10" y="266">Stable only while |1 − ηλ| &lt; 1, i.e. 0 &lt; ηλ &lt; 2.</text>
</svg>
<figcaption>Each eigenvalue of the Hessian is a 1-D quadratic; the step size must stay inside the window 0 &lt; ηλ &lt; 2 for every one of them.</figcaption>
</figure>

### Source 6: Using the metaphor without fooling yourself

- It is a 2-D picture of a d-dimensional object. Valleys, ridges and "the bottom" are low-dimensional intuitions: in high dimension you can be at a minimum in 10⁶ directions and flat in the rest.
- A critical point is not necessarily a minimum. Before calling a run converged, check curvature (top Hessian eigenvalue by power iteration, or a finite difference along a random direction).
- Curvature is not invariant under reparameterization (Dinh et al. 2017). Any flatness statement needs units, a normalization, and ideally a comparison at fixed function.
- Visualizations depend on the directions chosen. Use filter normalization (Li et al. 2018) and more than one slice.
- Practical probes:
  - log loss and gradient norm over training
  - loss along the line between two checkpoints (mode connectivity)
  - top Hessian eigenvalue (power iteration) against 2/η
  - retrain with a different loss and compare the optimum (the three-house table)
- What the metaphor is genuinely good for: predicting step-size effects, explaining momentum and preconditioning, why normalization helps, why loss choice changes the answer, and why saddle points matter more than local minima.

## Point notes

- A loss is a likelihood assumption. MSE → mean, MAE → median, cross-entropy → probability. Change loss, change the estimand.
- The landscape belongs to (data, loss, parameterization), not to the data alone.
- Gradient = slope, Hessian = curvature; the critical-point taxonomy comes from the Hessian's signs.
- Condition number rules convergence speed; step size rules stability (0 < ηλ < 2); momentum turns κ into √κ.
- In high dimension, saddles dominate, the Hessian bulk is near zero with a few outliers, and most minima are near-optimal.
- Skip connections, width and batch norm smooth the terrain; depth without them makes it chaotic.
- Sharpness claims need a scale-invariant definition; flat-minima search (SAM) still helps in practice.
- Edge of stability: the step size decides the curvature you end at (λmax ≈ 2/η).
- Double descent: more parameters first hurt and then help; generalization is about implicit bias, not the existence of a global minimum.
- The three-house numbers: MSE 16,200, MAE 80, Huber(15) 1,095.83; House C supplies 99.6%, 91.7%, 97.0%. Constant-model bottoms: mean 243.3, median 200, Huber(100) 240.

## Open threads

- Sharpness measures that are actually invariant: normalized by parameter scale, or defined in function space.
- How the edge of stability behaves for Adam and for large batches.
- Landscape structure of transformers versus CNNs, and of RL objectives (policy gradient), which are not plain supervised losses.
- Whether mode connectivity holds across architectures and data orders, or only within one training context.
- Loss design: how focal loss, SAM and label smoothing reshape the terrain, and when that helps.
