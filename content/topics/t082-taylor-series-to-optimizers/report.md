# 082 — From Taylor series to optimizers (second-order lineage)

**Part:** Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Every optimizer is a truncation of the Taylor expansion of the loss plus a cheap stand-in for the curvature it throws away.

- Keep the constant and linear terms: gradient descent, and every Adam-style method.
- Keep the quadratic term and use the exact Hessian: Newton's method.
- Replace the Hessian with the Fisher information: natural gradient.
- Approximate the Fisher block by block, then factor by factor: K-FAC, Shampoo, SOAP.
- Keep the factors but throw away the spectrum: Muon.

The lineage is not a list of unrelated tricks. It is one idea, *use curvature*, with a three-century argument about how much curvature you can afford to estimate.

The two long reads in this same section, **Calculus** and **Optimization**, are the starting points: Calculus has the Taylor section, Optimization has the Hessian, Newton and K-FAC material.

---

## Deep reads

### Source 1: Taylor series
**URL:** https://en.wikipedia.org/wiki/Taylor_series

- The Taylor series of a smooth function at a point `a` is `f(a) + f'(a)(x-a) + f''(a)(x-a)²/2! + …`. Named after Brook Taylor, who published the general construction in 1715 (*Methodus Incrementorum Directa et Inversa*); the `a = 0` case is called a Maclaurin series.
- The `n`-th partial sum is the *Taylor polynomial* of degree `n`. Taylor's theorem bounds the error with a remainder `R_n(x) = f^(n+1)(ξ) (x-a)^(n+1) / (n+1)!` for some `ξ` between `a` and `x`.
- In several variables, with `Δ = x - a`, gradient `g` and Hessian `H`:

  `f(a + Δ) = f(a) + gᵀΔ + ½ ΔᵀHΔ + O(‖Δ‖³)`

- Truncating after the linear term gives a plane; after the quadratic term, a paraboloid whose minimum is at `Δ* = -H⁻¹g` when `H` is positive definite. That single line is Newton's method. Setting `H = I` gives gradient descent.
- The approximation is local: the further from `a`, the more terms you need, and the remainder is what makes a large step risky.

<figure class="dg">
<svg viewBox="0 0 520 270" role="img" aria-label="A wavy curve with a point marked on it, its straight tangent line, and a parabola that bends away from the tangent to follow the curve's curvature.">
<text class="h" x="20" y="24">Approximate f near x₀ with more and more terms</text>
<line class="gr" x1="40" y1="248" x2="490" y2="248"/>
<line class="gr" x1="40" y1="40" x2="40" y2="248"/>
<polyline class="ln" points="60,244.4 65,241.6 70,238.5 75,235.2 80,231.7 85,228.0 90,224.1 95,220.0 100,215.8 105,211.4 110,207.0 115,202.5 120,198.0 125,193.5 130,189.0 135,184.6 140,180.3 145,176.2 150,172.2 155,168.5 160,165.0 165,161.7 170,158.8 175,156.1 180,153.7 185,151.7 190,149.9 195,148.5 200,147.4 205,146.6 210,146.1 215,145.9 220,146.0 225,146.2 230,146.7 235,147.3 240,148.1 245,149.0 250,150.0 255,151.0 260,152.0 265,153.0 270,153.9 275,154.8 280,155.5 285,156.0 290,156.4 295,156.6 300,156.6 305,156.3 310,155.8 315,155.1 320,154.1 325,152.9 330,151.5 335,149.8 340,148.0 345,146.0 350,143.8 355,141.5 360,139.0 365,136.6 370,134.1 375,131.5 380,129.1 385,126.7 390,124.4 395,122.2 400,120.2 405,118.4 410,116.9 415,115.5 420,114.5 425,113.8 430,113.3 435,113.2 440,113.4 445,113.9 450,114.7 455,115.9 460,117.3"/>
<polyline class="lw dash" points="70,231.9 450,114.4"/>
<polyline class="la" points="190,110.2 200,118.8 210,126.5 220,133.3 230,139.3 240,144.4 250,148.6 260,152.0 270,154.5 280,156.2 290,157.0 300,156.9 310,155.9 320,154.1 330,151.5 340,148.0 350,143.6 360,138.3 370,132.2 380,125.2 390,117.4 400,108.7 410,99.1 420,88.7 430,77.4 440,65.3 450,52.2"/>
<circle class="fa" cx="330" cy="151.5" r="4.5"/>
<text class="s m" x="338" y="170">x₀</text>
<text class="s" x="452" y="105">f(x)</text>
<text class="s wa" x="330" y="56">first order (tangent)</text>
<text class="s ac" x="150" y="86">second order (quadratic)</text>
</svg>
<figcaption>The tangent matches f only at x₀; adding the second-order term bends with the curve, and each further term follows it longer.</figcaption>
</figure>

### Source 2: Newton's method in optimization
**URL:** https://en.wikipedia.org/wiki/Newton%27s_method_in_optimization

- Newton's method finds roots of `f'`, i.e. critical points. Iteration: `x ← x - H(x)⁻¹ g(x)`. History is worth keeping straight: Newton's 1669 manuscript solved polynomial roots, Raphson published a version in 1690, and Simpson in 1740 was among the first to apply the method to maxima and minima.
- Near a local minimum with positive definite `H` and a Lipschitz Hessian, convergence is *quadratic*: the error is squared each step, so the number of correct digits doubles.
- Far from the minimum it can diverge, or climb to a saddle or maximum, because `H` may be indefinite. Fixes: damping (`(H + λI)⁻¹ g`, the Levenberg–Marquardt form, Levenberg 1944 / Marquardt 1963), a trust region, or line search.
- Costs: forming `H` is `O(n²)` memory, solving is `O(n³)`. For millions of parameters that is impossible, which is the whole motive for everything after it.
- Gauss–Newton replaces `H` by `JᵀJ` for a least-squares objective (Gauss 1809) and drops the second-derivative term; the generalized Gauss–Newton (GGN) does the same for any loss that is a function of a model output.
- Hessian-free optimization keeps Newton's direction but solves `HΔ = -g` with conjugate gradient, which needs only Hessian-vector products (`Hv` via one extra backward pass), never the matrix itself.

<figure class="dg">
<svg viewBox="0 0 520 280" role="img" aria-label="Ellipse-shaped contours of a narrow quadratic valley. A zigzag orange path of many small gradient steps bounces across the valley while one straight blue arrow jumps from the same start to the minimum.">
<text class="h" x="20" y="24">One quadratic, two updates</text>
<ellipse class="gr" cx="330" cy="150" rx="60" ry="13"/>
<ellipse class="gr" cx="330" cy="150" rx="120" ry="26"/>
<ellipse class="gr" cx="330" cy="150" rx="180" ry="39"/>
<polyline class="lw" points="126,165.6 187.2,137.5 230.0,160.0 260.0,142.0 281.0,156.4 295.7,144.9 306.0,154.1 313.2,146.7 318.2,152.6 321.8,147.9 324.2,151.7 326.0,148.7 327.2,151.1"/>
<line class="la" x1="126" y1="165.6" x2="316" y2="151.4"/>
<polygon class="aha" points="330,150 315,146 315,155"/>
<circle class="fa" cx="330" cy="150" r="4.5"/>
<circle class="fw" cx="126" cy="165.6" r="4.5"/>
<text class="s m" x="96" y="188">start</text>
<text class="s wa" x="40" y="232">gradient descent</text>
<text class="s wa" x="40" y="248">many small steps</text>
<text class="s ac" x="210" y="118">Newton</text>
<text class="s ac" x="210" y="134">one step</text>
<text class="s m" x="342" y="172">minimum</text>
</svg>
<figcaption>Steepest descent bounces across a narrow valley and creeps along it; a second-order step uses the curvature, so it points straight at the minimum.</figcaption>
</figure>

### Source 3: Fisher information and natural gradient
**URLs:** https://en.wikipedia.org/wiki/Fisher_information · Amari, "Natural gradient works efficiently in learning", *Neural Computation* 10(2):251–276, 1998 · https://arxiv.org/abs/1808.07172

- For a model `p(x; θ)`, the Fisher information is `F(θ) = E[∇ log p ∇ log pᵀ] = -E[∇² log p]`. It is the variance of the score, and the inverse of `F` is the Cramér–Rao lower bound on any unbiased estimator's variance.
- `F` is a Riemannian metric on the space of distributions: `KL(p_θ ‖ p_{θ+dθ}) ≈ ½ dθᵀ F dθ`. It also transforms correctly under a change of parameters, which ordinary Euclidean distance does not.
- The **natural gradient** is `θ ← θ - η F⁻¹ ∇L`. It is steepest descent measured in the KL metric, so it is invariant to reparameterization: rescaling a parameter changes `∇L` and `F` in opposite ways and the product is unchanged. Amari's 1998 paper is the canonical reference.
- For a network trained on negative log-likelihood, the Fisher equals the GGN, `Jᵀ H_out J`, where `J` is the Jacobian of the output and `H_out` the Hessian of the loss with respect to it. So natural gradient and Gauss–Newton are the same object seen from statistics and from optimization.
- Adam can be read as a diagonal natural gradient: `FAdam` (2405.12807) shows Adam's `1/√v` preconditioner is the diagonal empirical Fisher, and the square root is the metric's, not an ad-hoc trick.

### Source 4: K-FAC
**URLs:** https://arxiv.org/abs/1503.05671 · tutorial https://arxiv.org/abs/2507.05127

- The Fisher is `n × n`. K-FAC makes two approximations:
  1. **Block diagonal** over layers: one block per layer's weight matrix.
  2. **Kronecker factorization** of each block: `F_l ≈ A_{l-1} ⊗ G_l`, where `A = E[a aᵀ]` is the second moment of the layer input (width `d_in`) and `G = E[g gᵀ]` is the second moment of the backpropagated gradient at the pre-activations (width `d_out`).
- The payoff is that `(A ⊗ G)⁻¹ = A⁻¹ ⊗ G⁻¹`, so the update is `U_l = G_l⁻¹ (∇W_l) A_{l-1}⁻¹` and the inverse costs `d_in³ + d_out³` instead of `(d_in d_out)³`.
- Concretely for a 4×3 layer: the full Fisher block is `12 × 12 = 144` entries; K-FAC stores `4² + 3² = 25`; inverting it costs `4³ + 3³ = 91` multiply-adds against `12³ = 1728`.
- Martens and Grosse estimate the factors from mini-batches, recompute them every few steps, share factors across positions in a convolution, and damp them with a Tikhonov term plus a correction that compensates for the approximation's inaccuracy. They argue K-FAC is "Hessian-free with a good preconditioner and one CG step".

### Source 5: Shampoo
**URLs:** https://arxiv.org/abs/1802.09568 · distributed Shampoo https://arxiv.org/abs/2002.09018 and https://arxiv.org/abs/2309.06497 · SOAP https://arxiv.org/abs/2409.11321

- Full-matrix AdaGrad keeps `H = Σ G Gᵀ`, which is `O(n²)` memory. Shampoo keeps one factor per axis instead: for a weight matrix `W ∈ R^{m×n}`,

  `L ← L + G Gᵀ`  (`m × m`),  `R ← R + Gᵀ G`  (`n × n`),  `W ← W - η L^{-1/4} G R^{-1/4}`

- For a tensor of order `k` the exponent on each factor is `1/(2k)`: each of the `k` factors grows like `t`, so the product scales like `t^{-1/2}`, matching AdaGrad's `O(1/√t)` step decay.
- Per-step cost stays close to SGD/Adam: the expensive part is the inverse roots (eigendecomposition), which are recomputed every few steps.
- Distributed Shampoo (2020 paper, 2023 PyTorch implementation) made it practical: block splitting, grafting with Adam (it uses Adam's elementwise scale for the update magnitude), eigenvalue correction and bf16 support.
- SOAP (2024) runs Adam *in Shampoo's eigenbasis*: Shampoo's rotating preconditioner is kept, and Adam handles the residual scaling. Reported +40% in iterations and −35% wall clock versus AdamW at 360M and 660M parameter scales.
- KL-Shampoo (2509.03378) recasts the factor estimation as KL-divergence minimization and removes the need for Adam grafting.

<figure class="dg">
<svg viewBox="0 0 520 210" role="img" aria-label="Four boxes in a row: Adam keeps a diagonal second moment, K-FAC keeps two small per-layer factors, Shampoo keeps one factor per tensor axis, and Muon keeps Shampoo's two factors but replaces the inverse with a polar step.">
<text class="h" x="18" y="24">What each optimizer keeps as its preconditioner</text>
<rect class="bx" x="18" y="44" width="112" height="120" rx="6"/>
<rect class="bxa" x="143" y="44" width="112" height="120" rx="6"/>
<rect class="bxa" x="268" y="44" width="112" height="120" rx="6"/>
<rect class="bxo" x="393" y="44" width="112" height="120" rx="6"/>
<text class="h" x="30" y="68">Adam</text>
<text class="s mono" x="30" y="94">diag(v)</text>
<text class="s m" x="30" y="116">one number</text>
<text class="s m" x="30" y="132">per weight</text>
<text class="s m" x="30" y="152">O(n) memory</text>
<text class="h" x="155" y="68">K-FAC</text>
<text class="s mono" x="155" y="94">A ⊗ G</text>
<text class="s m" x="155" y="116">two factors</text>
<text class="s m" x="155" y="132">per layer</text>
<text class="s m" x="155" y="152">O(dᵢₙ²+dₒᵤₜ²)</text>
<text class="h" x="280" y="68">Shampoo</text>
<text class="s mono" x="280" y="94">L, R</text>
<text class="s m" x="280" y="116">one factor</text>
<text class="s m" x="280" y="132">per axis</text>
<text class="s m" x="280" y="152">O(Σ nᵢ²)</text>
<text class="h" x="405" y="68">Muon</text>
<text class="s mono" x="405" y="94">UVᵀ</text>
<text class="s m" x="405" y="116">same two</text>
<text class="s m" x="405" y="132">factors, one</text>
<text class="s m" x="405" y="152">polar step</text>
<text class="s m" x="18" y="188">richer curvature model →</text>
</svg>
<figcaption>Each step keeps more of the curvature matrix: a diagonal, then two factors, then one factor per axis. Muon keeps Shampoo's factors but uses them only to whiten the step.</figcaption>
</figure>

### Source 6: Muon
**URLs:** https://kellerjordan.github.io/posts/muon/ · https://arxiv.org/abs/2502.16982 · https://arxiv.org/abs/2502.02900

- Muon is SGD with momentum, then an orthogonalization of the momentum buffer: `B ← μB + G`, `O ← polar(B)`, `W ← W - η O` (with a scale factor).
- The polar factor is `U Vᵀ` for `B = U Σ Vᵀ`. It is also exactly

  `(B Bᵀ)^{-1/4} B (Bᵀ B)^{-1/4}`

  which is what you get from Shampoo's update with exponent `1/2` on both factors, using the *current* gradient instead of an accumulator. So Muon can be read as accumulation-free Shampoo with momentum, using a 1/2 exponent.
- The polar step is computed with a Newton–Schulz iteration, which uses only matrix multiplies: `X ← aX + bA + cA²` with `A = XXᵀ` and `(a, b, c) = (3.4445, -4.7750, 2.0315)`, 5 steps, in bf16. The coefficients are tuned to maximize the slope at zero, so the iteration does not converge to exactly `UVᵀ`; it gives `U S' Vᵀ` with `S'` roughly uniform in `(0.5, 1.5)`, which the authors report does not hurt.
- Scaling matters: the reference implementation normalizes the update to RMS `1/√max(A, B)`; Moonlight instead uses `0.2 · √max(A, B)` times the orthogonalized update, with weight decay.
- Cost: orthogonalization is at most about 1% of the FLOPs of the forward/backward pass.
- Reported results at small scale: NanoGPT training-speed record of 1.35×; CIFAR-10 down to 2.6 A100-seconds from 3.3; a 1.5B model trained in 10 vs 13.3 8×H100-hours.
- A convergence note (2502.02900) reads Muon as steepest descent under the spectral norm: the update minimizes a quadratic model constrained by `‖Δ‖₂`, which is why the step is orthogonal rather than `-G/‖G‖`.

<figure class="dg">
<svg viewBox="0 0 520 230" role="img" aria-label="Bar chart of singular values: the gradient has four very different values, tall to short, while the Muon update has all four bars equal.">
<text class="h" x="20" y="24">Muon keeps the directions, flattens the sizes</text>
<line class="gr" x1="30" y1="180" x2="490" y2="180"/>
<rect class="fa" x="48" y="45" width="26" height="135"/>
<rect class="fa" x="88" y="126" width="26" height="54"/>
<rect class="fa" x="128" y="157.5" width="26" height="22.5"/>
<rect class="fa" x="168" y="173.3" width="26" height="6.7"/>
<text class="s m" x="48" y="198">σ₁=3.0</text>
<text class="s m" x="88" y="198">1.2</text>
<text class="s m" x="128" y="198">0.5</text>
<text class="s m" x="168" y="198">0.1</text>
<text class="s h" x="82" y="220">gradient G = UΣVᵀ</text>
<line class="ln" x1="230" y1="110" x2="288" y2="110"/>
<polygon class="ah" points="296,110 282,104 282,116"/>
<text class="s m" x="238" y="96">normalize</text>
<rect class="fo" x="328" y="135" width="26" height="45"/>
<rect class="fo" x="368" y="135" width="26" height="45"/>
<rect class="fo" x="408" y="135" width="26" height="45"/>
<rect class="fo" x="448" y="135" width="26" height="45"/>
<text class="s m" x="328" y="198">1</text>
<text class="s m" x="368" y="198">1</text>
<text class="s m" x="408" y="198">1</text>
<text class="s m" x="448" y="198">1</text>
<text class="s h" x="340" y="220">update UVᵀ</text>
</svg>
<figcaption>Muon divides by the spectrum: every singular value becomes one, so the step has equal strength in every direction and spectral norm one.</figcaption>
</figure>

### Source 7: Muon at scale
**URLs:** Moonlight https://arxiv.org/abs/2502.16982 · Kimi K2 https://arxiv.org/abs/2507.20534 · GLM-4.5 https://arxiv.org/abs/2508.06471

- **Moonlight** (Moonshot): a 3B-active/16B-total MoE trained on 5.7T tokens, with Muon reaching about 2× compute efficiency over AdamW at the same scale.
- **Kimi K2**: 1.04T total parameters, 32B active, 15.5T tokens. It uses **MuonClip**, Muon plus a **QK-Clip** rule: after each update, if the maximum attention logit of a head exceeds a threshold `τ`, the query and key projection weights are rescaled down. The paper reports zero loss spikes over the run. QK-Norm is not an option in K2 because MLA does not materialize the key matrices at inference.
- **GLM-4.5**: 355B total, 32B active, 23T tokens. Muon is used for every parameter except the word embedding, biases and RMSNorm weights, with 5 Newton–Schulz steps, momentum 0.95 and update RMS 0.2. The team reports faster convergence and tolerance of larger batches.

### Source 8: Does it win on a benchmark?
**URL:** https://arxiv.org/abs/2502.15015 (AlgoPerf results analysis)

- AlgoPerf is the MLCommons benchmark for training algorithms. In the external-tuning track, the reported scores were PyTorch Distributed Shampoo 0.7784, Schedule-Free AdamW 0.7740, and a baseline AdamW at 0.5915.
- Reading: a carefully tuned matrix preconditioner beats a carefully tuned AdamW by a small margin under equal tuning effort. The theory promises much more; the gap is the cost and noise of estimating curvature, plus the engineering.
- The competition also shows the pattern of this whole lineage: the winner is usually not the most exact second-order method but the one whose approximation is cheap and robust enough to tune.

<figure class="dg">
<svg viewBox="0 0 520 240" role="img" aria-label="Timeline: Newton's method and Taylor series in the 1700s, a gap, then natural gradient in 1998, K-FAC in 2015, Shampoo in 2018, SOAP and Muon in 2024, and MuonClip with Kimi K2 in 2025.">
<text class="h" x="20" y="24">Three hundred years from Taylor to Muon</text>
<line class="ln" x1="30" y1="120" x2="490" y2="120"/>
<line class="ln" x1="45" y1="114" x2="45" y2="126"/>
<line class="ln" x1="90" y1="114" x2="90" y2="126"/>
<line class="ln" x1="130" y1="114" x2="130" y2="126"/>
<line class="ln" x1="225" y1="114" x2="225" y2="126"/>
<line class="ln" x1="290" y1="114" x2="290" y2="126"/>
<line class="ln" x1="340" y1="114" x2="340" y2="126"/>
<line class="ln" x1="410" y1="114" x2="410" y2="126"/>
<line class="ln" x1="460" y1="114" x2="460" y2="126"/>
<text class="s m" x="150" y="126">⋯</text>
<text class="s m" x="30" y="96">1669 Newton</text>
<text class="s m" x="60" y="152">1715 Taylor</text>
<text class="s m" x="112" y="96">1740 Simpson</text>
<text class="s ac" x="185" y="152">1998 natural gradient</text>
<text class="s ac" x="330" y="152">2015 K-FAC</text>
<text class="s ac" x="312" y="96">2018 Shampoo</text>
<text class="s ac" x="400" y="152">2024 SOAP, Muon</text>
<text class="s ok" x="415" y="80">(Kimi K2)</text>
<text class="s ok" x="415" y="96">2025 MuonClip</text>
</svg>
<figcaption>Second-order ideas are old; the recent work is about making them cheap enough for large networks. Spacing is schematic, not to scale.</figcaption>
</figure>

---

## The single picture

| Optimizer | Curvature stand-in | Memory | Cost per step |
|---|---|---|---|
| SGD / Adam | `I` / `diag(v)` | `O(n)` | `O(n)` |
| Newton | `H` exactly | `O(n²)` | `O(n³)` |
| Natural gradient | `F` exactly | `O(n²)` | `O(n³)` |
| K-FAC | `A ⊗ G` per layer | `O(d_in² + d_out²)` per layer | `O(d_in³ + d_out³)` |
| Shampoo | one factor per axis | `O(Σ n_i²)` | factors + inverse roots |
| Muon | Shampoo factors, polar step | `O(Σ n_i²)` | one Newton–Schulz |

The trend is clear and one-directional: each generation keeps a *little* more curvature than the last, in the cheapest possible form, and pays for it with approximation error that has to be argued away empirically.

## What is still open

- Which approximation is right depends on the scale. K-FAC is excellent at moderate width; Shampoo's per-axis factors fit arbitrary tensors; Muon's single polar step is cheap but throws away the spectrum, which is exactly what SOAP keeps.
- The Fisher vs Hessian question matters in the stochastic regime: Fisher is positive semidefinite and matches the loss's noise, Hessian does not.
- The engineering cost is the real barrier: distributed reductions, inverse-root stability in bf16, damping, grafting, and hyperparameter transfer across scales.

## Sources

- Taylor series — https://en.wikipedia.org/wiki/Taylor_series
- Newton's method in optimization — https://en.wikipedia.org/wiki/Newton%27s_method_in_optimization
- Gauss–Newton algorithm, Levenberg–Marquardt algorithm, Gradient descent, Fisher information, Kronecker product, Information geometry — Wikipedia
- Amari, *Natural gradient works efficiently in learning*, Neural Computation 10(2):251–276, 1998
- Amari, Karakida, Oizumi, *Fisher information and natural gradient learning of random deep networks* — https://arxiv.org/abs/1808.07172
- Martens & Grosse, *Optimizing neural networks with Kronecker-factored approximate curvature* — https://arxiv.org/abs/1503.05671
- Eschenhagen et al., *KFAC from scratch* tutorial — https://arxiv.org/abs/2507.05127
- Gupta, Koren & Singer, *Shampoo: preconditioned stochastic tensor optimization* — https://arxiv.org/abs/1802.09568
- Anil, Gupta, Koren, Singer, *Scalable second order optimization for deep learning* (distributed Shampoo) — https://arxiv.org/abs/2002.09018
- Shi et al., *A distributed data-parallel PyTorch implementation of distributed Shampoo* — https://arxiv.org/abs/2309.06497
- Vyas, Morwani, Zhao, Kaplun, Kakade, Brandfonbrener, *SOAP: improving and stabilizing Shampoo using Adam* — https://arxiv.org/abs/2409.11321
- Hwang, *FAdam: Adam is a natural gradient optimizer using diagonal empirical Fisher information* — https://arxiv.org/abs/2405.12807
- KL-Shampoo / KL-SOAP — https://arxiv.org/abs/2509.03378
- Jordan, *Muon: an optimizer for hidden layers in neural networks* — https://kellerjordan.github.io/posts/muon/
- Liu et al., *Muon is scalable for LLM training* (Moonlight) — https://arxiv.org/abs/2502.16982
- Li & Hong, *A note on the convergence of Muon* — https://arxiv.org/abs/2502.02900
- Kimi K2 team, *Kimi K2: open agentic intelligence* (MuonClip, QK-Clip) — https://arxiv.org/abs/2507.20534
- GLM-4.5 team, *GLM-4.5: agentic, reasoning, and coding foundation models* — https://arxiv.org/abs/2508.06471
- AlgoPerf results analysis, *Fantastic optimizers and where to find them* — https://arxiv.org/abs/2502.15015
