# 620 — Kolmogorov-Arnold Networks

**Part:** Deep Learning
**Status:** done
**Started:** 2026-12-21
**Method:** primary paper → theorem history → fair comparisons → 2025–26 follow-ups

## What we are looking at

A Kolmogorov-Arnold Network (KAN) keeps the graph of a neural network but changes what sits on its edges. An MLP puts a fixed nonlinearity on each node and learns a scalar weight on each edge. A KAN learns a whole univariate function on each edge and leaves the node with nothing but addition. In the original implementation each edge function is a cubic B-spline plus a SiLU shortcut.

The idea is old mathematically and new architecturally. The 2024 paper's real contribution is not the Kolmogorov-Arnold theorem (1957) but the decision to generalize the depth-2 theorem network into an arbitrary-width, arbitrary-depth, trainable stack with modern spline parameterization, pruning and symbolic regression.

## The theorem behind the name

For continuous `f` on a bounded domain, the Kolmogorov-Arnold representation theorem (KART) says

```
f(x1, ..., xn) = Σ_{q=1}^{2n+1} Φ_q( Σ_{p=1}^{n} φ_{q,p}(x_p) )
```

with continuous inner functions `φ_{q,p}` and continuous outer functions `Φ_q`. In words: the only genuinely multivariate operation needed is addition; everything else can be pushed into univariate functions.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="One branch of the Kolmogorov-Arnold representation: each input x1 to xn passes through its own univariate function phi, the results are summed, then the outer function Phi is applied. Repeating this for q equal 1 to 2n plus 1 branches and summing gives f(x).">
<defs><marker id="k620c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Kolmogorov-Arnold representation (1957)</text>
<rect class="bx dash" x="72" y="40" width="220" height="128"/>
<text class="s m" x="165" y="188" text-anchor="middle">one branch q; repeat 2n+1 times</text>
<rect class="bx" x="20" y="54" width="36" height="24" rx="4"/><text class="s" x="38" y="70" text-anchor="middle">x1</text>
<rect class="bx" x="20" y="88" width="36" height="24" rx="4"/><text class="s" x="38" y="104" text-anchor="middle">x2</text>
<rect class="bx" x="20" y="122" width="36" height="24" rx="4"/><text class="s" x="38" y="138" text-anchor="middle">xn</text>
<rect class="bxa" x="88" y="54" width="48" height="24" rx="4"/><text class="s" x="112" y="70" text-anchor="middle">phi q1</text>
<rect class="bxa" x="88" y="88" width="48" height="24" rx="4"/><text class="s" x="112" y="104" text-anchor="middle">phi q2</text>
<rect class="bxa" x="88" y="122" width="48" height="24" rx="4"/><text class="s" x="112" y="138" text-anchor="middle">phi qn</text>
<line class="ln" x1="56" y1="66" x2="88" y2="66" marker-end="url(#k620c)"/>
<line class="ln" x1="56" y1="100" x2="88" y2="100" marker-end="url(#k620c)"/>
<line class="ln" x1="56" y1="134" x2="88" y2="134" marker-end="url(#k620c)"/>
<line class="ln" x1="136" y1="66" x2="174" y2="96" marker-end="url(#k620c)"/>
<line class="ln" x1="136" y1="100" x2="174" y2="100" marker-end="url(#k620c)"/>
<line class="ln" x1="136" y1="134" x2="174" y2="104" marker-end="url(#k620c)"/>
<rect class="bxo" x="174" y="86" width="40" height="28" rx="4"/><text class="s" x="194" y="104" text-anchor="middle">Σ</text>
<rect class="bxo" x="238" y="86" width="44" height="28" rx="4"/><text class="s" x="260" y="104" text-anchor="middle">Φ q</text>
<line class="ln" x1="214" y1="100" x2="238" y2="100" marker-end="url(#k620c)"/>
<line class="ln" x1="282" y1="100" x2="316" y2="100" marker-end="url(#k620c)"/>
<rect class="bxa" x="316" y="86" width="44" height="28" rx="4"/><text class="s" x="338" y="104" text-anchor="middle">Σ q</text>
<line class="ln" x1="360" y1="100" x2="396" y2="100" marker-end="url(#k620c)"/>
<rect class="bxo" x="396" y="86" width="54" height="28" rx="4"/><text class="s" x="423" y="104" text-anchor="middle">f(x)</text>
<text class="s" x="20" y="220">Every continuous f has this form. But the inner phi can be</text>
<text class="s" x="20" y="238">non-smooth, even fractal, and the outer Phi depends on f:</text>
<text class="s wa" x="20" y="256">a representation, not an approximation rate.</text>
</svg>
<figcaption>The theorem is an exact decomposition into additions and 1D functions. It says nothing about how smooth or learnable those 1D functions are.</figcaption>
</figure>

Why the theorem did not launch a neural-network revolution in the 1980s:

- **The inner functions can be pathological.** Even for smooth `f`, `φ` may be wildly oscillating or fractal. Approximation theory needs smoothness; the theorem does not provide it.
- **Girosi and Poggio (1989)** argued exactly this in "Representation properties of networks: Kolmogorov's theorem is irrelevant" (Neural Computation 1(4):465–469) — the title is the verdict of that era.
- **Schmidt-Hieber (2020)** revisited it: the outer function can be wildly varying even when the represented function is smooth, and a more natural reading of the representation is a deep network where most layers approximate the inner function, not a two-hidden-layer network.
- **Ismailov (2024, published 2026 in Neural Networks)** catalogues common misreadings of KART and the universal approximation theorem (UAT), and shows the same neuron count needed for an exact KART representation also suffices for standard MLPs in an approximation sense.

The KAN paper's answer is: do not stay at depth 2 and width `2n+1`; most functions in science are smooth and compositional; and we can learn the 1D functions from data. That is a reasonable research bet, but it is a bet about typical functions, not a consequence of the theorem.

## The architecture

A KAN layer with `n_in` inputs and `n_out` outputs is a matrix of trainable univariate functions:

```
x_{l+1,j} = Σ_{i=1}^{n_in} φ_{l,j,i}(x_{l,i})
```

Each `φ` in the original paper is

```
φ(x) = w_b · b(x) + w_s · spline(x),   b(x) = SiLU(x) = x / (1 + e^-x)
spline(x) = Σ_{g} c_g · B_g(x)          (B-spline basis, order k = 3 by default)
```

So the "pure spline" story is slightly simplified: there is always a SiLU-plus-linear shortcut branch, and the spline branch adds a learned correction. A useful reframing from the fair-comparison paper is that a KAN layer is an MLP-style layer with a *different learnable elementwise activation per edge*, followed by summation.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Left: an MLP where each hidden node applies a fixed activation sigma to a weighted sum. Right: a KAN where each edge carries a learnable function phi and each node only sums.">
<defs><marker id="k620a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">MLP vs KAN: where the learnable function sits</text>
<text class="h" x="120" y="50" text-anchor="middle">MLP</text>
<text class="h" x="360" y="50" text-anchor="middle">KAN</text>
<line class="gr" x1="240" y1="34" x2="240" y2="196"/>
<rect class="bx" x="30" y="72" width="34" height="24" rx="4"/><text class="s" x="47" y="88" text-anchor="middle">x1</text>
<rect class="bx" x="30" y="122" width="34" height="24" rx="4"/><text class="s" x="47" y="138" text-anchor="middle">x2</text>
<rect class="bxa" x="110" y="62" width="40" height="24" rx="4"/><text class="s" x="130" y="78" text-anchor="middle">σ</text>
<rect class="bxa" x="110" y="112" width="40" height="24" rx="4"/><text class="s" x="130" y="128" text-anchor="middle">σ</text>
<rect class="bx" x="196" y="87" width="34" height="24" rx="4"/><text class="s" x="213" y="103" text-anchor="middle">y</text>
<line class="ln" x1="64" y1="84" x2="110" y2="76" marker-end="url(#k620a)"/>
<line class="ln" x1="64" y1="84" x2="110" y2="122" marker-end="url(#k620a)"/>
<line class="ln" x1="64" y1="134" x2="110" y2="80" marker-end="url(#k620a)"/>
<line class="ln" x1="64" y1="134" x2="110" y2="126" marker-end="url(#k620a)"/>
<line class="ln" x1="150" y1="74" x2="196" y2="96" marker-end="url(#k620a)"/>
<line class="ln" x1="150" y1="124" x2="196" y2="102" marker-end="url(#k620a)"/>
<text class="s m" x="86" y="66" text-anchor="middle">w</text>
<text class="s m" x="120" y="164" text-anchor="middle">scalar weights</text>
<rect class="bx" x="268" y="72" width="34" height="24" rx="4"/><text class="s" x="285" y="88" text-anchor="middle">x1</text>
<rect class="bx" x="268" y="122" width="34" height="24" rx="4"/><text class="s" x="285" y="138" text-anchor="middle">x2</text>
<rect class="bxo" x="352" y="62" width="40" height="24" rx="4"/><text class="s" x="372" y="78" text-anchor="middle">Σ</text>
<rect class="bxo" x="352" y="112" width="40" height="24" rx="4"/><text class="s" x="372" y="128" text-anchor="middle">Σ</text>
<rect class="bx" x="430" y="87" width="34" height="24" rx="4"/><text class="s" x="447" y="103" text-anchor="middle">y</text>
<line class="lo" x1="302" y1="84" x2="352" y2="76" marker-end="url(#k620a)"/>
<line class="lo" x1="302" y1="84" x2="352" y2="122" marker-end="url(#k620a)"/>
<line class="lo" x1="302" y1="134" x2="352" y2="80" marker-end="url(#k620a)"/>
<line class="lo" x1="302" y1="134" x2="352" y2="126" marker-end="url(#k620a)"/>
<line class="ln" x1="392" y1="74" x2="430" y2="96" marker-end="url(#k620a)"/>
<line class="ln" x1="392" y1="124" x2="430" y2="102" marker-end="url(#k620a)"/>
<text class="s ok" x="326" y="66" text-anchor="middle">φ</text>
<text class="s m" x="360" y="164" text-anchor="middle">learnable 1D functions</text>
<text class="s m" x="240" y="222" text-anchor="middle">MLP: fixed activation on nodes, weights on edges</text>
<text class="s m" x="240" y="240" text-anchor="middle">KAN: learnable activation on edges, only + on nodes</text>
</svg>
<figcaption>The same graph, a different parameterization: KAN moves the nonlinearity from the node to the edge.</figcaption>
</figure>

The cost is the catch. A KAN layer has `n_in · n_out · (G + k)` spline coefficients, versus `n_in · n_out` weights for an MLP. The paper writes this as `O(N² L G)` for width `N`, depth `L`, grid size `G`, i.e. a factor `G` more parameters for the same width. The KAN argument is that it needs a much smaller `N`.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Top: a KAN layer with 3 inputs and 2 outputs is a 2 by 3 grid of univariate functions, so six functions, each with G plus k spline coefficients. Bottom: one edge function is a sum of B-spline bumps plus a SiLU shortcut, and a finer grid can be fitted without retraining from scratch.">
<defs><marker id="k620b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One KAN layer = a matrix of 1D functions</text>
<rect class="bx" x="22" y="64" width="66" height="36" rx="5"/><text class="s" x="55" y="80" text-anchor="middle">x</text><text class="s m" x="55" y="94" text-anchor="middle">n_in = 3</text>
<line class="ln" x1="88" y1="82" x2="126" y2="82" marker-end="url(#k620b)"/>
<rect class="bxa" x="126" y="48" width="42" height="26" rx="4"/><text class="s" x="147" y="66" text-anchor="middle">φ</text>
<rect class="bxa" x="176" y="48" width="42" height="26" rx="4"/><text class="s" x="197" y="66" text-anchor="middle">φ</text>
<rect class="bxa" x="226" y="48" width="42" height="26" rx="4"/><text class="s" x="247" y="66" text-anchor="middle">φ</text>
<rect class="bxa" x="126" y="90" width="42" height="26" rx="4"/><text class="s" x="147" y="108" text-anchor="middle">φ</text>
<rect class="bxa" x="176" y="90" width="42" height="26" rx="4"/><text class="s" x="197" y="108" text-anchor="middle">φ</text>
<rect class="bxa" x="226" y="90" width="42" height="26" rx="4"/><text class="s" x="247" y="108" text-anchor="middle">φ</text>
<line class="ln" x1="268" y1="82" x2="322" y2="82" marker-end="url(#k620b)"/>
<rect class="bxo" x="322" y="64" width="66" height="36" rx="5"/><text class="s" x="355" y="80" text-anchor="middle">y</text><text class="s m" x="355" y="94" text-anchor="middle">n_out = 2</text>
<text class="s" x="20" y="160">y_j = Σ_i φ_ji(x_i)   ·   6 functions = 2 × 3</text>
<text class="s m" x="20" y="180">each φ: G + k spline coefficients</text>
<text class="s m" x="20" y="200">layer params ≈ n_in · n_out · (G + k)</text>
<line class="gr" x1="20" y1="218" x2="460" y2="218"/>
<text class="s" x="20" y="242">One edge function φ(x) = w_b·SiLU(x) + w_s·Σ c_g B_g(x)</text>
<line class="ln" x1="56" y1="330" x2="250" y2="330"/>
<line class="ln" x1="56" y1="330" x2="56" y2="264"/>
<path class="ln dash" d="M66,330 C74,280 98,280 106,330"/>
<path class="ln dash" d="M106,330 C114,280 138,280 146,330"/>
<path class="ln dash" d="M146,330 C154,280 178,280 186,330"/>
<path class="ln dash" d="M186,330 C194,280 218,280 226,330"/>
<path class="la" d="M66,330 C78,300 88,262 106,276 C118,286 128,248 146,262 C158,272 170,240 186,258 C198,272 214,298 226,330"/>
<circle class="fa" cx="86" cy="286" r="3"/><circle class="fa" cx="126" cy="286" r="3"/><circle class="fa" cx="166" cy="286" r="3"/><circle class="fa" cx="206" cy="286" r="3"/>
<text class="s m" x="86" y="348" text-anchor="middle">c0</text><text class="s m" x="126" y="348" text-anchor="middle">c1</text><text class="s m" x="166" y="348" text-anchor="middle">c2</text><text class="s m" x="206" y="348" text-anchor="middle">c3</text>
<text class="s m" x="270" y="268">dashed: B-spline basis</text>
<text class="s m" x="270" y="288">solid: learned φ</text>
<text class="s m" x="270" y="316">grid extension: refit a finer</text>
<text class="s m" x="270" y="334">spline, keep the old fit</text>
<text class="s m" x="270" y="352">(no retraining from scratch)</text>
</svg>
<figcaption>Every input-output pair gets its own 1D function. That is where the parameters go, and why the grid can be refined after training.</figcaption>
</figure>

Training tricks that matter:

- **Grid extension**: after training on a coarse grid, fit a finer B-spline to the learned coarse one by least squares, then continue training. The loss curve is a staircase: each refinement drops the loss. This is the KAN feature MLPs lack.
- **Adaptive grid**: the grid range follows the input activations, because splines are defined on a bounded interval.
- **Sparsification + pruning**: L1 on the spline activations, prune near-zero edges, then snap activations to known symbolic functions (`fix_symbolic`) and retrain. This is the interpretability pipeline.

## The 2024 paper's claims

The paper claims, in its own words:

1. **Accuracy**: much smaller KANs achieve comparable or better accuracy than much larger MLPs in data fitting and PDE solving.
2. **Scaling**: KANs have faster neural scaling laws, with an exponent `α = k + 1 = 4` for cubic splines, versus `α = (k+1)/d` for MLPs.
3. **Interpretability**: KANs are intuitively visualizable and can interact with humans, helping rediscover mathematical and physical laws.
4. **Continual learning**: spline locality gives "local plasticity" and avoids catastrophic forgetting.

It was accepted at ICLR 2025. The community response was enormous: as of December 2026, arXiv search returns about 910 papers matching "Kolmogorov-Arnold Networks"; the reference `pykan` repo has 16.4k GitHub stars and the `efficient-kan` reimplementation 4.7k.

## What held up

- **Symbolic formula representation.** This is the one task where an independent, parameter- and FLOP-controlled comparison found KAN better than MLP. The same study traced most of the advantage to the B-spline activation: an MLP with B-spline activations matched or beat KAN there.
- **Small-scale scientific function fitting.** The original PDE and Feynman-dataset examples are real; later benchmarks are mixed but not dismissive. Polynomial/RBF variants of PIKAN are comparable to PINNs and DeepONets in some settings, and 2026 PDE benchmarks still find regimes where KAN variants win.
- **An interpretability workflow.** In low dimensions, plotting each edge function and pruning/snapping it is genuinely useful. KAN 2.0 (2024) extended this into `MultKAN` (multiplication nodes), `kanpiler` (compile symbolic formulas into KANs) and a tree converter, aimed at discovering conserved quantities, Lagrangians and constitutive laws.
- **A productive idea space.** FastKAN showed cubic B-splines can be replaced by Gaussian RBFs; Wav-KAN used wavelets; SineKAN, Chebyshev KAN, polynomial KAN and rational KAN followed. The Kolmogorov-Arnold Transformer (KAT) replaced transformer MLPs with grouped rational KAN layers and reported gains over MLP transformers. Efficient implementations reformulated the forward pass as basis evaluation plus a matmul instead of materializing `(batch, out, in)` tensors.
- **Sharper theory.** Later work established that MLPs can be represented by comparable-size KANs, that KANs can be represented by MLPs with a parameter blow-up of the grid size, and analysed KAN spectral bias: KANs are less biased toward low frequencies than MLPs, and grid extension helps high-frequency components.
- **Some empirical wins remain.** A 2026 tabular benchmark over twelve datasets found KANs statistically better than MLPs on binary and multiclass tasks, but with a medium effect size and a real cost question.

## What did not hold up

- **"KAN replaces MLP" in general.** The most direct test (Yu, Yu and Wang, "KAN or MLP: A Fairer Comparison", 2024) controlled parameters or FLOPs across machine-learning, vision, audio, NLP and symbolic tasks. Verdict: MLP generally wins; KAN wins only on symbolic formula representation. Their ablation: B-spline MLP matches or surpasses KAN across tasks.
- **The faster-scaling-law claim as a general property.** The `α = 4` bound assumes the target has a smooth Kolmogorov-Arnold representation. A 2026 analysis proves a worst-case lower bound for standard spline-KANs on isotropic Sobolev balls: below a dimension-independent accuracy threshold, the number of spline coefficients needed grows at least exponentially with input dimension. It also shows the favourable exponents on low-arity targets transfer to MLPs with cubic ReLU activations. The KAN paper itself says whether fast scaling is achievable for language modeling remains future work; by 2026 there is no evidence that KANs replaced MLPs in LLMs.
- **Speed.** The authors state KANs are "usually 10x slower than MLPs, given the same number of parameters" and call slow training "the biggest bottleneck". The Kolmogorov-Arnold Transformer has FLOPs comparable to an MLP transformer yet measured 123x slower in training, traced to memory stalls in the backward pass of the grouped rational KAN. Engineering (efficient-kan, FastKAN, FlashKAT) narrows the gap but does not make it free.
- **The continual-learning advantage.** The original evidence was a sequence of translated 1D functions. In a standard class-incremental setting, KANs forgot more than MLPs, contradicting the paper's claim.
- **Effortless interpretability.** Unconstrained KAN activations develop spurious high-curvature oscillations that are hard to read; a 2026 paper finds a curvature penalty both smooths them and usually lowers test error. Symbolic regression still needs pruning, snapping and a human in the loop, and works best in low dimensions.
- **The theorem as an argument for superiority.** KART does not give an approximation rate, and it does not show KANs are more efficient than MLPs. UAT already gives universality for MLPs. The inner functions can be pathological, and the outer function can be as complex as `f` itself.

## The verdict in 2026

KAN is a specialized architecture with a real but narrow niche: low-dimensional, smooth or compositional regression where you want inspectable 1D edge functions, plus a lively source of ideas about learnable activations. It is not a general-purpose successor to the MLP.

The most honest summary is the original author's own, in the `pykan` README: KANs are "likely not a simple plug-in that can be used out-of-the box (yet)", and "KANs and MLPs cannot replace each other (as far as I can tell); they each have advantages in some settings and limitations in others."

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A scorecard. Held up: symbolic formula regression, small-scale scientific fitting, inspectable edge functions, architecture variants. Did not hold up: replacing the MLP everywhere, faster scaling on real tasks, the continual-learning advantage, fast training.">
<text class="h" x="20" y="22">KAN scorecard, 2024 to 2026</text>
<text class="h ok" x="130" y="52" text-anchor="middle">held up</text>
<text class="h wa" x="350" y="52" text-anchor="middle">did not hold up</text>
<line class="gr" x1="240" y1="38" x2="240" y2="280"/>
<rect class="bxo" x="20" y="66" width="220" height="34" rx="5"/><text class="s" x="130" y="88" text-anchor="middle">symbolic formula regression</text>
<rect class="bxo" x="20" y="108" width="220" height="34" rx="5"/><text class="s" x="130" y="130" text-anchor="middle">small-scale scientific fitting</text>
<rect class="bxo" x="20" y="150" width="220" height="34" rx="5"/><text class="s" x="130" y="172" text-anchor="middle">inspectable 1D edge functions</text>
<rect class="bxo" x="20" y="192" width="220" height="34" rx="5"/><text class="s" x="130" y="214" text-anchor="middle">many KAN variants</text>
<rect class="bxw" x="240" y="66" width="220" height="34" rx="5"/><text class="s" x="350" y="88" text-anchor="middle">replacing the MLP everywhere</text>
<rect class="bxw" x="240" y="108" width="220" height="34" rx="5"/><text class="s" x="350" y="130" text-anchor="middle">faster scaling on real tasks</text>
<rect class="bxw" x="240" y="150" width="220" height="34" rx="5"/><text class="s" x="350" y="172" text-anchor="middle">continual-learning advantage</text>
<rect class="bxw" x="240" y="192" width="220" height="34" rx="5"/><text class="s" x="350" y="214" text-anchor="middle">fast training</text>
<text class="s m" x="240" y="262" text-anchor="middle">Fair comparisons put the MLP ahead outside</text>
<text class="s m" x="240" y="280" text-anchor="middle">symbolic regression and small scientific tasks.</text>
<text class="s ok" x="240" y="308" text-anchor="middle">Verdict: a specialized tool, not an MLP successor.</text>
</svg>
<figcaption>The hype said "MLP replacement"; the evidence says "specialized tool with a strong interpretability story in low dimensions".</figcaption>
</figure>

## Practical guidance

- Try a KAN when the target looks like a low-dimensional formula, or when you need to *read* the learned 1D functions.
- Do not use it as a drop-in backbone for vision, NLP or large-scale pretraining without a controlled comparison.
- Always count parameters and FLOPs and tune both sides; the original KAN-vs-MLP comparison did not do that, and the "KAN wins" result did not survive it.
- Prefer RBF, rational or wavelet variants if speed matters; the B-spline implementation is the slow one.
- Use grid extension as a training schedule, not as a scaling-law argument.

## Sources

1. Liu et al., *KAN: Kolmogorov-Arnold Networks*, arXiv:2404.19756 (v5), ICLR 2025. https://arxiv.org/abs/2404.19756
2. Yu, Yu, Wang, *KAN or MLP: A Fairer Comparison*, arXiv:2407.16674. https://arxiv.org/abs/2407.16674
3. Liu et al., *KAN 2.0: Kolmogorov-Arnold Networks Meet Science*, arXiv:2408.10205. https://arxiv.org/abs/2408.10205
4. Yang, Wang, *Kolmogorov-Arnold Transformer*, arXiv:2409.10594. https://arxiv.org/abs/2409.10594
5. Razin et al., *FlashKAT: Understanding and Addressing Performance Bottlenecks in the Kolmogorov-Arnold Transformer*, arXiv:2505.13813. https://arxiv.org/abs/2505.13813
6. Li, *Kolmogorov-Arnold Networks are Radial Basis Function Networks* (FastKAN), arXiv:2405.06721. https://arxiv.org/abs/2405.06721
7. Bozorgasl, Chen, *Wav-KAN: Wavelet Kolmogorov-Arnold Networks*, arXiv:2405.12832. https://arxiv.org/abs/2405.12832
8. Ismailov, *Addressing common misinterpretations of KART and UAT in neural network literature*, arXiv:2408.16389, Neural Networks 196 (2026). https://arxiv.org/abs/2408.16389
9. Schmidt-Hieber, *The Kolmogorov-Arnold representation theorem revisited*, arXiv:2007.15884. https://arxiv.org/abs/2007.15884
10. Girosi, Poggio, *Representation properties of networks: Kolmogorov's theorem is irrelevant*, Neural Computation 1(4):465-469, 1989.
11. *Kolmogorov-Arnold Networks: Curse of Dimensionality and Structural Bias*, arXiv:2610.21480. https://arxiv.org/abs/2610.21480
12. *On the expressiveness and spectral bias of KANs*, arXiv:2410.01803. https://arxiv.org/abs/2410.01803
13. Bagrow, *KANs need curvature: penalties for compositional smoothness*, arXiv:2605.02190. https://arxiv.org/abs/2605.02190
14. *A comprehensive and FAIR comparison between MLP and KAN representations for differential equations and operator networks*, arXiv:2406.02917. https://arxiv.org/abs/2406.02917
15. *KAN versus MLP on Irregular or Noisy Functions*, arXiv:2408.07906. https://arxiv.org/abs/2408.07906
16. *MLPs and KANs for data-driven learning in physical problems: A performance comparison*, arXiv:2504.11397. https://arxiv.org/abs/2504.11397
17. *A Survey on Kolmogorov-Arnold Network*, arXiv:2411.06078. https://arxiv.org/abs/2411.06078
18. *Is the Statistical Advantage Worth the Cost? An Empirical Comparison of KANs and MLPs for Structured Data Classification*, arXiv:2607.13413. https://arxiv.org/abs/2607.13413
19. *Initialization Schemes for Kolmogorov-Arnold Networks: An Empirical Study*, arXiv:2509.03417. https://arxiv.org/abs/2509.03417
20. `pykan` reference implementation: https://github.com/KindXiaoming/pykan
21. `efficient-kan` reimplementation: https://github.com/Blealtan/efficient-kan
