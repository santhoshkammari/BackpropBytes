# 182 — Why Nonlinearity Is Everything

**Part:** 05 Deep Learning
**Section:** Activations & Initialization
**Status:** done
**Started:** 2026-12-21
**Method:** Read the section's long read (Training Stability) → read the primary papers → cross-check every claim in a second source → reproduce the XOR numbers locally.

## What we are looking at

A neural network is an alternating chain of affine maps and nonlinear maps. The affine maps move, rotate and scale space; the nonlinear maps bend it. Remove the bends and the whole chain is one affine map, so depth buys nothing at all. This note is about that one fact and everything that follows from it: what a nonlinearity buys (a much bigger function class), when it is enough (universal approximation), how much more it buys with depth (exponential gains), and what it costs (harder optimization and fragile gradients).

The syllabus lists this topic as a single line under *Activations & Initialization*: "Why Nonlinearity Is Everything". Everything below is that line unpacked, with the neighbouring activation and initialization topics touched only where they connect.

---

## 1. The algebra: depth without bends is a lie

Take two linear layers. The first computes `h = W₁x`, the second `y = W₂h`. Substitute:

```text
y = W₂(W₁x) = (W₂W₁)x = Wx
```

With biases it is the same story for affine maps:

```text
A₂(A₁x + b₁) + b₂ = (A₂A₁)x + (A₂b₁ + b₂)
```

By induction, any composition of affine maps is affine. A 100-layer network with no nonlinearity between the layers is exactly one affine layer whose matrix is the product `W = W₁₀₀···W₁`.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Top: a chain x through W1, W2 and W3 collapses into one matrix W = W3 W2 W1. Bottom: with a ReLU between the layers they cannot be merged.">
<defs><marker id="d182a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d182b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">No nonlinearity: any depth is one affine map</text>
<rect class="bx" x="20" y="40" width="36" height="36" rx="4"/><text x="38" y="63" text-anchor="middle">x</text>
<rect class="bx" x="76" y="40" width="52" height="36" rx="4"/><text x="102" y="63" text-anchor="middle">W₁</text>
<rect class="bx" x="148" y="40" width="52" height="36" rx="4"/><text x="174" y="63" text-anchor="middle">W₂</text>
<rect class="bx" x="220" y="40" width="52" height="36" rx="4"/><text x="246" y="63" text-anchor="middle">W₃</text>
<rect class="bx" x="292" y="40" width="36" height="36" rx="4"/><text x="310" y="63" text-anchor="middle">y</text>
<path class="ln" d="M56,58 H74" marker-end="url(#d182a)"/>
<path class="ln" d="M128,58 H146" marker-end="url(#d182a)"/>
<path class="ln" d="M200,58 H218" marker-end="url(#d182a)"/>
<path class="ln" d="M272,58 H290" marker-end="url(#d182a)"/>
<text class="l" x="348" y="66" text-anchor="middle">=</text>
<rect class="bxa" x="366" y="40" width="94" height="36" rx="4"/><text x="413" y="63" text-anchor="middle">W = W₃W₂W₁</text>
<text class="mono s" x="20" y="102">y = W₃(W₂(W₁x)) = (W₃W₂W₁)x</text>
<text class="s m" x="20" y="122">rank(W) ≤ min width: a bottleneck, not a new feature</text>
<line class="gr" x1="20" y1="140" x2="460" y2="140"/>
<text class="h" x="20" y="164">With a bend between: no collapse</text>
<rect class="bx" x="20" y="180" width="36" height="34" rx="4"/><text x="38" y="202" text-anchor="middle">x</text>
<rect class="bx" x="76" y="180" width="52" height="34" rx="4"/><text x="102" y="202" text-anchor="middle">W₁</text>
<rect class="bxa" x="148" y="180" width="60" height="34" rx="4"/><text x="178" y="202" text-anchor="middle">ReLU</text>
<rect class="bx" x="228" y="180" width="52" height="34" rx="4"/><text x="254" y="202" text-anchor="middle">W₂</text>
<rect class="bx" x="300" y="180" width="36" height="34" rx="4"/><text x="318" y="202" text-anchor="middle">y</text>
<path class="la" d="M56,197 H74" marker-end="url(#d182b)"/>
<path class="la" d="M128,197 H146" marker-end="url(#d182b)"/>
<path class="la" d="M208,197 H226" marker-end="url(#d182b)"/>
<path class="la" d="M280,197 H298" marker-end="url(#d182b)"/>
<text class="s ok" x="20" y="240">each bend adds a piece a single matrix cannot make</text>
</svg>
<figcaption>Without an activation the layers multiply into one matrix; a ReLU between them stops the merge.</figcaption>
</figure>

### 1.1 Rank has the last word

The composed map can never have more rank than the narrowest layer. If a 512-wide network has a 10-dimensional bottleneck somewhere, the whole model is effectively rank ≤ 10, no matter how many layers surround it. Depth can only re-parameterize a linear map; it cannot add a new direction.

This is also why a linear hidden layer is removable without changing the function: `h = W₁x` is just a change of coordinates, and the next layer can absorb it. A "deep" linear model is a shallow linear model with extra bookkeeping.

### 1.2 The nuance: linear networks still have hard optimization

The *function class* is linear, but the *loss as a function of the weights* is not. For a deep linear network the product `W_L···W_1` makes the objective non-convex in the parameters: there are saddle points, plateaus and symmetries (permuting hidden units gives the same function). Saxe et al. (2014) showed that deep linear networks reproduce phenomena seen in real networks: long plateaus followed by rapid drops in error, and faster convergence from greedy pretraining than from random initialization. They are a useful model system for optimization, even though they cannot represent a nonlinear function. So "linear network = useless" is a statement about expressivity, not about training dynamics.

---

## 2. XOR: the smallest proof that a bend matters

The perceptron is an affine map followed by a threshold. Geometrically it draws one hyperplane. XOR has its two positive examples on opposite corners of the square and its two negatives on the other two corners. Every line leaves at least one point on the wrong side.

Minsky and Papert's *Perceptrons* (1969) proved this limitation with care, and the fallout was severe: funding dried up and neural networks entered the first AI winter. One correction to the usual story: Minsky and Papert knew that a *multi-layer* perceptron could represent XOR. The open problem was how to *train* the hidden layer, and that waited for backpropagation (Rumelhart, Hinton and Williams, 1986).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left: XOR points on a square, positives on opposite corners, so no straight line separates them. Right: with h1 = ReLU(x1 + x2) and h2 = ReLU(x1 + x2 - 1), the two positive points both map to (1, 0), and one line works.">
<defs><marker id="d182c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">XOR: one line fails, a fold fixes it</text>
<line class="gr" x1="50" y1="200" x2="210" y2="200"/>
<line class="gr" x1="60" y1="210" x2="60" y2="70"/>
<text class="s m" x="210" y="222" text-anchor="end">x₁</text>
<text class="s m" x="48" y="70" text-anchor="end">x₂</text>
<circle class="bx" cx="60" cy="200" r="9"/>
<circle class="fa" cx="190" cy="200" r="9"/>
<circle class="fa" cx="60" cy="80" r="9"/>
<circle class="bx" cx="190" cy="80" r="9"/>
<text class="s m" x="60" y="222" text-anchor="middle">(0,0)</text>
<text class="s m" x="190" y="222" text-anchor="middle">(1,0)</text>
<text class="s m" x="60" y="64" text-anchor="middle">(0,1)</text>
<text class="s m" x="190" y="64" text-anchor="middle">(1,1)</text>
<path class="lw dash" d="M52,140 L208,110"/>
<text class="s wa" x="130" y="244" text-anchor="middle">any line: one point wrong</text>
<rect class="bxa" x="228" y="108" width="72" height="64" rx="5"/>
<text x="264" y="136" text-anchor="middle">ReLU</text>
<text x="264" y="156" text-anchor="middle">layer</text>
<path class="ln" d="M210,140 H226" marker-end="url(#d182c)"/>
<text class="mono s" x="320" y="70">h₁ = ReLU(x₁+x₂)</text>
<text class="mono s" x="320" y="90">h₂ = ReLU(x₁+x₂−1)</text>
<text class="s" x="320" y="125">(0,0) → (0,0)</text>
<text class="s" x="320" y="150">(1,0) → (1,0)</text>
<text class="s" x="320" y="175">(0,1) → (1,0)</text>
<text class="s" x="320" y="200">(1,1) → (2,1)</text>
<text class="s ok" x="320" y="235">the two 1s merge:</text>
<text class="s ok" x="320" y="255">one line now works</text>
</svg>
<figcaption>A hidden ReLU layer moves the two positive corners onto the same point; then one straight line separates them.</figcaption>
</figure>

Concretely, with `h₁ = ReLU(x₁+x₂)`, `h₂ = ReLU(x₁+x₂−1)` and output `y = h₁ − 2h₂`:

| x | (h₁, h₂) | y |
|---|---|---|
| (0,0) | (0,0) | 0 |
| (1,0) | (1,0) | 1 |
| (0,1) | (1,0) | 1 |
| (1,1) | (2,1) | 0 |

The hidden layer *folds* the input space: two different inputs land on the same representation. That fold is the nonlinearity's real job. It is not "curving the boundary" in the output; it is changing coordinates so that a linear readout becomes enough.

### Our own 4-point experiment

Same four XOR points, full-batch Adam, learning rate 0.05, 2,000 steps, BCE-with-logits loss, mean accuracy over 10 seeds:

| model | mean accuracy |
|---|---|
| 2 → 1 linear | 0.50 |
| 2 → 2 ReLU → 1 | 0.675 |
| 2 → 4 ReLU → 1 | 0.925 |
| 2 → 8 ReLU → 1 | 1.00 |
| 2 → 2 tanh → 1 | 0.75 |

The linear model is stuck at chance (0.5) forever, as the algebra predicts. But 2 ReLU units, which are enough to *represent* XOR, only reach 0.675 on average: sometimes a unit dies or the two units learn the same feature. Nonlinearity is **necessary, not sufficient**; capacity, initialization and optimization decide what you actually get. Eight units were 100% on all 10 seeds.

---

## 3. The geometry: a hinge folds space

A ReLU unit computes `max(0, w·x + b)`. It is linear on each side of the hyperplane `w·x + b = 0` and has a kink on it. A layer of `m` ReLU units is affine on each cell of the arrangement of its `m` hyperplanes: within one cell, the set of active units is fixed, so the layer is just a matrix.

The number of cells of an arrangement of `m` hyperplanes in general position in `R^d` is

```text
Σ_{k=0..d} C(m, k)
```

which is `O(m^d)` for `m ≥ d` (in 1D: `m+1` intervals; in 2D: `1 + m + m(m−1)/2`).

### 3.1 Counting regions: depth multiplies, width adds

Now stack layers. The second layer's hyperplanes are pulled back through the first layer's map, and each region of the first layer can be cut further. Different input regions can also be mapped onto the *same* output region, so computation gets reused.

Montúfar et al. (2014) made this precise for ReLU networks:

- **Upper bound:** at most `2^N` linear regions for `N` hidden ReLU units, because each unit is either active or not.
- **Lower bound:** a network with `L` hidden layers of width `n ≥ d` can compute functions with `Ω((n/d)^{(L−1)d} · n^d)` regions.
- **Shallow comparison:** a single-hidden-layer network with the same `L·n` units has only `O(L^d n^d)` regions.

So depth turns units into regions exponentially, while width alone is polynomial. Raghu et al. (2017) measured a related quantity (trajectory length) and found the same qualitative picture: the complexity of the computed function grows exponentially with depth.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Schematic: one layer with four cuts makes four regions; a second layer can cut each of those into four, giving sixteen; a third gives sixty-four. Depth multiplies the number of pieces, width only adds cuts.">
<defs><marker id="d182d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Depth multiplies regions; width only adds them</text>
<rect class="bx" x="30" y="50" width="100" height="100"/>
<path class="gr" d="M30,75 H130 M30,100 H130 M30,125 H130"/>
<text class="s" x="80" y="172" text-anchor="middle">one layer</text>
<text class="s m" x="80" y="190" text-anchor="middle">4 regions</text>
<path class="ln" d="M140,100 H188" marker-end="url(#d182d)"/>
<rect class="bx" x="200" y="50" width="100" height="100"/>
<path class="gr" d="M200,75 H300 M200,100 H300 M200,125 H300 M225,50 V150 M250,50 V150 M275,50 V150"/>
<text class="s" x="250" y="172" text-anchor="middle">two layers</text>
<text class="s m" x="250" y="190" text-anchor="middle">4 × 4 = 16</text>
<path class="ln" d="M310,100 H358" marker-end="url(#d182d)"/>
<rect class="bx" x="370" y="50" width="100" height="100"/>
<path class="gr" d="M370,62.5 H470 M370,75 H470 M370,87.5 H470 M370,100 H470 M370,112.5 H470 M370,125 H470 M370,137.5 H470 M382.5,50 V150 M395,50 V150 M407.5,50 V150 M420,50 V150 M432.5,50 V150 M445,50 V150 M457.5,50 V150"/>
<text class="s" x="420" y="172" text-anchor="middle">three layers</text>
<text class="s m" x="420" y="190" text-anchor="middle">4³ = 64</text>
<text class="s m" x="20" y="228">Schematic: each new layer can re-cut every existing region.</text>
<text class="s m" x="20" y="250">N ReLU units: at most 2^N regions (Montúfar et al. 2014).</text>
</svg>
<figcaption>A layer with four cuts makes four pieces; re-cutting each piece gives 4², then 4³. Depth compounds, width does not.</figcaption>
</figure>

### 3.2 The sawtooth: a depth separation you can prove on paper

Here is the same idea in 1D, where everything is exact. Let

```text
T(x) = 2x − 4·ReLU(x − 1/2) + 2·ReLU(x − 1)
```

On `[0,1]`, `T` is a tent: it rises from 0 to 1 and falls back to 0. It has **2 linear pieces** and uses **2 ReLU units**.

Compose `T` with itself: `T(T(x))` runs through the tent twice, so it has **4 pieces**. `T∘T∘T` has **8**. In general `L` compositions give `2^L` pieces using `2L` ReLU units and `L` layers.

Now compare with a shallow network. A one-hidden-layer ReLU network with `m` units in 1D is a sum of `m` hinges plus a line, so it has at most `m+1` linear pieces. To match `2^L` pieces it needs at least `2^L − 1` units. So a deep network with `2L` units computes a function that a shallow network needs exponentially many units to represent. This is the elementary core of the depth-separation results (Telgarsky, 2016; Eldan and Shamir, 2016).

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Left: the tent T(x) with two pieces, made from two ReLU units. Right: T composed with itself has four pieces with the same two units per layer. So L layers give 2 to the L pieces, while a shallow network with m units has at most m plus 1 pieces.">
<text class="h" x="20" y="24">One fold per ReLU; composition doubles the pieces</text>
<line class="gr" x1="40" y1="150" x2="220" y2="150"/>
<line class="gr" x1="50" y1="160" x2="50" y2="40"/>
<path class="la" d="M50,150 L130,50 L210,150"/>
<text class="s" x="130" y="172" text-anchor="middle">T(x): 2 pieces</text>
<text class="s m" x="130" y="192" text-anchor="middle">2 ReLU units</text>
<line class="gr" x1="270" y1="150" x2="465" y2="150"/>
<line class="gr" x1="280" y1="160" x2="280" y2="40"/>
<path class="la" d="M280,150 L326,50 L372,150 L418,50 L464,150"/>
<text class="s" x="372" y="172" text-anchor="middle">T(T(x)): 4 pieces</text>
<text class="s m" x="372" y="192" text-anchor="middle">same 2 units per layer</text>
<text class="mono s ac" x="20" y="225">L layers → 2^L pieces</text>
<text class="s wa" x="20" y="248">one hidden layer, m units → at most m+1 pieces</text>
<text class="s m" x="20" y="270">so shallow needs at least 2^L − 1 units for the same function</text>
</svg>
<figcaption>Composing the tent doubles its number of pieces each time; a shallow network pays one unit per piece.</figcaption>
</figure>

The caveat: counting regions measures what a network *can* represent, not what gradient descent will find or what generalizes. A function can have exponentially many regions and still be easy to learn; another can be simple and hard to optimize. Expressivity is necessary, not sufficient.

---

## 4. Universal approximation: the theorem and its fine print

The classical theorem (Cybenko, 1989; Hornik, 1991): a network with **one hidden layer** and enough units can approximate any continuous function on a compact set to any accuracy.

- Cybenko (1989) proved it for continuous sigmoidal activations, using a Hahn–Banach / measure argument: if a signed measure annihilates all networks, it is zero.
- Hornik (1991) generalized it to any continuous, bounded, nonconstant activation.
- Leshno et al. (1993) closed the characterization: with a locally bounded, piecewise continuous activation, the one-hidden-layer network is dense in `C(R^n)` **if and only if** the activation is **not a polynomial**.

That last "only if" is the sharp version of "nonlinearity is everything". It is not literally "any nonlinearity": a polynomial activation is nonlinear, and it fails. The exact criterion is **non-polynomial**.

### 4.1 Why polynomial activations fail

If `σ` is a polynomial of degree `k`, then `σ(w·x + θ)` is a polynomial of degree at most `k` in `x`. A one-hidden-layer network is a linear combination of those, so it can only produce polynomials of degree ≤ `k`. Polynomials of degree ≤ `k` are not dense in `C(K)` for a compact `K` with more than `k` points: `|x − 1/2|` cannot be uniformly approximated by degree-1 polynomials on `[0,1]`. With `L` layers the degree grows to `k^L`, still finite for fixed depth. So fixed-depth polynomial networks are never universal (Leshno et al., 1993, Step 1 of the proof).

ReLU passes because it is piecewise linear with a kink: not a polynomial. Sigmoid, tanh, GELU, SiLU, Swish and Mish all pass because they are analytic and not polynomials. A constant activation is a degree-0 polynomial and fails, as expected.

There is a second subtlety: the **threshold** (bias) matters. Leshno et al. point out that without it `sin(w·x)` can only produce odd functions, so it cannot approximate an even function. The primitive is an affine map followed by a bend, not a bend alone.

### 4.2 Width and depth

The theorem says "enough units"; how many is enough?

- **Width:** for ReLU with arbitrary depth, the minimal hidden width for universal approximation is exactly `d_in + 1` (Hanin and Sellke, 2017). Lu et al. (2017) had shown width `d_in + 4` suffices and that width `d_in` fails for almost every function.
- **Depth:** one hidden layer can need exponentially many units where a deep network needs polynomially many. Telgarsky (2016) exhibits functions computable by `Θ(k³)`-layer, constant-width networks that need `Ω(2^k)` nodes with `O(k)` layers. Eldan and Shamir (2016) show a simple 3-layer radial function that no 2-layer network can approximate unless its width is exponential in the dimension. Yarotsky (2017) proves deep ReLU nets approximate Sobolev functions more efficiently than shallow ones. Mhaskar and Poggio (2017) show the neuron count for multivariate polynomials grows linearly with dimension for deep nets but exponentially for shallow ones.

So depth is not needed for *existence* - one wide layer suffices - but it is what makes the approximation affordable.

### 4.3 Approximation is not learning

The theorem is an existence statement about weights. It says nothing about whether gradient descent finds them, how many samples are needed, or how well the network generalizes. The gap is real: some functions are universal-approximation-friendly but optimization-hostile, and vice versa. This is why the rest of the Deep Learning part spends so much time on initialization, normalization, residual paths and optimizers.

---

## 5. What nonlinearity does to training

### 5.1 Adaptive features

Write a hidden layer as `h = φ(x; W)`. Without a nonlinearity `φ(x; W) = Wx`: a fixed linear projection, and the model is linear in `x` no matter what. With one, `φ` is a genuinely input-dependent feature map that gradient descent can shape. This is the "representation learning" story: the network learns the features instead of being handed them.

A ReLU of a sum also creates interaction terms. `ReLU(x₁ + x₂ − 1)` is 1 only when both inputs are 1: a soft AND. Stacking these builds higher-order interactions out of linear pieces. That is how a piecewise-linear network represents XOR, and it is why depth helps: each layer can build features over the previous layer's features.

### 5.2 Signal propagation and the edge of chaos

At initialization, each layer multiplies the variance of its input by a gain that depends on the activation. For a ReLU, about half the units are zero, so the gain is about half the weight variance times the fan-in. If the gain is below 1 the signal dies with depth; above 1 it explodes. The critical point is the **edge of chaos**.

Poole et al. (2016) analyzed this with mean-field theory: there is an order-to-chaos transition, and in the chaotic phase the global curvature of the computed function grows exponentially with depth. Schoenholz et al. (2017) showed that correlation and gradient depth scales diverge at the critical point, so arbitrarily deep networks are trainable only near it. This is why activation choice and initialization are one topic: the activation's gain determines the right weight variance (Xavier for tanh/sigmoid, He for ReLU).

### 5.3 Gradients: saturation, shattering, dead units

- **Saturation:** sigmoid's derivative is at most 0.25; chain five of them and the gradient is at most `0.25⁵ ≈ 0.001`. Tanh has max derivative 1 but still saturates at the tails. This is the vanishing-gradient problem the Training Stability long read covers in detail.
- **Shattering:** Balduzzi et al. (2017) showed that gradient correlation in plain feedforward nets decays exponentially with depth, so deep gradients resemble white noise. Skip connections keep the decay sublinear.
- **Dead units:** a ReLU whose pre-activation is negative for every input has zero output and zero gradient forever. Leaky ReLU, PReLU and ELU keep a small negative slope; GELU/SiLU are smooth and never exactly zero on the negative side.

None of this changes the existence result; all of it changes whether you can train the network that realizes it.

---

## 6. The activation zoo: shape, not existence

Once you have one non-polynomial bend, you are a universal approximator. The rest of the zoo is about *shape*: gradient magnitude, saturation, smoothness, sparsity, zero-centering and compute.

| activation | formula | range | derivative | note |
|---|---|---|---|---|
| identity | `x` | R | 1 | output/logits only |
| sigmoid | `1/(1+e^-x)` | (0,1) | `σ(1−σ)` ≤ 0.25 | saturates; output layers, gates |
| tanh | `2σ(2x)−1` | (−1,1) | ≤ 1 | zero-centered; saturates |
| ReLU | `max(0,x)` | [0,∞) | 0 or 1 | sparse; can die |
| Leaky ReLU | `max(αx, x)` | R | α or 1 | α ≈ 0.01 keeps a gradient |
| PReLU | same, α learned | R | α or 1 | He et al. 2015 |
| ELU | `x` or `α(e^x−1)` | (−α,∞) | 1 or `x+α` | smooth negative side |
| SELU | scaled ELU | (−λα,∞) | scaled | self-normalizing (mean 0, var 1) |
| GELU | `xΦ(x)` | ≈(−0.17,∞) | smooth | BERT, GPT, ViT |
| SiLU / Swish | `xσ(x)` / `xσ(βx)` | ≈(−0.28,∞) | smooth | similar to GELU |
| Mish | `x·tanh(softplus(x))` | ≈(−0.31,∞) | smooth | non-monotonic |
| GLU | `(XW+b) ⊗ σ(XV+c)` | depends | gate | multiplicative |
| SwiGLU | `(XW+b) ⊗ Swish(XV+c)` | depends | gate | modern LLM FFN |
| maxout | `max_i(W_i x + b_i)` | depends | piecewise | any piecewise-linear convex function |
| softmax | `e^{z_i}/Σe^{z_j}` | simplex | coupled | across the vector, not elementwise |

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Shapes of ReLU, GELU and the identity on the same axes. ReLU has a kink at zero; GELU is smooth and dips slightly below zero near minus one, with GELU at minus one equal to minus 0.159; the identity has no bend at all.">
<line class="gr" x1="60" y1="190" x2="420" y2="190"/>
<line class="gr" x1="240" y1="220" x2="240" y2="50"/>
<path class="ln dash" d="M180,250 L360,130"/>
<path class="la" d="M60,190 H240 L420,70"/>
<path class="lo" d="M60.0,190.2 L75.0,190.3 L90.0,190.6 L105.0,191.1 L120.0,191.8 L135.0,192.8 L150.0,194.0 L165.0,195.3 L180.0,196.3 L195.0,196.8 L210.0,196.2 L225.0,194.0 L240.0,190.0 L255.0,184.0 L270.0,176.2 L285.0,166.8 L300.0,156.3 L315.0,145.3 L330.0,134.0 L345.0,122.8 L360.0,111.8 L375.0,101.1 L390.0,90.6 L405.0,80.3 L420.0,70.2"/>
<circle class="fo" cx="180" cy="196.3" r="4"/>
<text class="s m" x="180" y="216" text-anchor="middle">GELU(−1) = −0.159</text>
<text class="s m" x="66" y="52">ReLU</text>
<text class="s m" x="66" y="74">GELU</text>
<text class="s m" x="66" y="96">identity</text>
<path class="la" d="M52,47 H62"/>
<path class="lo" d="M52,69 H62"/>
<path class="ln dash" d="M52,91 H62"/>
<text class="s wa" x="20" y="244">sigmoid slope ≤ 0.25 → vanishing with depth; ReLU slope = 1 on the positive side</text>
</svg>
<figcaption>All non-polynomial bends are universal approximators; their shape decides how well gradients flow.</figcaption>
</figure>

### 6.1 Gating: a different kind of nonlinearity

The GLU family replaces `σ(Wx)` with a product of two projections: `(XW + b) ⊗ σ(XV + c)` (Dauphin et al., 2017). SwiGLU swaps the sigmoid for Swish: `(XW + b) ⊗ Swish(XV + c)` (Shazeer, 2020). This is a multiplicative interaction, not just an elementwise bend, and it keeps a linear path for the gradient through the un-gated branch, which helps optimization. Shazeer found that several GLU variants improve quality over ReLU or GELU in the Transformer FFN.

Modern LLM FFNs are gated: LLaMA, PaLM and Mistral use SwiGLU variants. GPT-2 and BERT used GELU. The attention softmax is another nonlinearity (Section 7).

### 6.2 How much does the choice matter?

For existence: not at all, as long as the activation is non-polynomial. For training: it matters a lot in the tails (saturation, dead units) and less in the middle. Empirically, GELU vs SiLU vs Mish differences are usually small; ReLU vs sigmoid was a huge jump for deep nets because of saturation. The honest summary: presence of a good nonlinearity ≫ exact choice ≫ nothing.

---

## 7. Nonlinearity is not only the activation

A few other operations bend the function, and it is worth keeping them distinct:

- **Maxout** (Goodfellow et al., 2013): `max_i(W_i x + b_i)`. A max of affine pieces is a piecewise-linear convex function; a rank-2 maxout is a ReLU-like unit with two pieces.
- **Gating** (GLU, LSTM gates): multiplication, a bilinear interaction.
- **Attention softmax:** the weights `softmax(QKᵀ/√d)` depend on the input, so attention is nonlinear even before the FFN. A transformer without FFN activations is not a purely linear model. But the per-token FFN would be just another linear projection; the nonlinearity in the FFN is where each token's features get a genuine nonlinear transform.
- **Normalization** (BatchNorm, LayerNorm, RMSNorm): dividing by a standard deviation that depends on the input is technically nonlinear too. Its role is conditioning, not expressivity.
- **Pooling and max:** nonlinear, and a source of invariance.
- **Residual connections:** *not* a nonlinearity. They add a linear path, which changes gradient flow and optimization, not the function class by themselves.

The clean statement: the *expressive* nonlinearity in a standard MLP is the activation between hidden layers; the rest are useful but different mechanisms.

---

## 8. Misconceptions that survive the first pass

1. **"A sigmoid at the output makes it nonlinear."** No. `σ(w·h + b)` is a monotone link; the decision boundary `w·h + b = 0` is the same as the one from the linear score. Logistic regression is a linear classifier.
2. **"ReLU is linear, so a ReLU net is linear."** ReLU is locally linear, globally piecewise linear. A composition of piecewise-linear functions is piecewise linear, not linear: the pieces multiply.
3. **"Any nonlinearity is enough."** The exact criterion for one-hidden-layer universal approximation is non-polynomial (Leshno et al., 1993).
4. **"Nonlinearity guarantees training."** Saturation, dead units, exploding variance and bad initialization all survive the theorem.
5. **"Deep linear networks are useless."** Their function class is linear, but their optimization dynamics are not; they are a useful model system (Saxe et al., 2014).
6. **"More depth always helps."** Only with the right init, normalization and residual paths. Without them, depth makes gradients vanish or explode.

---

## 9. Numbers to remember

- `0.25` - maximum derivative of the sigmoid, at `x = 0`.
- `2^N` - maximum number of linear regions of a ReLU network with `N` hidden units.
- `d_in + 1` - minimal hidden width for universal approximation with ReLU and arbitrary depth.
- `2^L` - pieces of the `L`-times-composed tent function; a shallow net needs `2^L − 1` units to match.
- `2/(fan_in + fan_out)` - Xavier variance; `2/fan_in` - He variance.
- `50` linear layers = `1` matrix.

---

## 10. Sources

Primary papers and books (all links are to the source, not to notes):

- Cybenko (1989), *Approximation by superpositions of a sigmoidal function*: https://doi.org/10.1007/BF02551274
- Hornik (1991), *Approximation capabilities of multilayer feedforward networks*: https://doi.org/10.1016/0893-6080(91)90009-T
- Leshno, Lin, Pinkus and Schocken (1993), *Multilayer feedforward networks with a nonpolynomial activation function can approximate any function*: https://doi.org/10.1016/S0893-6080(05)80131-5
- Minsky and Papert (1969), *Perceptrons*: https://mitpress.mit.edu/9780262631112/perceptrons/
- Rosenblatt (1958), *The perceptron: a probabilistic model for information storage and organization in the brain*: https://doi.org/10.1037/h0042519
- Rumelhart, Hinton and Williams (1986), *Learning representations by back-propagating errors*: https://doi.org/10.1038/323533a0
- Montúfar, Pascanu, Cho and Bengio (2014), *On the number of linear regions of deep neural networks*: https://arxiv.org/abs/1402.1869
- Raghu, Poole, Kleinberg, Sohl-Dickstein and Ganguli (2017), *On the expressive power of deep neural networks*: https://arxiv.org/abs/1606.05336
- Telgarsky (2016), *Benefits of depth in neural networks*: https://arxiv.org/abs/1602.04485
- Eldan and Shamir (2016), *The power of depth for feedforward neural networks*: https://arxiv.org/abs/1512.03965
- Yarotsky (2017), *Error bounds for approximations with deep ReLU networks*: https://arxiv.org/abs/1610.01145
- Mhaskar and Poggio (2017), *The power of deeper networks for expressing natural functions*: https://arxiv.org/abs/1705.05502
- Hanin and Sellke (2017), *Approximating continuous functions by ReLU nets of minimal width*: https://arxiv.org/abs/1710.11278
- Lu, Pu, Wang, Hu and Wang (2017), *The expressive power of neural networks: a view from the width*: https://arxiv.org/abs/1709.02540
- Poole, Lahiri, Raghu, Sohl-Dickstein and Ganguli (2016), *Exponential expressivity in deep neural networks through transient chaos*: https://arxiv.org/abs/1606.05340
- Schoenholz, Gilmer, Ganguli and Sohl-Dickstein (2017), *Deep information propagation*: https://arxiv.org/abs/1611.01232
- Balduzzi, Frean, Leary, Lewis, Ma and McWilliams (2017), *The shattered gradients problem*: https://arxiv.org/abs/1702.08591
- Saxe, McClelland and Ganguli (2014), *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks*: https://arxiv.org/abs/1312.6120
- Glorot and Bengio (2010), *Understanding the difficulty of training deep feedforward neural networks*: http://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf
- He, Zhang, Ren and Sun (2015), *Delving deep into rectifiers*: https://arxiv.org/abs/1502.01852
- Klambauer, Unterthiner, Mayr and Hochreiter (2017), *Self-normalizing neural networks*: https://arxiv.org/abs/1706.02515
- Hendrycks and Gimpel (2016), *Gaussian error linear units*: https://arxiv.org/abs/1606.08415
- Ramachandran, Zoph and Le (2017), *Searching for activation functions*: https://arxiv.org/abs/1710.05941
- Dauphin, Fan, Auli and Grangier (2017), *Language modeling with gated convolutional networks*: https://arxiv.org/abs/1612.08083
- Shazeer (2020), *GLU variants improve Transformer*: https://arxiv.org/abs/2002.05202
- Misra (2019), *Mish: a self regularized non-monotonic activation function*: https://arxiv.org/abs/1908.08681
- Clevert, Unterthiner and Hochreiter (2015), *Fast and accurate deep network learning by exponential linear units*: https://arxiv.org/abs/1511.07289
- Nair and Hinton (2010), *Rectified linear units improve restricted Boltzmann machines*: https://www.cs.toronto.edu/~fritz/absps/reluICML.pdf
- Maas, Hannun and Ng (2013), *Rectifier nonlinearities improve neural network acoustic models*: https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf
- Mishkin and Matas (2015), *All you need is a good init*: https://arxiv.org/abs/1511.06422
- Zhang, Dauphin and Ma (2019), *Fixup initialization*: https://arxiv.org/abs/1901.09321
- Goodfellow, Bengio and Courville (2016), *Deep Learning*, chapter 6: https://www.deeplearningbook.org/
- Goodfellow, Warde-Farley, Mirza, Courville and Bengio (2013), *Maxout networks*: https://arxiv.org/abs/1302.4389
- Vaswani et al. (2017), *Attention is all you need*: https://arxiv.org/abs/1706.03762
- Touvron et al. (2023), *LLaMA*: https://arxiv.org/abs/2302.13971
- Chowdhery et al. (2022), *PaLM*: https://arxiv.org/abs/2204.02311
- Jiang et al. (2023), *Mistral 7B*: https://arxiv.org/abs/2310.06825
