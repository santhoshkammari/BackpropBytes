# 175 — The Universal Approximation Theorem

**Part:** 05 Deep Learning
**Section:** From Neuron to Multilayer Perceptron
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report
**Focus:** Approximation versus trainability

## What we are looking at

The universal approximation theorem (UAT) says:

> For any continuous function `f` on a compact set `K ⊂ R^d` and any `ε > 0`, there is a network with one hidden layer, `f̂(x) = Σᵢ wᵢ σ(aᵢ·x + bᵢ)`, such that `sup_{x∈K} |f(x) − f̂(x)| < ε`.

Three things are worth noticing.

- `σ` is fixed (sigmoid, tanh, ReLU, ...). Only `wᵢ, aᵢ, bᵢ` change.
- `n` is finite but arbitrary: the theorem allows as many hidden units as the target needs.
- The weights may depend on `f` and `ε`. The theorem is about existence, not about a network you can find.

In one line: the set of one-hidden-layer networks is dense in `C(K)` (and in `L^p` for finite measures). "Universal" means dense, not "one net works for everything".

The result mattered because the perceptron could not represent XOR (Minsky and Papert, 1969). Multilayer nets could in principle, but nobody knew how far that went. Cybenko (1989) and Hornik, Stinchcombe and White (1989) settled the question: a single hidden layer with enough units can represent any continuous function to any accuracy. The 1990s then asked the sharper question: how many units, and can you find them? That is where approximation theory meets optimization.

The intellectual ancestor is Weierstrass (1885): polynomials are dense in `C[a,b]`. Stone (1937) generalized it to any algebra of continuous functions that separates points and contains constants. The neural-net version is the same shape of statement with a much smaller generating family: affine functions composed with one fixed nonlinearity.

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="Input x in R^d feeds n hidden units sigma(a_i dot x + b_i), whose outputs are combined by a weighted sum into f-hat(x). Below: for every continuous f and every epsilon there exist n and weights with uniform error below epsilon.">
<defs><marker id="t175r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One hidden layer, arbitrary width</text>
<rect class="bx" x="20" y="102" width="82" height="36" rx="5"/>
<text class="mono" x="61" y="124" text-anchor="middle">x ∈ R^d</text>
<rect class="bx" x="150" y="45" width="130" height="30" rx="5"/>
<text class="s mono" x="215" y="64" text-anchor="middle">σ(a₁·x + b₁)</text>
<rect class="bx" x="150" y="85" width="130" height="30" rx="5"/>
<text class="s mono" x="215" y="104" text-anchor="middle">σ(a₂·x + b₂)</text>
<rect class="bx" x="150" y="125" width="130" height="30" rx="5"/>
<text class="s mono" x="215" y="144" text-anchor="middle">σ(a₃·x + b₃)</text>
<rect class="bx" x="150" y="165" width="130" height="30" rx="5"/>
<text class="s mono" x="215" y="184" text-anchor="middle">σ(aₙ·x + bₙ)</text>
<path class="ln" d="M102,118 C120,118 130,60 150,60" marker-end="url(#t175r1a)"/>
<path class="ln" d="M102,120 C120,120 130,100 150,100" marker-end="url(#t175r1a)"/>
<path class="ln" d="M102,122 C120,122 130,140 150,140" marker-end="url(#t175r1a)"/>
<path class="ln" d="M102,124 C120,124 130,180 150,180" marker-end="url(#t175r1a)"/>
<rect class="bxa" x="340" y="94" width="92" height="48" rx="6"/>
<text class="s" x="386" y="114" text-anchor="middle">Σ wᵢ (·)</text>
<text class="s m" x="386" y="132" text-anchor="middle">+ w₀</text>
<path class="ln" d="M280,60 C310,60 315,110 340,112" marker-end="url(#t175r1a)"/>
<path class="ln" d="M280,100 C310,100 315,116 340,118" marker-end="url(#t175r1a)"/>
<path class="ln" d="M280,140 C310,140 315,124 340,124" marker-end="url(#t175r1a)"/>
<path class="ln" d="M280,180 C310,180 315,130 340,128" marker-end="url(#t175r1a)"/>
<path class="ln" d="M432,118 H462" marker-end="url(#t175r1a)"/>
<text class="mono" x="470" y="123">f̂(x)</text>
<text class="s m" x="20" y="222">∀ f ∈ C(K), ∀ ε &gt; 0 : ∃ n and weights with</text>
<text class="s m" x="20" y="240">sup over K of |f − f̂| &lt; ε.</text>
</svg>
<figcaption>What the theorem builds: one hidden layer of width n, then a linear combination. It promises some n and some weights, never a bound on n and never an algorithm.</figcaption>
</figure>

## The classical results

Several papers proved variants in the same years, each with a different assumption on `σ` and a different norm.

| Result | Activation | Approximation | What is new |
|---|---|---|---|
| Cybenko 1989 | continuous sigmoidal | uniform on `[0,1]^d` | one hidden layer is enough; Hahn–Banach proof |
| Hornik, Stinchcombe, White 1989 | arbitrary squashing | uniform on compacts | the "universal approximator" framing |
| Hornik 1991 | bounded, nonconstant | `L^p(μ)`, any input measure | no continuity of `σ` needed |
| Leshno, Lin, Pinkus, Schocken 1993 | continuous, not a polynomial | uniform on compacts | nonpolynomial is necessary and sufficient |
| Barron 1993 | sigmoidal | `L²` | a rate, `O(1/n)`, for a restricted class |

Cybenko's activation is "sigmoidal" in the technical sense: `σ(t) → 0` as `t → −∞` and `σ(t) → 1` as `t → +∞`. His paper also shows that decision regions can be approximated, which is the classification version of the same statement.

Hornik (1991) weakened the activation to any bounded, nonconstant function and the target to any measurable function, with `L^p(μ)` error for arbitrary input measures. That covers a lot of ground but still excludes unbounded activations such as ReLU.

Leshno et al. (1993) closed the characterization for continuous `σ`: a single hidden layer is universal if and only if `σ` is not a polynomial. The "only if" direction is easy once you see it. If `σ` is a polynomial of degree `k`, every unit `σ(a·x + b)` is a polynomial of degree at most `k`, and so is every finite sum. Adding units never raises the degree, so the network stays inside the finite-dimensional space of polynomials of degree `≤ k`, and cannot approximate a continuous function that is not such a polynomial. ReLU is continuous and not a polynomial, so the theorem covers it.

At about the same time, Barron (1993) proved something stronger than existence for a smaller function class: a rate of `O(1/n)` in integrated squared error, independent of dimension, when the Fourier transform has finite first moment. That is the beginning of the story in the next section but one.

## Proof skeleton: why it works

The standard proof is a three-step Hahn–Banach argument. It is worth keeping in your head because every hypothesis in the theorem comes from one of the steps.

1. Let `S = span{σ(a·x + b) : a ∈ R^d, b ∈ R}`. This is a linear subspace of `C(K)`. The claim is that its closure is all of `C(K)`.
2. Suppose not. Then there is a nonzero continuous linear functional that vanishes on `S`. By the Riesz representation theorem, that functional is a nonzero signed measure `μ` on `K`, so `∫ σ(a·x + b) dμ(x) = 0` for every `a` and `b`.
3. Cybenko's lemma: if `σ` is a continuous sigmoidal function and a signed measure `μ` satisfies that identity for all affine arguments, then `μ = 0`. Contradiction.

The lemma is where the activation earns its keep. It says a sigmoid can "discriminate" any nonzero measure: some affine composition must have nonzero integral. Leshno's characterization says the same lemma holds exactly for the non-polynomial activations. For a polynomial `σ`, step 2 can succeed, because `S` sits inside a finite-dimensional polynomial space.

<figure class="dg">
<svg viewBox="0 0 520 180" role="img" aria-label="Top row: for all f, for all epsilon, there exist n and weights, error below epsilon. Bottom row crossed out: there exists one fixed network that works for all f and epsilon, which is false.">
<text class="h" x="20" y="24">What it says, and what it does not</text>
<rect class="bxo" x="20" y="40" width="86" height="36" rx="5"/>
<text class="s" x="63" y="62" text-anchor="middle">∀ f</text>
<rect class="bxo" x="126" y="40" width="96" height="36" rx="5"/>
<text class="s" x="174" y="62" text-anchor="middle">∀ ε &gt; 0</text>
<rect class="bxo" x="242" y="40" width="120" height="36" rx="5"/>
<text class="s" x="302" y="62" text-anchor="middle">∃ n, weights</text>
<rect class="bxo" x="382" y="40" width="118" height="36" rx="5"/>
<text class="s" x="441" y="62" text-anchor="middle">error &lt; ε</text>
<path class="lo" d="M106,58 H126 M222,58 H242 M362,58 H382"/>
<text class="s m" x="20" y="104">the theorem</text>
<rect class="bxw" x="20" y="116" width="120" height="36" rx="5"/>
<text class="s" x="80" y="138" text-anchor="middle">∃ one net</text>
<rect class="bxw" x="160" y="116" width="86" height="36" rx="5"/>
<text class="s" x="203" y="138" text-anchor="middle">∀ f</text>
<rect class="bxw" x="266" y="116" width="96" height="36" rx="5"/>
<text class="s" x="314" y="138" text-anchor="middle">∀ ε &gt; 0</text>
<text class="wa" x="380" y="139">✗ false</text>
<text class="s m" x="20" y="172">The quantifier order is the whole content: the network may depend on f and ε.</text>
</svg>
<figcaption>The common misreading is the bottom row. No fixed network is uniformly good for every continuous function; the theorem allows the network to change with the target.</figcaption>
</figure>

## What it does not say

- **No width bound.** The theorem gives no `n(ε, f)`. In the worst case `n` must grow exponentially with dimension (next section).
- **No uniformity over all continuous functions.** For every fixed network size there are continuous functions it cannot approximate well. A bounded family of networks is totally bounded, while the unit ball of `C(K)` is not, so no uniform error over the whole ball is possible.
- **No algorithm.** It says the optimal weights exist. It says nothing about whether gradient descent, or any method, finds them.
- **No generalization.** It is about fitting `f` on `K`. It does not say that a network trained on `m` samples will estimate `f` well off the samples.
- **Compact domains only.** On unbounded domains the statement needs extra conditions.

## Rates and the curse of dimensionality

UAT is a statement about `n → ∞`. Approximation theory asks how fast.

For a Sobolev ball `W^{r,p}` (functions with `r` derivatives in `L^p`), Mhaskar (1993) proved that networks with `n` units achieve the Jackson rate `n^(−r/d)`. To reach error `ε` you need `n = O(ε^(−d/r))`. The exponent contains `d`, so for fixed smoothness the cost grows exponentially with dimension. That is the curse of dimensionality in approximation form. Maiorov and Pinkus (1999) gave matching lower bounds in terms of ridge-function approximation. DeVore, Howard and Micchelli (1989) framed the same limitations with nonlinear widths.

Yarotsky (2017) made the ReLU case concrete: for `W^{r,∞}` on `[0,1]^d`, ReLU networks need on the order of `ε^(−d/r)` weights (up to log factors) to reach uniform error `ε`. So even the cleanest modern architecture cannot escape the exponent.

Barron's 1993 result is the celebrated exception. Define the Fourier moment

`C_f = ∫ |ω| |F(ω)| dω`.

If `C_f` is finite, a sigmoidal network with `n` units can achieve integrated squared error `O(C_f²/n)`, with the nonlinear parameters chosen as well as the linear ones. This is independent of `d`. The same paper shows that for any fixed basis, linear combinations of `n` basis functions have worst-case squared error at least `n^(−2/d)` on the same class. Adjustable bases beat fixed bases for `d ≥ 3`, and the gap grows with dimension. That comparison is why one-hidden-layer nets were thought to solve high-dimensional approximation.

Two caveats are usually left out.

- The class `C_f < ∞` is small: roughly one derivative in an `L¹` Fourier sense. It is not all of `C(K)`.
- Barron's own lower bound for sigmoidal networks is `(1/n)^(1+1/d)`, so even in this class the exact rate between `1/n` and `(1/n)^(1+1/d)` is still open. In high dimension the gap is small.

Later work moved to deep networks. Barron and Klusowski (2019) give risk bounds that combine approximation and estimation for deep nets, and Poggio et al. (2017) argue that for compositional functions deep networks avoid the curse that shallow ones cannot, because each layer approximates a low-dimensional piece. Lin, Tegmark and Rolnick (2017) make the physics version of the same point: functions with symmetry, locality and composition are "cheap" for deep nets.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Log-log plot: Barron's bound falls with slope minus one, while a Sobolev bound with d equal to 20 and r equal to 2 falls with slope minus 0.1. At width 10,000 the Barron error is four decades down, the Sobolev error only 0.4 decades.">
<text class="h" x="20" y="22">Same target, two rates</text>
<path class="ln" d="M70,210 H450"/>
<path class="ln" d="M70,40 V210"/>
<path class="gr dash" d="M100,40 V210 M260,40 V210 M420,40 V210"/>
<path class="gr dash" d="M70,150 H450 M70,90 H450"/>
<text class="s m" x="100" y="228" text-anchor="middle">1</text>
<text class="s m" x="260" y="228" text-anchor="middle">10²</text>
<text class="s m" x="420" y="228" text-anchor="middle">10⁴</text>
<text class="s m" x="70" y="228" text-anchor="middle">n</text>
<text class="s m" x="70" y="154" text-anchor="end">10⁻²</text>
<text class="s m" x="70" y="94" text-anchor="end">10⁻⁴</text>
<text class="s m" x="70" y="214" text-anchor="end">10⁰</text>
<text class="s m" x="16" y="36">error² (log)</text>
<path class="la" d="M100,210 L420,90"/>
<path class="lw" d="M100,210 L420,198"/>
<text class="s ac" x="290" y="128">Barron: O(1/n)</text>
<text class="s wa" x="250" y="188">Sobolev: n^(−r/d)</text>
<text class="s m" x="250" y="204">d = 20, r = 2 → slope −0.1</text>
</svg>
<figcaption>Both curves are worst-case bounds for their own function class, drawn on log–log axes. The steep line is Barron's dimension-free rate; the flat one is what a Sobolev ball gives at dimension 20. The gap is the curse of dimensionality.</figcaption>
</figure>

## Depth: what one hidden layer costs

UAT is a width statement. A parallel line of work asks what depth buys, and the answer is exponential.

- **Telgarsky (2016).** There is a function `Δ_k` (a sawtooth with `2^k` oscillations) computed by a network with `Θ(k³)` layers, `Θ(1)` units per layer and `Θ(1)` distinct parameters, which cannot be approximated by any network with `O(k)` layers unless it has `Ω(2^k)` units. The gap is exponential in depth.
- **Eldan and Shamir (2016).** A simple radial function, computable by a small 3-layer network, cannot be approximated by 2-layer networks to constant accuracy unless the width is exponential in `d`. One extra layer, exponential gain.
- **Lu et al. (2017).** With ReLU and enough depth, width `d + 4` is sufficient for uniform approximation on `[0,1]^d`, and width `d` or less is not. Width UAT has a sharp threshold once depth is free.
- **Park et al. (2021).** For `L^p` approximation with ReLU, the exact minimum width is `max(d_x + 1, d_y)`, where `d_x` and `d_y` are input and output dimensions. For uniform approximation, ReLU alone does not attain it; adding a threshold activation does.
- **Vardi and Shamir (2020).** Proving depth separations beyond depth 4 runs into circuit-complexity barriers, so the higher-depth picture is genuinely hard, not just unexplored.

A second measure of depth's advantage is the number of linear regions for ReLU networks. Montúfar et al. (2014) showed that the maximum number of regions grows polynomially with width but exponentially with depth. Hanin and Rolnick (2019) added the realistic caveat that at initialization the average number along a one-dimensional subspace grows only linearly in the number of neurons, far below the worst case. Raghu et al. (2017) measured curvature instead of regions and found exponential growth with depth in the chaotic phase.

The practical reading: counting only width hides the main resource. A shallow net may need exponentially many units to match a deep one.

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="Left: a deep stack of ten thin layers labelled Theta(k cubed) layers and O(1) width. Right: one very wide layer labelled O(k) layers and Omega(2 to the k) width.">
<text class="h" x="30" y="28">Deep is cheap</text>
<text class="h" x="300" y="28">Shallow is not</text>
<text class="s m" x="30" y="48">Θ(k³) layers, O(1) width</text>
<text class="s m" x="300" y="48">O(k) layers, Ω(2^k) width</text>
<rect class="bxa" x="50" y="66" width="130" height="9" rx="2"/>
<rect class="bxa" x="50" y="83" width="130" height="9" rx="2"/>
<rect class="bxa" x="50" y="100" width="130" height="9" rx="2"/>
<rect class="bxa" x="50" y="117" width="130" height="9" rx="2"/>
<rect class="bxa" x="50" y="134" width="130" height="9" rx="2"/>
<rect class="bxa" x="50" y="151" width="130" height="9" rx="2"/>
<rect class="bxa" x="50" y="168" width="130" height="9" rx="2"/>
<rect class="bxa" x="50" y="185" width="130" height="9" rx="2"/>
<text class="s m" x="115" y="216" text-anchor="middle">8 of Θ(k³) layers</text>
<rect class="bxw" x="300" y="112" width="180" height="44" rx="4"/>
<text class="s" x="390" y="139" text-anchor="middle">2^k units</text>
<text class="wa" x="250" y="139" text-anchor="middle">vs</text>
<text class="s m" x="30" y="240">Δ_k: a sawtooth with 2^k oscillations.</text>
</svg>
<figcaption>Telgarsky's separation in one picture: the deep network has almost no width but many layers; any shallow network with comparable depth needs exponentially many units for the same function.</figcaption>
</figure>

## Approximation is not trainability

The clean way to separate the concerns is the decomposition from Bottou and Bousquet (2008):

`total error ≈ approximation error + estimation error + optimization error`.

UAT speaks only to the first term. The other two are where the interesting failures live.

**Optimization is hard in the worst case.** Judd (1990) showed that loading a given set of weights to fit data is NP-complete. Blum and Rivest (1992) showed that training even a 3-node network is NP-complete. Livni, Shalev-Shwartz and Shamir (2014) revisited it: under standard cryptographic assumptions, proper training can be hard, but improper training (outputting a network from a larger class) and over-specification can be efficient. So hardness is real, but it is a statement about a specific training formulation, not a wall.

**The landscape has bad minima.** Auer, Herbster and Warmuth (1996) found exponentially many local minima in very small networks. Safran and Shamir (2018) proved that two-layer ReLU networks with `k` hidden units have spurious local minima for `6 ≤ k ≤ 20`, even with Gaussian inputs and targets generated by a similar network with orthonormal weights; in high dimension nearly all such targets have them. UAT guarantees that a zero-loss global minimum exists. It does not remove the local ones.

**Overparameterization rescues optimization.** Du et al. (2019) and Allen-Zhu, Li and Song (2019) proved that for sufficiently wide networks, gradient descent or SGD reaches zero training loss in polynomial time. The width makes the loss landscape well behaved enough for the proof.

**Two theories explain why, differently.**
- The neural tangent kernel (Jacot, Gabriel and Hongler, 2018): as width goes to infinity the network's gradient descent is equivalent to kernel regression with the NTK, a fixed kernel. Training succeeds at linear rate.
- Lazy training (Chizat, Oyallon and Bach, 2019): the same kernel-like behavior appears when the output changes little compared to the parameters, a scaling effect, not specifically an overparameterization one.
- Mean field (Mei, Montanari and Nguyen, 2018; Chizat and Bach, 2018): in the many-neuron limit the weights become a measure evolving by a PDE, and under suitable assumptions on the initialization the dynamics converges to global minimizers even when the weights move a lot.

The first two describe a regime where the network barely learns features; it is essentially a kernel method. The mean-field theory allows feature learning. Which regime real training sits in, and why, is still active.

**Empirical puzzles pushed back on all of it.** Zhang et al. (2017) trained standard networks on completely random labels and reached zero training error, so capacity alone cannot explain generalization. Belkin et al. (2019) and Nakkiran et al. (2019) documented double descent: test error first falls, rises to a peak at the interpolation threshold, then falls again as capacity grows. More parameters can help, and the classical bias–variance picture misses the second descent.

The estimation side is its own subject: the VC dimension of ReLU nets is on the order of the parameter count times a log factor (Bartlett et al., 2019), so uniform-convergence bounds are vacuous once parameters exceed samples. Margin and norm-based bounds, implicit bias of SGD, and benign overfitting are the current explanations. None of that is in UAT.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="A wavy loss curve with a spurious local minimum near x equals 130 and a lower global minimum near x equals 440. The theorem guarantees the low point exists but says nothing about which one gradient descent finds.">
<text class="h" x="20" y="22">What the theorem does not see</text>
<path class="ln" d="M30,190 H450"/>
<path class="ln" d="M30,30 V190"/>
<path class="la" d="M30,70 C70,110 90,150 130,140 C170,130 180,95 205,100 C230,105 240,160 270,150 C300,140 320,45 360,55 C400,65 415,175 440,175"/>
<circle class="fa" cx="130" cy="140" r="5"/>
<circle class="fo" cx="440" cy="175" r="5"/>
<path class="gr" d="M126,136 L96,116"/>
<text class="s wa" x="20" y="110">spurious min</text>
<path class="gr" d="M436,171 L400,152"/>
<text class="s ok" x="330" y="148">global min</text>
<text class="s m" x="400" y="208" text-anchor="middle">weights θ</text>
<text class="s m" x="16" y="34">loss</text>
</svg>
<figcaption>A cartoon loss surface. UAT promises the right-hand minimum has small loss. Gradient descent from a random start may land in the left one, and nothing in the theorem forbids it.</figcaption>
</figure>

## Kolmogorov–Arnold: a different universal form

Kolmogorov (1957) and Arnold (1957) proved a representation theorem that looks like a two-layer network with a fixed architecture:

`f(x₁,…,x_d) = Σ_{q=0}^{2d} Φ_q( Σ_{p=1}^d φ_{q,p}(x_p) )`

with continuous univariate `φ` and `Φ`. Every continuous multivariate function is a sum of `2d+1` compositions of univariate functions and addition. The inner functions depend on `f`, but the architecture does not.

Girosi and Poggio (1989) explained why this did not help neural networks: the inner functions `φ_{q,p}` are highly non-smooth, in fact wildly oscillating, and are not something a network can learn or represent compactly. The theorem is an existence result with pathological objects. "Kolmogorov's theorem is irrelevant" was their title.

The Kolmogorov–Arnold Network (KAN) of Liu et al. (2024) reopens the question by making the univariate functions the learnable objects: splines on the edges, no linear weight matrices. Whether that is a better inductive bias than an MLP is an empirical question, and the early claims of interpretability and efficiency are still being tested. What is not in doubt is the historical lesson: a universal representation theorem is only as useful as the functions it hands you.

## Code: width helps, but this is not training

The snippet below fits only the last layer of a one-hidden-layer ReLU network with random hidden weights. It is a clean demonstration of the approximation side: as width grows, least squares on the hidden features gets closer to the target.

```python
import numpy as np
rng = np.random.default_rng(0)
f = lambda x: np.sin(2 * np.pi * x)           # target on [0, 1]
x = np.linspace(0, 1, 500)[:, None]
for n in (10, 100, 1000):
    W, b = rng.normal(size=(1, n)), rng.uniform(-1, 1, n)
    H = np.maximum(x @ W + b, 0)              # n random ReLU units
    w = np.linalg.lstsq(H, f(x), rcond=None)[0]
    print(n, round(float(np.sqrt(np.mean((H @ w - f(x)) ** 2))), 4))
```

Output:

```text
10 0.3748
100 0.0099
1000 0.0001
```

Only `w` is optimized; the hidden weights stay random. Actual training would move them too, and would do better with fewer units. The point of the demo is the shape of the result: error falls with width, slowly at first and then fast, exactly as the approximation bounds allow. Nothing in the snippet says anything about whether gradient descent on all weights would find such a fit.

## Recall

1. State UAT precisely. Which quantifiers are in what order?
2. Why does a polynomial activation fail, while ReLU succeeds?
3. Barron's rate is `O(1/n)`. What does a fixed basis get on the same class, and why does the comparison matter?
4. Give one depth-separation result with its numbers.
5. Name two ways the optimization problem is provably hard, and two theories that explain why wide networks train anyway.
6. What did Girosi and Poggio object to in Kolmogorov's theorem?

<details><summary>Answers</summary>

1. For every continuous `f` on a compact `K` and every `ε > 0`, there exist `n` and weights with `sup_K |f − f̂| < ε`. The network may depend on `f` and `ε`; there is no single network that works for all `f`.
2. A polynomial activation of degree `k` keeps every finite sum inside the polynomials of degree at most `k`, a finite-dimensional space that cannot be dense in `C(K)`. ReLU is continuous and not a polynomial, and Leshno et al. proved nonpolynomial is exactly the condition.
3. At least `n^(−2/d)` in squared error, uniformly over the same class. Adjustable bases beat fixed ones for `d ≥ 3`, and the advantage grows with dimension.
4. Telgarsky 2016: `Θ(k³)` layers with `Θ(1)` width compute a function that `O(k)`-layer networks need `Ω(2^k)` width for. Eldan–Shamir is the other: 3 layers vs 2, width exponential in `d`.
5. Hardness: NP-complete loading (Judd 1990), NP-complete training of a 3-node net (Blum–Rivest 1992), cryptographic hardness for proper training (Livni et al. 2014). Explanations: overparameterized convergence (Du et al.; Allen-Zhu et al.), NTK/lazy training, and mean-field dynamics.
6. The inner univariate functions are extremely non-smooth and oscillating, so the representation is not a useful architecture for learning.

</details>

## Open questions

- What is the exact approximation rate for sigmoidal networks on Barron's class, between `1/n` and `(1/n)^(1+1/d)`?
- Which regime does real training occupy: lazy/kernel, mean field, or something in between?
- Can depth separations be proved beyond depth 4 without circuit-complexity barriers?
- Why do overparameterized networks generalize, when their capacity is enough to memorize random labels?

## Sources

- Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. *Mathematics of Control, Signals and Systems* 2, 303–314. https://doi.org/10.1007/BF02551274
- Hornik, K., Stinchcombe, M., White, H. (1989). Multilayer feedforward networks are universal approximators. *Neural Networks* 2(5), 359–366. https://doi.org/10.1016/0893-6080(89)90020-8
- Hornik, K. (1991). Approximation capabilities of multilayer feedforward networks. *Neural Networks* 4(2), 251–257. https://doi.org/10.1016/0893-6080(91)90009-T
- Leshno, M., Lin, V. Ya., Pinkus, A., Schocken, S. (1993). Multilayer feedforward networks with a nonpolynomial activation function can approximate any function. *Neural Networks* 6(6), 861–867. https://doi.org/10.1016/S0893-6080(05)80131-5
- Barron, A. R. (1993). Universal approximation bounds for superpositions of a sigmoidal function. *IEEE Transactions on Information Theory* 39(3), 930–945. https://doi.org/10.1109/18.256500
- Mhaskar, H. N. (1993). Approximation properties of a multilayered feedforward artificial neural network. *Advances in Computational Mathematics* 1, 61–80. https://doi.org/10.1007/BF02070821
- Maiorov, V., Pinkus, A. (1999). Lower bounds for approximation by MLP neural networks. *Neurocomputing* 25, 81–91. https://doi.org/10.1016/S0925-2312(98)00111-8
- DeVore, R. A., Howard, R., Micchelli, C. (1989). Optimal nonlinear approximation. *Manuscripta Mathematica* 63, 469–478. https://doi.org/10.1007/BF01171759
- Pinkus, A. (1999). Approximation theory of the MLP model in neural networks. *Acta Numerica* 8, 143–195. https://doi.org/10.1017/S0962492900002919
- Yarotsky, D. (2017). Error bounds for approximations with deep ReLU networks. *Neural Networks* 94, 103–114. https://doi.org/10.1016/j.neunet.2017.07.002
- Telgarsky, M. (2016). Benefits of depth in neural networks. *COLT 2016*, PMLR 49. https://proceedings.mlr.press/v49/telgarsky16.html
- Eldan, R., Shamir, O. (2016). The power of depth for feedforward neural networks. *COLT 2016*, PMLR 49. https://proceedings.mlr.press/v49/eldan16.html
- Lu, Z., Pu, H., Wang, F., Hu, Z., Wang, L. (2017). The expressive power of neural networks: a view from the width. *NeurIPS 2017*. https://arxiv.org/abs/1709.02540
- Park, S., Yun, C., Lee, J., Shin, J. (2021). Minimum width for universal approximation. *ICLR 2021*. https://arxiv.org/abs/2006.08859
- Vardi, G., Shamir, O. (2020). Neural networks with small weights and depth-separation barriers. *NeurIPS 2020*. https://arxiv.org/abs/2006.00625
- Montúfar, G., Pascanu, R., Cho, K., Bengio, Y. (2014). On the number of linear regions of deep neural networks. *NeurIPS 2014*. https://arxiv.org/abs/1402.1869
- Hanin, B., Rolnick, D. (2019). Complexity of linear regions in deep networks. *ICML 2019*. https://arxiv.org/abs/1901.09021
- Raghu, M., Poole, B., Kleinberg, J., Ganguli, S., Sohl-Dickstein, J. (2017). On the expressive power of deep neural networks. *ICML 2017*. https://arxiv.org/abs/1706.09733
- Poggio, T., Mhaskar, H., Rosasco, L., Miranda, B., Liao, Q. (2017). Why and when can deep-but not shallow-networks avoid the curse of dimensionality. *International Journal of Automation and Computing* 14, 503–519. https://doi.org/10.1007/s11633-017-1054-2
- Lin, H. W., Tegmark, M., Rolnick, D. (2017). Why does deep and cheap learning work so well? *Journal of Statistical Physics* 168, 1223–1247. https://doi.org/10.1007/s10955-017-1836-5
- Barron, A. R., Klusowski, J. M. (2019). Approximation and estimation for high-dimensional deep learning networks. arXiv:1809.03090. https://arxiv.org/abs/1809.03090
- Judd, J. S. (1990). *Neural Network Design and the Complexity of Learning*. MIT Press. https://doi.org/10.7551/mitpress/4932.001.0001
- Blum, A. L., Rivest, R. L. (1992). Training a 3-node neural network is NP-complete. *Neural Networks* 5(1), 117–127. https://doi.org/10.1016/S0893-6080(05)80010-3
- Livni, R., Shalev-Shwartz, S., Shamir, O. (2014). On the computational efficiency of training neural networks. *NeurIPS 2014*. https://arxiv.org/abs/1410.1141
- Auer, P., Herbster, M., Warmuth, M. K. (1996). Exponentially many local minima for single neurons. *NeurIPS 1995*. https://papers.nips.cc/paper/1995/hash/9f44e956e3a2b7b5598c625fcc802c36-Abstract.html
- Safran, I., Shamir, O. (2018). Spurious local minima are common in two-layer ReLU neural networks. *ICML 2018*, PMLR 80. https://proceedings.mlr.press/v80/safran18a.html
- Du, S. S., Lee, J. D., Li, H., Wang, L., Zhai, X. (2019). Gradient descent finds global minima of deep neural networks. *ICML 2019*. https://arxiv.org/abs/1811.03804
- Allen-Zhu, Z., Li, Y., Song, Z. (2019). A convergence theory for deep learning via over-parameterization. *ICML 2019*. https://arxiv.org/abs/1811.03962
- Jacot, A., Gabriel, F., Hongler, C. (2018). Neural tangent kernel: convergence and generalization in neural networks. *NeurIPS 2018*. https://arxiv.org/abs/1806.07572
- Chizat, L., Oyallon, E., Bach, F. (2019). On lazy training in differentiable programming. *NeurIPS 2019*. https://arxiv.org/abs/1812.11118
- Mei, S., Montanari, A., Nguyen, P.-M. (2018). A mean field view of the landscape of two-layer neural networks. *PNAS* 115(33), E7665–E7671. https://doi.org/10.1073/pnas.1806579115
- Chizat, L., Bach, F. (2018). On the global convergence of gradient descent for over-parameterized models using optimal transport. *NeurIPS 2018*. https://arxiv.org/abs/1805.09545
- Zhang, C., Bengio, S., Hardt, M., Recht, B., Vinyals, O. (2017). Understanding deep learning requires rethinking generalization. *ICLR 2017*. https://arxiv.org/abs/1611.03530
- Belkin, M., Hsu, D., Ma, S., Mandal, S. (2019). Reconciling modern machine-learning practice and the classical bias–variance trade-off. *PNAS* 116(32), 15849–15854. https://doi.org/10.1073/pnas.1903070116
- Nakkiran, P., Kaplun, G., Bansal, Y., Yang, T., Barak, B., Sutskever, I. (2019). Deep double descent: where bigger models and more data hurt. *ICLR 2020*. https://arxiv.org/abs/1912.02292
- Bottou, L., Bousquet, O. (2008). The tradeoffs of large scale learning. *NeurIPS 2007*. https://leon.bottou.org/publications/pdf/nips-2007.pdf
- Bartlett, P. L., Harvey, N., Liaw, C., Mehrabian, A. (2019). Nearly-tight VC-dimension and pseudodimension bounds for piecewise linear neural networks. *JMLR* 20(63). https://arxiv.org/abs/1703.02930
- Kolmogorov, A. N. (1957). On the representation of continuous functions of many variables by superposition of continuous functions of one variable and addition. *Doklady Akademii Nauk SSSR* 114, 953–956.
- Arnold, V. I. (1957). On functions of three variables. *Doklady Akademii Nauk SSSR* 114, 679–681.
- Girosi, F., Poggio, T. (1989). Representation properties of networks: Kolmogorov's theorem is irrelevant. *Neural Computation* 1(4), 465–469. https://doi.org/10.1162/neco.1989.1.4.465
- Liu, Z., Wang, Y., Vaidya, S., Ruehle, F., Halverson, J., Soljačić, M., Hou, T. Y., Tegmark, M. (2024). KAN: Kolmogorov–Arnold networks. arXiv:2404.19756. https://arxiv.org/abs/2404.19756
