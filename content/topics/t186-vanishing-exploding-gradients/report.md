# 186 — Vanishing & Exploding Gradients, and the Fixes

**Part:** 05 Deep Learning
**Section:** Backpropagation, Gradient Flow & Normalization
**Status:** done
**Started:** 2026-12-21
**Method:** primary papers → follow the math → trace one network → group the fixes by the mechanism they repair

## What we are looking at

One equation explains the whole topic. For a feedforward net with activations `a_l` and loss `L`:

```
∂L/∂a_l = (∂L/∂a_L) · (∂a_L/∂a_{L-1}) · … · (∂a_{l+1}/∂a_l)
```

Every factor is a Jacobian. Depth turns the gradient into a long product, and a product of many matrices is either tiny, huge, or badly conditioned. Vanishing and exploding gradients are the tiny and huge cases; shattering is the badly-conditioned case. Every fix in modern deep learning repairs one of those three.

The story is old and well documented. Hochreiter's 1991 diploma thesis [1] showed the error signal decays or blows up exponentially with depth and time, Bengio, Simard and Frasconi [2] proved the recurrent version is not a tuning problem but a structural trade-off, and the following three decades produced one repair per failure mode: better initialization [3, 4], non-saturating activations, normalization [5, 6, 7], residual paths [8, 9], gates [10, 11], clipping [12], and parametrizations [13, 14].

## 1. The core problem: why deep networks break

A layer is `z_l = W_l a_{l-1} + b_l`, `a_l = φ(z_l)`. Backprop through one layer multiplies by

```
∂a_l/∂a_{l-1} = D_l W_l        D_l = diag(φ′(z_l))
```

so the gradient at layer `l` is a product of `L − l` such factors. Taking operator norms:

```
‖∂L/∂a_l‖ ≤ ‖∂L/∂a_L‖ · ∏_{k=l+1..L} ‖W_k‖ · max|φ′|
```

The `max|φ′|` term is the activation's fault; `‖W_k‖` is the weight matrix's fault. Their product per layer is the multiplier that either shrinks, preserves, or amplifies the signal.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="A four layer network from input x0 through layers L1 to L3 to the loss. The forward pass goes right. The backward pass goes left and multiplies one Jacobian per layer, J4, J3, J2, J1, so the gradient at the input is the product of all four times the loss gradient.">
<defs><marker id="t186a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Forward: one layer at a time</text>
<rect class="bxa" x="20" y="40" width="60" height="34" rx="5"/><text class="mono" x="50" y="62" text-anchor="middle">x₀</text>
<rect class="bx" x="110" y="40" width="60" height="34" rx="5"/><text class="mono" x="140" y="62" text-anchor="middle">L1</text>
<rect class="bx" x="200" y="40" width="60" height="34" rx="5"/><text class="mono" x="230" y="62" text-anchor="middle">L2</text>
<rect class="bx" x="290" y="40" width="60" height="34" rx="5"/><text class="mono" x="320" y="62" text-anchor="middle">L3</text>
<rect class="bxo" x="380" y="40" width="60" height="34" rx="5"/><text class="mono" x="410" y="62" text-anchor="middle">loss</text>
<path class="ln" d="M80,57 H108" marker-end="url(#t186a)"/>
<path class="ln" d="M170,57 H198" marker-end="url(#t186a)"/>
<path class="ln" d="M260,57 H288" marker-end="url(#t186a)"/>
<path class="ln" d="M350,57 H378" marker-end="url(#t186a)"/>
<text class="h" x="20" y="112">Backward: one Jacobian per layer, multiplied</text>
<path class="la" d="M410,80 H82" marker-end="url(#t186a)"/>
<text class="s mono ac" x="246" y="98" text-anchor="middle">J₄ · J₃ · J₂ · J₁</text>
<text class="mono" x="20" y="140">g = J₄ J₃ J₂ J₁ g_loss</text>
<text class="mono m" x="20" y="162">J = Wᵀ diag(φ′(z))</text>
<text class="s m" x="20" y="188">Each factor has its own singular values. The product decides what survives.</text>
</svg>
<figcaption>The gradient is a product, not a sum: one Jacobian per layer between the loss and the weight.</figcaption>
</figure>

The same product written in log space is the practical view:

```
log ‖g_l‖ = log ‖g_L‖ + Σ_{k=l+1..L} log s_k
```

where `s_k` is a singular value of that layer's Jacobian along the direction the gradient travels. A per-layer factor of 0.9 over 100 layers gives `0.9^100 ≈ 2.7e-5`; a factor of 1.1 gives `1.1^100 ≈ 13,780`. Small per-layer errors compound brutally.

## 2. Gradient flow and depth

Depth is not automatically bad. A deep linear network with perfectly conditioned Jacobians has an exactly well-behaved gradient. The problem is that *random* weights rarely give well-conditioned Jacobians, even when the average singular value is 1.

Saxe et al. [15] made this precise for deep linear nets. With Gaussian weights of variance `1/N`, the *average* squared singular value of the end-to-end product is exactly 1 (norm preserving on average), but the distribution of singular values becomes extremely spread out with depth: most directions are attenuated almost to zero while a few are hugely amplified. Orthogonal initialization keeps every singular value at exactly 1 and yields depth-independent learning times. They named the stronger property **dynamical isometry**: the product of Jacobians should act as a near-isometry, not just preserve the norm on average.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Sigmoid curve on top and its derivative below. The derivative peaks at 0.25 when the input is zero and falls to almost zero on both sides where the sigmoid saturates near 0 and 1.">
<text class="h" x="20" y="20">σ(x)</text>
<line class="gr" x1="40" y1="108" x2="440" y2="108"/>
<line class="gr" x1="240" y1="20" x2="240" y2="110"/>
<path class="la" d="M40.0,107.8 48.3,107.7 56.7,107.7 65.0,107.6 73.3,107.4 81.7,107.3 90.0,107.1 98.3,106.8 106.7,106.5 115.0,106.1 123.3,105.5 131.7,104.9 140.0,104.0 148.3,103.0 156.7,101.6 165.0,100.0 173.3,98.0 181.7,95.6 190.0,92.7 198.3,89.3 206.7,85.4 215.0,81.1 223.3,76.3 231.7,71.2 240.0,66.0 248.3,60.8 256.7,55.7 265.0,50.9 273.3,46.6 281.7,42.7 290.0,39.3 298.3,36.4 306.7,34.0 315.0,32.0 323.3,30.4 331.7,29.0 340.0,28.0 348.3,27.1 356.7,26.5 365.0,25.9 373.3,25.5 381.7,25.2 390.0,24.9 398.3,24.7 406.7,24.6 415.0,24.4 423.3,24.3 431.7,24.3 440.0,24.2"/>
<text class="s m" x="232" y="30" text-anchor="end">1</text>
<text class="s m" x="232" y="70" text-anchor="end">0.5</text>
<text class="s m" x="232" y="112" text-anchor="end">0</text>
<text class="h" x="20" y="140">σ′(x) = σ(1 − σ)</text>
<line class="gr" x1="40" y1="224" x2="440" y2="224"/>
<line class="gr" x1="240" y1="132" x2="240" y2="232"/>
<path class="lw" d="M40.0,223.2 48.3,222.9 56.7,222.6 65.0,222.3 73.3,221.8 81.7,221.1 90.0,220.3 98.3,219.3 106.7,218.1 115.0,216.5 123.3,214.4 131.7,211.9 140.0,208.8 148.3,205.0 156.7,200.4 165.0,195.0 173.3,188.7 181.7,181.6 190.0,173.9 198.3,165.8 206.7,157.9 215.0,150.8 223.3,145.0 231.7,141.3 240.0,140.0 248.3,141.3 256.7,145.0 265.0,150.8 273.3,157.9 281.7,165.8 290.0,173.9 298.3,181.6 306.7,188.7 315.0,195.0 323.3,200.4 331.7,205.0 340.0,208.8 348.3,211.9 356.7,214.4 365.0,216.5 373.3,218.1 381.7,219.3 390.0,220.3 398.3,221.1 406.7,221.8 415.0,222.3 423.3,222.6 431.7,222.9 440.0,223.2"/>
<circle class="fw" cx="240" cy="140" r="4"/>
<text class="s wa" x="252" y="136">max 0.25 at x = 0</text>
<text class="s m" x="46" y="216">saturated</text>
<text class="s m" x="434" y="216" text-anchor="end">saturated</text>
<text class="s m" x="40" y="244" text-anchor="middle">−6</text>
<text class="s m" x="240" y="244" text-anchor="middle">0</text>
<text class="s m" x="440" y="244" text-anchor="middle">6</text>
</svg>
<figcaption>The sigmoid slope never exceeds 0.25, and it collapses toward 0 wherever the unit saturates.</figcaption>
</figure>

Mean-field theory turned this into a predictive tool. For a wide random network, the variance of activations `q^l` follows a one-dimensional recurrence, and its linear stability around the fixed point is governed by

```
χ₁ = σ_w² · E[ φ′(√q* z)² ]        z ~ N(0,1)
```

Schoenholz et al. [16] showed there are two phases. When `χ₁ < 1` (ordered), perturbations shrink and the network forgets its input exponentially fast; the depth scale `ξ_q` is finite. When `χ₁ > 1` (chaotic), activity stays large but nearby inputs become uncorrelated. Exactly at `χ₁ = 1` the correlation depth scale `ξ_c` diverges, and that critical line is where arbitrarily deep random networks become trainable. They also derive the gradient mean-field theory and show the ordered and chaotic phases correspond exactly to vanishing and exploding gradients. The practical rule: keep the network at the edge of chaos.

Dynamical isometry is strictly stronger than `χ₁ = 1`. Pennington et al. [28] computed the full singular value distribution of the input–output Jacobian with free probability theory and found that ReLU networks *cannot* achieve it: even with critical orthogonal weights, the largest singular value grows linearly with depth. Orthogonal sigmoidal networks can, and they learn orders of magnitude faster on CIFAR-10. The lesson: controlling only the second moment leaves most of the spectrum uncontrolled.

There is a third failure mode that is orthogonal to both vanishing and exploding: **shattered gradients** [27]. In a feedforward ReLU net with He init, the covariance between gradients at two inputs decays as `2^-L`, so with depth the gradient looks like white noise and carries no spatial structure. Momentum and second-order methods assume nearby gradients are correlated; shattering breaks that assumption. Residual connections change the decay from exponential to sublinear (`~1/(β√L)` with batch norm), which explains why ResNets keep training when plain nets stop.

## 3. When the signal dies: vanishing and exploding gradients

Two failure modes, one product.

**Vanishing** means `∏ s_k → 0`. Early layers get a gradient so small that their weights barely move from their random start. The loss may still decrease because the last few layers learn fine, which is what makes it deceptive: the curve plateaus and looks like convergence.

**Exploding** means `∏ s_k → ∞`. A single huge gradient step throws the weights far away, the next forward pass produces `inf`, then `NaN`, and training is over.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Gradient magnitude against depth on a log scale. A factor of 0.5 per layer falls from 1 to about one millionth at 20 layers and one billionth at 30. A factor of 1 stays flat. A factor of 1.5 grows to about three thousand at 20 layers and two hundred thousand at 30.">
<text class="h" x="20" y="20">gradient size vs depth (log scale)</text>
<line class="gr" x1="70" y1="270" x2="380" y2="270"/>
<line class="gr" x1="70" y1="270" x2="70" y2="50"/>
<text class="s m" x="64" y="54" text-anchor="end">10¹⁰</text>
<text class="s m" x="64" y="109" text-anchor="end">10⁵</text>
<text class="s m" x="64" y="164" text-anchor="end">10⁰</text>
<text class="s m" x="64" y="219" text-anchor="end">10⁻⁵</text>
<text class="s m" x="64" y="274" text-anchor="end">10⁻¹⁰</text>
<line class="gr dash" x1="70" y1="160" x2="380" y2="160"/>
<path class="lw" d="M70,160 L380,259.3"/>
<path class="ln" d="M70,160 L380,160"/>
<path class="la" d="M70,160 L380,101.9"/>
<text class="s wa" x="386" y="262">×0.5 → 1e-9</text>
<text class="s m" x="386" y="160">×1.0</text>
<text class="s ac" x="386" y="100">×1.5 → 2e5</text>
<text class="s m" x="70" y="290" text-anchor="middle">0</text>
<text class="s m" x="173" y="290" text-anchor="middle">10</text>
<text class="s m" x="277" y="290" text-anchor="middle">20</text>
<text class="s m" x="380" y="290" text-anchor="middle">30</text>
<text class="s m" x="240" y="290" text-anchor="middle">layers</text>
</svg>
<figcaption>A constant per-layer factor becomes exponential in depth. Only factors very close to 1 survive 30 layers.</figcaption>
</figure>

Bengio, Simard and Frasconi [2] proved something stronger than "tune better". For a recurrent system that must *robustly latch* one bit against input noise, the state derivative `∂a_t/∂a_0` necessarily goes to zero as `t` grows. A system that is stable enough to store information is also a system whose long-range gradients vanish. That is a trade-off, not a bug: either the system is noise-robust or it is efficiently trainable by gradient descent, but not both.

Hochreiter's analysis [1] gives the same result for deep nets in the form every later paper quotes: with a logistic sigmoid, the error flow tends to vanish as long as weights stay below 4 in absolute value, and increasing the learning rate does not help because it does not change the ratio of long-range to short-range error flow.

## 4. Vanishing gradients

The concrete numbers for a sigmoid stack, taking the *best case* derivative 0.25 at every layer:

```
depth 10:  0.25¹⁰ = 9.54e-07
depth 20:  0.25²⁰ = 9.09e-13
depth 50:  0.25⁵⁰ = 7.89e-31
```

That is the ceiling, not the average. A saturated unit has a derivative near zero, and saturation is exactly where large pre-activations push you. Glorot and Bengio [3] observed this directly in 2010: the top hidden layer of a deep sigmoid net saturates to mean activation ≈0 almost immediately, and in a five-layer net it never escaped. The lower layers then saturate one after another. Their diagnosis: the logistic sigmoid's non-zero mean is the problem, and symmetric activations (`tanh`, softsign) behave much better.

Weight matrices can in principle compensate. A layer with weights of norm greater than 1 multiplies the signal back up. But that compensation is unstable: it makes the Jacobian's singular values spread out (Section 2), and it only takes one saturated layer to destroy the balance. This is why "just scale the weights up" is not a fix.

## 5. The sigmoid saturation problem

For `σ(x) = 1/(1+e^{-x})`:

```
σ′(x) = σ(x)(1 − σ(x)) ≤ 1/4
```

The maximum is 0.25 at `x = 0`, and it decays exponentially in `|x|`: at `x = ±6`, `σ′ ≈ 0.0025`, a factor 100 smaller. A unit that has been pushed into saturation is effectively disconnected from the gradient.

There is a second, subtler effect: the sigmoid's output is always positive, so the gradient into a layer has a consistent sign and the weights must "zig-zag" to change direction. LeCun et al. [17] recommend centering inputs and using a symmetric sigmoid for this reason, and note the flat-spot problem of saturating functions.

The modern repair is not to make sigmoid work harder but to change the activation:

- **ReLU** `max(0,x)`: derivative exactly 1 for positive units, 0 for negative. No saturation on the positive side; the cost is dead units.
- **tanh**: derivative `1 − tanh² ≤ 1`, centered, saturates on both tails.
- **GELU / SiLU**: smooth, non-monotonic, the default in Transformers.
- **SELU**: the activation specifically constructed so that mean and variance converge to a fixed point `(0,1)` with the right initialization [18].

The self-normalizing argument [18] is worth knowing: with `α ≈ 1.6733` and `λ ≈ 1.0507`, the layer-to-layer variance map has an attracting fixed point at `ν = 1`, and the authors prove upper and lower bounds on the variance, i.e. "vanishing and exploding gradients are impossible" within the stated domain.

## 6. Exploding gradients

Flip the sign of the log. If the per-layer multiplier is 1.5, after 50 layers:

```
1.5⁵⁰ = 6.38e+08
2.0⁵⁰ = 1.13e+15
3.0⁵⁰ = 7.18e+23
```

A factor of 1.5 is not a pathological network; it is a slightly-too-large initialization or a few too many layers without normalization. The first sign is usually a loss spike, then `inf`, then `NaN`.

Explosion is also structural in residual networks. With `x_{l+1} = x_l + F(x_l)` and a standard initialization that makes each branch variance-preserving, the variance of `x_l` doubles every block: `Var[x_l] ≈ 2^l Var[x_0]` [13]. Skip connections fix gradient flow but create an exploding forward pass unless the residual branch is scaled down or normalized.

In Transformers the same thing shows up as growing attention logits: `q·k / √d` grows with the norms of `q` and `k`, the softmax sharpens, and gradients through the softmax become tiny or huge. Pre-LN residual streams with no normalization at the end drift the same way. There is a related degeneracy on the vanishing side: pure self-attention without skip connections or MLPs loses rank doubly exponentially with depth, converging to a rank-1 matrix [29]. Skip connections are what stop the collapse, which is the same "identity path" fix as in ResNets.

## 7. Recurrent network explosion

An RNN reuses one weight matrix at every step:

```
h_t = φ(W h_{t-1} + U x_t + b)
∂h_T/∂h_t = ∏_{k=t+1..T} D_k W
```

If `W` has an eigenvalue `λ_i`, the product along that eigendirection scales like `λ_i^{T−t}`. So the spectral radius `ρ(W)` controls the behavior for long sequences:

- `ρ < 1`: the state forgets, gradients vanish, long-range learning is impossible.
- `ρ > 1`: the state is chaotic and gradients explode.
- `ρ ≈ 1`: the useful regime, which is why echo-state initialization uses a spectral radius around 1.1 [19].

Pascanu et al. [12] give the geometric picture. When gradients explode they do it along some direction `v` with `‖∂E_t/∂θ · v‖ ≥ C α^t`, `α > 1`. The error surface then has a steep wall perpendicular to `v`, and a normal gradient step jumps across the valley and leaves the good region. Clipping the step to a small norm keeps you near the wall, where the surface is smooth in the other directions. This is why clipping is not just a numerical guard: it changes the optimization trajectory for the better.

The same paper notes the real bind: memory needs `ρ` near or above 1, but `ρ > 1` is exactly where gradients explode. That tension is what gates and unitary weights resolve.

## 8. Backpropagation through time: when recurrence meets the chain rule

BPTT is backprop on the unrolled graph. The parameters are shared across time, so the total gradient is a sum over all the time steps at which a parameter was used:

```
∂E/∂W = Σ_t δ_t a_{t-1}ᵀ          δ_t = D_t Wᵀ δ_{t+1}
```

The sum hides the problem: each term contains a product of Jacobians from `t` to `T`, so the *long-range* terms are the ones that vanish or explode, and the short-range terms dominate the sum. Learning a dependency 50 steps back means making a `W^50`-scale product visible against terms that are `O(1)`.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A recurrent network unrolled over four time steps. The same weight matrix W is used at every step. Backward arrows between hidden states each carry the factor D times W, so the gradient from the last state to the first is the product of four such factors.">
<defs><marker id="t186b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">One weight matrix, unrolled over time</text>
<rect class="bx" x="20" y="40" width="56" height="36" rx="5"/><text class="mono" x="48" y="63" text-anchor="middle">h₁</text>
<rect class="bx" x="116" y="40" width="56" height="36" rx="5"/><text class="mono" x="144" y="63" text-anchor="middle">h₂</text>
<rect class="bx" x="212" y="40" width="56" height="36" rx="5"/><text class="mono" x="240" y="63" text-anchor="middle">h₃</text>
<rect class="bx" x="308" y="40" width="56" height="36" rx="5"/><text class="mono" x="336" y="63" text-anchor="middle">h₄</text>
<rect class="bxo" x="404" y="40" width="56" height="36" rx="5"/><text class="mono" x="432" y="63" text-anchor="middle">loss</text>
<path class="ln" d="M76,58 H114" marker-end="url(#t186b)"/>
<path class="ln" d="M172,58 H210" marker-end="url(#t186b)"/>
<path class="ln" d="M268,58 H306" marker-end="url(#t186b)"/>
<path class="ln" d="M364,58 H402" marker-end="url(#t186b)"/>
<text class="s mono m" x="95" y="34" text-anchor="middle">W</text>
<text class="s mono m" x="191" y="34" text-anchor="middle">W</text>
<text class="s mono m" x="287" y="34" text-anchor="middle">W</text>
<text class="s mono m" x="383" y="34" text-anchor="middle">W</text>
<text class="s m" x="20" y="112">backward through time:</text>
<path class="la" d="M336,96 H52" marker-end="url(#t186b)"/>
<text class="s mono ac" x="194" y="90" text-anchor="middle">D₄W · D₃W · D₂W · D₁W</text>
<text class="mono" x="20" y="140">∂h₄/∂h₁ = ∏ (D_t W)</text>
<text class="s m" x="20" y="164">Same W each step → the product scales like λᵢ^(T−t) along each eigen-direction.</text>
<text class="s m" x="20" y="184">Truncated BPTT cuts the product at a fixed horizon, trading long-range signals for cost.</text>
</svg>
<figcaption>BPTT shares one `W` across time, so the gradient is a power of the same Jacobian: eigenvalues decide vanish or explode.</figcaption>
</figure>

The standard mitigations inside BPTT:

- **Truncation** (Williams & Peng [20]): backprop only `k` steps. Cheap and memory-bounded, but it "almost categorically forbids learning dependencies beyond the truncation horizon".
- **Gating**: LSTM [10] creates a constant error carousel where `f′(net) · w_self = 1`, so the error can flow back unchanged; input and output gates protect the cell. GRU [11] gets a similar path with `h_t = z ⊙ h_{t-1} + (1−z) ⊙ h̃_t`: the update gate's `z` is a direct multiplier on the previous state.
- **Recurrent normalization**: batch-normalizing the hidden-to-hidden transition stabilizes the per-step scale [21]. Notably, `γ` must be initialized small (0.1): with `γ = 1`, `tanh` pre-activations saturate and the gradient vanishes anyway. This is a nice demonstration that normalization alone is not enough; the scale of what you normalize matters.
- **Unitary recurrence**: constrain `W` to have eigenvalues of modulus exactly 1, so the product cannot vanish or explode [22]. uRNNs solved the copy task at 500 time steps where LSTM and tanh-RNN did not.

## 9. The fixes, grouped by what they repair

| Fix | Repairs | Mechanism |
|---|---|---|
| Xavier init [3] | variance drift | `Var(W) = 2/(n_in + n_out)` keeps forward and backward variance stable |
| He init [4] | variance drift with ReLU | `Var(W) = 2/n_in` compensates the ReLU's half-rectification |
| Orthogonal init [15] | ill-conditioning | all singular values 1 → dynamical isometry in linear nets |
| ReLU / GELU [4] | saturation | derivative is 1 on the active side |
| SELU [18] | variance drift | self-normalizing fixed point `(0,1)` |
| BatchNorm [5] | scale dependence | normalizes pre-activations per batch; gradient independent of weight scale |
| LayerNorm [6] / RMSNorm [7] | same, batch-free | per-example statistics; RMSNorm drops mean centering |
| GroupNorm [23] | same, small batch | group-wise statistics, batch independent |
| Residual / identity paths [8, 9] | gradient path length | `∂E/∂x_l = ∂E/∂x_L (1 + ∂ΣF/∂x_l)`; the `1` is a direct path |
| ReZero [24] | residual explosion | `α` initialized to 0 → identity at init, dynamical isometry trivially |
| LSTM / GRU [10, 11] | recurrent decay | gated constant-error path |
| Gradient clipping [12] | explosion | bound the step norm, stay near the wall |
| AGC [14] | clipping threshold tuning | clip by `‖G_i‖/‖W_i‖`, scale-free |
| Warmup [25] | early instability | ramp the learning rate while the network is far from its final scale |
| Fixup [13] | residual variance growth | scale branch weights by `L^(−1/(2m−2))`, zero-init the branch output |
| μP [26] | width-dependent blowup | maximal-update parametrization keeps feature updates `O(1)` as width grows |

### 9.1 Initialization

Xavier/Glorot [3] chose `W ~ U[−√(6/(n_j+n_{j+1})), √(6/(n_j+n_{j+1}))]` so that variance is preserved in both directions. He et al. [4] redid the derivation for ReLU, where `E[x²] = ½ Var[y]`, giving `Var(W) = 2/n_l`. Both are "keep the per-layer multiplier at 1 on average". Orthogonal initialization goes further and keeps the whole singular value spectrum at 1 [15].

The modern variants attack depth differently. Fixup [13] notes that residual branches make the variance grow like `2^l` and rescales branch weights by `L^(−1/(2m−2))`; it trains 10,000-layer ResNets without normalization. μP [26] changes the parametrization, not just the init, so that learning rates and feature updates stay width-independent.

### 9.2 Activation

Choose an activation whose derivative does not collapse: ReLU (derivative 1 on the active side), GELU/SiLU (smooth, Transformer default), SELU (self-normalizing). The catch with ReLU is that a negative unit has derivative 0 forever ("dead ReLU"); leaky variants and a well-scaled init reduce that.

### 9.3 Normalization

Normalization removes the *scale* of the weights from the gradient. BatchNorm [5] normalizes each feature over the batch, then re-scales with learned `γ, β`. Its original paper reports the same accuracy with **14× fewer training steps**, and it lets sigmoid networks train where they previously could not. LayerNorm [6] normalizes over features per example, which works for RNNs and batch size 1; RMSNorm [7] drops mean-centering and reports 7%–64% speedups at comparable quality; GroupNorm [23] normalizes over channel groups and is batch-size independent (10.6% lower error than BN at batch size 2 on ResNet-50).

A subtle point worth keeping: normalization does not literally eliminate internal covariate shift, and later work (Santurkar et al., "How Does Batch Normalization Help Optimization?", 2018) argues the real benefit is a smoother loss landscape and better-conditioned gradients. Either way, it flattens the product.

### 9.4 Residual connections

The identity path is a sum, not a product:

```
x_L = x_l + Σ_{i=l..L−1} F(x_i)
∂E/∂x_l = ∂E/∂x_L (1 + ∂/∂x_l Σ F(x_i))
```

The `1` term carries the gradient straight back to any layer without passing through weight layers [9]. This is why pre-activation ResNets train at 1000+ layers, and why Transformers are pre-LN. ReZero [24] goes one step further and multiplies the branch by a scalar `α` initialized to 0: at initialization the network *is* the identity, so the Jacobian is exactly 1. It trains 10,000-layer fully connected nets and 120-layer Transformers.

### 9.5 Clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

Element-wise clipping and norm clipping both exist; norm clipping is standard because it preserves the direction. The threshold is a hyperparameter, usually 1.0 for language models. AGC [14] removes the tuning by clipping each unit's gradient relative to that unit's weight norm:

```
G_i ← λ · ‖W_i‖ / ‖G_i‖ · G_i     if ‖G_i‖ / ‖W_i‖ > λ
```

### 9.6 Learning-rate warmup

At the start, weights are random and the loss surface is steep. A full-size step can throw the model into a bad region. Warmup ramps the learning rate over the first few hundred or few thousand steps; Goyal et al. [25] show gradual warmup is what makes 8k-batch ImageNet training match the 256-batch baseline (23.74% vs 23.60% top-1 error).

### 9.7 Architecture and parametrization

Unitary/orthogonal recurrent weights [22], gating [10, 11], μP [26], Fixup [13], and AGC [14] are all "make the multiplier 1 by construction" rather than "hope the optimizer compensates".

## 10. Diagnosing it in practice

What to log, and what each pattern means:

```python
for name, p in model.named_parameters():
    if p.grad is not None:
        print(f"{name:40s} grad={p.grad.norm():.3e} "
              f"param={p.norm():.3e} ratio={p.grad.norm()/p.norm():.3e}")
```

- **Gradient norm decreasing monotonically backwards through layers**: vanishing. The ratio between the first and last layer is the giveaway (orders of magnitude, not a factor of 2).
- **Gradient norm growing backwards, or spikes**: exploding.
- **`‖g‖/‖W‖ × lr` much greater than ~1e-3**: step is too large relative to the weight; expect instability.
- **Fraction of steps where clipping fires near 1**: the clipping threshold is doing all the work; lower the LR or fix the source of the explosion.
- **Activation std collapsing toward 0 or blowing up layer by layer**: forward-pass version of the same diagnosis.
- **Loss plateau with healthy last-layer gradients but tiny first-layer gradients**: the classic deceptive vanishing case.

## 11. A practical recipe

```python
import torch, torch.nn as nn

def make_block(d_in, d_out):
    return nn.Sequential(
        nn.Linear(d_in, d_out),
        nn.LayerNorm(d_out),   # or RMSNorm(d_out)
        nn.GELU(),
    )

class Net(nn.Module):
    def __init__(self, d=256, depth=12):
        super().__init__()
        self.inp = nn.Linear(784, d)
        self.blocks = nn.ModuleList([make_block(d, d) for _ in range(depth)])
        self.head = nn.Linear(d, 10)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.head.weight)   # zero-init the last branch

    def forward(self, x):
        x = self.inp(x)
        for b in self.blocks:
            x = x + b(x)                  # residual path
        return self.head(x)

model = Net()
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500))  # warmup
for xb, yb in loader:
    opt.zero_grad()
    loss = torch.nn.functional.cross_entropy(model(xb), yb)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); opt.zero_grad()
```

The recipe is deliberately boring: a residual path, a normalization, a non-saturating activation, a sane init, warmup, and clipping. Each line maps to a section above.

## 12. Numbers worth remembering

| Quantity | Value | Source |
|---|---|---|
| max sigmoid derivative | 0.25 at x = 0 | calculus |
| 0.25^10 / ^20 / ^50 | 9.5e-7 / 9.1e-13 / 7.9e-31 | calculus |
| 1.5^50 | 6.4e8 | calculus |
| Xavier fan-in+fan-out variance | `2/(n_in+n_out)` | [3] |
| He init std | `√(2/n_l)` | [4] |
| BatchNorm training-step reduction | 14× | [5] |
| RMSNorm speedup | 7%–64% | [7] |
| LSTM time-lag demonstration | > 1000 steps | [10] |
| BN ResNet error at batch 2 vs 32 | 34.7% vs 23.6% | [23] |
| GroupNorm at batch 2 | 24.1% | [23] |
| Sigmoid error-flow bound | `|w| < 4` | [1, 10] |
| LSTM CEC condition | `f′(net)·w_self = 1` | [10] |
| Warmup result, 8k batch | 23.74% vs 23.60% top-1 | [25] |

## References

1. Hochreiter, S. (1991). *Untersuchungen zu dynamischen neuronalen Netzen.* Diploma thesis, TU Munich. https://gwern.net/doc/ai/nn/rnn/1991-hochreiter.pdf
2. Bengio, Y., Simard, P., Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. *IEEE TNN* 5(2):157–166. https://doi.org/10.1109/72.279181
3. Glorot, X., Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *AISTATS*, PMLR 9:249–256. https://proceedings.mlr.press/v9/glorot10a
4. He, K., Zhang, X., Ren, S., Sun, J. (2015). Delving deep into rectifiers. *ICCV 2015*:1026–1034. https://arxiv.org/abs/1502.01852
5. Ioffe, S., Szegedy, C. (2015). Batch Normalization. *ICML*, PMLR 37:448–456. https://arxiv.org/abs/1502.03167
6. Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). Layer Normalization. arXiv:1607.06450. https://arxiv.org/abs/1607.06450
7. Zhang, B., Sennrich, R. (2019). Root Mean Square Layer Normalization. *NeurIPS 32*. https://arxiv.org/abs/1910.07467
8. He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR 2016*:770–778. https://arxiv.org/abs/1512.03385
9. He, K., Zhang, X., Ren, S., Sun, J. (2016). Identity Mappings in Deep Residual Networks. *ECCV 2016*:630–645. https://arxiv.org/abs/1603.05027
10. Hochreiter, S., Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation* 9(8):1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
11. Cho, K., et al. (2014). Learning Phrase Representations using RNN Encoder–Decoder. *EMNLP 2014*. https://arxiv.org/abs/1406.1078
12. Pascanu, R., Mikolov, T., Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML*, PMLR 28(3):1310–1318. https://arxiv.org/abs/1211.5063
13. Zhang, H., Dauphin, Y., Ma, T. (2019). Fixup Initialization. *ICLR 2019*. https://arxiv.org/abs/1901.09321
14. Brock, A., De, S., Smith, S. L., Simonyan, K. (2021). High-Performance Large-Scale Image Recognition Without Normalization. *ICML*, PMLR 139:1059–1071. https://arxiv.org/abs/2102.06171
15. Saxe, A. M., McClelland, J. L., Ganguli, S. (2014). Exact solutions to the nonlinear dynamics of learning in deep linear neural networks. *ICLR 2014*. https://arxiv.org/abs/1312.6120
16. Schoenholz, S. S., Gilmer, J., Ganguli, S., Sohl-Dickstein, J. (2017). Deep Information Propagation. *ICLR 2017*. https://arxiv.org/abs/1611.01232
17. LeCun, Y., Bottou, L., Orr, G. B., Müller, K.-R. (1998). Efficient BackProp. In *Neural Networks: Tricks of the Trade*, LNCS 1524:9–50. https://doi.org/10.1007/3-540-49430-8_2
18. Klambauer, G., Unterthiner, T., Mayr, A., Hochreiter, S. (2017). Self-Normalizing Neural Networks. *NeurIPS 30*:972–981. https://arxiv.org/abs/1706.02515
19. Sutskever, I., Martens, J., Dahl, G., Hinton, G. (2013). On the importance of initialization and momentum in deep learning. *ICML*, PMLR 28(3):1139–1147. https://proceedings.mlr.press/v28/sutskever13
20. Williams, R. J., Peng, J. (1990). An efficient gradient-based algorithm for on-line training of recurrent network trajectories. *Neural Computation* 2(4):490–501. https://doi.org/10.1162/neco.1990.2.4.490
21. Cooijmans, T., Ballas, N., Laurent, C., Gülçehre, Ç., Courville, A. (2016). Recurrent Batch Normalization. *ICLR 2017*. https://arxiv.org/abs/1603.09025
22. Arjovsky, M., Shah, A., Bengio, Y. (2016). Unitary Evolution Recurrent Neural Networks. *ICML*, PMLR 48:1120–1128. https://arxiv.org/abs/1511.06464
23. Wu, Y., He, K. (2018). Group Normalization. *ECCV 2018*. https://arxiv.org/abs/1803.08494
24. Bachlechner, T., Majumder, B. P., Mao, H. H., Cottrell, G., McAuley, J. (2020). ReZero is All You Need. *UAI 2021*. https://arxiv.org/abs/2003.04887
25. Goyal, P., et al. (2017). Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour. arXiv:1706.02677. https://arxiv.org/abs/1706.02677
26. Yang, G., Hu, E. J. (2020). Feature Learning in Infinite-Width Neural Networks. *ICML 2021*. https://arxiv.org/abs/2011.14522
27. Balduzzi, D., Frean, M., Leary, L., Lewis, J. P., Ma, K. W.-D., McWilliams, B. (2017). The Shattered Gradients Problem. *ICML*, PMLR 70:342–350. https://arxiv.org/abs/1702.08591
28. Pennington, J., Schoenholz, S. S., Ganguli, S. (2017). Resurrecting the sigmoid in deep learning through dynamical isometry. *NeurIPS 30*. https://arxiv.org/abs/1711.04735
29. Dong, Y., Cordonnier, J.-B., Loukas, A. (2021). Attention is Not All You Need. *ICML*, PMLR 139. https://arxiv.org/abs/2103.03404
