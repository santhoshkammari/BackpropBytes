# Training Stability

*Gradient Flow · Normalization · Initialization · Residual Connections*

## Idea

Deep networks break because each gradient is a product of many per-layer factors. Keep every factor near 1 — with good init, normalization, residual connections, clipping and warmup — and training stays stable.

## Picture

```mermaid
flowchart TD
    accTitle: Training Stability
    accDescr: Flowchart: Chain rule: gradient = product of per-layer factors; Factors below 1: vanishing; Factors above 1: exploding; Symptom: early plateau, tiny early-layer norms; Symptom: ...
  A["Chain rule: gradient = product of per-layer factors"] --> B["Factors below 1: vanishing"]
  A --> C["Factors above 1: exploding"]
  B --> D["Symptom: early plateau, tiny early-layer norms"]
  C --> E["Symptom: sudden NaN or inf"]
  F["He or Xavier init"] --> G["Factors near 1: stable training"]
  H["BatchNorm, LayerNorm, RMSNorm"] --> G
  I["Residual path: gradient plus 1"] --> G
  J["Gradient clipping"] --> G
  K["Learning rate warmup"] --> G
```

Deep networks don't train by default — they vanish, explode, or stagnate. Section traces why from first principles, then builds four pillars of modern deep learning: proper initialization, normalization layers, residual connections, gradient clipping. Follows single toy network through each failure mode and fix. By end, you diagnose broken training runs from gradient norms alone.

## The Core Problem: Why Deep Networks Break

First time 40-layer network produces NaN on batch 12 — no idea which layer is responsible — gradient flow stops being someone else's problem. Here's that dive.

Culprit: chain rule. Backprop computes gradient for each weight by multiplying local gradients from every layer between loss and that weight. Weight in layer 1 of 50-layer network → gradient is product of ~50 terms. Each term includes activation derivative and weights in that layer. Terms consistently below 1 → product collapses to zero. Terms consistently above 1 → product explodes to infinity.

That's entire story. Everything else — initialization, normalization, residual connections, clipping — exists to keep per-layer multipliers near 1. Not shrinking, not growing. Stable.

Running example: 20-layer network classifying handwritten digits — small enough to watch every gradient by hand.

## Vanishing Gradients

Every layer uses sigmoid activation. Sigmoid squashes input to (0, 1), derivative is σ'(x) = σ(x) · (1 − σ(x)). Maximum derivative: **0.25** at x = 0. That's the ceiling. Once neuron saturates (output near 0 or 1), local derivative drops toward zero.

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="Top: sigmoid curve from 0 to 1. Bottom: its derivative sigma times one minus sigma, with a peak of 0.25 at x = 0 and near zero where the sigmoid saturates on both sides."><title>Top: sigmoid curve from 0 to 1. Bottom: its derivative sigma times one minus sigma, with a peak of 0.25 at x = 0 and near zero where the sigmoid saturates on both sides.</title><desc>The sigmoid slope is never above 0.25, and it is almost 0 once the neuron saturates.</desc>
<text class="h" x="10" y="22">σ(x)</text>
<line class="gr" x1="30" y1="110" x2="450" y2="110"/>
<line class="gr" x1="240" y1="114" x2="240" y2="30"/>
<path class="la" d="M30.0,109.8 L33.5,109.8 L37.0,109.8 L40.5,109.7 L44.0,109.7 L47.5,109.7 L51.0,109.6 L54.5,109.6 L58.0,109.6 L61.5,109.5 L65.0,109.5 L68.5,109.4 L72.0,109.3 L75.5,109.3 L79.0,109.2 L82.5,109.1 L86.0,109.0 L89.5,108.9 L93.0,108.8 L96.5,108.7 L100.0,108.6 L103.5,108.4 L107.0,108.2 L110.5,108.1 L114.0,107.9 L117.5,107.7 L121.0,107.4 L124.5,107.2 L128.0,106.9 L131.5,106.6 L135.0,106.2 L138.5,105.8 L142.0,105.4 L145.5,105.0 L149.0,104.5 L152.5,103.9 L156.0,103.3 L159.5,102.7 L163.0,102.0 L166.5,101.3 L170.0,100.5 L173.5,99.6 L177.0,98.7 L180.5,97.6 L184.0,96.6 L187.5,95.4 L191.0,94.2 L194.5,92.9 L198.0,91.5 L201.5,90.0 L205.0,88.5 L208.5,86.9 L212.0,85.2 L215.5,83.5 L219.0,81.7 L222.5,79.8 L226.0,77.9 L229.5,76.0 L233.0,74.0 L236.5,72.0 L240.0,70.0 L243.5,68.0 L247.0,66.0 L250.5,64.0 L254.0,62.1 L257.5,60.2 L261.0,58.3 L264.5,56.5 L268.0,54.8 L271.5,53.1 L275.0,51.5 L278.5,50.0 L282.0,48.5 L285.5,47.1 L289.0,45.8 L292.5,44.6 L296.0,43.4 L299.5,42.4 L303.0,41.3 L306.5,40.4 L310.0,39.5 L313.5,38.7 L317.0,38.0 L320.5,37.3 L324.0,36.7 L327.5,36.1 L331.0,35.5 L334.5,35.0 L338.0,34.6 L341.5,34.2 L345.0,33.8 L348.5,33.4 L352.0,33.1 L355.5,32.8 L359.0,32.6 L362.5,32.3 L366.0,32.1 L369.5,31.9 L373.0,31.8 L376.5,31.6 L380.0,31.4 L383.5,31.3 L387.0,31.2 L390.5,31.1 L394.0,31.0 L397.5,30.9 L401.0,30.8 L404.5,30.7 L408.0,30.7 L411.5,30.6 L415.0,30.5 L418.5,30.5 L422.0,30.4 L425.5,30.4 L429.0,30.4 L432.5,30.3 L436.0,30.3 L439.5,30.3 L443.0,30.2 L446.5,30.2 L450.0,30.2"/>
<text class="s m" x="232" y="34" text-anchor="end">1</text>
<text class="h" x="10" y="134">σ'(x) = σ(1 − σ)</text>
<line class="gr" x1="30" y1="220" x2="450" y2="220"/>
<line class="gr" x1="240" y1="224" x2="240" y2="140"/>
<path class="lw" d="M30.0,219.2 L33.5,219.1 L37.0,219.0 L40.5,218.9 L44.0,218.8 L47.5,218.7 L51.0,218.6 L54.5,218.4 L58.0,218.3 L61.5,218.1 L65.0,217.9 L68.5,217.7 L72.0,217.4 L75.5,217.1 L79.0,216.8 L82.5,216.5 L86.0,216.2 L89.5,215.8 L93.0,215.3 L96.5,214.9 L100.0,214.3 L103.5,213.8 L107.0,213.2 L110.5,212.5 L114.0,211.7 L117.5,210.9 L121.0,210.0 L124.5,209.0 L128.0,208.0 L131.5,206.8 L135.0,205.5 L138.5,204.2 L142.0,202.7 L145.5,201.1 L149.0,199.4 L152.5,197.6 L156.0,195.6 L159.5,193.5 L163.0,191.3 L166.5,188.9 L170.0,186.4 L173.5,183.8 L177.0,181.0 L180.5,178.2 L184.0,175.3 L187.5,172.3 L191.0,169.2 L194.5,166.1 L198.0,163.1 L201.5,160.0 L205.0,157.1 L208.5,154.2 L212.0,151.5 L215.5,149.1 L219.0,146.8 L222.5,144.8 L226.0,143.1 L229.5,141.8 L233.0,140.8 L236.5,140.2 L240.0,140.0 L243.5,140.2 L247.0,140.8 L250.5,141.8 L254.0,143.1 L257.5,144.8 L261.0,146.8 L264.5,149.1 L268.0,151.5 L271.5,154.2 L275.0,157.1 L278.5,160.0 L282.0,163.1 L285.5,166.1 L289.0,169.2 L292.5,172.3 L296.0,175.3 L299.5,178.2 L303.0,181.0 L306.5,183.8 L310.0,186.4 L313.5,188.9 L317.0,191.3 L320.5,193.5 L324.0,195.6 L327.5,197.6 L331.0,199.4 L334.5,201.1 L338.0,202.7 L341.5,204.2 L345.0,205.5 L348.5,206.8 L352.0,208.0 L355.5,209.0 L359.0,210.0 L362.5,210.9 L366.0,211.7 L369.5,212.5 L373.0,213.2 L376.5,213.8 L380.0,214.3 L383.5,214.9 L387.0,215.3 L390.5,215.8 L394.0,216.2 L397.5,216.5 L401.0,216.8 L404.5,217.1 L408.0,217.4 L411.5,217.7 L415.0,217.9 L418.5,218.1 L422.0,218.3 L425.5,218.4 L429.0,218.6 L432.5,218.7 L436.0,218.8 L439.5,218.9 L443.0,219.0 L446.5,219.1 L450.0,219.2"/>
<circle class="fw" cx="240" cy="140" r="4"/>
<text class="s wa" x="256" y="132">max 0.25 at x = 0</text>
<text class="s m" x="36" y="202">saturated</text>
<text class="s m" x="444" y="202" text-anchor="end">saturated</text>
<text class="s m" x="30" y="238" text-anchor="middle">−6</text>
<text class="s m" x="240" y="238" text-anchor="middle">0</text>
<text class="s m" x="450" y="238" text-anchor="middle">6</text>
</svg>
<figcaption>The sigmoid slope is never above 0.25, and it is almost 0 once the neuron saturates.</figcaption>
</figure>

Trace backprop: gradient for layer 1's weights multiplied by sigmoid derivative at every layer. Best case — every neuron at zero input, every derivative at maximum 0.25 — gradient shrinks by 0.25 per layer.

```python
# Best-case gradient magnitude with sigmoid across depth
for depth in [10, 20, 50]:
    grad = 0.25 ** depth
    print(f"After {depth:2d} layers: 0.25^{depth} = {grad:.2e}")

# After 10 layers: 0.25^10 = 9.54e-07
# After 20 layers: 0.25^20 = 9.09e-13
# After 50 layers: 0.25^50 = 7.89e-31
```

After 10 layers: gradient is one millionth of original. After 20: less than trillionth. After 50: about 7.9 × 10⁻³¹, effectively zero. Remember — 0.25 is *best case*. Real neurons saturate often, actual numbers worse.

First time computing 0.25²⁰ ≈ 10⁻¹² feels unreal. But that's literally what happens. Early layers receive gradients so small weights barely move from random start. Last few layers near loss train fine — healthy gradients. Result: network where top floors furnished, foundation still scaffolding. Penthouse on sand.

### How You Spot It

Symptom is deceptive. Loss plateaus early, looks like convergence. But model learned nothing useful — more like it gave up. Giveaway: check gradient norms per layer. Last layers show healthy values (10⁻² to 10⁰). First layers show 10⁻⁹ or smaller. That ratio — orders of magnitude difference between early and late layers — fingerprint of vanishing gradients.

#### ⚠️ The Deceptive Plateau

Flat loss curve doesn't always mean convergence. Training deep network with sigmoid/tanh and loss stops improving early → print gradient norms for first few layers before concluding model learned what it can. Might discover early layers never started learning.

## Exploding Gradients

Same chain rule, opposite failure. Per-layer multipliers consistently >1 → product detonates. Happens when weight matrices have large eigenvalues amplifying gradient at each layer.

```python
# Gradient amplification across layers
for factor in [1.5, 2.0, 3.0]:
    result = factor ** 50
    print(f"{factor}^50 = {result:.2e}")

# 1.5^50 = 6.38e+08
# 2.0^50 = 1.13e+15
# 3.0^50 = 7.18e+23
```

Per-layer multiplier of 1.5 — not far from 1 — means first layer's gradient is 638 million times larger than output gradient. Weight updates become enormous, weights jump to absurd values, next forward pass produces `inf` or `NaN`. Training over in one step.

<figure class="dg">
<svg viewBox="0 0 480 298" role="img" aria-label="Gradient size against depth on a log scale. Factor 0.25 per layer falls to 9.54e-07 at 10 layers, 9.09e-13 at 20 and 7.89e-31 at 50. Factor 1 stays flat. Factors 1.5, 2 and 3 grow to 6.38e+08, 1.13e+15 and 7.18e+23 at 50 layers."><title>Gradient size against depth on a log scale. Factor 0.25 per layer falls to 9.54e-07 at 10 layers, 9.09e-13 at 20 and 7.89e-31 at 50. Factor 1 stays flat. Factors 1.5, 2 and 3 grow to 6.38e+08, 1.13e+15 and 7.18e+23 at 50 layers.</title><desc>On a log scale a constant per-layer factor is a straight line: below 1 it dives, above 1 it shoots up, only 1 stays flat.</desc>
<text class="h" x="10" y="20">gradient size vs depth (log scale)</text>
<line class="gr" x1="50" y1="274" x2="360" y2="274"/>
<line class="gr" x1="50" y1="274" x2="50" y2="40"/>
<text class="s m" x="44" y="78" text-anchor="end">10²⁰</text>
<line class="gr dash" x1="50" y1="74" x2="360" y2="74"/>
<text class="s m" x="44" y="154" text-anchor="end">10⁰</text>
<line class="gr dash" x1="50" y1="150" x2="360" y2="150"/>
<text class="s m" x="44" y="230" text-anchor="end">10⁻²⁰</text>
<line class="gr dash" x1="50" y1="226" x2="360" y2="226"/>
<text class="s m" x="50" y="290" text-anchor="middle">0</text>
<text class="s m" x="112" y="290" text-anchor="middle">10</text>
<text class="s m" x="174" y="290" text-anchor="middle">20</text>
<text class="s m" x="360" y="290" text-anchor="middle">50</text>
<text class="s m" x="290" y="290" text-anchor="middle">layers</text>
<path class="lw dash" d="M50.0,150.0 L360.0,59.3"/>
<text class="s wa" x="366" y="63.347">3.0 → 7.18e+23</text>
<path class="lw dash" d="M50.0,150.0 L360.0,92.8"/>
<text class="s wa" x="366" y="96.8043">2.0 → 1.13e+15</text>
<path class="lw dash" d="M50.0,150.0 L360.0,116.5"/>
<text class="s wa" x="366" y="120.543">1.5 → 6.38e+08</text>
<path class="lo" d="M50.0,150.0 L360.0,150.0"/>
<text class="s ok" x="366" y="154">1.0 → 1</text>
<path class="lw" d="M50.0,150.0 L360.0,264.4"/>
<text class="s wa" x="366" y="268.391">0.25 → 7.89e-31</text>
<circle class="fw" cx="112" cy="172.878" r="3.5"/>
<text class="s wa" x="118" y="164.878">9.54e-07</text>
<circle class="fw" cx="174" cy="195.757" r="3.5"/>
<text class="s wa" x="180" y="187.757">9.09e-13</text>
</svg>
<figcaption>On a log scale a constant per-layer factor is a straight line: below 1 it dives, above 1 it shoots up, only 1 stays flat.</figcaption>
</figure>

Back to digit classifier. Weights initialized too large, or using RNN where same weight matrix multiplied at every time step. In RNNs this is literal matrix exponentiation — spectral radius >1 means gradients grow exponentially with sequence length. 200-token sentence = multiplying same matrix 200 times. Math is unforgiving.

### How You Spot It

Exploding gradients are much louder. Loss decreasing normally — maybe looking promising — then suddenly spikes to `NaN` or `inf`. No warning, no gradual degradation. One moment learning, next moment dead. Log weight values → see them balloon to astronomical magnitudes in batch right before crash.

#### 💡 Quick Diagnostic

Loss suddenly jumps to `NaN`? Likely exploding gradients. Loss plateaus, early layers barely update? Likely vanishing gradients. Root cause same — chain rule amplifying deviations from 1 — but they fail differently and need different fixes.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Two loss curves. Vanishing: loss drops a little then goes flat early and looks converged. Exploding: loss falls normally, then jumps straight up to NaN."><title>Two loss curves. Vanishing: loss drops a little then goes flat early and looks converged. Exploding: loss falls normally, then jumps straight up to NaN.</title><desc>Vanishing gradients look like a quiet early plateau; exploding gradients look like a sudden jump to NaN.</desc>
<text class="h" x="30" y="22">vanishing</text>
<line class="gr" x1="30" y1="170" x2="220" y2="170"/>
<line class="gr" x1="30" y1="170" x2="30" y2="36"/>
<text class="s m" x="220" y="186" text-anchor="end">steps</text>
<text class="h" x="270" y="22">exploding</text>
<line class="gr" x1="270" y1="170" x2="460" y2="170"/>
<line class="gr" x1="270" y1="170" x2="270" y2="36"/>
<text class="s m" x="460" y="186" text-anchor="end">steps</text>
<path class="lw" d="M30.0,50.0 L33.8,58.7 L37.6,65.8 L41.4,71.7 L45.2,76.4 L49.0,80.3 L52.8,83.5 L56.6,86.2 L60.4,88.3 L64.2,90.1 L68.0,91.5 L71.8,92.7 L75.6,93.6 L79.4,94.4 L83.2,95.1 L87.0,95.6 L90.8,96.0 L94.6,96.4 L98.4,96.7 L102.2,96.9 L106.0,97.1 L109.8,97.3 L113.6,97.4 L117.4,97.5 L121.2,97.6 L125.0,97.7 L128.8,97.7 L132.6,97.8 L136.4,97.8 L140.2,97.9 L144.0,97.9 L147.8,97.9 L151.6,97.9 L155.4,97.9 L159.2,97.9 L163.0,98.0 L166.8,98.0 L170.6,98.0 L174.4,98.0 L178.2,98.0 L182.0,98.0 L185.8,98.0 L189.6,98.0 L193.4,98.0 L197.2,98.0 L201.0,98.0 L204.8,98.0 L208.6,98.0 L212.4,98.0 L216.2,98.0 L220.0,98.0"/>
<text class="s m" x="110" y="84">flat: looks done</text>
<path class="lw" d="M270.0,50.0 L273.8,55.5 L277.6,60.6 L281.4,65.4 L285.2,69.7 L289.0,73.7 L292.8,77.4 L296.6,80.9 L300.4,84.0 L304.2,87.0 L308.0,89.6 L311.8,92.1 L315.6,94.4 L319.4,96.6 L323.2,98.5 L327.0,100.3 L330.8,102.0 L334.6,103.5 L338.4,104.9 L342.2,106.3 L346.0,107.5 L349.8,108.6 L353.6,109.6 L357.4,110.6 L361.2,111.4 L365.0,112.3 L368.8,113.0 L372.6,113.7 L376.4,114.3 L380.2,114.9 L384.0,115.5 L387.8,116.0 L391.6,116.4 L395.4,116.9 L399.2,117.3 L403.0,117.6 L406.8,118.0 L410.6,118.3 L414.4,118.6 L418.2,44.0"/>
<text class="s wa" x="424" y="54">NaN</text>
<text class="s wa" x="30" y="196">early plateau</text>
<text class="s m" x="30" y="212">first-layer norms ≤ 10⁻⁹</text>
<text class="s wa" x="270" y="196">sudden NaN or inf</text>
<text class="s m" x="270" y="212">weights balloon first</text>
</svg>
<figcaption>Vanishing gradients look like a quiet early plateau; exploding gradients look like a sudden jump to NaN.</figcaption>
</figure>

## Weight Initialization: The First Line of Defense

Most direct way to keep per-layer multipliers near 1: start with right weights. Wrong initialization doesn't give slow start — gives death sentence.

### The Symmetry Problem

Before scale, even more basic failure. Initialize all weights to zero → every neuron computes same weighted sum, produces same output, receives same gradient, gets same update. After one step: still identical. After million steps: still identical. Paid for 512 neurons, got computational power of one.

This is **symmetry problem**. Identical neurons have no mechanism to become different. Random initialization breaks symmetry — each neuron starts with different weights, specializes during training, learns different feature. Randomness isn't compromise. It's requirement.

### Scale Is Everything

So initialize randomly. But from what distribution? Weights from N(0, 10) — activations explode. By layer 5: float overflow. Weights from N(0, 0.001) — activations collapse to zero. By layer 5: every neuron outputs same tiny value, gradients vanish.

Trace through 20-layer network. Single neuron with n inputs: output before activation is z = w₁x₁ + w₂x₂ + ... + wₙxₙ. Weights and inputs independent with mean zero → variance of z is n · Var(w) · Var(x). Factor of n is key — output variance depends on layer width. Var(w) too large → variance grows each layer. Too small → shrinks. Need Var(w) calibrated so activation variance stays constant layer to layer. Not growing, not shrinking. Stable.

### Xavier / Glorot Initialization (2010)

Xavier Glorot and Yoshua Bengio worked out the math. Derivation assumes roughly linear activations (valid for sigmoid/tanh near zero, where properly initialized neurons start). To preserve variance in both forward and backward pass:

```text
Var(W) = 2 / (fan_in + fan_out)
```

**fan\_in** = number of inputs, **fan\_out** = number of outputs. The 2 comes from averaging forward-pass requirement (1/fan\_in) with backward-pass requirement (1/fan\_out). In practice: sample from N(0, 2/(fan\_in + fan\_out)) or equivalent uniform.

Works well for sigmoid and tanh — but has blind spot.

### He / Kaiming Initialization (2015)

ReLU breaks Xavier derivation. ReLU zeros all negative inputs, killing ~half activations per layer. That halving means Xavier's variance too small by factor of 2 — activations shrink layer by layer, signals decay significantly by layer 20.

Kaiming He's fix: double variance, use only fan\_in.

```text
Var(W) = 2 / fan_in
```

Factor of 2 compensates exactly for ReLU zeroing negative half of distribution. With He init + ReLU: activation variance stays constant across depth. 20-layer digit classifier has signal reaching input to output, gradients flowing all way back.

<figure class="dg">
<svg viewBox="0 0 480 256" role="img" aria-label="Left: pre-activations are symmetric around zero. Right: after ReLU the negative half becomes 0, so half the signal is gone. Xavier uses variance 2 over fan_in plus fan_out; He uses 2 over fan_in, which doubles it for ReLU."><title>Left: pre-activations are symmetric around zero. Right: after ReLU the negative half becomes 0, so half the signal is gone. Xavier uses variance 2 over fan_in plus fan_out; He uses 2 over fan_in, which doubles it for ReLU.</title><desc>ReLU throws away the negative half, so He init doubles the weight variance to keep the signal size.</desc>
<defs><marker id="b0704e1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">before ReLU</text>
<text class="h" x="260" y="22">after ReLU</text>
<line class="gr" x1="20" y1="130" x2="220" y2="130"/>
<line class="gr" x1="260" y1="130" x2="460" y2="130"/>
<path class="la" d="M30.0,129.1 L33.0,128.8 L36.0,128.4 L39.0,127.9 L42.0,127.3 L45.0,126.5 L48.0,125.5 L51.0,124.3 L54.0,122.9 L57.0,121.2 L60.0,119.2 L63.0,116.9 L66.0,114.2 L69.0,111.2 L72.0,107.8 L75.0,104.1 L78.0,100.1 L81.0,95.7 L84.0,91.2 L87.0,86.4 L90.0,81.6 L93.0,76.8 L96.0,72.1 L99.0,67.5 L102.0,63.4 L105.0,59.6 L108.0,56.3 L111.0,53.7 L114.0,51.8 L117.0,50.6 L120.0,50.2 L123.0,50.6 L126.0,51.8 L129.0,53.7 L132.0,56.3 L135.0,59.6 L138.0,63.4 L141.0,67.5 L144.0,72.1 L147.0,76.8 L150.0,81.6 L153.0,86.4 L156.0,91.2 L159.0,95.7 L162.0,100.1 L165.0,104.1 L168.0,107.8 L171.0,111.2 L174.0,114.2 L177.0,116.9 L180.0,119.2 L183.0,121.2 L186.0,122.9 L189.0,124.3 L192.0,125.5 L195.0,126.5 L198.0,127.3 L201.0,127.9 L204.0,128.4 L207.0,128.8 L210.0,129.1"/>
<path class="la" d="M360.0,50.2 L363.0,50.6 L366.0,51.8 L369.0,53.7 L372.0,56.3 L375.0,59.6 L378.0,63.4 L381.0,67.5 L384.0,72.1 L387.0,76.8 L390.0,81.6 L393.0,86.4 L396.0,91.2 L399.0,95.7 L402.0,100.1 L405.0,104.1 L408.0,107.8 L411.0,111.2 L414.0,114.2 L417.0,116.9 L420.0,119.2 L423.0,121.2 L426.0,122.9 L429.0,124.3 L432.0,125.5 L435.0,126.5 L438.0,127.3 L441.0,127.9 L444.0,128.4 L447.0,128.8 L450.0,129.1"/>
<rect class="bxw" x="357" y="44" width="6" height="86" rx="1"/>
<path class="la" d="M226,90 H254" marker-end="url(#b0704e1)"/>
<text class="s m" x="120" y="150" text-anchor="middle">symmetric, all kept</text>
<text class="s wa" x="360" y="150" text-anchor="middle">negatives → 0: half gone</text>
<rect class="bx" x="20" y="166" width="210" height="56" rx="5"/>
<text class="s" x="125" y="188.9" text-anchor="middle">Xavier (sigmoid/tanh)</text>
<text class="s mono" x="125" y="205.9" text-anchor="middle">2 / (fan_in + fan_out)</text>
<rect class="bxo" x="250" y="166" width="210" height="56" rx="5"/>
<text class="s" x="355" y="188.9" text-anchor="middle">He (ReLU)</text>
<text class="s mono" x="355" y="205.9" text-anchor="middle">2 / fan_in</text>
<text class="s ok" x="240" y="246" text-anchor="middle">He: ×2 makes up for the zeroed half</text>
</svg>
<figcaption>ReLU throws away the negative half, so He init doubles the weight variance to keep the signal size.</figcaption>
</figure>

#### 💡 The Decision Rule

| **Activation** | **Initialization** | **Why** |
|---|---|---|
| **ReLU / Leaky ReLU** | He (Kaiming) | Compensates for ReLU killing ~50% of inputs |
| **Sigmoid / Tanh** | Xavier (Glorot) | Assumes near-linear behavior around zero |
| **GELU / SiLU** | He works | Shaped similarly to ReLU in practice |

### In PyTorch

PyTorch's `nn.Linear` defaults to Kaiming uniform. So does `nn.Conv2d`. For most ReLU networks, defaults already correct — testament to how settled this is. When you need explicit control:

```python
import torch.nn as nn

# He / Kaiming — the default choice for ReLU networks
nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
# Xavier / Glorot — for sigmoid or tanh networks
nn.init.xavier_normal_(layer.weight)

# Apply custom init across an entire model
def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)

model.apply(init_weights)
```

Biases initialized to zero. Don't cause symmetry problem because weight matrices already different — each neuron's unique weights produce unique gradients regardless of shared bias.

## Normalization Layers: Keeping Activations in Check

Proper initialization sets good starting point, but it's one-time thing. As training progresses, activation distributions shift — nicely centered distribution in layer 7 at step 0 might be wildly different at step 10,000. Normalization layers fix this dynamically, re-centering and re-scaling activations every forward pass.

### Batch Normalization

**Batch normalization** introduced by Ioffe and Szegedy (2015), changed deep learning overnight. Mechanics are deceptively straightforward. For each feature: compute mean and variance across all examples in mini-batch, subtract mean, divide by std (plus tiny ε), then apply learned scale (γ) and shift (β).

```python
# Batch norm forward pass (simplified)
# x has shape [batch_size, features]
mean = x.mean(dim=0)                    # mean per feature across batch
var  = x.var(dim=0)                     # variance per feature across batch
x_hat = (x - mean) / (var + 1e-5).sqrt()  # normalize
out = gamma * x_hat + beta              # learned scale and shift
```

Learned γ and β are crucial. Without them, normalization forces every layer's activations to mean=0, variance=1 — stripping representational power. γ and β let network learn optimal scale/shift while normalization ensures stable baseline.

Subtlety for production: during training, batch norm uses current mini-batch statistics. During inference, uses running averages accumulated during training (exponential moving average). Model's inference behavior doesn't depend on what else is in batch — matters more than it sounds.

Original paper claimed batch norm works by reducing **internal covariate shift** — shifting of layer input distributions as earlier weights change. This explanation contested. Later research suggests real benefit: smoothing loss landscape, making optimization surface better-conditioned so gradients more predictable and larger learning rates feasible. Debate unresolved, but batch norm works. Makes training faster, allows higher learning rates, reduces sensitivity to initialization.

### Where Batch Norm Breaks Down

Batch norm has dependency that becomes liability: needs a batch. Batch size of 1 — common during inference or with huge models fitting one example per GPU — batch statistics meaningless (mean/variance of single sample tells nothing). Also struggles with variable-length sequences in NLP: tokens at position 50 might exist in only few sequences, making statistics unreliable.

This motivated different approach.

### Layer Normalization

**Layer normalization** flips the axis. Instead of statistics across batch (across examples, per feature), computes statistics across features (within single example). Each sample normalized independently — no batch dependency, no issues with batch size 1, no variable-length problems.

```python
# Layer norm forward pass (simplified)
# x has shape [batch_size, features]
mean = x.mean(dim=-1, keepdim=True)        # mean across features, per sample
var  = x.var(dim=-1, keepdim=True)         # variance across features, per sample
x_hat = (x - mean) / (var + 1e-5).sqrt()
out = gamma * x_hat + beta
```

Why every transformer uses layer norm. Language models have variable lengths, batch size often 1 during inference, training distributed across GPUs where synchronizing batch stats is expensive. Layer norm sidesteps all of this.

<figure class="dg">
<svg viewBox="0 0 480 244" role="img" aria-label="An activation matrix with rows for samples in the batch and columns for features. BatchNorm takes mean and variance down one column, across the batch, dim 0. LayerNorm takes them along one row, across features, dim -1, so it works with batch size 1."><title>An activation matrix with rows for samples in the batch and columns for features. BatchNorm takes mean and variance down one column, across the batch, dim 0. LayerNorm takes them along one row, across features, dim -1, so it works with batch size 1.</title><desc>BatchNorm averages down a column (across samples); LayerNorm averages along a row (within one sample).</desc>
<text class="h" x="30" y="22">BatchNorm</text>
<text class="h" x="270" y="22">LayerNorm</text>
<text class="s m" x="10" y="44">rows = samples in batch, columns = features</text>
<rect class="bx" x="30" y="56" width="30" height="26" rx="0"/>
<rect class="bxa" x="60" y="56" width="30" height="26" rx="0"/>
<rect class="bx" x="90" y="56" width="30" height="26" rx="0"/>
<rect class="bx" x="120" y="56" width="30" height="26" rx="0"/>
<rect class="bx" x="150" y="56" width="30" height="26" rx="0"/>
<rect class="bx" x="30" y="82" width="30" height="26" rx="0"/>
<rect class="bxa" x="60" y="82" width="30" height="26" rx="0"/>
<rect class="bx" x="90" y="82" width="30" height="26" rx="0"/>
<rect class="bx" x="120" y="82" width="30" height="26" rx="0"/>
<rect class="bx" x="150" y="82" width="30" height="26" rx="0"/>
<rect class="bx" x="30" y="108" width="30" height="26" rx="0"/>
<rect class="bxa" x="60" y="108" width="30" height="26" rx="0"/>
<rect class="bx" x="90" y="108" width="30" height="26" rx="0"/>
<rect class="bx" x="120" y="108" width="30" height="26" rx="0"/>
<rect class="bx" x="150" y="108" width="30" height="26" rx="0"/>
<rect class="bx" x="30" y="134" width="30" height="26" rx="0"/>
<rect class="bxa" x="60" y="134" width="30" height="26" rx="0"/>
<rect class="bx" x="90" y="134" width="30" height="26" rx="0"/>
<rect class="bx" x="120" y="134" width="30" height="26" rx="0"/>
<rect class="bx" x="150" y="134" width="30" height="26" rx="0"/>
<rect class="bx" x="270" y="56" width="30" height="26" rx="0"/>
<rect class="bx" x="300" y="56" width="30" height="26" rx="0"/>
<rect class="bx" x="330" y="56" width="30" height="26" rx="0"/>
<rect class="bx" x="360" y="56" width="30" height="26" rx="0"/>
<rect class="bx" x="390" y="56" width="30" height="26" rx="0"/>
<rect class="bxa" x="270" y="82" width="30" height="26" rx="0"/>
<rect class="bxa" x="300" y="82" width="30" height="26" rx="0"/>
<rect class="bxa" x="330" y="82" width="30" height="26" rx="0"/>
<rect class="bxa" x="360" y="82" width="30" height="26" rx="0"/>
<rect class="bxa" x="390" y="82" width="30" height="26" rx="0"/>
<rect class="bx" x="270" y="108" width="30" height="26" rx="0"/>
<rect class="bx" x="300" y="108" width="30" height="26" rx="0"/>
<rect class="bx" x="330" y="108" width="30" height="26" rx="0"/>
<rect class="bx" x="360" y="108" width="30" height="26" rx="0"/>
<rect class="bx" x="390" y="108" width="30" height="26" rx="0"/>
<rect class="bx" x="270" y="134" width="30" height="26" rx="0"/>
<rect class="bx" x="300" y="134" width="30" height="26" rx="0"/>
<rect class="bx" x="330" y="134" width="30" height="26" rx="0"/>
<rect class="bx" x="360" y="134" width="30" height="26" rx="0"/>
<rect class="bx" x="390" y="134" width="30" height="26" rx="0"/>
<text class="s" x="30" y="196">stats down each column</text>
<text class="s mono ac" x="30" y="214">x.mean(dim=0)</text>
<text class="s wa" x="30" y="234">needs a real batch</text>
<text class="s" x="270" y="196">stats along each row</text>
<text class="s mono ac" x="270" y="214">x.mean(dim=-1)</text>
<text class="s ok" x="270" y="234">works at batch size 1</text>
</svg>
<figcaption>BatchNorm averages down a column (across samples); LayerNorm averages along a row (within one sample).</figcaption>
</figure>

### Pre-Norm vs. Post-Norm: Where You Put It Matters

Original transformer (2017) placed layer norm after residual connection — **Post-LayerNorm**: x' = LayerNorm(x + Sublayer(x)). Unstable for very deep models. Gradients can explode because unnormalized residual flows through sublayer before being tamed.

**Pre-LayerNorm** places normalization before sublayer: x' = x + Sublayer(LayerNorm(x)). Dramatically more stable. Residual path stays clean (no normalization disrupting it), sublayer always receives well-behaved input. GPT-3, Llama, PaLM, most modern LLMs use Pre-LayerNorm.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Post-LN: x goes through the sublayer, is added to the skip, then LayerNorm. Pre-LN: x goes through LayerNorm then the sublayer, and the skip from x joins at the add with nothing on it."><title>Post-LN: x goes through the sublayer, is added to the skip, then LayerNorm. Pre-LN: x goes through LayerNorm then the sublayer, and the skip from x joins at the add with nothing on it.</title><desc>In Pre-LN the skip path from x to the output has no LayerNorm on it, which keeps deep models stable.</desc>
<defs><marker id="b0704g1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0704g2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="70" y="250" width="100" height="32" rx="5"/>
<text x="120" y="269.9" text-anchor="middle">x</text>
<rect class="bx" x="70" y="170" width="100" height="36" rx="5"/>
<text x="120" y="191.9" text-anchor="middle">Sublayer</text>
<circle class="bx" cx="120" cy="124" r="12"/>
<text x="120" y="129" text-anchor="middle">+</text>
<rect class="bxw" x="70" y="64" width="100" height="32" rx="5"/>
<text x="120" y="83.9" text-anchor="middle">LayerNorm</text>
<text x="120" y="34" text-anchor="middle">x'</text>
<path class="ln" d="M120,250 V208" marker-end="url(#b0704g1)"/>
<path class="ln" d="M120,170 V138" marker-end="url(#b0704g1)"/>
<path class="ln" d="M120,112 V98" marker-end="url(#b0704g1)"/>
<path class="ln" d="M120,64 V42" marker-end="url(#b0704g1)"/>
<path class="ln" d="M70,266 H46 V124 H106" marker-end="url(#b0704g1)"/>
<text class="h" x="120" y="304" text-anchor="middle">Post-LN (2017)</text>
<text class="s mono" x="120" y="322" text-anchor="middle">LN(x + F(x))</text>
<rect class="bx" x="310" y="250" width="100" height="32" rx="5"/>
<text x="360" y="269.9" text-anchor="middle">x</text>
<rect class="bxa" x="310" y="190" width="100" height="32" rx="5"/>
<text x="360" y="209.9" text-anchor="middle">LayerNorm</text>
<rect class="bx" x="310" y="130" width="100" height="36" rx="5"/>
<text x="360" y="151.9" text-anchor="middle">Sublayer</text>
<circle class="bx" cx="360" cy="90" r="12"/>
<text x="360" y="95" text-anchor="middle">+</text>
<text x="360" y="34" text-anchor="middle">x'</text>
<path class="ln" d="M360,250 V224" marker-end="url(#b0704g1)"/>
<path class="ln" d="M360,190 V168" marker-end="url(#b0704g1)"/>
<path class="ln" d="M360,130 V104" marker-end="url(#b0704g1)"/>
<path class="ln" d="M360,78 V42" marker-end="url(#b0704g1)"/>
<path class="lo" d="M410,266 H434 V90 H374" marker-end="url(#b0704g2)"/>
<text class="h" x="360" y="304" text-anchor="middle">Pre-LN: GPT-3, Llama</text>
<text class="s mono" x="360" y="322" text-anchor="middle">x + F(LN(x))</text>
</svg>
<figcaption>In Pre-LN the skip path from x to the output has no LayerNorm on it, which keeps deep models stable.</figcaption>
</figure>

Newer variant: **RMSNorm** drops mean subtraction, normalizes using only root mean square of activations. Computationally cheaper, empirically performs as well. Llama 2 and many recent LLMs use RMSNorm — sign that mean centering in standard layer norm may not be pulling its weight.

#### 💡 Which Normalization When

| **Architecture** | **Normalization** | **Why** |
|---|---|---|
| **CNNs** | Batch Norm | Fixed spatial dims, large batches, well-tested |
| **Transformers / LLMs** | Layer Norm (Pre-LN) or RMSNorm | Variable lengths, batch-size independent |
| **Small-batch / inference** | Layer Norm or Group Norm | Batch stats unreliable with few samples |

## Residual Connections: The Gradient Highway

Proper initialization and normalization keep signals healthy in theory, but deeper problem exists. In 2015, Kaiming He's team observed paradox: 56-layer plain CNN performed *worse* than 20-layer one — not on test set (that would be overfitting), but on *training set*. More layers made optimization harder. Called this **degradation problem**.

Think about it: 56-layer network should be at least as good as 20-layer. Worst case, extra 36 layers learn identity (pass input unchanged), get same performance. But optimizer couldn't find those identity mappings. Learning "do nothing" turns out surprisingly difficult for neural network.

Fix was elegant. Instead of learning desired output directly — y = F(x) — restructure as y = F(x) + x. Block only needs to learn **residual**: difference between desired output and input. If ideal behavior is identity, F(x) needs to be zero — pushing weights toward zero is something optimizers are good at.

### The Gradient Perspective

Gradient story is where residual connections shine. Without skip connection: gradient through block is ∂F(x)/∂x — depends entirely on F. If F poorly behaved, gradient vanishes or explodes. With skip connection: gradient becomes ∂F(x)/∂x + 1. That "+ 1" is gradient through identity path (∂x/∂x = 1), always there regardless of what F does.

```text
# Without residual: gradient depends entirely on F
# ∂y/∂x = ∂F(x)/∂x                    → can vanish

# With residual: y = F(x) + x
# ∂y/∂x = ∂F(x)/∂x + 1               → always ≥ 1
# The +1 creates a "gradient highway" — information flows back
# even if the learned block has vanishing gradients
```

Why ResNets train 152 layers (and 1000+ with proper normalization) where plain networks collapse at ~20. Skip connections create highway for gradients to flow backward without being multiplied through dozens of nonlinear transformations. Every modern deep architecture — ResNets, transformers, U-Nets — uses this.

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Residual block y = F(x) + x. The skip path carries the gradient back times 1; the path through F carries it times dF/dx, which can vanish. Together dy/dx = dF/dx + 1."><title>Residual block y = F(x) + x. The skip path carries the gradient back times 1; the path through F carries it times dF/dx, which can vanish. Together dy/dx = dF/dx + 1.</title><desc>The skip path adds a +1 to the gradient, so signal gets back even when the block F passes almost none.</desc>
<defs><marker id="b0704h1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0704h2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">y = F(x) + x</text>
<rect class="bx" x="10" y="100" width="60" height="40" rx="5"/>
<text x="40" y="123.9" text-anchor="middle">x</text>
<rect class="bxw" x="160" y="140" width="150" height="46" rx="5"/>
<text x="235" y="158.4" text-anchor="middle">F(x)</text>
<text class="s" x="235" y="175.9" text-anchor="middle">grad × ∂F/∂x</text>
<circle class="bx" cx="390" cy="120" r="14"/>
<text x="390" y="125" text-anchor="middle">+</text>
<rect class="bxo" x="424" y="100" width="46" height="40" rx="5"/>
<text x="447" y="123.9" text-anchor="middle">y</text>
<path class="ln" d="M70,120 H110 V163 H158" marker-end="url(#b0704h1)"/>
<path class="ln" d="M310,163 H390 V136" marker-end="url(#b0704h1)"/>
<path class="lo" d="M110,120 V60 H390 V104" marker-end="url(#b0704h2)"/>
<path class="ln" d="M404,120 H422" marker-end="url(#b0704h1)"/>
<text class="s ok" x="250" y="52" text-anchor="middle">skip: grad × 1</text>
<text class="s wa" x="235" y="204" text-anchor="middle">can vanish</text>
<text class="s mono" x="10" y="228">∂y/∂x = ∂F/∂x + 1</text>
<text class="s ok" x="470" y="228" text-anchor="end">the +1 is always there</text>
</svg>
<figcaption>The skip path adds a +1 to the gradient, so signal gets back even when the block F passes almost none.</figcaption>
</figure>

Back to digit classifier: with residual connections, even if sigmoid activations in middle layers have vanishing derivatives, gradient bypasses them through skip paths. Early layers receive learning signal. Network trains.

## Gradient Clipping: The Safety Net

Initialization, normalization, and residual connections are preventive. Gradient clipping is reactive — catches explosions that slip through. Think of it as circuit breaker: rather fix wiring, but want breaker in case something goes wrong.

### Norm-Based Clipping

Most common approach: compute total L2 norm of all gradients. If exceeds threshold (max\_norm), scale all gradients down proportionally so norm equals max\_norm. Gradient direction preserved — only magnitude capped.

```python
# After loss.backward(), before optimizer.step()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

max\_norm=1.0 is standard starting point for RNNs and transformers. Deep CNNs: 0.5–5.0 common. If clipping activates every step → threshold too aggressive, artificially limiting learning. If never activates → not doing anything (might be fine — safety net, not tuning knob).

### Value-Based Clipping

Alternative: clamp each individual gradient element to range, say [-1, 1]. Simpler but cruder — distorts gradient direction because different elements get clipped differently. Norm-based clipping preferred in nearly every modern setting.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Example gradient g = (4, 3) with norm 5. Norm clipping to max_norm 1 scales it to (0.8, 0.6), same direction. Value clipping to the range -1 to 1 gives (1, 1), which points in a different direction."><title>Example gradient g = (4, 3) with norm 5. Norm clipping to max_norm 1 scales it to (0.8, 0.6), same direction. Value clipping to the range -1 to 1 gives (1, 1), which points in a different direction.</title><desc>Norm clipping shrinks the whole vector and keeps its direction; value clipping cuts each part and bends it.</desc>
<defs><marker id="b0704i1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0704i2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0704i3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">norm clipping</text>
<text class="h" x="250" y="22">value clipping</text>
<line class="gr" x1="30" y1="210" x2="230" y2="210"/>
<line class="gr" x1="40" y1="220" x2="40" y2="40"/>
<path class="ln dash" d="M80,210 A40,40 0 0 0 40,170"/>
<path class="ln dash" d="M40,210 L198,91.5" marker-end="url(#b0704i1)"/>
<path class="lo" d="M40,210 L70.4,187.2" marker-end="url(#b0704i2)"/>
<text class="s" x="110" y="76">g = (4, 3)</text>
<text class="s m" x="110" y="94">|g| = 5</text>
<text class="s ok" x="100" y="206">(0.8, 0.6)</text>
<text class="s ok" x="10" y="240">max_norm 1: same direction</text>
<line class="gr" x1="270" y1="210" x2="470" y2="210"/>
<line class="gr" x1="280" y1="220" x2="280" y2="40"/>
<path class="ln dash" d="M280,170 H320 V210"/>
<path class="ln dash" d="M280,210 L438,91.5" marker-end="url(#b0704i1)"/>
<path class="lw" d="M280,210 L318.6,171.4" marker-end="url(#b0704i3)"/>
<text class="s" x="350" y="76">g = (4, 3)</text>
<text class="s wa" x="288" y="158">(1, 1)</text>
<text class="s wa" x="250" y="240">clamp to [−1, 1]: bent</text>
</svg>
<figcaption>Norm clipping shrinks the whole vector and keeps its direction; value clipping cuts each part and bends it.</figcaption>
</figure>

### Adaptive Gradient Clipping (AGC)

More recent idea from NF-Net paper (2021): instead of fixed global threshold, compare each layer's gradient norm to parameter norm. Intuition: layer with large weights tolerates larger gradient updates than one with small weights. AGC clips only when ratio exceeds factor λ (typically 0.01–0.05). Critical for training very deep normalizer-free networks without batch norm.

## Dead Neurons: The ReLU Tradeoff

ReLU solved vanishing gradients for active neurons — but introduced new failure. Neuron's input becomes permanently negative (large weight update or bad init) → ReLU outputs zero, gradient zero, neuron never recovers. Dead. In large networks, can lose 10–20% of neurons without noticing — remaining compensate. In smaller networks or with aggressive learning rates, dead neurons cripple capacity.

Detection straightforward: after forward pass, check fraction of activations exactly zero. Consistently above 50% in a layer (more than expected ~50% from ReLU's negative half) → dying neurons.

**Leaky ReLU** fixes this: outputs small slope (typically 0.01x) for negative inputs instead of zero. Neuron still has gradient when inactive, can recover. **GELU** — used in BERT and most modern transformers — takes smoother approach, gradually transitioning between linear and near-zero. Neither universally better than ReLU, but both eliminate dead neuron problem entirely.

## Putting It All Together: The Stability Diagnostic

Difference between someone who debugs broken training and someone who randomly tries hyperparameters: knowing what to measure. Function I keep in every project:

```python
def gradient_health_check(model):
    """Print per-layer gradient norms after a backward pass."""
    norms = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            norm = param.grad.norm().item()
            flag = ""
            if norm < 1e-7:
                flag = " ← vanishing!"
            elif norm > 1e3:
                flag = " ← exploding!"
            norms[name] = norm
            print(f"{name:<40s} {norm:>12.2e}{flag}")

    if norms:
        ratio = max(norms.values()) / (min(norms.values()) + 1e-12)
        print(f"\nMax/min gradient ratio: {ratio:.1f}x")
        if ratio > 100:
            print("⚠ Gradient flow problem: >100x difference across layers")
```

Ratio between largest and smallest gradient norms tells whole story. Healthy network: ratio stays within 1–2 orders of magnitude. Exceeds 100× → gradient flow problem. Fix depends on direction: vanishing → check activations, add residual connections; exploding → check initialization, add gradient clipping.

#### ⚠️ The Connection Triangle

Activation functions, weight initialization, and gradient behavior = three vertices of single triangle. Deeply coupled:

- Sigmoid + large random init = saturated neurons = vanishing gradients. Guaranteed.
- ReLU + He init = stable variance = stable gradients. Reliable.
- ReLU + large random init = exploding activations = NaN within a few batches.
- Any activation + BatchNorm + residual connections = dramatically reduced sensitivity to everything above.

When training fails, check all three vertices. Answer almost always points directly to fix.

### Learning Rate Warmup

One more piece, initially dismissed but now essential for large models: **learning rate warmup**. At training start, all weights random, gradients noisy and large. Full learning rate immediately = flooring accelerator on ice — might be fine, might spin out. Warmup ramps learning rate linearly from near-zero to target over first few hundred/thousand steps. Gives optimizer time to find reasonable loss landscape region before aggressive steps. Nearly every large transformer uses warmup. Cheap insurance against early-training instability.

### The Modern Recipe

He initialization + ReLU/GELU + normalization layers + residual connections + gradient clipping + learning rate warmup. That's the stack. Each piece addresses specific failure: initialization prevents signal collapse at step 0, normalization prevents drift during training, residual connections guarantee gradient flow at any depth, clipping catches remaining edge cases, warmup smooths critical early phase.

None of these were part of original neural network recipe. Each invented because someone's training broke, they figured out why, engineered a fix. Stack we have now = product of 30+ years of watching networks fail and asking "why."

Next time you see `NaN` in loss, or plateau that doesn't make sense — don't reach for random hyperparameter changes. Check gradient norms, look at activation–initialization–normalization triangle. You'll know exactly where to intervene.

## Recall

1. With sigmoid, what is the best-case gradient size after 20 layers, and why?
2. How do you tell vanishing gradients from exploding gradients in a training run?
3. Why does He initialization use Var(W) = 2/fan_in instead of Xavier's 2/(fan_in + fan_out)?
4. Why do transformers use layer norm (or RMSNorm) instead of batch norm?
5. Why do residual connections keep gradients alive in very deep networks?
6. What does norm-based gradient clipping do, and what max_norm is a standard start?

<details><summary>Answers</summary>

1. 0.25^20 ≈ 9.09e-13 (less than a trillionth). The sigmoid derivative is at most 0.25 (at x = 0), and backprop multiplies it once per layer.
2. Vanishing: loss plateaus early (looks like convergence); last layers show gradient norms of 10⁻² to 10⁰, first layers 10⁻⁹ or smaller. Exploding: loss suddenly jumps to NaN or inf with no warning; weights balloon just before the crash.
3. ReLU zeros about half of its inputs, so Xavier's variance is too small by a factor of 2 and signals decay with depth. Doubling the variance (and using only fan_in) compensates exactly.
4. Layer norm computes statistics within one sample, across features, so there is no batch dependency: it works with batch size 1, variable-length sequences, and distributed training without syncing batch stats.
5. With y = F(x) + x, the gradient is ∂F(x)/∂x + 1. The +1 from the identity path is always there, so gradient flows back even if the block's own gradient vanishes (a "gradient highway").
6. It computes the total L2 norm of all gradients; if it exceeds max_norm, all gradients are scaled down so the norm equals max_norm. Direction is kept, only size is capped. max_norm = 1.0 is the standard start for RNNs and transformers.

</details>

## Related on BackpropBytes

- [052 — Training loop stability (report)](../topics/052-training-loop-stability.html)
- [124 — Training loop stability](../topics/124-training-loop-stability.html)
- [109 — Broadcasting in practice: pairwise distances, batch norm](../topics/109-broadcasting-in-practice-pairwise-distances-batch-norm.html)
- [Floating point and stability](../learn/26-floating-point-and-stability.html)
- [126 — FP32 → FP16 mixed precision (2017) — loss scaling needed for FP16's narrow range](../topics/126-fp16-mixed-precision-loss-scaling.html)
