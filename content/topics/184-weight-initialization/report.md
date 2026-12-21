# 184 — Weight initialization

**Part:** 05 Deep Learning
**Section:** Activations & Initialization
**Status:** done
**Started:** 2026-12-21
**Method:** primary papers → derive by hand → check against framework defaults

## What we are looking at

Weight initialization is the first variance decision in a neural network. Before a single data point arrives, the distribution chosen for `W` already decides whether activations and gradients survive depth, whether neurons stay identical forever, and how large a learning rate the first steps can tolerate. This note covers why initialization matters, the symmetry failure of all-zero init, random normal init and its scale, fan-in and fan-out, the Xavier/Glorot and He/Kaiming derivations, and the architecture-specific rules built on top of them: orthogonal init, residual scaling, Fixup, RNN gates, embeddings, biases, LSUV, and the width-aware muP view. It ends with diagnostics and PyTorch code.

The long read in this section, [Training Stability](../notes/training-stability.html), treats initialization as one of four stability pillars. This note is the full derivation behind that pillar.

## 1. Why initialization matters

A forward pass is a chain of linear maps and activations. A backward pass is the same chain transposed. If the typical scale of each layer's Jacobian is `s`, the end-to-end Jacobian has scale about `s^L` for `L` layers: below 1 it vanishes geometrically, above 1 it explodes. The whole point of a principled initializer is to put `s` at 1 at step 0.

For one layer `z = Wx` with `n_in` inputs, and zero-mean independent weights and inputs:

```text
Var(z_j) = sum_i Var(W_ji) Var(x_i) = fan_in * sigma_w^2 * Var(x)
```

Going backward, `dL/dx_i = sum_j W_ji * dL/dz_j`, so:

```text
Var(dL/dx) = fan_out * sigma_w^2 * Var(dL/dz)
```

Two requirements, one `sigma_w^2`:

```text
forward:   fan_in  * sigma_w^2 = 1
backward:  fan_out * sigma_w^2 = 1
```

When fan-in and fan-out differ, both cannot hold exactly. That tension is the whole story of Xavier.

A useful mental check: a per-layer factor of 0.9 does not look bad, but 0.9^20 = 0.12 and 0.9^50 = 0.005; 1.1^20 = 6.7 and 1.1^50 = 117. Depth converts a small multiplicative error into orders of magnitude.

Norm preservation is necessary but not sufficient. Saxe, McClelland and Ganguli (2014) showed that a scaled Gaussian init preserves the average norm while producing a highly kurtotic singular-value spectrum of the end-to-end product: most directions are attenuated to almost nothing, a few are amplified enormously. Orthogonal matrices keep every singular value at exactly 1, which they call *dynamical isometry*: not just the norm but the whole spectrum is preserved. That distinction explains why orthogonal init can give depth-independent learning times while plain variance scaling cannot.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Signal variance through ten layers for three weight scales, on a log axis. With standard deviation twice too small, variance falls by 4 times per layer down to 1e-6. With the correct scale it stays at 1. With standard deviation twice too large, it grows 4 times per layer up to 1e6.">
<text class="h" x="20" y="22">activation variance vs depth (fan_in = 256)</text>
<line class="gr" x1="60" y1="40" x2="420" y2="40"/>
<line class="gr" x1="60" y1="100" x2="420" y2="100"/>
<line class="gr" x1="60" y1="160" x2="420" y2="160"/>
<line class="gr" x1="60" y1="220" x2="420" y2="220"/>
<line class="gr" x1="60" y1="280" x2="420" y2="280"/>
<text class="s m" x="54" y="44" text-anchor="end">10⁶</text>
<text class="s m" x="54" y="104" text-anchor="end">10³</text>
<text class="s m" x="54" y="164" text-anchor="end">10⁰</text>
<text class="s m" x="54" y="224" text-anchor="end">10⁻³</text>
<text class="s m" x="54" y="284" text-anchor="end">10⁻⁶</text>
<line class="ln" x1="60" y1="280" x2="420" y2="280"/>
<line class="ln" x1="60" y1="40" x2="60" y2="280"/>
<text class="s m" x="60" y="300" text-anchor="middle">0</text>
<text class="s m" x="240" y="300" text-anchor="middle">5</text>
<text class="s m" x="420" y="300" text-anchor="middle">10</text>
<text class="s m" x="240" y="320" text-anchor="middle">layer</text>
<path class="lw" d="M60,160 L420,39.6"/>
<path class="lo" d="M60,160 L420,160"/>
<path class="la" d="M60,160 L420,280.4"/>
<text class="s wa" x="300" y="72" text-anchor="middle">2× too big: ×4 per layer</text>
<text class="s ok" x="330" y="152" text-anchor="middle">correct: ×1</text>
<text class="s ac" x="300" y="240" text-anchor="middle">2× too small: ×0.25 per layer</text>
</svg>
<figcaption>On a log axis each layer is one step: a factor of 4 per layer climbs six decades in ten layers, a factor of 0.25 falls six, and only a factor of 1 stays flat. Being a factor of 2 off in std is already 4^depth off in variance.</figcaption>
</figure>

## 2. All-zero initialization: the symmetry failure

If every weight in a layer is equal, every neuron in that layer computes the same pre-activation, applies the same activation, receives the same gradient and takes the same update. By induction they are identical forever. Zero is just the extreme case; any constant works the same way.

CS231n puts it plainly: "if every neuron in the network computes the same output, then they will also all compute the same gradients during backpropagation and undergo the exact same parameter updates. In other words, there is no source of asymmetry between neurons if their weights are initialized to be the same."

The layer has `n` parameter vectors but the effective capacity of one. Randomness is not a compromise here; it is a requirement.

Biases are a different matter. Initializing biases to zero is standard and safe, because the random weights already break symmetry between neurons. A zero bias only becomes fatal when the weights are also constant.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A weight matrix whose two rows are identical. Identical rows give identical pre-activations, identical activations, identical gradients and identical updates, so the two neurons never become different.">
<defs><marker id="wiR1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">one weight matrix, two neurons</text>
<text class="s m" x="40" y="49" text-anchor="end">n1</text>
<rect class="bxa" x="46" y="30" width="44" height="28"/><text class="mono" x="68" y="49" text-anchor="middle">0.5</text>
<rect class="bxa" x="90" y="30" width="44" height="28"/><text class="mono" x="112" y="49" text-anchor="middle">0.5</text>
<rect class="bxa" x="134" y="30" width="44" height="28"/><text class="mono" x="156" y="49" text-anchor="middle">0.5</text>
<text class="s m" x="40" y="85" text-anchor="end">n2</text>
<rect class="bxa" x="46" y="66" width="44" height="28"/><text class="mono" x="68" y="85" text-anchor="middle">0.5</text>
<rect class="bxa" x="90" y="66" width="44" height="28"/><text class="mono" x="112" y="85" text-anchor="middle">0.5</text>
<rect class="bxa" x="134" y="66" width="44" height="28"/><text class="mono" x="156" y="85" text-anchor="middle">0.5</text>
<text class="s" x="192" y="66">row 1 = row 2</text>
<path class="ln" d="M120,100 V126" marker-end="url(#wiR1a)"/>
<rect class="bx" x="80" y="128" width="320" height="32" rx="5"/>
<text class="s" x="240" y="149" text-anchor="middle">pre-activation z₁ = z₂</text>
<path class="ln" d="M240,160 V184" marker-end="url(#wiR1a)"/>
<rect class="bx" x="80" y="186" width="320" height="32" rx="5"/>
<text class="s" x="240" y="207" text-anchor="middle">activation a₁ = a₂</text>
<path class="ln" d="M240,218 V242" marker-end="url(#wiR1a)"/>
<rect class="bxw" x="80" y="244" width="320" height="32" rx="5"/>
<text class="s" x="240" y="265" text-anchor="middle">gradient δ₁ = δ₂ → update Δw₁ = Δw₂</text>
<text class="s wa" x="240" y="294" text-anchor="middle">identical at step 0, identical at every step</text>
</svg>
<figcaption>Equal rows stay equal: the same forward value gives the same gradient, and the same gradient gives the same update. The two neurons are one neuron with extra memory.</figcaption>
</figure>

## 3. Random normal initialization and its scale

The first fix is `W ~ N(0, 0.01²)`. It breaks symmetry, and for shallow networks it works. For deep ones it is still wrong, only more quietly: each layer multiplies the signal by `fan_in * 1e-4`. With 256 inputs that is 0.0256 per layer, so after ten layers the variance is about 1e-16. With tanh the activations collapse toward zero; with sigmoid they drift toward the saturated low end. In the backward pass the same factor applies to gradients, so early layers stop learning while the last layers look healthy.

Going the other way, `W ~ N(0, 1)` gives `Var(z) = fan_in` per layer: the pre-activations grow by the width each layer, tanh and sigmoid saturate immediately, and their derivatives go to zero. The layer "works" but passes no gradient.

The resolution is that the right standard deviation is not a fixed number; it depends on fan-in: `sigma_w = 1/sqrt(fan_in)` (LeCun's classic recommendation, and the `1/sqrt(n)` rule in the CS231n notes). That is the linear/identity case. ReLU needs one more factor of sqrt(2), which is He init.

Fixed constants like 0.02 survive in transformers not because the theory says 0.02, but because pre-LN normalizes the input of every sublayer and residuals carry the signal around the sublayer. At width 768, `n * 0.02² = 0.31`; at width 8192 it is 3.3. Normalization and residuals hide the width dependence at init, though not during training. That is the gap muP addresses.

## 4. Fan-in and fan-out

For a linear weight `W` of shape `(out_features, in_features)`:

```text
fan_in  = in_features    # how many inputs feed one output  -> forward scale
fan_out = out_features   # how many outputs one input feeds -> backward scale
```

For a convolution of shape `(out_channels, in_channels, kH, kW)`, PyTorch's `_calculate_fan_in_and_fan_out` multiplies by the receptive field:

```text
fan_in  = in_channels  * kH * kW
fan_out = out_channels * kH * kW
```

Fan-in governs the forward pass ("how much do I add up to make one output?"); fan-out governs the backward pass ("into how many places does one input's gradient scatter?"). Xavier uses both; He uses fan-in and notes that fan-out would work too.

PyTorch gotcha: `nn.Linear` and `nn.Conv2d` do **not** default to He. They call `kaiming_uniform_(w, a=sqrt(5))`, which simplifies to `U(-1/sqrt(fan_in), 1/sqrt(fan_in))` and therefore `Var = 1/(3*fan_in)` (PyTorch issue #57109). That is the old Torch7 heuristic: one third of the variance a linear layer wants, one sixth of what ReLU wants. `nn.init` also assumes the weight is used as `x @ W.T`, as in `nn.Linear`; if you compute `x @ W`, pass `W.T`.

One more default worth knowing: `nn.Embedding` initializes from `N(0, 1)`, not from a small normal. Most transformer code overwrites it with 0.02.

## 5. Xavier / Glorot initialization (2010)

Glorot and Bengio asked why deep nets of their era trained so poorly from random init. Two observations: sigmoid has a non-zero mean, which drives the top hidden layer into saturation; tanh is symmetric but with the standard `U(-1/sqrt(n), 1/sqrt(n))` init showed saturation starting from layer 1 and propagating upward.

Their derivation assumes a linear regime at init, `f'(0) = 1`, zero-mean independent weights, and equal input variance. Then:

```text
Var(z^i)   = Var(x) * prod_{i' < i} n_{i'} * Var(W^{i'})
Var(dL/ds^i) = Var(dL/ds^d) * prod_{i' >= i} n_{i'+1} * Var(W^{i'})
```

Requiring both to stay constant across layers gives:

```text
forward:  n_i     * Var(W) = 1
backward: n_{i+1} * Var(W) = 1
```

They average the two fan counts as a compromise:

```text
Var(W) = 2 / (fan_in + fan_out)
```

The variance-matched uniform draw is:

```text
W ~ U(-sqrt(6/(fan_in + fan_out)), +sqrt(6/(fan_in + fan_out)))
```

because `U(-a, a)` has variance `a²/3`. The normal form is `N(0, 2/(fan_in + fan_out))`. PyTorch's `xavier_uniform_` and `xavier_normal_` implement exactly these, with an optional `gain`.

The assumptions are the limits. Xavier is derived for activations that are linear near zero and symmetric around it: tanh, softsign, sigmoid (though the paper itself argues sigmoid is a poor choice with random init). ReLU violates both assumptions, which is why Xavier + ReLU still decays by about half per layer.

## 6. He / Kaiming initialization (2015)

He, Zhang, Ren and Sun addressed rectifiers directly. For ReLU, `x = max(0, z)`. If `z` is symmetric around zero, then:

```text
E[x^2] = 1/2 * Var(z)
```

So the forward recursion for a layer with `n` inputs is:

```text
Var(y_l) = n * Var(w) * E[x^2] = 1/2 * n * Var(w) * Var(y_{l-1})
```

To keep the signal constant:

```text
1/2 * n * Var(w) = 1   ->   Var(w) = 2 / n = 2/fan_in
```

The backward case gives the same with `n_hat = fan_out`. He et al. point out that either condition alone is enough: if backward is exactly preserved, the forward product is `prod n_l/n_hat_l = c_2/d_L`, which is not exponentially small in normal designs, and vice versa. In practice `fan_in` is the default. For PReLU with negative slope `a`, the factor becomes `1/2 * (1 + a²)`.

The uniform version is `U(-sqrt(6/fan_in), +sqrt(6/fan_in))`; the normal version is `N(0, 2/fan_in)`.

GELU and SiLU are not exactly ReLU, but they are close enough in the low-variance regime that He init is the standard practical choice; PyTorch's `kaiming_normal_` with `nonlinearity='relu'` uses gain `sqrt(2)`, and with `nonlinearity='leaky_relu'` (the default, `a=0`) it is the same number.

The limits: the derivation assumes independence, zero mean, and a plain stack. Residual accumulation, normalization, correlated inputs, and width-dependent training dynamics all break those assumptions, which is what the next section is about.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Top left: a weight matrix with a fan-in arrow across a row and a fan-out arrow down a column. Top right: a symmetric distribution before ReLU and only its positive half after, so the mean square is halved. Bottom: Xavier takes variance 2 over fan_in plus fan_out as a compromise; He takes 2 over fan_in because ReLU needs the extra factor 2.">
<defs><marker id="wiR3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">fan-in, fan-out, and the ReLU half</text>
<rect class="bx" x="30" y="52" width="28" height="22"/><rect class="bx" x="58" y="52" width="28" height="22"/><rect class="bx" x="86" y="52" width="28" height="22"/><rect class="bx" x="114" y="52" width="28" height="22"/>
<rect class="bx" x="30" y="74" width="28" height="22"/><rect class="bx" x="58" y="74" width="28" height="22"/><rect class="bx" x="86" y="74" width="28" height="22"/><rect class="bx" x="114" y="74" width="28" height="22"/>
<rect class="bx" x="30" y="96" width="28" height="22"/><rect class="bx" x="58" y="96" width="28" height="22"/><rect class="bx" x="86" y="96" width="28" height="22"/><rect class="bx" x="114" y="96" width="28" height="22"/>
<path class="la" d="M30,44 H142" marker-end="url(#wiR3a)"/>
<text class="s ac" x="86" y="36" text-anchor="middle">fan_in = 4</text>
<path class="la" d="M152,52 V118" marker-end="url(#wiR3a)"/>
<text class="s ac" x="160" y="82">fan_out = 3</text>
<text class="s m" x="30" y="140">W: (out, in)</text>
<text class="s m" x="20" y="160">forward needs 1/fan_in, backward needs 1/fan_out</text>
<text class="h" x="280" y="36">ReLU keeps half</text>
<line class="gr" x1="280" y1="100" x2="460" y2="100"/>
<rect class="bxa" x="292" y="88" width="10" height="12"/><rect class="bxa" x="306" y="74" width="10" height="26"/><rect class="bxa" x="320" y="58" width="10" height="42"/><rect class="bxa" x="334" y="50" width="10" height="50"/><rect class="bxa" x="348" y="58" width="10" height="42"/><rect class="bxa" x="362" y="74" width="10" height="26"/><rect class="bxa" x="376" y="88" width="10" height="12"/>
<text class="s m" x="370" y="116" text-anchor="middle">before</text>
<line class="gr" x1="280" y1="180" x2="460" y2="180"/>
<rect class="bx" x="334" y="130" width="10" height="50"/><rect class="bx" x="348" y="138" width="10" height="42"/><rect class="bx" x="362" y="154" width="10" height="26"/><rect class="bx" x="376" y="168" width="10" height="12"/>
<text class="s wa" x="322" y="160" text-anchor="middle">→ 0</text>
<text class="s m" x="370" y="196" text-anchor="middle">after: E[x²] = ½ Var(z)</text>
<rect class="bx" x="20" y="220" width="210" height="80" rx="5"/>
<text class="s" x="125" y="242" text-anchor="middle">Xavier · tanh, sigmoid</text>
<text class="s mono ac" x="125" y="262" text-anchor="middle">σ² = 2/(fan_in + fan_out)</text>
<text class="s m" x="125" y="282" text-anchor="middle">compromise between the two</text>
<rect class="bxo" x="250" y="220" width="210" height="80" rx="5"/>
<text class="s" x="355" y="242" text-anchor="middle">He · ReLU</text>
<text class="s mono ok" x="355" y="262" text-anchor="middle">σ² = 2/fan_in</text>
<text class="s m" x="355" y="282" text-anchor="middle">the 2 cancels the zeroed half</text>
<text class="s m" x="240" y="326" text-anchor="middle">PyTorch gains: relu = √2, tanh = 5/3</text>
</svg>
<figcaption>Fan-in sets the forward scale and fan-out the backward scale, so Xavier splits the difference. ReLU throws away half the distribution, so He doubles the variance and keeps only fan-in.</figcaption>
</figure>

## 7. Architecture-specific guidelines

The general rule is: match the init to the activation's second moment, then correct for whatever the architecture does to the signal.

| activation | init | why |
|---|---|---|
| ReLU, LeakyReLU, GELU, SiLU | He, `Var = 2/fan_in` | rectifier keeps half the distribution |
| tanh, sigmoid, softsign | Xavier, `Var = 2/(fan_in+fan_out)` | near-linear and symmetric at init |
| identity / linear | LeCun, `Var = 1/fan_in` | no activation loss |
| SELU | LeCun normal, `Var = 1/fan_in` | self-normalizing fixed point |

| rule | variance | normal std | uniform bound | PyTorch call |
|---|---|---|---|---|
| LeCun | `1/fan_in` | `sqrt(1/fan_in)` | `sqrt(3/fan_in)` | `kaiming_normal_(nonlinearity='linear')` |
| Xavier | `2/(fan_in+fan_out)` | `sqrt(2/(fan_in+fan_out))` | `sqrt(6/(fan_in+fan_out))` | `xavier_normal_` / `xavier_uniform_` |
| He | `2/fan_in` | `sqrt(2/fan_in)` | `sqrt(6/fan_in)` | `kaiming_normal_(nonlinearity='relu')` |

### 7.1 Residual networks

A residual stream is additive: after `L` blocks it holds the input plus `2L` branch outputs (attention and MLP). If each branch output has variance `v`, the stream variance grows as `Var(h_0) + 2Lv`. Three common fixes:

- **Scale the branch output** by `1/sqrt(2L)` at init (GPT-2 does this for the residual projections; nanoGPT uses `std = 0.02/sqrt(2*n_layer)`).
- **Start the branch at zero**: initialize a learnable branch scalar to 0 (SkipInit, ReZero) or the last BN's `gamma` to 0 (common ResNet practice; Fixup rule 1). Each block begins as the identity, so the deep network starts shallow and grows.
- **Fixup**: rescale residual branches by `L^(-1/(2m-2))` for `m` layers per branch, zero-init the last layer, and add per-branch multipliers and biases. Fixup trains 10,000-layer ResNets without normalization.

De and Smith showed the same effect is already present in a batch-normalized ResNet: BN downscales each residual branch by about `sqrt(depth)` at init, which is why normalized residual blocks behave like the identity early on.

### 7.2 Transformers

GPT-2's recipe is the canonical one: `N(0, 0.02²)` for every linear layer and embedding, residual output projections scaled by `1/sqrt(2N)`, biases zero, LayerNorm `gamma=1, beta=0`. Pre-LN transformers are relatively insensitive to the exact width scaling because each sublayer reads a normalized input; post-LN ones are not, and need warmup as well.

Embeddings deserve their own line. `nn.Embedding` defaults to `N(0,1)`, which is far too large for a transformer input; GPT-style code overwrites it with 0.02. Tied input/output embeddings share one scale, so some models scale the logits instead.

Finally, width-aware parametrization (muP, Tensor Programs V) changes the rule: hidden weights keep `1/fan_in` variance, output weights get `1/fan_in²`, and learning rates are scaled per layer. This is what makes hyperparameters transfer from a small proxy model to a wide one. Standard parametrization `2/fan_in` is not width-independent in the same sense.

### 7.3 Recurrent networks

The recurrent Jacobian is raised to the sequence length, so the spectral radius matters more than the per-layer variance. Orthogonal recurrent matrices keep every singular value at 1 (Saxe et al.), and Pascanu, Mikolov and Bengio fixed the spectral radius at 0.95 for tanh RNNs to sit just inside the stable regime. Le, Jaitly and Hinton initialized the recurrent matrix to the identity for ReLU RNNs so the state is copied forward by default.

Gated networks have their own bias conventions: the LSTM forget gate is often initialized to 1 (Jozefowicz, Zaremba and Sutskever found this closed much of the gap between LSTM and GRU; the forget gate itself goes back to Gers, Schmidhuber and Cummins).

### 7.4 Biases

Zero is the default and is fine because weights carry the asymmetry. Exceptions worth knowing:

- LSTM forget-gate bias = 1, so the cell remembers by default.
- Final-layer bias = the log prior, or `log(p/(1-p))` for an imbalanced classifier, so the model starts at the base rate instead of 0.5.
- Small positive bias (0.01) before ReLU is a folk remedy to keep units alive at step 0; CS231n notes the evidence is mixed and zero is more common.

### 7.5 Data-driven init: LSUV

Mishkin and Matas start from an orthogonal init, run one mini-batch forward, and for each layer divide the weights by the square root of the output variance until it is 1 (tolerance 0.01–0.1, typically 1–5 iterations). It works with any activation, pooling, or normalization layer because it measures instead of deriving. They describe it as "orthonormal initialization combined with batch normalization performed only on the first mini-batch." The cost is one forward pass; the benefit is that odd architectures need no new formula.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A decision tree: start from the activation (ReLU-like goes to He, tanh or sigmoid to Xavier, linear to LeCun, SELU to LeCun normal), then adjust for the architecture: scale residual branches, use orthogonal recurrent matrices, keep biases at zero except the LSTM forget gate at one.">
<defs><marker id="wiR4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">picking an init</text>
<rect class="bxa" x="170" y="36" width="140" height="32" rx="5"/>
<text class="s" x="240" y="57" text-anchor="middle">activation?</text>
<path class="ln" d="M240,68 V84" marker-end="url(#wiR4a)"/>
<path class="ln" d="M75,92 H405"/>
<path class="ln" d="M75,92 V104" marker-end="url(#wiR4a)"/>
<path class="ln" d="M185,92 V104" marker-end="url(#wiR4a)"/>
<path class="ln" d="M295,92 V104" marker-end="url(#wiR4a)"/>
<path class="ln" d="M405,92 V104" marker-end="url(#wiR4a)"/>
<rect class="bx" x="20" y="106" width="110" height="56" rx="5"/>
<text class="s" x="75" y="128" text-anchor="middle">ReLU-like</text>
<text class="s mono ok" x="75" y="148" text-anchor="middle">var 2/fan_in</text>
<rect class="bx" x="130" y="106" width="110" height="56" rx="5"/>
<text class="s" x="185" y="128" text-anchor="middle">tanh, sigmoid</text>
<text class="s mono ac" x="185" y="148" text-anchor="middle">var 2/(in+out)</text>
<rect class="bx" x="240" y="106" width="110" height="56" rx="5"/>
<text class="s" x="295" y="128" text-anchor="middle">linear</text>
<text class="s mono" x="295" y="148" text-anchor="middle">var 1/fan_in</text>
<rect class="bx" x="350" y="106" width="110" height="56" rx="5"/>
<text class="s" x="405" y="128" text-anchor="middle">SELU</text>
<text class="s mono" x="405" y="148" text-anchor="middle">var 1/fan_in</text>
<text class="s m" x="240" y="192" text-anchor="middle">then adjust for the architecture</text>
<rect class="bx" x="20" y="206" width="140" height="72" rx="5"/>
<text class="s" x="90" y="228" text-anchor="middle">residual branch</text>
<text class="s mono" x="90" y="248" text-anchor="middle">scale 1/√(2N)</text>
<text class="s m" x="90" y="266" text-anchor="middle">or start at 0</text>
<rect class="bx" x="170" y="206" width="140" height="72" rx="5"/>
<text class="s" x="240" y="228" text-anchor="middle">recurrent matrix</text>
<text class="s mono" x="240" y="248" text-anchor="middle">orthogonal</text>
<text class="s m" x="240" y="266" text-anchor="middle">spectral radius ≈ 1</text>
<rect class="bx" x="320" y="206" width="140" height="72" rx="5"/>
<text class="s" x="390" y="228" text-anchor="middle">bias</text>
<text class="s mono" x="390" y="248" text-anchor="middle">0</text>
<text class="s m" x="390" y="266" text-anchor="middle">forget gate 1</text>
<text class="s m" x="240" y="306" text-anchor="middle">these are starting points; diagnostics beat rules</text>
</svg>
<figcaption>First match the activation, then correct for what the architecture does to the signal. The tree is a summary of the papers in this note, not a substitute for checking the actual variance.</figcaption>
</figure>

## 8. Diagnostics

Initialization bugs are cheap to catch before training:

- **Loss at init.** For a balanced `C`-class softmax classifier, the first loss should be about `ln C`: 2.303 for 10 classes, 4.605 for 100. Much higher means over-confident logits (weights too large); much lower means leaked labels or a wrong loss.
- **Activation statistics per layer.** Forward one batch and record mean, std, fraction exactly zero, and fraction saturated. Std collapsing toward zero by layer 10 means init too small; std growing or tanh saturating at ±1 means too large. With ReLU, about half the entries should be zero; a layer at 90% zero is dying.
- **Gradient norms per layer.** After one backward pass, compare norms across layers. A max/min ratio above 100× is a gradient-flow problem (the long read's rule of thumb). Vanishing shows as early layers at 1e-9 while late layers are 1e-2; exploding shows as the reverse plus a loss spike.
- **Update-to-weight ratio.** `lr * ||grad|| / ||weight||` around 1e-3 is a healthy order of magnitude. Far above it means the first step will erase the init; far below means nothing moves.
- **Overfit one batch.** If a small batch cannot reach near-zero loss, the problem is not the data pipeline but the model or the init.
- **Check fan-in when shapes change.** Conv and transposed-conv layers, flattened features, and `x @ W` versus `x @ W.T` all change what fan-in means. A wrong fan-in silently gives the wrong scale.

## 9. PyTorch in practice

Defaults first:

```python
import torch.nn as nn

l = nn.Linear(256, 128)      # kaiming_uniform_(a=sqrt(5)) -> U(±1/16), Var = 1/(3*256)
e = nn.Embedding(1000, 64)    # normal_(0, 1)  <- usually overwritten
n = nn.LayerNorm(64)         # weight = 1, bias = 0
r = nn.LSTM(32, 64)          # U(±1/sqrt(64)) on every weight, bias included
```

Explicit init:

```python
import torch.nn as nn

def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)

model.apply(init_weights)

# alternatives, by activation
# nn.init.xavier_normal_(w)                      # tanh / sigmoid
# nn.init.kaiming_normal_(w, nonlinearity="linear")  # SELU / LeCun
# nn.init.orthogonal_(w, gain=nn.init.calculate_gain("relu"))  # RNN
```

Bias of 1 for an LSTM forget gate:

```python
for name, p in lstm.named_parameters():
    if "bias" in name:
        nn.init.zeros_(p)
        n = p.shape[0] // 4          # PyTorch orders gates i, f, g, o
        p[n:2 * n].fill_(1.0)        # forget gate
```

## Recall

1. Why does all-zero initialization fail even though zero is the "neutral" value?
2. Fan-in and fan-out both want `sigma_w² · n = 1`. Which one does Xavier use, and why?
3. Derive `Var(W) = 2/fan_in` for ReLU in one line.
4. Why is `nn.Linear`'s default init smaller than both Xavier and He?
5. Why does orthogonal init help very deep networks when variance scaling alone does not?
6. How do you spot a bad init before training?

<details><summary>Answers</summary>

1. All neurons in a layer start identical, so they get identical gradients and identical updates. The symmetry never breaks; the layer acts like a single neuron no matter how wide it is.
2. Neither exactly: Xavier takes `2/(fan_in + fan_out)`, the compromise that satisfies the forward requirement when widths are equal and splits the error when they are not. Forward wants `1/fan_in`, backward wants `1/fan_out`.
3. For ReLU with a symmetric zero-mean pre-activation, `E[x²] = ½ Var(z)`. Then `Var(y_l) = n · Var(w) · ½ Var(y_{l−1})`; setting the per-layer factor to 1 gives `Var(w) = 2/n`.
4. `nn.Linear` calls `kaiming_uniform_(a=sqrt(5))`, which is algebraically `U(±1/sqrt(fan_in))`, so `Var = 1/(3·fan_in)`: the legacy Torch7 heuristic, one third of LeCun and one sixth of He.
5. Variance scaling preserves the average norm, but the singular values of a product of Gaussian matrices spread out: most directions shrink, a few blow up. Orthogonal matrices have all singular values exactly 1, so every direction survives (dynamical isometry).
6. Check the loss at init (`ln C`), per-layer activation std and zero fraction, per-layer gradient norms after one backward pass, and try to overfit a single small batch.

</details>

## Sources

1. Glorot and Bengio, *Understanding the difficulty of training deep feedforward neural networks*, AISTATS 2010. https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf
2. He, Zhang, Ren and Sun, *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*, ICCV 2015. https://arxiv.org/abs/1502.01852
3. LeCun, Bottou, Orr and Müller, *Efficient BackProp*, 1998. https://doi.org/10.1007/3-540-49430-8_2
4. Saxe, McClelland and Ganguli, *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks*, ICLR 2014. https://arxiv.org/abs/1312.6120
5. Mishkin and Matas, *All you need is a good init*, ICLR 2016. https://arxiv.org/abs/1511.06422
6. Zhang, Dauphin and Ma, *Fixup Initialization: Residual Learning Without Normalization*, ICLR 2019. https://arxiv.org/abs/1901.09321
7. He, Zhang, Ren and Sun, *Identity Mappings in Deep Residual Networks*, ECCV 2016. https://arxiv.org/abs/1603.05027
8. De and Smith, *Batch Normalization Biases Residual Blocks Towards the Identity Function in Deep Networks*, 2020. https://arxiv.org/abs/2002.10444
9. Bachlechner, Majumder, Mao, Cottrell and McAuley, *ReZero is All You Need*, 2020. https://arxiv.org/abs/2003.04887
10. Pascanu, Mikolov and Bengio, *On the difficulty of training recurrent neural networks*, ICML 2013. https://arxiv.org/abs/1211.5063
11. Jozefowicz, Zaremba and Sutskever, *An Empirical Exploration of Recurrent Network Architectures*, ICML 2015. https://proceedings.mlr.press/v37/jozefowicz15.html
12. Gers, Schmidhuber and Cummins, *Learning to Forget: Continual Prediction with LSTM*, Neural Computation 2000. https://doi.org/10.1162/089976600300015015
13. Le, Jaitly and Hinton, *A Simple Way to Initialize Recurrent Networks of Rectified Linear Units*, 2015. https://arxiv.org/abs/1504.00941
14. Klambauer, Unterthiner, Mayr and Hochreiter, *Self-Normalizing Neural Networks*, NeurIPS 2017. https://arxiv.org/abs/1706.02515
15. Yang et al., *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer*, NeurIPS 2021. https://arxiv.org/abs/2203.03466
16. Ioffe and Szegedy, *Batch Normalization*, ICML 2015. https://arxiv.org/abs/1502.03167
17. Karpathy, *A Recipe for Training Neural Networks*, 2019. http://karpathy.github.io/2019/04/25/recipe/
18. Karpathy, nanoGPT. https://github.com/karpathy/nanoGPT/blob/master/model.py
19. Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
20. Stanford CS231n, *Neural Networks Part 2: Setting up the Data and the Loss*. https://cs231n.github.io/neural-networks-2/
21. Dive into Deep Learning, *Numerical Stability and Initialization*. https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html
22. PyTorch, `torch.nn.init` documentation. https://docs.pytorch.org/docs/stable/nn.init.html
23. PyTorch, `torch/nn/init.py` source. https://github.com/pytorch/pytorch/blob/main/torch/nn/init.py
24. PyTorch issue #57109, *nn.Linear weight initialization - uniform or kaiming_uniform?* https://github.com/pytorch/pytorch/issues/57109
25. BackpropBytes long read, *Training Stability*. content/book/ch07/04-training-stability.md
