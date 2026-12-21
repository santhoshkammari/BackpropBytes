# 260 — The blocks

**Part:** 07 Computer Vision
**Section:** Image as Tensor → Convolution → Building Blocks
**Status:** done
**Started:** 2026-12-22
**Method:** read the section's long read first, then the primary papers; every number recomputed by formula and checked against the source.

## What we are looking at

A CNN is not a bag of clever layers. It is a small set of blocks repeated in a rhythm. This note covers the blocks that do the work:

- **Conv-BN-ReLU** — the atom every modern vision net is built from.
- **Architecture design** — how to stack atoms into a stem, stages and a head.
- **Pooling** and **global average pooling (GAP)** — how to throw away space, and when that is a mistake.
- **1×1 convolution** — channel mixing and the bottleneck.
- **Depthwise separable convolution** — the efficient factorization behind MobileNet.
- **Transposed convolution** — going back up in space.

The through-line: every block trades three costs against each other: **parameters**, **FLOPs** and **spatial information**. A good architect knows which one a block is spending.

## The Conv-BN-ReLU block

### The three pieces

A convolution is an affine map with weight sharing: `y = W * x + b`, where the same `K×K×C_in` kernel is applied at every spatial position. Batch normalization then normalizes each output channel over the batch and the two spatial axes, and rescales:

```text
μ_B, σ²_B = mean, var over (N, H, W) for each channel
x̂ = (x − μ_B) / sqrt(σ²_B + ε)
y = γ · x̂ + β            γ, β learned, one pair per channel
```

ReLU is `max(0, x)`. The order Conv → BN → ReLU is the standard since Ioffe and Szegedy (2015) placed BN between the linear map and the nonlinearity.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Training path: Conv, then BatchNorm using batch statistics, then ReLU. Inference path: one folded Conv whose weights are gamma over sigma times w and whose bias is beta minus gamma mu over sigma, then ReLU.">
<defs><marker id="t260a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">BatchNorm has two lives</text>
<text class="s m" x="20" y="46">train</text>
<rect class="bx" x="20" y="56" width="90" height="34" rx="5"/>
<text class="s" x="65" y="78" text-anchor="middle">Conv</text>
<path class="la" d="M110,73 H130" marker-end="url(#t260a)"/>
<rect class="bxa" x="130" y="56" width="90" height="34" rx="5"/>
<text class="s" x="175" y="78" text-anchor="middle">BatchNorm</text>
<path class="la" d="M220,73 H240" marker-end="url(#t260a)"/>
<rect class="bx" x="240" y="56" width="70" height="34" rx="5"/>
<text class="s" x="275" y="78" text-anchor="middle">ReLU</text>
<text class="s m" x="330" y="70">μ, σ from this batch</text>
<text class="s m" x="330" y="88">γ, β learned</text>
<text class="s m" x="20" y="130">inference</text>
<rect class="bxo" x="20" y="140" width="120" height="34" rx="5"/>
<text class="s" x="80" y="162" text-anchor="middle">Conv (folded)</text>
<path class="la" d="M140,157 H170" marker-end="url(#t260a)"/>
<rect class="bx" x="170" y="140" width="70" height="34" rx="5"/>
<text class="s" x="205" y="162" text-anchor="middle">ReLU</text>
<text class="mono s" x="260" y="154">w′ = γ/σ · w</text>
<text class="mono s" x="260" y="172">b′ = β − γμ/σ</text>
<text class="s m" x="20" y="210">The bias is gone: β does the shifting, so Conv uses bias=False.</text>
</svg>
<figcaption>Training normalizes with batch statistics; at inference the normalization is an affine map, so it folds into the convolution.</figcaption>
</figure>

### Why `bias=False`

The convolution adds one bias per output channel. BN then subtracts the mean of that channel. Any constant added before the mean subtraction is removed exactly, and `β` puts a shift back where it belongs. The conv bias is therefore redundant: it costs `C_out` parameters and adds a direction that the optimizer can waste time on. PyTorch's own BN documentation and the BN paper both note that the bias is dropped when BN follows. In code:

```python
nn.Conv2d(cin, cout, 3, padding=1, bias=False)  # BN follows
nn.BatchNorm2d(cout)
```

### Folding at inference

At eval time BN uses the running mean `μ` and running variance `σ²` (updated during training with a momentum). Then BN is just a per-channel scale and shift:

```text
BN(conv(x)) = γ · (W*x + b − μ) / σ + β
            = (γ/σ · W) * x + (β − γμ/σ)
```

So the conv weights are scaled and the bias is set to `β − γμ/σ`. Deployment frameworks do this (`torch.fx` folding, TensorRT, ONNX optimizers) because it removes a whole layer of memory traffic. The block you train and the block you ship are not the same graph.

### Parameter count

For `Conv2d(C_in, C_out, K)` without bias plus BN:

```text
conv: K² · C_in · C_out
BN:   2 · C_out           (γ, β; running stats are buffers, not parameters)
```

A `3×3, 64→128` conv has `9·64·128 = 73,728` weights, and its BN has `256`. The conv owns almost everything; the BN is nearly free.

### Variants that matter

- **Pre-activation ResNet** (He et al., 2016): `BN → ReLU → Conv`, repeated, with the skip added at the end. At 100+ layers this trains better than the original `Conv → BN → ReLU` order because the skip path stays clean.
- **Residual wrapper**: `y = x + F(x)`. The block learns a correction, and gradients reach early layers through the identity path. ResNet made 152 layers trainable with *lower* complexity than VGG.
- **Inverted residual** (MobileNetV2): expand → depthwise → project, with the skip between the thin ends.

## Architecture design

Architecture design is mostly bookkeeping plus a few principles that survive every fashion cycle.

### The rhythm

Every classification CNN trades **spatial resolution for channel depth**: the tensor gets shorter and wider as it gets deeper.

```text
224×224×3 → 112×112×64 → 56×56×128 → 28×28×256 → 14×14×512 → GAP → 512 → FC → 10
```

- Early layers need resolution to locate edges.
- Deep layers need channels to represent many concepts per location.
- The total "volume" often stays in the same order of magnitude, which keeps compute per stage roughly balanced.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Five bars whose widths shrink with spatial size, from 224 squared down to 14 squared, labelled with channel counts 3, 64, 128, 256, 512. A head row shows global average pooling to 512 numbers then a linear layer to 10 classes.">
<text class="h" x="20" y="22">stages trade space for channels</text>
<text class="s m" x="20" y="50">input</text>
<rect class="bxa" x="90" y="36" width="240" height="18"/>
<text class="mono s" x="340" y="50">224×224×3</text>
<text class="s m" x="20" y="86">stage 1</text>
<rect class="bxa" x="90" y="72" width="120" height="18"/>
<text class="mono s" x="340" y="86">112×112×64</text>
<text class="s m" x="20" y="122">stage 2</text>
<rect class="bxa" x="90" y="108" width="60" height="18"/>
<text class="mono s" x="340" y="122">56×56×128</text>
<text class="s m" x="20" y="158">stage 3</text>
<rect class="bxa" x="90" y="144" width="30" height="18"/>
<text class="mono s" x="340" y="158">28×28×256</text>
<text class="s m" x="20" y="194">stage 4</text>
<rect class="bxa" x="90" y="180" width="15" height="18"/>
<text class="mono s" x="340" y="194">14×14×512</text>
<text class="s m" x="20" y="246">head</text>
<rect class="bxo" x="90" y="232" width="15" height="18"/>
<path class="ln" d="M105,241 H135" marker-end="url(#t260h)"/>
<text class="mono s" x="140" y="245">(512)</text>
<path class="ln" d="M180,241 H210" marker-end="url(#t260h)"/>
<rect class="bx" x="210" y="228" width="60" height="26" rx="4"/>
<text class="s" x="240" y="245" text-anchor="middle">FC</text>
<path class="ln" d="M270,241 H300" marker-end="url(#t260h)"/>
<text class="mono s" x="305" y="245">10</text>
<defs><marker id="t260h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="282">each stage: Conv-BN-ReLU ×2, then half the space and double the channels</text>
<text class="s m" x="20" y="302">head: GAP averages each map to one number, then one small Linear</text>
<text class="s m" x="20" y="322">bar width is spatial size; it shrinks 16× from input to stage 4</text>
</svg>
<figcaption>The same picture as a shape table, but you can see the funnel: space collapses, channels grow, and GAP flattens what is left.</figcaption>
</figure>

### Rules that earn their keep

1. **Stem cheaply.** One or two convs at high resolution with few channels, then downsample early (`7×7 s2` + max pool in ResNet, `3×3 s2` in modern nets). High-resolution work is expensive in memory, not parameters.
2. **Repeat at constant shape.** Within a stage, keep `H×W×C` fixed; change shape only at stage boundaries. This makes blocks composable and shape bugs obvious.
3. **Downsample with stride-2 conv or pooling.** Stride-2 conv has learnable weights; pooling is free. Both are legitimate (see Pooling).
4. **Double channels when you halve space.** Keeps representational capacity per unit of compute roughly constant.
5. **Add residuals once the net is deep.** `y = x + F(x)` costs nothing at inference and makes optimization easier.
6. **End with GAP + a small FC.** Do not spend a 100M-parameter FC on 7×7 features.
7. **Check the receptive field against the object size.** If the task's objects are 200 px wide and the effective receptive field is 50, no amount of data fixes it.
8. **Every block must pay rent.** Depth, width, and resolution all cost latency; add one only for a measured reason.

### Where parameters and memory actually go

Parameters live in the **deep, wide, low-resolution** layers; activation memory lives in the **early, high-resolution** layers. A `256→256 3×3` conv has 590k weights. One `224×224×64` activation tensor at batch 32 is `32·224·224·64·4 ≈ 411 MB` in fp32. That is why a net can be "small" (1.15M parameters) and still not fit on a phone during training.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Horizontal bars of parameters per stage: stem 1.9 thousand, 64 to 64 37 thousand, 64 to 128 74 thousand, 128 to 128 148 thousand, 128 to 256 stride 2 295 thousand, 256 to 256 590 thousand. The last stage is about half the model.">
<text class="h" x="20" y="22">parameters per block, the 1.15M example</text>
<text class="s m" x="20" y="50">stem 3→64</text>
<rect class="bxa" x="170" y="38" width="2" height="16"/>
<text class="mono s" x="460" y="50" text-anchor="end">1.9k</text>
<text class="s m" x="20" y="80">64→64</text>
<rect class="bxa" x="170" y="68" width="16" height="16"/>
<text class="mono s" x="460" y="80" text-anchor="end">37k</text>
<text class="s m" x="20" y="110">64→128</text>
<rect class="bxa" x="170" y="98" width="33" height="16"/>
<text class="mono s" x="460" y="110" text-anchor="end">74k</text>
<text class="s m" x="20" y="140">128→128</text>
<rect class="bxa" x="170" y="128" width="65" height="16"/>
<text class="mono s" x="460" y="140" text-anchor="end">148k</text>
<text class="s m" x="20" y="170">128→256 s2</text>
<rect class="bxa" x="170" y="158" width="130" height="16"/>
<text class="mono s" x="460" y="170" text-anchor="end">295k</text>
<text class="s m" x="20" y="200">256→256</text>
<rect class="bxw" x="170" y="188" width="260" height="16"/>
<text class="mono s" x="460" y="200" text-anchor="end">590k</text>
<text class="s m" x="20" y="228">the last block alone is about half of all parameters</text>
</svg>
<figcaption>Parameter count grows with the square of channel width, so the last stage dominates even though it sees the smallest feature maps.</figcaption>
</figure>

### A design checklist

- Write the shape table before the code. Every stage: input shape, block, output shape, params.
- Compute the parameter count per block (formula above) and the activation size (`N·H·W·C·4` bytes).
- Decide where the downsample happens and stick to it.
- Decide the head before training: GAP + FC for classification; keep the spatial map for detection/segmentation.
- Sanity-check with a random tensor: `model(torch.randn(2,3,224,224)).shape` must be `(2, num_classes)`.
- Count parameters: `sum(p.numel() for p in model.parameters())`.

## Pooling: throwing away the right information

Pooling slides a small window (usually `2×2`, stride 2) and replaces each window with one number. It has **zero parameters** and halves both spatial dimensions, so it cuts the downstream activation size and compute by 4×.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A 4 by 4 input grid is reduced by max pooling to 4, 5, 6, 4, by average pooling to 2.5, 2, 2.5, 3, and by a stride-2 convolution with four learned weights.">
<text class="h" x="20" y="22">one 2×2 window, three ways to shrink it</text>
<text class="s m" x="20" y="44">input 4×4</text>
<rect class="bx" x="20" y="50" width="24" height="24"/>
<rect class="bx" x="44" y="50" width="24" height="24"/>
<rect class="bx" x="68" y="50" width="24" height="24"/>
<rect class="bx" x="92" y="50" width="24" height="24"/>
<rect class="bx" x="20" y="74" width="24" height="24"/>
<rect class="bx" x="44" y="74" width="24" height="24"/>
<rect class="bx" x="68" y="74" width="24" height="24"/>
<rect class="bx" x="92" y="74" width="24" height="24"/>
<rect class="bx" x="20" y="98" width="24" height="24"/>
<rect class="bx" x="44" y="98" width="24" height="24"/>
<rect class="bx" x="68" y="98" width="24" height="24"/>
<rect class="bx" x="92" y="98" width="24" height="24"/>
<rect class="bx" x="20" y="122" width="24" height="24"/>
<rect class="bx" x="44" y="122" width="24" height="24"/>
<rect class="bx" x="68" y="122" width="24" height="24"/>
<rect class="bx" x="92" y="122" width="24" height="24"/>
<text class="mono s" x="32" y="66" text-anchor="middle">1</text>
<text class="mono s" x="56" y="66" text-anchor="middle">3</text>
<text class="mono s" x="80" y="66" text-anchor="middle">2</text>
<text class="mono s" x="104" y="66" text-anchor="middle">0</text>
<text class="mono s" x="32" y="90" text-anchor="middle">4</text>
<text class="mono s" x="56" y="90" text-anchor="middle">2</text>
<text class="mono s" x="80" y="90" text-anchor="middle">1</text>
<text class="mono s" x="104" y="90" text-anchor="middle">5</text>
<text class="mono s" x="32" y="114" text-anchor="middle">0</text>
<text class="mono s" x="56" y="114" text-anchor="middle">6</text>
<text class="mono s" x="80" y="114" text-anchor="middle">3</text>
<text class="mono s" x="104" y="114" text-anchor="middle">1</text>
<text class="mono s" x="32" y="138" text-anchor="middle">2</text>
<text class="mono s" x="56" y="138" text-anchor="middle">2</text>
<text class="mono s" x="80" y="138" text-anchor="middle">4</text>
<text class="mono s" x="104" y="138" text-anchor="middle">4</text>
<path class="la" d="M124,98 H146" marker-end="url(#t260p)"/>
<defs><marker id="t260p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ac" x="168" y="44">max</text>
<text class="s ac" x="268" y="44">avg</text>
<text class="s ac" x="380" y="44">stride-2 conv</text>
<rect class="bxa" x="168" y="54" width="28" height="28"/>
<rect class="bxa" x="212" y="54" width="28" height="28"/>
<rect class="bxa" x="168" y="86" width="28" height="28"/>
<rect class="bxa" x="212" y="86" width="28" height="28"/>
<text class="mono s" x="182" y="72" text-anchor="middle">4</text>
<text class="mono s" x="226" y="72" text-anchor="middle">5</text>
<text class="mono s" x="182" y="104" text-anchor="middle">6</text>
<text class="mono s" x="226" y="104" text-anchor="middle">4</text>
<rect class="bxa" x="268" y="54" width="28" height="28"/>
<rect class="bxa" x="312" y="54" width="28" height="28"/>
<rect class="bxa" x="268" y="86" width="28" height="28"/>
<rect class="bxa" x="312" y="86" width="28" height="28"/>
<text class="mono s" x="282" y="72" text-anchor="middle">2.5</text>
<text class="mono s" x="326" y="72" text-anchor="middle">2</text>
<text class="mono s" x="282" y="104" text-anchor="middle">2.5</text>
<text class="mono s" x="326" y="104" text-anchor="middle">3</text>
<rect class="bx" x="368" y="54" width="28" height="28"/>
<rect class="bx" x="396" y="54" width="28" height="28"/>
<rect class="bx" x="368" y="86" width="28" height="28"/>
<rect class="bx" x="396" y="86" width="28" height="28"/>
<text class="mono s" x="382" y="72" text-anchor="middle">w₁</text>
<text class="mono s" x="410" y="72" text-anchor="middle">w₂</text>
<text class="mono s" x="382" y="104" text-anchor="middle">w₃</text>
<text class="mono s" x="410" y="104" text-anchor="middle">w₄</text>
<text class="s m" x="168" y="140">0 params</text>
<text class="s m" x="268" y="140">0 params</text>
<text class="s m" x="368" y="140">4 learned weights</text>
<text class="s" x="20" y="180">max keeps the strongest response: a small shift rarely changes it.</text>
<text class="s" x="20" y="202">avg keeps the mean: smoother, less aggressive.</text>
<text class="s" x="20" y="224">stride-2 conv keeps the shape but learns how to shrink.</text>
<text class="s m" x="20" y="246">All three: H×W → H/2 × W/2, channels untouched.</text>
</svg>
<figcaption>Max asks "is the feature here at all?", average asks "how much on average?", and a strided conv learns its own answer.</figcaption>
</figure>

### What pooling throws away

It throws away **where** inside the window the response was. For classification that is exactly right: a person is a person whether they are 3 pixels left or right. Max pooling therefore adds a little **translation invariance** on top of convolution's translation equivariance. It is also why pooling hurts dense prediction: segmentation needs the location back. U-Net keeps high-resolution features through skip connections instead of relying on the pooled path, and DeepLab uses dilated convolutions to avoid pooling altogether while still widening the receptive field.

### Pooling vs strided convolution

Springenberg et al. (2014), *Striving for Simplicity*, replaced max pooling with stride-2 convolutions and found no loss in accuracy across CIFAR and ImageNet. The strided conv has learnable weights, so the network chooses how to compress; the pool is fixed and free. ResNet uses stride-2 convs at downsampling points for this reason. Modern nets mix both: a stem pool, then strided convs in the stages.

### The subtle problem: shift invariance is not free

Max pooling is only *locally* shift-invariant: shifting the input by one pixel can change which values land in which window and flip a max. Zhang (2019), *Making Convolutional Networks Shift-Invariant Again*, showed that pooling and strided conv alias high frequencies, and proposed anti-aliased "blur pooling" (low-pass filter before subsampling). If a model's accuracy swings wildly on 1-pixel shifts, this is a likely cause.

## Global average pooling: the FC layer killer

Global average pooling (GAP) is average pooling with a window equal to the whole feature map: `(N, C, H, W) → (N, C, 1, 1)`, one number per channel. In PyTorch that is `nn.AdaptiveAvgPool2d(1)`.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Two bars of classification head parameters: VGG's first fully connected layer with about 102.8 million, and a global average pooling plus linear head with about 0.51 million, about 200 times fewer.">
<text class="h" x="20" y="22">head parameters, VGG-16 vs GAP</text>
<text class="s" x="20" y="60">VGG FC1</text>
<text class="mono s m" x="20" y="78">25,088 → 4,096</text>
<rect class="bxw" x="190" y="48" width="270" height="20"/>
<text class="s" x="196" y="63">102.8 million</text>
<text class="s" x="20" y="120">GAP + FC</text>
<text class="mono s m" x="20" y="138">512 → 1,000</text>
<rect class="bxo" x="190" y="108" width="2" height="20"/>
<text class="s ok" x="200" y="123">0.51 million ≈ 200× fewer</text>
<text class="s m" x="20" y="180">GAP averages each 7×7 map to one number: zero weights.</text>
</svg>
<figcaption>The head that follows the last conv layer used to be the biggest layer in the network; GAP makes it almost free.</figcaption>
</figure>

### Why it kills the FC layer

Before GAP, VGG ended with `7×7×512 → 4096` fully connected. That is `25,088 × 4,096 + 4,096 = 102,764,544` parameters, about **74% of VGG-16's 138M**. The layer does no feature extraction; it is a giant linear map on a flattened tensor. GAP replaces it with a zero-parameter average, then a small classifier `512 × 1,000 + 1,000 = 513,000`, about 200× fewer.

Network in Network (Lin et al., 2013) introduced this head, and GoogLeNet (2014) popularized it. It is now nearly universal.

### The other two gifts

- **Input-size flexibility.** A fully connected head fixes the input resolution. GAP collapses any `H×W` to one number per channel, so the same model can run at 224, 320 or 512.
- **Regularization.** Fewer parameters in the head means less overfitting, and the per-channel average is itself a strong prior: each map votes once.

### It also localizes

Zhou et al. (2016), *Learning Deep Features for Discriminative Localization*, showed that GAP-trained classifiers are weakly supervised object localizers: the class activation map (CAM) is the weighted sum of the final feature maps, because the classifier weight for class `c` and channel `k` multiplies channel `k`'s map. GAP encourages each channel to correspond to a class-level concept. This is the ancestor of Grad-CAM.

### When not to use it

GAP destroys all spatial information. Do not put it before a detection or segmentation head that needs coordinates. Alternatives:

- **Global max pooling** when only presence matters.
- **GeM** (generalized mean pooling, Radenović et al., 2018) for retrieval, which interpolates between average and max with one learned exponent.
- **Attention pooling** when different regions matter differently.
- Keep the map and use it (U-Net decoder, FPN, CAM visualization).

## 1×1 convolutions: the surprisingly powerful pixel-wise mixer

A `1×1` convolution sees one pixel at a time, so it cannot mix space. But a pixel is a **vector across channels**. For each location it computes:

```text
y[o, i, j] = Σ_c W[o, c] · x[c, i, j] + b[o]
```

That is a fully connected layer applied independently at every spatial position: `(H, W, C_in) → (H, W, C_out)` with `C_out × C_in` weights (plus bias). It mixes channels, not neighbors.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A comparison matrix: a standard 3 by 3 convolution does spatial filtering and channel mixing with 589,824 weights; a 1 by 1 convolution only mixes channels with 65,536; a depthwise 3 by 3 only filters space with 2,304; a pointwise 1 by 1 mixes channels with 65,536; together the separable form does both with 67,840.">
<text class="h" x="20" y="22">same 256→256 job, different factorization</text>
<text class="s m" x="20" y="44">layer</text>
<text class="s m" x="200" y="44">space</text>
<text class="s m" x="270" y="44">channels</text>
<text class="s m" x="350" y="44">weights</text>
<path class="gr" d="M20,50 H470 M20,80 H470 M20,118 H470 M20,156 H470 M20,194 H470 M20,232 H470"/>
<path class="gr" d="M190,32 V232 M260,32 V232 M340,32 V232"/>
<text class="s" x="20" y="70">standard 3×3</text>
<text class="s ok" x="215" y="70" text-anchor="middle">✓</text>
<text class="s ok" x="290" y="70" text-anchor="middle">✓</text>
<rect class="bxw" x="350" y="58" width="55" height="14"/>
<text class="mono s" x="460" y="70" text-anchor="end">589,824</text>
<text class="s" x="20" y="108">1×1 conv</text>
<text class="s m" x="215" y="108" text-anchor="middle">–</text>
<text class="s ok" x="290" y="108" text-anchor="middle">✓</text>
<rect class="bxa" x="350" y="96" width="6" height="14"/>
<text class="mono s" x="460" y="108" text-anchor="end">65,536</text>
<text class="s" x="20" y="146">depthwise 3×3</text>
<text class="s ok" x="215" y="146" text-anchor="middle">✓</text>
<text class="s m" x="290" y="146" text-anchor="middle">–</text>
<rect class="bxa" x="350" y="134" width="2" height="14"/>
<text class="mono s" x="460" y="146" text-anchor="end">2,304</text>
<text class="s" x="20" y="184">pointwise 1×1</text>
<text class="s m" x="215" y="184" text-anchor="middle">–</text>
<text class="s ok" x="290" y="184" text-anchor="middle">✓</text>
<rect class="bxa" x="350" y="172" width="6" height="14"/>
<text class="mono s" x="460" y="184" text-anchor="end">65,536</text>
<text class="s" x="20" y="222">separable total</text>
<text class="s ok" x="215" y="222" text-anchor="middle">✓</text>
<text class="s ok" x="290" y="222" text-anchor="middle">✓</text>
<rect class="bxo" x="350" y="210" width="6" height="14"/>
<text class="mono s" x="460" y="222" text-anchor="end">67,840</text>
<text class="s m" x="20" y="258">8.7× fewer weights than the standard 3×3, same input and output shape.</text>
</svg>
<figcaption>Read the two middle columns: standard conv does both jobs at once, 1×1 does only channels, depthwise does only space, and their sum does both.</figcaption>
</figure>

### Why it is powerful

- **Bottlenecks.** ResNet's bottleneck is `1×1 ↓ → 3×3 → 1×1 ↑`. For 256 channels: `16,384 + 36,864 + 16,384 = 69,632` weights versus `589,824` for a single `3×3` at 256 channels, an 8.5× saving with a wider nonlinear stack.
- **Channel reduction before expensive kernels.** GoogLeNet's Inception modules put a `1×1` before every `3×3` and `5×5` branch to cut the channel count first.
- **Per-pixel MLP.** NiN's `mlpconv` is a `1×1` conv followed by ReLU, repeated: a tiny MLP at each location.
- **Projection shortcuts.** ResNet's `1×1` conv in the skip path matches channel counts for the addition.
- **The pointwise half of depthwise separable conv.**
- **Channel attention.** Squeeze-and-Excitation can be written as `1×1` convs on the pooled vector.

The cost is `H·W·C_in·C_out` MACs, and the parameter count is `C_in·C_out`. It is the cheapest way to change channel dimension without touching space.

## Depthwise separable convolutions: the efficiency revolution

A standard convolution does two jobs at once: **spatial filtering** (within each `K×K` window) and **channel mixing** (across input channels). Depthwise separable convolution splits them:

1. **Depthwise convolution**: one `K×K` filter per input channel, `groups=C_in`. No channel mixing. Cost `K²·C_in` weights.
2. **Pointwise convolution**: a `1×1` conv that mixes the `C_in` filtered channels into `C_out` outputs. Cost `C_in·C_out` weights.

Total `K²·C_in + C_in·C_out` versus `K²·C_in·C_out`. The ratio is:

```text
(K²·C_in + C_in·C_out) / (K²·C_in·C_out) = 1/C_out + 1/K²
```

For `K=3`, `C_out=256`: `1/256 + 1/9 ≈ 0.115`, about **8.7× fewer** weights and MACs. For large `C_out`, the ratio approaches `1/9`.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Top: a standard convolution connects every input channel to every output channel. Bottom: a depthwise convolution filters each channel separately, then a 1 by 1 pointwise convolution mixes them.">
<text class="h" x="20" y="22">split the two jobs</text>
<text class="s" x="20" y="52">standard</text>
<rect class="bx" x="90" y="40" width="12" height="44"/>
<rect class="bx" x="104" y="40" width="12" height="44"/>
<rect class="bx" x="118" y="40" width="12" height="44"/>
<path class="la" d="M134,62 H158" marker-end="url(#t260d)"/>
<defs><marker id="t260d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="160" y="44" width="70" height="36" rx="4"/>
<text class="s" x="195" y="66" text-anchor="middle">3×3</text>
<path class="la" d="M230,62 H254" marker-end="url(#t260d)"/>
<rect class="bxo" x="256" y="40" width="12" height="44"/>
<rect class="bxo" x="270" y="40" width="12" height="44"/>
<rect class="bxo" x="284" y="40" width="12" height="44"/>
<text class="s" x="320" y="58">every input channel</text>
<text class="s" x="320" y="76">touches every output</text>
<text class="mono s m" x="320" y="94">K²·Cin·Cout</text>
<text class="s" x="20" y="152">separable</text>
<rect class="bx" x="90" y="140" width="12" height="44"/>
<rect class="bx" x="104" y="140" width="12" height="44"/>
<rect class="bx" x="118" y="140" width="12" height="44"/>
<path class="la" d="M134,162 H158" marker-end="url(#t260d)"/>
<rect class="bxa" x="160" y="144" width="70" height="36" rx="4"/>
<text class="s" x="195" y="166" text-anchor="middle">3×3 each</text>
<path class="la" d="M230,162 H254" marker-end="url(#t260d)"/>
<rect class="bxo" x="256" y="140" width="12" height="44"/>
<rect class="bxo" x="270" y="140" width="12" height="44"/>
<rect class="bxo" x="284" y="140" width="12" height="44"/>
<path class="la" d="M296,162 H320" marker-end="url(#t260d)"/>
<rect class="bxa" x="322" y="144" width="50" height="36" rx="4"/>
<text class="s" x="347" y="166" text-anchor="middle">1×1</text>
<path class="la" d="M372,162 H396" marker-end="url(#t260d)"/>
<rect class="bxo" x="398" y="140" width="12" height="44"/>
<rect class="bxo" x="412" y="140" width="12" height="44"/>
<rect class="bxo" x="426" y="140" width="12" height="44"/>
<text class="mono s m" x="160" y="210">K²·Cin + Cin·Cout</text>
<text class="s" x="20" y="238">256→256, K=3: 2,304 + 65,536 = 67,840 vs 589,824.</text>
</svg>
<figcaption>The depthwise step never mixes channels; the pointwise step never looks at neighbors. Together they cover the same input-output connections as a standard conv, with far fewer weights.</figcaption>
</figure>

### The model lineage

- **MobileNetV1** (Howard et al., 2017) built an entire ImageNet architecture on depthwise separable convs, with two width/resolution multipliers. The paper reports 8–9× less computation than standard convolution.
- **Xception** (Chollet, 2016) interpreted Inception as an intermediate between standard and depthwise separable conv, then replaced the modules with separable ones.
- **MobileNetV2** (Sandler et al., 2018) added **inverted residuals** (expand `1×1` → depthwise → project `1×1`) and **linear bottlenecks** (no ReLU on the narrow output). The expansion is typically 6×.
- **EfficientNet** (Tan & Le, 2019) scaled depth, width and resolution together, with the separable conv as the core block.

### The catch: FLOPs are not latency

Depthwise layers have very low arithmetic intensity: few FLOPs per byte loaded. On real hardware they are often memory-bound, so an 8.7× FLOP reduction does not become an 8.7× speedup. ShuffleNetV2 (Ma et al., 2018) makes this point explicitly and recommends balancing channels and avoiding excessive depthwise use. Always measure latency on the target device, not just parameter counts.

## Transposed convolutions: going back up

Downsampling is fine for classification. Segmentation, autoencoders, GANs and super-resolution need to go from a small feature map back to a bigger one.

**Transposed convolution** (`nn.ConvTranspose2d`, also called fractionally strided convolution, and misleadingly "deconvolution") is the gradient of a convolution with respect to its input. It is not the inverse of a convolution: it reverses the *shape*, not the values. One way to see it: insert zeros between input elements (stride-1 spacing), pad, and run a normal convolution over that sparse map.

```text
out = (in − 1) · stride − 2 · padding + kernel_size + output_padding
```

For `in=14, s=2, p=1, k=4`: `13·2 − 2 + 4 = 28`. It doubles the map.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Top: four inputs with stride 2 and kernel 3 overlap unevenly, giving output contribution counts 1,1,2,1,2,1,2,1,1. Bottom: kernel 4 gives counts 1,1,2,2,2,2,2,2,1,1, flat in the middle.">
<text class="h" x="20" y="22">why transposed conv makes checkerboards</text>
<text class="s m" x="200" y="49">stride 2, kernel 3</text>
<rect class="bxa" x="20" y="36" width="16" height="16"/>
<text class="mono s" x="28" y="49" text-anchor="middle">x0</text>
<rect class="bxa" x="60" y="36" width="16" height="16"/>
<text class="mono s" x="68" y="49" text-anchor="middle">x1</text>
<rect class="bxa" x="100" y="36" width="16" height="16"/>
<text class="mono s" x="108" y="49" text-anchor="middle">x2</text>
<rect class="bxa" x="140" y="36" width="16" height="16"/>
<text class="mono s" x="148" y="49" text-anchor="middle">x3</text>
<path class="la" d="M20,60 V66 H60 V60"/>
<path class="la" d="M60,60 V66 H100 V60"/>
<path class="la" d="M100,60 V66 H140 V60"/>
<path class="la" d="M140,60 V66 H180 V60"/>
<rect class="bx" x="20" y="74" width="20" height="22"/>
<text class="mono s" x="30" y="90" text-anchor="middle">1</text>
<rect class="bx" x="40" y="74" width="20" height="22"/>
<text class="mono s" x="50" y="90" text-anchor="middle">1</text>
<rect class="bxa" x="60" y="74" width="20" height="22"/>
<text class="mono s" x="70" y="90" text-anchor="middle">2</text>
<rect class="bx" x="80" y="74" width="20" height="22"/>
<text class="mono s" x="90" y="90" text-anchor="middle">1</text>
<rect class="bxa" x="100" y="74" width="20" height="22"/>
<text class="mono s" x="110" y="90" text-anchor="middle">2</text>
<rect class="bx" x="120" y="74" width="20" height="22"/>
<text class="mono s" x="130" y="90" text-anchor="middle">1</text>
<rect class="bxa" x="140" y="74" width="20" height="22"/>
<text class="mono s" x="150" y="90" text-anchor="middle">2</text>
<rect class="bx" x="160" y="74" width="20" height="22"/>
<text class="mono s" x="170" y="90" text-anchor="middle">1</text>
<rect class="bx" x="180" y="74" width="20" height="22"/>
<text class="mono s" x="190" y="90" text-anchor="middle">1</text>
<text class="s wa" x="230" y="90">alternating 1 and 2: the grid shows through</text>
<text class="s m" x="200" y="137">stride 2, kernel 4</text>
<rect class="bxa" x="20" y="124" width="16" height="16"/>
<text class="mono s" x="28" y="137" text-anchor="middle">x0</text>
<rect class="bxa" x="60" y="124" width="16" height="16"/>
<text class="mono s" x="68" y="137" text-anchor="middle">x1</text>
<rect class="bxa" x="100" y="124" width="16" height="16"/>
<text class="mono s" x="108" y="137" text-anchor="middle">x2</text>
<rect class="bxa" x="140" y="124" width="16" height="16"/>
<text class="mono s" x="148" y="137" text-anchor="middle">x3</text>
<path class="la" d="M20,148 V154 H80 V148"/>
<path class="la" d="M60,148 V154 H120 V148"/>
<path class="la" d="M100,148 V154 H160 V148"/>
<path class="la" d="M140,148 V154 H200 V148"/>
<rect class="bx" x="20" y="162" width="20" height="22"/>
<text class="mono s" x="30" y="178" text-anchor="middle">1</text>
<rect class="bx" x="40" y="162" width="20" height="22"/>
<text class="mono s" x="50" y="178" text-anchor="middle">1</text>
<rect class="bxo" x="60" y="162" width="20" height="22"/>
<text class="mono s" x="70" y="178" text-anchor="middle">2</text>
<rect class="bxo" x="80" y="162" width="20" height="22"/>
<text class="mono s" x="90" y="178" text-anchor="middle">2</text>
<rect class="bxo" x="100" y="162" width="20" height="22"/>
<text class="mono s" x="110" y="178" text-anchor="middle">2</text>
<rect class="bxo" x="120" y="162" width="20" height="22"/>
<text class="mono s" x="130" y="178" text-anchor="middle">2</text>
<rect class="bxo" x="140" y="162" width="20" height="22"/>
<text class="mono s" x="150" y="178" text-anchor="middle">2</text>
<rect class="bxo" x="160" y="162" width="20" height="22"/>
<text class="mono s" x="170" y="178" text-anchor="middle">2</text>
<rect class="bx" x="180" y="162" width="20" height="22"/>
<text class="mono s" x="190" y="178" text-anchor="middle">1</text>
<rect class="bx" x="200" y="162" width="20" height="22"/>
<text class="mono s" x="210" y="178" text-anchor="middle">1</text>
<text class="s ok" x="250" y="178">flat in the middle: no checkerboard</text>
<text class="mono s" x="20" y="226">output size = (in − 1)·s − 2p + k</text>
<text class="s" x="20" y="252">fix: upsample (bilinear or nearest) then 3×3 conv,</text>
<text class="s" x="20" y="272">or sub-pixel convolution (pixel shuffle).</text>
</svg>
<figcaption>Each input paints a window of k outputs. When k is not a multiple of the stride the windows overlap unevenly, and in 2D the unevenness is squared into a checkerboard.</figcaption>
</figure>

### Checkerboard artifacts

Odena, Dumoulin and Olah (2016), *Deconvolution and Checkerboard Artifacts*, showed the cause: when the kernel size is not divisible by the stride, some output pixels receive contributions from more input positions than others. In one dimension `k=3, s=2` gives alternating 1 and 2 contributions; in two dimensions the pattern multiplies and becomes a checkerboard. Even with `k` divisible by `s`, the network can learn artifact-producing filters, but the default is much better.

### Better ways to upsample

- **Resize + convolution**: bilinear or nearest-neighbor upsample, then a normal `3×3` conv. Odena et al. preferred nearest-neighbor + conv in their GAN experiments. It is the safest default in segmentation decoders.
- **Sub-pixel convolution / pixel shuffle** (Shi et al., 2016): compute `C·r²` channels at low resolution, then reshape `(N, C·r², H, W) → (N, C, rH, rW)`. Used in super-resolution and EfficientDet-style heads.
- **Transposed conv with `k` divisible by `s`**, if you need it (e.g. `k=4, s=2`).
- **U-Net** (Ronneberger et al., 2015): an upsampling path plus skip connections from the contracting path, so fine detail comes from the encoder instead of being hallucinated by the decoder.

## Putting it together: a block zoo

| Block | Shape inside | Params (rough) | Used in |
|---|---|---|---|
| Conv-BN-ReLU | `3×3 conv → BN → ReLU` | `K²·Cin·Cout + 2C` | everywhere |
| Basic residual | `2× Conv-BN-ReLU + skip` | `2·K²·C²` | ResNet-18/34 |
| Bottleneck | `1×1 ↓ → 3×3 → 1×1 ↑ + skip` | `≈ K²C²/8.5` | ResNet-50/101/152 |
| Depthwise separable | `3×3 depthwise → 1×1 pointwise` | `K²C + C²` | MobileNet, Xception |
| Inverted residual | `1×1 ↑ → 3×3 DW → 1×1 ↓` | `6C² + 9·6C + 6C²` | MobileNetV2 |
| Transposed conv | `ConvTranspose2d` | `K²·Cin·Cout` | U-Net, GAN, SR |

The pattern in one sentence: **mix space and channels, normalize, activate, and keep the shapes bookkeepable**.

## Gotchas

- **Forgetting `bias=False` before BN** wastes parameters and adds a redundant direction.
- **Setting BN to train when you think it is eval** changes the output: batch stats vs running stats. Call `model.eval()` for inference.
- **Batch size 1 with `BatchNorm2d` on a `1×1` map** gives zero variance; `eps` saves you from NaN but the output is meaningless.
- **Pooling too early** destroys localization for segmentation and detection. Keep a high-resolution path.
- **Using `GAP` before a dense head that needs coordinates** loses them for good.
- **Thinking `1×1` is useless** because it has no spatial extent: it is the channel mixer that makes bottlenecks and separable convs work.
- **Judging efficiency by parameters alone**: depthwise convs are memory-bound; measure latency.
- **Using `ConvTranspose2d` for every upsample** and getting checkerboards; prefer resize + conv.
- **Forgetting `output_padding`** when the output size needs to be exact (e.g. `28 → 56` with `k=3, s=2, p=1` gives 55 without it).
- **Confusing receptive field with effective receptive field**: the theoretical one is often much larger than the one that actually influences the output (Luo et al., 2016).

## Recall

1. Why does a conv that feeds BatchNorm usually set `bias=False`?
2. What does the `1/C_out + 1/K²` ratio tell you about depthwise separable convolutions?
3. Why can a CNN with GAP accept images of different sizes while the same net with an FC head cannot?
4. What is the difference between max pooling and average pooling in what they preserve?
5. Why is a transposed convolution not the inverse of a convolution?
6. When is a `1×1` convolution more useful than a `3×3`?

<details><summary>Answers</summary>

1. BN subtracts the channel mean and then adds `β`, so the conv bias is canceled exactly. It is a redundant parameter.
2. It is the cost ratio of separable to standard conv. For `K=3` and large `C_out` it approaches `1/9`, so about 9× fewer weights and MACs.
3. GAP reduces any spatial size to one number per channel, so the following FC sees a fixed `C` vector. An FC head on a flattened map expects a fixed `H·W·C` size.
4. Max keeps the strongest response (presence, local shift invariance); average keeps the mean response (overall amount, smoother gradients).
5. It is the transpose (the gradient) of the convolution's linear map: it reverses the shape, not the values. Many inputs can map to the same output, so it cannot recover the original.
6. When you need to change channel count without touching space: bottlenecks, projections, attention, and the pointwise half of separable convs.

</details>

## Sources

- Ioffe & Szegedy, *Batch Normalization*, arXiv:1502.03167
- He et al., *Deep Residual Learning for Image Recognition*, arXiv:1512.03385
- He et al., *Identity Mappings in Deep Residual Networks*, arXiv:1603.05027
- Lin et al., *Network In Network*, arXiv:1312.4400
- Szegedy et al., *Going Deeper with Convolutions*, arXiv:1409.4842
- Simonyan & Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*, arXiv:1409.1556
- Springenberg et al., *Striving for Simplicity: The All Convolutional Net*, arXiv:1412.6806
- Zeiler & Fergus, *Visualizing and Understanding Convolutional Networks*, arXiv:1311.2901
- Luo et al., *Understanding the Effective Receptive Field in Deep Convolutional Neural Networks*, arXiv:1701.04128
- Zhang, *Making Convolutional Networks Shift-Invariant Again*, arXiv:1904.11486
- Zhou et al., *Learning Deep Features for Discriminative Localization*, arXiv:1512.04150
- Radenović et al., *Fine-tuning CNN Image Retrieval with No Human Annotation*, arXiv:1711.02512
- Howard et al., *MobileNets*, arXiv:1704.04861
- Sandler et al., *MobileNetV2*, arXiv:1801.04381
- Chollet, *Xception*, arXiv:1610.02357
- Tan & Le, *EfficientNet*, arXiv:1905.11946
- Ma et al., *ShuffleNet V2*, arXiv:1807.11164
- Ronneberger et al., *U-Net*, arXiv:1505.04597
- Odena et al., *Deconvolution and Checkerboard Artifacts*, Distill, 2016, https://distill.pub/2016/deconv-checkerboard/
- Shi et al., *Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network*, arXiv:1609.05158
- Dumoulin & Visin, *A guide to convolution arithmetic for deep learning*, arXiv:1603.07285
