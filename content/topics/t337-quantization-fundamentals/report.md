# 337 — Quantization fundamentals

**Part:** 09 Large Language Models > Efficient Models — Quantization, Pruning & Distillation > Quantization fundamentals
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read primary sources (papers, vendor docs, reference code) → report

Quantization is the practice of storing a tensor with fewer bits than the trainer used. It is the single most important lever for making a model fit and run: 16-bit weights are the default, 8-bit is nearly free in accuracy, 4-bit is where most serving lives, and below 4 bits the methods get clever. This note builds the idea from the memory problem, through the arithmetic of rounding, to how the bits interact with real hardware.

## 1. The suitcase problem

Every deployment has a fixed capacity, and everything the model needs must fit inside it:

```text
capacity  ≥  weights  +  KV cache  +  activations  +  workspace
```

The weights are the easy term to count. `bytes = parameters × bytes per parameter`:

```text
7B  model at FP16 (2 B/param) = 14 GB
7B  model at INT8 (1 B/param) =  7 GB
7B  model at INT4 (0.5 B/param) =  3.5 GB
70B model at FP16 = 140 GB
70B model at INT4 =  35 GB
```

An RTX 4090 has 24 GB, an A100 or H100 has 80 GB. So a 7B model in FP16 fits a 4090 with room to spare, while a 70B model in FP16 does not fit on any single card: it needs at least two 80 GB GPUs before you count anything else. In INT4 the same 70B model fits one 80 GB card. That is the whole pitch: the same model, a much smaller suitcase.

Weights are not the only passenger. The KV cache grows with batch × context, and for a 7B model with grouped-query attention (Mistral-7B: 32 layers, 8 KV heads, head dim 128, FP16) it costs:

```text
2 (K and V) × 32 layers × 8 heads × 128 dims × 2 bytes = 131,072 B
                                                       = 128 KiB per token
8k tokens  = 1 GiB
32k tokens = 4 GiB      ← more than the 4-bit weights
```

(Mistral-7B config: https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/main/config.json)

Training is a heavier trip than inference. Gradients are another copy of the weights, and Adam keeps a master copy plus two moment estimates, so a full fine-tune needs several times the weight memory. That is why the same quantization that saves inference memory also unlocks fine-tuning on one GPU (QLoRA: https://arxiv.org/abs/2305.14314).

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="A 24 GB card holds a 7B model in FP16 at 14 GB of weights plus 1 GB of KV cache, leaving 9 GB free, or in INT4 at 3.5 GB plus 1 GB, leaving 19.5 GB free.">
<defs><marker id="r337sa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">One 24 GB card, two ways to pack a 7B model</text>
<text class="s m" x="14" y="60">FP16</text>
<rect class="bxa" x="90" y="40" width="192" height="34"/>
<rect class="bxo" x="282" y="40" width="14" height="34"/>
<rect class="bx dash" x="296" y="40" width="124" height="34"/>
<text class="s" x="186" y="62" text-anchor="middle">weights 14</text>
<text class="s m" x="289" y="88" text-anchor="middle">KV 1</text>
<text class="s m" x="358" y="62" text-anchor="middle">free 9</text>
<text class="s m" x="14" y="120">INT4</text>
<rect class="bxa" x="90" y="100" width="48" height="34"/>
<rect class="bxo" x="138" y="100" width="14" height="34"/>
<rect class="bx dash" x="152" y="100" width="268" height="34"/>
<text class="s" x="114" y="122" text-anchor="middle">3.5</text>
<text class="s m" x="145" y="148" text-anchor="middle">KV 1</text>
<text class="s m" x="286" y="122" text-anchor="middle">free 19.5</text>
<text class="s" x="90" y="172">each track = 24 GB of VRAM</text>
<rect class="bxa" x="90" y="182" width="12" height="12"/><text class="s" x="108" y="193">weights</text>
<rect class="bxo" x="180" y="182" width="12" height="12"/><text class="s" x="198" y="193">KV cache at 8k tokens</text>
<text class="s wa" x="14" y="212">70B FP16 = 140 GB: does not fit one 80 GB card.</text>
</svg>
<figcaption>Cutting the weights from 16 to 4 bits leaves room for a long context on the same card.</figcaption>
</figure>

## 2. Quantization basics

A quantizer has two halves:

- **encode:** `q = clamp(round(x / s) + z, qmin, qmax)`
- **decode:** `x̂ = s (q − z)`

`s` is the **scale** (a float: how much one integer step is worth) and `z` is the **zero point** (which integer code represents 0). Together they define an affine map between the real line and a small set of integer codes. With `b` bits there are `2^b` codes: 256 for INT8, 16 for INT4, 4 for 2-bit.

Three things decide how much damage the map does:

1. **The number of codes.** Each extra bit halves the step, so a 4-bit grid is 16× coarser than an 8-bit grid over the same range.
2. **The range.** Values outside `[min, max]` are clipped, which is a larger error than rounding. Picking a range is a trade: a tight range clips big values, a wide range rounds everything else coarsely. Standard practice is to choose the range from calibration data, sometimes by minimizing mean-squared error rather than simply using the observed min/max (Jacob et al., 2018: https://arxiv.org/abs/1712.05877; Krishnamoorthi, 2018: https://arxiv.org/abs/1806.08342).
3. **How many values share one `s`.** This is granularity, section 5.

The error of round-to-nearest is bounded by half a step, `|x̂ − x| ≤ s/2`, plus clipping error. That bound is the entire game: everything else is choosing `s`, `z` and the group of values they apply to.

In hardware, the encoded integers are what gets stored and moved. Decoding multiplies by `s` (a cheap elementwise operation) and is either fused into the matrix-multiply kernel or done right before it. For a linear layer `y = Wx`, if both sides are quantized with zero point 0:

```text
y = W x ≈ (s_w Q_w)(s_x Q_x) = (s_w s_x)(Q_w Q_x)
```

The matrix product runs in integer arithmetic and one float multiply rescales the result. That is why symmetric quantization (z = 0) is so popular: it keeps the integer matmul clean.

## 3. What quantization actually does to a number

Take four FP16 weights from one layer and quantize them symmetrically to INT4:

```text
w (FP16):    [ 0.23,  -0.71,   0.02,   1.05 ]
max |w| = 1.05,  qmax = 7   →   s = 1.05 / 7 = 0.15

0.23  / 0.15 =  1.53  →  2
-0.71 / 0.15 = -4.73  → -5
0.02  / 0.15 =  0.13  →  0
1.05  / 0.15 =  7.00  →  7

q (INT4):    [  2,    -5,     0,      7 ]
x̂ = s·q:    [ 0.30, -0.75,  0.00,   1.05 ]
error:       [ +0.07, -0.04, -0.02,   0.00 ]
```

The largest weight is stored exactly; everything else lands on the nearest of 16 equally spaced values. Note the shape of the error: it is bounded in **absolute** terms (≤ 0.075), so it is 30% for 0.23 but only 6% for −0.71, and it is 100% for 0.02 whose true value is tiny. Small weights get relatively destroyed. That is an argument for finer granularity, not for more bits everywhere.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Four weights 0.23, -0.71, 0.02 and 1.05 on a number line snap to the nearest INT4 grid points 0.30, -0.75, 0.00 and 1.05, with the grid step 0.15.">
<defs><marker id="r337na" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">snapping to a 16-slot grid, step 0.15</text>
<text class="s m" x="14" y="52">original</text>
<circle class="fa" cx="115.8" cy="60" r="5"/><text class="s ac" x="115.8" y="46" text-anchor="middle">−0.71</text>
<circle class="fa" cx="243.5" cy="60" r="5"/><text class="s ac" x="243.5" y="46" text-anchor="middle">0.02</text>
<circle class="fa" cx="280.3" cy="60" r="5"/><text class="s ac" x="280.3" y="46" text-anchor="middle">0.23</text>
<circle class="fa" cx="423.8" cy="60" r="5"/><text class="s ac" x="423.8" y="46" text-anchor="middle">1.05</text>
<path class="ln" d="M30,100 H450"/>
<path class="ln" d="M30,94 V106"/><path class="ln" d="M56.3,94 V106"/><path class="ln" d="M82.5,94 V106"/><path class="ln" d="M108.8,94 V106"/><path class="ln" d="M135,94 V106"/><path class="ln" d="M161.3,94 V106"/><path class="ln" d="M187.5,94 V106"/><path class="ln" d="M213.8,94 V106"/><path class="ln" d="M240,94 V106"/><path class="ln" d="M266.3,94 V106"/><path class="ln" d="M292.5,94 V106"/><path class="ln" d="M318.8,94 V106"/><path class="ln" d="M345,94 V106"/><path class="ln" d="M371.3,94 V106"/><path class="ln" d="M397.5,94 V106"/><path class="ln" d="M423.8,94 V106"/><path class="ln" d="M450,94 V106"/>
<text class="s m" x="30" y="124" text-anchor="middle">−1.2</text><text class="s m" x="240" y="124" text-anchor="middle">0</text><text class="s m" x="450" y="124" text-anchor="middle">1.2</text>
<path class="la" d="M115.8,66 L108.8,136" marker-end="url(#r337na)"/>
<path class="la" d="M243.5,66 L240,136" marker-end="url(#r337na)"/>
<path class="la" d="M280.3,66 L292.5,136" marker-end="url(#r337na)"/>
<path class="la" d="M423.8,66 V136" marker-end="url(#r337na)"/>
<circle class="fo" cx="108.8" cy="144" r="5"/><text class="s ok" x="108.8" y="164" text-anchor="middle">−0.75</text>
<circle class="fo" cx="240" cy="144" r="5"/><text class="s ok" x="240" y="164" text-anchor="middle">0.00</text>
<circle class="fo" cx="292.5" cy="144" r="5"/><text class="s ok" x="292.5" y="164" text-anchor="middle">0.30</text>
<circle class="fo" cx="423.8" cy="144" r="5"/><text class="s ok" x="423.8" y="164" text-anchor="middle">1.05</text>
<text class="s" x="14" y="198">dequantized</text>
<text class="s m" x="14" y="218">Every value moves at most s/2 = 0.075.</text>
<text class="s wa" x="14" y="236">But 0.02 → 0.00 is a 100% relative error.</text>
</svg>
<figcaption>Rounding is uniform in absolute error, so the smallest weights lose the largest fraction of themselves.</figcaption>
</figure>

The same idea applies to floating formats, with a twist. A bit pattern is finite: FP16 has 65,536 patterns, INT8 has 256 codes, INT4 has 16. Floating formats spend some of those patterns on exponent range and some on mantissa precision, so their spacing is relative (dense near zero, sparse far away), while integer formats are evenly spaced. FP16 covers ±65,504 with about 3 decimal digits of precision; FP8 E4M3 covers ±448 with 3 mantissa bits and FP8 E5M2 covers ±57,344 with 2 (Micikevicius et al., 2022: https://arxiv.org/abs/2209.05433). A 4-bit float (E2M1) also has 16 values, but they are spaced relatively (finer near zero) instead of evenly; a scale then sets the range.

That difference matters when the data is not uniform. LLM weights are roughly Gaussian, so a grid shaped like the data (more levels near zero) beats an even grid at the same bit-width. NF4 does exactly that: its 16 levels are the quantiles of a standard normal distribution, which the QLoRA authors argue is information-theoretically optimal for normally distributed weights (Dettmers et al., 2023: https://arxiv.org/abs/2305.14314).

## 4. Symmetric vs asymmetric

**Symmetric** quantization puts the range at `[−max, max]` with `z = 0`:

```text
s = max(|x|) / qmax
q = round(x / s)
x̂ = s q
```

**Asymmetric** (affine) quantization fits the actual range `[min, max]` and tracks where zero lands:

```text
s  = (max − min) / (qmax − qmin)
z  = round(qmin − min / s)
q  = round(x / s) + z
x̂  = s (q − z)
```

The classic case for asymmetric is a tensor that is never negative. After ReLU (or for many activation channels) the data spans `[0, max]`; symmetric quantization spends half of its 16 INT4 codes on negative values that cannot occur, so effectively only 8 codes cover the data. Asymmetric maps all 16 onto `[min, max]`. On the other side, weights are roughly zero-centered and symmetric, so symmetric quantization loses almost nothing there and saves storing `z`.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Sixteen codes for data that is never negative: symmetric quantization wastes the eight codes below zero, asymmetric quantization with a zero point uses all sixteen.">
<text class="h" x="14" y="22">16 codes, data is 0…max (after ReLU)</text>
<text class="s m" x="14" y="52">symmetric</text>
<rect class="bxw" x="110" y="36" width="150" height="24"/><rect class="bxo" x="260" y="36" width="150" height="24"/>
<path class="gr" d="M110,36 V60 M128.75,36 V60 M147.5,36 V60 M166.25,36 V60 M185,36 V60 M203.75,36 V60 M222.5,36 V60 M241.25,36 V60 M260,36 V60 M278.75,36 V60 M297.5,36 V60 M316.25,36 V60 M335,36 V60 M353.75,36 V60 M372.5,36 V60 M391.25,36 V60 M410,36 V60"/>
<text class="s m" x="110" y="80" text-anchor="middle">−max</text><text class="s m" x="260" y="80" text-anchor="middle">0</text><text class="s m" x="410" y="80" text-anchor="middle">+max</text>
<text class="s wa" x="185" y="100" text-anchor="middle">8 codes never used</text>
<text class="s ok" x="335" y="100" text-anchor="middle">8 codes for data</text>
<text class="s m" x="14" y="140">asymmetric</text>
<rect class="bxo" x="110" y="124" width="300" height="24"/>
<path class="gr" d="M110,124 V148 M128.75,124 V148 M147.5,124 V148 M166.25,124 V148 M185,124 V148 M203.75,124 V148 M222.5,124 V148 M241.25,124 V148 M260,124 V148 M278.75,124 V148 M297.5,124 V148 M316.25,124 V148 M335,124 V148 M353.75,124 V148 M372.5,124 V148 M391.25,124 V148 M410,124 V148"/>
<path class="la" d="M110,118 V154"/>
<text class="s ac" x="110" y="172" text-anchor="middle">zero point</text>
<text class="s m" x="410" y="172" text-anchor="middle">max</text>
<text class="s ok" x="260" y="196" text-anchor="middle">all 16 codes cover the data</text>
<text class="s m" x="14" y="222">Cost: one extra number, the zero point, per group.</text>
</svg>
<figcaption>For data that is never negative, a zero point lets every code do useful work.</figcaption>
</figure>

There is a hardware reason symmetric wins in LLMs: with `z = 0` the integer matmul is just `Q_w Q_x` times one float scale. With non-zero zero points the product expands into four terms,

```text
(Q_w − z_w)(Q_x − z_x) = Q_w Q_x − z_w Q_x − z_x Q_w + z_w z_x
```

and the extra terms cost instructions or are folded into per-channel biases. In practice LLM weight quantization is almost always symmetric (GPTQ, AWQ, NF4), asymmetric shows up in activation quantization and in GGUF k-quants, whose blocks store both a scale and a minimum offset (`x = a·q + b`; see `block_q4_K` in https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h).

## 5. Granularity: how many numbers share a ruler

One scale for a whole matrix is one ruler for everything from a matchbox to a skyscraper. If a single weight is 10× larger than the rest, `s` is set by that outlier, and all the ordinary weights get squeezed into a couple of codes near zero.

**Per-tensor**: one `(s, z)` for the whole tensor.
**Per-channel**: one per row (or column) of the matrix.
**Per-group**: one per contiguous block of `g` values along the input dimension (g = 32, 64, 128...).
**Per-token**: one per token for activations (dynamic, computed at runtime).
**Per-block/microscaling**: the hardware format version, e.g. MX uses a shared scale per 32 values (https://arxiv.org/abs/2310.10537).

The outlier story is well documented. LLM.int8() found a handful of hidden dimensions whose activation magnitudes are around 100× the rest (values like −60 against typical 0.1–0.3), and handles them by keeping those few dimensions in FP16 while multiplying more than 99.9% of values in INT8 (Dettmers et al., 2022: https://arxiv.org/abs/2208.07339; his write-up: https://timdettmers.com/2022/08/17/llm-int8-and-emergent-features/). AWQ found that protecting only 1% of weight channels, chosen by activation magnitude, removes most of the 4-bit quantization error (Lin et al., 2023: https://arxiv.org/abs/2306.00978).

The cost of finer granularity is metadata. For 4-bit weights with a 16-bit scale every `g` values:

```text
g = 128:  16 / 128 = 0.125 bits per parameter  → 4.125 effective bits
g = 64:   16 / 64  = 0.25  bits per parameter  → 4.25  effective bits
g = 32:   16 / 32  = 0.5   bits per parameter  → 4.5   effective bits
```

At g = 128 the overhead is about 3% of the payload, and QLoRA's double quantization then stores the scales themselves in 8-bit, saving about 0.37 bits per parameter in its setup (https://arxiv.org/abs/2305.14314). Group size 128 is the de-facto default (GPTQ's `group_size=128`, AWQ, Hugging Face's quantization configs), and 128 is also where accuracy curves tend to flatten: the k-bit scaling study found that smaller blocks are one of the few things that reliably improve the bits-vs-accuracy trade-off (Dettmers & Zettlemoyer, 2023: https://arxiv.org/abs/2212.09720).

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="Three grids of 32 weights with one outlier. Per-tensor: one scale for all, so the outlier affects every cell. Per-channel: one scale per row, so it affects one row. Per-group: one scale per four values, so it affects four cells.">
<text class="h" x="80" y="22" text-anchor="middle">per-tensor</text>
<text class="h" x="240" y="22" text-anchor="middle">per-channel</text>
<text class="h" x="400" y="22" text-anchor="middle">per-group (4)</text>
<rect class="bxa" x="12" y="34" width="136" height="72"/>
<rect class="bxa" x="172" y="34" width="136" height="18"/><rect class="bxa" x="172" y="52" width="136" height="18"/><rect class="bxa" x="172" y="70" width="136" height="18"/><rect class="bxa" x="172" y="88" width="136" height="18"/>
<rect class="bxa" x="332" y="34" width="66" height="18"/><rect class="bxa" x="400" y="34" width="66" height="18"/><rect class="bxa" x="332" y="52" width="66" height="18"/><rect class="bxa" x="400" y="52" width="66" height="18"/><rect class="bxa" x="332" y="70" width="66" height="18"/><rect class="bxa" x="400" y="70" width="66" height="18"/><rect class="bxa" x="332" y="88" width="66" height="18"/><rect class="bxa" x="400" y="88" width="66" height="18"/>
<rect class="bx" x="14" y="36" width="14" height="14"/><rect class="bx" x="30" y="36" width="14" height="14"/><rect class="bx" x="46" y="36" width="14" height="14"/><rect class="bx" x="62" y="36" width="14" height="14"/><rect class="bx" x="78" y="36" width="14" height="14"/><rect class="bx" x="94" y="36" width="14" height="14"/><rect class="bx" x="110" y="36" width="14" height="14"/><rect class="bx" x="126" y="36" width="14" height="14"/>
<rect class="bx" x="14" y="54" width="14" height="14"/><rect class="bx" x="30" y="54" width="14" height="14"/><rect class="bx" x="46" y="54" width="14" height="14"/><rect class="bx" x="62" y="54" width="14" height="14"/><rect class="bx" x="78" y="54" width="14" height="14"/><rect class="bx" x="94" y="54" width="14" height="14"/><rect class="bx" x="110" y="54" width="14" height="14"/><rect class="bx" x="126" y="54" width="14" height="14"/>
<rect class="bx" x="14" y="72" width="14" height="14"/><rect class="bx" x="30" y="72" width="14" height="14"/><rect class="bx" x="46" y="72" width="14" height="14"/><rect class="bx" x="62" y="72" width="14" height="14"/><rect class="bxw" x="78" y="72" width="14" height="14"/><rect class="bx" x="94" y="72" width="14" height="14"/><rect class="bx" x="110" y="72" width="14" height="14"/><rect class="bx" x="126" y="72" width="14" height="14"/>
<rect class="bx" x="14" y="90" width="14" height="14"/><rect class="bx" x="30" y="90" width="14" height="14"/><rect class="bx" x="46" y="90" width="14" height="14"/><rect class="bx" x="62" y="90" width="14" height="14"/><rect class="bx" x="78" y="90" width="14" height="14"/><rect class="bx" x="94" y="90" width="14" height="14"/><rect class="bx" x="110" y="90" width="14" height="14"/><rect class="bx" x="126" y="90" width="14" height="14"/>
<rect class="bx" x="174" y="36" width="14" height="14"/><rect class="bx" x="190" y="36" width="14" height="14"/><rect class="bx" x="206" y="36" width="14" height="14"/><rect class="bx" x="222" y="36" width="14" height="14"/><rect class="bx" x="238" y="36" width="14" height="14"/><rect class="bx" x="254" y="36" width="14" height="14"/><rect class="bx" x="270" y="36" width="14" height="14"/><rect class="bx" x="286" y="36" width="14" height="14"/>
<rect class="bx" x="174" y="54" width="14" height="14"/><rect class="bx" x="190" y="54" width="14" height="14"/><rect class="bx" x="206" y="54" width="14" height="14"/><rect class="bx" x="222" y="54" width="14" height="14"/><rect class="bx" x="238" y="54" width="14" height="14"/><rect class="bx" x="254" y="54" width="14" height="14"/><rect class="bx" x="270" y="54" width="14" height="14"/><rect class="bx" x="286" y="54" width="14" height="14"/>
<rect class="bx" x="174" y="72" width="14" height="14"/><rect class="bx" x="190" y="72" width="14" height="14"/><rect class="bx" x="206" y="72" width="14" height="14"/><rect class="bx" x="222" y="72" width="14" height="14"/><rect class="bxw" x="238" y="72" width="14" height="14"/><rect class="bx" x="254" y="72" width="14" height="14"/><rect class="bx" x="270" y="72" width="14" height="14"/><rect class="bx" x="286" y="72" width="14" height="14"/>
<rect class="bx" x="174" y="90" width="14" height="14"/><rect class="bx" x="190" y="90" width="14" height="14"/><rect class="bx" x="206" y="90" width="14" height="14"/><rect class="bx" x="222" y="90" width="14" height="14"/><rect class="bx" x="238" y="90" width="14" height="14"/><rect class="bx" x="254" y="90" width="14" height="14"/><rect class="bx" x="270" y="90" width="14" height="14"/><rect class="bx" x="286" y="90" width="14" height="14"/>
<rect class="bx" x="334" y="36" width="14" height="14"/><rect class="bx" x="350" y="36" width="14" height="14"/><rect class="bx" x="366" y="36" width="14" height="14"/><rect class="bx" x="382" y="36" width="14" height="14"/><rect class="bx" x="402" y="36" width="14" height="14"/><rect class="bx" x="418" y="36" width="14" height="14"/><rect class="bx" x="434" y="36" width="14" height="14"/><rect class="bx" x="450" y="36" width="14" height="14"/>
<rect class="bx" x="334" y="54" width="14" height="14"/><rect class="bx" x="350" y="54" width="14" height="14"/><rect class="bx" x="366" y="54" width="14" height="14"/><rect class="bx" x="382" y="54" width="14" height="14"/><rect class="bx" x="402" y="54" width="14" height="14"/><rect class="bx" x="418" y="54" width="14" height="14"/><rect class="bx" x="434" y="54" width="14" height="14"/><rect class="bx" x="450" y="54" width="14" height="14"/>
<rect class="bx" x="334" y="72" width="14" height="14"/><rect class="bx" x="350" y="72" width="14" height="14"/><rect class="bx" x="366" y="72" width="14" height="14"/><rect class="bxw" x="382" y="72" width="14" height="14"/><rect class="bx" x="402" y="72" width="14" height="14"/><rect class="bx" x="418" y="72" width="14" height="14"/><rect class="bx" x="434" y="72" width="14" height="14"/><rect class="bx" x="450" y="72" width="14" height="14"/>
<rect class="bx" x="334" y="90" width="14" height="14"/><rect class="bx" x="350" y="90" width="14" height="14"/><rect class="bx" x="366" y="90" width="14" height="14"/><rect class="bx" x="382" y="90" width="14" height="14"/><rect class="bx" x="402" y="90" width="14" height="14"/><rect class="bx" x="418" y="90" width="14" height="14"/><rect class="bx" x="434" y="90" width="14" height="14"/><rect class="bx" x="450" y="90" width="14" height="14"/>
<text class="s" x="80" y="128" text-anchor="middle">1 scale</text>
<text class="s" x="240" y="128" text-anchor="middle">1 scale per row</text>
<text class="s" x="400" y="128" text-anchor="middle">1 scale per 4</text>
<text class="s wa" x="80" y="148" text-anchor="middle">outlier hurts all 32</text>
<text class="s wa" x="240" y="148" text-anchor="middle">hurts 8</text>
<text class="s ok" x="400" y="148" text-anchor="middle">hurts 4</text>
<text class="s m" x="14" y="176">accent boxes = one shared scale; the outlined cell is the outlier</text>
</svg>
<figcaption>The smaller the group sharing a ruler, the fewer weights a single outlier can ruin.</figcaption>
</figure>

## 6. Per-tensor and per-channel

Per-tensor is the cheapest: one scale, one zero point, one rescale of the output. It is also the most fragile. SmoothQuant measured this directly on OPT-6.7B with INT8 activations and weights: average accuracy over four tasks was 64.9% in FP16, **39.9% with per-tensor** INT8, 42.5% with per-token, and **64.8% with per-channel** (Xiao et al., 2023: https://arxiv.org/abs/2211.10438). Nearly all of the loss came from scale sharing, not from 8 bits.

Per-channel means choosing an axis:

- **Weights:** one scale per output channel (row of `W`). The dequantized scale can be folded into the following bias or applied to the output row, so it costs almost nothing in a kernel.
- **Activations:** one scale per token (a row of the activation matrix), computed dynamically at runtime. This is "per-token dynamic" quantization and is standard for W8A8.

Per-group goes further and is mostly a weight-only technique, because the scale has to be looked up inside the matmul. Kernels like GPTQ's and Marlin's do exactly that: unpack 4-bit values, multiply by the group scale, and feed tensor cores (Marlin: https://arxiv.org/abs/2408.11743).

Hardware shapes the choice:

- Integer tensor-core instructions are happiest with per-tensor or per-channel scales applied outside the MMA.
- Group scales require a fused dequant in the kernel, which is why 4-bit weight speed depends so much on the kernel (section 8).
- FP8 on Hopper has mostly used per-tensor scaling; Blackwell's NVFP4 and MX formats move the scale into the hardware with a per-16 or per-32 block scale (https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/).

## 7. Bit-width selection

The nominal bit-width is only half the story; what matters is **effective bits per parameter** (payload + scales + zero points + any embedding/lm_head kept at higher precision) and the accuracy at that size.

| Bits | Codes | 7B weights | Typical accuracy | What makes it work |
|---:|---:|---:|---|---|
| 16 | 65,536 patterns | 14 GB | baseline | nothing needed |
| 8 | 256 | 7 GB | near-lossless for weights | per-channel or per-token scales; LLM.int8() keeps outliers in FP16 |
| 4 | 16 | 3.5 GB (+0.1–0.5 for scales) | usually within noise on perplexity; task regressions hide here | group 128, GPTQ/AWQ, calibration |
| 3 | 8 | 2.6 GB | visible degradation with plain PTQ | finer groups, better algorithms, QAT |
| 2 | 4 | 1.75 GB | needs extreme methods | AQLM, QuIP#, QAT |
| 1.58 | 3 (ternary) | ~1.4 GB | needs training from scratch | BitNet b1.58 |

The most useful empirical result is that 4-bit is where the bits-vs-accuracy curve bends. Across more than 35,000 experiments from 19M to 176B parameters, Dettmers and Zettlemoyer found 4-bit precision "almost universally optimal for total model bits and zero-shot accuracy" and that small blocks plus the numeric data type were the few levers that improved the trade-off (https://arxiv.org/abs/2212.09720). The intuition: at a fixed memory budget, going from 8 to 4 bits buys you a 2× bigger model, and the bigger model remembers more than the extra mantissa bits did.

Bit-width also has to be split by what you quantize:

- **Weight-only (W4A16, W8A16):** the big win for single-stream generation, because decode is bandwidth-bound (section 8).
- **Weight + activation (W8A8):** needed to speed up compute-heavy prefill and large batches; requires handling activation outliers (SmoothQuant, LLM.int8()).
- **Weight + activation + KV cache (W4A4):** needs rotations or QAT to stay accurate (QuaRot: https://arxiv.org/abs/2404.00456; SpinQuant: https://arxiv.org/abs/2405.16406).

Formats are part of the choice. INT4 gives 16 evenly spaced codes; FP4 (E2M1) gives 16 codes with relative spacing (finer near zero); NF4 gives 16 normal-quantile levels; MXFP4/NVFP4 add a shared scale per block. Which is best depends on the distribution and on what the hardware can consume natively.

## 8. Hardware acceleration

Narrower types have been added to GPUs generation by generation: Turing added INT8/INT4 tensor-core operations, Ampere supports INT8 and INT4, Hopper added FP8, and Blackwell adds FP4 (including NVFP4). See the Ampere deep dive (https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/), the Hopper deep dive (https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/), and NVIDIA's Tensor Core page (https://www.nvidia.com/en-us/data-center/tensorcore/).

But a narrow format only speeds things up if the hardware executes it directly. There are two very different regimes:

1. **Memory-bound (decode, small batch).** Generating one token means streaming every weight once and doing ~2 FLOPs per weight. Arithmetic intensity is about 1 FLOP/byte in FP16 and 4 FLOP/byte in INT4, while a GPU's ridge point is in the hundreds of FLOP/byte. So the GPU is idle on math and the speed is set by bytes moved:

```text
tokens/s  ≈  memory bandwidth / bytes of weights read per token
H100 (3.35 TB/s), 7B FP16 (14 GB):   ≈ 239 tokens/s ceiling
H100 (3.35 TB/s), 7B INT4 (3.6 GB):  ≈ 930 tokens/s ceiling
```

   (H100 80 GB HBM3 at 3.35 TB/s: https://www.nvidia.com/en-us/data-center/h100/; A100 80 GB at 2,039 GB/s.) This is why weight-only 4-bit is such a big deal at batch 1, and why SqueezeLLM calls memory bandwidth the main bottleneck for single-batch inference (https://arxiv.org/abs/2306.11695). Real kernels get close: Marlin reports near-ideal 4× speedups up to batch 16–32 (https://github.com/IST-DASLab/marlin), AWQ's TinyChat is >3× faster than the FP16 Hugging Face path (https://arxiv.org/abs/2306.00978), and GPTQ reported 3.25× generation speedup for OPT-175B on A100 (https://arxiv.org/abs/2210.17323).

2. **Compute-bound (prefill, large batch, training).** Here the FLOPs matter, and only formats the tensor cores execute natively help: INT8 for W8A8, FP8 on Hopper, FP4 on Blackwell. SmoothQuant's W8A8 gives up to 1.56× and halves memory (https://arxiv.org/abs/2211.10438); FP8 training/inference on Hopper is the same idea for floats.

The catch for weight-only quantization is the dequantize step: the tensor core multiplies FP16 (or BF16) numbers, so the kernel must unpack INT4, look up a group scale, and convert to FP16 before the MMA. That costs instructions and shared-memory traffic, and it is why a 4× smaller model rarely gives exactly 4× speedup. It also explains why the kernel, not the bit-width, is often the deciding factor in practice.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Bars on a common scale of FLOPs per byte. Decode in FP16 asks for about 1 FLOP per byte and in INT4 for about 4, while an A100 balances at about 150 and an H100 at about 300, so decode is far below what the GPU could compute.">
<text class="h" x="14" y="22">FLOPs the hardware can do per byte it reads</text>
<text class="s m" x="14" y="58">FP16 decode</text>
<rect class="bxa" x="130" y="44" width="1.2" height="18"/><text class="s ac" x="142" y="58">1</text>
<text class="s m" x="14" y="94">INT4 decode</text>
<rect class="bxa" x="130" y="80" width="4.5" height="18"/><text class="s ac" x="146" y="94">4</text>
<text class="s m" x="14" y="130">A100 balance</text>
<rect class="bx" x="130" y="116" width="170" height="18"/><text class="s" x="310" y="130">~150</text>
<text class="s m" x="14" y="166">H100 balance</text>
<rect class="bx" x="130" y="152" width="340" height="18"/><text class="s" x="462" y="166" text-anchor="end">~300</text>
<text class="s wa" x="14" y="192">Decode's bars are slivers: the GPU waits on memory, not math.</text>
</svg>
<figcaption>At batch 1, decode does a handful of FLOPs per byte while the GPU is built for hundreds; that gap is why fewer weight bytes means more tokens per second.</figcaption>
</figure>

## 9. Gotchas

- **A 4× smaller model is not automatically 4× faster.** At batch 1 you are bandwidth-bound and can approach 4×; in prefill or big batches the dequant and the unchanged FLOPs eat the gain.
- **Compare at equal effective bits.** A "4-bit" model with group 32 and FP32 scales is 4.5+ bits per parameter, not 4.
- **Perplexity hides task regressions.** Code, math and long-context tasks often break first. Evaluate the tasks you care about.
- **Outliers live in activations, not just weights.** Per-tensor W8A8 can collapse a model (39.9% vs 64.9% in the SmoothQuant table) while weight-only 4-bit looks fine.
- **Do not double-quantize after merging.** Merge a LoRA adapter into the FP16 base, then quantize once. Quantizing the 4-bit base, merging, and quantizing again rounds twice.
- **Keep sensitive tensors wider.** Embeddings, `lm_head`, the first and last blocks, and normalization layers often stay in 16-bit for little memory cost.
- **Calibration matters.** PTQ ranges and GPTQ's Hessian come from calibration data; domain mismatch shows up as silent quality loss.
- **The format must match the hardware.** MXFP4/NVFP4 need block-scaling support; INT4 needs an INT4-capable kernel path; FP8 needs Hopper or newer.

## Recall

1. Why does symmetric quantization waste half the codes for a ReLU activation?
2. What is the quantization error bound of round-to-nearest, and why does it hurt small weights more in relative terms?
3. What does a group size of 128 cost in bits per parameter, and why do methods use it anyway?
4. Why can 4-bit weights speed up token generation but barely help prefill?
5. Why is 4-bit usually a better memory budget than 8-bit?

<details><summary>Answers</summary>

1. Because the range `[−max, max]` is centered at zero while the data is `[0, max]`; the negative half of the grid is never used. A zero point shifts the grid onto the data.
2. `|x̂ − x| ≤ s/2` (plus clipping). The absolute error is capped, so a small weight can lose a large fraction of its value (0.02 → 0.00 is 100%).
3. One FP16 scale per 128 values: 16/128 = 0.125 bits per parameter (4.125 effective). It buys a much tighter ruler per group and cuts outlier damage, at a few percent metadata overhead.
4. Decode is memory-bound, so fewer weight bytes directly raise the token rate. Prefill is compute-bound: weight-only quantization does not reduce FLOPs, and dequantization adds work.
5. At a fixed memory budget, halving bits lets you double the parameters, and a larger model at 4-bit usually beats a smaller model at 8-bit (Dettmers & Zettlemoyer, 2023).

</details>

## Related

- Long read in this section: `content/book/ch12/07-efficient-llms-quantization-peft.md` (quantization + PEFT).
- GPTQ: https://arxiv.org/abs/2210.17323
- AWQ: https://arxiv.org/abs/2306.00978
- SmoothQuant: https://arxiv.org/abs/2211.10438
- LLM.int8(): https://arxiv.org/abs/2208.07339
- QLoRA / NF4: https://arxiv.org/abs/2305.14314
- k-bit scaling laws: https://arxiv.org/abs/2212.09720
- FP8 formats: https://arxiv.org/abs/2209.05433
- Microscaling (MX) formats: https://arxiv.org/abs/2310.10537
- QuaRot: https://arxiv.org/abs/2404.00456
- KIVI (KV cache): https://arxiv.org/abs/2402.02750
- Marlin kernel: https://github.com/IST-DASLab/marlin
- llama.cpp quantization: https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize
