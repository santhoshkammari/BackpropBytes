# 053 — Half-Precision Formats — Range, Mantissa, and Error

**Part:** Python & Scientific Computing
**Status:** research-stage

## What we are looking at

A study of the three floating-point formats that matter in ML — IEEE float16 (binary16), Google's bfloat16, and float32 (binary32) — plus the mixed-precision training (AMP) technique that lets you use them together. Each source below is cited with `[S:?]` pointing to `notes/`.

---

## 1. IEEE float16 (binary16): bit layout, range, epsilon

float16 occupies 16 bits: **1 sign bit, 5 exponent bits, 10 explicit mantissa bits**, 11 bits of precision total including the implicit leading bit `[S:1]`.

The exponent bias is 15. E_min = -14, E_max = 15. The range is ±65,504 (the maximum finite value is 2^15 × (2 - 2^-10)) `[S:1]`.

- Min positive normal value: 2^-14 ≈ 6.10 × 10^-5.
- Min positive subnormal value: 2^-24 ≈ 5.96 × 10^-8.
- The unit in the last place (ULP) at 1.0 is 2^-10 = 0.00097656.
- Precision is log10(2^11) ≈ 3.311 decimal digits `[S:1]`.

The smallest number larger than one is 1.00097656; the closest value to π is 3.140625 `[S:1]`. Values above 65,520 round to infinity [S:1].

<figure class="dg">
<svg viewBox="0 0 480 244" role="img" aria-label="float16 values on a log scale: below 2 to the minus 24 they become zero, from 5.96e-8 to 6.10e-5 they are subnormal, from 6.10e-5 to 65504 they are normal, above that they become infinity. Near 1.0 the next value is 1.00097656."><title>float16 values on a log scale: below 2 to the minus 24 they become zero, from 5.96e-8 to 6.10e-5 they are subnormal, from 6.10e-5 to 65504 they are normal, above that they become infinity. Near 1.0 the next value is 1.00097656.</title><desc>Each step on the scale is ×2: normal numbers span 6.10e-5 to 65504, smaller ones lose bits or become 0, and near 1.0 the gap is 2⁻¹⁰.</desc>
<text class="h" x="20" y="22">float16 on a log scale (×2 per step)</text>
<text class="s wa" x="30" y="62" text-anchor="middle">→0</text>
<text class="s" x="90" y="62" text-anchor="middle">subnormal</text>
<text class="s ac" x="290" y="62" text-anchor="middle">normal: 11-bit precision</text>
<text class="s wa" x="455" y="62" text-anchor="middle">inf</text>
<rect class="bxw" x="20" y="70" width="20" height="24"/>
<rect class="bx" x="40" y="70" width="100" height="24"/>
<rect class="bxa" x="140" y="70" width="300" height="24"/>
<rect class="bxw" x="440" y="70" width="30" height="24"/>
<path class="ln" d="M40,94 V102 M140,94 V102 M280,94 V102 M440,94 V102"/>
<text class="s mono" x="40" y="118" text-anchor="middle">2⁻²⁴</text>
<text class="s mono" x="140" y="118" text-anchor="middle">2⁻¹⁴</text>
<text class="s mono" x="280" y="118" text-anchor="middle">2⁰</text>
<text class="s mono" x="440" y="118" text-anchor="middle">≈2¹⁶</text>
<text class="s mono" x="40" y="136" text-anchor="middle">5.96e-8</text>
<text class="s mono" x="140" y="136" text-anchor="middle">6.10e-5</text>
<text class="s mono" x="280" y="136" text-anchor="middle">1.0</text>
<text class="s mono" x="440" y="136" text-anchor="middle">65504</text>
<text class="s m" x="40" y="154" text-anchor="middle">min sub</text>
<text class="s m" x="140" y="154" text-anchor="middle">min normal</text>
<text class="s m" x="440" y="154" text-anchor="middle">max</text>
<text class="s m" x="20" y="186">Zoom at 1.0:</text>
<path class="la" d="M150,206 H410"/>
<path class="ln" d="M150,198 V214 M410,198 V214"/>
<text class="s mono" x="150" y="232" text-anchor="middle">1.0</text>
<text class="s mono" x="410" y="232" text-anchor="middle">1.00097656</text>
<text class="s ac" x="280" y="198" text-anchor="middle">gap 2⁻¹⁰, no value between</text>
</svg>
<figcaption>Each step on the scale is ×2: normal numbers span 6.10e-5 to 65504, smaller ones lose bits or become 0, and near 1.0 the gap is 2⁻¹⁰.</figcaption>
</figure>

The format was standardized in IEEE 754-2019, was first implemented in silicon by NVIDIA/Microsoft in the GeForce FX (2002), and got CPU support via the F16C extension in 2012 [S:1].

**What it's weak on:** No training guidance. No description of underflow in gradients or loss scaling. No comparison to bfloat16 (that's a separate Wikipedia article) [S:1].

## 2. bfloat16: why it exists, range, precision

bfloat16 ("Brain Floating Point") was developed by **Google Brain** for the TPU v2 (2017). It occupies 16 bits: **1 sign bit, 8 exponent bits, 7 mantissa  bits** (8-bit precision including the implicit bit) [S:2].

It is a direct truncation of IEEE binary32: it **preserves the 8 exponent bits and cuts the 23-bit mantissa to 7** [S:2]. This means:

- **Range is identical to FP32:** min normal 2^-126 ≈ 1.18×10^-38, max finite ≈ 3.4×10^38.
- **Precision is much lower:** 2–3 decimal digits (8 bits vs 24 bits) [S:2].

<figure class="dg">
<svg viewBox="0 0 500 268" role="img" aria-label="Bit layouts drawn to scale. float32 has 1 sign, 8 exponent and 23 mantissa bits. bfloat16 keeps the sign, the same 8 exponent bits and the top 7 mantissa bits, and cuts the other 16 bits. float16 has 1 sign, 5 exponent and 10 mantissa bits."><title>Bit layouts drawn to scale. float32 has 1 sign, 8 exponent and 23 mantissa bits. bfloat16 keeps the sign, the same 8 exponent bits and the top 7 mantissa bits, and cuts the other 16 bits. float16 has 1 sign, 5 exponent and 10 mantissa bits.</title><desc>Drawn one box width per bit: bfloat16 is float32 with the low 16 mantissa bits cut off, while float16 moves 3 bits from the exponent to the mantissa.</desc>
<text class="h" x="30" y="22">float32</text>
<text class="s wa" x="260" y="22">cut point</text>
<rect class="bx" x="30" y="34" width="14" height="30"/>
<rect class="bxa" x="44" y="34" width="112" height="30"/><text x="100" y="54" text-anchor="middle">exponent 8</text>
<rect class="bx" x="156" y="34" width="322" height="30"/><text x="317" y="54" text-anchor="middle">mantissa 23</text>
<text class="h" x="30" y="96">bfloat16</text>
<rect class="bx" x="30" y="106" width="14" height="30"/>
<rect class="bxa" x="44" y="106" width="112" height="30"/><text x="100" y="126" text-anchor="middle">exponent 8</text>
<rect class="bx" x="156" y="106" width="98" height="30"/><text x="205" y="126" text-anchor="middle">mant 7</text>
<rect class="bxw dash" x="254" y="106" width="224" height="30"/><text class="wa" x="366" y="126" text-anchor="middle">16 bits cut off</text>
<path class="lw dash" d="M254,28 V142"/>
<text class="h" x="30" y="170">float16</text>
<rect class="bx" x="30" y="180" width="14" height="30"/>
<rect class="bxa" x="44" y="180" width="70" height="30"/><text x="79" y="200" text-anchor="middle">exp 5</text>
<rect class="bx" x="114" y="180" width="140" height="30"/><text x="184" y="200" text-anchor="middle">mantissa 10</text>
<text class="s m" x="30" y="234">The first small box in each row is the sign bit.</text>
<text class="s m" x="30" y="254">float16 vs bfloat16: exponent −3 bits, mantissa +3.</text>
</svg>
<figcaption>Drawn one box width per bit: bfloat16 is float32 with the low 16 mantissa bits cut off, while float16 moves 3 bits from the exponent to the mantissa.</figcaption>
</figure>

The hardware rationale, from Google's TPU engineers: *"The physical size of a hardware multiplier scales with the square of the mantissa width."* A bfloat16 multiplier is **half the silicon of an FP16 multiplier and eight times smaller than an FP32 multiplier** [S:3]. Deep networks are "far more sensitive to the size of the exponent than that of the mantissa" [S:3].

## 3. float16 vs bfloat16 vs float32

| Property | float32 | float16 (binary16) | bfloat16 |
|---|---|---|---|
| Bits | 32 | 16 | 16 |
| Sign | 1 | 1 | 1 |
| Exponent | 8 | 5 | 8 |
| Mantissa | 23 | 10 | 7 |
| Range | ±3.4×10^38 | ±6.55×10^4 | ±3.4×10^38 |
| Min normal | 1.18×10^-38 | 6.10×10^-5 | 1.18×10^-38 |
| Precision | ~7 digits | ~3.3 digits | ~2.4 digits |

From NVIDIA's explainer: half-precision uses "five for bits for the exponent and 10 for the significand"; single-precision uses 8 exponent and 23 significand [S:6]. bfloat16 is "not the industry-standard IEEE 16-bit floating point, which was not designed with deep learning applications in mind" [S:3].

The key tradeoff: **range (exponent) vs precision (mantissa)**. FP16 wins on precision (10 mantissa bits vs 7), bfloat16 wins on range (8 exponent bits vs 5) [S:3][S:7].

## 4. Mixed precision training (PyTorch AMP)

"Automatic mixed precision training" uses `torch.autocast` + `torch.cuda.amp.GradScaler` [S:4]. Mixed precision "tries to match each op to its appropriate datatype" — ops like linear layers and convolutions are much faster in float16/bfloat16, while reductions (softmax, log, cumsum) need float32's dynamic range [S:4][S:5].

The workflow:
1. Wrap the forward pass in `torch.autocast(device_type=device, dtype=torch.float16)`.
2. Scale the loss: `scaler.scale(loss).backward()`.
3. `scaler.step(opt)`, `scaler.update()`.

`autocast` implicitly casts the optimal dtype in fp16 for varying ops and casts the op's outcome back to fp32 on sequential data, which results in faster network runs and memory footprint [S:4]. PyTorch applies the same approach for FP32/FP16-precision pairs [S:4].

"Torch.autocast allows NAS search to vary over input and matmul precisions,” — from Tensorboard'21, this suggests a link to mixed-precision accelerators over the standard docker [S:5].

## 5. fp16 range: 65504 max, epsilon 6.1e-5

Confirmed from the IEEE 754 binary16 spec [S:1]:
- Maximum finite value: **65504**.
- Min positive normal value: **2^-14 ≈ 6.10 × 10^-5** (this is the threshold below which a float16 normal number underflows toward the subnormal range).
- Machine epsilon at 1.0: **2^-10 ≈ 9.77×10^-4** (the spacing between 1.0 and the next representable number).

## 6. bfloat16: exp 8, mantissa 7

Confirmed [S:2][S:3][S:7]: **8 exponent bits, 7 mantissa bits**. The exponent range is identical to FP32 (bias 127), the mantissa is 7 bits (8 with implicit bit).

## 7. float16: exp 5, mantissa 10

Confirmed [S:1][S:6]: **5 exponent bits, 10 mantissa bits** (11 with implicit bit). Exponent bias 15.

## 8. Underflow in fp16 (small gradients lost)

PyTorch: "If the forward pass for a particular op has float16 inputs, the backward pass for that op will produce float16 gradients. Gradient values with small magnitudes may not be representable in float16. These values will flush to zero ('underflow'), **so the update for the corresponding parameters will be lost**" [S:5].

The Cerebras article quantifies the cause: "If you're using float16, the smaller exponent (5 bits) cannot represent the same range of numbers, thus some number will overflow (go above its range of representation), or will underflow (go below representation range). If either of those happens, you will see error codes such as NaN... or Inf... in the loss instead of a real number, which means that the model has diverged and training will stop" [S:7].

The Micikevicius paper created loss scaling to solve this [S:9].

**What's missing:** No article I read gives a worked numerical example of a specific gradient value that underflows. That's a gap to test yourself on.

## 9. The mantissa is the precision, range is the exponent

This structure is the core of everything:
- The **mantissa** (significand) determines precision: float16 has 10 bits, bfloat16 has 7, float32 has 23 [S:1][S:2][S:6].
- The **exponent** determines range: float16 has 5 bits (±65,504), bfloat16 has 8 bits (±3.4×10^38), float32 has 8 bits [S:1][S:2][S:3][S:6].

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Two bar charts. Range on a log scale: float32 and bfloat16 both span about 1e-38 to 3.4e38, float16 spans only 6.1e-5 to 65504. Precision in decimal digits: float32 about 7, float16 about 3.3, bfloat16 about 2.4."><title>Two bar charts. Range on a log scale: float32 and bfloat16 both span about 1e-38 to 3.4e38, float16 spans only 6.1e-5 to 65504. Precision in decimal digits: float32 about 7, float16 about 3.3, bfloat16 about 2.4.</title><desc>bfloat16 matches float32 on range but has the least precision; float16 has more precision but a far smaller range.</desc>
<text class="h" x="20" y="22">Range: set by exponent bits</text>
<text x="20" y="52">float32</text><rect class="bx" x="129" y="40" width="325" height="16"/>
<text x="20" y="82">bfloat16</text><rect class="bxo" x="129" y="70" width="325" height="16"/>
<text x="20" y="112">float16</text><rect class="bxw" x="272" y="100" width="39" height="16"/>
<text class="s wa" x="318" y="112">6.1e-5 to 65504</text>
<path class="ln" d="M120,126 H460 M129,126 V132 M290,126 V132 M451,126 V132"/>
<text class="s mono" x="129" y="146" text-anchor="middle">10⁻³⁸</text>
<text class="s mono" x="290" y="146" text-anchor="middle">1</text>
<text class="s mono" x="451" y="146" text-anchor="middle">10³⁸</text>
<text class="h" x="20" y="182">Precision: set by mantissa bits</text>
<text x="20" y="208">float32</text><rect class="bxo" x="120" y="196" width="289" height="16"/>
<text class="s" x="264" y="208" text-anchor="middle">24 bits, ~7 digits</text>
<text x="20" y="238">float16</text><rect class="bx" x="120" y="226" width="132" height="16"/>
<text class="s" x="258" y="238">11 bits, ~3.3 digits</text>
<text x="20" y="268">bfloat16</text><rect class="bxw" x="120" y="256" width="96" height="16"/>
<text class="s wa" x="222" y="268">8 bits, ~2.4 digits</text>
</svg>
<figcaption>bfloat16 matches float32 on range but has the least precision; float16 has more precision but a far smaller range.</figcaption>
</figure>

Every source in this study supports this framing. bfloat16's design decision (keep the exponent, cut the mantissa) is explicitly justified by the Google TPU team: neural networks are far more sensitive to the size of the exponent than the mantissa [S:3].

## 10. Interview threads about fp16 in ML

I could not fetch a live interview thread via the available fetch tools (Hacker News, Stack Overflow, and Medium returned 403 errors). The closest adjacent sources are:
- The Google Cloud blog by the TPU engineers (Shibo Wang, Pankaj Kanwar) — a first-person explanation from the people who built the format [S:3].
- The Intel pronouncement giving high performance in their chip [S:6].
- The NVIDIA developer page describing how they explain mixed-precision to ML practitioners [S:8].
- The PyTorch ones' introduction [S:5].

**Gap:** No community-interview-style answer (e.g., Reddit, Stack Overflow, or a chat thread) was accessible. A follow-up search specifically for "fp16 interview" on Reddit/Stack Overflow with authenticated browser access would fill this.

## 11. Loss scaling for AMP

The Micikevicius et al. paper (ICLR 2018) introduced both required techniques [S:9]:
1. "Maintain a single-precision copy of the weights that accumulates the gradients after each optimizer step" — the fp32 master weights.
2. "Scaling the loss appropriately to handle the loss of information with half-precision gradients" — loss scaling.

PyTorch documents this as gradient scaling: "multiplies the network's loss(es) by a scale factor and invokes a backward pass on the scaled loss(es). Gradients flowing backward through the network are then scaled by the same factor. In other words, gradient values have a larger magnitude, so they don't flush to zero" [S:5]. Default `init_scale=65536.0`, growth_factor=2.0, backoff_factor=0.5 [S:5].

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Without scaling a gradient of 1e-8 stored in float16 becomes 0 and the update is lost. With the loss scaled by 65536 the gradient is 6.55e-4, which float16 can hold; it is unscaled in float32 and updates the float32 weights. scaler.update halves the scale on inf or NaN and doubles it after a run of good steps."><title>Without scaling a gradient of 1e-8 stored in float16 becomes 0 and the update is lost. With the loss scaled by 65536 the gradient is 6.55e-4, which float16 can hold; it is unscaled in float32 and updates the float32 weights. scaler.update halves the scale on inf or NaN and doubles it after a run of good steps.</title><desc>A gradient of 1e-8 is below the smallest float16 value and becomes 0; multiplying the loss by 65536 lifts it to 6.55e-4, which float16 can hold.</desc>
<defs><marker id="d078a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d078b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="125" y="22" text-anchor="middle">No scaling</text>
<text class="h" x="355" y="22" text-anchor="middle">Loss scale 65536</text>
<rect class="bx" x="20" y="36" width="210" height="40" rx="5"/><text x="125" y="61" text-anchor="middle">grad = 1e-8</text>
<rect class="bx" x="20" y="96" width="210" height="40" rx="5"/><text x="125" y="121" text-anchor="middle">stored in fp16</text>
<rect class="bxw" x="20" y="156" width="210" height="40" rx="5"/><text class="wa" x="125" y="181" text-anchor="middle">→ 0 (below 5.96e-8)</text>
<rect class="bxw" x="20" y="216" width="210" height="40" rx="5"/><text class="wa" x="125" y="241" text-anchor="middle">update lost</text>
<path class="ln" d="M125,76 V94" marker-end="url(#d078a)"/><path class="ln" d="M125,136 V154" marker-end="url(#d078a)"/><path class="ln" d="M125,196 V214" marker-end="url(#d078a)"/>
<rect class="bxa" x="250" y="36" width="210" height="40" rx="5"/><text x="355" y="61" text-anchor="middle">loss × 65536</text>
<rect class="bxo" x="250" y="96" width="210" height="40" rx="5"/><text x="355" y="121" text-anchor="middle">grad = 6.55e-4 in fp16</text>
<rect class="bxa" x="250" y="156" width="210" height="40" rx="5"/><text x="355" y="181" text-anchor="middle">unscale ÷ 65536 (fp32)</text>
<rect class="bxo" x="250" y="216" width="210" height="40" rx="5"/><text x="355" y="241" text-anchor="middle">fp32 weights updated</text>
<path class="la" d="M355,76 V94" marker-end="url(#d078b)"/><path class="la" d="M355,136 V154" marker-end="url(#d078b)"/><path class="la" d="M355,196 V214" marker-end="url(#d078b)"/>
<rect class="bx" x="20" y="276" width="440" height="46" rx="5"/>
<text class="s mono" x="240" y="295" text-anchor="middle">scaler.update(): inf/NaN → skip step, scale × 0.5</text>
<text class="s mono" x="240" y="313" text-anchor="middle">no inf for a while → scale × 2</text>
</svg>
<figcaption>A gradient of 1e-8 is below the smallest float16 value and becomes 0; multiplying the loss by 65536 lifts it to 6.55e-4, which float16 can hold.</figcaption>
</figure>

NVIDIA states: "Enabling mixed precision involves two steps: porting the model to use the half-precision data type where appropriate, and using **loss scaling** to preserve small gradient values" [S:8].

**Note:** bfloat16 does not require loss scaling, because its exponent range matches FP32 [S:3][S:7].

## 12. float16 training stability

- FP16 requires loss scaling; bfloat16 does not [S:9][S:3][S:7].
- For FP16: "Most bf16-pretrained models cannot operate in the fp16 numerical range of max 65504 and will cause gradients to overflow instead of underflow" [S:5].
- bfloat16 is "more robust and is less prone to underflows, overflows, or any other numerical instability during training" [S:7].
- The Google Cloud blog: "bfloat16 comes close to being a drop-in replacement for FP32 when training and running deep neural networks" [S:3].
- Cerebras' GPT-3 XL experiment: bfloat16 "increases training throughput by 18% and is significantly less prone to weight growth" [S:7].

---

## Research log

| # | Source | File | Key fact | Weakness |
|---|---|---|---|---|
| 1 | Wikipedia - Half-precision | `wikipedia-half-precision-fp16.md` | FP16: 1s/5e/10m, range ±65504, min normal 6.10e-5 | No training advice |
| 2 | Wikipedia - bfloat16 | `wikipedia-bfloat16.md` | bfloat16: 1s/8e/7m, same range as FP32 | No training dynamics |
| 3 | Google Cloud Blog (Wang, Kanwar) | `google-cloud-bfloat16-docs.md` | Why bfloat16: exponent sensitivity, loss scaling not needed | TPU-focused |
| 4 | arXiv 1905.12322 (Intel/Google) | `arxiv-1905-12322-bfloat16-study.md` | bfloat16 = FP32 accuracy, no hyperap tuning | Abstract only |
| 5 | arXiv 1710.03740 (Micikevicius) | `arxiv-1710-03740-mixed-precision-training.md` | Loss scaling; 2x memory reduction | Abstract only |
| 6 | PyTorch AMP recipe | `pytorch-amp-recipe.md` | autocast + GradScaler workflow | No bit-level details |
| 7 | PyTorch torch.amp API | `pytorch-amp-api.md` | Underflow flush-to-zero; init_scale 65536 | API reference |
| 8 | NVIDIA developer page | `nvidia-developer-page-amp.md` | 2 steps: port + loss scaling | No bfloat16 comparison |
| 9 | NVIDIA Blog (Gupta) | `nvidia-blog-difference-between-precision.md` | FP16 = 5 exp/10 sig; mixed-precision definition | Shallow on fp16 |
| 10 | Cerebras Blog (Soboleva) | `cerebras-to-bfloat-or-not-to-bfloat.md` | fp16 vs bf16; 18% throughput; stability claim | Single vendor data |

---

## Gaps (unexplored)

- No live interview thread (Reddit/Stack Overflow/HN) — all accessible URLs returned 403.
- No numeric worked example of a gradient value that underflows in fp16.
- No article comparing fine-tuning results on the same model between bfloat16 and tf32.
