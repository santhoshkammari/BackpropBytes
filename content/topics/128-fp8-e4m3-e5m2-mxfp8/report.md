# 128 — FP8 E4M3/E5M2 & MXFP8 (2022–) — per-tensor/block scaling, Hopper/Blackwell pretraining

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

FP8 first shipped with the NVIDIA Hopper architecture in 2022. The OCP standard defines two priors in eight bits: E4M3 (1 sign, 4 exponent, 3 mantissa; max ±448; more precision, narrower range) and E5M2 (1 sign, 5 exponent, 2 mantissa; max ±57344; wider range, coarser precision). The practical assignment is one for precision, one for range: the forward pass uses E4M3 for weights and activations, and the backward pass uses E5M2 because gradients tolerate precision loss better than it requires even more dynamic range. The current (per-tensor) scaling recipe from Transformer Engine computes the amax of the whole tensor, then the scale s = fp8_max / amax, casts to FP8, and multiplies back on descale — but a single scale must cover the entire tensor, so one outlier stretches the scale and tiles all smaller values toward zero. Blockwise FP8 (popularized by DeepSeek-V3, 2024) fixes that with local scales: 1D 128-element tiles for activations and gradients, 2D 128×128 blocks for weights, each with an FP32 scale. MXFP8 on Blackwell (2024) narrows it further to 1×32 micro-blocks with E8M0 power-of-two scales and native scaled-MMA in the Tensor Core. The contracted-dimension rule pins the tile geometry so one scale is constant along the sum axis of a matmul. Memory overhead across the three recipes is within ~3% of each other: per-tensor ≈ nm bytes, blockwise ≈ nm (weights, tie with FP32), MXFP8 ≈ nm + nm/32. On Hopper, blockwise FP8/E4M3 weight tiles are 128×128; on Blackwell, the microscaled tiles are 1×32 (E8M0) for MXFP8 and hierarchically scaled (E4M3 block + FP32 global) for NVFP4.

<figure class="dg">
<svg viewBox="0 0 460 206" role="img" aria-label="FP8 E4M3 has 1 sign, 4 exponent and 3 mantissa bits; its largest value 0 1111 110 is 1.75 times 2 to the 8, which is 448, and it is used in the forward pass. E5M2 has 1 sign, 5 exponent and 2 mantissa bits; its largest value 0 11110 11 is 1.75 times 2 to the 15, which is 57344, and it is used for gradients."><title>FP8 E4M3 has 1 sign, 4 exponent and 3 mantissa bits; its largest value 0 1111 110 is 1.75 times 2 to the 8, which is 448, and it is used in the forward pass. E5M2 has 1 sign, 5 exponent and 2 mantissa bits; its largest value 0 11110 11 is 1.75 times 2 to the 15, which is 57344, and it is used for gradients.</title><desc>One more exponent bit gives E5M2 a largest value 128 times bigger than E4M3, paid for with one fewer mantissa bit.</desc>
<text class="h" x="20" y="22">Two FP8 formats (largest value shown)</text>
<text x="20" y="59">E4M3</text>
<rect class="bx" x="80" y="40" width="28" height="28"/><text class="mono" x="94" y="59" text-anchor="middle">0</text>
<rect class="bxa" x="108" y="40" width="112" height="28"/><text class="mono" x="164" y="59" text-anchor="middle">1 1 1 1</text>
<rect class="bx" x="220" y="40" width="84" height="28"/><text class="mono" x="262" y="59" text-anchor="middle">1 1 0</text>
<text class="ok" x="316" y="59">max 448</text>
<text class="s m" x="80" y="88">1.75 × 2⁸ = 448 (bias 7): more precision</text>
<text class="s ac" x="80" y="106">forward pass: weights, activations</text>
<text x="20" y="145">E5M2</text>
<rect class="bx" x="80" y="126" width="28" height="28"/><text class="mono" x="94" y="145" text-anchor="middle">0</text>
<rect class="bxa" x="108" y="126" width="140" height="28"/><text class="mono" x="178" y="145" text-anchor="middle">1 1 1 1 0</text>
<rect class="bx" x="248" y="126" width="56" height="28"/><text class="mono" x="276" y="145" text-anchor="middle">1 1</text>
<text class="ok" x="316" y="145">max 57344</text>
<text class="s m" x="80" y="174">1.75 × 2¹⁵ = 57344 (bias 15): more range</text>
<text class="s ac" x="80" y="192">backward pass: gradients</text>
</svg>
<figcaption>One more exponent bit gives E5M2 a largest value 128 times bigger than E4M3, paid for with one fewer mantissa bit.</figcaption>
</figure>

## Deep reads

### Source 1: https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html — NVIDIA Transformer Engine docs (v2.20.2)
**URL:** https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html
- "The FP8 datatype, introduced in Hopper architecture, is actually 2 distinct datatypes: E4M3 – consists of 1 sign bit, 4 exponent bits and 3 bits of mantissa. It can store values up to +/-448 and nan. E5M2 – consists of 1 sign bit, 5 exponent bits and 2 bits of mantissa. It can store values up to +/-57344, +/- inf and nan."
- "By default, Transformer Engine uses a hybrid approach: Forward pass – activations and weights require more precision, so E4M3 datatype is used to store them. Backward pass – gradients are less susceptible to precision loss but require higher dynamic range, so E5M2 datatype is preferred."
- "FP8 Current Scaling recipe uses one FP32 scale factor per tensor. The representation of a tensor element x in FP8 precision is given by: x = x_fp8 * s."
- "Quantization to FP8 consists of 3 steps: 1. Computation of the absolute maximum value of the tensor – we refer to it as amax. 2. Applying the scaling factor of fp8_max / amax to the tensor, to fit it into the FP8 range. 3. Casting into the respective FP8 format using Round To Nearest Even (RTNE)."
- "On Ada and Hopper, the backward pass requires a transposed FP8 tensor. The columnwise layout is physically different from the rowwise layout... Blackwell and later: Blackwell hardware supports multiple GEMM layouts natively, eliminating the need for explicit transposes."

<figure class="dg">
<svg viewBox="0 0 470 262" role="img" aria-label="A tensor of two blocks: block A holds 0.01, 0.02, 0.005, 0.04 and block B holds 10000, 500, 200, 100. With one per-tensor scale 448 over 10000, block A becomes 0, 0, 0 and the smallest step. With a separate scale for block A, 448 over 0.04, block A becomes 112, 224, 56, 448."><title>A tensor of two blocks: block A holds 0.01, 0.02, 0.005, 0.04 and block B holds 10000, 500, 200, 100. With one per-tensor scale 448 over 10000, block A becomes 0, 0, 0 and the smallest step. With a separate scale for block A, 448 over 0.04, block A becomes 112, 224, 56, 448.</title><desc>With one scale for the whole tensor, the outlier squeezes block A below E4M3's smallest step; a scale per block keeps it.</desc>
<text class="h" x="20" y="22">One outlier, one scale (E4M3)</text>
<text class="s m" x="20" y="42">stored value = x · s; max 448, smallest step 0.00195</text>
<text class="s m" x="30" y="66">block A</text><text class="s m" x="246" y="66">block B</text>
<rect class="bx" x="30" y="72" width="50" height="26"/><text class="s mono" x="55" y="90" text-anchor="middle">0.01</text>
<rect class="bx" x="82" y="72" width="50" height="26"/><text class="s mono" x="107" y="90" text-anchor="middle">0.02</text>
<rect class="bx" x="134" y="72" width="50" height="26"/><text class="s mono" x="159" y="90" text-anchor="middle">0.005</text>
<rect class="bx" x="186" y="72" width="50" height="26"/><text class="s mono" x="211" y="90" text-anchor="middle">0.04</text>
<rect class="bxw" x="246" y="72" width="50" height="26"/><text class="s mono wa" x="271" y="90" text-anchor="middle">10000</text>
<rect class="bx" x="298" y="72" width="50" height="26"/><text class="s mono" x="323" y="90" text-anchor="middle">500</text>
<rect class="bx" x="350" y="72" width="50" height="26"/><text class="s mono" x="375" y="90" text-anchor="middle">200</text>
<rect class="bx" x="402" y="72" width="50" height="26"/><text class="s mono" x="427" y="90" text-anchor="middle">100</text>
<text class="s" x="30" y="124">per-tensor: s = 448 / 10000 = 0.0448</text>
<rect class="bxw" x="30" y="132" width="50" height="26"/><text class="s mono wa" x="55" y="150" text-anchor="middle">0</text>
<rect class="bxw" x="82" y="132" width="50" height="26"/><text class="s mono wa" x="107" y="150" text-anchor="middle">0</text>
<rect class="bxw" x="134" y="132" width="50" height="26"/><text class="s mono wa" x="159" y="150" text-anchor="middle">0</text>
<rect class="bxw" x="186" y="132" width="50" height="26"/><text class="s mono wa" x="211" y="150" text-anchor="middle">0.002</text>
<rect class="bx" x="246" y="132" width="50" height="26"/><text class="s mono" x="271" y="150" text-anchor="middle">448</text>
<rect class="bx" x="298" y="132" width="50" height="26"/><text class="s mono" x="323" y="150" text-anchor="middle">22</text>
<rect class="bx" x="350" y="132" width="50" height="26"/><text class="s mono" x="375" y="150" text-anchor="middle">9</text>
<rect class="bx" x="402" y="132" width="50" height="26"/><text class="s mono" x="427" y="150" text-anchor="middle">4.5</text>
<text class="s" x="30" y="186">block A own scale: s = 448 / 0.04 = 11200</text>
<rect class="bxo" x="30" y="194" width="50" height="26"/><text class="s mono ok" x="55" y="212" text-anchor="middle">112</text>
<rect class="bxo" x="82" y="194" width="50" height="26"/><text class="s mono ok" x="107" y="212" text-anchor="middle">224</text>
<rect class="bxo" x="134" y="194" width="50" height="26"/><text class="s mono ok" x="159" y="212" text-anchor="middle">56</text>
<rect class="bxo" x="186" y="194" width="50" height="26"/><text class="s mono ok" x="211" y="212" text-anchor="middle">448</text>
<text class="s m" x="246" y="212">block B: same as above</text>
<text class="s m" x="20" y="250">same 8 bits; block A goes from 3 zeros to exact values</text>
</svg>
<figcaption>With one scale for the whole tensor, the outlier squeezes block A below E4M3's smallest step; a scale per block keeps it.</figcaption>
</figure>

### Source 2: https://arkadii.be/blog/fp8-quantization-in-llm-pretraining — Arkadii Bessonov (27 Jun 2026)
**URL:** https://arkadii.be/blog/fp8-quantization-in-llm-pretraining
- "FP8 has had hardware support since Hopper (2022), the first NVIDIA tensor core that could load FP8 operands and run the matmul directly on dedicated FP8 paths, at roughly twice the BF16 throughput."
- "Per-tensor's outlier fragility is what motivates the next step: an outlier then stretches only its own block's scale, and the rest of the tensor keeps its dynamic range intact. The approach became popular after the DeepSeek-V3 technical report."
- "The key rule for picking a tile geometry: the scale should be constant across the contracted dimension of the matmul."
- "Per-tensor is in theory the least stable (one scale has to cover every value in the tensor), but it's still used by modern LLMs (e.g. Microsoft's MAI-Thinking 1) because (a) LLMs tend to be more robust to this extra quantization noise than the theory suggests, (b) the recipe is much simpler to implement."
- "MXFP8 (1×32 microblocks with E8M0 power-of-two scales). The scale snaps to a power of two, so we have to round up to the next 2^k to avoid clipping. In the worst case the value is up to a factor of two larger than the ideal."

<figure class="dg">
<svg viewBox="0 0 470 268" role="img" aria-label="One row of 256 values with one outlier. Per-tensor: one FP32 scale, the outlier sets it for every value. 1 by 128 tiles: two scales, the outlier only affects its tile. MXFP8 1 by 32 blocks: eight E8M0 scales, the outlier only affects its block of 32."><title>One row of 256 values with one outlier. Per-tensor: one FP32 scale, the outlier sets it for every value. 1 by 128 tiles: two scales, the outlier only affects its tile. MXFP8 1 by 32 blocks: eight E8M0 scales, the outlier only affects its block of 32.</title><desc>Smaller scale groups keep an outlier from crushing the rest: per tensor it affects all values, per 1×128 tile half this row, per 1×32 block only 32 values.</desc>
<text class="h" x="20" y="22">Where one scale applies (a row of 256 values)</text>
<text class="s" x="40" y="50">per-tensor: 1 FP32 scale for the whole tensor</text>
<rect class="bxw" x="40" y="58" width="384" height="22"/>
<path class="lw" d="M340,54 V84"/>
<text class="s" x="40" y="112">1×128 tiles (DeepSeek-V3): FP32 scale each</text>
<rect class="bxo" x="40" y="120" width="192" height="22"/><rect class="bxw" x="232" y="120" width="192" height="22"/>
<path class="lw" d="M340,116 V146"/>
<text class="s" x="40" y="174">MXFP8 1×32 blocks: E8M0 scale each</text>
<rect class="bxo" x="40" y="182" width="48" height="22"/><rect class="bxo" x="88" y="182" width="48" height="22"/><rect class="bxo" x="136" y="182" width="48" height="22"/><rect class="bxo" x="184" y="182" width="48" height="22"/><rect class="bxo" x="232" y="182" width="48" height="22"/><rect class="bxo" x="280" y="182" width="48" height="22"/><rect class="bxw" x="328" y="182" width="48" height="22"/><rect class="bxo" x="376" y="182" width="48" height="22"/>
<path class="lw" d="M340,178 V208"/>
<text class="s wa" x="346" y="226">outlier</text>
<text class="s m" x="20" y="242">marked: the outlier sets this scale</text>
<text class="s m" x="20" y="260">MXFP8 scale: 1 byte per 32 values = +3.1% memory</text>
</svg>
<figcaption>Smaller scale groups keep an outlier from crushing the rest: per tensor it affects all values, per 1×128 tile half this row, per 1×32 block only 32 values.</figcaption>
</figure>

### Source 3: https://blog.prompt20.com/posts/mixed-precision-training — Prompt20 (updated 16 May 2026)
**URL:** https://blog.prompt20.com/posts/mixed-precision-training
- "Mixed precision training is the practice of using lower-precision formats (BF16, FP8, FP4) for the bulk of forward and backward passes while keeping critical pieces (optimizer state, master weights) in higher precision."
- "The original recipe (Micikevicius et al., arXiv:1710.03740) defined the pattern; FP8 followed in 2022 (Micikevicius et al., arXiv:2209.05433). Done well, it doubles or quadruples training throughput at near-zero quality cost."
- "Move to FP8 only on Hopper or newer, for 1B+ models, and always with per-tensor scaling (Transformer Engine, MS-AMP, or framework equivalent). Exclude the LM head, embedding, layernorm, and softmax from FP8, these are the layers that produce the outliers that break calibration."
- "Default to BF16 mixed precision. It needs no loss scaling, no calibration, and works on every modern accelerator."

## The single fact

**FP8 is two E4M3/E5M2 formats pinned to one task each (precision for forward, range for backward, both needing scales, kept local per-block when outliers force the scale up); per-tensor scaling is the Hopper baseline, blockwise/MXFP8 are the Blackwell-scale upgrade.**

## Source list

1. `nvidia-te-fp8-current-scaling.md` — NVIDIA Transformer Engine: E4M3/E5M2 spec, per-tensor scaling, amax, RTNE, Hopper/blackwell layouts
2. `bessonov-fp8.md` — Arkadii Bessonov: per-tensor, blockwise (DeepSeek-V3), MXFP8; memory and representation analysis
3. `prompt20-mixed-precision.md` — Prompt20 guide: timeline, original FP16 paper, FP8 2022, Transformer Engine, E4M3/E5M2 assignment
