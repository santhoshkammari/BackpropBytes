# 128 — FP8 E4M3/E5M2 & MXFP8 (2022–) — per-tensor/block scaling, Hopper/Blackwell pretraining

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

FP8 first shipped with the NVIDIA Hopper architecture in 2022. The OCP standard defines two priors in eight bits: E4M3 (1 sign, 4 exponent, 3 mantissa; max ±448; more precision, narrower range) and E5M2 (1 sign, 5 exponent, 2 mantissa; max ±57344; wider range, coarser precision). The practical assignment is one for precision, one for range: the forward pass uses E4M3 for weights and activations, and the backward pass uses E5M2 because gradients tolerate precision loss better than it requires even more dynamic range. The current (per-tensor) scaling recipe from Transformer Engine computes the amax of the whole tensor, then the scale s = fp8_max / amax, casts to FP8, and multiplies back on descale — but a single scale must cover the entire tensor, so one outlier stretches the scale and tiles all smaller values toward zero. Blockwise FP8 (popularized by DeepSeek-V3, 2024) fixes that with local scales: 1D 128-element tiles for activations and gradients, 2D 128×128 blocks for weights, each with an FP32 scale. MXFP8 on Blackwell (2024) narrows it further to 1×32 micro-blocks with E8M0 power-of-two scales and native scaled-MMA in the Tensor Core. The contracted-dimension rule pins the tile geometry so one scale is constant along the sum axis of a matmul. Memory overhead across the three recipes is within ~3% of each other: per-tensor ≈ nm bytes, blockwise ≈ nm (weights, tie with FP32), MXFP8 ≈ nm + nm/32. On Hopper, blockwise FP8/E4M3 weight tiles are 128×128; on Blackwell, the microscaled tiles are 1×32 (E8M0) for MXFP8 and hierarchically scaled (E4M3 block + FP32 global) for NVFP4.

## Deep reads

### Source 1: https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html — NVIDIA Transformer Engine docs (v2.20.2)
**URL:** https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html
- "The FP8 datatype, introduced in Hopper architecture, is actually 2 distinct datatypes: E4M3 – consists of 1 sign bit, 4 exponent bits and 3 bits of mantissa. It can store values up to +/-448 and nan. E5M2 – consists of 1 sign bit, 5 exponent bits and 2 bits of mantissa. It can store values up to +/-57344, +/- inf and nan."
- "By default, Transformer Engine uses a hybrid approach: Forward pass – activations and weights require more precision, so E4M3 datatype is used to store them. Backward pass – gradients are less susceptible to precision loss but require higher dynamic range, so E5M2 datatype is preferred."
- "FP8 Current Scaling recipe uses one FP32 scale factor per tensor. The representation of a tensor element x in FP8 precision is given by: x = x_fp8 * s."
- "Quantization to FP8 consists of 3 steps: 1. Computation of the absolute maximum value of the tensor – we refer to it as amax. 2. Applying the scaling factor of fp8_max / amax to the tensor, to fit it into the FP8 range. 3. Casting into the respective FP8 format using Round To Nearest Even (RTNE)."
- "On Ada and Hopper, the backward pass requires a transposed FP8 tensor. The columnwise layout is physically different from the rowwise layout... Blackwell and later: Blackwell hardware supports multiple GEMM layouts natively, eliminating the need for explicit transposes."

### Source 2: https://arkadii.be/blog/fp8-quantization-in-llm-pretraining — Arkadii Bessonov (27 Jun 2026)
**URL:** https://arkadii.be/blog/fp8-quantization-in-llm-pretraining
- "FP8 has had hardware support since Hopper (2022), the first NVIDIA tensor core that could load FP8 operands and run the matmul directly on dedicated FP8 paths, at roughly twice the BF16 throughput."
- "Per-tensor's outlier fragility is what motivates the next step: an outlier then stretches only its own block's scale, and the rest of the tensor keeps its dynamic range intact. The approach became popular after the DeepSeek-V3 technical report."
- "The key rule for picking a tile geometry: the scale should be constant across the contracted dimension of the matmul."
- "Per-tensor is in theory the least stable (one scale has to cover every value in the tensor), but it's still used by modern LLMs (e.g. Microsoft's MAI-Thinking 1) because (a) LLMs tend to be more robust to this extra quantization noise than the theory suggests, (b) the recipe is much simpler to implement."
- "MXFP8 (1×32 microblocks with E8M0 power-of-two scales). The scale snaps to a power of two, so we have to round up to the next 2^k to avoid clipping. In the worst case the value is up to a factor of two larger than the ideal."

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
