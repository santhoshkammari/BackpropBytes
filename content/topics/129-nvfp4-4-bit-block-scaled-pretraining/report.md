# 129 — NVFP4 (2025) — 4-bit block-scaled pretraining matching BF16 at 12B/10T tokens

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

NVFP4 is NVIDIA's 4-bit pretraining recipe (arXiv:2509.25149v2, 2025). Every element is encoded as E2M1 (1 sign, 2 exponent, 1 mantissa, one of ±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6) and each block of 16 consecutive elements shares an FP8 E4M3 scale; a second FP32 per-tensor scale sits on top and sites the E4M3 blocks in range. It makes three changes to the MXFP4 baseline: block size 32 → 16, E8M0 power-of-two scales → E4M3 fractional scales, plus a per-tensor FP32 scale. Quantizing every linear-layer GEMM to NVFP4 with defaults diverges early — four techniques are required for convergence: selective high precision (the first 2 and final 8 of 62 linear layers on the 12B model stay in BF16, ~16% of layers), 16×16 Random Hadamard Transforms (RHT) on Wgrad inputs to smooth outliers, 2D 16×16 block scaling for weights so forward and backward use the same quantized representation, and stochastic rounding applied only to gradients (it is detrimental on forward tensors). It was validated on a 12B Hybrid Mamba-Transformer (62 blocks, hidden dim 5120, FFN dim 20480) on 10 trillion tokens: the validation loss stays within 1% of the FP8 baseline during the stable phase, and at downstream evaluation MMLU Pro 62.58% vs FP8's 62.62%. On Blackwell: FP4 GEMMs run at 4× BF16 throughput on GB200 and 6× on GB300; operand memory is approximately halved compared to FP8. On an 8B hybrid Mamba-Transformer on 1T tokens, NVFP4 reached 1.5% relative loss error vs BF16 vs MXFP4's 2.5% — MXFP4 needed 1.36T tokens (36% more) to catch up.

## Deep reads

### Source 1: https://developer.nvidia.com/blog/nvfp4-trains-with-precision-of-16-bit-and-speed-and-efficiency-of-4-bit — NVIDIA Developer Blog (Devleker, Ghodsian, Aug 2025)
**URL:** https://developer.nvidia.com/blog/nvfp4-trains-with-precision-of-16-bit-and-speed-and-efficiency-of-4-bit
- "NVFP4's micro-block scaling: each group of sixteen 4-bit elements shares a common scaling factor. By reducing the block size from 32 to 16 elements compared to MXFP4, NVFP4 minimizes the influence of outliers and enables more precise scaling."
- "NVFP4 uses higher-precision E4M3 scale factors with additional mantissa bits" (vs MXFP4's power-of-two E8M0).
- "Applying Hadamard transforms to GEMM inputs helps reshape their distribution to be more Gaussian-like, which smooths outliers and makes tensors easier to represent accurately."
- "Stochastic rounding... ensures that gradients are rounded up or down randomly, with probabilities proportional to how close a number lies between two representable values. This step is essential for reducing rounding bias, maintaining gradient flow during training."
- "We then successfully trained this same 12B model from scratch using NVFP4, demonstrating that this new low-precision format can support full pretraining at trillion-token scale. The NVFP4 run exhibited stable convergence without the training instabilities or divergence issues that typically plague ultra-low precision training."
- "Figure 4 illustrates that across all domains, NVFP4 matches the performance of FP8."
- "Blackwell was the first architecture from NVIDIA to natively support FP4 formats. The massive FP4 FLOPs throughput on GB200 and GB300 enables efficient 4-bit training... a 7x speedup over the Hopper generation."

### Source 2: https://www.marktechpost.com/2026/05/18/nvidia-introduces-a-4-bit-pretraining-methodology-using-nvfp4-validated-on-a-12b-hybrid-mamba-transformer-at-10t-token-horizon — MarkTechPost (Asif Razzaq, May 2026)
**URL:** https://www.marktechpost.com/2026/05/18/nvidia-introduces-a-4-bit-pretraining-methodology-using-nvfp4-validated-on-a-12b-hybrid-mamba-transformer-at-10t-token-horizon
- "NVFP4 changes three things. First, the block size drops from 32 to 16 elements. Second, block scale factors are stored in E4M3 rather than UE8M0... Third, NVFP4 adds a second scaling level: an FP32 per-tensor scale."
- "The four techniques required for convergence: Selective high precision (~16% of linear layers in BF16, final 8 blocks of 62), Random Hadamard Transforms (16×16) on Wgrad inputs, 2D block scaling for weights (16×16, so forward and backward see the same quantized weights), and stochastic rounding on gradients (detrimental on forward tensors)."
- "NVFP4 validation loss stays within 1% of the FP8 baseline during the stable phase and widens to slightly above 1.5% during decay."
- "The research team also documents a precision-switching technique: transitioning the forward pass from NVFP4 to BF16 starting at 8.2T tokens (about 18% of the schedule) reduced relative loss error from 1.5% to 0.5%."
- "On an 8B hybrid Mamba-Transformer trained on 1T tokens, NVFP4 reached a relative loss error of about 1.5% versus BF16, while MXFP4 stayed near 2.5%. To close the gap, MXFP4 required 1.36T tokens to match the NVFP4 1T-token loss — a 36% token overhead."
- "MMLU-Pro 62.58% vs 62.62% for the FP8 baseline."

### Source 3: https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html — NVIDIA Transformer Engine docs (v2.20.2)
**URL:** https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html
- "The NVFP4 datatype consists of 1 sign bit, 2 exponent bits, and 1 mantissa bit (E2M1). It can represent values of magnitude up to +/- 6."
- "The representation of an NVFP4 tensor element x is given by: x = x_e2m1 * s_block * s_global. s_block is a local FP8 E4M3 scaling factor shared by a block of 16 consecutive elements. s_global is a global FP32 scaling factor applied to the entire tensor."
- "Global scale: s_global = global_amax / (fp8_max * fp4_max) = global_amax / (448.0 * 6.0). Block scale: s_block = (block_amax / fp4_max) / s_global."
- "By default, NVFP4 uses 2D scaling for weights and 1D scaling for activations and gradients."
- "Stochastic rounding... each scaled value is probabilistically rounded to one of the two nearest representable NVFP4 values. The probability of rounding to a given value is inversely proportional to the distance to that value, which ensures that the expected value of the quantized tensor equals the original value, eliminating systematic quantization bias during training."
- "Random Hadamard Transform (RHT) applies an orthogonal rotation to the tensor before quantization, smoothing outliers in the tensor distributions. RHT is applied to columnwise quantization of inputs and gradients, which are operands for the wgrad GEMM."
- "Supported devices: Training — SM 10.0, SM 10.3; Inference — SM 10.0+" (Blackwell and later).

## The single fact

**NVFP4 trains 4-bit at frontier scale: E2M1 elements split into 16-element blocks with E4M3 scales and a global FP32 scale, four stability techniques, validated on 12B/10T with validation loss within 1% and MMLU Pro 62.58% vs FP8's 62.62%.**

## Source list

1. `nvidia-dev-nvfp4.md` — NVIDIA Developer Blog: format, four techniques, 12B/10T validation
2. `marktechpost-nvfp4.md` — MarkTechPost: paper summary, benchmarks, MXFP4 comparison
3. `nvidia-te-nvfp4.md` — NVIDIA Transformer Engine docs: data format, scaling computation, stochastic rounding, RHT
