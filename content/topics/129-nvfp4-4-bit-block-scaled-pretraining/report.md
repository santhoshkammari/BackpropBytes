# 129 — NVFP4 (2025) — 4-bit block-scaled pretraining matching BF16 at 12B/10T tokens

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

NVFP4 is NVIDIA's 4-bit pretraining recipe (arXiv:2509.25149v2, 2025). Every element is encoded as E2M1 (1 sign, 2 exponent, 1 mantissa, one of ±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6) and each block of 16 consecutive elements shares an FP8 E4M3 scale; a second FP32 per-tensor scale sits on top and sites the E4M3 blocks in range. It makes three changes to the MXFP4 baseline: block size 32 → 16, E8M0 power-of-two scales → E4M3 fractional scales, plus a per-tensor FP32 scale. Quantizing every linear-layer GEMM to NVFP4 with defaults diverges early — four techniques are required for convergence: selective high precision (the first 2 and final 8 of 62 linear layers on the 12B model stay in BF16, ~16% of layers), 16×16 Random Hadamard Transforms (RHT) on Wgrad inputs to smooth outliers, 2D 16×16 block scaling for weights so forward and backward use the same quantized representation, and stochastic rounding applied only to gradients (it is detrimental on forward tensors). It was validated on a 12B Hybrid Mamba-Transformer (62 blocks, hidden dim 5120, FFN dim 20480) on 10 trillion tokens: the validation loss stays within 1% of the FP8 baseline during the stable phase, and at downstream evaluation MMLU Pro 62.58% vs FP8's 62.62%. On Blackwell: FP4 GEMMs run at 4× BF16 throughput on GB200 and 6× on GB300; operand memory is approximately halved compared to FP8. On an 8B hybrid Mamba-Transformer on 1T tokens, NVFP4 reached 1.5% relative loss error vs BF16 vs MXFP4's 2.5% — MXFP4 needed 1.36T tokens (36% more) to catch up.

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="MXFP4 gives a block of 32 four-bit values one power-of-two E8M0 scale. NVFP4 uses blocks of 16 values, each with an E4M3 scale, plus one FP32 scale for the whole tensor."><title>MXFP4 gives a block of 32 four-bit values one power-of-two E8M0 scale. NVFP4 uses blocks of 16 values, each with an E4M3 scale, plus one FP32 scale for the whole tensor.</title><desc>NVFP4 halves the block to 16 values, gives each block a finer E4M3 scale, and adds one FP32 scale on top.</desc>
<text class="h" x="20" y="22">MXFP4: one block of 32 values</text>
<rect class="bx" x="20" y="32" width="11" height="22"/>
<rect class="bx" x="31" y="32" width="11" height="22"/>
<rect class="bx" x="42" y="32" width="11" height="22"/>
<rect class="bx" x="53" y="32" width="11" height="22"/>
<rect class="bx" x="64" y="32" width="11" height="22"/>
<rect class="bx" x="75" y="32" width="11" height="22"/>
<rect class="bx" x="86" y="32" width="11" height="22"/>
<rect class="bx" x="97" y="32" width="11" height="22"/>
<rect class="bx" x="108" y="32" width="11" height="22"/>
<rect class="bx" x="119" y="32" width="11" height="22"/>
<rect class="bx" x="130" y="32" width="11" height="22"/>
<rect class="bx" x="141" y="32" width="11" height="22"/>
<rect class="bx" x="152" y="32" width="11" height="22"/>
<rect class="bx" x="163" y="32" width="11" height="22"/>
<rect class="bx" x="174" y="32" width="11" height="22"/>
<rect class="bx" x="185" y="32" width="11" height="22"/>
<rect class="bx" x="196" y="32" width="11" height="22"/>
<rect class="bx" x="207" y="32" width="11" height="22"/>
<rect class="bx" x="218" y="32" width="11" height="22"/>
<rect class="bx" x="229" y="32" width="11" height="22"/>
<rect class="bx" x="240" y="32" width="11" height="22"/>
<rect class="bx" x="251" y="32" width="11" height="22"/>
<rect class="bx" x="262" y="32" width="11" height="22"/>
<rect class="bx" x="273" y="32" width="11" height="22"/>
<rect class="bx" x="284" y="32" width="11" height="22"/>
<rect class="bx" x="295" y="32" width="11" height="22"/>
<rect class="bx" x="306" y="32" width="11" height="22"/>
<rect class="bx" x="317" y="32" width="11" height="22"/>
<rect class="bx" x="328" y="32" width="11" height="22"/>
<rect class="bx" x="339" y="32" width="11" height="22"/>
<rect class="bx" x="350" y="32" width="11" height="22"/>
<rect class="bx" x="361" y="32" width="11" height="22"/>
<text class="s" x="382" y="47">32 × E2M1</text>
<path class="ln" d="M20,58 V64 H372 V58"/>
<rect class="bx" x="106" y="70" width="180" height="24" rx="4"/>
<text class="s" x="196" y="86" text-anchor="middle">E8M0 scale (power of 2)</text>
<text class="h" x="20" y="126">NVFP4: two blocks of 16 values</text>
<rect class="bxa" x="20" y="136" width="11" height="22"/>
<rect class="bxa" x="31" y="136" width="11" height="22"/>
<rect class="bxa" x="42" y="136" width="11" height="22"/>
<rect class="bxa" x="53" y="136" width="11" height="22"/>
<rect class="bxa" x="64" y="136" width="11" height="22"/>
<rect class="bxa" x="75" y="136" width="11" height="22"/>
<rect class="bxa" x="86" y="136" width="11" height="22"/>
<rect class="bxa" x="97" y="136" width="11" height="22"/>
<rect class="bxa" x="108" y="136" width="11" height="22"/>
<rect class="bxa" x="119" y="136" width="11" height="22"/>
<rect class="bxa" x="130" y="136" width="11" height="22"/>
<rect class="bxa" x="141" y="136" width="11" height="22"/>
<rect class="bxa" x="152" y="136" width="11" height="22"/>
<rect class="bxa" x="163" y="136" width="11" height="22"/>
<rect class="bxa" x="174" y="136" width="11" height="22"/>
<rect class="bxa" x="185" y="136" width="11" height="22"/>
<rect class="bxa" x="204" y="136" width="11" height="22"/>
<rect class="bxa" x="215" y="136" width="11" height="22"/>
<rect class="bxa" x="226" y="136" width="11" height="22"/>
<rect class="bxa" x="237" y="136" width="11" height="22"/>
<rect class="bxa" x="248" y="136" width="11" height="22"/>
<rect class="bxa" x="259" y="136" width="11" height="22"/>
<rect class="bxa" x="270" y="136" width="11" height="22"/>
<rect class="bxa" x="281" y="136" width="11" height="22"/>
<rect class="bxa" x="292" y="136" width="11" height="22"/>
<rect class="bxa" x="303" y="136" width="11" height="22"/>
<rect class="bxa" x="314" y="136" width="11" height="22"/>
<rect class="bxa" x="325" y="136" width="11" height="22"/>
<rect class="bxa" x="336" y="136" width="11" height="22"/>
<rect class="bxa" x="347" y="136" width="11" height="22"/>
<rect class="bxa" x="358" y="136" width="11" height="22"/>
<rect class="bxa" x="369" y="136" width="11" height="22"/>
<text class="s" x="390" y="151">32 × E2M1</text>
<path class="ln" d="M20,162 V168 H196 V162"/>
<path class="ln" d="M204,162 V168 H380 V162"/>
<rect class="bxa" x="62" y="174" width="92" height="24" rx="4"/>
<text class="s" x="108" y="190" text-anchor="middle">E4M3 scale</text>
<rect class="bxa" x="246" y="174" width="92" height="24" rx="4"/>
<text class="s" x="292" y="190" text-anchor="middle">E4M3 scale</text>
<rect class="bx" x="20" y="210" width="360" height="26" rx="4"/>
<text class="s" x="200" y="227" text-anchor="middle">+ 1 FP32 scale for the whole tensor</text>
<text class="mono" x="200" y="262" text-anchor="middle">x = x_e2m1 × s_block × s_global</text>
</svg>
<figcaption>NVFP4 halves the block to 16 values, gives each block a finer E4M3 scale, and adds one FP32 scale on top.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="The eight E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4 and 6 on a number line. Stochastic rounding sends 2.4 to 2 with chance 0.6 and to 3 with chance 0.4, so the average stays 2.4."><title>The eight E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4 and 6 on a number line. Stochastic rounding sends 2.4 to 2 with chance 0.6 and to 3 with chance 0.4, so the average stays 2.4.</title><desc>E2M1 holds only eight magnitudes; stochastic rounding picks the nearer neighbour more often, so the average is not biased.</desc>
<defs><marker id="d135m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">E2M1 magnitudes (sign bit adds ±)</text>
<path class="ln" d="M36,56 H436"/>
<circle class="fa" cx="40" cy="56" r="4"/>
<text class="s" x="40" y="78" text-anchor="middle">0</text>
<circle class="fa" cx="72.5" cy="56" r="4"/>
<text class="s" x="72.5" y="78" text-anchor="middle">0.5</text>
<circle class="fa" cx="105" cy="56" r="4"/>
<text class="s" x="105" y="78" text-anchor="middle">1</text>
<circle class="fa" cx="137.5" cy="56" r="4"/>
<text class="s" x="137.5" y="78" text-anchor="middle">1.5</text>
<circle class="fa" cx="170" cy="56" r="4"/>
<text class="s" x="170" y="78" text-anchor="middle">2</text>
<circle class="fa" cx="235" cy="56" r="4"/>
<text class="s" x="235" y="78" text-anchor="middle">3</text>
<circle class="fa" cx="300" cy="56" r="4"/>
<text class="s" x="300" y="78" text-anchor="middle">4</text>
<circle class="fa" cx="430" cy="56" r="4"/>
<text class="s" x="430" y="78" text-anchor="middle">6</text>
<text class="s m" x="240" y="104" text-anchor="middle">gaps grow: 0.5, then 1, then 2</text>
<text class="h" x="20" y="140">Stochastic rounding of 2.4</text>
<path class="ln" d="M80,210 H400"/>
<circle class="fa" cx="80" cy="210" r="4"/><circle class="fa" cx="400" cy="210" r="4"/>
<circle class="fw" cx="208" cy="210" r="5"/>
<path class="la" d="M205,203 Q143,166 86,204" marker-end="url(#d135m)"/>
<path class="la" d="M211,203 Q305,156 394,204" marker-end="url(#d135m)"/>
<text class="s ac" x="143" y="174" text-anchor="middle">p = 0.6</text>
<text class="s ac" x="305" y="166" text-anchor="middle">p = 0.4</text>
<text class="s" x="80" y="232" text-anchor="middle">2</text>
<text class="s wa" x="208" y="232" text-anchor="middle">2.4</text>
<text class="s" x="400" y="232" text-anchor="middle">3</text>
<text class="s mono" x="240" y="262" text-anchor="middle">mean = 0.6·2 + 0.4·3 = 2.4 (no bias)</text>
</svg>
<figcaption>E2M1 holds only eight magnitudes; stochastic rounding picks the nearer neighbour more often, so the average is not biased.</figcaption>
</figure>

### Source 2: https://www.marktechpost.com/2026/05/18/nvidia-introduces-a-4-bit-pretraining-methodology-using-nvfp4-validated-on-a-12b-hybrid-mamba-transformer-at-10t-token-horizon — MarkTechPost (Asif Razzaq, May 2026)
**URL:** https://www.marktechpost.com/2026/05/18/nvidia-introduces-a-4-bit-pretraining-methodology-using-nvfp4-validated-on-a-12b-hybrid-mamba-transformer-at-10t-token-horizon
- "NVFP4 changes three things. First, the block size drops from 32 to 16 elements. Second, block scale factors are stored in E4M3 rather than UE8M0... Third, NVFP4 adds a second scaling level: an FP32 per-tensor scale."
- "The four techniques required for convergence: Selective high precision (~16% of linear layers in BF16, final 8 blocks of 62), Random Hadamard Transforms (16×16) on Wgrad inputs, 2D block scaling for weights (16×16, so forward and backward see the same quantized weights), and stochastic rounding on gradients (detrimental on forward tensors)."
- "NVFP4 validation loss stays within 1% of the FP8 baseline during the stable phase and widens to slightly above 1.5% during decay."
- "The research team also documents a precision-switching technique: transitioning the forward pass from NVFP4 to BF16 starting at 8.2T tokens (about 18% of the schedule) reduced relative loss error from 1.5% to 0.5%."
- "On an 8B hybrid Mamba-Transformer trained on 1T tokens, NVFP4 reached a relative loss error of about 1.5% versus BF16, while MXFP4 stayed near 2.5%. To close the gap, MXFP4 required 1.36T tokens to match the NVFP4 1T-token loss — a 36% token overhead."
- "MMLU-Pro 62.58% vs 62.62% for the FP8 baseline."

<figure class="dg">
<svg viewBox="0 0 480 264" role="img" aria-label="Of the 62 blocks of the 12B model, the first 2 and the last 8 stay in BF16 and the middle 52 use NVFP4. On the 10T token run, the forward pass switches to BF16 at 8.2T tokens, which cut relative loss error from 1.5% to 0.5%."><title>Of the 62 blocks of the 12B model, the first 2 and the last 8 stay in BF16 and the middle 52 use NVFP4. On the 10T token run, the forward pass switches to BF16 at 8.2T tokens, which cut relative loss error from 1.5% to 0.5%.</title><desc>Only the middle 52 of 62 blocks run in NVFP4; switching the forward pass to BF16 for the last 1.8T tokens cuts the loss gap.</desc>
<text class="h" x="20" y="22">12B model: 62 blocks, first to last</text>
<rect class="bx" x="23" y="34" width="14" height="34"/>
<rect class="bxa" x="37" y="34" width="364" height="34"/>
<rect class="bx" x="401" y="34" width="56" height="34"/>
<text x="219" y="56" text-anchor="middle">52 blocks in NVFP4</text>
<path class="ln" d="M30,68 V78"/>
<text class="s" x="23" y="94">first 2: BF16</text>
<path class="ln" d="M429,68 V78"/>
<text class="s" x="457" y="94" text-anchor="end">last 8: BF16</text>
<text class="s ac" x="240" y="120" text-anchor="middle">10 of 62 ≈ 16% stay in BF16</text>
<text class="h" x="20" y="160">10T tokens: forward pass switch</text>
<rect class="bxa" x="23" y="172" width="356" height="32"/>
<text x="201.0" y="193" text-anchor="middle">NVFP4</text>
<rect class="bx" x="379" y="172" width="78" height="32"/>
<text class="s" x="418.0" y="192" text-anchor="middle">BF16 fwd</text>
<text class="s" x="23" y="222">0</text>
<text class="s" x="379" y="222" text-anchor="middle">8.2T</text>
<text class="s" x="457" y="222" text-anchor="end">10T</text>
<text class="s ok" x="240" y="250" text-anchor="middle">relative loss error: 1.5% → 0.5%</text>
</svg>
<figcaption>Only the middle 52 of 62 blocks run in NVFP4; switching the forward pass to BF16 for the last 1.8T tokens cuts the loss gap.</figcaption>
</figure>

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
