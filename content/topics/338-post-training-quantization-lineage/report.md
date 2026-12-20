# 338 — Post-training quantization lineage: GGUF, AWQ, GPTQ, FP8, NVFP4 (2022–)

**Part:** Large Language Models
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Post-training quantization (PTQ) compresses a model that has already finished training: each weight, and sometimes each activation, is stored in 8 or 4 bits instead of 16, guided by a small calibration set and a few GPU-hours, never a full retraining run. The field is a lineage of answers to one question: where do you put the quantization error? Round-to-nearest puts it wherever it lands. SmoothQuant moves activation outliers into the weights with an exactly equivalent rescaling, so INT8 can quantize both sides. GPTQ measures the error in the layer's output and lets a second-order approximation of the Hessian push each column's rounding error into the columns not yet quantized. AWQ notices that the weights worth protecting are the ones that multiply large activations, and scales those channels instead of storing them in mixed precision. GGUF is not an algorithm but a container plus a zoo of block formats (legacy `Q4_0`, k-quants such as `Q4_K`, importance-matrix i-quants), which is why one file carries both metadata and mmap-ready tensors. VPTQ pushes scalar blocks to their limit and switches to vector codebooks at 2 bits. FP8 and NVFP4 are the hardware-float branch: E4M3/E5M2 with per-tensor or block scales on Hopper, then E2M1 micro-blocks with E4M3 and FP32 scales on Blackwell. The five formats in the title are the practical spine: GGUF for CPU and edge, AWQ and GPTQ for 4-bit weight-only GPU serving, FP8 for 8-bit weights and activations, NVFP4 for 4-bit weights and activations.

## The problem PTQ solves

A transformer layer computes `Y = W X`. We store `W` in fewer bits, but the model only cares about `Y`. So the right objective is not `‖W − Ŵ‖²` but the output error `‖W X − Ŵ X‖²` over a calibration set of inputs. Everything that separates the methods below is a choice about how to approximate that objective cheaply and how to spend the bit budget:

- **Granularity**: one scale for the whole tensor (per-tensor), one per output channel (per-channel), or one per group of `G` consecutive weights. A 16-bit scale per 32 weights already costs 0.5 bit per weight; per 128 it costs 0.125.
- **Which tensors**: weight-only (`W4A16`) leaves activations in 16 bits, so only the weights move and the matmul still runs in 16-bit. Weight and activation (`W8A8`, `W4A4`) needs kernels and hardware that consume the low-bit type directly.
- **How the rounding is chosen**: round-to-nearest is free; GPTQ and AWQ spend calibration compute to do better.
- **When**: PTQ after training, or quantization-aware training (QAT) with fake quantization in the forward pass.

The scaling result that motivates the whole 4-bit era: in more than 35,000 zero-shot experiments from 19M to 176B parameters, 4-bit precision was almost universally optimal for total model bits and accuracy (Dettmers & Zettlemoyer, arXiv:2212.09720). Smaller models lose more accuracy at the same bit width, and the only reliable improvements were a small block size and the numeric data type.

## Scale, zero point, granularity

Affine quantization maps a real interval onto the integers a low-bit type can hold:

`x ≈ s · (q − z)`, with `q = round(x / s) + z`

`s` is the scale, `z` the zero point (0 for symmetric quantization, where the grid is centered on zero). In symmetric int4, `q ∈ [−7, 7]` if you keep the sign symmetric, or `[−8, 7]` if you use all 16 codes. The scale is set from the observed maximum: `s = max|w| / qmax`.

A concrete example used in the diagram: `w = [−0.7, −0.24, 0, 0.34, 0.66]`, so `max|w| = 0.7` and `s = 0.1` with `qmax = 7`. Rounding gives `q = [−7, −2, 0, 3, 7]`, dequantized `ŵ = [−0.7, −0.2, 0, 0.3, 0.7]`, and errors `[0, 0.04, 0, 0.04, 0.04]`. Round-to-nearest is guaranteed to be within `s/2 = 0.05` per weight.

<figure class="dg">
<svg viewBox="0 0 500 270" role="img" aria-label="The values minus 0.7, minus 0.24, 0, 0.34 and 0.66 share one scale of 0.1. They round to the 4-bit codes minus 7, minus 2, 0, 3 and 7, which decode to minus 0.7, minus 0.2, 0, 0.3 and 0.7, with errors 0, 0.04, 0, 0.04 and 0.04.">
<defs><marker id="p338am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Affine quantization: x ≈ s · q</text>
<text class="s m" x="20" y="44">one scale for the tensor: s = max|w| / 7 = 0.7 / 7 = 0.1</text>
<text class="s m" x="20" y="78">w</text>
<rect class="bx" x="110" y="60" width="66" height="28"/><text class="s mono" x="143" y="79" text-anchor="middle">−0.7</text>
<rect class="bx" x="184" y="60" width="66" height="28"/><text class="s mono" x="217" y="79" text-anchor="middle">−0.24</text>
<rect class="bx" x="258" y="60" width="66" height="28"/><text class="s mono" x="291" y="79" text-anchor="middle">0</text>
<rect class="bx" x="332" y="60" width="66" height="28"/><text class="s mono" x="365" y="79" text-anchor="middle">0.34</text>
<rect class="bx" x="406" y="60" width="66" height="28"/><text class="s mono" x="439" y="79" text-anchor="middle">0.66</text>
<path class="ln" d="M143,88 V110" marker-end="url(#p338am)"/>
<path class="ln" d="M217,88 V110" marker-end="url(#p338am)"/>
<path class="ln" d="M291,88 V110" marker-end="url(#p338am)"/>
<path class="ln" d="M365,88 V110" marker-end="url(#p338am)"/>
<path class="ln" d="M439,88 V110" marker-end="url(#p338am)"/>
<text class="s m" x="20" y="130">q</text>
<rect class="bxa" x="110" y="112" width="66" height="28"/><text class="s mono" x="143" y="131" text-anchor="middle">−7</text>
<rect class="bxa" x="184" y="112" width="66" height="28"/><text class="s mono" x="217" y="131" text-anchor="middle">−2</text>
<rect class="bxa" x="258" y="112" width="66" height="28"/><text class="s mono" x="291" y="131" text-anchor="middle">0</text>
<rect class="bxa" x="332" y="112" width="66" height="28"/><text class="s mono" x="365" y="131" text-anchor="middle">3</text>
<rect class="bxa" x="406" y="112" width="66" height="28"/><text class="s mono" x="439" y="131" text-anchor="middle">7</text>
<path class="ln" d="M143,140 V162" marker-end="url(#p338am)"/>
<path class="ln" d="M217,140 V162" marker-end="url(#p338am)"/>
<path class="ln" d="M291,140 V162" marker-end="url(#p338am)"/>
<path class="ln" d="M365,140 V162" marker-end="url(#p338am)"/>
<path class="ln" d="M439,140 V162" marker-end="url(#p338am)"/>
<text class="s m" x="20" y="182">ŵ = s·q</text>
<rect class="bx" x="110" y="164" width="66" height="28"/><text class="s mono" x="143" y="183" text-anchor="middle">−0.7</text>
<rect class="bx" x="184" y="164" width="66" height="28"/><text class="s mono" x="217" y="183" text-anchor="middle">−0.2</text>
<rect class="bx" x="258" y="164" width="66" height="28"/><text class="s mono" x="291" y="183" text-anchor="middle">0</text>
<rect class="bx" x="332" y="164" width="66" height="28"/><text class="s mono" x="365" y="183" text-anchor="middle">0.3</text>
<rect class="bx" x="406" y="164" width="66" height="28"/><text class="s mono" x="439" y="183" text-anchor="middle">0.7</text>
<text class="s m" x="20" y="212">error</text>
<text class="s m" x="143" y="212" text-anchor="middle">0</text>
<text class="s wa" x="217" y="212" text-anchor="middle">0.04</text>
<text class="s m" x="291" y="212" text-anchor="middle">0</text>
<text class="s wa" x="365" y="212" text-anchor="middle">0.04</text>
<text class="s wa" x="439" y="212" text-anchor="middle">0.04</text>
<text class="s m" x="20" y="244">round to nearest: each error is at most s/2 = 0.05</text>
<text class="s m" x="20" y="262">asymmetric adds a zero point: x = s · (q − z)</text>
</svg>
<figcaption>One scale maps the whole tensor onto the 16 int4 codes; the rounding error is bounded by half a step.</figcaption>
</figure>

## The lineage at a glance

The order of the lineage is not the order of the ideas but the order of what hardware made cheap:

- **2022** — INT8 (SmoothQuant, W8A8) and weight-only 4-bit (GPTQ) both land, on top of the insight that activations, not weights, are hard to quantize.
- **2023** — AWQ protects the 1% salient channels instead of the whole tensor; llama.cpp's GGUF k-quants make 4-bit weight files the default for local inference.
- **2024** — FP8 with hardware support becomes the serving default on Hopper; DeepSeek-V3 popularizes blockwise FP8 scales; VPTQ shows 2-bit vector codebooks beating 2-bit scalar.
- **2025** — Blackwell's microscaled 4-bit formats (MXFP4, then NVFP4 with finer blocks and E4M3 scales) push 4-bit to weights and activations with FP8-level accuracy.

<figure class="dg">
<svg viewBox="0 0 500 330" role="img" aria-label="Timeline: 2022 GPTQ 3 to 4 bit weights and SmoothQuant 8-bit weights and activations; 2023 AWQ and GGUF k-quants; 2024 FP8 serving, blockwise FP8 and VPTQ 2-bit; 2025 MXFP4 and NVFP4.">
<text class="h" x="20" y="22">The PTQ lineage: each step buys bits back</text>
<line class="ln" x1="86" y1="46" x2="86" y2="300"/>
<circle class="fa" cx="86" cy="66" r="5"/>
<text class="s mono" x="20" y="71">2022</text>
<rect class="bx" x="104" y="40" width="380" height="52" rx="5"/>
<text x="116" y="61">Second-order and outlier-aware INT</text>
<text class="s m" x="116" y="79">GPTQ: 3–4 bit weights · SmoothQuant: W8A8</text>
<circle class="fa" cx="86" cy="131" r="5"/>
<text class="s mono" x="20" y="136">2023</text>
<rect class="bx" x="104" y="105" width="380" height="52" rx="5"/>
<text x="116" y="126">4-bit weight-only becomes practical</text>
<text class="s m" x="116" y="144">AWQ: protect 1% channels · GGUF k-quants</text>
<circle class="fa" cx="86" cy="196" r="5"/>
<text class="s mono" x="20" y="201">2024</text>
<rect class="bx" x="104" y="170" width="380" height="52" rx="5"/>
<text x="116" y="191">Hardware floats and vector codes</text>
<text class="s m" x="116" y="209">FP8 serving · blockwise FP8 · VPTQ 2-bit</text>
<circle class="fa" cx="86" cy="261" r="5"/>
<text class="s mono" x="20" y="266">2025</text>
<rect class="bx" x="104" y="235" width="380" height="52" rx="5"/>
<text x="116" y="256">Microscaled 4-bit</text>
<text class="s m" x="116" y="274">MXFP4: 32-value blocks · NVFP4: 16 + FP32</text>
<text class="s m" x="20" y="320">Weight-only comes first because it needs no new kernels; activations wait for hardware.</text>
</svg>
<figcaption>From INT8 with outlier tricks to 4-bit weights, then to 8-bit and 4-bit hardware floats.</figcaption>
</figure>

## SmoothQuant: move the outlier

Why weight-only came first: activations are much harder to quantize than weights. A few activation channels carry values orders of magnitude larger than the rest, and one per-tensor scale must cover them, so everything else collapses toward zero. SmoothQuant (Xiao et al., arXiv:2211.10438) makes an exactly equivalent transformation that shifts the difficulty from activations to weights:

`Y = (X · diag(s)⁻¹) · (diag(s) · W)`

The per-channel scale `s_j = max|X_j|^α / max|W_j|^(1−α)` (α = 0.5 is the usual balance) divides the j-th activation channel and multiplies the j-th weight column. The product is unchanged, but the activation range shrinks while the weight range grows, and weights tolerate quantization better. It is training-free and enables INT8 for both weights and activations (`W8A8`) on all matrix multiplications, with up to 1.56x speedup and 2x memory reduction, enough to serve a 530B model on a single node.

This is the template every later "outlier" method reuses: an equivalent per-channel rescaling, chosen from calibration statistics, before rounding.

## GPTQ: second-order error compensation

GPTQ (Frantar et al., arXiv:2210.17323) quantizes one layer at a time by solving

`argmin_Ŵ ‖W X − Ŵ X‖²`

over the calibration inputs `X`. Expanding gives a quadratic form with Hessian `H = 2 X Xᵀ`. The algorithm processes the weight matrix column by column. After rounding column `j`, it knows the error `e = (w_j − ŵ_j) / [H⁻¹]_jj`, and it updates every not-yet-quantized column `k > j`:

`w_k ← w_k − e · [H⁻¹]_kj`

So the rounding error of one column is deliberately spread into the columns that still have full precision, in proportion to how much each of them affects the layer output. `H⁻¹` comes from a Cholesky factorization, and the update is batched over blocks of columns. Two practical refinements: **grouping**, one scale per 128 columns, which limits how far an error can propagate and adds 16/128 = 0.125 bit per weight; and **act-order**, quantizing columns in order of decreasing `[H]_jj` so the most sensitive columns are rounded first. The paper reports quantizing a 175B-parameter model in about four GPU hours to 3 or 4 bits per weight with negligible accuracy degradation, and end-to-end speedups of 3.25x on an A100 and 4.5x on an A6000.

<figure class="dg">
<svg viewBox="0 0 500 290" role="img" aria-label="GPTQ rounds column 1 of the weight matrix, computes e equal to (w1 minus its rounded value) divided by h11 where h is the inverse Hessian, and subtracts e times h_k1 from columns 2, 3 and 4 before moving on.">
<defs><marker id="p338gm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">GPTQ: fix column 1, spread its error</text>
<text class="s m" x="20" y="44">H = 2XXᵀ from calibration inputs; h = H⁻¹</text>
<text class="s m" x="20" y="86">before</text>
<rect class="bx" x="90" y="66" width="76" height="40"/><text class="mono" x="128" y="91" text-anchor="middle">w1</text>
<rect class="bx" x="180" y="66" width="76" height="40"/><text class="mono" x="218" y="91" text-anchor="middle">w2</text>
<rect class="bx" x="270" y="66" width="76" height="40"/><text class="mono" x="308" y="91" text-anchor="middle">w3</text>
<rect class="bx" x="360" y="66" width="76" height="40"/><text class="mono" x="398" y="91" text-anchor="middle">w4</text>
<path class="ln" d="M128,106 V134" marker-end="url(#p338gm)"/>
<text class="s m" x="136" y="126">round</text>
<text class="s m" x="20" y="162">after</text>
<rect class="bxo" x="90" y="140" width="76" height="40"/><text class="mono" x="128" y="165" text-anchor="middle">ŵ1</text>
<rect class="bx" x="180" y="140" width="76" height="40"/><text class="s mono" x="218" y="165" text-anchor="middle">w2 − e·h21</text>
<rect class="bx" x="270" y="140" width="76" height="40"/><text class="s mono" x="308" y="165" text-anchor="middle">w3 − e·h31</text>
<rect class="bx" x="360" y="140" width="76" height="40"/><text class="s mono" x="398" y="165" text-anchor="middle">w4 − e·h41</text>
<text class="s mono" x="20" y="210">e = (w1 − ŵ1) / h11</text>
<text class="s mono" x="20" y="232">w_k ← w_k − e · h_k1    for k &gt; 1</text>
<text class="s m" x="20" y="258">then repeat for column 2, 3, 4 …</text>
<text class="s m" x="20" y="278">grouped: one scale per 128 columns · act-order: largest h_jj first</text>
</svg>
<figcaption>Rounding one column is not thrown away: it is subtracted from the columns that are still exact.</figcaption>
</figure>

## AWQ: activation-aware scaling

AWQ (Lin et al., arXiv:2306.00978) starts from a different observation: not all weights matter equally, and the ones that matter are the ones multiplied by large activations. Protecting only 1% of the salient channels removes most of the quantization error. The catch is that mixed-precision storage is hardware-hostile, so AWQ instead applies a per-channel scale `s` to those weight channels and the inverse to the corresponding activation channels: `Y = (X / s) · (W · s)`. The scale is chosen from activation statistics by a small grid search that minimizes output error, and no backpropagation or weight reconstruction is involved, so it does not overfit the calibration set.

A worked example: channel `j` has `X_j = 12.0` and `W_j = 0.023`, while the weight scale is `s_w = 0.01`. Rounding the weight gives `ŵ_j = 0.02`, so the channel output is `12 × 0.02 = 0.24` against the exact `12 × 0.023 = 0.276`. Scaling by `s = 4` first gives `W'_j = 0.092 → 0.09` and `X'_j = 3`, so the output is `3 × 0.09 = 0.27`, much closer to 0.276, because the weight now uses nine grid levels instead of two.

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="Channel j has a large activation 12.0 and a small weight 0.023. Rounding the weight at scale 0.01 gives 0.02 and output 0.24 instead of 0.276. Scaling the weight by 4 and the activation by one quarter gives 0.09 times 3, output 0.27.">
<defs><marker id="p338wm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">AWQ: scale salient channels, then round</text>
<text class="s m" x="20" y="46">protect 1% of channels: the ones with large |X|</text>
<text class="s m" x="20" y="76">activation X</text>
<rect class="bx" x="130" y="64" width="30" height="6"/>
<rect class="bx" x="170" y="64" width="30" height="6"/>
<rect class="bx" x="210" y="64" width="30" height="6"/>
<rect class="bxw" x="250" y="10" width="30" height="60"/>
<rect class="bx" x="290" y="64" width="30" height="6"/>
<rect class="bx" x="330" y="64" width="30" height="6"/>
<text class="s wa" x="265" y="84" text-anchor="middle">12.0 (channel j)</text>
<text class="s m" x="150" y="84" text-anchor="middle">1.0</text>
<text class="s m" x="310" y="84" text-anchor="middle">1.0</text>
<text class="s m" x="20" y="116">weight W</text>
<rect class="bx" x="130" y="104" width="30" height="26"/>
<rect class="bx" x="170" y="104" width="30" height="26"/>
<rect class="bx" x="210" y="104" width="30" height="26"/>
<rect class="bxw" x="250" y="104" width="30" height="26"/>
<rect class="bx" x="290" y="104" width="30" height="26"/>
<rect class="bx" x="330" y="104" width="30" height="26"/>
<text class="s wa" x="265" y="146" text-anchor="middle">w_j = 0.023</text>
<text class="s m" x="150" y="146" text-anchor="middle">other channels</text>
<path class="ln" d="M265,152 V178" marker-end="url(#p338wm)"/>
<text class="s" x="20" y="186">equivalent transform: W' = W · s, X' = X / s</text>
<rect class="bxw" x="20" y="200" width="210" height="62" rx="5"/>
<text class="s" x="32" y="220">no scale (s = 1)</text>
<text class="s mono" x="32" y="240">0.023 → 0.02, out 12 × 0.02 = 0.24</text>
<text class="s m" x="32" y="256">exact: 12 × 0.023 = 0.276</text>
<rect class="bxo" x="250" y="200" width="230" height="62" rx="5"/>
<text class="s" x="262" y="220">channel scale s = 4</text>
<text class="s mono" x="262" y="240">0.092 → 0.09, out 3 × 0.09 = 0.27</text>
<text class="s m" x="262" y="256">the weight now uses 9 levels, not 2</text>
<text class="s m" x="20" y="286">the product is unchanged; only the rounding error is</text>
</svg>
<figcaption>The same channel, before and after rescaling: a small weight gets more of the grid once its activation is divided down.</figcaption>
</figure>

## GGUF: a container and a family of block formats

GGUF is the file format of llama.cpp and ggml, and it is worth separating the two things people call "GGUF":

**The container.** A GGUF file is a header (magic `GGUF`, version, tensor count, metadata key-value count), a list of metadata key-value pairs (architecture, hyperparameters, tokenizer, context length), a list of tensor infos (name, dimensions, type code, offset), padding to the alignment (from `general.alignment`), and then the tensor data. Because the tensor data is aligned and described by offsets, it can be `mmap`-ed: the OS pages in only what is used, which is why a 70B file can start on a laptop. It is a single-file, extensible format: new metadata does not break old readers.

**The block formats.** Each tensor carries a `ggml_type` code. The legacy types such as `Q4_0` use blocks of 32 weights with one FP16 scale. The k-quants (llama.cpp PR #1684, 2023) use super-blocks: `Q4_K` packs 256 weights as 8 blocks of 32, each with a 6-bit scale and a 6-bit minimum, plus an FP16 super-scale and super-min. The bit arithmetic is exact:

- 4-bit quants: `256 × 4 = 1024` bits = 128 bytes
- super-scale and super-min: 2 + 2 bytes
- 8 packed 6-bit scales and 8 packed 6-bit mins: 12 bytes
- total 144 bytes per 256 weights = `1152 / 256` = **4.5 bits per weight**

The i-quants (`IQ2_*`, `IQ4_XS`, …) go further: they use an importance matrix computed from calibration data to decide which weights matter, and small codebooks instead of scalar grids. `Q4_K_M` is not a single type: it is a mixture that keeps most tensors at `Q4_K` but promotes some sensitive ones to `Q6_K`, which is why the Llama-3.1-8B file measures 4.8944 bits per weight rather than 4.5.

The practical numbers from the llama.cpp `quantize` README for Llama-3.1-8B (same machine, same prompt):

| Type | bits/weight | size (GiB) | generation t/s |
|---|---:|---:|---:|
| `Q2_K` | 3.1593 | 2.95 | 79.85 |
| `Q3_K_M` | 3.9960 | 3.74 | 71.68 |
| `Q4_K_M` | 4.8944 | 4.58 | 71.93 |
| `Q5_K_M` | 5.7036 | 5.33 | 67.23 |
| `Q6_K` | 6.5633 | 6.14 | 58.67 |
| `Q8_0` | 8.5008 | 7.95 | 50.93 |
| `F16` | 16.0005 | 14.96 | 29.17 |

Two things stand out: the size scales almost exactly with bits per weight, and generation speed is not monotonic in precision — `Q4_K_M` is about as fast as `Q2_K` here, because at 8B on this machine decoding is memory-bandwidth-bound and the kernel differences dominate. That is the general lesson: fewer bits buy memory first, speed only when the kernel and the hardware cooperate.

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="Q4_K packs 256 weights as eight blocks of 32. Each block has a 6-bit scale and a 6-bit minimum. The super-block has an FP16 scale and minimum. Total 144 bytes, which is 4.5 bits per weight.">
<text class="h" x="20" y="22">Q4_K: one super-block = 8 blocks × 32 weights</text>
<text class="s m" x="20" y="46">super-block header: d (FP16) + dmin (FP16) + 12 bytes of packed 6-bit scales and mins</text>
<rect class="bx" x="20" y="58" width="54" height="36"/><text class="s" x="47" y="80" text-anchor="middle">32</text>
<rect class="bx" x="78" y="58" width="54" height="36"/><text class="s" x="105" y="80" text-anchor="middle">32</text>
<rect class="bx" x="136" y="58" width="54" height="36"/><text class="s" x="163" y="80" text-anchor="middle">32</text>
<rect class="bx" x="194" y="58" width="54" height="36"/><text class="s" x="221" y="80" text-anchor="middle">32</text>
<rect class="bx" x="252" y="58" width="54" height="36"/><text class="s" x="279" y="80" text-anchor="middle">32</text>
<rect class="bx" x="310" y="58" width="54" height="36"/><text class="s" x="337" y="80" text-anchor="middle">32</text>
<rect class="bx" x="368" y="58" width="54" height="36"/><text class="s" x="395" y="80" text-anchor="middle">32</text>
<rect class="bx" x="426" y="58" width="54" height="36"/><text class="s" x="453" y="80" text-anchor="middle">32</text>
<text class="s m" x="20" y="116">each block, 32 four-bit weights:</text>
<rect class="bxa" x="20" y="126" width="460" height="28"/>
<text class="s mono" x="250" y="145" text-anchor="middle">4-bit quants (16 bytes) + 6-bit scale + 6-bit min</text>
<text class="h" x="20" y="186">The byte count</text>
<text class="s mono" x="20" y="210">128 B quants + 2 B d + 2 B dmin + 12 B scales/mins = 144 B</text>
<text class="s mono" x="20" y="232">144 B × 8 bits / 256 weights = 4.5 bits per weight</text>
<text class="s m" x="20" y="258">Q4_K_M mixes in Q6_K tensors: 4.8944 bpw on Llama-3.1-8B</text>
<text class="s m" x="20" y="282">compare Q8_0: 32 weights + one FP16 scale = 8.5 bits per weight</text>
</svg>
<figcaption>A k-quant is a two-level block: 32-weight blocks with 6-bit scales, grouped under one FP16 super-scale.</figcaption>
</figure>

## VPTQ: vector codebooks at 2 bits

Below about 3 bits, scalar grids run out of levels. VPTQ (Liu et al., arXiv:2409.17066) switches to vector quantization: weights are grouped into vectors, each vector is replaced by an index into a learned codebook, and the codebook entry is the stored approximation. The paper formulates the LLM VQ problem with second-order optimization, solves it with channel-independent updates, and adds a codebook initialization plus residual and outlier quantization. At 2 bits it reduces perplexity by 0.01–0.34 on LLaMA-2, 0.38–0.68 on Mistral-7B and 4.41–7.34 on LLaMA-3 versus prior state of the art, while using 10.4–18.6% of the quantization time and reaching 1.6–1.8x the inference throughput. The lesson is that the *shape* of the codebook (a vector, not a scalar) is the next degree of freedom after block size.

## FP8: the hardware float

INT8 quantization needs integer matmul hardware and careful handling of outliers. FP8 keeps the float shape and the hardware can multiply it directly: E4M3 (1 sign, 4 exponent, 3 mantissa; max ±448) for weights and activations in the forward pass, E5M2 (1 sign, 5 exponent, 2 mantissa; max ±57344, with IEEE infinities) for gradients in the backward pass, where range matters more than precision. The per-tensor recipe is three steps: take `amax` of the tensor, set `s = fp8_max / amax`, cast with round-to-nearest-even, and multiply by `s` on the way out. E4M3 has no infinity encoding and a single NaN pattern, which buys it one more exponent step of range.

On Hopper and later this is a native path: vLLM reports FP8 weight and activation quantization giving a 2x reduction in model memory and up to 1.6x throughput with minimal accuracy impact. `W8A8` FP8 needs compute capability 8.9 or newer (Ada, Hopper, Blackwell); Turing and Ampere can only do weight-only FP8 (`W8A16`) through Marlin kernels. Per-tensor scaling still breaks on outliers, which is why DeepSeek-V3 (2024) uses blockwise FP8: 128-element 1D tiles for activations and gradients, 128×128 2D blocks for weights, each with an FP32 scale. The tile geometry is chosen so one scale is constant along the contracted dimension of the matmul.

FP8 matters twice in this lineage: it is the serving format that made 8-bit mainstream, and it is the accuracy reference against which NVFP4 is measured.

## NVFP4 and MXFP4: microscaled 4-bit

The OCP microscaling family stores a block of low-bit values with one shared scale. MXFP4 uses blocks of 32 four-bit values with an E8M0 scale (an unsigned 8-bit exponent, i.e. a power of two). NVFP4 (NVIDIA, Blackwell) uses blocks of 16 with an E4M3 scale, plus a second FP32 scale for the whole tensor. The values are E2M1: one sign, two exponent, one mantissa, representing `±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`.

The overhead arithmetic is why the "4-bit" formats are not 4 bits:

- MXFP4: `4 + 8/32` = **4.25 bits per parameter**
- NVFP4: `4 + 8/16` = **4.5 bits per parameter** (the FP32 per-tensor scale is negligible)

So NVFP4 pays 0.25 bit more than MXFP4 and buys a finer block and a fractional (non-power-of-two) scale. NVIDIA's measurements: 1% or less accuracy degradation versus FP8 on DeepSeek-R1-0528 benchmarks (and 2% *better* on AIME 2024), roughly 3.5x smaller than FP16 and 1.8x smaller than FP8, with native Blackwell tensor-core support. The same format also works for pretraining: NVFP4 trained a 12B model on 10T tokens within 1% of the FP8 validation loss, reaching MMLU Pro 62.58% versus FP8's 62.62% (arXiv:2509.25149). Precision is not free there either: it needs selective high precision on the first and last layers, Random Hadamard Transforms, 2D weight scaling and stochastic rounding on gradients.

## QAT: when PTQ is not enough

PTQ is a one-shot compression. Quantization-aware training instead inserts fake quantization into the forward pass during fine-tuning (the straight-through estimator passes the gradient through the rounding), so the weights adapt to the grid. The evidence says PTQ is enough surprisingly often: a systematic study of quantized reasoning models (arXiv:2504.04823) found `W8A8` or `W4A16` lossless, with significant accuracy risk only at lower bit-widths, and model size, origin and task difficulty as the deciding factors. QAT is the fallback for 2-bit, for `W4A4` on sensitive models, and for the pretraining-style recipes that NVFP4 needed.

## Choosing a format

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="Bits per weight: F16 16, Q8_0 8.5, FP8 8, Q4_K_M 4.8944, NVFP4 4.5, MXFP4 4.25, GPTQ or AWQ at group 128 4.125.">
<text class="h" x="20" y="22">Bits per weight, same model</text>
<text class="s m" x="20" y="44">scale overhead included</text>
<text class="s" x="110" y="76" text-anchor="end">F16</text>
<rect class="bx" x="120" y="61" width="320" height="18"/><text class="s mono" x="448" y="75">16</text>
<text class="s" x="110" y="106" text-anchor="end">Q8_0</text>
<rect class="bx" x="120" y="91" width="170" height="18"/><text class="s mono" x="298" y="105">8.5</text>
<text class="s" x="110" y="136" text-anchor="end">FP8</text>
<rect class="bx" x="120" y="121" width="160" height="18"/><text class="s mono" x="288" y="135">8</text>
<text class="s" x="110" y="166" text-anchor="end">Q4_K_M</text>
<rect class="bxa" x="120" y="151" width="98" height="18"/><text class="s mono" x="226" y="165">4.8944</text>
<text class="s" x="110" y="196" text-anchor="end">NVFP4</text>
<rect class="bxa" x="120" y="181" width="90" height="18"/><text class="s mono" x="218" y="195">4.5</text>
<text class="s" x="110" y="226" text-anchor="end">MXFP4</text>
<rect class="bxa" x="120" y="211" width="85" height="18"/><text class="s mono" x="213" y="225">4.25</text>
<text class="s" x="110" y="256" text-anchor="end">GPTQ/AWQ</text>
<rect class="bxa" x="120" y="241" width="82" height="18"/><text class="s mono" x="210" y="255">4.125</text>
<text class="s m" x="20" y="284">4-bit weight-only at group 128 = 4 + 16/128 = 4.125 bits.</text>
</svg>
<figcaption>Everything lands between 4.1 and 4.9 bits at 4 bits, and at 8 bits for FP8; the difference is in the scale overhead and the kernels, not the payload.</figcaption>
</figure>

| Situation | Start with | Why |
|---|---|---|
| CPU, laptop, Apple silicon, phone, one file | GGUF `Q4_K_M` | mmap-friendly container, CPU-optimized k-quant kernels, one file with tokenizer and metadata |
| NVIDIA GPU, 4-bit weight-only, maximum batch throughput | AWQ or GPTQ | Marlin/Machete kernels consume them directly; ~4.125 bpw |
| Hopper/Ada/Blackwell, 8-bit weights and activations | FP8 `W8A8` | native float matmul, 2x memory, up to 1.6x throughput |
| Blackwell, 4-bit weights and activations | NVFP4 | native microscaled tensor cores, ≤1% drop versus FP8 on the vendor benchmark |
| Squeezing below 4 bits | VPTQ or QAT | vector codebooks or training-time adaptation; measure, do not assume |

Rules that survived the whole lineage: measure on your own evals, not just perplexity; 4-bit weight-only is the safe default; quantized can be *slower* if the kernel falls back (the evaluation study found memory savings without speed); and a larger quantized model often beats a smaller unquantized one.

## The single fact

**Every quantization method is a choice about where to put the rounding error: GGUF blocks it behind shared scales, GPTQ pushes it into unquantized columns, AWQ avoids it by rescaling salient channels, SmoothQuant moves it from activations to weights, and FP8/NVFP4 spend exponent bits so the hardware can round inside the matmul.**

## Source list

1. `arxiv-gptq.md` — GPTQ: Frantar, Ashkboos, Hoefler, Alistarh, arXiv:2210.17323 (abstract: second-order one-shot, 175B in ~4 GPU hours, 3–4 bits, 3.25x/4.5x)
2. `arxiv-awq.md` — AWQ: Lin et al., arXiv:2306.00978 (abstract: 1% salient weights, activation-aware scaling, no backprop, 3x TinyChat)
3. `arxiv-smoothquant.md` — SmoothQuant: Xiao et al., arXiv:2211.10438 (abstract: W8A8, outlier migration, 1.56x, 2x memory, 530B on one node)
4. `arxiv-fp8-formats.md` — FP8 Formats for Deep Learning: Micikevicius et al., arXiv:2209.05433 (abstract: E4M3/E5M2, matches 16-bit training)
5. `arxiv-vptq.md` — VPTQ: Liu et al., arXiv:2409.17066 (abstract: vector quantization, second-order, 2-bit results)
6. `arxiv-kbit-scaling.md` — The case for 4-bit precision: Dettmers & Zettlemoyer, arXiv:2212.09720 (abstract: 35,000+ experiments, 4-bit almost universally optimal)
7. `arxiv-quant-eval.md` — A Comprehensive Evaluation of Quantization Strategies for LLMs: Jin et al., arXiv:2402.16775 (abstract: 4-bit retains performance, perplexity as proxy, can slow inference)
8. `arxiv-reasoning-quant.md` — Quantization Hurts Reasoning?: Liu et al., arXiv:2504.04823 (abstract: W8A8/W4A16 lossless, lower bits risky)
9. `arxiv-nvfp4-pretraining.md` — Pretraining Large Language Models with NVFP4: NVIDIA, arXiv:2509.25149 (E2M1, 16-value blocks, E4M3 + FP32 scales, 12B/10T)
10. `gguf-spec.md` — ggml GGUF specification: file structure, metadata KV, tensor infos, alignment (ggml-org/ggml `docs/gguf.md`)
11. `hf-gguf.md` — Hugging Face Hub GGUF docs: quantization type table (Q4_K 4.5 bpw, Q6_K 6.5625, Q8_0 …)
12. `llamacpp-quantize.md` — llama.cpp `tools/quantize/README.md`: Llama-3.1-8B bits/weight, size and tok/s table
13. `nvidia-nvfp4-inference.md` — NVIDIA Technical Blog, "Introducing NVFP4 for Efficient and Accurate Low-Precision Inference" (24 Jun 2025): 4.5 bits/value, 3.5x vs FP16, 1.8x vs FP8, ≤1% vs FP8
14. `vllm-fp8.md` — vLLM FP8 W8A8 docs: E4M3/E5M2, 2x memory, up to 1.6x throughput, compute capability 8.9
15. `vllm-formats.md` — vLLM Methods and Schemes: 4.25 bits/param for MXFP4, 4.5 for NVFP4
