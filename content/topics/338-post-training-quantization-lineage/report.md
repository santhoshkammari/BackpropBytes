# 338 — Post-training quantization lineage

**Part:** 09 Large Language Models
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Post-training quantization (PTQ) compresses an already-trained checkpoint: no retraining, just a small calibration set and an algorithm that decides how to spend fewer bits. The lineage is the story of where those bits went.

Early PTQ learned a better rounding for each layer (AdaRound, ZeroQ, BRECQ). OBC turned rounding into an Optimal Brain Surgeon problem, and GPTQ made that scale to 175B parameters by batching columns and using a Cholesky-stable inverse Hessian. Then the bottleneck moved from weights to activations: LLM.int8() found emergent outlier features, SmoothQuant migrated them into the weights so both sides could be INT8, and AWQ protected the 1% of channels that matter using activation statistics instead of reconstruction. GGUF gave all of this a single mmap-able container for CPU and edge inference. VPTQ replaced the scalar grid with vector codebooks to reach 2 bits. FP8 E4M3 closed the loop: an 8-bit float with a hardware-native exponent on Hopper, used for weights and activations, near-lossless and now a serving default.

Each step is one answer to the same question: given 2 to 8 bits per value, which values do you protect, and how do you represent the rest?

<figure class="dg">
<svg viewBox="0 0 500 372" role="img" aria-label="Timeline of post-training quantization: 2020 AdaRound, ZeroQ and BRECQ; 2022 OBC and GPTQ; 2022-23 LLM.int8 and SmoothQuant; 2023 AWQ and GGUF; 2024 VPTQ; 2023-25 FP8 E4M3.">
<text class="h" x="20" y="22">PTQ lineage: each step spends the bits differently</text>
<line class="ln" x1="78" y1="44" x2="78" y2="352"/>
<text class="s mono" x="70" y="71" text-anchor="end">2020</text>
<circle class="fa" cx="78" cy="66" r="5"/>
<rect class="bx" x="94" y="48" width="386" height="38" rx="5"/>
<text class="s" x="102" y="65">AdaRound · ZeroQ · BRECQ</text>
<text class="s m" x="102" y="80">learn the rounding, no labels, block reconstruction</text>
<text class="s mono" x="70" y="121" text-anchor="end">2022</text>
<circle class="fa" cx="78" cy="116" r="5"/>
<rect class="bxa" x="94" y="98" width="386" height="38" rx="5"/>
<text class="s" x="102" y="115">OBC → GPTQ</text>
<text class="s m" x="102" y="130">Hessian compensation scales to 175B, 3-4 bits</text>
<text class="s mono" x="70" y="171" text-anchor="end">2022-23</text>
<circle class="fa" cx="78" cy="166" r="5"/>
<rect class="bxa" x="94" y="148" width="386" height="38" rx="5"/>
<text class="s" x="102" y="165">LLM.int8() → SmoothQuant</text>
<text class="s m" x="102" y="180">activation outliers: mixed precision, then W8A8</text>
<text class="s mono" x="70" y="221" text-anchor="end">2023</text>
<circle class="fa" cx="78" cy="216" r="5"/>
<rect class="bxo" x="94" y="198" width="386" height="38" rx="5"/>
<text class="s" x="102" y="215">AWQ · GGUF</text>
<text class="s m" x="102" y="230">protect 1% salient; one file runs on CPU</text>
<text class="s mono" x="70" y="271" text-anchor="end">2024</text>
<circle class="fa" cx="78" cy="266" r="5"/>
<rect class="bxa" x="94" y="248" width="386" height="38" rx="5"/>
<text class="s" x="102" y="265">VPTQ</text>
<text class="s m" x="102" y="280">vector codebooks push below 2 bits</text>
<text class="s mono" x="70" y="321" text-anchor="end">2023-25</text>
<circle class="fa" cx="78" cy="316" r="5"/>
<rect class="bxo" x="94" y="298" width="386" height="38" rx="5"/>
<text class="s" x="102" y="315">FP8 E4M3</text>
<text class="s m" x="102" y="330">Hopper-native W8A8, near-lossless serving</text>
<text class="s m" x="20" y="366">Two branches: weight-only formats (GPTQ, AWQ, GGUF, VPTQ) and W8A8 (SmoothQuant, FP8).</text>
</svg>
<figcaption>The lineage splits into weight-only compression and 8-bit weight-plus-activation serving; FP8 is the floating-point end of the W8A8 branch.</figcaption>
</figure>

## Deep reads

### Source 1: GPTQ — Frantar et al., arXiv:2210.17323 (ICLR 2023)
**URL:** https://arxiv.org/abs/2210.17323 · code https://github.com/IST-DASLab/gptq
- "Specifically, GPTQ can quantize GPT models with 175 billion parameters in approximately four GPU hours, reducing the bitwidth down to 3 or 4 bits per weight, with negligible accuracy degradation relative to the uncompressed baseline."
- "We show experimentally that these improvements can be leveraged for end-to-end inference speedups over FP16, of around 3.25x when using high-end GPUs (NVIDIA A100) and 4.5x when using more cost-effective ones (NVIDIA A6000)."
- "Our entire GPTQ calibration data consists of 128 random 2048 token [samples]".
- "we note that GPTQ's accuracy can be further improved via finer-granularity grouping ... 128 (≈ 0.15 extra bits)".
- "quantized to 3 bits, this model [OPT-175B] takes approximately 63GB of memory, including the embeddings and the output layer, which are kept in full FP16 precision ... we can actually fit the entire quantized model into a single 80GB A100 GPU".
- GitHub: "`--act-order` (quantizing columns in order of decreasing activation size) and `--true-sequential` ... fix GPTQ's strangely bad performance on the 7B model (from 7.15 to 6.09 Wiki2 PPL)".

### Source 2: SmoothQuant — Xiao et al., arXiv:2211.10438 (ICML 2023)
**URL:** https://arxiv.org/abs/2211.10438 · code https://github.com/mit-han-lab/smoothquant
- "We propose SmoothQuant, a training-free, accuracy-preserving, and general-purpose post-training quantization (PTQ) solution to enable 8-bit weight, 8-bit activation (W8A8) quantization for LLMs."
- "Based on the fact that weights are easy to quantize while activations are not, SmoothQuant smooths the activation outliers by offline migrating the quantization difficulty from activations to weights with a mathematically equivalent transformation."
- "We demonstrate up to 1.56x speedup and 2x memory reduction for LLMs with negligible loss in accuracy."
- The per-channel smoothing factor is `s_j = max(|X_j|)^α / max(|W_j|)^(1−α)`; "α = 0.5 is a well-balanced point to evenly split the quantization difficulty", with α = 0.75 for GLM-130B.
- "SmoothQuant enables serving 530B LLM within a single node."

### Source 3: AWQ — Lin et al., arXiv:2306.00978 (MLSys 2024, Best Paper)
**URL:** https://arxiv.org/abs/2306.00978 · code https://github.com/mit-han-lab/llm-awq
- "AWQ finds that not all weights in an LLM are equally important. Protecting only 1% salient weights can greatly reduce quantization error. To identify salient weight channels, we should refer to the activation distribution, not weights."
- "AWQ does not rely on any backpropagation or reconstruction, so it generalizes to different domains and modalities without overfitting the calibration set."
- "With kernel fusion and platform-aware weight packing, TinyChat offers more than 3x speedup over the Huggingface FP16 implementation on both desktop and mobile GPUs."
- The observed salience is "0.1%-1%"; keeping 1% of OPT-6.7B weights in FP16 at INT3-g128 moves PPL from 43.2 to 13.0, while per-channel scaling recovers a similar result without mixed precision.
- The scale is `s = s_X^α`, with α found by a fast grid search over [0, 1].

### Source 4: GGUF specification and llama.cpp quantizer
**URL:** https://github.com/ggml-org/ggml/blob/master/docs/gguf.md · https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
- "GGUF is a binary format that is designed for fast loading and saving of models, and for ease of reading ... It is a successor file format to GGML, GGMF and GGJT, and is designed to be unambiguous by containing all the information needed to load a model."
- The format is a header (`GGUF` magic, version, tensor count, metadata count), a key-value metadata array, a tensor-info array, alignment padding, then tensor data; models are little-endian by default, and version 3 adds big-endian support.
- The llama.cpp PR that introduced it (ggml-org/llama.cpp#2398, "GGUF") was merged on 2023-08-21 and is a breaking change to the old GGML files.
- The quantizer README documents k-quants and mixes such as `Q4_K_M`; for Llama-3.1-8B it lists `Q4_K_M` at 4.8944 bits/weight and 4.58 GiB, versus F16 at 16 bits and 14.96 GiB.
- k-quants (llama.cpp#1684, merged 2023-06-05) added "a series of 2-6 bit quantization methods, along with quantization mixes", with scalar, AVX2, ARM_NEON and CUDA implementations.

### Source 5: VPTQ — Liu et al., arXiv:2409.17066 (Microsoft, EMNLP 2024)
**URL:** https://arxiv.org/abs/2409.17066 · code https://github.com/microsoft/VPTQ
- "Traditional scalar-based weight quantization struggles to achieve such extreme low-bit. Recent research on Vector Quantization (VQ) for LLMs has demonstrated the potential for extremely low-bit model quantization by compressing vectors into indices using lookup tables."
- "We use Second-Order Optimization to formulate the LLM VQ problem and guide our quantization algorithm design by solving the optimization. We further refine the weights using Channel-Independent Second-Order Optimization for a granular VQ."
- "We also extend VPTQ to support residual and outlier quantization, which enhances model accuracy and further compresses the model."
- The paper reports 2-bit average accuracy gains of 0.79-1.5% on LLaMA-2, 1% on Mistral-7B and 11-22% on LLaMA-3 over prior state of the art, using 10.4-18.6% of the quantization time and giving a 1.6-1.8x inference throughput increase.
- GitHub: "VPTQ can compress 70B, even the 405B model, to 1-2 bits without retraining", with "only cost ~17 hours to quantize 405B Llama-3.1".

### Source 6: FP8 Formats for Deep Learning — Micikevicius et al., arXiv:2209.05433
**URL:** https://arxiv.org/abs/2209.05433
- "we propose an 8-bit floating point (FP8) binary interchange format consisting of two encodings - E4M3 (4-bit exponent and 3-bit mantissa) and E5M2 (5-bit exponent and 2-bit mantissa)."
- "While E5M2 follows IEEE 754 conventions for representation of special values, E4M3's dynamic range is extended by not representing infinities and having only one mantissa bit-pattern for NaNs."
- E4M3's largest magnitude is `S.1111.1102 = 1.75 * 2^8 = 448`; E5M2 keeps IEEE specials and reaches 57344.
- "The FP8 encodings is E4M3 for weight and activation tensors, and E5M2 for gradient tensors."
- On PTQ: FP8 "post-training-quantization of language models trained using 16-bit formats that resisted fixed point int8 quantization" is studied; the paper says FP8 PTQ maintains accuracy where int8 PTQ degrades on SQuAD.

### Source 7: NVIDIA Hopper Architecture In-Depth (2022)
**URL:** https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
- "The H100 GPU adds FP8 Tensor Cores to accelerate both AI training and inference ... FP8 halves data storage requirements and doubles throughput compared to FP16 or BF16."
- "E4M3 supports computations requiring less dynamic range with more precision, while E5M2 provides a wider dynamic range and less precision."
- "Peak FP8 Tensor Core: 2000 TFLOPS (4000 with sparsity)" on H100 SXM5, versus 1000 TFLOPS FP16/BF16.
- "On a per SM basis, the Tensor Cores deliver ... 4x the rate of A100 using the new FP8 data type, compared to previous generation 16-bit floating-point options."

### Source 8: vLLM FP8 W8A8 documentation
**URL:** https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/fp8/
- "vLLM supports FP8 (8-bit floating point) weight and activation quantization using hardware acceleration on GPUs such as Nvidia H100 and AMD MI300x ... Quantization of models with FP8 allows for a 2x reduction in model memory requirements and up to a 1.6x improvement in throughput with minimal impact on accuracy."
- "E4M3: Consists of 1 sign bit, 4 exponent bits, and 3 bits of mantissa. It can store values up to +/-448 and `nan`."
- The recommended `FP8_DYNAMIC` scheme uses "Static, per-channel quantization on the weights" and "Dynamic, per-token quantization on the activations", so "we do not need any calibration data for this quantization flow."

### Source 9: TensorRT-LLM Numerical Precision
**URL:** https://nvidia.github.io/TensorRT-LLM/reference/precision.html
- TensorRT-LLM documents INT8 SmoothQuant (W8A8), INT4/INT8 weight-only, GPTQ and AWQ (W4A16), FP8 (Hopper), NVFP4 (Blackwell), and FP8 KV cache as separate deployment recipes, with a per-model support matrix.
- "Given a floating-point number x and a floating-point scaling factor s, TensorRT-LLM implements INT8 quantization as: q = int8.satfinite(x * s)".

### Source 10: LLM.int8() — Dettmers et al., arXiv:2208.07339 (NeurIPS 2022)
**URL:** https://arxiv.org/abs/2208.07339
- "we develop a two-part quantization procedure, LLM.int8(). We first use vector-wise quantization with separate normalization constants for each inner product ... However, for the emergent outliers, we also include a new mixed-precision decomposition scheme, which isolates the outlier feature dimensions into a 16-bit matrix multiplication while still more than 99.9% of values are multiplied in 8-bit."
- "at the 6.7B scale, 150,000 outliers occur per sequence" and "outlier magnitude is 3-20x larger than the largest magnitude of other feature dimensions".
- "With our method, a 175B parameter 16/32-bit checkpoint can be loaded, converted to Int8, and used immediately without performance degradation."

### Source 11: OBC / Optimal Brain Compression — Frantar, Singh, Alistarh, arXiv:2208.11580 (NeurIPS 2022)
**URL:** https://arxiv.org/abs/2208.11580
- "we introduce a new compression framework which covers both weight pruning and quantization in a unified setting, is time- and space-efficient, and considerably improves upon the practical performance of existing post-training methods."
- "our approach is based on an exact and efficient realization of the classical Optimal Brain Surgeon (OBS) framework of [LeCun, Denker, and Solla, 1990] extended to also cover weight quantization at the scale of modern DNNs."

### Source 12: AdaRound, ZeroQ and BRECQ
**URLs:** https://arxiv.org/abs/2004.10568 · https://arxiv.org/abs/2001.00281 · https://arxiv.org/abs/2102.05426
- AdaRound (ICML 2020): "assigning each floating-point weight to its nearest fixed-point value is the predominant approach. We find that, perhaps surprisingly, this is not the best we can do ... AdaRound is fast, does not require fine-tuning of the network, and only uses a small amount of unlabelled data." It solves a per-layer quadratic unconstrained binary optimization problem with a soft relaxation.
- ZeroQ (CVPR 2020): zero-shot quantization with no data, using statistics already stored in the trained model to synthesize calibration inputs.
- BRECQ (ICLR 2021): reconstructs "basic building blocks" one by one; it argues block reconstruction is the best balance between cross-layer dependency and generalization error, and reports 4-bit ResNet/MobileNetV2 comparable to QAT with "240× faster production of quantized models".

### Source 13: The 4-bit scaling-law argument
**URL:** https://arxiv.org/abs/2212.09720
- Kumar, Kolla, Tuli, Dean, Boyle, Lakshminarayanan, Nagel and Hoffer study the bit-width/model-size trade-off and conclude that 4-bit precision is the sweet spot for inference-optimal scaling within a fixed model-size budget, with 8-bit rarely worth it over 4-bit and 3-bit needing a much larger model to catch up. This is why the lineage after GPTQ concentrates on 4-bit formats rather than 8-bit.

### Source 14: FP8-LM and KV-cache quantization
**URLs:** https://arxiv.org/abs/2310.18313 · https://arxiv.org/abs/2402.02750
- FP8-LM (arXiv:2310.18313) pushes FP8 into training (FP8 gradients, optimizer states and distributed parallel), showing the format is not only an inference story.
- KIVI (arXiv:2402.02750) applies tuning-free asymmetric 2-bit quantization to the KV cache, the other half of serving memory: "for 540B PaLM, with a batch size of 512 and a context length of 2048, KV cache alone can take 3TB".

## The lineage, step by step

### Step 0 — rounding becomes an optimization problem (2020-2022)

The first PTQ papers treated each layer as a small reconstruction problem. AdaRound showed that round-to-nearest is only optimal if the Hessian is diagonal; it solves a per-layer binary rounding objective on a little unlabelled data. ZeroQ removed the data requirement by synthesizing calibration inputs from the model's own statistics. BRECQ chose the right reconstruction unit (a block, not one layer or the whole net) and added mixed precision. All three are still weight-only and still small-scale by LLM standards, but they established the pattern: a calibration input, a layer-local loss, and a discrete choice solved by relaxation.

### Step 1 — OBC and GPTQ: second-order information at 175B

OBC is the bridge. It realizes the classical Optimal Brain Surgeon update exactly and efficiently, and it treats pruning and quantization as the same "remove a weight, repair the rest" operation. GPTQ is OBC scaled to transformers: it quantizes a layer column by column, and after rounding each column it updates the not-yet-quantized columns using the inverse Hessian of the layer's reconstruction error.

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="GPTQ quantizes one column of a weight matrix, computes the rounding error, and uses the inverse Hessian to push that error into the remaining columns.">
<defs><marker id="r338g1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">GPTQ: round one column, repair the rest</text>
<text class="s m" x="20" y="44">one layer, weight matrix W</text>
<rect class="bx" x="20" y="54" width="52" height="30"/><text class="s mono" x="46" y="73" text-anchor="middle">w11</text>
<rect class="bxa" x="72" y="54" width="52" height="30"/><text class="s mono" x="98" y="73" text-anchor="middle">w12</text>
<rect class="bx" x="124" y="54" width="52" height="30"/><text class="s mono" x="150" y="73" text-anchor="middle">w13</text>
<rect class="bx" x="176" y="54" width="52" height="30"/><text class="s mono" x="202" y="73" text-anchor="middle">w14</text>
<rect class="bx" x="228" y="54" width="52" height="30"/><text class="s mono" x="254" y="73" text-anchor="middle">w15</text>
<rect class="bx" x="280" y="54" width="52" height="30"/><text class="s mono" x="306" y="73" text-anchor="middle">w16</text>
<text class="s ac" x="98" y="100" text-anchor="middle">column j</text>
<path class="la" d="M98,104 V126" marker-end="url(#r338g1a)"/>
<rect class="bxa" x="60" y="128" width="76" height="30"/><text class="s mono" x="98" y="147" text-anchor="middle">q = round(w)</text>
<text class="s" x="150" y="147">error e = w − q</text>
<path class="la" d="M136,158 V180" marker-end="url(#r338g1a)"/>
<rect class="bxo" x="20" y="182" width="52" height="30"/><text class="s mono" x="46" y="201" text-anchor="middle">w11</text>
<rect class="bxo" x="72" y="182" width="52" height="30"/><text class="s mono" x="98" y="201" text-anchor="middle">q12</text>
<rect class="bxo" x="124" y="182" width="52" height="30"/><text class="s mono" x="150" y="201" text-anchor="middle">w13′</text>
<rect class="bxo" x="176" y="182" width="52" height="30"/><text class="s mono" x="202" y="201" text-anchor="middle">w14′</text>
<rect class="bxo" x="228" y="182" width="52" height="30"/><text class="s mono" x="254" y="201" text-anchor="middle">w15′</text>
<rect class="bxo" x="280" y="182" width="52" height="30"/><text class="s mono" x="306" y="201" text-anchor="middle">w16′</text>
<text class="s m" x="20" y="230">w_i′ = w_i − e · H⁻¹[j,i] / H⁻¹[j,j], for i after j</text>
</svg>
<figcaption>Rounding column j creates error e; the inverse Hessian says how to spread that error over the columns that are still unquantized.</figcaption>
</figure>

Two engineering details made it practical. First, **lazy batching**: GPTQ updates a block of 128 columns at a time instead of one, which keeps the Hessian arithmetic inside fast matrix kernels. Second, **Cholesky reformulation**: rather than inverting the Hessian repeatedly (numerically fragile at scale), it keeps a Cholesky factor of the inverse and removes rows as columns are quantized. The calibration set is tiny (128 sequences of 2048 tokens), and the result is 3-4 bits with group size 128 by default, plus optional `act-order` (quantize the largest-activation columns first) and `true-sequential` (do one transformer block fully before the next).

GPTQ's limits are also the seed of the next methods: it is slow relative to a single forward pass, its quality depends on the calibration distribution, and it only protects weights, not activations.

### Step 2 — the outlier problem: LLM.int8() and SmoothQuant

INT8 weight-only is easy; INT8 activations are not. LLM.int8() found the reason: at around 6.7B parameters, a few feature dimensions develop magnitudes 3-20x larger than the rest, and they are systematic across layers and tokens. Its fix is mixed-precision decomposition: keep more than 99.9% of values in INT8, but do the 0.1% outlier dimensions in FP16. That preserves accuracy at 175B but does not speed up inference, because the decomposition and the unquantized parts eat the gain.

SmoothQuant asks a different question: can the outlier be moved instead of isolated? The observation is asymmetric: weights are well-behaved, activations are not. For each input channel j, divide the activation by a smoothing factor and multiply the matching weight column by the same factor:

`Y = X·W = (X / s)·(W·s)`, with `s_j = max(|X_j|)^α / max(|W_j|)^(1−α)`.

The math is exact, so the model output is unchanged; only the quantization difficulty moves. At α = 0.5 the difficulty is split evenly, which is the default; GLM-130B uses α = 0.75 because its activations are worse. Now both operands fit INT8 and the hardware INT8 tensor core can be used for the whole matmul, giving W8A8, up to 1.56x speedup and 2x memory reduction.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Before smoothing, one activation channel is much larger than the others while weights are even. After dividing activations by s and multiplying weights by s, both sides have moderate ranges. SmoothQuant picks s from activation and weight maxima; AWQ picks s from activation statistics to protect salient channels.">
<text class="h" x="120" y="22" text-anchor="middle">before</text>
<text class="h" x="360" y="22" text-anchor="middle">after</text>
<line class="gr" x1="240" y1="10" x2="240" y2="270"/>
<text class="s m" x="20" y="48">max |X| per channel</text>
<rect class="bx" x="20" y="88" width="16" height="12"/><rect class="bx" x="44" y="90" width="16" height="10"/><rect class="bx" x="68" y="86" width="16" height="14"/><rect class="bxw" x="92" y="40" width="16" height="60"/><rect class="bx" x="116" y="89" width="16" height="11"/><rect class="bx" x="140" y="87" width="16" height="13"/><rect class="bx" x="164" y="91" width="16" height="9"/><rect class="bx" x="188" y="88" width="16" height="12"/>
<text class="s wa" x="120" y="116">outlier</text>
<path class="ln" d="M16,124 H220"/>
<text class="s m" x="20" y="146">max |W| per channel</text>
<rect class="bx" x="20" y="186" width="16" height="20"/><rect class="bx" x="44" y="184" width="16" height="22"/><rect class="bx" x="68" y="188" width="16" height="18"/><rect class="bx" x="92" y="185" width="16" height="21"/><rect class="bx" x="116" y="187" width="16" height="19"/><rect class="bx" x="140" y="183" width="16" height="23"/><rect class="bx" x="164" y="186" width="16" height="20"/><rect class="bx" x="188" y="184" width="16" height="22"/>
<path class="ln" d="M16,210 H220"/>
<text class="s m" x="264" y="48">X / s</text>
<rect class="bxo" x="264" y="88" width="16" height="14"/><rect class="bxo" x="288" y="89" width="16" height="13"/><rect class="bxo" x="312" y="87" width="16" height="15"/><rect class="bxo" x="336" y="74" width="16" height="28"/><rect class="bxo" x="360" y="89" width="16" height="13"/><rect class="bxo" x="384" y="87" width="16" height="15"/><rect class="bxo" x="408" y="90" width="16" height="12"/><rect class="bxo" x="432" y="88" width="16" height="14"/>
<path class="ln" d="M260,124 H460"/>
<text class="s m" x="264" y="146">W · s</text>
<rect class="bxo" x="264" y="186" width="16" height="20"/><rect class="bxo" x="288" y="184" width="16" height="22"/><rect class="bxo" x="312" y="188" width="16" height="18"/><rect class="bxa" x="336" y="166" width="16" height="40"/><rect class="bxo" x="360" y="187" width="16" height="19"/><rect class="bxo" x="384" y="183" width="16" height="23"/><rect class="bxo" x="408" y="186" width="16" height="20"/><rect class="bxo" x="432" y="184" width="16" height="22"/>
<path class="ln" d="M260,210 H460"/>
<text class="s ok" x="240" y="238" text-anchor="middle">(X / s)·(W·s) = X·W, and both fit 8 bits</text>
<text class="s" x="20" y="262">SmoothQuant: s from max|X| and max|W|, α = 0.5 → W8A8</text>
<text class="s" x="20" y="282">AWQ: s from activation scale, α searched → W4A16, 1% protected</text>
<text class="s m" x="20" y="306">The bar heights are a sketch; the transform is exact.</text>
</svg>
<figcaption>Scaling moves the outlier's size between the two operands: SmoothQuant does it to make INT8 activations possible, AWQ does it to give salient weight channels more resolution.</figcaption>
</figure>

### Step 3 — AWQ: protect the 1% that matters

AWQ starts from a measurement: not all weights matter equally, and the important ones are identifiable from activations, not from weights. Keeping just 1% of channels in FP16 at INT3-g128 moves OPT-6.7B from PPL 43.2 to 13.0, but mixed precision is hardware-unfriendly. The alternative is a per-channel scale: multiply the salient input channel by s > 1 and divide the corresponding activation by s. The math is unchanged, but the salient weights now occupy more of the INT4 grid, so their relative error falls; the non-salient channels lose a little resolution, which is why the scale is searched rather than set huge.

AWQ differs from GPTQ in what it optimizes. GPTQ minimizes the layer's reconstruction error with a Hessian and adjusts every remaining weight. AWQ never runs reconstruction or backprop: it only collects activation statistics, chooses one scale per input channel (`s = s_X^α`, grid search over α), and quantizes round-to-nearest. That is why it generalizes across calibration domains and modalities, and why the resulting W4A16 model is fast in TinyChat: 3.2-3.3x on desktop and mobile GPUs, with the weight-only format leaving activations in FP16.

The split matters for deployment. GPTQ and AWQ both produce W4A16 checkpoints; GPTQ tends to win when the calibration set matches the task and the kernel supports its group layout, while AWQ is the simpler, more general pipeline and won the MLSys 2024 best paper for that reason.

### Step 4 — GGUF: one container for every machine

GPTQ and AWQ are GPU-serving formats. GGUF is the opposite end: a single file that carries weights, config, tokenizer and metadata for llama.cpp and the whole CPU/edge ecosystem (Ollama, LM Studio, Jan). It was merged in August 2023 as a breaking successor to GGML/GGMF/GGJT.

The design is deliberately boring, and that is the point. A header with magic, version, tensor count and metadata count; a typed key-value metadata array (architecture, context length, head counts, tokenizer, chat template, licence); an array of tensor descriptors (name, dimensions, ggml type, offset); alignment padding; then the tensor data. Because tensor offsets are aligned and everything is in one file, the runtime can `mmap` the file and let the OS page in only the tensors it touches. New metadata can be added without breaking old readers.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="GGUF file layout: header with magic and counts, metadata key-value pairs, tensor info entries with type and offset, alignment padding, and tensor data that can be memory-mapped.">
<text class="h" x="20" y="22">GGUF: one file, everything the runtime needs</text>
<rect class="bx" x="20" y="38" width="316" height="54" rx="5"/>
<text class="s" x="30" y="58">header</text>
<text class="s m" x="30" y="76">magic "GGUF" · version 3 · tensor count · metadata count</text>
<rect class="bxa" x="20" y="100" width="316" height="62" rx="5"/>
<text class="s" x="30" y="120">metadata: typed key → value</text>
<text class="s m" x="30" y="138">general.architecture · llama.block_count</text>
<text class="s m" x="30" y="154">tokenizer.ggml.tokens · tokenizer.chat_template</text>
<rect class="bx" x="20" y="170" width="316" height="62" rx="5"/>
<text class="s" x="30" y="190">tensor info (one per tensor)</text>
<text class="s m" x="30" y="208">name · dimensions · ggml type · offset</text>
<text class="s m" x="30" y="224">offset is aligned, relative to tensor data</text>
<rect class="bx" x="20" y="240" width="316" height="30" rx="5"/>
<text class="s m" x="30" y="260">padding to general.alignment (32 bytes by default)</text>
<rect class="bxo" x="20" y="278" width="316" height="42" rx="5"/>
<text class="s" x="30" y="298">tensor data: Q4_K blocks, Q6_K, F16 …</text>
<text class="s m" x="30" y="313">loaded with mmap, paged in on demand</text>
<path class="ln" d="M336,60 H356" marker-end="url(#r338g2a)"/>
<path class="ln" d="M336,130 H356" marker-end="url(#r338g2a)"/>
<path class="ln" d="M336,200 H356" marker-end="url(#r338g2a)"/>
<path class="ln" d="M336,299 H356" marker-end="url(#r338g2a)"/>
<text class="s" x="362" y="64">parse</text>
<text class="s" x="362" y="134">read config</text>
<text class="s" x="362" y="204">locate</text>
<text class="s" x="362" y="303">run</text>
<defs><marker id="r338g2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Everything sits after one header: metadata says what the model is, tensor info says where each tensor lives, and tensor data is aligned for mmap.</figcaption>
</figure>

On top of the container, llama.cpp's k-quants (June 2023) made mixed-precision the default: a super-block carries several sub-blocks with their own scales and minimums, and a quantization mix like `Q4_K_M` spends more bits on sensitive tensors (attention `v`, feed-forward down) and fewer elsewhere. `Q4_K_M` on Llama-3.1-8B is 4.8944 bits/weight and 4.58 GiB, versus 16 bits and 14.96 GiB for F16. `Q8_0` is near-lossless, `Q2_K` is barely usable; the letters S/M/L trade size against quality.

### Step 5 — VPTQ: from scalar levels to vector codebooks

At 2 bits a scalar grid has only four levels per weight, and the paper's motivating claim is that this numerical representation is the wall. Vector quantization changes the unit: instead of rounding one weight, group v weights into a vector and replace it with the index of the nearest centroid in a learned codebook. With v = 8 and k = 65536 centroids, each vector costs 16 bits, or 2 bits per weight; a residual codebook of 256 centroids adds 8 bits per vector, or 1 more bit per weight. The codebook is shared by many vectors, so its cost amortizes.

VPTQ's contribution is making that codebook fit LLMs. It formulates VQ as a second-order optimization using the layer Hessian, then makes it tractable with channel-independent updates (each column solved separately), a Hessian-aware centroid initialization, residual VQ for the error left by the first codebook, and a separate outlier codebook for the ~1% of columns with extreme values. It reports 2-bit results competitive with or better than GPTQ, AQLM and QuIP#, and it is fast at inference because decoding is a table lookup rather than a large dequantization matmul.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Scalar quantization stores one 2-bit level per weight. Vector quantization groups 8 weights into one vector and stores one 16-bit index into a 65536-entry codebook, which is 2 bits per weight; a residual codebook can add another bit per weight.">
<text class="h" x="20" y="22">Same budget, different unit</text>
<text class="s" x="20" y="50">scalar: one level per weight</text>
<rect class="bx" x="20" y="60" width="40" height="28"/><text class="s mono" x="40" y="79" text-anchor="middle">01</text>
<rect class="bx" x="60" y="60" width="40" height="28"/><text class="s mono" x="80" y="79" text-anchor="middle">11</text>
<rect class="bx" x="100" y="60" width="40" height="28"/><text class="s mono" x="120" y="79" text-anchor="middle">00</text>
<rect class="bx" x="140" y="60" width="40" height="28"/><text class="s mono" x="160" y="79" text-anchor="middle">10</text>
<text class="s m" x="200" y="79">2 bits each → 4 levels total</text>
<text class="s" x="20" y="122">vector: 8 weights → one index</text>
<rect class="bxa" x="20" y="132" width="52" height="28"/><rect class="bxa" x="72" y="132" width="52" height="28"/><rect class="bxa" x="124" y="132" width="52" height="28"/><rect class="bxa" x="176" y="132" width="52" height="28"/><rect class="bxa" x="228" y="132" width="52" height="28"/><rect class="bxa" x="280" y="132" width="52" height="28"/><rect class="bxa" x="332" y="132" width="52" height="28"/><rect class="bxa" x="384" y="132" width="52" height="28"/>
<text class="s mono" x="230" y="151" text-anchor="middle">one vector of 8 weights</text>
<path class="la" d="M230,160 V184" marker-end="url(#r338g3a)"/>
<rect class="bxo" x="158" y="186" width="144" height="28"/>
<text class="s mono" x="230" y="205" text-anchor="middle">index 1010… = 16 bits</text>
<text class="s ok" x="230" y="234" text-anchor="middle">16 / 8 = 2 bits per weight</text>
<text class="s" x="20" y="264">codebook: 65536 centroids of length 8, shared by all vectors</text>
<text class="s m" x="20" y="284">residual codebook (256): +8 bits per vector = +1 bit per weight</text>
<defs><marker id="r338g3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>A vector index costs 16 bits but covers 8 weights, so the codebook buys a much richer set of possible values than four scalar levels.</figcaption>
</figure>

### Step 6 — FP8 E4M3: the 8-bit float that became the serving default

The integer branch has a weakness: INT8 is a uniform grid. Activations are bell-shaped with long tails, so one outlier either clips or wastes most of the 256 levels. A floating-point format spends its levels where the exponent says the data is, which is exactly what LLMs need.

The FP8 paper defines two 8-bit encodings. E4M3 (1 sign, 4 exponent, 3 mantissa) drops infinities and keeps one NaN pattern, which extends its range to ±448; it is the precision format for weights and activations. E5M2 (1 sign, 5 exponent, 2 mantissa) keeps IEEE specials and reaches ±57344; it is the range format for gradients. Both use a bias (7 and 15) and can share scales per tensor, per channel or per block.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="FP8 E4M3 has 1 sign, 4 exponent and 3 mantissa bits and a maximum of 448; E5M2 has 1 sign, 5 exponent and 2 mantissa bits and a maximum of 57344. E4M3 is used for weights and activations, E5M2 for gradients.">
<text class="h" x="20" y="22">Two 8-bit floats, two jobs</text>
<text x="20" y="60">E4M3</text>
<rect class="bx" x="80" y="42" width="28" height="28"/><text class="mono" x="94" y="61" text-anchor="middle">s</text>
<rect class="bxa" x="108" y="42" width="112" height="28"/><text class="mono" x="164" y="61" text-anchor="middle">e e e e</text>
<rect class="bxo" x="220" y="42" width="84" height="28"/><text class="mono" x="262" y="61" text-anchor="middle">m m m</text>
<text class="s ok" x="318" y="61">max 448</text>
<text class="s m" x="80" y="90">more mantissa: finer steps</text>
<text class="s ac" x="80" y="108">weights + activations (forward)</text>
<text x="20" y="146">E5M2</text>
<rect class="bx" x="80" y="128" width="28" height="28"/><text class="mono" x="94" y="147" text-anchor="middle">s</text>
<rect class="bxa" x="108" y="128" width="140" height="28"/><text class="mono" x="178" y="147" text-anchor="middle">e e e e e</text>
<rect class="bxo" x="248" y="128" width="56" height="28"/><text class="mono" x="276" y="147" text-anchor="middle">m m</text>
<text class="s ok" x="318" y="147">max 57344</text>
<text class="s m" x="80" y="176">more exponent: wider range</text>
<text class="s ac" x="80" y="194">gradients (backward)</text>
<text class="s m" x="20" y="226">E4M3 has no infinity and one NaN; H100 Tensor Cores run both at</text>
<text class="s m" x="20" y="244">2x the FP16/BF16 rate, with FP16 or FP32 accumulation.</text>
</svg>
<figcaption>E4M3 trades range for precision, E5M2 the reverse; inference puts E4M3 on the weights and activations.</figcaption>
</figure>

For inference, FP8 is a W8A8 recipe. vLLM's `FP8_DYNAMIC` uses static per-channel scales for weights and dynamic per-token scales for activations, so no calibration set is needed; it reports 2x lower model memory and up to 1.6x throughput with minimal accuracy impact. TensorRT-LLM exposes FP8 as a first-class precision on Hopper, alongside INT8 SmoothQuant, GPTQ/AWQ and NVFP4. The FP8 paper's own PTQ experiment is the reason the recipe works: on models that resisted INT8 PTQ, casting weights and activations to E4M3 with per-channel scaling preserved accuracy.

Why "near-lossless"? Because the format keeps an exponent: a tensor with a wide dynamic range does not have to choose between clipping its tail and collapsing its bulk. And because the Hopper tensor core does the multiply natively, the 8-bit values are not dequantized back to 16-bit before the matmul. The remaining loss is mostly in the scale choice (per-tensor is coarser than per-token/per-channel) and in the layers kept in higher precision (layer norm, softmax, the LM head).

## The shape of the lineage

Read as a sequence, the methods move along three axes:

1. **What is compressed.** Weight-only (GPTQ, AWQ, GGUF, VPTQ) shrinks memory and is bandwidth-bound; W8A8 (SmoothQuant, FP8) also speeds up the matmul because both operands are low precision.
2. **What signal decides the quantizer.** Weights alone (round-to-nearest, GGUF k-quants), the layer Hessian (OBC, GPTQ, VPTQ), activation statistics (AWQ), or the activation outlier structure (LLM.int8, SmoothQuant).
3. **What the representation is.** A uniform integer grid (GPTQ, AWQ, GGUF), a vector codebook (VPTQ), or a floating-point format with an exponent (FP8).

GGUF is the odd one out: it is not a quantization algorithm but a container and a family of block formats, and its importance is deployment rather than accuracy. The two serving defaults that came out of the lineage are AWQ/GPTQ for 4-bit weight-only and FP8 E4M3 for 8-bit W8A8 on Hopper or newer.

## The single fact

**PTQ's lineage is a sequence of answers to one question - where to spend the few bits you have: GPTQ spends them compensating rounding error, SmoothQuant moves outliers into the weights, AWQ protects the 1% of salient channels, GGUF packages the result for any machine, VPTQ groups weights into vector codebooks to reach 2 bits, and FP8 E4M3 gives the bits a hardware-native exponent so 8 bits is near-lossless on Hopper.**

## Source list

1. `gptq.md` — Frantar, Ashkboos, Hoefler, Alistarh, *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, arXiv:2210.17323; code IST-DASLab/gptq
2. `smoothquant.md` — Xiao, Lin, Seznec, Wu, Demouth, Han, *SmoothQuant*, arXiv:2211.10438; code mit-han-lab/smoothquant
3. `awq.md` — Lin et al., *AWQ: Activation-aware Weight Quantization*, arXiv:2306.00978; code mit-han-lab/llm-awq
4. `gguf.md` — ggml-org, *GGUF specification*, docs/gguf.md; llama.cpp tools/quantize/README.md; PR ggml-org/llama.cpp#2398 and #1684
5. `vptq.md` — Liu, Wen, Wang, Ye, Zhang, Cao, Li, Yang, *VPTQ*, arXiv:2409.17066; code microsoft/VPTQ
6. `fp8.md` — Micikevicius et al., *FP8 Formats for Deep Learning*, arXiv:2209.05433
7. `hopper.md` — NVIDIA, *NVIDIA Hopper Architecture In-Depth*, developer.nvidia.com
8. `vllm-fp8.md` — vLLM docs, *FP8 W8A8*
9. `trtllm-precision.md` — NVIDIA TensorRT-LLM docs, *Numerical Precision*
10. `llmint8.md` — Dettmers, Lewis, Belkada, Zettlemoyer, *LLM.int8()*, arXiv:2208.07339
11. `obc.md` — Frantar, Singh, Alistarh, *Optimal Brain Compression*, arXiv:2208.11580
12. `adaround.md` — Nagel et al., *Up or Down? Adaptive Rounding for PTQ*, arXiv:2004.10568
13. `zeroq.md` — Cai et al., *ZeroQ*, arXiv:2001.00281
14. `brecq.md` — Li et al., *BRECQ*, arXiv:2102.05426
15. `kbit-scaling.md` — Kumar et al., *The case for 4-bit precision*, arXiv:2212.09720
16. `fp8lm.md` — Peng et al., *FP8-LM*, arXiv:2310.18313
17. `kivi.md` — Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, arXiv:2402.02750
18. `hf-quant.md` — Hugging Face Transformers docs, *Quantization overview*, *GPTQ*, *AWQ*, *GGUF*
