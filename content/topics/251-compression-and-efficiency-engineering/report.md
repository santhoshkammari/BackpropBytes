# 251 — Compression and efficiency engineering

**Part:** 06 Sequence Models & Transformers > Conditional Compute, Merging and Compression
**Status:** done
**Started:** 2026-12-21
**Method:** Read the section's long reads → primary sources per subtopic (papers, vendor docs, benchmark rules) → cross-check numbers → notes → report

## The one idea

A model is not "fast" or "small" in the abstract. Every efficiency decision spends and saves three resources:

- **Parameters** — what must be stored and read (memory capacity).
- **FLOPs** — what must be computed (arithmetic).
- **Bytes moved** — what must travel between HBM, SRAM and registers (bandwidth).

Latency is set by the slowest of the three on the hardware you actually run, and compression always trades quality for one of them. Compression engineering is the discipline of knowing *which* resource you are buying, *what* quality it costs, and *how* to prove both with a benchmark.

## 1. Parameter, FLOPs, latency metrics

### Parameters: count the right ones

- **Total vs active.** A dense model activates every parameter per token. A mixture-of-experts model stores many experts but routes each token to a few: Mixtral 8x7B has 47B total parameters but 13B active per token (Mixtral: https://arxiv.org/abs/2401.04088). Total parameters set memory; active parameters set FLOPs per token.
- **Embedding vs non-embedding.** Scaling-law papers count non-embedding parameters when fitting compute, because the vocabulary matrix is cheap in FLOPs but large in memory (Kaplan et al., §2: https://arxiv.org/abs/2001.08361).
- **Bits per parameter.** Storage is `params × bits/8` bytes. A 7B model is 14 GB in FP16, 7 GB in INT8 and about 4 GB at 4.5 bits per weight (llama.cpp's `Q4_K_M` averages 4.58 bpw: https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md).

### FLOPs: the three formulas everyone uses

For a dense transformer with `N` parameters and `D` tokens:

| quantity | formula | source |
| --- | --- | --- |
| forward pass | `≈ 2ND` | Chinchilla, Appendix F (https://arxiv.org/abs/2203.15556) |
| training step | `≈ 6ND` (forward 2, backward 4) | Kaplan et al. (https://arxiv.org/abs/2001.08361); Chinchilla App. F |
| attention term, per layer | `2·L²·d` for sequence length `L` | derived from the `QKᵀ` and `·V` products |

The `2` is one multiply-add. `6ND` is an approximation: Chinchilla's exact count differs by only a few percent for standard shapes (ratio 0.99–1.10 in Table A4 of https://arxiv.org/abs/2203.15556). At 8B parameters and 15T training tokens, `6ND ≈ 7.2 × 10²³` FLOPs; one H100 at 400 TFLOP/s effective would need about 57 years.

Two consequences:

- **Training cost is linear in tokens and parameters.** Doubling either doubles FLOPs.
- **Inference cost splits in two.** *Prefill* (the prompt) is one big parallel pass: `2ND_prompt`, compute-bound. *Decode* produces one token at a time: `2N` FLOPs per token but it must read all weights each step, so it is bandwidth-bound (see below).

### Bytes: weights and KV cache

Decode reads every weight once per token, plus the KV cache:

```
KV bytes per token = 2 (K and V) × 2 bytes × layers × KV heads × head_dim
```

(Kipply, "Transformer Inference Arithmetic": https://kipp.ly/transformer-inference-arithmetic/). This is why head-sharing matters: MQA keeps one KV head (https://arxiv.org/abs/1911.02150), GQA groups query heads onto fewer KV heads (https://arxiv.org/abs/2305.13245), and MLA caches a compressed latent instead of K/V, cutting DeepSeek-V2's KV cache by 93.3% and raising max generation throughput 5.76x (https://arxiv.org/abs/2405.04434).

For Llama-3-8B (32 layers, 8 KV heads, head dim 128, BF16) that is `2 × 2 × 32 × 8 × 128 = 128 KiB` per token, so one 8K-token sequence holds 1 GiB of KV cache.

### Latency and throughput: name the metric

- **TTFT** (time to first token): prefill plus queueing. Sets perceived responsiveness.
- **TPOT / ITL** (time per output token / inter-token latency): decode speed. Sets how fast text streams.
- **End-to-end latency**: TTFT + `(output tokens − 1) × TPOT`.
- **Throughput**: tokens/s or requests/s across the whole server. Batching raises it but usually raises TPOT too.
- **Goodput**: requests that meet the latency target per second. The number that matters for an SLO.
- **Percentiles**: p50 hides tail latency; report p95/p99 for serving.
- **MFU** (model FLOPs utilization): observed token throughput ÷ theoretical maximum at peak FLOPs. PaLM 540B reached 46.2% MFU and 57.8% hardware FLOPs utilization; GPT-3 was 21.3% (PaLM: https://arxiv.org/abs/2204.02311).

vLLM exposes exactly these as metrics: `time_to_first_token_seconds`, `inter_token_latency_seconds`, `request_time_per_output_token_seconds`, `e2e_request_latency_seconds`, plus prefill and decode histograms (https://github.com/vllm-project/vllm/blob/main/docs/design/metrics.md).

### The roofline: why "more FLOPs" is not "faster"

The roofline model bounds attainable performance by both compute and bandwidth (Williams, Waterman, Patterson, CACM 2009: https://dl.acm.org/doi/10.1145/1498765.1498785):

```
attainable FLOP/s = min(peak FLOP/s, bandwidth × arithmetic intensity)
arithmetic intensity = FLOPs ÷ bytes moved
```

The **ridge point** is `peak ÷ bandwidth`. For an A100 (312 TFLOP/s BF16 dense, 2 TB/s HBM2e; https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) it is about 156 FLOP/byte.

- **Decode, batch 1**: about 2 FLOPs per parameter while reading 2 bytes → **≈ 1 FLOP/byte**, roughly 150x below the ridge. The GPU computes at a few percent of peak; the bottleneck is HBM.
- **Prefill / large matmul**: many tokens reuse each loaded weight, so intensity is in the hundreds to thousands → **compute-bound**, and tensor cores are the limit.

This single picture explains most of the field: weight-only 4-bit quantization speeds up decode (fewer bytes) but barely helps prefill (same FLOPs); W8A8 quantization helps both because INT8/FP8 tensor cores compute faster; batching helps decode because one weight read serves many tokens.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A roofline plot. The diagonal memory-bound roof rises with arithmetic intensity and meets the flat compute roof at the ridge point of about 156 FLOPs per byte on an A100. Decode at batch 1 sits far left on the diagonal, at about 1 FLOP per byte, while prefill sits right of the ridge under the flat roof.">
<text class="h" x="20" y="22">Roofline: attainable FLOP/s</text>
<path class="ln" d="M60,260 H450"/>
<path class="ln" d="M60,260 V40"/>
<text class="s m" x="255" y="288" text-anchor="middle">arithmetic intensity (FLOP/byte, log)</text>
<text class="s m" x="18" y="150" transform="rotate(-90 18 150)" text-anchor="middle">FLOP/s</text>
<path class="la" d="M60,250 L260,100"/>
<path class="la" d="M260,100 H440"/>
<circle class="fa" cx="260" cy="100" r="4"/>
<text class="s ac" x="270" y="88">ridge ≈ 156</text>
<text class="s m" x="150" y="196">memory-bound</text>
<text class="s m" x="350" y="132">compute-bound</text>
<circle class="fw" cx="95" cy="228" r="5"/>
<text class="s wa" x="108" y="232">decode, batch 1: ≈ 1</text>
<circle class="fo" cx="380" cy="100" r="5"/>
<text class="s ok" x="330" y="80" text-anchor="end">prefill: 1000s</text>
<text class="s m" x="60" y="278">slope = bandwidth; flat = peak FLOPs</text>
</svg>
<figcaption>Left of the ridge you are paying for memory bandwidth; right of it you are paying for arithmetic. Decode at batch 1 lives far left, so cutting bytes (quantization, KV sharing) is what makes it faster.</figcaption>
</figure>

## 2. Hardware FLOP mismatch

"Peak FLOPs" is a marketing number that the rest of the machine cannot always feed.

### Peak vs sustained vs useful

The datasheet peak assumes tensor cores, perfect occupancy and data already in registers. Real workloads land far below it: PaLM 540B reached 46.2% MFU, GPT-3 21.3% (https://arxiv.org/abs/2204.02311). There are three separate gaps:

1. **Precision gap.** On one A100: 19.5 TFLOP/s FP32 vector, 156 TFLOP/s TF32 tensor, 312 TFLOP/s BF16/FP16 tensor, 624 with 2:4 sparsity (A100 datasheet, above). Moving from FP32 to BF16 is a 16x jump on the *same* chip; the algorithm did not change, the datapath did.
2. **Sparsity gap.** Sparse tensor cores execute 2:4 patterns at up to 2x dense throughput (NVIDIA: https://developer.nvidia.com/blog/structured-sparsity-in-the-nvidia-ampere-architecture-and-applications-in-search-engines/). Unstructured zeros get no such multiplier.
3. **Bandwidth gap.** Peak server FLOPS has grown about 3.0x every two years, DRAM bandwidth 1.6x and interconnect 1.4x (AI and Memory Wall: https://arxiv.org/abs/2403.14123). Compute outruns the memory that feeds it, so more and more kernels become memory-bound.

### Energy makes the gap worse

Per operation, moving a 32-bit word from DRAM costs about 640 pJ, a 32-bit floating-point multiply about 3.7 pJ, a 32-bit SRAM read about 5 pJ, and an 8-bit add about 0.03 pJ (Horowitz, ISSCC 2014: https://doi.org/10.1109/ISSCC.2014.6757323, table reproduced in Gholami et al.: https://arxiv.org/abs/2103.13630). One DRAM read is worth ~170 multiplies or ~20,000 8-bit adds. That is the physical reason compression works: fewer bytes moved is usually a bigger win than fewer arithmetic operations.

### What this means for each technique

- **Weight-only quantization** reduces bytes, so it helps decode; it leaves tensor-core math unchanged, so prefill gains little.
- **W8A8 / FP8** uses faster tensor-core datapaths, so it helps both prefill and decode, but needs calibrated scales.
- **Structured sparsity (2:4)** can actually reach the 2x sparse roof; unstructured sparsity mostly saves memory.
- **Smaller models** reduce both FLOPs and bytes, which is why distillation often beats quantization on the Pareto frontier.

## 3. Pruning: weights, channels, blocks

Pruning removes parameters. What you remove determines whether the hardware can exploit it.

### Unstructured (weights)

- **Optimal Brain Damage / Surgeon** (LeCun et al., 1990; Hassibi & Stork, 1993) estimated each weight's effect on the loss from second-order information before deleting it.
- **Magnitude pruning + retraining** showed that AlexNet could lose 9x of its parameters with no accuracy loss (Han et al.: https://arxiv.org/abs/1506.02626).
- **Gradual pruning** raised the sparsity that survives by pruning slowly over training with a schedule instead of once (Zhu & Gupta: https://arxiv.org/abs/1710.01878).
- **Lottery tickets** found that dense networks contain sparse subnetworks ("winning tickets") that, when trained from their original initialization, match the dense model (Frankle & Carbin: https://arxiv.org/abs/1803.03635).

Unstructured zeros look great on a parameter counter and often terrible on a stopwatch: the hardware still runs dense matrix multiplies unless it has a sparse datapath, and irregular indices add overhead.

### Structured (channels, heads, layers, blocks)

- **Channel / filter pruning** removes whole convolution filters and their feature maps, so the next layer is genuinely smaller (Li et al.: https://arxiv.org/abs/1608.08710).
- **Network slimming** learns per-channel scaling factors and prunes channels whose scale goes to zero (Liu et al.: https://arxiv.org/abs/1708.06519).
- **Layer / block pruning** deletes redundant transformer layers. ShortGPT scores each layer by Block Influence and removes the least useful ones (https://arxiv.org/abs/2403.03853).
- **Width/depth pruning at LLM scale**: LLM-Pruner removes coupled structures in a task-agnostic way (https://arxiv.org/abs/2305.11627); Sheared LLaMA targets a shape by removing layers, heads and dimensions (https://arxiv.org/abs/2310.06694); Minitron combines depth, width, attention and MLP pruning with distillation-based retraining and compresses models 2–4x using under 3% of the original training data (https://arxiv.org/abs/2407.14679).

Structured pruning always shrinks the matmul, so it gives real latency and memory gains with no special kernels.

### Semi-structured (2:4)

Keep the 2 largest of every 4 consecutive weights. It is the only sparsity pattern with broad tensor-core support, and it maps to the sparse roof (2x at best). SparseGPT showed one-shot 50% sparsity with minimal loss and 60% with negligible perplexity increase on OPT-175B/BLOOM-176B, and generalizes to 2:4 and 4:8 (https://arxiv.org/abs/2301.00774). Wanda gets similar results with no retraining or weight update by scoring `|w| × ||x||` per output (https://arxiv.org/abs/2306.11695).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Four pruning patterns on the same weight grid. Unstructured removes scattered cells, which saves memory but not dense compute. 2 to 4 keeps two of each four cells, which sparse tensor cores run at twice the throughput. Channel pruning removes whole columns, shrinking the matrix. Block pruning removes whole 2 by 2 tiles.">
<text class="h" x="20" y="22">What you prune decides what speeds up</text>
<text class="s ac" x="70" y="48" text-anchor="middle">unstructured</text>
<text class="s ac" x="180" y="48" text-anchor="middle">2:4</text>
<text class="s ac" x="300" y="48" text-anchor="middle">channel</text>
<text class="s ac" x="420" y="48" text-anchor="middle">block</text>
<g>
<rect class="bx" x="30" y="58" width="80" height="80"/>
<rect class="fa" x="31" y="59" width="18" height="18"/>
<rect class="fa" x="69" y="59" width="18" height="18"/>
<rect class="fa" x="50" y="78" width="18" height="18"/>
<rect class="fa" x="88" y="97" width="18" height="18"/>
<rect class="fa" x="31" y="116" width="18" height="18"/>
<rect class="fa" x="69" y="116" width="18" height="18"/>
</g>
<g>
<rect class="bx" x="140" y="58" width="80" height="80"/>
<rect class="fa" x="141" y="59" width="18" height="18"/>
<rect class="fa" x="160" y="59" width="18" height="18"/>
<rect class="fa" x="179" y="78" width="18" height="18"/>
<rect class="fa" x="198" y="78" width="18" height="18"/>
<rect class="fa" x="141" y="97" width="18" height="18"/>
<rect class="fa" x="160" y="97" width="18" height="18"/>
<rect class="fa" x="179" y="117" width="18" height="18"/>
<rect class="fa" x="198" y="117" width="18" height="18"/>
</g>
<g>
<rect class="bx" x="250" y="58" width="80" height="80"/>
<rect class="fa" x="251" y="59" width="18" height="80"/>
<rect class="fa" x="270" y="59" width="18" height="80"/>
<rect class="fa" x="289" y="59" width="18" height="80"/>
</g>
<g>
<rect class="bx" x="360" y="58" width="80" height="80"/>
<rect class="fa" x="361" y="59" width="38" height="38"/>
<rect class="fa" x="401" y="99" width="38" height="38"/>
</g>
<text class="s wa" x="70" y="164" text-anchor="middle">same dense</text>
<text class="s wa" x="70" y="181" text-anchor="middle">matmul</text>
<text class="s ok" x="180" y="164" text-anchor="middle">sparse cores</text>
<text class="s ok" x="180" y="181" text-anchor="middle">up to 2x</text>
<text class="s ok" x="300" y="164" text-anchor="middle">smaller dense</text>
<text class="s ok" x="300" y="181" text-anchor="middle">matmul</text>
<text class="s ok" x="420" y="164" text-anchor="middle">smaller dense</text>
<text class="s ok" x="420" y="181" text-anchor="middle">matmul</text>
<line class="gr" x1="20" y1="200" x2="460" y2="200"/>
<text class="s m" x="20" y="226">SparseGPT, Wanda: one-shot, no retraining, 50–60%</text>
<text class="s m" x="20" y="246">LLM-Pruner, Sheared LLaMA, ShortGPT: remove whole</text>
<text class="s m" x="20" y="264">heads, layers, channels, then retrain or distill</text>
<text class="s m" x="20" y="292">Rule: prune in the shape your hardware can skip.</text>
<text class="s ok" x="20" y="314">Otherwise you saved memory, not time.</text>
</svg>
<figcaption>Unstructured zeros leave the dense matmul intact; 2:4 uses sparse tensor cores; channel and block pruning make the matrix itself smaller.</figcaption>
</figure>

## 4. Quantization precision

Quantization stores weights and/or activations in fewer bits. The design space is (format, granularity, what is quantized, how scales are chosen).

### Formats

- **FP32 / TF32 / FP16 / BF16.** BF16 keeps FP32's exponent range with 8 mantissa bits; FP16 has 10 mantissa bits but a narrow range. Training usually uses BF16 for stability.
- **FP8.** E4M3 (4 exponent, 3 mantissa) and E5M2, matching 16-bit training quality in the FP8 paper's experiments (Micikevicius et al.: https://arxiv.org/abs/2209.05433).
- **MX formats.** A shared scale per block (e.g. 32 elements) plus narrow elements, including MXFP4 (E2M1). The MX paper shows sub-8-bit weights, activations and gradients can train generative models with minimal loss (https://arxiv.org/abs/2310.10537).
- **INT8 / INT4.** Integer with a scale and zero point. Asymmetric INT8 with integer-only arithmetic is the mobile-inference standard (Jacob et al.: https://arxiv.org/abs/1712.05877).
- **NF4.** 4-bit NormalFloat, whose levels are quantiles of a normal distribution, used for QLoRA's frozen base model (https://arxiv.org/abs/2305.14314).
- **Ternary / 1-bit.** BitNet b1.58 stores `{-1, 0, 1}`: `log2(3) ≈ 1.58` bits per weight, matching FP16 quality at equal size and tokens in the paper's experiments (https://arxiv.org/abs/2402.17764). bitnet.cpp reports up to 6.25x speedup on edge CPUs from lookup-table kernels (https://arxiv.org/abs/2502.11880).

### Granularity and the outlier problem

One scale for a whole tensor is cheap but inaccurate; one scale per group is accurate but adds metadata. The recurring obstacle is **outlier features**:

- LLM.int8() found a few activation dimensions with huge magnitudes and kept them in 16-bit while quantizing the rest to INT8, halving memory with no degradation (https://arxiv.org/abs/2208.07339).
- SmoothQuant migrates activation outliers into weights with an equivalent per-channel scaling, enabling W8A8 for all matmuls (https://arxiv.org/abs/2211.10438).
- GPTQ quantizes one layer at a time using approximate second-order (Hessian) information, reaching 175B in about four GPU hours at 3–4 bits (https://arxiv.org/abs/2210.17323).
- AWQ observes that protecting only ~1% of salient weight channels, chosen from activation statistics, removes most of the error (https://arxiv.org/abs/2306.00978).
- QuaRot and SpinQuant rotate weights/activations so outliers cancel, enabling 4-bit weights, activations and KV cache; QuaRot retains 99% of zero-shot performance on Llama2-70B (https://arxiv.org/abs/2404.00456; https://arxiv.org/abs/2405.16406).

### What is quantized

- **Weights only (W4A16)**: shrinks memory and helps decode; prefill math is unchanged.
- **Weights + activations (W8A8, W4A4)**: uses low-precision tensor cores, helping both phases.
- **KV cache**: 2-bit KV via KIVI, per-channel keys and per-token values, no tuning (https://arxiv.org/abs/2402.02750). Directly raises batch size and context.
- **Gradients / optimizer states**: for training and fine-tuning (QLoRA keeps a 4-bit frozen base and trains 16-bit adapters: https://arxiv.org/abs/2305.14314).

### QAT vs PTQ

Post-training quantization (PTQ) needs only calibration data; quantization-aware training (QAT) simulates rounding in the forward pass and uses a straight-through estimator for the backward pass (Bengio et al.: https://arxiv.org/abs/1308.3432), usually with fake-quant nodes (Jacob et al.: https://arxiv.org/abs/1712.05877). PTQ is cheaper and is the norm at LLM scale; QAT wins at very low bit-widths.

## 5. The distill, prune, quantize pipeline

The three techniques are complementary because they attack different resources: pruning removes structure, distillation recovers quality, quantization removes bits.

### Distillation

A teacher's soft distribution carries more information than hard labels (Hinton et al.: https://arxiv.org/abs/1503.02531). DistilBERT kept 97% of BERT's language understanding at 40% fewer parameters and 60% faster (https://arxiv.org/abs/1910.01108); TinyBERT distilled attention and hidden states in two stages (https://arxiv.org/abs/1909.10351); MiniLM distilled self-attention relations (https://arxiv.org/abs/2002.10957); MiniLLM uses reverse KL and on-policy data for generative LLMs (https://arxiv.org/abs/2306.08543).

### Order matters

1. **Prune first** (structure), because it changes the shape.
2. **Distill / retrain** on the pruned shape, because pruning hurts and the teacher can refill the lost capacity. Minitron does exactly this (https://arxiv.org/abs/2407.14679).
3. **Quantize last**, because it is the cheapest to apply and the most sensitive to calibration; pruning before quantization also gives a smaller matrix to calibrate.

Deep Compression showed the combined pipeline long before LLMs: prune 9–13x of connections, cluster the remaining weights to 5-bit centroids (from 32), then Huffman-code, for 35–49x storage reduction with no accuracy loss and 3–4x layerwise speedup (https://arxiv.org/abs/1510.00149). SparseGPT explicitly supports composing with weight quantization (https://arxiv.org/abs/2301.00774).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A compression pipeline. A 100 percent baseline model is pruned to a smaller structure, retrained or distilled to recover quality, then quantized to fewer bits, and finally gated by an evaluation check before deployment.">
<defs><marker id="r251pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A pipeline, not a single trick</text>
<rect class="bx" x="20" y="44" width="100" height="44" rx="6"/>
<text class="s" x="70" y="63" text-anchor="middle">baseline</text>
<text class="s m" x="70" y="80" text-anchor="middle">BF16, 100%</text>
<path class="la" d="M120,66 H152" marker-end="url(#r251pa)"/>
<rect class="bxa" x="154" y="44" width="100" height="44" rx="6"/>
<text class="s" x="204" y="63" text-anchor="middle">prune</text>
<text class="s m" x="204" y="80" text-anchor="middle">structure</text>
<path class="la" d="M254,66 H286" marker-end="url(#r251pa)"/>
<rect class="bxa" x="288" y="44" width="100" height="44" rx="6"/>
<text class="s" x="338" y="63" text-anchor="middle">distill</text>
<text class="s m" x="338" y="80" text-anchor="middle">recover</text>
<path class="la" d="M338,88 V118" marker-end="url(#r251pa)"/>
<rect class="bxa" x="288" y="120" width="100" height="44" rx="6"/>
<text class="s" x="338" y="139" text-anchor="middle">quantize</text>
<text class="s m" x="338" y="156" text-anchor="middle">fewer bits</text>
<path class="la" d="M288,142 H254" marker-end="url(#r251pa)"/>
<rect class="bxo" x="154" y="120" width="100" height="44" rx="6"/>
<text class="s" x="204" y="139" text-anchor="middle">evaluate</text>
<text class="s m" x="204" y="156" text-anchor="middle">quality + speed</text>
<path class="lo" d="M204,164 V196" marker-end="url(#r251pa)"/>
<rect class="bxo" x="154" y="198" width="100" height="44" rx="6"/>
<text class="s" x="204" y="217" text-anchor="middle">deploy</text>
<text class="s m" x="204" y="234" text-anchor="middle">Pareto point</text>
<text class="s m" x="20" y="126">each stage trades</text>
<text class="s m" x="20" y="144">a resource for</text>
<text class="s m" x="20" y="162">quality; measure</text>
<text class="s m" x="20" y="180">after every one</text>
<text class="s m" x="20" y="214">Deep Compression:</text>
<text class="s m" x="20" y="232">prune → quantize → Huffman</text>
<text class="s ok" x="20" y="250">35–49x smaller, same accuracy</text>
<text class="s m" x="20" y="278">Minitron: prune → distill, 2–4x</text>
</svg>
<figcaption>Each stage buys a different resource: pruning shrinks structure, distillation recovers quality, quantization drops bits. Re-measure after every stage because the losses compound.</figcaption>
</figure>

## 6. Hardware–software co-design

Efficiency is not a property of an algorithm alone; it is a property of an algorithm *on* a machine. Co-design means shaping both at once.

### Hardware shaped for the workload

- **Systolic arrays.** The TPU packs a 65,536-MAC 8-bit matrix-multiply unit with 28 MiB of software-managed on-chip memory, reaching 92 TOPS, and its deterministic execution matches p99 latency requirements better than CPU-style caches and out-of-order execution (Jouppi et al.: https://arxiv.org/abs/1704.04760).
- **Tensor cores and low-precision datapaths.** Each precision generation (TF32 → BF16 → FP8 → FP4) doubles throughput on the same die; Blackwell adds native sub-8-bit support including MXFP6/MXFP4 (https://en.wikipedia.org/wiki/Blackwell_(microarchitecture)).
- **Sparse datapaths.** 2:4 sparse tensor cores exist only because the hardware was built for that exact pattern.
- **HBM hierarchy.** Massive bandwidth (2–3 TB/s) but small SRAM (tens of MiB) forces tiling.

### Software shaped for the hardware

- **FlashAttention** is the canonical example: exact attention, tiled so the `n × n` matrix never leaves SRAM, cutting HBM traffic and giving 2–4x wall-clock speedups (https://arxiv.org/abs/2205.14135).
- **PagedAttention** stores the KV cache in fixed pages with near-zero waste and sharing, giving 2–4x serving throughput (https://arxiv.org/abs/2309.06180).
- **Head sharing** (MQA → GQA → MLA) reduces KV bytes, which is the decode bottleneck.
- **Speculative decoding** spends spare compute to save bandwidth-bound steps: a small draft proposes, the large model verifies in parallel, and the output distribution is unchanged (https://arxiv.org/abs/2211.17192; https://arxiv.org/abs/2302.01318). Medusa adds extra decoding heads (https://arxiv.org/abs/2401.10774); EAGLE-2 reports 3.05–4.26x (https://arxiv.org/abs/2406.16858).
- **Conditional compute** (MoE) spends memory instead of FLOPs: Switch simplified routing to top-1 (https://arxiv.org/abs/2101.03961), Mixtral routes to 2 of 8 experts (https://arxiv.org/abs/2401.04088).
- **Training systems**: ZeRO removes redundant optimizer/gradient copies across data-parallel ranks (https://arxiv.org/abs/1910.02054); Megatron-LM does intra-layer model parallelism, hitting 15.1 PFLOP/s at 76% scaling efficiency on 512 GPUs (https://arxiv.org/abs/1909.08053).

The loop is: new workload → identify the bottleneck → add a hardware feature → rewrite the algorithm around it → benchmark → repeat. FlashAttention only exists because someone asked what the GPU was actually waiting on.

## 7. Efficiency benchmarking

A benchmark is a claim; you must state what was measured, on what, against which quality bar.

### What to report

- **Quality**: task accuracy (lm-evaluation-harness: https://github.com/EleutherAI/lm-evaluation-harness) and/or perplexity/KL on a held-out set. Never report speed alone for a lossy method.
- **Speed**: TTFT, TPOT/ITL, end-to-end latency at p50/p95/p99, throughput (tokens/s, requests/s), at declared batch sizes and concurrency.
- **Memory**: weights, KV cache, peak activation, and the batch/context at which it OOMs.
- **Power and energy**: watts, joules per token, tokens per joule (MLPerf Power measures system AC power at the wall: https://mlcommons.org/benchmarks/inference-datacenter/).
- **Environment**: hardware, driver, framework, model revision, quantization format, warmup, input/output lengths.

### MLPerf: the reference rules

MLPerf Inference defines four scenarios (SingleStream, MultiStream, Server, Offline), each with its own load pattern and metric, plus latency constraints and compliance rules; it separates Closed (same model, apples-to-apples) from Open (any model) divisions and Available from Preview systems (https://mlcommons.org/benchmarks/inference-datacenter/). Power is reported as system power for Server/Offline and energy per stream for Single/MultiStream.

### Practical tooling

- `vllm bench latency` and `vllm bench throughput` for the two standard views, `vllm bench sweep` to vary parameters, and `vllm bench sweep plot_pareto` to draw the frontier (https://docs.vllm.ai/en/latest/benchmarks/).
- MFU/HFU to separate "my kernel is slow" from "my model is inefficient" (https://arxiv.org/abs/2204.02311).

### Pitfalls

Warm-up vs steady state; comparing a quantized model to an unquantized one without checking quality; reporting throughput at a latency the SLO forbids; different batch sizes on each side; tokenizer differences changing "tokens/s"; measuring a cached prompt as if it were fresh; single-run noise on shared GPUs.

## 8. Pareto optimality and model selection

Efficiency choices are multi-objective: quality, latency, memory, energy, cost. A configuration **dominates** another if it is at least as good on every axis and better on at least one. The **Pareto frontier** is the set of non-dominated configurations.

- A point *below* the frontier is waste: some other configuration is better on every axis.
- Moving *along* the frontier is a trade-off (4-bit instead of 8-bit: less memory, maybe less accuracy).
- Moving the frontier *out* is progress (a better kernel, a better pruning method).

Examples of the same idea in different spaces: Chinchilla's "efficient frontier" of loss vs FLOPs (https://arxiv.org/abs/2203.15556), EfficientNet's compound scaling of depth/width/resolution instead of one axis (https://arxiv.org/abs/1905.11946), MLPerf's joint performance-and-power reporting, and vLLM's `plot_pareto` for latency vs throughput.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A Pareto plot of quality against latency. Five configurations are dots. The frontier runs through the best ones. One dot sits below and right of the frontier, dominated: another configuration is both faster and better. The knee is marked where more latency stops buying much quality.">
<text class="h" x="20" y="22">Quality vs latency: read the frontier</text>
<path class="ln" d="M60,250 H450"/>
<path class="ln" d="M60,250 V40"/>
<text class="s m" x="255" y="278" text-anchor="middle">latency (ms/token) →</text>
<text class="s m" x="20" y="145" transform="rotate(-90 20 145)" text-anchor="middle">quality →</text>
<path class="lo" d="M75,230 L130,180 L200,130 L290,100 L420,90"/>
<circle class="fo" cx="75" cy="230" r="5"/>
<text class="s m" x="84" y="236">FP16</text>
<circle class="fo" cx="130" cy="180" r="5"/>
<text class="s m" x="139" y="186">INT8</text>
<circle class="fo" cx="200" cy="130" r="5"/>
<text class="s m" x="209" y="136">4-bit</text>
<circle class="fo" cx="290" cy="100" r="5"/>
<text class="s m" x="299" y="106">pruned</text>
<circle class="fo" cx="420" cy="90" r="5"/>
<text class="s m" x="380" y="78" text-anchor="end">pruned+4-bit</text>
<circle class="fw" cx="250" cy="200" r="5"/>
<text class="s wa" x="260" y="206">dominated</text>
<circle class="fa" cx="290" cy="100" r="10"/>
<text class="s ac" x="305" y="128">knee</text>
<text class="s m" x="60" y="60">up and left is better</text>
</svg>
<figcaption>Every dot is one deployment configuration. The line joins the non-dominated ones; the red dot is strictly beaten on both axes, so nobody should ship it. Choice along the line depends on your latency budget.</figcaption>
</figure>

### Model selection

Pick by the deployment constraint first, then quality:

1. Fix the SLO (latency, memory, cost) and the task quality bar.
2. Eliminate configurations that violate either.
3. Among the survivors, take the Pareto-best quality per unit cost.
4. Re-check on real prompts, not only benchmark suites.

Parameter count is a poor selector on its own: a 7B at 4-bit and a 3B at 16-bit can cross on the frontier, and an MoE can have more total parameters but fewer active FLOPs.

## 9. Evaluation sketch

A compact, honest evaluation for any compression result:

```
quality:   task accuracy on 3+ suites (e.g. MMLU, GSM8K, HellaSwag) + perplexity
           + a long-context check + a safety/refusal spot check
speed:     TTFT, TPOT, p50/p99 end-to-end, tokens/s at fixed concurrency
memory:    weights, KV bytes/token, peak batch × context before OOM
energy:    joules per 1k output tokens (if you can measure power)
baseline:  same model, same hardware, same prompts, unquantized/unpruned
gate:      fail if quality drops more than X on any suite, or p99 regresses
```

Report the delta on every axis, not a single score. A 4x memory saving with a 10-point accuracy drop is not a win unless the task allows it.

## 10. Compression failure modes

- **Counting parameters instead of measuring latency**: 90% unstructured sparsity that runs at dense speed.
- **Quantizing before pruning**: calibration on a matrix that will disappear.
- **Skipping the quality gate**: perplexity looks fine while a reasoning benchmark collapses.
- **Calibration mismatch**: quantization calibrated on generic text, deployed on code or long documents.
- **Outlier blow-up**: one unhandled activation channel wrecks INT4; check per-channel ranges.
- **KV cache ignored**: weights shrink but the cache still OOMs at long context.
- **FP16 overflow**: use BF16 for training and wide-range formats for scales.
- **Batch-1 benchmarks generalized to a server**: decode is bandwidth-bound at batch 1 but becomes compute-bound at high batch.
- **Pareto illusions**: a "dominated" point may just have had a bad kernel; fix the implementation before judging the method.
- **Distillation collapse**: a student trained only on teacher outputs inherits its errors; mix in hard labels/data.
- **Layer pruning hurting reasoning more than perplexity suggests**: test multi-step tasks, not just next-token loss.
- **Benchmark overfitting**: MMLU contamination and prompt-format sensitivity.

## Sources

**Metrics and hardware**
- Williams, Waterman, Patterson, *Roofline*, CACM 2009: https://dl.acm.org/doi/10.1145/1498765.1498785 · https://en.wikipedia.org/wiki/Roofline_model
- Kaplan et al., *Scaling Laws for Neural Language Models*: https://arxiv.org/abs/2001.08361
- Hoffmann et al., *Training Compute-Optimal Large Language Models*: https://arxiv.org/abs/2203.15556
- Gholami et al., *AI and Memory Wall*: https://arxiv.org/abs/2403.14123
- Chowdhery et al., *PaLM*: https://arxiv.org/abs/2204.02311
- NVIDIA A100 datasheet: https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
- NVIDIA H100: https://www.nvidia.com/en-us/data-center/h100/
- Horowitz, *Computing's Energy Problem*, ISSCC 2014: https://doi.org/10.1109/ISSCC.2014.6757323
- Gholami et al., *Survey of Quantization Methods*: https://arxiv.org/abs/2103.13630
- Kipply, *Transformer Inference Arithmetic*: https://kipp.ly/transformer-inference-arithmetic/

**Pruning**
- Han et al., *Learning both Weights and Connections*: https://arxiv.org/abs/1506.02626
- Han et al., *Deep Compression*: https://arxiv.org/abs/1510.00149
- Zhu & Gupta, *To prune, or not to prune*: https://arxiv.org/abs/1710.01878
- Frankle & Carbin, *Lottery Ticket Hypothesis*: https://arxiv.org/abs/1803.03635
- Li et al., *Pruning Filters for Efficient ConvNets*: https://arxiv.org/abs/1608.08710
- Liu et al., *Network Slimming*: https://arxiv.org/abs/1708.06519
- Frantar & Alistarh, *SparseGPT*: https://arxiv.org/abs/2301.00774
- Sun et al., *Wanda*: https://arxiv.org/abs/2306.11695
- Ma et al., *LLM-Pruner*: https://arxiv.org/abs/2305.11627
- Xia et al., *Sheared LLaMA*: https://arxiv.org/abs/2310.06694
- Muralidharan et al., *Minitron*: https://arxiv.org/abs/2407.14679
- Men et al., *ShortGPT*: https://arxiv.org/abs/2403.03853
- NVIDIA, *2:4 structured sparsity*: https://developer.nvidia.com/blog/structured-sparsity-in-the-nvidia-ampere-architecture-and-applications-in-search-engines/

**Quantization**
- Dettmers et al., *LLM.int8()*: https://arxiv.org/abs/2208.07339
- Xiao et al., *SmoothQuant*: https://arxiv.org/abs/2211.10438
- Frantar et al., *GPTQ*: https://arxiv.org/abs/2210.17323
- Lin et al., *AWQ*: https://arxiv.org/abs/2306.00978
- Dettmers et al., *QLoRA*: https://arxiv.org/abs/2305.14314
- Liu et al., *KIVI*: https://arxiv.org/abs/2402.02750
- Ashkboos et al., *QuaRot*: https://arxiv.org/abs/2404.00456
- Liu et al., *SpinQuant*: https://arxiv.org/abs/2405.16406
- Wang et al., *BitNet b1.58*: https://arxiv.org/abs/2402.17764
- bitnet.cpp: https://arxiv.org/abs/2502.11880
- Jacob et al., *Integer-Arithmetic-Only Inference*: https://arxiv.org/abs/1712.05877
- Bengio et al., *Straight-Through Estimator*: https://arxiv.org/abs/1308.3432
- Micikevicius et al., *FP8 Formats for Deep Learning*: https://arxiv.org/abs/2209.05433
- Rouhani et al., *Microscaling Data Formats*: https://arxiv.org/abs/2310.10537
- llama.cpp quantize docs: https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md

**Distillation**
- Hinton et al., *Distilling the Knowledge in a Neural Network*: https://arxiv.org/abs/1503.02531
- Sanh et al., *DistilBERT*: https://arxiv.org/abs/1910.01108
- Jiao et al., *TinyBERT*: https://arxiv.org/abs/1909.10351
- Wang et al., *MiniLM*: https://arxiv.org/abs/2002.10957
- Gu et al., *MiniLLM*: https://arxiv.org/abs/2306.08543

**Architecture and systems**
- Dao et al., *FlashAttention*: https://arxiv.org/abs/2205.14135
- Kwon et al., *PagedAttention / vLLM*: https://arxiv.org/abs/2309.06180
- Shazeer, *Multi-Query Attention*: https://arxiv.org/abs/1911.02150
- Ainslie et al., *GQA*: https://arxiv.org/abs/2305.13245
- DeepSeek-AI, *DeepSeek-V2 (MLA)*: https://arxiv.org/abs/2405.04434
- Leviathan et al., *Speculative Decoding*: https://arxiv.org/abs/2211.17192
- Chen et al., *Speculative Sampling*: https://arxiv.org/abs/2302.01318
- Cai et al., *Medusa*: https://arxiv.org/abs/2401.10774
- Li et al., *EAGLE-2*: https://arxiv.org/abs/2406.16858
- Fedus et al., *Switch Transformers*: https://arxiv.org/abs/2101.03961
- Jiang et al., *Mixtral of Experts*: https://arxiv.org/abs/2401.04088
- Rajbhandari et al., *ZeRO*: https://arxiv.org/abs/1910.02054
- Shoeybi et al., *Megatron-LM*: https://arxiv.org/abs/1909.08053
- Jouppi et al., *In-Datacenter Performance Analysis of a TPU*: https://arxiv.org/abs/1704.04760
- Tan & Le, *EfficientNet*: https://arxiv.org/abs/1905.11946
- Strubell et al., *Energy and Policy Considerations for Deep Learning in NLP*: https://arxiv.org/abs/1906.02243

**Benchmarking**
- MLPerf Inference: https://mlcommons.org/benchmarks/inference-datacenter/
- EleutherAI, *lm-evaluation-harness*: https://github.com/EleutherAI/lm-evaluation-harness
- vLLM benchmark CLI: https://docs.vllm.ai/en/latest/benchmarks/
- vLLM metrics: https://github.com/vllm-project/vllm/blob/main/docs/design/metrics.md
