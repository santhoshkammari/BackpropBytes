# 470 — Shrinking the Recipe: Optimization for Production

**Part:** 12 MLOps > Deployment & Serving
**Status:** done
**Started:** 2026-12-22
**Method:** Search the field → read primary sources (papers, framework docs) → notes → report

Serving works: the model answers requests. The next problem is that it answers them too slowly or too expensively. **Optimization** keeps the same answer while shrinking what it costs to produce: fewer bytes moved, fewer FLOPs, fewer kernel launches, less idle hardware. Every technique here trades something (usually accuracy, engineering time, or flexibility) for speed, size, or cost. The production job is to pick the trades that fit a latency target, an accuracy budget and a bill.

The site's long read on this section tells the restaurant story (the model is the chef, the server is the kitchen) and the first-pass version of quantization, pruning, distillation and compilation: [Deployment & Serving](../notes/deployment-serving.html). This note goes deeper: the numbers, the mechanisms, where each technique breaks, and how to measure whether it worked.

## 1. The budget: five quantities, one objective

A deployed model is judged on five things at once:

| Quantity | Typical measure | Who feels it |
|---|---|---|
| Quality | task metric on slices, not just the average | the user |
| Latency | p50 / p95 / p99, TTFT, time per output token | the user, per request |
| Throughput | requests/s or tokens/s at a given concurrency | the platform, the bill |
| Memory | weights + KV cache + activations | what hardware can run it |
| Cost / energy | $ per 1k requests, joules per token | the owner |

Optimization is a **constrained** problem, not a maximization. The production statement is usually "cheapest configuration whose p99 stays under 300 ms and whose quality metric stays within 1 point of the baseline". That is why a single speedup number is meaningless without the accuracy and the latency percentile next to it: a 4x faster model that loses two points of recall on one class may be a worse deployment.

Two laws keep expectations honest:

- **Amdahl's law.** If you speed up a fraction `f` of the time by `k`, total speedup is `1 / ((1-f) + f/k)`. Halving the model time when the model is 30% of a request gives `1/(0.7+0.15) = 1.18x`, not 2x. Always find the other 70% first (queueing, pre/post-processing, network).
- **Little's law.** `concurrency = arrival rate × time in system`. If 100 requests/s arrive and each takes 200 ms, 20 requests are in flight. That number sizes your batch and your replicas; ignoring it is how people buy GPUs they do not need.

### Latency is a distribution, not a number

Report percentiles. Averages hide the user who waited 4 seconds. Why tails matter so much at scale: if 1% of requests are slow and a user request fans out to 100 services, the chance that at least one is slow is `1 - 0.99^100 ≈ 63%` (Dean & Barroso, "The Tail at Scale", CACM 2013: https://research.google/pubs/the-tail-at-scale/). Tail latency is also self-reinforcing: at high utilization, queues grow, so a small increase in service time produces a large increase in p99. Capacity planning targets 60-80% utilization for exactly this reason.

For LLM serving, the two latency numbers are separate: **TTFT** (time to first token: prefill + queue) and **TPOT** (time per output token: decode). A chat user feels TTFT once and TPOT on every token.

## 2. Where the time goes: the roofline

Hardware has two speeds: how many FLOPs it can do, and how many bytes it can move. The ratio is the machine's **balance point**, measured in FLOPs per byte. A GPU with 300 TFLOP/s of FP16 compute and 2 TB/s of memory bandwidth balances at `300e12 / 2e12 = 150 FLOP/byte`.

A workload has an **arithmetic intensity**: FLOPs performed per byte read or written. Plot both and you get the **roofline** (Williams, Waterman & Patterson, 2009: https://dl.acm.org/doi/10.1145/1498765.1498785). Below the balance point you are **memory-bound** (the GPU waits on data); above it you are **compute-bound** (the roof is flat, more intensity does not help).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A roofline: attainable FLOP per second rises with arithmetic intensity up to the machine balance of 150 FLOP per byte, then stays flat at the compute roof. Decode at batch 1 sits far left at about 1 FLOP per byte, batch 32 moves right, and prefill sits under the flat roof.">
<text class="h" x="10" y="20">The roofline: speed is min(compute, bandwidth × intensity)</text>
<path class="ln" d="M40,250 H460"/>
<path class="ln" d="M40,250 V30"/>
<text class="s m" x="40" y="270">memory-bound</text>
<text class="s m" x="190" y="270">arithmetic intensity (FLOP/byte) →</text>
<text class="s m" x="420" y="270">compute-bound</text>
<text class="s m" x="20" y="40">FLOP/s</text>
<path class="la" d="M40,250 L250,90 H460"/>
<path class="ln dash" d="M250,90 V250"/>
<text class="s ac" x="250" y="286" text-anchor="middle">ridge = 150</text>
<circle class="fa" cx="100" cy="204" r="5"/>
<text class="s" x="110" y="200">decode, batch 1</text>
<text class="s m" x="110" y="216">≈ 1 FLOP/byte: reads 14 GB of weights</text>
<circle class="fa" cx="180" cy="143" r="5"/>
<text class="s" x="190" y="140">decode, batch 32</text>
<circle class="fo" cx="380" cy="90" r="5"/>
<text class="s" x="330" y="76">prefill / big GEMM</text>
<text class="s m" x="40" y="292">the roof is set by hardware; the point is set by batch, shapes and precision</text>
</svg>
<figcaption>A workload's position on the x-axis decides whether making the numbers smaller (precision) or the work bigger (batching) helps.</figcaption>
</figure>

This single picture explains most LLM serving behavior:

- **Prefill** (the prompt) processes `T` tokens in parallel: big matrix-matrix products, high intensity, compute-bound. More FLOPs = more time; batching helps only up to the roof.
- **Decode** (one token at a time) is one skinny matrix-vector product per layer. To produce one token it must read *every weight* and the whole KV cache. For a 7B model in FP16 that is 14 GB of reads for ~14 GFLOPs: intensity ≈ 1 FLOP/byte, 150x below the ridge. Decode is memory-bound, so:
  - batching raises intensity almost linearly (weights are read once, shared by the batch),
  - quantizing weights directly cuts the bytes per step (4-bit weights = 4x fewer bytes),
  - and a faster GPU helps only in proportion to its bandwidth.

A concrete ceiling, ignoring compute and kernel gaps: 14 GB of weights at 2 TB/s is 7 ms per token, so about 143 tokens/s for a single sequence; a batch of 32 amortizes the weight read to ~0.22 ms per token per sequence. Real numbers are lower (kernel launch, attention, sampling), but the ceiling tells you which lever matters.

## 3. The four layers of optimization

Optimization happens at four layers, and the cheapest wins are usually not at the model layer.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Four layers of optimization: model (quantize, prune, distill) buys fewer bytes and FLOPs; compiler (fuse, layout, autotune) buys fewer kernels and less memory traffic; runtime (batch, cache, speculate) buys higher hardware utilization; system (replicas, parallelism, routing) buys more capacity. All keep the same accuracy budget and lower cost per request.">
<defs><marker id="r470a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r470b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="70" y="18" text-anchor="middle">layer</text>
<text class="s m" x="255" y="18" text-anchor="middle">what you do</text>
<text class="s m" x="420" y="18" text-anchor="middle">what you buy</text>
<rect class="bxa" x="10" y="28" width="120" height="52" rx="6"/><text class="h" x="70" y="50" text-anchor="middle">Model</text><text class="s m" x="70" y="68" text-anchor="middle">quantize, prune, distill</text>
<rect class="bx" x="150" y="28" width="210" height="52" rx="6"/><text class="s" x="255" y="50" text-anchor="middle">fewer bits per weight</text><text class="s" x="255" y="68" text-anchor="middle">fewer FLOPs per token</text>
<text class="s ok" x="420" y="58" text-anchor="middle">smaller, faster</text>
<rect class="bxa" x="10" y="100" width="120" height="52" rx="6"/><text class="h" x="70" y="122" text-anchor="middle">Compiler</text><text class="s m" x="70" y="140" text-anchor="middle">fuse, layout, autotune</text>
<rect class="bx" x="150" y="100" width="210" height="52" rx="6"/><text class="s" x="255" y="122" text-anchor="middle">one kernel instead of three</text><text class="s" x="255" y="140" text-anchor="middle">best kernel for this GPU</text>
<text class="s ok" x="420" y="130" text-anchor="middle">less traffic</text>
<rect class="bxa" x="10" y="172" width="120" height="52" rx="6"/><text class="h" x="70" y="194" text-anchor="middle">Runtime</text><text class="s m" x="70" y="212" text-anchor="middle">batch, cache, speculate</text>
<rect class="bx" x="150" y="172" width="210" height="52" rx="6"/><text class="s" x="255" y="194" text-anchor="middle">many requests per pass</text><text class="s" x="255" y="212" text-anchor="middle">reuse work already done</text>
<text class="s ok" x="420" y="202" text-anchor="middle">higher use</text>
<rect class="bxa" x="10" y="244" width="120" height="52" rx="6"/><text class="h" x="70" y="266" text-anchor="middle">System</text><text class="s m" x="70" y="284" text-anchor="middle">replicas, parallel, route</text>
<rect class="bx" x="150" y="244" width="210" height="52" rx="6"/><text class="s" x="255" y="266" text-anchor="middle">more GPUs, right placement</text><text class="s" x="255" y="284" text-anchor="middle">send each request to the best one</text>
<text class="s ok" x="420" y="274" text-anchor="middle">more capacity</text>
<path class="lo" d="M240,300 V316" marker-end="url(#r470b)"/>
<text class="s ok" x="240" y="328" text-anchor="middle">same accuracy budget, lower cost per request</text>
</svg>
<figcaption>Model-level compression is one layer; batching, kernels and placement often give more for less risk.</figcaption>
</figure>

The practical order follows the picture: measure, take the free wins at the compiler/runtime layers, then spend accuracy on the model layer only where it pays.

## 4. Precision: quantization

**Quantization** stores weights and/or activations in fewer bits. It is the highest-leverage optimization for inference because it attacks both memory capacity (fit a bigger model or batch on the same GPU) and memory bandwidth (fewer bytes per token), and on modern hardware it also unlocks faster arithmetic (INT8/FP8 tensor cores).

### 4.1 The number formats

| Format | Bits | Bytes | Exponent / mantissa | Range at a glance | Where it shows up |
|---|---:|---:|---|---|---|
| FP32 | 32 | 4 | 8 / 23 | huge | training baseline, CPU |
| TF32 | 19 | ~ | 8 / 10 | FP32 range | NVIDIA matmul default |
| FP16 | 16 | 2 | 5 / 10 | ±65k | mixed-precision training, inference |
| BF16 | 16 | 2 | 8 / 7 | FP32 range | training, inference |
| FP8 E4M3 | 8 | 1 | 4 / 3 | ±448 | H100+ inference and training |
| FP8 E5M2 | 8 | 1 | 5 / 2 | wider, coarser | gradients |
| INT8 | 8 | 1 | fixed point | −128…127 | CPU/GPU inference, W8A8 |
| FP4 E2M1 | 4 | 0.5 | 2 / 1 | ±6 with a scale | NVFP4/MXFP4 |
| INT4 | 4 | 0.5 | fixed point | −8…7 | weight-only LLM serving |
| Ternary | ~2 | 0.25 | {−1, 0, 1} | with a scale | research, extreme compression |

The FP8 formats were standardized for deep learning in Micikevicius et al. (2022: https://arxiv.org/abs/2209.05433): E4M3 trades range for precision and has no infinities (one NaN pattern), E5M2 keeps IEEE special values and is used where range matters. The paper shows FP8 matching 16-bit quality on CNNs, RNNs and transformers up to 175B parameters.

The important mental move: a format is a *representation*, and the useful question is not "how many bits" but **how many bits for this tensor, with what scale, and is there a kernel**.

### 4.2 The affine mapping

Uniform quantization maps a real value `r` to an integer code `q`:

```
r ≈ S × (q − Z)          S = (r_max − r_min) / (q_max − q_min)          Z = round(q_min − r_min / S)
```

`S` is the **scale** and `Z` the **zero point**. This is exactly the formula ONNX Runtime documents (https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html). Zero must be exactly representable, because zero padding and zeros in activations are everywhere; if `Z` is wrong, padding stops being neutral and accuracy leaks away.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: bytes per value for FP32 (4 bytes, four boxes), FP16 (2 bytes, two boxes), FP8 and INT8 (1 byte, one box), FP4 and INT4 (half a byte, half a box). Bottom: the affine decode r equals S times (q minus Z), with S = 0.01 and Z = 0 mapping codes -80, -20, 0, 40, 90 to values -0.8, -0.2, 0, 0.4, 0.9.">
<text class="h" x="10" y="20">Bytes per value</text>
<text class="s" x="10" y="53">FP32</text>
<rect class="bx" x="120" y="36" width="40" height="24"/><rect class="bx" x="160" y="36" width="40" height="24"/><rect class="bx" x="200" y="36" width="40" height="24"/><rect class="bx" x="240" y="36" width="40" height="24"/>
<text class="s" x="300" y="53">4 bytes</text>
<text class="s" x="10" y="93">FP16 / BF16</text>
<rect class="bxa" x="120" y="76" width="40" height="24"/><rect class="bxa" x="160" y="76" width="40" height="24"/>
<text class="s" x="300" y="93">2 bytes</text>
<text class="s" x="10" y="133">FP8 / INT8</text>
<rect class="bxo" x="120" y="116" width="40" height="24"/>
<text class="s" x="300" y="133">1 byte</text>
<text class="s" x="10" y="173">FP4 / INT4</text>
<rect class="bxo" x="120" y="156" width="20" height="24"/>
<text class="s" x="300" y="173">half a byte</text>
<text class="s m" x="120" y="200">one box = 1 byte</text>
<line class="gr" x1="10" y1="212" x2="470" y2="212"/>
<text class="h" x="10" y="236">Decode: r = S × (q − Z)</text>
<text class="s" x="10" y="258">S = 0.01, Z = 0:</text>
<text class="s mono m" x="120" y="258">q</text>
<text class="s mono m" x="200" y="258">-80</text>
<text class="s mono m" x="270" y="258">-20</text>
<text class="s mono m" x="340" y="258">0</text>
<text class="s mono m" x="400" y="258">40</text>
<text class="s mono m" x="450" y="258">90</text>
<text class="s mono m" x="120" y="282">r</text>
<text class="s mono" x="200" y="282">-0.8</text>
<text class="s mono" x="270" y="282">-0.2</text>
<text class="s mono" x="340" y="282">0</text>
<text class="s mono" x="400" y="282">0.4</text>
<text class="s mono" x="450" y="282">0.9</text>
<text class="s m" x="10" y="310">codes outside the calibrated range clip; that is where accuracy dies.</text>
</svg>
<figcaption>Fewer bits per value is the size win; the scale and zero point are what keep the values meaningful.</figcaption>
</figure>

### 4.3 Granularity: where the scale lives

One scale for the whole tensor is cheapest and worst: a single outlier stretches the range and every other value loses precision.

- **Per-tensor**: one `S`, `Z`.
- **Per-channel / per-axis**: one scale per output channel (standard for weights in CNNs).
- **Group-wise / block-wise**: one scale per group of `g` weights along the input dimension, typically `g = 128` (GPTQ/AWQ), 32 (MX formats) or 16 (NVFP4, with an extra FP32 per-tensor scale).
- **Per-token**: one scale per activation row, recomputed at runtime (dynamic).

Microscaling formats (MXFP8/MXFP4) formalize this: a block of 32 values shares an E8M0 (power-of-two) scale. NVFP4 uses blocks of 16 with an E4M3 scale plus a per-tensor FP32 scale, and its pretraining recipe (Random Hadamard transforms, 2D block scaling, stochastic rounding, selective high precision) is what makes 4-bit training match FP8 (NVIDIA, 2025: https://arxiv.org/abs/2509.25149).

### 4.4 The axes that actually matter in production

1. **Weight-only or weights + activations?** Weight-only (W4A16) cuts memory and bandwidth: great for memory-bound decode. W8A8 also speeds up compute-bound prefill and big batches, because both operands are integers. SmoothQuant made W8A8 practical for LLMs by migrating activation outliers into the weights with an equivalent per-channel scaling (Xiao et al., 2022: https://arxiv.org/abs/2211.10438; up to 1.56x speedup and 2x memory reduction, and 530B served within one node).
2. **Static or dynamic?** Static precomputes activation scales on calibration data and bakes them in; dynamic computes them per forward pass (more accurate, more overhead). ONNX Runtime's guidance: dynamic for RNNs and transformers, static for CNNs (https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
3. **PTQ or QAT?** Post-training quantization needs only a calibration set and minutes to hours. Quantization-aware training inserts fake-quant nodes and trains through them with a straight-through estimator, recovering most of the lost accuracy at the cost of a training run. Learned Step Size Quantization (Esser et al., 2019: https://arxiv.org/abs/1902.08153) learns the step size itself and reached full-precision baseline accuracy at 3 bits on ImageNet.
4. **Which format has a kernel?** This is the constraint nobody escapes. A 4-bit format without a fused dequant-GEMM kernel can be *slower* than FP16: QServe measured 20-90% runtime overhead from dequantization in existing INT4 methods (Lin et al., 2024: https://arxiv.org/abs/2405.04532). ONNX Runtime says the same plainly: quantization has overhead, and old hardware without int8 instructions can get worse performance (https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

### 4.5 The LLM quantization family tree

- **LLM.int8()** (Dettmers et al., 2022: https://arxiv.org/abs/2208.07339): vector-wise INT8 for most values, plus a 16-bit path for the few outlier dimensions. Halves memory and keeps 175B quality; more than 99.9% of values run in 8-bit.
- **SmoothQuant** (2022): smooth activation outliers into weights, W8A8.
- **GPTQ** (Frantar et al., 2022: https://arxiv.org/abs/2210.17323): one-shot weight-only, layer-by-layer, using approximate second-order (Hessian) information to decide the rounding order. 175B in ~4 GPU hours, 3-4 bits with negligible degradation, 3.25x (A100) / 4.5x (A6000) end-to-end over FP16. A 2025 analysis shows it is exactly Babai's nearest-plane algorithm on a lattice defined by the input Hessian (https://arxiv.org/abs/2507.18553).
- **AWQ** (Lin et al., 2023: https://arxiv.org/abs/2306.00978): protect the ~1% of weight channels that matter, identified by *activation* magnitude rather than weight magnitude, by scaling those channels up before quantization (an equivalent transform). No backprop, generalizes better; TinyChat gives >3x over Hugging Face FP16 on desktop and mobile GPUs.
- **Rotation methods**: QuaRot and SpinQuant multiply by orthogonal matrices (Hadamard, learned rotations) to spread outlier energy across channels without changing the output. QuaRot gets 4-bit weights, activations and KV cache for LLaMA-2 70B with ≤0.47 WikiText-2 perplexity loss and 99% of zero-shot performance (https://arxiv.org/abs/2404.00456). SpinQuant learns the rotations: 2.9 points from full precision on LLaMA-2 7B, beating QuaRot by up to 45.1% relative on LLaMA-3 8B (https://arxiv.org/abs/2405.16406).
- **NF4** (QLoRA, Dettmers et al., 2023: https://arxiv.org/abs/2305.14314): a 4-bit data type whose levels are placed at the quantiles of a normal distribution, information-theoretically optimal for normally distributed weights; plus double quantization of the scales and paged optimizers. Finetunes 65B on one 48GB GPU.
- **KV-cache quantization**: the cache is read on every decode step and grows with context, so quantizing it (FP8, INT4, KV4) is often a bigger win than weight bits at long context. QServe's W4A8KV4 is the co-design example (4-bit weights, 8-bit activations, 4-bit KV).
- **GGUF / llama.cpp**: a family of k-quants (Q4_K_M etc.) with mixed precision per block, popular for CPU and consumer-GPU serving.

### 4.6 What breaks, and how to catch it

- **Outliers.** A handful of channels have magnitudes 10-100x the rest; naive per-tensor INT8 destroys them. Every modern method is an outlier strategy (mixed precision, smoothing, rotation, activation-aware scaling).
- **Sensitive operations.** Softmax, LayerNorm and the KV cache tolerate fewer bits than linear weights. Keep them in higher precision unless you have evidence.
- **Distribution shift.** Calibration on English Wikipedia, serving on code or Indic text, is a quiet accuracy leak. Use in-domain calibration and evaluate on slices.
- **Metric blindness.** Accuracy can look flat while the output distribution moves. Divergence-based evaluation (e.g. https://arxiv.org/abs/2609.07664) and per-slice task metrics catch what the average hides.
- **The kernel gap.** Always re-time on the target hardware; a smaller file is not a faster service.

PyTorch's own quantization stack is being consolidated into torchao: the docs say `torch.ao.quantization` is deprecated and planned for deletion in 2.10 (https://docs.pytorch.org/docs/stable/quantization.html).

## 5. Structure: pruning and sparsity

**Pruning** removes weights, neurons, channels, heads or layers. It reduces parameters and (sometimes) FLOPs; it always needs care about what hardware can exploit.

- **Unstructured**: zero individual weights. Highest sparsity for a given accuracy, but the matrix keeps its shape. A dense GPU still multiplies the zeros, so you save storage, not time, unless the hardware has sparse engines. SparseGPT prunes 50-60% of GPT-family weights in one shot with minimal perplexity loss, in under 4.5 GPU hours on OPT-175B/BLOOM-176B (Frantar & Alistarh, 2023: https://arxiv.org/abs/2301.00774); Wanda does it without any weight update by scoring `|w| × activation` per output (Sun et al., 2023: https://arxiv.org/abs/2306.11695).
- **Structured**: remove whole channels, heads or layers. Lower maximum compression (often 30-50%), but the result is a smaller dense model that is faster on any hardware. Surveys: https://arxiv.org/abs/2303.00566 and https://arxiv.org/abs/2308.06767.
- **Semi-structured (2:4)**: exactly 2 non-zeros in every 4 along the hardware axis. NVIDIA Ampere and later tensor cores execute it at up to 2x dense throughput. The catch from a 2026 comparison: at equal bits, dropping to a lower precision usually beats adding 2:4, because quantization error shrinks with bits while the energy discarded by 2:4 does not (https://arxiv.org/abs/2610.28947). Once you are at the lowest precision the hardware supports, 2:4 still gives 1.3-1.7x on linear layers, and a retrained 2:4 model served in FP8 by vLLM reached 27% higher prefill throughput on H100 with on-par GSM8K.

The mechanics of a serious pruning pipeline: train → prune a little (10-20%) → retrain/recover → repeat. The **lottery ticket hypothesis** explains why this works so well: dense networks contain sparse subnetworks ("winning tickets") that, retrained from their original initialization, match the dense model; iterative magnitude pruning finds tickets at 10-20% of the original size (Frankle & Carbin, 2018: https://arxiv.org/abs/1803.03635). Movement pruning instead scores weights by how much they move during fine-tuning, and reaches 3% of parameters with minimal accuracy loss when combined with distillation (Sanh et al., 2020: https://arxiv.org/abs/2005.07683).

Production rule: **prune only for a target that can use the sparsity.** Dense latency targets → structured pruning (then retrain). Tensor-core targets → 2:4. Storage targets → any sparsity plus compression.

## 6. Knowledge: distillation

**Knowledge distillation** trains a small **student** to imitate a large **teacher** (Hinton et al., 2015: https://arxiv.org/abs/1503.02531). The key idea is the teacher's *soft* output: the full distribution over classes carries "this is mostly pasta, a bit salad-like" information that a one-hot label throws away. The classic loss:

```
L = α · KL( softmax(teacher / T) || softmax(student / T) ) · T² + (1 − α) · CE(student, labels)
```

`T` (temperature) softens the distributions; `T²` keeps gradient magnitudes stable when you change `T`; `α` balances imitation against the true labels. Variants:

- **Logit distillation** (above).
- **Feature/hidden-state distillation**: match intermediate representations, not just outputs.
- **Attention transfer**: match attention maps.
- **Sequence-level distillation**: use the teacher to generate a dataset, then train the student on it (the standard recipe for LLM distillation).
- **Self-distillation**: the same architecture, teacher = earlier checkpoint or ensemble.

Evidence that it is a real production technique, not a research curiosity: DistilBERT is 40% smaller, 60% faster, and keeps 97% of BERT's language understanding (Sanh et al., 2019: https://arxiv.org/abs/1910.01108); 4-layer TinyBERT is 7.5x smaller and 9.4x faster with more than 96.8% of BERT-base's GLUE score, and 6 layers is on par (Jiao et al., 2019: https://arxiv.org/abs/1909.10351). Gemma 2's 2B and 9B models were trained with distillation rather than plain next-token prediction (https://arxiv.org/abs/2408.00118).

Distillation is the only lever that changes the *architecture*, so it is the right tool when quantization and pruning have hit a wall and you need a fundamentally cheaper model. Its costs are a training run and a teacher's inference bill; its risks are a capacity gap (student too small to absorb the teacher), a wrong teacher, and the fact that the student inherits the teacher's biases along with its skill.

## 7. Code: compilation and kernels

A model file is a graph; the compiler decides which kernels run and in what order. Modern inference stacks do four kinds of work:

1. **Graph rewrites**: constant folding, dead-node elimination, identity/dropout removal, and **operator fusion**. ONNX Runtime's default pipeline, for example, fuses Conv+Add, Conv+BatchNorm, GELU, LayerNorm, skip-LayerNorm and attention (https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html). TensorRT does layer fusion, pointwise fusion and Q/DQ fusion (https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/best-practices.html).
2. **Kernel selection and autotuning**: pick (or generate) the best tiled implementation for each op on this GPU. TVM pioneered learned cost models for this (Chen et al., 2018: https://arxiv.org/abs/1802.04799); TensorRT benchmarks several tactics per layer and caches the winners in a timing cache.
3. **Layout and memory planning**: choose NHWC/NCHWc/etc., reuse buffers, keep weights in the right place. This is why a compiled engine is bigger work to build but much faster to run.
4. **Execution plumbing**: CUDA graphs (replay a whole launch sequence with one dispatch) to remove CPU launch overhead; multiple streams; dynamic-shape buckets to avoid recompilation.

Why fusion matters so much: memory bandwidth is usually the bottleneck, and each unfused op reads its inputs and writes its outputs. `MatMul → Add → ReLU` as three kernels is three reads + three writes; as one fused kernel it is one read + one write. The TensorRT best-practices guide is explicit that optimization is a measure-then-optimize loop, and that batching, CUDA graphs, fusion and Tensor Core alignment are the main knobs.

The tradeoffs:

- **Build time vs run time.** TensorRT engines and autotuned kernels can take minutes to hours to build. Cache them; keep them in the image or artifact store.
- **Portability.** An engine is tied to GPU architecture, driver, and often library versions. This is why ONNX (or a framework checkpoint) is the portable source and the engine is the deployable artifact.
- **Dynamic shapes.** Every new shape can trigger a new kernel or a full recompile. Bucket and pad shapes, or accept the recompilation cost at warmup.
- **Operator coverage.** Unsupported ops fall back to slower paths or fail to compile. Check coverage before committing to a backend.
- **Numerical differences.** Fast-math, approximate GELU and fused ops can change outputs slightly. Re-run accuracy checks after compiling, not just before.

## 8. Runtime: batching, caching, speculation

These are the techniques that changed LLM serving the most, and they live between the model and the scheduler.

- **Batching.** Static batching pads every request to the longest sequence: wasted compute. Dynamic batching waits a few milliseconds to collect requests: better. **Continuous batching** (iteration-level scheduling, Orca) goes further: the batch is decided at every decode step, so a finished request leaves and a new one joins immediately instead of waiting for the whole batch. This is the single biggest throughput win in LLM serving; vLLM reports 2-4x over FasterTransformer/Orca with the same latency (Kwon et al., 2023: https://arxiv.org/abs/2309.06180).
- **KV cache management.** The cache for a 7B MHA model is ~0.5 MiB per token per sequence (2 × 32 layers × 32 heads × 128 dim × 2 bytes), so 4k context is ~2 GiB per request. **PagedAttention** stores it in fixed-size pages like OS virtual memory, giving near-zero fragmentation and copy-on-write sharing (same paper). **Prefix caching** / RadixAttention reuses the KV of a shared prompt across requests (SGLang: https://arxiv.org/abs/2312.07104, up to 6.4x throughput on structured workloads). **Chunked prefill** splits a long prompt into chunks so decode steps interleave and TTFT stays fair.
- **Attention kernels.** FlashAttention tiles the attention computation so it never materializes the T×T matrix in HBM: fewer memory reads/writes, exact same math, 3x on GPT-2 and 2.4x on long-range arena (Dao et al., 2022: https://arxiv.org/abs/2205.14135).
- **Smaller KV.** MQA (one KV head) and GQA (a few KV heads shared by groups of query heads) shrink the cache by the head ratio; GQA keeps MHA quality with MQA-like speed (Ainslie et al., 2023: https://arxiv.org/abs/2305.13245).
- **Speculative decoding.** A small draft model proposes k tokens; the big model verifies them in one forward pass and accepts the longest correct prefix. The output distribution is unchanged (Leviathan et al., 2022: https://arxiv.org/abs/2211.17192), 2-3x on T5-XXL. It pays off at low batch (spare compute) and can hurt at high batch (verification competes with real work).
- **Response and semantic caching.** Exact-match cache in front of the model (Clipper did this in 2016: https://arxiv.org/abs/1612.03079); semantic caches match similar prompts and must be evaluated for false hits.
- **Multi-LoRA, MoE expert caching, parallelism.** When many fine-tuned variants share a base model, serve adapters not copies; when the model does not fit, tensor/pipeline parallelism splits it, at the cost of communication.

## 9. Memory math: the back-of-envelope every team does

For a model with `P` parameters at `b_w` bytes/weight, `L` layers, `H_kv` KV heads, head dim `d`, context `T`, batch `B`, `b_kv` bytes per KV value:

```
weights     ≈ P × b_w
KV cache    ≈ 2 × L × H_kv × d × T × B × b_kv
activations ≈ (small at decode; grows with T and batch during prefill)
total       ≈ weights + KV + activations + workspace
```

For a 7B MHA model (L=32, H=32, d=128) at 4k context, batch 1, FP16: weights 14 GB, KV 2 GiB. Batch 32: KV 64 GiB, which no single GPU has; GQA with 8 KV heads cuts it to 16 GiB, and KV4 cuts it again by 4x. This arithmetic, not the model size, is usually what decides your max batch and therefore your cost per token.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Bytes read per decode step for a 7B MHA model at 4096 context: FP16 weights plus FP16 KV is 16.1 GB giving a bandwidth ceiling of 124 tokens per second; INT8 weights plus FP8 KV is 8.05 GB, 248 tokens per second; INT4 weights plus FP8 KV is 4.55 GB, 439 tokens per second. At 2 TB per second.">
<text class="h" x="10" y="20">Bytes per decode step, 7B, 4k context, batch 1</text>
<text class="s m" x="10" y="40">at 2 TB/s: ceiling = 2000 GB/s ÷ bytes</text>
<rect class="bxa" x="120" y="56" width="300" height="22"/><rect class="bxo" x="420" y="56" width="39" height="22"/>
<text class="s" x="10" y="72">FP16 + FP16 KV</text><text class="s" x="120" y="98">16.1 GB → 124 tok/s</text>
<rect class="bxa" x="120" y="120" width="150" height="22"/><rect class="bxo" x="270" y="120" width="20" height="22"/>
<text class="s" x="10" y="136">INT8 + FP8 KV</text><text class="s" x="120" y="162">8.05 GB → 248 tok/s</text>
<rect class="bxa" x="120" y="184" width="75" height="22"/><rect class="bxo" x="195" y="184" width="20" height="22"/>
<text class="s" x="10" y="200">INT4 + FP8 KV</text><text class="s" x="120" y="226">4.55 GB → 439 tok/s</text>
<rect class="bxa" x="10" y="248" width="14" height="14"/><text class="s" x="30" y="260">weights (14, 7, 3.5 GB)</text>
<rect class="bxo" x="220" y="248" width="14" height="14"/><text class="s" x="240" y="260">KV cache (2.1, 1.05, 1.05 GB)</text>
<text class="s m" x="10" y="288">bandwidth ceiling only: real throughput is lower (compute, launch gaps, sampling)</text>
</svg>
<figcaption>Each halving of weight precision cuts the bytes a decode step must read, and the ceiling rises almost proportionally.</figcaption>
</figure>

## 10. Measuring: the only part that counts

Optimization without measurement is folklore. A defensible protocol:

1. **Baseline first.** Same hardware, same software versions, same batch semantics, warm-up runs, p50/p95/p99, throughput at several concurrency levels. TensorRT's benchmarking guide spells out why clocks, power limits, thermal state and synchronisation have to be controlled (https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html).
2. **Profile before changing.** Nsight Systems for the timeline (is there a gap between kernels? is the CPU the bottleneck?), Nsight Compute for the kernel (memory-bound or compute-bound?), the serving engine's own metrics for queue time vs prefill vs decode.
3. **Change one thing.** Re-run the same sweep. Report the delta, not the new absolute.
4. **Check accuracy on slices.** Aggregate accuracy hides per-class, per-length, per-language regressions. Use the same evaluation harness as the baseline.
5. **Check the tail.** A change that improves p50 and worsens p99 is usually a loss.
6. **Report goodput, not just throughput.** A 2026 study of 57 runs on a single RTX 4090 found that energy per token is *lowest under overload*, exactly when requests miss the SLO: throughput metrics reward the regime users hate (https://arxiv.org/abs/2612.28002). Count only requests that met the latency target.
7. **Compare only within a paper/benchmark.** The 2026 deployment-stack synthesis argues that most published latency numbers are incomparable because batch semantics, hardware and software differ, and proposes reporting measured/derived/analytical claims separately (https://arxiv.org/abs/2609.10550).

MLPerf Inference is the community benchmark when you need an external reference: fixed models, datasets, quality targets and scenarios (offline, server, single-stream), reported with full system details (Reddi et al., 2019: https://arxiv.org/abs/1911.02549).

## 11. The playbook: order of operations

Use this as a decision tree, not a religion:

1. **Define the SLO and the baseline.** p99 latency target, throughput target, accuracy floor, budget. Measure the current system.
2. **Find the bottleneck.** If the GPU is idle 70% of the time, model compression is not your problem: fix batching, data loading, CPU pre/post-processing, queueing or replica count first.
3. **Free wins.** BF16/FP16 instead of FP32, warm-up, CUDA graphs, fused kernels, a better serving engine, continuous batching, prefix caching, a response cache.
4. **Precision.** FP8 or INT8 PTQ first (broad hardware support, small accuracy risk), then 4-bit weight-only if memory-bound. Evaluate per slice, and only keep it if the kernel actually helps on your hardware.
5. **Structure.** Structured pruning or 2:4 only if the target hardware exploits it, followed by retraining.
6. **Knowledge.** Distill to a smaller architecture if you still need a step change, or if you are training a new model anyway.
7. **Re-measure, canary, roll back.** Ship behind a canary or shadow, watch the tail and the quality metric, and keep the old artifact ready.

A worked cost example (assumed numbers, clearly labelled): a GPU costs $2/hour ≈ $1,460/month. If traffic is 100 requests/s and each request takes 200 ms of GPU time, unbounded sequential serving needs 20 GPUs ≈ $29k/month. If batching 32 requests per pass raises per-pass time only to 300 ms, one GPU does 32/0.3 ≈ 107 requests/s, so two GPUs (for headroom) cover the load: about $3k/month. The 10x comes from batching, not from a smaller model. That is why step 2 comes before step 4.

## 12. Failure modes worth memorizing

- Benchmarking at batch 1 when production runs at batch 64 (or the reverse).
- Quantizing into a format with no fast kernel, then reporting "no speedup".
- Pruning to 90% sparsity and shipping a model that is exactly as slow.
- Distilling from a teacher that was itself wrong.
- Optimizing the model when 60% of latency is JSON parsing, feature lookup or network.
- Calibrating on the wrong distribution.
- Reporting average latency, or tokens/s without SLO attainment.
- Forgetting the KV cache in the memory budget.
- Recompiling on every new input shape in production.
- Trusting one benchmark run: clocks, thermals and neighbours on a shared GPU move numbers by tens of percent.
- Losing the accuracy check after the final compile step, when fusion changed the numerics.
- Letting the optimizer's own configuration drift out of version control: an engine is an artifact and must be built, versioned and tested like one.

## Sources

- Long read: content/book/ch15/04-deployment-serving.md (the site's own Deployment & Serving notes)
- Jacob et al., 2017. Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. https://arxiv.org/abs/1712.05877
- ONNX Runtime. Quantize ONNX models. https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- ONNX Runtime. Graph optimizations. https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html
- PyTorch. Quantization (torchao consolidation). https://docs.pytorch.org/docs/stable/quantization.html
- Micikevicius et al., 2022. FP8 Formats for Deep Learning. https://arxiv.org/abs/2209.05433
- Dettmers et al., 2022. LLM.int8(). https://arxiv.org/abs/2208.07339
- Xiao et al., 2022. SmoothQuant. https://arxiv.org/abs/2211.10438
- Frantar et al., 2022. GPTQ. https://arxiv.org/abs/2210.17323
- Lin et al., 2023. AWQ. https://arxiv.org/abs/2306.00978
- Dettmers et al., 2023. QLoRA. https://arxiv.org/abs/2305.14314
- Esser et al., 2019. Learned Step Size Quantization. https://arxiv.org/abs/1902.08153
- Ashkboos et al., 2024. QuaRot. https://arxiv.org/abs/2404.00456
- Liu et al., 2024. SpinQuant. https://arxiv.org/abs/2405.16406
- Lin et al., 2024. QServe. https://arxiv.org/abs/2405.04532
- NVIDIA, 2025. Pretraining LLMs with NVFP4. https://arxiv.org/abs/2509.25149
- Frantar & Alistarh, 2023. SparseGPT. https://arxiv.org/abs/2301.00774
- Sun et al., 2023. Wanda. https://arxiv.org/abs/2306.11695
- Frankle & Carbin, 2018. The Lottery Ticket Hypothesis. https://arxiv.org/abs/1803.03635
- Sanh et al., 2020. Movement Pruning. https://arxiv.org/abs/2005.07683
- Survey: Structured Pruning for Deep CNNs. https://arxiv.org/abs/2303.00566
- Survey: Deep Neural Network Pruning. https://arxiv.org/abs/2308.06767
- Is 2:4 Sparsity Still Worth It? 2026. https://arxiv.org/abs/2610.28947
- Hinton et al., 2015. Distilling the Knowledge in a Neural Network. https://arxiv.org/abs/1503.02531
- Sanh et al., 2019. DistilBERT. https://arxiv.org/abs/1910.01108
- Jiao et al., 2019. TinyBERT. https://arxiv.org/abs/1909.10351
- Chen et al., 2018. TVM. https://arxiv.org/abs/1802.04799
- NVIDIA. TensorRT Best Practices. https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/best-practices.html
- Kwon et al., 2023. PagedAttention / vLLM. https://arxiv.org/abs/2309.06180
- vLLM documentation. https://docs.vllm.ai/en/latest/
- Dao et al., 2022. FlashAttention. https://arxiv.org/abs/2205.14135
- Leviathan et al., 2022. Speculative Decoding. https://arxiv.org/abs/2211.17192
- Ainslie et al., 2023. GQA. https://arxiv.org/abs/2305.13245
- Zheng et al., 2023. SGLang. https://arxiv.org/abs/2312.07104
- Crankshaw et al., 2016. Clipper. https://arxiv.org/abs/1612.03079
- Dean & Barroso, 2013. The Tail at Scale. https://research.google/pubs/the-tail-at-scale/
- Williams, Waterman & Patterson, 2009. Roofline. https://dl.acm.org/doi/10.1145/1498765.1498785
- Reddi et al., 2019. MLPerf Inference Benchmark. https://arxiv.org/abs/1911.02549
- What Tokens per Second Hides, 2026. https://arxiv.org/abs/2612.28002
- Optimizing AI Inference Across the Deployment Stack, 2026. https://arxiv.org/abs/2609.10550
- From Inference Engine to Inference Control Plane, 2026. https://arxiv.org/abs/2609.23130
- LiteRT (TensorFlow Lite successor). https://ai.google.dev/edge/litert
