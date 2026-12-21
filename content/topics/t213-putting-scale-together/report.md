# 213 — Putting scale together

**Part:** 05 Deep Learning > Training at Scale — Memory, Precision, Parallelism, Scaling Laws > Putting scale together
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## What this topic is

Everything earlier in the section is a tool: memory math, mixed precision, gradient accumulation, checkpointing, DDP, ZeRO/FSDP, tensor/pipeline/context/expert parallelism, scaling laws. This topic is the order you reach for them in, with the numbers that make each choice inevitable, plus the interview answers that show you can drive the whole thing.

The one-sentence version: **fit the model first (memory), then fill the cluster (parallelism), then tune the optimization (batch, LR), then predict time and cost (FLOPs and MFU), then pick the size (scaling laws), and finally survive the failures (checkpointing, goodput).**

## The decision ladder

<figure class="dg">
<svg viewBox="0 0 520 650" role="img" aria-label="Decision ladder from model and data size: check memory, then sharding stages, then tensor, pipeline, context and expert parallelism, then data parallel, then batch size and learning rate, then throughput.">
<defs><marker id="d213a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="16" y="16" width="260" height="34" rx="5"/>
<text class="s" x="146" y="38" text-anchor="middle">N params, D tokens, G GPUs</text>
<path class="ln" d="M146,50 V66" marker-end="url(#d213a)"/>
<rect class="bx" x="16" y="68" width="260" height="34" rx="5"/>
<text class="s" x="146" y="90" text-anchor="middle">16 bytes/param + activations</text>
<path class="ln" d="M146,102 V118" marker-end="url(#d213a)"/>
<rect class="bxw" x="16" y="120" width="260" height="34" rx="5"/>
<text class="s" x="146" y="142" text-anchor="middle">Fits on one GPU?</text>
<path class="ln" d="M276,137 H292" marker-end="url(#d213a)"/>
<rect class="bxo" x="292" y="120" width="212" height="34" rx="5"/>
<text class="s" x="398" y="142" text-anchor="middle">yes: try DDP</text>
<path class="ln" d="M146,154 V170" marker-end="url(#d213a)"/>
<rect class="bx" x="16" y="172" width="260" height="34" rx="5"/>
<text class="s" x="146" y="194" text-anchor="middle">Shard optimizer: ZeRO-1</text>
<path class="ln" d="M146,206 V222" marker-end="url(#d213a)"/>
<rect class="bx" x="16" y="224" width="260" height="34" rx="5"/>
<text class="s" x="146" y="246" text-anchor="middle">Shard gradients: ZeRO-2</text>
<path class="ln" d="M146,258 V274" marker-end="url(#d213a)"/>
<rect class="bx" x="16" y="276" width="260" height="34" rx="5"/>
<text class="s" x="146" y="298" text-anchor="middle">Shard params: ZeRO-3 / FSDP</text>
<path class="ln" d="M146,310 V326" marker-end="url(#d213a)"/>
<rect class="bxw" x="16" y="328" width="260" height="34" rx="5"/>
<text class="s" x="146" y="350" text-anchor="middle">Still OOM? Tensor parallel TP</text>
<path class="ln" d="M146,362 V378" marker-end="url(#d213a)"/>
<rect class="bx" x="16" y="380" width="260" height="34" rx="5"/>
<text class="s" x="146" y="402" text-anchor="middle">PP: split layers across nodes</text>
<path class="ln" d="M146,414 V430" marker-end="url(#d213a)"/>
<rect class="bx" x="16" y="432" width="260" height="34" rx="5"/>
<text class="s" x="146" y="454" text-anchor="middle">Long context? CP on sequence</text>
<path class="ln" d="M146,466 V482" marker-end="url(#d213a)"/>
<rect class="bx" x="16" y="484" width="260" height="34" rx="5"/>
<text class="s" x="146" y="506" text-anchor="middle">MoE? EP with all-to-all</text>
<path class="ln" d="M146,518 V534" marker-end="url(#d213a)"/>
<rect class="bx" x="16" y="536" width="260" height="34" rx="5"/>
<text class="s" x="146" y="558" text-anchor="middle">DP = G / (TP × PP × CP)</text>
<path class="ln" d="M146,570 V586" marker-end="url(#d213a)"/>
<rect class="bxa" x="16" y="588" width="260" height="34" rx="5"/>
<text class="s" x="146" y="610" text-anchor="middle">Batch + LR, then measure MFU</text>
<text class="s m" x="292" y="90">7B: 112 GB &gt; 80 GB</text>
<text class="s m" x="292" y="350">TP ≤ 8, one node</text>
<text class="s m" x="292" y="402">bubble (p−1)/(m+p−1)</text>
<text class="s m" x="292" y="454">ring KV exchange</text>
<text class="s m" x="292" y="506">all-to-all tokens</text>
<text class="s m" x="292" y="558">world = TP·PP·CP·DP</text>
</svg>
<figcaption>Read top to bottom: memory math decides whether you shard, sharding decides whether you need model parallelism, and the last boxes are optimization and measurement.</figcaption>
</figure>

## Step 1: count the memory before anything else

Training memory has two parts: **model state** (weights, gradients, optimizer) and **activations** (saved for the backward pass).

Model state for mixed-precision Adam is the famous **16 bytes per parameter** (ZeRO: https://arxiv.org/abs/1910.02054):

| Item | Bytes/param |
|---|---:|
| BF16 weights (forward/backward copy) | 2 |
| BF16 gradients | 2 |
| FP32 master weights | 4 |
| Adam first moment `m` (FP32) | 4 |
| Adam second moment `v` (FP32) | 4 |
| **Total** | **16** |

Hugging Face's memory anatomy counts the gradient in FP32, giving 18 bytes/param (https://huggingface.co/docs/transformers/en/model_memory_anatomy). Either way the conclusion is the same: **the optimizer state dominates**, and a 7B model needs 112 GB (16 bytes) before a single activation is stored.

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Bar of 16 bytes per parameter: 2 for bf16 weights, 2 for bf16 gradients, 4 for the fp32 master copy, 4 for Adam m and 4 for Adam v, plus an open-ended activation bar.">
<text class="h" x="16" y="20">Training memory per parameter</text>
<rect class="bxa" x="30" y="40" width="44" height="34"/>
<rect class="bxo" x="74" y="40" width="44" height="34"/>
<rect class="bxw" x="118" y="40" width="88" height="34"/>
<rect class="bx" x="206" y="40" width="88" height="34"/>
<rect class="bx" x="294" y="40" width="88" height="34"/>
<text class="s" x="52" y="62" text-anchor="middle">2</text>
<text class="s" x="96" y="62" text-anchor="middle">2</text>
<text class="s" x="162" y="62" text-anchor="middle">4</text>
<text class="s" x="250" y="62" text-anchor="middle">4</text>
<text class="s" x="338" y="62" text-anchor="middle">4</text>
<text class="s m" x="30" y="92">weights · grads · master fp32 · Adam m · Adam v</text>
<rect class="bx dash" x="30" y="108" width="382" height="28"/>
<text class="s m" x="42" y="127">activations: batch × seq × layers × width</text>
<text class="s" x="30" y="166">16 bytes × 7B params = 112 GB of state</text>
<text class="s wa" x="30" y="188">one 80 GB H100: does not fit</text>
<text class="s ok" x="30" y="210">ZeRO-3 over 64 GPUs: 112 / 64 = 1.75 GB each</text>
</svg>
<figcaption>The model state is a fixed 16 bytes per parameter; only the activation bar depends on batch size and sequence length.</figcaption>
</figure>

Activations scale with `batch × seq_len × hidden × layers` and with what each layer saves for backward. Attention is the trap: naive attention saves the `seq × seq` score matrix per head, which is why FlashAttention (https://arxiv.org/abs/2205.14135) matters at long context. Activation memory is what makes OOM depend on sequence length and micro-batch, not just on parameter count.

## Step 2: single-GPU tricks (trade compute for bytes)

Before touching another GPU, make one GPU go further:

- **BF16 mixed precision** with FP32 master weights. On A100/H100 no loss scaler is needed; FP16 still needs one because gradients underflow.
- **FlashAttention / fused SDPA**: removes the O(seq²) score matrix, so attention memory is linear in sequence length.
- **Gradient accumulation**: run `k` micro-batches, add gradients, step once. The math equals a `k`-times larger batch (the loss must be averaged, not summed, across micro-batches).
- **Gradient checkpointing**: save only layer boundaries and recompute inside each layer on the backward pass. Memory drops from O(layers) to O(√layers) with √L checkpoints, at roughly +30% compute because the forward pass is redone (https://pytorch.org/blog/activation-checkpointing-techniques).
- **8-bit optimizer** (bitsandbytes): Adam states from 8 bytes to 2 bytes/param, saving 6 bytes/param.
- **Smaller micro-batch, sequence packing**: keep the GPU busy without padding waste.

If the model plus a micro-batch fits and the step time is acceptable, stop here. Everything below is about not fitting.

## Step 3: data parallel (DDP) when the model fits per GPU

DDP keeps a full replica on every GPU, feeds each a different slice of the batch, and all-reduces gradients before the optimizer step (https://pytorch.org/docs/stable/notes/ddp.html). Ring all-reduce costs about twice the gradient size per rank (reduce-scatter then all-gather), overlapped with the backward pass. It scales nearly linearly until the global batch gets too big for the optimization or the network becomes the limit. PyTorch's rule of thumb: **DDP if the model fits on one GPU**, FSDP otherwise (http://docs.pytorch.org/tutorials/beginner/dist_overview.html).

## Step 4: shard the state (ZeRO / FSDP)

ZeRO partitions what DDP replicates, in three cumulative stages (https://arxiv.org/abs/1910.02054). With `Nd` data-parallel ranks and `Ψ` parameters, per-GPU state is:

| Stage | What is sharded | Bytes per GPU | Communication |
|---|---|---|---|
| DDP | nothing | `16Ψ` | 1× all-reduce |
| ZeRO-1 | optimizer state | `4Ψ + 12Ψ/Nd` | same as DDP |
| ZeRO-2 | + gradients | `2Ψ + 14Ψ/Nd` | same as DDP |
| ZeRO-3 | + parameters | `16Ψ/Nd` | ~1.5× DDP |

At `Nd = 64`, a 7B model goes from 112 GB to 1.75 GB of state per GPU, which is the difference between "impossible" and "fits with room for activations".

**FSDP is PyTorch's ZeRO-3**: parameters are sharded, a layer's full weights are all-gathered just before use, and the shard is freed after. Because every layer is gathered twice per step (forward and backward), FSDP only pays off when DDP does not fit, or when you need the memory for a much larger batch. **HSDP** is the hybrid: shard within a node (fast NVLink) and replicate across nodes (cheap all-reduce on the slower fabric) (https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/megatron_fsdp.html).

## Step 5: model parallel (TP, PP, CP, EP)

Sharding the state is not always enough, and it does nothing for the per-layer compute time. Model parallelism splits the computation itself.

- **Tensor parallel (TP)** splits each weight matrix inside a layer (column and row blocks) and needs an all-reduce per transformer block, twice. It has the highest communication demand, so keep it inside one NVLink domain, typically 8 GPUs (https://arxiv.org/abs/1909.08053; https://developer.nvidia.com/blog/scaling-language-model-training-to-a-trillion-parameters-using-megatron).
- **Pipeline parallel (PP)** puts different layers on different GPUs. Activations cross stage boundaries with point-to-point sends, so PP tolerates slower inter-node links. Its cost is the **bubble**: with `p` stages and `m` micro-batches, `(p−1)/m` of compute time is idle, or `(p−1)/(m+p−1)` of wall time with the 1F1B schedule. Interleaving `v` virtual stages divides the bubble by `v` (https://arxiv.org/abs/1811.06965; Megatron blog above).
- **Context parallel (CP)** splits the sequence across GPUs for long context. Each GPU keeps a chunk of the KV and the attention exchanges KV around a ring; it is what makes 128k-token training possible without one GPU holding the whole sequence's activations (https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html).
- **Expert parallel (EP)** spreads MoE experts across GPUs and routes tokens with all-to-all. It grows capacity without growing per-token compute (https://pytorch.org/blog/training-moes).

<figure class="dg">
<svg viewBox="0 0 520 444" role="img" aria-label="64 GPUs as 8 nodes: tensor parallel 8 inside each node, pipeline parallel 4 down the rows, data parallel 2 across the columns.">
<defs><marker id="d213b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="260" y="20" text-anchor="middle">64 GPUs = TP 8 × PP 4 × DP 2</text>
<text class="s m" x="260" y="40" text-anchor="middle">TP: all-reduce · PP: send/recv · DP: all-reduce grads</text>
<text class="s m" x="54" y="100" text-anchor="end">stage 1</text>
<text class="s m" x="54" y="188" text-anchor="end">stage 2</text>
<text class="s m" x="54" y="276" text-anchor="end">stage 3</text>
<text class="s m" x="54" y="364" text-anchor="end">stage 4</text>
<rect class="bx" x="64" y="64" width="190" height="74" rx="6"/>
<text class="s" x="74" y="82">8 GPU · NVLink</text>
<rect class="bx" x="73" y="92" width="19" height="16"/><rect class="bx" x="95" y="92" width="19" height="16"/><rect class="bx" x="117" y="92" width="19" height="16"/><rect class="bx" x="139" y="92" width="19" height="16"/><rect class="bx" x="161" y="92" width="19" height="16"/><rect class="bx" x="183" y="92" width="19" height="16"/><rect class="bx" x="205" y="92" width="19" height="16"/><rect class="bx" x="227" y="92" width="19" height="16"/>
<text class="s m" x="74" y="130">TP = 8</text>
<rect class="bx" x="316" y="64" width="190" height="74" rx="6"/>
<text class="s" x="326" y="82">8 GPU · NVLink</text>
<rect class="bx" x="325" y="92" width="19" height="16"/><rect class="bx" x="347" y="92" width="19" height="16"/><rect class="bx" x="369" y="92" width="19" height="16"/><rect class="bx" x="391" y="92" width="19" height="16"/><rect class="bx" x="413" y="92" width="19" height="16"/><rect class="bx" x="435" y="92" width="19" height="16"/><rect class="bx" x="457" y="92" width="19" height="16"/><rect class="bx" x="479" y="92" width="19" height="16"/>
<text class="s m" x="326" y="130">TP = 8</text>
<rect class="bx" x="64" y="152" width="190" height="74" rx="6"/>
<text class="s" x="74" y="170">8 GPU · NVLink</text>
<rect class="bx" x="73" y="180" width="19" height="16"/><rect class="bx" x="95" y="180" width="19" height="16"/><rect class="bx" x="117" y="180" width="19" height="16"/><rect class="bx" x="139" y="180" width="19" height="16"/><rect class="bx" x="161" y="180" width="19" height="16"/><rect class="bx" x="183" y="180" width="19" height="16"/><rect class="bx" x="205" y="180" width="19" height="16"/><rect class="bx" x="227" y="180" width="19" height="16"/>
<text class="s m" x="74" y="218">TP = 8</text>
<rect class="bx" x="316" y="152" width="190" height="74" rx="6"/>
<text class="s" x="326" y="170">8 GPU · NVLink</text>
<rect class="bx" x="325" y="180" width="19" height="16"/><rect class="bx" x="347" y="180" width="19" height="16"/><rect class="bx" x="369" y="180" width="19" height="16"/><rect class="bx" x="391" y="180" width="19" height="16"/><rect class="bx" x="413" y="180" width="19" height="16"/><rect class="bx" x="435" y="180" width="19" height="16"/><rect class="bx" x="457" y="180" width="19" height="16"/><rect class="bx" x="479" y="180" width="19" height="16"/>
<text class="s m" x="326" y="218">TP = 8</text>
<rect class="bx" x="64" y="240" width="190" height="74" rx="6"/>
<text class="s" x="74" y="258">8 GPU · NVLink</text>
<rect class="bx" x="73" y="268" width="19" height="16"/><rect class="bx" x="95" y="268" width="19" height="16"/><rect class="bx" x="117" y="268" width="19" height="16"/><rect class="bx" x="139" y="268" width="19" height="16"/><rect class="bx" x="161" y="268" width="19" height="16"/><rect class="bx" x="183" y="268" width="19" height="16"/><rect class="bx" x="205" y="268" width="19" height="16"/><rect class="bx" x="227" y="268" width="19" height="16"/>
<text class="s m" x="74" y="306">TP = 8</text>
<rect class="bx" x="316" y="240" width="190" height="74" rx="6"/>
<text class="s" x="326" y="258">8 GPU · NVLink</text>
<rect class="bx" x="325" y="268" width="19" height="16"/><rect class="bx" x="347" y="268" width="19" height="16"/><rect class="bx" x="369" y="268" width="19" height="16"/><rect class="bx" x="391" y="268" width="19" height="16"/><rect class="bx" x="413" y="268" width="19" height="16"/><rect class="bx" x="435" y="268" width="19" height="16"/><rect class="bx" x="457" y="268" width="19" height="16"/><rect class="bx" x="479" y="268" width="19" height="16"/>
<text class="s m" x="326" y="306">TP = 8</text>
<rect class="bx" x="64" y="328" width="190" height="74" rx="6"/>
<text class="s" x="74" y="346">8 GPU · NVLink</text>
<rect class="bx" x="73" y="356" width="19" height="16"/><rect class="bx" x="95" y="356" width="19" height="16"/><rect class="bx" x="117" y="356" width="19" height="16"/><rect class="bx" x="139" y="356" width="19" height="16"/><rect class="bx" x="161" y="356" width="19" height="16"/><rect class="bx" x="183" y="356" width="19" height="16"/><rect class="bx" x="205" y="356" width="19" height="16"/><rect class="bx" x="227" y="356" width="19" height="16"/>
<text class="s m" x="74" y="394">TP = 8</text>
<rect class="bx" x="316" y="328" width="190" height="74" rx="6"/>
<text class="s" x="326" y="346">8 GPU · NVLink</text>
<rect class="bx" x="325" y="356" width="19" height="16"/><rect class="bx" x="347" y="356" width="19" height="16"/><rect class="bx" x="369" y="356" width="19" height="16"/><rect class="bx" x="391" y="356" width="19" height="16"/><rect class="bx" x="413" y="356" width="19" height="16"/><rect class="bx" x="435" y="356" width="19" height="16"/><rect class="bx" x="457" y="356" width="19" height="16"/><rect class="bx" x="479" y="356" width="19" height="16"/>
<text class="s m" x="326" y="394">TP = 8</text>
<text class="s m" x="260" y="424" text-anchor="middle">PP = 4 down the rows · DP = 2 across the columns</text>
</svg>
<figcaption>One node is the tensor-parallel unit (8 GPUs on NVLink); pipeline stages stack down rows; replicas sit across columns.</figcaption>
</figure>

The placement rule that falls out: **TP innermost (within NVLink), PP next (across nodes, P2P only), DP outermost (all-reduce, can be sharded).** This is exactly the Megatron 3D configuration: `world = TP × PP × DP` (https://arxiv.org/abs/2104.04473).

## Step 6: the pipeline bubble, with numbers

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Bubble fraction for 8 pipeline stages as microbatches grow: 47 percent at 8 microbatches, 30 at 16, 18 at 32, 10 at 64 and 5 at 128.">
<text class="h" x="16" y="20">Pipeline bubble, p = 8 stages</text>
<text class="s m" x="16" y="40">bubble = (p−1)/(m+p−1) of wall time</text>
<text class="s" x="16" y="80">m = 8</text>
<rect class="bxw" x="96" y="64" width="317" height="22" rx="3"/>
<text class="s" x="419" y="80">47%</text>
<text class="s" x="16" y="126">m = 16</text>
<rect class="bxw" x="96" y="110" width="207" height="22" rx="3"/>
<text class="s" x="309" y="126">30%</text>
<text class="s" x="16" y="172">m = 32</text>
<rect class="bx" x="96" y="156" width="122" height="22" rx="3"/>
<text class="s" x="224" y="172">18%</text>
<text class="s" x="16" y="218">m = 64</text>
<rect class="bxo" x="96" y="202" width="67" height="22" rx="3"/>
<text class="s" x="169" y="218">10%</text>
<text class="s" x="16" y="264">m = 128</text>
<rect class="bxo" x="96" y="248" width="35" height="22" rx="3"/>
<text class="s" x="137" y="264">5%</text>
<text class="s m" x="16" y="290">interleaving v stages divides the bubble by v</text>
</svg>
<figcaption>Doubling microbatches roughly halves the bubble, which is why PP wants many small micro-batches (and why activation memory, not the bubble, usually sets the limit).</figcaption>
</figure>

## Step 7: batch size, learning rate, schedule

The global batch in tokens is `micro_batch × grad_accum × seq_len × DP`. Two rules of thumb:

- **Linear LR scaling** with warmup when you multiply the batch (the classic ResNet rule: 8k images with LR 3.2 instead of 256 with 0.1); **square-root scaling** for very large batches, where linear overfits the gain.
- There is a **critical batch size** beyond which more parallelism stops helping: the gradient noise scale predicts it (https://arxiv.org/abs/1812.06162; https://openai.com/index/how-ai-training-scales). Accumulating gradients past it just repeats work.

Gradient accumulation is mathematically the same as a large batch only if the loss is averaged over micro-batches; a summed loss silently multiplies the gradient and the effective LR by the accumulation count.

Typical LLM pretraining settings: warmup on the order of 0.1–2% of steps, cosine or linear decay, weight decay 0.1, gradient clipping at global norm 1.0. Clipping is a safety net, not a tuning knob: if the norm is routinely clipped, the LR is too high or the data is bad.

## Step 8: predict time and cost

The compute of one training run is

```
C ≈ 6 · N · D   FLOPs
```

because the forward pass is ~2 FLOPs per parameter per token and the backward pass ~4 (https://arxiv.org/abs/2001.08361). Attention adds a term that grows with sequence length, so 6ND undercounts long-context runs.

Then

```
GPU-hours = C / (peak_FLOPS × MFU × 3600)
days      = GPU-hours / GPUs / 24
```

where **MFU** (model FLOPs utilization) is achieved FLOPs divided by the hardware's dense peak (https://arxiv.org/abs/2205.05198). On an H100 SXM the dense BF16 peak is about **989 TFLOPS**; well-tuned large runs reach **38–43% MFU** (Llama 3 405B: https://arxiv.org/abs/2407.21783).

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Estimate chain for a 70B model on 1.4 trillion tokens: 6ND gives 5.9e23 FLOPs, divided by H100 peak times 40 percent MFU gives 413 thousand GPU-hours, which is 16.8 days on 1024 GPUs.">
<text class="s m" x="16" y="16">H100 SXM: 989 TFLOPS BF16 dense, MFU 40%</text>
<rect class="bx" x="16" y="34" width="300" height="34" rx="5"/>
<text class="s" x="30" y="56">N = 70B params, D = 1.4T tokens</text>
<text class="s m" x="332" y="56">inputs</text>
<rect class="bx" x="16" y="76" width="300" height="34" rx="5"/>
<text class="s" x="30" y="98">C = 6ND</text>
<text class="s mono" x="332" y="98">5.9e23 FLOPs</text>
<rect class="bx" x="16" y="118" width="300" height="34" rx="5"/>
<text class="s" x="30" y="140">GPU-hours = C / (peak × MFU × 3600)</text>
<text class="s mono" x="332" y="140">413k</text>
<rect class="bx" x="16" y="160" width="300" height="34" rx="5"/>
<text class="s" x="30" y="182">days = GPU-hours / 1024 / 24</text>
<text class="s mono" x="332" y="182">16.8</text>
</svg>
<figcaption>Same arithmetic as the interview question "how long will this run take": 6ND, divide by peak times MFU, divide by the number of GPUs.</figcaption>
</figure>

Sanity checks: a 7B model on 2T tokens is `6 × 7e9 × 2e12 = 8.4e22` FLOPs, about 59k H100-hours at 40% MFU, or 2.4 days on 1024 GPUs. A 405B model on 15T tokens is `3.6e25` FLOPs, about 26M GPU-hours, or months on 16k GPUs. These are the numbers that decide whether a run is a weekend or a quarter.

## Step 9: how big? Scaling laws

With `C = 6ND` fixed, how do you split the budget between `N` and `D`?

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Log-log sketch of parameters versus compute: the 2020 Kaplan allocation rises steeply as C to the 0.73, the Chinchilla allocation as C to the 0.5, and an arrow below Chinchilla marks inference-aware training with smaller N and more D for the same compute.">
<defs><marker id="d213c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M60,40 V250"/>
<path class="ln" d="M60,250 H450" marker-end="url(#d213c)"/>
<path class="la" d="M70,232 L380,96"/>
<path class="lo" d="M70,232 L380,160"/>
<text class="s" x="388" y="92">Kaplan</text>
<text class="s m" x="388" y="108">N ∝ C^0.73</text>
<text class="s" x="388" y="156">Chinchilla</text>
<text class="s m" x="388" y="172">N ∝ C^0.5</text>
<path class="la dash" d="M300,178 V216" marker-end="url(#d213c)"/>
<text class="s m" x="308" y="196">inference-aware:</text>
<text class="s m" x="308" y="212">smaller N, more D</text>
<text class="s m" x="330" y="272">compute C (log)</text>
<text class="s m" x="62" y="32">params N (log)</text>
</svg>
<figcaption>For the same compute, the 2020 recipe bought parameters; Chinchilla bought a balance; production models now buy even fewer parameters and more tokens because inference repeats the cost.</figcaption>
</figure>

- **Kaplan et al. 2020**: `L(N) = (Nc/N)^0.076`, `L(D) = (Dc/D)^0.095`, and `L(C) = (Cc/C)^0.050`; the optimal allocation was `N ∝ C^0.73`, `D ∝ C^0.27` (https://arxiv.org/abs/2001.08361). Conclusion at the time: make models much bigger.
- **Chinchilla 2022**: fitting `L = E + A/N^0.34 + B/D^0.28` gives the famous **`D* ≈ 20 N`**, i.e. split compute roughly evenly (`N* ∝ C^0.5`). A 70B Chinchilla trained on 1.4T tokens beat the 280B Gopher at equal compute (https://arxiv.org/abs/2203.15556).
- **Closed form**: with `D = 20N`, `C = 6ND = 120N²`, so `N ≈ √(C/120)` and `D ≈ 20N`. Plug in C and you have the compute-optimal size.
- **Modern practice: overtrain on purpose.** Inference cost is proportional to `N`, so if a model will serve many tokens it pays to train a smaller model longer. Llama 3 trained the family on 15T tokens (the 8B sees ~1,900 tokens/param), and the "Beyond Chinchilla-Optimal" analysis formalizes the inference-aware optimum (https://arxiv.org/abs/2401.00448; https://arxiv.org/abs/2407.21783).
- **Data wall**: when high-quality tokens run out, repeat data. Repeated epochs are nearly as good as new data up to about 4 epochs, then decay (https://arxiv.org/abs/2305.16264).
- **Emergent abilities**: many "emergent" jumps disappear when you switch from exact-match to a continuous metric, so treat them as a property of the metric as much as of the model (https://arxiv.org/abs/2304.15004).

## Step 10: what breaks in a real run

- **Loss spikes.** Check gradient norm, LR, the batch itself, and per-rank stats. Standard response: skip the offending batch, lower the LR, restart from the last good checkpoint. Never patch the output.
- **Hardware failures.** Llama 3's 405B run had **466 interruptions in 54 days, 419 of them unexpected**, most traced to hardware (GPU/HBM the largest group) (https://arxiv.org/abs/2407.21783). This is why **goodput** (useful training time over wall time) matters more than MFU on big clusters.
- **Checkpoint overhead.** Async/distributed checkpoints (PyTorch DCP) cut a save from ~126 s to ~47 s in one published setup, and sharded formats let you resume on a different world size (https://pytorch.org/blog/distributed-checkpoint-efficient-checkpointing-in-large-scale-jobs).
- **Numerics.** FP16 needs loss scaling; BF16 does not; FP8 needs per-tensor scales and amax history, with E4M3 for forward and E5M2 for gradients (https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training).
- **Communication.** NCCL hangs, a straggler node, a flapping link. Elastic restarts and node health checks are part of the training system, not an afterthought.

## Interview corner

Model answers, short enough to say out loud.

**1. "You have 8×H100. Can you train a 70B model?"**
No. State alone is 16 × 70B = 1.12 TB, and 8 GPUs hold 640 GB. Even ZeRO-3 over 8 gives 140 GB per GPU before activations. You need at least ~32 H100s just to hold the state with ZeRO-3, plus TP/PP to make the per-GPU compute work. The one-GPU arithmetic is the answer, not an opinion.

**2. "DDP or FSDP?"**
DDP if model + optimizer + activations fit on one GPU: replicate, all-reduce gradients, least communication. FSDP when it does not fit: shard parameters, gradients and optimizer state, all-gather layers on demand. FSDP costs ~1.5× the communication of DDP, so don't use it when DDP fits.

**3. "Derive the 16 bytes per parameter."**
2 (bf16 weights) + 2 (bf16 grads) + 4 (fp32 master) + 4 + 4 (Adam m, v) = 16. Activations and temporaries come on top. If the framework keeps fp32 gradients it is 18.

**4. "Why does tensor parallelism stay inside a node?"**
TP all-reduces inside every transformer block, twice, over activations as large as the layer's. That only pays on NVLink; across nodes the same all-reduce goes over InfiniBand and dominates. High TP also shrinks GEMMs per GPU, lowering utilization. PP only moves activations at stage boundaries, so it tolerates inter-node links.

**5. "Your MFU is 32%. What do you check?"**
Bubble (`m` vs `p`), TP degree vs NVLink, micro-batch and sequence length, accumulation, checkpointing overhead, dataloader stalls, NCCL time, stragglers. Then compare: a 405B run at 43% MFU is 430 TFLOPs/GPU on H100; small models naturally do worse because communication and non-GEMM ops are a bigger share.

**6. "How long will 100B params on 2T tokens take on 1024 H100s?"**
`C = 6 × 1e11 × 2e12 = 1.2e24` FLOPs. At 40% MFU: `1.2e24 / (989e12 × 0.4) = 3.03e9` GPU-seconds = 842k GPU-hours. On 1024 GPUs that is 823 hours ≈ 34 days. Add goodput (~90%) → ~38 days.

**7. "Chinchilla says 20 tokens per parameter. Why is Llama 3 at thousands?"**
Chinchilla minimizes training FLOPs only. Inference FLOPs scale with N, so a model that serves a lot of traffic should be smaller and trained longer; the optimal ratio moves with the inference-to-training demand. Data quality and diminishing returns decide where it stops.

**8. "Loss spikes at step 12k. What do you do?"**
First inspect: grad norm, LR, per-rank loss, the exact batch. If it is a genuine spike, skip the batch, drop the LR, and resume from the last good checkpoint. Rule out fp16 overflow (switch to bf16), bad data, and attention logits blowing up. Restarting is cheaper than a corrupted run.

**9. "You double the GPUs. Is the run twice as fast?"**
Only if the batch can grow and communication stays hidden. Check critical batch size (gradient noise scale), bubble fraction, and all-reduce time. Strong scaling (same batch, more GPUs) usually saturates first; weak scaling (proportional batch) lasts longer but eventually hits an optimization limit.

**10. "How do you decide model size for a fixed compute budget?"**
Estimate C, then use a scaling law: Chinchilla-style `N ≈ √(C/120)` as the training-only baseline, then shift smaller if inference matters. Validate with 2–3 small runs at the same token/parameter ratio before committing the big run.

## The one-screen summary

1. Count memory: 16 bytes/param + activations.
2. If it fits, use one GPU with BF16, FlashAttention, accumulation, checkpointing.
3. Fits per GPU but want more throughput → DDP.
4. Does not fit → ZeRO-1/2/3 or FSDP (HSDP across nodes).
5. Still does not fit or too slow → TP (≤8, in node), then PP, then CP/EP.
6. Fill the rest with DP: `world = TP × PP × CP × DP`.
7. Pick the global batch, scale the LR with warmup, clip.
8. Predict time: `C = 6ND`, `hours = C/(peak × MFU × 3600)`.
9. Choose N and D with a scaling law, then adjust toward smaller N for inference.
10. Checkpoint often and measure goodput, because hardware will fail.

## Sources

- Kaplan et al., *Scaling Laws for Neural Language Models* — https://arxiv.org/abs/2001.08361
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla) — https://arxiv.org/abs/2203.15556
- Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* — https://arxiv.org/abs/1910.02054
- Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* — https://arxiv.org/abs/1909.08053
- Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM* — https://arxiv.org/abs/2104.04473
- Huang et al., *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism* — https://arxiv.org/abs/1811.06965
- NVIDIA, *Scaling Language Model Training to a Trillion Parameters Using Megatron* — https://developer.nvidia.com/blog/scaling-language-model-training-to-a-trillion-parameters-using-megatron
- PyTorch, *Distributed Overview* (DDP vs FSDP guidance) — http://docs.pytorch.org/tutorials/beginner/dist_overview.html
- PyTorch, *DDP notes* — https://pytorch.org/docs/stable/notes/ddp.html
- Megatron Core, *Context Parallel* — https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html
- Megatron Core, *Megatron-FSDP / HSDP* — https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/megatron_fsdp.html
- PyTorch, *Training MoEs at Scale with PyTorch* (expert parallelism) — https://pytorch.org/blog/training-moes
- Dao et al., *FlashAttention* — https://arxiv.org/abs/2205.14135
- PyTorch, *Current and New Activation Checkpointing Techniques* — https://pytorch.org/blog/activation-checkpointing-techniques
- Hugging Face, *Model memory anatomy* — https://huggingface.co/docs/transformers/en/model_memory_anatomy
- Chowdhery et al., *PaLM* (MFU definition) — https://arxiv.org/abs/2205.05198
- McCandlish et al., *An Empirical Model of Large-Batch Training* (gradient noise scale) — https://arxiv.org/abs/1812.06162
- OpenAI, *How AI training scales* — https://openai.com/index/how-ai-training-scales
- Llama Team, *The Llama 3 Herd of Models* (MFU, parallelism table, interruptions) — https://arxiv.org/abs/2407.21783
- Sardana et al., *Beyond Chinchilla-Optimal* — https://arxiv.org/abs/2401.00448
- Muennighoff et al., *Scaling Data-Constrained Language Models* — https://arxiv.org/abs/2305.16264
- Schaeffer et al., *Are Emergent Abilities of Large Language Models a Mirage?* — https://arxiv.org/abs/2304.15004
- NVIDIA, *FP8 training introduction* — https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training
- PyTorch, *Distributed Checkpoint: efficient checkpointing at scale* — https://pytorch.org/blog/distributed-checkpoint-efficient-checkpointing-in-large-scale-jobs
- NVIDIA, *H100 Tensor Core GPU* (989 TFLOPS BF16 dense) — https://www.nvidia.com/en-us/data-center/h100/
