# 233 — Parallelism lineage: DP → DDP → ZeRO/FSDP → tensor/pipeline → 3D/4D

**Part:** 05 Deep Learning · Training at Scale
**Status:** done
**Started:** 2026-12-21
**In-repo source:** `content/book/ch08/06-scaling-efficiency.md`
**Method:** read the long read, then trace each rung to its primary source (links at the end).

## The two walls

Training a model with Ψ parameters needs two resources that both grow with Ψ: **memory** to hold the state and **compute** to do the math. One GPU has fixed amounts of each, so every parallelism technique is an answer to one question: *which of the two do I split across GPUs, and what do I pay in communication to do it?*

The memory ledger for Adam in mixed precision is the number to memorize. Per parameter, in bytes:

| Item | Bytes | 7B model |
|---|---|---|
| fp16 parameters | 2Ψ | 14 GB |
| fp16 gradients | 2Ψ | 14 GB |
| fp32 master weights | 4Ψ | 28 GB |
| Adam first moment m | 4Ψ | 28 GB |
| Adam second moment v | 4Ψ | 28 GB |
| **Total before activations** | **16Ψ** | **112 GB** |

So 1B parameters is 16 GB, 7B is 112 GB, and 70B is 1.12 TB. An 80 GB A100 cannot train 7B with Adam even with zero activations, and activations only add on top. The ZeRO paper writes the same ledger as 2Ψ + 2Ψ + KΨ with K = 12 for the optimizer state ([arXiv 1910.02054](https://arxiv.org/abs/1910.02054)).

Compute is the second wall. A forward pass costs about 2Ψ FLOPs per token and the backward pass about 4Ψ, so a step costs roughly **6Ψ FLOPs per token** (the C ≈ 6·N·D rule). An A100 does about 312 TFLOP/s of dense BF16 peak; at 50% model-FLOPs utilization it sustains ~156 TFLOP/s. The bigger the model, the more GPUs you need just to keep the step time finite.

The resources run out in a fixed order: **memory first** (the model does not fit), then **bandwidth** (the GPUs cannot be fed), then **latency** (coordination between them dominates). Each rung of the lineage spends one to buy the other.

Notation used throughout: n = number of GPUs, d = data-parallel degree, t = tensor-parallel degree, p = pipeline stages, c = context-parallel degree, B = global batch, b = microbatch, m = microbatches per batch.

## Rung 0: data parallelism (DP)

The simplest split: every worker holds a **full replica** of the model, the global batch is divided across workers, and after the backward pass the gradients are averaged. Each replica then applies the same update, so all replicas stay identical. That invariant is the whole design: identical parameters mean identical forward math, so the *only* thing that must be communicated is the gradient sum.

One step has three phases:

1. Each rank runs forward and backward on its own micro-batch → local gradients.
2. All ranks exchange gradients (an all-reduce) → every rank has the global sum.
3. Each rank runs the same optimizer step → replicas remain identical.

Note what is *not* reduced: parameters, gradients, optimizer state and activations all still live on every GPU at full size. DP buys throughput, never memory.

### The implementation you should not use

PyTorch still ships `nn.DataParallel`. It runs **one process with multiple threads**, so Python's GIL serializes much of the work; it scatters the input, replicates the module on every forward, gathers all outputs on `device_ids[0]`, computes the loss there and broadcasts parameters back. The docs are explicit that the module is replicated on each device in every forward. GPU 0 becomes the bottleneck, and on 4 GPUs it is often slower than 2. It is a historical artifact; use DDP.

### The all-reduce underneath

An **all-reduce** takes a vector on every rank and returns the element-wise sum on every rank. It is the primitive that DDP, ZeRO and FSDP all build on, so its cost model matters.

A naive implementation gathers everything to rank 0 (N−1 messages), sums, and broadcasts back (N−1 messages). Every byte crosses rank 0's link twice, so the bottleneck link carries 2(N−1)K for K bytes of data.

The **ring all-reduce** ([Baidu SVAIL write-up](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/)) splits the tensor into N chunks and runs two phases:

- **reduce-scatter:** N−1 steps; each rank sends one chunk to its neighbor and accumulates the chunk it receives. At the end each rank holds one fully summed chunk.
- **all-gather:** N−1 more steps; the summed chunks circulate until every rank has all of them.

Each rank sends (N−1)/N·K in each phase, so the total is **2(N−1)/N·K**, which approaches 2K as N grows. The volume is independent of N in the limit, which is why DP scales well; the price is latency, 2(N−1) sequential steps.

Real libraries do not always use a ring. NCCL picks between ring, tree and topology-aware algorithms by message size and link type: tree all-reduce has O(log N) latency and wins for small messages, ring wins for large ones. This choice returns later: DDP's gradients are large (bandwidth-bound), while tensor parallelism's per-layer all-reduces are small (latency-bound).

## Rung 1: DistributedDataParallel (DDP)

DDP fixes DataParallel's process model: **one process per GPU**, each process owning one device and one replica. Every rank computes gradients on its own data, then one all-reduce per gradient bucket makes the replicas agree.

The engineering that makes it fast is **gradient bucketing with overlap**. Backward produces gradients layer by layer, from the last layer to the first. DDP registers hooks that copy each finished gradient into a bucket; when a bucket fills (25 MiB by default, `bucket_cap_mb`), its all-reduce is launched on a separate CUDA stream and runs *while the remaining backward pass computes*. By the time backward ends, most of the communication is already done. This is why DDP can approach linear scaling while a naive "backward, then communicate" loop cannot.

Practical details that bite:

- `DistributedSampler` splits the dataset; call `sampler.set_epoch(epoch)` or every epoch sees the same shuffle.
- Log and checkpoint on rank 0 only; reach through `model.module` when saving.
- Use `SyncBatchNorm` if the model has BatchNorm and the per-rank batch is small.
- `find_unused_parameters=False` is the default and the fast path; set it to `True` only when some parameters genuinely get no gradient, and know it costs a full graph traversal.
- For **gradient accumulation**, wrap all but the last micro-step in `model.no_sync()` so DDP skips the all-reduce until the accumulated gradient is complete. Divide the loss by the number of accumulation steps.

### Scaling efficiency and batch size

Per step, time is compute plus communication: T ≈ T_c + T_r. With N ranks the speedup is N/(1 + T_r/T_c), so efficiency falls when communication stops hiding under compute. Larger models have a worse ratio (communication grows with Ψ, compute per GPU shrinks as it is split), which is exactly why the later rungs exist.

There is also an optimization cost to bigger batches. The **linear scaling rule** says multiply the learning rate by k when you multiply the batch by k, with a warmup (Goyal et al., [arXiv 1706.02677](https://arxiv.org/abs/1706.02677)). At very large batches, plain SGD+Adam stops matching: **LARS** (layer-wise adaptive rates, You et al., [arXiv 1708.03888](https://arxiv.org/abs/1708.03888)) and **LAMB** (for BERT-style training, [arXiv 1904.00962](https://arxiv.org/abs/1904.00962)) were made for this regime. Beyond a **critical batch size**, more data per step gives diminishing returns in steps-to-target (McCandlish et al., [arXiv 1812.06162](https://arxiv.org/abs/1812.06162)). The early "large batch hurts generalization" result (Keskar et al., [arXiv 1609.04836](https://arxiv.org/abs/1609.04836)) is largely a learning-rate and warmup problem: with those tuned, the gap mostly closes.

DDP is the right first rung and often the only one you need. Its ceiling is memory: 16Ψ + activations per GPU, no matter how many GPUs you add.

## Rung 2: shard the state (ZeRO → FSDP)

The observation behind **ZeRO** (Rajbhandari et al., Microsoft, [arXiv 1910.02054](https://arxiv.org/abs/1910.02054)) is that all that replicated state is also redundant *in time*: the optimizer step is elementwise, so at any moment a rank only needs the slice it is updating. ZeRO turns replicas into shards, one stage at a time, for N ranks:

| Stage | What is sharded | Per-GPU memory | Per-step communication |
|---|---|---|---|
| DP / DDP | nothing | 16Ψ | 2Ψ |
| ZeRO-1 | optimizer state | 4Ψ + 12Ψ/N | 2Ψ |
| ZeRO-2 | + gradients | 2Ψ + 14Ψ/N | 2Ψ |
| ZeRO-3 | + parameters | 16Ψ/N | 3Ψ = 1.5× |

<figure class="dg">
<svg viewBox="0 0 480 312" role="img" aria-label="Per-GPU memory for a 7B model with Adam in mixed precision on 8 GPUs. DDP needs 112 GB, ZeRO-1 38.5 GB, ZeRO-2 26.25 GB and ZeRO-3 14 GB. Dashed lines mark 80 GB and 24 GB GPUs: DDP fits neither, ZeRO-3 fits both.">
<text class="h" x="20" y="22">7B params, Adam, mixed precision, N = 8</text>
<line class="gr dash" x1="130" y1="44" x2="130" y2="240"/>
<line class="gr dash" x1="266" y1="44" x2="266" y2="240"/>
<line class="gr dash" x1="171" y1="44" x2="171" y2="240"/>
<text class="s m" x="266" y="38" text-anchor="middle">80 GB</text>
<text class="s m" x="171" y="38" text-anchor="middle">24 GB</text>
<text class="s" x="120" y="79" text-anchor="end">DDP</text>
<rect class="bxa" x="130" y="60" width="190" height="28"/>
<text class="s" x="328" y="79">112 GB</text>
<text class="s" x="120" y="124" text-anchor="end">ZeRO-1</text>
<rect class="bx" x="130" y="105" width="65" height="28"/>
<text class="s" x="203" y="124">38.5 GB</text>
<text class="s" x="120" y="169" text-anchor="end">ZeRO-2</text>
<rect class="bx" x="130" y="150" width="45" height="28"/>
<text class="s" x="183" y="169">26.3 GB</text>
<text class="s" x="120" y="214" text-anchor="end">ZeRO-3 = FSDP</text>
<rect class="bxo" x="130" y="195" width="24" height="28"/>
<text class="s" x="162" y="214">14 GB</text>
<text class="s m" x="20" y="270">16Ψ bytes: 2Ψ params + 2Ψ grads + 12Ψ Adam</text>
<text class="s m" x="20" y="288">Adam = 4Ψ master + 4Ψ m + 4Ψ v</text>
<text class="s m" x="20" y="306">ZeRO-1 = 4Ψ+12Ψ/N · ZeRO-2 = 2Ψ+14Ψ/N · ZeRO-3 = 16Ψ/N</text>
</svg>
<figcaption>With 8 GPUs, ZeRO-3 brings a 7B model from 112 GB to 14 GB per GPU (before activations); ZeRO-1 alone already fits an 80 GB card.</figcaption>
</figure>

### Why the communication does not grow until stage 3

The key identity: **all-reduce = reduce-scatter + all-gather**. DDP's all-reduce of gradients is exactly those two halves, 2K total.

- **ZeRO-1/2:** after the reduce-scatter (K) each rank owns its gradient shard, updates its slice of the parameters, and the all-gather (K) that would have re-broadcast the summed gradients instead broadcasts the *updated parameters*. Same 2K, and the shards are never re-materialized permanently.
- **ZeRO-3:** parameters are also sharded, so they must be all-gathered before forward (K) **and again** before backward (K), and gradients are reduce-scattered (K). Three copies → 3K = 1.5× DDP. The paper states the 1.5× explicitly.

That 1.5× is the price of fitting a model that otherwise cannot fit at all. In wall-clock terms it is often cheaper than it looks, because the collectives overlap with compute.

### Offloading

When even the sharded state does not fit, move it off the GPU. **ZeRO-Offload** ([arXiv 2101.06840](https://arxiv.org/abs/2101.06840)) keeps the optimizer step on the CPU and leaves the fp32 optimizer states in CPU RAM; **ZeRO-Infinity** ([arXiv 2104.07857](https://arxiv.org/abs/2104.07857)) extends the tiering to NVMe. The trade is bandwidth: HBM moves terabytes per second, NVLink hundreds of gigabytes per second, PCIe tens. Offload pays only when the transfer is small relative to compute (optimizer states touched once per step) or hidden behind it, and it is a last resort, not a production default.

### FSDP: ZeRO-3 in PyTorch

**FSDP (Fully Sharded Data Parallel)** is PyTorch's ZeRO-3. Each FSDP unit shards its parameters, all-gathers them just before use, and discards the non-local shards right after; gradients are reduce-scattered into shards. FSDP1 flattened each unit into one `FlatParameter`. **FSDP2** (the `fully_shard` API) represents each parameter as a **DTensor sharded on dim 0**, which gives per-parameter sharding, communication-free sharded state dicts, a simpler meta-device init, and lower, deterministic GPU memory (no `recordStream`, no CPU synchronization). FSDP2 is the default data-parallel layer in TorchTitan.

**HSDP** (hybrid sharded data parallel) is a two-dimensional DP mesh: shard within a node (`dp_shard`) and replicate across nodes (`dp_replicate`). It keeps the all-gather on NVLink and puts only the cheaper reduce-scatter on the inter-node network, which is usually the right shape for multi-node clusters.

FSDP vs DeepSpeed: FSDP is native, composable with TP/PP, and has the better state-dict story now; DeepSpeed still has the richer offload tiers, more knobs, and its own TP/PP. Both are the same algorithm at this rung.

### Choosing a stage

Use the lowest rung that fits: **DDP → ZeRO-1 → ZeRO-2 → ZeRO-3/FSDP → + TP → + PP → + offload**. Each step down buys memory with communication. In practice: try DDP; if the optimizer state is the only problem, ZeRO-1; if gradients too, ZeRO-2; if parameters too, FSDP/ZeRO-3; if the model still does not fit, you are forced into model parallelism.

## Rung 3: split the computation (TP and PP)

Sharding state splits *storage* but every rank still runs every layer on every token. Model parallelism splits the *computation* itself, in two very different ways.

### Tensor parallelism (TP)

Megatron-LM's insight ([Shoeybi et al., arXiv 1909.08053](https://arxiv.org/abs/1909.08053)) is that a transformer's linear layers can be split across GPUs with only one all-reduce per sub-layer, if you split the right matrices in the right way.

For an MLP `Z = GeLU(X·A)·B`:

- split A **by columns**: A = [A₁, A₂]; each rank computes GeLU(X·Aᵢ). GeLU is elementwise, so it commutes with the column split.
- split B **by rows**: Zᵢ = Yᵢ·Bᵢ; then Z = Z₁ + Z₂ needs one sum across ranks.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="The Megatron MLP split. X feeds two ranks, each with a column slice A1 or A2, then a row slice B1 or B2, producing partial outputs Z1 and Z2 that are summed by one all-reduce. The all-reduce is the g operator in forward and the f operator in backward.">
<defs><marker id="d209b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">MLP: Z = GeLU(X·A)·B</text>
<text class="s m" x="117" y="42" text-anchor="middle">column split</text>
<text class="s m" x="222" y="42" text-anchor="middle">row split</text>
<rect class="bxa" x="20" y="90" width="46" height="30" rx="4"/>
<text class="s" x="43" y="109" text-anchor="middle">X</text>
<rect class="bx" x="85" y="50" width="64" height="30" rx="4"/>
<text class="s" x="117" y="69" text-anchor="middle">A₁</text>
<rect class="bx" x="85" y="120" width="64" height="30" rx="4"/>
<text class="s" x="117" y="139" text-anchor="middle">A₂</text>
<rect class="bx" x="190" y="50" width="64" height="30" rx="4"/>
<text class="s" x="222" y="69" text-anchor="middle">B₁</text>
<rect class="bx" x="190" y="120" width="64" height="30" rx="4"/>
<text class="s" x="222" y="139" text-anchor="middle">B₂</text>
<rect class="bx" x="295" y="50" width="44" height="28" rx="4"/>
<text class="s" x="317" y="68" text-anchor="middle">Z₁</text>
<rect class="bx" x="295" y="120" width="44" height="28" rx="4"/>
<text class="s" x="317" y="138" text-anchor="middle">Z₂</text>
<rect class="bxo" x="370" y="72" width="90" height="52" rx="6"/>
<text class="s" x="415" y="94" text-anchor="middle">all-reduce</text>
<text class="s m" x="415" y="110" text-anchor="middle">g fwd · f bwd</text>
<rect class="bxa" x="370" y="152" width="90" height="28" rx="4"/>
<text class="s" x="415" y="170" text-anchor="middle">Z</text>
<path class="ln" d="M66,100 L85,70" marker-end="url(#d209b)"/>
<path class="ln" d="M66,110 L85,132" marker-end="url(#d209b)"/>
<path class="ln" d="M149,65 H190" marker-end="url(#d209b)"/>
<path class="ln" d="M149,135 H190" marker-end="url(#d209b)"/>
<path class="ln" d="M254,65 H295" marker-end="url(#d209b)"/>
<path class="ln" d="M254,135 H295" marker-end="url(#d209b)"/>
<path class="ln" d="M339,66 L370,86" marker-end="url(#d209b)"/>
<path class="ln" d="M339,134 L370,110" marker-end="url(#d209b)"/>
<path class="ln" d="M415,124 V152" marker-end="url(#d209b)"/>
<text class="s m" x="20" y="204">each rank does 1/t of the work; GeLU is elementwise</text>
<text class="s m" x="20" y="222">f and g are conjugates: all-reduce one way, identity back</text>
</svg>
<figcaption>Column-split A, row-split B, and the partial products sum with one all-reduce: that is the whole Megatron trick.</figcaption>
</figure>

Attention is split the same way: heads are distributed across ranks (each rank gets 1/t of the heads), the QKV projection is column-parallel and the output projection is row-parallel with an all-reduce. The net cost is **two all-reduces per transformer block in forward and two in backward** (one pair for attention, one for the MLP), each over the activation tensor b·s·h.

That frequency is the defining constraint. TP communicates *inside every layer*, so it is latency- and bandwidth-hungry: it belongs on NVLink inside one node (hundreds of GB/s), not across nodes over Ethernet or even InfiniBand. The Megatron 3D paper's rule is exactly this: tensor parallelism is effective within a multi-GPU server, pipeline parallelism must be used for larger models.

**Sequence parallelism** ([Korthikanti et al., arXiv 2205.05198](https://arxiv.org/abs/2205.05198)) fixes a subtle waste: in plain TP, the LayerNorm and dropout regions *between* blocks are replicated on every TP rank, because the row-parallel output is all-reduced before them. SP splits those regions along the sequence: at the boundary it uses reduce-scatter instead of all-reduce going in, all-gather coming out, and the conjugate pair in backward. Combined with selective activation recomputation it reduces activation memory by about **5×**, and the paper reports a 530B model on 2240 A100s at **54.2% MFU**, 29% faster than full recomputation at 42.1%.

### Pipeline parallelism (PP)

Pipeline parallelism splits the model **by layers** into p stages, one stage per GPU group, and streams micro-batches through it. Stage 0 computes layers 1–k for micro-batch 1, sends the activations to stage 1, and immediately starts micro-batch 2 instead of waiting. GPipe ([Huang et al., arXiv 1811.06965](https://arxiv.org/abs/1811.06965)) introduced this micro-batching view with synchronous flushes.

The catch is the **pipeline bubble**: filling the pipe at the start and draining it at the end leaves stages idle. With m micro-batches over p stages, every stage does m forward and m backward units, but the wall clock is m + p − 1 units per direction, so

> efficiency = m / (m + p − 1), bubble = (p − 1) / (m + p − 1) of wall time = (p − 1)/m of ideal time.

Megatron-LM quotes the bubble as (p−1)/m because it measures against ideal compute; both expressions describe the same idle time. The two schedules differ in memory, not bubble:

- **GPipe (all-forward, then all-backward):** keeps activations for all m micro-batches → O(m) activation memory.
- **1F1B (one forward, one backward):** after a warmup the stage alternates one forward and one backward, so only about p micro-batches of activations are alive → O(p). Much better memory, same bubble. It is the default in Megatron-style stacks.
- **Interleaved (virtual stages):** each device owns v non-contiguous chunks; the bubble is divided by v, (1/v)·(p−1)/m, at the cost of more point-to-point messages. The 3D paper measured 10+% throughput gain with comparable memory.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Bubble percentage against microbatches for 8 pipeline stages. With 1F1B the bubble falls from 87.5 percent at one microbatch to about 30 percent at 16. With two interleaved virtual stages it falls faster, to about 18 percent at 16.">
<text class="h" x="20" y="22">Bubble shrinks with more micro-batches</text>
<path class="ln" d="M70,230 H400"/>
<path class="ln" d="M70,230 V60"/>
<line class="gr" x1="70" y1="187" x2="400" y2="187"/>
<line class="gr" x1="70" y1="145" x2="400" y2="145"/>
<line class="gr" x1="70" y1="102" x2="400" y2="102"/>
<text class="s m" x="62" y="234" text-anchor="end">0</text>
<text class="s m" x="62" y="191" text-anchor="end">25</text>
<text class="s m" x="62" y="149" text-anchor="end">50</text>
<text class="s m" x="62" y="106" text-anchor="end">75</text>
<text class="s m" x="62" y="64" text-anchor="end">100</text>
<text class="s m" x="70" y="250" text-anchor="middle">1</text>
<text class="s m" x="130" y="250" text-anchor="middle">4</text>
<text class="s m" x="210" y="250" text-anchor="middle">8</text>
<text class="s m" x="290" y="250" text-anchor="middle">12</text>
<text class="s m" x="370" y="250" text-anchor="middle">16</text>
<text class="s m" x="235" y="270" text-anchor="middle">microbatches m</text>
<text class="s m" x="70" y="50">bubble %</text>
<path class="la" d="M70,81 L90,98 L130,122 L210,151 L290,167 L370,178"/>
<circle class="fa" cx="70" cy="81" r="3"/>
<circle class="fa" cx="90" cy="98" r="3"/>
<circle class="fa" cx="130" cy="122" r="3"/>
<circle class="fa" cx="210" cy="151" r="3"/>
<circle class="fa" cx="290" cy="167" r="3"/>
<circle class="fa" cx="370" cy="178" r="3"/>
<path class="lo" d="M70,98 L90,122 L130,151 L210,178 L290,192 L370,200"/>
<circle class="fo" cx="70" cy="98" r="3"/>
<circle class="fo" cx="90" cy="122" r="3"/>
<circle class="fo" cx="130" cy="151" r="3"/>
<circle class="fo" cx="210" cy="178" r="3"/>
<circle class="fo" cx="290" cy="192" r="3"/>
<circle class="fo" cx="370" cy="200" r="3"/>
<text class="ac" x="250" y="140">1F1B, p = 8</text>
<text class="ok" x="250" y="205">interleaved, v = 2</text>
</svg>
<figcaption>Plotted from efficiency = m / (m + (p−1)/v): more micro-batches, or more virtual stages, shrink the idle fraction.</figcaption>
</figure>

PP has a much cheaper communication pattern than TP: point-to-point activation sends between adjacent stages, once per micro-batch boundary, with no all-reduce. That is why it can span nodes. Its costs are the bubble, schedule complexity, and the awkwardness of optimizer semantics at the flush (the update happens only when the whole batch finishes).

### TP vs PP

| | Tensor parallel | Pipeline parallel |
|---|---|---|
| What splits | each layer's matrices and heads | groups of layers |
| Communication | 2 all-reduces per block per direction | point-to-point activations |
| Bandwidth need | NVLink-class, intra-node | cheap, can cross nodes |
| Main cost | communication at every layer | pipeline bubble |

The usual rule follows: TP = number of GPUs in a node (8 on an HGX box), PP to make the model fit across nodes, DP for the rest of the throughput.

## Rung 4: 3D parallelism

Combine them: a rank is a point in a t × p × d mesh with **t·p·d = n**. Megatron-LM's 3D paper ([Narayanan et al., arXiv 2104.04473](https://arxiv.org/abs/2104.04473)) showed this composes to train a **1T-parameter GPT on 3072 A100-80GB GPUs at 502 PFLOP/s aggregate (163 TFLOP/s per GPU, 52% of peak)**, an estimated ~3 months of training, using 8-way tensor parallelism and its interleaved pipeline schedule.

The axes are not independent, and that is the real lesson of 3D:

- Increasing TP (t) for fixed n shrinks p, which *reduces* the bubble (p−1)/m.
- Increasing DP (d) for fixed global batch B and microbatch b shrinks the number of micro-batches m = B/(b·d), which *increases* the bubble.
- DP all-reduce cost scales like (d−1)/d, so it flattens as d grows.
- TP cost grows with t and is latency-bound; PP cost is small but the bubble is real.

The paper's practical guidance is the mesh shape: TP inside the node, PP across nodes, DP filling the rest, and choose the schedule (interleaved) when the bubble hurts.

## Rung 5: 4D parallelism (context parallel)

All of the above split parameters and batches, but not the **sequence**. Long-context training makes the sequence itself the thing that does not fit: attention stays O(s²) in FLOPs even with Flash Attention's O(s) memory, the KV blocks grow with s, and one long sample's activations can dominate memory. The fourth axis shards the sequence across ranks.

Two designs dominate:

- **Ring Attention** ([Liu et al., arXiv 2310.01889](https://arxiv.org/abs/2310.01889)): each rank owns a block of queries and one KV block; the KV blocks rotate around a ring, and each rank computes blockwise attention (with online softmax) against every KV block it receives. Sends and receives overlap with compute, so if a block's attention takes longer than its transfer, communication is fully hidden and context length scales with device count.
- **Ulysses** ([Jacobs et al., arXiv 2309.14509](https://arxiv.org/abs/2309.14509)): partition along the sequence, then use an **all-to-all** so each rank receives the full sequence for a non-overlapping subset of heads, computes attention, and all-to-all back. Its communication volume stays constant when sequence length and device count grow together; its limit is the number of heads you can split.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Top: ring attention, where each rank holds a query block and KV blocks rotate around the ring while attention computes. Bottom: Ulysses, where an all-to-all turns sequence slices into full-sequence slices of heads and back.">
<defs><marker id="d209d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Ring Attention: rotate KV, overlap with compute</text>
<rect class="bxa" x="30" y="40" width="90" height="36" rx="4"/>
<text class="s" x="75" y="62" text-anchor="middle">Q₀ + KV₀</text>
<rect class="bxa" x="140" y="40" width="90" height="36" rx="4"/>
<text class="s" x="185" y="62" text-anchor="middle">Q₁ + KV₁</text>
<rect class="bxa" x="250" y="40" width="90" height="36" rx="4"/>
<text class="s" x="295" y="62" text-anchor="middle">Q₂ + KV₂</text>
<rect class="bxa" x="360" y="40" width="90" height="36" rx="4"/>
<text class="s" x="405" y="62" text-anchor="middle">Q₃ + KV₃</text>
<path class="la" d="M405,80 V100 H75 V80" marker-end="url(#d209d)"/>
<text class="s m" x="240" y="118" text-anchor="middle">KV blocks move one hop per step</text>
<text class="s m" x="20" y="142">each rank attends its Q block to every KV block</text>
<text class="h" x="20" y="174">Ulysses: all-to-all transpose</text>
<rect class="bx" x="30" y="188" width="120" height="30" rx="4"/>
<text class="s" x="90" y="207" text-anchor="middle">rank 0: seq [0:s/2]</text>
<rect class="bx" x="30" y="226" width="120" height="30" rx="4"/>
<text class="s" x="90" y="245" text-anchor="middle">rank 1: seq [s/2:s]</text>
<rect class="bxo" x="300" y="188" width="150" height="30" rx="4"/>
<text class="s" x="375" y="207" text-anchor="middle">rank 0: all seq, heads 0–h/2</text>
<rect class="bxo" x="300" y="226" width="150" height="30" rx="4"/>
<text class="s" x="375" y="245" text-anchor="middle">rank 1: all seq, heads h/2–h</text>
<path class="la" d="M150,203 L300,241" marker-end="url(#d209d)"/>
<path class="la" d="M150,241 L300,203" marker-end="url(#d209d)"/>
<text class="s m" x="20" y="280">both shard the sequence; CP is a mesh axis next to TP, PP and DP</text>
<text class="s m" x="20" y="296">FSDP + TP + PP + CP = the 4D mesh</text>
</svg>
<figcaption>Ring attention trades KV blocks around a ring and hides the transfer under attention; Ulysses transposes sequence into heads with two all-to-alls.</figcaption>
</figure>

Do not confuse this with sequence parallelism from the TP section. SP shards the *non-TP regions* of a layer within an existing TP group; CP is a separate mesh axis that shards the sequence across a larger group and must exchange KV blocks or all-to-all. Modern stacks put both in the same mesh.

TorchTitan's `DeviceMesh` names the axes explicitly: `pp`, `dp_replicate`, `dp_shard`, `cp`, `tp`, `ep`, with `dp = dp_replicate * dp_shard` and the invariant `dp_replicate * dp_shard * cp * tp * pp == world_size` (expert parallel is not a factor because it does not add GPUs). That product *is* 4D parallelism, written down.

## The PyTorch APIs today

| Rung | API |
|---|---|
| DDP | `torch.nn.parallel.DistributedDataParallel` |
| ZeRO-3 / FSDP2 | `torch.distributed.fsdp.fully_shard` (per module, not a wrapper) |
| sharded tensors | `torch.distributed.tensor` (DTensor) |
| TP | `torch.distributed.tensor.parallel` (`ColwiseParallel`, `RowwiseParallel`, `parallelize_module`) |
| PP | `torch.distributed.pipelining` (`pipeline`, `ScheduleGPipe`, `Schedule1F1B`, `ScheduleInterleaved1F1B`) |
| full stack | TorchTitan (reference), Megatron-LM, DeepSpeed |

## Failure modes and debugging

Most distributed-training bugs are collective mismatches, not math errors.

- **Hang at startup or mid-step (NCCL timeout).** Ranks are not calling the same collectives in the same order. Causes: different code paths per rank (`if rank == 0: ...` around a collective), uneven inputs at the end of an epoch (use `join` or `drop_last`), one rank OOMing while the others wait, or different tensor shapes/dtypes.
- **DDP hang on the second iteration.** Some parameters never received gradients: set `find_unused_parameters=True`, or fix the model.
- **Loss differs across ranks.** Missing `sampler.set_epoch`, different seeds, or a collective that silently averaged different data. BatchNorm without `SyncBatchNorm` also drifts.
- **Loss diverges after scaling the batch.** Re-tune the learning rate (linear or square-root rule), add warmup, or use LARS/LAMB.
- **OOM at the first optimizer step, not the first forward.** The optimizer state (12Ψ) is allocated then; that is the signal to climb to ZeRO-1/2/3, not to shrink the batch.
- **TP shape errors.** Hidden size and head count must divide by t; with sequence parallelism, sequence length must too.
- **PP errors.** Micro-batches must divide the batch, and interleaved schedules need a multiple of p; tied embeddings and untied weights must match across stages.
- **Checkpoint pain.** FSDP sharded state dicts are cheap to save but must be resharded to load at a different world size; `torch.distributed.checkpoint` handles it. Saving full state dicts from rank 0 is simple but memory-hungry.
- **Sanity check that catches almost everything:** run 2 GPUs against a 1-GPU baseline for a few steps. After one step with the same data, parameters and loss must match to floating-point tolerance. If they do not, the split is wrong, not the hyperparameters.

## Decision table

| Situation | Rung |
|---|---|
| fits on one GPU, need speed | DP / DDP |
| state does not fit on one GPU, single node | FSDP2 / ZeRO-3 |
| multi-node, want shard + replicate | HSDP (`dp_shard` × `dp_replicate`) |
| still does not fit | + TP (intra-node) |
| very deep, or TP already at node size | + PP |
| long context | + CP |
| MoE | + EP |

## Key numbers

- Mixed-precision Adam: **16Ψ bytes** per full copy (2+2+12).
- Ring all-reduce: **2(N−1)/N·K** per GPU, under 2K for any N.
- ZeRO-1/2: **2K**; ZeRO-3/FSDP: **3K = 1.5×**.
- TP: **2 all-reduces per block per direction**; PP bubble **m/(m+p−1)** efficiency.
- 3D: **t·p·d = n**; 1T params on 3072 A100s at **52% of peak**.

## References

- ZeRO: [arXiv 1910.02054](https://arxiv.org/abs/1910.02054) · ZeRO-Offload: [2101.06840](https://arxiv.org/abs/2101.06840) · ZeRO-Infinity: [2104.07857](https://arxiv.org/abs/2104.07857)
- Megatron-LM TP: [1909.08053](https://arxiv.org/abs/1909.08053) · 3D parallelism: [2104.04473](https://arxiv.org/abs/2104.04473)
- GPipe: [1811.06965](https://arxiv.org/abs/1811.06965) · 1F1B / PipeDream: [1806.03377](https://arxiv.org/abs/1806.03377)
- Sequence parallelism: [2205.05198](https://arxiv.org/abs/2205.05198) · Ring Attention: [2310.01889](https://arxiv.org/abs/2310.01889) · Ulysses: [2309.14509](https://arxiv.org/abs/2309.14509)
- TorchTitan: [2410.06511](https://arxiv.org/abs/2410.06511)
- Large-batch training: [1609.04836](https://arxiv.org/abs/1609.04836) · [1706.02677](https://arxiv.org/abs/1706.02677) · [1708.03888](https://arxiv.org/abs/1708.03888) · [1812.06162](https://arxiv.org/abs/1812.06162) · [1904.00962](https://arxiv.org/abs/1904.00962)
- Ring all-reduce: [Baidu SVAIL write-up](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/)
- PyTorch docs: [DDP design note](https://docs.pytorch.org/docs/stable/notes/ddp.html) · [FSDP2 tutorial](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html) · [distributed](https://docs.pytorch.org/docs/stable/distributed.html)
