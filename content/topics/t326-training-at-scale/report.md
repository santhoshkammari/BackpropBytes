# 326 — Training at scale

**Part:** 09 Large Language Models
**Section:** Pretraining — Data, Objective & Scaling
**Status:** done
**Method:** primary-source sweep; every number traced to a paper or vendor spec (cited inline)

## Idea

A pretraining run is one loss function executed as a distributed systems job. Scaling laws tell you *what* to train (N parameters on D tokens); training at scale is *how* you actually do it: shard the model and the batch across thousands of accelerators, keep every accelerator fed, and keep the numbers from exploding for weeks. Three lenses cover the topic:

1. **Methodology** — how a frontier run is organised: parallelism, precision, optimizer, schedule, data pipeline.
2. **The physical machine** — nodes, interconnects, storage; topology dictates which parallelism goes where.
3. **Stability** — loss spikes, divergence, hangs, silent corruption, and the playbook for each.

## 1. Frontier training methodologies

### 1.1 The run as a pipeline

A pretraining step is: fetch a batch → forward → backward → clip → optimizer step → occasionally checkpoint/evaluate. At scale each of those is a distributed operation:

- **Data**: tokenized shards streamed from storage; each data-parallel rank reads a different shard, and the global batch is the product of micro-batch × gradient-accumulation × data-parallel size.
- **Model**: parameters, gradients, optimizer state and activations are partitioned across devices (Section 1.4).
- **Compute**: the cost is fixed by the budget, `C ≈ 6 N D` FLOPs (2ND forward, 4ND backward). Efficiency is measured as **MFU** (model FLOPs utilisation) = achieved model FLOPs / peak accelerator FLOPs.
- **Checkpoint**: weights + optimizer state written to a parallel filesystem, often asynchronously; at 405B this is terabytes per save.

Public anchors:

| Run | Params | Tokens | Accelerators | Efficiency reported |
|---|---|---|---|---|
| PaLM 540B (arXiv:2204.02311) | 540B dense | 780B | 6144 TPU v4 chips, two pods | MFU 46.2% (45.7% without attention FLOPs) |
| Megatron-LM 1T (arXiv:2104.04473) | 1T dense | — | 3072 GPUs | 502 PFLOP/s = 52% of peak |
| Llama 3 405B (arXiv:2407.21783) | 405B dense | 15.6T | up to 16K H100 | BF16 MFU 38–43% |
| DeepSeek-V3 (arXiv:2412.19437) | 671B total / 37B active | 14.8T | 2048 H800 | 2.664M GPU-hours pretraining ($5.328M at $2/GPU-hour) |
| Kimi K2 (arXiv:2507.20534) | 1T total / 32B active | 15.5T | H800 cluster | zero loss spikes with MuonClip |
| MegaScale (arXiv:2402.15627) | — | — | >10,000 GPUs | 55.2% MFU |

Two cautions when reading such a table. First, MFU is only comparable across the same hardware peak and the same FLOPs convention; a TPU v4 percentage and an H100 percentage are not directly comparable. Second, GPU-hours hide the split between compute, idle time, restarts and debugging — DeepSeek's 2.664M H800 hours is the pretraining figure only, at an assumed $2 per GPU-hour.

### 1.2 Dense vs sparse (MoE)

- **Dense**: every token touches every parameter. FLOPs per token ≈ 2N. Simple to shard, predictable.
- **MoE**: a router sends each token to k of E experts, so total parameters can be 10–30× the active parameters. DeepSeek-V3: 671B total, 37B active, 8 routed experts per token (arXiv:2412.19437). Kimi K2: 1T total, 32B active (arXiv:2507.20534).
- MoE buys capacity per FLOP but adds a **routing problem**: experts can collapse or overflow. DeepSeek-V3 uses an **auxiliary-loss-free** scheme: a per-expert bias added only for routing, nudged by γ each step (down when an expert is overloaded, up when underloaded), instead of an auxiliary load-balancing loss that can hurt the language-modelling objective (arXiv:2412.19437).
- MoE also adds **expert parallelism**: a token's hidden state is all-to-all'd to the nodes holding its chosen experts and back. DeepSeek-V3 runs 64-way EP across 8 nodes, 16-way PP, and ZeRO-1 DP (arXiv:2412.19437).

### 1.3 Parallelism is the methodology

Four to five axes compose; each trades communication volume against batch size and memory:

| Axis | What it splits | Communication | Placed where |
|---|---|---|---|
| Data parallel (DP), incl. FSDP/ZeRO | The batch; replicas hold the model | Gradient all-reduce / reduce-scatter once per step | Widest, lowest bandwidth |
| Tensor parallel (TP) | Each weight matrix | All-reduce inside every block, forward and backward | Inside a node, NVLink |
| Pipeline parallel (PP) | Layers into stages | Point-to-point activations between stages | Across nodes, moderate |
| Expert parallel (EP) | MoE experts | All-to-all per MoE layer | Across nodes (MoE) |
| Context/sequence parallel (CP/SP) | The sequence (and norm/dropout activations) | Ring-attention K/V blocks; sequence collectives | Along the sequence axis |

- **Data parallel / ZeRO–FSDP**: plain DP replicates parameters, gradients and optimizer state on every rank. ZeRO removes the redundancy in three stages: stage 1 shards optimizer state, stage 2 adds gradients, stage 3 adds parameters (arXiv:1910.02054). PyTorch's FSDP is the same idea: all-gather parameters just before use, reduce-scatter gradients after. ZeRO reported 8× larger models and 10× performance over the prior state of the art, training >100B parameters on 400 GPUs (arXiv:1910.02054).
- **Tensor parallel**: Megatron-LM splits the attention and MLP matrices column-wise, keeping a row-wise split so only two all-reduces per block are needed. It trained 8.3B parameters on 512 GPUs at 15.1 PFLOP/s and 76% scaling efficiency over a strong single-GPU baseline (arXiv:1909.08053).
- **Pipeline parallel**: layers split into stages; micro-batches fill the pipeline. GPipe's bubble fraction is `(K−1)/(M+K−1)` for K stages and M micro-batches, negligible when `M ≥ 4K` (arXiv:1811.06965). Interleaved schedules (each stage runs several non-contiguous layer chunks) improve utilisation by 10%+ over the naive schedule (arXiv:2104.04473).
- **Composition in practice**: Llama 3 uses "4D parallelism" — TP, PP, CP and fully-sharded DP (arXiv:2407.21783). DeepSeek-V3 combines PP + EP + ZeRO-1 DP (arXiv:2412.19437).
- **Sequence/context parallel**: Megatron's sequence parallelism keeps the otherwise-replicated LayerNorm/dropout activations sharded along the sequence axis; combined with TP and selective recomputation it cuts activation memory 5× (arXiv:2205.05198). Ring attention passes K/V blocks around a ring of devices and overlaps the transfer with blockwise attention, so context length grows with the number of devices (arXiv:2310.01889).

### 1.4 Memory is the budget

Mixed-precision Adam is the reason one GPU cannot hold a large model. Per parameter:

| Item | Bytes |
|---|---|
| BF16 weight | 2 |
| BF16 gradient | 2 |
| FP32 master weight | 4 |
| Adam first moment m | 4 |
| Adam second moment v | 4 |
| **Total** | **16** |

A 7B model therefore needs ~112 GB just for states (more than an 80 GB H100), and a 405B model ~6.5 TB. Sharding across 16K GPUs brings the state per GPU to roughly 0.4 GB; the rest of the budget goes to activations, which is why activation recomputation and sequence parallelism matter. ZeRO stages map exactly onto this table: shard the 12 optimizer bytes (stage 1: FP32 master + m + v), the 2 gradient bytes (stage 2), the 2 weight bytes (stage 3).

### 1.5 Precision ladder

- **FP32 master weights** are kept even when compute is 16-bit, because Adam accumulates thousands of tiny updates that would vanish in BF16.
- **BF16** has FP32's exponent range (8 bits) with a 7-bit mantissa; it made loss scaling mostly unnecessary compared with FP16. Llama 3 trains in BF16 with an FP32 master copy.
- **FP8** (E4M3/E5M2) doubles tensor-core throughput on H100/H800. DeepSeek-V3 uses E4M3 for *all* tensors, with 1×128 tiles for activations and 128×128 blocks for weights, online max-abs scaling, and FP32 accumulation at intervals because H800 FP8 GEMM accumulates only ~14 bits (arXiv:2412.19437).

### 1.6 Optimizers and schedules

- **AdamW** remains the default: first and second moments plus decoupled weight decay. `β2 = 0.95` is common in LLMs (instead of 0.999) to react faster to changing gradient variance.
- **Muon** orthogonalizes the momentum update per matrix (Newton–Schulz iteration) instead of elementwise Adam. To scale it, Moonlight added weight decay and a per-parameter update-scale rule; it trained a 3B/16B MoE on 5.7T tokens and reported AdamW-level quality at ~52% of the training FLOPs in scaling-law fits (arXiv:2502.16982). Kimi K2 trained a 1T-parameter MoE with MuonClip (arXiv:2507.20534).
- **Schedules**: warmup (1–5% of steps) then cosine decay to ~10% of peak is the classic. **WSD** (warmup–stable–decay) holds the LR constant and decays only at the end, which lets you branch, extend or reuse the run at any point in the stable phase (MiniCPM, arXiv:2404.06395). Kimi K2 used WSD (arXiv:2507.20534).
- **Batch size** is ramped early; past a critical batch size, more tokens per step buy less loss per token.

### 1.7 Throughput engineering

- **Activation recomputation**: don't store every activation; recompute in backward. PaLM used rematerialization because the larger feasible batch raised throughput even after paying the recompute FLOPs (arXiv:2204.02311).
- **Overlap**: communication can hide under compute. DeepSeek's **DualPipe** schedules forward and backward chunks from both ends of the pipeline so most all-to-all and PP communication overlaps compute and bubbles shrink (arXiv:2412.19437).
- **Kernel work**: fused attention, fused norm/MLP, and communication kernels that free SMs (DeepSeek wrote cross-node all-to-all kernels for this).
- **Batch geometry**: micro-batch size is limited by memory; gradient accumulation restores the global batch.

### 1.8 What a frontier recipe looks like

A modern frontier pretraining recipe, as visible in public reports: a decoder-only Transformer (dense or MoE), BF16 or FP8 compute with FP32 master weights, AdamW or Muon, warmup + cosine or WSD, a token mix dominated by filtered web data, 4D/5D parallelism with FSDP/ZeRO, sequence/context parallel for long context, async checkpointing, and a stability budget with rollback tooling. The differences between labs are mostly in the ratios (experts, tokens per parameter, batch size, precision) and in the data.

## 2. The physical machine: clusters and interconnects

### 2.1 Node anatomy

A GPU node is typically 8 accelerators on one board, connected by NVLink/NVSwitch, plus CPUs, NICs and local NVMe. Llama 3's Grand Teton servers: 8 H100s (700 W, 80 GB HBM3) and 2 CPUs per server, NVLink inside, 400 Gbps NICs outside (arXiv:2407.21783). Kimi K2's H800 nodes: 2 TB RAM, 8 GPUs, NVLink/NVSwitch inside, 8×400 Gbps RoCE outside (arXiv:2507.20534). DeepSeek-V3: 8 H800s per node, NVLink/NVSwitch inside, InfiniBand across (arXiv:2412.19437).

### 2.2 The bandwidth ladder

Numbers from vendor specs and papers:

| Link | Bandwidth | Scope |
|---|---|---|
| HBM3 (H100 SXM) | 3.35 TB/s | GPU to its own memory |
| NVLink 4 (H100 SXM) | 900 GB/s bidirectional | GPU to GPU inside a node |
| PCIe Gen5 | 128 GB/s | GPU to CPU/NIC |
| InfiniBand NDR / RoCE | 400 Gb/s = 50 GB/s per GPU port | Node to node |

The gap that shapes everything: NVLink moves ~18× more bytes per second than a 400 Gbps NIC. TP, which needs an all-reduce inside every block, must stay inside the NVLink domain; DP, which syncs once per step, can span the whole cluster. TPU clusters make the same trade-off differently: TPU v4 is a 4096-chip supercomputer with a reconfigurable optical circuit switch (OCS) that can reshape the 3D torus topology on demand (arXiv:2304.01433); PaLM trained across 6144 chips in two pods using Pathways (arXiv:2204.02311).

### 2.3 The cost model behind the placement rules

For a message of M bytes over N ranks, a ring all-reduce moves about `2(N−1)/N · M ≈ 2M` bytes per rank. That is why:

- **DP/FSDP**: once per step, so 2M (all-reduce) or 3M (all-gather twice + reduce-scatter) bytes per rank per step. Amortized over many tokens of compute, it fits on a wide, slow fabric.
- **TP**: an all-reduce of the activation tensor inside *every* block, forward *and* backward. Small messages, high frequency, latency-bound → NVLink, one node.
- **PP**: only activations at stage boundaries, point-to-point, so a few hundred MB/s suffices; it tolerates cross-node latency.
- **EP**: all-to-all per MoE layer; DeepSeek-V3 dedicates kernels to it because it is the new bottleneck.
- **CP**: K/V blocks passed around a ring while attention computes on the local block (arXiv:2310.01889).

The roofline view: a GEMM is compute-bound only while its arithmetic intensity (FLOPs per byte) exceeds the machine's FLOP/byte ratio. At 989 BF16 TFLOPS and 3.35 TB/s, an H100 needs ~295 FLOPs per byte; a 400 Gbps link needs ~20,000 FLOPs per byte to stay busy. Collectives on the slow fabric are therefore always communication-bound, and the only question is how much of them you can overlap.

### 2.4 Storage, checkpointing and scheduling

- Llama 3's storage fabric: 240 PB across 7,500 SSD servers, 2 TB/s sustainable and 7 TB/s peak, because checkpoint writes are bursty (arXiv:2407.21783).
- Jobs are scheduled by a cluster scheduler (MAST at Meta). Fast startup and fast checkpoint restore are throughput features, not paperwork: Llama 3 reports >90% effective training time.
- Checkpoint interval trades lost work against write cost: too frequent and the fabric saturates; too rare and a failure costs hours.

### 2.5 Reliability at scale

"Failures and stragglers are the norm rather than the exception" at 10,000+ GPUs (MegaScale, arXiv:2402.15627). A synchronous job is only as fast as its slowest rank, so one bad GPU, NIC or cable stalls everyone; Llama 3 notes that a single GPU failure may require restarting the whole job (arXiv:2407.21783). Practical machinery: NCCL flight recorder for hangs, automated cluster maintenance, elastic restarts from checkpoint, straggler detection, and hardware health checks before a job is admitted.

## 3. When training goes wrong: loss spikes and stability

### 3.1 What a spike looks like

Loss falls smoothly, then jumps (often 2–10× on a log plot), gradient norm explodes, and the run either recovers within a few hundred steps or diverges. PaLM saw roughly **20 spikes** during the 540B run despite gradient clipping (arXiv:2204.02311). Llama 3 saw "few loss spikes" and needed no interventions (arXiv:2407.21783). DeepSeek-V3 reports no irrecoverable spikes and no rollbacks (arXiv:2412.19437). Kimi K2 reports **zero** loss spikes across 15.5T tokens with MuonClip (arXiv:2507.20534).

### 3.2 Causes

| Layer | Cause | Evidence / fix |
|---|---|---|
| Data | A batch with pathological content (very long doc, garbage Unicode, code with extreme nesting) → extreme gradient | Filter data; detect anomalous loss and skip the batch |
| Optimization | Learning rate too high, warmup too short → overshoot | Lower peak LR, longer warmup (arXiv:2309.14322) |
| Attention | QK logits grow without bound → softmax saturates → huge gradients | QK-norm (arXiv:2309.14322), QK-clip (arXiv:2507.20534), logit soft-cap |
| Output | Logits / log-partition grow | z-loss on the softmax normalizer (arXiv:2309.14322) |
| Optimizer | Adam second moment tiny or stale; Muon update scale too large | Epsilon, β2, update RMS scaling, weight decay (arXiv:2502.16982) |
| Precision | FP16 overflow, loss-scale collapse | BF16, FP32 master weights, FP8 block scaling (arXiv:2412.19437) |
| MoE | Router imbalance / expert collapse | Aux loss or bias-based balancing (arXiv:2412.19437) |
| Hardware | Bad GPU, NIC, memory error, silent data corruption | Health checks, deterministic replay, restart |

The mechanistic story, from the small-scale-proxy line of work: instabilities come from attention-logit and output-logit growth, and their severity depends on learning rate. QK-layernorm and z-loss make training stable across orders of magnitude of LR variation (arXiv:2309.14322). "Spike No More" ties spikes to sudden gradient-norm growth and analyses the spectral norms of sub-layer Jacobians (arXiv:2312.16903).

### 3.3 The mitigation toolbox

- **Gradient clipping**, global norm, threshold ~1.0. It preserves direction and caps magnitude; per-tensor clipping distorts the direction.
- **Skip the batch**: if the step's loss/grad-norm is anomalous, drop it and continue.
- **Rollback**: PaLM's protocol was to restart from a checkpoint roughly **100 steps before** the spike and skip roughly **200–500 batches** seen before and during it; the loss did not spike again at the same point (arXiv:2204.02311). This is crude but effective, and it needs bitwise reproducibility to be reliable.
- **Lower the LR / lengthen warmup**: the root fix when spikes recur.
- **Architectural guards**: QK-norm, z-loss, logit soft-cap, muP-style parameterization (arXiv:2203.03466), careful initialization.
- **Weight clipping**: QK-Clip rescales the query and key projection weights after each update when a head's max logit exceeds τ: `γ_h = min(1, τ / S_max^h)`, applied per head so only offending heads are touched (arXiv:2507.20534).
- **Checkpoint averaging**: average the last few checkpoints to smooth a bad update.

### 3.4 The recovery playbook

1. Detect: alert on loss/grad-norm z-score, not on a single step.
2. Freeze: stop the job at the next checkpoint boundary; keep the failing batch.
3. Diagnose: per-layer grad norms, max attention logits, activation RMS, logit norm, loss-scale history, hardware health.
4. Rewind: restore ~100 steps back, skip the offending data window.
5. Fix the source: LR, warmup, clipping, data filter, QK guard, precision.
6. Verify: the next few hundred steps must stay below the pre-spike trend; otherwise treat it as a systematic issue, not a bad batch.

### 3.5 Hangs, corruption and other failures

- **Hung collectives**: one rank stops, everyone waits. NCCL watchdog + flight recorder, then kill/restart.
- **Silent data corruption**: the loss drifts with no exception. Detect by comparing against a deterministic replay, checksumming checkpoints, and running hardware diagnostics; PaLM's bitwise-deterministic framework is the gold standard for replay (arXiv:2204.02311).
- **Throughput collapse**: stragglers, thermal throttling, a degraded NIC, or pipeline bubbles; measure step time per rank, not the average.
- **OOM after a config change**: activation memory grows with sequence length; recomputation and sequence parallelism are the levers.

## Recall

1. Why does tensor parallelism stay inside a node while data parallelism spans the cluster?
2. How many bytes per parameter does mixed-precision Adam need, and which ZeRO stage shards which?
3. What is the difference between a loss spike and a divergence, and what is the standard recovery protocol?
4. What does MFU measure, and why can two MFU numbers not be compared across hardware?
5. What problem does QK-Clip solve that gradient clipping does not?

## Sources

- Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism — arXiv:1909.08053
- ZeRO: Memory Optimizations Toward Training Trillion Parameter Models — arXiv:1910.02054
- Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM — arXiv:2104.04473
- Reducing Activation Recomputation in Large Transformer Models (sequence parallelism) — arXiv:2205.05198
- GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism — arXiv:1811.06965
- Ring Attention with Blockwise Transformers for Near-Infinite Context — arXiv:2310.01889
- PaLM: Scaling Language Modeling with Pathways — arXiv:2204.02311
- The Llama 3 Herd of Models — arXiv:2407.21783
- DeepSeek-V3 Technical Report — arXiv:2412.19437
- Kimi K2: Open Agentic Intelligence (MuonClip) — arXiv:2507.20534
- MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs — arXiv:2402.15627
- Muon is Scalable for LLM Training (Moonlight) — arXiv:2502.16982
- MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies (WSD) — arXiv:2404.06395
- Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (muP) — arXiv:2203.03466
- Small-scale proxies for large-scale Transformer training instabilities — arXiv:2309.14322
- Spike No More: Stabilizing the Pre-training of Large Language Models — arXiv:2312.16903
- TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings — arXiv:2304.01433
- NVIDIA H100 Tensor Core GPU product specifications, https://www.nvidia.com/en-us/data-center/h100/ (80 GB HBM3, 3.35 TB/s, NVLink 900 GB/s, NDR InfiniBand)
