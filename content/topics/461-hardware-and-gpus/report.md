# 461 — Hardware and GPUs

**Part:** 12 MLOps
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

↪ *prereq: [07 Deep Learning › distributed training](../notes/pytorch-training.html)*

## What we are looking at

Hardware is where the model physically lives. Three numbers decide everything: how much memory it needs (VRAM), how fast the math unit can work (compute), and how fast data can reach that unit (bandwidth). This note builds the three-limit picture, walks the GPU ladder from T4 to B200, does the VRAM arithmetic you will repeat for every model, and then explains when one GPU stops being enough and how data, tensor and pipeline parallelism split the work.

---

## Deep reads

### Source 1: NVIDIA A100 Tensor Core GPU
**URL:** https://www.nvidia.com/en-us/data-center/a100/

- 80 GB HBM2e, 2,039 GB/s on the SXM module (1,935 GB/s on PCIe).
- 312 BF16 TFLOPS dense (624 with sparsity); 400 W; PCIe Gen4 and NVLink 600 GB/s.
- Up to seven MIG instances: one GPU can be sliced into seven smaller ones.
- [checked]

### Source 2: NVIDIA H100 Tensor Core GPU
**URL:** https://www.nvidia.com/en-us/data-center/h100/

- 80 GB HBM3 at 3.35 TB/s; 989.5 BF16 TFLOPS dense (1,979 with sparsity); 700 W.
- NVLink 900 GB/s per GPU; PCIe Gen5 x16 (128 GB/s bidirectional).
- The H100 NVL variant has 94 GB and 3.9 TB/s.
- [checked]

### Source 3: NVIDIA H200
**URL:** https://www.nvidia.com/en-us/data-center/h200/

- 141 GB HBM3e at 4.8 TB/s: 1.4× the H100 bandwidth and nearly 2× the capacity.
- Same H100-class compute; the upgrade is memory, which is what LLM inference is short of.
- [checked]

### Source 4: NVIDIA B200 and DGX B200
**URL:** https://www.nvidia.com/en-us/data-center/dgx-b200/ · https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/

- B200: 180 GB HBM3e per GPU, 8 TB/s.
- DGX B200: 1,440 GB total HBM, 64 TB/s, 14.4 TB/s NVSwitch, FP16/BF16 32 PFLOPS for 8 GPUs (≈2 PFLOPS dense per GPU), ~14.3 kW.
- Blackwell NVLink: 1.8 TB/s per GPU, 130 TB/s aggregate in a 72-GPU NVLink domain.
- [checked]

### Source 5: NVIDIA T4, L4 and A10G
**URL:** https://www.nvidia.com/en-us/data-center/tesla-t4/ · https://www.nvidia.com/en-us/data-center/l4/ · https://aws.amazon.com/ec2/instance-types/g5/

- T4 (2018): 16 GB GDDR6, 320 GB/s, 65 FP16 TFLOPS, 130 INT8 TOPS, 70 W, PCIe Gen3.
- L4 (2023): 24 GB GDDR6, 300 GB/s, 121 FP16 TFLOPS dense (242 sparse), 72 W, PCIe Gen4.
- A10G (2021): 24 GB GDDR6, 600 GB/s, ~125 FP16 TFLOPS, 150 W.
- [checked]

### Source 6: AMD Instinct MI300X
**URL:** https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html

- 192 GB HBM3 at 5.3 TB/s; 1,307 FP16 TFLOPS dense.
- The most memory on any single accelerator in this list.
- [checked]

### Source 7: Google TPU v5e and v5p
**URL:** https://cloud.google.com/tpu/docs/v5e · https://cloud.google.com/tpu/docs/v5p

- v5e: 16 GiB HBM, 819 GB/s, 197 BF16 TFLOPs per chip.
- v5p: 95 GiB HBM, 2,765 GB/s, 459 BF16 TFLOPs per chip.
- [checked]

### Source 8: AWS Trainium2
**URL:** https://aws.amazon.com/machine-learning/trainium/

- Trainium2: 96 GB HBM, 2.9 TB/s, 667 FP16 TFLOPs.
- [checked]

### Source 9: EleutherAI — Transformer Math 101
**URL:** https://blog.eleuther.ai/transformer-math/

- Training compute: `C ≈ 6PD` (P parameters, D tokens): 2 for the forward pass, 4 for the backward pass.
- Mixed-precision Adam: optimizer states 12 bytes/param (4 FP32 master weights + 4 momentum + 4 variance), plus 2 bytes of weights and 2 of gradients = **16 bytes/param**.
- Activation memory: `sbhL(10 + 24/t + 5·a·s/(h·t))` bytes (s sequence, b batch, h hidden, L layers, a heads, t tensor-parallel size).
- Chinchilla: compute-optimal models use about `D ≈ 20P` tokens.
- [checked]

### Source 10: ZeRO — Memory Optimizations Toward Training Trillion Parameter Models
**URL:** https://arxiv.org/abs/1910.02054

- Model states = optimizer states (K = 12 for Adam) + gradients (2) + parameters (2) = 16 bytes/param in mixed precision.
- Stage 1 (partition optimizer states) → 4× memory reduction; stage 2 (+ gradients) → 8×; stage 3 (+ parameters) → N× on N data-parallel GPUs.
- Activations are the other big consumer, and they scale with batch × sequence.
- [checked]

### Source 11: Megatron-LM — Training Multi-Billion Parameter Models Using Model Parallelism
**URL:** https://arxiv.org/abs/1909.08053

- Tensor parallelism splits a transformer layer: attention and MLP matmuls are cut column-wise then row-wise, so only a small all-reduce is needed at the seams.
- One forward pass costs 2 all-reduces per layer, and the backward pass 2 more.
- 8-way model parallelism reached 76% scaling efficiency on 512 GPUs.
- [checked]

### Source 12: GPipe — Efficient Training of Giant Neural Networks using Pipeline Parallelism
**URL:** https://arxiv.org/abs/1811.06965

- Pipeline parallelism splits the model by layers into stages and streams microbatches through them.
- The idle "bubble" fraction is `(K−1)/(M+K−1)` for K stages and M microbatches, negligible when `M ≥ 4K`.
- Gradient accumulation over microbatches keeps the math identical to one big batch.
- [checked]

### Source 13: Efficient Large-Scale Language Model Training on GPU Clusters (3D parallelism)
**URL:** https://arxiv.org/abs/2104.04473

- Combines tensor, pipeline and data parallelism; an interleaved pipeline schedule adds ~10% throughput.
- Reached 52% of peak device throughput on 1,024 GPUs (Megatron-LM reported 76% efficiency at smaller scale).
- [checked]

### Source 14: Mixed Precision Training
**URL:** https://arxiv.org/abs/1710.03740

- Keep FP16 copies for the math, an FP32 master copy of weights, and scale the loss to keep small gradients out of the underflow region.
- [checked]

### Source 15: Training Deep Nets with Sublinear Memory Cost
**URL:** https://arxiv.org/abs/1604.06174

- Activation checkpointing: store only a few activations, recompute the rest during the backward pass.
- With √n checkpoints the memory is O(√n) for one extra forward pass.
- [checked]

### Source 16: kipp.ly — Transformer Inference Arithmetic
**URL:** https://kipp.ly/transformer-inference-arithmetic/

- Decode is memory-bandwidth-bound: every generated token reads every weight once.
- KV cache per token = `2 · 2 · layers · heads · head_dim` bytes in FP16 (K and V, 2 bytes each).
- Batching raises arithmetic intensity: the same weights serve more tokens.
- [checked]

### Source 17: Baidu AllReduce (Andrew Gibiansky)
**URL:** https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/

- Ring all-reduce = scatter-reduce then all-gather.
- Bandwidth-optimal: each GPU sends and receives about `2(N−1)/N × gradient size`, independent of N.
- [checked]

### Source 18: PyTorch FSDP
**URL:** https://docs.pytorch.org/docs/stable/fsdp.html

- Fully Sharded Data Parallel shards parameters, gradients and optimizer states across data-parallel workers (the ZeRO-3 idea inside PyTorch).
- [checked]

### Source 19: vLLM / PagedAttention
**URL:** https://arxiv.org/abs/2309.06180

- Serving memory is dominated by the KV cache, and naive allocation wastes it on fragmentation.
- PagedAttention stores KV in fixed blocks, like virtual memory pages.
- [checked]

---

## 1. Why hardware matters at all

Every model is a program over numbers, and the hardware decides three things before any accuracy argument matters:

- **Whether it runs at all.** A model that does not fit in memory does not run, no matter how good the code is.
- **How fast it runs.** The same 7B model generates tokens at roughly 145 tok/s on an A100, 239 on an H100 and 72 on an RTX 4090 (bandwidth ÷ 14 GB of weights). A 10× slower GPU turns a three-day run into a month.
- **What it costs.** Power runs from 70 W (T4) to 700 W (H100) to ~1 kW (B200); a DGX B200 draws ~14.3 kW.

Hardware also shapes software. FlashAttention exists because HBM is slow, paged KV cache exists because serving is memory-bound, and FSDP exists because a 7B training step wants ~143 GB. Knowing the numbers lets you predict all of this before renting anything.

## 2. The GPU as a kitchen: VRAM, compute, bandwidth

A GPU is a kitchen with three limits:

| Kitchen | GPU | Unit | What it decides |
|---|---|---|---|
| counter space | VRAM | GB | what fits: weights, KV cache, activations |
| cooks chopping | compute | FLOP/s | how much math per second |
| pantry door | bandwidth | GB/s | how fast data reaches the cooks |

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three kitchen limits mapped to GPU limits: counter space is VRAM, cooks are compute, the pantry door is bandwidth. A step takes as long as the slowest of the three.">
<text class="h" x="20" y="24">The GPU is a kitchen: three limits</text>
<rect class="bx" x="20" y="40" width="140" height="40" rx="5"/>
<text x="90" y="65" text-anchor="middle">Counter space</text>
<path class="ln" d="M90,80 V100"/>
<rect class="bxa" x="20" y="100" width="140" height="44" rx="5"/>
<text class="h" x="90" y="120" text-anchor="middle">VRAM</text>
<text class="s" x="90" y="136" text-anchor="middle">gigabytes</text>
<text class="s m" x="90" y="162" text-anchor="middle">weights + KV cache</text>
<text class="s m" x="90" y="178" text-anchor="middle">+ activations</text>
<rect class="bx" x="170" y="40" width="140" height="40" rx="5"/>
<text x="240" y="65" text-anchor="middle">Cooks</text>
<path class="ln" d="M240,80 V100"/>
<rect class="bxa" x="170" y="100" width="140" height="44" rx="5"/>
<text class="h" x="240" y="120" text-anchor="middle">Compute</text>
<text class="s" x="240" y="136" text-anchor="middle">FLOP/s</text>
<text class="s m" x="240" y="162" text-anchor="middle">the math done</text>
<text class="s m" x="240" y="178" text-anchor="middle">per second</text>
<rect class="bx" x="320" y="40" width="140" height="40" rx="5"/>
<text x="390" y="65" text-anchor="middle">Pantry door</text>
<path class="ln" d="M390,80 V100"/>
<rect class="bxa" x="320" y="100" width="140" height="44" rx="5"/>
<text class="h" x="390" y="120" text-anchor="middle">Bandwidth</text>
<text class="s" x="390" y="136" text-anchor="middle">gigabytes/s</text>
<text class="s m" x="390" y="162" text-anchor="middle">how fast data</text>
<text class="s m" x="390" y="178" text-anchor="middle">reaches the cooks</text>
<rect class="bxw" x="20" y="204" width="440" height="30" rx="5"/>
<text class="s" x="240" y="223" text-anchor="middle">A step takes as long as the slowest limit.</text>
</svg>
<figcaption>Capacity, math speed and data speed are separate limits. Optimizing the wrong one buys nothing.</figcaption>
</figure>

The tool that tells them apart is the **roofline**. For a piece of work with `F` FLOPs and `B` bytes moved, the arithmetic intensity is `F/B` FLOPs per byte. The fastest you can go is

```
attainable FLOP/s = min(peak FLOP/s, bandwidth × intensity)
```

The two lines cross at the **ridge**, `intensity* = peak ÷ bandwidth`:

- A100: 312e12 ÷ 2.039e12 ≈ **153 FLOP/byte**
- H100: 989.5e12 ÷ 3.35e12 ≈ **295 FLOP/byte**

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Roofline sketch: attainable FLOP/s rises with arithmetic intensity until the ridge at peak divided by bandwidth (about 153 on A100, 295 on H100), then stays flat. Single-token decode sits far left, prefill and big matmuls sit on the flat roof.">
<path class="ln" d="M60,240 H440"/>
<path class="ln" d="M60,240 V40"/>
<path class="la" d="M60,240 L240,80 H440"/>
<path class="ln dash" d="M240,80 V240"/>
<text class="s m" x="240" y="258" text-anchor="middle">arithmetic intensity = FLOPs ÷ bytes →</text>
<text class="s m" x="46" y="140" text-anchor="middle" transform="rotate(-90 46 140)">attainable FLOP/s</text>
<text class="s ac" x="250" y="180">ridge = peak ÷ bandwidth</text>
<text class="s ac" x="250" y="196">A100 ≈ 153 · H100 ≈ 295</text>
<circle class="fw" cx="88" cy="215" r="5"/>
<text class="s wa" x="100" y="209">decode, batch 1</text>
<text class="s wa" x="100" y="225">intensity ≈ 2</text>
<circle class="fw" cx="184" cy="130" r="5"/>
<text class="s wa" x="196" y="129">decode, batch 64</text>
<circle class="fo" cx="360" cy="80" r="5"/>
<text class="s ok" x="360" y="62" text-anchor="middle">prefill, matmul</text>
<text class="s m" x="120" y="236" text-anchor="middle">memory-bound</text>
<text class="s m" x="340" y="236" text-anchor="middle">compute-bound</text>
</svg>
<figcaption>Left of the ridge you wait on memory; right of it the math units are the limit. The ridge is a property of the GPU, the dot is a property of the workload.</figcaption>
</figure>

Where real workloads land:

- **Decode, one sequence.** Each generated token reads every weight once and does ~2 FLOPs per weight: intensity ≈ 2, far left of the ridge. You use ~2/295 ≈ 0.7% of an H100's math. That is the ~145 tok/s / ~239 tok/s ceiling above.
- **Decode, batch B.** The same weight serves B tokens, so intensity ≈ 2B. You reach the A100 ridge at B ≈ 77 and the H100 ridge at B ≈ 148. Bigger batches are free speed until the KV cache fills VRAM.
- **Prefill or a big matmul.** With T tokens and hidden size d: 2Td² FLOPs over ~2d² weights + 2Td activations, intensity ≈ T. At T = 2048 you are far right of any ridge: compute-bound.

Underneath all of this sits the memory hierarchy: registers (≈1 cycle), shared memory (10–20 cycles), HBM (400–800 cycles). Thousands of threads exist to hide that latency; occupancy is how many are resident. When people say a kernel is "memory-bound", they mean the answer is already in the roofline: more FLOPs will not help, fewer bytes will.

## 3. The GPU landscape: T4 through H100 and beyond

| GPU (year) | Memory | Bandwidth | FP16/BF16 dense | Power |
|---|---|---|---|---|
| T4 (2018) | 16 GB GDDR6 | 320 GB/s | 65 TFLOPS | 70 W |
| A100 80GB (2020) | 80 GB HBM2e | 2.0 TB/s | 312 TFLOPS | 400 W |
| A10G (2021) | 24 GB GDDR6 | 600 GB/s | ~125 TFLOPS | 150 W |
| H100 SXM (2022) | 80 GB HBM3 | 3.35 TB/s | 989 TFLOPS | 700 W |
| RTX 4090 (2022) | 24 GB GDDR6X | 1.0 TB/s | 330 TFLOPS | 450 W |
| L4 (2023) | 24 GB GDDR6 | 300 GB/s | 121 TFLOPS | 72 W |
| MI300X (2023) | 192 GB HBM3 | 5.3 TB/s | 1,307 TFLOPS | 750 W |
| H200 (2024) | 141 GB HBM3e | 4.8 TB/s | ~989 TFLOPS | 700 W |
| B200 (2024) | 180 GB HBM3e | 8 TB/s | ~2 PFLOPS | ~1 kW |
| TPU v5p | 95 GiB HBM | 2.8 TB/s | 459 TFLOPs | — |
| Trainium2 | 96 GB HBM | 2.9 TB/s | 667 TFLOPS | — |

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Per-GPU memory and bandwidth from T4 to B200. Memory grows from 16 to 180 GB and bandwidth from 320 GB/s to 8 TB/s. The A100 is where HBM bandwidth jumps past 2 TB/s.">
<text class="h" x="20" y="20">The ladder, memory and bandwidth per GPU</text>
<rect class="fa" x="96" y="28" width="12" height="10"/>
<text class="s m" x="112" y="37">memory (GB)</text>
<rect class="fo" x="210" y="28" width="12" height="10"/>
<text class="s m" x="226" y="37">bandwidth (GB/s)</text>
<text class="s" x="20" y="75">T4 (2018)</text>
<rect class="fa" x="96" y="52" width="21" height="10"/>
<text class="s m" x="121" y="61">16 GB</text>
<rect class="fo" x="96" y="66" width="9" height="10"/>
<text class="s m" x="109" y="75">320 GB/s</text>
<text class="s" x="20" y="111">L4 (2023)</text>
<rect class="fa" x="96" y="88" width="31" height="10"/>
<text class="s m" x="131" y="97">24 GB</text>
<rect class="fo" x="96" y="102" width="8.4" height="10"/>
<text class="s m" x="108.4" y="111">300 GB/s</text>
<text class="s" x="20" y="147">A10G (2021)</text>
<rect class="fa" x="96" y="124" width="31" height="10"/>
<text class="s m" x="131" y="133">24 GB</text>
<rect class="fo" x="96" y="138" width="16.8" height="10"/>
<text class="s m" x="116.8" y="147">600 GB/s</text>
<text class="s" x="20" y="183">A100 (2020)</text>
<rect class="fa" x="96" y="160" width="104" height="10"/>
<text class="s m" x="204" y="169">80 GB</text>
<rect class="fo" x="96" y="174" width="57.1" height="10"/>
<text class="s m" x="157.1" y="183">2,039 GB/s</text>
<text class="s" x="20" y="219">H100 (2022)</text>
<rect class="fa" x="96" y="196" width="104" height="10"/>
<text class="s m" x="204" y="205">80 GB</text>
<rect class="fo" x="96" y="210" width="93.8" height="10"/>
<text class="s m" x="193.8" y="219">3,350 GB/s</text>
<text class="s" x="20" y="255">H200 (2024)</text>
<rect class="fa" x="96" y="232" width="183.3" height="10"/>
<text class="s m" x="283.3" y="241">141 GB</text>
<rect class="fo" x="96" y="246" width="134.4" height="10"/>
<text class="s m" x="234.4" y="255">4,800 GB/s</text>
<text class="s" x="20" y="291">B200 (2024)</text>
<rect class="fa" x="96" y="268" width="234" height="10"/>
<text class="s m" x="334" y="277">180 GB</text>
<rect class="fo" x="96" y="282" width="224" height="10"/>
<text class="s m" x="324" y="291">8,000 GB/s</text>
<text class="s m" x="20" y="326">GDDR6 on the small cards; HBM from the A100 on.</text>
</svg>
<figcaption>Memory grew 11× from T4 to B200, bandwidth 25×. The A100 is the jump to HBM; the H200 and B200 are the jump in capacity.</figcaption>
</figure>

How to read the ladder:

- **Two families.** Data-center cards use HBM (wide, expensive, 2–8 TB/s); consumer and edge cards use GDDR (cheaper, 0.3–1 TB/s, capped around 24 GB for years). HBM is why a server GPU costs what it does.
- **T4 → L4 is a compute upgrade, not a bandwidth one.** Both sit near 300 GB/s and 70 W; L4 almost doubles FP16. For memory-bound decode, L4 is barely faster than T4.
- **A100 is the bandwidth jump.** 2 TB/s, 6× the T4, with 80 GB.
- **H100 is the compute jump.** 989 TFLOPS dense, 3× the A100, with only 1.6× the bandwidth. The ridge moved right, which is why H100 needs bigger batches to stay busy.
- **H200 and B200 are the capacity jump.** 141 and 180 GB, 4.8 and 8 TB/s. the weights of a 70B FP16 model (140 GB) finally fit on one GPU.
- **The others.** MI300X has the most memory (192 GB); TPU v5e has very little (16 GiB), so it relies on scale-out; Trainium2 sits near 96 GB.

For LLM work the priority is **capacity, then bandwidth, then compute**: a model that doesn't fit can't run, token speed follows bandwidth, and compute shapes prefill, training and batch throughput.

## 4. The VRAM calculation you'll do a hundred times

```
memory = weights + KV cache + activations + overhead

weights      = params × bytes_per_param      FP16/BF16 2, FP32 4, INT8 1, INT4 0.5
KV cache     = 2 × 2 bytes × layers × heads × head_dim × tokens × batch
activations  ≈ batch × seq × hidden × layers × bytes × factor
```

Worked example: Llama-7B (32 layers, 32 heads, head_dim 128, hidden 4096).

- Weights, FP16: `7e9 × 2 = 14 GB` (INT8: 7 GB, INT4: 3.5 GB).
- KV per token: `2 × 2 × 32 × 32 × 128 = 524,288 B = 512 KiB`.
- One 4,096-token sequence: `512 KiB × 4096 = 2 GiB ≈ 2.1 GB`.
- 16 sequences at 4k: 34.4 GB of KV. Total: 14 + 34.4 = 48.4 GB.

For training, the model states alone are `16 bytes/param` with mixed-precision Adam (2 weights + 2 gradients + 4 master + 4 momentum + 4 variance): **112 GB for 7B**. Activations at seq 2048, batch 1, 32 layers add ~30.6 GB from the EleutherAI formula, for ~143 GB total.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Stacked memory bars. Inference for a 7B FP16 model: weights 14 GB plus KV cache 2.1 GB for one 4k sequence, 48.4 GB for 16 sequences. Training: 112 GB of weights, gradients and optimizer states plus 30.6 GB of activations, 143 GB total; sharded 8 ways with FSDP it is about 45 GB per GPU.">
<text class="h" x="20" y="22">Inference: 7B FP16, 4k context</text>
<text class="s" x="20" y="46">batch 1</text>
<rect class="fa" x="20" y="52" width="84" height="20"/>
<rect class="fo" x="104" y="52" width="12.9" height="20"/>
<text class="s" x="123" y="66">16.1 GB</text>
<text class="s" x="20" y="92">batch 16</text>
<rect class="fa" x="20" y="98" width="84" height="20"/>
<rect class="fo" x="104" y="98" width="206.2" height="20"/>
<text class="s" x="316" y="112">48.4 GB</text>
<text class="s m" x="20" y="140">one 4k sequence fits 24 GB; 16 need the next size up, 80 GB.</text>
<text class="h" x="20" y="176">Training: 7B, mixed-precision Adam</text>
<text class="s" x="20" y="200">1 GPU</text>
<rect class="fw" x="20" y="206" width="224" height="20"/>
<rect class="fm" x="244" y="206" width="61.2" height="20"/>
<text class="s" x="311" y="220">143 GB</text>
<text class="s" x="20" y="246">8 GPUs, FSDP</text>
<rect class="fw" x="20" y="252" width="28" height="20"/>
<rect class="fm" x="48" y="252" width="61.2" height="20"/>
<text class="s" x="115" y="266">45 GB per GPU</text>
<text class="s m" x="20" y="292">FSDP shards the 112 GB of states; activations stay per GPU.</text>
<rect class="fa" x="20" y="304" width="12" height="10"/>
<text class="s m" x="36" y="313">weights</text>
<rect class="fo" x="110" y="304" width="12" height="10"/>
<text class="s m" x="126" y="313">KV cache</text>
<rect class="fw" x="210" y="304" width="12" height="10"/>
<text class="s m" x="226" y="313">states (16 B/param)</text>
</svg>
<figcaption>Inference is weights plus a KV cache that grows with batch; training is four times bigger again, and sharding is what brings it back onto one GPU.</figcaption>
</figure>

The gotchas you will hit every time:

- **GB vs GiB.** Vendors say GB (10⁹); `nvidia-smi` says MiB (2²⁰). 14 GB of weights = 13.0 GiB, and a "24 GB" card is really 24 GiB = 25.8 GB. Budget in one unit and convert once.
- **Overhead is real.** The CUDA context plus libraries take ~1–2 GB before your tensors.
- **Fragmentation.** The caching allocator keeps peak memory; reserved can exceed allocated. Long-context workloads fragment badly, which is why paged KV caches exist.
- **KV is the quiet hog.** It grows with batch × context; at 128k context one 7B sequence needs 64 GiB of KV.
- **Activations scale with batch × sequence**, so long context and training blow up faster than weights do.
- **Inference and training differ ~10×.** 14 GB to serve, 112 GB to train, same model.

## 5. When one GPU isn't enough: scaling up and scaling out

You need more than one GPU when:

- the model or its states **don't fit** (OOM),
- the step takes **days**,
- the batch that fits is too small to train stably or serve at rate,
- the context is too long for the KV cache.

**Scale up (vertical):** a bigger GPU or a bigger node. More memory (80 → 141 → 180 GB), more bandwidth, NVLink between 8 GPUs. The limit is the chip: no single GPU has more than 192 GB today, and power and price grow faster than memory.

**Scale out (horizontal):** more nodes over InfiniBand or Ethernet. The limit is the network, which is 10–20× slower than NVLink, and the parallel strategy you pick follows from that gap.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Bandwidth bars in one direction: NVLink on H100 450 GB/s, PCIe Gen5 x16 64 GB/s, InfiniBand NDR 50 GB/s, 100 gigabit Ethernet 12.5 GB/s. NVLink is about 7 times PCIe and 9 times InfiniBand.">
<text class="h" x="20" y="24">Moving bytes: one direction, GB/s</text>
<text class="s" x="20" y="44">NVLink, GPU to GPU (H100)</text>
<rect class="bxo" x="20" y="50" width="280" height="18"/>
<text class="s" x="306" y="64">450 (900 bidirectional)</text>
<text class="s" x="20" y="80">PCIe Gen5 x16, GPU to host</text>
<rect class="bxa" x="20" y="86" width="39.8" height="18"/>
<text class="s" x="66" y="100">64 (128 bidirectional)</text>
<text class="s" x="20" y="116">InfiniBand NDR, node to node</text>
<rect class="bxw" x="20" y="122" width="31.1" height="18"/>
<text class="s" x="57" y="136">50 (400 Gb/s)</text>
<text class="s" x="20" y="152">100 Gb Ethernet</text>
<rect class="bx" x="20" y="158" width="7.8" height="18"/>
<text class="s" x="34" y="172">12.5 GB/s</text>
</svg>
<figcaption>Per GPU, one direction. NVLink is ~7× PCIe and ~9× InfiniBand, so anything that must talk every layer stays inside a node.</figcaption>
</figure>

The numbers: NVLink 900 GB/s bidirectional per H100 (450 each way), PCIe Gen5 x16 128 GB/s bidirectional, InfiniBand NDR 400 Gb/s (50 GB/s each way), 100 Gb Ethernet 12.5 GB/s. A node is 8 GPUs on NVSwitch; Blackwell extends that domain to 72 GPUs at 130 TB/s aggregate.

This hierarchy is why the answer to "how do I use more GPUs" is not one strategy but a nesting of them.

## 6. Multi-GPU strategies: data, tensor and pipeline parallelism

There are three ways to split one training job, plus sharding:

- **Data parallel (DP).** Every GPU holds a full model copy and gets a slice of the batch. After the backward pass, gradients are all-reduced so all copies stay identical. Memory per GPU is unchanged; speed grows until communication or batch size becomes the limit. Ring all-reduce is bandwidth-optimal: each GPU moves about `2(N−1)/N ×` the gradient per step.
- **Tensor parallel (TP).** Each layer's matmuls are cut across GPUs (column-wise then row-wise). It needs 2 all-reduces per layer forward and 2 backward, so it only pays off on NVLink: keep TP inside a node (2–8 GPUs). It is the only way to fit one layer that is too big for one GPU.
- **Pipeline parallel (PP).** Layers are split into stages on different GPUs and microbatches stream through. Communication is only the activations at stage boundaries (point-to-point), so it crosses nodes well. The cost is the bubble `(K−1)/(M+K−1)`, negligible at `M ≥ 4K` microbatches.
- **Sharding (ZeRO/FSDP).** Keep DP semantics but split optimizer states (stage 1), gradients (stage 2) and parameters (stage 3) across GPUs, gathering them just in time. Memory drops by up to N×, at the cost of more communication.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Three parallelism panels. Data parallel: four copies of the whole model, each with a slice of the batch, all-reducing gradients. Tensor parallel: four shards of one layer, all-reducing activations. Pipeline parallel: layers 0 to 31 split into four stages, microbatches flowing between them.">
<text class="h" x="20" y="20">Data parallel: same model, split batch</text>
<rect class="bx" x="20" y="30" width="100" height="38" rx="4"/>
<text class="s" x="70" y="46" text-anchor="middle">model copy</text>
<text class="s m" x="70" y="60" text-anchor="middle">batch 8</text>
<rect class="bx" x="128" y="30" width="100" height="38" rx="4"/>
<text class="s" x="178" y="46" text-anchor="middle">model copy</text>
<text class="s m" x="178" y="60" text-anchor="middle">batch 8</text>
<rect class="bx" x="236" y="30" width="100" height="38" rx="4"/>
<text class="s" x="286" y="46" text-anchor="middle">model copy</text>
<text class="s m" x="286" y="60" text-anchor="middle">batch 8</text>
<rect class="bx" x="344" y="30" width="100" height="38" rx="4"/>
<text class="s" x="394" y="46" text-anchor="middle">model copy</text>
<text class="s m" x="394" y="60" text-anchor="middle">batch 8</text>
<path class="la" d="M20,84 H444"/>
<text class="s ac" x="232" y="100" text-anchor="middle">all-reduce gradients every step</text>
<text class="h" x="20" y="130">Tensor parallel: one layer, split matmul</text>
<rect class="bxa" x="20" y="140" width="100" height="38" rx="4"/>
<text class="s" x="70" y="156" text-anchor="middle">shard 0</text>
<text class="s m" x="70" y="170" text-anchor="middle">1/4 of it</text>
<rect class="bxa" x="128" y="140" width="100" height="38" rx="4"/>
<text class="s" x="178" y="156" text-anchor="middle">shard 1</text>
<text class="s m" x="178" y="170" text-anchor="middle">1/4 of it</text>
<rect class="bxa" x="236" y="140" width="100" height="38" rx="4"/>
<text class="s" x="286" y="156" text-anchor="middle">shard 2</text>
<text class="s m" x="286" y="170" text-anchor="middle">1/4 of it</text>
<rect class="bxa" x="344" y="140" width="100" height="38" rx="4"/>
<text class="s" x="394" y="156" text-anchor="middle">shard 3</text>
<text class="s m" x="394" y="170" text-anchor="middle">1/4 of it</text>
<path class="lo" d="M20,194 H444"/>
<text class="s ok" x="232" y="210" text-anchor="middle">all-reduce activations after every layer</text>
<text class="h" x="20" y="240">Pipeline parallel: layers into stages</text>
<rect class="bx" x="20" y="250" width="100" height="38" rx="4"/>
<text class="s" x="70" y="274" text-anchor="middle">layers 0-7</text>
<rect class="bx" x="128" y="250" width="100" height="38" rx="4"/>
<text class="s" x="178" y="274" text-anchor="middle">layers 8-15</text>
<rect class="bx" x="236" y="250" width="100" height="38" rx="4"/>
<text class="s" x="286" y="274" text-anchor="middle">layers 16-23</text>
<rect class="bx" x="344" y="250" width="100" height="38" rx="4"/>
<text class="s" x="394" y="274" text-anchor="middle">layers 24-31</text>
<text class="s m" x="20" y="310">microbatches keep every stage busy; idle time is the bubble.</text>
<text class="s m" x="20" y="326">TP inside a node, PP across nodes, DP outermost.</text>
</svg>
<figcaption>Three splits, three communication patterns: gradients (DP), activations every layer (TP), stage boundaries (PP).</figcaption>
</figure>

Putting it together:

- **One GPU:** 7B inference fits on 24 GB; 7B training (~143 GB) does not fit on 80 GB without sharding.
- **One node, 8 GPUs:** DP for throughput; FSDP/ZeRO-3 when states are the problem; TP when a layer is too big.
- **Many nodes:** 3D parallelism (TP inside, PP and DP across). Megatron reached 76% efficiency at 512 GPUs; the 3D-parallelism work reached 52% of peak at 1,024.
- **Training a 7B on 128 A100s:** `C ≈ 6PD = 6 × 7e9 × 1.4e11 ≈ 5.9e21` FLOPs for a Chinchilla-sized run; at 40% of 312 TFLOPS that is ~545 GPU-days, about 4 days on 128 GPUs. The arithmetic, not the marketing, tells you what the run costs.

The practical recipe: start with DP. If you OOM, shard (FSDP). If the layer itself is too big, tensor-parallel within a node. If the model spans nodes, pipeline-parallel. Then measure throughput, not just "it runs".

---

## The numbers to remember

| Question | Formula | Example |
|---|---|---|
| Can I load it? | params × bytes/param | 7B FP16 = 14 GB |
| Will serving fit? | weights + KV + activations | 7B, 4k, batch 16 ≈ 48 GB |
| Will training fit? | 16 B/param + activations | 7B ≈ 143 GB |
| Am I compute-bound? | intensity vs peak ÷ bandwidth | ridge 153 (A100), 295 (H100) |
| How fast can decode go? | bandwidth ÷ weight bytes | 2,039 ÷ 14 ≈ 145 tok/s (A100) |
| How much does a run cost? | 6PD FLOPs ÷ (GPUs × achieved FLOP/s) | 7B, 140B tokens ≈ 5.9e21 FLOPs |

## Next targets

- 462: Containers (Docker): packaging the environment the GPU runs in.
- Long read in this section: Infrastructure & Cloud.
