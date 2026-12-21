# 206 — GPU & memory fundamentals

**Part:** Deep Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Primary papers and vendor docs → worked memory arithmetic → decision rules

## What we are looking at

A GPU is a throughput machine chained to a small, expensive memory system. Training a transformer is therefore a memory problem before it is a compute problem. The training ledger has four large lines — parameters, gradients, optimizer state, activations — and at 7B parameters with Adam in mixed precision the first three alone are **112 GB**. An 80 GB A100 is already too small before a single activation is saved. Every technique in this topic follows from that: measure the ledger, then trade compute for bytes (or bytes for compute) until the job fits and runs fast.

This deep dive covers the hardware hierarchy, the memory ledger, the 7B arithmetic, activation memory, attention's quadratic cost, the optimization menu, and why FlashAttention is a memory-hierarchy result rather than an approximation.

---

## 1. The GPU as a memory machine

### 1.1 Execution model

An NVIDIA GPU is an array of **streaming multiprocessors (SMs)**. The A100 has 108 SMs; each SM has warp schedulers, CUDA cores, tensor cores, a register file, and a shared-memory/L1 block. Threads execute in **warps of 32** under the SIMT model: one instruction drives 32 lanes. When a warp stalls on memory, the scheduler switches to another warp; that is how latency is hidden, and why **occupancy** (enough resident warps) matters more than clock speed.

Two consequences shape everything later:

- **Coalescing.** If the 32 lanes of a warp touch 32 consecutive 4-byte words, the memory system serves one 128-byte transaction. If they are scattered, it serves many. Layout (contiguous last dimension, channels-last, fused kernels) is a performance decision.
- **Latency hiding needs parallelism.** A dependent chain of small operations cannot fill the machine. Large matmuls can.

### 1.2 The hierarchy

The A100 numbers below are from NVIDIA's Ampere whitepaper and the FlashAttention paper's hardware table:

| Level | A100 capacity | Scope | Relative speed |
|---|---|---|---|
| Registers | 256 KB per SM | thread | fastest, ~1 cycle |
| Shared memory / L1 | 192 KB per SM | thread block | tens of cycles; ~19 TB/s aggregate |
| L2 | 40 MB | whole GPU | hundreds of cycles |
| HBM | 40 or 80 GB | whole GPU | hundreds of cycles; 1.5–2 TB/s |

The H100 moves the same hierarchy up a generation: 80 GB HBM at about 3 TB/s and 989 TFLOPS of dense BF16 tensor math (NVIDIA H100 product page; the FP32 rate is 67 TFLOPS). The ratio that matters is not any single number but **capacity versus bandwidth versus compute**.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="GPU memory hierarchy: registers 256 KB per SM, shared memory and L1 192 KB per SM, L2 40 MB, HBM 80 GB. Capacity grows downward while speed and bandwidth shrink.">
<text class="h" x="20" y="22">GPU memory hierarchy (A100)</text>
<path class="ln" d="M496,220 V60" marker-end="url(#p206r1)"/>
<defs><marker id="p206r1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="510" y="150" transform="rotate(-90 510 150)" text-anchor="middle">faster</text>
<text class="s" x="20" y="72">Registers</text>
<rect class="bx" x="130" y="50" width="60" height="30" rx="4"/>
<text class="s" x="138" y="70">256 KB/SM</text>
<text class="s" x="20" y="122">Shared / L1</text>
<rect class="bxa" x="130" y="100" width="110" height="30" rx="4"/>
<text class="s" x="138" y="120">192 KB/SM</text>
<text class="s m" x="250" y="120">~19 TB/s</text>
<text class="s" x="20" y="172">L2</text>
<rect class="bx" x="130" y="150" width="180" height="30" rx="4"/>
<text class="s" x="138" y="170">40 MB</text>
<text class="s m" x="320" y="170">shared by all SMs</text>
<text class="s" x="20" y="222">HBM</text>
<rect class="bxw" x="130" y="200" width="300" height="30" rx="4"/>
<text class="s" x="138" y="220">80 GB</text>
<text class="s m" x="330" y="220">~2 TB/s</text>
<text class="s m" x="20" y="262">HBM is orders of magnitude bigger than SRAM,</text>
<text class="s m" x="20" y="280">but an order of magnitude slower.</text>
</svg>
<figcaption>Capacity grows as you move away from the SM; speed and bandwidth shrink. Every optimization below is about keeping the hot data close.</figcaption>
</figure>

### 1.3 Arithmetic intensity and the roofline

An operation's **arithmetic intensity** is

```
I = FLOPs performed / bytes moved
```

and its runtime is bounded by the slower of the two resources:

```
T = max( FLOPs / peak_FLOPs , bytes / bandwidth )
```

The crossover is the machine's **ops:byte ratio**, `peak_FLOPs / bandwidth`, also called the ridge point of the roofline model:

- A100 BF16: 312 TFLOPS / 2 TB/s ≈ **156 FLOP/byte**
- A100 FP32: 19.5 TFLOPS / 2 TB/s ≈ **10 FLOP/byte**
- H100 BF16: 989 TFLOPS / 3 TB/s ≈ **330 FLOP/byte**

Anything with intensity above the ridge is **compute-bound**; below it is **memory-bound**. A large matmul is far above: a 4096×4096×4096 BF16 matmul does 1.37e11 FLOPs for 100 MB of traffic, about **1365 FLOP/byte**. An elementwise add is far below: 1 FLOP per element for 12 bytes of read/write traffic in FP32, about **0.08 FLOP/byte**. Softmax, layernorm, dropout, and the attention score write are all memory-bound; the big GEMMs are compute-bound. This is why "more FLOPs" can be faster (if it saves bytes) and why fusing kernels is a real optimization rather than cosmetics.

<figure class="dg">
<svg viewBox="0 0 520 320" role="img" aria-label="Roofline sketch on log-log axes. The sloped memory-bound region meets the flat compute-bound ceiling at an intensity of about 156 FLOP per byte for A100 BF16. An elementwise add sits far left, a large matmul far right.">
<text class="h" x="20" y="22">Roofline: the slower resource sets the time</text>
<path class="ln" d="M60,260 H480"/>
<path class="ln" d="M60,260 V40"/>
<text class="s m" x="270" y="288" text-anchor="middle">arithmetic intensity (FLOP/byte, log)</text>
<text class="s m" x="18" y="150" transform="rotate(-90 18 150)" text-anchor="middle">performance (log)</text>
<text class="s m" x="60" y="276" text-anchor="middle">0.1</text>
<text class="s m" x="144" y="276" text-anchor="middle">1</text>
<text class="s m" x="228" y="276" text-anchor="middle">10</text>
<text class="s m" x="312" y="276" text-anchor="middle">100</text>
<text class="s m" x="396" y="276" text-anchor="middle">1k</text>
<text class="s m" x="480" y="276" text-anchor="middle">10k</text>
<path class="la" d="M60,238 L328,80 H480"/>
<line class="gr dash" x1="328" y1="80" x2="328" y2="260"/>
<text class="s ac" x="328" y="72" text-anchor="middle">ridge ≈ 156</text>
<text class="s" x="180" y="200">memory-bound</text>
<text class="s m" x="180" y="218">T = bytes / bandwidth</text>
<text class="s" x="390" y="112" text-anchor="middle">compute-bound</text>
<text class="s m" x="390" y="130" text-anchor="middle">T = FLOPs / peak</text>
<circle class="fw" cx="60" cy="238" r="5"/>
<text class="s wa" x="72" y="252">elementwise add</text>
<circle class="fo" cx="407" cy="80" r="5"/>
<text class="s ok" x="407" y="56" text-anchor="middle">4096³ matmul</text>
<text class="s m" x="20" y="308">A100 BF16: 312 TFLOPS ÷ 2 TB/s ≈ 156 FLOP/byte</text>
</svg>
<figcaption>Left of the ridge you are paying for bytes; right of it you are paying for math. Most non-GEMM transformer operations live on the left.</figcaption>
</figure>

---

## 2. The VRAM problem: where all your memory goes

### 2.1 The buckets

At any moment during training, GPU memory holds:

1. **Parameters** — the weights themselves.
2. **Gradients** — one per parameter, produced by the backward pass.
3. **Optimizer state** — for Adam: first moment `m`, second moment `v`, plus usually a high-precision master copy of the weights.
4. **Activations** — every intermediate tensor the backward pass needs, saved during forward.
5. **Workspace / temporaries** — cuBLAS workspaces, attention buffers, all-reduce buckets, communication buffers, CUDA graphs.
6. **Allocator overhead** — PyTorch's caching allocator reserves blocks and can fragment; `nvidia-smi` shows reserved memory, not live tensors.

Inference swaps (4) for a **KV cache** that grows with context length and batch size.

### 2.2 Bytes per parameter

The single most useful table in this topic:

| Setup | Weights | Gradients | Optimizer | Total bytes/param |
|---|---|---|---|---|
| Inference BF16 | 2 | 0 | 0 | **2** |
| SGD, FP32 | 4 | 4 | 0 | **8** |
| Adam, FP32 | 4 | 4 | 8 (m, v) | **16** |
| Adam, mixed precision | 2 | 2 | 12 (master, m, v) | **16** |
| Adam, 8-bit states | 2 | 2 | 6 (master, 8-bit m, v) | **10** |

The surprise: **mixed precision does not reduce the 16 bytes/param of Adam training.** It halves weight and gradient storage and speeds up the math, but the FP32 master copy and the two FP32 moments still cost 12 bytes/param. The optimizer, not the model, dominates model-state memory. (Adam: Kingma & Ba, arXiv:1412.6980; the 16-byte accounting: EleutherAI, "Transformer Math 101", and Hugging Face's GPU-memory blog.)

So a 1B model needs ~16 GB of model states, a 7B model ~112 GB, and a 70B model ~1.12 TB. A 24 GB RTX 4090 can serve a 7B model in BF16 (14 GB) but cannot train it with Adam.

---

## 3. Memory math for 7B models

### 3.1 The ledger

Take a LLaMA-7B-shaped model: 32 layers, hidden size 4096, 32 heads, head dimension 128 (Touvron et al., arXiv:2302.13971, Table 2). With Adam and mixed precision:

| Component | Dtype | Bytes/param | For 7B |
|---|---|---|---|
| Weights | BF16 | 2 | **14 GB** |
| Gradients | BF16 | 2 | **14 GB** |
| Master weights | FP32 | 4 | **28 GB** |
| Adam first moment `m` | FP32 | 4 | **28 GB** |
| Adam second moment `v` | FP32 | 4 | **28 GB** |
| **Model states** | | **16** | **112 GB** |

Add activations (next section): 9–31 GB for one 2K-token sequence. Total **121–143 GB**. On an 80 GB A100 the job does not fit even if activations were zero.

<figure class="dg">
<svg viewBox="0 0 520 360" role="img" aria-label="Stacked memory bars on a 0 to 150 GB scale. One A100: 112 GB of model states (weights 14, gradients 14, master 28, first moment 28, second moment 28) plus 9 to 31 GB of activations, past the 80 GB line. ZeRO-3 across 8 GPUs: 14 GB states plus activations. 8-bit Adam: 70 GB states plus activations, just under 80 GB.">
<text class="h" x="20" y="22">7B: Adam mixed precision</text>
<line class="gr dash" x1="284" y1="34" x2="284" y2="320"/>
<text class="s wa" x="292" y="32">80 GB</text>
<text class="s" x="20" y="58">1 GPU</text>
<rect class="bx" x="60" y="42" width="39.2" height="28"/>
<rect class="bx" x="99.2" y="42" width="39.2" height="28"/>
<rect class="bxa" x="138.4" y="42" width="78.4" height="28"/>
<rect class="bxa" x="216.8" y="42" width="78.4" height="28"/>
<rect class="bxa" x="295.2" y="42" width="78.4" height="28"/>
<rect class="bxw" x="373.6" y="42" width="25.2" height="28"/>
<rect class="bxw dash" x="398.8" y="42" width="61.6" height="28"/>
<text class="s" x="80" y="90" text-anchor="middle">w 14</text>
<text class="s" x="118" y="90" text-anchor="middle">g 14</text>
<text class="s" x="177" y="90" text-anchor="middle">master 28</text>
<text class="s" x="256" y="90" text-anchor="middle">m 28</text>
<text class="s" x="334" y="90" text-anchor="middle">v 28</text>
<text class="s wa" x="430" y="90" text-anchor="middle">act 9–31</text>
<text class="s m" x="20" y="104">ZeRO-3, 8 GPUs</text>
<rect class="bx" x="60" y="110" width="39.2" height="28"/>
<rect class="bxw" x="99.2" y="110" width="25.2" height="28"/>
<rect class="bxw dash" x="124.4" y="110" width="61.6" height="28"/>
<text class="s" x="80" y="158" text-anchor="middle">14</text>
<text class="s wa" x="150" y="158" text-anchor="middle">activations</text>
<text class="s m" x="20" y="172">8-bit Adam</text>
<rect class="bx" x="60" y="178" width="196" height="28"/>
<rect class="bxw" x="256" y="178" width="25.2" height="28"/>
<rect class="bxw dash" x="281.2" y="178" width="61.6" height="28"/>
<text class="s" x="158" y="226" text-anchor="middle">70 GB states</text>
<text class="s wa" x="310" y="226" text-anchor="middle">activations</text>
<text class="s m" x="20" y="262">Model states: weights + gradients + optimizer.</text>
<text class="s m" x="20" y="280">Activations: one 2K sequence, no to full checkpointing.</text>
<text class="s m" x="20" y="298">Sharding attacks the 112 GB; checkpointing attacks the rest.</text>
<text class="s m" x="20" y="334">Scale: 0–150 GB</text>
</svg>
<figcaption>Sharding is what makes a 7B trainable on 80 GB cards: ZeRO-3 cuts the 112 GB of states to 14 GB per GPU across eight. Checkpointing is what makes the activation band small.</figcaption>
</figure>

### 3.2 ZeRO stages shrink the states

ZeRO removes redundancy in data parallelism by sharding model states across `N_d` data-parallel ranks (Rajbhandari et al., arXiv:1910.02054):

| Stage | What is sharded | 7B on 8 GPUs | 7B on 80 GB |
|---|---|---|---|
| 0 — plain DP | nothing | 112 GB | no |
| 1 | optimizer states | 38.5 GB | + activations, maybe |
| 2 | + gradients | 26.25 GB | + activations, yes |
| 3 / FSDP | + parameters | 14 GB | + activations, comfortable |

The ZeRO paper's own accounting: stage 1 gives a 4× reduction, stage 2 an 8× reduction, and stage 3 scales linearly with data-parallel degree (64× on 64 GPUs). A trillion-parameter model with Adam in 16-bit needs about 16 TB of model states.

### 3.3 The compute side of the same model

Training compute is approximately

```
C ≈ 6 · N · D
```

(2 FLOPs per parameter per token forward, 4 backward; Kaplan et al., arXiv:2001.08361; used again by Hoffmann et al., arXiv:2203.15556). For 7B on 1T tokens (LLaMA's recipe): `6 × 7e9 × 1e12 = 4.2e22` FLOPs. At 50% model-FLOPs utilization on A100s that is ~8.5 GPU-years, or about 3 days on 1024 GPUs. Chinchilla-optimal for 7B is ~140B tokens: `5.9e21` FLOPs, ~7× less.

---

## 4. Activation memory: batch × seq_len × hidden × layers

### 4.1 Where the formula comes from

Backprop needs each op's inputs (and sometimes outputs) from forward. For a transformer layer, attention stores Q/K/V projections and score-related tensors, the MLP stores its input, the 4h-wide intermediate, and the GeLU input, and layer norms store their inputs. Megatron's derivation (Korthikanti et al., arXiv:2205.05198, §4) gives, for FP16 activations, no recomputation, and no model parallelism:

```
activations per layer = s · b · h · (34 + 5 · a · s / h) bytes
```

with `s` sequence length, `b` batch, `h` hidden size, `a` attention heads, and `L` layers for the total. The `34` is the linear-in-sequence part (MLP, projections, norms); the `5·a·s/h` is the attention part, and it is **quadratic in sequence length** because it contains the `s²` score matrix.

### 4.2 Worked numbers for 7B

`h=4096, a=32, L=32`, FP16:

| Setting | No checkpointing | Selective recompute | Full checkpointing |
|---|---|---|---|
| s=2048, b=1 | **30.6 GB** | **9.1 GB** | **0.54 GB** |
| s=2048, b=8 | 244.8 GB | 73.0 GB | 4.3 GB |
| s=4096, b=1 | 104.2 GB | 18.3 GB | 1.07 GB |
| s=8192, b=1 | 380.1 GB | 36.5 GB | 2.15 GB |

Selective recomputation keeps the cheap `34·s·b·h` terms and recomputes the expensive attention scores; full checkpointing stores only each layer's input (`2·s·b·h·L` bytes) and reruns the forward segment during backward.

<figure class="dg">
<svg viewBox="0 0 520 330" role="img" aria-label="Table of activation memory in GB for a 7B model with hidden 4096, 32 heads and 32 layers. Rows are sequence 2048 batch 1, sequence 2048 batch 8, sequence 4096 batch 1 and sequence 8192 batch 1. Columns are no checkpointing, selective recompute and full checkpointing: 30.6, 9.1, 0.54; 244.8, 73.0, 4.3; 104.2, 18.3, 1.07; 380.1, 36.5, 2.15.">
<text class="h" x="20" y="24">Activation memory, 7B, FP16</text>
<text class="s m" x="190" y="54" text-anchor="middle">no ckpt</text>
<text class="s m" x="300" y="54" text-anchor="middle">selective</text>
<text class="s m" x="410" y="54" text-anchor="middle">full</text>
<text class="s" x="20" y="86">2K, b=1</text>
<rect class="bxw" x="140" y="66" width="100" height="28"/><text class="s" x="190" y="85" text-anchor="middle">30.6</text>
<rect class="bxa" x="250" y="66" width="100" height="28"/><text class="s" x="300" y="85" text-anchor="middle">9.1</text>
<rect class="bxo" x="360" y="66" width="100" height="28"/><text class="s" x="410" y="85" text-anchor="middle">0.54</text>
<text class="s" x="20" y="126">2K, b=8</text>
<rect class="bxw" x="140" y="106" width="100" height="28"/><text class="s" x="190" y="125" text-anchor="middle">244.8</text>
<rect class="bxa" x="250" y="106" width="100" height="28"/><text class="s" x="300" y="125" text-anchor="middle">73.0</text>
<rect class="bxo" x="360" y="106" width="100" height="28"/><text class="s" x="410" y="125" text-anchor="middle">4.3</text>
<text class="s" x="20" y="166">4K, b=1</text>
<rect class="bxw" x="140" y="146" width="100" height="28"/><text class="s" x="190" y="165" text-anchor="middle">104.2</text>
<rect class="bxa" x="250" y="146" width="100" height="28"/><text class="s" x="300" y="165" text-anchor="middle">18.3</text>
<rect class="bxo" x="360" y="146" width="100" height="28"/><text class="s" x="410" y="165" text-anchor="middle">1.07</text>
<text class="s" x="20" y="206">8K, b=1</text>
<rect class="bxw" x="140" y="186" width="100" height="28"/><text class="s" x="190" y="205" text-anchor="middle">380.1</text>
<rect class="bxa" x="250" y="186" width="100" height="28"/><text class="s" x="300" y="205" text-anchor="middle">36.5</text>
<rect class="bxo" x="360" y="186" width="100" height="28"/><text class="s" x="410" y="205" text-anchor="middle">2.15</text>
<text class="s m" x="20" y="246">GB. h=4096, a=32, L=32. Values from</text>
<text class="s m" x="20" y="264">sbh(34 + 5as/h) per layer, ×L.</text>
<text class="s m" x="20" y="292">Doubling batch doubles memory; doubling</text>
<text class="s m" x="20" y="310">sequence more than doubles it.</text>
</svg>
<figcaption>Checkpointing buys 5–30× activation memory for one extra forward pass; batch and sequence multiply the bill.</figcaption>
</figure>

### 4.3 How to read it

- **Linear in batch** (`b`), hidden (`h`), layers (`L`). Micro-batching is the cleanest lever: halve the micro-batch, halve activation memory, use gradient accumulation to keep the effective batch.
- **Linear plus quadratic in sequence.** At `s=2048` the attention term (`5as/h = 80`) is already more than twice the base (`34`); at `s=8192` it is 320 versus 34. Long context is expensive twice: scores and saved activations.
- **Checkpointing changes the constant, not the shape.** Full checkpointing makes memory `2·s·b·h·L` (input per layer); selective keeps `34·s·b·h·L`. The recompute cost is bounded by one extra forward pass (Chen et al., arXiv:1604.06174).

---

## 5. Attention's O(seq²) cost

### 5.1 The score matrix

Standard attention computes

```
S = Q Kᵀ / √d        (N × N per head)
P = softmax(S)
O = P V
```

For one sample and one layer, `S` and `P` each hold `a · s²` elements. In BF16 that is:

| Sequence | Per layer | If all 32 layers were kept |
|---|---|---|
| 2048 | 268 MB | 8.6 GB |
| 4096 | 1.07 GB | 34 GB |
| 8192 | 4.29 GB | 137 GB |

They are normally transient (freed after each layer), but the peak and the HBM traffic are real: standard attention writes `S`, reads it for softmax, writes `P`, then reads `P` and `V`. That is several passes over an `N²` buffer.

### 5.2 The FLOPs

Per token per layer, attention does `4·s·h` FLOPs (two matmuls, `QKᵀ` and `PV`), while the MLP does `16·h²`. Their ratio is

```
attention / MLP = s / (4h)
```

At `s=4096, h=4096` attention is a quarter of MLP compute; at `s=16384` it is equal. Quadratic growth means long-context training eventually becomes attention-dominated.

### 5.3 The KV cache: attention's memory at inference

At inference you do not keep `S`; you keep the keys and values of every past token:

```
KV bytes = 2 · L · a · d_head · s · batch · bytes_per_element
         = 2 · L · h · s · batch · bytes      (for MHA)
```

For LLaMA-7B (`L=32, h=4096`, FP16): **512 KB per token**, so 1.07 GB for one 2K sequence, 2.15 GB at 4K, and 68.7 GB for a batch of 32 at 4K. GQA with 8 KV heads instead of 32 cuts this 4× (Mistral 7B, arXiv:2310.06825); MQA cuts it 32×. This is why serving is a memory problem.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="KV cache for LLaMA-7B grows linearly: 0.5 GB at 1K tokens, 1 GB at 2K, 2 GB at 4K and 4 GB at 8K per sequence, and a batch of 32 at 4K is 69 GB.">
<text class="h" x="20" y="22">KV cache, LLaMA-7B, FP16</text>
<text class="s m" x="20" y="42">512 KB per token = 2 · 32 layers · 4096 · 2 bytes</text>
<text class="s" x="90" y="76" text-anchor="end">1K</text>
<rect class="bxa" x="100" y="60" width="30" height="22"/>
<text class="s" x="138" y="76">0.5 GB</text>
<text class="s" x="90" y="116" text-anchor="end">2K</text>
<rect class="bxa" x="100" y="100" width="60" height="22"/>
<text class="s" x="168" y="116">1 GB</text>
<text class="s" x="90" y="156" text-anchor="end">4K</text>
<rect class="bxa" x="100" y="140" width="120" height="22"/>
<text class="s" x="228" y="156">2 GB</text>
<text class="s" x="90" y="196" text-anchor="end">8K</text>
<rect class="bxa" x="100" y="180" width="240" height="22"/>
<text class="s" x="348" y="196">4 GB</text>
<text class="s h" x="20" y="232">Same cache, batch 32 at 4K</text>
<rect class="bxw" x="100" y="246" width="300" height="22"/>
<text class="s wa" x="250" y="262" text-anchor="middle">≈ 69 GB</text>
<text class="s m" x="20" y="290">Linear in tokens and batch; the score matrix is quadratic.</text>
</svg>
<figcaption>The KV cache is linear in context, but at 512 KB per token it still eats an 80 GB card at serving batch sizes.</figcaption>
</figure>

### 5.4 Prefill is compute-bound; decode is memory-bound

- **Prefill** processes the prompt as one big matmul: many tokens share each weight load, intensity grows with `s`, tensor cores are busy.
- **Decode** generates one token at a time: to produce one token you read all `N` weights (2N bytes in BF16) and do about 2N FLOPs. Intensity ≈ **1 FLOP/byte**, far below the A100's ridge of 156. Decode is a bandwidth problem.

A weight-read bound estimate for 7B on A100: `14 GB / 2 TB/s ≈ 7 ms` per token, or at most **~143 tokens/s** for a single sequence, before batching. Batch `B` sequences share one weight read, raising intensity to about `B` FLOP/byte and throughput toward `B×` until compute becomes the limit. This is the entire reason continuous batching exists.

PagedAttention applies OS virtual memory to the KV cache: blocks are allocated on demand and shared, avoiding the 60–80% waste from over-reservation and fragmentation, and reports 2–4× serving throughput (Kwon et al., arXiv:2309.06180).

---

## 6. Memory optimization: trading compute for bytes

Each technique below buys memory with compute, communication, or precision.

### 6.1 Gradient accumulation

Run `k` forward/backward passes on micro-batches of size `m`, sum gradients, then step once. Effective batch is `m·k` (times data-parallel degree), while peak activation memory is that of one micro-batch. Total FLOPs are unchanged. Two details: divide the loss by `k` (otherwise the effective learning rate is `k×` too large), and remember that BatchNorm/dropout see smaller batches (LayerNorm, the transformer default, does not care).

### 6.2 Gradient checkpointing (activation recomputation)

Store only a few activations; when backward reaches a segment whose activations were discarded, rerun its forward pass. Chen et al. (arXiv:1604.06174) show `O(√n)` memory for `n` layers with one extra forward pass, or `O(log n)` at more recompute. Their ImageNet example: a 1000-layer residual net drops from 48 GB to 7 GB for ~30% extra time. Selective checkpointing keeps cheap tensors and recomputes only the expensive attention block; Megatron reports 5× activation reduction with >90% of the recomputation overhead removed (Korthikanti et al., arXiv:2205.05198).

### 6.3 Mixed precision

FP16/BF16 tensor cores roughly double throughput on A100-class hardware and halve activation bytes. FP16 has a narrow exponent range (max ~65,504), so gradients underflow; the fix is **loss scaling** (multiply the loss before backward, unscale before the optimizer step) with a dynamic scaler. BF16 keeps FP32's 8-bit exponent, so it needs no scaling, at the cost of 7 mantissa bits instead of 10. The optimizer update still happens in FP32 on a master copy (Micikevicius et al., arXiv:1710.03740; PyTorch AMP docs). Mixed precision does **not** shrink Adam's 12 bytes/param.

### 6.4 Sharding: ZeRO / FSDP

Partition optimizer states (stage 1), then gradients (stage 2), then parameters (stage 3) across data-parallel ranks; each rank owns a slice and all-gathers what it needs for a layer. Memory falls roughly linearly; communication rises. This is the main tool that turns "does not fit" into "fits on 8 GPUs". PyTorch's FSDP is the native equivalent of stage 3.

### 6.5 Offloading

Move optimizer states (and optionally parameters) to CPU RAM or NVMe and stream them back for the update. ZeRO-Offload trains a 10B model on a single V100 by keeping the update on the CPU (Ren et al., arXiv:2101.06840); ZeRO-Infinity extends this to NVMe. The cost is PCIe bandwidth and CPU time, so it trades GPU memory for wall clock. ZeRO-Infinity's framing is memorable: models grew 1000× while GPU memory grew 5× (16 GB to 80 GB).

### 6.6 Low-bit optimizer states and weights

8-bit Adam stores `m` and `v` in one byte each: optimizer state falls from 12 to 6 bytes/param (bitsandbytes, Dettmers et al., arXiv:2110.02861). For 7B that is 112 → 70 GB. QLoRA quantizes frozen weights to 4-bit NF4 and trains low-rank adapters, fitting 65B fine-tuning on a single 48 GB GPU (Dettmers et al., arXiv:2305.14314).

### 6.7 KV-cache management (inference)

PagedAttention (paging), GQA/MQA (fewer KV heads), KV quantization (FP8/INT8), prefix caching and eviction. All attack the same linear-in-context term.

### 6.8 Allocator hygiene

PyTorch's caching allocator keeps freed blocks for reuse; `reserved` can stay high after a peak. Before adding more GPUs: check `torch.cuda.memory_summary()`, delete tensors and references (`del`, `gc.collect()`), avoid holding activations outside `no_grad`, and try `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for fragmentation. `torch.cuda.empty_cache()` returns cached blocks to the driver but does not free live tensors.

---

## 7. Memory & compute tricks

The complementary view: rather than storing less, make each byte do more.

- **Kernel fusion.** Chains of elementwise ops (add → layernorm → dropout) are pure bandwidth; fusing them into one kernel removes intermediate HBM round trips. Fused Adam and fused LayerNorm are standard for the same reason.
- **Tensor cores and precision.** BF16/FP16 on tensor cores, FP8 on Hopper/Blackwell, with FP32 accumulation. Precision is a memory lever as much as a compute lever.
- **Shape efficiency.** Matmuls want dimensions that are multiples of 8/16 and large enough to amortize launch and tile overhead. Padding a vocabulary or sequence to a friendly size can be faster than the "saving".
- **Overlap communication with compute.** DDP starts bucket all-reduces during backward on a separate stream; pipeline parallelism overlaps stages; async copies (`cp.async`, TMA on Hopper) overlap HBM loads with math.
- **CUDA graphs.** Capture a repeated sequence of launches and replay it, removing per-kernel launch overhead for small-op-heavy loops.
- **Sequence packing.** Concatenate short samples into full-length sequences with an attention mask, so no token is padding.
- **FlashAttention.** The canonical example of an IO-aware algorithm: same FLOPs, far fewer bytes (next section).
- **MFU.** Model FLOPs utilization = achieved model FLOPs / peak. 40–60% is good for large training; memory-bound phases (attention, optimizer) pull it down.

---

## 8. FlashAttention: rethinking the memory hierarchy

### 8.1 The problem with standard attention

The naive implementation materializes the `N × N` score matrix in HBM:

1. compute `S = QKᵀ`, write `N²` to HBM;
2. read `S`, compute softmax, write `P = N²`;
3. read `P` and `V`, write `O`.

HBM traffic is `Ω(Nd + N²)` elements. For long sequences the `N²` reads/writes dominate, even though the FLOPs are unchanged. The GPU sits waiting on memory.

### 8.2 The idea: tile into SRAM, keep running statistics

FlashAttention (Dao et al., arXiv:2205.14135) loads blocks of `Q`, `K`, `V` into on-chip SRAM and computes attention block by block. The mathematical trick is the **online softmax**: softmax needs the row max and the row sum, and both can be updated incrementally as new key blocks arrive.

For a query block `Q_i`, keep running max `m` and running normalizer `ℓ`, and an accumulated output `O`:

```
for each K/V block j:
    S  = Q_i K_jᵀ / √d
    m' = max(m, rowmax(S))
    P  = exp(S − m')
    ℓ' = ℓ · exp(m − m') + rowsum(P)
    O  = O · exp(m − m') + P V_j
    m, ℓ = m', ℓ'
O = O / ℓ
```

Every `N × N` block is consumed inside SRAM and discarded. Only `O` (and the final `m, ℓ`) goes back to HBM.

<figure class="dg">
<svg viewBox="0 0 520 330" role="img" aria-label="FlashAttention: Q, K, V live in slow HBM. Tiles of Q, K and V are loaded into fast SRAM, multiplied there, and only the output O is written back. The N by N score matrix is never stored in HBM.">
<text class="h" x="20" y="22">FlashAttention: move the tiles, not the matrix</text>
<rect class="bx" x="20" y="220" width="480" height="90" rx="8"/>
<text class="s m" x="32" y="302">HBM · 80 GB · ~2 TB/s</text>
<rect class="bx" x="40" y="256" width="70" height="34" rx="4"/><text class="s" x="75" y="277" text-anchor="middle">Q</text>
<rect class="bx" x="130" y="256" width="70" height="34" rx="4"/><text class="s" x="165" y="277" text-anchor="middle">K</text>
<rect class="bx" x="220" y="256" width="70" height="34" rx="4"/><text class="s" x="255" y="277" text-anchor="middle">V</text>
<rect class="bxo" x="370" y="256" width="90" height="34" rx="4"/><text class="s" x="415" y="277" text-anchor="middle">O (small)</text>
<rect class="bxw dash" x="310" y="256" width="40" height="34" rx="4"/><text class="s wa" x="330" y="277" text-anchor="middle">S?</text>
<path class="lw dash" d="M316,256 L346,290"/>
<rect class="bxa" x="90" y="60" width="340" height="120" rx="8"/>
<text class="s m" x="102" y="82">SRAM · 192 KB per SM · ~19 TB/s</text>
<rect class="fa" x="110" y="96" width="64" height="30" rx="3"/><text class="s" x="142" y="116" text-anchor="middle">Q tile</text>
<rect class="fa" x="190" y="96" width="64" height="30" rx="3"/><text class="s" x="222" y="116" text-anchor="middle">K tile</text>
<rect class="fa" x="270" y="96" width="64" height="30" rx="3"/><text class="s" x="302" y="116" text-anchor="middle">V tile</text>
<rect class="bxo" x="350" y="96" width="64" height="30" rx="3"/><text class="s" x="382" y="116" text-anchor="middle">m, ℓ, O</text>
<text class="s m" x="260" y="150" text-anchor="middle">softmax updated block by block</text>
<path class="la" d="M75,254 V184" marker-end="url(#p206fa)"/>
<path class="la" d="M165,254 V196 H196 V184" marker-end="url(#p206fa)"/>
<path class="la" d="M255,254 V196 H286 V184" marker-end="url(#p206fa)"/>
<path class="lo" d="M415,254 V134" marker-end="url(#p206fo)"/>
<defs>
<marker id="p206fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker>
<marker id="p206fo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker>
</defs>
</svg>
<figcaption>Tiles stream through SRAM; the quadratic score matrix is produced and consumed block by block, so HBM traffic stays near linear.</figcaption>
</figure>

### 8.3 Why it is exact, and how much it helps

Online softmax is algebraically identical to softmax: rescaling the partial output by `exp(m − m')` and dividing by the final `ℓ` gives exactly the same `O`. There is no approximation and no accuracy loss; FlashAttention is a scheduling change.

The IO analysis: standard attention needs `Ω(Nd + N²)` HBM accesses; FlashAttention needs `O(N²d²M⁻¹)` where `M` is SRAM size, which is optimal for a range of `M`. For typical head dimensions that is up to **9× fewer HBM accesses**. Reported speedups: **7.6×** on the attention computation for GPT-2, **3×** end-to-end on GPT-2, **2.4×** on long-range arena, and 15% end-to-end on BERT-large. Memory is **linear** in sequence length instead of quadratic.

The backward pass is where the memory win compounds: instead of storing `P` (the `N²` matrix), FlashAttention stores `O` and the softmax statistics `(m, ℓ)` and recomputes each `S` tile during backward. Attention backward becomes another recompute-for-memory trade, exactly the theme of this topic.

FlashAttention-2 improves work partitioning and parallelism across the sequence (arXiv:2307.08691); FlashAttention-3 targets Hopper's TMA and WGMMA with warp specialization (arXiv:2407.08608). In practice you call PyTorch's `F.scaled_dot_product_attention`, which dispatches to a Flash, memory-efficient, or math backend.

---

## 9. Decision guide: OOM in the right order

1. **Look before you cut.** `torch.cuda.memory_summary()`: are you at model states, activations, or fragmentation?
2. **Shrink the micro-batch.** The simplest lever; memory falls linearly.
3. **Restore the effective batch with gradient accumulation.** Same math, same total compute.
4. **Enable mixed precision.** BF16 if the GPU supports it, FP16 + scaler otherwise.
5. **Checkpoint activations.** Selective first, every layer if needed; accept ~30% slowdown.
6. **Shard model states.** ZeRO-1 → 2 → 3, or FSDP. Add stages only as needed.
7. **Offload** optimizer state to CPU/NVMe if you are out of GPUs (accept the PCIe cost).
8. **Attack the biggest tensor.** Long sequence? Shorten it, or use FlashAttention and GQA. Serving? Page or quantize the KV cache.
9. **Low-bit optimizer states** (8-bit Adam) or parameter-efficient fine-tuning (QLoRA) for the last squeeze.
10. **Recompute the plan.** If the model still does not fit, the model/data/compute plan is unbalanced; do Chinchilla math before buying more hardware.

---

## 10. Common wrong beliefs

- **"7B needs 28 GB."** That is FP32 inference weights. Training with Adam needs 112 GB of states plus activations; BF16 inference needs 14 GB plus KV cache.
- **"Mixed precision halves everything."** It halves weights, gradients and activations (when FP16/BF16), not the FP32 optimizer state. Adam still costs 12 bytes/param.
- **"FlashAttention approximates attention."** It computes the exact same result; it changes the memory schedule.
- **"Checkpointing is free."** It costs roughly one extra forward pass (~30% time) and complicates RNG state handling.
- **"More GPUs means more memory."** Plain data parallelism replicates the model; memory per GPU only falls with sharding.
- **"Activations are small."** At realistic batch and sequence they are often the largest line, and they are the only line that grows with both `b` and `s`.
- **"Bigger batch always trains better."** Larger batches need learning-rate scaling and warmup, and can generalize slightly worse; gradient accumulation changes nothing mathematically but changes optimizer dynamics if the loss is not normalized.

---

## 11. Recall

1. For a 7B model trained with Adam in mixed precision, list the five model-state tensors and their total.
2. Why can activation memory be quadratic in sequence length while parameter memory is not?
3. What does FlashAttention avoid writing to HBM, and why is it still exact?
4. Why is token generation memory-bound while prefill is compute-bound?
5. What do ZeRO stages 1, 2, and 3 shard?

<details><summary>Answers</summary>

1. BF16 weights 14 GB, BF16 gradients 14 GB, FP32 master weights 28 GB, Adam `m` 28 GB, Adam `v` 28 GB: **112 GB** (16 bytes/param).
2. The saved attention-score tensors have shape `a × s × s` per layer, so their bytes grow as `s²`; weights and optimizer state do not depend on `s` at all.
3. The `N × N` attention matrix (and its softmax output). It tiles Q/K/V in SRAM and uses online softmax, which is algebraically the same computation.
4. Decode reads all weights (2N bytes) for ~2N FLOPs, about 1 FLOP/byte, far below the GPU's ~156 FLOP/byte ridge. Prefill reuses each weight across many tokens, so intensity grows with sequence length.
5. Stage 1: optimizer states. Stage 2: optimizer states + gradients. Stage 3: optimizer states + gradients + parameters.

</details>

---

## 12. Sources

Primary papers

- Chen et al., *Training Deep Nets with Sublinear Memory Cost* (gradient checkpointing), arXiv:1604.06174.
- Kingma & Ba, *Adam: A Method for Stochastic Optimization*, arXiv:1412.6980.
- Micikevicius et al., *Mixed Precision Training*, arXiv:1710.03740.
- Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*, arXiv:1910.02054.
- Kaplan et al., *Scaling Laws for Neural Language Models*, arXiv:2001.08361.
- Dettmers et al., *8-bit Optimizers via Block-wise Quantization*, arXiv:2110.02861.
- Ren et al., *ZeRO-Offload*, arXiv:2101.06840.
- Korthikanti et al., *Reducing Activation Recomputation in Large Transformer Models*, arXiv:2205.05198.
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla), arXiv:2203.15556.
- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, arXiv:2205.14135.
- Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, arXiv:2302.13971.
- Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention*, arXiv:2309.06180.
- Dettmers et al., *QLoRA*, arXiv:2305.14314.
- Dao, *FlashAttention-2*, arXiv:2307.08691.
- Jiang et al., *Mistral 7B*, arXiv:2310.06825.
- Rajbhandari et al., *ZeRO-Infinity*, arXiv:2104.07857.

Hardware and framework documentation

- NVIDIA, *NVIDIA A100 Tensor Core GPU Architecture* whitepaper (108 SMs, 40 MB L2, 192 KB shared memory per SM, 256 KB registers per SM, 312 TFLOPS BF16, 19.5 TFLOPS FP32, 80 GB HBM2e at >2 TB/s): https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf
- NVIDIA, A100 product page: https://www.nvidia.com/en-us/data-center/a100/
- NVIDIA, H100 product page (80/94 GB, ~3 TB/s, 989 TFLOPS BF16, 67 TFLOPS FP32): https://www.nvidia.com/en-us/data-center/h100/
- NVIDIA, *Deep Learning Performance* documentation (arithmetic intensity, math- vs memory-limited): https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html
- NVIDIA, *CUDA C++ Programming Guide* (grid → block → warp → thread, memory hierarchy): https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- PyTorch, *Automatic Mixed Precision*: https://pytorch.org/docs/stable/amp.html
- PyTorch, *torch.utils.checkpoint*: https://pytorch.org/docs/stable/checkpoint.html
- DeepSpeed, *ZeRO* tutorial: https://www.deepspeed.ai/tutorials/zero/
- Hugging Face, *Visualize and understand GPU memory in PyTorch*: https://huggingface.co/blog/train_memory
- EleutherAI, *Transformer Math 101*: https://blog.eleuther.ai/transformer-math/
