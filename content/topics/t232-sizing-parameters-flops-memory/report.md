# 232 — Sizing it: parameters, FLOPs, memory

**Part:** 6. Sequence Models & Transformers
**Section:** The Transformer
**Status:** done
**Started:** 2026-12-21

## 0. What this is

Every "can we train this, can we serve this?" question reduces to three counts:

1. **N, parameters** → how much memory the weights, gradients and optimizer need.
2. **C, FLOPs** → how long training takes on given hardware.
3. **Bytes moved per token** → how fast inference goes.

The good news is that all three are one-line estimates: `N ≈ 12·L·d² + V·d`, `C ≈ 6·N·D`, and memory `≈ 16·N` bytes for mixed-precision Adam training (plus activations), or `2·N` plus the KV cache for inference. This note derives each rule, checks it against real models, and collects the places where the rules break.

## 1. Parameter counting fundamentals

Parameters live in exactly four places per block: attention projections, the FFN, the norms, and (once, not per block) the embeddings and the output head. Biases and norms are rounding errors; embeddings are not.

```
N = L · (attn + ffn + norms) + embed + head + final_norm
```

### 1.1 One block is 12d²

Attention, multi-head, with `d_model = d` and `h` heads of `d_head = d/h`:

- Q, K, V and the output projection are each `d × d` → **4d²**.
- Heads do not change the count: per head `3·d_h·d_h + d_h·d_h = 4·d_h²`, and `h · 4·d_h² = 4d²`.

FFN with `d_ff = 4d`:

- `d → 4d` is `4d²`, `4d → d` is `4d²` → **8d²**.

Norms: two per block, `2d` each with LayerNorm's γ and β (`4d` total); RMSNorm has one vector each (`2d`).

So a block is **12d²**, split one third attention and two thirds FFN. That 4:8 ratio is why people say the FFN is two thirds of the model.

### 1.2 Embeddings and the output head

- Token embedding: `V × d`.
- Output head: `d × V`, tied to the embedding in GPT-2, untied in GPT-3, LLaMA and Qwen.
- Learned positions: `max_T × d` (GPT-2). RoPE has no parameters (it rotates), so modern models do not pay this.

The embedding share `V·d / N` is the most model-dependent number in the whole estimate:

| model | V | d | embedding (+head) | N | share |
|---|---:|---:|---:|---:|---:|
| GPT-2 small (tied) | 50,257 | 768 | 38.6M | 124M | 31% |
| Qwen2.5-7B (untied) | 152,064 | 3,584 | 1.09B | 7.6B | 14% |
| LLaMA-7B (untied) | 32,000 | 4,096 | 262M | 6.7B | 3.9% |
| GPT-3 175B (untied) | 50,257 | 12,288 | 1.24B | 175B | 0.7% |

Small models and large vocabularies are embedding-dominated; large models are not.

### 1.3 Attention parameters (MHA, MQA, GQA)

- **MHA:** `4d²`.
- **MQA:** K and V have a single head → `2d² + 2·d·d_head`.
- **GQA:** `n_kv` key/value heads → `2d² + 2·d·n_kv·d_head`.
- Qwen2.5-7B: `d = 3584`, `h = 28`, `n_kv = 4`, `d_head = 128` → Q+O 25.7M + K+V 3.7M = 29.4M per layer, versus 51.4M for MHA: 43% fewer attention parameters, and a KV cache 7× smaller.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Eight query heads in a row. MHA gives each query head its own key-value head, 8 in total. GQA shares one key-value head between two query heads, 4 in total. MQA shares one key-value head across all 8. Key and value parameters and the KV cache per token both scale with the number of key-value heads.">
<text class="h" x="20" y="20">8 query heads, different KV sharing</text>
<text class="s" x="20" y="44">Q heads (8)</text>
<rect class="bxa" x="60" y="50" width="44" height="24"/><rect class="bxa" x="110" y="50" width="44" height="24"/><rect class="bxa" x="160" y="50" width="44" height="24"/><rect class="bxa" x="210" y="50" width="44" height="24"/><rect class="bxa" x="260" y="50" width="44" height="24"/><rect class="bxa" x="310" y="50" width="44" height="24"/><rect class="bxa" x="360" y="50" width="44" height="24"/><rect class="bxa" x="410" y="50" width="44" height="24"/>
<text class="s" x="20" y="94">MHA: 8 KV</text>
<rect class="bx" x="60" y="100" width="44" height="24"/><rect class="bx" x="110" y="100" width="44" height="24"/><rect class="bx" x="160" y="100" width="44" height="24"/><rect class="bx" x="210" y="100" width="44" height="24"/><rect class="bx" x="260" y="100" width="44" height="24"/><rect class="bx" x="310" y="100" width="44" height="24"/><rect class="bx" x="360" y="100" width="44" height="24"/><rect class="bx" x="410" y="100" width="44" height="24"/>
<text class="s" x="20" y="144">GQA: 4 KV</text>
<rect class="bx" x="60" y="150" width="94" height="24"/><rect class="bx" x="160" y="150" width="94" height="24"/><rect class="bx" x="260" y="150" width="94" height="24"/><rect class="bx" x="360" y="150" width="94" height="24"/>
<text class="s" x="20" y="194">MQA: 1 KV</text>
<rect class="bx" x="60" y="200" width="394" height="24"/>
<text class="s m" x="60" y="238">KV params = 2·d·n_kv·d_head;  KV cache per token = 2·L·n_kv·d_head·bytes</text>
</svg>
<figcaption>Q and O are always 2d²; K and V are the part that shrinks. Going from 8 KV heads to 1 cuts KV parameters and the KV cache by 8×, and GQA is the middle point that keeps most of the quality.</figcaption>
</figure>

### 1.4 FFN parameters

- **Classic (ReLU/GELU):** `2·d·d_ff` (+ biases) = `8d²` at `d_ff = 4d`.
- **SwiGLU:** three matrices, W1 and W3 (`d → d_ff`) and W2 (`d_ff → d`) → `3·d·d_ff`. LLaMA takes `d_ff = (2/3)·4d = 8/3·d`, which gives exactly `8d²` again: same budget, better quality.
- **MoE:** `n_experts` copies of the FFN per layer, routed per token. Mixtral 8x7B has 8 experts with top-2 routing: 46.7B total parameters but 12.9B active per token.

`d_ff` is not always `4d` or `8/3·d`: Qwen2.5-7B uses `d_ff = 18,944 ≈ 5.3d`, so its FFN is `15.9d²`, not `8d²`. Always read the config.

### 1.5 Total estimation

Worked with the formula:

```
GPT-2 small: 12·12·768² + 50,257·768 + 1024·768              = 124.3M   (124M)
GPT-3 175B:  12·96·12,288² + 2·50,257·12,288                  = 175.2B   (paper 175.0B)
LLaMA-7B:    12·32·4096² + 2·32,000·4096                      = 6.70B    (6.7B)
Qwen2.5-7B:  (2d² + 2d·4·128 + 3d·18,944 + 4d)·28 + 2·152,064·3,584 = 7.62B (7.6B)
```

The formula lands within about 1% for dense models. The residual is norms, biases, position embeddings and rounding of `d_ff`. The original Transformer's "big" model was 213M by the same arithmetic (6 layers, `d = 1024`, `d_ff = 4096`, 16 heads; Table 1 of Vaswani et al.).

## 2. Training FLOPs and the 6ND rule

### 2.1 Forward is 2N per token

A matmul `(m×k)@(k×n)` costs `2·m·k·n` FLOPs: one multiply and one add per output element per term of the sum. Summed over every weight matrix, one token through the model is `2N` FLOPs. Equivalently: every parameter does one multiply and one add per token.

### 2.2 Backward is twice the forward

For `y = Wx`:

- `dW = xᵀ dy`: another matmul of the same size as the forward → `2N`.
- `dx = dy Wᵀ`: another one → `2N`.

So the backward pass is `4N` per token and the total is `6N`:

```
C ≈ 6 · N · D
```

Kaplan et al. write it `C ≈ 6NBS` (B batch, S steps, `D = B·S`); Chinchilla writes `FLOPs(N,D) = 6ND`; GPT-3's appendix uses "6 FLOPs per parameter per token" and reports `3.14e23` for 175B × 300B tokens (Table D.1), exactly `6 × 175e9 × 300e9`.

<figure class="dg">
<svg viewBox="0 0 480 172" role="img" aria-label="One bar split into three equal parts: forward 2N, weight gradient 2N and input gradient 2N, making 6N per token. Forward computes y equals W x. Backward computes dW equals x transpose dy and dX equals dy W transpose. Each weight is therefore touched twice in the backward pass, which is why it costs 4N.">
<text class="h" x="20" y="20">6N per token = 2N forward + 4N backward</text>
<rect class="bxa" x="20" y="36" width="146" height="30"/><text class="s" x="93" y="55" text-anchor="middle">forward 2N</text>
<rect class="bxw" x="166" y="36" width="147" height="30"/><text class="s" x="239.5" y="55" text-anchor="middle">dW 2N</text>
<rect class="bxo" x="313" y="36" width="147" height="30"/><text class="s" x="386.5" y="55" text-anchor="middle">dX 2N</text>
<text class="s m" x="93" y="88" text-anchor="middle">y = Wx</text>
<text class="s m" x="239.5" y="88" text-anchor="middle">dW = xᵀ dy</text>
<text class="s m" x="386.5" y="88" text-anchor="middle">dX = dy Wᵀ</text>
<line class="gr" x1="20" y1="104" x2="460" y2="104"/>
<text class="s" x="20" y="128">Each weight is used in two backward matmuls → 4N, twice the forward.</text>
<text class="s" x="20" y="150">C = 6ND for D tokens; Kaplan writes C ≈ 6NBS with D = B·S.</text>
</svg>
<figcaption>The 6 is 2 + 2 + 2: one forward matmul and two backward matmuls, each costing the same as a forward pass over the parameters.</figcaption>
</figure>

### 2.3 The attention term

Attention is the one computation not captured by N, because its cost grows with context. Per token, per layer:

- `QKᵀ`: `T·d` (×2 FLOPs) = `2Td`.
- softmax: about `T`.
- `AV`: `2Td`.

So about `4·T·d` per token per layer, or **`4·L·T·d` per token** in total. The ratio to `6N` (with `N ≈ 12Ld²`) is `T/(18d)`:

| context T | GPT-3 (d = 12,288) | LLaMA-7B (d = 4,096) |
|---:|---:|---:|
| 2,048 | 0.9% | 2.8% |
| 32,768 | 15% | 44% |
| 131,072 | 59% | 178% |

`6ND` is fine for short context. At long context attention is the dominant term, which is why FlashAttention exists. (I count the full T×T matrix, as the hardware computes it before masking; causal attention only uses about half, but it computes the product anyway.)

### 2.4 What 6ND ignores

- **Recompute:** recomputing activations costs one extra forward, about +33% → Megatron uses `8ND` for its training-time estimate.
- **MoE:** use active parameters (12.9B for Mixtral), not the total.
- **Long context:** the `4LTd` term above.
- **Embedding lookups** are gathers, not matmuls (a few percent).
- The optimizer update is O(N), negligible next to the matmuls.

## 3. Training time estimation

```
time = C / (n_gpus · peak_FLOPs · MFU)
```

MFU (model FLOPs utilization) is achieved model FLOPs over peak. Measured values: PaLM 540B at **46.2%** on 6,144 TPU v4 chips; Megatron-LM 530B at **54.2%** on A100s; Megatron 1T at **52%** (502 PFLOPS aggregate on 3,072 A100s). The practical band is 35-55%; small models sit lower.

Worked examples, A100 bf16 dense peak 312 TFLOPS:

| run | C | hardware | time |
|---|---:|---|---:|
| GPT-3 175B × 300B | 3.15e23 | 1,024 A100 @ 40% MFU | 28.5 days (estimate) |
| GPT-3 175B × 300B | 4.2e23 (8ND) | 1,024 A100 @ 140 TF/s/GPU | 34 days (Megatron's number) |
| LLaMA-7B × 1T | 4.0e22 | 2,048 A100 @ 40% | 1.8 days (estimate) |
| Chinchilla 70B × 1.4T | 5.88e23 | 2,048 A100 @ 40% | 26.6 days (estimate) |

The Megatron paper's own formula is `time ≈ 8TP/(nX)` with T tokens, P parameters, n GPUs and X achieved FLOP/s per GPU; its 34-day example is the middle row.

Sanity check: 1 PF-day = 8.64e19 FLOPs, so GPT-3's 3.15e23 is 3,646 PF-days; spread over 1,024 A100s at about 45% MFU that is about 25 days of pure compute.

### 3.1 Parallelism is a memory decision first

Time is set by FLOPs and MFU; MFU is set by how well the model fits and how large the batch can be. Data parallelism (DP), tensor parallelism (TP), pipeline parallelism (PP) and ZeRO shard parameters, activations and optimizer state. The less each GPU holds, the bigger the batch, the better the MFU. So the memory section comes before the speed section in practice.

## 4. Memory costs breakdown

Training memory is four buckets: weights, gradients, optimizer state, activations (plus temporary buffers and fragmentation).

### 4.1 Model state: 16 bytes per parameter

Mixed-precision Adam: bf16 weights (2) + bf16 gradients (2) + fp32 master copy (4) + Adam momentum (4) + Adam variance (4) = **16 bytes per parameter**.

| model | N | training state 16N | inference bf16 2N |
|---|---:|---:|---:|
| GPT-2 small | 124M | 2.0 GB | 0.25 GB |
| LLaMA-7B | 6.7B | 107 GB | 13.4 GB |
| Qwen2.5-7B | 7.6B | 122 GB | 15.2 GB |
| GPT-3 175B | 175B | 2.8 TB | 350 GB |

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="A bar of 16 bytes per parameter split into bf16 weights 2, bf16 gradients 2, fp32 master weights 4, Adam momentum 4 and Adam variance 4. Inference needs only the 2 bytes of bf16 weights. LLaMA 7B is 107 GB to train and 13.4 GB to serve; GPT-3 is 2.8 TB to train and 350 GB to serve. ZeRO-3 across 64 GPUs brings model state down to 0.25 bytes per parameter.">
<text class="h" x="20" y="20">Mixed-precision Adam: 16 bytes per parameter</text>
<rect class="bxa" x="20" y="36" width="55" height="28"/><text class="s" x="47.5" y="55" text-anchor="middle">w 2</text>
<rect class="bxa" x="75" y="36" width="55" height="28"/><text class="s" x="102.5" y="55" text-anchor="middle">g 2</text>
<rect class="bx" x="130" y="36" width="110" height="28"/><text class="s" x="185" y="55" text-anchor="middle">fp32 master 4</text>
<rect class="bxo" x="240" y="36" width="110" height="28"/><text class="s" x="295" y="55" text-anchor="middle">Adam m 4</text>
<rect class="bxo" x="350" y="36" width="110" height="28"/><text class="s" x="405" y="55" text-anchor="middle">Adam v 4</text>
<text class="s m" x="20" y="84">bf16 weights + bf16 grads + fp32 master + two moments</text>
<text class="s" x="20" y="116">inference needs only the weights:</text>
<rect class="bxa" x="20" y="128" width="55" height="24"/><text class="s" x="47.5" y="145" text-anchor="middle">w 2</text>
<rect class="bx dash" x="75" y="128" width="385" height="24"/><text class="s m" x="84" y="145">gradients and optimizer state are training-only</text>
<text class="s" x="20" y="180">LLaMA-7B: 107 GB training, 13.4 GB inference</text>
<text class="s" x="20" y="202">GPT-3 175B: 2.8 TB training, 350 GB inference</text>
<text class="s ok" x="20" y="224">ZeRO-3 at 64 GPUs: 16/64 = 0.25 bytes per parameter</text>
</svg>
<figcaption>The state is 8× the inference weights, which is why a 7B model serves on one 80 GB GPU but does not train on one.</figcaption>
</figure>

Plain fp32 Adam is also 16 bytes (w 4, g 4, m 4, v 4), but keeps no bf16 copy; SGD with an fp32 master is 8 bytes (2 + 2 + 4).

### 4.2 Sharding

ZeRO partitions the model state across data-parallel ranks `Nd`:

| stage | what is partitioned | bytes/param |
|---|---|---:|
| baseline DP | nothing | 16 |
| ZeRO-1 | optimizer state | 4 + 12/Nd |
| ZeRO-2 | + gradients | 2 + 14/Nd |
| ZeRO-3 | + parameters | 16/Nd |

At `Nd = 64`: 16 → 4.2 → 2.2 → 0.25 bytes/param. For 7B: 120 GB → 31.4 → 16.6 → 1.9 GB. That is the difference between a rack of GPUs and one GPU for the state; activations still need their own sharding (TP, PP, sequence parallel).

### 4.3 Activations and sequence length

Every intermediate needed for the backward pass is kept. Korthikanti et al. derive, for fp16/bf16 and one layer:

```
activations per layer = s · b · h · (34 + 5·a·s/h) bytes
```

with `s` sequence length, `b` batch, `h` d_model, `a` heads. The 34 term (projections, MLP, norms) is linear in `s`; the `5as/h` term (QKᵀ, softmax, AV) is quadratic: `s·b·h · 5as/h = 5·a·b·s²`.

Total over L layers: `s·b·h·L·(34 + 5as/h)`; with tensor and sequence parallelism, divide by `t`.

Savings:

- selective recompute (keep the 34 part, recompute attention): `34·s·b·h·L/t`
- full recompute: `2·s·b·h·L` (or `/t`)

Example, GPT-2 small (`s = 1024, b = 8, h = 768, L = 12, a = 12`): 8.6 GB with no recompute (8.0 GiB), 2.6 GB selective, 0.15 GB full.

<figure class="dg">
<svg viewBox="0 0 480 264" role="img" aria-label="Two curves of activation memory per layer against sequence length, for batch 1, hidden size 4096 and 32 heads. The non-attention part, 34 s b h, is a straight line reaching 0.57 GB at 4096 tokens. The attention part, 5 a b s squared, is a parabola reaching 2.7 GB at 4096. Attention overtakes the rest at about 870 tokens.">
<text class="h" x="20" y="20">Activation memory per layer (b=1, h=4096, a=32)</text>
<line class="gr" x1="60" y1="40" x2="60" y2="210"/><line class="gr" x1="60" y1="210" x2="460" y2="210"/>
<text class="s m" x="54" y="214" text-anchor="end">0</text><text class="s m" x="54" y="158" text-anchor="end">1</text><text class="s m" x="54" y="101" text-anchor="end">2</text><text class="s m" x="54" y="44" text-anchor="end">3</text>
<text class="s m" x="54" y="226" text-anchor="end"></text>
<text class="s m" x="60" y="228" text-anchor="middle">0</text><text class="s m" x="160" y="228" text-anchor="middle">1k</text><text class="s m" x="260" y="228" text-anchor="middle">2k</text><text class="s m" x="360" y="228" text-anchor="middle">3k</text><text class="s m" x="460" y="228" text-anchor="middle">4k</text>
<text class="s m" x="260" y="250" text-anchor="middle">sequence length s</text>
<text class="s m" x="20" y="130" text-anchor="middle" transform="rotate(-90 20 130)">GB per layer</text>
<path class="lo" d="M60,210 L460,177.7"/>
<path class="la" d="M60,210 L110,207.6 L160,200.5 L210,188.6 L260,172.0 L310,150.6 L360,124.4 L410,93.5 L460,57.9"/>
<circle class="fm" cx="145" cy="203.1" r="3.5"/>
<text class="s m" x="150" y="197">s ≈ 870</text>
<text class="s ac" x="300" y="70">attention: 5·a·b·s²</text>
<text class="s ok" x="300" y="90">rest: 34·s·b·h</text>
</svg>
<figcaption>At short context activation memory is linear in sequence length; once attention dominates (here after about 870 tokens) it is quadratic, which is the real cost of long-context training.</figcaption>
</figure>

Two more activation facts:

- Attention activations overtake the rest at `s ≈ 34h/(5a)` ≈ 870 tokens for LLaMA-shaped layers (435 for GPT-2 small), which is why long context is a memory problem before the T×T scores are even considered.
- The logits tensor `b·s·V·4` bytes is often the largest single activation: GPT-3 at `b·s = 8×2048` and `V = 50,257` is 3.3 GB per microbatch in fp32. Fused cross-entropy exists to avoid materializing it.

### 4.4 Putting it together

- 7B training: 107 GB of state, plus several GB of activations per GPU after sharding.
- 175B training: 2.8 TB of state, so at least 36 80 GB GPUs just for state, and hundreds with activations.
- Inference: `2N` weights plus the KV cache, much smaller than training.

## 5. Compute-bound vs memory-bound

Arithmetic intensity = FLOPs / bytes moved. A GPU has a ridge point `peak_FLOPs / bandwidth`; for an A100 with bf16, `312e12 / ~2e12 ≈ 156` FLOPs/byte. Work above the ridge is compute-bound; below it, memory-bound.

| work | FLOPs | bytes | intensity |
|---|---:|---:|---:|
| training matmul, batch B tokens | 2·B·N | 2N weights | ~B |
| prefill, T tokens | 2·T·N | 2N weights | ~T |
| decode, batch 1 | 2N | 2N + KV | ~1 |
| decode, batch B | 2·B·N | 2N + B·KV | ~B |

Training and prefill are compute-bound (intensity in the hundreds to thousands). Decode at small batch is memory-bound by two orders of magnitude: every weight is read to do one multiply-add.

Decode time per token ≈ bytes read / bandwidth ≈ `2N / BW`. For 7B in bf16 that is 14 GB / 2 TB/s ≈ 7 ms → about 140 tokens/s ceiling per sequence before the KV cache. Batching B sequences reuses the same weights, so throughput scales with B until the KV cache or the ridge is hit.

## 6. Prefill vs decode inference

### 6.1 Prefill

All prompt tokens in one pass: shapes `(T×d)@(d×d)`, big matmuls, compute-bound. Cost ≈ `2·N·T` FLOPs; latency grows with T.

### 6.2 Decode

One token per step: each step reads all weights and all past K/V. Memory-bound. The KV cache is the state:

```
KV bytes = 2 · L · n_kv · d_head · T · B · bytes_per_element
```

(the factor 2 is K and V; fp16 is 2 bytes per element).

| model | n_kv · d_head | KV per token | at 4k context |
|---|---|---:|---:|
| GPT-2 small | 12 × 64 | 36 KiB | 0.14 GiB |
| Qwen2.5-7B (GQA 4) | 4 × 128 | 56 KiB | 0.22 GiB |
| LLaMA-7B | 32 × 128 | 512 KiB | 2.0 GiB |
| GPT-3 175B | 96 × 128 | 4.5 MiB | 18 GiB |

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Top: prefill sends T prompt tokens through the weights once and produces T outputs in parallel, a compute-bound big matmul. Bottom: decode sends one token through the weights plus the KV cache every step and produces one output, re-reading all weights and the whole cache each time, which is memory-bound. The cache bar grows by one block per token.">
<defs><marker id="p232a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Prefill vs decode</text>
<text class="s" x="20" y="44">prefill</text>
<rect class="bxa" x="20" y="52" width="110" height="28"/><text class="s" x="75" y="70" text-anchor="middle">T tokens</text>
<path class="ln" d="M130,66 H180" marker-end="url(#p232a)"/>
<rect class="bx" x="180" y="52" width="120" height="28"/><text class="s" x="240" y="70" text-anchor="middle">W (read once)</text>
<path class="ln" d="M300,66 H350" marker-end="url(#p232a)"/>
<rect class="bxa" x="350" y="52" width="110" height="28"/><text class="s" x="405" y="70" text-anchor="middle">T outputs</text>
<text class="s m" x="20" y="98">big matmuls (T×d)@(d×d) → compute-bound</text>
<text class="s" x="20" y="130">decode</text>
<rect class="bxa" x="20" y="138" width="110" height="28"/><text class="s" x="75" y="156" text-anchor="middle">1 token</text>
<path class="ln" d="M130,152 H180" marker-end="url(#p232a)"/>
<rect class="bxw" x="180" y="138" width="120" height="28"/><text class="s" x="240" y="156" text-anchor="middle">W + KV cache</text>
<path class="ln" d="M300,152 H350" marker-end="url(#p232a)"/>
<rect class="bxa" x="350" y="138" width="110" height="28"/><text class="s" x="405" y="156" text-anchor="middle">1 output</text>
<text class="s m" x="20" y="184">every step re-reads 2N bytes of weights and the whole cache</text>
<text class="s m" x="20" y="210">KV cache</text>
<rect class="bx" x="100" y="196" width="40" height="18"/><rect class="bx" x="140" y="196" width="40" height="18"/><rect class="bx" x="180" y="196" width="40" height="18"/><rect class="bxw" x="220" y="196" width="40" height="18"/>
<text class="s m" x="270" y="210">one block per token, per sequence</text>
<text class="s m" x="20" y="238">memory-bound: time per step ≈ bytes / bandwidth</text>
</svg>
<figcaption>Prefill is one big parallel matmul over the prompt; decode is a sequence of tiny matmuls that each stream the whole model and cache from memory. Same weights, opposite bottlenecks.</figcaption>
</figure>

### 6.3 Why GQA and paged attention exist

- **MQA** uses one KV head; **GQA** uses `n_kv`, with quality near MHA at MQA speed.
- **PagedAttention** allocates the cache in fixed blocks instead of one contiguous max-length buffer; the authors found existing systems used only 20.4-38.2% of their KV memory for actual token states.
- Quantizing the cache to fp8 halves it.

### 6.4 Two phases, one budget

Serving memory = `2N` weights + `B · KV`. Throughput is set by how many sequences fit; latency by the decode bandwidth. Prefill is a compute problem, decode is a bandwidth problem.

## 7. Scaling relationships

### 7.1 Kaplan 2020

Loss falls as a power law in N and in D. Under a fixed compute budget `C ≈ 6ND`, Kaplan's fit allocated most of the compute to parameters: `N ∝ C^0.73`, `D ∝ C^0.27`. Consequence: train huge models on relatively little data.

### 7.2 Chinchilla 2022

Trained 400+ models from 70M to 16B parameters and 5B to 500B tokens, and fit:

```
L(N, D) = 1.69 + 406.4/N^0.34 + 410.7/D^0.28
```

The exponents are close to equal, and the resulting allocation is `N_opt ∝ C^0.46`, `D_opt ∝ C^0.54`: parameters and tokens should scale together. Their 70B model on 1.4T tokens (20 tokens per parameter) beat Gopher (280B, 300B tokens) at the same compute budget. The exponent pairs are 0.73/0.27 (Kaplan) versus 0.46/0.54 (Chinchilla).

### 7.3 What it means for sizing

- N and D are tied by `C ≈ 6ND`; scaling laws pick the point on that curve.
- Inference cost breaks the tie toward smaller models trained longer (Chinchilla's argument), and later models went further: LLaMA-7B on 1T tokens is about 150 tokens per parameter.
- MoE moves the FLOPs to active parameters but not the memory.

## 8. Traps and rules of thumb

- Use the real `d_ff`, not 4d (Qwen2.5-7B is 5.3d).
- Untied embeddings double `V·d` (Qwen: 1.09B, 14% of the model).
- MoE: FLOPs on active parameters, memory on the total.
- 6ND at 128k context misses about 60% of the attention FLOPs.
- 16 bytes/param for Adam mixed precision, not 2 or 4.
- Activations scale with batch × sequence × layers; the logits `b·s·V` can dominate.
- GB ≠ GiB (7%).
- MFU is achieved/peak over the whole step, including communication; HFU also counts recomputed FLOPs (PaLM: 46.2% MFU, 57.8% HFU).
- KV cache per token, per sequence, per batch: multiply correctly.
- Parameter counts in papers include embeddings and may or may not include the head.

## 9. Sources

- Vaswani et al., *Attention Is All You Need* (2017), arXiv:1706.03762 — Table 1 (big model: 213M).
- Kaplan et al., *Scaling Laws for Neural Language Models* (2020), arXiv:2001.08361 — C ≈ 6NBS; allocation exponents.
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla, 2022), arXiv:2203.15556 — L(N,D) fit; 70B/1.4T; a = 0.46, b = 0.54.
- Brown et al., *Language Models are Few-Shot Learners* (GPT-3, 2020), arXiv:2005.14165 — Table 2.1 (configs), Table D.1 (3.14e23 FLOPs).
- Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* (2019), arXiv:1910.02054.
- Korthikanti et al., *Reducing Activation Recomputation in Large Transformer Models* (2022), arXiv:2205.05198 — Eq. 1, 4; selective recompute.
- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022), arXiv:2205.14135.
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (2023), arXiv:2305.13245.
- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA, 2019), arXiv:1911.02150.
- Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways* (2022), arXiv:2204.02311 — 46.2% MFU.
- Shoeybi et al., *Megatron-LM* (2019), arXiv:1909.08053; Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM* (2021), arXiv:2104.04473 — 1T on 3,072 A100s, 502 PFLOPS, `time ≈ 8TP/(nX)`.
- Touvron et al., *LLaMA: Open and Efficient Foundation Language Models* (2023), arXiv:2302.13971 — Table 2 (7B: d=4096, 32 heads, 32 layers, 1T tokens).
- Jiang et al., *Mixtral of Experts* (2024), arXiv:2401.04088 — 46.7B total, 12.9B active.
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023), arXiv:2309.06180.
- Anthony, Biderman et al., *Transformer Math 101*, EleutherAI blog — memory accounting.
- Hugging Face blog, *Visualize and understand GPU memory in PyTorch*.
- Hugging Face model configs: `gpt2`, `Qwen/Qwen2.5-7B`.
- NVIDIA A100 datasheet / product page — 312 TFLOPS bf16 dense, HBM bandwidth.
