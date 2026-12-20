# 327 — Build one from scratch

**Part:** 09 Large Language Models > Pretraining — Data, Objective & Scaling > Build one from scratch
**Status:** done
**Method:** primary sources -> read the real configs and modeling code -> notes -> report

## What "from scratch" means

Three levels, in increasing order of honesty:

1. **Own the model and the loop.** Reuse a tokenizer and a dataset, but write the block, the loss and the training step yourself (the nanoGPT style).
2. **Own everything.** Tokenizer, data pipeline, kernels, parallelism (the llm.c style: GPT-2 124M reproduced in pure C/CUDA, https://github.com/karpathy/llm.c).
3. **Match a published architecture exactly.** Same config.json, same shapes, same parameter count, so that released weights load and your loss matches theirs.

This topic does all three on the same skeleton, at three scales:

- **Qwen2-0.5B** (Qwen2.5-0.5B is the current checkpoint): the smallest real modern model. One GPU, the whole loop in a notebook.
- **Llama 3 8B**: the same loop at frontier scale, where the hard part moves from code to data and parallelism.
- **Llama 4 Scout/Maverick**: the block itself changes (mixture of experts, iRoPE), so the interesting code is the router, the mask and the cache.

## The common skeleton

Every one of them is the same six stages:

```text
text -> tokenizer -> ids (B,T) -> embedding (B,T,C)
     -> N x [RMSNorm, attention, +residual, RMSNorm, FFN, +residual]
     -> final norm -> lm head -> logits (B,T,V)
     -> cross-entropy against ids shifted by one -> backward -> optimizer step
```

What changes between models is three design choices and a handful of numbers:

- **How big is the FFN, and does all of it run?** Dense (Llama 3, Qwen2) or routed (Llama 4).
- **Where do positions enter?** RoPE on every layer (Qwen2, Llama 3) or RoPE on three layers out of four (Llama 4 iRoPE).
- **How far back can a token look?** Full causal (everywhere here) or chunked local plus a few global layers (Llama 4).

The parameter count follows from the config alone. For a decoder with hidden size `C`, `N` layers, `H` query heads, `K` KV heads, head dim `d = C/H`, FFN width `F`, vocab `V`:

- embeddings: `V*C` (tied) or `2*V*C` (untied)
- attention per layer: `2*C*C + 2*C*K*d` (q and o are `CxC`; k and v are `C x K*d`)
- FFN per layer: `3*C*F` (SwiGLU has gate, up and down)
- norms per layer: `2*C`

Applied to real configs:

| model | C | N | H / KV | F | V | tied | formula | published |
|---|---|---|---|---|---|---|---|---|
| Qwen2-0.5B | 896 | 24 | 14 / 2 | 4,864 | 151,936 | yes | 494.0M | 0.49B |
| Llama 3 8B | 4,096 | 32 | 32 / 8 | 14,336 | 128,256 | no | 8.03B | 8B |
| SmolLM2-1.7B | 2,048 | 24 | 32 / 32 | 8,192 | 49,152 | yes | 1.711B | 1.7B |

The formula matching the published number to three digits is the first test of any from-scratch build: if your count is off, your shapes are off.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Stacked bars of where parameters live. Qwen2-0.5B: 136M in embeddings, 358M in 24 layers. One Qwen2 layer: 1.8M attention, 13.1M FFN. Llama 3 8B: 1,051M in embeddings, 6,980M in 32 layers. One Llama 3 layer: 42M attention, 176M FFN.">
<text class="h" x="20" y="22">Where the parameters live</text>
<text class="m" x="20" y="56">Qwen2-0.5B</text>
<rect class="bxa" x="130" y="42" width="94" height="18"/>
<text class="s" x="177" y="55" text-anchor="middle">136M</text>
<rect class="bx" x="224" y="42" width="246" height="18"/>
<text class="s" x="347" y="55" text-anchor="middle">358M</text>
<text class="m" x="20" y="94">Qwen2 layer</text>
<rect class="bxa" x="130" y="80" width="42" height="18"/>
<text class="s" x="151" y="93" text-anchor="middle">1.8M</text>
<rect class="bx" x="172" y="80" width="298" height="18"/>
<text class="s" x="321" y="93" text-anchor="middle">13.1M</text>
<text class="m" x="20" y="132">Llama 3 8B</text>
<rect class="bxa" x="130" y="118" width="45" height="18"/>
<text class="s" x="152" y="131" text-anchor="middle">1.0B</text>
<rect class="bx" x="175" y="118" width="295" height="18"/>
<text class="s" x="322" y="131" text-anchor="middle">7.0B</text>
<text class="m" x="20" y="170">Llama 3 layer</text>
<rect class="bxa" x="130" y="156" width="65" height="18"/>
<text class="s" x="162" y="169" text-anchor="middle">42M</text>
<rect class="bx" x="195" y="156" width="275" height="18"/>
<text class="s" x="332" y="169" text-anchor="middle">176M</text>
<text class="s m" x="20" y="204">Embeddings: 27% of Qwen2-0.5B, 13% of Llama 3 8B.</text>
<text class="s m" x="20" y="222">Inside a layer the FFN holds 81-88% of the weights.</text>
</svg>
<figcaption>A 0.5B model spends a quarter of its parameters on the embedding table; in every model the FFN, not attention, is where the weights are.</figcaption>
</figure>

## 1. Training a small LLM from scratch — Qwen2-0.5B

### The model you are building

From the released config (https://huggingface.co/Qwen/Qwen2-0.5B/blob/main/config.json) and the Qwen2.5-0.5B model card (https://huggingface.co/Qwen/Qwen2.5-0.5B):

| field | value |
|---|---|
| hidden size `C` | 896 |
| layers `N` | 24 |
| query / KV heads | 14 / 2 (GQA, head dim 64) |
| FFN width | 4,864 (SwiGLU) |
| vocab | 151,936 |
| tied embeddings | yes |
| RoPE theta | 1,000,000 |
| RMSNorm eps | 1e-6 |
| context | 32,768 trained; config allows 131,072 with scaling |

The card says it directly: "Architecture: transformers with RoPE, SwiGLU, RMSNorm, Attention QKV bias and tied word embeddings - Number of Parameters: 0.49B - Number of Paramaters (Non-Embedding): 0.36B - Number of Layers: 24 - Number of Attention Heads (GQA): 14 for Q and 2 for KV - Context Length: Full 32,768 tokens".

The arithmetic:

- embedding: 151,936 x 896 = 136.1M (27.5% of the model)
- one layer: attention 1.84M (q 0.80M, k 0.11M, v 0.11M, o 0.80M) + FFN 13.07M + norms 1,792 = 14.91M
- 24 layers: 357.9M
- total: 494.0M = 0.49B, non-embedding 358M = 0.36B

Both numbers land exactly on the card. That is the point of starting here: the smallest real model is still a complete modern one. It has GQA, RoPE, SwiGLU, pre-RMSNorm, QKV bias and tied embeddings. The only things it lacks are MoE and NoPE, which is exactly what Llama 4 adds.

### What Qwen actually did to train it

- **Qwen2:** "All models were pre-trained on a high-quality, large-scale dataset comprising over 7 trillion tokens" (Qwen2 report, https://arxiv.org/abs/2407.10671). "We augmented the context length from 4,096 tokens to 32,768 tokens during the concluding phase of pre-training" and "we modified the base frequency of RoPE from 10,000 to 1,000,000" (same report). It uses "Grouped Query Attention (GQA)... [which] optimizes KV cache usage during inference", plus "SwiGLU... RoPE... QKV bias... RMSNorm... and pre-normalization" (same report).
- **Qwen2.5:** "we have scaled the high-quality pre-training datasets from the previous 7 trillion tokens to 18 trillion tokens" (Qwen2.5 report, https://arxiv.org/abs/2412.15115). "Qwen2.5 employs a two-phase pre-training approach: an initial phase with a 4,096-token context length, followed by an extension phase", again 4,096 -> 32,768 with RoPE base 1e6 via ABF.

Tokens per parameter: 18e12 / 0.494e9 = 36,400. Chinchilla's compute-optimal point is about 20 (https://arxiv.org/abs/2203.15556), so Qwen2.5-0.5B is trained ~1,800x past it. That is deliberate: training is paid once, inference is paid forever, so small models are overtrained.

### Your own run

You do not need 18T tokens to learn the loop. A sane first run:

- **Data:** TinyStories (https://arxiv.org/abs/2305.07759) for the first 100M tokens, then FineWeb-Edu or Cosmopedia for a general mix.
- **Budget:** 2B tokens is `6 * 0.494e9 * 2e12 = 5.9e18` FLOPs (`C ≈ 6ND`, Chinchilla). At the ~400 TFLOPs/GPU that Llama 3 reports on H100s (38-43% MFU, https://arxiv.org/abs/2407.21783) that is about 4 GPU-hours. On a single consumer card, plan a day.
- **Batch:** 0.5M tokens per step (e.g. 32 sequences x 4,096 tokens x 4 accumulation steps) -> 4,000 steps for 2B tokens.
- **Optimizer:** AdamW, peak LR 6e-4 (nanoGPT's default for 124M, https://github.com/karpathy/nanoGPT/blob/master/train.py), warmup 2,000 steps, cosine decay to 10%, weight decay 0.1, gradient clip 1.0, bf16 autocast with fp32 master weights.
- **Schedule sanity:** if the loss is not below 3.0 nats after 100M tokens on TinyStories, something is wrong with the mask, the shift or the LR.

### Traps specific to Qwen2

- **The vocab is enormous for the model.** 151,936 x 896 is 27.5% of all parameters. If you train your own tokenizer, 32K (TinyLlama) or 49K (SmolLM2) spends far less on the table and buys you layers instead.
- **QKV bias is real.** Qwen2's `q_proj`, `k_proj` and `v_proj` all have `bias=True` (transformers `modeling_qwen2.py`), while Llama's do not. Drop the biases and released weights will not load.
- **head_dim is 64, not 128.** It is `896 / 14`, derived, not stored in the config. Hard-coding 128 is a classic shape bug.
- **Tied embeddings.** The lm head is the embedding matrix transposed; do not allocate a second 136M matrix.
- **RoPE theta is 1e6**, not the Llama-style 10k or 500k.
- **KV cache:** `2 (K,V) * 24 layers * 2 heads * 64 dim * 2 bytes = 12 KB/token`, so 384 MB at 32K. With plain MHA (14 KV heads) it would be 86 KB/token, seven times more. That is the whole reason GQA exists.

## 2. Llama 3 from scratch — training code walkthrough

### The config

From https://huggingface.co/NousResearch/Meta-Llama-3-8B/blob/main/config.json (the released gated repo has the same values) and Table 3 of the Llama 3 paper:

| field | 8B |
|---|---|
| layers | 32 |
| hidden | 4,096 |
| query / KV heads | 32 / 8 (head dim 128) |
| FFN | 14,336 (SwiGLU) |
| vocab | 128,256 |
| tied | no |
| RoPE theta | 500,000 |
| RMSNorm eps | 1e-5 |
| peak LR | 3e-4 |

Parameters: 8.03B = 6.98B in the 32 layers + 2 x 525M for the untied embedding and head.

### Step 0: tokenizer

"We use a vocabulary with 128K tokens. Our token vocabulary combines 100K tokens from the tiktoken tokenizer with 28K additional tokens to better support non-English languages... improves compression rates on a sample of English data from 3.17 to 3.94 characters per token" (Llama 3 paper). The same text costs ~24% fewer tokens than under Llama 2's tokenizer, which is free compute.

### Step 1: data loader

- Pack documents into `T = 8,192`, append EOS between documents.
- Mask attention across documents inside one packed sequence. The paper: "We use an attention mask that prevents self-attention between different documents within the same sequence."
- A global batch of 4M tokens is 512 sequences of 8,192. On 8 GPUs that is 64 per GPU; micro-batch 8 needs 8 gradient-accumulation steps.
- `ids` are int64 `(B,T)`; the embedding makes `(B,T,4096)`.

### Step 2: the block

- pre-norm RMSNorm (eps 1e-5): `x * rsqrt(mean(x^2) + eps) * w`
- GQA: `q (B,T,32,128)`, `k` and `v (B,T,8,128)`. `repeat_kv` turns 8 KV heads into 32 query heads by repeating each 4 times (transformers `repeat_kv`). The score tensor is `(B,32,T,T)`: at `T=8192` that is 8.6e9 values per batch element, which is why real code uses FlashAttention instead of materializing it.
- RoPE with theta 500,000 applied to q and k.
- SwiGLU: `down(silu(gate(x)) * up(x))`, `F=14336`.
- no biases anywhere, residual add after each sub-block.

### Step 3: loss

- untied lm head `(4096, 128256)`.
- Logits are `(B,T,V)`: for `B=8, T=8192` that is 8.4e9 values, 16.8 GB in bf16 and 33.6 GB in fp32. Real code chunks the cross-entropy over the token dimension (torchtitan's Llama 3 recipe wraps it in `ChunkedLossWrapper`) or uses a fused CE kernel.
- Shift: `logits[:, :-1]` against `ids[:, 1:]`; ignore padding with `-100`.

### Step 4: backward and accumulation

- Divide the loss by the accumulation steps *before* `backward`, otherwise the gradient is `accum` times too large.
- bf16 autocast for the matmuls, fp32 master weights and optimizer states.

### Step 5: optimizer and schedule

- AdamW, betas (0.9, 0.95), weight decay 0.1, eps 1e-8, grad clip 1.0.
- Llama 3 405B: "AdamW with a peak learning rate of 8e-5, a linear warm up of 8,000 steps, and a cosine learning rate schedule decaying to 8e-7 over 1,200,000 steps" with batch "4M tokens and sequences of length 4,096", doubled to 8M x 8,192 tokens, then 16M (paper).
- The 8B uses 3e-4 (Table 3), torchtitan's Llama 3 8B recipe also uses `AdamW(lr=3e-4)`.

### Step 6: parallelism

The 405B run is the full picture: "4D parallelism... combines tensor parallelism (TP), pipeline parallelism (PP), context parallelism (CP), and data parallelism (DP)" plus FSDP, on "up to 16K H100 GPUs", with "an overall BF16 Model FLOPs Utilization (MFU) of 38-43%" (paper). FSDP shards parameters, gradients and optimizer states; TP splits matrices inside a layer; PP splits layers into stages; CP splits the sequence.

### Step 7: long context and annealing

"We increased context length gradually in six stages, starting from the original 8K context window and ending in the final 128K context window. This long-context pre-training stage was performed using approximately 800B training tokens" and "During pre-training on the final 40M tokens, we linearly annealed the learning rate to 0" (paper).

### Step 8: what the run cost and ate

- about 15T multilingual tokens, 3.8e25 FLOPs for the 405B.
- final mix: "roughly 50% of tokens corresponding to general knowledge, 25% of mathematical and reasoning tokens, 17% code tokens, and 8% multilingual tokens" (paper).
- 8B: 15e12 / 8.03e9 = 1,870 tokens per parameter, ~93x Chinchilla's 20.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Optimizer memory bars. A 0.5B model needs 7.9 GB of weights, gradients, fp32 master weights and Adam moments. An 8B model needs 128 GB, past the 80 GB line of one H100.">
<text class="h" x="20" y="22">Optimizer states dominate memory</text>
<text class="m" x="20" y="56">Qwen2-0.5B</text>
<rect class="bxa" x="130" y="42" width="2" height="24"/>
<rect class="bxo" x="132" y="42" width="2" height="24"/>
<rect class="bxw" x="134" y="42" width="5" height="24"/>
<rect class="bx" x="139" y="42" width="5" height="24"/>
<rect class="bx dash" x="144" y="42" width="5" height="24"/>
<text class="s m" x="155" y="58">7.9 GB</text>
<text class="m" x="20" y="96">Llama 3 8B</text>
<rect class="bxa" x="130" y="82" width="34" height="24"/>
<text class="s" x="147" y="98" text-anchor="middle">16</text>
<rect class="bxo" x="164" y="82" width="34" height="24"/>
<text class="s" x="181" y="98" text-anchor="middle">16</text>
<rect class="bxw" x="198" y="82" width="68" height="24"/>
<text class="s" x="232" y="98" text-anchor="middle">32</text>
<rect class="bx" x="266" y="82" width="68" height="24"/>
<text class="s" x="300" y="98" text-anchor="middle">32</text>
<rect class="bx dash" x="334" y="82" width="69" height="24"/>
<text class="s" x="368" y="98" text-anchor="middle">32</text>
<text class="s m" x="410" y="98">GB</text>
<path class="lw dash" d="M300,36 V116"/>
<text class="s wa" x="304" y="116">80 GB</text>
<path class="ln" d="M130,120 H470"/>
<text class="s m" x="130" y="136" text-anchor="middle">0</text>
<text class="s m" x="215" y="136" text-anchor="middle">40</text>
<text class="s m" x="300" y="136" text-anchor="middle">80</text>
<text class="s m" x="385" y="136" text-anchor="middle">120</text>
<text class="s m" x="470" y="136" text-anchor="middle">160 GB</text>
<rect class="bxa" x="20" y="158" width="16" height="12"/><text class="s m" x="42" y="168">weights bf16</text>
<rect class="bxo" x="170" y="158" width="16" height="12"/><text class="s m" x="192" y="168">grads bf16</text>
<rect class="bxw" x="300" y="158" width="16" height="12"/><text class="s m" x="322" y="168">master fp32</text>
<rect class="bx" x="20" y="180" width="16" height="12"/><text class="s m" x="42" y="190">Adam m</text>
<rect class="bx dash" x="170" y="180" width="16" height="12"/><text class="s m" x="192" y="190">Adam v</text>
<text class="s m" x="300" y="190">16 bytes per parameter</text>
</svg>
<figcaption>Weights are only a quarter of training memory: an 8B model needs 128 GB of states, so it cannot train on one 80 GB H100 without sharding.</figcaption>
</figure>

### The other half: inference from scratch

naklecha's llama3-from-scratch (https://github.com/naklecha/llama3-from-scratch) is the best-known Llama 3 walkthrough and it is **inference**, not training: it loads Meta's `consolidated.00.pth` one tensor at a time, then implements tokenizer, RMSNorm, RoPE, GQA (with `repeat_interleave`), SwiGLU and the KV cache, printing shapes at every step (`17 x 4096` embeddings and so on). Read it for the forward pass, then come back here for the loop: training only adds a loss, a backward and an optimizer.

### Code: one training step

```python
for step in range(steps):
    for g in opt.param_groups:
        g["lr"] = warmup_cosine(step)       # peak 6e-4, cosine to 10%
    opt.zero_grad(set_to_none=True)
    for _ in range(accum):                  # 32 x 4096 = 0.5M tokens
        ids, y = next(batch)
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(ids)            # (B, T, V)
            loss = chunked_ce(logits, y) / accum
        loss.backward()
    clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
```

## 3. Llama 4 from scratch ⭐

### What changes from Llama 3

The blog (https://ai.meta.com/blog/llama-4-multimodal-intelligence/) names the four: a MoE architecture, iRoPE attention, early-fusion multimodality, and a training stack with FP8, MetaP and distillation from Llama 4 Behemoth. The last one is why Llama 4 Scout (17B active) beats much bigger dense models.

### The config

| | Scout | Maverick |
|---|---|---|
| layers | 48 | 48 |
| hidden | 5,120 | 5,120 |
| query / KV heads | 40 / 8 (head dim 128) | 40 / 8 |
| experts | 16 | 128 |
| MoE layers | all 48 | every other layer |
| shared expert width | 16,384 | 16,384 |
| routed expert width | 8,192 | 8,192 |
| vocab | 202,048 | 202,048 |
| active / total | 17B / 109B | 17B / 400B |
| context | 10M | 1M |
| pretraining tokens | ~40T | ~22T |

The model card (https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md) says "Llama 4 Scout (17Bx16E)... 17B (Activated) 109B (Total)... 10M" and "Llama 4 Maverick (17Bx128E)... 17B (Activated) 400B (Total)... 1M", pretrained on "~40 trillion tokens" and "~22 trillion tokens".

### Step 1: the MoE block

From Meta's reference implementation (`models/llama4/moe.py` in llama-models):

- router logits: `x (a, D) @ W (D, E)` -> `(a, E)`
- keep the top 1: `topk(k=1)`, all other logits set to `-inf`
- `router_scores = torch.sigmoid(router_scores)` — sigmoid, not softmax
- gather the token into its expert's bucket and multiply by the score
- experts are stored as `(E, D, F)`, so the compute is a batched `bmm`: `silu(bmm(x, w1)) * bmm(x, w3)` then `bmm(..., w2)`
- `out_aD.scatter_add_(0, index, routed_out)` puts each result back at its token position
- add the shared expert: `out = self.shared_expert(x) + routed_out`

The blog: "MoE layers use 128 routed experts and a shared expert. Each token is sent to the shared expert and also to one of the 128 routed experts. As a result, while all parameters are stored in memory, only a subset of the total parameters are activated."

Why top-1: per-token FLOPs stay near a 17B dense model, while capacity grows with the number of experts. The cost moves to memory and communication (expert parallelism needs all-to-all).

One implementation detail worth seeing: the reference code routes `self.experts(routed_in_EG_D.detach())`. The router score still carries gradient, but the expert input does not, in that implementation.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Six tokens routed top-1 to three of twelve experts: t0, t2 and t5 to e5, t1 and t4 to e0, t3 to e12. The shared expert receives every token.">
<defs><marker id="r327c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Top-1 routing, plus a shared expert</text>
<rect class="bx" x="20" y="40" width="50" height="26" rx="4"/><text class="s mono" x="45" y="57" text-anchor="middle">t0</text>
<rect class="bx" x="78" y="40" width="50" height="26" rx="4"/><text class="s mono" x="103" y="57" text-anchor="middle">t1</text>
<rect class="bx" x="136" y="40" width="50" height="26" rx="4"/><text class="s mono" x="161" y="57" text-anchor="middle">t2</text>
<rect class="bx" x="194" y="40" width="50" height="26" rx="4"/><text class="s mono" x="219" y="57" text-anchor="middle">t3</text>
<rect class="bx" x="252" y="40" width="50" height="26" rx="4"/><text class="s mono" x="277" y="57" text-anchor="middle">t4</text>
<rect class="bx" x="310" y="40" width="50" height="26" rx="4"/><text class="s mono" x="335" y="57" text-anchor="middle">t5</text>
<path class="ln" d="M45,66 V78" marker-end="url(#r327c)"/>
<path class="ln" d="M103,66 V78" marker-end="url(#r327c)"/>
<path class="ln" d="M161,66 V78" marker-end="url(#r327c)"/>
<path class="ln" d="M219,66 V78" marker-end="url(#r327c)"/>
<path class="ln" d="M277,66 V78" marker-end="url(#r327c)"/>
<path class="ln" d="M335,66 V78" marker-end="url(#r327c)"/>
<text class="s ac" x="45" y="92" text-anchor="middle">e5</text>
<text class="s ac" x="103" y="92" text-anchor="middle">e0</text>
<text class="s ac" x="161" y="92" text-anchor="middle">e5</text>
<text class="s ac" x="219" y="92" text-anchor="middle">e12</text>
<text class="s ac" x="277" y="92" text-anchor="middle">e0</text>
<text class="s ac" x="335" y="92" text-anchor="middle">e5</text>
<rect class="bxa" x="20" y="110" width="120" height="70" rx="5"/>
<text class="s" x="80" y="128" text-anchor="middle">expert e5</text>
<rect class="bx" x="30" y="136" width="30" height="24"/><text class="s mono" x="45" y="153" text-anchor="middle">t0</text>
<rect class="bx" x="65" y="136" width="30" height="24"/><text class="s mono" x="80" y="153" text-anchor="middle">t2</text>
<rect class="bx" x="100" y="136" width="30" height="24"/><text class="s mono" x="115" y="153" text-anchor="middle">t5</text>
<rect class="bxa" x="155" y="110" width="120" height="70" rx="5"/>
<text class="s" x="215" y="128" text-anchor="middle">expert e0</text>
<rect class="bx" x="165" y="136" width="30" height="24"/><text class="s mono" x="180" y="153" text-anchor="middle">t1</text>
<rect class="bx" x="200" y="136" width="30" height="24"/><text class="s mono" x="215" y="153" text-anchor="middle">t4</text>
<rect class="bxa" x="290" y="110" width="120" height="70" rx="5"/>
<text class="s" x="350" y="128" text-anchor="middle">expert e12</text>
<rect class="bx" x="300" y="136" width="30" height="24"/><text class="s mono" x="315" y="153" text-anchor="middle">t3</text>
<rect class="bxo" x="20" y="205" width="390" height="36" rx="5"/>
<text class="s" x="215" y="228" text-anchor="middle">shared expert (16,384 wide): every token, always on</text>
<text class="s m" x="20" y="266">score = sigmoid of the chosen logit; the rest are -inf</text>
<text class="s m" x="20" y="286">load imbalance is what the 0.001 router aux loss fights</text>
</svg>
<figcaption>Each token pays for one routed expert and the shared one; the router only decides which bucket, so capacity grows without per-token FLOPs.</figcaption>
</figure>

### Step 2: iRoPE

"iRoPE" is interleaved RoPE. In the config, `no_rope_layers` is a list of 48 flags repeating `1,1,1,0`: three layers with RoPE, then one without. Meta's code makes the intent explicit:

```python
self.is_nope_layer = args.nope_layer_interval is not None and (layer_id + 1) % args.nope_layer_interval == 0
use_rope = not self.is_nope_layer
```

Then three things differ by layer type:

- **Mask.** "The iRoPE architecture uses global attention mask for NoPE layers or if chunked local attention is not used" (comment in `model.py`). RoPE layers get `create_chunked_attention_mask(seq_len, attention_chunk_size)` with `attention_chunk_size = 8192`: a token attends only inside its own 8K block. NoPE layers attend to everything in the past.
- **QK-norm.** Applied only when `use_qk_norm and use_rope`. Scout sets `use_qk_norm: true`, Maverick `false`.
- **Attention temperature.** Only on NoPE layers: `scale = 1 + attn_scale * log(floor((pos + 1) / floor_scale) + 1)`, with `attn_scale = 0.1` and `floor_scale = 8192` in the config. The code cites https://arxiv.org/abs/2501.19399 (Scalable-Softmax). It is applied to `q` at inference, so long positions get a sharper attention distribution without touching short ones.

Why this works: RoPE injects position, and position-based attention degrades past the trained length. NoPE layers have no position term to extrapolate, so they carry long-range information; the RoPE layers, which are most layers, handle local order inside an 8K chunk. The 3:1 ratio keeps most layers on the cheap chunked path.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Eight layers alternate three RoPE layers and one NoPE layer. The mask of a RoPE layer is block diagonal in chunks of four: each token sees only its own chunk. The mask of a NoPE layer is the full causal lower triangle.">
<text class="h" x="20" y="22">iRoPE: three RoPE layers, then one without</text>
<rect class="bxa" x="20" y="34" width="50" height="32" rx="4"/><text class="s" x="45" y="54" text-anchor="middle">RoPE</text>
<rect class="bxa" x="75" y="34" width="50" height="32" rx="4"/><text class="s" x="100" y="54" text-anchor="middle">RoPE</text>
<rect class="bxa" x="130" y="34" width="50" height="32" rx="4"/><text class="s" x="155" y="54" text-anchor="middle">RoPE</text>
<rect class="bxw" x="185" y="34" width="50" height="32" rx="4"/><text class="s" x="210" y="54" text-anchor="middle">NoPE</text>
<rect class="bxa" x="240" y="34" width="50" height="32" rx="4"/><text class="s" x="265" y="54" text-anchor="middle">RoPE</text>
<rect class="bxa" x="295" y="34" width="50" height="32" rx="4"/><text class="s" x="320" y="54" text-anchor="middle">RoPE</text>
<rect class="bxa" x="350" y="34" width="50" height="32" rx="4"/><text class="s" x="375" y="54" text-anchor="middle">RoPE</text>
<rect class="bxw" x="405" y="34" width="50" height="32" rx="4"/><text class="s" x="430" y="54" text-anchor="middle">NoPE</text>
<text class="s m" x="45" y="80" text-anchor="middle">0</text>
<text class="s m" x="100" y="80" text-anchor="middle">1</text>
<text class="s m" x="155" y="80" text-anchor="middle">2</text>
<text class="s m" x="210" y="80" text-anchor="middle">3</text>
<text class="s m" x="265" y="80" text-anchor="middle">4</text>
<text class="s m" x="320" y="80" text-anchor="middle">5</text>
<text class="s m" x="375" y="80" text-anchor="middle">6</text>
<text class="s m" x="430" y="80" text-anchor="middle">7</text>
<text class="s" x="108" y="116" text-anchor="middle">RoPE layer: chunked, 8K</text>
<text class="s" x="348" y="116" text-anchor="middle">NoPE layer: global</text>
<rect class="fa" x="60" y="140" width="12" height="12"/>
<rect class="fa" x="60" y="152" width="12" height="12"/>
<rect class="fa" x="72" y="152" width="12" height="12"/>
<rect class="fa" x="60" y="164" width="12" height="12"/>
<rect class="fa" x="72" y="164" width="12" height="12"/>
<rect class="fa" x="84" y="164" width="12" height="12"/>
<rect class="fa" x="60" y="176" width="12" height="12"/>
<rect class="fa" x="72" y="176" width="12" height="12"/>
<rect class="fa" x="84" y="176" width="12" height="12"/>
<rect class="fa" x="96" y="176" width="12" height="12"/>
<rect class="fa" x="108" y="188" width="12" height="12"/>
<rect class="fa" x="108" y="200" width="12" height="12"/>
<rect class="fa" x="120" y="200" width="12" height="12"/>
<rect class="fa" x="108" y="212" width="12" height="12"/>
<rect class="fa" x="120" y="212" width="12" height="12"/>
<rect class="fa" x="132" y="212" width="12" height="12"/>
<rect class="fa" x="108" y="224" width="12" height="12"/>
<rect class="fa" x="120" y="224" width="12" height="12"/>
<rect class="fa" x="132" y="224" width="12" height="12"/>
<rect class="fa" x="144" y="224" width="12" height="12"/>
<rect class="gr" x="60" y="140" width="96" height="96"/>
<path class="gr" d="M72,140 V236"/>
<path class="gr" d="M60,152 H156"/>
<path class="gr" d="M84,140 V236"/>
<path class="gr" d="M60,164 H156"/>
<path class="gr" d="M96,140 V236"/>
<path class="gr" d="M60,176 H156"/>
<path class="gr" d="M108,140 V236"/>
<path class="gr" d="M60,188 H156"/>
<path class="gr" d="M120,140 V236"/>
<path class="gr" d="M60,200 H156"/>
<path class="gr" d="M132,140 V236"/>
<path class="gr" d="M60,212 H156"/>
<path class="gr" d="M144,140 V236"/>
<path class="gr" d="M60,224 H156"/>
<rect class="fa" x="300" y="140" width="12" height="12"/>
<rect class="fa" x="300" y="152" width="12" height="12"/>
<rect class="fa" x="312" y="152" width="12" height="12"/>
<rect class="fa" x="300" y="164" width="12" height="12"/>
<rect class="fa" x="312" y="164" width="12" height="12"/>
<rect class="fa" x="324" y="164" width="12" height="12"/>
<rect class="fa" x="300" y="176" width="12" height="12"/>
<rect class="fa" x="312" y="176" width="12" height="12"/>
<rect class="fa" x="324" y="176" width="12" height="12"/>
<rect class="fa" x="336" y="176" width="12" height="12"/>
<rect class="fa" x="300" y="188" width="12" height="12"/>
<rect class="fa" x="312" y="188" width="12" height="12"/>
<rect class="fa" x="324" y="188" width="12" height="12"/>
<rect class="fa" x="336" y="188" width="12" height="12"/>
<rect class="fa" x="348" y="188" width="12" height="12"/>
<rect class="fa" x="300" y="200" width="12" height="12"/>
<rect class="fa" x="312" y="200" width="12" height="12"/>
<rect class="fa" x="324" y="200" width="12" height="12"/>
<rect class="fa" x="336" y="200" width="12" height="12"/>
<rect class="fa" x="348" y="200" width="12" height="12"/>
<rect class="fa" x="360" y="200" width="12" height="12"/>
<rect class="fa" x="300" y="212" width="12" height="12"/>
<rect class="fa" x="312" y="212" width="12" height="12"/>
<rect class="fa" x="324" y="212" width="12" height="12"/>
<rect class="fa" x="336" y="212" width="12" height="12"/>
<rect class="fa" x="348" y="212" width="12" height="12"/>
<rect class="fa" x="360" y="212" width="12" height="12"/>
<rect class="fa" x="372" y="212" width="12" height="12"/>
<rect class="fa" x="300" y="224" width="12" height="12"/>
<rect class="fa" x="312" y="224" width="12" height="12"/>
<rect class="fa" x="324" y="224" width="12" height="12"/>
<rect class="fa" x="336" y="224" width="12" height="12"/>
<rect class="fa" x="348" y="224" width="12" height="12"/>
<rect class="fa" x="360" y="224" width="12" height="12"/>
<rect class="fa" x="372" y="224" width="12" height="12"/>
<rect class="fa" x="384" y="224" width="12" height="12"/>
<rect class="gr" x="300" y="140" width="96" height="96"/>
<path class="gr" d="M312,140 V236"/>
<path class="gr" d="M300,152 H396"/>
<path class="gr" d="M324,140 V236"/>
<path class="gr" d="M300,164 H396"/>
<path class="gr" d="M336,140 V236"/>
<path class="gr" d="M300,176 H396"/>
<path class="gr" d="M348,140 V236"/>
<path class="gr" d="M300,188 H396"/>
<path class="gr" d="M360,140 V236"/>
<path class="gr" d="M300,200 H396"/>
<path class="gr" d="M372,140 V236"/>
<path class="gr" d="M300,212 H396"/>
<path class="gr" d="M384,140 V236"/>
<path class="gr" d="M300,224 H396"/>
<text class="s m" x="20" y="266">Eight tokens, chunk = 4: filled = token i may look at token j.</text>
<text class="s m" x="20" y="286">NoPE needs no position signal, so it can attend everywhere.</text>
</svg>
<figcaption>The RoPE layers stay local (block diagonal), the NoPE layers stay global (full triangle), and every fourth layer is the global one.</figcaption>
</figure>

### Step 3: the training stack

- **FP8:** "using FP8 precision... while pre-training our Llama 4 Behemoth model using FP8 and 32K GPUs, we achieved 390 TFLOPs/GPU" (blog).
- **MetaP:** "a new training technique... that allows us to reliably set critical model hyper-parameters such as per-layer learning rates and initialization scales" and these "transfer well across different values of batch size, model width, depth, and training tokens" (blog). This is how they tuned a 2T-parameter teacher with small runs.
- **Data:** "more than 30 trillion tokens" in the mixture, 200 languages, "over 100 with over 1 billion tokens each" (blog).
- **Distillation:** "We codistilled the Llama 4 Maverick model from Llama 4 Behemoth as a teacher model... a novel distillation loss function that dynamically weights the soft and hard targets" (blog).
- **Cost:** 5.0M GPU-hours for Scout and 2.38M for Maverick on H100-80GB (model card).
- **Cross-check:** `6 * 17e9 active * 40e12 = 4.1e24` FLOPs. At the 390 TFLOPs/GPU Meta reports, that is ~2.9M GPU-hours, against 5.0M reported. The gap is the usual one: MFU under 100%, multimodal data, and long-context mid-training. The formula gives a lower bound, not a bill.

### Step 4: building it yourself on one GPU

FareedKhan-dev/train-llama4 (https://github.com/FareedKhan-dev/train-llama4) is a full notebook that builds a Llama-4-style MoE from scratch (RoPE, RMSNorm, attention, router, experts, causal mask, loss, generation) and trains a 2.2M-parameter model on Tiny Shakespeare, character-level, on a T4. It is four orders of magnitude smaller than Scout, but the code is the same shape. Scaling up changes the data, the batch size, the precision and the parallelism; it does not change the block.

### Traps specific to Llama 4

- **Vocab 202,048**, not Llama 3's 128,256.
- **Top-1 with sigmoid.** A softmax over all experts is wrong; the config keeps only the chosen logit.
- **Two FFN widths.** Routed experts are 8,192 wide, the shared expert 16,384.
- **Do not apply RoPE to NoPE layers.** The easy bug is a single `apply_rope` call for every layer.
- **Chunked mask only on RoPE layers.** NoPE layers must see the whole past.
- **QK-norm only on RoPE layers** (and only if the model has it).
- **Attention temperature is inference-time and NoPE-only.**
- **Experts are one tensor `(E, D, F)`**, so the forward is `bmm`, never a Python loop over experts.
- **Router aux loss** is 0.001 in the config; without it, top-1 routing collapses onto a few experts.

## The build order that works

1. **Config and shapes.** Instantiate, run one batch, assert the parameter count against the formula and the published number.
2. **Overfit one batch.** Loss must go to ~0. If it does not, the bug is in the mask, the shift or the optimizer.
3. **Short real run.** 100M tokens, held-out loss in bits/token, compare with a small baseline.
4. **Scale data before scale.** Most "my model is dumb" problems are data problems.
5. **Long context last.** RoPE scaling, chunked masks and cache management only matter once short context works.
6. **Post-train after the base is good.** SFT and preference tuning cannot fix a bad base.

## What is still missing

- No end-to-end run here: these notes read the configs and code, they do not train a checkpoint.
- Quantization and serving (llama.cpp, vLLM) are a different topic.
- The next item, 328 "The converged decoder block", is the natural continuation: the block these three share.

## Next targets

- 328 The converged decoder block (09 > Architecture & Model Families).
