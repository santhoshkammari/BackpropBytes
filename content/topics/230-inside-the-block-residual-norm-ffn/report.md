# 230 — Inside the block: residual stream, norm, FFN

**Part:** 06 Sequence Models & Transformers > The Transformer
**Status:** done
**Started:** 2026-12-21
**Method:** Primary sources → cross-check → hand arithmetic → report

## What we are looking at

A Transformer is one block repeated N times. The block has two sublayers: attention, which mixes information across token positions, and the feed-forward network (FFN, also called MLP), which transforms each position on its own. Around them sits the residual stream, a single `d_model`-wide vector per token that every sublayer reads from and writes back into, plus normalization layers that keep that stream well-scaled.

The wiring choices are not cosmetic. Where the norm sits decides whether a 96-layer stack trains without a learning-rate warmup; the FFN width decides where two-thirds of the parameters live; the causal mask decides what a decoder may look at and whether a KV cache is valid. This note covers each piece, then assembles the encoder and decoder blocks and counts the parameters.

Terminology: FFN = MLP = "feed-forward" = two linear layers with a nonlinearity between them, applied position-wise.

## 1. The residual stream is the backbone

A residual connection is `x + f(x)` instead of `f(x)`. He et al. introduced it for very deep CNNs: a plain 20-layer net had *higher training* error than a 20-layer-shallower one, and the cause was not overfitting but optimization difficulty ("degradation"). With `x + f(x)`, the added layers can always learn to output zero and leave the identity, so the deeper model is at least as expressive as the shallower one and gradients have a short path back (He et al. 2016: https://arxiv.org/abs/1512.03385).

A Transformer takes this to the extreme. In Elhage et al.'s framing, there is one residual stream of width `d_model` per token, and **every** component reads from it and writes to it by addition:

> "All components of a transformer (the token embedding, attention heads, MLP layers, and unembedding) communicate with each other by reading and writing to different subspaces of the residual stream."

(Elhage et al. 2021, *A Mathematical Framework for Transformer Circuits*: https://transformer-circuits.pub/2021/framework/index.html)

So layer `l` computes `x_l = x_{l-1} + attn_l(...) + ffn_l(...)`. Two consequences:

- **The stream is a sum.** Ignoring norms for a moment, the final vector is the token embedding plus every sublayer's output. The order of the additions does not matter for the total, but the order does matter for what each sublayer *reads*, because it sees only the partial sum built so far.
- **The stream is the only road between layers.** Attention heads and MLPs never talk directly; they write into the stream and later layers read it back out. That is why "path" analyses (virtual weights = products of matrices along a path) work at all.

The shapes make this concrete: `x` is `(B, T, d_model)` and every sublayer returns exactly `(B, T, d_model)` so it can be added. Nothing is concatenated; everything is summed into the same lanes.

Evidence that the stream is meaningful at every depth: the *logit lens* (nostalgebraist 2020: https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) applies the final norm and unembedding to intermediate residual states and gets sensible next-token distributions, which get sharper with depth. The model is refining one running answer, not computing something only at the last layer.

```mermaid
flowchart TB
  E["token embedding"] --> S["residual stream x (B, T, d)"]
  S --> A1["attention sublayer"]
  A1 --> S2["x = x + attn(...)"]
  S2 --> F1["FFN sublayer"]
  F1 --> S3["x = x + ffn(...)"]
  S3 --> N["next block ..."]
  N --> L["final LN"]
  L --> U["unembedding -> logits"]
```

## 2. LayerNorm: what it actually computes

LayerNorm (Ba, Kiros & Hinton 2016: https://arxiv.org/abs/1607.06450) normalizes each example across its **feature** dimension, not across the batch:

```
mu    = mean(x)                    over d features
var   = mean((x - mu)^2)            over d features
y     = gamma * (x - mu) / sqrt(var + eps) + beta
```

`gamma` and `beta` are learned per-feature scale and shift. For a Transformer, "example" means one token vector, so every token computes its own mean and variance from its own `d_model` numbers, independently of every other token and of the batch size. That is why it works at batch size 1 and why it does not leak information across positions (unlike BatchNorm, whose statistics mix the batch).

Properties worth knowing:

- It is invariant to shifting all features by a constant and to positive rescaling, before the gain: `LN(x + c·1) = LN(x)`. It removes the mean and sets the variance to 1, then `gamma`/`beta` put back whatever scale the model wants.
- Cost is O(d) per token (two reductions), negligible next to the O(d²) matmuls around it.
- `eps` (1e-5 or 1e-6 typically) only matters when the variance is near zero.

In a residual stack, the norm is the volume knob: the stream keeps accumulating additions, so its magnitude would drift upward with depth if nothing re-normalized it.

## 3. Where the norm goes: post-norm → pre-norm

The original Transformer (Vaswani et al. 2017: https://arxiv.org/abs/1706.03762) put the norm **after** the residual add:

```
post-norm:   x = LN(x + sublayer(x))
```

and trained with the famous warmup: the learning rate rises linearly for 4000 steps and then decays, with Adam `beta2 = 0.98`. Warmup is not a detail; post-norm Transformers diverge or train badly without it.

Why? At initialization, each post-norm block adds its output to the stream and then renormalizes. The gradient of the loss with respect to early-layer parameters passes through a product of per-block Jacobians, and the expected gradient norm grows with depth. Early updates are therefore large, and warmup keeps them small until the weights settle.

Xiong et al. (2020: https://arxiv.org/abs/2002.04745) made this precise. They analyze the gradient norm at initialization and show that for the **pre-norm** architecture it is bounded independently of the number of layers, while for post-norm it grows with depth. Hence warmup is needed for post-norm and can be removed for pre-norm. They also derive an initialization for post-norm that recovers most of the gap.

The pre-norm block moves the norm inside the residual branch:

```
pre-norm:    x = x + sublayer(LN(x))
```

Now the residual path is a clean identity: gradient flows straight from the loss to the embedding through the sum, and the sublayer sees a normalized input regardless of how large the stream has grown. The price is that the stream itself is never normalized, so a **final** `LN` is added after the last block, before the unembedding.

The historical split: the original Transformer and BERT use post-norm; GPT-2 onward and essentially every modern LLM use pre-norm, usually with RMSNorm.

```mermaid
flowchart LR
  subgraph POST["post-norm (2017)"]
    X1["x"] --> A1["sublayer"]
    X1 --> AD1(("+"))
    A1 --> AD1
    AD1 --> N1["LN"]
    N1 --> Y1["x'"]
  end
  subgraph PRE["pre-norm (modern)"]
    X2["x"] --> N2["LN"]
    N2 --> A2["sublayer"]
    X2 --> AD2(("+"))
    A2 --> AD2
    AD2 --> Y2["x'"]
  end
```

## 4. Norm variants that stuck

**RMSNorm** (Zhang & Sennrich 2019: https://arxiv.org/abs/1910.07467) drops mean-centering and the bias:

```
y = x / sqrt(mean(x^2) + eps) * gamma
```

The argument is that re-centering invariance is dispensable: the scale of the vector is what matters for optimization, and the mean subtraction costs a reduction plus a broadcast. RMSNorm keeps the per-token, batch-independent behavior, has one gain vector instead of gain+bias, and is cheaper. LLaMA uses it (Touvron et al. 2023: https://arxiv.org/abs/2302.13971), as do most models after it.

**Sandwich norm** puts a norm on both the sublayer input and the block output: `x = LN(x + sublayer(LN(x)))`. It keeps pre-norm's clean gradient path but re-normalizes what the next block reads. Several deep or multimodal stacks use this pattern.

**DeepNorm** (Wang et al. 2022, *DeepNet*: https://arxiv.org/abs/2203.00555) goes back toward post-norm but scales the residual up and the sublayer down at init:

```
x = LN(alpha * x + sublayer(x))     alpha > 1, sublayer weights scaled by beta at init
```

The paper derives `alpha` and `beta` theoretically and trains a 1000-layer Transformer with it. The intuition: a large `alpha` keeps the identity path dominant (pre-norm-like stability), while the norm after the add gives post-norm's stronger reshaping.

The lesson across all of them: the norm is cheap, and its *placement relative to the residual add* matters more than which normalization formula you pick.

## 5. FFN: expand, filter, contract

The feed-forward sublayer is applied to each position independently:

```
FFN(x) = W2 * act(W1 * x + b1) + b2
W1: (d_ff, d_model)     W2: (d_model, d_ff)
```

It first expands `d_model` to `d_ff`, applies a nonlinearity, then projects back. The original Transformer used `d_ff = 4 * d_model` (2048 vs 512) with ReLU. BERT, GPT-2 and GPT-3 use GELU. LLaMA and PaLM use SwiGLU.

Why `d_ff = 4d`? It is a simple round ratio that gives the nonlinearity room to work in a wider space. It is not sacred, but it sets the parameter bill:

```
attention: 4 * d^2                (W_Q, W_K, W_V, W_O, each d x d)
FFN:       2 * d * d_ff           (W1 and W2, ignoring biases)
at d_ff=4d: 8 * d^2
block:     12 * d^2   ->   FFN is 8/12 = 2/3 of the block
```

That 2/3 is exactly the figure Geva et al. report for real models: "Feed-forward layers constitute two-thirds of a transformer model's parameters" (Geva et al. 2021: https://aclanthology.org/2021.emnlp-main.446).

**SwiGLU** (Shazeer 2020: https://arxiv.org/abs/2002.05202) is a gated variant:

```
SwiGLU(x) = (Swish(x * W1) * (x * W3)) * W2
```

Three matrices instead of two, so at the same `d_ff` it would cost 50% more. The fix is to shrink the width: `d_ff = (2/3) * 4d = 8d/3`, which brings the parameter count back to `8d^2`. LLaMA-7B uses `d_ff = 11008` for `d_model = 4096`, about `2.69d` (the exact 8d/3 is 10922.7; 11008 is a hardware-friendly multiple of 256).

Where the FFN lives in the FLOP budget: for a batch of `T` tokens, the two FFN matmuls cost `2 * 2 * T * d * d_ff = 16 T d^2` FLOPs at 4×, versus `8 T d^2` for the four attention projections. The FFN is the heavier sublayer at every sequence length.

## 6. FFN as the knowledge store

Geva et al. (2021) read the FFN as a key-value memory. Each row of `W1` is a **key**: a direction that fires on some textual pattern. The corresponding column of `W2` is a **value**: a vector that pushes a distribution over the output vocabulary. Writing `FFN(x) = sum_i act(w1_i · x) * w2_i`, the FFN is a weighted lookup over `d_ff` pattern→prediction pairs. Their experiments show the keys are human-interpretable, lower layers capture shallow patterns (n-grams, syntax) and upper layers more semantic ones.

ROME (Meng et al. 2022: https://arxiv.org/abs/2202.05262) turned this into a causal claim. They corrupt a subject in the prompt, restore activations layer by layer, and measure the indirect effect on the correct answer. The recovery concentrates in mid-layer FFN modules. A rank-one update to one FFN's `W2` can then change a fact ("Eiffel Tower is in Paris" → "Rome") without retraining. That is strong evidence that specific factual associations are stored as key→value pairs in FFN weights.

Attention and FFN divide labor roughly like this: attention moves information *between* positions and decides what is relevant; the FFN transforms each position's vector and writes content back. Induction heads are the clean example of the attention side: a previous-token head followed by a head that matches the current token against earlier occurrences, giving in-context copying (Olsson et al. 2022: https://arxiv.org/abs/2209.11895). Two layers are the minimum for that composition, which is one reason depth matters.

Caveat: "FFN = database" is a useful approximation. Memories are distributed across many neurons and overlaid (superposition), not stored in neat one-fact-per-row slots.

## 7. Wiring one encoder block

The encoder block is the simplest complete unit:

```
x = x + attn(LN(x))     # bidirectional self-attention
x = x + ffn(LN(x))      # position-wise FFN
```

with a final `LN` after the last block in the pre-norm design. The original Transformer is post-norm: `x = LN(x + attn(x)); x = LN(x + ffn(x))`, repeated N = 6 times.

There is **no causal mask** in the encoder: every position attends to every position (only padding is masked). Its job is to contextualize each token with the whole input. In an encoder-decoder model, the encoder's final outputs supply the keys and values for every cross-attention layer in the decoder.

Shapes through one block with `d_model = 512`, `h = 8`, `d_head = 64`, `T` tokens, batch `B`:

```
x            (B, T, 512)
q, k, v      (B, 8, T, 64)      per head
scores       (B, 8, T, T)       q @ k^T / sqrt(64)
head out     (B, 8, T, 64)
attn out     (B, T, 512)        concat heads, @ W_O
ffn hidden   (B, T, 2048)
block out    (B, T, 512)
```

## 8. Wiring one decoder block

The original decoder block has **three** sublayers:

```
x = x + masked_attn(LN(x))       # causal self-attention
x = x + cross_attn(LN(x), enc)   # Q from decoder, K/V from encoder
x = x + ffn(LN(x))
```

(the post-norm version wraps each sum in `LN`). Cross-attention is the only place the decoder reads the encoder; its queries come from the decoder stream and its keys/values from the encoder output. The decoder is also shifted right at training time so position `i` predicts token `i+1`.

A decoder-only model (GPT, LLaMA) drops cross-attention and keeps the masked self-attention + FFN pair, repeated N times. That is the whole architecture.

**Training** is parallel: feed the full sequence, apply the mask, compute all `T` next-token predictions at once, and average the cross-entropy. **Generation** is sequential: at step `t` you have one new token, compute its query, attend over the cached keys/values of positions `1..t`, run the FFN, unembed, sample, append. The two modes agree exactly because the mask prevented position `i` from seeing anything after `i` in the first place.

```mermaid
flowchart TB
  A["x (B, T, d)"] --> B["LN"]
  B --> C["masked self-attention"]
  C --> D(("+"))
  A --> D
  D --> E["LN"]
  E --> F["cross-attention<br/>Q from x, K/V from encoder"]
  F --> G(("+"))
  D --> G
  G --> H["LN"]
  H --> I["FFN"]
  I --> J(("+"))
  G --> J
  J --> K["x' (B, T, d)"]
```

## 9. Causal attention mechanics and the KV cache

Attention itself:

```
Q = X W_Q,  K = X W_K,  V = X W_V          (B, T, d) each
S = Q K^T / sqrt(d_head)                   (B, h, T, T)
A = softmax(S, dim=-1)
O = A V                                   (B, h, T, d_head)
```

The causal mask adds a matrix `M` before the softmax:

```
M[i, j] = 0      if j <= i
M[i, j] = -inf   if j > i
A = softmax(S + M, dim=-1)
```

Softmax is shift-invariant and `exp(-inf) = 0`, so masked entries get **exactly** zero weight (in exact arithmetic; in floating point, `-inf` is handled specially or a large negative constant is used). Row `i` therefore has `i+1` allowed entries, the average row has `(T+1)/2`, and the matrix uses `T(T+1)/2` of `T^2` entries, about half.

Two payoffs:

1. **Correctness.** Position `i`'s output depends only on positions `<= i`, so the parallel training pass and the sequential generation pass compute the same thing.
2. **The KV cache.** At generation step `t`, only `q_t` is new. `K` and `V` for `1..t-1` are unchanged, so store them. Per token the cache holds `2` tensors (K and V) × `n_layers` × `n_heads` × `d_head` values:

```
bytes/token = 2 * n_layers * n_heads * d_head * bytes_per_value
LLaMA-7B, fp16: 2 * 32 * 32 * 128 * 2 = 524,288 B = 0.5 MiB  -> 2 GiB at 4096 tokens
GPT-3,   fp16: 2 * 96 * 96 * 128 * 2 = 4,718,592 B = 4.5 MiB -> 9 GiB at 2048 tokens
```

That is why long-context inference is memory-bound, and why grouped-query attention (share K/V across several query heads) exists: it divides the cache by the group size.

Compute: attention costs `4 T^2 d` FLOPs per layer (two `T x T x d` matmuls: `QK^T` and `AV`), while the four projections cost `8 T d^2`. They are equal at `T = 2d`. Below that, projections dominate; above it, attention's quadratic term does. FlashAttention (Dao et al. 2022: https://arxiv.org/abs/2205.14135) does not change the FLOP count; it tiles the computation so the `T x T` matrix never has to be written to HBM, which makes memory linear in `T` and the wall-clock much faster.

## 10. Stacking decoders

A decoder-only model is `embed → N × block → LN → unembed`. The stream width stays `d_model` the whole way; depth is the only thing that changes.

- **Parameter distribution.** With `N` layers, blocks are `N * 12 d^2` (at 4× FFN) and embeddings are `2 * vocab * d` (tied or not). For GPT-3 (96 layers, d = 12288): 173.9B in blocks vs ~0.6–1.2B in embeddings, i.e. almost everything is blocks. For a small model the embeddings can dominate instead.
- **What depth buys.** Composition: induction heads need two layers; more complex circuits need more. The logit lens shows the prediction improving gradually through the stack, consistent with each layer adding a small correction to the stream.
- **The final norm matters.** In pre-norm, the stream has never been normalized, so `LN` before the unembedding is load-bearing (its gain also controls the logit scale).

## Numbers

Hand arithmetic from the architecture definitions. `d_head = d_model / heads`; attention = `4 d^2`; plain FFN = `2 d d_ff`; SwiGLU FFN = `3 d d_ff`.

| | 512-wide base | LLaMA-7B | GPT-3 |
|---|---:|---:|---:|
| d_model | 512 | 4096 | 12288 |
| layers | 6 | 32 | 96 |
| heads × d_head | 8 × 64 | 32 × 128 | 96 × 128 |
| d_ff | 2048 | 11008 | 49152 |
| attention / layer | 1.05M | 67.1M | 604.0M |
| FFN / layer | 2.10M | 135.3M | 1208.0M |
| block | 3.15M | 202.4M | 1811.9M |
| FFN share | 67% | 67% | 67% |
| all blocks | 18.9M | 6.48B | 173.9B |
| KV cache / token (fp16) | 12 KiB | 0.5 MiB | 4.5 MiB |

Cross-checks: LLaMA-7B's 32 blocks (6.48B) plus two 32000×4096 embeddings (0.26B) is 6.74B, matching the advertised 6.7B; GPT-3's 96 blocks (173.9B) plus embeddings is about 175B. The 512-wide column is the original Transformer's width and 4× FFN, 6 layers.

The 2/3 FFN share is a consequence of `d_ff = 4d`; SwiGLU keeps it by using `d_ff = 8d/3` with three matrices. Change `d_ff` and you change where the parameters live.

## Sources

- Vaswani et al. 2017, *Attention Is All You Need*: https://arxiv.org/abs/1706.03762
- He et al. 2016, *Deep Residual Learning for Image Recognition*: https://arxiv.org/abs/1512.03385
- Ba, Kiros & Hinton 2016, *Layer Normalization*: https://arxiv.org/abs/1607.06450
- Xiong et al. 2020, *On Layer Normalization in the Transformer Architecture*: https://arxiv.org/abs/2002.04745
- Zhang & Sennrich 2019, *Root Mean Square Layer Normalization*: https://arxiv.org/abs/1910.07467
- Wang et al. 2022, *DeepNet: Scaling Transformers to 1,000 Layers*: https://arxiv.org/abs/2203.00555
- Elhage et al. 2021, *A Mathematical Framework for Transformer Circuits*: https://transformer-circuits.pub/2021/framework/index.html
- Geva et al. 2021, *Transformer Feed-Forward Layers Are Key-Value Memories*: https://aclanthology.org/2021.emnlp-main.446
- Meng et al. 2022, *Locating and Editing Factual Associations in GPT*: https://arxiv.org/abs/2202.05262
- Shazeer 2020, *GLU Variants Improve Transformer*: https://arxiv.org/abs/2002.05202
- Olsson et al. 2022, *In-context Learning and Induction Heads*: https://arxiv.org/abs/2209.11895
- Dao et al. 2022, *FlashAttention*: https://arxiv.org/abs/2205.14135
- Touvron et al. 2023, *LLaMA*: https://arxiv.org/abs/2302.13971
- Brown et al. 2020, *Language Models are Few-Shot Learners* (GPT-3): https://arxiv.org/abs/2005.14165
- nostalgebraist 2020, *interpreting GPT: the logit lens*: https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
- Jay Alammar, *The Illustrated Transformer*: https://jalammar.github.io/illustrated-transformer/
- Lilian Weng, *The Transformer Family*: https://lilianweng.github.io/posts/2020-04-07-the-transformer-family/
