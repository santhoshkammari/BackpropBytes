# Build a Transformer in PyTorch

*Shapes · Mask · Residual + norm · FFN · Stack · Init · Train · KV cache · Debug*

## Idea
You already know what attention does. This note is about making it real: writing the
module, getting every tensor shape right, and proving it works instead of hoping.

Every claim marked **ran** below comes from code I executed in this session (torch
2.14.1, CPU). Every claim marked **read** comes from a paper or the docs, listed at the
end. Numbers I could not check are not here.

The whole model is about 30 lines:

```python
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.h, self.dk = h, d // h

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True)
                         .transpose(1, 2).reshape(B, T, C))
        return x + self.ff(self.ln2(x))
```

Everything below is the detail behind those lines.

## The shape ledger
Write this table before you write code. Most transformer bugs are a shape that
broadcasts silently.

| step | expression | shape |
|---|---|---|
| token ids | `idx` | `(B, T)` int64 |
| embedding | `tok(idx) + pos(arange(T))` | `(B, T, C)` |
| one fused projection | `qkv(x)` | `(B, T, 3C)` |
| split into heads | `.view(B, T, 3, H, D)` | `(B, T, 3, H, D)` |
| move head axis up | `.permute(2, 0, 3, 1, 4)` | `3 × (B, H, T, D)` |
| scores | `q @ k.transpose(-2, -1) / sqrt(D)` | `(B, H, T, T)` |
| weights | `softmax(scores, -1)` | `(B, H, T, T)` |
| per-head output | `weights @ v` | `(B, H, T, D)` |
| merge heads | `.transpose(1, 2).reshape(B, T, C)` | `(B, T, C)` |
| logits | `head(ln(x))` | `(B, T, V)` |

`D = C / H` is the head width. In the original: `C = 512`, `H = 8`, so `D = 64`.

The one shape that matters for cost is `(B, H, T, T)`. Everything else is linear in `T`.
**ran**: `B=8, H=12, T=1024` in fp32 is `8*12*1024*1024*4 = 402.7 MB` for a single score
matrix (201.3 MB in bf16); `B=1, H=32, T=4096` is `2147.5 MB`. That is why
`F.scaled_dot_product_attention` exists: the fused kernels never write that matrix to
memory (read: FlashAttention).

## Attention: from one head to many
Single head is three projections and one softmax:

```
scores = q @ k.T / sqrt(D)      # (B, H, T, T)
weights = softmax(scores, -1)   # rows sum to 1
out = weights @ v              # (B, H, T, D)
```

Multi-head is the same code, run `H` times in parallel, with the heads concatenated at
the end and mixed by an output projection. The fused `qkv` linear does all three
projections in one matmul, which is why real code writes `nn.Linear(d, 3*d)` instead of
three separate layers.

The `1/sqrt(D)` is not cosmetic. **read**: with `q, k` entries of mean 0 and variance 1,
the dot product `q·k` has variance `D`; dividing by `sqrt(D)` brings it back to 1 so
softmax does not saturate.

**ran**: `F.scaled_dot_product_attention` matches a manual `softmax(qkᵀ/√D)v` to
`atol=1e-6` for both causal and non-causal masks. For `B=2, T=5, H=4` the weight tensor is
`(2, 4, 5, 5)`, every row sums to `1.0000`, and with the causal mask the strict upper
triangle is *exactly* `0.0` (not just small).

## The mask: the bug that trains beautifully and learns nothing
Without a causal mask, position `t` can see token `t+1` — the thing it is supposed to
predict. The loss collapses and the model learns nothing you can use at generation time.

**ran** the test: two identical 2-layer models trained 60 steps on fully random tokens
(so there is nothing to learn but memorization).

| model | loss after 60 steps |
|---|---|
| causal mask | 1.189 |
| no mask | 0.065 |

Chance for 50 tokens is `ln 50 = 3.912`. The causal model is memorizing the batch. The
unmasked model is nearly perfect because it reads the answer from the next position.
**A loss far below chance on random data means a leak, not a good model.**

The second test is sharper and needs no training:

```python
a = model(idx)
idx2 = idx.clone(); idx2[:, -1] = (idx2[:, -1] + 1) % V
b = model(idx2)
assert torch.allclose(a[:, :-1], b[:, :-1])   # the past must not move
assert not torch.allclose(a[:, -1], b[:, -1]) # the last token must move
```

**ran**: both assertions pass on a 4-block TinyGPT. Changing a future token changes
nothing before it, and does change its own logits. Run this after every change to
attention.

### Mask API gotchas
These cost hours if you learn them the hard way.

- `F.scaled_dot_product_attention(attn_mask=...)`: a **bool** mask is `True = keep`
  (the element takes part in attention).
- `nn.MultiheadAttention(attn_mask=...)`: a **bool** mask is `True = masked out`.
  Exactly the opposite convention.
- **ran**: for the same weights, `MHA(attn_mask=tri)` equals
  `SDPA(attn_mask=~tri)` to `6e-8`. Same math, inverted flag.
- Passing both `attn_mask` and `is_causal=True` to SDPA is an error. Pick one.
- `is_causal=True` with `q_len=1` and `k_len>1` (decoding from a cache) is wrong: it
  would mask out most of the cache. When every cached key is in the past, pass no mask.
- `dropout_p` in SDPA is applied whenever it is non-zero, **even in eval mode**.
  **ran**: two SDPA calls with `dropout_p=0.5` differ; `nn.MultiheadAttention` with
  `dropout=0.5` in `.eval()` is deterministic. If you wrap SDPA, pass `dropout_p=0`
  when `not self.training`.

## Residual and norm: the part that decides whether it trains
Each sub-layer is wrapped as `x = x + sublayer(...)`. The residual stream is the one
path every token and every layer writes to (read: ResNet introduced residual learning
so that much deeper nets stay optimizable).

Where the norm goes changes the training dynamics:

| | forward | needs |
|---|---|---|
| Post-LN (original) | `x = LN(x + sub(x))` | learning-rate warmup |
| Pre-LN (GPT-2, LLaMA) | `x = x + sub(LN(x))` | a final `LN` before the head |

**read**: Xiong et al. prove with mean-field theory that at init, Post-LN's expected
gradients near the output are large, so a big learning rate there is unstable, and the
warmup is what saves it. With Pre-LN the gradients are well behaved at init and warmup
can be removed.

**ran** (12-layer, d=64, 150 steps): the peak gradient norm in the first 20 steps was
`0.22` for Pre-LN and `0.48` for Post-LN. That is a 2× difference at init, in the
direction the paper predicts. A 150-step run is too short to settle which one converges
better, so I make no claim about that.

**Why init matters here**: the residual stream is a sum of every sub-layer output. With
plain `N(0, 1)`-ish init, the stream norm grows with depth. **ran** on 24 residual
blocks of `Linear(128,128) + GELU`:

| init | stream norm after 24 blocks |
|---|---|
| default PyTorch | 791.79 |
| `std = 0.02 / sqrt(2N)` on the output projection | 11.40 |

GPT-2's fix is exactly that: `0.02` init, and residual output projections scaled by
`1/sqrt(N)` where `N` is the number of residual layers (nanoGPT: `0.02/sqrt(2*n_layer)`).

## FFN
```python
self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
```
Two matrices, a 4× hidden width, a pointwise nonlinearity. It is not a detail: it holds
two thirds of the parameters (see the count below). **read**: Geva et al. show the FFN
behaves like a key-value memory, where the first matrix's rows are keys that match
patterns and the second matrix's columns are the values written back.

The original used ReLU; GPT-2 used GELU; LLaMA uses SwiGLU, a gated variant with three
matrices. **read** (Shazeer, GLU variants): gated FFNs win at equal parameters, and to
keep the parameter count equal you shrink the hidden width by 2/3. The arithmetic:
a plain MLP has `2 * d * 4d = 8d²` params; `SwiGLU` has `3 * d * d_ff`, so
`d_ff = 8/3 d` gives exactly `8d²` again.

## The stack, the head, and weight tying
```python
x = tok(idx) + pos(arange(T))
for block in blocks: x = block(x)
logits = head(ln_f(x))          # ln_f only matters for Pre-LN
```
The head is `Linear(d, V)`. Tie it to the token embedding (`head.weight = tok.weight`):
the same matrix maps tokens to vectors and vectors back to token scores. **read**: the
original shares one matrix between both embeddings and the pre-softmax projection (and
scales embeddings by `sqrt(d_model)`); GPT-2/nanoGPT tie `lm_head` to `wte`.
Tying saves `V*d` parameters, which is the largest single tensor in a small model.

**ran**: TinyGPT (`V=100, d=128, H=4, 4 blocks, T=256`) has 838,912 parameters, of which
793,344 are non-embedding. Logits come out `(3, 7, 100)` for a `(3, 7)` batch.

## Parameter count: do it by hand once
For one block, with biases:

| piece | count |
|---|---|
| 4 projections `d×d` + 4 biases | `4*(512*512 + 512)` = 1,050,624 |
| FFN `d→4d→d` + biases | `512*2048 + 2048 + 2048*512 + 512` = 2,099,712 |
| 2 LayerNorms | 2,048 |
| **one block** | **3,152,384** |

So attention is 33% of a block and the FFN 67% (`2,099,712 / 3,152,384 = 0.666`), which
matches the "FFN is two thirds" claim.

The original base encoder (`V=30000`, sinusoidal positions, 6 blocks, final norm):

| piece | count |
|---|---|
| token embedding `30000×512` | 15,360,000 |
| 6 blocks | 18,914,304 |
| final LayerNorm | 1,024 |
| **encoder** | **34,275,328 (34.28M)** |

One decoder block is 4,204,032 (self-attn + cross-attn + FFN + 3 norms), so the full
encoder+decoder with the one shared matrix is `59,500,544 (59.5M)` for a 30k vocab.
The paper's Table 3 says **65M** for base and **213M** for big. I did not reconstruct how
they counted (the en-de vocabulary was ~37k, which raises the embedding, and the table
is rounded). The lesson stands: a round number in a paper is not a spec, count it
yourself.

## Training recipe
What the two reference points actually used.

Original Transformer (**read**, §5.3–5.4):

| setting | value |
|---|---|
| optimizer | Adam, `β1=0.9`, `β2=0.98`, `ε=1e-9` |
| schedule | `lr = d_model^-0.5 * min(step^-0.5, step * 4000^-1.5)` |
| warmup | 4000 steps |
| dropout | 0.1 on sub-layer outputs and embedding sums |
| label smoothing | 0.1 |

LLaMA (**read**, §2.3): AdamW, `β1=0.9`, `β2=0.95`, cosine schedule to 10% of peak,
weight decay 0.1, gradient clipping 1.0, 2000 warmup steps, 4M-token batches.

AdamW matters because it decouples weight decay from the gradient update; in plain Adam
with L2, the decay gets rescaled by the adaptive denominator (read: Loshchilov & Hutter).

## Inference: the KV cache
Generation is autoregressive: one token at a time. Recomputing the whole prefix each
step costs `O(T)` attention work per token, `O(T²)` per sequence. The KV cache keeps
every past key and value so each step only projects the new token:

```python
q, k, v = self.qkv(x).view(B, T, 3, H, D).permute(2, 0, 3, 1, 4)
if cache is not None:
    k = torch.cat([cache[0], k], 2)   # dim 2, because layout is (B, H, T, D)
    v = torch.cat([cache[1], v], 2)
y = F.scaled_dot_product_attention(q, k, v, is_causal=(cache is None))
```

**ran**: stepping a 6-token sequence one token at a time with this cache reproduces the
full forward pass to `1e-6`, and the cached keys have shape `(1, 4, 6, 8)`.

Two gotchas, both real:

- **`cat` on the wrong dim.** With `(B, H, T, D)` the sequence axis is `2`, not `1`.
  Concatenating on dim 1 gives a shape error (`4` vs `8`) or, worse, silently mixes
  heads. I hit exactly this error before the test passed.
- **`is_causal=True` while decoding.** With one query and `T` cached keys the causal mask
  is not square and is wrong. Drop the mask when the cache holds only past tokens.

## Debugging checklist
Run these in order whenever a transformer misbehaves.

1. **Shapes.** Print `q.shape`, `scores.shape` once. They must be `(B,H,T,D)` and
   `(B,H,T,T)`.
2. **Mask.** Past-unchanged / last-changed perturbation test. Exact zeros in the upper
   triangle of the weights.
3. **Leak.** Train on random tokens. If the loss goes far below chance, information
   leaks from the future.
4. **Cache.** Cached step-by-step output equals the full forward pass.
5. **Params.** Count them by hand for one block and compare with `sum(p.numel() ...)`.
6. **Overfit.** Train on one batch until the loss is near zero. If it cannot, the bug is
   in the model, not the data.
7. **Init.** Check the residual stream norm after the stack at init. It should be the
   same order as the input, not hundreds of times bigger.

## Modern upgrades
Keep the skeleton; swap the parts.

| part | original | now | why |
|---|---|---|---|
| norm | LayerNorm, Post-LN | RMSNorm, Pre-LN | no mean subtraction, cheaper, stable deep (read: Zhang & Sennrich) |
| position | sinusoidal, added | RoPE, rotated in q/k | relative by construction (read: Su et al.) |
| FFN | ReLU, `4d` | SwiGLU, `8/3 d` | better quality at equal params (read: Shazeer) |
| heads | MHA | GQA / MQA | fewer KV heads, smaller cache |
| attention kernel | materialize `T×T` | FlashAttention / SDPA | same math, no `T×T` in memory |
| biases | yes | mostly no | fewer params, no quality loss in practice |
| head | tied, `sqrt(d)` scale | tied | saves `V*d` |

## Cost
**ran**, attention FLOPs for the original encoder config
(`B=1, C=512, 6 layers`, `8BTC²` for projections + `4BT²C` for scores and `AV`):

| T | FLOPs |
|---|---|
| 512 | 9,663,676,416 (≈9.7 G) |
| 1024 | 25,769,803,776 (≈25.8 G) |

Doubling `T` multiplies the work by 2.67, not 4: the projection term scales linearly and
only the score term scales quadratically. At long context the quadratic term dominates;
at 512 it does not yet.

Scaling laws say what to expect when you grow it: loss falls as a power law in
parameters, data and compute (read: Kaplan et al.). Chinchilla then showed the compute
should be split evenly between parameters and tokens, so for a fixed budget scale both
together.

## What I verified vs what I only read
- **ran**: SDPA equals manual attention; causal upper triangle exactly zero; row sums 1.
- **ran**: past-unchanged perturbation test passes.
- **ran**: unmasked model reaches 0.065 on random tokens vs 1.189 causal.
- **ran**: pre/post-LN peak gradient norms 0.22 vs 0.48 at depth 12.
- **ran**: residual stream 791.79 vs 11.40 with scaled init.
- **ran**: encoder 34,275,328 params; block split 1,050,624 / 2,099,712 / 2,048.
- **ran**: 402.7 MB for one `(8,12,1024,1024)` fp32 score matrix.
- **ran**: KV cache equals the full forward; the cache axis is dim 2.
- **ran**: `MHA(True=masked)` equals `SDPA(True=keep, ~mask)`.
- **ran**: SDPA dropout applies in eval; MHA dropout does not.
- **read**: `1/sqrt(d_k)` variance argument, warmup theory, FFN-as-memory, GLU widths,
  RMSNorm, RoPE, FlashAttention, scaling laws, Chinchilla, AdamW, and every training
  hyper-parameter in the two tables above.

## Sources
- Vaswani et al., *Attention Is All You Need*, arXiv:1706.03762 (architecture, Table 3, §5.3–5.4).
- Xiong et al., *On Layer Normalization in the Transformer Architecture*, arXiv:2002.04745.
- Ba, Kiros, Hinton, *Layer Normalization*, arXiv:1607.06450.
- He et al., *Deep Residual Learning for Image Recognition*, arXiv:1512.03385.
- Geva et al., *Transformer Feed-Forward Layers Are Key-Value Memories*, arXiv:2012.14913.
- Shazeer, *GLU Variants Improve Transformer*, arXiv:2002.05202.
- Zhang & Sennrich, *Root Mean Square Layer Normalization*, arXiv:1910.07467.
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, arXiv:2104.09864.
- Dao et al., *FlashAttention*, arXiv:2205.14135.
- Kaplan et al., *Scaling Laws for Neural Language Models*, arXiv:2001.08361.
- Hoffmann et al., *Training Compute-Optimal Large Language Models*, arXiv:2203.15556.
- Loshchilov & Hutter, *Decoupled Weight Decay Regularization*, arXiv:1711.05101.
- Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, arXiv:2302.13971.
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), with
  Karpathy, `nanoGPT` `model.py` for the init scaling.
- PyTorch docs: `nn.TransformerEncoderLayer`, `nn.MultiheadAttention`,
  `F.scaled_dot_product_attention`, `nn.LayerNorm`.
- Jay Alammar, *The Illustrated Transformer*; Peter Bloem, *Transformers from scratch*.
