# 328 — The converged decoder block

**Part:** Large Language Models
**Status:** done
**Started:** 2026-12-20
**Method:** read the primary papers for each component, then check the claims against real model configs

## What we are looking at

Somewhere between 2023 and 2024, model families stopped arguing about the shape of a
language model. GPT, LLaMA, Mistral, Qwen, Gemma, PaLM and DeepSeek all settled on the
same engine: a decoder-only stack of blocks, each block made of

1. a causal attention sub-layer, with RoPE on queries and keys and grouped KV heads, and
2. a gated SwiGLU feed-forward sub-layer,

both wrapped in residual connections and preceded by RMSNorm. The differences moved
elsewhere: how many experts, how the KV cache is compressed, how far attention can look,
and above all the data and post-training.

This note takes the converged block apart, one component at a time, and ends with the
places where families still diverge. It assumes the earlier material on attention and
the transformer block in [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html).

## Prereq: what the block already does

The 2017 Transformer ([Vaswani et al., 1706.03762](https://arxiv.org/abs/1706.03762)) is the
baseline. One layer does two jobs:

- **Self-attention** mixes information across positions. Each token forms a query, a key
  and a value; scores are `QKᵀ/√d_head`, softmaxed, and used to weight the values.
- **The feed-forward network (FFN)** transforms each position on its own. In the original
  paper it is two linear layers with ReLU between them, with `d_ff = 2048` when
  `d_model = 512`.

Each job sits in a residual branch: `x = x + sublayer(x)`, followed (in the 2017 design) by
a LayerNorm. Six layers, eight heads, 512 dimensions was the "base" model. Modern LLMs are
the same picture with better parts and many more layers.

## The decoder-only bet

The original Transformer was an encoder-decoder: an encoder reads the input
bidirectionally, a decoder generates the output causally, and cross-attention connects
them. Three ways to keep parts of that machine emerged:

| Family | Keeps | Attention | Good at | Example |
|---|---|---|---|---|
| Encoder-only | encoder | bidirectional | understanding: classification, NER, embeddings | BERT ([1810.04805](https://arxiv.org/abs/1810.04805)) |
| Encoder-decoder | both | bidirectional encoder + causal decoder | sequence-to-sequence: translation, summarization, speech | T5 ([1910.10683](https://arxiv.org/abs/1910.10683)) |
| Decoder-only | decoder | causal | generation, and with prompting almost everything else | GPT ([2005.14165](https://arxiv.org/abs/2005.14165)) |

BERT's bidirectional encoder is built for representation, not generation: it has no
autoregressive mechanism. T5 keeps both halves and frames every task as text-to-text,
which was the most principled-looking option for years.

The decoder-only camp won for three compounding reasons:

1. **One stack scales more easily than two.** There is one set of layers, one width, one
   hyperparameter search, no cross-attention to tune. At 70B parameters every removed
   degree of architectural freedom is worth real compute.
2. **Next-token prediction is a universal interface.** Translation, classification and
   question answering can all be written as a prompt followed by a continuation. Once
   prompting handles task routing, the encoder-decoder boundary stops earning its keep.
3. **The KV cache is one stream.** During generation a decoder-only model caches keys and
   values for every token it has seen, and each new token reuses them. An encoder-decoder
   needs an encoder pass plus a decoder cache (and its cross-attention states); the
   decoder-only stack keeps one cache for the whole conversation.

The historical arc is the same story: GPT-1 (2018, 117M) showed pretraining plus
fine-tuning beats training from scratch; GPT-2 (2019, 1.5B) showed zero-shot competence
emerges from scale; GPT-3 (2020, 175B) showed few-shot in-context learning needs no
gradient updates at all ([Brown et al., 2005.14165](https://arxiv.org/abs/2005.14165)).

This is not a claim that the other families died. Encoder-only models are still the cheap,
accurate choice for classification and embeddings, and encoder-decoder models remain
natural for speech and translation. The claim is narrower: for general-purpose generative
LLMs, decoder-only is the default.

## The converged recipe

Read a 2024 model release and the interesting information is what deviates from this
list, not what follows it.

| Component | Converged default | What it replaced | Primary source |
|---|---|---|---|
| Overall shape | decoder-only, causal | encoder-decoder, encoder-only | GPT-3, LLaMA |
| Norm placement | pre-norm | post-norm | [Xiong et al., 2002.04745](https://arxiv.org/abs/2002.04745) |
| Norm function | RMSNorm | LayerNorm | [Zhang & Sennrich, 1910.07467](https://arxiv.org/abs/1910.07467) |
| Attention | causal, multi-head → GQA | MHA, MQA | [Ainslie et al., 2305.13245](https://arxiv.org/abs/2305.13245) |
| Position | RoPE on Q and K | learned absolute, sinusoidal, ALiBi | [Su et al., 2104.09864](https://arxiv.org/abs/2104.09864) |
| FFN | SwiGLU, `d_ff ≈ 8/3 d` | ReLU or GELU, `d_ff = 4d` | [Shazeer, 2002.05202](https://arxiv.org/abs/2002.05202) |
| Bias terms | usually none | bias in every linear | PaLM; Qwen2 keeps QKV bias |
| Vocabulary | BPE, 32K–128K | word or character pieces | LLaMA 3: 128,256 |
| Context | 8K–128K | 512–2K | Llama 3: 128K |
| Optimizer | AdamW + cosine decay | SGD, inverse-sqrt | common practice |

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Timeline of the decoder block: the 2017 transformer, RMSNorm in 2019, SwiGLU in 2020, RoPE in 2021, GQA and sliding window and MoE in 2023, and the converged default stack in 2024.">
<text class="h" x="20" y="22">How the block converged</text>
<path class="ln" d="M70,40 V292"/>
<text class="mono" x="58" y="62" text-anchor="end">2017</text>
<circle class="fa" cx="70" cy="58" r="4"/>
<text class="h" x="88" y="56">Transformer</text>
<text class="s m" x="88" y="74">attention + residual + FFN, post-norm, ReLU</text>
<text class="mono" x="58" y="102" text-anchor="end">2019</text>
<circle class="fa" cx="70" cy="98" r="4"/>
<text class="h" x="88" y="96">RMSNorm</text>
<text class="s m" x="88" y="114">normalize by root mean square, no centering</text>
<text class="mono" x="58" y="142" text-anchor="end">2020</text>
<circle class="fa" cx="70" cy="138" r="4"/>
<text class="h" x="88" y="136">SwiGLU</text>
<text class="s m" x="88" y="154">gated FFN, same parameter count</text>
<text class="mono" x="58" y="182" text-anchor="end">2021</text>
<circle class="fa" cx="70" cy="178" r="4"/>
<text class="h" x="88" y="176">RoPE</text>
<text class="s m" x="88" y="194">rotate Q and K by position</text>
<text class="mono" x="58" y="222" text-anchor="end">2023</text>
<circle class="fa" cx="70" cy="218" r="4"/>
<text class="h" x="88" y="216">GQA, sliding window, MoE</text>
<text class="s m" x="88" y="234">cheaper cache, cheaper attention, more capacity</text>
<text class="mono" x="58" y="262" text-anchor="end">2024</text>
<circle class="fa" cx="70" cy="258" r="4"/>
<text class="h" x="88" y="256">The converged default</text>
<text class="s m" x="88" y="274">pre-norm RMSNorm, SwiGLU, RoPE, GQA, decoder-only</text>
<text class="s m" x="20" y="310">Each row kept the wins above it.</text>
</svg>
<figcaption>The modern block is a pile of independent empirical wins, not one design.</figcaption>
</figure>

The recipe is a stack of independent empirical wins, not a single theory. Each row was
argued on its own: pre-norm for gradient stability, RMSNorm for cheapness, SwiGLU for
perplexity at equal parameters, RoPE for relative positions, GQA for cache size. They
compose because they touch different parts of the block.

## Inside the modern block

### Pre-norm: keeping the residual highway clean

Post-norm (2017): `x = LayerNorm(x + Attn(x))`, then `x = LayerNorm(x + FFN(x))`.
Pre-norm (GPT-2 onward): `x = x + Attn(Norm(x))`, then `x = x + FFN(Norm(x))`, with one
final norm before the output head.

The residual path in the pre-norm version is a pure sum. Gradients flow from the loss to
any layer through additions, without passing through a normalization at every step.
Xiong et al. prove with mean-field theory that at initialization post-norm gives large
expected gradients near the output, which is why post-norm training needs learning-rate
warmup; pre-norm has well-behaved gradients and can be trained without it. That is what
makes 80-layer stacks stable.

The price: in pre-norm the residual stream's variance grows with depth, so the final norm
before the logits is not optional. Post-norm keeps activations normalized but pays for it
with fragile optimization.

### RMSNorm: drop the mean

LayerNorm centers and scales:

```text
mu  = mean(x)
var = mean((x - mu)^2)
y   = gamma * (x - mu) / sqrt(var + eps) + beta
```

RMSNorm keeps only the scale:

```text
rms = sqrt(mean(x^2))
y   = gamma * x / rms
```

Worked example, `x = [2.0, -1.0, 0.5, 1.5]`:

```text
mean(x^2) = (4 + 1 + 0.25 + 2.25) / 4 = 1.875
rms       = sqrt(1.875) = 1.3693
y         = x / 1.3693 = [1.4606, -0.7303, 0.3651, 1.0954]   (before gamma)
```

LayerNorm would subtract the mean 0.75 first. The RMSNorm paper's hypothesis is that
re-centering invariance is dispensable: the model only needs re-scaling invariance. It
reports comparable accuracy on several tasks and 7%–64% lower running time depending on
the model. It also has no bias parameter, which fits the modern "no bias" default.

### SwiGLU: gate the FFN

The original FFN:

```text
FFN(x) = W2 * ReLU(W1 x)          # two matrices, d_ff = 4d
```

SwiGLU ([Shazeer, 2020](https://arxiv.org/abs/2002.05202)) adds a third matrix and
multiplies two branches element-wise:

```text
SwiGLU(x) = W2 ( Swish(Wg x) * (W1 x) )
Swish(z)  = z * sigmoid(z)
```

The `Wg` branch is a per-dimension gate: it decides how much of each `W1` feature passes.
The gate is computed from the token, so different tokens open different features.

With three matrices instead of two, keeping `d_ff = 4d` would raise parameters by 50%.
Shazeer shrinks the inner width by `2/3`, so `d_ff = (2/3)(4d) = 8d/3` and the parameter
count `3 d (8d/3) = 8d²` matches the old `2 d (4d) = 8d²`. Same budget, better perplexity:
in his sweep the GEGLU and SwiGLU variants had the best perplexities.

Real models round the inner width to a hardware-friendly multiple: LLaMA-2 7B uses
`d_ff = 11008` with `d = 4096` (about 2.69d), Mistral 7B uses 14,336 (3.5d). The 8/3 is a
parameter-neutral default, not a law.

In a LLaMA-2 7B block the FFN is 135M of the block's 202M parameters, about two thirds;
Mistral's wider FFN makes it about 81%. This is why MoE, which replaces only the FFN, can
change capacity so much.

## How RoPE encodes position through rotation

Attention alone is permutation-invariant: shuffle the tokens and the scores just shuffle.
Position has to be injected.

- **Learned absolute embeddings** (BERT, GPT-2) add a trainable vector per index. They
  cannot extrapolate: position 513 was never trained if the maximum was 512.
- **Sinusoidal embeddings** (2017) are fixed waves at different frequencies, but still
  absolute.
- **Relative schemes** bake distance into attention. RoPE gets relative behavior out of
  an absolute operation.

RoPE ([Su et al., 2021](https://arxiv.org/abs/2104.09864)) treats each consecutive pair
of dimensions as a 2D vector and rotates it by an angle proportional to position:

```text
pair i: (x_{2i}, x_{2i+1}) -> (x cos(m theta_i) - y sin(m theta_i),
                              x sin(m theta_i) + y cos(m theta_i))
theta_i = 10000^(-2i/d)          i = 0 .. d/2 - 1
R_{m,i} = [[cos m theta_i, -sin m theta_i],
           [sin m theta_i,  cos m theta_i]]
```

Apply `R_m` to the query at position m and `R_n` to the key at position n. Because a
rotation matrix is orthogonal, `R_mᵀ R_n = R_{n-m}`:

```text
q_m = R_m Wq x_m,   k_n = R_n Wk x_n
q_mᵀ k_n = x_mᵀ Wqᵀ R_mᵀ R_n Wk x_n
         = x_mᵀ Wqᵀ R_{n-m} Wk x_n
```

The score depends only on the offset `n - m`, exactly as a relative scheme would. The
paper also notes the long-term decay property: as the relative distance grows, the
expected dot product shrinks, which matches the intuition that distant tokens matter less.
Values are not rotated, only queries and keys.

The frequencies form a geometric ladder. With `d_head = 128` and base 10,000, the fastest
pair has `theta_0 = 1` (a full turn every `2π ≈ 6.3` tokens) and the slowest has
`theta_63 = 10000^{-126/128} ≈ 1.15e-4` (a full turn every ~54K tokens). Many pairs at
different scales is why a single rotation can encode both "two tokens ago" and "ten
thousand tokens ago".

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="RoPE wavelengths on a log scale from 1 to 100,000 tokens: pair 0 turns every 6.3 tokens, pair 32 every 628, and pair 63 every 54,000. Fast pairs handle nearby positions, slow pairs long range.">
<text class="h" x="20" y="22">RoPE wavelengths (d_head = 128, base 10,000)</text>
<path class="ln" d="M60,140 H440"/>
<path class="ln" d="M60,140 v6 M212,140 v6 M364,140 v6 M440,140 v6"/>
<text class="s m" x="60" y="178" text-anchor="middle">1</text>
<text class="s m" x="212" y="178" text-anchor="middle">100</text>
<text class="s m" x="364" y="178" text-anchor="middle">10K</text>
<text class="s m" x="440" y="178" text-anchor="middle">100K</text>
<text class="s m" x="240" y="196" text-anchor="middle">tokens per full turn (log scale)</text>
<circle class="fa" cx="120.7" cy="140" r="3"/><circle class="fa" cx="158.7" cy="140" r="3"/><circle class="fa" cx="196.7" cy="140" r="3"/><circle class="fa" cx="234.7" cy="140" r="3"/>
<circle class="fa" cx="272.7" cy="140" r="3"/><circle class="fa" cx="310.7" cy="140" r="3"/><circle class="fa" cx="348.7" cy="140" r="3"/><circle class="fa" cx="386.7" cy="140" r="3"/><circle class="fa" cx="419.9" cy="140" r="3"/>
<path class="gr" d="M120.7,140 V126 M196.7,140 V126 M272.7,140 V126 M348.7,140 V126 M419.9,140 V126"/>
<text class="s mono" x="120.7" y="120" text-anchor="middle">6.3</text>
<text class="s mono" x="196.7" y="120" text-anchor="middle">63</text>
<text class="s mono" x="272.7" y="120" text-anchor="middle">628</text>
<text class="s mono" x="348.7" y="120" text-anchor="middle">6.3K</text>
<text class="s mono" x="419.9" y="120" text-anchor="middle">54K</text>
<text class="s m" x="120.7" y="156" text-anchor="middle">i=0</text>
<text class="s m" x="196.7" y="156" text-anchor="middle">i=16</text>
<text class="s m" x="272.7" y="156" text-anchor="middle">i=32</text>
<text class="s m" x="348.7" y="156" text-anchor="middle">i=48</text>
<text class="s m" x="419.9" y="156" text-anchor="middle">i=63</text>
<text class="s" x="60" y="212">Fast pairs (small i) turn every few tokens: nearby positions.</text>
<text class="s" x="60" y="230">Slow pairs (large i) take ~54K tokens per turn: long range.</text>
<text class="s m" x="60" y="250">Wavelength = 2π / θ_i,  θ_i = 10000^(−2i/128).</text>
</svg>
<figcaption>One vector holds many clocks: the fast pairs separate neighbouring tokens, the slow pairs separate distant ones.</figcaption>
</figure>

Long-context extension is editing this ladder:

- **Position interpolation** divides positions by a factor `s` so 32K indices land in the
  trained 4K range; the paper extends LLaMA to 32K with under 1000 fine-tuning steps
  ([2306.15595](https://arxiv.org/abs/2306.15595)).
- **NTK-aware scaling** changes the base instead of the indices, stretching high
  frequencies less than low ones.
- **YaRN** combines interpolation with a per-frequency temperature; it reports 10x fewer
  tokens and 2.5x fewer training steps than earlier methods
  ([2309.00071](https://arxiv.org/abs/2309.00071)).

Model configs show the trend: Mistral 7B uses base 10,000, Mixtral 1,000,000, Llama 3
500,000 ("We increase the RoPE base frequency hyperparameter to 500,000").

The other branch is **ALiBi** ([Press et al., 2108.12409](https://arxiv.org/abs/2108.12409)):
no position vectors at all, just a linear penalty on the attention score proportional to
distance. It extrapolates well (a 1.3B model trained on 1024 tokens matches a sinusoidal
model trained on 2048) but lost to RoPE in the 2024 generation of models.

## The KV cache problem and Grouped-Query Attention

At generation time, each new token needs keys and values for every previous token. Caching
them avoids recomputation, but decode then spends its time loading the cache rather than
doing math: it is memory-bandwidth-bound, not FLOP-bound
([Shazeer, 1911.02150](https://arxiv.org/abs/1911.02150)).

```text
KV bytes = 2 (K and V) * layers * kv_heads * d_head * tokens * bytes_per_elem
```

Llama-2 70B: 80 layers, 64 query heads, `d_head = 128`, fp16, 32K tokens.

| Attention | KV heads | KV cache at 32K | Per token |
|---|---:|---:|---:|
| MHA | 64 | 80 GiB | 2.5 MiB |
| GQA | 8 | 10 GiB | 320 KiB |
| MQA | 1 | 1.25 GiB | 40 KiB |

(These are the same config values confirmed by the HF `config.json`: hidden 8192, 64
attention heads, 8 key-value heads, 80 layers.)

MHA is unservable at that length: the cache alone is 80 GiB, before weights. MQA
(one KV head, all query heads share it) cuts it 64x but the GQA paper notes quality
degradation and training instability. GQA is the compromise: `g` KV heads, each shared by
`h/g` query heads. For Llama-2 70B that is 8 KV heads shared by 8 queries each.

Why sharing loses so little: KV stores what information exists at a position, which is
the same fact regardless of which query asks. Queries still get their own heads because
they search for different patterns. Ainslie et al. also show you can uptrain an existing
MHA checkpoint into GQA with about 5% of the original pretraining compute, reaching
quality close to MHA at speed close to MQA.

The next step in the same direction is **Multi-head Latent Attention (MLA)**
([DeepSeek-V2, 2405.04434](https://arxiv.org/abs/2405.04434)): instead of sharing KV
heads, project them down into a latent vector, cache the latent, and project back up when
needed. DeepSeek-V2 reports a 93.3% KV-cache reduction versus DeepSeek 67B, 5.76x
generation throughput, 236B total / 21B active parameters, and 128K context. DeepSeek-V3
keeps MLA at 671B total / 37B active ([2412.19437](https://arxiv.org/abs/2412.19437)).
The direction is clear: the cache, not the weights, is the constraint at long context.

For a smaller model the numbers are less dramatic but still matter. Llama 3 8B has 32
layers, 8 KV heads and `d_head = 128`: 128 KiB of KV per token, so 16 GiB at 128K tokens.
Serving systems attack this with paged caches and continuous batching; the vLLM deep dive
in this repo covers that side.

## Mistral's tricks: sliding windows and mixture of experts

Mistral 7B (September 2023) beat LLaMA-2 13B on every benchmark in its paper with half the
parameters, using two memory-focused ideas ([2310.06825](https://arxiv.org/abs/2310.06825)).

### Sliding window attention

Full causal attention lets token 8000 look at 0–7999, so cost grows quadratically. Mistral
limits each token to the previous `W = 4096` positions. At layer 1 token 8000 sees only
3904–7999. At layer 2 it again sees 4096 positions, but those tokens already absorbed
information from further back, so the effective receptive field after `L` layers is about
`L * W`. With 32 layers and `W = 4096` that is 131K tokens.

Because each layer needs only a fixed window, the cache becomes a **rolling buffer** of
size `W`: old positions are overwritten, so memory does not grow with the sequence. The
cost is that information crosses long distances only through many layers of lossy
mixing. Mistral's config confirms the settings: 32 layers, 32 query heads, 8 KV heads,
`d_head = 128`, window 4096, context 8192.

The idea is older than Mistral: Longformer combined local windowed attention with global
tokens for linear scaling ([2004.05150](https://arxiv.org/abs/2004.05150)). Gemma 2
interleaves local (4096) and global (8192) attention layers, so most layers are cheap and
a few see the whole span ([2408.00118](https://arxiv.org/abs/2408.00118)).

### Mixture of experts

A dense FFN sends every token through the same weights. MoE keeps `N` FFN experts and a
small router that picks `k` of them per token:

```text
scores = softmax(x Wr)            # one score per expert
top    = k experts with largest score
y      = sum over top of score_i * Expert_i(x)
```

Mixtral 8x7B uses 8 experts and top-2 per layer ([2401.04088](https://arxiv.org/abs/2401.04088)).
The config confirms `num_local_experts = 8`, `num_experts_per_tok = 2`, 32 layers,
hidden 4096, FFN 14336, 32 query heads and 8 KV heads. That gives about 47B total
parameters but only about 13B active per token: the compute of a 13B model with the
memory footprint (and roughly the knowledge capacity) of a 47B one.

Two consequences:

- **It saves compute, not memory.** All 47B parameters must be loaded even though 13B are
  used per token.
- **The router needs help.** Without a load-balancing loss it collapses onto a few
  experts while the rest go undertrained. Switch Transformer introduced the auxiliary
  loss and top-1 routing ([2101.03961](https://arxiv.org/abs/2101.03961)); DeepSeek's
  fine-grained experts plus a shared expert are the later refinement.

## Putting it together: a reference block

```python
class Block(nn.Module):
    def __init__(self, d, h, kv, d_ff):
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = Attention(d, h, kv)        # RoPE on Q,K; causal mask; GQA
        self.mlp  = SwiGLU(d, d_ff)            # Wg, W1, W2

    def forward(self, x, cache):
        x = x + self.attn(self.n1(x), cache)    # mix across positions
        x = x + self.mlp(self.n2(x))           # transform each position
        return x
```

Stack 32 of these for a 7B model, 80 for a 70B, 126 for a 405B, with a final RMSNorm and an
unembedding to vocabulary logits. That is the whole engine.

## What is converged and what is still moving

Converged (2024–25): decoder-only, pre-norm RMSNorm, SwiGLU, RoPE, GQA, AdamW, BPE.

Still moving:

- **Sparse FFNs.** Dense vs MoE, top-1 vs top-2, fine-grained vs shared experts.
- **KV compression.** GQA vs MLA vs cross-layer sharing.
- **Attention span.** Full vs sliding window vs hybrid local/global vs sparse.
- **Beyond attention.** Mamba and hybrid stacks such as Jamba replace some layers
  ([2312.00752](https://arxiv.org/abs/2312.00752), [2403.19887](https://arxiv.org/abs/2403.19887)).
- **Exact-attention kernels.** FlashAttention made the same math IO-aware and faster
  ([2205.14135](https://arxiv.org/abs/2205.14135)).
- **Scale allocation.** Kaplan said spend on parameters
  ([2001.08361](https://arxiv.org/abs/2001.08361)); Chinchilla said parameters and tokens
  should grow together, roughly 20 tokens per parameter
  ([2203.15556](https://arxiv.org/abs/2203.15556)); LLaMA 3 trained 15.6T tokens on 405B.

The lesson for reading new papers: the block is shared vocabulary. The interesting parts
are the data, the deviations and the post-training.

## Recall

1. Why does pre-norm train stably at 80 layers while post-norm needs warmup?
2. What does RoPE do to the query-key dot product that makes it relative?
3. How much KV cache does GQA save over MHA, and why does quality barely drop?
4. Why does a sliding window still let token 8000 see token 0 after enough layers?
5. Mixtral 8x7B has 47B parameters but runs like a 13B model. Where is the catch?

## Sources

- Vaswani et al., *Attention Is All You Need*. https://arxiv.org/abs/1706.03762
- Radford et al., *Improving Language Understanding by Generative Pre-Training* (GPT-1). https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2). https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Brown et al., *Language Models are Few-Shot Learners* (GPT-3). https://arxiv.org/abs/2005.14165
- Devlin et al., *BERT*. https://arxiv.org/abs/1810.04805
- Raffel et al., *T5*. https://arxiv.org/abs/1910.10683
- Ba et al., *Layer Normalization*. https://arxiv.org/abs/1607.06450
- Xiong et al., *On Layer Normalization in the Transformer Architecture*. https://arxiv.org/abs/2002.04745
- Zhang & Sennrich, *Root Mean Square Layer Normalization*. https://arxiv.org/abs/1910.07467
- Shazeer, *GLU Variants Improve Transformer*. https://arxiv.org/abs/2002.05202
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*. https://arxiv.org/abs/2104.09864
- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA). https://arxiv.org/abs/1911.02150
- Ainslie et al., *GQA*. https://arxiv.org/abs/2305.13245
- DeepSeek-AI, *DeepSeek-V2* (MLA). https://arxiv.org/abs/2405.04434
- DeepSeek-AI, *DeepSeek-V3*. https://arxiv.org/abs/2412.19437
- Jiang et al., *Mistral 7B*. https://arxiv.org/abs/2310.06825
- Jiang et al., *Mixtral of Experts*. https://arxiv.org/abs/2401.04088
- Touvron et al., *LLaMA*. https://arxiv.org/abs/2302.13971
- Touvron et al., *Llama 2*. https://arxiv.org/abs/2307.09288
- Grattafiori et al., *The Llama 3 Herd of Models*. https://arxiv.org/abs/2407.21783
- Chowdhery et al., *PaLM*. https://arxiv.org/abs/2204.02311
- Jiang et al., *Qwen2 Technical Report*. https://arxiv.org/abs/2407.10671
- Gemma Team, *Gemma*. https://arxiv.org/abs/2403.08295
- Gemma Team, *Gemma 2*. https://arxiv.org/abs/2408.00118
- Beltagy et al., *Longformer*. https://arxiv.org/abs/2004.05150
- Press et al., *ALiBi*. https://arxiv.org/abs/2108.12409
- Chen et al., *Position Interpolation*. https://arxiv.org/abs/2306.15595
- Peng et al., *YaRN*. https://arxiv.org/abs/2309.00071
- Dao et al., *FlashAttention*. https://arxiv.org/abs/2205.14135
- Fedus et al., *Switch Transformers*. https://arxiv.org/abs/2101.03961
- Gu & Dao, *Mamba*. https://arxiv.org/abs/2312.00752
- Lieber et al., *Jamba*. https://arxiv.org/abs/2403.19887
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla). https://arxiv.org/abs/2203.15556
- Kaplan et al., *Scaling Laws for Neural Language Models*. https://arxiv.org/abs/2001.08361
- Zhang et al., *OPT*. https://arxiv.org/abs/2205.01068
- Abdin et al., *Phi-3*. https://arxiv.org/abs/2404.14219
- Model configs: https://huggingface.co/mistralai/Mistral-7B-v0.1, https://huggingface.co/mistralai/Mixtral-8x7B-v0.1, https://huggingface.co/NousResearch/Llama-2-70b-hf
