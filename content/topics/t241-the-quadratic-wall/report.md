# 241 — The quadratic wall: The Quadratic Wall, Softmax attention cost, Vanilla attention scaling limitations

**Part:** 06 Sequence Models & Transformers › Efficient Attention and Long Context
**Status:** done
**Started:** 2026-12-21
**Method:** arXiv search API (100 distinct queries, 537 results) → download primary papers → extract exact claims and numbers → cross-confirm each fact in 2+ sources → point notes → grow report

## What we are looking at

One fact holds this topic together: **dense softmax attention compares every token with every other token, so its work grows with the square of the context length.** With sequence length `n` and representation width `d`, the score matrix is `n × n` and the two matmuls around it cost `O(n²·d)` time; storing the scores costs `O(n²)` memory. Doubling the context quadruples the scores, the FLOPs and the naive memory. Everything else in this section of the curriculum is a reaction to that: sparse patterns, linear attention, state-space models, FlashAttention, KV-cache sharing, long-context training. This report pins down the cost exactly, shows where the wall starts to dominate, and lists what breaks when vanilla attention is scaled.

## 1. Softmax attention cost

### 1.1 The operation, exactly

Scaled dot-product attention, as defined in the original Transformer paper [1, §3.2.1]:

```
Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) · V
```

Per head, with sequence length `n` and head dimension `d`:

| step | expression | shape | cost |
|---|---|---|---|
| scores | `S = Q Kᵀ` | `n × n` | `2 n² d` FLOPs |
| scale + softmax | `P = softmax(S / √d)` row-wise | `n × n` | `~4 n²` elementwise ops |
| weighted sum | `O = P V` | `n × d` | `2 n² d` FLOPs |
| projections | `Q,K,V,O` linear maps | `n × d_model` | `8 n d_model²` FLOPs |

So one attention layer, forward, over `h` heads with `d_model = h·d`:

```
attention FLOPs = 4 · n² · d_model   +   8 · n · d_model²
                  └── quadratic ──┘       └── linear ──┘
```

The quadratic term comes entirely from the two `n × n` matmuls. The softmax itself is not where the FLOPs go, but it is where the *memory traffic* goes: it touches all `n²` scores several times (max, exp, sum, divide).

The original paper already admitted this in its Table 1 [1]: self-attention has complexity `O(n² · d)` per layer, against `O(n · d²)` for a recurrent layer and `O(k · n · d²)` for a convolution. Its compensating advantage is the maximum path length: `O(1)` for self-attention versus `O(n)` for recurrence. The quadratic cost is the price of the property that made Transformers win: every token reaches every other token in one step, and all `n` positions run in parallel.

Concrete count (computed from the formula): `n = 4096`, `d = 128` per head, 32 heads → `2·n²·d = 4.3 GFLOP` per head for `QKᵀ`, another `4.3` for `PV`, so ~`275 GFLOP` per layer and ~`8.8 TFLOP` for a 32-layer forward pass. Same layer at `n = 128k` is 1024× the attention work.

### 1.2 Why the `n²` is structural, not a bad implementation

- Every output token must mix information from every input token. Dense all-pairs attention is the most direct way to do that.
- The softmax denominator for row `i` is `Σ_j exp(s_ij)`: it depends on *all* keys. You can tile the row and carry a running max and sum (the online-softmax trick FlashAttention uses [2]), but you cannot make the row independent of the other `n−1` entries.
- Remove the softmax and the matrix product becomes associative:
  `(φ(Q) φ(K)ᵀ) V = φ(Q) (φ(K)ᵀ V)`, and `φ(K)ᵀ V` is only `d × d`. Cost becomes `O(n d²)` instead of `O(n² d)` [12]. That is exactly linear attention, and it changes the model, not just the kernel.
- Keep the softmax and you can only approximate it: Performer approximates the softmax kernel with random features at `O(L d² log d)` [9]; Nyströmformer approximates the attention matrix with Nyström landmarks at `O(n)` [10]; Linformer projects keys and values to a fixed length, exploiting the empirical low rank of the attention matrix, at `O(n)` [8]. Each buys linear cost by giving up exactness or expressivity.

That trade-off is the axis of the whole section: **exact softmax attention is quadratic; every sub-quadratic method here either restricts which pairs are computed, approximates the softmax, or changes the architecture.**

### 1.3 Memory is the sharper edge

Time is `n²`; memory is `n²` too, and memory is what kills first.

The FlashAttention paper states it plainly [2]: standard implementations materialize `S` and `P` to HBM, which takes `O(N²)` memory. With batch `b` and `h` heads, that is `b · h · n²` entries per layer; in fp16, `2 · b · h · n²` bytes.

Korthikanti et al. derive the activation memory per Transformer layer exactly [32]:

```
activations per layer = s · b · h · (34 + 5 · a · s / h)  bytes   (fp16)
```

where `a` is the number of heads, `s` the sequence length, `b` the micro-batch, `h` the hidden size. The `5·a·s²·b` term is the attention part: softmax output (`2as²b`) + softmax dropout mask (`as²b`) + the dropout output needed to multiply by `V` (`2as²b`). Everything else in the formula is linear in `s`; this term is quadratic. That single term is why long-context training needs recomputation or sequence parallelism.

Worked numbers (computed; fp16, per head and then for 32 heads):

| `n` | scores per head | fp16 per head | fp16 × 32 heads | attention TFLOP/layer (`d=4096`) |
|---|---|---|---|---|
| 1k | 1.05 M | 2.1 MB | 67 MB | 0.017 |
| 4k | 16.8 M | 33.6 MB | 1.07 GB | 0.275 |
| 32k | 1.07 B | 2.15 GB | 68.7 GB | 17.6 |
| 128k | 17.2 B | 34.4 GB | 1.1 TB | 282 |
| 1M | 1.1 T | 2.2 TB | 70 TB | 18,000 |

At 128k tokens, one layer's score matrices for 32 heads would need about 1.1 TB if materialized. Nothing stores that. FlashAttention does not; but the FLOPs column stays.

### 1.4 Decode: the KV cache

At inference, generating token `t+1` only needs `Q` for the new token, but `K` and `V` for all previous tokens. Caching them costs, per token, `2 · L · h_kv · d_head` elements, i.e. `4 · L · h_kv · d_head` bytes in fp16.

- Llama 3 (70B-class: 80 layers, 8 KV heads, `d_head = 128`, GQA [34, 19]): `320 KiB` per token → **≈ 40 GiB for a 128k-token request**.
- The same model with full MHA (64 KV heads) would need 8× that: 2.5 MiB per token, ≈ 320 GiB.
- Multi-query attention [18] shares one KV head across all query heads; grouped-query attention [19] shares within groups; multi-head latent attention caches a compressed latent vector and reported a **93.3% KV-cache reduction** over DeepSeek 67B [20].

Per-token attention cost when decoding at position `t` is `O(t·d)`; summed over `n` generated tokens it is `O(n²·d)` again. The cache does not remove the quadratic total, it trades recomputation for memory traffic. And the cache's *capacity* is linear in context, which is what limits how many requests fit on a GPU. vLLM measured that prior serving systems used as little as **20.4%** of their KV-cache memory for actual token state (the rest reserved, internally or externally fragmented); PagedAttention gets that near zero and yields 2–4× throughput [21].

## 2. The quadratic wall

### 2.1 Doubling

The score count is exactly `n²`. Each doubling of context multiplies it by four:

```
1k → 1.05M      2k → 4.19M      4k → 16.8M     8k → 67.1M
16k → 268M      32k → 1.07B     64k → 4.29B    128k → 17.2B     1M → 1.1T
```

This is why long context feels qualitatively different from "a bit more context": going from 4k to 128k is 32× the tokens but **1024×** the scores. It is also why the 2023 round of long-context models (GPT-4 32k, MPT 65k, Claude 100k, quoted in [3]) triggered a wave of attention work, and why 1M-token models [33] need more than a bigger GPU.

### 2.2 Where the wall starts to dominate

Attention per layer is `4 n² d`; the MLP with `d_ff = 4d` is `16 n d²`. Their ratio is:

```
attention / MLP = n / (4 d_model)
```

So attention and the MLP cost the same at `n ≈ 4·d_model`: about 16k tokens for `d_model = 4096`, 32k for 8192. (The causal mask halves attention, moving the crossing to `8·d_model`; the order of magnitude stands.) Below the crossing, context is cheap and the MLP dominates. Above it, the context dominates, and at 128k with `d_model=4096` attention is ~8× the MLP. The Llama 3 report says the same thing from the training side: "the compute in self-attention layers grows quadratically in the sequence length" [34].

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Attention cost divided by MLP cost against context length on log-log axes. The ratio is n over 4 d, so it crosses 1 at n equals 4 times d model, about 16 thousand tokens when d model is 4096. Left of the crossing the MLP dominates, right of it attention dominates.">
<defs><marker id="r241a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="60" y="30">attention cost ÷ MLP cost</text>
<path class="ln" d="M60,240 H452" marker-end="url(#r241a)"/>
<path class="ln" d="M60,240 V40" marker-end="url(#r241a)"/>
<path class="gr dash" d="M60,120 H450"/>
<path class="la" d="M60,192.8 L325.7,60"/>
<circle class="fa" cx="205.7" cy="120" r="4"/>
<text class="s ac" x="214" y="112">equal at n = 4·d_model</text>
<text class="s m" x="214" y="130">≈ 16k for d = 4096</text>
<text class="s m" x="90" y="228">MLP dominates</text>
<text class="s m" x="340" y="84">attention dominates</text>
<path class="gr" d="M60,244 V236 M180,244 V236 M300,244 V236 M420,244 V236"/>
<text class="s m" x="60" y="262" text-anchor="middle">1k</text>
<text class="s m" x="180" y="262" text-anchor="middle">10k</text>
<text class="s m" x="300" y="262" text-anchor="middle">100k</text>
<text class="s m" x="420" y="262" text-anchor="middle">1M</text>
<text class="s m" x="444" y="262">n</text>
<text class="s m" x="52" y="244" text-anchor="end">0.01</text>
<text class="s m" x="52" y="184" text-anchor="end">0.1</text>
<text class="s m" x="52" y="124" text-anchor="end">1</text>
<text class="s m" x="52" y="64" text-anchor="end">10</text>
</svg>
<figcaption>Attention cost grows as n² but the MLP only as n, so the ratio n/(4d) crosses 1 at n = 4·d_model. Both axes are log.</figcaption>
</figure>

A more visceral version of the same fact: per-token attention work in a forward pass is `4 · L · n · d_model`. At `n = 128k`, `L = 32`, `d_model = 4096`, that is ≈ 69 GFLOP per token, more than the 42 GFLOP per token (`6P`) of a whole 7B-parameter model. At 2k context it was 1.1 GFLOP per token. The same model, 64× the context, 64× the attention work per token.

### 2.3 Wall-clock: the memory hierarchy, not just FLOPs

On a GPU, arithmetic is cheap and moving data is expensive. The FlashAttention paper [2] quantifies the machine: an A100 has 40–80 GB of HBM at 1.5–2.0 TB/s, and ~192 KB of SRAM per SM (about 20 MB in total), with SRAM an order of magnitude faster.

- Standard attention does `Θ(N d + N²)` HBM accesses.
- FlashAttention does `Θ(N² d² M⁻¹)` HBM accesses (`M` = SRAM size), and the authors prove no exact attention algorithm can asymptotically beat that for all `M` [2, Theorem 2 and Proposition 3].
- At `N = 128k`, `d = 128`: `N·d ≈ 16.8M` versus `N² ≈ 17.2B`; the quadratic term is ~1000× the linear one. That traffic, not the multiply count, is why naive attention stalls.

FlashAttention is exact: same math, no approximation. Its wins are wall-clock and memory, not asymptotics: 2–4× speedup and linear memory [2, 3]; FA2 reached 50–73% of A100 peak (225 TFLOPs/s, 72% model FLOPs utilization) [3]; FA3 reached 75% utilization on H100 with FP16 (740 TFLOPs/s) and ~1.2 PFLOP/s with FP8 [4]. For comparison, Ring Attention notes that self-attention has a lower MFU than the feed-forward block [31] even before communication.

### 2.4 What the wall does to a training run

- **Activations.** The `5as²b` term in [32] grows quadratically. Either the micro-batch shrinks (wasting GPU memory and time) or activations are recomputed (extra compute) or the sequence is sharded across devices (Ring Attention distributes blocks and overlaps K/V communication with compute [31]).
- **Compute.** Per-token cost grows linearly with context, so for a fixed token budget total cost grows quadratically with context. That is why long-context training is usually done by extending a short-context model (RoPE scaling, ALiBi) rather than pretraining at full length [24, 25].
- **Distributed memory.** At 128k a single sequence's activations exceed one GPU; sequence parallelism becomes mandatory, not an optimization [31].
- **Data.** Longer contexts are also rarer and more correlated; the scaling-law work on compute-optimal training [26, 27] was done at short context.

### 2.5 What the wall does to inference

- **Prefill** is one forward pass over `n` tokens: `O(n²d)`, the same wall as training.
- **Decode** is `O(n·d)` per token with the KV cache, but `O(n²)` over the whole generation, and the cache is `O(n)` bytes per request.
- **Serving** turns that into throughput: longer requests mean fewer concurrent requests and more memory spent per request, which is exactly what PagedAttention and KV-sharing methods (MQA/GQA/MLA) attack [18, 19, 20, 21].

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three faces of the same wall. Compute: 4 n squared d model FLOPs per layer, four times per context doubling. Score memory: n squared entries per head, 2.1 gigabytes per head at 32k and 34 at 128k. KV cache: grows with every token, about 40 gibibytes per request for a 70B-class GQA model at 128k.">
<text class="h" x="20" y="22">Three faces of the wall</text>
<rect class="bxa" x="20" y="38" width="440" height="52" rx="5"/>
<text class="s" x="32" y="58">Compute</text>
<text class="s mono" x="130" y="58">4·n²·d_model FLOPs per layer</text>
<text class="s m" x="32" y="78">doubling context → 4× FLOPs</text>
<rect class="bxw" x="20" y="104" width="440" height="52" rx="5"/>
<text class="s" x="32" y="124">Score memory</text>
<text class="s mono" x="130" y="124">n² entries per head (2n² bytes fp16)</text>
<text class="s m" x="32" y="144">32k: 2.1 GB/head · 128k: 34 GB/head</text>
<rect class="bxw" x="20" y="170" width="440" height="52" rx="5"/>
<text class="s" x="32" y="190">KV cache</text>
<text class="s mono" x="130" y="190">grows with every token</text>
<text class="s m" x="32" y="210">70B-class GQA, 128k: ≈ 40 GiB per request</text>
<text class="s m" x="20" y="242">Kernels fix the first two; cache sharing fixes the third.</text>
</svg>
<figcaption>Same quadratic fact seen as FLOPs, as score memory and as inference cache: the first two quadruple when the context doubles, the cache doubles but is paid per request.</figcaption>
</figure>

## 3. Vanilla attention scaling limitations

"Vanilla" here means full dense softmax self-attention: all `n²` pairs, exact softmax, no sparsity, no approximation, materialized or tiled. Its limitations, in the order they bite:

1. **Quadratic compute.** `O(n²·d)` per layer [1]. Doubling context quadruples attention FLOPs.
2. **Quadratic score memory.** `O(n²)` per head to store `S`/`P` [2]; `b·h·n²` per layer, and `5as²b` bytes of the activation formula [32].
3. **Quadratic HBM traffic.** `Θ(Nd + N²)` memory accesses [2]: at long context the GPU is moving the matrix, not multiplying it.
4. **Attention overtakes the MLP.** At `n ≈ 4·d_model` attention stops being a tax and becomes the dominant FLOP term (derived above); every doubling after that makes the context, not the model, the bill.
5. **KV cache capacity.** The decode cache grows with every token and every concurrent request [18, 19, 20, 21]; it is the memory that limits batch size, not the weights.
6. **Per-token cost linear in context.** Total generation over `n` tokens is `O(n²d)` even with a perfect cache.
7. **Position extrapolation.** The model saw `n_train` positions in training; beyond that, attention scores drift and quality degrades. ALiBi [24] and RoPE [25] (plus interpolation variants) exist because of this.
8. **Softmax does not decompose.** Without dropping or approximating it, the `n × n` matrix cannot be factored into a small state [12, 9]; exact linearization is not available.
9. **Wasted work.** Dense attention computes all pairs even though the attention matrix is typically sparse [7] and empirically low rank [8]. Most of the `n²` entries matter little.
10. **Parallelism has a communication price.** The math parallelizes over `n`, but at long `n` a single sequence must be split across devices, adding all-gathers and ring communication [31].
11. **Long context ≠ long-context use.** Even when the cost is paid, models use the middle of a long context poorly: accuracy on multi-document QA and key-value retrieval is highest when the answer is at the start or end and drops in the middle [22]. Gemini 1.5 reports near-perfect needle recall to 1M tokens [33], which shows the *retrieval* capability scales, not that reasoning over the whole context is free.

## 4. The escape routes (map of the rest of the section)

The survey by Tay et al. [23] groups these into fixed-pattern, learnable-pattern, low-rank, kernel and recurrence families; the table gives one line per idea.

| idea | what it refuses to compute | complexity | sources |
|---|---|---|---|
| fixed sparse patterns | most pairs | `O(n√n)` Sparse Transformer, `O(n·w)` Longformer / Mistral SWA, `O(n)` BigBird | [11, 5, 6, 29] |
| hashing / LSH | pairs in different buckets | `O(n log n)` | [7] |
| low rank | the full rank of the score matrix | `O(n)` | [8] |
| kernel approximation | the exact softmax | `O(n d² log d)` Performer, `O(n)` Nyström | [9, 10] |
| drop softmax | the normalization | `O(n d²)` linear attention | [12, 15, 16] |
| state space / convolution | attention itself | `O(n log n)` FFT convolution, `O(n)` selective scan | [13, 14, 17, 35] |
| IO-aware exact attention | HBM round-trips (not FLOPs) | `O(n²)` FLOPs, `O(n)` memory | [2, 3, 4] |
| KV sharing / paging | cache duplication | `O(n)` cache, near-zero waste | [18, 19, 20, 21] |
| sequence parallelism | per-device memory | linear memory across devices | [31] |
| segment recurrence | recomputing past segments | `O(n²)` per segment, longer effective context | [28] |
| dilated / hierarchical patterns | distant pairs at full resolution | `O(n·d)` LongNet | [30] |

## The pattern

The `n × n` score matrix is the wall, and every family is a different answer to "which part of it do I refuse to compute or store?" Sparse attention computes fewer entries; low-rank and kernel methods compress it; linear attention and SSMs replace it with a small recurrent state; FlashAttention keeps it but never lets it touch HBM; KV-sharing and paging shrink its inference shadow. Each answer trades something away: exactness, expressivity, wall-clock, or memory. That is why no single method replaced softmax attention, and why the modern stack mixes several of them.

## What is still missing

- A measured (not derived) attention-vs-MLP FLOP split for a modern 128k-context model.
- The quality side of the wall: attention entropy and "effective context" at long `n`; the lost-in-the-middle result [22] is a symptom, not a full account.
- Hardware-specific numbers beyond A100/H100 (newer GPU generations, TPUs).

## Sources

1. Vaswani et al., *Attention Is All You Need*, 2017. https://arxiv.org/abs/1706.03762
2. Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022. https://arxiv.org/abs/2205.14135
3. Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, 2023. https://arxiv.org/abs/2307.08691
4. Shah et al., *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*, 2024. https://arxiv.org/abs/2407.08608
5. Beltagy et al., *Longformer: The Long-Document Transformer*, 2020. https://arxiv.org/abs/2004.05150
6. Zaheer et al., *Big Bird: Transformers for Longer Sequences*, 2020. https://arxiv.org/abs/2007.14062
7. Kitaev et al., *Reformer: The Efficient Transformer*, 2020. https://arxiv.org/abs/2001.04451
8. Wang et al., *Linformer: Self-Attention with Linear Complexity*, 2020. https://arxiv.org/abs/2006.04768
9. Choromanski et al., *Rethinking Attention with Performers*, 2021. https://arxiv.org/abs/2009.14794
10. Xiong et al., *Nyströmformer: A Nyström-Based Algorithm for Approximating Self-Attention*, 2021. https://arxiv.org/abs/2102.03902
11. Child et al., *Generating Long Sequences with Sparse Transformers*, 2019. https://arxiv.org/abs/1904.10509
12. Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, 2020. https://arxiv.org/abs/2006.16236
13. Gu et al., *Combining Recurrent, Convolutional, and Continuous-time Models with Linear State-Space Layers*, 2021. https://arxiv.org/abs/2110.13985
14. Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, 2023. https://arxiv.org/abs/2312.00752
15. Sun et al., *Retentive Network: A Successor to Transformer for Large Language Models*, 2023. https://arxiv.org/abs/2307.08621
16. Peng et al., *RWKV: Reinventing RNNs for the Transformer Era*, 2023. https://arxiv.org/abs/2305.13048
17. Dao & Gu, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*, 2024. https://arxiv.org/abs/2405.21060
18. Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need*, 2019. https://arxiv.org/abs/1911.02150
19. Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, 2023. https://arxiv.org/abs/2305.13245
20. DeepSeek-AI, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*, 2024. https://arxiv.org/abs/2405.04434
21. Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, 2023. https://arxiv.org/abs/2309.06180
22. Liu et al., *Lost in the Middle: How Language Models Use Long Contexts*, 2023. https://arxiv.org/abs/2307.03172
23. Tay et al., *Efficient Transformers: A Survey*, 2020. https://arxiv.org/abs/2009.06732
24. Press et al., *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation*, 2021. https://arxiv.org/abs/2108.12409
25. Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021. https://arxiv.org/abs/2104.09864
26. Hoffmann et al., *Training Compute-Optimal Large Language Models*, 2022. https://arxiv.org/abs/2203.15556
27. Kaplan et al., *Scaling Laws for Neural Language Models*, 2020. https://arxiv.org/abs/2001.08361
28. Dai et al., *Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context*, 2019. https://arxiv.org/abs/1901.02860
29. Jiang et al., *Mistral 7B*, 2023. https://arxiv.org/abs/2310.06825
30. Ding et al., *LongNet: Scaling Transformers to 1,000,000,000 Tokens*, 2023. https://arxiv.org/abs/2307.02486
31. Liu et al., *Ring Attention with Blockwise Transformers for Near-Infinite Context*, 2023. https://arxiv.org/abs/2310.01889
32. Korthikanti et al., *Reducing Activation Recomputation in Large Transformer Models*, 2022. https://arxiv.org/abs/2205.05198
33. Gemini Team, *Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context*, 2024. https://arxiv.org/abs/2403.05530
34. Llama Team, *The Llama 3 Herd of Models*, 2024. https://arxiv.org/abs/2407.21783
35. Poli et al., *Hyena Hierarchy: Towards Larger Convolutional Language Models*, 2023. https://arxiv.org/abs/2302.10866
