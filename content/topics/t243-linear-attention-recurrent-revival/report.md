# 243 — Linear attention and the recurrent revival: linear → RetNet / RWKV → SSMs → hybrids

**Part:** 06 Sequence Models & Transformers > Efficient Attention and Long Context
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Softmax attention compares every token with every other token, so both compute and memory grow with the square of the context. Linear attention keeps the same "compare query with key, read value" idea but forces the similarity into a form that can be regrouped: instead of materialising the `n × n` score matrix, it multiplies keys by values first and keeps a fixed-size running state. That single algebraic move turns attention into an RNN you can train in parallel. Once the state exists, an entire family follows: gated variants (GLA, DeltaNet), decay variants (RetNet), the RWKV line, state space models (S4, Mamba), and finally the hybrids shipping in production LLMs today.

This report covers the eight subtopics in the task (motivation, rearranging the math, mechanism, state, implementation, limitations, Performer's random features, AFT), then follows the lineage from 2016 to 2025.

## 1. Motivation: the quadratic wall

For a sequence of `n` tokens with `d`-dimensional queries, keys and values, standard attention costs:

- Compute: `O(n² d)` to form `QKᵀ` and multiply by `V`.
- Memory: `O(n²)` to store (or stream) the score matrix, plus a KV cache that grows by `2 · n · d` per layer at inference.

Doubling context quadruples the work of attention. Long-context use cases (documents, codebases, audio, video, agent traces) want hundreds of thousands to millions of tokens, so the quadratic term dominates everything else in the model.

The first family of fixes was **sparsity / low rank**: only compute some of the `n²` entries (Longformer, BigBird) or project away the sequence axis (Linformer: project K and V to `k` rows with learned matrices, cost `O(nk)`, arXiv:2006.04768). These pick or shrink the matrix. The second family, **linear attention**, changes the algebra so the matrix never has to exist.

## 2. Linear attention: rearranging the math

Standard attention, one query row `i`:

```
o_i = Σ_j  exp(q_i · k_j) v_j  /  Σ_j exp(q_i · k_j)
```

Replace the exponential of a dot product with a kernel `sim(q, k) = φ(q)ᵀ φ(k)`, where `φ` maps a `d`-vector to some feature vector (of dimension `d'`). Then:

```
o_i = Σ_j φ(q_i)ᵀ φ(k_j) v_j / Σ_j φ(q_i)ᵀ φ(k_j)
    = φ(q_i)ᵀ (Σ_j φ(k_j) v_jᵀ) / φ(q_i)ᵀ (Σ_j φ(k_j))
```

The sums do not depend on `i`. Compute them once: `Σ φ(k_j) v_jᵀ` is a `d' × d` matrix and `Σ φ(k_j)` is a `d'` vector. Every query then costs one vector-matrix product. This is **exactly** the identity `(φ(Q)φ(K)ᵀ)V = φ(Q)(φ(K)ᵀV)`, and it is the whole trick: matrix multiplication is associative, so parenthesise it the cheap way.

- Standard order: `(n × n)` then `(n × d)` → `O(n² d)`.
- Linear order: `(d' × n)(n × d)` then `(n × d')(d' × d)` → `O(n d' d)`, and with `d' = d`, `O(n d²)`.

For a fixed head size `d`, that is linear in `n`. The paper is Katharopoulos, Vyas, Pappas, Fleuret, *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* (ICML 2020, arXiv:2006.16236). It reports up to 4000× faster autoregressive prediction than a standard Transformer on very long sequences (their claim, on their setup), while matching it on several tasks.

**Caveat:** the kernel is now fixed, not learned from data. You are not approximating softmax exactly; you are choosing a different attention distribution. That choice is what every later variant argues about.

## 3. Mechanism: feature maps and masking

Common choices for `φ`:

| `φ(x)` | Used by | Note |
|---|---|---|
| `elu(x) + 1` | linear attention (2020) | always positive, so the denominator never cancels to zero |
| `exp(ωᵀx − ‖x‖²/2)` (random `ω`) | Performer | unbiased estimate of softmax |
| `σ_q(q)` elementwise, `exp(k)` | AFT | no dot product at all |
| elementwise decay gates | RetNet, RWKV, GLA | state is multiplied by a forget factor |

Why positivity matters: the denominator `Σ_j φ(q_i)ᵀφ(k_j) = φ(q_i)ᵀ Σ_j φ(k_j)` is a sum of non-negative terms when `φ ≥ 0`, so it is a proper normaliser. With signed features the "attention weights" could be negative and the output could blow up.

**Causal masking.** Language models may not look ahead. In the non-causal form you mask the `n × n` matrix; in the linear form you use a *prefix* sum instead:

```
s_i = s_{i-1} + φ(k_i) v_iᵀ        (state, d' × d)
z_i = z_{i-1} + φ(k_i)             (normaliser, d')
o_i = φ(q_i)ᵀ s_i / (φ(q_i)ᵀ z_i)
```

Each token updates the state, then reads it. This is a first-order linear recurrence, and it can be computed with a parallel scan just like any other prefix sum.

## 4. State: the recurrent view

The state `s_i` is the entire past compressed into `d' × d` numbers. It does not grow with context. That gives three properties:

1. **`O(1)` inference per token**: one outer product to write, one matrix-vector product to read, constant memory. This is exactly the decode loop of an RNN.
2. **Parallel training**: the same recurrence is a prefix scan, so a GPU can train it like a convolution/attention layer, not token by token.
3. **A bottleneck**: anything not written into `s` is gone. `s` is a fixed-size summary, so the model cannot do exact lookup of an arbitrary earlier token unless the information happens to be in the state.

This "state" view is why the 2020 paper is titled *Transformers are RNNs*. The dual identity (attention for training, RNN for inference) is the recurring theme of everything after it.

A practical middle ground is the **chunkwise** form: split the sequence into blocks of length `c`; within a block use the quadratic attention form (cheap because `c` is small, and hardware-friendly), and pass the state across blocks with a recurrence. Cost `O(n c d + n d²/c)`, which balances the two terms. RetNet, GLA, DeltaNet and Mamba-2 all use variants of this.

## 5. Implementation

A minimal causal linear-attention layer in PyTorch (the core, not the fast kernel):

```python
import torch, torch.nn.functional as F

def phi(x):                       # feature map: keep it positive
    return F.elu(x) + 1

def linear_attn(q, k, v):          # q,k,v: (B, T, H, D)
    q, k, v = phi(q), phi(k), v
    s = torch.zeros(*q.shape[:3], v.shape[-1], device=q.device)   # state (B,H,D,Dv)
    z = torch.zeros(*q.shape[:3], 1, device=q.device)              # normaliser
    out = []
    for t in range(q.shape[1]):    # naive recurrence; a real impl uses a scan
        s = s + k[:, t].unsqueeze(-1) @ v[:, t].unsqueeze(-2)
        z = z + k[:, t].unsqueeze(-1)
        out.append((q[:, t].unsqueeze(-2) @ s) / (q[:, t].unsqueeze(-2) @ z + 1e-6))
    return torch.cat(out, dim=1)
```

The training version replaces the loop with a cumulative sum (or a chunked scan) so it runs in parallel; the math is identical. Production kernels (FlashLinearAttention, FLA library, Mamba's selective scan) fuse the scan and keep intermediate tiles in SRAM.

## 6. Limitations

Linear attention is not a free lunch. The fixed state trades recall for cost.

- **Weights are flatter.** Because `φ` is a fixed positive map with no exponentiation of a dot product, the attention distribution is much closer to uniform than softmax's. Softmax can put nearly all mass on one key; `elu+1` features cannot sharpen as much.
- **Associative recall is the weak spot.** Zoology (Arora et al., arXiv:2312.04927) pretrained 17 attention and gated-convolution models and found SoTA gated-convolution architectures still trail attention by up to ~2.1 perplexity points on the Pile; **82% of that gap** is explained by in-context associative recall ("Hakuna Matata means no worries ... Hakuna Matata it means → ?"). A 70M-parameter attention model beats a 1.4B gated-convolution model on the AR slice (2.41 vs 3.43 ppl).
- **State tracking is not solved by state.** *The Illusion of State in State-Space Models* (Merrill, Petty, Sabharwal, ICML 2024, arXiv:2404.08819) proves S4/Mamba-style SSMs sit in `TC⁰` and cannot solve permutation composition (`S5`), the same limitation as Transformers. Being recurrent does not automatically buy sequential reasoning.
- **Copying long strings.** *Repeat After Me* (Jelassi et al., ICML 2024, arXiv:2402.01032) shows a 2-layer Transformer can copy a string of exponential length, while fixed-state models cannot.
- **Nothing can be looked up exactly.** If a rare fact appears once in 100k tokens and the state has already overwritten it, it is gone. This is the main practical reason hybrids keep a few full-attention layers.

## 7. Performer: random features

The kernel in 2020 linear attention is hand-chosen. Performer (Choromanski et al., arXiv:2009.14794, ICLR 2021) asks: can we choose `φ` so that `φ(q)ᵀφ(k) ≈ exp(qᵀk)`, i.e. approximate *softmax* attention?

Their method is **FAVOR+** (Fast Attention Via positive Orthogonal Random features):

```
φ(x) = (1/√m) · exp(−‖x‖²/2) · [exp(ω₁ᵀx), …, exp(ω_mᵀx)] ,   ω_i ~ N(0, I_d)
```

Then `E[φ(x)ᵀφ(y)] = exp(xᵀy)` (because `E[exp(ωᵀ(x+y))] = exp(‖x+y‖²/2)` and the Gaussian normaliser cancels). It is an unbiased estimator of the softmax kernel.

Two refinements matter:

- **Positive features** (`exp`, not `cos`) keep the normaliser non-negative and make training stable.
- **Orthogonal** random directions (Gram–Schmidt on blocks of the random matrix, possible while `m ≤ d`) reduce the estimator's variance, so fewer features `m` are needed.

Cost is `O(n m d)` time and `O(m d)` state. In attention form: `Att = D̂⁻¹ (Q' ((K')ᵀ V))`, with `D̂` the row sums. Performer also works for `m > d` (with a different construction) and is a general recipe: any kernel with a finite feature map can be plugged into the same associativity trick.

## 8. AFT: attention-free Transformer

*An Attention Free Transformer* (Zhai et al., Apple, arXiv:2105.14103, 2021) goes further: drop the query-key dot product entirely.

```
Y_t = σ_q(Q_t) ⊙  (Σ_{t'} exp(K_{t'} + w_{t,t'}) ⊙ V_{t'})  /  (Σ_{t'} exp(K_{t'} + w_{t,t'}))
```

- `w_{t,t'}` is a learned position bias (or a window mask, or zero).
- The `Σ` is over the sequence, so it is a cumulative sum; there is no `n × n` matrix.
- `σ_q` is a sigmoid gate applied per feature.
- Memory is linear in context length *and* feature dimension.

It is interpretable as attention with as many heads as feature dimensions and a factorised attention matrix. Variants: **AFT-full** (global learned bias), **AFT-local** (sliding window of size `s`), **AFT-simple** (`w = 0`), **AFT-conv** (depthwise separable convolution over K and V). AFT's point is that the `exp(K)` factor is shared across queries: each key's contribution is summed once and then reweighted per query.

## 9. The lineage

The dual attention/RNN identity spread into four overlapping families.

### 9a. Decay: RetNet

RetNet (Sun et al., Microsoft, arXiv:2307.08621, 2023) adds a scalar decay per head to the state recurrence:

```
D_nm = γ^(n−m)  (n ≥ m), else 0
Retention(X) = (Q Kᵀ ⊙ D) V          # parallel form
S_n = γ S_{n−1} + K_nᵀ V_n            # recurrent form
O_n = Q_n S_n
```

Three forms of the same computation: parallel (training), recurrent (decode, `O(1)`), and chunkwise recurrent (the practical mix). Each head gets a different decay `γ_i = 1 − 2^(−5−i)`, giving multi-scale memory (one head remembers almost everything, another only a few tokens). GroupNorm on the output helps stability. Microsoft reports 8.4× faster inference and 70% less KV-cache memory versus a comparable Transformer.

### 9b. Gates: RWKV

RWKV (Peng et al., arXiv:2305.13048, EMNLP 2023 Findings) is a linear-attention variant with three twists: the **WKV** operator (a weighted key-value state with a learned decay per channel), **token shift** (each token mixes in the previous token's embedding, a cheap convolution), and a **receptance gate** (the query is a sigmoid gate, not a softmax score). It trains in parallel and decodes as an RNN with constant state; the line scaled to 14B.

Versions:

- RWKV-4 "Dove" (2023): the original paper.
- RWKV-5 "Eagle" (2024): multi-head matrix-valued state.
- RWKV-6 "Finch" (arXiv:2404.05892): data-dependent decay.
- RWKV-7 "Goose" (arXiv:2503.14456, 2025): a generalized delta rule with vector-valued gating and in-context learning rates, `S_t = S_{t−1}(diag(w_t) + z_tᵀ b_t) + v_tᵀ k_t`. The paper proves it can recognize all regular languages and do state tracking, which is beyond `TC⁰` (contrast the SSM result above).

### 9c. Control theory: S4 → Mamba → Mamba-2

State space models are linear recurrences borrowed from control theory:

```
x'(t) = A x(t) + B u(t),   y(t) = C x(t)        # continuous
x_t = Ā x_{t−1} + B̄ u_t,   y_t = C x_t            # after discretisation (zero-order hold)
```

**S4** (Gu et al., arXiv:2111.00396) chooses `A` from the HiPPO theory of optimal memory, keeps it fixed, and computes the whole sequence as a convolution with a kernel using FFTs: `O(n log n)`. It is a linear recurrence with long memory, trained in parallel.

**Mamba** (Gu & Dao, arXiv:2312.00752, 2023) makes the parameters input-dependent: `Δ`, `B`, `C` are functions of the current token (the *selection* mechanism). That breaks the FFT convolution, so it uses a hardware-aware fused parallel scan, keeping tiles in SRAM and avoiding materialising the expanded state in HBM. Selective forgetting is what lets it beat S4 on language.

**Mamba-2** (Dao & Gu, arXiv:2405.21060, ICML 2024) shows the state space duality: a selective SSM is the same object as masked attention with a semiseparable (structured decay) matrix. That yields SSD, a matmul-heavy algorithm 2–8× faster than Mamba-1's scan, and supports a much larger state.

The connection is exact: linear attention with decay is a diagonal SSM; Mamba-2 is linear attention with a structured causal mask.

### 9d. Gated and delta: GLA, DeltaNet

**GLA** (Yang et al., arXiv:2312.06635, ICML 2024) adds a data-dependent 2D forget gate: `S_t = diag(α_t) S_{t−1} + k_t v_tᵀ`. Chunkwise training with FlashLinearAttention is faster than FlashAttention-2 even at 1K tokens, and length generalisation from 2K to 20K+ is demonstrated.

**DeltaNet** (Yang et al., arXiv:2406.06484, NeurIPS 2024) replaces addition with the delta rule (error correction): `S_t = S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`. That is a Householder product per token, which the paper parallelises over the sequence using the WY representation. At 1.3B parameters / 100B tokens: Wikitext ppl 16.87 vs Mamba 17.06, GLA 17.22, Transformer++ 16.85. Hybrids with sliding-window or global attention beat strong Transformer baselines.

### 9e. Hybrids: keeping a little attention

Pure linear models lose on exact recall, so production models mix mostly-linear layers with a few full-attention ones:

| Model | Mix | Scale |
|---|---|---|
| Jamba (AI21, arXiv:2403.19887) | 1 attention : 7 Mamba | 52B total / 12B active, 256K context; 4 GB KV at 256K vs ~32 GB for Mixtral |
| Griffin/Hawk (DeepMind, arXiv:2402.19427) | RG-LRU recurrence + local attention | up to 14B; Griffin matches Llama-2 on 6–7× fewer tokens |
| MiniMax-01 (arXiv:2501.08313) | 7 lightning attention : 1 softmax | 456B total / 45.9B active, 1M train / 4M inference |
| Qwen3-Next-80B-A3B (2025) | 3 : 1 Gated DeltaNet : gated attention | 80B total / 3B active, 262K native context |
| Kimi Linear (arXiv:2510.26692) | 3 : 1 KDA (gated delta rule) : MLA | 48B total / 3B active, 75% KV-cache reduction, up to 6× decoding at 1M |

The pattern: the linear/recurrent layers carry most of the compute and the fixed-state memory, and a small number of attention layers provide exact lookup. The KV cache shrinks by the ratio.

## 10. Historical note: it started as fast weights

The recurrent reading of attention predates the 2020 paper. *Using Fast Weights to Attend to the Recent Past* (Ba, Hinton, Mnih, Leibo, Ionescu, arXiv:1610.06258, 2016) gave an RNN a decaying outer-product memory:

```
A(t) = λ A(t−1) + η h(t) h(t)ᵀ
```

`A(t)` is a short-term memory matrix written by activity and read out by the next state. Linear attention's `s_i` is the same object: a decaying outer-product memory, except its writes are keys times values and its reads are queries. The 2016 paper framed it as "attention over the recent past"; the 2020 paper framed it as "attention without the quadratic matrix". The 2023–25 models frame it as a recurrent layer with gates and a delta rule.

## 11. Timeline

| Year | Step |
|---|---|
| 2016 | Fast weights: decaying outer-product memory in an RNN (arXiv:1610.06258) |
| 2020 | Linformer: low-rank projection of K, V (arXiv:2006.04768) |
| 2020 | Linear attention: `φ(Q)(φ(K)ᵀV)`, recurrent form (arXiv:2006.16236) |
| 2020–21 | Performer: FAVOR+ random features approximate softmax (arXiv:2009.14794) |
| 2021 | AFT: no dot product, linear memory (arXiv:2105.14103) |
| 2021 | S4: HiPPO + FFT convolution (arXiv:2111.00396) |
| 2023 | RetNet: decay + retention, three computation forms (arXiv:2307.08621) |
| 2023 | RWKV: WKV + token shift, RNN inference (arXiv:2305.13048) |
| 2023 | Mamba: selective SSM + parallel scan (arXiv:2312.00752) |
| 2024 | Mamba-2 / SSD: SSM = masked attention (arXiv:2405.21060) |
| 2024 | GLA (arXiv:2312.06635), DeltaNet parallelisation (arXiv:2406.06484) |
| 2024 | Hybrids: Jamba, Griffin, MiniMax-01 |
| 2025 | Qwen3-Next, Kimi Linear, RWKV-7: hybrids at scale |

## Sources

- Katharopoulos et al., *Transformers are RNNs*, ICML 2020: https://arxiv.org/abs/2006.16236
- Choromanski et al., *Rethinking Attention with Performers*, ICLR 2021: https://arxiv.org/abs/2009.14794
- Zhai et al., *An Attention Free Transformer*, 2021: https://arxiv.org/abs/2105.14103
- Wang et al., *Linformer*, 2020: https://arxiv.org/abs/2006.04768
- Ba et al., *Using Fast Weights to Attend to the Recent Past*, 2016: https://arxiv.org/abs/1610.06258
- Sun et al., *Retentive Network*, 2023: https://arxiv.org/abs/2307.08621
- Peng et al., *RWKV*, 2023: https://arxiv.org/abs/2305.13048
- RWKV-7 *Goose*, 2025: https://arxiv.org/abs/2503.14456
- Gu et al., *Efficiently Modeling Long Sequences with S4*, 2021: https://arxiv.org/abs/2111.00396
- Gu & Dao, *Mamba*, 2023: https://arxiv.org/abs/2312.00752
- Dao & Gu, *Transformers are SSMs (Mamba-2)*, ICML 2024: https://arxiv.org/abs/2405.21060
- Yang et al., *Gated Linear Attention*, ICML 2024: https://arxiv.org/abs/2312.06635
- Yang et al., *Parallelizing Linear Transformers with the Delta Rule*, NeurIPS 2024: https://arxiv.org/abs/2406.06484
- Arora et al., *Zoology*, 2023: https://arxiv.org/abs/2312.04927
- Merrill, Petty, Sabharwal, *The Illusion of State in State-Space Models*, ICML 2024: https://arxiv.org/abs/2404.08819
- Jelassi et al., *Repeat After Me*, ICML 2024: https://arxiv.org/abs/2402.01032
- Jamba, AI21, 2024: https://arxiv.org/abs/2403.19887
- Griffin/Hawk, DeepMind, 2024: https://arxiv.org/abs/2402.19427
- MiniMax-01, 2025: https://arxiv.org/abs/2501.08313
- Kimi Linear, 2025: https://arxiv.org/abs/2510.26692
