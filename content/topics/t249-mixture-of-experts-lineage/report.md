# 249 — Mixture of Experts lineage: Switch → Mixtral → DeepSeekMoE

**Part:** 06 Sequence Models & Transformers > Conditional Compute, Merging and Compression
**Status:** done
**Method:** primary papers (arXiv full texts) + official model configs, cross-checked

## Not Every Expert Needs to Show Up

A Mixture of Experts (MoE) layer is a set of expert networks plus a gating network that decides which experts each input uses. The idea is old: Jacobs, Jordan, Nowlan and Hinton's "Adaptive Mixture of Local Experts" (1991) trained several small networks and a gating network together, so each expert could specialize on part of the input space (https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf, as linked by Hugging Face's MoE primer: https://huggingface.co/blog/moe).

The modern version makes the gate **sparse**. Shazeer et al.'s Sparsely-Gated Mixture-of-Experts layer (2017) kept "up to thousands of feed-forward sub-networks" and a trainable gating network that picks "a sparse combination" of them for each example. Their abstract reports "greater than 1000x improvements in model capacity with only minor losses in computational efficiency", and they built a 137B-parameter LSTM language model this way (https://arxiv.org/abs/1701.06538).

Two sentences carry the whole idea:

- **Parameter count and compute per token are decoupled.** More experts add weights, not FLOPs per token, because a token still visits only `k` of them (Mixtral paper, Sec. 2.1: increasing `n` while keeping `K` fixed "increase[s] the model's parameter count while keeping its computational cost effectively constant", https://arxiv.org/abs/2401.04088).
- **The model pays in memory instead.** Every expert must be resident even when idle: MoEs "require high VRAM as all experts are loaded in memory" (https://huggingface.co/blog/moe).

That trade is the reason the architecture exists: at a fixed compute budget you can buy more capacity, and capacity is what scaling laws reward.

## Dense transformer inefficiency

A dense transformer block is `x → attention → FFN`, and the FFN applies the *same* weights to every token. So parameters and FLOPs grow together: doubling the FFN width doubles both the weights and the work per token.

The FFN is where most of the parameters live, which is why it is the part worth sparsifying. For Mixtral 8x7B the config (`mistralai/Mixtral-8x7B-v0.1`, config.json) gives 32 layers, hidden size 4096, expert intermediate size 14336, 8 experts and top-2. One SwiGLU expert is 3 matrices of 4096×14336 ≈ 176M weights; 8 experts × 32 layers is ≈ 45B, while attention is ≈ 1.3B and embeddings ≈ 0.13B. So the experts hold roughly 97% of the model, and a token uses 2 of them. The paper rounds this to "47B parameters, but only 13B active parameters during inference" (https://arxiv.org/abs/2401.04088).

That arithmetic also explains the misleading name. "8x7B" does not mean 56B: only the FFN blocks are replicated, and each expert is the FFN of a 7B model, not a whole 7B model (Hugging Face's launch post says the same: https://huggingface.co/blog/mixtral).

The same accounting at the frontier: DeepSeek-V3 has 671B total parameters and 37B activated per token (https://arxiv.org/abs/2412.19437), so ~5.5% of the weights are used per token. A dense model of the same capacity would cost ~18x the FFN FLOPs per token.

## Turning FFN into experts

The mechanics are simple. A transformer FFN is `FFN(x) = W_2 · act(W_1 x)` with `d_model → d_ff → d_model`. An MoE layer replaces that single FFN with `N` FFNs `E_i` and a router:

```
y = Σ_{i ∈ TopK(router(x))} g_i(x) · E_i(x)
```

Switch Transformer's diagram shows exactly this substitution: the dense FFN is swapped for a "Switch FFN layer" holding several experts, and each token is routed independently (https://arxiv.org/abs/2101.03961).

Design choices along the lineage:

- **Which layers.** GShard replaces every other FFN (Lepikhin et al., https://arxiv.org/abs/2006.16668). Mixtral replaces all FFN blocks (https://arxiv.org/abs/2401.04088). DeepSeekMoE replaces all FFNs except the first layer (https://arxiv.org/abs/2401.06066).
- **How big each expert is.** Switch and Mixtral use a standard FFN per expert. DeepSeekMoE splits each expert into `m` smaller ones with `1/m` the intermediate width and activates `m` times as many, keeping compute constant (Sec. 3.1, https://arxiv.org/abs/2401.06066). In DeepSeekMoE 16B each expert is 0.25× a standard FFN, with 2 shared + 64 routed experts and 6 routed experts activated (Sec. 5.1).
- **Shared experts.** DeepSeekMoE also keeps `K_s` experts that *every* token uses, meant to absorb common knowledge so routed experts need not duplicate it (Sec. 3.2). DeepSeek-V3 uses 1 shared + 256 routed experts per layer (https://arxiv.org/abs/2412.19437).

## Router scoring and top-k

The router is a linear map to one logit per expert followed by a normalization and a top-k cut.

Shazeer et al. (2017) use a **noisy top-k** gate:

```
H(x)_i = (x·W_g)_i + StandardNormal() · Softplus((x·W_noise)_i)
G(x)   = Softmax(KeepTopK(H(x), k))
```

The noise is for exploration and load balance; the top-k cut sets the rest to −∞ so their gates are exactly 0 (https://arxiv.org/abs/1701.06538).

The layer output is the gate-weighted sum of the selected experts:

```
y = Σ_{i ∈ T} p_i(x) · E_i(x),   p_i(x) = softmax(h(x))_i
```

with `T` the top-k indices (Shazeer et al. Eq. 1–2, restated by Switch Sec. 2.1, https://arxiv.org/abs/2101.03961). The gate value multiplies the expert output, so gradients reach the router weights through `p_i` even though the top-k choice itself is discrete.

How `k` moved:

| Model | Router | k |
|---|---|---|
| Shazeer 2017 | softmax, noisy top-k | k > 1 (conjectured necessary) |
| GShard 2020 | softmax, top-2 + random routing for the 2nd | 2 |
| Switch 2021 | softmax, top-1 | 1 |
| Mixtral 2023 | `Softmax(TopK(x·W_g))` | 2 of 8 |
| DeepSeekMoE 2024 | softmax affinity, top-(mK−Ks) routed + Ks shared | 6 of 64 (+2 shared) |
| DeepSeek-V2 2024 | softmax affinity, top-6 + device-limited | 6 of 160 (+2 shared) |
| DeepSeek-V3 2024 | sigmoid affinity, normalized over selected, bias for routing | 8 of 256 (+1 shared) |

Sources: https://arxiv.org/abs/1701.06538, https://arxiv.org/abs/2006.16668, https://arxiv.org/abs/2101.03961, https://arxiv.org/abs/2401.04088, https://arxiv.org/abs/2401.06066, https://arxiv.org/abs/2405.04434, https://arxiv.org/abs/2412.19437.

Switch's key bet was `k = 1`. It argued that top-1 reduces router computation, at least halves each expert's batch, reduces communication, and preserves quality (Sec. 2.1). GShard's top-2 had already shown that a second expert helps, so Switch's result was a real simplification, not a formality: with 128 experts on TPUv3, top-1 matched top-2 MoE quality per step while reaching a quality threshold in less wall-clock time (Table 1).

Mixtral stays at `k = 2` but with 8 experts. Its gate is `Softmax(TopK(x·W_g))`: the top-2 logits are kept first, then softmax normalizes them to sum to 1, so the two weights are relative to each other (Eq. 2, https://arxiv.org/abs/2401.04088). DeepSeek-V3 changed the shape of the score itself: sigmoid instead of softmax, a normalization only among the selected experts, and a per-expert bias `b_i` used *only* to choose the top-k, never to weight the output (Eq. 12–16, https://arxiv.org/abs/2412.19437).

Two alternatives worth knowing:

- **Expert Choice** inverts the direction: each *expert* picks its top-k tokens. Every expert gets a fixed bucket, and tokens get a variable number of experts (https://arxiv.org/abs/2202.09368).
- **BASE layers** turn token-to-expert allocation into a linear assignment problem, so the assignment is optimal and balanced by construction; **hash layers** drop the router entirely and hash tokens to experts (https://arxiv.org/abs/2103.16716, https://arxiv.org/abs/2106.04426).

DeepSeek-V2 and V3 also add a **node/device limit**: a token may be sent to at most `M` devices (M=4 in V3), chosen by summing each node's best scores. This caps all-to-all traffic while keeping most of top-k's quality (V2 Sec. 3.3, V3 Sec. 2.1.2).

## Sparse activation scaling

The pitch is that capacity is a separate scaling axis. The evidence accumulated in steps:

- **Shazeer 2017:** >1000x capacity at minor efficiency cost, 137B LSTM (https://arxiv.org/abs/1701.06538).
- **Switch 2021:** up to 7x pre-training speedup over T5-Base at equal FLOPs per token; the 64-expert Switch-Base matched T5-Base at step 450k after only 60k steps (≈7.5x in steps). Switch-C reached 1.6T parameters with 2048 experts and was 4x faster to a fixed perplexity than T5-XXL (https://arxiv.org/abs/2101.03961).
- **GLaM 2021:** a 1.2T-parameter sparse model that used 1/3 of GPT-3's training energy and half its inference FLOPs, with better zero/few-shot results (https://arxiv.org/abs/2112.06905).
- **Clark et al. 2022:** routed models follow ordinary scaling laws in the dense size *and* in the expert count, which lets you define an "effective parameter count" that puts dense and routed models on one curve (https://arxiv.org/abs/2202.01169).
- **Fine-grained scaling laws 2024:** with expert granularity as an explicit hyperparameter, MoE beats dense at equal budget, the gap widens as scale grows, and making each expert a full FFN is "not optimal at almost any computational budget" (https://arxiv.org/abs/2402.07871).

The diminishing returns are real: Hugging Face's primer notes more experts help but gains taper, especially past 256–512, and inference memory keeps growing (https://huggingface.co/blog/moe). Sparse scaling buys quality per FLOP, not per byte of VRAM.

## MoE forward pass

The tensor story, for a batch `(B, T, C)` with `E` experts and top-`k`:

1. **Flatten:** `(B, T, C) → (B·T, C)`. Each token is an independent row; the MoE layer never mixes tokens.
2. **Score:** `logits = x · W_g`, shape `(B·T, E)`; softmax/sigmoid; keep top-k → `(B·T, k)` indices and weights.
3. **Dispatch:** build token-expert pairs (`B·T·k` rows), sort/permute them by expert, and for each expert take at most `capacity` rows, padding if short.
4. **Compute:** one grouped GEMM per expert (or a block-sparse GEMM over all of them) applies each `E_i` to its own rows.
5. **Combine:** multiply each expert output by its gate weight and scatter-add back to the token's original row.
6. **Reshape:** `(B·T, C) → (B, T, C)`.

Mixtral's paper states the distributed version: with expert parallelism, "tokens meant to be processed by a specific expert are routed to the corresponding GPU for processing, and the expert's output is returned to the original token location", and EP "introduces challenges in load balancing" (https://arxiv.org/abs/2401.04088). DeepSeek-V3 runs 64-way expert parallelism over 8 nodes and overlaps all-to-all dispatch/combine with the MLP compute; it notes the compute-to-communication ratio is about 1:1 without overlap (https://arxiv.org/abs/2412.19437).

A concrete shape example: `B=2, T=4, C=512, E=4, k=2` gives 8 tokens and 16 token-expert pairs; with capacity factor 1.0 the capacity is `8/4 = 2` rows per expert, so an unbalanced router can overflow while another expert sits half empty.

At decode time the arithmetic gets thin: one token per sequence per step, so each expert may get a handful of rows. That is why MoE inference is described as faster at low batch (only `k` experts are read) and higher throughput at large batch (all experts busy) (Mixtral Sec. 1 and 4.1, https://arxiv.org/abs/2401.04088).

## Load balancing

Left alone, the router collapses: a few experts get all the tokens, they train faster, and they get picked even more. Shazeer et al. call this failure mode out and add two soft losses on top of the gate:

- `L_importance = w · CV(Importance(X))²`, where `Importance(X)_i = Σ_x G(x)_i`;
- `L_load = w · CV(Load(X))²`, where `Load(X)_i = Σ_x P(x, i)` is the smooth expected count.

`CV` is the coefficient of variation, so both losses push the vector toward uniform (App. A, https://arxiv.org/abs/1701.06538).

Switch (building on GShard) simplified this to one auxiliary loss per layer:

```
loss = α · N · Σ_i f_i · P_i
f_i = (1/T) Σ_x 1{argmax p(x) = i}      # fraction of tokens sent to expert i
P_i = (1/T) Σ_x p_i(x)                  # mean router probability for i
```

with `α = 0.01`. It is minimized at uniform routing, where it equals 1 (`N · Σ (1/N)(1/N)`), and the multiplier `N` keeps it constant as the expert count changes (Switch Sec. 2.2, https://arxiv.org/abs/2101.03961; GShard's version: https://arxiv.org/abs/2006.16668).

ST-MoE added the **router z-loss**, `L_Z = (1/B) Σ_i log²(Σ_j exp(x_j))`, with coefficient `c_z = 0.001`. It penalizes large router logits, which reduces roundoff error in the softmax and stabilized bf16 training without hurting quality (https://arxiv.org/abs/2202.08906).

The newer alternatives trade the aux loss's interference gradients for structural balance:

- Expert Choice (experts pick tokens) and BASE (optimal assignment) make balance a property of the assignment.
- DeepSeek's **auxiliary-loss-free** strategy adds a bias `b_i` to the routing score and updates it after each step: `b_i ← b_i - γ` for overloaded experts, `+ γ` for underloaded ones (`γ = 0.001` for the first 14.3T tokens in V3, then 0). The bias never enters the gate value. V3 keeps a tiny sequence-wise aux loss (`α = 1e-4`) only to stop extreme imbalance inside a single sequence (https://arxiv.org/abs/2408.15664, https://arxiv.org/abs/2412.19437).
- DeepSeek-V2 layers three losses: expert-level, device-level and communication-level (`α = 0.003, 0.05, 0.02`) to balance both compute and all-to-all traffic (https://arxiv.org/abs/2405.04434).

Does balancing hurt specialization? Mixtral's router analysis found no obvious domain specialization: expert assignment looked similar for arXiv, PubMed and PhilPapers text, with a small difference only for DM Mathematics. What it did find was *syntactic* structure and strong positional locality: consecutive tokens often pick the same experts, more than random especially in higher layers (Sec. 4, https://arxiv.org/abs/2401.04088). DeepSeek-V3 reports that its aux-free model shows *more* expert specialization across layers than an aux-loss baseline (Sec. 4.5.3, https://arxiv.org/abs/2412.19437). So "experts = topics" remains largely unsupported; "experts = token-level patterns" is what the evidence shows.

## Capacity factor

Every expert must have a statically known batch size for compilation, so MoE layers allocate:

```
expert capacity = (tokens per batch / number of experts) × capacity factor
```

(Switch Eq. 3, https://arxiv.org/abs/2101.03961). Tokens beyond capacity are **dropped**: the expert is skipped and the token moves on through the residual connection (Switch Sec. 2.2).

The capacity factor is the knob between wasted compute and lost tokens:

- `CF = 1.0` is exact balance: no padding, but any imbalance drops tokens.
- `CF > 1` adds buffer and slack, at proportional memory and communication cost.
- Switch found low factors (1.0–1.25) worked best and dropped <1% of tokens with a well-tuned aux loss.
- ST-MoE used 1.25 for training and 2.0 for evaluation, and found high capacity factors did not improve fine-tuning quality (https://arxiv.org/abs/2202.08906).
- GShard applies capacity per *group* of tokens: `2N/(G·E)` per group with a per-group dispatch, which is how it keeps the load local rather than global (https://arxiv.org/abs/2006.16668).
- Dropless designs remove the trade-off: MegaBlocks expresses the MoE as block-sparse matmuls and "never drops tokens" (https://arxiv.org/abs/2211.15841), and DeepSeekMoE/V3 report no token dropping in training (https://arxiv.org/abs/2401.06066, https://arxiv.org/abs/2412.19437).

Capacity factor is a systems parameter, not a modelling idea: it exists because a compiled graph needs fixed shapes, and it disappears when the kernel can handle dynamic shapes.

## The lineage in one table

| Year | Work | What it changed | Headline numbers |
|---|---|---|---|
| 1991 | Adaptive Mixture of Local Experts | gate weights experts; no sparsity | small networks |
| 2017 | Sparsely-Gated MoE | noisy top-k, importance/load losses, MoE between LSTM layers | 137B params, up to thousands of experts |
| 2020 | GShard | top-2, expert capacity, group dispatch, random routing, aux loss | 600B, 2048 TPU v3, 4 days, 100 languages |
| 2021 | Switch Transformer | top-1 routing, simplified aux loss, capacity factor, selective bf16 | 1.6T (Switch-C, 2048 experts), 7x speedup |
| 2021 | GLaM | decoder-only sparse LM | 1.2T params, 1/3 GPT-3 energy |
| 2022 | ST-MoE / Expert Choice / BASE / hash layers / MegaBlocks / upcycling / unified scaling laws | stability, assignment, dropless kernels, dense→sparse, scaling theory | 269B ST-MoE, 32 experts |
| 2023 | Mixtral 8x7B | open-weights top-2 MoE that beats Llama 2 70B | 47B total / 13B active, 32k context |
| 2024 | DeepSeekMoE | fine-grained experts + shared experts | 16.4B total / 2.8B active, 64+2 experts |
| 2024 | DeepSeek-V2 | DeepSeekMoE + MLA at scale | 236B / 21B, 160+2 experts |
| 2024 | DeepSeek-V3 | aux-loss-free balancing, sigmoid router, node limit | 671B / 37B, 1+256 experts, 14.8T tokens |
| 2024 | OLMoE | fully open MoE | 7B total / 1B active |
| 2025 | Qwen3-235B-A22B | mainstream open MoE | 235B total / 22B active, 128 experts, top-8 |
| 2025 | Kimi K2 | MoE at 1T scale | 1T total / 32B active |

Sources: the papers cited above; OLMoE https://arxiv.org/abs/2409.02060; Qwen3 https://arxiv.org/abs/2505.09388 and config `Qwen/Qwen3-235B-A22B`; Kimi K2 https://arxiv.org/abs/2507.20534.

## What the three-model spine teaches

- **Switch (2021): make the router boring.** Top-1, one aux loss, a capacity factor, and careful numerics. The lesson was that routing simplicity scales better than routing cleverness.
- **Mixtral (2023): make it normal.** 8 experts, top-2, standard SwiGLU experts, every layer, and a plain softmax gate. Open weights showed that a straightforward MoE beats a much larger dense model and runs like a small one. This is the architecture most people mean by "MoE" today.
- **DeepSeekMoE (2024): make the experts smaller and add a shared one.** Fine-grained segmentation increases the number of expert combinations; shared experts absorb common knowledge. DeepSeek-V3 then removed the aux-loss interference with bias-based balancing.

The open problems are the same in all three: experts are expensive in memory, hard to keep balanced, weakly interpretable, and awkward to serve when a batch is small.

## Sources

- Shazeer et al., 2017: https://arxiv.org/abs/1701.06538
- Lepikhin et al., 2020 (GShard): https://arxiv.org/abs/2006.16668
- Fedus, Zoph, Shazeer, 2021/22 (Switch): https://arxiv.org/abs/2101.03961
- Du et al., 2021 (GLaM): https://arxiv.org/abs/2112.06905
- Zoph et al., 2022 (ST-MoE): https://arxiv.org/abs/2202.08906
- Zhou et al., 2022 (Expert Choice): https://arxiv.org/abs/2202.09368
- Lewis et al., 2021 (BASE): https://arxiv.org/abs/2103.16716
- Roller et al., 2021 (hash layers): https://arxiv.org/abs/2106.04426
- Gale et al., 2022 (MegaBlocks): https://arxiv.org/abs/2211.15841
- Komatsuzaki et al., 2022 (sparse upcycling): https://arxiv.org/abs/2212.05055
- Clark et al., 2022 (unified scaling laws): https://arxiv.org/abs/2202.01169
- Jiang et al., 2024 (Mixtral): https://arxiv.org/abs/2401.04088
- Dai et al., 2024 (DeepSeekMoE): https://arxiv.org/abs/2401.06066
- DeepSeek-AI, 2024 (DeepSeek-V2): https://arxiv.org/abs/2405.04434
- DeepSeek-AI, 2024/25 (DeepSeek-V3): https://arxiv.org/abs/2412.19437
- Wang et al., 2024 (aux-loss-free balancing): https://arxiv.org/abs/2408.15664
- Muennighoff et al., 2024 (fine-grained scaling laws): https://arxiv.org/abs/2402.07871
- OLMoE: https://arxiv.org/abs/2409.02060
- Qwen3: https://arxiv.org/abs/2505.09388
- Kimi K2: https://arxiv.org/abs/2507.20534
- Hugging Face, "Mixture of Experts Explained": https://huggingface.co/blog/moe
- Hugging Face, "Welcome Mixtral": https://huggingface.co/blog/mixtral
