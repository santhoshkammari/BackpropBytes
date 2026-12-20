# 248 — Recent architecture tweaks (2024–26 papers)

**Part:** 06 Sequence Models & Transformers > Efficient Attention and Long Context > Recent architecture tweaks (2024–26 papers)
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt primary sources -> cross-confirm numbers -> point notes -> grow report

## What we are looking at

Between 2024 and 2026 the transformer block did not get replaced. It got **tuned at the edges**, and almost every tweak attacks one of five bills:

1. **What you cache** (KV cache grows with context).
2. **What you attend to** (attention is quadratic in length).
3. **What you remember in a fixed-size state** (linear and recurrent layers).
4. **How you stay stable at scale** (normalization, routing, residual).
5. **How you prove the context actually works** (evaluation).

A useful reading rule: a paper usually changes exactly one of these and claims a win on another. So we track each tweak as *what it changes -> what it saves -> what it costs*. The papers below are the primary sources; numbers are quoted from them, not from memory.

## 1. The KV cache is the first bill: MQA -> GQA -> MLA

At decode time you re-read the whole K/V cache for every new token, so decoding is **memory-bandwidth bound**, not FLOP bound.

- **MQA (multi-query attention)**: keep **one** K/V head shared by all query heads. "the keys and values are shared across all of the different attention heads, greatly reducing the size of these tensors and hence the memory bandwidth requirements of incremental decoding." Quality drops a little. (Shazeer, 1911.02150: https://arxiv.org/abs/1911.02150)
- **GQA (grouped-query attention)**: keep an **intermediate** number of KV heads, each shared by a group of query heads. The paper also gives an "uptraining" recipe that turns an existing MHA checkpoint into GQA/MQA "using 5% of original pre-training compute", and reports "quality close to multi-head attention with comparable speed to MQA". (Ainslie et al., 2305.13245: https://arxiv.org/abs/2305.13245)
- **MLA (multi-head latent attention)**: do not cache K and V at all. Cache one **low-rank latent** per token:

  `c_t^KV = W^DKV h_t`, then `k_t^C = W^UK c_t^KV`, `v_t^C = W^UV c_t^KV`.

  The cache holds only `c_t^KV` (`d_c` numbers per token per layer instead of `2 * n_h * d_h`). At inference "since `W^UK` can be absorbed into `W^Q`, and `W^UV` can be absorbed into `W^O`, we even do not need to compute keys and values out for attention." RoPE is applied to a **decoupled** small slice because a position-sensitive rotation would block that absorption. (DeepSeek-V2, 2405.04434: https://arxiv.org/abs/2405.04434)

The DeepSeek-V2 report gives the payoff against its 67B dense predecessor: **42.5% less training cost, 93.3% smaller KV cache, 5.76x maximum generation throughput**. DeepSeek-V3 keeps MLA and adds DeepSeekMoE, 671B total / 37B active parameters, trained on 14.8T tokens. (2412.19437: https://arxiv.org/abs/2412.19437)

The mental model: **GQA/MQA trade a little quality for cache size; MLA trades a matrix-absorption trick for cache size without giving up heads.** DeepSeek Sparse Attention is implemented in MLA's "MQA mode", where one latent KV entry is shared across all query heads (section 4).

## 2. Exact attention got fast kernels

None of these change the math. They change where the bytes move.

- **FlashAttention**: tile Q/K/V into on-chip SRAM, never materialize the `T x T` score matrix in HBM, and recompute in the backward pass. "IO-aware exact attention"; reported 15% end-to-end speedup on BERT-large, 3x on GPT-2, 2.4x on long-range arena. (2205.14135: https://arxiv.org/abs/2205.14135)
- **FlashAttention-2**: better work partitioning across thread blocks and warps; at the time FA was only reaching "25-40% of the theoretical maximum FLOPs/s". (2307.08691: https://arxiv.org/abs/2307.08691)
- **FlashAttention-3**: Hopper-specific: warp specialization to overlap TMA loads with tensor-core math, interleaved matmul/softmax, and FP8 with incoherent processing. "1.5-2.0x" over FA2, up to 740 TFLOPs/s FP16 (75% utilization), close to 1.2 PFLOPs/s in FP8. (2407.08608: https://arxiv.org/abs/2407.08608)
- **Ring Attention**: split the sequence across devices, compute blockwise attention and FFN, and overlap the KV-block communication with the compute. Context grows with device count, "without resorting to approximations", demonstrated at millions of tokens. (2310.01889: https://arxiv.org/abs/2310.01889)

This is the cheapest win in the whole area: same outputs, less memory traffic. It is also why "efficient attention" papers always report wall-clock, not just FLOPs.

## 3. Long context by not looking everywhere

### Sliding-window layers

A local layer attends only to the last `w` tokens, so cost is `O(T * w)` instead of `O(T^2)`. The catch is that a purely local stack cannot recall something far away, so modern models **interleave** local and global layers.

- **Gemma 2**: 1 local : 1 global, window 4096.
- **Gemma 3**: **5 local layers per global layer**, starting with a local layer, window **1024**. RoPE base is 10k on local layers and 1M on global layers. Context is 128K (32K for the 1B model). The paper's ablations say perplexity barely moves even at 7:1, and the window can shrink a lot; at 32K context, KV overhead falls from 60% (global only) to under 15% with 1:3 and window 1024. (2503.19786: https://arxiv.org/abs/2503.19786)

### Attention sinks

StreamingLLM found that a few **initial tokens** soak up a huge share of attention even when they are not semantically important, and that keeping their KV ("with just 4 initial tokens sufficing") plus a sliding window lets a finite-window model stream forever **without fine-tuning**. (Xiao et al., 2309.17453: https://arxiv.org/abs/2309.17453)

### Banded + dense alternation, with a learned sink

gpt-oss makes the pattern explicit: "attention blocks alternate between banded window and fully dense patterns, where the bandwidth is 128 tokens", 64 query heads of dimension 64 with **8 KV heads** (GQA), RoPE, and the dense layers extended to **131,072** tokens with YaRN. Each head also has "a learned bias in the denominator of the softmax, similar to off-by-one attention and attention sinks, which enables the attention mechanism to pay no attention to any tokens." (2508.10925: https://arxiv.org/abs/2508.10925)

So the 2024-26 stack is often: **local band for most layers, a few dense layers for recall, a sink so the softmax has somewhere to dump mass.**

## 4. Learned sparsity: NSA and DSA

A window is a fixed guess about what matters. The newer idea is to **learn which tokens to keep**.

- **NSA (Native Sparse Attention)**: three parallel paths, "token compression with fine-grained token selection to preserve both global context awareness and local precision": compressed coarse-grained tokens, selected fine-grained tokens, and a sliding window. It is designed to be natively trainable and hardware-aligned, and reports up to **11.6x decoding speedup** at long cached lengths over full attention. (DeepSeek, 2502.11089: https://arxiv.org/abs/2502.11089)
- **DSA (DeepSeek Sparse Attention)**: a small **lightning indexer** scores each query-key pair,

  `I_t,s = sum_j w_t,j * ReLU(q_t,j . k_s)`,

  over a few indexer heads in FP8, and attention keeps only the **top-k = 2048 KV tokens** per query. Training is two-stage:
  - **dense warm-up**: freeze the model, train only the indexer for 1000 steps x 16 sequences x 128K = **2.1B tokens**, with a KL loss between the L1-normalized summed attention distribution and `softmax(I)`;
  - **sparse stage**: select 2048 tokens per query, train model and indexer for 15,000 steps x 480 sequences x 128K = **943.7B tokens** (lr 7.3e-6), with the indexer input detached so the indexer learns only from its own loss.

  (DeepSeek-V3.2-Exp technical report, https://github.com/deepseek-ai/DeepSeek-V3.2-Exp; GLM-5 adopts DSA: 2602.15763 https://arxiv.org/abs/2602.15763)

The important shift: sparsity moved from an **inference trick** (mask after the fact) to a **trained component**. The selector becomes the new bottleneck, and it needs its own warm-up and loss.

## 5. Hybrid layers: attention plus a fixed-size state

Attention has exact recall but `O(T^2)` compute and a cache that grows with `T`. Linear/recurrent layers have `O(T)` compute and a **constant** state per token, but that state is a lossy summary. Hybrids put a few attention layers among many state layers.

- **Mamba**: selective state-space model, parameters depend on the input, linear-time scan. (2312.00752: https://arxiv.org/abs/2312.00752)
- **Mamba-2**: the **SSD** framework shows SSMs and masked attention are two views of structured semiseparable matrices; the core layer is a refinement of Mamba's selective SSM that is **2-8x faster**. (2405.21060: https://arxiv.org/abs/2405.21060)
- **xLSTM**: exponential gating plus two cells, sLSTM (scalar memory, memory mixing) and mLSTM (matrix memory, covariance update, fully parallelizable). (2405.04517: https://arxiv.org/abs/2405.04517)
- **Griffin**: RG-LRU gated linear recurrence; Hawk is the pure RNN, Griffin mixes it with local attention. It "matches the performance of Llama-2 despite being trained on over 6 times fewer tokens", scaled to 14B. (2402.19427: https://arxiv.org/abs/2402.19427)
- **Gated DeltaNet**: gating gives fast memory erasure, the delta rule gives targeted writes; "consistently surpasses existing models like Mamba2 and DeltaNet", and hybrids with sliding-window attention or Mamba-2 layers work even better. (2412.06464: https://arxiv.org/abs/2412.06464)
- **RWKV-7**: a generalized delta rule with vector-valued gating and in-context learning rates, constant memory and time per token; it "can perform state tracking and recognize all regular languages", beyond what Transformers can do under standard complexity conjectures. (2503.14456: https://arxiv.org/abs/2503.14456)

Shipping configurations (2025-26):

| Model | Mix | Size |
|---|---|---|
| Qwen3-Next-80B-A3B | `12 x (3 x (Gated DeltaNet -> MoE) -> 1 x (Gated Attention -> MoE))`, 48 layers | 80B total / 3B active; 512 experts, 10 activated + 1 shared; 262,144 native context, up to 1,010,000 |
| MiniMax-01 | 7 lightning-attention (linear) blocks per softmax block | 456B total / 45.9B active; 32 experts; 1M training, 4M inference |
| Nemotron-H | majority of attention layers replaced by Mamba | 8B and 56B/47B; up to 3x faster inference |
| Kimi Linear | 3:1 KDA (linear) to global MLA | up to 75% KV-cache reduction, up to 6x decode at 1M (model card) |
| Mamba-3 | more expressive recurrence, complex state update, MIMO | +0.6 pp over Gated DeltaNet at 1.5B, +1.2 pp more with MIMO; half Mamba-2's state size at comparable perplexity |

Sources: Qwen3-Next card https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct; MiniMax-01 2501.08313 https://arxiv.org/abs/2501.08313; Nemotron-H 2504.03624 https://arxiv.org/abs/2504.03624; Kimi Linear card https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct; Mamba-3 2603.15569 https://arxiv.org/abs/2603.15569.

The trade is explicit: **state layers buy constant memory and weak exact retrieval; attention layers buy exact recall and a growing cache.** The ratio is the design knob.

## 6. Positions: RoPE scaling and its alternatives

- **RoPE**: encode absolute position as a rotation, which makes the dot product depend on relative offset and gives a long-term decay. (2104.09864: https://arxiv.org/abs/2104.09864)
- **ALiBi**: no position embeddings; add a linear penalty proportional to distance to the attention scores, which extrapolates. (2108.12409: https://arxiv.org/abs/2108.12409)
- **Position interpolation (PI)**: squeeze positions into the trained range by linear interpolation. (2306.15595: https://arxiv.org/abs/2306.15595)
- **YaRN**: NTK-by-parts interpolation (interpolate low frequencies, leave high frequencies alone) plus attention-temperature scaling. It needs "10x less tokens and 2.5x less training steps than previous methods" and about **0.1% of the original pre-training data**. (2309.00071: https://arxiv.org/abs/2309.00071)
- **LongRoPE**: non-uniform interpolation found by evolutionary search, "8x extension in non-fine-tuning scenarios", plus a progressive strategy to 2048k. (2402.13753: https://arxiv.org/abs/2402.13753)
- **Base of RoPE bounds context length**: there is an absolute lower bound on the base for a target context, which explains why "just raise the base" can look like context extension without being it. (2405.14591: https://arxiv.org/abs/2405.14591)
- **CoPE**: positions are contextual, incremented only on tokens the model chooses, so it can address the i-th sentence, not just the i-th token. (2405.18719: https://arxiv.org/abs/2405.18719)
- **iRoPE (Llama 4)**: interleaved attention layers **without** positional embeddings among RoPE layers, plus inference-time temperature scaling of attention for length generalization. (Meta blog: https://ai.meta.com/blog/llama-4-multimodal-intelligence/)

The pattern: positions are no longer a fixed table. They are a **frequency schedule** you tune for the context you want, and the schedule interacts with which layers are local.

## 7. Stability and normalization

- **RMSNorm**: drop mean-centering, rescale by the root mean square; cheaper than LayerNorm with comparable behavior. (1910.07467: https://arxiv.org/abs/1910.07467)
- **QK-norm**: normalize queries and keys before the dot product, a standard trick for scaling transformers (used in ViT-22B, 2302.05442: https://arxiv.org/abs/2302.05442).
- **DyT**: replace normalization with `tanh(alpha * x)`, motivated by the tanh-like input-output shape of LayerNorm; matches or exceeds normalized Transformers "mostly without hyperparameter tuning". (2503.10622: https://arxiv.org/abs/2503.10622)
- **QK-clip / MuonClip**: clip QK logits during training with Muon; Kimi K2 trained 15.5T tokens "with zero loss spike". (2507.20534: https://arxiv.org/abs/2507.20534)
- **Hyper-Connections**: replace the residual connection, addressing the seesaw between gradient vanishing and representation collapse (2409.19606: https://arxiv.org/abs/2409.19606).
- **Qwen3-Next** also lists "zero-centered and weight-decayed layernorm" and multi-token prediction among its stability/pretraining changes.

## 8. MoE: capacity without FLOPs

MoE does not make attention cheaper. It makes **parameters cheaper per FLOP**, which is why it pairs with every attention tweak above.

- **Switch**: top-1 routing. (2101.03961)
- **Mixtral 8x7B**: 8 experts per layer, router picks **top-2**, so "47B parameters, but only uses 13B active parameters during inference". (2401.04088: https://arxiv.org/abs/2401.04088)
- **DeepSeekMoE**: **fine-grained** expert segmentation (`mN` experts, activate `mK`) plus **shared experts** that capture common knowledge and reduce redundancy in routed experts. (2401.06066: https://arxiv.org/abs/2401.06066)
- **DeepSeek-V3**: auxiliary-loss-free load balancing, plus multi-token prediction. (2412.19437)
- **2025-26 scale**: Qwen3-Next 512 experts / 10 activated + 1 shared; Kimi K2 384 experts / 8 selected + 1 shared; gpt-oss 128 experts / top-4 with MXFP4-quantized expert weights.

## 9. One more attention tweak: Differential Transformer

Instead of one softmax map, compute two and subtract them with a learned scale. "The subtraction cancels noise, promoting the emergence of sparse attention patterns", where the noise is the mass that attention puts on irrelevant context. (2410.05258: https://arxiv.org/abs/2410.05258)

It is a nice complement to sinks and windows: same diagnosis (softmax spreads mass), different fix (learn a noise-cancelling baseline instead of a fixed sink or band).

## 10. Evaluating long context: RULER and HELMET

Context claims aged badly, so evaluation became its own subfield.

- **RULER**: extends NIAH with multiple needle types, multi-hop tracing and aggregation. Across 17 long-context models, "almost all models exhibit large performance drops as the context length increases... only half of them can maintain satisfactory performance at the length of 32K", despite claimed windows of 32K+. (2404.06654: https://arxiv.org/abs/2404.06654)
- **HELMET**: 7 application-centric categories, controllable lengths to 128K, model-based metrics, few-shot for base models, 59 models evaluated. It finds that synthetic tasks like NIAH "do not reliably predict downstream performance". (2410.02694: https://arxiv.org/abs/2410.02694)

Lesson: a context window is a **maximum addressable length**, not a quality guarantee. Effective context has to be measured.

## Tweak -> what it fixes -> who ships it

| Tweak | Attacks | Representative 2024-26 work |
|---|---|---|
| KV sharing (GQA, MLA) | cache size and decode bandwidth | Llama 3, DeepSeek-V2/V3, Qwen3-Next |
| IO-aware kernels (FlashAttention, ring) | attention wall-clock and memory | FA2/FA3, Ring Attention |
| Windows, sinks, banding | attention FLOPs and cache | Gemma 2/3, StreamingLLM, gpt-oss |
| Learned sparse selection | long-context FLOPs | NSA, DSA (DeepSeek-V3.2, GLM-5) |
| Hybrid linear/recurrent layers | compute and cache at long T | Mamba-2, Gated DeltaNet, Qwen3-Next, MiniMax-01, Nemotron-H, Kimi Linear, Mamba-3 |
| Position scaling | extrapolation past training length | YaRN, LongRoPE, iRoPE, CoPE |
| Stability (QK-norm, QK-clip, DyT, hyper-connections) | training at scale | ViT-22B, Kimi K2, 2503.10622, 2409.19606 |
| MoE routing (fine-grained, shared, aux-free) | parameters per FLOP | DeepSeekMoE, DeepSeek-V3, Qwen3-Next, K2, gpt-oss |
| Honest long-context eval | marketing vs reality | RULER, HELMET |

## Gotchas

- **KV cache math**: bytes = `2 * layers * KV heads * head dim * tokens * dtype bytes`. GQA barely changes attention FLOPs; it changes memory. MLA changes what is stored, not how many heads you compute.
- **A window is not long context.** Pure local attention loses long-range recall; models keep global layers (Gemma 3 5:1, gpt-oss alternating dense) or a state for a reason.
- **A hybrid state is lossy.** Fixed-size state gives great perplexity and weak exact retrieval; the attention fraction is the recall knob.
- **RoPE base and context length are linked.** Raising the base without matching training can look like extension while the model only shifts its OOD problem (2405.14591).
- **Sparse attention moves the cost to the selector.** The indexer must be trained and evaluated separately (DSA's KL warm-up), and a bad top-k silently drops the one token you needed.
- **Benchmarks**: NIAH is nearly saturated and does not predict downstream long-context quality. Use RULER/HELMET-style suites.

## Sources (primary)

- KV/attention shape: 1911.02150, 2305.13245, 2405.04434, 2412.19437
- Kernels: 2205.14135, 2307.08691, 2407.08608, 2310.01889
- Long context: 2309.17453, 2503.19786, 2508.10925, 2502.11089, DeepSeek-V3.2-Exp report, 2602.15763
- Sequence models: 2402.19427, 2405.04517, 2405.21060, 2412.06464, 2503.14456, 2504.03624, 2501.08313, 2603.15569, Qwen3-Next card, Kimi Linear card
- Positions: 2104.09864, 2108.12409, 2306.15595, 2309.00071, 2402.13753, 2405.14591, 2405.18719, Llama 4 blog
- Stability and MoE: 1910.07467, 2302.05442, 2409.19606, 2410.05258, 2503.10622, 2507.20534, 2101.03961, 2401.04088, 2401.06066
- Evaluation: 2404.06654, 2410.02694
