# 246 — Serving: making decode fast

**Part:** 06 Sequence Models & Transformers > Efficient Attention and Long Context
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Training is one huge parallel pass: every token of every sequence is known, so the GPU is fed giant matrix-matrix multiplies. Serving is the opposite shape. A request arrives, the model reads the prompt once (prefill), then emits one token at a time (decode), each token depending on the last. The same weights are read again for every token, for every user, forever.

That loop is why serving, not training, dominates the cost of most LLM products. The bottleneck is not arithmetic. It is HBM bandwidth (how fast weights and KV cache can be streamed into the SMs) and HBM capacity (how much KV cache fits beside the weights). Every serious serving technique attacks one of those two, or hides the serial dependency:

1. **KV memory management** — PagedAttention, prefix caching, KV quantization.
2. **Batching across requests** — continuous batching, chunked prefill, prefill/decode disaggregation.
3. **More tokens per step** — speculative decoding.
4. **Less work per token** — GQA/MLA, FlashAttention, sliding windows, quantization.

The metrics that matter: **TTFT** (time to first token; set by prefill and queueing), **TPOT** or **ITL** (time per output token; set by decode), **throughput** (tokens/s for the whole server), and **goodput** (requests/s that still meet both latency SLOs). A serving change is only good if you say which of these it moves.

## 1. Autoregressive decoding is inefficient

A decoder-only Transformer computes `P(x_t | x_<t)`. Sampling `n` tokens takes `n` serial forward passes, and each pass needs the output of the previous one. There is no parallelism across time; the only parallel axis is across requests (batching) and across the width of the model.

```mermaid
flowchart LR
    P["prompt tokens"] --> PF["prefill: T tokens at once, one GEMM"]
    PF --> K1["KV cache filled"]
    K1 --> D1["decode step 1: 1 token"]
    D1 --> D2["decode step 2: 1 token"]
    D2 --> D3["... one forward per token"]
    D3 --> O["output"]
```

The two phases have completely different shapes:

| | Prefill | Decode |
|---|---|---|
| Tokens per forward | T (the whole prompt) | 1 per request |
| Dominant op | GEMM `[T,d] x [d,d]` | GEMV `[B,d] x [d,d]` |
| Arithmetic intensity | ~T FLOP/byte | ~B FLOP/byte |
| Bound by | compute | memory bandwidth |
| Sets | TTFT | TPOT / ITL |

The decode cost per step is: read all model weights, read the KV cache of every running request, write one new K/V row, do a tiny amount of math. Nothing is reused between steps except the KV cache. This is why a 70B model on an H100 can be slower than a 7B model on the same card by far more than the 10x parameter ratio suggests.

## 2. Memory-bound inference: the roofline

The roofline model puts a kernel's achieved FLOP/s at `min(pi, beta * I)`, where `I = FLOPs / bytes moved`, `pi` is peak compute and `beta` is peak memory bandwidth. The **ridge point** `I* = pi / beta` is where a kernel stops being memory-bound.

| Machine (BF16) | Peak compute `pi` | HBM bandwidth `beta` | Ridge `I*` |
|---|---|---|---|
| H100 SXM | ~989 TFLOP/s | ~3.35 TB/s | ~295 FLOP/byte |
| A100 80GB | ~312 TFLOP/s | ~2.0 TB/s | ~156 FLOP/byte |

Now compute `I` for a Transformer layer with `P` parameters, batch `B`, one decode token:

- FLOPs: `2 * P * B` (each weight does one multiply-add per token).
- Weight bytes: `2 * P` (BF16), read once for the whole batch.
- KV bytes: `B * kv_per_token` (each request reads its own cache).

So `I ~= B` while KV traffic is small. At `B = 1` a decode step runs at about **1 FLOP/byte**, roughly 300x below the H100 ridge. The GPU's tensor cores are almost idle; the HBM controllers are saturated. Batching is the only way to move right on the roofline.

A concrete number: a 70B model in BF16 is 140 GB of weights. At 3.35 TB/s, one token needs at least `140 / 3350 s = 42 ms` just to stream the weights, so a single sequence cannot exceed ~24 tok/s on one H100 (and ~14 tok/s on an A100 at 2 TB/s), no matter how fast the math is. Eight-way tensor parallelism splits the weights over eight cards and cuts that read time ~8x, which is another way of saying TP is a bandwidth optimization.

Prefill is the opposite: with `T` tokens in the batch, each weight is used `T` times, so `I ~= T` (2048 for a 2k prompt), far right of the ridge. Prefill is compute-bound and wants big GEMMs; that is exactly when FlashAttention matters, because it avoids materializing the `T x T` score matrix in HBM.

**The KV twist.** For attention itself, per token per layer per query head: `4 * d * n_ctx` FLOPs (QK and AV) and `4 * d * n_ctx` bytes (read K and V). With MHA that is `I ~= 1` no matter how large the batch is. With GQA-8, the FLOPs still use all query heads but the bytes only use 1/8 of the KV heads, so `I ~= 8`. This is the deep reason GQA/MLA are serving techniques as much as modeling ones: they raise the attention roofline and shrink the cache at the same time.

And capacity feeds back into bandwidth: the KV cache is what limits `B`. Llama-2 7B stores ~0.5 MB of KV per token (32 layers x 32 heads x 128 dim x 2 for K and V x 2 bytes), so 4,096 tokens is 2 GB per request. On an 80 GB A100 with 14 GB of weights, that caps you near 33 requests at 4k context, before any fragmentation. PagedAttention raises the achievable `B`; higher `B` raises `I`; higher `I` raises throughput. That is the chain the rest of this note follows.

## 3. PagedAttention in vLLM

Paper: Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023 (arXiv 2309.06180).

### 3.1 The problem: KV cache is reserved like it will live forever

A naive serving engine allocates one contiguous buffer per request, sized for the maximum sequence length. Three wastes follow:

- **Reserved**: space for tokens that may never be generated (you reserve 2048, the answer is 20).
- **Internal fragmentation**: over-provisioning to a maximum length or alignment.
- **External fragmentation**: the allocator cannot hand back the gaps between requests.

The vLLM paper measured the average percentage of memory actually holding tokens in prior systems (FasterTransformer, Orca variants) and found it **can be as low as 20.4%**. The other ~80% is not doing anything, and because batch size is capped by KV memory, 80% waste is roughly 80% of throughput thrown away. Contiguous layout also kills sharing: two samples of the same prompt each store a full copy.

### 3.2 The mechanism: virtual memory for KV

PagedAttention borrows the OS answer: **paging**.

- KV cache is cut into fixed-size **blocks** (each block holds K and V for `block_size` token positions, across the layers of a KV group).
- Each request has a **block table**: logical block index -> physical block id. Blocks are allocated on demand, one at a time, as tokens are generated.
- Blocks need not be contiguous in HBM. The attention kernel walks the block table and gathers K/V pages, computing softmax block by block (a running max and sum, like FlashAttention).
- Only the **last block** of a sequence can be partly empty, so waste is at most one block per sequence.

```mermaid
flowchart LR
    A["Req A logical: 0 1 2 3"] --> TA["block table A: 0 1 2 5"]
    B["Req B logical: 0 1 2 4"] --> TB["block table B: 0 1 2 7"]
    TA --> P0["physical 0 (shared, ref 2)"]
    TB --> P0
    TA --> P1["physical 1 (shared, ref 2)"]
    TB --> P1
    TA --> P2["physical 2 (shared, ref 2)"]
    TB --> P2
    TA --> P5["physical 5 (A only)"]
    TB --> P7["physical 7 (B only)"]
```

Block size is a real trade-off, and the paper studies it. Too small: the kernel cannot saturate the GPU reading many tiny blocks. Too large: internal fragmentation grows and sharing gets coarser. The paper found 16 worked well across ShareGPT and Alpaca and made it the default; modern vLLM defaults to 64 (`CacheConfig.DEFAULT_BLOCK_SIZE`) and lets platforms/backends pick a supported size.

### 3.3 Sharing: the second win

Every physical block has a **reference count**. The block table can point two requests at the same block, and a block is freed only when its count hits zero. Writing to a shared block triggers **copy-on-write**: copy the block, then modify the copy.

That one mechanism covers three production patterns:

- **Parallel sampling** (`n > 1`): all samples share the prompt's blocks.
- **Beam search**: beams share the common prefix and diverge block by block; the paper reports up to **55% memory saving** in its beam-search experiment.
- **Prefix caching**: blocks are hashed by their token contents *and their parent hash*, so a new request with the same prefix finds the old blocks and skips the prefill. This became vLLM's automatic prefix caching and SGLang's RadixAttention (a radix tree of shared prefixes).

### 3.4 What it bought

- **2–4x** higher throughput than FasterTransformer and Orca at the same latency.
- Up to **22x** higher request rate in one experiment against FasterTransformer.
- Up to **24x** higher throughput than HuggingFace Transformers in the launch blog (different baseline, different workload; quote the baseline with the number).

The cost is a more complex kernel (gather from non-contiguous blocks, per-block softmax) and a block table to maintain. In practice the kernel overhead is small next to the memory saved. When the pool is exhausted, vLLM preempts requests either by **swapping** blocks to CPU or by **recomputation** (drop the KV, redo prefill later); recomputation wins for small blocks, swapping for large ones.

## 4. Continuous batching

### 4.1 Static batching wastes the tail

The obvious batching: wait for a batch of requests, run them together until *all* finish, then take the next batch. Two losses:

- A short request that finished at step 5 holds its slot until the longest request in the batch ends at step 200.
- A request that arrives at step 6 waits until step 200 even though there is free compute.

Padding to the longest sequence adds pure waste on top.

### 4.2 Iteration-level scheduling (Orca)

Orca (Yu et al., OSDI 2022) made the key move: schedule at the granularity of an **iteration**, not a request. After every decode step the scheduler may evict finished requests and admit new ones into the same batch. Orca also introduced **selective batching**: some ops (attention) must be done per request, others (the big GEMMs) batch cleanly across requests of different lengths, so batch only the second kind. On GPT-3 175B it reported **36.9x** throughput over FasterTransformer at the same latency.

### 4.3 The modern version

Every production engine now does this, usually called **continuous batching** (vLLM, TensorRT-LLM, SGLang, TGI). The loop is: for each step, decide the set of requests, run one forward, sample, remove finished, admit waiting, repeat. Anyscale's 2023 benchmark of vLLM measured **up to 23x** throughput over naive batching while reducing p50 latency.

The scheduler's two budgets are the whole game:

- `max_num_seqs`: how many requests may be in the batch (memory-bound).
- `max_num_batched_tokens`: how many tokens may be computed in one step (compute-bound for prefill).

### 4.4 Chunked prefill

Continuous batching creates a new problem: a 32k-token prefill admitted into the batch makes every decode in that step wait. ITL spikes, users see the stream stutter. Sarathi-Serve (Agrawal et al., 2024) splits a prefill into near-equal **chunks** and caps each iteration at a token budget, mixing prefill chunks with decodes so decodes never stall. It calls the result **stall-free scheduling**. Reported capacity gains at the same tail latency: **2.6x** for Mistral-7B on one A100, **3.7x** for Yi-34B on two A100s, **5.6x** for Falcon-180B with pipeline parallelism. Chunked prefill also evens out iteration times, which shrinks pipeline bubbles.

### 4.5 Disaggregation

Prefill is compute-bound and decode is memory-bound, so batching them together forces one compromise. **Disaggregated serving** puts prefill and decode on separate pools of GPUs and ships the KV cache between them. DistServe (Zhong et al., OSDI 2024) co-optimizes the parallelism and allocation of each phase separately and reports serving **7.4x more requests** or meeting a **12.6x tighter SLO** than the prior state of the art. The price is KV transfer over the interconnect, which is why placement (NVLink vs PCIe vs network) matters.

## 5. Batching strategies: what a scheduler can choose

| Strategy | What changes per step | Good for | Cost |
|---|---|---|---|
| Static batching | nothing until the batch ends | offline, uniform lengths | tail idle, head-of-line blocking |
| Dynamic batching | new batch per request arrival | simple services | still waits for the batch to drain |
| Continuous / iteration-level | add and remove every step | interactive chat, mixed lengths | scheduler complexity, padding to max |
| Chunked prefill | prefill split across steps | long prompts, streaming | slightly higher TTFT per request |
| Disaggregated prefill/decode | separate pools per phase | strict TTFT and TPOT SLOs | KV transfer, cluster complexity |

Scheduling policy matters too: FCFS is the default, priority and deadline-aware policies protect interactive traffic, and preemption (recompute or swap) decides what happens when the KV pool runs dry. Always report the policy with the throughput number; "tokens/s" without a latency SLO is not a serving result. The honest metric is **goodput at SLO**.

## 6. Speculative decoding: two models, one answer

### 6.1 The idea

Decode is serial because every token needs the previous one. But *verifying* tokens is parallel: if a cheap draft model guesses `gamma` tokens, the target model can score all `gamma` of them (plus one more position) in a single forward pass, because they are all known inputs. Accept the prefix that the target agrees with, and you have produced several tokens for the price of one target pass.

This is **speculative decoding** (Leviathan et al., ICML 2023; Chen et al., 2023). It is *lossless*: the output distribution is exactly the target model's, not an approximation.

### 6.2 The accept/reject rule

Draft model `q`, target model `p`, one proposed token `x`:

- Accept `x` with probability `min(1, p(x) / q(x))`.
- If rejected, sample from the residual `p'(x) = max(0, p(x) - q(x)) / sum_y max(0, p(y) - q(y))`.
- If all `gamma` drafts are accepted, the target's extra position gives one **bonus** token.

Why it is exact:

```
P(output x) = q(x) * min(1, p(x)/q(x))                         (accepted)
            + (1 - sum_y min(p(y), q(y))) * max(0, p(x)-q(x)) / Z   (rejected)
            = min(p(x), q(x)) + max(0, p(x) - q(x))
            = p(x)                                              since Z = 1 - sum min(p, q)
```

That is the whole proof. The draft can be bad; it can only make things slow, never wrong.

### 6.3 How much it helps

With acceptance rate `alpha` and `gamma` draft tokens, the expected number of tokens per target pass is a capped geometric:

```
E[tokens] = (1 - alpha^(gamma+1)) / (1 - alpha)
```

With `alpha = 0.8`, `gamma = 4`: `(1 - 0.8^5) / 0.2 = 3.36` tokens per pass. If the draft costs `c` target-passes per token, the wall-clock speedup is about `E / (1 + gamma * c)`. With `c = 0.05` that is `3.36 / 1.2 = 2.8x`; with `c = 0.2` it drops to `1.9x`. Acceptance rate and draft cost are the only two knobs that matter.

Measured: **2–3x** on T5-XXL with identical outputs (Leviathan et al.); **2.2x** with Medusa-1 heads, **2.3–3.6x** with Medusa-2; **up to 6.5x** for EAGLE-3, ~1.4x over EAGLE-2, and **1.38x** throughput at batch size 64 in SGLang.

### 6.4 The family

- **Draft model**: a smaller model of the same family (the original recipe). Costs extra weights and a second KV cache.
- **Medusa**: extra decoding heads on the target's last hidden state predict several future tokens; a tree attention mask verifies all candidates in one pass.
- **EAGLE**: the draft is a small autoregressive head operating on the target's *features*, not tokens, which makes it cheap and accurate. EAGLE-2 grows a dynamic draft tree; EAGLE-3 drops feature prediction for direct token prediction, fuses multiple layers ("training-time test"), and scales with draft training data.

### 6.5 When it does not help

- **Large batch**: once the target pass is compute-bound (big `B`), a `gamma+1`-position verification costs more than one decode, and the gain shrinks. This is why speculative decoding is most valuable for low-latency, low-to-medium batch serving.
- **High temperature / creative tasks**: acceptance drops.
- **Memory pressure**: draft weights plus draft KV reduce the batch size the KV pool can hold.
- **Tree verification** needs a custom attention mask and careful KV indexing; with paged KV the tree must map onto block tables.

## 7. Production serving stacks

- **vLLM** — PagedAttention, continuous batching, chunked prefill, automatic prefix caching, speculative decoding, TP/PP/EP, OpenAI-compatible API. The default open-source reference.
- **SGLang** — RadixAttention (prefix sharing in a radix tree), a fast structured-output engine, FrontendLanguage for programs.
- **TensorRT-LLM** — NVIDIA's compiled kernels and in-flight batching; usually the lowest latency per GPU on NVIDIA hardware.
- **TGI** (Hugging Face), **llama.cpp** (CPU/edge), **LMDeploy**, **DeepSpeed-FastGen** (dynamic split-fuse).

Around the engine sit the router/gateway (prefix-cache-aware routing sends repeat prefixes to the same replica), autoscaling on queue depth rather than GPU utilization, the KV connector (disaggregation, offloading), and observability (TTFT, TPOT, queue time, batch size, KV utilization). Parallelism choices interact with all of it: TP shrinks per-GPU weights and KV, PP adds bubbles that chunked prefill reduces, EP matters for MoE.

## 8. Combining efficient attention techniques

The useful mental model: every technique spends one of three resources to save another. Know which.

| Technique | Saves | Phase it helps |
|---|---|---|
| PagedAttention | KV capacity (fragmentation), enables sharing | decode |
| Continuous batching | weight reads per token | decode |
| Chunked prefill | ITL stalls, pipeline bubbles | both |
| Disaggregation | phase interference | both |
| Speculative decoding | serial target passes | decode |
| Prefix caching | repeated prefill | prefill |
| FlashAttention | HBM traffic for the score matrix | prefill (long context) |
| GQA / MQA / MLA | KV bytes and capacity | both |
| Sliding window / sinks | KV tokens kept | both, long context |
| FP8 KV cache | KV bytes | both |
| Weight quantization | weight bytes | decode |
| Tensor parallelism | per-GPU weight and KV bytes | both |

A realistic long-context chat stack combines most of them: MLA or GQA for the cache, FP8 KV, PagedAttention with prefix caching, chunked prefill plus continuous batching, FlashAttention for prefill, speculative decoding for decode, and TP across cards. Each layer attacks a different limit, and the limits move: freeing KV memory raises batch size, which raises arithmetic intensity, which eventually makes the target compute-bound again and reduces the value of speculative decoding. Serving is a loop of measuring which resource is now the bottleneck.

## Sources

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023 — https://arxiv.org/abs/2309.06180
- vLLM launch post, *Easy, Fast, and Cheap LLM Serving with PagedAttention* — https://blog.vllm.ai/2023/06/20/vllm.html
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022 — https://www.usenix.org/conference/osdi22/presentation/yu
- Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, 2024 — https://arxiv.org/abs/2403.02310
- Zhong et al., *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving*, OSDI 2024 — https://arxiv.org/abs/2401.09670
- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023 — https://arxiv.org/abs/2211.17192
- Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling*, 2023 — https://arxiv.org/abs/2302.01318
- Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*, 2024 — https://arxiv.org/abs/2401.10774
- Li et al., *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees*, 2024 — https://arxiv.org/abs/2406.16858
- Li et al., *EAGLE-3: Scaling up Inference Acceleration via Training-Time Test*, 2025 — https://arxiv.org/abs/2503.01840
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*, 2023/2024 — https://arxiv.org/abs/2312.07104
- Anyscale, *How continuous batching enables 23x throughput in LLM inference* — https://www.anyscale.com/blog/continuous-batching-llm-inference
- Williams et al., *Roofline: An Insightful Visual Performance Model*, CACM 2009; kipply, *Transformer Inference Arithmetic* — https://kipp.ly/transformer-inference-arithmetic/
- vLLM docs, *Optimization and Tuning* — https://docs.vllm.ai/en/latest/configuration/optimization.html
