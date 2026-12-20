# KV cache and memory lineage

Topic 342 · 09 Large Language Models · Inference & Serving

This page follows three ideas that are usually taught apart but are really three attacks on the same number:

- **The KV cache** is the memory that decoding needs, and it can outgrow the model weights.
- **PagedAttention** manages that memory like an operating system manages RAM, so little of it is wasted.
- **TurboQuant** compresses each cached vector so a token costs fewer bits.

The thread that ties them together is one equation. For a decoder with `L` layers, `H_kv` key/value heads, head dimension `d_h`, `T` cached tokens per sequence, batch `B`, and `p` bytes per element:

```
KV bytes = 2 · L · H_kv · d_h · T · B · p
```

The `2` is for one key vector and one value vector. Every technique in the lineage turns one factor down:

| Factor | Who attacks it | How |
|---|---|---|
| `H_kv` | MQA (2019), GQA (2023), MLA (2024) | share or compress the key/value heads |
| `T` | StreamingLLM (2023) and the eviction line | keep only tokens that matter |
| allocation efficiency | PagedAttention (2023) | stop reserving and fragmenting memory |
| `p` | TurboQuant (2025) and the quantization line | store each element in fewer bits |
| `B` | batching and scheduling (topic 343) | fit more sequences in the same memory |

The factors multiply. That is why a single paper rarely wins alone: an 8× head reduction and a 4× bit reduction together are 32×, but only if the allocator lets the saved memory become more batch.

## 1. The KV cache: your most expensive memory hog

### Why it exists

A decoder generates one token at a time. At step `t`, attention needs the keys and values of every token `1..t`. Without a cache, you recompute all of them at every step: the work grows like `O(T²)` over a sequence.

The cache stores each token's key and value once, per layer. The new token computes only its own query, key and value, then reads the cached keys and values for all older tokens. Recompute becomes a linear memory read. The cost moves from arithmetic to memory bandwidth, which is exactly the trade that makes inference memory-bound.

### The arithmetic

Take Llama-2-7B in fp16: 32 layers, 32 attention heads, head dimension 128, 2 bytes per element.

```
per token = 2 · 32 · 32 · 128 · 2 bytes = 524,288 bytes ≈ 0.5 MB
4,096 tokens, one user        ≈ 2 GB
8 concurrent users at 4K      ≈ 16 GB
weights (7B · 2 bytes)         ≈ 14 GB
```

One 4K conversation already costs more than a seventh of the weights; eight of them cost more than the weights. For Llama-2-70B (80 layers, 64 heads, 128 dims) the unshared figure is about 2.6 MB per token, so 4K tokens is 10+ GB. With its 8 grouped-query heads it drops to roughly a third of a MB per token.

That is the "most expensive memory hog" claim in one line: on a long-context, high-batch server, the KV cache, not the model, decides how many users fit on a GPU.

### Why it hurts twice

1. **Capacity.** The cache competes with weights and activations for HBM. When it fills, the scheduler stops admitting requests.
2. **Bandwidth.** Every decoded token reads the whole cache for its sequence. At batch 32 and 4K context, that is tens of GB moved per step, and decode is bound by HBM bandwidth, not FLOPs.

A fix can attack either one. Sharing heads (MQA/GQA/MLA) lowers both. Paging mostly lowers capacity waste. Quantization lowers both bytes and bandwidth.

## 2. Shrinking the per-token cost: MQA → GQA → MLA

### MQA (2019)

Multi-Query Attention keeps many query heads but a **single** key head and a single value head. `H_kv` goes from `H` to `1`, so the cache shrinks by `H×`. The catch is quality: the single KV head has less capacity to represent different attention patterns, and MQA can degrade results. It also makes decode much faster because each step loads a much smaller cache.

### GQA (2023)

Grouped-Query Attention generalizes MQA: split the query heads into `G` groups, and give each group one key head and one value head. `H_kv = G`, somewhere between `1` (MQA) and `H` (MHA). The GQA paper also shows you do not have to pretrain from scratch: an existing multi-head checkpoint can be **uptrained** into MQA or GQA using about **5% of the original pretraining compute**. Uptrained GQA reaches quality close to multi-head attention with speed comparable to MQA. This is why GQA became the default in open models: Llama-2-70B, for example, uses 8 KV heads instead of 64.

### MLA (2024)

Multi-head Latent Attention, from DeepSeek-V2, takes a different route: instead of sharing heads, it **jointly compresses keys and values into a low-rank latent vector** `c_t^KV`. What must be cached per token per layer is that latent plus a small decoupled RoPE part, `d_c + d_h^R` elements, rather than `2 · H · d_h`. In DeepSeek-V2, `d_c = 4·d_h` and `d_h^R = d_h/2`.

DeepSeek-V2 reports:

- **93.3% KV cache reduction** versus its dense baseline,
- **5.76× maximum generation throughput**,
- a per-token cache equal to **GQA with only 2.25 groups**, while quality is better than MHA.

The lineage is clear: MQA trades quality for memory, GQA finds the middle, MLA compresses the content instead of merely sharing it.

## 3. Keeping fewer tokens: eviction and attention sinks

A different lever is `T`: do not keep every token.

**StreamingLLM** (Xiao et al., 2023) found that keeping only a sliding window fails once the first tokens fall out, because those initial tokens act as **attention sinks**: they collect a large share of attention even when they are not semantically important. Keeping just **4 initial tokens** plus the recent window lets Llama-2, MPT, Falcon and Pythia models handle **4 million tokens** without fine-tuning, and gives up to **22.2× speedup** over sliding-window-with-recomputation.

The lesson generalizes: a KV cache is not a uniform queue. Some tokens are read by almost every later query, and some are nearly dead. Eviction policies (attention sinks, heavy hitters, recency) exploit that. They are complementary to paging and quantization: eviction chooses *which* tokens get blocks, paging decides *where* the blocks live, quantization decides *how many bits* each block holds.

## 4. Allocating it better: PagedAttention

### The problem it saw

Serving systems stored each request's KV cache in one **contiguous** buffer sized for the request's maximum length. That looks simple and wastes memory in three ways:

- **Reserved slots:** the whole max-length buffer is held for the request's life, even the part that will only be needed later, if ever.
- **Internal fragmentation:** the request's actual length is often far below its maximum.
- **External fragmentation:** different requests reserve different sizes, so free memory splinters.

The vLLM paper profiled production-like workloads and found that existing systems used only **20.4%–38.2%** of KV cache memory for actual token states. In other words, roughly **60%–80%** was waste.

### The idea

Borrow virtual memory from an operating system:

- Cut GPU memory into fixed-size **KV blocks** (vLLM's default block holds **16 tokens**).
- Give each request a **block table** mapping logical token positions to physical block IDs.
- Allocate blocks **on demand** as the sequence grows; blocks need not be contiguous.
- When a request finishes, its blocks return to a free pool immediately. No compaction, no reservation.
- Blocks can be **shared**: parallel samples, beam candidates, or requests with the same prefix point at the same physical blocks, with reference counts and copy-on-write.

Waste becomes at most one partly filled block per request, i.e. near zero. The paper also reports **2–4× higher throughput at the same latency** versus prior serving systems (FasterTransformer and Orca); on ShareGPT it sustains **1.7×–2.7×** higher request rates than Orca (Oracle), **2.7×–8×** than Orca (Max), and up to **22×** than FasterTransformer. Block sharing saved **6.1%–9.8%** of memory for parallel sampling and **37.6%–55.2%** for beam search on Alpaca; **16.2%–30.5%** and **44.3%–66.3%** on ShareGPT.

### The block-size trade-off

- Too small: the GPU cannot read and process the KV cache efficiently; kernel overhead dominates.
- Too large: internal fragmentation returns and fewer blocks can be shared.

The paper measured 16–128 as best on ShareGPT, while 16–32 was best on the shorter Alpaca trace, and settled on **16** as the default.

PagedAttention does not change the KV-size equation. It changes how much of the allocated memory is actually usable, and therefore how large `B` can be.

## 5. Compressing the elements: TurboQuant

### The problem

Quantize the KV cache **online** (as tokens arrive), **data-obliviously** (no k-means preprocessing per dataset), and **accelerator-friendly** (vectorized, no slow codebook search). Most product-quantization methods fail at least one of those. KIVI and friends do scalar quantization with per-channel (keys) and per-token (values) scales; QJL gives a 1-bit inner-product sketch.

### The method

TurboQuant (Zandieh, Daliri, Hadian, Mirrokni; Google Research / Google DeepMind / NYU; arXiv 2504.19874, April 2025) has two stages.

**Stage 1, MSE-optimal (`TurboQuant_mse`):**

1. Apply a **random rotation** `Π` to the vector `x`.
2. After rotation, each coordinate follows a concentrated **Beta** distribution (it approaches `N(1, 1/d)` in high dimensions) and distinct coordinates are nearly independent.
3. Because coordinates are nearly independent, the optimal vector quantizer reduces to an optimal **scalar** quantizer per coordinate. The codebook is the solution of a continuous 1-D k-means (Lloyd–Max) problem for that Beta distribution, precomputed once per bit-width.
4. Store the `b`-bit centroid index per coordinate; dequantize by lookup and rotate back with `Πᵀ`.

The paper proves `D_mse ≤ (√(3π)/2) · 4^{-b}`, and gives refined values `0.36, 0.117, 0.03, 0.009` for `b = 1,2,3,4`.

**Stage 2, inner-product correction (`TurboQuant_prod`):** an MSE-optimal quantizer is *biased* for inner products: for `b = 1` the estimate is scaled by `2/π`. TurboQuant fixes this by spending `b−1` bits on the MSE quantizer, computing the residual `r = x − x̃_mse`, and applying a **1-bit QJL** sketch (`sign(S·r)`, with `S` a Gaussian matrix) to the residual, storing also `‖r‖`. The reconstruction adds the QJL term back. The result is **unbiased**: `E[⟨y, x̃⟩] = ⟨y, x⟩`, with refined inner-product distortion `1.57/d, 0.56/d, 0.18/d, 0.047/d` for `b = 1..4`.

### The results

- **3.5 bits per channel:** "absolute quality neutrality" on KV-cache quantization.
- **2.5 bits per channel:** marginal quality degradation.
- **More than 5× KV cache reduction** in the long-context experiments.
- **Needle-in-a-haystack:** identical to the full-precision model at 4× compression, 4k–104k tokens, Llama-3.1-8B-Instruct.
- **LongBench-V1 / LongBench-E:** best average among KV-compression baselines at 2.5 and 3.5 bits, on both Llama-3.1-8B-Instruct and Ministral-7B-Instruct, with at least 4.5× compression of the quantized vectors.
- Theory: within a small constant factor (the paper says ≈2.7) of the information-theoretic lower bound.

### Where "3-bit" comes from

The paper's headline numbers are **3.5** and **2.5** bits per channel, not 3. The non-integer widths come from splitting channels into outlier and non-outlier sets and running two TurboQuant instances. In the 2.5-bit setup, 32 outlier channels get 3 bits and the remaining 96 get 2 bits out of 128 channels: `(32·3 + 96·2)/128 = 2.5`. So **3 bits is literally the precision used for the outlier channels**, and a plain 3-bit configuration sits between the paper's "neutral" and "marginal" operating points. The topic title's "3-bit" is a practical shorthand, not a claim that the paper measured exactly 3.

One honest caveat: these are the paper's own numbers. Independent reproduction of the KV-cache results is not established here, so treat the neutrality claim as the authors' result rather than a settled benchmark.

## 6. The lineage in one picture

```mermaid
flowchart LR
    A["MHA<br/>H KV heads"] --> B["MQA 2019<br/>1 KV head"]
    B --> C["GQA 2023<br/>G KV heads"]
    A --> D["MLA 2024<br/>low-rank latent"]
    E["contiguous KV buffers"] --> F["PagedAttention 2023<br/>blocks + block table"]
    G["keep all tokens"] --> H["StreamingLLM 2023<br/>sinks + window"]
    I["fp16 elements"] --> J["TurboQuant 2025<br/>~2.5-3.5 bits"]
    C --> K["smaller KV per token"]
    D --> K
    F --> L["less waste, larger batch"]
    H --> M["fewer tokens kept"]
    J --> N["fewer bits per element"]
```

A useful way to read it: architecture shrinks the vector, eviction shrinks the count, paging fixes the allocator, and quantization shrinks the element. They compose, and the composition is multiplicative in memory but not automatically in throughput, because each adds its own compute and kernel overhead.

## Sources

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023. https://arxiv.org/abs/2309.06180
- Zandieh, Daliri, Hadian, Mirrokni, *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*, 2025. https://arxiv.org/abs/2504.19874
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, 2023. https://arxiv.org/abs/2305.13245
- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA), 2019. https://arxiv.org/abs/1911.02150
- DeepSeek-AI, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (MLA), 2024. https://arxiv.org/abs/2405.04434
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (StreamingLLM), 2023. https://arxiv.org/abs/2309.17453
