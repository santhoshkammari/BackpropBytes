# 245 — KV cache and head sharing: MHA → MQA → GQA → MLA

**Part:** 06 Sequence Models & Transformers > Efficient Attention and Long Context > KV cache and head sharing: MHA → MQA → GQA → MLA
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## The problem: decode is memory-bound

Autoregressive generation runs one token at a time. At step `t` the model needs the keys and values of all `t` earlier tokens, so every layer stores them. That store is the **KV cache**: it turns attention from quadratic recomputation into linear memory growth.

For a single sequence of `T` tokens the cache holds

```
bytes = 2 (K and V) × layers × KV heads × head_dim × T × bytes per element
```

The `2` is K plus V. Nothing in that product depends on the batch size, so the cache is per sequence, and it grows with every generated token. A 70B model in BF16 spends 320 KiB per token: a 32K-token conversation holds about 10 GiB of cache, more than the model's own BF16 weights per GPU in many deployments. Long context and large batches both multiply the same number.

Two consequences shape everything in this topic:

1. **Capacity**: how many requests fit on a GPU is set by KV cache, not weights, once sequences are long.
2. **Bandwidth**: each decode step reads the whole cache. Arithmetic intensity is tiny (a mat-vec per token), so decode is limited by how fast memory can stream the cache, not by FLOPs.

So the field attacks the same product from both ends: shrink the per-token entries (head sharing, low-rank latents, quantization, eviction) and manage them better (paging, prefix sharing, offloading).

## Why MHA wastes memory

In vanilla multi-head attention (MHA), with `h` query heads you also keep `h` key heads and `h` value heads. Every query head gets its own K and V. That is the `KV heads = h` case of the formula, and it is the most expensive one.

The observation behind MQA and GQA is that the *queries* are doing different jobs, but the *keys and values* need not be that fine-grained. Sharing K/V across query heads cuts the cache by exactly the sharing factor, and attention still works because each query head keeps its own projection.

## MQA: one shared K/V head

Multi-Query Attention (Shazeer, 2019, arXiv 1911.02150) keeps `h` query heads but a **single** K head and a single V head, broadcast to all queries. Cache size drops by `h` (for a 32-head model, 32×), and the decode step becomes a mat-vec against one small K/V per layer, which is far friendlier to bandwidth.

Measured results from the paper:

- Decoder step time on TPU: **46 µs → 3.8 µs per token**, about 12× faster.
- Quality barely moves: WMT English-German dev BLEU 26.7 → 26.5, beam-4 BLEU 28.4 → 28.5.

MQA was adopted by PaLM, Falcon and StarCoder. The catch shows up in training stability and quality at large scale: collapsing all heads into one can lose expressiveness, and the single K/V head becomes a bottleneck.

## GQA: a middle ground

Grouped-Query Attention (Ainslie et al., 2023, arXiv 2305.13245) keeps `G` groups: query heads are split into `G` groups, and each group shares one K head and one V head. It interpolates between the two extremes:

- `G = 1` is MQA.
- `G = h` is MHA.
- Cache shrinks by `h / G`.

The paper's practical contribution is conversion: take a trained MHA checkpoint, **mean-pool** the K/V projections within each group, and uptrain for about **5%** of the original training budget (roughly 600 TPUv3 chip-days for T5-XXL). Results on T5-XXL:

| Variant | Score | Time per sample |
|---|---|---|
| MHA | 47.2 | 1.51 s |
| GQA-8 | 47.1 | 0.28 s |
| MQA | 46.6 | 0.24 s |

GQA-8 matches MHA quality at about 5× the speed, and beats MQA on quality at nearly the same speed.

This is why GQA became the default for open models: Llama 2 34B/70B and every Llama 3 size use 8 KV heads, and Mistral 7B, Qwen 2/2.5 and Gemma use GQA too. Sebastian Raschka's architecture gallery counts 100 of 143 surveyed models (about 70%) in the GQA family, so GQA is still the most common choice by a wide margin.

## MLA: cache a latent instead of heads

Multi-head Latent Attention (DeepSeek-V2, arXiv 2405.04434, May 2024) stops caching per-head K and V at all. Each token is compressed into a **low-rank latent**, and K/V are reconstructed from it on the fly.

Per layer and token, for hidden state `h_t`:

```
c_t^KV = W_DKV h_t            512-dim latent (the only KV thing cached)
k_t^C  = W_UK c_t^KV          content key, per head
v_t^C  = W_UV c_t^KV          value, per head
k_t^R  = RoPE(W_KR h_t)       decoupled RoPE key, 64 dims per head, also cached
```

The cache is `(d_c + d_h^R)` per layer per token: `512 + 64 = 576` elements. At BF16 that is **67.5 KiB per token** for DeepSeek-V2's 60 layers, and **68.625 KiB** for DeepSeek-V3's 61 layers. For comparison, 128 heads × 128 dims of MHA would cache `2 × 128 × 128 = 32768` elements per layer, so MLA is **56.9× smaller**. In GQA terms, 576 elements equals GQA with 2.25 groups (2.25 × 2 × 128).

Why the decoupled RoPE key: RoPE rotates keys by position, which breaks the low-rank trick if applied to the content key. DeepSeek caches a small separate RoPE key per head and concatenates it at attention time, so position information survives without inflating the latent.

Why decode stays cheap: at inference the `W_UK` matrix can be **absorbed into the query projection** and `W_UV` into the output projection. The decode step then behaves like MQA over the 576-dim latent rather than materializing every head's K and V.

The paper reports, against DeepSeek 67B: **93.3% KV cache reduction**, **5.76× maximum generation throughput**, and a **42.5% training cost saving**.

One honest caveat: in the paper's small-scale 7B dense ablation, MMLU was MHA 45.2, GQA-8 41.2, MQA 37.9, so MHA scored best there. DeepSeek's claim that MLA outperforms MHA comes from its own larger-scale comparisons, not from that small ablation.

MLA was adopted by DeepSeek-V2, V3 and R1, then by Kimi K2 and GLM-5. Kimi K2 (1.04T total, 32B active, 61 layers, 64 heads) caches the same 512+64 latent, 68.625 KiB per token. GLM-5 (744B total, 40B active, 64 heads) uses MLA with `kv_lora_rank` 512 and `qk_rope_head_dim` 64 alongside DeepSeek Sparse Attention; its report notes the 576-dim MLA needed "Muon Split" to match GQA-8 quality, and moves head dim from 192 to 256 to cut decode cost.

## The trade-off in one line

| Scheme | KV per token (relative) | Quality | Decode cost |
|---|---|---|---|
| MHA | 1 | best baseline | most bandwidth |
| MQA | 1/h | slight drop | least bandwidth |
| GQA | G/h | close to MHA | middle |
| MLA | ~1/57 of MHA at 128 heads | competitive at scale | extra projection math, absorbed at decode |

## Serving-side KV optimizations

Head sharing changes the model. These change how the cache is stored and scheduled, and they stack with it.

### PagedAttention (vLLM, SOSP 2023, arXiv 2309.06180)

Naive serving allocates each request a contiguous buffer sized to its maximum length, so memory is reserved for tokens that may never exist. PagedAttention stores the cache in fixed-size **blocks** and keeps a per-sequence **block table**, exactly like OS virtual memory pages. Blocks are allocated on demand and can be shared (for example between parallel samples of one prompt). The paper measured prior systems using only **20.4–38.2%** of KV memory (60–80% waste); vLLM reaches **~96.3%** utilization, under 4% waste, and delivers **2–4× throughput** at equal latency.

### Prefix caching

Many requests share a prefix: a system prompt, a document, a multi-turn history. If the KV for that prefix is already in memory, prefill can skip it.

- **vLLM automatic prefix caching** hashes each full block (chained with its parent's hash) and reuses the longest matching prefix.
- **SGLang RadixAttention** keeps prefixes in a radix tree, evicts leaves by LRU, and schedules requests to maximize cache hits; the paper reports up to **6.4× throughput** and **3.7× lower latency**.

One gotcha: prefix caching speeds prefill (time to first token), not decode. It does nothing for a single long generation with no shared prefix.

### Quantized KV cache

The cache does not need BF16 precision. FP8 storage halves bytes and roughly doubles capacity; vLLM supports `fp8_e4m3` and `fp8_e5m2` with per-tensor or per-head scales (per-head scaling needs FlashAttention plus calibrated scales from llm-compressor). Uncalibrated scales (default 1.0) can hurt accuracy: one GSM8K test dropped from 96% to 88%, while calibrated runs in the same reports were near-lossless.

**KIVI** (ICML 2024) goes lower: keys quantized per-channel, values per-token, in groups of 32, with an FP16 residual window of the most recent 128 tokens. It reports **2.6×** lower peak memory, up to **4×** larger batch, and **2.35–3.47×** throughput.

### Eviction and compression

If the cache is too big, keep the tokens that matter:

- **StreamingLLM** keeps a few "attention sink" tokens (4) plus a sliding window. On Llama-2-13B with 65K-token inputs, PG-19 perplexity fell from 5158 (window only) to 5.40 (4 sinks + window).
- **H2O** keeps "heavy hitter" tokens plus recent ones.

These work by dropping the cache, so they can hurt tasks that need a fact from the middle of a long document (multi-instruction, long-form recall). They are a capacity lever, not a free win.

### Offloading and tiering

**LMCache** treats KV as a tiered object: GPU memory, CPU DRAM, local disk, remote stores (Redis, Mooncake). It cuts prefill delay when prefixes recur across requests and raises the effective cache hit rate without changing the model.

## Takeaways

- The KV cache is the memory and bandwidth bill of inference: `2 × layers × KV heads × head_dim × bytes/element` per token.
- MHA pays it per head; MQA shares one K/V; GQA shares one K/V per group and is the common default; MLA caches a low-rank latent plus a small RoPE key and is the aggressive option.
- Head sharing (model) and paging/prefix caching/quantization/eviction/offloading (serving) are complementary. Real deployments combine them.

## Sources

- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA): https://arxiv.org/abs/1911.02150
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*: https://arxiv.org/abs/2305.13245
- DeepSeek-AI, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (MLA): https://arxiv.org/abs/2405.04434
- DeepSeek-AI, *DeepSeek-V3 Technical Report*: https://arxiv.org/abs/2412.19437
- Kimi Team, *Kimi K2: Open Agentic Intelligence*: https://arxiv.org/abs/2507.20534
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*: https://arxiv.org/abs/2309.06180
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention): https://arxiv.org/abs/2312.07104
- Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*: https://arxiv.org/abs/2402.02750
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks*: https://arxiv.org/abs/2309.17453
- Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*: https://arxiv.org/abs/2306.14048
- LMCache: https://github.com/LMCache/LMCache
- Raschka, *The Big LLM Architecture Comparison*: https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison
- vLLM docs on prefix caching and FP8 KV cache: https://docs.vllm.ai
