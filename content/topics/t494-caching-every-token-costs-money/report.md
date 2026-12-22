# 494 — Caching — Because Every Token Costs Money

**Part:** 12 MLOps · **Section:** LLMOps — Engineering with Foundation Models
**Status:** done · **Started:** 2026-12-22
**Method:** primary provider docs (OpenAI, Anthropic, Google, Amazon Bedrock), serving-engine docs (vLLM, SGLang), and papers (PagedAttention, GPTCache, MeanCache, vCache, Auditing Prompt Caching), cross-checked against each other.

## What we are looking at

The long read states the premise in one line: "Caching is first and most effective cost control. Core idea from web engineering: computed answer before → don't compute again." (`content/book/ch15/08-ai-engineering-with-foundation-models.md`.)

The word "caching" hides four different mechanisms. They cache different objects, at different layers, with different failure modes:

| Layer | Lives in | Key | Stores | A hit saves |
| --- | --- | --- | --- | --- |
| Exact response cache | your app / Redis | hash of the whole request | the answer text | the whole model call |
| Semantic response cache | your app + vector store | embedding of the query (+ tenant filters) | the answer text | the whole call, even for a paraphrase |
| Prompt/prefix cache | the API provider | token prefix | KV tensors | prefill of the shared prefix |
| KV/prefix cache | your serving engine (vLLM, SGLang) | hash chain of KV blocks | KV tensors in GPU memory | prefill, plus memory for shared blocks |
| Adjacent caches | your pipeline | embedding input, retrieval query, tool arguments | embeddings, documents, tool results | that sub-call |

Two of these are **exact** (identical prefix or identical request), one is **approximate** (semantic). That distinction matters more than any threshold: the exact ones cannot change the answer, the approximate one can.

## Why tokens cost money

Foundation-model APIs bill by token, not by request. OpenAI's docs describe what the model is doing with those tokens: "When the model processes input tokens, it must calculate intermediate states, known as key-value (KV) states. These states let the model refer back to earlier tokens while processing new input and generating output tokens." (https://platform.openai.com/docs/guides/prompt-caching)

Three consequences:

1. **Input and output are priced separately**, and output is usually several times the input price per token.
2. **Re-sending the same input re-does the same prefill compute** and re-bills the same tokens.
3. **Cached input is a third price tier**, not free: providers charge a write premium and a read discount.

Using an illustrative $2.50 per 1M input tokens and $10 per 1M output tokens (not a specific model's price):

| What | Multiplier | Example price / 1M |
| --- | --- | --- |
| Ordinary input token | 1× | $2.50 |
| Cache write, 5–30 min | 1.25× | $3.13 |
| Cache write, 1–12 h | 2–2.5× | $5.00–$6.25 |
| Cache read | 0.1× (0.05× on some models) | $0.25 |
| Output token | 1× | $10.00 |

The multipliers are the durable facts: Anthropic prices 5-minute writes at 1.25×, 1-hour writes at 2×, and reads at 0.1× (with per-model exceptions down to 0.025×); OpenAI prices reads at 0.1× (0.05× on some) and writes at 1.25×/2.5×; Gemini 4 reads at 0.05×. Actual dollar prices change constantly; the ratios are what you reason with.

## The KV cache: the thing actually being reused

In a transformer, each token produces a query, a key and a value per layer. Attention compares the query to all earlier keys and mixes the matching values. **Causal attention means a token's K/V depend only on itself and the tokens before it** — nothing after can change them. That is the entire reason prefix caching is exact: the KV state for a prefix is identical no matter what suffix follows.

The memory is large and grows with context:

```
KV bytes per token = 2 (K and V) × layers × kv_heads × head_dim × bytes_per_element
```

For an example model with 32 layers, 32 KV heads, head_dim 128 and fp16: `2 × 32 × 32 × 128 × 2 = 524,288` bytes = **512 KiB per token**. At 8k context that is 4 GiB for one request; a batch of 32 such requests is 128 GiB. Grouped-query attention (fewer KV heads) and quantization are how modern models shrink this.

PagedAttention named the problem: "the key-value cache (KV cache) memory for each request is huge and grows and shrinks dynamically. When managed inefficiently, this memory can be significantly wasted by fragmentation and redundant duplication, limiting the batch size." (arXiv:2309.06180) Its fix is OS-style paging: fixed-size blocks, a block table per request, and reference-counted sharing. That same block abstraction is what makes prefix caching cheap: a shared prefix is just shared block IDs.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Request A uses KV blocks 0, 1, 2, 3. Request B uses blocks 0, 1, 4, 5. Blocks 0 and 1 are shared with reference count 2; the others are private with reference count 1.">
<text class="h" x="16" y="22">Two requests, shared KV blocks</text>
<text class="s m" x="16" y="62">request A</text>
<rect class="bxo" x="100" y="46" width="76" height="36" rx="5"/><text class="s mono" x="138" y="69" text-anchor="middle">KV 0</text>
<rect class="bxo" x="184" y="46" width="76" height="36" rx="5"/><text class="s mono" x="222" y="69" text-anchor="middle">KV 1</text>
<rect class="bx" x="268" y="46" width="76" height="36" rx="5"/><text class="s mono" x="306" y="69" text-anchor="middle">KV 2</text>
<rect class="bx" x="352" y="46" width="76" height="36" rx="5"/><text class="s mono" x="390" y="69" text-anchor="middle">KV 3</text>
<text class="s m" x="16" y="128">request B</text>
<rect class="bxo" x="100" y="112" width="76" height="36" rx="5"/><text class="s mono" x="138" y="135" text-anchor="middle">KV 0</text>
<rect class="bxo" x="184" y="112" width="76" height="36" rx="5"/><text class="s mono" x="222" y="135" text-anchor="middle">KV 1</text>
<rect class="bx" x="268" y="112" width="76" height="36" rx="5"/><text class="s mono" x="306" y="135" text-anchor="middle">KV 4</text>
<rect class="bx" x="352" y="112" width="76" height="36" rx="5"/><text class="s mono" x="390" y="135" text-anchor="middle">KV 5</text>
<text class="s ok" x="16" y="180">green: shared prefix, ref count 2</text>
<text class="s" x="16" y="202">plain: private block, ref count 1</text>
<text class="s m" x="16" y="228">A block is freed only when its ref count reaches 0.</text>
</svg>
<figcaption>The shared prefix maps to the same physical blocks; reference counts keep them alive until every request using them finishes.</figcaption>
</figure>

## Provider prompt caching

All major providers now expose the same idea: keep the KV state of a prefix, match the next request's prefix byte-for-byte, and bill the match at a discount. They differ in how you mark the prefix, how long it lives, and how easily it is invalidated.

### OpenAI

- **Automatic** for supported models; no code change needed. Explicit breakpoints exist on newer models.
- **Prefix-only matching:** "Cache reuse requires the entire rendered prefix to match. If content or a relevant setting changes before a breakpoint, the prefix after that change cannot match the existing cache entry."
- **Minimum 1,024 tokens** for GPT-5.6 and later; varies by request settings on earlier models.
- **Reads 0.1×** (0.05× on some), **30-minute writes 1.25×**, **12-hour writes 2.5×**. Up to four cache writes per request.
- Lookup walks breakpoints **from longest prefix to shortest**. Caches live on individual machines, so routing matters: "traffic above 15 requests per minute can lead to overflow routing", and `prompt_cache_key` groups related traffic on older models.
- Retention is roughly 5–10 minutes of inactivity up to an hour for `in_memory`, or up to 24 hours for `24h`.
- Usage is reported as `usage.input_tokens_details.cached_tokens` and `cache_write_tokens`.

The docs do the economics for you: "Across ten requests, one write and nine full reads cost 2.15× at that rate, compared with 10× without caching." That is a 78.5% saving on input.

### Anthropic

- Opt in with `cache_control` on content blocks (explicit) or once at the top level (automatic). **Up to 4 breakpoints.**
- **5-minute default TTL**, "refreshed for no additional cost each time the cached content is used"; a **1-hour** option costs 2× the base input on writes.
- Writes **1.25×** (5 min) or **2×** (1 h); reads **0.1×** with per-model exceptions.
- Minimum prefix **512–4,096 tokens** depending on model.
- Cache hierarchy is `tools` → `system` → `messages`; a change invalidates that level and everything after it. Matching is exact, and caches are isolated per organization/workspace.
- Writes happen **only at your breakpoint**; reads look back at most **20 blocks** for an entry a previous request wrote.

The practical rule from the docs: "Place `cache_control` on the last block whose prefix is identical across the requests you want to share a cache." Putting it on a block that changes every request (a timestamp, the incoming message) means you pay for a write on every call and never get a read.

### Google Gemini

- **Implicit caching is on by default** on Gemini 2.5 and newer. Explicit caches exist on older models.
- Minimum **4,096 input tokens** on Gemini 4 and Gemini 3, 2,048 on 2.5.
- **95% discount on Gemini 4**, up to 90% on Gemini 3/2.5.
- Requests are serialized in a fixed order: model config and built-in tools → tools/function declarations → `system_instruction` → conversation history and input. "The first token that differs between two requests breaks the cache for everything after it."
- On Gemini 4, every request recomputes a **trailing 2,050-token window** at full price; a follow-up that adds fewer than 2,050 tokens snaps the lookup back.
- Best-effort retention: up to 24 h in RAM, and on Gemini 4 evicted prefixes may sit in encrypted SSD for up to 12 h. No storage fee today; from 12 January 2027, cache writes are billed at 1.25×.

### Amazon Bedrock

Bedrock exposes both **implicit** and **explicit** prompt caching. Explicit uses cache checkpoints with a **512–4,096 token minimum per checkpoint**, **up to 4 checkpoints**, and **5-minute or 1-hour TTL** depending on model. Checkpoints are processed `tools` → `system` → `messages`, and the minimum is cumulative across all three. Responses report `cacheReadInputTokens` / `cacheWriteInputTokens`; `inputTokens` excludes cached tokens. (https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html)

### Side by side

| Provider | Minimum prefix | Default lifetime | Read price | Write price | Control |
| --- | --- | --- | --- | --- | --- |
| OpenAI | 1,024 (newer); model-dependent older | 30 min; 5–10 min inactive for older in-memory | 0.1× (0.05× some) | 1.25× / 2.5× | implicit; explicit on newer |
| Anthropic | 512–4,096 by model | 5 min, refreshed on use; 1 h option | 0.1× (exceptions) | 1.25× / 2× | `cache_control`, up to 4 |
| Gemini | 4,096 (Gemini 4/3); 2,048 (2.5) | best effort, up to 24 h RAM | 0.05× Gemini 4; 0.1× older | free today; 1.25× from 2027 | implicit; explicit on older |
| Bedrock | 512–4,096 by model | 5 min or 1 h | model-specific | model-specific | implicit and explicit |

## Self-hosted KV/prefix caching

When you serve the model yourself, the prefix cache is yours: you decide what stays, who shares it, and when it is evicted. vLLM's Automatic Prefix Caching (APC) is hash-based: each KV block is identified by `hash(parent hash, block tokens, extra hashes)`, where extras cover LoRA IDs, multimodal input hashes and a **cache salt** for tenant isolation. Only full blocks are cached; the free queue is a doubly linked list evicting LRU from the head; a reference count prevents eviction while a request uses a block. The default hash is SHA-256 since v0.11, and the docs are blunt about why: weaker hashes "theoretically increase the risk of hash collisions, which can cause undefined behavior or even leak private information in multi-tenant environments." (https://docs.vllm.ai/en/latest/design/prefix_caching.html)

vLLM sums up the appeal: prefix caching "is almost a free lunch and won't change model outputs."

SGLang's RadixAttention keeps KV for both prompts and generations in a **radix tree** (a compressed trie), keyed by token sequences and valued by KV pages, with LRU eviction of leaves and cache-aware scheduling. The authors report "up to 5 times higher throughput" than vLLM and Guidance on their Llama-7B/Mixtral benchmarks (https://lmsys.org/blog/2024-01-17-sglang/).

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="A radix tree: root, then a shared node with the AskAcme system prompt, branching into chat 1 and chat 2. Chat 2's reply leaf is dashed, meaning it was evicted by LRU. A new prompt splits an edge and reuses the shared part.">
<text class="h" x="16" y="22">Radix tree of token prefixes</text>
<rect class="bx" x="190" y="38" width="100" height="30" rx="5"/><text class="s" x="240" y="58" text-anchor="middle">root</text>
<rect class="bxa" x="160" y="88" width="160" height="30" rx="5"/><text class="s" x="240" y="108" text-anchor="middle">You are AskAcme…</text>
<path class="ln" d="M240,68 V86" marker-end="url(#d494ra)"/>
<path class="la" d="M200,118 L110,136" marker-end="url(#d494rb)"/>
<path class="la" d="M280,118 L370,136" marker-end="url(#d494rb)"/>
<rect class="bx" x="30" y="138" width="150" height="30" rx="5"/><text class="s" x="105" y="158" text-anchor="middle">chat 1: user…</text>
<rect class="bx" x="290" y="138" width="150" height="30" rx="5"/><text class="s" x="365" y="158" text-anchor="middle">chat 2: user…</text>
<path class="ln" d="M105,168 V186" marker-end="url(#d494ra)"/>
<path class="ln dash" d="M365,168 V186" marker-end="url(#d494ra)"/>
<rect class="bx" x="30" y="188" width="150" height="30" rx="5"/><text class="s" x="105" y="208" text-anchor="middle">chat 1: reply</text>
<rect class="bxw dash" x="290" y="188" width="150" height="30" rx="5"/><text class="s" x="365" y="208" text-anchor="middle">chat 2: reply</text>
<text class="s m" x="16" y="240">LRU evicts leaves first; a new prompt splits an edge and</text>
<text class="s m" x="16" y="258">reuses the shared part instead of recomputing it.</text>
<defs><marker id="d494ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d494rb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>The tree stores token sequences as edges and KV as values; shared prefixes are shared nodes, and eviction removes whole leaves.</figcaption>
</figure>

Self-hosting changes the questions: you control routing and scheduling (so hit rate is an engineering choice), you own isolation (salt per tenant), and you own eviction (GPU memory pressure).

## Response caching: exact match

The simplest cache stores the final answer under a hash of the request. The only hard part is the key: it must include **everything that changes the output**:

- model ID and version;
- the full message list (system, user, assistant, tool results) in the order actually sent;
- every sampling parameter: temperature, top_p, top_k, max_tokens, stop, seed, response format;
- tool definitions and `tool_choice`;
- prompt version;
- tenant or user ID whenever answers depend on permissions or personal data.

Canonicalize (for example `json.dumps(..., sort_keys=True)`) and hash the exact bytes you send. Store with a TTL plus an LRU bound, in Redis or Memcached for a shared cache.

GPTCache packages this pattern: exact and similar matching, pluggable embedding, cache storage, vector store, similarity evaluator, and LRU/FIFO/LFU/RR eviction, with Redis or memcached for horizontal scaling. Its README claims "Slash your LLM API costs by 10x, boost speed by 100x" and defines the three metrics worth tracking: **hit ratio**, **latency**, and **recall** (https://github.com/zilliztech/GPTCache).

A measured example from RedisVL's notebook: one question took 1.35 s uncached, while ten cached lookups averaged 0.042 s, a 96.87% time saving (https://docs.redisvl.com/en/latest/user_guide/03_llmcache.html). That is a small toy benchmark, not a production guarantee, but it shows the shape: the hit path is a hash plus a lookup, not a model call.

Exact-match caching works best for deterministic, repeated requests: FAQ bots, extraction, the same agent step in a loop, evaluation suites, and tests. It fails on paraphrases, which is why the semantic layer exists.

## Semantic caching

Semantic caching embeds the query, searches previously cached queries in a vector store, and returns the stored answer if similarity passes a threshold. It catches "What's the holiday schedule?" versus "When are company holidays?" that exact hashing misses.

It also buys new ways to be wrong:

- **False positives.** "Reset password" and "change password" embed close together but need different answers (the book's example). A higher threshold reduces them and also reduces hits.
- **Lost context.** "What about contractors?" depends on the previous turn. MeanCache addresses this by encoding a context chain for every cached query.
- **Staleness.** The cached answer outlives the policy it quotes unless the entry is versioned or purged.
- **Privacy.** A shared semantic cache without tenant filters will return one user's answer to another. RedisVL's `filterable_fields` exist exactly for this: the entry ID is a SHA-256 of the prompt *and filters*, so the same prompt under different `user_id`s is stored separately.

The research is honest about the trade-off:

- **MeanCache** (arXiv:2403.02694): repeated queries are "about 31% of the total queries"; a user-centric local cache with federated learning reports ~17% higher F-score, 20% more precision, 83% less storage and 11% faster hit/miss decisions than the prior state of the art.
- **vCache** (arXiv:2502.03771): "static thresholds do not give formal correctness guarantees, result in unexpected error rates, and lead to suboptimal cache hit rates." It learns a per-prompt threshold with a user-defined error bound and reports up to 12.5× higher hit rate and 26× lower error than static-threshold baselines.
- **Auditing Prompt Caching** (arXiv:2502.07776): cache hits are faster, and that timing difference is a side channel. The authors "detect global cache sharing across users in seven API providers, including OpenAI".

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: two phrasings of the holiday question hash to A and B, which differ, so exact match misses. Bottom: in embedding space the second holiday phrasing falls inside the first's similarity circle (a correct hit), while change password falls inside reset password's circle (a wrong hit).">
<text class="h" x="16" y="22">Exact match vs semantic match</text>
<rect class="bx" x="16" y="36" width="250" height="30" rx="5"/><text class="s" x="26" y="56">"What's the holiday schedule?"</text>
<rect class="bx" x="16" y="74" width="250" height="30" rx="5"/><text class="s" x="26" y="94">"When are company holidays?"</text>
<path class="ln" d="M266,51 H300" marker-end="url(#d494xa)"/><path class="ln" d="M266,89 H300" marker-end="url(#d494xa)"/>
<text class="s mono" x="306" y="56">hash A</text><text class="s mono" x="306" y="94">hash B</text>
<text class="s wa" x="380" y="76">A ≠ B: miss</text>
<line class="gr" x1="16" y1="118" x2="464" y2="118"/>
<text class="s m" x="16" y="140">embedding space</text>
<rect class="bx dash" x="16" y="148" width="448" height="160" rx="8"/>
<text class="s" x="128" y="170" text-anchor="middle">holiday question</text>
<circle class="bxo" cx="128" cy="222" r="46"/>
<circle class="fo" cx="128" cy="222" r="5"/><circle class="fa" cx="149" cy="243" r="5"/>
<text class="s ok" x="128" y="292" text-anchor="middle">hit: right answer</text>
<text class="s" x="340" y="170" text-anchor="middle">password question</text>
<circle class="bxw" cx="340" cy="222" r="46"/>
<circle class="fw" cx="340" cy="222" r="5"/><circle class="fa" cx="361" cy="241" r="5"/>
<text class="s wa" x="340" y="292" text-anchor="middle">hit: wrong answer</text>
<text class="s m" x="240" y="226" text-anchor="middle">cos ≥ 0.95</text>
<defs><marker id="d494xa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Exact hashes miss paraphrases; similarity catches them, and the second circle shows it can also catch a question that only looks alike.</figcaption>
</figure>

Use semantic caching for low-risk, FAQ-like, non-personal answers. Keep exact matching underneath it, namespace by tenant, validate the threshold on labelled pairs, and sample hits to measure the false-hit rate.

## Making prefix hits happen

Most "caching doesn't work" stories are really "the prefix changed". The fixes, in order of payoff:

1. **Order static → volatile.** Tools, system prompt, reference documents, history, then the current question. Gemini's docs say the serialization order is fixed and "the first token that differs ... breaks the cache for everything after it"; Anthropic says place static content at the beginning.
2. **No timestamps, UUIDs or session IDs in the system prompt.** Put them in the final user message.
3. **Keep tool definitions stable and ordered.** OpenAI recommends disabling tools with `tool_choice: "none"` instead of removing the definitions.
4. **Append, never rewrite history.** Summarization or compaction changes the prefix and resets reuse (OpenAI explicitly warns about this).
5. **Put the breakpoint at the end of the stable prefix**, not on the block that changes every request.
6. **Clear the minimum length.** OpenAI's worked example: at the usual rates, across 10 requests, expanding a 221-token prefix to 1,024 tokens is already cheaper.
7. **Keep related traffic on the same cache key** where routing uses one, and send requests close together in time so entries do not expire.
8. **Deterministic JSON.** Stable key order and file order; some languages randomize map order and silently break caches.
9. **Prewarm** shared instructions at startup if the provider supports it.
10. **Long conversations are the best case:** each turn should read almost all of the previous turn, so the incremental cost is just the new turn.

## The economics: when it pays

Let `N` be the number of requests sharing a prefix, `w` the write multiplier and `r` the read multiplier, all in units of one uncached input token.

```
cached cost  = w + (N − 1)·r
uncached     = N
cached wins  when  N > (w − r) / (1 − r)
```

- With `w = 1.25`, `r = 0.1`: `N > 1.28`, so it pays from the **second** reuse. At `N = 10`: `1.25 + 0.9 = 2.15` versus `10`, a 78.5% saving (the same number OpenAI's docs give).
- With a 1-hour write at `w = 2`: `N > 2.11`, so it pays from the **third** reuse; at `N = 10` it is `2.9` versus `10`, a 71% saving.

Steady state is easier: if a fraction `h` of input tokens are read from cache, the effective input price is `(1 − h)·1 + h·r = 1 − h·(1 − r)`.

| Token hit rate `h` | Effective input price | Saving |
| --- | --- | --- |
| 0% | 1.00× | 0% |
| 50% | 0.55× | 45% |
| 70% | 0.37× | 63% |
| 90% | 0.19× | 81% |

If every miss also pays the 1.25× write premium, add `(1 − h)·0.25`; at `h = 0.7` that is 0.445× instead of 0.37×, still a 55% saving.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A line chart: effective input price falls from 1.0 at 0 percent hit rate to 0.1 at 100 percent. Marked points: 50 percent gives 0.55, 70 percent gives 0.37, 90 percent gives 0.19.">
<text class="h" x="16" y="22">Hit rate decides the discount</text>
<path class="ln" d="M60,40 V220 H450"/>
<text class="s m" x="16" y="52">price (× uncached)</text>
<path class="la" d="M60,60 L440,204"/>
<circle class="fa" cx="250" cy="132" r="4"/><circle class="fa" cx="326" cy="161" r="4"/><circle class="fa" cx="402" cy="190" r="4"/>
<text class="s" x="250" y="120" text-anchor="middle">50% → 0.55×</text>
<text class="s" x="326" y="149" text-anchor="middle">70% → 0.37×</text>
<text class="s" x="402" y="178" text-anchor="middle">90% → 0.19×</text>
<text class="s m" x="60" y="238">0</text><text class="s m" x="250" y="238" text-anchor="middle">50%</text><text class="s m" x="440" y="238" text-anchor="end">100%</text>
<text class="s m" x="450" y="252" text-anchor="end">token hit rate</text>
<text class="s m" x="16" y="56"> </text>
</svg>
<figcaption>With a 0.1× read price, a 70% token hit rate already cuts effective input cost by about 63%.</figcaption>
</figure>

Two cautions. Cache storage is not free: providers charge writes, and your Redis or GPU memory costs money. And a cache that expires between requests is worse than none: if traffic arrives every 10 minutes against a 5-minute TTL, you rewrite every time and the hit rate is near zero.

## Latency

Prefill is compute-bound and parallel; decode is memory-bandwidth-bound and sequential. Caching removes prefill, so **time to first token** drops sharply while tokens per second after the first token barely changes. SGLang reported first-token latency gains from prefix hits; the vLLM docs note the same reuse for chat and agent loops.

For prefix caches the output is unchanged: same tokens, same answer. For semantic caches the "latency win" is mostly that you skip the model entirely, which is also why it can return the wrong answer. Anthropic adds a subtlety for TTL: lifetime is measured from the start of the request that writes or reads the entry, and "time spent generating a response counts against the lifetime."

## Invalidation, TTL and correctness

| Change | What it invalidates |
| --- | --- |
| Model version | every KV entry and response entry (different weights) |
| Tool definitions | provider prefix from `tools` onward |
| System prompt | provider prefix from `system` onward |
| An earlier message edited | provider prefix from that block onward |
| Image added or removed | Anthropic's messages cache |
| Prompt version | response-cache key, if the version is in the key |
| Source document updated | semantic/exact entries that quote it (you must purge) |
| User permissions changed | any answer cached under the old permissions |

TTL should follow content volatility, not convenience: minutes for time-sensitive answers, hours for agent sessions, days for evergreen FAQ entries, and always a version in the key so a bad entry can be retired without waiting for expiry.

A stale cache is a correctness bug that looks like a model bug. Log the cache key and prompt version alongside the answer so you can tell them apart.

## Security and privacy

- **Shared caches are shared infrastructure.** Anthropic isolates by organization and workspace; OpenAI says caches are not shared across organizations or regional processing boundaries; vLLM needs a `cache_salt` to isolate tenants.
- **Timing is a side channel.** The 2025 audit found cross-user prompt-cache sharing at seven API providers, including OpenAI, and showed the timing differences can reveal whether another user's content was cached (arXiv:2502.07776). Use per-tenant keys/salts and avoid secrets in shared prefixes.
- **Semantic caches leak directly.** Without a tenant filter, a similar question from another user can return their answer. Namespace and filter every entry.
- **Cache poisoning.** If untrusted content can enter a cached prefix, an injected instruction can be replayed on later hits. Validate inputs before caching and scope entries to a trust boundary.
- **Retention.** KV state and stored answers live for the TTL. Treat them as stored data in a privacy review; provider zero-data-retention notes explain what is held in memory versus persisted.

## What to cache, what not to

**Cache:** system prompts, tool schemas, long reference documents (prefix); deterministic extraction or classification answers; embeddings of repeated text; retrieval results for the same query and index version; idempotent tool results; evaluation prompts.

**Do not cache:** personalized or permission-dependent answers in a shared namespace; high-temperature creative output; time-sensitive answers without a short TTL and version; failed or partial responses; secrets or anything you would not store in a database; content whose source changes without a version bump.

## Observability

Track, per route and per tenant:

- **token hit rate** = cached input tokens / total input tokens (not request hit rate);
- cache read and write tokens, and cost per request;
- effective input price and the monthly saving;
- TTFT p50/p95 with and without a hit;
- semantic false-hit rate, from sampled human or judge grading;
- entries, evictions, memory, expirations.

Alert on: hit rate dropping after a prompt or tool deploy; write tokens spiking without reads (breakpoint on changing content); semantic hit rate jumping (threshold too loose); cost per request rising while traffic is flat.

## Failure modes

| Symptom | Cause | Fix |
| --- | --- | --- |
| Hit rate ≈ 0 after a deploy | timestamp or session ID in the system prompt | move it to the last user message |
| Misses after adding a tool | tool list reordered or edited | keep order and schemas stable; use `tool_choice` |
| Writes every request, never reads | breakpoint on the changing block | move it to the end of the stable prefix |
| No caching at all | prefix below the minimum length | add stable instructions/examples, or accept |
| Confidently wrong FAQ answer | semantic threshold too loose | raise it, verify on labelled pairs, namespace |
| User A sees User B's answer | shared cache without tenant filter | filter/key by tenant |
| Bill flat despite "90% hits" | request-level hit rate; long outputs dominate | measure token hit rate and output cost |
| Cache always empty | TTL shorter than the traffic gap | longer TTL, or accept the miss |
| Stale policy answer | no invalidation on doc update | version key + purge |
| Latency unchanged | output-bound, or provider re-prefilled | check TTFT separately from total time |

## The single fact

**Every token in the prompt is recomputed and rebilled on every call, so caching is two different bets: reuse the KV state of an identical prefix (exact, output-preserving, at the provider or in vLLM/SGLang) or reuse the answer text for a similar request (approximate, output-changing, needs tenant isolation and verification). The first is nearly free money at a 0.1× read price after a 1.25× write; the second trades correctness risk for a higher hit rate. Cache the longest stable prefix first, keep static content before volatile content, measure token hit rate rather than request hit rate, version everything you invalidate, and never let a shared cache cross a user boundary.**

## Sources

- OpenAI, prompt caching: https://platform.openai.com/docs/guides/prompt-caching
- Anthropic, prompt caching: https://platform.claude.com/docs/en/build-with-claude/prompt-caching
- Google, Gemini context caching: https://ai.google.dev/gemini-api/docs/caching
- Amazon Bedrock, prompt caching: https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
- vLLM, automatic prefix caching: https://docs.vllm.ai/en/latest/design/prefix_caching.html
- SGLang / RadixAttention: https://lmsys.org/blog/2024-01-17-sglang/
- Kwon et al., PagedAttention (SOSP 2023): https://arxiv.org/abs/2309.06180
- GPTCache: https://github.com/zilliztech/GPTCache
- RedisVL semantic cache: https://docs.redisvl.com/en/latest/user_guide/03_llmcache.html
- Gill et al., MeanCache: https://arxiv.org/abs/2403.02694
- Schroeder et al., vCache: https://arxiv.org/abs/2502.03771
- Gu et al., Auditing Prompt Caching in Language Model APIs: https://arxiv.org/abs/2502.07776

## What is still missing

- A hands-on bench on a real FAQ set: exact vs semantic hit rate, false-hit rate, and cost saved.
- vLLM/SGLang prefix-cache metrics from our own GPU, rather than the papers' throughput numbers.
- Current per-model prices (they change monthly; only the multipliers are stable).

## Next targets

- Item 495: "The Gateway and the Router"
