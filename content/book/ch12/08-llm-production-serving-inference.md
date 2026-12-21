# LLM Production — Serving & Inference

*Section 8*

## Idea
LLMs make one token at a time, so serving is limited by memory bandwidth, not math. This section shows the tools that make serving fast and cheap: KV cache, continuous batching, PagedAttention, speculative decoding, tensor parallelism, streaming, cost math and guardrails.

## Picture
```mermaid
flowchart LR
    accTitle: LLM Production — Serving & Inference
    accDescr: Flowchart: User prompt; Input guardrails length, injection, policy; Prefill compute-bound, sets TTFT; KV cache in paged blocks PagedAttention; Decode one token per step ...
  A["User prompt"] --> B["Input guardrails<br/>length, injection, policy"]
  B --> C["Prefill<br/>compute-bound, sets TTFT"]
  C --> D["KV cache in paged blocks<br/>PagedAttention"]
  D --> E["Decode one token per step<br/>memory-bound, sets TPOT"]
  E --> F["Continuous batching<br/>slots refill every step"]
  F --> E
  E --> G["Speculative decoding<br/>draft proposes, target verifies"]
  G --> H["Output guardrails"]
  H --> I["Stream tokens with SSE"]
```

Gap between “I can generate tokens on my laptop” and “I can serve 500 concurrent users at 20 tokens per second each without bankrupting my company” huge. User hits Enter, token shows up only after GPU memory, batching, infrastructure all do work. Here dive.

LLM serving = engineering for production inference—real users, latency targets, real GPU bills. Became own specialty around 2023, when gap between “model works in notebook” and “model works for million users” became main bottleneck. Core challenge: autoregressive generation differs from classification serving. Every optimization starts there.

## The Restaurant That Serves One Dish at a Time

Imagine tiny restaurant. One chef (GPU), one kitchen (GPU memory), customers place orders (user prompts). We run this restaurant, hit problems one by one, learn why LLM serving hard.

Normal restaurant—say, image classification—customer walks in, orders, chef makes whole dish in one go. Steak? Here steak. Done. Next customer.

Our restaurant different. Meal = token tasting menu. Each course one token, chef cannot start course 5 until customer gets courses 1 through 4. Chef looks at all served so far, picks next course, plates it, sends it out, starts next one. 500-token response means 500 sequential trips.

This is **autoregressive generation**—model produces one token at time, each conditioned on all previous tokens. This changes everything.

## Why Autoregressive Generation Changes Everything

When I first looked at LLM serving, I guessed bottleneck was compute—same as training. Wrong. Learning *why* took too long.

Make it concrete. Say 7-billion-parameter model in 16-bit precision. That is 14 GB of weights in GPU memory. During **prefill phase**—model processes full input prompt first—much parallel compute happens. Every prompt token runs through attention layers at once. GPU cores stay busy. This phase is **compute-bound**: math is bottleneck.

Then **decode phase** starts. Model generates one token at time. Each forward pass for one new token must read all 14 GB of weights from GPU memory, but compute for one token is tiny. NVIDIA A100 has about 312 TFLOPS compute but only 2 TB/s memory bandwidth. In single-token decode, time mostly goes to moving weights from memory to compute cores. Arithmetic units wait.

This is **memory-bandwidth-bound** regime. Defining trait of LLM serving. Back to restaurant: chef (compute) fast, but walk from pantry (memory) to stove (compute cores) takes forever compared with cooking. Chef spends course in hallway, not chopping vegetables.

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="Prefill sends all prompt tokens through the 14 GB of weights in one pass, so it is compute-bound. Decode sends one token per pass but still reads all 14 GB, so it is memory-bound."><title>Prefill sends all prompt tokens through the 14 GB of weights in one pass, so it is compute-bound. Decode sends one token per pass but still reads all 14 GB, so it is memory-bound.</title><desc>Both phases read the same 14 GB; prefill shares that read across many tokens, decode pays it for one token.</desc>
<defs><marker id="b1208aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="122" y="24" text-anchor="middle">prefill</text>
<text class="h" x="358" y="24" text-anchor="middle">decode</text>
<line class="gr" x1="240" y1="10" x2="240" y2="220"/>
<rect class="bxa" x="70" y="40" width="14" height="18"/><rect class="bxa" x="88" y="40" width="14" height="18"/><rect class="bxa" x="106" y="40" width="14" height="18"/><rect class="bxa" x="124" y="40" width="14" height="18"/><rect class="bxa" x="142" y="40" width="14" height="18"/><rect class="bxa" x="160" y="40" width="14" height="18"/>
<rect class="bxa" x="351" y="40" width="14" height="18"/>
<path class="ln" d="M122,60 V80" marker-end="url(#b1208aa)"/>
<path class="ln" d="M358,60 V80" marker-end="url(#b1208aa)"/>
<rect class="bx" x="47" y="82" width="150" height="40" rx="5"/><text x="122" y="107" text-anchor="middle">weights 14 GB</text>
<rect class="bxw" x="283" y="82" width="150" height="40" rx="5"/><text x="358" y="107" text-anchor="middle">weights 14 GB</text>
<text class="s" x="122" y="146" text-anchor="middle">all prompt tokens,</text>
<text class="s" x="122" y="162" text-anchor="middle">one read, lots of math</text>
<text class="s" x="358" y="146" text-anchor="middle">1 token, full read,</text>
<text class="s" x="358" y="162" text-anchor="middle">tiny math</text>
<text class="ac" x="122" y="192" text-anchor="middle">compute-bound</text>
<text class="wa" x="358" y="192" text-anchor="middle">memory-bound</text>
<text class="s m" x="122" y="212" text-anchor="middle">sets TTFT</text>
<text class="s m" x="358" y="212" text-anchor="middle">sets TPOT, every token</text>
<text class="s" x="14" y="238">A100: 312 TFLOPS, only 2 TB/s → reading 14 GB</text>
<text class="s" x="14" y="256">takes about 7 ms, every decode step</text>
</svg>
<figcaption>Both phases read the same 14 GB; prefill shares that read across many tokens, decode pays it for one token.</figcaption>
</figure>

This prefill/decode split creates two latency metrics every LLM serving engineer cares about:

**Time to First Token (TTFT)** = time from prompt send to first response token. Prefill dominates—whole input gets processed. For chat, keep under 500 milliseconds or experience feels sluggish.

**Time Per Output Token (TPOT)** = gap between output tokens during generation. Decode latency. For natural streaming, need about 50 milliseconds per token—about 20 tokens per second, near comfortable reading speed.

Total latency = TTFT + output tokens × TPOT. A 500-token response with 400ms TTFT and 40ms TPOT takes about 20.4 seconds. Cut 10ms from TPOT, save 5 seconds. Cut 10ms from TTFT, save 10 milliseconds. At scale, TPOT optimization dominates.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Timeline of a 500-token answer: 0.4 s TTFT then 500 tokens at 40 ms, 20.4 s total. With 30 ms TPOT the decode part is 15 s, saving 5 s."><title>Timeline of a 500-token answer: 0.4 s TTFT then 500 tokens at 40 ms, 20.4 s total. With 30 ms TPOT the decode part is 15 s, saving 5 s.</title><desc>For long answers the per-token time is almost all of the wait, so TPOT is the number to push down.</desc>
<text class="h" x="14" y="22">One 500-token answer</text>
<text class="s ac" x="20" y="44">TTFT 0.4 s</text>
<rect class="bxa" x="20" y="50" width="9" height="30"/>
<rect class="bxo" x="29" y="50" width="431" height="30"/>
<text class="s" x="244" y="70" text-anchor="middle">500 × 40 ms = 20 s</text>
<text class="s" x="460" y="98" text-anchor="end">total 20.4 s</text>
<text class="s m" x="20" y="116">TPOT cut to 30 ms:</text>
<rect class="bxa" x="20" y="122" width="9" height="30"/>
<rect class="bxo" x="29" y="122" width="323" height="30"/>
<text class="s" x="190" y="142" text-anchor="middle">500 × 30 ms = 15 s</text>
<rect class="bx dash" x="352" y="122" width="108" height="30"/>
<text class="s ok" x="406" y="142" text-anchor="middle">saved 5 s</text>
<text class="s m" x="14" y="186">TTFT cut by 10 ms would save only 0.01 s</text>
</svg>
<figcaption>For long answers the per-token time is almost all of the wait, so TPOT is the number to push down.</figcaption>
</figure>

## The KV Cache: Your Most Expensive Memory Hog

Here restaurant analogy gets ugly. Chef must look at every previous course to pick next one. In transformer terms, each new token attends to all prior tokens. That means attention scores between new token’s query vector and key vectors of *all* previous tokens, then those scores weight value vectors.

Without optimization, generating token 247 means rerunning whole model on all 247 tokens from scratch. Wasteful. Key and value vectors for tokens 1 through 246 did not change. No reason to recompute.

Fix = **KV cache** (key-value cache). As each token appears, store its key and value vectors for every attention layer. For next token, compute query, key, value only for *new* token, then read cached keys and values for old tokens. This turns quadratic recomputation into linear memory read.

Now memory cost. For each token at each layer, we store one key vector and one value vector. Vector size = number of attention heads times head dimension. Formula:

```text
KV cache per token = num_layers × num_heads × head_dim × 2 × bytes_per_element
                                                         ↑
                                                (2 for key + value)
```

Run numbers for 7B model—say, Llama-2 7B. It has 32 layers, 32 attention heads, head dimension 128, 16-bit (2-byte) precision:

```text
Per token: 32 layers × 32 heads × 128 dim × 2 (K+V) × 2 bytes
         = 32 × 32 × 128 × 4
         = 524,288 bytes
         ≈ 0.5 MB per token
```

Half megabyte per token. Sounds small. Then 4,096-token conversation shows up:

```text
4,096 tokens × 0.5 MB = 2,048 MB ≈ 2 GB per request
```

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="KV cache per token for Llama-2 7B: 32 layers times 32 heads times 128 dims times 2 for K and V times 2 bytes is 0.5 MB. At 4,096 tokens one user needs 2 GB and eight users need 16 GB, more than the 14 GB of weights."><title>KV cache per token for Llama-2 7B: 32 layers times 32 heads times 128 dims times 2 for K and V times 2 bytes is 0.5 MB. At 4,096 tokens one user needs 2 GB and eight users need 16 GB, more than the 14 GB of weights.</title><desc>The cache grows with every token and every user; a few long conversations outweigh the model itself.</desc>
<text class="h" x="14" y="22">KV cache per token, Llama-2 7B</text>
<rect class="bx" x="14" y="34" width="96" height="34" rx="5"/><text x="62" y="56" text-anchor="middle">32 layers</text>
<text x="132" y="56" text-anchor="middle">×</text>
<rect class="bx" x="150" y="34" width="96" height="34" rx="5"/><text x="198" y="56" text-anchor="middle">32 heads</text>
<text x="268" y="56" text-anchor="middle">×</text>
<rect class="bx" x="286" y="34" width="96" height="34" rx="5"/><text x="334" y="56" text-anchor="middle">128 dim</text>
<text x="30" y="102" text-anchor="middle">×</text>
<rect class="bxa" x="46" y="80" width="96" height="34" rx="5"/><text x="94" y="102" text-anchor="middle">2: K + V</text>
<text x="160" y="102" text-anchor="middle">×</text>
<rect class="bx" x="176" y="80" width="96" height="34" rx="5"/><text x="224" y="102" text-anchor="middle">2 bytes</text>
<text x="290" y="102" text-anchor="middle">=</text>
<rect class="bxo" x="306" y="80" width="160" height="34" rx="5"/><text x="386" y="102" text-anchor="middle">0.5 MB / token</text>
<text class="s m" x="14" y="144">at 4,096 tokens per request (GB)</text>
<text class="s" x="14" y="170">weights</text><rect class="bx" x="110" y="156" width="280" height="20"/><text class="s" x="396" y="170">14</text>
<text class="s" x="14" y="200">KV, 1 user</text><rect class="bxa" x="110" y="186" width="40" height="20"/><text class="s" x="156" y="200">2</text>
<text class="s" x="14" y="230">KV, 8 users</text><rect class="bxw" x="110" y="216" width="320" height="20"/><text class="s wa" x="436" y="230">16</text>
</svg>
<figcaption>The cache grows with every token and every user; a few long conversations outweigh the model itself.</figcaption>
</figure>

KV cache = 2 GB for one user conversation on 7B model. Now scale to 70B like Llama-2 70B: 80 layers, 64 attention heads. Without its grouped-query attention (8 KV heads), KV cache per token jumps to about 2.6 MB, and 4K context eats 10+ GB. On one A100 with 80 GB, weights alone take 140 GB in fp16, so weights need at least 2 GPUs. KV cache for batch of 8 concurrent users at 4K each burns another 80+ GB.

First time I ran numbers, I did not believe them. Recomputed three times. Long-context KV cache can use *more memory than model weights*. This is central resource problem in LLM serving. Reason many innovations target KV cache management.

Back at restaurant: KV cache = chef’s notes on what every customer ordered. Longer tasting menu, more notes. Enough customers and long meals, notebook gets bigger than recipe book.

## Continuous Batching: The Conveyor Belt Upgrade

We have restaurant with one chef, customers trickling in. Natural idea: batch orders. Chef makes multiple courses for multiple customers at once. In GPU terms, process tokens for multiple requests in one forward pass, spreading weight-read cost across more useful work.

Naive approach = **static batching**. Four customers arrive. Chef takes all orders, starts cooking, accepts nobody new until all four finish. Problem: Customer A ordered 50-token appetizer. Customer D ordered 2,000-token banquet. A, B, C finish fast and wait for D. Table stays occupied, KV cache memory gets wasted, new customers cannot sit.

Same problem in naive LLM batching. Requests pad to longest sequence in batch, GPU cycles burn on padding tokens, shorter requests cannot free resources until longest one ends.

Fix, from Orca paper (Yu et al., 2022), = **continuous batching**—also called iteration-level scheduling or in-flight batching. Instead of one monolithic batch, scheduler decides at every decode step. When Customer A finishes after 50 tokens, her seat frees immediately and Customer E slides in. No waiting. No padding. No wasted memory.

Toy example. GPU can hold batch size 3, and 5 requests arrive:

```text
Time step 1: [Req A (token 1), Req B (token 1), Req C (token 1)]
Time step 2: [Req A (token 2), Req B (token 2), Req C (token 2)]
Time step 3: [Req A (done!),   Req B (token 3), Req C (token 3)]
             → Req A exits, Req D enters
Time step 4: [Req D (prefill), Req B (token 4), Req C (done!)]
             → Req C exits, Req E enters
Time step 5: [Req D (token 1), Req B (token 5), Req E (prefill)]
```

<figure class="dg">
<svg viewBox="0 0 480 295" role="img" aria-label="Three batch slots over five steps. Static batching: after A finishes at step 3 and C at step 4, their slots sit idle while D and E wait. Continuous batching: D takes A's slot at step 4 and E takes C's slot at step 5."><title>Three batch slots over five steps. Static batching: after A finishes at step 3 and C at step 4, their slots sit idle while D and E wait. Continuous batching: D takes A's slot at step 4 and E takes C's slot at step 5.</title><desc>Continuous batching fills a freed slot at the next step, so the GPU never decodes for an empty seat.</desc>
<text class="h" x="14" y="24">static batching</text>
<text class="h" x="14" y="152">continuous batching</text>
<text class="s m" x="14" y="52">slot 1</text><text class="s m" x="14" y="78">slot 2</text><text class="s m" x="14" y="104">slot 3</text><text class="s m" x="14" y="180">slot 1</text><text class="s m" x="14" y="206">slot 2</text><text class="s m" x="14" y="232">slot 3</text>
<rect class="bxa" x="112" y="36" width="60" height="22" rx="3"/><text class="s" x="142" y="52" text-anchor="middle">A1</text><rect class="bxa" x="112" y="164" width="60" height="22" rx="3"/><text class="s" x="142" y="180" text-anchor="middle">A1</text><rect class="bxa" x="176" y="36" width="60" height="22" rx="3"/><text class="s" x="206" y="52" text-anchor="middle">A2</text><rect class="bxa" x="176" y="164" width="60" height="22" rx="3"/><text class="s" x="206" y="180" text-anchor="middle">A2</text><rect class="bx" x="240" y="36" width="60" height="22" rx="3"/><text class="s" x="270" y="52" text-anchor="middle">A ✓</text><rect class="bx" x="240" y="164" width="60" height="22" rx="3"/><text class="s" x="270" y="180" text-anchor="middle">A ✓</text><rect class="bxw" x="304" y="36" width="60" height="22" rx="3"/><text class="s" x="334" y="52" text-anchor="middle">idle</text><rect class="bxo" x="304" y="164" width="60" height="22" rx="3"/><text class="s" x="334" y="180" text-anchor="middle">D pre</text><rect class="bxw" x="368" y="36" width="60" height="22" rx="3"/><text class="s" x="398" y="52" text-anchor="middle">idle</text><rect class="bxo" x="368" y="164" width="60" height="22" rx="3"/><text class="s" x="398" y="180" text-anchor="middle">D1</text><rect class="bxa" x="112" y="62" width="60" height="22" rx="3"/><text class="s" x="142" y="78" text-anchor="middle">B1</text><rect class="bxa" x="112" y="190" width="60" height="22" rx="3"/><text class="s" x="142" y="206" text-anchor="middle">B1</text><rect class="bxa" x="176" y="62" width="60" height="22" rx="3"/><text class="s" x="206" y="78" text-anchor="middle">B2</text><rect class="bxa" x="176" y="190" width="60" height="22" rx="3"/><text class="s" x="206" y="206" text-anchor="middle">B2</text><rect class="bxa" x="240" y="62" width="60" height="22" rx="3"/><text class="s" x="270" y="78" text-anchor="middle">B3</text><rect class="bxa" x="240" y="190" width="60" height="22" rx="3"/><text class="s" x="270" y="206" text-anchor="middle">B3</text><rect class="bxa" x="304" y="62" width="60" height="22" rx="3"/><text class="s" x="334" y="78" text-anchor="middle">B4</text><rect class="bxa" x="304" y="190" width="60" height="22" rx="3"/><text class="s" x="334" y="206" text-anchor="middle">B4</text><rect class="bxa" x="368" y="62" width="60" height="22" rx="3"/><text class="s" x="398" y="78" text-anchor="middle">B5</text><rect class="bxa" x="368" y="190" width="60" height="22" rx="3"/><text class="s" x="398" y="206" text-anchor="middle">B5</text><rect class="bxa" x="112" y="88" width="60" height="22" rx="3"/><text class="s" x="142" y="104" text-anchor="middle">C1</text><rect class="bxa" x="112" y="216" width="60" height="22" rx="3"/><text class="s" x="142" y="232" text-anchor="middle">C1</text><rect class="bxa" x="176" y="88" width="60" height="22" rx="3"/><text class="s" x="206" y="104" text-anchor="middle">C2</text><rect class="bxa" x="176" y="216" width="60" height="22" rx="3"/><text class="s" x="206" y="232" text-anchor="middle">C2</text><rect class="bxa" x="240" y="88" width="60" height="22" rx="3"/><text class="s" x="270" y="104" text-anchor="middle">C3</text><rect class="bxa" x="240" y="216" width="60" height="22" rx="3"/><text class="s" x="270" y="232" text-anchor="middle">C3</text><rect class="bx" x="304" y="88" width="60" height="22" rx="3"/><text class="s" x="334" y="104" text-anchor="middle">C ✓</text><rect class="bx" x="304" y="216" width="60" height="22" rx="3"/><text class="s" x="334" y="232" text-anchor="middle">C ✓</text><rect class="bxw" x="368" y="88" width="60" height="22" rx="3"/><text class="s" x="398" y="104" text-anchor="middle">idle</text><rect class="bxo" x="368" y="216" width="60" height="22" rx="3"/><text class="s" x="398" y="232" text-anchor="middle">E pre</text>
<text class="s wa" x="438" y="62">D, E</text><text class="s wa" x="438" y="78">wait</text>
<text class="s ok" x="438" y="204">no</text><text class="s ok" x="438" y="220">idle</text>
<text class="s m" x="14" y="256">step</text>
<text class="s m" x="142" y="256" text-anchor="middle">1</text><text class="s m" x="206" y="256" text-anchor="middle">2</text><text class="s m" x="270" y="256" text-anchor="middle">3</text><text class="s m" x="334" y="256" text-anchor="middle">4</text><text class="s m" x="398" y="256" text-anchor="middle">5</text>
<text class="s" x="14" y="284">a freed slot is refilled at the very next step</text>
</svg>
<figcaption>Continuous batching fills a freed slot at the next step, so the GPU never decodes for an empty seat.</figcaption>
</figure>

Batch slots stay full. Nobody waits without reason. Benchmarks show 10–23x higher throughput than static batching, depending on request-length variance. More length diversity, bigger win.

Restaurant upgraded from sit-down dinner to conveyor-belt sushi bar. Seats stay full. Customer leaves, next customer sits immediately. Chef never idles.

One subtle point: in time step 4, Request D does *prefill* while Requests B and C do *decode*. These workloads differ—prefill is compute-heavy, decode is memory-heavy. Modern serving engines schedule them together to use compute and memory bandwidth at same time. Getting balance right is art.

## PagedAttention: Virtual Memory for Attention

KV cache memory problem looks familiar. Scarce resource (GPU memory) shared across many consumers (concurrent requests) with unpredictable lifetimes (response length unknown). Some requests finish early and free space. New ones arrive and need allocation. Pre-allocate max context for every request, waste huge memory on padding. Allocate exact size, get fragmentation as requests come and go.

Operating systems solved this decades ago with **virtual memory and paging**. That is insight behind **PagedAttention**, introduced in vLLM paper (Kwon et al., 2023).

In an OS, physical RAM is split into fixed-size **pages** (usually 4 KB). Process does not get one contiguous slab. It gets *page table* mapping logical addresses to physical pages scattered across RAM. Pages allocate on demand, free individually, reuse immediately.

PagedAttention does same for KV cache. Instead of one contiguous buffer per request, GPU memory is split into fixed-size **KV blocks** (each stores key-value data for fixed token count, say 16). Each request gets **block table**—mapping logical token positions to physical KV blocks. Blocks need not be contiguous.

Example. Say GPU has space for 8 KV blocks, and 3 requests are active:

```text
Physical KV blocks in GPU memory:
[Block 0] [Block 1] [Block 2] [Block 3] [Block 4] [Block 5] [Block 6] [Block 7]

Request A (30 tokens, needs 2 blocks): block table → [Block 0, Block 4]
Request B (45 tokens, needs 3 blocks): block table → [Block 1, Block 3, Block 6]
Request C (12 tokens, needs 1 block):  block table → [Block 2]

Free pool: [Block 5, Block 7]
```

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="PagedAttention block tables. Request A with 30 tokens maps to blocks 0 and 4, request B with 45 tokens to blocks 1, 3 and 6, request C with 12 tokens to block 2. Blocks 5 and 7 are free."><title>PagedAttention block tables. Request A with 30 tokens maps to blocks 0 and 4, request B with 45 tokens to blocks 1, 3 and 6, request C with 12 tokens to block 2. Blocks 5 and 7 are free.</title><desc>Each request keeps a small table of block numbers, so its KV cache can sit in any free blocks, in any order.</desc>
<defs><marker id="b1208ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1208eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b1208ec" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">block tables → physical KV blocks</text>
<rect class="bxa" x="14" y="38" width="130" height="48" rx="5"/><text class="s" x="79" y="58" text-anchor="middle">A: 30 tokens</text><text class="s mono" x="79" y="76" text-anchor="middle">[0, 4]</text>
<rect class="bxo" x="175" y="38" width="130" height="48" rx="5"/><text class="s" x="240" y="58" text-anchor="middle">B: 45 tokens</text><text class="s mono" x="240" y="76" text-anchor="middle">[1, 3, 6]</text>
<rect class="bx" x="336" y="38" width="130" height="48" rx="5"/><text class="s" x="401" y="58" text-anchor="middle">C: 12 tokens</text><text class="s mono" x="401" y="76" text-anchor="middle">[2]</text>
<path class="la" d="M70,86 L46,198" marker-end="url(#b1208ea)"/>
<path class="la" d="M100,86 L264,198" marker-end="url(#b1208ea)"/>
<path class="lo" d="M210,86 L104,198" marker-end="url(#b1208eb)"/>
<path class="lo" d="M235,86 L214,198" marker-end="url(#b1208eb)"/>
<path class="lo" d="M270,86 L376,198" marker-end="url(#b1208eb)"/>
<path class="ln" d="M380,86 L160,198" marker-end="url(#b1208ec)"/>
<rect class="bxa" x="19" y="200" width="50" height="44" rx="4"/><text class="s m" x="44" y="218" text-anchor="middle">0</text><text class="s" x="44" y="236" text-anchor="middle">A</text>
<rect class="bxo" x="75" y="200" width="50" height="44" rx="4"/><text class="s m" x="100" y="218" text-anchor="middle">1</text><text class="s" x="100" y="236" text-anchor="middle">B</text>
<rect class="bx" x="131" y="200" width="50" height="44" rx="4"/><text class="s m" x="156" y="218" text-anchor="middle">2</text><text class="s" x="156" y="236" text-anchor="middle">C</text>
<rect class="bxo" x="187" y="200" width="50" height="44" rx="4"/><text class="s m" x="212" y="218" text-anchor="middle">3</text><text class="s" x="212" y="236" text-anchor="middle">B</text>
<rect class="bxa" x="243" y="200" width="50" height="44" rx="4"/><text class="s m" x="268" y="218" text-anchor="middle">4</text><text class="s" x="268" y="236" text-anchor="middle">A</text>
<rect class="bx dash" x="299" y="200" width="50" height="44" rx="4"/><text class="s m" x="324" y="218" text-anchor="middle">5</text><text class="s m" x="324" y="236" text-anchor="middle">free</text>
<rect class="bxo" x="355" y="200" width="50" height="44" rx="4"/><text class="s m" x="380" y="218" text-anchor="middle">6</text><text class="s" x="380" y="236" text-anchor="middle">B</text>
<rect class="bx dash" x="411" y="200" width="50" height="44" rx="4"/><text class="s m" x="436" y="218" text-anchor="middle">7</text><text class="s m" x="436" y="236" text-anchor="middle">free</text>
<text class="s ok" x="14" y="270">waste: at most 1 part-full block per request,</text>
<text class="s ok" x="14" y="288">under 4%, vs 60–80% before</text>
</svg>
<figcaption>Each request keeps a small table of block numbers, so its KV cache can sit in any free blocks, in any order.</figcaption>
</figure>

When Request C finishes, Block 2 returns to free pool. When Request D arrives, it grabs blocks from pool. No defragmentation. No memory burned on max-length buffers. Waste is at most one partially filled block per request—under 4% in practice.

Big improvement. Before PagedAttention, KV cache waste was about 60–80% in typical serving due to over-allocation and fragmentation. PagedAttention cuts waste near zero, effectively doubling or tripling concurrent requests one GPU can handle.

Bonus feature: **prefix caching**. If multiple requests share same system prompt—common in production, where every chatbot user gets same 500-token instruction—shared-prefix KV blocks can be computed once and reused across requests. In page-table terms, multiple block tables point to same physical blocks. This saves memory and compute from re-processing shared prefix.

Restaurant again: before PagedAttention, we reserved whole 20-seat table for every customer, even if customer ordered 3 courses. After PagedAttention, we use bar stools. Each customer gets only needed stools, scattered around bar, plus small map showing where they sit. Customer leaves, stools free immediately.

## Speculative Decoding: Writing a Rough Draft First

Everything so far boosts throughput—total tokens per second across users. But single-request latency still hits autoregressive sequential limit. Token 10 waits for token 9. Or maybe not.

**Speculative decoding** (Leviathan et al., 2023; Chen et al., 2023) cheats sequential bottleneck. Intuition: most response tokens are predictable. If prompt says “The capital of France is”, next token is almost certainly “Paris”. 70B model not needed for that guess. 1B model likely gets it too.

Strategy uses two players: small, fast **draft model** and large, accurate **target model**. How they work together:

Draft model quickly generates *K* candidate tokens (say, K=5). Small model, so fast. Then target model processes all K candidate tokens *in a single forward pass*—key insight, because in prefill target model can process many tokens in parallel. Target model computes what it *would have* generated at each position and compares against draft proposal.

Example. Context so far = “The weather today is” and we generate next 5 tokens:

```text
Draft model generates: ["sunny", "and", "warm", "with", "rain"]

Target model verifies all 5 in one forward pass:
  Position 1: target agrees "sunny"  → ACCEPT
  Position 2: target agrees "and"    → ACCEPT
  Position 3: target agrees "warm"   → ACCEPT
  Position 4: target says "in"       → REJECT (draft said "with")

Result: accept tokens 1-3 ("sunny and warm"), discard the rest.
Target model samples its own token for position 4: "in"

Net: we got 4 tokens (3 accepted + 1 resampled) for the cost of
     one draft run + one target forward pass,
     instead of 4 separate target forward passes.
```

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Speculative decoding: the draft model proposes sunny, and, warm, with, rain. The target checks all five in one pass, accepts the first three, rejects with, and samples its own token in. Four tokens come out of one target pass."><title>Speculative decoding: the draft model proposes sunny, and, warm, with, rain. The target checks all five in one pass, accepts the first three, rejects with, and samples its own token in. Four tokens come out of one target pass.</title><desc>The draft guesses ahead; the target accepts the matching prefix and fixes the first miss, all in one pass.</desc>
<text class="s m" x="14" y="22">draft model proposes K = 5</text>
<rect class="bx" x="14" y="30" width="76" height="32" rx="4"/><text x="52" y="51" text-anchor="middle">sunny</text>
<rect class="bx" x="98" y="30" width="76" height="32" rx="4"/><text x="136" y="51" text-anchor="middle">and</text>
<rect class="bx" x="182" y="30" width="76" height="32" rx="4"/><text x="220" y="51" text-anchor="middle">warm</text>
<rect class="bx" x="266" y="30" width="76" height="32" rx="4"/><text x="304" y="51" text-anchor="middle">with</text>
<rect class="bx" x="350" y="30" width="76" height="32" rx="4"/><text x="388" y="51" text-anchor="middle">rain</text>
<rect class="bxa" x="14" y="76" width="412" height="30" rx="4"/><text class="s" x="220" y="96" text-anchor="middle">target model: one forward pass over all 5</text>
<text class="ok" x="52" y="132" text-anchor="middle">✓</text><text class="ok" x="136" y="132" text-anchor="middle">✓</text><text class="ok" x="220" y="132" text-anchor="middle">✓</text><text class="wa" x="304" y="132" text-anchor="middle">✗</text><text class="m" x="388" y="132" text-anchor="middle">–</text>
<text class="s m" x="14" y="156">kept</text>
<rect class="bxo" x="14" y="162" width="76" height="32" rx="4"/><text x="52" y="183" text-anchor="middle">sunny</text>
<rect class="bxo" x="98" y="162" width="76" height="32" rx="4"/><text x="136" y="183" text-anchor="middle">and</text>
<rect class="bxo" x="182" y="162" width="76" height="32" rx="4"/><text x="220" y="183" text-anchor="middle">warm</text>
<rect class="bxa" x="266" y="162" width="76" height="32" rx="4"/><text x="304" y="183" text-anchor="middle">in</text>
<rect class="bx dash" x="350" y="162" width="76" height="32" rx="4"/><text class="s m" x="388" y="183" text-anchor="middle">dropped</text>
<text class="s ac" x="304" y="212" text-anchor="middle">target's own</text>
<text class="s" x="14" y="238">4 tokens for 1 draft run + 1 target pass</text>
<text class="s ok" x="14" y="256">same output distribution; 2–3× faster</text>
</svg>
<figcaption>The draft guesses ahead; the target accepts the matching prefix and fixes the first miss, all in one pass.</figcaption>
</figure>

Mathematical guarantee makes this safe: acceptance criterion is designed so final output distribution is *identical* to running target model alone. No quality loss. Speedup comes because target verification pass handles K tokens in parallel like prefill—compute-bound and efficient—instead of K sequential decode steps, which are memory-bandwidth-bound and slow.

In practice, speculative decoding gives 2–3x latency speedup when draft acceptance is high (70–90% tokens accepted). Acceptance depends on how well draft model predicts target output. Formulaic text (code, structured data) gets high acceptance. Creative, high-entropy text gets lower acceptance and less speedup.

What I like most: behind high-level story, acceptance criterion uses subtle rejection sampling that preserves exact output distribution. Math is elegant. Surprising part: practice matched theory so well.

## Tensor Parallelism for Serving

When model is too large for one GPU—anything above about 13B parameters at fp16—we split it across GPUs. For serving, unlike training, **tensor parallelism** is preferred because it splits individual matrix multiplications across GPUs and keeps latency low.

Core idea: one large matrix multiplication breaks into smaller ones that run in parallel on different GPUs, then a small communication step combines results.

Take weight matrix [4096, 16384] in feed-forward layer. With 4 GPUs, split by columns: each GPU gets [4096, 4096] slice. Every GPU receives same input, multiplies by its slice, results get concatenated. This is **column parallelism**.

Or split by rows: each GPU gets [1024, 16384] slice, and input is split too. Each GPU computes partial result, then results are summed with **all-reduce**. This is **row parallelism**.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Tensor parallelism on 4 GPUs for a 4096 by 16384 weight. Column split: each GPU holds 4096 by 4096, all get the same input, outputs are concatenated. Row split: each GPU holds 1024 by 16384 and a slice of the input, partial results are summed with all-reduce."><title>Tensor parallelism on 4 GPUs for a 4096 by 16384 weight. Column split: each GPU holds 4096 by 4096, all get the same input, outputs are concatenated. Row split: each GPU holds 1024 by 16384 and a slice of the input, partial results are summed with all-reduce.</title><desc>Column split needs only a concat of outputs; row split gives partial sums that every GPU must add up with all-reduce.</desc>
<defs><marker id="b1208ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1208hb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">column split: W [4096, 16384]</text>
<rect class="bx" x="14" y="44" width="90" height="70" rx="5"/><text x="59" y="76" text-anchor="middle">x</text><text class="s m" x="59" y="96" text-anchor="middle">same to all</text>
<path class="ln" d="M104,79 H136" marker-end="url(#b1208ha)"/>
<rect class="bxa" x="140" y="44" width="60" height="70"/><rect class="bxa" x="200" y="44" width="60" height="70"/><rect class="bxa" x="260" y="44" width="60" height="70"/><rect class="bxa" x="320" y="44" width="60" height="70"/>
<text class="s" x="170" y="84" text-anchor="middle">GPU0</text><text class="s" x="230" y="84" text-anchor="middle">GPU1</text><text class="s" x="290" y="84" text-anchor="middle">GPU2</text><text class="s" x="350" y="84" text-anchor="middle">GPU3</text>
<text class="s m" x="260" y="132" text-anchor="middle">each [4096, 4096]</text>
<path class="la" d="M380,79 H404" marker-end="url(#b1208hb)"/>
<text class="s ok" x="410" y="76">concat</text><text class="s ok" x="410" y="92">outputs</text>
<line class="gr" x1="14" y1="150" x2="466" y2="150"/>
<text class="h" x="14" y="176">row split: same W</text>
<rect class="bx" x="14" y="192" width="90" height="25"/><text class="s" x="59" y="209" text-anchor="middle">x part 0</text>
<rect class="bx" x="14" y="217" width="90" height="25"/><text class="s" x="59" y="234" text-anchor="middle">x part 1</text>
<rect class="bx" x="14" y="242" width="90" height="25"/><text class="s" x="59" y="259" text-anchor="middle">x part 2</text>
<rect class="bx" x="14" y="267" width="90" height="25"/><text class="s" x="59" y="284" text-anchor="middle">x part 3</text>
<path class="ln" d="M104,242 H136" marker-end="url(#b1208ha)"/>
<rect class="bxa" x="140" y="192" width="240" height="25"/><text class="s" x="260" y="209" text-anchor="middle">GPU0 [1024, 16384]</text>
<rect class="bxa" x="140" y="217" width="240" height="25"/><text class="s" x="260" y="234" text-anchor="middle">GPU1 [1024, 16384]</text>
<rect class="bxa" x="140" y="242" width="240" height="25"/><text class="s" x="260" y="259" text-anchor="middle">GPU2 [1024, 16384]</text>
<rect class="bxa" x="140" y="267" width="240" height="25"/><text class="s" x="260" y="284" text-anchor="middle">GPU3 [1024, 16384]</text>
<path class="la" d="M380,242 H404" marker-end="url(#b1208hb)"/>
<text class="s wa" x="410" y="238">all-</text><text class="s wa" x="410" y="254">reduce Σ</text>
<text class="s m" x="14" y="320">all-reduce: ~10 µs on NVLink, 10–100× slower across nodes</text>
</svg>
<figcaption>Column split needs only a concat of outputs; row split gives partial sums that every GPU must add up with all-reduce.</figcaption>
</figure>

In practice, transformer serving uses both. Attention Q/K/V projections use column parallelism—each GPU handles subset of attention heads, which fits because heads are independent. Output projection and feed-forward layers use mixed pattern: one matrix split by columns, next by rows, so only one all-reduce is needed per pair.

Catch = communication overhead. All-reduce makes every GPU send data to every other GPU. With NVLink (high-bandwidth link inside one machine), this is about 10 microseconds for typical tensor sizes. Across machines over InfiniBand, it is 10–100x slower. That is why tensor parallelism works well inside one 8-GPU node but breaks across nodes. For cross-node scaling, **pipeline parallelism** (split by layers, not within layers) has lower communication overhead but higher latency, so it is more common for offline batch work than latency-sensitive serving.

## The Serving Framework Landscape

With KV cache, continuous batching, PagedAttention, speculative decoding, tensor parallelism, question comes up: do you build all this yourself? No. Several frameworks package it into deployable systems. But choice still matters, and tradeoffs are not obvious.

**vLLM** is most adopted open-source serving engine as of 2024. It pioneered PagedAttention, supports continuous batching, ships OpenAI-compatible API, and runs on NVIDIA and AMD GPUs. Written in Python with custom CUDA kernels on hot path. Setup takes about 10 minutes. No other constraints? Start here.

**TensorRT-LLM** is NVIDIA’s optimized inference engine. It compiles models into highly tuned CUDA kernels, supports aggressive quantization (FP8, INT4 natively), and gives highest raw throughput and lowest latency on NVIDIA hardware. Cost = complexity: setup needs model compilation that can take hours, and debugging is harder because runtime is C++. NVIDIA-only. For teams with NVIDIA hardware and dedicated ML infra engineers, this is performance ceiling.

**Text Generation Inference (TGI)** from Hugging Face is built in Rust for reliability and easy deployment. It integrates natively with Hugging Face model hub, so deploying new model is often one-line command. Supports multi-GPU inference and AMD GPUs. Performance is good, not frontier. TGI shines on time-to-production: go from “I found a model on hub” to “it’s running behind an API” in minutes.

**SGLang** takes different angle. Main innovation = programmable generation—you can enforce output structure (JSON schemas, regex patterns) and build branching logic into generation itself. For agentic applications, where LLM must emit structured output feeding downstream code, SGLang handles constraints other frameworks often bolt on later.

**Ollama** is outlier. Not built for production scale. Built for running LLMs locally on your machine. Under hood it uses llama.cpp, C++ inference engine that runs well on CPUs and consumer GPUs with GGUF quantized models. Important because many engineers meet Ollama first. Knowing it fills different niche—local development, prototyping, privacy-sensitive workloads—prevents mistake of scaling it for 500 users.

I still get tripped up on framework choice because landscape moves fast. Framework experimental six months ago may be production-ready now. Benchmarks from three months ago may be useless. Safest path: start with vLLM, which has broadest community and fastest iteration. Switch to TensorRT-LLM only if measurements say you need more performance and team can absorb complexity.

## Streaming and API Design

Token-by-token generation creates user-experience issue traditional ML serving never had: **streaming**. Instead of waiting 20 seconds for full 500-token response, users see tokens appear in real time. Model seems to think aloud.

Technical mechanism = **Server-Sent Events (SSE)**. Client sends request, server keeps connection open, pushes each token or small chunk as generated. Client renders incrementally. OpenAI API format became de facto standard: each chunk is JSON with delta field holding new token.

```text
data: {"choices": [{"delta": {"content": "The"}}]}
data: {"choices": [{"delta": {"content": " capital"}}]}
data: {"choices": [{"delta": {"content": " of"}}]}
data: {"choices": [{"delta": {"content": " France"}}]}
data: {"choices": [{"delta": {"content": " is"}}]}
data: {"choices": [{"delta": {"content": " Paris"}}]}
data: {"choices": [{"delta": {"content": "."}}]}
data: [DONE]
```

Every major serving framework (vLLM, TGI, SGLang) supports OpenAI-compatible streaming APIs, so you can swap backends without changing client code. Quiet but very practical standardization. No formal spec. Everyone converged on OpenAI format because client libraries were already everywhere.

Two production design decisions trip people up. First, **timeouts**: streaming response can last 30 seconds or more for long outputs, and many default proxies/load balancers kill connections that seem idle even while tokens flow. Send keep-alive comments or configure infra for long-lived connections. Second, **error handling mid-stream**: if model fails at token 247 of 500, client already rendered 246 tokens. You need in-stream error signaling and client code that handles partial responses cleanly.

## The Money: Token Economics and Cost Optimization

Eventually every LLM serving talk becomes money talk. Good. LLM inference economics differ from traditional ML. Cost is not “pennies per prediction.” Cost is “dollars per conversation.”

Run numbers for two scenarios: API vs self-hosting.

**API pricing** is simple. As of 2024, frontier model like GPT-4 Turbo costs about $10 per million input tokens and $30 per million output tokens. For chatbot with 10,000 conversations/day, average 500 input tokens and 300 output tokens, daily cost is:

```text
Input:  10,000 × 500  = 5M tokens   × $10/M  = $50/day
Output: 10,000 × 300  = 3M tokens   × $30/M  = $90/day
Total: $140/day ≈ $4,200/month
```

**Self-hosted** math is murkier. Say you run Llama-2 70B on 2 A100 GPUs in cloud at $3/hour each. With continuous batching and decent utilization, throughput might hit 200,000 tokens/hour.

```text
Cost per hour: 2 GPUs × $3/hr = $6/hr
Tokens per hour: 200,000
Cost per 1K tokens: $6 / 200 = $0.03/1K tokens

For the same chatbot (8M tokens/day):
$0.03 × 8,000 = $240/day ≈ $7,200/month
```

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="For the 8 million tokens a day chatbot, the API costs about 4,200 dollars a month and self-hosting 70B on two A100s about 7,200. On a log scale of tokens per month, below 50 million the API wins, above 500 million self-hosting can win, and this chatbot at about 240 million sits in the gray zone."><title>For the 8 million tokens a day chatbot, the API costs about 4,200 dollars a month and self-hosting 70B on two A100s about 7,200. On a log scale of tokens per month, below 50 million the API wins, above 500 million self-hosting can win, and this chatbot at about 240 million sits in the gray zone.</title><desc>At this traffic the API is cheaper; self-hosting pays off only with high volume and busy GPUs.</desc>
<text class="h" x="14" y="22">Same chatbot: 8M tokens/day</text>
<text class="s" x="14" y="54">API</text>
<rect class="bxo" x="120" y="40" width="152" height="22"/><text class="s" x="278" y="56">$4,200/mo</text>
<text class="s" x="14" y="88">self-host 70B</text>
<rect class="bxw" x="120" y="74" width="260" height="22"/><text class="s" x="386" y="90">$7,200/mo</text>
<text class="s m" x="120" y="114">2 A100 × $3/h at 200K tokens/h</text>
<polygon class="fa" points="274,144 286,144 280,152"/>
<text class="s ac" x="280" y="138" text-anchor="middle">this bot: 240M</text>
<rect class="bxo" x="40" y="154" width="121" height="30"/><text class="s" x="100" y="174" text-anchor="middle">API wins</text>
<rect class="bx" x="161" y="154" width="174" height="30"/><text class="s" x="210" y="174" text-anchor="middle">gray zone</text>
<rect class="bxa" x="335" y="154" width="105" height="30"/><text class="s" x="387" y="174" text-anchor="middle">self-host</text>
<path class="ln" d="M280,152 V184"/>
<text class="s m" x="161" y="202" text-anchor="middle">50M</text>
<text class="s m" x="335" y="202" text-anchor="middle">500M</text>
<text class="s m" x="240" y="222" text-anchor="middle">tokens per month (log scale)</text>
<text class="s" x="14" y="252">levers: smaller model, higher use, cascading</text>
</svg>
<figcaption>At this traffic the API is cheaper; self-hosting pays off only with high volume and busy GPUs.</figcaption>
</figure>

Wait—self-hosting costs *more*? Sometimes, especially at moderate scale with 70B model. But math shifts hard with three levers:

**Model size.** Well-tuned 7B or 13B model can handle many tasks that do not need 70B capability. Token throughput is 5–10x higher per GPU, and GPU count drops. Self-hosted 7B inference can cost $0.003–0.008 per 1K tokens.

**Utilization.** $6/hour GPU cost stays constant whether GPU works or sits idle. At 30% utilization—common with bursty traffic—effective cost per token triples. At 90% utilization—possible with continuous batching and enough traffic—economics swing hard toward self-hosting.

**Model cascading.** Route easy queries (“What’s my account balance?”) to cheap 7B model. Send hard queries (“Analyze this legal contract for risks”) to expensive 70B model or API. Good router can send 70–80% of traffic to small model and slash cost.

Tipping point: below about 50 million tokens/month, APIs are almost always cheaper and simpler operationally. Above 500 million/month with predictable traffic, self-hosting starts to win—but you pay with engineering complexity, on-call burden, and GPU procurement pain. Between 50M and 500M is gray zone. Answer depends on your team’s infra maturity.

Other cost optimizations compound:

**Prompt caching.** If system prompt is 500 tokens and same across requests, prefix caching from PagedAttention avoids recomputing those 500 tokens every time. At 10,000 requests/day, that saves 5M tokens of prefill compute each day.

**Quantization.** Running INT4 or INT8 instead of FP16 roughly halves or quarters memory footprint, so model fits on fewer GPUs and throughput rises. Quality loss depends on model and task, but many production workloads lose under 1% on benchmarks with INT4.

**Batching awareness in application design.** If application can tolerate 500ms extra latency, batching more requests together greatly improves throughput per dollar. Real-time chat needs low latency. Background summarization, document processing, and batch classification can take higher latency for lower cost.

## Guardrails in Production

Concern now shifts from “can we serve tokens fast” to “should we serve *these* tokens at all.” Production LLM systems need safety layers traditional ML serving never needed. Bolting them on later causes incidents.

**Input guardrails** stop user prompt before it hits model. They include length limits (100K-token prompt blows KV cache budget and can hold GPU hostage for seconds), prompt injection detection (attempts to override system instructions), and content policy enforcement (blocking harmful requests). Hard part: do this fast enough that latency stays invisible. Lightweight CPU classifier can screen prompts in under 5 milliseconds.

**Output guardrails** watch model response as it streams. Harder, because decisions happen token by token. Some teams run secondary classifier on accumulated output at intervals (say every 50 tokens) and stop generation when policy violations appear. Others use regex for known bad outputs (PII patterns like Social Security numbers). Tension: output filtering adds latency to every token, and false positives that cut legitimate responses frustrate users.

**Rate limiting** per user prevents abuse and protects GPU budget. Unlike traditional API rate limiting, each request is not cheap. One LLM request can monopolize GPU for seconds. Rate limits should track request count *and* token volume. User sending 100 requests of 10 tokens creates very different load than user sending 5 requests of 10,000 tokens.

**Monitoring** for LLM serving goes beyond standard HTTP metrics. Key signals: TTFT and TPOT distributions at p50/p95/p99, not averages—tail latency hurts users; tokens-per-second throughput; KV cache utilization percentage, because near 100% means queueing is next; and error rates by type (timeout, OOM, content policy violation). Getting monitoring right was harder than getting serving right. System can look healthy on average and still be miserable for 5% of users unless you watch tail latency.

## Bringing It All Together

We started with core insight: autoregressive generation makes LLM serving memory-bandwidth-bound, not compute-bound. Then KV cache—storing key-value vectors for every prior token at every layer—took over memory budget. We moved from static to continuous batching, turning sit-down restaurant into conveyor belt with no empty seats. We borrowed virtual memory ideas to build PagedAttention and kill KV cache waste. We paired small draft model with big target model for speculative decoding and cheated sequential bottleneck. We split models across GPUs with tensor parallelism, compared serving frameworks, designed streaming APIs, and faced real cost math of running these systems at scale.

Next time someone asks how to serve LLM in production, you should have better answer than “put vLLM in front of it.” You should have mental model for what vLLM does under hood—and whether it fits your restaurant.

## Recall
1. Why is the decode phase memory-bandwidth-bound while prefill is compute-bound?
2. What are TTFT and TPOT, and which one dominates total latency for long answers?
3. How big is the KV cache per token for Llama-2 7B in 16-bit, and for a 4,096-token conversation?
4. How does continuous batching beat static batching?
5. What idea from operating systems does PagedAttention borrow, and how much waste does it remove?
6. Why does speculative decoding give a speedup with no quality loss?
7. Why does tensor parallelism work well inside one node but break across nodes?
8. Roughly at what monthly token volumes are APIs cheaper, and when does self-hosting start to win?

<details><summary>Answers</summary>

1. In decode, each new token needs a read of all weights (14 GB for a 7B model) but very little math, so cores wait for memory. In prefill, all prompt tokens go through the layers at once and keep the cores busy.
2. TTFT = time from sending the prompt to the first token (prefill). TPOT = gap between output tokens (decode). Total = TTFT + tokens × TPOT, so for long answers TPOT dominates: 10 ms less TPOT saves 5 s on 500 tokens.
3. 32 layers × 32 heads × 128 dim × 2 (K+V) × 2 bytes = 524,288 bytes, about 0.5 MB per token. For 4,096 tokens that is about 2 GB per request.
4. The scheduler decides at every decode step. When a request finishes, its slot frees at once and a new request enters, so there is no padding, no waiting for the longest request, and 10–23x higher throughput.
5. Virtual memory and paging. KV cache lives in fixed-size blocks mapped by a per-request block table, so waste is at most one partly filled block per request (under 4%) instead of about 60–80%. Shared prefixes can also reuse the same blocks.
6. The target model checks K draft tokens in one parallel pass (like prefill) instead of K slow decode steps. The rejection-sampling acceptance rule keeps the output distribution identical to the target model alone.
7. All-reduce needs every GPU to exchange data. Over NVLink inside a machine it takes about 10 microseconds; across machines over InfiniBand it is 10–100x slower.
8. Below about 50 million tokens per month APIs are almost always cheaper and simpler. Above about 500 million per month with predictable traffic, self-hosting starts to win. Between is a gray zone.

</details>

## Related on BackpropBytes
- [vLLM V1 Engine and Model Runner V2 — Deep-Dive Report](../topics/vllm-understand.html)
- [056 — The GPU: A Factory Floor, Not an Office](../topics/056-the-gpu-a-factory-floor-not-an-office.html)
- [112 — Attention with einsum: Attention with einsum, Attention score computation, Building attention blocks](../topics/112-attention-with-einsum.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
- [12 MLOps](../parts/12-mlops.html)
