# 341 — Why LLM inference is different

**Part:** 09 Large Language Models > Inference & Serving
**Status:** done
**Started:** 2026-12-20
**Method:** Read the section's long read → fetch primary sources (NVIDIA, Databricks, vLLM, OSDI/arXiv papers, the DeepMind scaling book) → notes → report

**In one line:** training turns data into weights once; inference runs those weights once per token, for every token of every request, and that loop turns serving into a memory-bandwidth and memory-capacity problem instead of a FLOPs problem.

## Serving is the product

A trained model is a file. Serving is the system that turns that file into answers: it admits requests, schedules them onto the GPU, runs the model, and streams tokens back. For a company, this is where the money and the latency live. Anyscale's serving notes put it plainly: serving dominates the compute cost of LLMs (https://www.anyscale.com/blog/continuous-batching-llm-inference).

What makes generative serving different from classical model serving is the unit of work. An image classifier gets one request, does one forward pass, returns one label. An LLM gets one request, does one **prefill** pass, then a long chain of **decode** passes, one per output token. The thing being scheduled is no longer a request; it is a token step. Every property of LLM serving follows from that shift.

## The restaurant that serves one dish at a time

A normal restaurant can cook a whole dish and hand it over. This one serves a tasting menu: the diner must finish course k before the cook can start course k+1. The cook looks at everything served so far, decides the next course, plates it, sends it out, and starts again. A 500-course meal is 500 trips from stove to table, no matter how fast the stove is.

That is autoregressive generation: each token is conditioned on all earlier tokens, so the sequence cannot be parallelized along its length. The analogy maps cleanly onto the hardware:

| Restaurant | Serving system |
|---|---|
| cook | GPU compute |
| pantry | GPU memory (HBM) |
| seats | batch slots |
| order notes for each table | KV cache |
| maître d' | scheduler |
| diners | requests |

The cook is fast. The walk to the pantry is not. That is the whole topic.

## Serving fundamentals

Six numbers describe almost every LLM deployment:

- **TTFT, time to first token.** From request sent to first streamed token. Prefill sets it, plus queueing.
- **TPOT, time per output token** (also called inter-token latency, ITL). The gap between consecutive tokens. Decode sets it.
- **End-to-end latency.** `TTFT + TPOT × number of tokens` (Databricks: https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices). For a 500-token answer, cutting TPOT by 10 ms saves 5 s; cutting TTFT by 10 ms saves 10 ms.
- **Throughput.** Tokens per second, or requests per second, across all users.
- **Goodput.** Requests per second that actually meet their latency SLOs (DistServe: https://arxiv.org/abs/2401.09670). A system can have high throughput and low goodput if it meets the SLO only for the easy requests.
- **MBU, model bandwidth utilization.** Achieved memory bandwidth divided by peak: `(weights + KV cache) / TPOT / peak bandwidth` (Databricks). In the memory-bound decode regime it is the efficiency number that matters.

Two more pieces of vocabulary matter. An **SLO** is the target, for example TTFT under 500 ms and TPOT under 50 ms (about 20 tokens per second, roughly comfortable reading speed). And **Little's law** ties the whole system together: `concurrency = arrival rate × latency`. If a request takes 20 s and traffic is 5 requests/s, 100 requests must be in flight, and their KV caches must fit in memory at once.

Monitoring should report p50/p95/p99, not averages. A fleet can look healthy on average and still be miserable for the slowest 5% of users.

## Why autoregressive generation changes everything

Each decode step is a full forward pass through every weight in the model. For a 7B model in fp16 that is 14 GB of weights read from HBM, per token. The math done on that read is tiny: about two floating-point operations per parameter, so

```
arithmetic intensity ≈ 2 FLOP / 2 bytes = 1 FLOP per byte
```

at batch size 1. Arithmetic intensity (AI) is FLOPs divided by bytes moved. A GPU is balanced at the **ridge point**, `peak FLOP/s ÷ peak bytes/s`:

| GPU | fp16 tensor FLOPs | HBM bandwidth | ridge (FLOP/byte) |
|---|---:|---:|---:|
| A100 80GB SXM | 312 TFLOPS | 2.04 TB/s | ≈ 153 |
| H100 SXM | 989 TFLOPS | 3.35 TB/s | ≈ 295 |
| H200 | 989 TFLOPS | 4.8 TB/s | ≈ 206 |

Sources: NVIDIA A100, H100 and H200 data sheets (https://www.nvidia.com/en-us/data-center/a100/, https://www.nvidia.com/en-us/data-center/h100/, https://www.nvidia.com/en-us/data-center/h200/). The ridge arithmetic is the classic roofline argument, well laid out in the DeepMind scaling book (https://jax-ml.github.io/scaling-book/roofline/).

At AI = 1 on an A100 the model uses about 1/153 of peak FLOPs, under 1%. The GPU is not slow; it is starved. The time for one decode step is the bytes divided by bandwidth, not the FLOPs divided by peak:

```
14 GB / 2.04 TB/s ≈ 6.9 ms per step
```

That is why the same 7B model that trains at high GPU utilization serves one user at about 145 tokens/s. Batching is the only lever that raises AI without changing the model: B requests share one weight read, so AI ≈ B. At batch 32 the same step still takes about 7 ms but produces 32 tokens, roughly 4,600 tokens/s. The ceiling is the compute-bound rate, `312 TFLOPS / 14 GFLOP per token ≈ 22,000 tokens/s` on an A100.

Training looks nothing like this. Training processes many samples in one big matrix multiply, has a backward pass that doubles the math, and keeps gradients and optimizer state in memory. Inference at batch 1 is a matrix-vector product with a growing cache attached. Same weights, very different machine.

## Bedrock: prefill and decode

"Bedrock" here means the foundation, not AWS Bedrock. Two phases sit under everything else in serving.

**Prefill** processes the whole prompt at once. Every prompt token goes through the layers in parallel, so the weight matrix is reused T times and AI ≈ T. For a 1,000-token prompt on an A100 (ridge 153) this is firmly compute-bound. Prefill also writes the K and V vectors for every prompt token into the KV cache. It produces the first output token and sets TTFT. Attention inside prefill is the expensive part at long context, because dense attention is quadratic in T; FlashAttention keeps it exact while reducing HBM traffic between on-chip SRAM and HBM (https://arxiv.org/abs/2205.14135).

**Decode** generates one token per request per step. The batch is B sequences, each with one new query, so the weights are read once and used B times: AI ≈ B. At small B this is deeply memory-bound. Decode sets TPOT, and it must read both the weights and the entire KV cache of every sequence in the batch.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Timeline of one request: prompt then prefill, first token at the TTFT mark, then a chain of decode tokens each separated by TPOT.">
<defs><marker id="r341a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One request on a time axis</text>
<rect class="bx" x="20" y="40" width="100" height="30" rx="4"/><text class="s" x="70" y="59" text-anchor="middle">prompt</text>
<rect class="bxa" x="120" y="40" width="80" height="30" rx="4"/><text class="s" x="160" y="59" text-anchor="middle">prefill</text>
<rect class="bxo" x="200" y="40" width="28" height="30" rx="3"/><text class="s" x="214" y="59" text-anchor="middle">1</text>
<rect class="bxo" x="232" y="40" width="28" height="30" rx="3"/><text class="s" x="246" y="59" text-anchor="middle">2</text>
<rect class="bxo" x="264" y="40" width="28" height="30" rx="3"/><text class="s" x="278" y="59" text-anchor="middle">3</text>
<rect class="bxo" x="296" y="40" width="28" height="30" rx="3"/><text class="s" x="310" y="59" text-anchor="middle">4</text>
<rect class="bxo" x="328" y="40" width="28" height="30" rx="3"/><text class="s" x="342" y="59" text-anchor="middle">5</text>
<rect class="bxo" x="360" y="40" width="28" height="30" rx="3"/><text class="s" x="374" y="59" text-anchor="middle">6</text>
<rect class="bxo" x="392" y="40" width="28" height="30" rx="3"/><text class="s" x="406" y="59" text-anchor="middle">7</text>
<rect class="bxo" x="424" y="40" width="28" height="30" rx="3"/><text class="s" x="438" y="59" text-anchor="middle">8</text>
<path class="gr dash" d="M200,28 V96"/>
<text class="s ac" x="204" y="88">first token</text>
<path class="ln" d="M20,110 H200" marker-start="url(#r341a)" marker-end="url(#r341a)"/>
<text class="s ac" x="110" y="104" text-anchor="middle">TTFT</text>
<path class="ln" d="M200,132 H452" marker-start="url(#r341a)" marker-end="url(#r341a)"/>
<text class="s ok" x="326" y="126" text-anchor="middle">decode: (N − 1) gaps of TPOT</text>
<text class="s" x="20" y="176">end-to-end = TTFT + (N − 1) × TPOT</text>
<text class="s m" x="20" y="198">prefill is one big parallel pass; decode is N serial ones</text>
</svg>
<figcaption>Prefill sets the first-token wait; every later token pays one decode step.</figcaption>
</figure>

The two phases have opposite bottlenecks, and that is the root of most serving complexity. A prefill iteration is long and compute-heavy; a decode iteration is short and memory-heavy. Run them in the same batch and the prefill delays every decode in flight, which users feel as a TPOT spike. Sarathi's abstract states the split directly: prefill saturates compute at small batch, decode has low compute utilization because it generates one token per request (https://arxiv.org/abs/2308.16369).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Roofline for an A100. The sloped memory-bound part is limited by bandwidth, the flat part by compute. Decode at small batch sits at the bottom left; a 1000-token prefill sits on the flat roof.">
<text class="h" x="20" y="22">Roofline: prefill on the roof, decode far left</text>
<text class="s m" x="20" y="40">log scale on x; dots sit just below the limit</text>
<path class="ln" d="M70,250 H450"/>
<path class="ln" d="M70,250 V70"/>
<path class="la" d="M70,250 L201,110 H450"/>
<path class="gr dash" d="M201,110 V250"/>
<text class="s m" x="70" y="266" text-anchor="middle">1</text>
<text class="s m" x="130" y="266" text-anchor="middle">10</text>
<text class="s m" x="190" y="266" text-anchor="middle">100</text>
<text class="s m" x="250" y="266" text-anchor="middle">1000</text>
<text class="s m" x="260" y="286" text-anchor="middle">arithmetic intensity (FLOP/byte)</text>
<text class="s m" x="70" y="62" text-anchor="middle">FLOP/s</text>
<text class="s m" x="205" y="104">ridge ≈ 153</text>
<text class="s m" x="100" y="236">memory-bound</text>
<text class="s m" x="330" y="134">compute-bound</text>
<circle class="fa" cx="76" cy="240" r="4"/>
<circle class="fa" cx="124" cy="204" r="4"/>
<text class="s ac" x="132" y="222">decode, batch 1..8</text>
<circle class="fo" cx="250" cy="116" r="4"/>
<text class="s ok" x="250" y="134" text-anchor="middle">prefill, T = 1000</text>
</svg>
<figcaption>Decode starts near AI = 1 and only batching moves it right; a long prompt already sits on the flat compute roof.</figcaption>
</figure>

## The KV cache is the second wall

Without a cache, producing token 247 would rerun the model on all 247 previous tokens. Keys and values for those tokens do not change, so every layer stores them instead: the **KV cache**. The next token computes only its own Q, K and V, then reads the cached K and V.

The size is easy to derive:

```
KV bytes per token = layers × KV heads × head_dim × 2 (K and V) × bytes per element
```

For Llama-2-7B in fp16 (32 layers, 32 heads, head dim 128):

```
32 × 32 × 128 × 2 × 2 = 524,288 bytes = 512 KiB per token
```

That is 2.1 GB for a 4k-token conversation, 17.2 GB at 32k, 34.4 GB at 64k. At 64k the cache is already bigger than the 14 GB of weights. Grouped-query attention (GQA) is the standard fix: Llama-2-70B has 64 query heads but only 8 KV heads, an 8x smaller cache. The 70B paper's GQA variant is exactly this trade (https://arxiv.org/abs/2305.13245).

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="On an 80 GB A100, eight users at 4k tokens need about 41 GB including weights and workspace. Eight users at 32k tokens need 151 GB, mostly KV cache, far past the card's 80 GB.">
<text class="h" x="20" y="22">An 80 GB A100, filled</text>
<path class="gr dash" d="M260,40 V192"/>
<text class="s m" x="260" y="34" text-anchor="middle">80 GB card</text>
<text class="s m" x="92" y="72" text-anchor="end">8 × 4k</text>
<rect class="bx" x="100" y="52" width="28" height="28"/><text class="s" x="114" y="71" text-anchor="middle">W</text>
<rect class="bxa" x="128" y="52" width="34" height="28"/><text class="s" x="145" y="71" text-anchor="middle">KV</text>
<rect class="fm" x="162" y="52" width="20" height="28"/>
<text class="s" x="190" y="71">≈ 41 GB</text>
<text class="s m" x="92" y="140" text-anchor="end">8 × 32k</text>
<rect class="bx" x="100" y="120" width="28" height="28"/><text class="s" x="114" y="139" text-anchor="middle">W</text>
<rect class="bxa" x="128" y="120" width="274" height="28"/><text class="s" x="265" y="139" text-anchor="middle">KV cache 137 GB</text>
<text class="s wa" x="402" y="113" text-anchor="end">151 GB needed</text>
<rect class="bx" x="20" y="216" width="14" height="14"/><text class="s" x="40" y="227">weights 14 GB</text>
<rect class="bxa" x="150" y="216" width="14" height="14"/><text class="s" x="170" y="227">KV cache</text>
<rect class="fm" x="245" y="216" width="14" height="14"/><text class="s" x="265" y="227">workspace</text>
<text class="s m" x="20" y="252">Each 32k user needs 17.2 GB of KV; eight need 137 GB before weights.</text>
</svg>
<figcaption>The card runs out of KV cache long before it runs out of compute: context length times concurrency is the real capacity limit.</figcaption>
</figure>

Two consequences. First, batch size is capped by cache memory, not by compute: `80 GB − 14 GB` leaves at most about 126k cached tokens of this model, so eight 32k users do not fit. Second, cache management becomes a systems problem. vLLM's PagedAttention borrows virtual memory and paging from operating systems: fixed-size KV blocks, a per-request block table, allocation on demand. The paper reports that previous systems wasted 60–80% of KV memory to fragmentation and over-allocation, and that vLLM reaches near-zero waste and 2–4x higher throughput at the same latency (https://arxiv.org/abs/2309.06180; https://blog.vllm.ai/2023/06/20/vllm.html). Shared prefixes can even point several block tables at the same physical blocks.

## Batching is the lever, and it has a price

Static batching takes a group of requests, pads them to the longest one, and runs the group to completion. A 50-token request then waits behind a 2,000-token one, and its seat stays occupied the whole time. Orca introduced **iteration-level scheduling** (now called continuous batching): the scheduler decides at every decode step, so a finished request frees its slot immediately and a queued one enters (https://www.usenix.org/conference/osdi22/presentation/yu). Anyscale measured up to 23x throughput over naive batching while also reducing p50 latency (https://www.anyscale.com/blog/continuous-batching-llm-inference).

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Time per decode step against batch size on log scale. It stays flat at about 6.9 ms until the A100 ridge near batch 153, then rises with batch, so tokens per second stops growing at the knee.">
<text class="h" x="20" y="22">One decode step: time vs batch</text>
<path class="ln" d="M70,240 H460"/>
<path class="ln" d="M70,240 V70"/>
<path class="la" d="M70,193 H375 L448,83"/>
<text class="s m" x="70" y="258" text-anchor="middle">1</text>
<text class="s m" x="196" y="258" text-anchor="middle">8</text>
<text class="s m" x="322" y="258" text-anchor="middle">64</text>
<text class="s m" x="448" y="258" text-anchor="middle">512</text>
<text class="s m" x="250" y="278" text-anchor="middle">batch size (log scale)</text>
<text class="s m" x="62" y="196" text-anchor="end">7</text>
<text class="s m" x="62" y="148" text-anchor="end">14</text>
<text class="s m" x="62" y="100" text-anchor="end">21</text>
<text class="s m" x="70" y="62" text-anchor="middle">ms</text>
<path class="gr" d="M70,212 H375"/>
<path class="gr" d="M70,207 V217"/>
<path class="gr" d="M375,207 V217"/>
<text class="s ok" x="222" y="228" text-anchor="middle">flat: more batch, same time</text>
<text class="s wa" x="380" y="206">knee ≈ 153</text>
<text class="s wa" x="448" y="110" text-anchor="end">compute-bound</text>
</svg>
<figcaption>Until the knee, extra requests ride along for free and throughput grows linearly; after it, each extra request adds time and throughput saturates.</figcaption>
</figure>

The price is latency. Prefill and decode in one batch interfere: a long prompt's prefill iteration blocks every decode step behind it. **Chunked prefill** splits the prompt into chunks and fills the rest of each batch with decodes, so the compute-heavy chunk runs alongside memory-heavy tokens; Sarathi-Serve reports 2.6x serving capacity on Mistral-7B at the same latency (https://arxiv.org/abs/2403.02310). **Disaggregation** goes further and puts prefill and decode on different GPUs, so each phase gets its own parallelism plan and its own SLO; DistServe, Splitwise and Mooncake are the canonical systems (https://arxiv.org/abs/2401.09670, https://arxiv.org/abs/2311.18677, https://arxiv.org/abs/2407.00079). The metric they optimize is goodput, not raw throughput.

Scheduling is therefore a packing problem with three constraints: KV memory, compute, and latency SLOs. Continuous batching, chunked prefill, prefix caching (SGLang's RadixAttention: https://arxiv.org/abs/2312.07104) and speculative decoding are all answers to different corners of it. Speculative decoding attacks the serial chain itself: a small draft model proposes K tokens, the target verifies them in one parallel pass, and a rejection-sampling rule keeps the output distribution exactly the target's, for 2–3x speedups (https://arxiv.org/abs/2211.17192, https://arxiv.org/abs/2302.01318).

## What "different" means, in one list

- The unit of work is a **token step**, not a request.
- Decode is **memory-bandwidth-bound**: at batch 1 a 7B fp16 model reads 14 GB to do 14 GFLOP, AI ≈ 1 versus a ridge of 153 on an A100.
- Prefill is **compute-bound** for any non-trivial prompt: the same weights serve T tokens, AI ≈ T.
- **KV cache** turns memory capacity into the binding constraint: 512 KiB per token for Llama-2-7B, more than the weights by 64k context.
- **Batching raises AI** without changing the model, but it trades TPOT for throughput and makes scheduling the hard part.
- Two latency numbers, **TTFT and TPOT**, pull in opposite directions because they belong to the two phases.
- Cost is per **token**, not per prediction, so utilization and cache efficiency show up directly on the bill.

## Where this goes next

Topic 342 follows the KV cache and memory lineage (paged blocks, prefix sharing, quantization, eviction). 343 follows batching (static, continuous, chunked, disaggregated). 344 covers speculative decoding. 345 compares serving engines, and 346 covers production concerns: streaming, autoscaling, guardrails and cost.

## Sources

- NVIDIA, A100 / H100 / H200 data sheets: https://www.nvidia.com/en-us/data-center/a100/, https://www.nvidia.com/en-us/data-center/h100/, https://www.nvidia.com/en-us/data-center/h200/
- NVIDIA, Mastering LLM Techniques: Inference Optimization: https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/
- Databricks, LLM Inference Performance Engineering: Best Practices: https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices
- DeepMind scaling book, rooflines: https://jax-ml.github.io/scaling-book/roofline/ and inference: https://jax-ml.github.io/scaling-book/inference/
- kipply, Transformer Inference Arithmetic: https://kipp.ly/transformer-inference-arithmetic/
- Kwon et al., PagedAttention / vLLM: https://arxiv.org/abs/2309.06180; blog: https://blog.vllm.ai/2023/06/20/vllm.html
- Yu et al., Orca (OSDI'22): https://www.usenix.org/conference/osdi22/presentation/yu
- Anyscale, continuous batching: https://www.anyscale.com/blog/continuous-batching-llm-inference
- Agrawal et al., Sarathi: https://arxiv.org/abs/2308.16369; Sarathi-Serve: https://arxiv.org/abs/2403.02310
- Zhong et al., DistServe: https://arxiv.org/abs/2401.09670
- Patel et al., Splitwise: https://arxiv.org/abs/2311.18677
- Qin et al., Mooncake: https://arxiv.org/abs/2407.00079
- Dao et al., FlashAttention: https://arxiv.org/abs/2205.14135
- Zheng et al., SGLang / RadixAttention: https://arxiv.org/abs/2312.07104
- Leviathan et al., speculative decoding: https://arxiv.org/abs/2211.17192; Chen et al., speculative sampling: https://arxiv.org/abs/2302.01318
- Ainslie et al., GQA: https://arxiv.org/abs/2305.13245
