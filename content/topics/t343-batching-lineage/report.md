# Batching lineage

*How LLM serving moved from "one batch, run it to the end" to "a conveyor belt that refills every step", and what each upgrade actually fixed.*

## Idea

An LLM generates one token at a time, and every token needs a full pass over the model weights. In decode that pass is tiny in math but huge in memory traffic: the GPU reads all the weights to do a handful of operations. Batching fixes that by reading the weights once and using them for many requests. The whole lineage is about one question: **how do you keep the batch full when requests arrive, finish and change phase at different times?**

Each stage of the lineage removes one kind of waste:

| Stage | Unit of scheduling | What it wastes |
|---|---|---|
| no batching | one request | the whole GPU in decode |
| static batching | one request group | padding and slots held by finished requests |
| dynamic batching | one request group | the same, just with better admission |
| continuous batching | one iteration | little; now memory is the limit |
| paged KV cache | one iteration | KV fragmentation, so more requests fit |
| chunked prefill | one iteration, token budget | phase interference between prompt and decode |
| disaggregation | one phase, on its own pool | cross-phase interference, at the cost of KV transfer |

## The constraint: one weight read per token

For a 7B model in fp16, the weights are about 14 GB. On an A100 (about 2 TB/s of memory bandwidth) one decode step takes roughly 14 GB / 2 TB/s ≈ 7 ms just to read them, no matter whether the batch holds 1 request or 32. With one request that is 7 ms for one useful token. With 32 requests it is still about 7 ms for 32 tokens. That is the entire case for batching: it amortizes the weight read.

Two limits stop the batch from growing forever:

1. **Compute**: prefill and large batches become math-bound, not memory-bound.
2. **KV cache memory**: every running request holds keys and values for every token it has seen. On a 7B model that is about 0.5 MB per token, so a 4k-token conversation is about 2 GB (see topic 342).

A serving scheduler is, in the end, a packing problem under those two limits.

## Stage 0: no batching

Run one request at a time. Latency is as good as it gets for that request, but the GPU is idle most of every decode step because one token cannot fill it. This is the baseline every later stage beats.

## Stage 1: static batching

Take N requests, pad each to the longest sequence in the group, run the group through the model until **every** request in it finishes.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Static batching: three slots over five steps. A finishes after two steps but its slot stays idle, C finishes after three steps and its slot stays idle, all while B runs to step five. New requests D and E cannot enter until the whole batch ends.">
<text class="h" x="20" y="22">static batching: the batch is a contract</text>
<text class="s m" x="110" y="42" text-anchor="middle">step 1</text>
<text class="s m" x="172" y="42" text-anchor="middle">2</text>
<text class="s m" x="234" y="42" text-anchor="middle">3</text>
<text class="s m" x="296" y="42" text-anchor="middle">4</text>
<text class="s m" x="358" y="42" text-anchor="middle">5</text>
<text class="s m" x="20" y="66">slot 1</text>
<rect class="bxa" x="110" y="50" width="60" height="22" rx="3"/><text class="s" x="140" y="66" text-anchor="middle">A1</text>
<rect class="bxa" x="172" y="50" width="60" height="22" rx="3"/><text class="s" x="202" y="66" text-anchor="middle">A2</text>
<rect class="bxw dash" x="234" y="50" width="184" height="22" rx="3"/><text class="s wa" x="244" y="66">idle, padded</text>
<text class="s m" x="20" y="92">slot 2</text>
<rect class="bxa" x="110" y="76" width="60" height="22" rx="3"/><text class="s" x="140" y="92" text-anchor="middle">B1</text>
<rect class="bxa" x="172" y="76" width="60" height="22" rx="3"/><text class="s" x="202" y="92" text-anchor="middle">B2</text>
<rect class="bxa" x="234" y="76" width="60" height="22" rx="3"/><text class="s" x="264" y="92" text-anchor="middle">B3</text>
<rect class="bxa" x="296" y="76" width="60" height="22" rx="3"/><text class="s" x="326" y="92" text-anchor="middle">B4</text>
<rect class="bxa" x="358" y="76" width="60" height="22" rx="3"/><text class="s" x="388" y="92" text-anchor="middle">B5</text>
<text class="s m" x="20" y="118">slot 3</text>
<rect class="bxa" x="110" y="102" width="60" height="22" rx="3"/><text class="s" x="140" y="118" text-anchor="middle">C1</text>
<rect class="bxa" x="172" y="102" width="60" height="22" rx="3"/><text class="s" x="202" y="118" text-anchor="middle">C2</text>
<rect class="bxa" x="234" y="102" width="60" height="22" rx="3"/><text class="s" x="264" y="118" text-anchor="middle">C3</text>
<rect class="bxw dash" x="296" y="102" width="122" height="22" rx="3"/><text class="s wa" x="357" y="118" text-anchor="middle">idle</text>
<text class="s wa" x="110" y="148">D and E wait outside until B ends</text>
<text class="s m" x="20" y="178">cost of the contract:</text>
<text class="s" x="20" y="198">padding tokens compute nothing</text>
<text class="s" x="20" y="216">short requests hold their seat</text>
<text class="s" x="20" y="234">new requests cannot enter</text>
<text class="s" x="20" y="252">KV is reserved for the worst case</text>
<text class="s ok" x="20" y="280">the larger the length variance, the worse it gets</text>
</svg>
<figcaption>Three requests start together and the batch ends only when the longest one (B) does: two slots sit idle for two or three steps.</figcaption>
</figure>

The waste has four forms:

- **Padding**: every request is padded to the longest sequence in the group, and those tokens cost compute while producing nothing.
- **Head-of-line blocking**: a 50-token request waits inside the batch while a 2,000-token request finishes.
- **Locked admission**: a newly arrived request cannot join until the group ends.
- **KV over-reservation**: memory is reserved for each request's maximum possible length, not its current length.

The larger the variance in input and output lengths, the worse static batching gets. Chat traffic has enormous variance, which is why this stage did not survive contact with real workloads.

## Stage 2: dynamic batching

The classic serving trick (NVIDIA Triton calls it the **dynamic batcher**): let the server queue requests for a short window, then form a batch from whatever is available, up to a maximum size. A `max_queue_delay_microseconds` knob trades a little latency for a fuller batch. Preferred batch sizes let the server wait for shapes that its kernels like.

For a stateless model this is a real win. For an LLM it is only a better admission policy: once the batch is formed, it still runs to completion. The granularity is still the request group.

Terminology warning: the Anyscale post that popularized "continuous batching" also calls it "dynamic batching". Triton uses "dynamic batching" for the request-level batcher above. In this note, "dynamic batching" means request-level; "continuous" means iteration-level.

## Stage 3: continuous batching (iteration-level scheduling)

Orca (OSDI '22) made the key change: **schedule at the granularity of the iteration, not the request**. The scheduler picks a set of requests for one forward pass, runs exactly one iteration, receives the results, and decides again. A request that emits its end-of-sequence token leaves immediately; a newly arrived request can join at the very next iteration.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Continuous batching: the same three slots over five steps, but when A finishes after two steps D takes its slot, and when C finishes after three steps E takes its slot. There is no idle slot and no padding.">
<text class="h" x="20" y="22">continuous batching: refill every step</text>
<text class="s m" x="110" y="42" text-anchor="middle">step 1</text>
<text class="s m" x="172" y="42" text-anchor="middle">2</text>
<text class="s m" x="234" y="42" text-anchor="middle">3</text>
<text class="s m" x="296" y="42" text-anchor="middle">4</text>
<text class="s m" x="358" y="42" text-anchor="middle">5</text>
<text class="s m" x="20" y="66">slot 1</text>
<rect class="bxa" x="110" y="50" width="60" height="22" rx="3"/><text class="s" x="140" y="66" text-anchor="middle">A1</text>
<rect class="bxa" x="172" y="50" width="60" height="22" rx="3"/><text class="s" x="202" y="66" text-anchor="middle">A2</text>
<rect class="bxo" x="234" y="50" width="60" height="22" rx="3"/><text class="s" x="264" y="66" text-anchor="middle">D pre</text>
<rect class="bxo" x="296" y="50" width="60" height="22" rx="3"/><text class="s" x="326" y="66" text-anchor="middle">D1</text>
<rect class="bxo" x="358" y="50" width="60" height="22" rx="3"/><text class="s" x="388" y="66" text-anchor="middle">D2</text>
<text class="s m" x="20" y="92">slot 2</text>
<rect class="bxa" x="110" y="76" width="60" height="22" rx="3"/><text class="s" x="140" y="92" text-anchor="middle">B1</text>
<rect class="bxa" x="172" y="76" width="60" height="22" rx="3"/><text class="s" x="202" y="92" text-anchor="middle">B2</text>
<rect class="bxa" x="234" y="76" width="60" height="22" rx="3"/><text class="s" x="264" y="92" text-anchor="middle">B3</text>
<rect class="bxa" x="296" y="76" width="60" height="22" rx="3"/><text class="s" x="326" y="92" text-anchor="middle">B4</text>
<rect class="bxa" x="358" y="76" width="60" height="22" rx="3"/><text class="s" x="388" y="92" text-anchor="middle">B5</text>
<text class="s m" x="20" y="118">slot 3</text>
<rect class="bxa" x="110" y="102" width="60" height="22" rx="3"/><text class="s" x="140" y="118" text-anchor="middle">C1</text>
<rect class="bxa" x="172" y="102" width="60" height="22" rx="3"/><text class="s" x="202" y="118" text-anchor="middle">C2</text>
<rect class="bxa" x="234" y="102" width="60" height="22" rx="3"/><text class="s" x="264" y="118" text-anchor="middle">C3</text>
<rect class="bxo" x="296" y="102" width="60" height="22" rx="3"/><text class="s" x="326" y="118" text-anchor="middle">E pre</text>
<rect class="bxo" x="358" y="102" width="60" height="22" rx="3"/><text class="s" x="388" y="118" text-anchor="middle">E1</text>
<text class="s ok" x="110" y="148">a freed slot is refilled at the very next step</text>
<text class="s m" x="20" y="178">what changed:</text>
<text class="s" x="20" y="198">the scheduler sees every iteration</text>
<text class="s" x="20" y="216">finished requests leave immediately</text>
<text class="s" x="20" y="234">new requests join immediately</text>
<text class="s" x="20" y="252">no cross-request padding</text>
<text class="s ok" x="20" y="280">Orca: 36.9x throughput at the same latency, GPT-3 175B</text>
</svg>
<figcaption>The batch is a stream, not a contract: D replaces A after two steps and E replaces C after three, so no seat is wasted.</figcaption>
</figure>

Orca also had to answer a systems question: how do you batch requests that are in different phases and have different shapes? Its answer was **selective batching**:

- Non-attention operations (linear layers, LayerNorm, GeLU, ...) do not care which request a token belongs to. Flatten the tokens of all requests into one `[total_tokens, H]` tensor and run them together.
- Attention does care: tokens from different requests must never attend to each other. Split the packed tensor per request, run attention per request (against that request's KV cache), then merge the results back.

That is why Orca could mix a 2-token prompt with a 3-token prompt and a decode in one iteration even though their tensor shapes differ. Its scheduler also does memory admission control: when a request is first admitted, reserve KV slots for its maximum token count; if the slots do not fit, do not admit it.

Orca reported **36.9x throughput at the same latency** as NVIDIA FasterTransformer on GPT-3 175B. That number is the headline of the "continuous batching" era, though Orca itself called the idea *iteration-level scheduling*, not continuous batching.

## Stage 4: paged memory makes the batch affordable

Continuous batching creates a memory-management problem. Requests join and leave every step, each holding a KV cache of unknown final size. If you give each request one contiguous buffer sized for its maximum length, you are back to over-reservation and fragmentation: the vLLM authors measured **60-80% of KV memory wasted** in existing systems.

PagedAttention (vLLM, SOSP '23) borrows virtual memory: KV cache lives in fixed-size blocks, and each request has a block table mapping logical positions to physical blocks. Blocks are allocated on demand and freed the moment a request finishes. Waste is only the last partly-filled block, **under 4%** in practice. Prefixes can be shared copy-on-write across requests.

This is a batching optimization even though it looks like a memory optimization: less waste means more concurrent sequences, which means a bigger batch and higher throughput. vLLM reported **2-4x throughput at the same latency** against FasterTransformer and Orca. The full KV-cache story is topic 342; here the point is that batching and KV memory are one system.

## Stage 5: chunked prefill and mixed batches

Once the batch is continuous, a new long prompt is a problem. Prefill of a 4,000-token prompt is one big compute-heavy iteration; every decode in the batch waits behind it. That shows up as a spike in TPOT (time per output token) for everyone else, and a long TTFT for the prompt.

There are three ways out:

1. **Delay the prefill** until the decode batch has room. Great for TPOT, bad for TTFT.
2. **Give the prefill its own step** and accept the stall. Great for TTFT, bad for TPOT.
3. **Split the prefill into chunks** and mix one chunk with the decodes in the same iteration. This is chunked prefill.

Sarathi (2023) called the third option *chunked prefills* plus *decode-maximal batching*: one prefill chunk saturates compute while decode requests piggyback on the remaining work. DeepSpeed-FastGen called its version **Dynamic SplitFuse**: split long prompts across iterations, and compose short prompts to fill a fixed token budget. TensorRT-LLM calls it **chunked context**, and vLLM calls it **chunked prefill** (on by default in V1).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Before chunking, one long prefill fills the first step and decodes wait, so their latency spikes. With chunked prefill, every step has two prompt tokens plus three decode tokens, so decode latency stays steady while the prompt still progresses.">
<text class="h" x="20" y="22">without chunking: prompt blocks decode</text>
<text class="s m" x="20" y="48">step</text>
<text class="s m" x="92" y="48" text-anchor="middle">1</text>
<text class="s m" x="164" y="48" text-anchor="middle">2</text>
<text class="s m" x="236" y="48" text-anchor="middle">3</text>
<text class="s m" x="308" y="48" text-anchor="middle">4</text>
<text class="s m" x="380" y="48" text-anchor="middle">5</text>
<rect class="bxa" x="72" y="58" width="60" height="90"/><text class="s" x="102" y="108" text-anchor="middle">prefill</text>
<rect class="bxo" x="144" y="118" width="60" height="30"/><text class="s" x="174" y="138" text-anchor="middle">decode</text>
<rect class="bxo" x="216" y="118" width="60" height="30"/><text class="s" x="246" y="138" text-anchor="middle">decode</text>
<rect class="bxo" x="288" y="118" width="60" height="30"/><text class="s" x="318" y="138" text-anchor="middle">decode</text>
<rect class="bxo" x="360" y="118" width="60" height="30"/><text class="s" x="390" y="138" text-anchor="middle">decode</text>
<text class="s wa" x="144" y="98">other requests wait</text>
<text class="h" x="20" y="186">with chunking: every step mixes</text>
<text class="s m" x="20" y="212">step</text>
<text class="s m" x="92" y="212" text-anchor="middle">1</text>
<text class="s m" x="164" y="212" text-anchor="middle">2</text>
<text class="s m" x="236" y="212" text-anchor="middle">3</text>
<text class="s m" x="308" y="212" text-anchor="middle">4</text>
<text class="s m" x="380" y="212" text-anchor="middle">5</text>
<rect class="bxa" x="72" y="222" width="60" height="28"/><text class="s" x="102" y="241" text-anchor="middle">P1</text>
<rect class="bxa" x="144" y="222" width="60" height="28"/><text class="s" x="174" y="241" text-anchor="middle">P2</text>
<rect class="bxa" x="216" y="222" width="60" height="28"/><text class="s" x="246" y="241" text-anchor="middle">P3</text>
<rect class="bxa" x="288" y="222" width="60" height="28"/><text class="s" x="318" y="241" text-anchor="middle">P4</text>
<rect class="bxa" x="360" y="222" width="60" height="28"/><text class="s" x="390" y="241" text-anchor="middle">P5</text>
<rect class="bxo" x="72" y="252" width="60" height="18"/><rect class="bxo" x="144" y="252" width="60" height="18"/><rect class="bxo" x="216" y="252" width="60" height="18"/><rect class="bxo" x="288" y="252" width="60" height="18"/><rect class="bxo" x="360" y="252" width="60" height="18"/>
<text class="s" x="102" y="265" text-anchor="middle">D</text><text class="s" x="174" y="265" text-anchor="middle">D</text><text class="s" x="246" y="265" text-anchor="middle">D</text><text class="s" x="318" y="265" text-anchor="middle">D</text><text class="s" x="390" y="265" text-anchor="middle">D</text>
</svg>
<figcaption>Chunking turns one long prefill into a steady trickle: the prompt still finishes, but decodes are never starved for a whole iteration.</figcaption>
</figure>

Sarathi-Serve (OSDI '24) formalized this as **stall-free scheduling** and made the batches uniform in size, which also reduces pipeline-parallel bubbles. Its reported results under tail-latency constraints, versus vLLM: **2.6x serving capacity** for Mistral-7B on one A100, **up to 3.7x** for Yi-34B on two A100s, and **up to 5.6x** end-to-end with pipeline parallelism on Falcon-180B.

The scheduler-level currency is the **token budget**. One iteration may run `max_num_batched_tokens` tokens total; decodes take one token each, and whatever is left goes to a prefill chunk.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="One scheduler step with a 12-token budget: three decode requests take one token each and a nine-token chunk of a long prompt fills the rest. Request slots are four; the token budget, not the request count, is the real limit.">
<text class="h" x="20" y="22">one step: 12 tokens of budget</text>
<text class="s m" x="20" y="52">decode A</text><rect class="bxo" x="120" y="38" width="28" height="20"/><text class="s" x="134" y="53" text-anchor="middle">1</text>
<text class="s m" x="20" y="80">decode B</text><rect class="bxo" x="120" y="66" width="28" height="20"/><text class="s" x="134" y="81" text-anchor="middle">1</text>
<text class="s m" x="20" y="108">decode C</text><rect class="bxo" x="120" y="94" width="28" height="20"/><text class="s" x="134" y="109" text-anchor="middle">1</text>
<text class="s m" x="20" y="136">prefill D</text><rect class="bxa" x="120" y="122" width="252" height="20"/><text class="s" x="246" y="137" text-anchor="middle">chunk of 9 (continues next step)</text>
<text class="s ok" x="120" y="166">3 x 1 + 9 = 12 tokens, 4 request slots</text>
<text class="s m" x="20" y="190">max_num_batched_tokens = 12, max_num_seqs = 4</text>
</svg>
<figcaption>The token budget, not the request count, is the real limit: one prompt chunk can outweigh dozens of decodes.</figcaption>
</figure>

## Stage 6: disaggregation

Prefill and decode want opposite machines. Prefill is compute-bound and bursts; decode is memory-bound and runs forever at low compute. Keeping them in one batch means they compete for the same compute and the same KV memory, and the scheduler has to choose whose latency to protect.

Disaggregation splits them onto separate pools: a prefill worker computes the prompt's KV, transfers it to a decode worker, and the decode worker runs the long-lived batch. DistServe (OSDI '24) co-optimizes the parallelism and resource allocation for each phase given TTFT and TPOT targets; it reported **7.4x more requests served** or **12.6x tighter SLO** than state-of-the-art systems. Splitwise used different hardware for the two phases and reported **1.4x throughput at 20% lower cost**, or **2.35x throughput** at the same cost and power. Mooncake built a KV-cache-centric scheduler with disaggregated cache storage and reported handling **75% more requests** for Kimi in production, and up to **525% more throughput** in simulated long-context scenarios.

The cost is a KV transfer over the network and a more complex deployment. The gain is that each pool can be batched for one goal instead of two.

## Stage 7: the modern token-budget scheduler

Current engines (vLLM V1, TensorRT-LLM, SGLang) mostly converged on the same shape:

- A **running set** of requests, each with a count of computed tokens and a count of tokens it wants computed (prompt + generated + speculative drafts).
- Each step, give tokens to requests until they catch up, subject to a **token budget** and a **request-slot cap**.
- If KV memory runs out, **preempt** a request (vLLM V1 defaults to recompute; older engines could swap to CPU) and retry it later.
- Order by FCFS or priority; chunk long prefills; reuse cached prefixes.

In vLLM V1 there is no prefill phase and no decode phase in the scheduler at all: a request is just a gap between `num_computed_tokens` and `num_tokens_with_spec`. A 5,000-token prompt, a decode, a prefix-cache hit and a speculative draft are all the same rule with different gaps. TensorRT-LLM expresses the same limits as `max_batch_size` (requests) and `max_num_tokens` (tokens). Orca expressed them as `max_bs` and reserved KV slots.

That convergence is the real end of the lineage: batch size stopped being "how many requests" and became "how many tokens can this step afford".

## The lineage at a glance

| Year | System | New unit of scheduling | Problem it fixed |
|---|---|---|---|
| 2019-20 | Triton-style servers | request group (dynamic batching) | GPU idle between requests |
| 2022 | Orca (OSDI '22) | iteration | padding, head-of-line blocking, locked batches |
| 2023 | vLLM / PagedAttention (SOSP '23) | iteration + KV blocks | KV fragmentation capping batch size |
| 2023 | Sarathi, DeepSpeed-FastGen | token budget | prefill stalls hurting decode latency |
| 2024 | Sarathi-Serve (OSDI '24) | stall-free token budget | throughput-latency tradeoff, pipeline bubbles |
| 2024 | DistServe, Splitwise, Mooncake | phase-specific pools | prefill/decode interference |
| 2025 | vLLM V1 and friends | unified token budget | one scheduler for prefill, decode, prefix, spec |

## Terminology: one idea, many names

| Behavior | Names you will see |
|---|---|
| whole request group runs to the end | static batching, request-level batching, naive batching |
| batch formed at arrival time | dynamic batching (Triton) |
| reschedule every iteration | continuous batching, iteration-level scheduling, in-flight batching (TensorRT-LLM), iterative sequences (Triton) |
| split a prompt across steps | chunked prefill, chunked context (TensorRT-LLM), Dynamic SplitFuse (DeepSpeed-FastGen), piggybacking (Sarathi) |
| separate the two phases | disaggregated prefill/decode, phase splitting (Splitwise), PD disaggregation |

## Common confusions

- **"Continuous batching" is not "dynamic batching."** The first reschedules every iteration; the second only forms a batch at arrival time. Some blog posts use them interchangeably, which is why the distinction needs saying.
- **Bigger batch is not always better.** It raises throughput but also raises per-token latency once the GPU saturates. Continuous batching improves both at moderate load; at saturation the latency curve turns up.
- **Speedup numbers are not comparable across papers.** Each one has a different baseline (FasterTransformer, vLLM, HuggingFace), model, hardware and latency target. Treat them as evidence of direction, not as a ranking.
- **PagedAttention is not a batching algorithm.** It is memory management that lets batching go further. The two are complementary.
- **Chunked prefill and disaggregation solve the same interference in opposite ways**: one mixes the phases carefully in one batch, the other separates them onto different machines.

## Sources

- Orca, OSDI '22: <https://www.usenix.org/conference/osdi22/presentation/yu> (paper: <https://www.usenix.org/system/files/osdi22-yu.pdf>)
- vLLM / PagedAttention, SOSP '23: <https://arxiv.org/abs/2309.06180>; blog: <https://blog.vllm.ai/2023/06/20/vllm.html>
- Anyscale, "How continuous batching enables 23x throughput": <https://www.anyscale.com/blog/continuous-batching-llm-inference>
- SARATHI: <https://arxiv.org/abs/2308.16369>
- Sarathi-Serve, OSDI '24: <https://arxiv.org/abs/2403.02310>; <https://www.usenix.org/conference/osdi24/presentation/agrawal>
- DistServe, OSDI '24: <https://arxiv.org/abs/2401.09670>
- Splitwise: <https://arxiv.org/abs/2311.18677>
- Mooncake: <https://arxiv.org/abs/2407.00079>
- SGLang / RadixAttention: <https://arxiv.org/abs/2312.07104>
- DeepSpeed-FastGen / Dynamic SplitFuse: <https://github.com/microsoft/DeepSpeed/tree/master/blogs/deepspeed-fastgen>
- NVIDIA Triton batchers (dynamic, sequence, iterative sequences): <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html>
- TensorRT-LLM, Paged Attention, IFB and scheduling: <https://nvidia.github.io/TensorRT-LLM/features/paged-attention-ifb-scheduler.html>
- vLLM optimization docs (chunked prefill, `max_num_batched_tokens`): <https://docs.vllm.ai/en/latest/configuration/optimization.html>
- vLLM speculative decoding docs: <https://docs.vllm.ai/en/latest/features/speculative_decoding.html>
- This repo's vLLM deep dive, scheduler section: `content/deepdives/vllm/03-scheduler.md`
