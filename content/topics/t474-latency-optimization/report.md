# 474 — Speed of Service: Latency Optimization

**Part:** 12 MLOps > Deployment & Serving

Latency is the part of quality a user feels. A model can be accurate and still fail
because the answer arrives too late: the customer who waits leaves. This note is about
finding where a request's milliseconds go, measuring the right ones, and removing the
largest term first. It follows the Deployment & Serving long read's restaurant story:
the kitchen is the serving stack, the chef is the model, and speed of service is the
whole path from the customer walking in to the plate arriving.

The single most useful idea in this note: **latency is a distribution, not a number.**
Every optimization below is judged by its effect on that distribution at a percentile,
against a stated objective, under realistic load.

## The model in one line

For one hop: `latency = queueing time + service time`. For a request that crosses
several hops (network, gateway, scheduler, model, post-processing), add the hops and
remember that the *tail* of each hop compounds. A latency optimization is any change
that moves the distribution left, cuts its tail, or lets you serve the same SLO with
fewer resources.

## What to measure: SLI, SLO, SLA, and percentiles

Google's SRE book defines the vocabulary:

- **SLI** (indicator): a carefully defined quantitative measure, e.g. the fraction of
  `Get` calls under 100 ms.
- **SLO** (objective): a target value or range for an SLI, e.g. "99% of calls under
  100 ms".
- **SLA** (agreement): an SLO with consequences (money, penalties) attached.

A useful SLO is written with its measurement conditions: "99% of `Get` RPCs complete
in < 100 ms, averaged over 1 minute, measured across backend servers." Multiple
targets can describe the shape: 90% < 1 ms, 99% < 10 ms, 99.9% < 100 ms.

Why percentiles and not the mean: the SRE book's own figure shows a service whose
typical request is ~50 ms while 5% of requests are 20x slower. The average barely
moves, the tail moves a lot. Users remember the slow request.

| Statistic | What it answers | Weakness |
|---|---|---|
| mean | total time / requests | hides the tail; one outlier is diluted |
| p50 | the typical user | says nothing about the unhappy ones |
| p95 / p99 | the bad-but-real experience | still hides 1 in 100 or 1 in 1000 |
| p99.9 | near-worst case | noisy, needs many samples |
| max | the worst sample | one sample, not a rate |

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="A latency distribution with a long right tail: most requests cluster near the median, while p95 and p99 sit far to the right, so the mean hides how bad the slow requests are.">
<text class="h" x="20" y="22">Latency is a distribution, not a number</text>
<path class="ln" d="M40,170 H450"/>
<path class="ln" d="M40,170 V40"/>
<polyline class="la" points="40,168 60,110 80,70 100,50 120,42 145,44 175,56 210,74 250,94 295,112 340,127 390,139 440,148"/>
<path class="gr dash" d="M120,44 V170"/>
<path class="gr dash" d="M295,112 V170"/>
<path class="gr dash" d="M390,139 V170"/>
<text class="s" x="120" y="186" text-anchor="middle">p50</text>
<text class="s" x="295" y="186" text-anchor="middle">p95</text>
<text class="s wa" x="390" y="186" text-anchor="middle">p99</text>
<text class="s m" x="40" y="206">fast</text>
<text class="s m" x="450" y="206" text-anchor="end">latency per request →</text>
<text class="s m" x="52" y="34">requests</text>
</svg>
<figcaption>The mean sits near p50; the users who leave are in the tail at p95 and p99.</figcaption>
</figure>


Never average percentiles. A p95 of p95s over two hours is not the p95 of the two
hours; aggregate the underlying histograms instead (Prometheus's histogram docs make
the same distinction between summaries, which pre-compute quantiles per instance and
cannot be aggregated, and histograms, which can be summed and then queried).

For a user-facing request, the most honest metric is often **client-side** latency:
the SRE book notes that server-side latency can miss browser, network, and rendering
time entirely.

### LLM-specific metrics

LLM serving has its own vocabulary because the response is generated token by token.
vLLM's metrics documentation defines the core ones:

- **TTFT** (time to first token): from request arrival to the first streamed output.
  It includes queueing, prefill, and the first decode step.
- **ITL** (inter-token latency): time between consecutive streamed chunks.
- **TPOT** (time per output token): per request,
  `(end-to-end latency − TTFT) / (output tokens − 1)`.
- **E2E** request latency.
- plus request-level histograms for prompt tokens, generation tokens, prefill time
  and decode time.

OpenAI's latency guide frames the same split: TTFT is "how long until content starts",
and for long answers you should also report visible tokens per second. It recommends
comparing p50 and p95 on representative traffic, grouped by model and task, and
recording input, cached-input and output tokens next to the timings.

Two derived ideas matter:

- **Goodput**: throughput that is actually useful, i.e. requests completed without
  errors *and* inside the latency bound. AWS's load-shedding article draws the line:
  throughput is everything sent; goodput is what the client can use. Once median
  latency crosses the client timeout, availability collapses even though the server
  is doing more work than ever.
- **Token economics**: cost and latency both scale with output tokens. Halving the
  output length halves the decode time and the bill. Sometimes the best latency fix
  is a shorter answer (`max_tokens`, stop sequences, a terser prompt).

## Where the time goes

A request to a model server crosses stages, each with its own distribution:

1. client and network in (DNS, TCP, TLS, proxy, CDN),
2. API gateway / auth / rate limit,
3. queue in front of the model server (and inside the batch scheduler),
4. preprocessing: tokenization, image decode, feature lookup,
5. model: prefill, then decode steps,
6. post-processing: detokenization, validation, business rules,
7. serialization and network back.

At 500 ms TTFT, an illustrative budget might be: network in 40 ms, queue 60 ms,
prefill 300 ms, first token 20 ms, post-processing 20 ms, network out 60 ms. The
budget's value is that it makes the dominant term obvious: prefill is 60% of the
wait, so a kernel tweak that saves 5 ms is not the first thing to do.

**Amdahl's law applies to latency budgets**: the speedup from optimizing one stage is
capped by that stage's share. Optimize the tallest bar first, and re-measure after
each change because the tallest bar moves.

Instrument stages as spans (OpenTelemetry traces with a shared trace id, metrics per
span, logs joined by the same id) so one slow request can be read end to end. The
monitoring long read in this curriculum makes the same point: metrics show *that*
latency rose, traces show *where*, logs show *why*.

## Queueing: why latency explodes near 100% utilization

Little's Law: for a stable system, `L = λW` — the average number in the system equals
the arrival rate times the average time spent. Rearranged: `W = L / λ`. It is a
conservation identity, independent of the distribution, and it is the first thing to
check when latency and throughput seem inconsistent. If 10 requests are in flight on
average and 50 requests/s complete, the average time in the system is 0.2 s.

For a single server with random arrivals (M/M/1), the mean number in system is

`E[N] = ρ / (1 − ρ)`, where `ρ = λ / μ` is utilization.

Marc Brooker's "Latency Sneaks Up On You" gives the numbers that make it visceral:
at 50% utilization `E[N] = 1`; at 99% utilization `E[N] = 99`. By 90% it is already
9. Mean response time scales the same way: `E[T] = 1 / (μ(1 − ρ))`, so at 90%
utilization a request waits 10x its service time on average, and at 99% it waits 100x.

Consequences:

- **Headroom is a latency feature, not waste.** A fleet at 40% utilization has room
  for a burst and a slow shard; a fleet at 95% has none.
- **Arrival variance matters.** Bursty traffic queues much more than smooth traffic
  at the same average rate, so the average rate alone is a bad capacity plan.
- **Throughput can fall after the knee.** Past the point where contention dominates,
  adding load decreases useful output (the AWS article explains this with the
  Universal Scalability Law: serialization and coherency costs bound scaling, and
  overloading adds context switching and wasted work).
- **Timeouts turn a latency problem into an availability problem.** When latency
  exceeds the client timeout, requests fail, and the served fraction drops even
  though the server is busier than ever.

Autoscaling targets are therefore a latency decision. Kubernetes HPA computes
`desiredReplicas = ceil(currentReplicas × currentMetricValue / desiredMetricValue)`
with a 10% tolerance by default; for ML serving the metric should usually be a
latency or queue-depth signal, not CPU, because a GPU can be "busy" while requests
queue.

## Tail latency: the p99 is the product

A tail is not a rounding error. Two effects make it dominate:

**Fan-out multiplies.** A user request that calls N backends in parallel waits for the
slowest one. If each call has a 1% chance of being slow, the chance that at least one
of N is slow is `1 − 0.99^N`:

- N = 1: 1%
- N = 10: 9.6%
- N = 100: 63%

Marc Brooker's simulation shows the same: with a 1% slow mode, at N = 10 the slow
mode stops being rare and becomes the normal experience. The Tail at Scale paper
(with 100 servers and a 99.99th percentile that is fine) still leaves about 20% of
user requests seeing a poor response. The ACOlyer summary of the paper notes that for
a real Google system with 10 ms per-request p99, the p99 for *all* requests to finish
is 140 ms, and that waiting for the slowest 5% accounts for half of that p99.

**Serial chains accumulate variance.** A chain of N calls sums their latencies, and a
rare slow call shifts the whole distribution. In Brooker's simulation the bimodal
tail increased the variance of the chain sum by about 25x relative to a tail-free
world.

Where tails come from: garbage collection, CPU contention, cache misses, background
compaction, network retransmits, a cold shard, a noisy neighbor, power/thermal
throttling, a slow dependency, a big request landing behind small ones
(head-of-line blocking).

What actually cuts tails:

- **Reduce head-of-line blocking**: split big requests into smaller units, interleave
  work, use separate queues per class.
- **Hedged requests**: send the request to a second replica after p95 and cancel the
  loser. Cost: a few percent extra load for a large p99 cut. The SRE book also
  discusses cancellation propagation, which stops the hedged work when one answer
  wins.
- **Serve shards in parallel** and keep the fan-out small.
- **Prioritize interactive traffic** over background work.
- **Synchronize background tasks** rather than spreading them out: the Tail at Scale
  summary explains that a brief synchronized burst slows fewer interactive requests
  than a constant trickle of background activity on every machine.
- **Isolate** noisy tenants (per-tenant quotas, separate pools).
- **Load-shed** instead of letting queues grow without bound.

## Measure honestly: open vs closed load and coordinated omission

Most load generators are closed-loop: N workers send a request, wait for it, send the
next. That means the generator slows down exactly when the system slows down, so the
system's worst periods are sampled least. This is **coordinated omission** (Gil Tene's
term): the benchmark and the system "coordinate" to avoid measuring the outliers, and
missed requests are never sent at all.

ScyllaDB's write-up walks through a YCSB example: an uncorrected run reported p99 of
249 µs for reads and 238 µs for writes at 8,743 ops/s. Correcting the latency for the
intended schedule raised the p99 to **665 ms** for reads and 664 ms for writes. Same
system, same load, three orders of magnitude difference in the number that matters.

Rules for a load test you can trust:

- Generate load in an **open model**: a fixed target rate with a static schedule, not
  one request per completed request. wrk2 (by Gil Tene) exists precisely to do
  constant-throughput load with correct latency recording.
- **Correct or simulate** the latency of missed firing points when the generator
  falls behind.
- **Test to failure and beyond**, not just at the expected load. The SRE book and the
  AWS article both insist on this: you want to see whether the system sheds load
  gracefully or collapses, and where the knee is.
- **Warm up** caches, JIT, CUDA graphs and connection pools first; a cold start is not
  steady state.
- **Measure client-side too**, because that is where timeouts and retries live.
- **Vary the request mix**: a 10-word classification and a 10-page document are not
  the same load. Cost-based admission needs the mix, not just QPS.

## The serving stack: where ML latency actually goes

The major components, in request order:

| Layer | Latency sources | Levers |
|---|---|---|
| network / CDN | RTT, TLS handshake, packet loss | edge termination, keep-alive, HTTP/2, compression |
| gateway / auth | token checks, rate limits | cache auth, async checks |
| queue / scheduler | waiting for capacity or a batch | batching policy, priority, admission control |
| preprocessing | tokenize, image decode, feature store | cache features, vectorize, move off critical path |
| model | prefill, decode, kernels | smaller model, quantization, better kernels, batching |
| post-processing | detokenize, rules, extra model calls | fuse, trim, async |
| response | serialization, streaming | protobuf, SSE streaming |

Serving frameworks package the middle of this stack: NVIDIA Triton Inference Server,
TorchServe, KServe/Seldon for general model serving, vLLM for LLM serving,
TensorRT-LLM for NVIDIA-optimized LLM inference. They differ in supported runtimes,
batching, GPU sharing and observability, but they all expose the same two dials:
**how requests are batched** and **how many resources they get**.

### Warm-up

The first inference after loading a model is slow: GPU memory allocation, kernel
autotuning/compilation, CUDA graph capture, cache population. vLLM's optimization
docs list startup-time costs explicitly (CUDA graph capture and warmup, compilation)
and offer `--enforce-eager` to skip them for faster startup at the cost of
steady-state decode performance. The practical step is a few dummy predictions at
startup so the first real user does not see a 10x outlier. In autoscaled fleets,
warm-up is part of the cold-start budget.

### Cold start and serverless

A cold start is the whole path from "no capacity" to "first useful response":
provisioning, image pull, process start, model load, warm-up. It can be seconds to a
minute or more. One measured example (a 14 GB Cog image on Replicate) took about 60 s
of machine startup plus about 10 s of model download, after which a query took about
5 ms. Serverless GPU inference therefore trades latency for cost: fine for bursty or
internal work, risky for interactive SLAs. Warm pools, smaller images, cached
weights, and keeping a minimum replica are the usual mitigations.

### Containers and deployment

Containerization makes latency reproducible (same image, same libraries) but adds
image size and startup time. Serving a model from a network volume can add seconds;
baking weights into the image trades pull time for size. Batch inference has the
best latency economics because nothing has to be warm at request time; real-time
serving must keep capacity idle enough to answer quickly.

## LLM serving latency

### Two phases with different bottlenecks

- **Prefill** processes the whole prompt in parallel: a matrix-matrix operation that
  saturates GPU compute. It produces the first token and the KV cache.
- **Decode** generates one token per request per step: a matrix-vector operation that
  is memory-bandwidth-bound. NVIDIA's inference-optimization writeup puts it plainly:
  prefill is compute-bound; decode latency is dominated by moving weights, keys,
  values and activations from memory, not by arithmetic.

So the same GPU is two different machines depending on the phase. That is why the
metrics are split (TTFT vs TPOT) and why the optimization levers differ.

### KV cache and PagedAttention

Each generated token needs the keys and values of all earlier tokens. The cache grows
linearly with batch × sequence length. The vLLM paper gives the size: for OPT-13B,
one token's KV cache is 800 KB (`2 × 5120 hidden × 40 layers × 2 bytes`). A few
thousand tokens per request and a few requests per GPU add up to the whole memory.

Before PagedAttention, KV cache was allocated contiguously and over-reserved for the
maximum sequence length, so most of the memory was wasted (vLLM's paper quantifies
fragmentation and duplication as the main limit on batch size). PagedAttention stores
KV in fixed-size blocks, like virtual memory pages, with a block table per sequence.
That gives near-zero waste and sharing of blocks across requests. vLLM reports 2-4x
higher throughput at the same latency versus FasterTransformer and Orca, and its
launch post reported up to 24x over HuggingFace Transformers and 2.2-3.5x over TGI
depending on the workload.

More KV means more concurrency, which means more throughput and lower queueing. Any
change that shrinks KV per token (GQA/MQA, shorter context, quantization of the cache)
buys latency under load.

### Batching and scheduling

- **Static batching** runs a batch until every sequence finishes. A short request
  waits for the longest one in its batch, so GPU utilization decays over the batch.
- **Dynamic batching** (server-side) collects requests for a short window
  (`max_wait_ms`) and runs them together. Bigger batches raise throughput and raise
  per-request latency. The Deployment & Serving long read's example: one request
  takes 15 ms on the GPU; 32 requests take 18 ms, about 0.56 ms per request.
- **Continuous / in-flight batching** schedules at iteration granularity: finished
  sequences leave the batch every step and new ones join. Orca introduced
  iteration-level scheduling and reported 36.9x throughput over FasterTransformer on
  GPT-3 175B at the same latency. Anyscale's benchmark post reports up to 23x
  throughput with lower p50 latency using continuous batching and vLLM's memory
  optimizations versus naive batching.
- **Chunked prefill** splits a long prompt into chunks and mixes them with ongoing decode steps. Sarathi-Serve reports 2.6x higher serving capacity for Mistral-7B on one A100 (3.7x for Yi-34B on two) versus vLLM under tail-latency constraints. vLLM enables it by default when possible and notes the tuning knob: larger `max_num_batched_tokens` improves TTFT (more prefill per step) but can hurt ITL.

### Prefix caching

Many requests share a prefix: a system prompt, a document, a conversation history.
Prefix caching keeps the KV blocks for that prefix and reuses them. vLLM hashes each
KV block together with all tokens before it, so reuse is the longest run of full
blocks from the start; a one-token difference invalidates that block and everything
after it. That is why prompt layout matters: put stable text first, variable text
last. Prefix hits cut TTFT almost proportionally to the cached fraction, and they are
"almost a free lunch" because they do not change the output (vLLM's design doc makes
this point). Prompt caching products from OpenAI and Anthropic expose the same idea
with a TTL.

### Prefill/decode disaggregation

Prefill and decode interfere when colocated: a long prefill stalls decoding for
everyone, and the two phases want different parallelism. Disaggregation runs them on
separate pools and transfers the KV cache between them.

- **DistServe**: co-optimizes resource allocation and parallelism per phase given
  TTFT/TPOT targets; reports 7.4x more requests or 12.6x tighter SLO at >90% SLO
  attainment.
- **Splitwise**: separate machines for prompt computation and token generation,
  phase-specific hardware; 1.4x higher throughput at 20% lower cost, or 2.35x
  throughput at the same cost and power.
- **Mooncake**: KV-cache-centric architecture with a disaggregated cache spanning
  GPU, CPU, DRAM and SSD for Kimi; reports 50% to 525% higher throughput under the
  same TTFT/TBT SLO constraints versus vLLM.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Prefill and decode split into separate pools: the prefill pool is compute-bound and optimizes time to first token, the decode pool is memory-bound and optimizes time per output token, and the KV cache moves between them.">
<defs><marker id="r474c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Prefill/decode disaggregation</text>
<text class="s m" x="20" y="44">one pool per job, tuned separately</text>
<rect class="bxa" x="20" y="80" width="190" height="70" rx="4"/>
<text class="h ac" x="115" y="108" text-anchor="middle">prefill pool</text>
<text class="s" x="115" y="128" text-anchor="middle">compute-bound, long prompts</text>
<text class="s m" x="115" y="144" text-anchor="middle">optimize TTFT</text>
<rect class="bxo" x="270" y="80" width="190" height="70" rx="4"/>
<text class="h ok" x="365" y="108" text-anchor="middle">decode pool</text>
<text class="s" x="365" y="128" text-anchor="middle">memory-bound, one token</text>
<text class="s m" x="365" y="144" text-anchor="middle">optimize TPOT</text>
<path class="la" d="M210,115 H270" marker-end="url(#r474c)"/>
<text class="s ac" x="240" y="134" text-anchor="middle">KV</text>
<text class="s" x="20" y="186">request → prefill once → decode many steps → stream</text>
<text class="s m" x="20" y="208">cost: KV transfer over the interconnect + more moving parts</text>
</svg>
<figcaption>Prefill and decode want different hardware and parallelism; splitting them lets each hit its own SLO.</figcaption>
</figure>


The cost is KV transfer over the interconnect and extra operational complexity, so
it pays off at scale or when TTFT and TPOT targets are both tight.

### Speculative decoding

A small draft model proposes K tokens; the target model verifies them in one forward pass; accepted tokens are exact samples from the target distribution. When the draft is good, you get several tokens for the price of one big forward pass. Leviathan et al. report 2x-3x speedups in practice versus T5X, and 2.4x on translation at temperature 0. EAGLE reports a 2.x latency speedup on LLaMA2-Chat 70B. The catch: acceptance rate depends on the task, extra KV memory for the draft, and no gain when the draft is wrong too often.

### Quantization

Lower precision means less memory traffic and faster matmuls, exactly what a
memory-bound decode needs.

- **AWQ** (activation-aware weight quantization, 4-bit): about 3x speedup over the
  FP16 HuggingFace implementation and ~4x lower memory footprint in its TinyChat
  runtime.
- **GPTQ** (4-bit weights): ~3x end-to-end speedups over FP16 in the paper's
  measurements.
- **SmoothQuant** (8-bit W8A8): 1.56x speedup and 2x memory reduction.
- **FP8** on Hopper-class GPUs: hardware-native lower precision with per-tensor
  scaling.

Quantization trades accuracy for speed and memory; measure the task metric, not just
perplexity, and always re-run the eval after quantizing.

### Kernels, compilation, and parallelism

- **FlashAttention** made attention IO-aware (tiling to keep data in SRAM), reporting
  up to 3x speedup on GPT-2 and 15% end-to-end on BERT-large training; the same idea
  cuts inference attention cost and memory.
- **CUDA graphs** remove per-op launch overhead for the decode loop; vLLM's
  optimization levels (`-O1` piecewise graphs, `-O2` full and piecewise) show the
  tradeoff between startup cost and steady-state latency.
- **Operator fusion and torch.compile** reduce kernel launches and memory round trips.
- **Tensor parallelism** splits layers across GPUs to cut per-token latency, at the
  cost of an all-reduce per layer; it helps when a single GPU is too slow, but
  communication can eat the gain. **Pipeline parallelism** adds bubbles and is worse
  for latency; it is a capacity technique. **Replicas** scale throughput, not the
  latency of one request.

### Routing and load balancing

Round-robin is a poor fit for heterogeneous requests: a 10-word classification and a
10-page document cost very different amounts. Least-connections is better because it
adapts to request cost. For LLM clusters, cache-aware routing matters: send a request
to the replica that already holds its prefix KV cache (llm-d and NVIDIA Dynamo build on
this idea), otherwise you pay the prefill again. Model-aware routing ensures the
request lands where the model is actually loaded.

## Overload control: keeping latency bounded when demand wins

You cannot optimize your way out of a capacity shortfall. What you can do is fail
gracefully and keep the accepted requests fast.

- **Deadlines, not just timeouts.** Set a deadline at the edge and propagate the
  remaining time down the call tree. Every hop checks what is left before doing more
  work. A server that keeps working after its client gave up does wasted work, and
  wasted work is what turns an overload into a cascade.
- **Retries are load.** Retry only idempotent or clearly retriable failures, with
  capped exponential backoff *and* jitter. Without jitter, retries synchronize into
  waves (AWS's classic jitter article shows the clusters of retries that plain
  exponential backoff leaves behind).
- **Retry budgets.** Cap retries as a fraction of traffic (Google's SRE book describes
  a 10% per-client retry budget and a per-request cap of 3 attempts; AWS describes the
  token-bucket equivalent). Retry only at one layer: 5 layers with 3 attempts each is
  `3^5 = 243` requests at the bottom.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A retry storm loop: timeouts cause retries, retries add load, added load slows responses, and slower responses cause more timeouts. A retry budget and jitter break the loop.">
<defs><marker id="r474b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The retry storm loop</text>
<rect class="bxw" x="30" y="40" width="150" height="40" rx="4"/>
<text class="s" x="105" y="64" text-anchor="middle">client times out</text>
<rect class="bxw" x="280" y="40" width="150" height="40" rx="4"/>
<text class="s" x="355" y="64" text-anchor="middle">client retries</text>
<rect class="bxw" x="280" y="140" width="150" height="40" rx="4"/>
<text class="s" x="355" y="164" text-anchor="middle">service load grows</text>
<rect class="bxw" x="30" y="140" width="150" height="40" rx="4"/>
<text class="s" x="105" y="164" text-anchor="middle">responses get slower</text>
<path class="la" d="M180,60 H280" marker-end="url(#r474b)"/>
<path class="la" d="M355,80 V140" marker-end="url(#r474b)"/>
<path class="la" d="M280,160 H180" marker-end="url(#r474b)"/>
<path class="la" d="M105,140 V80" marker-end="url(#r474b)"/>
<text class="s ok" x="230" y="112" text-anchor="middle">retry budget + jitter breaks it</text>
</svg>
<figcaption>Retries add load, load adds latency, latency adds retries. Cap retries as a fraction of traffic and add jitter.</figcaption>
</figure>

- **Circuit breakers.** Envoy implements per-cluster limits (max connections,
  pending requests, retries) so a sick upstream stops receiving work instead of
  exhausting the caller. But circuit breakers add modal behavior that is hard to
  test; retry budgets are often the better first tool.
- **Load shedding and admission control.** Reject early and cheaply when the queue is
  too long or utilization too high. The SRE book suggests LIFO or CoDel for queues:
  if a request has already waited 10 s, the user has probably refreshed, so serving it
  is pointless. Criticality levels let you drop batch work before interactive work.
- **Adaptive throttling.** Clients self-limit when the backend rejects them: Google's
  scheme tracks requests vs accepts over the last two minutes and rejects locally
  once `requests > K × accepts` (K = 2 by default).
- **Bimodal latency.** A small fraction of stuck requests can exhaust all threads. The
  SRE book's example: 5% of requests never complete with a 100 s deadline, so 5,000
  threads are held by 50 QPS, leaving 19.6% of capacity and an 80.4% error rate.
  Fail fast and short deadlines prevent it.
- **Backpressure.** Bounded queues and explicit rejections beat unbounded memory growth.
- **Brownout.** Serve a degraded but fast answer (smaller model, cached result,
  fewer candidates) instead of timing out.

## Caching, at every layer

Caching is the highest-leverage latency fix when it applies, because a hit replaces
the whole computation with a lookup.

| Cache | What it saves | Notes |
|---|---|---|
| CDN / HTTP cache | network RTT, static work | terminate TLS near the user |
| response cache | full model call | key on normalized input; TTL and invalidation |
| semantic cache | near-duplicate prompts | risk: a wrong hit is a wrong answer |
| prefix / prompt cache | prefill of shared prefix | layout matters: stable text first |
| KV cache | recomputation during decode | PagedAttention blocks, shared prefixes |
| feature cache | feature-store lookup | online store is the low-latency copy |
| embedding cache | encoder forward pass | for retrieval/rerank loops |

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A request falls through a cache hierarchy: edge cache, response cache, prefix and KV cache, then the full model pass. Each level that hits returns early and saves everything below it.">
<defs><marker id="r474d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Every layer can answer first</text>
<rect class="bx" x="20" y="40" width="180" height="34" rx="4"/>
<text class="s" x="110" y="62" text-anchor="middle">CDN / edge cache</text>
<rect class="bx" x="20" y="92" width="180" height="34" rx="4"/>
<text class="s" x="110" y="114" text-anchor="middle">response cache</text>
<rect class="bx" x="20" y="144" width="180" height="34" rx="4"/>
<text class="s" x="110" y="166" text-anchor="middle">prefix / KV cache</text>
<rect class="bxa" x="20" y="196" width="180" height="34" rx="4"/>
<text class="s" x="110" y="218" text-anchor="middle">model: prefill + decode</text>
<path class="lo" d="M200,57 H270" marker-end="url(#r474d)"/>
<text class="s ok" x="278" y="61">hit: no network trip</text>
<path class="lo" d="M200,109 H270" marker-end="url(#r474d)"/>
<text class="s ok" x="278" y="113">hit: no model call</text>
<path class="lo" d="M200,161 H270" marker-end="url(#r474d)"/>
<text class="s ok" x="278" y="165">hit: prefill skipped</text>
<text class="s m" x="278" y="218">miss on all: full cost</text>
</svg>
<figcaption>A hit at any level replaces everything below it with a lookup; invalidation is what keeps it correct.</figcaption>
</figure>


Two warnings. First, **invalidation is the hard part**: a stale hit is a correctness
bug that looks like a latency win. Second, **cache stampede**: when a hot key expires,
all requests miss at once; use single-flight, jittered TTLs, or stale-while-revalidate.

## Network and protocol latency

- **RTT is the floor.** A full TLS handshake costs two round trips; optimized deployments get 1-RTT, and resumed sessions can do 0-RTT (High Performance Browser Networking's TLS chapter). Every new connection pays this; keep-alive and connection pools avoid it.
- **HTTP/1.1 needs parallel connections** for concurrency and does not compress headers; **HTTP/2** multiplexes many streams on one connection and compresses headers, which reduces latency (hpbn.co). It does not remove TCP-level head-of-line blocking.
- **Serialization matters**: protobuf is smaller and faster than JSON. One Go benchmark of gRPC+protobuf vs HTTP+JSON measured ~198 µs vs ~1,720 µs per operation (about 8-9x) for a small create-user endpoint. Your mileage will vary with payload; the direction holds for internal services.
- **TCP slow start** limits how much can be in flight in the first round trips; the initial congestion window bounds a short response (sirupsen.com's napkin math walks through the ~15 KB case).
- **Streaming is a perceived-latency tool.** Server-sent events (SSE) let the server push tokens as they are generated; the user sees the first token at TTFT instead of the full response at the end. MDN documents SSE as a one-way stream over a long-lived HTTP connection.
- **Put the edge near the user**: CDN for static assets and TLS termination, regional deployments for the model when the user population is concentrated. Cross-region RTTs are tens to hundreds of milliseconds, which can exceed an entire model's compute time.

## Client side and perceived latency

The user's stopwatch starts at the tap, not at the server's timestamp. Things that
reduce *perceived* latency without touching the model:

- **Stream the first token** (SSE / WebSockets) and render it immediately.
- **Show progress**: skeletons, partial results, a spinner with stages.
- **Set client timeouts below the user's patience**, cancel the request, and release
  server resources (cancellation propagation).
- **Precompute what can be precomputed** (autocomplete, prefetch on hover).
- **Do not block the first paint on a second model call**: run enrichment after the
  answer is visible.
- **Cap output length**: every extra token is TPOT added to the wait.

## Autoscaling and capacity planning

- **Scale on the right signal**: queue depth, p95 latency, in-flight requests, or
  tokens/s per replica; CPU is a weak proxy for GPU-bound work. Kubernetes HPA
  supports per-pod custom metrics and computes replicas from the ratio of current to
  desired metric values (rounded up, with a 10% tolerance).
- **Account for scaling lag**: metric window + decision + pod start + image pull +
  model load + warm-up. If that is 2 minutes, you need 2 minutes of headroom.
- **Plan with Little's Law**: `replicas ≈ λ × W / concurrency_per_replica`. For 100
  req/s with a 200 ms average and 10 concurrent requests per replica: 2 replicas for
  the average, more for the peak and the tail.
- **Keep N+2**: the SRE book's rule of thumb is enough clusters for peak load plus
  two, so one failure and one maintenance do not break the SLO.
- **Warm pools beat scale-to-zero** for interactive traffic; scale-to-zero is right
  for spiky or batch work where a cold start is acceptable.
- **Watch for load shedding disabling autoscaling**: if shedding keeps CPU low, a
  CPU-based autoscaler never sees the need to scale (the AWS article calls this out).

## Edge and on-device

Putting the model on the device removes the network round trip and the server queue:
milliseconds instead of tens to hundreds of milliseconds, plus privacy (data never
leaves) and offline operation. The cost is a tiny compute/memory/power budget and a
hard update problem. Formats: TFLite (Android), Core ML (iOS), ONNX Runtime Mobile
(cross-platform). Techniques: distillation to a small model, quantization, pruning,
input resolution reduction. The right split is often hybrid: a small on-device model
for the fast path, the server for the hard cases.

## The optimization playbook

Order matters more than the individual tricks.

1. **Write the SLO** (endpoint, percentile, target, window) and the quality guardrail.
2. **Measure** client-side and server-side, with traces, under open-model load, at
   realistic request mix, warm and cold.
3. **Draw the budget** and find the dominant term: queue, prefill, decode, network,
   post-processing, or variance.
4. **Attack that term:**
   - queue-dominated → reduce load (cache, shorter outputs), add replicas, shed,
     lower batch wait, route better;
   - prefill-dominated → prefix cache, chunked prefill, smaller/quantized model,
     disaggregation, faster interconnect;
   - decode-dominated → quantization, speculative decoding, bigger batch with KV
     headroom, better kernels, fewer output tokens;
   - network-dominated → edge, keep-alive, HTTP/2, compression, streaming;
   - variance-dominated → hedges, timeouts, circuit breakers, isolation, GC tuning.
5. **Re-measure** and check that p99 improved without p50 or quality regressing.
6. **Protect the gain**: SLO alerts, load tests in CI, a regression dashboard, and
   capacity headroom.

A useful rule: latency work has diminishing returns. Get from 2 s to 500 ms with
batching and caching; get from 500 ms to 200 ms with a smaller model; get from 200 ms
to 150 ms with kernels and a lot of care. Decide where your users stop noticing and
stop there, or move the effort to cost.

## Numbers worth remembering

| Fact | Value | Where it comes from |
|---|---|---|
| 1 LLM token | ~4 English characters | NVIDIA inference optimization |
| OPT-13B KV cache per token | 800 KB | vLLM paper |
| vLLM throughput vs prior systems | 2-4x at same latency | vLLM paper |
| Orca vs FasterTransformer | 36.9x throughput at same latency | Orca paper (GPT-3 175B) |
| Continuous batching vs naive | up to 23x throughput, lower p50 | Anyscale |
| Sarathi-Serve capacity | 2.6x (Mistral-7B), 3.7x (Yi-34B) | Sarathi-Serve paper |
| DistServe | 7.4x requests or 12.6x tighter SLO | DistServe paper |
| Splitwise | 1.4x throughput at 20% lower cost | Splitwise paper |
| Mooncake | 50-525% higher throughput under SLO | Mooncake paper |
| Speculative decoding | 2x-3x in practice | Leviathan et al. |
| AWQ 4-bit | ~3x vs FP16 HF | AWQ paper |
| Queue length at 50/90/99% util | 1 / 9 / 99 | M/M/1, Brooker |
| Retry amplification, 5 layers x 3 | 243x | AWS Builders' Library |
| Uncorrected vs corrected p99 | 249 µs vs 665 ms | ScyllaDB YCSB example |
| TLS handshake | 2 RTT full, 1 RTT optimized, 0-RTT resumed | hpbn.co |
| Cold start, 14 GB image | ~60 s machine + ~10 s download | venki.dev measurement |

Treat each number as an order of magnitude from its source, not a law. Hardware,
model, batch size and workload move them a lot.

## Pitfalls

- Reporting the mean (or the p50) and calling it latency.
- Averaging percentiles across instances or windows.
- Benchmarking with a closed-loop generator (coordinated omission).
- Load-testing only at the expected load, never to failure.
- Ignoring queueing: optimizing kernels on a fleet at 95% utilization.
- Assuming the GPU is the bottleneck when the queue, the network, or the tokenizer is.
- Bigger batches always: they raise throughput and per-request latency.
- Retries without a budget, at every layer, without jitter.
- Timeouts longer than the SLO, or no deadline propagation.
- Autoscaling on CPU for GPU workloads.
- Cold start discovered in production.
- Caching without invalidation, or a semantic cache that returns a plausible wrong answer.
- Optimizing p50 while p99 regresses (users remember the tail).
- Forgetting output length: the cheapest 2x on decode is often half the answer.
- Comparing across different hardware or batch sizes and attributing the difference to software.

## Recall

1. Why is the p99 more useful than the mean for a user-facing model?
2. A request fans out to 10 services, each with a 1% chance of a slow call. What fraction of requests hit at least one slow call?
3. At 50%, 90% and 99% utilization, what is the M/M/1 mean number in system?
4. What is coordinated omission and how do you avoid it?
5. For an LLM, which phase is compute-bound and which is memory-bandwidth-bound, and which latency metric does each dominate?

<details><summary>Answers</summary>

1. The mean hides the tail; a few very slow requests barely move it but are exactly what users experience. Percentiles describe the shape.
2. `1 − 0.99^10 ≈ 9.6%`.
3. `ρ/(1−ρ)` gives 1, 9 and 99.
4. A closed-loop load generator slows down when the system does, so the worst periods are under-sampled and missed requests are never sent. Use an open-model generator at a fixed rate and correct (or simulate) the latency of missed firing points.
5. Prefill is compute-bound (parallel over prompt tokens) and dominates TTFT; decode is memory-bandwidth-bound (one token at a time) and dominates TPOT/ITL.

</details>

## Sources

- Google SRE Book, ch. 4 "Service Level Objectives": https://sre.google/sre-book/service-level-objectives/
- Google SRE Book, ch. 6 "Monitoring Distributed Systems": https://sre.google/sre-book/monitoring-distributed-systems/
- Google SRE Book, ch. 21 "Handling Overload": https://sre.google/sre-book/handling-overload/
- Google SRE Book, ch. 22 "Addressing Cascading Failures": https://sre.google/sre-book/addressing-cascading-failures/
- Marc Brooker, "Tail Latency Might Matter More Than You Think": https://brooker.co.za/blog/2021/04/19/latency.html
- Marc Brooker, "Latency Sneaks Up On You": https://brooker.co.za/blog/2021/08/05/utilization.html
- Dean & Barroso, "The Tail at Scale" (CACM 2013), summary by Adrian Colyer: https://blog.acolyer.org/2015/01/15/the-tail-at-scale/
- Little's Law: https://en.wikipedia.org/wiki/Little%27s_law
- Ivan Prisyazhnyy, "On Coordinated Omission" (ScyllaDB): https://www.scylladb.com/2021/04/22/on-coordinated-omission/
- Gil Tene, "How NOT to Measure Latency" (summary): http://highscalability.com/blog/2015/10/5/your-load-generator-is-probably-lying-to-you-take-the-red-pi.html
- AWS Builders' Library, "Using load shedding to avoid overload": https://aws.amazon.com/builders-library/using-load-shedding-to-avoid-overload/
- AWS Builders' Library, "Timeouts, retries, and backoff with jitter": https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/
- AWS Architecture Blog, "Exponential Backoff and Jitter": https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/
- Uber Engineering, "How Uber Protects Against Retry Storms": https://www.uber.com/us/en/blog/protecting-against-retry-storms/
- Envoy docs, "Circuit breaking": https://www.envoyproxy.io/docs/envoy/latest/intro/arch_overview/upstream/circuit_breaking
- Kubernetes docs, "Horizontal Pod Autoscaling": https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/
- Prometheus docs, "Histograms and summaries": https://prometheus.io/docs/practices/histograms/
- OpenTelemetry docs: https://opentelemetry.io/docs/what-is-opentelemetry/
- Brendan Gregg, "The USE Method": https://www.brendangregg.com/usemethod.html
- High Performance Browser Networking, "HTTP/2": https://hpbn.co/http2/
- High Performance Browser Networking, "TLS": https://hpbn.co/transport-layer-security-tls/
- MDN, "Using server-sent events": https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events
- Protobuf overview: https://protobuf.dev/overview/
- gRPC+protobuf vs HTTP+JSON benchmark (Go): http://pliutau.com/benchmark-grpc-protobuf-vs-http-json/
- S. Sirupsen, "Increase HTTP performance by fitting in the initial TCP slow start window": https://sirupsen.com/napkin/problem-15/
- Timeplus, "WebSocket vs. Server-Sent Events: A Performance Comparison": https://www.timeplus.com/post/websocket-vs-sse
- vLLM paper, "Efficient Memory Management for LLM Serving with PagedAttention" (arXiv 2309.06180): https://arxiv.org/abs/2309.06180
- vLLM launch post: https://blog.vllm.ai/2023/06/20/vllm.html
- vLLM docs, metrics: https://github.com/vllm-project/vllm/blob/main/docs/design/metrics.md
- vLLM docs, optimization / configuration: https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md
- vLLM docs, automatic prefix caching: https://github.com/vllm-project/vllm/blob/main/docs/features/automatic_prefix_caching.md
- Orca, "A Distributed Serving System for Transformer-Based Generative Models" (OSDI 22): https://www.usenix.org/conference/osdi22/presentation/yu
- Anyscale, "Continuous batching for LLM inference": https://www.anyscale.com/blog/continuous-batching-llm-inference
- Hugging Face, "Continuous batching": https://huggingface.co/blog/continuous_batching
- NVIDIA, "Mastering LLM Techniques: Inference Optimization": https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/
- NVIDIA, "TensorRT-LLM supercharges LLM inference on H100": https://developer.nvidia.com/blog/nvidia-tensorrt-llm-supercharges-large-language-model-inference-on-nvidia-h100-gpus/
- DistServe (arXiv 2401.09670): https://arxiv.org/abs/2401.09670
- Splitwise (arXiv 2311.18677): https://arxiv.org/abs/2311.18677
- Mooncake (arXiv 2407.00079): https://arxiv.org/abs/2407.00079
- Sarathi-Serve (arXiv 2403.02310): https://arxiv.org/abs/2403.02310
- SGLang (arXiv 2312.07104): https://arxiv.org/abs/2312.07104
- Leviathan et al., "Fast Inference from Transformers via Speculative Decoding" (arXiv 2211.17192): https://arxiv.org/abs/2211.17192
- EAGLE (arXiv 2401.15077): https://arxiv.org/abs/2401.15077
- FlashAttention (arXiv 2205.14135): https://arxiv.org/abs/2205.14135
- AWQ (arXiv 2306.00978): https://arxiv.org/abs/2306.00978
- GPTQ (arXiv 2210.17323): https://arxiv.org/abs/2210.17323
- SmoothQuant (arXiv 2211.10438): https://arxiv.org/abs/2211.10438
- MLPerf Inference benchmark: https://mlcommons.org/benchmarks/inference-datacenter/
- OpenAI docs, "Latency optimization": https://platform.openai.com/docs/guides/latency-optimization
- Venki, "Replicate vs. Fly GPU cold-start latency": https://venki.dev/notes/replicate-vs-fly
- BackpropBytes Deployment & Serving long read: `content/book/ch15/04-deployment-serving.md`
- BackpropBytes Monitoring & Observability long read: `content/book/ch15/06-monitoring-observability.md`
