# Serving challenges

**Part:** 12 MLOps › Deployment & Serving
**Status:** done
**Method:** primary docs and papers (vLLM, Kubernetes, Google SRE, AWS Builders' Library, USENIX/OSDI/SOSP papers), cross-checked where a number mattered.

The [Deployment & Serving long read](https://santhoshkammari.github.io/BackpropBytes/notes/deployment-serving.html) walks the pipeline: serialize, choose a serving mode, pick a framework, optimize, containerize, scale, roll out. This deep dive is about the part after that: you shipped it, traffic is real, and things break. Almost nothing here is about the model's math. It is about queues, memory, clocks, tails, and the fact that a GPU is an expensive, stateful, slow-to-start resource.

## 1. What is actually hard

A model in a notebook is a function: input in, output out. A model in production is a service, and a service has properties a function does not:

- **A queue.** Requests arrive faster than they can be served, for a while. What happens in that while decides whether users see a slow answer or an error.
- **A budget.** Latency, availability, and cost are three promises, and you cannot maximize all three. More replicas buy latency with money; bigger batches buy cost with latency.
- **A clock.** A model that was accurate in training can be wrong in production six months later because the world moved, not because the code changed.
- **Customers.** Someone is waiting, someone is paying, and someone will notice a p99 regression before you do.
- **State.** Weights, KV cache, prefix cache, session history, warm connections. Restarting is not free and neither is moving a request to another replica.

The vocabulary to keep straight (from the [Google SRE book](https://sre.google/sre-book/service-level-objectives/)):

- **SLI** - the thing you measure: fraction of requests with TTFT under 800 ms, fraction of 200s, tokens per second.
- **SLO** - the target for that SLI: 99.9% over 28 days.
- **SLA** - the contract with consequences (credits, penalties). Usually looser than the SLO.
- **Error budget** - `1 - SLO`: how much failure you are allowed to spend. A 99.9% SLO gives 43.2 minutes of full outage per 30 days. The budget is a release decision tool, not just a number: if you are burning it, slow down changes.

For a model server, "latency" is not one number. Split it:

- **TTFT** (time to first token): queue wait + prefill. What an interactive user feels as "it started".
- **TPOT** or **ITL** (time per output token, inter-token latency): how fast the answer streams. What long answers feel as "it keeps up".
- **End-to-end**: TTFT + TPOT × output tokens. What a batch job or an API caller pays.
- **Goodput**: requests that meet the SLO per second. The only throughput number that matters. A system doing 1,000 requests/s with 40% missing the SLO has less useful capacity than one doing 600 requests/s at 99%.

The page template asks for a picture first, so here is the whole system in one:

<figure class="dg">
<svg viewBox="0 0 520 310" role="img" aria-label="A request goes from clients through a gateway into a model server replica, which holds a bounded queue, a scheduler, an engine on the GPU and the KV cache. An autoscaler watches queue depth and KV usage and adds replicas slowly; a metrics and tracing system watches the engine. When the queue is full the replica should reject with 429 instead of piling requests up.">
<defs><marker id="r476d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r476d1b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">One request through a serving system</text>
<text class="s m" x="16" y="44">the model is one box</text>
<rect class="bx" x="10" y="104" width="80" height="48" rx="6"/>
<text class="s" x="50" y="124" text-anchor="middle">clients</text>
<text class="s m" x="50" y="140" text-anchor="middle">retry budget</text>
<rect class="bx" x="110" y="104" width="88" height="48" rx="6"/>
<text class="s" x="154" y="124" text-anchor="middle">gateway</text>
<text class="s m" x="154" y="140" text-anchor="middle">auth, quotas</text>
<path class="ln" d="M90,120 H108" marker-end="url(#r476d1a)"/>
<path class="ln dash" d="M108,140 H92" marker-end="url(#r476d1a)"/>
<path class="la" d="M198,120 H218" marker-end="url(#r476d1b)"/>
<rect class="bx" x="220" y="30" width="290" height="190" rx="8"/>
<text class="h" x="230" y="50">model server replica</text>
<rect class="bxa" x="232" y="66" width="76" height="48" rx="5"/>
<text class="s" x="270" y="86" text-anchor="middle">queue</text>
<text class="s m" x="270" y="102" text-anchor="middle">bounded</text>
<rect class="bx" x="326" y="66" width="78" height="48" rx="5"/>
<text class="s" x="365" y="86" text-anchor="middle">scheduler</text>
<text class="s m" x="365" y="102" text-anchor="middle">batches</text>
<rect class="bx" x="422" y="66" width="78" height="48" rx="5"/>
<text class="s" x="461" y="86" text-anchor="middle">engine</text>
<text class="s m" x="461" y="102" text-anchor="middle">GPU</text>
<path class="ln" d="M308,90 H324" marker-end="url(#r476d1a)"/>
<path class="ln" d="M404,90 H420" marker-end="url(#r476d1a)"/>
<rect class="bxo" x="326" y="144" width="174" height="48" rx="5"/>
<text class="s" x="413" y="166" text-anchor="middle">KV cache</text>
<text class="s m" x="413" y="182" text-anchor="middle">caps the batch</text>
<path class="lo dash" d="M461,114 V142" marker-end="url(#r476d1a)"/>
<text class="s wa" x="270" y="212">429 when full: shed load</text>
<rect class="bx" x="220" y="252" width="140" height="40" rx="6"/>
<text class="s" x="290" y="270" text-anchor="middle">autoscaler</text>
<text class="s m" x="290" y="285" text-anchor="middle">queue depth, KV %</text>
<rect class="bx" x="380" y="252" width="130" height="40" rx="6"/>
<text class="s" x="445" y="270" text-anchor="middle">metrics + traces</text>
<text class="s m" x="445" y="285" text-anchor="middle">TTFT, p99, errors</text>
<path class="la dash" d="M250,252 V116" marker-end="url(#r476d1b)"/>
<path class="lo dash" d="M445,252 V194" marker-end="url(#r476d1a)"/>
</svg>
<figcaption>The request path is simple; the two dashed control loops are not. Autoscaling reacts in minutes, and the only fast defense against a full queue is shedding load at the front door.</figcaption>
</figure>

## 2. The queue is the system

Queueing theory sounds academic until you watch a GPU server at 90% utilization and see latency 10× worse than at 50%.

**Little's law** ([: wikipedia](https://en.wikipedia.org/wiki/Little%27s_law)): the average number of items in a system equals arrival rate times average time in the system.

```
L = λ · W        L = items in system, λ = arrivals per second, W = seconds each
```

It is exact for any stable system, no assumptions about distributions. It is the first capacity tool:

- A chat service at 50 requests/s with a 6 s average response has 300 requests in flight.
- If each in-flight LLM request holds 2 GB of KV cache, that is 600 GB of KV. At 80 GB per GPU (minus weights), you need eight GPUs just for the cache.
- Flip it: if you can serve 200 concurrent requests, and each takes 5 s, your ceiling is 40 requests/s.

**The M/M/1 result** ([: wikipedia](https://en.wikipedia.org/wiki/M/M/1_queue)) is the second tool. For Poisson arrivals and exponential service, with load `ρ = λ/μ` (arrival rate over service rate):

```
mean time in system  W = 1 / (μ − λ) = (1/μ) / (1 − ρ)
mean wait in queue   Wq = ρ / (1 − ρ) · (1/μ)
```

The `1/(1-ρ)` term is the whole story. Divide response time by service time:

| load ρ | queue wait (× service) | total response (× service) |
|---|---|---|
| 50% | 1 | 2 |
| 80% | 4 | 5 |
| 90% | 9 | 10 |
| 95% | 19 | 20 |
| 99% | 99 | 100 |

At 99% load, a request that takes 100 ms of compute waits 9.9 s. That is why "the GPU is only at 90%" is not a good sign: it means every extra percent buys a cliff. Latency-sensitive systems are usually run at 50-70% utilization, and the remaining capacity is the product you are actually selling.

Real service times are not exponential and not identical. **Kingman's approximation** adds a variability factor: the more the request cost varies, the worse the queue for the same load. A workload mixing 10-token classifications with 100k-token document summaries is far worse than its average suggests. This is the quantitative reason for separating pools, capping input length, and scheduling by cost rather than by request count.

Batching is the same trade in the other direction. A bigger batch raises throughput (more work per GPU step) but raises each request's service time and its queueing delay. There is an optimum for a given SLO, and it is not "batch as big as possible". vLLM exposes the knobs directly: `max_num_seqs` and `max_num_batched_tokens` cap the batch, and `gpu_memory_utilization` trades memory for concurrency ([vLLM optimization docs](https://docs.vllm.ai/en/latest/configuration/optimization.html)).

## 3. The tail, and overload

### Averages hide the failures

Latency distributions have a long right tail. The p50 is what you optimize; the p99 is what users complain about. Two effects make the tail worse in a distributed system.

**Fan-out amplification.** If one request needs N independent backends, and each has a 1% chance of being slow, the chance at least one is slow is `1 - 0.99^N`:

- N = 1: 1%
- N = 10: 9.6%
- N = 100: 63%

So the p99 of one backend becomes the median experience of a request that fans out to 100. Dean and Barroso's [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/) is the canonical treatment; it describes tail-tolerant techniques such as hedged requests (send a second copy when the first is slow, take the winner), tied requests (cancel the loser), micro-partitioning, selective partitioning, latency-induced probation, and canary requests. The point of the paper is that you can drive utilization higher without lengthening the tail, if you build the system to tolerate the tail.

**Variance inside one model.** For LLMs, output length is the big one: a request that generates 20 tokens finishes in a fraction of the time of one that generates 2,000. Other tail sources: KV cache eviction and recompute, preemption, CUDA graph padding, host-side tokenization, network retransmits, a noisy co-tenant, a garbage collection pause, a cold connection, a background checkpoint read from the same disk.

For LLM serving, the tail is not just slow. A single long request can hold a batch slot for minutes, which is why streaming matters (the user sees tokens while the request runs) and why max output tokens, timeouts, and cancellation are serving parameters, not product details.

### Overload turns a slow system into a dead one

The failure mode is a positive feedback loop ([SRE: Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/)):

1. Load rises; the queue grows; latency rises.
2. Clients time out and retry. Retries are extra load.
3. The queue grows faster; memory for queued requests grows; the process OOMs or thrashes.
4. The replica dies; its share of traffic moves to the survivors, which are now more loaded.
5. Repeat until the whole service is down.

Retries multiply. AWS's [Timeouts, retries, and backoff with jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/) gives the arithmetic: a five-deep call stack with three retries at each layer can put `3^5 = 243×` the load on the last hop exactly when it is failing.

The defenses, in order of how fast they act:

- **Bound the queue.** A queue that can grow without limit is a memory leak with extra steps. Reject when full, with `429` and `Retry-After`.
- **Admission control and quotas.** Per-tenant limits, token budgets (not request counts), priority classes. Google's SRE book describes per-customer limits in CPU-seconds per second and four criticality levels (`CRITICAL_PLUS`, `CRITICAL`, `SHEDDABLE_PLUS`, `SHEDDABLE`); reject low criticality first.
- **Load shedding and graceful degradation.** Serve a smaller model, a cached answer, a shorter answer, or an honest error. A degraded answer beats a timeout.
- **Retry budgets.** SRE's practice: at most 3 attempts per request, and retries under 10% of a client's total requests. This caps the retry amplification at about 1.1×.
- **Backoff with jitter.** Exponential backoff alone synchronizes clients; full jitter spreads them ([AWS](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/)).
- **Timeouts and deadline propagation.** Every hop gets a deadline, and a request past its deadline is dropped rather than finished. Otherwise the server does work nobody will read.
- **Circuit breakers.** Stop calling a failing dependency for a while ([Martin Fowler](https://martinfowler.com/bliki/CircuitBreaker.html), [Azure pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/circuit-breaker)).
- **Adaptive client throttling.** Clients self-limit when a large fraction of recent requests were rejected ([SRE](https://sre.google/sre-book/handling-overload/)).

The SRE book's summary is the design principle: a well-behaved backend should keep serving at its provisioned rate, and reject the rest gracefully, even at 2× or 10× its capacity. It should not fall over.

<figure class="dg">
<svg viewBox="0 0 520 340" role="img" aria-label="Left: fan-out makes the tail common. With one backend 1 percent of requests are slow; with 10 backends 9.6 percent; with 100 backends 63 percent, because 1 minus 0.99 to the N. Right: a retry chain five layers deep with three retries at each layer multiplies load by 3 to the 5, which is 243 times, on the last hop.">
<defs><marker id="r476d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Two multipliers that turn a small failure into an outage</text>
<text class="s" x="16" y="48">fan-out makes the tail common</text>
<text class="s mono" x="16" y="76">1 call</text>
<rect class="bxa" x="90" y="62" width="3" height="18"/>
<text class="s" x="100" y="76">1% slow</text>
<text class="s mono" x="16" y="106">10 calls</text>
<rect class="bxa" x="90" y="92" width="23" height="18"/>
<text class="s" x="120" y="106">9.6%</text>
<text class="s mono" x="16" y="136">100 calls</text>
<rect class="bxa" x="90" y="122" width="151" height="18"/>
<text class="s" x="248" y="136">63%</text>
<text class="s mono m" x="16" y="166">1 − 0.99^N</text>
<text class="s m" x="16" y="190">the p99 of one backend becomes</text>
<text class="s m" x="16" y="206">the median of 100.</text>
<line class="gr" x1="260" y1="36" x2="260" y2="330"/>
<text class="s" x="276" y="48">retries multiply the load</text>
<rect class="bx" x="300" y="56" width="120" height="26" rx="4"/>
<text class="s" x="360" y="74" text-anchor="middle">client</text>
<rect class="bx" x="300" y="92" width="120" height="26" rx="4"/>
<text class="s" x="360" y="110" text-anchor="middle">service A</text>
<rect class="bx" x="300" y="128" width="120" height="26" rx="4"/>
<text class="s" x="360" y="146" text-anchor="middle">service B</text>
<rect class="bx" x="300" y="164" width="120" height="26" rx="4"/>
<text class="s" x="360" y="182" text-anchor="middle">service C</text>
<rect class="bx" x="300" y="200" width="120" height="26" rx="4"/>
<text class="s" x="360" y="218" text-anchor="middle">service D</text>
<rect class="bx" x="300" y="236" width="120" height="26" rx="4"/>
<text class="s" x="360" y="254" text-anchor="middle">service E</text>
<rect class="bxw" x="300" y="272" width="120" height="26" rx="4"/>
<text class="s" x="360" y="290" text-anchor="middle">database</text>
<path class="lw" d="M360,82 V90" marker-end="url(#r476d4a)"/>
<path class="lw" d="M360,118 V126" marker-end="url(#r476d4a)"/>
<path class="lw" d="M360,154 V162" marker-end="url(#r476d4a)"/>
<path class="lw" d="M360,190 V198" marker-end="url(#r476d4a)"/>
<path class="lw" d="M360,226 V234" marker-end="url(#r476d4a)"/>
<path class="lw" d="M360,262 V270" marker-end="url(#r476d4a)"/>
<text class="s wa" x="430" y="105">×3</text>
<text class="s wa" x="430" y="141">×3</text>
<text class="s wa" x="430" y="177">×3</text>
<text class="s wa" x="430" y="213">×3</text>
<text class="s wa" x="430" y="249">×3</text>
<text class="s wa" x="430" y="285">×3</text>
<text class="s wa" x="276" y="318">3^5 = 243× at the last hop</text>
</svg>
<figcaption>Left: a 1% slow backend becomes a 63% slow request when 100 of them are needed. Right: five layers with three retries each multiply load 243-fold on the database they are all retrying against.</figcaption>
</figure>

Practical overload rules:

- Reject early rather than serve late. A 429 in 2 ms is cheaper than a timeout in 30 s for both sides.
- Make retries idempotent or don't retry. Generation requests with side effects (saving a conversation, charging a token count) need an idempotency key.
- Retry at one layer, not every layer. Otherwise the multipliers compose.
- Give batch work a lower criticality than interactive work, and its own pool if it can starve the interactive one.
- Load-shed before OOM. Once the process is swapping or the GPU is out of memory, it cannot serve anyone.

## 4. Memory is the bottleneck (especially for LLMs)

For a classic model, serving cost is mostly FLOPs. For a transformer LLM, decoding is mostly memory: each generated token reads all the weights and the whole KV cache, and does very little math per byte read. The arithmetic intensity is low, so the GPU sits waiting on HBM bandwidth. This is why batch size is so valuable: one weight read serves many requests. And why memory capacity, not compute, caps the batch.

The KV cache is the memory that grows with use. For a transformer with `L` layers, `H_kv` key/value heads, head dimension `d`, and `b` bytes per element, each token costs:

```
per token = 2 (K and V) × L × H_kv × d × b
```

For LLaMA-13B in FP16 (40 layers, 40 heads, d = 128, 2 bytes):

```
2 × 40 × 40 × 128 × 2 B = 819,200 B ≈ 0.8 MB per token
2,048 tokens          ≈ 1.7 GB for one sequence
```

That matches vLLM's published figure of "up to 1.7 GB for a single sequence in LLaMA-13B" ([vLLM blog](https://blog.vllm.ai/2023/06/20/vllm.html)). A 13B model in FP16 is 26 GB of weights. On an 80 GB GPU that leaves about 54 GB for KV cache, activations, and fragmentation. 54 GB is 32 sequences at 2k tokens, or 4 sequences at 16k tokens, or one at 64k. Long context is expensive in a way that is easy to underestimate: ten 32k-token requests need about 268 GB of KV cache, which does not fit on one GPU at all.

Modern models use grouped-query attention (fewer KV heads than query heads), which divides this by 4-8, and KV quantization divides it by 2-4 more. The formula still governs the design: batch × context × bytes per token must fit.

<figure class="dg">
<svg viewBox="0 0 520 330" role="img" aria-label="KV cache per token is 2 times layers times KV heads times head dimension times bytes. For LLaMA-13B that is 819,200 bytes, about 0.8 MB. One 2k-token sequence is 1.7 GB. An 80 GB GPU with 26 GB of FP16 weights leaves 54 GB for KV, which is 32 sequences at 2k tokens, or 4 at 16k, or one at 64k. Naive allocators waste 60 to 80 percent; paging cuts waste below 4 percent.">
<text class="h" x="16" y="22">KV cache: the memory that decides the batch</text>
<text class="s mono" x="16" y="48">per token = 2 × layers × kv heads × head dim × bytes</text>
<text class="s" x="16" y="68">LLaMA-13B: 2 × 40 × 40 × 128 × 2 B = 819,200 B ≈ 0.8 MB</text>
<text class="s m" x="16" y="96">one 2k-token sequence = 1.7 GB</text>
<rect class="bxa" x="16" y="104" width="122" height="30"/>
<rect class="bx" x="138" y="104" width="122" height="30"/>
<rect class="bxa" x="260" y="104" width="122" height="30"/>
<rect class="bx" x="382" y="104" width="122" height="30"/>
<text class="s" x="77" y="123" text-anchor="middle">512 tok</text>
<text class="s" x="199" y="123" text-anchor="middle">512 tok</text>
<text class="s" x="321" y="123" text-anchor="middle">512 tok</text>
<text class="s" x="443" y="123" text-anchor="middle">512 tok</text>
<text class="s m" x="16" y="152">0.42 GB each</text>
<text class="s m" x="16" y="184">one 80 GB GPU</text>
<rect class="bx" x="16" y="194" width="159" height="40"/>
<rect class="bxo" x="175" y="194" width="329" height="40"/>
<text class="s" x="95" y="219" text-anchor="middle">weights 26 GB</text>
<text class="s" x="339" y="219" text-anchor="middle">KV cache 54 GB</text>
<text class="s m" x="16" y="256">32 sequences × 2k tokens</text>
<text class="s m" x="16" y="276">or 4 sequences × 16k tokens</text>
<text class="s m" x="16" y="296">or 1 sequence × 64k tokens</text>
<text class="s wa" x="16" y="322">naive allocators waste 60-80%; paging cuts it to under 4%</text>
</svg>
<figcaption>The batch is limited by KV bytes, not by GPU FLOPs: every extra concurrent request or extra token of context takes a slice of the same 54 GB.</figcaption>
</figure>

### What the memory pressure does to a server

- **OOM kills.** A long prompt arrives, KV grows, the process dies, the replica restarts cold. A crash loop under load is a serving outage, not a bug report.
- **Fragmentation.** Naive KV allocation reserves `max_model_len` per request and fragments the rest. PagedAttention maps logical blocks to physical blocks like OS pages; the vLLM paper reports existing systems wasting 60-80% of KV memory, and PagedAttention under 4%, yielding 2-4× throughput at the same latency ([paper](https://arxiv.org/abs/2309.06180)).
- **Preemption.** When memory runs out, the scheduler must drop or pause requests: swap KV to CPU (slow) or recompute (waste). vLLM V1 defaults to recompute ([docs](https://docs.vllm.ai/en/latest/configuration/optimization.html)).
- **Sharing.** Prefix caching lets many requests share the same system prompt's blocks; copy-on-write handles divergence. SGLang, with its RadixAttention prefix reuse, reported up to 6.4× throughput over prior systems across several workloads ([SGLang](https://arxiv.org/abs/2312.07104)). Cache hit rate is a first-class serving metric.
- **Offloading.** KV can spill to CPU/DRAM/SSD and be shared across engines. LMCache does prefix reuse and prefill-decode transfer ([LMCache](https://arxiv.org/abs/2510.09665)); Mooncake uses the cluster's CPU, DRAM and SSD as a disaggregated KV cache and reports up to 525% throughput in simulation and 75% more real requests at Kimi ([Mooncake](https://arxiv.org/abs/2407.00079)).
- **Neighbors.** On a shared GPU, one tenant's long contexts evict another's cache. Capacity is not isolation.

## 5. Scheduling: prefill and decode are two different machines

An LLM request has two phases with opposite hardware profiles:

- **Prefill**: process the whole prompt in parallel. Big matrix multiplies, high arithmetic intensity, GPU compute bound. Produces the first token. Sets TTFT.
- **Decode**: generate one token at a time, autoregressively. Each step reads all weights and KV, does one token of math per request. Memory-bandwidth bound, compute idle. Sets TPOT.

Running them together in one batch is the classic interference: a long prefill stalls every decode in the batch (a latency spike for everyone), while decodes waste compute that the prefill could use. The scheduler is where this trade is made.

**Continuous batching** ([Orca, OSDI'22](https://www.usenix.org/conference/osdi22/presentation/yu)) changed the unit of scheduling from request to iteration: after every forward pass, finished requests leave and new ones join. The batch is never waiting for the longest request to finish. It is the single biggest throughput win for generative serving, and it is why a naive web framework around a model wastes most of the GPU.

**Chunked prefill** ([Sarathi-Serve](https://arxiv.org/abs/2403.02310)) splits a long prompt into fixed-size chunks and mixes them into decode batches, so a huge prompt never monopolizes a step. vLLM enables chunked prefill by default in V1, "whenever possible", and describes it as balancing "compute-bound (prefill) and memory-bound (decode)" operations ([vLLM docs](https://docs.vllm.ai/en/latest/configuration/optimization.html)).

**Disaggregation** goes further: put prefill and decode on different GPUs or pools, each sized and parallelized for its own profile. DistServe reports serving 7.4× more requests, or meeting 12.6× tighter SLOs, than the state of the art while staying within latency constraints for over 90% of requests ([DistServe](https://arxiv.org/abs/2401.09670)). Splitwise makes the same split for hardware efficiency, since decode can run on cheaper, lower-power accelerators ([Splitwise](https://arxiv.org/abs/2311.18677)). The price is moving KV cache between pools over the network, plus a more complex router and more failure modes. Mooncake, llm-d and NVIDIA Dynamo are all built around this idea at cluster level.

<figure class="dg">
<svg viewBox="0 0 520 330" role="img" aria-label="Prefill runs a 2k-token prompt through one big matmul and is compute-bound; decode reads all weights and KV for one token and is memory-bound. A timeline shows three requests over eight engine steps: request A prefills then decodes, B joins with a prefill split into two chunks, C joins later. Each step is a batch mixing prefill chunks and decodes.">
<defs><marker id="r476d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Prefill fills the GPU; decode waits on memory</text>
<text class="s" x="16" y="48">prefill (the prompt)</text>
<rect class="bx" x="16" y="58" width="96" height="40" rx="5"/>
<text class="s" x="64" y="82" text-anchor="middle">2k tokens</text>
<path class="la" d="M112,78 H128" marker-end="url(#r476d3a)"/>
<rect class="bxa" x="130" y="58" width="102" height="40" rx="5"/>
<text class="s" x="181" y="82" text-anchor="middle">big matmul</text>
<text class="s m" x="16" y="118">compute-bound: math units busy</text>
<text class="s ac" x="16" y="136">sets TTFT</text>
<text class="s" x="270" y="48">decode (one token)</text>
<rect class="bx" x="270" y="58" width="76" height="40" rx="5"/>
<text class="s" x="308" y="82" text-anchor="middle">1 token</text>
<path class="la" d="M346,78 H362" marker-end="url(#r476d3a)"/>
<rect class="bxa" x="364" y="58" width="138" height="40" rx="5"/>
<text class="s" x="433" y="74" text-anchor="middle">read all weights</text>
<text class="s" x="433" y="90" text-anchor="middle">+ KV cache</text>
<text class="s m" x="270" y="118">memory-bound: bandwidth busy</text>
<text class="s ac" x="270" y="136">sets TPOT</text>
<line class="gr" x1="16" y1="152" x2="504" y2="152"/>
<text class="s" x="16" y="174">continuous batching: each column is one engine step</text>
<text class="s m" x="88" y="198" text-anchor="end">A</text>
<text class="s m" x="88" y="226" text-anchor="end">B</text>
<text class="s m" x="88" y="254" text-anchor="end">C</text>
<rect class="bxa" x="96" y="180" width="42" height="24"/>
<text class="s" x="117" y="197" text-anchor="middle">P</text>
<rect class="bxo" x="142" y="180" width="42" height="24"/>
<text class="s" x="163" y="197" text-anchor="middle">D</text>
<rect class="bxo" x="188" y="180" width="42" height="24"/>
<text class="s" x="209" y="197" text-anchor="middle">D</text>
<rect class="bxo" x="234" y="180" width="42" height="24"/>
<text class="s" x="255" y="197" text-anchor="middle">D</text>
<rect class="bxo" x="280" y="180" width="42" height="24"/>
<text class="s" x="301" y="197" text-anchor="middle">D</text>
<rect class="bxo" x="326" y="180" width="42" height="24"/>
<text class="s" x="347" y="197" text-anchor="middle">D</text>
<rect class="bxo" x="372" y="180" width="42" height="24"/>
<text class="s" x="393" y="197" text-anchor="middle">D</text>
<rect class="bxa" x="188" y="208" width="42" height="24"/>
<text class="s" x="209" y="225" text-anchor="middle">P</text>
<rect class="bxa" x="234" y="208" width="42" height="24"/>
<text class="s" x="255" y="225" text-anchor="middle">P</text>
<rect class="bxo" x="280" y="208" width="42" height="24"/>
<text class="s" x="301" y="225" text-anchor="middle">D</text>
<rect class="bxo" x="326" y="208" width="42" height="24"/>
<text class="s" x="347" y="225" text-anchor="middle">D</text>
<rect class="bxo" x="372" y="208" width="42" height="24"/>
<text class="s" x="393" y="225" text-anchor="middle">D</text>
<rect class="bxa" x="280" y="236" width="42" height="24"/>
<text class="s" x="301" y="253" text-anchor="middle">P</text>
<rect class="bxo" x="326" y="236" width="42" height="24"/>
<text class="s" x="347" y="253" text-anchor="middle">D</text>
<rect class="bxo" x="372" y="236" width="42" height="24"/>
<text class="s" x="393" y="253" text-anchor="middle">D</text>
<text class="s m" x="16" y="286">P = prefill chunk (compute-heavy)</text>
<text class="s m" x="16" y="304">D = decode token (memory-heavy)</text>
<text class="s ok" x="16" y="324">chunked prefill lets P and D share a step</text>
</svg>
<figcaption>Same GPU, two workloads. Continuous batching refills the batch every step; chunked prefill stops one long prompt from freezing everyone else's decode.</figcaption>
</figure>

Other scheduling knobs and their failure modes:

- **Fairness.** A 100k-token prompt can starve short requests for minutes. Use per-tenant queues, priorities, aging, or token-based round robin.
- **Preemption.** Under memory pressure the scheduler evicts requests; those users see a stall. Preemption rate is a health metric.
- **Speculative decoding.** A small draft model proposes tokens, the big model verifies them in one pass ([Leviathan et al.](https://arxiv.org/abs/2211.17192)). It trades extra compute for lower latency per token; the gain depends on the acceptance rate and on how saturated the target model already is, because draft and verify work compete with useful work at large batch sizes.
- **Cache-aware routing.** If many requests share a prefix, send them to the replica that already has it. llm-d reports 3× output throughput and 2× faster TTFT with prefix-cache-aware routing versus round-robin on Llama 3.1 70B, and 40% lower TTFT and ITL with predicted-latency scheduling ([llm-d](https://llm-d.ai/)). These are vendor benchmarks, but the direction is sound: round-robin ignores both load and cache locality.

## 6. Cold starts and autoscaling lag

Serving has a clock problem: the resource you need takes minutes to become useful, and the traffic spike that needs it lasts seconds.

A GPU model replica's cold start includes, roughly in order:

1. Schedule the pod and pull the image (a CUDA image can be many GB; a model image more).
2. Start the process and initialize CUDA.
3. Load the weights from disk or network into GPU memory (tens to hundreds of GB).
4. Compile kernels and capture CUDA graphs.
5. Warm up (a few dummy batches so the first real request does not pay for lazy initialization).
6. Pass readiness and start receiving traffic.

vLLM exposes the trade directly: optimization levels `-O0` to `-O3` trade startup time for steady-state performance, and `--enforce-eager` "skips both compilation and CUDA-graph capture for the fastest possible startup, at the cost of steady-state decode performance" ([vLLM docs](https://docs.vllm.ai/en/latest/configuration/optimization.html)). It also has a compile cache (`VLLM_CACHE_ROOT`) that can be baked into the image. Startup is a tunable, not a constant.

The autoscaler adds its own lag on top:

- **Metrics lag.** Kubernetes HPA syncs every ~15 s by default (KEDA's docs call it "usually 15s"), and it acts on the latest metric with a 10% tolerance: changes within 10% of the target are ignored ([HPA docs](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)).
- **Decision lag.** Scale-up and scale-down policies, stabilization windows (5 minutes default for scale-down), and flapping protection.
- **Provisioning lag.** If no GPU node is free, the cluster autoscaler has to get one: minutes, if quota exists at all.
- **Model lag.** The steps above.
- **Knative-style serverless** adds scale-to-zero: with no traffic, there is no warm model, so the first request pays a cold start. Knative lets you set `min-scale` to keep a replica warm, at the cost of running it idle ([Knative autoscaling docs](https://knative.dev/docs/serving/autoscaling/)).

The consequence: autoscaling is a safety net for sustained load, not a defense against a spike. You need either headroom (run at 50-70% so a burst fits), pre-warming (predictable traffic, scheduled scale-up), or load shedding (the only thing that acts in milliseconds). For GPU workloads, the honest default is a warm minimum and a queue with a limit.

What to scale on matters as much as when:

- CPU utilization is a poor proxy: a GPU decode loop can saturate memory bandwidth at low CPU.
- GPU utilization is a trap: 100% can mean "saturated and fast" or "thrashing at max batch with terrible latency".
- Better signals: waiting requests, queue time, KV cache utilization, tokens in flight, TTFT p95. vLLM exports all of these (`vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`, `vllm:time_to_first_token_seconds`, `vllm:request_queue_time_seconds`, among others) ([vLLM metrics](https://docs.vllm.ai/en/latest/usage/metrics.html)).
- Scale up fast, scale down slow. A scale-down that kills a replica mid-request loses the request and its KV cache; use graceful drain and a long stabilization window.

<figure class="dg">
<svg viewBox="0 0 520 310" role="img" aria-label="A traffic spike at ten seconds is followed by a fifteen-second metrics window, twenty seconds to pull the image, fifty seconds to load weights and thirty seconds to compile and warm up. The replica is ready at about 125 seconds; in the meantime requests queue or are shed.">
<defs><marker id="r476d5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r476d5b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">A spike arrives in seconds; a new replica takes minutes</text>
<line class="ln" x1="100" y1="70" x2="500" y2="70" marker-end="url(#r476d5a)"/>
<text class="s m" x="100" y="88">0 s</text>
<text class="s m" x="186" y="88">30</text>
<text class="s m" x="271" y="88">60</text>
<text class="s m" x="357" y="88">90</text>
<text class="s m" x="443" y="88">120</text>
<path class="la" d="M100,64 H129 V30 H457 V64" marker-end="url(#r476d5a)"/>
<text class="s ac" x="300" y="44" text-anchor="middle">traffic</text>
<text class="s wa" x="300" y="106" text-anchor="middle">queue grows here, or shed</text>
<line class="lw dash" x1="129" y1="70" x2="129" y2="250" marker-end="url(#r476d5b)"/>
<line class="lo dash" x1="457" y1="70" x2="457" y2="250"/>
<text class="s" x="16" y="128">autoscaler</text>
<rect class="bxw" x="143" y="114" width="28" height="20"/>
<text class="s m" x="177" y="129">sees the spike 15 s later</text>
<text class="s" x="16" y="158">pull image</text>
<rect class="bxw" x="171" y="144" width="58" height="20"/>
<text class="s m" x="235" y="159">20 s</text>
<text class="s" x="16" y="188">load weights</text>
<rect class="bxw" x="229" y="174" width="142" height="20"/>
<text class="s m" x="377" y="189">50 s</text>
<text class="s" x="16" y="218">compile + warm up</text>
<rect class="bxw" x="371" y="204" width="86" height="20"/>
<text class="s m" x="463" y="219">30 s</text>
<text class="s ok" x="457" y="264" text-anchor="middle">ready</text>
<text class="s m" x="16" y="278">Example timings, not a law: a big model on a busy cluster is worse.</text>
<text class="s" x="16" y="298">Keep warm capacity, pre-warm on schedule, or shed load fast.</text>
</svg>
<figcaption>The spike is over before the replica is ready. Autoscaling covers sustained load; a bounded queue covers the gap.</figcaption>
</figure>

## 7. Autoscaling is not a solved problem

Beyond lag, GPU autoscaling has structural difficulties:

- **Granularity.** You scale in whole replicas, and one replica may be 8 GPUs (tensor parallel). Doubling means 8 more GPUs, if they exist. Bin-packing and gang scheduling become the real constraint.
- **Scarcity.** GPU capacity is not elastic the way CPU is. Nodes may be unavailable, quotas may block, and spot instances can be reclaimed under you. Spot is cheap until the interruption lands on your largest model.
- **Cost of idle.** A warm GPU costs dollars per hour doing nothing. Scale-to-zero saves that but reintroduces cold starts. The right answer depends on traffic shape: constant traffic wants a warm floor; spiky traffic wants a queue and a cheaper model for overflow.
- **Multi-model.** Serving 20 models on a shared pool is a bin-packing problem with model loads as jobs and memory as the bin. Triton's concurrent model execution exists exactly for this ([Triton](https://github.com/triton-inference-server/server)). MIG partitions one GPU into isolated slices for hard isolation.
- **Heterogeneity.** Different GPU types, quantization support, and driver versions mean a request may only be servable by a subset of replicas. The router has to know.

The practical pattern is layered: a queue at the edge, a warm pool for the baseline, HPA/KEDA for sustained growth on queue-derived metrics, and a cluster autoscaler for nodes, with load shedding as the backstop.

## 8. Reliability: failure modes and rollouts

### The failure catalog

Serving failures are rarely "the model is wrong". They are:

- **Resource death**: OOM kill (KV growth, a leak, a huge prompt), GPU Xid errors, ECC faults, a fallen-off-the-bus GPU, disk full from weights or logs, host memory pressure.
- **Scheduling death**: node eviction (memory/disk pressure), spot reclaim, preemption, a stuck pod in `ContainerCreating`, image pull failures, GPU device plugin hiccups ([Kubernetes node-pressure eviction](https://kubernetes.io/docs/concepts/scheduling-eviction/node-pressure-eviction/)).
- **Distributed death**: NCCL timeouts, one rank dying in tensor parallel (the whole replica is gone), network partition between prefill and decode pools.
- **Application death**: a bad model artifact, tokenizer mismatch, a prompt template change, NaN logits (vLLM counts `corrupted_requests`), an infinite generation loop, a client that disconnects and leaves work running.
- **Load death**: the retry storm and cascading failure above.
- **Silent death**: everything is green but the answers are wrong (section 9).

### Health checks

Kubernetes distinguishes three probes for a reason ([Kubernetes docs](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/)):

- **Startup probe**: give a slow-loading model a long budget before liveness starts counting. Without it, a 3-minute model load looks like a crash loop.
- **Liveness probe**: is the process alive? It must not check "is the model busy". A liveness probe that fails under load restarts the only thing that was working.
- **Readiness probe**: can this replica serve right now? It should fail during model loading and during warmup, and pass only when a real request would work. Getting this wrong sends traffic to a half-loaded process, which is worse than no replica.

Also: `terminationGracePeriodSeconds`, a `preStop` sleep for endpoint propagation, and a SIGTERM handler that stops accepting, finishes or rejects in-flight requests, and exits. Abrupt kills lose requests and poison caches.

### Rollouts

Changing a model is a deployment like any other, except the artifact is huge, the new version may need the same GPU twice, and rollback has the same cost.

- **Rolling update**: replace replicas gradually. Needs surge capacity (extra GPUs) and readiness gates, otherwise traffic hits unready replicas.
- **Blue-green**: run both versions, switch traffic when green is healthy, keep blue for instant rollback. Costs 2× capacity during the switch. Martin Fowler's [BlueGreenDeployment](https://martinfowler.com/bliki/BlueGreenDeployment.html) is the canonical description.
- **Canary**: send a small slice of traffic to the new version, compare SLOs and quality metrics, then ramp. Fowler's [CanaryRelease](https://martinfowler.com/bliki/CanaryRelease.html). For models, the canary must compare *quality*, not just errors and latency: a canary that is fast and wrong passes a latency check.
- **Shadow**: mirror production traffic to the new version, log its answers, don't show them. Double compute, zero user risk; good for comparing outputs before a canary. The mirror must be async and must not double side effects.
- **A/B**: split real users, measure a business metric. Slower to conclude, but it measures what you actually care about.

For big models, the surge capacity often does not exist. Then the honest choice is roll-forward with a tested rollback artifact, or a small canary pool with the rest of the fleet idle-swapped, or a smaller model as a fallback while the big one loads.

<figure class="dg">
<svg viewBox="0 0 520 340" role="img" aria-label="Four rollout patterns. Rolling replaces old replicas with new ones gradually and needs surge capacity. Blue-green runs a warm green copy and switches traffic at once, at twice the cost. Canary sends 5 percent, then 25, then 100. Shadow mirrors traffic to a copy that users never see.">
<text class="h" x="16" y="22">Four ways to change the model without an outage</text>
<text class="s" x="16" y="56">rolling</text>
<rect class="bx" x="120" y="40" width="95" height="24"/>
<rect class="bx" x="215" y="40" width="95" height="24"/>
<rect class="bxa" x="310" y="40" width="95" height="24"/>
<rect class="bxa" x="405" y="40" width="95" height="24"/>
<text class="s" x="167" y="56" text-anchor="middle">old</text>
<text class="s" x="262" y="56" text-anchor="middle">old</text>
<text class="s" x="357" y="56" text-anchor="middle">new</text>
<text class="s" x="452" y="56" text-anchor="middle">new</text>
<text class="s m" x="120" y="80">needs surge GPUs; readiness gates are the safety</text>
<text class="s" x="16" y="126">blue-green</text>
<rect class="bx" x="120" y="110" width="190" height="24"/>
<rect class="bxo" x="310" y="110" width="190" height="24"/>
<text class="s" x="215" y="126" text-anchor="middle">blue 100%</text>
<text class="s" x="405" y="126" text-anchor="middle">green warm</text>
<path class="la" d="M310,146 V158 H405 V138" marker-end="url(#r476d6a)"/>
<text class="s ac" x="357" y="174" text-anchor="middle">switch, instant rollback</text>
<text class="s m" x="120" y="174">costs 2× while both run</text>
<text class="s" x="16" y="206">canary</text>
<rect class="bxa" x="120" y="190" width="38" height="24"/>
<rect class="bxa" x="158" y="190" width="76" height="24"/>
<rect class="bxa" x="234" y="190" width="266" height="24"/>
<text class="s" x="139" y="206" text-anchor="middle">5%</text>
<text class="s" x="196" y="206" text-anchor="middle">25%</text>
<text class="s" x="367" y="206" text-anchor="middle">100%</text>
<text class="s m" x="120" y="230">compare quality and SLOs at every step</text>
<text class="s" x="16" y="276">shadow</text>
<rect class="bx" x="120" y="260" width="380" height="24"/>
<text class="s" x="310" y="276" text-anchor="middle">users get the live model</text>
<rect class="bx dash" x="120" y="292" width="380" height="20"/>
<text class="s m" x="310" y="306" text-anchor="middle">a copy answers production traffic, logged only</text>
<defs><marker id="r476d6a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>They trade cost, risk, and speed differently: rolling is cheapest, blue-green rolls back fastest, canary catches bad models, shadow catches them without exposing users.</figcaption>
</figure>

## 9. Correctness: the silent failures

A crash pages you. A wrong answer does not. Serving correctness problems come from the seams between the training code and the serving code:

- **Training-serving skew.** The online feature computation differs from the offline one: a different window, a different join, a default value, a unit, a timezone. The model sees inputs it never saw in training and its metrics silently drop. Feature stores exist to compute one definition both ways and serve online with point-in-time correctness ([Feast](https://docs.feast.dev/)).
- **Preprocessing drift.** Image resize interpolation, normalization constants, tokenizer version, chat template, truncation side, padding. A wrong chat template can cost more accuracy than a smaller model.
- **Serialization drift.** The served artifact is stale, or exported with a different opset, or trained after the export. Version the artifact by hash and refuse to serve unregistered versions.
- **Quantization loss.** FP16 is close to free; INT8/FP8 is usually small; 4-bit can lose on specific tasks (math, long context, rare languages). Evaluate the quantized artifact on the real task, not perplexity alone.
- **Non-determinism.** Sampling is random by design, but batching can also change results through kernel selection and reduction order. Test batch invariance: the same request in different batch shapes should give the same answer (up to sampling seed).
- **Prompt and config changes.** The prompt template, system message, temperature, max tokens, and stop sequences are part of the model. Changing them is a model change and needs the same canary and evaluation.
- **Drift.** Inputs change (new products, new slang, new document formats), the world changes (concept drift), and the model's own outputs change future data (feedback loops). Monitor input distributions, output length, refusal rate, confidence, and a golden set of labelled cases ([Hidden Technical Debt](https://proceedings.neurips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html)).

The defense is boring and effective: a golden evaluation set that runs on every model/prompt/config change, a shadow or canary comparison in production, and dashboards for the distributions, not just the means.

## 10. Observability and cost

You cannot operate what you cannot see. The four golden signals ([SRE](https://sre.google/sre-book/monitoring-distributed-systems/)) still apply: latency, traffic, errors, saturation. For model serving, add:

- **Queue**: waiting requests, queue time, admission rejections. The earliest sign of overload.
- **Latency split**: TTFT, ITL/TPOT, end-to-end, per model and per tenant. p50/p95/p99, as histograms.
- **Saturation**: KV cache usage, running vs waiting sequences, preemptions, GPU memory, GPU utilization (with care), CPU for tokenization and preprocessing.
- **Quality**: prefix cache hit rate, output length, refusals, guardrail blocks, NaN/corrupted requests, canary scores.
- **Cost**: tokens in/out per request, GPU-seconds, cost per 1k requests, per tenant.

Prometheus histograms are the standard way to keep percentiles; averages of percentiles are wrong, and histogram quantiles are estimates, so choose bucket boundaries around your SLOs ([Prometheus practices](https://prometheus.io/docs/practices/histograms/)). Traces across gateway → model → tools → database explain *where* a slow request spent its time; OpenTelemetry is the vendor-neutral way to emit them ([OpenTelemetry](https://opentelemetry.io/docs/what-is-opentelemetry/)).

Logging prompts and completions is useful and dangerous: it is a PII reservoir, it can be huge, and it may be regulated. Sample, redact, set retention, and restrict access before you need to.

Alert on symptoms (SLO burn rate, error budget) rather than causes (CPU high). A pager that fires on GPU utilization will fire constantly and teach everyone to ignore it.

Cost deserves its own line because it is the constraint nobody puts in the SLO. GPU-hours dominate. The levers are utilization (batch, concurrency, right-sizing), the price of the hardware (spot for batch, smaller GPUs for small models), and the work done per request (shorter prompts, cached prefixes, smaller models where they suffice). The trap is that every latency win costs utilization and vice versa: cost per token and p99 are the two ends of one rope.

Back of the envelope: one GPU at $2/hour producing 1,000 output tokens/s costs `$2 / 3.6M tokens ≈ $0.56 per million tokens` at full utilization; at 25% utilization the same tokens cost $2.22 per million. Utilization is the whole difference.

## 11. Multi-tenancy, fairness, and abuse

One endpoint, many customers, wildly different costs. A 10-token classification and a 100k-token document summary hit the same queue. Without controls:

- **Head-of-line blocking**: long requests delay short ones.
- **Noisy neighbor**: one tenant's long contexts fill the KV cache and evict another's prefix cache.
- **Tragedy of the commons**: one tenant's retries or bulk jobs consume the shared quota.
- **Cost leakage**: nobody knows which tenant burned the GPU.

Controls: per-tenant token-bucket quotas (tokens, not requests, because cost scales with tokens), concurrency caps, priority classes, fair queueing that accounts for tokens served rather than requests served, and hard isolation (separate replicas or MIG slices) for tenants who will pay for it. Route by prefix-cache locality only within a tenant's own cache, or you leak one tenant's context into another's latency.

Abuse is the other side: input length caps, rate limits, prompt-injection defenses, output moderation, and the [OWASP LLM Top 10](https://genai.owasp.org/llm-top-10/) as a checklist. Guardrails cost latency; decide which run inline (cheap classifiers) and which run after (deep checks, human review), and whether they fail open or closed.

## 12. Edge and batch are different challenges

**Edge** (phone, camera, car) removes the network and adds constraints: limited memory, battery, thermal throttling, no GPU, heterogeneous chips. You quantize and distill, export to the platform's runtime (LiteRT/TFLite, Core ML, ONNX Runtime), and accept a smaller model. Updates are slow, observability is weak, and debugging happens on real devices because simulators lie. Most real deployments are hybrid: a small model on device for the common case, a cloud call for the hard case.

**Batch** (offline scoring) has the opposite profile: no user waiting, throughput is king, and you can use the whole GPU with huge batches. Its challenges are different: scheduling a big job, checkpointing and resuming, idempotency and deduplication, freshness (stale predictions), skew between the batch features and the online features, and cost of storage. Batch is also the right home for work that does not need to be online, which is a large fraction of real ML.

**Streaming** (Kafka, events) adds ordering, exactly-once semantics, state, backpressure, and replay. The model becomes one operator in a dataflow, and its latency is hidden inside the pipeline's consumer lag.

## 13. A checklist for a serving system

Before launch:

- [ ] SLIs defined and measured: TTFT, TPOT/ITL, error rate, goodput. SLOs and an error budget.
- [ ] A load test with a realistic mix (prompt and output length distribution, not a constant), open-loop (constant arrival rate), and a report of latency vs concurrency.
- [ ] Capacity: measured tokens/s at the target latency, 30-40% headroom, a plan for 2× and 10×.
- [ ] Bounded queues, admission control, `429` with `Retry-After`, per-tenant quotas, retry budgets, timeouts, backoff with jitter.
- [ ] KV memory budget: max context, max sequences, prefix caching, preemption behavior, OOM handling.
- [ ] Startup and readiness probes that reflect model loading, and a graceful shutdown path.
- [ ] Warm floor for latency-sensitive traffic; autoscaling on queue/KV/TTFT, with a stabilization window.
- [ ] Versioned artifacts: weights, tokenizer, prompt template, adapter, decoding config, container. Immutable and recorded in responses.
- [ ] Rollout plan: canary with quality checks, shadow where possible, tested rollback, and the capacity to run two versions.
- [ ] Golden evaluation set, drift dashboards, and an on-call runbook with the top failure modes.
- [ ] Dashboards and burn-rate alerts; traces; PII-safe logs.
- [ ] Cost per request and per tenant; a utilization target.

During an incident, ask in this order: is it load (queue, retries, a tenant), a resource (OOM, GPU, disk, node), a change (model, prompt, config, infra), a dependency (network, DB, another service), or data (a weird input distribution)? Most serving incidents are one of those five and the fastest fix is shedding, rolling back, or restarting a replica, in that order.

## 14. The one-paragraph summary

Serving is a real-time system built around an expensive, stateful, slow-to-start resource. Its central tensions are latency vs throughput vs cost, memory vs batch size, and freshness vs reliability. The tools that actually work are boring: explicit SLOs, bounded queues, backpressure and load shedding, warm capacity, versioned artifacts, canaries, and dashboards that show the tail instead of the mean. The mistakes that actually happen are equally boring: unbounded queues, retry storms, autoscaling that cannot keep up, memory that was not budgeted, and a model that silently changed.
