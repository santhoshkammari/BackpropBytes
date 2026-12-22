# 498 — Latency optimization

**Part:** 12 MLOps > System Design & Optimization
**Status:** done
**Started:** 2026-12-22
**Method:** read primary sources (papers, vendor docs, SRE book) -> work the model -> notes -> figures

## What we are looking at

Latency optimization means making a request come back sooner, especially at the tail (p95/p99), without spending more accuracy, money or reliability than the service level objective (SLO) allows. It is not "make the model faster" in the abstract. It is: find the part of the request path that dominates the user-visible time, fix that, prove the fix with a distribution of measurements, and stop when the SLO is met.

The two things that make it hard:

1. **Latency is a distribution, not a number.** A mean of 100 ms can hide 1% of requests at 5 s. If a page fans out to ten backends, the 99th percentile of one backend becomes the median of the page ([Google SRE book, Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/)).
2. **Systems are shared.** Queueing, batching and retries couple requests to each other. An optimization that raises throughput can raise tail latency at the same time.

## The mental model: a pipeline behind a queue

Every inference request is a chain of stages, with a queue in front:

```
arrival -> [queue] -> tokenize/preprocess -> prefill -> decode x N -> postprocess -> response
             ^ waits because the server is busy        ^ service time
```

Total latency = **queue time + service time** (plus network). Service time is what profiling can shrink. Queue time is what utilization, batching and scheduling shrink. At high load, queue time dominates, which is why the same code can have p50 = 200 ms at 30% load and p99 = 4 s at 90% load.

Two laws cover most of the analysis:

- **Little's law:** `L = λW` (items in the system = arrival rate x time in system). If you know concurrency and throughput, you know latency: `W = L/λ`. A server with 40 requests in flight at 200 requests/s has 200 ms mean response time ([Little's law](https://en.wikipedia.org/wiki/Little%27s_law)).
- **The M/M/1 curve:** for a single server with utilization `ρ = λ/μ`, mean response time is `W = 1/(μ − λ) = (1/μ)/(1 − ρ)`. At 50% utilization you wait 2x the service time; at 90%, 10x; at 99%, 100x ([M/M/1 queue](https://en.wikipedia.org/wiki/M/M/1_queue)). Real systems have more servers and more variance, but the shape is universal: latency explodes near saturation.

<figure class="dg">
<svg viewBox="0 0 460 270" role="img" aria-label="Response time divided by service time against utilization for an M/M/1 queue, on a logarithmic y axis. At 50 percent utilization it is 2, at 80 percent it is 5, at 90 percent it is 10, and at 99 percent it is 100. The curve stays low for a long time and then turns almost vertical.">
<text class="h" x="20" y="24">Queueing: the last 10% of capacity costs you</text>
<line class="gr" x1="44" y1="228" x2="440" y2="228"/>
<line class="gr" x1="44" y1="48" x2="44" y2="228"/>
<text class="s m" x="44" y="248">0%</text>
<text class="s m" x="242" y="248" text-anchor="middle">50%</text>
<text class="s m" x="440" y="248" text-anchor="end">100%</text>
<text class="s m" x="44" y="262">utilization of the server</text>
<text class="s m" x="12" y="44">wait</text>
<text class="s m" x="12" y="60">÷ svc</text>
<text class="s m" x="12" y="76">(log)</text>
<path class="ln dash" d="M400,48 L400,228"/>
<path class="la" d="M44,228 L242,201 L361,165 L400,138 L420,111 L436,48"/>
<circle class="fa" cx="242" cy="201" r="3"/>
<circle class="fa" cx="361" cy="165" r="3"/>
<circle class="fa" cx="400" cy="138" r="3"/>
<circle class="fa" cx="436" cy="48" r="3"/>
<text class="s ac" x="250" y="215">50%: 2x</text>
<text class="s ac" x="370" y="180">80%: 5x</text>
<text class="s ac" x="392" y="130" text-anchor="end">90%: 10x</text>
<text class="s wa" x="430" y="44" text-anchor="end">99%: 100x</text>
<text class="s" x="150" y="100">keeping headroom is a</text>
<text class="s" x="150" y="118">latency decision, not waste</text>
</svg>
<figcaption>M/M/1: mean response time over service time is 1/(1−ρ), on a log y axis. Latency rises slowly, then almost vertically as the server saturates.</figcaption>
</figure>

### Measure the distribution, not the average

The SRE book is blunt about it: "Most metrics are better thought of as distributions rather than averages... A simple average can obscure these tail latencies, as well as changes in them" ([Service Level Objectives](https://sre.google/sre-book/service-level-objectives/)). The recommended instrumentation is a histogram with roughly exponential bucket boundaries (0–10 ms, 10–30 ms, 30–100 ms, 100–300 ms, ...), so the tail is visible without storing every request ([Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/)).

For an ML service, report at least:

| Metric | Meaning | Why it matters |
|---|---|---|
| p50 | typical request | what most users feel |
| p95 / p99 | tail | what SLOs and alerts use; the angry users |
| TTFT | time to first token | perceived responsiveness of streaming UIs |
| ITL / TPOT | inter-token latency / time per output token | reading speed once streaming starts |
| Throughput | requests or tokens per second | capacity and cost |
| Goodput | requests completed **within SLO** per second | the only throughput that counts |

TTFT and ITL are different targets and often trade against each other: vLLM's tuning guide says a smaller `max_num_batched_tokens` (e.g. 2048) gives better ITL, a larger one gives better TTFT, and >8192 is recommended for throughput on smaller models ([vLLM optimization docs](https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md)).

**Goodput** is the metric that keeps you honest under overload: AWS's load-shedding article describes keeping goodput high as offered load grows, and notes that shedding is not free, so goodput eventually falls too ([AWS Builders' Library](https://aws.amazon.com/builders-library/using-load-shedding-to-avoid-overload/)).

**Caution when benchmarking:** a closed-loop load generator (send, wait, send) hides queueing delay, because it slows down exactly when the server does. Use an open-loop generator at a fixed arrival rate, and include a load level beyond the SLO.

## 1. Latency analysis

### Step 0: write the SLO and the latency budget

An SLI is what you measure; an SLO is the target. Example: "p95 end-to-end latency < 800 ms and error rate < 0.5% over 28 days". Then split it into a budget:

```
p95 budget 800 ms
  network + TLS            40 ms
  queue wait               50 ms
  tokenization             10 ms
  prefill (TTFT core)     200 ms
  decode 100 tokens      400 ms
  postprocess + stream    50 ms
  slack                   50 ms
```

The budget tells you which stage is allowed to be slow. Without it, every optimization is a guess.

### Step 1: segment the request path

Instrument every boundary with a histogram: client, load balancer, queue, each model (or model stage), retrieval, postprocess. Compare p50/p95/p99 per segment. The segment where p99 minus p50 is largest is the one to attack. Common shapes:

- Flat p50, huge p99 → queueing, lock contention, GC, retries, a noisy neighbor, or a slow dependency.
- High p50 and p99 → the model or preprocessing is uniformly slow; optimize the work itself.
- Bimodal → cache hit vs miss, cold start, two hardware types, or two input lengths.

### Step 2: separate queue from service

Use Little's law on the measured concurrency and throughput to estimate mean time in system, then compare with the measured service time. If `W_measured >> service_time`, you are queue-bound and should look at scheduling, batching, capacity or admission control, not kernels.

### Step 3: use Amdahl before optimizing

Speedup is capped by the fraction of time you improve: `S = 1 / ((1−f) + f/s)`. If 10% of the time is in the part you can make 10,000x faster, overall speedup is 1.11x ([Amdahl's law](https://en.wikipedia.org/wiki/Amdahl%27s_law)). Profile first, then pick the fix with the largest `f`, not the fix that is most fun.

### Step 4: know the orders of magnitude

| Operation | Time |
|---|---|
| L1 cache reference | 0.5 ns |
| Main memory reference | 100 ns |
| Round trip within a datacenter | 0.5 ms |
| Read 1 MB sequentially from SSD | 1 ms |
| Disk seek | 10 ms |
| Local LLM, 1 token | 15 ms |
| Frontier LLM, 1 token | 20 ms |
| Frontier LLM, time to first token | 1 s |
| Frontier LLM, long-context prefill (~100K tokens) | 10 s |

From [Latency numbers every programmer should know](https://gist.github.com/jboner/2841832) (Jeff Dean / Peter Norvig lineage, 2026 rows added). The point: a network round trip is ~5 orders of magnitude slower than a cache hit, so moving work across a boundary usually costs more than making the work itself faster.

## 2. Profiling

Profiling is measurement with a hypothesis. The order that wastes least time is **top-down**:

1. **End-to-end trace / histogram** first: which stage, and is it queue or service?
2. **Timeline** of the suspect process: CPU threads, GPU kernels, copies, gaps.
3. **Kernel-level** counters only for the kernels that dominate.

### Timeline tools

- **Nsight Systems** (`nsys`): system-wide timeline. It shows CPU threads, CUDA API calls, GPU kernels, memory copies and NVTX ranges on one time axis, so you can see GPU idle gaps and CPU-side stalls ([Nsight Systems](https://developer.nvidia.com/nsight-systems)). Add `nvtx.range("decode")` around phases to make the timeline readable.
- **torch.profiler**: records CPU and CUDA activities, per-operator shapes, memory and stacks; exports a Chrome trace and key averages. Use a schedule with `wait`, `warmup`, `active` steps so the profiler does not measure its own startup, and know that `record_shapes=True` / `with_stack=True` add overhead ([torch.profiler docs](https://pytorch.org/docs/stable/profiler.html)).
- **Nsight Compute** (`ncu`): per-kernel metrics (memory throughput, SM occupancy, stall reasons). Use it after Nsight Systems tells you which kernel matters ([Nsight Compute](https://developer.nvidia.com/nsight-compute)).
- **Flame graphs**: stack samples where width = how often a frame was present, not time on the x-axis. They answer "where is the CPU spending time" in one picture. Flame *charts* keep time on the x-axis and are better for ordering ([Brendan Gregg, Flame Graphs](https://www.brendangregg.com/flamegraphs.html)).
- **Continuous profiling** in production: the same idea on a rolling window, so you can see a p99 regression's hot stack instead of guessing.

### GPU profiling checklist

| Symptom in the timeline | Likely cause | Fix |
|---|---|---|
| long gaps between kernels | CPU-bound Python / dataloader / tokenizer | move work off the hot path, prefetch, more workers |
| many tiny kernels | launch overhead, unfused ops | fuse, `torch.compile`, CUDA graphs |
| `cudaMemcpy` H2D every step | pageable host memory | pinned memory + `non_blocking=True` |
| GPU idle waiting for a sync | `.item()`, `print`, `cudaSynchronize` in the loop | remove the sync, measure with events |
| kernels low on memory throughput | poor layout / small batch | larger batch, better layout, quantize |
| kernels low on compute | launch-bound or shape-bound | batch, compile, tune kernels |

Two rules: **warm up** before measuring (CUDA context, autotuning, caches), and **change one thing at a time**, with the same input distribution and the same load generator.

## 3. Batching

Batching is the highest-leverage serving optimization because it fixes the fundamental inefficiency of inference: at batch 1, each weight is read from memory to do one multiply, so the GPU is memory-bound and mostly idle. With batch B, the same weight read serves B requests. In roofline terms it multiplies arithmetic intensity by B (section 5).

### Static batching

Collect N requests, run them as one batch, return when all finish. Simple and fast on uniform workloads (image classification, embeddings). Bad when request durations differ: the batch runs until the longest request completes, and finished requests hold their slot while doing nothing. In LLM decoding, where output lengths vary a lot, this wastes most of the batch.

### Dynamic batching

The server holds requests for a short window (`max_queue_delay_microseconds` in Triton) or until a target size is reached (`preferred_batch_size`), then runs them together. This is the single largest Triton optimization for most models, according to its docs.

Measured example, Inception on Triton, one GPU ([Triton optimization guide](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/optimization.html)):

| Config | Throughput | p95 latency |
|---|---|---|
| no batching, concurrency 1 | 62.6 infer/s | 21.4 ms |
| no batching, concurrency 2 | 73.2 infer/s | 34.4 ms |
| no batching, concurrency 4 | 73.4 infer/s | 65.6 ms |
| dynamic batching, concurrency 8 | 272 infer/s | 36.0 ms |
| 2 model instances, concurrency 3 | 110.2 infer/s | 36.6 ms |

Read the first three rows carefully: more concurrency did not increase throughput at all (73/s plateau), it only increased latency (21 → 66 ms). The GPU was idle while the server communicated. Dynamic batching raised throughput 4.3x while keeping p95 near 36 ms. Concurrency without batching is just a queue.

### Continuous / in-flight batching

LLM requests have very different output lengths, so the right scheduling unit is the **iteration**, not the request. Orca introduced iteration-level scheduling: after every decode step, finished requests leave the batch and waiting requests join it ([Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu)). vLLM adds PagedAttention so the KV cache can be allocated in blocks and shared, which removes the memory fragmentation that used to cap batch size ([vLLM, SOSP 2023](https://arxiv.org/abs/2309.06180)). TensorRT-LLM calls the same idea in-flight batching ([TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/overview.html)).

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Two batching timelines with four slots each, time running left to right. Static batching: requests A, B, C, D start together; A and C finish early but their slots stay idle until the longest request D ends at time 8, so four requests are done. Continuous batching: the moment A finishes at time 2, E takes its slot; when C finishes at time 4, F takes its slot; by time 8 six requests are done in the same four slots.">
<text class="h" x="20" y="22">Static batching: wait for the longest</text>
<text class="s m" x="20" y="42">slots</text>
<text class="s m" x="86" y="42">time →</text>
<rect class="bxa" x="80" y="54" width="80" height="20"/><text class="s" x="120" y="68" text-anchor="middle">A (2)</text>
<rect class="bxa" x="80" y="78" width="240" height="20"/><text class="s" x="200" y="92" text-anchor="middle">B (6)</text>
<rect class="bxa" x="80" y="102" width="160" height="20"/><text class="s" x="160" y="116" text-anchor="middle">C (4)</text>
<rect class="bxa" x="80" y="126" width="320" height="20"/><text class="s" x="240" y="140" text-anchor="middle">D (8)</text>
<rect class="bxw" x="160" y="54" width="240" height="20" fill="none"/><text class="s wa" x="280" y="68" text-anchor="middle">idle</text>
<rect class="bxw" x="240" y="102" width="160" height="20" fill="none"/><text class="s wa" x="320" y="116" text-anchor="middle">idle</text>
<line class="gr" x1="80" y1="156" x2="400" y2="156"/>
<text class="s m" x="80" y="172">batch returns at t = 8 · 4 requests done</text>
<text class="h" x="20" y="204">Continuous batching: refill every iteration</text>
<defs><marker id="t498ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="80" y="216" width="80" height="20"/><text class="s" x="120" y="230" text-anchor="middle">A (2)</text>
<rect class="bxa" x="160" y="216" width="120" height="20"/><text class="s" x="220" y="230" text-anchor="middle">E (3)</text>
<rect class="bxo" x="80" y="240" width="240" height="20"/><text class="s" x="200" y="254" text-anchor="middle">B (6)</text>
<rect class="bxo" x="80" y="264" width="160" height="20"/><text class="s" x="160" y="278" text-anchor="middle">C (4)</text>
<rect class="bxa" x="240" y="264" width="80" height="20"/><text class="s" x="280" y="278" text-anchor="middle">F (2)</text>
<rect class="bxo" x="80" y="288" width="320" height="20"/><text class="s" x="240" y="302" text-anchor="middle">D (8)</text>
<line class="gr" x1="80" y1="316" x2="400" y2="316"/>
<text class="s ok" x="80" y="334">by t = 8: 6 requests done in the same 4 slots</text>
</svg>
<figcaption>Static batching keeps finished requests in their slots until the slowest one ends; continuous batching refills each slot the moment a request finishes.</figcaption>
</figure>

Published effects of this family:

- Orca: **36.9x throughput** at the same latency vs FasterTransformer on GPT-3 175B ([Orca](https://www.usenix.org/conference/osdi22/presentation/yu)).
- vLLM: **2–4x throughput** at the same latency; **2x** higher request rate on a chatbot workload; **1.67x–3.58x** on shared-prefix translation workloads ([vLLM](https://arxiv.org/abs/2309.06180)).
- Anyscale: continuous batching gave **23x throughput while reducing p50 latency** in their benchmark ([Anyscale](https://www.anyscale.com/blog/continuous-batching-llm-inference)).

### Tuning the knobs

| Knob | Effect |
|---|---|
| max batch size / `max_num_seqs` | more throughput, more KV memory, higher ITL |
| queue delay | more batching, more added wait |
| `max_num_batched_tokens` (LLM) | larger → better TTFT, worse ITL; smaller → the reverse |
| chunked prefill | splits a long prompt into chunks and mixes prefill with decode; balances compute-bound prefill and memory-bound decode ([vLLM](https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md)) |
| preferred batch sizes | avoids running inefficient odd batch sizes |

The key trade: for a fixed SLO, batching until p95 hits the SLO, not until throughput stops improving. Beyond that point you are buying throughput with other people's latency.

## 4. Compilation

A "compilation" step turns a model graph into a smaller number of better kernels. The levers are the same in TensorRT, torch.compile/Inductor, ONNX Runtime, XLA and TVM:

1. **Graph rewrites** that remove work: constant folding, dead code elimination, redundant node elimination.
2. **Fusion**: combine elementwise ops (Conv+Add, Conv+BatchNorm, ReLU+Clip) so intermediates never round-trip to memory ([ONNX Runtime graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)).
3. **Layout and precision selection**: NHWC vs NCHW, FP16/BF16/FP8/INT8 where numerically safe.
4. **Kernel selection / autotuning**: pick the best GEMM or attention kernel for the exact shape.
5. **Launch reduction**: CUDA graphs replay a recorded sequence of kernels with one launch.

### Why fusion matters: the IO-bound view

Attention is the canonical example. Vanilla attention materializes the score matrix to HBM, reads it back for softmax, writes it again for the value product. FlashAttention tiles the computation so the score matrix stays in SRAM and only the final output goes to HBM: fewer HBM reads/writes, exact same math. Result: **3x speedup on GPT-2 at 1K sequence length**, 2.4x on long-range arena, 15% end-to-end on BERT-large ([FlashAttention](https://arxiv.org/abs/2205.14135)). This is the same lesson as the roofline: the win came from moving fewer bytes, not doing fewer FLOPs.

### CUDA graphs

For small batches, the GPU may finish a kernel before the CPU can launch the next one. A CUDA graph records the whole sequence once and replays it with a single `cudaGraphLaunch`, skipping Python, C++ and driver overhead. PyTorch says the main benefit is eliding CPU overhead, with a secondary gain from slightly faster kernel execution; it needs static shapes, static control flow and fixed memory addresses ([PyTorch CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html)).

`torch.compile` exposes this as a mode:

- `default`: good balance
- `reduce-overhead`: uses CUDA graphs to cut Python overhead, useful for small batches, costs more memory
- `max-autotune`: more kernel autotuning, longer compile
- `max-autotune-no-cudagraphs`: same without graph capture

([torch.compile API](https://pytorch.org/docs/stable/generated/torch.compile.html))

The compiler backends available include Inductor (default), `cudagraphs`, TensorRT, IPEX, TVM and OpenVINO ([torch.compiler docs](https://pytorch.org/docs/stable/torch.compiler.html)).

### Quantization

Quantization lowers the bytes per weight/activation, which raises the arithmetic intensity and shrinks memory, so it helps both memory-bound decode and capacity:

- **LLM.int8()**: Int8 matmul with a mixed-precision path for outlier features; halves memory for a 175B model with no performance degradation ([LLM.int8()](https://arxiv.org/abs/2208.07339)).
- **SmoothQuant**: W8A8 by migrating activation outliers into weights; up to **1.56x speedup and 2x memory reduction**, serving 530B on one node ([SmoothQuant](https://arxiv.org/abs/2211.10438)).
- **GPTQ**: one-shot 3–4 bit weight quantization, 175B in ~4 GPU hours, negligible accuracy loss, 175B on a single GPU ([GPTQ](https://arxiv.org/abs/2210.17323)).

Always re-run the eval set after quantizing. The speedup is real only if accuracy holds.

### Speculative decoding

A small draft model proposes k tokens; the target model verifies all of them in one forward pass with a rejection rule that preserves the target distribution exactly. When the draft is good, you get several tokens for the price of one target forward: **2–3x** on T5-XXL ([Leviathan et al.](https://arxiv.org/abs/2211.17192)), **2–2.5x** on Chinchilla 70B ([Chen et al.](https://arxiv.org/abs/2302.01318)). It is a latency optimization, not a throughput one: it spends extra compute to cut serial steps.

### Compiler caveats

- **Graph breaks** in `torch.compile` silently return you to eager for part of the model; check with `TORCH_LOGS=graph_breaks`.
- **Dynamic shapes** cause recompilation; mark them or pad.
- **Accuracy drift**: fused kernels and reduced precision can change outputs; keep a numeric tolerance test.
- **Cold start**: compilation can take seconds to minutes; cache artifacts (vLLM persists `torch.compile` artifacts under `VLLM_CACHE_ROOT`).
- **Not every model is graph-safe**: data-dependent control flow, dynamic indexing and custom ops need fallbacks.

## 5. Hardware selection

### The roofline decides what to buy

The roofline model plots attainable performance against **operational intensity** `I = FLOPs / byte of DRAM traffic`. Two roofs:

- Memory roof: `performance ≤ I × bandwidth`
- Compute roof: `performance ≤ peak FLOP/s`

They meet at the **ridge point** `I* = peak FLOP/s / bandwidth`. Below `I*`, the kernel is memory-bound and buying more FLOPS does nothing; above it, the kernel is compute-bound and bandwidth does nothing ([Roofline, Williams/Waterman/Patterson](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf)).

<figure class="dg">
<svg viewBox="0 0 460 290" role="img" aria-label="Roofline with operational intensity on the x axis and performance on the y axis. A diagonal memory-bound line rises to a ridge point, then a flat compute roof. Decode at batch 1 sits far left on the diagonal, decode at a large batch sits nearer the ridge, and prefill sits on the flat roof. The annotation says the ridge is peak FLOPs divided by bandwidth, about 295 FLOP per byte on an H100 and 153 on an A100.">
<defs><marker id="t498ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Roofline: what limits this kernel?</text>
<line class="gr" x1="48" y1="238" x2="436" y2="238"/>
<line class="gr" x1="48" y1="48" x2="48" y2="238"/>
<text class="s m" x="436" y="258" text-anchor="end">operational intensity (FLOP/byte)</text>
<text class="s m" x="16" y="44">perf</text>
<path class="la" d="M48,238 L206,84"/>
<path class="la" d="M206,84 L436,84"/>
<path class="ln dash" d="M206,84 L206,238"/>
<text class="s ac" x="212" y="72">ridge: peak FLOPS ÷ bandwidth</text>
<text class="s m" x="212" y="272">ridge ≈ 295 on H100, 153 on A100</text>
<circle class="fw" cx="70" cy="216" r="4"/>
<text class="s wa" x="82" y="220">decode, batch 1: I ≈ 1</text>
<circle class="fw" cx="140" cy="146" r="4"/>
<text class="s wa" x="152" y="150">decode, batch 64: I ≈ 64</text>
<circle class="fo" cx="300" cy="84" r="4"/>
<text class="s ok" x="430" y="100" text-anchor="end">prefill: I in the hundreds</text>
<text class="s m" x="56" y="120">memory-bound:</text>
<text class="s m" x="56" y="138">bytes are the limit</text>
<text class="s m" x="300" y="130">compute-bound:</text>
<text class="s m" x="300" y="148">FLOPs are the limit</text>
</svg>
<figcaption>Left of the ridge you are paying for bandwidth; right of it you are paying for FLOPs. Decode starts far left, batching moves it right, prefill is already right.</figcaption>
</figure>

### Apply it to LLM inference

- **Prefill** processes T tokens at once. For a weight matrix, intensity ≈ `2·B·T/bytes` (weights are read once, reused across B·T tokens). With T in the hundreds, it is far right of the ridge: compute-bound. FLOPS and tensor cores matter.
- **Decode** processes one token per request. Intensity ≈ `2·B/bytes` for batch B (FP16 → `B` FLOP/byte). At B = 1 it is ~1 FLOP/byte, hundreds of times below the ridge: memory-bound. **Bandwidth**, not FLOPS, sets the ceiling.
- The decode ceiling at batch 1 is approximately `weights bytes / bandwidth` per token. A 7B FP16 model is 14 GB: at A100's 2.0 TB/s that is ~7 ms/token (≤143 tok/s); at H100's 3.35 TB/s it is ~4.2 ms (≤239 tok/s). These are optimistic upper bounds, ignoring KV cache and overhead.

### The numbers to compare

| GPU | Memory | Bandwidth | BF16 tensor (dense) | Ridge (BF16) |
|---|---|---|---|---|
| A100 80GB SXM | 80 GB HBM2e | 2,039 GB/s | 312 TFLOPS | ~153 FLOP/B |
| H100 SXM | 80 GB HBM3 | 3,350 GB/s | ~989 TFLOPS | ~295 FLOP/B |
| H100 NVL | 94 GB HBM3 | 3,900 GB/s | ~835 TFLOPS | ~214 FLOP/B |
| L40S | 48 GB GDDR6 | 864 GB/s | ~362 TFLOPS | ~419 FLOP/B |

Specs from NVIDIA's [H100](https://www.nvidia.com/en-us/data-center/h100/), [A100](https://www.nvidia.com/en-us/data-center/a100/) and [L40S](https://www.nvidia.com/en-us/data-center/l40s/) pages. (NVIDIA lists tensor numbers with sparsity; the dense column above halves them. Always check which number a datasheet quotes.)

### KV cache is a capacity constraint, not a detail

Per token, per layer, the cache stores K and V: `2 × n_kv_heads × head_dim × bytes`. Total per token: `2 × layers × n_kv_heads × head_dim × bytes`.

Llama-2 7B (32 layers, 32 KV heads, head_dim 128, FP16): `2 × 32 × 32 × 128 × 2 B = 512 KiB per token`. A 4K-token conversation holds 2 GiB. On an 80 GB A100 with 14 GB of weights, that caps you at about 30 concurrent 4K requests, before fragmentation. Grouped-query attention cuts `n_kv_heads` (e.g. 8 instead of 32), a 4x KV reduction at the same model size.

### Hardware selection checklist

1. **Fits?** weights + KV × concurrency target + activations + workspace.
2. **Decode ceiling?** bandwidth vs weights; is the target tokens/s below `bandwidth / weights`?
3. **Prefill ceiling?** FLOPS and sequence length; is TTFT acceptable for the longest prompt?
4. **Interconnect?** tensor parallelism needs fast links (NVLink vs PCIe) because it all-reduces every layer.
5. **Precision support?** FP8/INT8/INT4 kernels for your model architecture.
6. **Software support?** does your serving stack support this GPU and kernel?
7. **Cost per SLO-request**, not cost per GPU: a slower GPU that meets p95 can be cheaper.
8. **Availability and power**: a GPU you cannot get is not a candidate.

For apples-to-apples comparisons, use MLPerf Inference (closed division = same model, open = any model), which defines scenarios (single-stream, multi-stream, server, offline) and metrics so vendor submissions are comparable ([MLPerf Inference](https://mlcommons.org/benchmarks/inference-datacenter/)). Vendor benchmarks are still useful but are usually best-case: e.g. TensorRT-LLM reports H100 at **4.6x A100** and 10,000 tok/s at 100 ms TTFT ([TensorRT-LLM performance](https://nvidia.github.io/TensorRT-LLM/performance/perf-overview.html)). Verify on your model and your shapes.

Edge vs cloud is a hardware decision too: on-device inference gives ~5 ms latency vs 50–200 ms round trip to the cloud, plus privacy and offline operation (long read `content/book/ch15/04-deployment-serving.md`).

## 6. Async inference

"Asynchronous" means overlapping work instead of waiting. It happens at three levels:

### Level 1: GPU execution is already async

PyTorch enqueues GPU work and returns immediately; each device executes in order. This is why timing without `torch.cuda.synchronize()` is wrong: you measure the launch, not the kernel ([PyTorch CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html)). It is also why a hidden sync (`.item()`, `print(tensor)`, `.cpu()`) in a loop can cost more than the math.

### Level 2: overlap within one process

- **Streams**: operations in one stream are ordered; different streams can run concurrently. Use a second stream for data copies or independent work, with explicit `wait_stream`/events.
- **Pinned memory + `non_blocking=True`**: overlaps H2D copies with compute instead of blocking.
- **Pipeline the stages**: tokenize request n+1 while the GPU decodes request n; postprocess/stream response n−1 while the GPU works on n. A data loader with `num_workers > 0` and `pin_memory=True` is the same idea for training.
- **Overlap communication with compute**: in tensor parallelism, all-reduce of one layer can overlap with the next layer's math.

### Level 3: many requests in flight in one server

A serving engine should never block one request on another. Event-loop (asyncio) or thread-pool I/O, a scheduler that owns the GPU, and a bounded queue let requests overlap. Continuous batching is exactly this: the scheduler refills slots every iteration instead of running a batch to completion.

Triton's measured example shows why concurrency has a sweet spot: with one concurrent request the server is idle while the response is sent and the next request arrives; at concurrency 2 throughput jumped 62.6 → 73.2 infer/s; at 3–4 throughput stayed flat while latency rose to 65.6 ms ([Triton optimization guide](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/optimization.html)).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two timelines with a CPU lane and a GPU lane. Synchronous: the CPU tokenizes, launches, then waits while the GPU runs, then postprocesses; the GPU is idle between requests. Pipelined: the CPU prepares the next request while the GPU runs the current one, so the GPU lane stays busy.">
<text class="h" x="20" y="22">Synchronous: CPU waits, GPU idles</text>
<text class="s m" x="20" y="46">CPU</text>
<text class="s m" x="20" y="76">GPU</text>
<rect class="bxa" x="60" y="32" width="60" height="20"/><text class="s" x="90" y="47" text-anchor="middle">tok</text>
<rect class="bxa" x="120" y="32" width="40" height="20"/><text class="s" x="140" y="47" text-anchor="middle">launch</text>
<rect class="bxw" x="160" y="32" width="180" height="20"/><text class="s" x="250" y="47" text-anchor="middle">wait (blocked)</text>
<rect class="bxa" x="340" y="32" width="60" height="20"/><text class="s" x="370" y="47" text-anchor="middle">post</text>
<rect class="bxo" x="160" y="62" width="180" height="20"/><text class="s" x="250" y="77" text-anchor="middle">run request</text>
<text class="s wa" x="345" y="77">GPU idle</text>
<text class="h" x="20" y="126">Pipelined: prepare next while GPU runs</text>
<text class="s m" x="20" y="150">CPU</text>
<text class="s m" x="20" y="180">GPU</text>
<rect class="bxa" x="60" y="136" width="60" height="20"/><text class="s" x="90" y="151" text-anchor="middle">tok 1</text>
<rect class="bxa" x="120" y="136" width="40" height="20"/><text class="s" x="140" y="151" text-anchor="middle">launch</text>
<rect class="bxa" x="160" y="136" width="60" height="20"/><text class="s" x="190" y="151" text-anchor="middle">tok 2</text>
<rect class="bxa" x="220" y="136" width="60" height="20"/><text class="s" x="250" y="151" text-anchor="middle">post 1</text>
<rect class="bxa" x="280" y="136" width="60" height="20"/><text class="s" x="310" y="151" text-anchor="middle">tok 3</text>
<rect class="bxo" x="160" y="170" width="120" height="20"/><text class="s" x="220" y="185" text-anchor="middle">run 1</text>
<rect class="bxo" x="280" y="170" width="120" height="20"/><text class="s" x="340" y="185" text-anchor="middle">run 2</text>
</svg>
<figcaption>In the synchronous version the GPU has nothing to do while the CPU is blocked; overlapping preparation with execution keeps it fed.</figcaption>
</figure>

### Pitfalls

- **Unbounded queues are not async**, they are a latency bomb: work waits longer and longer while memory grows. Bound the queue and shed or reject.
- **CPU-bound preprocessing** (Python tokenizers, PIL, JSON) can starve the GPU. Use fast tokenizers, batching, multiprocessing, or move it to the GPU.
- **Too many in-flight requests** thrash the KV cache, causing preemption and recomputation; vLLM explicitly warns that preemption hurts end-to-end latency ([vLLM](https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md)).
- **Async without backpressure** turns a slow dependency into an OOM.

## 7. Graceful degradation

The goal under overload is not to serve every request, it is to keep serving *useful* requests (goodput) and to fail the rest cheaply and predictably. Google's SRE book calls the failure mode to avoid a cascading failure: a positive feedback loop where overload causes retries, which cause more overload, until the whole service is down ([Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/)).

### The toolbox, in the order you should reach for it

1. **Deadlines and timeouts.** Every request gets a deadline, propagated to every hop, so a slow dependency cannot hold a worker forever. gRPC's `DEADLINE_EXCEEDED` is the canonical implementation ([gRPC deadlines](https://grpc.io/docs/guides/deadlines/)).
2. **Bounded queues + admission control.** Reject at the front door when the queue is full, not after 30 s of work.
3. **Load shedding.** Drop work early and cheaply. Prefer dropping low-criticality traffic first.
4. **Criticality.** Tag requests (CRITICAL_PLUS, CRITICAL, SHEDDABLE_PLUS, SHEDDABLE) and shed the lowest first ([Handling Overload](https://sre.google/sre-book/handling-overload/)).
5. **Per-customer quotas** so one misbehaving client cannot take down everyone.
6. **Adaptive throttling.** The client self-regulates: if `requests` exceeds `K × accepts` over the last two minutes, reject locally with a probability that grows with the imbalance. Google reports this keeps the backend from being overwhelmed by its own clients ([Handling Overload](https://sre.google/sre-book/handling-overload/)).
7. **Retries with exponential backoff and jitter**, plus a retry budget. Un-jittered retries synchronize into a thundering herd.
8. **Circuit breakers.** After enough failures, stop calling the broken dependency for a cool-down; then allow a few probes in half-open state ([Martin Fowler](https://martinfowler.com/bliki/CircuitBreaker.html), [Hystrix](https://github.com/Netflix/Hystrix/wiki)).
9. **Fallbacks.** A smaller model, a cached or slightly stale answer, a default ranking, a partial response, or a static page.
10. **Degraded modes.** Turn off non-critical features (spell-check, recommendations, extra explanations), shorten outputs, switch to read-only, or serve a queue position instead of a result.

Envoy exposes the primitives at the proxy layer: per-try timeouts (`x-envoy-upstream-rq-per-try-timeout-ms`), an overall route timeout, retry policies, and even hedged requests (`x-envoy-hedge-on-per-try-timeout`) that send a second copy when the first is slow ([Envoy router filter](https://www.envoyproxy.io/docs/envoy/latest/configuration/http/http_filters/router_filter)). Hedging cuts tail latency but adds load, so it needs a budget.

<figure class="dg">
<svg viewBox="0 0 460 310" role="img" aria-label="A degradation ladder with five rungs. Normal serves the full model. Under pressure: shed batch and low-priority traffic. Next: cap output length and turn off optional features. Next: fall back to a smaller model or cached answer. Last: fail fast with 503 and retry-after. Each rung trades user quality for staying up.">
<text class="h" x="20" y="22">Degradation ladder: trade quality, keep serving</text>
<defs><marker id="t498da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="40" y="40" width="380" height="38" rx="5"/>
<text class="s" x="52" y="58">0 · normal</text>
<text class="s m" x="52" y="72">full model, full features, p95 inside SLO</text>
<rect class="bxa" x="40" y="94" width="380" height="38" rx="5"/>
<text class="s" x="52" y="112">1 · shed low priority</text>
<text class="s m" x="52" y="126">drop batch, prefetch, SHEDDABLE; keep CRITICAL</text>
<rect class="bxa" x="40" y="148" width="380" height="38" rx="5"/>
<text class="s" x="52" y="166">2 · shrink the work</text>
<text class="s m" x="52" y="180">cap tokens, skip optional features, shorter context</text>
<rect class="bxw" x="40" y="202" width="380" height="38" rx="5"/>
<text class="s" x="52" y="220">3 · fall back</text>
<text class="s m" x="52" y="234">smaller model, cached/stale answer, default ranking</text>
<rect class="bxw" x="40" y="256" width="380" height="38" rx="5"/>
<text class="s" x="52" y="274">4 · fail fast</text>
<text class="s m" x="52" y="288">503 + Retry-After; protect the rest of the system</text>
<path class="ln" d="M230,78 V92" marker-end="url(#t498da)"/>
<path class="ln" d="M230,132 V146" marker-end="url(#t498da)"/>
<path class="ln" d="M230,186 V200" marker-end="url(#t498da)"/>
<path class="ln" d="M230,240 V254" marker-end="url(#t498da)"/>
</svg>
<figcaption>Decide the rungs before the incident. Each one needs a trigger, an owner and a way back.</figcaption>
</figure>

### Design rules

- Decide the triggers **before** the incident: queue depth > X for 30 s, p99 > Y, error rate > Z.
- Every rung needs a way back (hysteresis), or you flap.
- Test it: SRE recommends load testing until failure and beyond, then verifying the service recovers to normal without human help ([Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/)).
- Keep non-critical dependencies non-blocking: a blackholed "optional" backend with a long deadline can still take down the frontend.
- Prefer serving a worse answer over serving an error, when the product allows it.

## 8. Case study

Two real, measured examples, then what they teach.

### Case A: a CNN on Triton (measured)

Same model, same GPU, same load generator ([Triton optimization guide](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/optimization.html)):

| Change | Throughput | p95 | What it bought |
|---|---|---|---|
| baseline, concurrency 1 | 62.6/s | 21.4 ms | nothing yet |
| concurrency 2 | 73.2/s | 34.4 ms | overlapped comms with compute |
| concurrency 4 | 73.4/s | 65.6 ms | nothing; pure queueing |
| + dynamic batching, concurrency 8 | 272/s | 36.0 ms | 4.3x throughput, p95 36 ms |
| + 2 model instances, concurrency 3 | 110.2/s | 36.6 ms | more parallel hardware |

Diagnosis: the GPU was idle during communication, not during compute. The fix was overlap and batching, not a faster kernel. Note the last row: two instances on the same GPU only helped until the GPU saturated (110/s vs 272/s with batching at higher concurrency; instance count and batch size interact).

### Case B: an LLM chat endpoint on one A100 40 GB

A 13B model in FP16 is ~26 GB of weights, leaving ~10 GB for KV cache on a 40 GB card. vLLM's measurement of exactly this setup: ~65% of memory for weights, ~30% for KV, a few % for activations ([vLLM](https://arxiv.org/abs/2309.06180)).

The levers, in the order they paid off:

1. **Continuous batching + PagedAttention**: 2–4x throughput at equal latency; 2x request rate on the chatbot workload. The KV cache went from 20–38% useful to near-zero waste.
2. **Prefix caching**: if many requests share a system prompt, reuse its KV blocks. vLLM measured 1.67x (one-shot prefix) to 3.58x (five-shot prefix) over Orca.
3. **Chunked prefill**: keep ITL smooth by capping `max_num_batched_tokens`; accept slightly worse TTFT. Or the reverse for a summarization endpoint where TTFT matters more.
4. **Compilation**: fuse elementwise ops, use FlashAttention, capture decode in a CUDA graph. Expect modest single-digit to low-double-digit percent on decode step time, bigger on small batches.
5. **Quantization**: FP16 → INT8 halves the weight bytes, roughly doubling the batch-1 decode ceiling before accuracy checks. Validate with the eval set.
6. **Speculative decoding**: 2–3x fewer target forwards if a good draft model exists. It costs extra compute, so it helps latency-sensitive, low-batch traffic most.
7. **Hardware**: moving from A100 (2.0 TB/s) to H100 (3.35 TB/s) raises the bandwidth-bound decode ceiling by ~1.67x; it does not make the queue shorter by itself.

Then, under overload: cap `max_num_seqs`, shed low-priority traffic, cap output length, fall back to a smaller model, and finally return 503 with Retry-After. The SLO check is p95/p99 and goodput during a 1.5x-peak load test, not a single benchmark run.

The lesson from both cases: **the biggest wins came from scheduling and memory management, not from a better kernel.** Kernel-level work matters after the pipeline is fed.

## Playbook (what I would do on a real service)

1. Write the SLI/SLO and the latency budget per stage.
2. Measure the end-to-end distribution with an open-loop load test at 1x, 1.5x and 2x expected peak.
3. Segment p99 by stage; classify queue-bound vs service-bound.
4. If queue-bound: batching, scheduling, capacity, admission control, async.
5. If service-bound: profile (Nsight/torch.profiler), roofline the hot kernel, then compile/fuse/quantize or change hardware.
6. Re-measure; keep accuracy and correctness tests green.
7. Add graceful degradation before the next traffic spike.
8. Document the knobs and their tradeoffs next to the config.

## Sources

- [Google SRE book: Service Level Objectives](https://sre.google/sre-book/service-level-objectives/)
- [Google SRE book: Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/)
- [Google SRE book: Handling Overload](https://sre.google/sre-book/handling-overload/)
- [Google SRE book: Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/)
- [Little's law](https://en.wikipedia.org/wiki/Little%27s_law) · [M/M/1 queue](https://en.wikipedia.org/wiki/M/M/1_queue)
- [Roofline model paper](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf) · [Roofline (overview)](https://en.wikipedia.org/wiki/Roofline_model)
- [Amdahl's law](https://en.wikipedia.org/wiki/Amdahl%27s_law) · [Percentile](https://en.wikipedia.org/wiki/Percentile)
- [vLLM: PagedAttention paper](https://arxiv.org/abs/2309.06180) · [vLLM optimization docs](https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md)
- [Orca: iteration-level scheduling](https://www.usenix.org/conference/osdi22/presentation/yu)
- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [Speculative decoding (Leviathan)](https://arxiv.org/abs/2211.17192) · [Speculative sampling (Chen)](https://arxiv.org/abs/2302.01318)
- [GPTQ](https://arxiv.org/abs/2210.17323) · [SmoothQuant](https://arxiv.org/abs/2211.10438) · [LLM.int8()](https://arxiv.org/abs/2208.07339)
- [NVIDIA Triton optimization guide](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/optimization.html)
- [TensorRT-LLM overview](https://nvidia.github.io/TensorRT-LLM/overview.html) · [TensorRT-LLM performance](https://nvidia.github.io/TensorRT-LLM/performance/perf-overview.html)
- [NVIDIA: Mastering LLM Techniques: Inference Optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
- [torch.profiler](https://pytorch.org/docs/stable/profiler.html) · [torch.compile](https://pytorch.org/docs/stable/generated/torch.compile.html) · [CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html)
- [Nsight Systems](https://developer.nvidia.com/nsight-systems) · [Nsight Compute](https://developer.nvidia.com/nsight-compute) · [Flame graphs](https://www.brendangregg.com/flamegraphs.html)
- [ONNX Runtime graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)
- [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/) · [A100](https://www.nvidia.com/en-us/data-center/a100/) · [L40S](https://www.nvidia.com/en-us/data-center/l40s/)
- [MLPerf Inference](https://mlcommons.org/benchmarks/inference-datacenter/)
- [Latency numbers every programmer should know](https://gist.github.com/jboner/2841832)
- [gRPC deadlines](https://grpc.io/docs/guides/deadlines/) · [Envoy router filter](https://www.envoyproxy.io/docs/envoy/latest/configuration/http/http_filters/router_filter)
- [Martin Fowler: Circuit Breaker](https://martinfowler.com/bliki/CircuitBreaker.html) · [Hystrix](https://github.com/Netflix/Hystrix/wiki)
- [AWS Builders' Library: load shedding](https://aws.amazon.com/builders-library/using-load-shedding-to-avoid-overload/)
- [Anyscale: continuous batching](https://www.anyscale.com/blog/continuous-batching-llm-inference)
