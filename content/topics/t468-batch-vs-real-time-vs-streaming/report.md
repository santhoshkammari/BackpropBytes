# 468 — When Does the Cooking Happen? Batch vs. Real-Time vs. Streaming

**Part:** 12 MLOps › Deployment & Serving
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

One trained model, three wrappers. The question is never "which serving mode is better"; it is **who is waiting for the answer, and how fresh must it be?**

- **Real-time (online) serving** — a request arrives, the model answers now, the response leaves before the caller gives up. A human or another service is waiting. The metric is latency at a percentile (p95, p99), with throughput as the constraint.
- **Batch serving** — run the model over a stored dataset, write the answers to storage, let the next thing read them. Nobody is waiting on any single row; the deadline is a schedule ("every night", "before the report"). The metric is throughput per dollar.
- **Streaming serving** — events arrive forever; process each as it arrives and emit results continuously into another stream or table. Nobody waits per event, but freshness matters: a fraud score, a live embedding, a dashboard number that must be seconds old, not hours.

All three run the same `model(x)`. What changes is the plumbing around it: how requests are queued, how long you may buffer them, what happens when you fall behind, and how you retry.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Three serving modes side by side: batch runs a job over a stored dataset, real-time answers one request, streaming processes events as they arrive.">
<defs><marker id="d468a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="20">batch</text>
<rect class="bx" x="10" y="30" width="130" height="36" rx="6"/><text class="s" x="75" y="53" text-anchor="middle">stored dataset</text>
<rect class="bxa" x="175" y="30" width="130" height="36" rx="6"/><text class="s" x="240" y="53" text-anchor="middle">job over all rows</text>
<rect class="bxo" x="340" y="30" width="130" height="36" rx="6"/><text class="s" x="405" y="53" text-anchor="middle">table / files</text>
<path class="ln" d="M140,48 H170" marker-end="url(#d468a1)"/>
<path class="ln" d="M305,48 H335" marker-end="url(#d468a1)"/>
<text class="s m" x="10" y="84">who waits: a schedule. deadline: hours.</text>
<text class="h" x="10" y="115">real-time</text>
<rect class="bx" x="10" y="125" width="130" height="36" rx="6"/><text class="s" x="75" y="148" text-anchor="middle">one request</text>
<rect class="bxa" x="175" y="125" width="130" height="36" rx="6"/><text class="s" x="240" y="148" text-anchor="middle">server: 1 row</text>
<rect class="bxo" x="340" y="125" width="130" height="36" rx="6"/><text class="s" x="405" y="148" text-anchor="middle">response</text>
<path class="ln" d="M140,143 H170" marker-end="url(#d468a1)"/>
<path class="ln" d="M305,143 H335" marker-end="url(#d468a1)"/>
<text class="s m" x="10" y="179">who waits: the user. deadline: milliseconds.</text>
<text class="h" x="10" y="210">streaming</text>
<rect class="bx" x="10" y="220" width="130" height="36" rx="6"/><text class="s" x="75" y="243" text-anchor="middle">events, forever</text>
<rect class="bxa" x="175" y="220" width="130" height="36" rx="6"/><text class="s" x="240" y="243" text-anchor="middle">stream processor</text>
<rect class="bxo" x="340" y="220" width="130" height="36" rx="6"/><text class="s" x="405" y="243" text-anchor="middle">sink / table</text>
<path class="ln" d="M140,238 H170" marker-end="url(#d468a1)"/>
<path class="ln" d="M305,238 H335" marker-end="url(#d468a1)"/>
<text class="s m" x="10" y="274">who waits: nobody, but freshness matters. deadline: seconds.</text>
</svg>
<figcaption>The same model call in three wrappers; the mode is decided by who is waiting and how fresh the answer must be.</figcaption>
</figure>

## Online serving: the answer is due now

### The latency budget is the design

End-to-end latency is a sum of stages: network in, queue wait, preprocess, model, postprocess, network out. Each stage gets a slice of the SLO budget, and the budget is spent at a percentile, not on average:

- **p50 lies.** A 40 ms median with a 900 ms p99 feels like a 900 ms service to the 1 in 100 users who hit it, and those are often the heaviest requests.
- **Queueing is the hidden stage.** If requests arrive faster than the service drains them, the queue grows and latency climbs without any stage getting slower.
- **Little's law** ties it together: `L = λ × W` (requests in the system = arrival rate × time in system). At 50 rps and 200 ms per request you need about 10 requests in flight; fewer slots and the extra wait becomes queue time.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Stacked latency bars for p50 and p99 against a 500 millisecond budget; the p99 bar is dominated by queueing and model time.">
<rect class="fm" x="60" y="50" width="16" height="28"/><rect class="fw" x="76" y="50" width="8" height="28"/><rect class="fm" x="84" y="50" width="20" height="28"/><rect class="fa" x="104" y="50" width="88" height="28"/><rect class="fm" x="192" y="50" width="12" height="28"/>
<text class="s" x="212" y="69">p50 = 180 ms</text>
<rect class="fm" x="60" y="110" width="24" height="28"/><rect class="fw" x="84" y="110" width="48" height="28"/><rect class="fm" x="132" y="110" width="20" height="28"/><rect class="fa" x="152" y="110" width="224" height="28"/><rect class="fm" x="376" y="110" width="28" height="28"/>
<text class="s" x="412" y="129">p99 = 430 ms</text>
<path class="ln" d="M60,170 H460"/>
<path class="ln" d="M60,170 V176"/><path class="ln" d="M140,170 V176"/><path class="ln" d="M220,170 V176"/><path class="ln" d="M300,170 V176"/><path class="ln" d="M380,170 V176"/><path class="ln" d="M460,170 V176"/>
<text class="s m" x="60" y="190" text-anchor="middle">0</text><text class="s m" x="140" y="190" text-anchor="middle">100</text><text class="s m" x="220" y="190" text-anchor="middle">200</text><text class="s m" x="300" y="190" text-anchor="middle">300</text><text class="s m" x="380" y="190" text-anchor="middle">400</text><text class="s m" x="460" y="190" text-anchor="middle">500 ms</text>
<rect class="fm" x="60" y="215" width="10" height="10"/><text class="s" x="76" y="224">network + pre/post</text>
<rect class="fw" x="210" y="215" width="10" height="10"/><text class="s" x="226" y="224">queue</text>
<rect class="fa" x="290" y="215" width="10" height="10"/><text class="s" x="306" y="224">model</text>
</svg>
<figcaption>Same service, two percentiles: at p99 the queue and the model each eat far more of the 500 ms budget than they do at p50.</figcaption>
</figure>

### Batching is the throughput lever

A GPU doing one request takes, say, 15 ms; doing 32 takes 18 ms. Nearly free parallelism, but requests do not arrive in neat batches. Two mechanisms fix that:

- **Dynamic batching** (NVIDIA Triton): hold requests for `max_queue_delay_microseconds`, bundle up to `max_batch_size`. Triton's docs: by default the batcher forms batches as large as possible and does **not** delay; set `preferred_batch_size` and a delay to trade latency for throughput.
- **Continuous batching** (vLLM): the batch changes every decoding step. A finished sequence leaves and a new request joins mid-flight instead of waiting for the whole batch to finish; PagedAttention manages KV-cache pages so memory is not wasted on padding.

The tradeoff is always the same: bigger batch → better GPU utilization → worse per-request latency. Pick the batch window from the SLO, not from the GPU.

### Cold starts and health checks

A model server is not "up" when the process starts; it is up when the weights are in memory. Model load can take seconds to minutes. Kubernetes gives three probes for exactly this:

- **startup probe** — `failureThreshold × periodSeconds` must cover the worst-case load time; it disables the other probes until it passes once.
- **readiness probe** — keeps traffic away until warm; failing it removes the pod from the Service without restarting it.
- **liveness probe** — restarts a process that is deadlocked; a liveness probe that fires during model load causes a restart loop.

Keep a warm minimum replica if the SLO cannot absorb a cold start; scale to zero when the money matters more.

### Backpressure, retries and idempotency

When load exceeds capacity, the queue must be bounded and the answer must be an honest `503`/`429` with `Retry-After` (MDN, RFC 9110), not an ever-growing latency. Clients retry with exponential backoff plus jitter (AWS SDKs use full jitter); servers make retries safe with **idempotency keys**, so a retried `POST /predict` does not double-charge or double-write.

## FastAPI for model serving

### One file gives you REST, validation and docs

FastAPI builds on Starlette (ASGI) and Pydantic (validation from type hints). The same annotations produce the endpoint, request/response validation, and an **OpenAPI schema**. Three URLs exist on every app:

- `/docs` — Swagger UI, interactive "try it out".
- `/redoc` — ReDoc, a readable reference.
- `/openapi.json` — the raw OpenAPI document, which clients and gateways can consume.

`response_model=Out` does double duty: it validates and filters what leaves the function, and it documents the response schema in those pages.

```python
from fastapi import FastAPI

app = FastAPI()

@app.post("/predict", response_model=Prediction)
def predict(row: Row) -> Prediction:
    return Prediction(score=model.predict(row))   # docs at /docs
```

### Load the model once: lifespan

Loading weights per request is the classic first bug. The lifespan context manager runs once when the app starts and once when it shuts down; put the model on `app.state` there.

```python
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    yield
    app.state.model.close()

app = FastAPI(lifespan=lifespan)
```

### `def` vs `async def`: the 40-thread fact

- `async def` runs **on the event loop** (one thread per worker). Any blocking call inside it (`requests`, `time.sleep`, a GPU call, a sync DB driver) freezes every other request in that worker.
- plain `def` runs in an **AnyIO threadpool**, 40 threads by default. A blocking handler does not block the loop, but 40 concurrent slow calls is the ceiling.

Rule: model or GPU call → plain `def` (or `run_in_threadpool`); pure `await`-able I/O → `async def`. A CPU-bound call in `async def` is the most common self-inflicted outage in Python model servers.

### Workers multiply memory

`uvicorn --workers N` starts **N processes**, each with its own event loop and its own copy of the model. On a GPU that is N copies of the weights in VRAM. Usually you run one worker per GPU process and scale replicas in Kubernetes instead. `--workers` and `--reload` are mutually exclusive (Uvicorn settings docs).

### Beyond request/response: WebSockets, SSE, background tasks

- **WebSockets** are bidirectional and long-lived. The connection is pinned to one worker process, so an in-memory connection manager only reaches its own process. Broadcasting across workers needs a broker (Redis pub/sub is the standard) plus sticky routing at the load balancer.
- **Server-sent events (SSE)** are one-way server → client over plain HTTP: `Content-Type: text/event-stream`, messages made of `data`, `event`, `id`, `retry` fields, separated by blank lines, with automatic browser reconnect and `Last-Event-ID` replay (MDN). Perfect for token streaming. FastAPI now documents SSE (0.135.0+; `EventSourceResponse` from `sse-starlette`), and behind nginx you must disable buffering (`proxy_buffering off` or `X-Accel-Buffering: no`) or the events arrive in one lump at the end.
- **BackgroundTasks** run after the response is sent, in the same process. Fine for a log write or an email; wrong for a 10-minute inference job, which belongs on a queue with a status endpoint the client polls.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="FastAPI request path: client to event loop, async handlers run on the loop, plain def handlers go to the 40-thread pool, and both reach the model; docs are generated at three URLs.">
<defs><marker id="d468a3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="50" width="80" height="40" rx="6"/><text class="s" x="50" y="74" text-anchor="middle">client</text>
<rect class="bx" x="110" y="15" width="250" height="280" rx="8"/>
<text class="h" x="235" y="37" text-anchor="middle">Uvicorn worker (one process)</text>
<rect class="bxa" x="125" y="50" width="220" height="38" rx="6"/><text class="s" x="235" y="74" text-anchor="middle">event loop (async def)</text>
<rect class="bx" x="125" y="140" width="110" height="38" rx="6"/><text class="s" x="180" y="157" text-anchor="middle">threadpool</text><text class="s" x="180" y="171" text-anchor="middle">40 threads</text>
<rect class="bxo" x="125" y="230" width="220" height="38" rx="6"/><text class="s" x="235" y="254" text-anchor="middle">model (GPU)</text>
<path class="ln" d="M90,70 H120" marker-end="url(#d468a3)"/>
<path class="ln" d="M180,88 V135" marker-end="url(#d468a3)"/><text class="s m" x="186" y="116">def</text>
<path class="ln" d="M180,178 V225" marker-end="url(#d468a3)"/>
<path class="ln dash" d="M300,88 V225" marker-end="url(#d468a3)"/><text class="s m" x="304" y="120">async def</text>
<rect class="bx" x="368" y="50" width="106" height="96" rx="6"/><text class="s m" x="421" y="70" text-anchor="middle">auto docs</text>
<text class="s mono" x="374" y="90">/docs</text><text class="s mono" x="374" y="108">/redoc</text><text class="s mono" x="374" y="126">/openapi.json</text>
</svg>
<figcaption>One worker process: the event loop serves async handlers, plain def handlers are offloaded to a 40-thread pool, and both end at the model.</figcaption>
</figure>

## Batch serving: nobody is waiting

Batch serving runs the model over a stored dataset and writes results to storage. It is the mode for backfills, nightly embeddings, bulk scoring, evaluation runs, report generation and data preparation. Because no one is waiting per row, you can:

- run the GPU at full utilization with huge batches,
- amortize cold start over millions of rows,
- retry failures at leisure,
- and scale instances to zero when the job ends.

How it is packaged:

- **Transform jobs** — SageMaker Batch Transform starts instances, partitions the S3 input **by object key** across them (one file per instance; if there is one file and many instances, the rest sit idle), supports `SplitType`/`MiniBatchSize` to cut files into mini-batches and `AssembleWith` to stitch output, and shuts the instances down at the end.
- **Managed batch prediction** — Vertex AI batch prediction reads input from Cloud Storage and writes predictions to an output prefix; you pay for the job, not for an idle endpoint.
- **Vendor batch APIs** — OpenAI's Batch API: **50% cheaper**, a **24-hour completion window**, up to **50,000 requests / 200 MB** input, JSONL keyed by `custom_id`. A batch that misses the window is marked `expired`, and completed results are still retained.
- **Your own cluster** — Ray Data: `ds.map_batches(Model, batch_size=..., num_gpus=...)` streams the dataset through model replicas across the cluster.

The catch is structural: the answer is stale by construction. Batch output must be versioned, dated, and joined back into whatever serves it; a "batch job with a real-time SLA" is just a queue with worse ergonomics.

## Streaming serving: the data never stops

Streaming serving processes an unbounded input as it arrives and writes results into another stream, table, or feature store. The deadline is not per request; it is "how far behind the head of the stream are we", measured as **consumer lag**.

### Kafka is the spine

- A **topic** is split into **partitions**, each an append-only log.
- Ordering is guaranteed **only within a partition** (Kafka docs).
- A **consumer group** divides partitions among consumers; each partition is consumed by exactly one consumer in the group. So **parallelism is capped by the partition count**: 3 partitions → at most 3 useful consumers.
- Each consumer commits **offsets** per partition; that is the checkpoint.
- **Retention** (time or size) lets you replay; **log compaction** keeps the latest record per key.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A topic with three partitions feeding a consumer group of two consumers; each partition goes to exactly one consumer.">
<defs><marker id="d468a4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="15" y="20" width="190" height="200" rx="8"/>
<text class="s m" x="110" y="40" text-anchor="middle">topic: events</text>
<rect class="bxa" x="30" y="55" width="160" height="40" rx="4"/><text class="s" x="38" y="79">P0</text>
<rect class="fa" x="72" y="69" width="12" height="12"/><rect class="fa" x="92" y="69" width="12" height="12"/><rect class="fa" x="112" y="69" width="12" height="12"/><rect class="fa" x="132" y="69" width="12" height="12"/><rect class="fa" x="152" y="69" width="12" height="12"/>
<rect class="bxa" x="30" y="115" width="160" height="40" rx="4"/><text class="s" x="38" y="139">P1</text>
<rect class="fa" x="72" y="129" width="12" height="12"/><rect class="fa" x="92" y="129" width="12" height="12"/><rect class="fa" x="112" y="129" width="12" height="12"/><rect class="fa" x="132" y="129" width="12" height="12"/>
<rect class="bxa" x="30" y="175" width="160" height="40" rx="4"/><text class="s" x="38" y="199">P2</text>
<rect class="fa" x="72" y="189" width="12" height="12"/><rect class="fa" x="92" y="189" width="12" height="12"/><rect class="fa" x="112" y="189" width="12" height="12"/>
<rect class="bxo" x="310" y="75" width="130" height="46" rx="6"/><text class="s" x="375" y="103" text-anchor="middle">consumer 1</text>
<rect class="bxo" x="310" y="165" width="130" height="46" rx="6"/><text class="s" x="375" y="193" text-anchor="middle">consumer 2</text>
<path class="ln" d="M190,75 H250 V98 H305" marker-end="url(#d468a4)"/>
<path class="ln" d="M190,135 H250 V188 H305" marker-end="url(#d468a4)"/>
<path class="ln" d="M190,195 H305" marker-end="url(#d468a4)"/>
<text class="s m" x="15" y="245">3 partitions → at most 3 useful consumers in this group</text>
</svg>
<figcaption>Partitions are the unit of both order and parallelism: each one is assigned to exactly one consumer in the group.</figcaption>
</figure>

### At-least-once, exactly-once, and why it is hard

If a consumer crashes after processing but before committing its offset, the events are replayed → **at-least-once** (duplicates possible). **Exactly-once** needs the offset commit and the output write in one transaction (Kafka transactions, or an idempotent sink keyed by event id). Most pipelines choose at-least-once plus idempotent writes, because it is simpler and survives everything.

### Event time vs processing time

- **Processing time** is when the engine sees the event; simple, but a replay or a backlog changes the answer.
- **Event time** is when it happened, embedded in the record. It is what "last 5 minutes of user activity" actually means.
- **Watermarks** signal progress in event time: "I believe I have seen everything before t". A window fires when the watermark passes its end. Anything older arriving afterwards is **late data** → dropped, or sent to a side output, or the window re-fires with an update (Flink docs).

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Event-time axis with a watermark at 6 firing a window that ends at 5; an event at time 4 arriving after the watermark is late data.">
<defs><marker id="d468a5" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="40" y="60" width="200" height="8" rx="3"/>
<text class="s" x="40" y="53">window [0,5)</text>
<path class="ln" d="M40,100 H440"/>
<path class="ln" d="M40,100 V106"/><path class="ln" d="M80,100 V106"/><path class="ln" d="M120,100 V106"/><path class="ln" d="M160,100 V106"/><path class="ln" d="M200,100 V106"/><path class="ln" d="M240,100 V106"/><path class="ln" d="M280,100 V106"/><path class="ln" d="M320,100 V106"/><path class="ln" d="M360,100 V106"/><path class="ln" d="M400,100 V106"/><path class="ln" d="M440,100 V106"/>
<text class="s m" x="40" y="120" text-anchor="middle">0</text><text class="s m" x="120" y="120" text-anchor="middle">2</text><text class="s m" x="200" y="120" text-anchor="middle">4</text><text class="s m" x="280" y="120" text-anchor="middle">6</text><text class="s m" x="360" y="120" text-anchor="middle">8</text><text class="s m" x="440" y="120" text-anchor="middle">10</text>
<circle class="fo" cx="120" cy="88" r="5"/><circle class="fo" cx="160" cy="88" r="5"/><circle class="fo" cx="240" cy="88" r="5"/><circle class="fo" cx="320" cy="88" r="5"/>
<path class="lw dash" d="M280,50 V150"/>
<text class="s wa" x="286" y="45">watermark = 6</text>
<circle class="fw" cx="200" cy="140" r="5"/>
<text class="s wa" x="212" y="145">late event t=4 → dropped or side output</text>
<text class="s m" x="40" y="190">event time = when it happened</text>
<text class="s m" x="40" y="210">processing time = when we see it</text>
</svg>
<figcaption>The watermark says "all events before 6 are in"; the event at 4 arriving later is late and cannot join the window that already fired.</figcaption>
</figure>

### Engines, briefly

- **Flink** — true event-at-a-time, event time and watermarks, keyed state, checkpoints; credit-based flow control provides backpressure end to end.
- **Spark Structured Streaming** — micro-batch by default (about 100 ms granularity) with exactly-once via checkpointing and replayable sources; continuous processing (about 1 ms) is at-least-once and limited to a few operators; newer Real-Time Mode targets low latency for supported stateful operations.
- **Kafka Streams** — a library, not a cluster: local RocksDB state stores backed by a changelog topic; on failure the state is restored by replaying the changelog.

### The model in the stream

Typical ML streaming job: enrich each event with features (join against a compacted topic or a feature store), score it with a small model embedded in the operator, or call an inference service for a big one, then window-aggregate and write to a sink. Scale consumers with **KEDA on Kafka lag** (or queue depth), keep retention long enough to replay after a bug fix, and treat lag as the health metric — not CPU.

## Hybrid: real systems use all three

- **Near-real-time with a queue** bridges online and batch: SageMaker Asynchronous Inference accepts up to 1 GB payloads, processes for up to an hour, queues requests, autoscales to zero, and keeps queued requests for 6 hours. The client gets an object location, not an answer.
- **Lambda architecture** = batch layer (correct, slow) + speed layer (fast, approximate); **Kappa** = one streaming path only, with replay for corrections.
- **Feature stores** (Feast): offline store for training with point-in-time joins, online store for serving, and *materialization* copying features from one to the other. Same definition, two serving modes.
- **Two-tower retrieval**: the item tower runs in batch to precompute embeddings; the query tower runs online per request. The expensive half is batch, the cheap half is real-time.

## Decision table

| Question | Real-time | Batch | Streaming |
| --- | --- | --- | --- |
| Who waits? | a user or another service | a schedule | a downstream system |
| Deadline | p95/p99 ms | hours | seconds, measured as lag |
| Metric | latency, throughput | cost per row | lag, freshness, correctness |
| Typical stack | FastAPI/Triton/vLLM on K8s | SageMaker Batch Transform, Vertex AI, OpenAI Batch, Ray Data | Kafka + Flink/Spark/Kafka Streams |
| Failure mode | queue grows, p99 explodes | stale results, huge reruns | lag grows, duplicates, late data |
| Use when | interactive, per-request decisions | backfills, bulk scoring, embeddings | dashboards, alerts, live features |

## Gotchas

- **A p50 SLO is not an SLO.** Measure p95/p99 and the queue, not just the model.
- **`async def` around a blocking model call** freezes the whole worker. Use `def` or a threadpool.
- **`--workers N` multiplies model memory by N.** One worker per GPU, replicas outside.
- **Kafka parallelism = partition count.** Give the topic enough partitions before you need them; re-partitioning breaks key order.
- **Batch APIs are cheap because they are allowed to be late.** A 24-hour batch is not a real-time fallback.
- **Streaming is not "real-time with more steps".** Event time, watermarks, exactly-once and state recovery are the actual work.
- **Test the serving mode, not just the model.** The same weights fail differently behind a queue, a batch job and a consumer group.

## Sources

- FastAPI, *Concurrency and async / await*: https://fastapi.tiangolo.com/async/
- FastAPI, *First Steps* (OpenAPI, `/docs`): https://fastapi.tiangolo.com/tutorial/first-steps/
- FastAPI, *Metadata and Docs URLs*: https://fastapi.tiangolo.com/tutorial/metadata/
- FastAPI, *Server-Sent Events*: https://fastapi.tiangolo.com/tutorial/server-sent-events/
- Uvicorn, *Settings* (`--workers`): https://uvicorn.dev/settings
- MDN, *Using server-sent events*: https://developer.mozilla.org/docs/Web/API/Server-sent_events/Using_server-sent_events
- MDN, *429 Too Many Requests*: https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status/429
- AWS SDKs, *Retry behavior*: https://docs.aws.amazon.com/sdkref/latest/guide/feature-retry-behavior.html
- AWS, *Making retries safe with idempotent APIs*: https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/
- NVIDIA Triton, *Batchers*: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html
- vLLM, *Inside vLLM* (continuous batching): https://vllm.ai/blog/2025-09-05-anatomy-of-vllm
- Kubernetes, *Liveness, Readiness and Startup Probes*: https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/
- Amazon SageMaker, *Batch transform*: https://docs.aws.amazon.com/sagemaker/latest/dg/batch-transform.html
- Amazon SageMaker, *Asynchronous inference*: https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference.html
- OpenAI, *Batch API*: https://developers.openai.com/api/docs/guides/batch
- Ray Data, *Offline batch inference*: https://docs.ray.io/en/latest/data/batch-inference.html
- Apache Kafka, *Introduction* (partitions, consumer groups): https://kafka.apache.org/10/getting-started/introduction/
- Apache Kafka, *Architecture* (Kafka Streams state stores): https://kafka.apache.org/44/streams/architecture
- Apache Flink, *Timely stream processing* (event time, watermarks): https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/
- Apache Flink, *A deep dive into Flink's network stack* (credit-based flow control): https://flink.apache.org/2019/06/05/a-deep-dive-into-flinks-network-stack
- Apache Spark, *Structured Streaming programming guide*: https://spark.apache.org/docs/latest/streaming/apis-on-dataframes-and-datasets.html
- KEDA, *Apache Kafka scaler*: https://keda.sh/docs/2.21/scalers/apache-kafka
- Confluent, *Monitor Kafka consumer lag*: https://docs.confluent.io/cloud/current/monitoring/monitor-lag.html
- Confluent, *Limited retention event stream*: https://developer.confluent.io/patterns/event-storage/limited-retention-event-stream
- Feast, *Architecture* (offline/online store, materialization): https://docs.feast.dev/getting-started/architecture
- Google Cloud, *Two-tower retrieval for candidate generation*: https://docs.cloud.google.com/architecture/implement-two-tower-retrieval-large-scale-candidate-generation
- Microsoft Learn, *Big data architectures* (Lambda and Kappa): https://learn.microsoft.com/en-us/azure/architecture/databases/guide/big-data-architectures
- nginx, *ngx_http_proxy_module* (`proxy_buffering`): https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_buffering
