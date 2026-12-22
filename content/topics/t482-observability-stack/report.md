# 482 — The Observability Stack: Logs, Metrics, Traces for ML

**Part:** 12 MLOps > Monitoring, Drift & Observability
**Status:** done
**Started:** 2026-12-22
**Method:** Read the primary docs (OpenTelemetry, Prometheus, Grafana, Google SRE, NannyML, vLLM, NVIDIA DCGM) → source notes → this report.

## What observability means

Observability is the ability to understand a system's internal state from its outputs. A system is observable when its operators can ask new questions about it without shipping new code to answer them. That is the difference from plain monitoring:

- **Monitoring** collects, aggregates and displays known signals, and checks them against known rules. It answers questions you thought of in advance.
- **Observability** is the broader property that lets you answer questions you did not anticipate ("why did predictions for Brazilian users flip on Tuesday?"). It works because the data you recorded is rich enough to be sliced in new ways afterwards.

OpenTelemetry's primer puts it the same way: observability lets you ask questions about a system "without knowing its inner workings" and handle "unknown unknowns". Google's SRE book adds the operational split: monitoring tells you *what is broken*, observability work is what lets you find *why*. CNCF's glossary defines it as the degree to which a system can generate actionable insights.

The ML twist is that a model can be perfectly "up" and completely wrong. A broken model still returns valid JSON with a 200 status. Uptime, error rate and latency can all be green while the business metric quietly collapses. So an ML observability stack needs everything a normal service needs, **plus** signals about the data and the predictions, and it needs them linked well enough to reconstruct what the model saw and did.

## The three signals and the question each answers

Telemetry is the data a system emits about itself. The industry settled on three core signal types, and OpenTelemetry treats all three as first-class:

| Signal | Shape | Question it answers | Cost model | ML use |
|---|---|---|---|---|
| **Metrics** | Numbers aggregated over time, with labels | "Is it getting worse, and how fast?" | Cheap per series, but each label set costs RAM/CPU/disk/network | Latency, error rate, QPS, GPU use, confidence distribution, drift scores |
| **Logs** | Timestamped records, structured or unstructured | "What exactly happened to this one thing?" | Expensive per event; grows with traffic | Prediction records, feature snapshots, errors, audit trail |
| **Traces** | Trees of spans sharing one trace id | "Where did this request spend its time and what did it touch?" | Sampled, but spans are large and storage-heavy | One prediction end to end: gateway → features → model → post-process |

There is no winner. Metrics are cheap and blind to individual events. Logs are precise and expensive. Traces are causal and sampled. A stack that only has one of the three leaves a class of question unanswerable.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="Three columns for logs, metrics and traces. Logs answer what happened to one event, metrics answer whether things are getting worse, traces answer where one request spent its time. All three share identifiers such as trace id, prediction id and model version.">
<text class="h" x="16" y="22">Three signals, three different questions</text>
<rect class="bxa" x="16" y="38" width="150" height="38" rx="6"/>
<text x="91" y="63" text-anchor="middle">logs</text>
<rect class="bxa" x="185" y="38" width="150" height="38" rx="6"/>
<text x="260" y="63" text-anchor="middle">metrics</text>
<rect class="bxa" x="354" y="38" width="150" height="38" rx="6"/>
<text x="429" y="63" text-anchor="middle">traces</text>
<text class="s" x="91" y="102" text-anchor="middle">what happened</text>
<text class="s" x="91" y="118" text-anchor="middle">to this one event?</text>
<text class="s" x="260" y="102" text-anchor="middle">is it getting worse,</text>
<text class="s" x="260" y="118" text-anchor="middle">and how fast?</text>
<text class="s" x="429" y="102" text-anchor="middle">where did this request</text>
<text class="s" x="429" y="118" text-anchor="middle">spend its time?</text>
<text class="s m" x="91" y="150" text-anchor="middle">expensive per event</text>
<text class="s m" x="260" y="150" text-anchor="middle">cheap per series</text>
<text class="s m" x="429" y="150" text-anchor="middle">sampled</text>
<path class="ln" d="M91,168 V196" marker-end="url(#r482a)"/>
<path class="ln" d="M260,168 V196" marker-end="url(#r482a)"/>
<path class="ln" d="M429,168 V196" marker-end="url(#r482a)"/>
<defs><marker id="r482a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="16" y="198" width="488" height="52" rx="6"/>
<text class="s" x="260" y="220" text-anchor="middle">shared identifiers make the three join up:</text>
<text class="s mono" x="260" y="240" text-anchor="middle">trace_id · span_id · prediction_id · model_version</text>
<text class="s m" x="16" y="278">No single signal answers everything: aggregate, exact, and causal are different jobs.</text>
</svg>
<figcaption>Metrics say something moved, logs say exactly what, traces say where in the request it happened. Shared IDs let you jump between them.</figcaption>
</figure>

## Metrics

### The data model

Prometheus stores everything as **time series**: streams of timestamped values that belong to one metric name plus one set of labelled dimensions. A sample is a `float64` value (or a native histogram) with a millisecond timestamp. The identity of a series is:

```text
<metric name>{<label name>="<label value>", ...}
# e.g.
http_requests_total{method="POST", handler="/messages"}
```

Change any label value, add or remove a label, and you get a **new time series**. That one rule explains both the power and the cost of the metrics layer.

The four classic metric types:

- **Counter** — monotonic; only goes up, resets to zero on restart. Requests served, errors, tokens generated. Query with `rate()`.
- **Gauge** — goes up and down. Queue length, memory in use, PSI score, KV cache usage.
- **Histogram** — bucketed observations plus `_sum` and `_count`. Latency, request size, tokens per request. Quantiles are computed at query time with `histogram_quantile()`.
- **Summary** — pre-computed quantiles at instrumentation time. Accurate for one process, but **not aggregatable** across replicas, and the quantile and window are fixed when you instrument.

The histograms-versus-summaries distinction matters in serving: if you run eight model replicas and want the overall p95 latency, you cannot average eight summaries. You can aggregate histogram buckets. Classic histograms pay per bucket (one series each); native histograms store the whole distribution as one composite sample and are the recommended default where the client library supports them.

### Pull, push, and exporters

Prometheus **pulls** metrics over HTTP from a `/metrics` endpoint on each target. The FAQ's reasons are practical: you can start an extra monitoring instance when developing, it is easy to tell whether a target is down, and you can open the endpoint in a browser to see what is there. Short-lived batch jobs push to a **Pushgateway** because they cannot be scraped after they exit.

An **exporter** is a small service that translates some system's state into Prometheus text format. The ML-relevant ones:

- `node_exporter` — CPU, memory, disk, filesystem.
- `dcgm-exporter` (NVIDIA) — GPU telemetry from DCGM in Prometheus format: utilization, memory, temperature, power, errors. It ships with a Grafana dashboard.
- The model server itself. vLLM exposes a Prometheus-compatible `/metrics` endpoint with a `vllm:` prefix: `vllm:num_requests_running` (gauge), `vllm:kv_cache_usage_perc` (gauge), `vllm:prompt_tokens_total` and `vllm:generation_tokens_total` (counters), and histograms for `vllm:time_to_first_token_seconds` (TTFT), `vllm:inter_token_latency_seconds` (ITL), `vllm:request_time_per_output_token_seconds` (TPOT) and `vllm:e2e_request_latency_seconds`.

vLLM's own design notes make the useful split explicit: **server-level metrics** (how full the engine is) help explain **request-level metrics** (the SLOs users feel). That is a general pattern: saturation gauges explain latency histograms.

### Cardinality is the budget

Every distinct label combination is a series that costs memory, CPU, disk and network. Prometheus's instrumentation guide recommends keeping a metric's cardinality below about 10, and treating anything above 100 as a reason to redesign. Its node_exporter example: 10,000 nodes each with tens of filesystem series is 100,000 series and fine; adding a per-user quota label would explode that to millions and is too much.

The OpenTelemetry metrics SDK enforces a **cardinality limit** for exactly this reason. The default is **2000** unique attribute combinations per metric stream. When you hit it, measurements are not dropped: their attributes collapse into one **overflow data point** marked `otel.metric.overflow=true`. The total stays correct, but any query that filters or groups by a dropped attribute undercounts. Resource attributes (`service.name`, `service.instance.id`) are exempt, which is why stable identity belongs on the resource, not on every measurement.

The ML consequence is direct. `model_version`, `route`, `status`, `predicted_class`, `device`, `feature_name` are fine metric labels. `user_id`, `request_id`, `trace_id`, raw feature values and prompt text are not: they belong in logs or traces, where cost scales with volume you control, not with the number of live series.

### The Prometheus + Grafana stack

The open-source metrics stack is a set of single-purpose pieces:

- **Prometheus server** scrapes targets, stores the series locally, evaluates recording and alerting rules. It is designed to be the thing you can still reach during an outage: stand-alone, no distributed storage dependency.
- **Alertmanager** deduplicates, groups, silences and routes alerts to pager, chat or ticket systems.
- **Grafana** queries Prometheus (and other data sources) and renders dashboards, Explore views and alert rules. Prometheus's own FAQ recommends Grafana for production dashboards.
- **Grafana Mimir** for long-term, horizontally scalable, multi-tenant metrics storage when one Prometheus is not enough.
- **Grafana Loki** for logs, **Grafana Tempo** for traces, **Grafana Alloy** as the collector. One query UI over all three is the practical reason teams standardise on Grafana.

For ML the stack looks like:

```text
GPU box:   dcgm-exporter :9400 ─┐
vLLM:      /metrics       :8000 ─┼─> Prometheus ─> Grafana dashboards
app:       /metrics       :8080 ─┘        │
                                         └─> Alertmanager --> page / chat / ticket
```

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="Metrics pipeline. Exporters from GPU, model server and app are scraped by Prometheus, stored as time series, queried with PromQL by Grafana, and alert rules go through Alertmanager. Grafana also queries Loki for logs and Tempo for traces.">
<defs><marker id="r482b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">The metrics path, end to end</text>
<rect class="bx" x="16" y="40" width="130" height="34" rx="5"/>
<text class="s" x="81" y="61" text-anchor="middle">dcgm-exporter</text>
<text class="s m" x="152" y="61">GPU</text>
<rect class="bx" x="16" y="84" width="130" height="34" rx="5"/>
<text class="s" x="81" y="105" text-anchor="middle">vLLM /metrics</text>
<text class="s m" x="152" y="105">LLM</text>
<rect class="bx" x="16" y="128" width="130" height="34" rx="5"/>
<text class="s" x="81" y="149" text-anchor="middle">app /metrics</text>
<text class="s m" x="152" y="149">model</text>
<path class="ln" d="M146,57 H196" marker-end="url(#r482b)"/>
<path class="ln" d="M146,101 H196" marker-end="url(#r482b)"/>
<path class="ln" d="M146,145 H196" marker-end="url(#r482b)"/>
<rect class="bxa" x="198" y="60" width="140" height="82" rx="6"/>
<text x="268" y="88" text-anchor="middle">Prometheus</text>
<text class="s" x="268" y="108" text-anchor="middle">scrape + TSDB</text>
<text class="s" x="268" y="126" text-anchor="middle">PromQL rules</text>
<path class="la" d="M338,84 H398" marker-end="url(#r482b)"/>
<rect class="bxo" x="400" y="60" width="104" height="48" rx="6"/>
<text x="452" y="80" text-anchor="middle">Grafana</text>
<text class="s" x="452" y="98" text-anchor="middle">dashboards</text>
<path class="ln" d="M338,122 V150 H398" marker-end="url(#r482b)"/>
<rect class="bxw" x="400" y="130" width="104" height="40" rx="6"/>
<text class="s" x="452" y="155" text-anchor="middle">Alertmanager</text>
<path class="ln dash" d="M452,170 V196" marker-end="url(#r482b)"/>
<text class="s m" x="452" y="214" text-anchor="middle">page / chat</text>
<rect class="bx" x="16" y="232" width="120" height="34" rx="5"/>
<text class="s" x="76" y="253" text-anchor="middle">Loki (logs)</text>
<rect class="bx" x="146" y="232" width="120" height="34" rx="5"/>
<text class="s" x="206" y="253" text-anchor="middle">Tempo (traces)</text>
<path class="ln" d="M266,249 H360" marker-end="url(#r482b)"/>
<text class="s m" x="366" y="253">one UI</text>
<text class="s m" x="16" y="290">Prometheus keeps metrics; Loki and Tempo keep the detail Grafana links to.</text>
</svg>
<figcaption>Exporters expose numbers, Prometheus scrapes and stores them, Grafana reads them, and Alertmanager routes what should wake a human.</figcaption>
</figure>

### What an ML service should export

A useful minimum set, grouped by what it explains:

- **Traffic**: `ml_predictions_total{model_version, route, predicted_class}`, `ml_requests_total{status}`.
- **Latency**: `ml_prediction_seconds` histogram (not average; averages hide the tail), plus separate histograms for feature fetch, preprocess, inference and post-process.
- **Saturation**: in-flight requests, queue depth, batch size, GPU utilization, GPU memory, KV cache usage.
- **Model shape**: predicted-class counter (a sudden 90% one class is visible here), confidence histogram, prediction count per version.
- **Data health**: null rate per required feature, schema validation failures, PSI/KS as gauges per feature.
- **Business**: conversion, click-through, cost per 1k predictions, delayed accuracy when labels land.

Use `rate()` on counters, never on gauges; export timestamps rather than "seconds since"; and export a zero for known series instead of letting them appear only when something happens.

## Logs

Logs are the most familiar signal and the easiest to make useless. A log line is a timestamped record with optional metadata. OpenTelemetry's logs data model distinguishes **structured** (stable schema, typed fields), **semi-structured** (key=value or JSON without a stable schema) and **unstructured** text. Only the structured kind is reliably queryable at scale.

A log record in OTel carries: timestamp, observed timestamp, `trace_id`, `span_id`, severity text and number, body, resource, instrumentation scope and attributes. The `trace_id`/`span_id` fields are what make a log line joinable to a trace.

### The prediction log

For an ML service, the single most valuable log line is the prediction record. Minimum useful fields:

```python
def prediction_log(model_version, features, prediction, confidence, meta):
    return {
        "prediction_id": str(uuid.uuid4()),
        "ts": time.time(),
        "model_version": model_version,       # which model answered
        "features": features,                 # or a hash + pointer
        "feature_hash": md5(canonical(features)),
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": meta.get("latency_ms"),
        "user_id": meta.get("user_id"),        # join to outcomes
        "experiment_variant": meta.get("variant"),
        "trace_id": meta.get("trace_id"),      # join to traces
    }
```

Why each field earns its cost: `prediction_id` is the correlation key to downstream outcomes and debug sessions; `model_version` is essential during A/B or shadow deploys; the feature snapshot is the only way to reproduce a bad prediction three weeks later; the hash is a compact fingerprint for dedup and lookup.

The cost problem is real. Logging every feature vector for every prediction does not scale on a high-QPS service. The standard compromise is to log the full record to a hot, queryable store with a short TTL (for example 30 to 90 days), log only the hash and metadata to cheap long-term storage, and archive raw payloads only for a bounded sample or on error.

Privacy is not optional. Features often contain user text, emails, addresses or health data. Redact or hash at the producer, never put secrets or PII in span attributes or baggage (OTel explicitly warns about baggage because it crosses service boundaries), and set retention deliberately.

### Loki's model

Loki is a horizontally scalable, multi-tenant log aggregation system "inspired by Prometheus". The key design choice: it **does not index the contents of the logs**, only a set of labels per stream. The whole line is still searchable, but labels narrow how much has to be scanned. That makes it cheap to run and slow for broad content searches. Label design therefore follows the same cardinality discipline as metrics: `namespace`, `app`, `env`, `pod` are fine; `request_id` or `user_id` as labels is a trap. Use LogQL to filter by content, and parse JSON at query time.

## Traces

A **span** is one unit of work: a name, a parent span id (empty at the root), start and end timestamps, attributes, events, links and a status. A **trace** is the tree of spans that share one `trace_id`. Span kinds (`client`, `server`, `internal`, `producer`, `consumer`) tell the backend how to stitch a trace across process boundaries. This is the signal that answers "where in this request did the time go?"

### Context propagation

Distributed tracing only works because the trace context travels with the request. The default propagator uses the W3C Trace Context header:

```text
traceparent: 00-<trace-id>-<parent-id>-<trace-flags>
# e.g. 00-a0892f3577b34da6a3ce929d0e0e4736-f03067aa0ba902b7-01
```

The sending service injects the header; the receiving service extracts it, makes it the current context, and creates child spans with the same trace id. Logs written inside that context get the same ids automatically. Baggage carries arbitrary key-value pairs the same way, which is convenient and a privacy hazard.

### OpenTelemetry

OpenTelemetry is the vendor-neutral standard for generating, collecting and exporting telemetry. It is explicitly **not** a backend. Its pieces:

- A **specification** and **OTLP** protocol for the shape of the data.
- **Semantic conventions** for standard names (`http.request.method`, `service.name`, and the GenAI conventions for model calls, now in a dedicated repository).
- **APIs and SDKs** per language.
- The **Collector**, a proxy with pipelines: receivers → processors → exporters, with fan-out to multiple exporters. It can run as an agent next to the app or as a gateway, and it handles retries, batching, redaction and sampling centrally so the app can offload data quickly.
- A library ecosystem of auto-instrumentation.

The Collector is where you put the policy that the app should not know about: drop noisy attributes, redact PII, sample, fan out to two backends during a migration.

### Sampling

You cannot keep every span at scale. OpenTelemetry describes two families:

- **Head sampling** decides early, typically by hashing the trace id to a percentage (consistent probability sampling). Cheap, stateless, keeps whole traces at a uniform rate, but cannot know that a trace contains an error or high latency.
- **Tail sampling** buffers all spans of a trace and decides after it is complete. You can keep 100% of errors, all slow traces, and 1% of the rest. It is far more useful and far harder: stateful, memory-hungry, and it needs a collector tier designed for it.

Jaeger's architecture docs make the same point from the storage side: the collector writes spans to storage directly or via Kafka as a durable buffer, and Jaeger itself is a distribution of the OTel Collector. Tempo is a trace backend that needs only object storage and integrates Jaeger, Zipkin and OTLP.

### What to trace in an ML request

```python
with tracer.start_as_current_span("ml-prediction") as parent:
    with tracer.start_as_current_span("feature-retrieval"):
        features = fetch_features(user_id)
    with tracer.start_as_current_span("preprocess"):
        tensor = preprocess(features)
    with tracer.start_as_current_span("model-inference"):
        out = model(tensor)
    with tracer.start_as_current_span("postprocess"):
        result = apply_business_rules(out)
    parent.set_attribute("model.version", VERSION)
    parent.set_attribute("model.confidence", float(result.confidence))
```

Useful ML span attributes: `model.name`, `model.version`, `model.provider`, `batch.size`, `input.tokens`, `output.tokens`, `time_to_first_token`, `inference.ms`, `feature_store.hit`, `experiment.variant`. Keep high-cardinality values (prompt text, user id) out of span attributes unless the backend is built for them; attach them as span events or log them with the span id instead.

<figure class="dg">
<svg viewBox="0 0 520 280" role="img" aria-label="A trace waterfall for one prediction. The root span ml-prediction covers feature retrieval, preprocessing, model inference and postprocessing. Feature retrieval is the longest child, so it is the bottleneck. All spans share one trace id that is propagated in the traceparent header.">
<text class="h" x="16" y="22">One prediction, as a trace</text>
<text class="s mono m" x="16" y="44">traceparent: 00-5b8a...-0515...-01</text>
<text class="s" x="16" y="76">ml-prediction</text>
<rect class="bxa" x="150" y="62" width="350" height="18" rx="3"/>
<text class="s" x="16" y="108">feature-retrieval</text>
<rect class="bxw" x="150" y="94" width="180" height="18" rx="3"/>
<text class="s wa" x="340" y="108">longest</text>
<text class="s" x="16" y="140">preprocess</text>
<rect class="bx" x="330" y="126" width="40" height="18" rx="3"/>
<text class="s" x="16" y="172">model-inference</text>
<rect class="bx" x="370" y="158" width="90" height="18" rx="3"/>
<text class="s" x="16" y="204">postprocess</text>
<rect class="bx" x="460" y="190" width="40" height="18" rx="3"/>
<path class="ln" d="M150,226 H500"/>
<text class="s m" x="500" y="242" text-anchor="end">time →</text>
<text class="s m" x="16" y="268">Same trace id in every service and in the log lines: that is the join key.</text>
</svg>
<figcaption>Nested spans turn "it feels slow" into "feature retrieval took 180 of the 210 ms". The trace id is also what a log line or a metric exemplar points back to.</figcaption>
</figure>

## Monitoring dashboard

The dashboard is where the three signals become a decision. Google's SRE book defines it as a summary view of a service's core metrics with filters and selectors, and recommends organising it around the **four golden signals**: latency, traffic, errors, saturation. (For resources rather than requests, the USE method — utilization, saturation, errors — is the complement.)

For ML, one dashboard is not enough. Layer them, and make each layer link down to the next:

1. **SLO / error budget (top).** Are we burning the budget? Page-level burn rate, not a wall of red lines. The SRE workbook's recommended starting parameters for a 99.9% SLO: page at 14.4x burn over 1h (2% of budget), page at 6x over 6h (5%), ticket at 1x over 3d (10%), each checked against a short window (1/12 of the long one) to cut reset time.
2. **Service health.** Request rate, error rate by status, latency p50/p95/p99, in-flight requests, CPU/GPU/memory, pod restarts, queue depth.
3. **Model behaviour.** Prediction class mix, confidence distribution, per-version traffic split, schema-validation failures, null rates, drift scores (PSI/KS) per top feature.
4. **Model quality.** Delayed accuracy/precision/recall/AUC when labels arrive, CBPE-style estimates in between, slice-level metrics for the worst segment.
5. **Business.** Conversion, revenue, cost, complaint rate. This is the layer that says whether any of the above matters.

Dashboard rules that keep it useful: the top row answers "is a user hurt right now?"; every panel has a unit and a threshold drawn on it; every alert panel links to the runbook; deploy and pipeline-run annotations are overlaid on every time series; and each graph can be clicked through to the corresponding traces and logs for the same window. A dashboard nobody can drill from is a poster, not a tool.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="Five dashboard layers stacked from SLO burn rate at the top, then service health, model behaviour, model quality and business metrics. Each layer drills down to the next, and each has a different audience and refresh rate.">
<defs><marker id="r482c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Five layers, one drill-down path</text>
<rect class="bxw" x="16" y="36" width="360" height="36" rx="5"/>
<text x="196" y="59" text-anchor="middle">1 · SLO burn rate</text>
<text class="s m" x="392" y="59">whoever is on call</text>
<path class="ln" d="M196,72 V82" marker-end="url(#r482c)"/>
<rect class="bxa" x="16" y="84" width="360" height="36" rx="5"/>
<text x="196" y="107" text-anchor="middle">2 · service health</text>
<text class="s m" x="392" y="107">on call, real time</text>
<path class="ln" d="M196,120 V130" marker-end="url(#r482c)"/>
<rect class="bx" x="16" y="132" width="360" height="36" rx="5"/>
<text x="196" y="155" text-anchor="middle">3 · model behaviour and drift</text>
<text class="s m" x="392" y="155">ML owner, hourly</text>
<path class="ln" d="M196,168 V178" marker-end="url(#r482c)"/>
<rect class="bx" x="16" y="180" width="360" height="36" rx="5"/>
<text x="196" y="203" text-anchor="middle">4 · model quality</text>
<text class="s m" x="392" y="203">ML owner, when labels land</text>
<path class="ln" d="M196,216 V226" marker-end="url(#r482c)"/>
<rect class="bxo" x="16" y="228" width="360" height="36" rx="5"/>
<text x="196" y="251" text-anchor="middle">5 · business outcome</text>
<text class="s m" x="392" y="251">product and leadership</text>
<text class="s m" x="16" y="288">Each layer narrows the question; the links carry the time window and IDs down.</text>
</svg>
<figcaption>The top layer decides whether to page, the middle layers locate the cause, the bottom layers decide whether the model is actually worth running.</figcaption>
</figure>

## Observability limitations

- **Telemetry is not correctness.** Observability records what the system did, not what it should have done. Without labels, a confident wrong model looks healthy. Drift detection notices distribution change, not the correctness of the new mapping. Estimation methods such as NannyML's CBPE can infer accuracy from calibrated confidence under covariate shift, but they explicitly assume no concept drift; when P(Y|X) changes, confidence stays high while accuracy falls.
- **You only see what you recorded.** "Unknown unknowns" are only answerable if the attributes, ids and payloads you logged are rich enough to slice afterwards. A missing `model_version` label cannot be recovered later. This is why the prediction record schema deserves design review, not an afterthought.
- **Cardinality and cost.** Metrics cost per series, logs per event, traces per span. Every extra label or payload multiplies storage. Prometheus can handle tens of millions of active series, but not user ids as labels. The OTel SDK's 2000-combination limit and its overflow data point are the failure mode in miniature: totals stay right, grouped queries go wrong.
- **Sampling changes what you see.** Head sampling is unbiased but blind to rare errors; tail sampling keeps errors and slow traces but destroys the base rate, so you cannot estimate "what fraction of traffic is slow" from the sampled set. Trace-derived metrics need the sampling policy in mind.
- **Silent failure and blind spots.** The most common production ML incidents are data-pipeline and schema problems, not model math. If the pipeline emits no telemetry about null rates, schema and freshness, the model's healthy-looking latency graph hides the bug.
- **Privacy and retention.** Logs and spans carry user text, prompts, and identifiers. Redaction, hashing, access control and retention policy are part of the stack, not a later chore. Baggage and span attributes cross service boundaries and end up in vendors' storage.
- **Alert fatigue.** A page that fires without an action trains people to ignore pages. Alert on symptoms with SLO burn rates, reserve paging for user-visible urgency, and send everything else to tickets or dashboards.
- **Dashboards rot.** Panels nobody reads, metrics nobody queries, and alert rules that reference deleted series are maintenance debt. The SRE book's rule is blunt: signals that are collected but appear in no dashboard and no alert are candidates for removal.
- **Correlation is not causation.** The trace shows feature retrieval got slower at 19:45; it does not prove the pipeline deploy caused it. Overlay deploys and pipeline runs, then reproduce with the logged features.
- **Vendor and format lock-in.** Proprietary agents and formats make migration expensive. OTel's stated goals are that you own your data and learn one set of APIs; adopting it at the edge is the practical hedge.
- **The observability system itself can fail.** Monitor your monitoring: Prometheus, Alertmanager, the collector and the exporters all need health checks, and a blackbox end-to-end test ("does an alert get from Pushgateway to email?") beats per-component checks.

## A practical checklist for an ML observability stack

1. Emit structured prediction logs with `prediction_id`, `model_version`, feature hash, output, confidence, latency and `trace_id`.
2. Export Prometheus metrics for traffic, latency histograms, saturation, class mix, confidence, schema failures and drift gauges. Keep labels low-cardinality.
3. Instrument the serving path with OTel spans for feature fetch, preprocess, inference and postprocess; propagate W3C context.
4. Run an OTel Collector tier to batch, redact, sample and fan out.
5. Store metrics in Prometheus/Mimir, logs in Loki, traces in Tempo/Jaeger; join them in Grafana with exemplars and trace ids.
6. Define SLOs on the user-visible behaviour (latency, error rate, availability) and page on multi-window burn rates.
7. Add model-quality signals: delayed metrics, proxy estimates, and slice breakdowns.
8. Add data-quality signals before the model sees data: schema, nulls, ranges, freshness.
9. Set retention and privacy policy per signal.
10. Rehearse the 2 AM path: alert → dashboard → trace → logs → reproduce → rollback.

## References

- OpenTelemetry, *What is OpenTelemetry?* — https://opentelemetry.io/docs/what-is-opentelemetry/
- OpenTelemetry, *Observability primer* — https://opentelemetry.io/docs/concepts/observability-primer/
- OpenTelemetry, *Traces* — https://opentelemetry.io/docs/concepts/signals/traces/
- OpenTelemetry, *Metrics* (cardinality limits) — https://opentelemetry.io/docs/concepts/signals/metrics/
- OpenTelemetry, *Logs* — https://opentelemetry.io/docs/concepts/signals/logs/
- OpenTelemetry, *Sampling* — https://opentelemetry.io/docs/concepts/sampling/
- OpenTelemetry, *Context propagation* — https://opentelemetry.io/docs/concepts/context-propagation/
- OpenTelemetry, *Collector* and *Collector architecture* — https://opentelemetry.io/docs/collector/
- OpenTelemetry GenAI semantic conventions — https://github.com/open-telemetry/semantic-conventions-genai
- Prometheus, *Overview* — https://prometheus.io/docs/introduction/overview/
- Prometheus, *Data model* — https://prometheus.io/docs/concepts/data_model/
- Prometheus, *Metric types* — https://prometheus.io/docs/concepts/metric_types/
- Prometheus, *Instrumentation* — https://prometheus.io/docs/practices/instrumentation/
- Prometheus, *Histograms and summaries* — https://prometheus.io/docs/practices/histograms/
- Prometheus, *Alerting* — https://prometheus.io/docs/practices/alerting/
- Prometheus, *FAQ* (pull vs push) — https://prometheus.io/docs/introduction/faq/
- Grafana, *Get started with Grafana* — https://grafana.com/docs/grafana/latest/getting-started/
- Grafana, *Prometheus query editor* (exemplars) — https://grafana.com/docs/grafana/latest/datasources/prometheus/query-editor/
- Grafana, *Loki* — https://grafana.com/docs/loki/latest/get-started/
- Grafana, *Tempo* — https://grafana.com/docs/tempo/latest/
- Grafana, *Mimir* — https://grafana.com/docs/mimir/latest/
- Jaeger, *Architecture* — https://www.jaegertracing.io/docs/2.0/architecture/
- Google SRE Book, *Monitoring Distributed Systems* (golden signals) — https://sre.google/sre-book/monitoring-distributed-systems/
- Google SRE Workbook, *Alerting on SLOs* (burn rates) — https://sre.google/workbook/alerting-on-slos/
- CNCF Glossary, *Observability* — https://glossary.cncf.io/observability/
- NannyML, *Performance estimation* (CBPE and DLE) — https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html
- Evidently, *What is Evidently?* and ML quickstart — https://docs.evidentlyai.com/introduction
- vLLM, *Metrics* design notes — https://docs.vllm.ai/en/latest/design/metrics.html
- NVIDIA, *DCGM Exporter* — https://github.com/NVIDIA/dcgm-exporter
- Made With ML, *Monitoring Machine Learning Systems* — https://madewithml.com/courses/mlops/monitoring/
- BackpropBytes long read, *Monitoring & Observability* (ch15-06) — the same-section source notes for this topic.
