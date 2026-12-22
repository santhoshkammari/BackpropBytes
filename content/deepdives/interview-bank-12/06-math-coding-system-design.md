# Band E — Math, coding and system design

Q53–Q60. The questions where you have to produce something: a number with units, working code, or a structure for an ambiguous system.

<figure class="dg">
<svg viewBox="0 0 480 204" role="img" aria-label="Three columns show what each question type is scoring. Math: state assumptions, units and scale, plug in numbers, sanity-check. Coding: edge cases first, talk while typing, run the example, test then optimize. System design: clarify scope, data to model to serve, monitor failures, name trade-offs.">
<text class="h" x="240" y="22" text-anchor="middle">What the interviewer is really scoring</text>
<rect class="bx" x="10" y="40" width="145" height="124" rx="6"/>
<text class="h" x="82" y="64" text-anchor="middle">Math</text>
<text class="s" x="82" y="88" text-anchor="middle">state assumptions</text>
<text class="s" x="82" y="106" text-anchor="middle">units and scale</text>
<text class="s" x="82" y="124" text-anchor="middle">plug in numbers</text>
<text class="s" x="82" y="142" text-anchor="middle">sanity-check</text>
<rect class="bx" x="167" y="40" width="145" height="124" rx="6"/>
<text class="h" x="239" y="64" text-anchor="middle">Coding</text>
<text class="s" x="239" y="88" text-anchor="middle">edge cases first</text>
<text class="s" x="239" y="106" text-anchor="middle">talk while typing</text>
<text class="s" x="239" y="124" text-anchor="middle">run the example</text>
<text class="s" x="239" y="142" text-anchor="middle">test, then optimize</text>
<rect class="bx" x="324" y="40" width="145" height="124" rx="6"/>
<text class="h" x="396" y="64" text-anchor="middle">System design</text>
<text class="s" x="396" y="88" text-anchor="middle">clarify scope</text>
<text class="s" x="396" y="106" text-anchor="middle">data → model → serve</text>
<text class="s" x="396" y="124" text-anchor="middle">monitor failures</text>
<text class="s" x="396" y="142" text-anchor="middle">name trade-offs</text>
<text class="s m" x="240" y="188" text-anchor="middle">In all three: say the plan, do it, then check it out loud.</text>
</svg>
<figcaption>Each question type checks a different muscle; play to it.</figcaption>
</figure>

### 53. (math) A/B sample size: 10% baseline, 1 pp lift, 80% power, α = 0.05.

n per arm ≈ 16 p(1 − p) / Δ² = 16 × 0.1 × 0.9 / 0.01² = 14,400. The exact normal approximation gives 2(1.96 + 0.84)² × 0.09 / 0.0001 ≈ 14,100. So about 14k users per arm, 28k total, before exposure dilution. Halving the MDE to 0.5 pp quadruples the sample: the MDE scales as 1/√n. Compute this before the test, not after, or you will be tempted to peek.

**Learn:** [Experimentation](../parts/12-mlops.html#experimentation-tracking-registry-evaluation-a-b-tests) · [Model development long read](../notes/model-development.html)

### 54. (math) Can a 13B model in fp16 run inference on a 24 GB GPU?

Weights: 13B × 2 bytes = 26 GB, already over 24 GB before any KV cache. Options: int8 (≈13 GB) or int4 (≈6.5 GB), shard across two GPUs, or offload layers to CPU (slow). The KV cache is the second bill: for 40 layers, 40 heads, head dim 128, fp16, it is 2 × 40 × 40 × 128 × 2 = 819,200 B ≈ 0.78 MiB per token, so 4k context costs ≈ 3.2 GiB per request. With int8 weights and a 4k context you have room for only two or three concurrent requests. This is why grouped-query attention and paged KV matter.

**Learn:** [Compute, hardware and cloud](../parts/12-mlops.html#compute-hardware-containers-kubernetes-cloud) · [Infrastructure and cloud long read](../notes/infrastructure-cloud.html)

### 55. (math) At 80% utilization, what latency should you expect?

For M/M/1, queue wait = ρ/(1 − ρ) × service time. At ρ = 0.8 that is 4× service time waiting (5× including service); at 0.9 it is 9× (10× total); at 0.5 it is 1× (2× total). So running at 80% average utilization means the p99 is far worse than the average, and any burst tips into timeouts. Plan capacity for the utilization that meets the p99 SLO using the measured service-time distribution, not the mean. Little's law (L = λW) converts between concurrency, throughput and latency for the whole system.

**Learn:** [Deployment and serving](../parts/12-mlops.html#deployment-serving) · [Deployment and serving long read](../notes/deployment-serving.html)

### 56. (coding) Write a PSI function with NumPy.

```python
import numpy as np

def psi(expected, actual, bins=10, eps=1e-6):
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))
```

Talk track: bins come from the reference so they stay stable; `eps` avoids log(0); the value is symmetric KL; 0.1 and 0.25 are conventions, not laws. Test it against the worked example: `[0.5, 0.3, 0.2]` versus `[0.4, 0.35, 0.25]` should give ≈ 0.041.

**Learn:** [Monitoring, drift and observability](../parts/12-mlops.html#monitoring-drift-observability) · [Monitoring and observability long read](../notes/monitoring-observability.html)

### 57. (coding) Write a CUSUM detector.

```python
def cusum(xs, target, slack=0.5, threshold=5.0):
    pos = neg = 0.0
    alerts = []
    for i, x in enumerate(xs):
        pos = max(0.0, pos + x - target - slack)
        neg = max(0.0, neg - x + target - slack)
        if pos > threshold or neg > threshold:
            alerts.append((i, "up" if pos > threshold else "down"))
            pos = neg = 0.0
    return alerts
```

Talk track: `slack` is the tolerated deviation and `threshold` the evidence required; together they set the false-alarm versus detection-delay trade-off (average run length). Normalize inputs to z-scores if features have different scales, and reset after an alert so one incident does not fire forever.

**Learn:** [Monitoring, drift and observability](../parts/12-mlops.html#monitoring-drift-observability) · [Monitoring and observability long read](../notes/monitoring-observability.html)

### 58. (coding) Write a point-in-time feature join with pandas.

```python
import pandas as pd

def pit_join(events, features):
    # events:   entity_id, event_time, label
    # features: entity_id, valid_from, feature
    events = events.sort_values("event_time")
    features = features.sort_values("valid_from")
    joined = pd.merge_asof(events, features, left_on="event_time",
                           right_on="valid_from", by="entity_id",
                           direction="backward")
    assert (joined["valid_from"] <= joined["event_time"]).all()
    return joined
```

Talk track: `direction="backward"` takes the latest feature row at or before the event; `by` keeps entities apart; both frames must be sorted by their keys. The assertion is the point of the exercise. Compare against a naive join to show how much leakage inflates the offline metric.

**Learn:** [Data foundations](../parts/12-mlops.html#data-foundations) · [Data infrastructure long read](../notes/data-infrastructure.html)

### 59. (system design) Design a real-time fraud detection system.

Clarify first: payment authorization, p99 under 100 ms, extreme class imbalance, labels via chargebacks 60–120 days later, and the business cost of a false decline versus fraud loss. Data and features: transactions, merchant, device, account history; velocity aggregates from streaming plus account profile from batch, served from a feature store with point-in-time correctness. Model: gradient-boosted trees as a strong baseline, a sequence model for behavior, calibrated probabilities with a cost-based threshold, and rules as a first-pass cascade. Serving: a synchronous API with a strict timeout, fallback to rules if the feature store is slow, hot features cached. Training: replay events, handle label delay, and fix the feedback loop (declined transactions are never labeled, so keep a random holdout). Monitoring: score distribution, decline rate, feature freshness, chargeback rate by slice, drift. Retrain on schedule or drift, then shadow and canary. Failure modes: stale features, upstream outage, threshold drift, adversarial adaptation.

**Learn:** [System design and optimization](../parts/12-mlops.html#system-design-optimization) · [ML system design long read](../notes/ml-system-design.html)

### 60. (system design) Design a RAG assistant over internal documents.

Clarify users, corpus size, freshness, access control, latency and cost. Ingestion: connectors, parsing (layout or OCR), structure-aware chunking, embeddings, an index with metadata, incremental updates and deletes. Retrieval: hybrid BM25 plus dense, filter by ACL, rerank the top-k. Generation: a prompt that requires citations, refuses when there is no context, and passes guardrails. Serving: API gateway, streaming, cache, rate limits, per-user auth. Evaluation: a golden Q/A set, retrieval recall, groundedness, judge plus human review. Monitoring: latency, tokens and cost, empty-retrieval rate, thumbs, citation correctness, index freshness. Failure modes: stale index after a document changes, an embedding-model upgrade that forces a full reindex, prompt injection hidden in documents (treat retrieved text as data), ACL leakage, context overflow. Roll out shadow, then canary.

**Learn:** [LLMOps](../parts/12-mlops.html#llmops-engineering-with-foundation-models) · [AI engineering long read](../notes/ai-engineering-with-foundation-models.html)
