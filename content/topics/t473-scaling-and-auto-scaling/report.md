# 473 — Opening More Locations: Scaling and Auto-Scaling

**Part:** 12 MLOps > Deployment & Serving
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

One restaurant works. Then the queue is out the door at noon and the dining room is empty at 2 AM. You could hire a faster chef (vertical scaling) or open more kitchens (horizontal scaling). Autoscaling is the second one, automated: a control loop watches demand and changes the number of replicas so you neither drop the lunch rush nor pay for the empty room all night.

The long read in this section (Deployment & Serving) covers the basics of scaling in the restaurant story. This note goes deeper: what to scale on, the autoscalers that exist, the queueing math behind a target, what is special about ML and LLM workloads, cold starts, routing, failure modes and cost.

## The problem: demand moves, capacity is slow

A model server has a capacity: some number of requests per second it can serve while meeting the latency SLO (say p95 under 200 ms). Traffic is not constant. It has a daily shape, a weekly shape, bursts, and one-off spikes. If you size for the peak, you pay for the peak every hour. If you size for the average, you fail at the peak. If you size for neither and react late, you fail while the new pods are still loading the model.

Four quantities drive every decision:

- **Replica**: one copy of the model server (a Kubernetes pod, a container instance) with its own copy of the model and its own share of GPU.
- **Capacity per replica**: requests per second one replica serves at the SLO. Measure it; do not guess it.
- **Headroom**: spare capacity kept for bursts and for the failure of one replica.
- **SLO**: the user-facing promise, for example "p95 latency < 200 ms and error rate < 1%".

Autoscaling is a controller, not a magic wand. It reacts to a signal with a delay. Every delay is a window where the SLO is at risk, which is why warm capacity and correct metrics matter more than the autoscaler's brand.

## Two axes: up vs out

**Vertical scaling (scale up)** gives one replica more resources: a bigger GPU, more CPU or RAM. It needs no code change and no load balancer, but it has a hard ceiling, costs jump in steps, and the whole service still sits behind one failure domain. Kubernetes' Vertical Pod Autoscaler (VPA) does this for resource requests: it recommends and applies larger requests, evicting or resizing pods when the recommendation differs from what is set (https://kubernetes.io/docs/concepts/workloads/autoscaling/vertical-pod-autoscale/). VPA is a right-sizing tool, not a latency autoscaler: it reacts over minutes and often restarts pods.

**Horizontal scaling (scale out)** runs more replicas behind a load balancer. It scales nearly linearly until a shared dependency (database, vector store, tokenizer CPU, model download bandwidth) saturates. It requires the server to be stateless or to push state into an external store, because any replica may serve the next request.

There is a third axis that is specific to ML: **model parallelism**. If the model does not fit on one GPU, you split it across GPUs with tensor, pipeline or expert parallelism. That is a fixed deployment topology, not an autoscaling decision. The rule of thumb:

- Model does not fit on one device → model parallelism.
- Model fits, traffic grows → more replicas.
- Both → each replica is itself multi-GPU, and you autoscale the replicas.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: vertical scaling makes one replica bigger, which hits a ceiling and keeps one failure domain. Right: horizontal scaling adds replicas behind a load balancer, which scales nearly linearly but needs stateless servers.">
<defs><marker id="p473a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">Scale up (vertical)</text>
<text class="h" x="360" y="22" text-anchor="middle">Scale out (horizontal)</text>
<rect class="bx" x="80" y="45" width="80" height="40" rx="5"/>
<text x="120" y="70" text-anchor="middle">replica</text>
<path class="ln" d="M120,85 V115" marker-end="url(#p473a)"/>
<rect class="bxa" x="45" y="120" width="150" height="55" rx="5"/>
<text x="120" y="143" text-anchor="middle">same replica</text>
<text class="s m" x="120" y="162" text-anchor="middle">bigger GPU / more RAM</text>
<text class="s m" x="120" y="205" text-anchor="middle">ceiling: one GPU is one GPU</text>
<rect class="bx" x="290" y="45" width="140" height="34" rx="5"/>
<text x="360" y="67" text-anchor="middle">load balancer</text>
<path class="ln" d="M330,79 L285,112" marker-end="url(#p473a)"/>
<path class="ln" d="M360,79 V112" marker-end="url(#p473a)"/>
<path class="ln" d="M390,79 L435,112" marker-end="url(#p473a)"/>
<rect class="bxo" x="255" y="117" width="60" height="36" rx="4"/><text class="s" x="285" y="140" text-anchor="middle">R1</text>
<rect class="bxo" x="330" y="117" width="60" height="36" rx="4"/><text class="s" x="360" y="140" text-anchor="middle">R2</text>
<rect class="bxo" x="405" y="117" width="60" height="36" rx="4"/><text class="s" x="435" y="140" text-anchor="middle">R3</text>
<text class="s m" x="360" y="175" text-anchor="middle">add copies behind the LB</text>
<text class="s m" x="360" y="205" text-anchor="middle">needs stateless servers</text>
<line class="gr" x1="20" y1="235" x2="460" y2="235"/>
<text class="s" x="20" y="260">Vertical: no code change, hard ceiling, one big failure.</text>
<text class="s" x="20" y="282">Horizontal: near-linear, but every replica loads the model.</text>
</svg>
<figcaption>Scale up buys a bigger kitchen; scale out opens more kitchens. Production serving scales out, and reserves scale-up for the single model that no longer fits.</figcaption>
</figure>

## What to scale on

The default HPA metric is CPU utilization. For a GPU model server that is usually the wrong signal. A GPU-bound server can show low CPU while the GPU is saturated, and a CPU-heavy pre/post-processing step can show high CPU while the GPU is idle. Vertex AI's managed endpoints scale on the higher of CPU and GPU at a 60% default target exactly because of this, and its docs warn that an unrelated CPU-hungry process can trigger scale-up even when the GPU is underused (https://cloud.google.com/vertex-ai/docs/predictions/autoscaling).

GPU utilization alone is not much better. It answers "was a kernel running?" not "were requests waiting?". A batch of 1 and a batch of 32 can both show 100% GPU utilization; the second does far more useful work per second.

Better signals, in rough order of usefulness:

| Signal | What it tells you | Trap |
|---|---|---|
| Queue length / waiting requests | Demand already exceeds capacity | Needs a server that exposes it |
| In-flight concurrency | Work the replica is carrying now | Treats a 10 ms and a 2 s request alike |
| p95 latency / TTFT | User pain | Lagging: you scale after the pain |
| GPU SM utilization | Whether the GPU is busy | Busy is not the same as efficient |
| KV-cache usage (LLMs) | Memory pressure and preemption risk | Near 1.0 means queueing, not throughput |
| Batch occupancy | How efficiently the GPU is used | Not a demand signal |
| CPU / memory | Cheap, universal, works for CPU serving | Blind to the GPU |

The rule: **scale on the signal closest to user pain that still leads it**. Queue length leads latency: requests wait before they are slow. Latency is the outcome you are trying to protect, so use it as the SLO and as a guardrail, not necessarily as the trigger.

### Why not run at 95% utilization?

Because latency is not linear in utilization. For a simple single-server queue, waiting time grows roughly as ρ/(1−ρ) times the service time. At 50% utilization the wait is about one service time; at 70% it is about 2.3; at 90% it is about 9; at 95% it is about 19. The exact curve depends on the arrival and service distributions, but the shape does not: there is a knee, and past it every extra percent of utilization costs a lot of latency. Autoscaling targets sit at 60–70% of measured capacity for that reason: enough headroom to absorb a burst, not so much that you pay for idle GPUs.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A latency-versus-load curve: flat at low utilization, rising through a knee around 60 to 70 percent, and climbing steeply toward the SLO and beyond as utilization approaches 100 percent.">
<defs><marker id="p473c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M60,250 H450" marker-end="url(#p473c)"/>
<path class="ln" d="M60,250 V40" marker-end="url(#p473c)"/>
<text class="s m" x="20" y="32">p95 latency</text>
<text class="s m" x="450" y="292" text-anchor="end">offered load</text>
<text class="s m" x="60" y="270" text-anchor="middle">0</text>
<text class="s m" x="200" y="270" text-anchor="middle">50%</text>
<text class="s m" x="290" y="270" text-anchor="middle">70%</text>
<text class="s m" x="370" y="270" text-anchor="middle">90%</text>
<text class="s m" x="438" y="270" text-anchor="middle">100%</text>
<line class="gr dash" x1="60" y1="150" x2="450" y2="150"/>
<text class="s m" x="70" y="144">SLO</text>
<path class="la" d="M60,235 C150,233 220,230 270,224 C310,218 335,205 355,180 C380,148 395,110 415,55"/>
<circle class="fa" cx="300" cy="219" r="4"/>
<text class="s ac" x="300" y="205" text-anchor="middle">target</text>
<text class="s m" x="130" y="215">cheap headroom</text>
<text class="s m" x="380" y="120">collapse</text>
</svg>
<figcaption>Latency is flat until the knee, then explodes. The target is 60–70% of tested capacity, not the highest number the GPU can reach.</figcaption>
</figure>

## The control loop

Every autoscaler is a loop: read a metric, compare it to a target, compute a desired replica count, apply it, wait, repeat.

Kubernetes' Horizontal Pod Autoscaler (HPA) is the reference implementation. Its formula is a ratio:

`desiredReplicas = ceil(currentReplicas × currentMetricValue / desiredMetricValue)`

If the current metric is 200 and the target is 100, double the replicas; if it is 50, halve them. The controller skips a scaling action when the ratio is within a tolerance (0.1 by default, i.e. ±10%). If several metrics are configured, it computes a desired count for each and takes the largest. It also keeps the highest recommendation seen inside the downscale stabilization window (5 minutes by default) before scaling down, which prevents flapping. The v2 API adds `behavior.scaleUp` / `behavior.scaleDown` policies to cap how fast replicas may change (https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/).

HPA reads metrics from aggregated APIs. CPU and memory come from `metrics.k8s.io`, normally served by Metrics Server. Custom metrics come from `custom.metrics.k8s.io` or `external.metrics.k8s.io`; the Prometheus Adapter is the common bridge that exposes Prometheus queries there (https://github.com/kubernetes-sigs/prometheus-adapter). KEDA installs its own metrics server and creates an HPA behind the scenes.

Two traps live in this loop:

- **Averaging hides the hot pod.** HPA computes an average across pods. If one replica is pinned at 100% and three are idle, the average looks fine. Per-pod metrics or max aggregation are safer for heterogeneous work.
- **Utilization is relative to requests.** For resource metrics, HPA divides usage by the pod's resource request. If you request 8 CPUs but use 1, utilization looks like 12% and HPA will never scale, even if the process is actually latency-bound. Right-size requests first (VPA is good at this offline), then autoscale.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="The autoscaling loop: traffic arrives, serves on replicas, replicas emit metrics, the autoscaler reads them and sets the replica count. Clockwise from the top: metrics, autoscaler, replicas, traffic.">
<defs><marker id="p473b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="170" y="25" width="140" height="46" rx="6"/>
<text x="240" y="46" text-anchor="middle">metrics</text>
<text class="s m" x="240" y="62" text-anchor="middle">queue, p95, GPU, KV</text>
<rect class="bx" x="330" y="105" width="130" height="46" rx="6"/>
<text x="395" y="126" text-anchor="middle">autoscaler</text>
<text class="s m" x="395" y="142" text-anchor="middle">HPA / KEDA / KPA</text>
<rect class="bxo" x="170" y="185" width="140" height="46" rx="6"/>
<text x="240" y="206" text-anchor="middle">replicas</text>
<text class="s m" x="240" y="222" text-anchor="middle">pods serving</text>
<rect class="bx" x="20" y="105" width="130" height="46" rx="6"/>
<text x="85" y="126" text-anchor="middle">traffic</text>
<text class="s m" x="85" y="142" text-anchor="middle">users + LB</text>
<path class="ln" d="M310,48 C330,60 345,80 360,103" marker-end="url(#p473b)"/>
<path class="ln" d="M395,151 C395,180 360,200 312,205" marker-end="url(#p473b)"/>
<path class="ln" d="M170,208 C130,205 90,185 85,153" marker-end="url(#p473b)"/>
<path class="ln" d="M85,105 C90,75 120,55 168,50" marker-end="url(#p473b)"/>
<text class="s m" x="338" y="80">read</text>
<text class="s m" x="404" y="180">set count</text>
<text class="s m" x="100" y="222">requests</text>
<text class="s m" x="100" y="58">arrive</text>
</svg>
<figcaption>The loop: traffic produces metrics, the autoscaler turns metrics into a replica count, replicas serve the traffic. Every arrow adds delay, and delay is where SLOs break.</figcaption>
</figure>

## The autoscaler family

There is no single autoscaler. Pick by where the demand signal lives and whether zero is allowed.

| Tool | Scope | Metric source | Scale to zero | Typical use |
|---|---|---|---|---|
| HPA | pod replicas | resource, custom, external | no (alpha) | CPU/memory or a custom metric |
| KEDA | replicas, jobs | dozens of scalers: Kafka, Prometheus, cron, SQS | yes | queue-driven workers, batch |
| Knative KPA | revisions | concurrency or RPS | yes | HTTP services, model gateways |
| KServe | InferenceService | Knative metrics | yes (`minReplicas: 0`) | model servers on Kubernetes |
| Ray Serve | deployments | ongoing requests / queue | yes if `min_replicas: 0` | Python serving graphs |
| Vertex AI | deployed model | CPU, GPU, custom | preview | managed endpoints |
| Karpenter / Cluster Autoscaler | nodes | pending pods | zero nodes | GPU node pools |

HPA does not scale to zero in practice: `minReplicas` defaults to 1, and scale-to-zero is an alpha feature that needs an object or external metric. KEDA and Knative's KPA make it a first-class behavior.

**KEDA** is the event-driven layer. It watches an event source and feeds the value to an HPA it owns. It separates the *activation* threshold (when to go from 0 to 1) from the *scaling* threshold (how many replicas above 1), which is exactly what a bursty queue needs (https://keda.sh/docs/2.16/concepts/scaling-deployments/). Its Kafka scaler uses consumer lag (`lagThreshold`), its Prometheus scaler runs an arbitrary query with a `threshold` and `activationThreshold` (https://keda.sh/docs/2.16/scalers/apache-kafka/, https://keda.sh/docs/2.16/scalers/prometheus/). Its cron scaler handles the known daily shape: scale up before the 9 AM rush instead of after it (https://keda.sh/docs/2.16/scalers/cron/).

**Knative's KPA** is built for request-serving. It scales on concurrency (default target 100, with an effective target of 70% of that by default) or on requests per second, uses a 60-second stable window and a 6-second panic window, and enters panic mode at 2× the target so it can react faster to a sudden burst. It scales to zero and buffers requests in the Activator while a revision has no pods. Knative's HPA class does not scale to zero; the KPA does (https://knative.dev/docs/serving/autoscaling/autoscaler-types/, https://knative.dev/docs/serving/load-balancing/).

**KServe** wraps a model in an InferenceService on top of Knative. You set `scaleTarget` and `scaleMetric` (concurrency is the common one), and `minReplicas: 0` enables scale-to-zero, which is popular for GPU models that are expensive when idle. Its docs note that GPU utilization is a poor autoscaling signal because it fluctuates with the task, and that concurrency-based scaling works better (https://kserve.github.io/website/docs/0.19/model-serving/predictive-inference/autoscaling/kpa-autoscaler).

**Ray Serve** scales each deployment on the number of ongoing requests. The defaults are `target_ongoing_requests: 2`, `max_ongoing_requests: 5`, `min_replicas: 1`, `max_replicas: 100`, and its docs advise setting `max_replicas` about 20% above the expected peak (https://docs.ray.io/en/latest/serve/autoscaling-guide.html).

**Managed platforms** follow the same ideas with less control. Vertex AI takes `minReplicaCount` and `maxReplicaCount`, targets 60% CPU/GPU by default, and reserves quota for the maximum replicas even when fewer are active; it does not scale to zero by default (https://cloud.google.com/vertex-ai/docs/predictions/autoscaling).

## The math: Little's law and capacity per replica

Little's law is the one formula worth memorizing:

`L = λ × W`

The average number of items in a system (L) equals the arrival rate (λ) times the average time each item spends in the system (W). It holds for any stable system regardless of the arrival or service distribution (https://en.wikipedia.org/wiki/Little%27s_law).

For serving, `L` is in-flight requests, `λ` is requests per second, and `W` is latency in seconds. Example: 50 requests per second, 0.2 seconds each → 10 requests in flight on average.

That gives two ways to size replicas:

1. **From concurrency.** If a load test shows one replica holds 8 concurrent requests at p95 ≤ 200 ms, 10 in-flight needs `ceil(10/8) = 2` replicas. Add one for failure → 3.
2. **From throughput.** The same test implies `8 / 0.2 = 40` requests per second per replica at the SLO. Targeting 60% gives 24 req/s. For 50 req/s: `ceil(50/24) = 3` replicas.

Both arrive at 3 because they are the same measurement seen two ways. The important discipline is that **capacity per replica is measured at the SLO, under the real request mix, with the real model**, not taken from a vendor's throughput number.

Headroom is part of the formula, not an afterthought. With N replicas you want N+1 for redundancy, and more if a burst can arrive faster than a cold replica can start. In Kubernetes the extra capacity is often kept as low-priority "pause" pods that get preempted when real pods need their nodes (https://kubernetes.io/docs/tasks/administer-cluster/node-overprovisioning/).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Little's law: 50 requests per second arrive, each spends 0.2 seconds in the system, so 10 requests are in flight on average. L equals lambda times W equals 50 times 0.2 equals 10.">
<defs><marker id="p473d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="90">λ = 50 req/s</text>
<path class="ln" d="M20,105 H96" marker-end="url(#p473d)"/>
<rect class="bxa" x="100" y="55" width="280" height="100" rx="8"/>
<text class="s m" x="240" y="76" text-anchor="middle">system (in flight)</text>
<circle class="fa" cx="180" cy="105" r="6"/><circle class="fa" cx="210" cy="105" r="6"/><circle class="fa" cx="240" cy="105" r="6"/><circle class="fa" cx="270" cy="105" r="6"/><circle class="fa" cx="300" cy="105" r="6"/>
<circle class="fa" cx="180" cy="135" r="6"/><circle class="fa" cx="210" cy="135" r="6"/><circle class="fa" cx="240" cy="135" r="6"/><circle class="fa" cx="270" cy="135" r="6"/><circle class="fa" cx="300" cy="135" r="6"/>
<text class="s m" x="240" y="178" text-anchor="middle">L = 10 requests in flight</text>
<path class="ln" d="M382,105 H458" marker-end="url(#p473d)"/>
<text class="s m" x="390" y="90">W = 0.2 s each</text>
<text class="h" x="240" y="220" text-anchor="middle">L = λ × W = 50 × 0.2 = 10</text>
</svg>
<figcaption>In-flight work is the bridge between traffic and latency. If you know two of the three numbers, you know the third.</figcaption>
</figure>

## What is different about ML: requests are not uniform

A web request is roughly a fixed amount of work. An inference request is not. A 10-word classification and a 10-page document classification can hit the same endpoint and differ by 20× in cost. This breaks the implicit assumption of request-count autoscaling.

Batching makes it stranger. On a GPU, one request might take 15 ms and a batch of 32 might take 18 ms: per request, 15 ms versus 0.56 ms. The GPU is massively parallel, so throughput improves sharply with batch size while latency grows slowly, until the batch no longer fits. Dynamic batching exploits this by holding requests for a short window (5 ms is typical) and running whatever accumulated. The window is the knob: wait longer → bigger batch, better throughput, worse per-request latency.

So a replica's capacity depends on the batch it can form, which depends on concurrency, which depends on arrival rate. This is why concurrency (in-flight work) is a better autoscaling metric than requests per second for ML: it already accounts for the fact that requests are sitting in the server, and it maps directly onto Little's law.

## LLM serving: the KV-cache ceiling

LLM inference has two phases with different bottlenecks:

- **Prefill**: process the whole prompt in one pass. Compute-bound. It sets time to first token (TTFT).
- **Decode**: generate one token per request per step, re-reading the KV cache. Memory-bandwidth-bound. It sets inter-token latency (ITL) and output speed.

The KV cache is the memory that stores attention keys and values for every token of every in-flight request. Its size per token is:

`2 × layers × kv_heads × head_dim × bytes_per_element`

For an 8B model with 32 layers, 8 KV heads, head dim 128 and fp16, that is `2 × 32 × 8 × 128 × 2 = 131,072` bytes, or 128 KiB per token. One 8k-token request holds about 1 GiB of KV cache. Concurrency is therefore capped by GPU memory, not only by compute: 40 such requests need 40 GiB of KV cache before the weights are even counted. When the cache fills, vLLM preempts and recomputes or makes requests wait.

That is why LLM autoscaling should watch the waiting queue and KV-cache usage rather than raw GPU utilization. vLLM exposes exactly those signals: `vllm:num_requests_waiting`, `vllm:num_requests_running`, `vllm:kv_cache_usage_perc`, `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, and `vllm:request_queue_time_seconds` (https://docs.vllm.ai/en/latest/usage/metrics.html, https://docs.vllm.ai/en/latest/design/metrics.html). A practical policy: scale out when waiting requests stay above a threshold or KV-cache usage stays above ~80%; scale in slowly, because long generations keep a replica busy for a long time after the last request arrives.

## Load balancing: route to the replica that can serve

Round-robin assumes every request costs the same and every replica is equally good. Neither holds in ML serving. Envoy's least-request balancer uses power-of-two choices: pick two random hosts, send to the one with fewer active requests (https://www.envoyproxy.io/docs/envoy/latest/intro/arch_overview/upstream/load_balancing/load_balancers). That single change adapts to variable request cost, because a replica processing a long request accumulates active requests and stops receiving new ones.

Three more routing problems show up in model serving:

- **Model-aware routing.** If replicas hold different models or LoRA adapters, send the request where the model is already loaded. Loading on demand costs seconds.
- **Prefix-cache-aware routing.** LLM requests often share a long prompt prefix (system prompt, retrieved context, chat history). A replica that already has the prefix cached skips prefill for it. The Gateway API Inference Extension standardizes this: an Inference Router / Endpoint Picker chooses endpoints using metrics such as prefix-cache status and LoRA availability (https://gateway-api-inference-extension.sigs.k8s.io/). llm-d builds production paths around the same idea, including prefix-cache-aware routing (https://llm-d.ai/).
- **Connection pinning.** Long-lived HTTP/2 or gRPC connections can pin a client to one backend, defeating per-request balancing. Use L7 per-request balancing (a service mesh or gateway) or client-side least-request.

Readiness matters as much as the algorithm: never route to a pod that is still loading weights. Readiness probes should fail until the model can actually answer, and the load balancer should respect them.

## Cold start: the scale-up you cannot see

Adding a replica is not instant. The chain is long, and each link can dominate.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Cold-start chain: a request arrives, the activator buffers it if there are zero replicas, a pod is scheduled on a GPU node, the image is pulled, model weights are loaded, the engine warms up and captures CUDA graphs, then traffic is released.">
<defs><marker id="p473e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="60" y="20" width="360" height="38" rx="5"/>
<text x="240" y="36" text-anchor="middle">request arrives</text>
<text class="s m" x="240" y="51" text-anchor="middle">queue wait starts here</text>
<path class="ln" d="M240,58 V66" marker-end="url(#p473e)"/>
<rect class="bx" x="60" y="68" width="360" height="38" rx="5"/>
<text x="240" y="84" text-anchor="middle">activator buffers it (if 0 replicas)</text>
<text class="s m" x="240" y="99" text-anchor="middle">requests pile up here</text>
<path class="ln" d="M240,106 V114" marker-end="url(#p473e)"/>
<rect class="bx" x="60" y="116" width="360" height="38" rx="5"/>
<text x="240" y="132" text-anchor="middle">pod scheduled on a GPU node</text>
<text class="s m" x="240" y="147" text-anchor="middle">node may need provisioning: minutes</text>
<path class="ln" d="M240,154 V162" marker-end="url(#p473e)"/>
<rect class="bx" x="60" y="164" width="360" height="38" rx="5"/>
<text x="240" y="180" text-anchor="middle">image pulled</text>
<text class="s m" x="240" y="195" text-anchor="middle">GBs from the registry</text>
<path class="ln" d="M240,202 V210" marker-end="url(#p473e)"/>
<rect class="bx" x="60" y="212" width="360" height="38" rx="5"/>
<text x="240" y="228" text-anchor="middle">model weights loaded</text>
<text class="s m" x="240" y="243" text-anchor="middle">size / disk bandwidth</text>
<path class="ln" d="M240,250 V258" marker-end="url(#p473e)"/>
<rect class="bx" x="60" y="260" width="360" height="38" rx="5"/>
<text x="240" y="276" text-anchor="middle">engine warm-up, CUDA graphs</text>
<text class="s m" x="240" y="291" text-anchor="middle">capture, compile, warm batch</text>
<path class="ln" d="M240,298 V306" marker-end="url(#p473e)"/>
<rect class="bxo" x="60" y="308" width="360" height="38" rx="5"/>
<text x="240" y="324" text-anchor="middle">ready: traffic released</text>
<text class="s m" x="240" y="339" text-anchor="middle">cold start ends</text>
</svg>
<figcaption>Every link adds latency before the first useful token. Node provisioning and weight loading usually dominate; the autoscaler's own tick is the smallest part.</figcaption>
</figure>

Do the arithmetic for weights: a 7B model in fp16 is about 14 GB. At 1 GB/s from network storage that is 14 seconds; at 10 GB/s from local NVMe it is 1.4 seconds. A 70B model is 140 GB, so the same bandwidth gives 140 s or 14 s. Node provisioning is worse: a cloud GPU node can take minutes to appear, especially when the region is short on capacity.

Mitigations, roughly in order of impact:

- **Keep a minimum warm.** `minReplicas: 1` or more for latency-critical services. Scale to zero only when the cold-start budget allows it.
- **Overprovision nodes** with low-priority pause pods so a real pod can preempt capacity instead of waiting for a new node.
- **Pre-pull images and cache weights** on nodes (local NVMe, a model cache volume).
- **Load faster**: safetensors, memory-mapped files, higher-throughput storage; skip unnecessary initialization.
- **Warm the engine** with a few real requests before marking the pod ready (readiness gate, startup probe).
- **Buffer at the edge** while pods start: Knative's Activator does this for scale-to-zero revisions (https://knative.dev/docs/serving/load-balancing/).
- **Pre-scale on a schedule** for known peaks (KEDA cron), instead of reacting after the peak.

## When autoscaling fights back

Autoscaling adds a feedback loop to a system that already has several. The classic failure modes:

- **Flapping.** A noisy metric crosses the target up and down every minute. Fix: stabilization windows, tolerance, minimum replica counts, longer metric windows.
- **Lag.** Prometheus scrape interval + query interval + HPA sync period (15 s by default) + pod startup. By the time replicas appear, the burst is over, or the SLO is already broken. Fix: leading metric, pre-scale, warm capacity.
- **Retry storms.** A slow service times out, clients retry, load multiplies. Fix: retry budgets, jittered backoff, circuit breakers, and queue limits that shed load instead of collapsing.
- **Thundering herd.** Many clients hit a cold service or an expired cache at once. Fix: request coalescing, jitter, admission control.
- **Scale-down kills in-flight work.** A pod terminated mid-request loses it. Fix: `preStop` sleep, `terminationGracePeriodSeconds` long enough for the slowest request, PodDisruptionBudgets, and draining at the load balancer. KEDA's docs call this out for long-running queue consumers (https://keda.sh/docs/2.16/concepts/scaling-deployments/).
- **Downstream saturation.** The model server scales, then the vector database, feature store or tokenizer CPU becomes the bottleneck. Fix: load test the whole path, not just the model.
- **Quota and max replicas.** HPA silently stops at `maxReplicas`; cloud quotas can block nodes. Alert when the target is capped or pods stay Pending.
- **GPU fragmentation.** Pods that each need one GPU cannot fit on nodes with fragmented free memory. Fix: bin-packing policies, MIG profiles, node pools by shape.

Guardrails that belong in every production autoscaling setup: `minReplicas` ≥ 1 for interactive services, `maxReplicas` as a budget guard, scale-up rate limits, queue limits and load shedding, PodDisruptionBudgets, graceful shutdown, and alerts on "at max replicas", "pods pending", and "cold-start rate".

## Sharing and cost

GPUs are expensive, and one small model often does not fill one. Two ways to pack more work per GPU:

- **MIG (Multi-Instance GPU)** physically partitions a GPU into isolated instances, each with its own memory and compute. Strong isolation, fixed shapes.
- **Time-slicing** lets multiple pods share a GPU by interleaving. No memory or fault isolation, but better than leaving the GPU idle (https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html).

Both change the autoscaling story: a "GPU" is no longer one unit of capacity, and HPA on GPU utilization becomes even less meaningful because the utilization is shared.

Cost per request is the number that matters:

`cost per 1k requests = (replicas × price per GPU-hour) / (requests per second × 3.6)`

because one hour at 1 req/s is 3,600 requests, i.e. 3.6 thousand. At 4 req/s a replica serves 14.4 thousand requests per hour, so its cost per 1k is its hourly price divided by 14.4. Doubling throughput halves cost per request; that is the same lever as batching, quantization and better utilization. Scale-to-zero removes idle cost entirely but pays in cold starts. Spot instances cut the price for fault-tolerant work, and Karpenter handles interruption by draining nodes ahead of the event (https://karpenter.sh/docs/concepts/).

## Regions and failure domains

One region is one failure domain. Multi-region serving adds a global load balancer or DNS layer, health checks, and a failover policy. Two rules:

- **Failover capacity must already exist.** Autoscaling cannot create GPU capacity in seconds, and in a regional shortage it may not create it at all. Keep the standby region warm enough to carry the traffic, or accept a degraded service.
- **Autoscaling is per region.** Each region has its own replicas, metrics and quotas. A global autoscaler is a routing decision, not a single HPA.

Data residency and model artifact replication add constraints: the model may be large, the data may not leave a region, and the tokenizer or feature store may be regional too.

## A checklist

1. Write the SLO down: p95 latency, error rate, and the request mix it applies to.
2. Load-test one replica at the SLO. Record capacity per replica and the concurrency at which latency turns.
3. Pick a leading metric (queue, concurrency, KV-cache) with latency as the guardrail.
4. Set `minReplicas` for N+1 and `maxReplicas` from budget and quota, not from hope.
5. Configure behavior: fast scale-up, slow scale-down, stabilization window.
6. Make sure pods are ready only when they can answer; use startup probes.
7. Route with least-request (or better); never round-robin blind.
8. Add queue limits, load shedding, retry budgets and circuit breakers.
9. Alert on max replicas, pending pods, cold-start rate and queue time.
10. Test scale-up and scale-down under real load, and kill a replica at peak.
11. Re-measure after every model, tokenizer or hardware change.
12. Re-check cost per 1k requests monthly.

## Recall

1. Why is CPU utilization usually a bad autoscaling metric for a GPU model server?
2. State Little's law and use it to size replicas for 60 req/s at 0.25 s latency if one replica handles 10 concurrent requests at the SLO.
3. What does the KV cache have to do with the maximum number of concurrent LLM requests?
4. Why is round-robin load balancing a poor fit for inference, and what replaces it?
5. What makes a cold start slow, and which two mitigations usually help most?

<details><summary>Answers</summary>

1. A GPU-bound server can have low CPU while the GPU is saturated, and CPU-heavy pre/post-processing can be high while the GPU is idle. It does not track the resource that actually limits inference.
2. L = λW = 60 × 0.25 = 15 in flight. At 10 concurrent per replica, `ceil(15/10) = 2` replicas, plus one for failure → 3.
3. Every in-flight token keeps its keys and values in GPU memory. Once the cache fills, the engine must preempt or queue, so concurrency is capped by KV-cache memory as much as by compute.
4. It assumes every request costs the same. Inference requests vary by prompt and output length. Least-request (power of two choices), model-aware and prefix-cache-aware routing adapt to actual load.
5. Node provisioning, image pull, weight loading and engine warm-up. The biggest wins are keeping warm replicas and overprovisioning nodes so a pod can start immediately.

</details>

## Related on BackpropBytes

- [Deployment & Serving (long read)](../notes/deployment-serving.html)
- [vLLM V1 Engine and Model Runner V2 — Deep-Dive Report](../topics/vllm-understand.html)
- [12 MLOps](../parts/12-mlops.html)
- [12 MLOps syllabus](../syllabus/12-mlops.html)
