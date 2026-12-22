# Band C — Compute, deployment and serving

Q27–Q40. Where the FLOPs and the latency actually go, and how a model gets in front of users without taking the site down.

<figure class="dg">
<svg viewBox="0 0 480 205" role="img" aria-label="A request path: client to gateway to feature store to model server, with a prediction cache under the gateway and the GPU and KV cache under the model server. Notes say every hop queues as utilization rises, to watch p99 per hop, and that a stale feature is worse than a slow one.">
<defs><marker id="ib12Ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="20" text-anchor="middle">The serving path: every hop can queue</text>
<rect class="bx" x="10" y="40" width="100" height="44" rx="5"/>
<text x="60" y="59" text-anchor="middle">client</text>
<text class="s m" x="60" y="75" text-anchor="middle">network</text>
<rect class="bx" x="130" y="40" width="100" height="44" rx="5"/>
<text x="180" y="59" text-anchor="middle">gateway</text>
<text class="s m" x="180" y="75" text-anchor="middle">auth · quota</text>
<rect class="bx" x="250" y="40" width="100" height="44" rx="5"/>
<text x="300" y="59" text-anchor="middle">features</text>
<text class="s m" x="300" y="75" text-anchor="middle">online lookup</text>
<rect class="bx" x="370" y="40" width="100" height="44" rx="5"/>
<text x="420" y="59" text-anchor="middle">model server</text>
<text class="s m" x="420" y="75" text-anchor="middle">batch · routing</text>
<path class="ln" d="M110,62 H126" marker-end="url(#ib12Ca)"/>
<path class="ln" d="M230,62 H246" marker-end="url(#ib12Ca)"/>
<path class="ln" d="M350,62 H366" marker-end="url(#ib12Ca)"/>
<rect class="bxo" x="130" y="112" width="100" height="36" rx="5"/>
<text class="s" x="180" y="134" text-anchor="middle">prediction cache</text>
<path class="ln dash" d="M180,108 V88" marker-end="url(#ib12Ca)"/>
<rect class="bxa" x="370" y="112" width="100" height="36" rx="5"/>
<text class="s" x="420" y="134" text-anchor="middle">GPU · KV cache</text>
<path class="ln" d="M420,108 V84" marker-end="url(#ib12Ca)"/>
<text class="s m" x="240" y="172" text-anchor="middle">Every hop queues: wait ≈ service time × ρ / (1 − ρ) as load rises.</text>
<text class="s m" x="240" y="190" text-anchor="middle">Watch p99 per hop; a stale feature is worse than a slow one.</text>
</svg>
<figcaption>Measure each hop separately, and remember that queueing is non-linear near saturation.</figcaption>
</figure>

### 27. (math) Estimate training memory for a 7B model with mixed-precision Adam.

Count bytes per parameter. fp16 weights: 2 → 14 GB. fp16 gradients: 2 → 14 GB. fp32 master weights: 4 → 28 GB. Adam first and second moments in fp32: 8 → 56 GB. Total ≈ 112 GB before activations, so a single 80 GB GPU does not fit and you need sharding (ZeRO/FSDP) or offload. Activations grow with batch × sequence × layers × hidden and are why gradient checkpointing exists (recompute instead of store). Inference is far cheaper: weights only (14 GB) plus KV cache. Rule of thumb: about 16 bytes per parameter to train with Adam mixed precision, about 2 bytes to serve in fp16.

**Learn:** [Compute, hardware and cloud](../parts/12-mlops.html#compute-hardware-containers-kubernetes-cloud) · [Infrastructure and cloud long read](../notes/infrastructure-cloud.html)

### 28. Why is LLM decode memory-bandwidth bound while prefill is compute-bound? (concept)

During prefill all prompt tokens are processed together: big matrix-matrix multiplies, high arithmetic intensity, FLOPs are the limit. During decode it is one token at a time: each step reads every weight once (7B fp16 = 14 GB) and does one multiply-add per weight, roughly 1 FLOP per byte at batch 1. That is far below the ridge point of an A100 (≈312 TFLOPS fp16 ÷ 2 TB/s ≈ 150 FLOP/byte), so HBM bandwidth is the limit. Batching many sequences reuses the weights across the batch and raises throughput; weight quantization and KV-cache management speed up decode. The roofline is the mental model.

**Learn:** [Compute, hardware and cloud](../parts/12-mlops.html#compute-hardware-containers-kubernetes-cloud) · [Infrastructure and cloud long read](../notes/infrastructure-cloud.html)

### 29. (math) Compute KV cache size and explain why it limits concurrency.

Per token per layer: 2 (K and V) × heads × head dim × bytes. For a 7B with 32 layers, 32 heads, head dim 128, fp16: 2 × 32 × 32 × 128 × 2 = 524,288 B = 0.5 MiB per token. A 4k-token request needs 2 GiB. With 20 GiB free for KV that is about 10 concurrent 4k requests. Grouped-query attention (fewer KV heads) cuts this several-fold, and PagedAttention avoids reserving the maximum length up front. KV grows linearly with context and batch, so long context is expensive: it is the main serving bottleneck.

**Learn:** [Deployment and serving](../parts/12-mlops.html#deployment-serving) · [Deployment and serving long read](../notes/deployment-serving.html)

### 30. Containers or VMs for ML, and what does a GPU container need? (concept)

Containers (Docker) share the host kernel and package the app with its exact dependencies: Python, CUDA/cuDNN, system libraries, code. That kills "works on my machine" and CUDA version mismatches, starts in seconds, and is what Kubernetes schedules. VMs give full isolation and a different kernel but are heavier. For GPU containers: the driver stays on the host, the CUDA toolkit lives in the image, install the NVIDIA container toolkit, request GPUs (`--gpus all`), and pin the image by digest for reproducibility. Never bake data or secrets into the image.

**Learn:** [Compute, hardware and cloud](../parts/12-mlops.html#compute-hardware-containers-kubernetes-cloud) · [Infrastructure and cloud long read](../notes/infrastructure-cloud.html)

### 31. Which Kubernetes objects and GPU details do you actually use for serving? (concept)

Deployment (replicas, rolling update), Service and Ingress (routing), HorizontalPodAutoscaler (CPU, custom or GPU metrics), ConfigMap and Secret, and a pod template with resource requests and limits. GPUs are advertised by the NVIDIA device plugin as `nvidia.com/gpu`; you request whole GPUs (no fractional sharing without MIG or time slicing), schedule onto GPU node pools with taints and tolerations, and need readiness probes plus warmup because model load takes minutes. Serving frameworks (KServe, Triton, vLLM) sit on top. For a single model, a plain container or a managed endpoint is often simpler than a cluster.

**Learn:** [Compute, hardware and cloud](../parts/12-mlops.html#compute-hardware-containers-kubernetes-cloud) · [Infrastructure and cloud long read](../notes/infrastructure-cloud.html)

### 32. How do you use spot or preemptible instances safely? (concept)

They are much cheaper (often 60–90% off) but can be reclaimed with short notice (AWS sends a 2-minute interruption notice). Use them for stateless serving replicas behind a load balancer (mixed with an on-demand baseline), for training jobs that checkpoint frequently to persistent storage and resume exactly (data loader position, optimizer, RNG), and for idempotent batch work. Never keep the only copy of a long job's state on a spot disk. Set the checkpoint cadence from price versus wasted work, and drain gracefully when the notice arrives.

**Learn:** [Compute, hardware and cloud](../parts/12-mlops.html#compute-hardware-containers-kubernetes-cloud) · [Infrastructure and cloud long read](../notes/infrastructure-cloud.html)

### 33. Batch, real-time API or streaming serving: what changes in the design? (concept)

Batch scores a table on a schedule: throughput-optimized, retries and idempotency matter, output lands in a warehouse, latency does not matter. Real-time scores per request behind an API: latency SLO (p99), autoscaling, warmup, online feature lookups, fallbacks when a dependency dies. Streaming consumes an event log: stateful windowed aggregates, late and duplicate events (watermarks, exactly-once), continuous predictions; harder to debug and backfill. Many teams run batch for training and backfills, real-time for user-facing decisions, and streaming for features.

**Learn:** [Deployment and serving](../parts/12-mlops.html#deployment-serving) · [Deployment and serving long read](../notes/deployment-serving.html)

### 34. pickle, joblib, ONNX, TorchScript or safetensors: what do you ship?

pickle and joblib are easy but unsafe (unpickling executes arbitrary code) and fragile across Python versions; acceptable for trusted internal artifacts in a pinned environment. safetensors stores weights only, memory-mappable, no code execution, fast: the default for transformer weights. ONNX is a portable graph with optimized runtimes (TensorRT, OpenVINO, onnxruntime), good for cross-framework and edge, though conversion can lose ops. TorchScript serializes a torch graph but is being superseded by `torch.export`. In practice, ship a registry artifact that pairs weights with a signature and preprocessing code (MLflow pyfunc, BentoML), and serve it with the runtime you benchmarked.

**Learn:** [Deployment and serving](../parts/12-mlops.html#deployment-serving) · [Deployment and serving long read](../notes/deployment-serving.html)

### 35. What is dynamic batching, and what is the trade-off? (concept)

The server holds incoming requests for a small window (up to a few milliseconds) and runs one forward pass over the batch, raising GPU utilization and throughput. The cost is added queueing latency per request: a bigger batch or window means more throughput but worse p99, especially under light load. Tune max batch size and max wait against the latency SLO, and measure the latency-throughput curve instead of guessing. Continuous batching goes further for LLMs: requests join and leave the batch at every decoding step, which is what vLLM does.

**Learn:** [Deployment and serving](../parts/12-mlops.html#deployment-serving) · [Deployment and serving long read](../notes/deployment-serving.html)

### 36. Why do averages lie about latency, and what should you report? (concept)

Averages hide the tail, and users feel the tail. A service with a 100 ms average can still have a 2 s p99. Report percentiles (p50, p95, p99) and the distribution, per endpoint and per model, and put SLOs on them (p99 < 500 ms, error rate < 0.1%). Tail latency compounds with fan-out: a page calling 100 services has a 1 − 0.99¹⁰⁰ ≈ 63% chance of hitting at least one p99. Measure at the client, not just the server, and split queue time from compute time.

**Learn:** [Deployment and serving](../parts/12-mlops.html#deployment-serving) · [Deployment and serving long read](../notes/deployment-serving.html)

### 37. State Little's law and use it for capacity planning.

L = λW: the average number in a system equals arrival rate times average time in the system. A service taking 50 requests/s at 400 ms has 20 requests in flight on average. That gives concurrency (workers, KV-cache slots), not just QPS. As utilization rises, queueing explodes: for M/M/1, wait = ρ/(1 − ρ) × service time, so 80% utilization means 4× service time waiting and 90% means 9×. Plan headroom, autoscale on concurrency or queue depth rather than CPU alone, and cap the queue so overload fails fast instead of timing out slowly.

**Learn:** [Deployment and serving](../parts/12-mlops.html#deployment-serving) · [Deployment and serving long read](../notes/deployment-serving.html)

### 38. What is a canary release for a model, and what gates promotion? (concept)

Send a small slice of live traffic (1–5%) to the new model while the old one serves the rest, and compare guardrails: error rate, p99 latency, cost per request, business metrics (conversion, decline rate) and model-specific signals (score distribution, prediction drift). Ramp from 5% to 100% only while healthy, with automatic rollback on a threshold breach. A canary proves technical safety; it does not prove product impact (that is the A/B test). Keep assignment sticky per user and check that the canary slice is representative.

**Learn:** [Deployment and serving](../parts/12-mlops.html#deployment-serving) · [Deployment and serving long read](../notes/deployment-serving.html)

### 39. Blue-green vs canary vs A/B?

Blue-green: two identical environments and a switch of all traffic at once (load balancer or DNS). Rollback is instant, but there is no gradual comparison and you pay for double infrastructure. Canary: gradual traffic shift with comparison and automatic rollback, good for technical risk. A/B: randomly split users and measure a product metric with a statistical test over enough time; it answers "is it better?", not "is it up?". They compose: canary the deploy, then A/B the model.

**Learn:** [Deployment and serving](../parts/12-mlops.html#deployment-serving) · [Deployment and serving long read](../notes/deployment-serving.html)

### 40. What do quantization, distillation and pruning each buy you? (concept)

Quantization stores weights or activations in fewer bits (fp16 to int8 or int4), shrinking memory and bandwidth; for bandwidth-bound decode it often gives near-free speedup, with small accuracy loss if calibrated. Distillation trains a small student on the teacher's outputs (or soft labels), cutting FLOPs and memory when you need a cheaper model with much of the quality. Pruning removes weights, heads or layers; unstructured sparsity rarely helps without hardware support, structured pruning (heads, layers) does. Pick by bottleneck: memory or bandwidth, quantize; compute or latency, distill or prune structurally; always re-evaluate accuracy and slices.

**Learn:** [Deployment and serving](../parts/12-mlops.html#deployment-serving) · [Deployment and serving long read](../notes/deployment-serving.html)
