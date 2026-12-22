# 466 — The Restaurant That Explains Deployment

**Part:** 12 MLOps · Deployment & Serving
**Status:** done
**Started:** 2026-12-22
**Method:** read the section long read (`content/book/ch15/04-deployment-serving.md`), then primary docs for every framework, format and number used in the restaurant walk.

## What we are looking at

Deployment is where a model stops being a notebook and starts being a service. The section's reading path is a restaurant; the serving checklist nests under it. This report walks the restaurant in order and, at every station, says what the metaphor buys and where it breaks.

The checklist this topic introduces (each has its own page later):

1. Serialization — getting the model out of Python.
2. Batch, online and streaming serving.
3. Serving frameworks.
4. Optimization for production.
5. Containerization.
6. Edge deployment.
7. Scaling and auto-scaling.
8. Latency optimization.
9. Rollout strategies.
10. Serving challenges.

## The frame: why a restaurant

A model is not a product. A product is a promise: someone asks something, and something useful comes back in time, every time, even at dinner rush, even when a stove breaks. A restaurant has the same shape as that promise:

- A **chef** produces the thing. The chef is the model.
- A **kitchen** has equipment and limits. The kitchen is the server and the GPU.
- A **menu** is what you promise to make. The menu is the API contract.
- **Orders** arrive one at a time, in bursts. Orders are requests.
- The **dining room** is what the customer actually experiences. It is the frontend and the response.
- The **health inspector** shows up when something is wrong. It is monitoring and observability.

The metaphor is good because it keeps the customer in view. It is bad when it invites you to think that a chef can simply "cook faster". Most serving work is not making the model smarter; it is scheduling, memory, batching, versioning and rollback. The chef does not change. The kitchen does.

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="Ten restaurant roles paired with deployment meanings: chef is the model, kitchen is the server and GPU, menu is the API contract, orders are requests, recipe book is the serialized artifact, prep shelf is the cache, extra tables are replicas, food truck is edge deployment, health inspector is monitoring, manager is the orchestrator.">
<defs><marker id="r466a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="85" y="24" text-anchor="middle">Restaurant</text>
<text class="h" x="395" y="24" text-anchor="middle">Deployment</text>
<rect class="bx" x="10" y="38" width="150" height="26" rx="4"/><text class="s" x="85" y="56" text-anchor="middle">Chef</text>
<rect class="bxa" x="320" y="38" width="150" height="26" rx="4"/><text class="s" x="395" y="56" text-anchor="middle">Model</text>
<path class="la" d="M162,51 H318" marker-end="url(#r466a)"/>
<rect class="bx" x="10" y="74" width="150" height="26" rx="4"/><text class="s" x="85" y="92" text-anchor="middle">Kitchen</text>
<rect class="bxa" x="320" y="74" width="150" height="26" rx="4"/><text class="s" x="395" y="92" text-anchor="middle">Server + GPU</text>
<path class="la" d="M162,87 H318" marker-end="url(#r466a)"/>
<rect class="bx" x="10" y="110" width="150" height="26" rx="4"/><text class="s" x="85" y="128" text-anchor="middle">Menu</text>
<rect class="bxa" x="320" y="110" width="150" height="26" rx="4"/><text class="s" x="395" y="128" text-anchor="middle">API contract</text>
<path class="la" d="M162,123 H318" marker-end="url(#r466a)"/>
<rect class="bx" x="10" y="146" width="150" height="26" rx="4"/><text class="s" x="85" y="164" text-anchor="middle">Orders</text>
<rect class="bxa" x="320" y="146" width="150" height="26" rx="4"/><text class="s" x="395" y="164" text-anchor="middle">Requests</text>
<path class="la" d="M162,159 H318" marker-end="url(#r466a)"/>
<rect class="bx" x="10" y="182" width="150" height="26" rx="4"/><text class="s" x="85" y="200" text-anchor="middle">Recipe book</text>
<rect class="bxa" x="320" y="182" width="150" height="26" rx="4"/><text class="s" x="395" y="200" text-anchor="middle">Serialized artifact</text>
<path class="la" d="M162,195 H318" marker-end="url(#r466a)"/>
<rect class="bx" x="10" y="218" width="150" height="26" rx="4"/><text class="s" x="85" y="236" text-anchor="middle">Prep shelf</text>
<rect class="bxa" x="320" y="218" width="150" height="26" rx="4"/><text class="s" x="395" y="236" text-anchor="middle">Cache</text>
<path class="la" d="M162,231 H318" marker-end="url(#r466a)"/>
<rect class="bx" x="10" y="254" width="150" height="26" rx="4"/><text class="s" x="85" y="272" text-anchor="middle">Extra tables</text>
<rect class="bxa" x="320" y="254" width="150" height="26" rx="4"/><text class="s" x="395" y="272" text-anchor="middle">Replicas</text>
<path class="la" d="M162,267 H318" marker-end="url(#r466a)"/>
<rect class="bx" x="10" y="290" width="150" height="26" rx="4"/><text class="s" x="85" y="308" text-anchor="middle">Food truck</text>
<rect class="bxa" x="320" y="290" width="150" height="26" rx="4"/><text class="s" x="395" y="308" text-anchor="middle">Edge device</text>
<path class="la" d="M162,303 H318" marker-end="url(#r466a)"/>
<rect class="bx" x="10" y="326" width="150" height="26" rx="4"/><text class="s" x="85" y="344" text-anchor="middle">Health inspector</text>
<rect class="bxa" x="320" y="326" width="150" height="26" rx="4"/><text class="s" x="395" y="344" text-anchor="middle">Monitoring</text>
<path class="la" d="M162,339 H318" marker-end="url(#r466a)"/>
<rect class="bx" x="10" y="362" width="150" height="26" rx="4"/><text class="s" x="85" y="380" text-anchor="middle">Manager</text>
<rect class="bxa" x="320" y="362" width="150" height="26" rx="4"/><text class="s" x="395" y="380" text-anchor="middle">Orchestrator</text>
<path class="la" d="M162,375 H318" marker-end="url(#r466a)"/>
<text class="s m" x="240" y="410" text-anchor="middle">One row per decision: every one of them is a real engineering choice.</text>
</svg>
<figcaption>The full cast. Later sections of the chapter each take one row and turn it into a real system.</figcaption>
</figure>

## Station 1: the recipe book (serialization)

The chef knows how to cook inside your kitchen. You cannot ship the chef. You ship a recipe that another kitchen can follow exactly.

A trained model is weights + architecture + framework runtime. The production server may not be Python at all: a phone is not, a browser is not, and even a Python server may want a different runtime for speed. **Serialization** writes the computation down in a portable form.

The main formats:

- **ONNX** (Open Neural Network Exchange): a framework-agnostic graph of standard operators. Export from PyTorch or TensorFlow, run on ONNX Runtime, TensorRT, OpenVINO, or most serving frameworks. The operator set has versions ("opsets"), so an old runtime may not know a new operator.
- **TorchScript**: PyTorch's own format. `torch.jit.trace` records one forward pass; `torch.jit.script` compiles Python with static types and keeps control flow. `torch.export` and `torch.compile` are the newer path.
- **SavedModel**: the TensorFlow/Keras bundle of graph, weights and signatures, consumed by TF Serving, TFLite and TensorFlow.js.

The lasting lesson: a format freezes the model at one point in time. You change the architecture, you re-export. Teams still lose hours in production before noticing they are serving a stale export. Check the artifact's hash and metadata in the deploy pipeline, not by eyeballing the filename.

## Station 2: when does the cooking happen?

This is the most useful cut in the whole section, because it decides almost everything downstream (cost, freshness, operational burden).

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Three serving modes on a shared time axis. Batch runs before any request and a request is a cache read. Online runs during the request and the client waits. Streaming runs on every event with no client waiting. Serverless adds a cold start before the first request.">
<defs><marker id="r466b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r466c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="20">time →</text>
<text class="h" x="10" y="46">Batch</text>
<rect class="bx" x="90" y="30" width="120" height="28" rx="4"/><text class="s" x="150" y="48" text-anchor="middle">score all users</text>
<path class="ln" d="M210,44 H248" marker-end="url(#r466b)"/>
<rect class="bx" x="250" y="30" width="100" height="28" rx="4"/><text class="s" x="300" y="48" text-anchor="middle">cache</text>
<path class="ln" d="M350,44 H388" marker-end="url(#r466b)"/>
<rect class="bxo" x="390" y="30" width="80" height="28" rx="4"/><text class="s" x="430" y="48" text-anchor="middle">read</text>
<text class="s m" x="390" y="72" text-anchor="middle">request</text>
<text class="h" x="10" y="104">Online</text>
<rect class="bx" x="90" y="88" width="70" height="28" rx="4"/><text class="s" x="125" y="106" text-anchor="middle">request</text>
<path class="la" d="M160,102 H198" marker-end="url(#r466c)"/>
<rect class="bxa" x="200" y="88" width="90" height="28" rx="4"/><text class="s" x="245" y="106" text-anchor="middle">model runs</text>
<path class="la" d="M290,102 H328" marker-end="url(#r466c)"/>
<rect class="bxa" x="330" y="88" width="140" height="28" rx="4"/><text class="s" x="400" y="106" text-anchor="middle">response returned</text>
<path class="la dash" d="M400,120 V132 H125 V118" marker-end="url(#r466c)"/>
<text class="s ac" x="262" y="144" text-anchor="middle">the client waits the whole time</text>
<text class="h" x="10" y="176">Streaming</text>
<line class="ln" x1="90" y1="196" x2="470" y2="196"/>
<circle class="fa" cx="110" cy="196" r="5"/><circle class="fa" cx="150" cy="196" r="5"/><circle class="fa" cx="190" cy="196" r="5"/><circle class="fa" cx="230" cy="196" r="5"/><circle class="fa" cx="270" cy="196" r="5"/><circle class="fa" cx="310" cy="196" r="5"/><circle class="fa" cx="350" cy="196" r="5"/><circle class="fa" cx="390" cy="196" r="5"/><circle class="fa" cx="430" cy="196" r="5"/>
<rect class="bx" x="180" y="212" width="120" height="28" rx="4"/><text class="s" x="240" y="230" text-anchor="middle">score each</text>
<path class="ln" d="M240,240 V258" marker-end="url(#r466b)"/>
<text class="s m" x="240" y="278" text-anchor="middle">predictions to the next topic</text>
<text class="h" x="10" y="306">Serverless</text>
<rect class="bxw" x="90" y="290" width="120" height="28" rx="4"/><text class="s" x="150" y="308" text-anchor="middle">cold start</text>
<path class="ln" d="M210,304 H248" marker-end="url(#r466b)"/>
<rect class="bx" x="250" y="290" width="220" height="28" rx="4"/><text class="s" x="360" y="308" text-anchor="middle">then it scales for you</text>
</svg>
<figcaption>Batch runs before the request, online during it, streaming on every event. Serverless trades control for a cold start.</figcaption>
</figure>

**Batch (the buffet).** Precompute predictions for all known inputs, store them, serve a lookup. No model server at serving time; the serving layer is a database read. It is cheap and calm: no GPU kept warm, no tail latency, no pager. Its limits are freshness and coverage: a brand-new user has no precomputed row, and fraud cannot wait for tonight's job.

**Online (made to order).** The request hits an endpoint, the model runs on that input, the response goes back inside a latency budget. It is the hardest mode to operate: live server, GPU management, health checks, autoscaling. It is the only choice when the answer depends on the request itself.

**Streaming (the sushi belt).** Events arrive continuously from a queue or sensor stream; the model scores each one and writes predictions downstream. No client waits. It fits monitoring, anomaly detection and anything that keeps state over time windows. Kafka's own introduction describes event streaming as capturing data in real time from sources, storing it durably, and processing it as it flows.

**Serverless** is a fourth shape worth knowing: you upload code and the cloud scales it. AWS Lambda's runtime docs describe the lifecycle plainly: an Init phase before the first Invoke, and cold starts that add latency when no warm environment exists. Provisioned concurrency exists precisely to remove that wait. For bursty low traffic it is excellent; for a tight latency budget it is usually wrong.

Decision rule: if the answer can be computed before the question, batch it. If the question changes the answer, serve online. If nobody is asking, stream.

## Station 3: the kitchen equipment (serving frameworks)

The first instinct is a web framework. A FastAPI endpoint around a model is genuinely useful for a demo, an internal tool, or ten requests a minute. FastAPI's own docs show what you get for free: typed request models, JSON validation, and interactive OpenAPI docs at `/docs`.

Then the restaurant grows and the web framework has no answer for three problems:

1. **GPU utilization.** A GPU is a griddle that can cook 32 burgers at once, but one burger costs almost the same as 32 in wall time. If requests are handled one at a time, you heat the whole griddle for one patty. You need batching: collect requests for a short window, run them as one batch.
2. **Multi-model management.** Breakfast, lunch and dinner menus means several models loaded, versioned, routed and monitored separately.
3. **GPU memory management.** A model can eat most of a GPU; loading a new version while the old one serves needs care.

Dedicated servers exist for exactly this:

- **NVIDIA Triton Inference Server** is the industrial kitchen: TensorRT, PyTorch, ONNX, OpenVINO, Python and more, on the same GPU, with concurrent model execution, dynamic batching, sequence batching, ensembles, HTTP/REST and gRPC, and Prometheus-style metrics.
- **TorchServe** is the PyTorch kitchen: a handler class with preprocess, inference and postprocess, packaged into an archive.
- **TF Serving** is the TensorFlow kitchen.
- **BentoML** and **Ray Serve** are Python-first and framework-agnostic; Ray Serve in particular is built for composing multiple models and business logic into one service.
- **KServe** is the Kubernetes-native layer: an `InferenceService` custom resource that wraps autoscaling, networking, health checks, canary rollouts, A/B testing and scale-to-zero. Its current site names vLLM and llm-d as optimized generative backends and supports an OpenAI-compatible protocol.
- **Seldon** is another Kubernetes-native, open-source serving platform.

For LLMs, the kitchen is different again. **vLLM** is the reference example: PagedAttention manages the KV cache like an operating system manages virtual memory (blocks, a block table, allocation on demand, copy-on-write sharing), and continuous batching starts new requests as slots free instead of waiting for a whole batch. The vLLM team measured the problem first: a single LLaMA-13B sequence's KV cache can reach 1.7 GB, and existing systems wasted 60-80% of memory to fragmentation and over-reservation. PagedAttention cut the waste below 4% and reported up to 24x throughput over HuggingFace Transformers and 3.5x over TGI; the SOSP paper reports 2-4x over FasterTransformer and Orca at the same latency.

At cluster scale, **llm-d** and **NVIDIA Dynamo** add the routing layer: KV-cache-aware routing (send the request to the replica that already has the relevant prefix cached), disaggregated prefill and decode (different pods do the two phases), and cache management. Dynamo's docs describe a frontend, KV router, planner, cache manager and workers, working with vLLM, SGLang or TensorRT-LLM.

**Protocols.** REST (JSON over HTTP) is simple and debuggable with `curl`. gRPC uses Protocol Buffers as its IDL and message format, generates client and server stubs, and supports unary and streaming RPCs. Internal high-throughput hops often use gRPC; the public edge often speaks REST.

## Station 4: shrinking the recipe (optimization)

Every optimization trades accuracy for speed or size. The goal is to hit the latency and cost target while staying inside the accuracy budget. Four levers:

**Quantization.** Fewer bits per weight: FP32 (4 bytes) → FP16 (2) → INT8 (1) → INT4 (half). Post-training quantization (PTQ) converts a trained model, using a small calibration set to choose ranges. Quantization-aware training (QAT) simulates quantization during training and recovers more accuracy. For LLMs, GPTQ uses second-order information to quantize 175B parameters in about four GPU hours with negligible degradation at 3-4 bits; AWQ finds that protecting only 1% of salient weight channels (chosen from activations) greatly reduces error.

**Pruning.** Remove weights. Unstructured pruning zeroes individual weights and can hit very high sparsity, but the matrix keeps its shape and dense GPUs still multiply the zeros. Structured pruning removes whole channels or heads: lower compression, but a smaller dense model that actually runs faster. The lottery-ticket result is the intellectual backing: pruning can remove over 90% of parameters and the surviving subnetwork can still match accuracy when retrained.

**Distillation.** Train a small student on the large teacher's soft outputs, which carry class relationships that one-hot labels cannot. DistilBERT is the canonical result: 40% smaller, 60% faster, 97% of BERT's language understanding.

**Compilation and fusion.** TensorRT, ONNX Runtime and `torch.compile` fuse operator sequences (MatMul → Add → ReLU) into one kernel: one memory read and one write instead of three pairs. Since inference is often memory-bandwidth-bound, this matters disproportionately.

The techniques multiply. In the long read's worked example, a 2 GB / 200 ms model ends at 50 MB / 5 ms after distill + INT8 + TensorRT, 40x smaller and faster on both axes.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Four optimization levers. Quantization cuts bits per weight. Pruning removes weights, with structured pruning giving a smaller dense matrix. Distillation trains a small student from a large teacher. Compilation fuses operators to cut memory traffic.">
<defs><marker id="r466d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="20">1. Quantize: fewer bits per weight</text>
<rect class="bx" x="10" y="32" width="60" height="24"/><text class="s" x="40" y="49" text-anchor="middle">FP32</text>
<rect class="bx" x="70" y="32" width="60" height="24"/><text class="s" x="100" y="49" text-anchor="middle">FP16</text>
<rect class="bxa" x="130" y="32" width="60" height="24"/><text class="s" x="160" y="49" text-anchor="middle">INT8</text>
<rect class="bxo" x="190" y="32" width="60" height="24"/><text class="s" x="220" y="49" text-anchor="middle">INT4</text>
<text class="s m" x="270" y="49">4 B → 2 → 1 → ½</text>
<text class="h" x="10" y="90">2. Prune: remove weights</text>
<rect class="bxa" x="10" y="102" width="120" height="40"/><path class="ln" d="M30,102 V142 M50,102 V142 M70,102 V142 M90,102 V142 M110,102 V142 M10,122 H130"/>
<rect class="bxw" x="10" y="148" width="120" height="12"/><text class="s wa" x="70" y="176" text-anchor="middle">unstructured: holes, same shape</text>
<rect class="bxo" x="170" y="102" width="120" height="26"/><text class="s ok" x="230" y="146" text-anchor="middle">structured: smaller dense</text>
<text class="h" x="10" y="208">3. Distill: a small student copies the teacher</text>
<rect class="bx" x="10" y="220" width="100" height="30" rx="4"/><text class="s" x="60" y="240" text-anchor="middle">teacher</text>
<path class="la" d="M110,235 H150" marker-end="url(#r466d)"/>
<rect class="bxo" x="152" y="220" width="100" height="30" rx="4"/><text class="s" x="202" y="240" text-anchor="middle">student</text>
<text class="s m" x="262" y="240">soft labels carry more</text>
<text class="h" x="10" y="280">4. Compile: fuse the ops</text>
<rect class="bx" x="10" y="292" width="70" height="26"/><text class="s" x="45" y="310" text-anchor="middle">MatMul</text>
<rect class="bx" x="80" y="292" width="70" height="26"/><text class="s" x="115" y="310" text-anchor="middle">Add</text>
<rect class="bx" x="150" y="292" width="70" height="26"/><text class="s" x="185" y="310" text-anchor="middle">ReLU</text>
<path class="la" d="M220,305 H258" marker-end="url(#r466d)"/>
<rect class="bxo" x="260" y="292" width="180" height="26" rx="4"/><text class="s" x="350" y="310" text-anchor="middle">one fused kernel</text>
<text class="s m" x="10" y="346">Each lever is roughly multiplicative with the others.</text>
</svg>
<figcaption>Quantize, prune, distill, compile: four independent levers on size and speed, and they stack.</figcaption>
</figure>

## Station 5: packing the kitchen into a box (containers)

The restaurant metaphor becomes literal: ship the stove, the ingredients, the recipe book and the brand of olive oil the chef insists on inside one standard container. Open it anywhere and the kitchen works.

Docker solves dependency drift: a model may need PyTorch 2.2.1, CUDA 12.1, cuDNN 8.9, Python 3.11 and dozens of exact packages. "It works on my machine" is not a deployment strategy.

Docker's own best-practice docs give the rules that matter:

- **Order layers by change frequency.** Copy `requirements.txt` and install before copying code. The install layer stays cached when only code changes.
- **Pin versions** (`torch==2.2.1`, not `torch>=2.0`). A rebuild that silently grabs a new minor version against an old CUDA driver is a bad Tuesday.
- **Use multi-stage builds** to keep compilers and build tools out of the final image.
- **Keep the image small** (minimal base, no unnecessary packages) and **run as non-root**.
- **Add a healthcheck** and a `.dockerignore`.

For GPU work the base is an `nvidia/cuda` image, often several gigabytes. Once the image exists, **Kubernetes** decides how many copies run, restarts crashed ones, and routes traffic to healthy ones.

## Station 6: taking the kitchen to the customer (edge)

Sometimes the order cannot go to the central kitchen. The customer is a car with spotty signal, a camera that must detect an intruder in milliseconds, or a hospital that cannot send patient images out.

**Edge deployment** runs the model on the device: phone, camera, car, sensor. Three forces drive it: latency (milliseconds on-device versus a network round trip), privacy (data never leaves), and offline capability.

Edge devices are constrained: a phone NPU is a fraction of a datacenter GPU, RAM is gigabytes, and battery matters. This is where quantization, pruning and distillation stop being optional.

Formats follow the platform: **LiteRT** (Google's runtime, the successor of TensorFlow Lite, `.tflite`) runs on CPU, GPU and NPU across mobile, web, desktop and IoT; **Core ML** is Apple's on-device framework for iOS; **ONNX Runtime Mobile** is the cross-platform option with platform backends. Most real deployments are **hybrid**: a small on-device model handles the common case, and hard cases go to the cloud.

Debugging on-device is nothing like the cloud: no SSH, no GPU dashboard, limited logging. Test on real devices early; simulators lie about performance.

## Station 7: opening more locations (scaling)

**Vertical** scaling buys a bigger GPU. **Horizontal** scaling runs more replicas behind a load balancer. Production scales horizontally, and Kubernetes does it with the HorizontalPodAutoscaler.

The HPA is a control loop (default sync every 15 s) that computes `desiredReplicas = ceil(currentReplicas × currentMetric / desiredMetric)`, with a default 10% tolerance and a 5-minute scale-down stabilization window to stop flapping. It can scale on CPU/memory or on custom metrics from an adapter.

For ML serving, CPU is often the wrong signal: the GPU can be saturated while CPU is idle. Scale on request latency or queue depth (p95 latency over target, for example), exported by the serving stack. Triton exposes latency and throughput metrics; Prometheus scrapes them; the HPA reads them through a custom-metrics adapter. GPU workloads also need to decide how to share a card: Triton's concurrent model execution, or **MIG**, which partitions an Ampere-or-newer GPU into up to seven isolated instances.

Load balancing needs care. Round-robin assumes equal cost, but a 10-word classification and a 10-page document are not equal. Least-connections adapts naturally. For multi-model GPU servers, routing must also be model-aware: sending a request to a server that must first load the model adds seconds.

## Station 8: speed of service (latency)

Latency is the currency of serving. The levers, roughly in the order to try them:

**Dynamic batching.** Hold requests for a short window (a few milliseconds), run them together. The trade is explicit: wait longer → bigger batch → more throughput, but every request waits longer. The `max_wait_ms` parameter is that dial.

**Warm-up.** The first inference after loading is slow: GPU memory allocation, kernel compilation, cache population. Run dummy inputs at startup so the first real user does not pay 10x.

**Response caching.** For repeated inputs, a cache in front of the model absorbs a large share of traffic. Hash the features, look up, call the model only on a miss.

**Circuit breakers.** When a server fails N times in a row, stop sending it traffic; after a cool-off, probe once. This contains a sick server instead of letting it take down the fleet. Istio gives circuit breakers, timeouts and retries as traffic-management primitives.

**Deadlines and load shedding.** Google SRE's cascading-failure chapter is the best short read on this: retries amplify overload, deadlines must propagate, servers should reject work they cannot finish, and cold caches are a classic trigger. The classic failure is bimodal latency: 5% of requests hang for 100 s, thread pools fill, and 80% of all requests fail.

**Percentiles, not averages.** An average hides the tail. The Tail at Scale makes the user-facing argument: responsiveness within about 100 ms feels fluid, and a small slow fraction dominates the user's experience when a request fans out to many backends. Watch p50, p95, p99 separately, and watch queue depth.

## Station 9: changing the menu without closing

Three strategies, one question each:

**Canary** (Fowler, 2014): route a small share to the new version, watch, ramp. It answers "is it safe?" in minutes to hours. Blast radius is bounded; rollback is a reroute.

**Blue-green** (Fowler, 2010): two identical environments, flip the router. It answers "can we switch?" with an instant switch in both directions, but it is all-or-nothing. Database schema changes must be split from app upgrades (make the schema support both versions, deploy, then deploy the app).

**Shadow / dark launch**: send a copy of real traffic to the new model, serve the old answer, log the new one. It answers "what would it do?" with zero user risk and double compute.

**A/B test** is not a rollout strategy. It answers "is it better?" on a business metric, splits users (not requests) so each user sees one version, and needs a hypothesis, a sample size and the full planned duration. Peeking and stopping when it looks good inflates false positives. Fowler says the same thing: canary is about detecting problems, A/B is about testing a hypothesis, and conflating them contaminates both.

## Station 10: serving challenges (the complaints book)

The recurring failure modes, as a checklist to keep next to a deploy:

- **Training-serving skew**: features computed differently in the notebook and the server. Log the inputs actually sent to the model and compare distributions.
- **Stale artifacts**: the server is not running the model you think it is. Version the artifact, expose the version in a health endpoint, and check it after every deploy.
- **Cold start**: first request after scale-up pays the load time. Warm up and keep a minimum replica count.
- **Multi-version management**: canary means two versions at once; the metric must be split by version.
- **GPU memory pressure**: one model per GPU is often wasteful, two is often a fight. Decide sharing explicitly.
- **Overload cascades**: retries, queue buildup, thread exhaustion. Shed load, set deadlines.
- **Silent quality drift**: the service is up and the answers are wrong. Monitor inputs and outputs, not just error codes.
- **Cost**: a GPU idle at 2 a.m. still bills. Autoscale down, or batch at night.
- **Rollback that does not**: if the database or the API contract changed incompatibly, "flip back" is not available. Design for two versions.

## The one-page walk

Open the restaurant: serialize the recipe (ONNX or TorchScript). Decide when to cook (batch / online / streaming). Equip the kitchen (FastAPI for a small tool, Triton or vLLM for real GPU serving, KServe on Kubernetes). Shrink the recipe (quantize, prune, distill, compile). Box the kitchen (Docker, pinned versions, cached layers). Send a food truck if the customer is far away (edge runtimes). Open more locations when the line is long (HPA on latency, least-connections, MIG). Speed up service (batching, warm-up, cache, circuit breaker, deadlines, percentiles). Change the menu while open (canary, blue-green, shadow, A/B). Then read the complaints book and fix the kitchen, not the menu.

## Sources (primary)

- vLLM team, "vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention", 2023 — https://blog.vllm.ai/2023/06/20/vllm.html
- Kwon et al., "Efficient Memory Management for LLM Serving with PagedAttention", SOSP 2023 — https://arxiv.org/abs/2309.06180
- vLLM docs, welcome page (continuous batching, quantization, OpenAI-compatible server) — https://docs.vllm.ai/en/latest/
- NVIDIA Triton Inference Server docs (backends, concurrency, dynamic batching, protocols, metrics) — https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html
- NVIDIA Triton, "Batchers" (dynamic batching) — https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html
- KServe docs (InferenceService, canary, A/B, scale-to-zero, vLLM/llm-d) — https://kserve.github.io/website/
- Seldon docs (cloud-agnostic open-source ML deployment) — https://docs.seldon.ai/
- Ray Serve docs (framework-agnostic, model composition) — https://docs.ray.io/en/latest/serve/index.html
- FastAPI, "First Steps" (OpenAPI docs at /docs, uvicorn) — https://fastapi.tiangolo.com/tutorial/first-steps/
- gRPC, "Introduction to gRPC" (protobuf IDL, stubs) and "Core concepts" (streaming RPCs) — https://grpc.io/docs/what-is-grpc/introduction/
- ONNX docs, "Introduction to ONNX" and "ONNX Concepts" (operator graph, versioning) — https://onnx.ai/onnx/intro/
- ONNX Runtime docs, quantization (dynamic vs static, calibration, QAT) — https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- Sanh et al., "DistilBERT" (40% smaller, 60% faster, 97% retained) — https://arxiv.org/abs/1910.01108
- Frantar et al., "GPTQ" (175B in ~4 GPU hours, 3-4 bits) — https://arxiv.org/abs/2210.17323
- Lin et al., "AWQ" (protect 1% salient channels) — https://arxiv.org/abs/2306.00978
- Frankle & Carbin, "The Lottery Ticket Hypothesis" (prune >90%, retrain the subnetwork) — https://arxiv.org/abs/1803.03635
- Hinton et al., "Distilling the Knowledge in a Neural Network" (soft targets) — https://arxiv.org/abs/1503.02531
- Docker, "Building best practices" (layer order, pinning, multi-stage, non-root) and "Build cache" — https://docs.docker.com/build/building/best-practices/
- Kubernetes, "Horizontal Pod Autoscaling" (control loop, formula, tolerance, stabilization window, custom metrics) — https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/
- NVIDIA, "Multi-Instance GPU User Guide" (up to seven isolated instances) — https://docs.nvidia.com/datacenter/tesla/mig-user-guide/
- Google LiteRT docs (on-device runtime, CPU/GPU/NPU, .tflite) — https://ai.google.dev/edge/litert
- AWS Lambda, "Understanding the execution environment lifecycle" (Init phase, cold starts, provisioned concurrency) — https://docs.aws.amazon.com/lambda/latest/dg/lambda-runtime-environment.html
- Martin Fowler / Danilo Sato, "Canary Release" (2014) — https://martinfowler.com/bliki/CanaryRelease.html
- Martin Fowler, "Blue Green Deployment" (2010) — https://martinfowler.com/bliki/BlueGreenDeployment.html
- Istio, "Traffic Management" (subsets, canary weights, circuit breakers, retries) — https://istio.io/latest/docs/concepts/traffic-management/
- Google SRE Book, "Addressing Cascading Failures" (overload, retries, deadlines, load shedding, cold cache, latency distributions) — https://sre.google/sre-book/addressing-cascading-failures/
- Google SRE Book, "Monitoring Distributed Systems" (four golden signals) — https://sre.google/sre-book/monitoring-distributed-systems/
- Dean & Barroso, "The Tail at Scale" (tail latency, ~100 ms responsiveness) — https://research.google/pubs/the-tail-at-scale/
- Anyscale, "How continuous batching enables 23x throughput" (batching trade-off) — https://www.anyscale.com/blog/continuous-batching-llm-inference
- Apache Kafka, "Introduction" (event streaming, topics, partitions) — https://kafka.apache.org/intro
- Prometheus, "Overview" (time series, pull model, alerting) — https://prometheus.io/docs/introduction/overview/
- OpenTelemetry, "What is OpenTelemetry?" (traces, metrics, logs, vendor-neutral) — https://opentelemetry.io/docs/what-is-opentelemetry/
- llm-d (KV-aware routing, disaggregated serving, well-lit paths) — https://llm-d.ai/
- NVIDIA Dynamo docs (frontend, KV router, planner, workers) — https://docs.nvidia.com/dynamo/latest/

## Related on BackpropBytes
- Long read: [Deployment & Serving](../notes/deployment-serving.html)
- [vLLM V1 Engine and Model Runner V2](../topics/vllm-understand.html)
- [056 — The GPU: A Factory Floor, Not an Office](../topics/056-the-gpu-a-factory-floor-not-an-office.html)
- [12 MLOps](../parts/12-mlops.html)
