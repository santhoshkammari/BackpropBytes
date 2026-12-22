# 469: The Kitchen Equipment — Serving Frameworks

**Part:** 12 MLOps > Deployment & Serving  
**Status:** done  
**Prereq:** 09 Large Language Models > Inference & Serving (KV cache, batching, speculative decoding)  
**Method:** primary docs and papers -> source notes -> report  
**Started:** 2026-12-22

## The short version

A serving framework is the kitchen equipment of the restaurant metaphor: the trained model is the chef, and the framework is everything around it that takes orders, keeps the griddle hot, and plates many dishes at once.

There are really two layers, and people often say "serving framework" for either one:

1. **The inference engine** loads the weights, runs the kernels, batches requests, and manages GPU memory. Examples: Triton Inference Server, vLLM, SGLang, TensorRT-LLM, TorchServe, TF Serving, BentoML.
2. **The serving platform (orchestrator)** puts engines on Kubernetes, routes requests, scales replicas, rolls out new model versions, and handles auth and observability. Examples: KServe, Seldon Core 2, llm-d, NVIDIA Dynamo, Ray Serve.

The engine decides tokens per second per GPU. The platform decides how many GPUs, which replica gets the request, and what happens when a new model version arrives. Most production systems run both.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two layers. A client request reaches the platform layer (KServe, Seldon, llm-d, Dynamo) which routes, scales and rolls out models. It calls the engine layer (vLLM, Triton, SGLang, TensorRT-LLM) which batches requests, manages the KV cache and runs kernels on the GPU.">
<defs><marker id="r469a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two layers, two jobs</text>
<rect class="bx" x="140" y="36" width="200" height="32" rx="4"/>
<text class="s" x="240" y="57" text-anchor="middle">client / gateway</text>
<path class="ln" d="M240,68 V86" marker-end="url(#r469a)"/>
<rect class="bxa" x="30" y="88" width="420" height="56" rx="6"/>
<text x="240" y="111" text-anchor="middle">platform: KServe · Seldon · llm-d · Dynamo</text>
<text class="s m" x="240" y="131" text-anchor="middle">routing, scaling, rollout, auth, model lifecycle</text>
<path class="ln" d="M240,144 V162" marker-end="url(#r469a)"/>
<rect class="bxo" x="30" y="164" width="420" height="56" rx="6"/>
<text x="240" y="187" text-anchor="middle">engine: vLLM · Triton · SGLang · TensorRT-LLM</text>
<text class="s m" x="240" y="207" text-anchor="middle">batching, KV cache, kernels, parallelism</text>
<path class="ln" d="M240,220 V238" marker-end="url(#r469a)"/>
<rect class="bx" x="30" y="240" width="420" height="36" rx="6"/>
<text x="240" y="263" text-anchor="middle">GPU memory + compute</text>
<text class="s m" x="240" y="292" text-anchor="middle">the engine serves one model; the platform serves many endpoints</text>
</svg>
<figcaption>The platform decides where a request goes and how many engines exist; the engine decides how fast each GPU turns tokens.</figcaption>
</figure>

## What a serving framework actually does

A naive server is a web handler around `model.predict()`:

```python
from fastapi import FastAPI
app = FastAPI()
model = load_model()

@app.post("/predict")
async def predict(req: Request):
    return {"score": model(req.json()["x"])}
```

That works at ten requests a minute. It breaks for four reasons, and each one names a feature that every serious serving framework must provide:

- **The GPU is a griddle, not a stove.** One request uses a fraction of the GPU, so requests must be batched: collect several inputs that arrive close together, run one forward pass, split the results. Triton calls this the dynamic batcher (https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html).
- **Requests have different lengths.** A static batch waits for its slowest member. Continuous batching (iteration-level scheduling, from Orca at OSDI 2022) rebuilds the batch at every decode step: finished sequences leave, waiting ones join (https://huggingface.co/blog/continuous_batching).
- **Memory is the real limit.** Weights, activations and the KV cache compete for the same GPU. The KV cache grows with every generated token, so it must be allocated, shared and freed carefully.
- **A model is a fleet, not a file.** You need versions, health checks, traffic splitting, retries, metrics and a way to roll back. That is the platform's job.

Two protocol families show up everywhere. **REST/JSON over HTTP** is easy to debug with `curl`. **gRPC** is binary over HTTP/2 and usually faster for internal, high-throughput calls. The **KServe V2 / Open Inference Protocol** standardizes the tensor payload, and an **OpenAI-compatible** `/v1/chat/completions` API has become the default for LLMs (https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/architecture.html).

## Triton Inference Server — the industrial kitchen

NVIDIA Triton is the classic multi-framework server. One process can serve TensorRT, PyTorch, ONNX Runtime, OpenVINO, Python and more, on the same GPU, at the same time (https://github.com/triton-inference-server/server).

Its two killer features:

- **Concurrent model execution.** Several models, or several instances of one model, run in parallel on one GPU. If an NLP model uses 40% of the GPU, a vision model can use the rest. `instance_group` in the config controls how many copies exist and on which GPUs (https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_execution.html).
- **Per-model scheduling.** Each model gets its own scheduler, and the scheduler can apply dynamic batching (stateless models) or sequence batching (stateful models that need the same instance across steps) (https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/scheduler.html).

The unit of deployment is the **model repository**:

```
model_repository/
  dish_classifier/
    config.pbtxt
    1/model.onnx
  text_embedder/
    config.pbtxt
    1/model.plan
```

A minimal `config.pbtxt` names the backend, the max batch size, and the input/output tensors:

```
name: "dish_classifier"
backend: "onnxruntime"
max_batch_size: 8
input [{ name: "food_image" data_type: TYPE_FP32 dims: [3, 224, 224] }]
output [{ name: "dish_scores" data_type: TYPE_FP32 dims: [3] }]
dynamic_batching { max_queue_delay_microseconds: 5000 }
```

Triton also supports **ensembles** (a DAG of models executed inside the server) and **Business Logic Scripting** in the Python backend, so pre/post-processing can live next to the model instead of in the client (https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Triton architecture. HTTP/REST and gRPC requests enter a per-model scheduler, which applies dynamic batching and sends work to backend instances on the GPU. The model repository supplies each model's config.pbtxt and versioned weights. Instance groups allow several copies of a model, and several models, to run on the same GPU.">
<defs><marker id="r469b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r469c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Triton: one server, many models</text>
<rect class="bx" x="20" y="44" width="100" height="34" rx="4"/><text class="s" x="70" y="65" text-anchor="middle">HTTP/REST</text>
<rect class="bx" x="20" y="86" width="100" height="34" rx="4"/><text class="s" x="70" y="107" text-anchor="middle">gRPC</text>
<path class="ln" d="M120,61 H156" marker-end="url(#r469b)"/>
<path class="ln" d="M120,103 H156" marker-end="url(#r469b)"/>
<rect class="bxa" x="158" y="44" width="150" height="76" rx="5"/>
<text class="s" x="233" y="68" text-anchor="middle">per-model scheduler</text>
<text class="s m" x="233" y="86" text-anchor="middle">dynamic batcher</text>
<text class="s m" x="233" y="104" text-anchor="middle">sequence batcher</text>
<path class="la" d="M308,82 H326" marker-end="url(#r469c)"/>
<rect class="bxo" x="328" y="34" width="132" height="26" rx="4"/><text class="s" x="394" y="52" text-anchor="middle">TensorRT backend</text>
<rect class="bxo" x="328" y="66" width="132" height="26" rx="4"/><text class="s" x="394" y="84" text-anchor="middle">PyTorch backend</text>
<rect class="bxo" x="328" y="98" width="132" height="26" rx="4"/><text class="s" x="394" y="116" text-anchor="middle">Python backend</text>
<rect class="bx" x="20" y="146" width="440" height="46" rx="5"/>
<text class="s" x="240" y="166" text-anchor="middle">model repository</text>
<text class="s m" x="240" y="183" text-anchor="middle">config.pbtxt + versioned weights + ensemble graph</text>
<path class="ln dash" d="M224,144 V124" marker-end="url(#r469b)"/>
<text class="s m" x="20" y="220">instance groups: several copies, several models, one GPU</text>
<rect class="bxw" x="20" y="232" width="200" height="70" rx="5"/>
<text class="s" x="120" y="254" text-anchor="middle">GPU 0</text>
<text class="s m" x="120" y="272" text-anchor="middle">model A · instance 0</text>
<text class="s m" x="120" y="288" text-anchor="middle">model B · instance 1</text>
<rect class="bxw" x="260" y="232" width="200" height="70" rx="5"/>
<text class="s" x="360" y="254" text-anchor="middle">GPU 1</text>
<text class="s m" x="360" y="272" text-anchor="middle">model A · instance 2</text>
<text class="s m" x="360" y="288" text-anchor="middle">model C · instance 0</text>
</svg>
<figcaption>Requests are batched per model by Triton's scheduler, then run by backend instances; instances and models share GPUs.</figcaption>
</figure>

Triton's place in 2026 is the general-purpose, non-LLM half of serving: many small models, ensembles, classic ML. For LLMs NVIDIA now positions Dynamo above it (see below), but Triton is still the reference implementation of a multi-model server.

## KServe and Seldon Core 2 — the restaurant managers

Triton runs one process. Kubernetes runs thousands. The platform layer turns "serve this model" into pods, services, autoscalers and traffic rules.

### KServe

KServe (started as KFServing inside Kubeflow) is now a CNCF incubating project, accepted on 29 September 2025 (https://www.cncf.io/projects/kserve/). Its unit is the **InferenceService** custom resource. A controller reconciles it into a Deployment/Service (Standard mode) or a Knative Service (Knative mode), plus networking and autoscaling (https://kserve.github.io/website/docs/concepts/architecture/control-plane).

Two modes, two trade-offs:

- **Standard mode**: plain Kubernetes Deployments, Gateway API, HPA and optional KEDA. No cold starts, recommended for LLMs (https://kserve.github.io/website/docs/concepts/architecture).
- **Knative mode**: request-driven autoscaling and scale-to-zero, at the cost of cold-start latency and a queue-proxy sidecar.

KServe splits a service into **predictor**, optional **transformer** (pre/post-processing) and optional **explainer** components. Runtimes are pluggable: sklearn, XGBoost, TensorFlow, PyTorch, ONNX, Hugging Face, Triton, vLLM, custom containers. For LLMs it adds the `LLMInferenceService` resource (v1alpha1) with vLLM and llm-d backends, prefix-aware routing, disaggregated serving and OpenAI-compatible endpoints (https://kserve.github.io/website/docs/intro).

### Seldon Core 2

Seldon takes a more microservice-shaped route. You declare **Model**, **Server**, **Pipeline** and **Experiment** resources. The control plane is:

- the **Controller** (the Kubernetes operator),
- the **Scheduler** (decides which server replica loads which model),
- the **Agent** (a sidecar per server pod that pulls artifacts, loads/unloads models and proxies requests).

The data plane is **Envoy** as the single ingress, load-balancing with weighted least-request, in front of **MLServer** and **NVIDIA Triton** server farms. Everything speaks the **Open Inference Protocol** over REST or gRPC. Pipelines add Kafka, a pipeline gateway and a dataflow engine for DAGs (https://docs.seldon.ai/seldon-core-2/about/architecture).

The design point is the separation: a model is not tied to a server, so many models share replicas and the scheduler can place a new one where there is memory. The failure isolation is also real: the data plane keeps serving if the control plane is down.

<figure class="dg">
<svg viewBox="0 0 520 340" role="img" aria-label="Side by side. KServe: an InferenceService is reconciled by the KServe controller into a Deployment with HPA, KEDA or Knative autoscaling, fronted by a gateway that sends traffic to a predictor pod running vLLM, Triton, sklearn or a custom runtime. Seldon Core 2: Model, Server and Pipeline resources are reconciled by a controller and a scheduler, which place models on server pods with an agent sidecar, fronted by Envoy talking to MLServer or Triton over the Open Inference Protocol.">
<defs><marker id="r469d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two Kubernetes platforms, same split</text>
<text class="h" x="140" y="50" text-anchor="middle">KServe</text>
<text class="h" x="390" y="50" text-anchor="middle">Seldon Core 2</text>
<line class="gr" x1="260" y1="34" x2="260" y2="320"/>
<rect class="bxa" x="20" y="64" width="240" height="36" rx="4"/><text class="s" x="140" y="87" text-anchor="middle">InferenceService (CRD)</text>
<path class="ln" d="M140,100 V118" marker-end="url(#r469d)"/>
<rect class="bx" x="20" y="120" width="240" height="36" rx="4"/><text class="s" x="140" y="143" text-anchor="middle">KServe controller</text>
<path class="ln" d="M140,156 V174" marker-end="url(#r469d)"/>
<rect class="bx" x="20" y="176" width="240" height="36" rx="4"/><text class="s" x="140" y="199" text-anchor="middle">Deployment + HPA / KEDA / Knative</text>
<path class="ln" d="M140,212 V230" marker-end="url(#r469d)"/>
<rect class="bxo" x="20" y="232" width="240" height="56" rx="4"/><text class="s" x="140" y="255" text-anchor="middle">Gateway → predictor pod</text><text class="s m" x="140" y="274" text-anchor="middle">vLLM · Triton · sklearn · custom</text>
<rect class="bxa" x="280" y="64" width="220" height="36" rx="4"/><text class="s" x="390" y="87" text-anchor="middle">Model · Server · Pipeline</text>
<path class="ln" d="M390,100 V118" marker-end="url(#r469d)"/>
<rect class="bx" x="280" y="120" width="220" height="36" rx="4"/><text class="s" x="390" y="143" text-anchor="middle">controller → scheduler</text>
<path class="ln" d="M390,156 V174" marker-end="url(#r469d)"/>
<rect class="bx" x="280" y="176" width="220" height="36" rx="4"/><text class="s" x="390" y="199" text-anchor="middle">Server pods + agent sidecar</text>
<path class="ln" d="M390,212 V230" marker-end="url(#r469d)"/>
<rect class="bxo" x="280" y="232" width="220" height="56" rx="4"/><text class="s" x="390" y="255" text-anchor="middle">Envoy → MLServer / Triton</text><text class="s m" x="390" y="274" text-anchor="middle">Open Inference Protocol</text>
<text class="s m" x="20" y="314">both keep the data plane serving if the control plane is down</text>
</svg>
<figcaption>KServe turns one YAML object into a full deployment; Seldon separates models from servers and schedules models onto shared server pods.</figcaption>
</figure>

| Question | Triton | KServe | Seldon Core 2 |
|---|---|---|---|
| Unit | a model in a repository | `InferenceService` | `Model` on a `Server` |
| Does inference? | yes (the engine) | via a runtime (vLLM, Triton, ...) | via MLServer or Triton |
| Scales pods? | no (Kubernetes does it) | HPA, KEDA, Knative | autoscaling from server metrics |
| Best at | many models, one GPU, ensembles | standardizing model deployment on Kubernetes | multi-model scheduling and pipelines |
| Protocol | HTTP/REST + gRPC (KServe V2) | V1/V2 + OpenAI-compatible | Open Inference Protocol |

## vLLM (2023) — the PagedAttention engine

By 2023 the bottleneck in LLM serving had moved. It was not matmul FLOPs; it was **KV cache memory**. Every generated token stores a key and a value for every layer and head, and the cache grows one token at a time. The classic implementation reserved one contiguous buffer per request sized to the maximum context. The paper measured that only **20.4% to 38.2%** of that KV memory held real token states; the rest was fragmentation and over-reservation (https://arxiv.org/abs/2309.06180).

vLLM's answer is **PagedAttention**: cut the KV cache into fixed-size blocks, allocate them on demand, and keep a per-request **block table** that maps logical blocks to physical ones, exactly like an OS page table (https://vllm.ai/blog/2023-06-20-vllm).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="PagedAttention. Request A has logical blocks L0 to L3 and a block table 3, 5, 2, 7 that points into a pool of physical KV blocks. Request B shares the first two prompt blocks with A, so the physical blocks have reference count two; when one request writes, copy-on-write makes a private copy.">
<defs><marker id="r469e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">PagedAttention: a block table per request</text>
<text class="s m" x="20" y="46">request A: logical blocks</text>
<rect class="bxa" x="20" y="54" width="52" height="34"/><text class="mono" x="46" y="76" text-anchor="middle">L0</text>
<rect class="bxa" x="76" y="54" width="52" height="34"/><text class="mono" x="102" y="76" text-anchor="middle">L1</text>
<rect class="bxa" x="132" y="54" width="52" height="34"/><text class="mono" x="158" y="76" text-anchor="middle">L2</text>
<rect class="bxa" x="188" y="54" width="52" height="34"/><text class="mono" x="214" y="76" text-anchor="middle">L3</text>
<text class="s m" x="20" y="116">block table for A</text>
<rect class="bx" x="20" y="124" width="220" height="30"/><text class="mono" x="130" y="144" text-anchor="middle">3 → 5 → 2 → 7</text>
<path class="la" d="M130,154 V180" marker-end="url(#r469e)"/>
<text class="s m" x="20" y="200">physical KV blocks in GPU memory</text>
<rect class="bx" x="20" y="208" width="52" height="34"/><text class="mono" x="46" y="230" text-anchor="middle">0</text>
<rect class="bx" x="76" y="208" width="52" height="34"/><text class="mono" x="102" y="230" text-anchor="middle">1</text>
<rect class="bxo" x="132" y="208" width="52" height="34"/><text class="mono" x="158" y="230" text-anchor="middle">2</text>
<rect class="bxo" x="188" y="208" width="52" height="34"/><text class="mono" x="214" y="230" text-anchor="middle">3</text>
<rect class="bx" x="244" y="208" width="52" height="34"/><text class="mono" x="270" y="230" text-anchor="middle">4</text>
<rect class="bxo" x="300" y="208" width="52" height="34"/><text class="mono" x="326" y="230" text-anchor="middle">5</text>
<rect class="bx" x="356" y="208" width="52" height="34"/><text class="mono" x="382" y="230" text-anchor="middle">6</text>
<rect class="bxo" x="412" y="208" width="52" height="34"/><text class="mono" x="438" y="230" text-anchor="middle">7</text>
<text class="s m" x="20" y="272">request B has the same prompt prefix</text>
<rect class="bx" x="20" y="280" width="220" height="34"/><text class="mono" x="130" y="302" text-anchor="middle">B table: 3 → 5 → ...</text>
<text class="s ok" x="260" y="302">ref count = 2</text>
</svg>
<figcaption>Logical blocks are contiguous to the request but scattered in memory; the block table hides that, and shared blocks are reference-counted with copy-on-write.</figcaption>
</figure>

Three consequences follow from paging:

- **Waste is at most one block per request**, so vLLM fills about 96% of KV memory with real tokens instead of 20-38% (paper Figure 2; https://arxiv.org/abs/2309.06180).
- **Blocks can be shared.** Parallel sampling, beam search and repeated prompts point at the same physical blocks with a reference count; a write triggers copy-on-write. The blog measured up to 55% less memory and 2.2x throughput for these decoding modes (https://vllm.ai/blog/2023-06-20-vllm).
- **Blocks can be cached across requests.** A finished request's full blocks keep their hash and can be reused by a later prompt with the same prefix; this is automatic prefix caching (https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/).

The paper's evaluation: **2-4x higher throughput at the same latency** than FasterTransformer and Orca (https://arxiv.org/abs/2309.06180). The launch blog reported up to 24x over Hugging Face Transformers and 2.5-3.5x over TGI, on LLaMA-7B/A10G and LLaMA-13B/A100. The default block size is 16 tokens, chosen in the paper's ablation as the best balance between parallelism and internal fragmentation.

## Continuous batching: the other half

PagedAttention fixes memory. Continuous batching fixes scheduling. In the Orca design (OSDI 2022), the server runs one iteration for every active request, then immediately admits waiting requests into freed slots instead of waiting for a whole batch to finish (https://huggingface.co/blog/continuous_batching). Combined with chunked prefill, a new prompt can be processed in slices alongside ongoing decodes, which is exactly what vLLM's token-budget scheduler does today: there is no separate "prefill phase" or "decode phase", each request just gets tokens until its computed count catches up with its total (https://docs.vllm.ai/en/latest/design/arch_overview/).

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Timeline of three batch slots. Top, static batching: A, B and C start together; A ends after six steps and C after five, but D cannot start until B ends after ten, so two slots sit idle. Bottom, continuous batching: as A and C end, D and E start immediately in their slots, so no slot waits for the slowest request.">
<rect class="bx" x="100" y="34" width="340" height="24" rx="3"/><text class="s m" x="270" y="50" text-anchor="middle">time →</text>
<text class="h" x="20" y="80">static batch</text>
<text class="s m" x="20" y="98">D waits for the slowest</text>
<text class="s m" x="88" y="122" text-anchor="end">slot 1</text>
<rect class="bxa" x="100" y="106" width="180" height="22"/><text class="s" x="190" y="122" text-anchor="middle">A (6 steps)</text>
<text class="s m" x="88" y="150" text-anchor="end">slot 2</text>
<rect class="bx" x="100" y="134" width="300" height="22"/><text class="s" x="250" y="150" text-anchor="middle">B (10 steps)</text>
<text class="s m" x="88" y="178" text-anchor="end">slot 3</text>
<rect class="bx" x="100" y="162" width="150" height="22"/><text class="s" x="175" y="178" text-anchor="middle">C (5 steps)</text>
<rect class="bx dash" x="400" y="134" width="40" height="22"/><text class="s m" x="420" y="150" text-anchor="middle">D</text>
<line class="gr" x1="20" y1="200" x2="460" y2="200"/>
<text class="h" x="20" y="224">continuous batch</text>
<text class="s m" x="20" y="242">a freed slot is refilled at once</text>
<text class="s m" x="88" y="266" text-anchor="end">slot 1</text>
<rect class="bxa" x="100" y="250" width="180" height="22"/><text class="s" x="190" y="266" text-anchor="middle">A</text>
<rect class="bxo" x="280" y="250" width="120" height="22"/><text class="s" x="340" y="266" text-anchor="middle">D</text>
<text class="s m" x="88" y="294" text-anchor="end">slot 2</text>
<rect class="bx" x="100" y="278" width="300" height="22"/><text class="s" x="250" y="294" text-anchor="middle">B</text>
<text class="s m" x="88" y="322" text-anchor="end">slot 3</text>
<rect class="bx" x="100" y="306" width="150" height="22"/><text class="s" x="175" y="322" text-anchor="middle">C</text>
</svg>
<figcaption>Static batching wastes a slot until the longest request ends; continuous batching refills it on the next step.</figcaption>
</figure>

## 2025: the cluster becomes the serving unit

Once one engine is fast, the next bottleneck is across engines. Two workloads expose it:

- **Prefix reuse.** Multi-turn chat and agents resend the same system prompt and history. If a load balancer round-robins, the replica that already has the prefix cached is hit only 1/N of the time (https://llm-d.ai/blog/llm-d-announce).
- **Prefill/decode interference.** Prefill is compute-bound and bursty; decode is memory-bandwidth-bound and latency-sensitive. Sharing a GPU means a long prompt stalls everyone's tokens.

The fix is a **KV-cache-aware router** in front of engine replicas, plus **prefill/decode (P/D) disaggregation** onto separate pools.

### llm-d

llm-d was announced on 20 May 2025 by Red Hat, with CoreWeave, Google Cloud, IBM Research and NVIDIA as founding contributors (and AMD, Cisco, Hugging Face, Intel, Lambda and Mistral as partners). It is a Kubernetes-native distributed inference stack built on vLLM, Kubernetes and the Gateway API Inference Extension (IGW) (https://llm-d.ai/blog/llm-d-press-release). It is a CNCF Sandbox project.

Its core pieces:

- **The Router (Endpoint Picker, EPP)** chooses a pod per request. Prefix-cache-aware routing comes in two flavours: an *approximate* one that hashes prompt blocks (64 tokens by default) and tracks what was sent where in an LRU index, and a *precise* one that tokenizes exactly, subscribes to vLLM's KV events over ZMQ and keeps a global index of which blocks live on which pod (https://llm-d.ai/docs/architecture/kv-management/prefix-cache-aware-routing).
- **P/D disaggregation**: prefill and decode run on separate vLLM instances; the KV cache moves between them over NIXL (RDMA, falling back to TCP for tests) (https://llm-d.ai/docs/architecture/disaggregation/pd-disaggregation).
- **KV offloading and tiered caching** below GPU memory, and variant autoscaling above it.

### NVIDIA Dynamo

NVIDIA announced Dynamo on 18 March 2025 at GTC, and its newsroom calls it "the successor to NVIDIA Triton Inference Server" (https://nvidianews.nvidia.com/news/nvidia-dynamo-open-source-library-accelerates-and-scales-ai-reasoning-models). It is a distributed inference framework that works with vLLM, SGLang and TensorRT-LLM.

Four components: the **Planner** (decides how many GPUs prefill and decode need), the **Smart Router** (KV-cache-aware routing), the **Distributed KV Cache Manager** (offloads KV to cheaper memory tiers), and **NIXL** (low-latency data movement between GPUs and nodes) (https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models).

The Smart Router keeps a radix tree of where KV blocks live, computes an overlap score between a new request and the cached blocks on each worker, and balances that against current load. For disaggregation, a `PrefillRouter` picks a prefill worker, the worker computes the KV and returns transfer metadata, then the router sends the decode request to a decode worker, which pulls or receives the blocks over NIXL (https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving).

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="A request reaches a router that keeps a KV-cache index. It routes to the engine pod whose cache already holds the prompt prefix, skipping prefill. For long prompts, a prefill pod computes the KV blocks and NIXL transfers them to a decode pod that generates tokens.">
<defs><marker id="r469g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r469h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="r469i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One request across the cluster</text>
<rect class="bx" x="20" y="40" width="76" height="30" rx="4"/><text class="s" x="58" y="60" text-anchor="middle">request</text>
<path class="ln" d="M96,55 H124" marker-end="url(#r469i)"/>
<rect class="bxa" x="126" y="32" width="170" height="46" rx="5"/><text class="s" x="211" y="51" text-anchor="middle">router / EPP</text><text class="s m" x="211" y="68" text-anchor="middle">KV-cache index</text>
<rect class="bx" x="316" y="26" width="144" height="30" rx="4"/><text class="s" x="388" y="45" text-anchor="middle">engine pod 1</text>
<rect class="bxo" x="316" y="64" width="144" height="30" rx="4"/><text class="s" x="388" y="83" text-anchor="middle">engine pod 2</text>
<path class="ln" d="M296,48 L314,42" marker-end="url(#r469i)"/>
<path class="lo" d="M296,64 L314,78" marker-end="url(#r469h)"/>
<text class="s ok" x="20" y="110">cache hit: the prompt prefill is skipped</text>
<line class="gr" x1="20" y1="118" x2="460" y2="118"/>
<text class="s m" x="20" y="140">long prompt: split the two phases</text>
<rect class="bxo" x="20" y="152" width="180" height="44" rx="4"/><text class="s" x="110" y="171" text-anchor="middle">prefill pod</text><text class="s m" x="110" y="188" text-anchor="middle">prompt → KV blocks</text>
<rect class="bxo" x="280" y="152" width="180" height="44" rx="4"/><text class="s" x="370" y="171" text-anchor="middle">decode pod</text><text class="s m" x="370" y="188" text-anchor="middle">token by token</text>
<path class="lo" d="M200,174 H278" marker-end="url(#r469h)"/>
<text class="s ok" x="239" y="166" text-anchor="middle">KV</text>
<text class="s m" x="20" y="222">NIXL moves KV blocks over NVLink / RDMA / TCP</text>
<text class="s m" x="20" y="244">the router picks the pod with the longest cached prefix</text>
</svg>
<figcaption>Cache-aware routing skips recomputing a prefix; P/D disaggregation keeps a long prompt from stalling token generation.</figcaption>
</figure>

### Same idea, different centre of gravity

| | llm-d | NVIDIA Dynamo |
|---|---|---|
| Announced | 20 May 2025 (Red Hat-led) | 18 March 2025 (NVIDIA, GTC) |
| Home | Kubernetes + Gateway API Inference Extension | NVIDIA inference stack, Kubernetes-aware |
| Router | EPP, prefix-cache filter + load scorers | Smart Router, radix tree + overlap score |
| Engines | vLLM (also SGLang since) | vLLM, SGLang, TensorRT-LLM |
| P/D transfer | NIXL via vLLM KV connector | NIXL, `PrefillRouter` |
| Extras | KV offloading, variant autoscaling | Planner autoscaling, distributed KV manager |
| Licence / status | Apache 2.0, CNCF Sandbox | open source (Apache 2.0), NVIDIA |

The shared lesson: once KV cache dominates cost, the **scheduler that knows where the KV cache lives** matters as much as the attention kernel.

## How the pieces fit

- **One model, one GPU, many frameworks?** Triton.
- **Many small models on shared GPUs with ensembles?** Triton.
- **LLM endpoint, OpenAI API, best tokens/sec?** vLLM (or SGLang / TensorRT-LLM).
- **Many models on Kubernetes with canaries and autoscaling?** KServe or Seldon Core 2.
- **A fleet of LLM replicas with prefix reuse and long prompts?** llm-d or Dynamo in front of vLLM-class engines.

A typical 2026 stack is four layers: Kubernetes, a platform CRD (KServe or Seldon), a router (llm-d EPP or Dynamo Smart Router), and an engine (vLLM, SGLang, TensorRT-LLM, Triton). Each layer can be swapped.

## Numbers to remember

- KV waste in pre-PagedAttention systems: **20.4%–38.2%** of memory held real tokens; vLLM reached about **96%** (under 4% waste).
- Default PagedAttention block size: **16 tokens**.
- vLLM paper result: **2–4x** throughput at equal latency; launch blog up to **24x** vs HF Transformers and **3.5x** vs TGI.
- llm-d launch: **20 May 2025**; Dynamo announcement: **18 March 2025**; vLLM: **June 2023** (paper September 2023, SOSP).
- Triton's `instance_group` count is how many copies of a model run in parallel; `max_batch_size` is the largest batch the model accepts.

## Recall

1. Why does PagedAttention increase throughput if the attention kernel itself is slightly slower?
2. What is the difference between prefill and decode, and why does disaggregating them help?
3. Why is round-robin load balancing bad for LLM replicas?
4. What does KServe add on top of Triton or vLLM?

<details><summary>Answers</summary>

1. The kernel is a few percent slower, but far less KV memory is wasted, so many more sequences fit in a batch; the throughput gain from the larger batch dominates.
2. Prefill processes the prompt in parallel and produces the KV cache (compute-bound); decode generates one token at a time and reads the KV cache (memory-bandwidth-bound). Separating them lets each phase get its own GPU count and parallelism, and stops long prompts from stalling token generation.
3. Requests have very different costs and reuse cached prefixes; round-robin scatters work and misses the cache. Cache-aware and load-aware routing does better.
4. KServe adds the Kubernetes lifecycle: CRDs, autoscaling, traffic splitting, rollout, model storage and a standard protocol, while vLLM or Triton does the actual inference.

</details>

## Sources

- vLLM launch post: https://vllm.ai/blog/2023-06-20-vllm
- vLLM paper: https://arxiv.org/abs/2309.06180 (SOSP 2023)
- vLLM architecture: https://docs.vllm.ai/en/latest/design/arch_overview/
- vLLM automatic prefix caching: https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/
- Triton architecture: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/architecture.html
- Triton concurrent execution: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_execution.html
- Triton model configuration: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html
- KServe architecture: https://kserve.github.io/website/docs/concepts/architecture
- KServe control plane: https://kserve.github.io/website/docs/concepts/architecture/control-plane
- KServe on CNCF: https://www.cncf.io/projects/kserve/
- Seldon Core 2 architecture: https://docs.seldon.ai/seldon-core-2/about/architecture
- llm-d announcement: https://llm-d.ai/blog/llm-d-announce
- llm-d press release: https://llm-d.ai/blog/llm-d-press-release
- llm-d prefix-cache routing: https://llm-d.ai/docs/architecture/kv-management/prefix-cache-aware-routing
- llm-d P/D disaggregation: https://llm-d.ai/docs/architecture/disaggregation/pd-disaggregation
- NVIDIA Dynamo announcement: https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models
- NVIDIA Dynamo newsroom: https://nvidianews.nvidia.com/news/nvidia-dynamo-open-source-library-accelerates-and-scales-ai-reasoning-models
- Dynamo KV-aware routing: https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/kv-aware-routing
- Dynamo disaggregated serving: https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving
- Continuous batching: https://huggingface.co/blog/continuous_batching
- Orca (OSDI 2022): https://www.usenix.org/conference/osdi22/presentation/yu
