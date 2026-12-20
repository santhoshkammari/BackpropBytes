# 345 — Serving engines

**Part:** 09 Large Language Models · Inference & Serving
**Status:** done
**Date:** 2026-12-20
**Method:** primary sources only (papers, official docs, source code), each fact checked in two or more of them.

## What we are looking at

A serving engine turns "a model checkpoint on disk" into "tokens for many users at once". Every engine solves the same four problems:

1. **Admission and scheduling** — which requests run in this step, prefill or decode, how many tokens.
2. **KV memory** — where the attention cache lives, how it is shared, and what happens when it is full.
3. **Kernel execution** — attention, GEMM, sampling, graph capture, on which hardware.
4. **Parallelism** — how one model is spread over several GPUs and how requests are spread over several replicas.

The engines differ in the data structure they use for the KV cache, the hardware they target, and the ecosystem around them. This report covers the landscape, one teaching engine (nano-vLLM), the two main GPU engines (SGLang and vLLM), the historical HF engine (TGI), the fleet front door (Triton), the CPU engine (llama.cpp), and tensor parallelism.

---

## 1. The serving framework landscape

There are three layers, and people often mix them up:

| Layer | Examples | Job |
| - | - | - |
| LLM engine | vLLM, SGLang, TensorRT-LLM, TGI, llama.cpp, MLX | Schedules requests, manages KV cache, runs the model |
| Serving server / orchestrator | Triton Inference Server, Ray Serve, KServe, sgl-router, llm-d | Routes, batches, autoscales, hosts many models |
| Gateway / API | OpenAI-compatible HTTP, LiteLLM, company gateway | Auth, quotas, retries, one API for many backends |

**Main engines and their identity:**

- **vLLM** (UC Berkeley Sky Computing Lab, first blog June 2023, paper Sep 2023). The engine that made PagedAttention standard. Now a broad community project with thousands of contributors and many hardware backends. OpenAI-compatible server, offline `LLM` class.
- **SGLang** (Berkeley/LMSYS lineage, paper Dec 2023, v1.0 Dec 2026). Started as a frontend language for structured LLM programs plus RadixAttention; now a full serving stack with a router, hierarchical caching, and prefill/decode disaggregation.
- **TensorRT-LLM** (NVIDIA). Compiled engines and hand-tuned kernels for NVIDIA GPUs; often the fastest on a fixed NVIDIA shape, and the least portable.
- **TGI** (Hugging Face). The long-time default HF-native server; now in maintenance mode and explicitly pointing users to vLLM, SGLang, llama.cpp and MLX.
- **llama.cpp** (ggml-org). C/C++ engine for GGUF quantized weights; runs on CPU, Metal, CUDA, Vulkan, SYCL, HIP. The default for laptops, phones, Raspberry Pi and offline machines.
- **MLX** (Apple). Apple-silicon-native array framework with an LLM server.
- **Ollama / LM Studio** are products, not new engines: they package an engine and a model manager.

**The convergence.** Every modern engine now has the same feature list: continuous batching, a paged or radix prefix cache, chunked prefill, speculative decoding, OpenAI-compatible APIs, tensor/pipeline/data parallelism, and prefill/decode disaggregation. The differences are in the details and the ecosystem, not in the core idea.

**Confirmed timeline:**

- 2019-09 — Megatron-LM tensor parallelism ([arXiv:1909.08053](https://arxiv.org/abs/1909.08053)).
- 2022 — Orca introduces iteration-level scheduling, the idea now called continuous batching ([OSDI'22](https://www.usenix.org/conference/osdi22/presentation/yu)).
- 2023-06-20 — vLLM blog ([blog.vllm.ai](https://blog.vllm.ai/2023/06/20/vllm.html)).
- 2023-09-12 — PagedAttention paper ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)).
- 2023-12-12 — SGLang paper ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)).
- 2026-12-04 — SGLang v1.0 ([LMSYS blog](https://lmsys.org/blog/2026-12-04-sglang-v1/)).

**Why so many engines survive:** hardware coverage (NVIDIA vs AMD vs Apple vs CPU vs TPU/NPU), workload shape (latency-sensitive chat vs throughput-bound batch), and organisational trust. vLLM and SGLang are close in capability; TensorRT-LLM wins on tuned NVIDIA kernels; llama.cpp wins when there is no datacenter GPU at all.

Sources: [vLLM docs](https://docs.vllm.ai/en/latest/), [SGLang docs](https://docs.sglang.ai/), [TGI docs](https://huggingface.co/docs/text-generation-inference/index), [Triton docs](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html), [llama.cpp](https://github.com/ggml-org/llama.cpp), [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM).

---

## 2. Nano-vLLM

**What it is:** a from-scratch reimplementation of the vLLM core in about **1,200 lines of Python** ([README](https://github.com/GeeeekExplorer/nano-vllm)). The README lists: fast offline inference comparable to vLLM, a readable codebase, prefix caching, tensor parallelism, Torch compilation and CUDA graphs.

**Why it matters:** vLLM itself is a large production system (hundreds of thousands of lines with hardware backends, distributed executors, metrics and dozens of model families). Nano-vLLM keeps the skeleton visible: a scheduler, a block manager, a model runner, a sampler, and a handful of layers.

**Layout (from the repo tree):**

```
nanovllm/
  llm.py                  the user API: LLM(path).generate(prompts, sampling_params)
  config.py               model path, block size, max_num_seqs, max_num_batched_tokens, TP size
  sampling_params.py
  engine/
    sequence.py           Sequence + SequenceStatus (WAITING, RUNNING, FINISHED)
    scheduler.py          prefill and decode scheduling (92 lines)
    block_manager.py      paged KV blocks + prefix hashing (120 lines)
    model_runner.py       weights, KV cache buffers, CUDA graphs, forward (257 lines)
  layers/
    attention.py          FlashAttention + a Triton KV-store kernel
    linear.py layernorm.py rotary_embedding.py activation.py sampler.py
  models/qwen3.py
  utils/context.py
```

### 2.1 The block manager

`BlockManager` is the whole of PagedAttention in miniature:

- `Block` = `{block_id, ref_count, hash, token_ids}`. A block holds `block_size` tokens of KV for every layer.
- `free_block_ids: deque[int]` and `used_block_ids: set[int]` track physical blocks.
- `hash_to_block_id: dict[int, int]` maps a prefix hash to a block, which is how two requests share the same KV.
- `compute_hash(token_ids, prefix)` = `xxh64(prefix_as_8_le_bytes + token_bytes)`. Chaining the previous block's hash into the next one makes the hash identify the **whole prefix**, not just the block, so identical prefixes at any depth hit.

Allocation (`can_allocate` → `allocate`) walks the sequence's blocks, recomputes the chained hashes, and stops at the first block that is not cached or whose stored tokens differ (a hash collision guard). Cached blocks get `ref_count += 1`; the rest come from the free deque. `deallocate` walks backwards and returns a block to the free list only when its ref count hits zero.

This is exactly the OS analogy: a sequence has a **logical** block table, the engine owns **physical** blocks, and a block can be shared copy-on-write style. vLLM's paper reports that this cuts KV waste from 60–80% to under 4% and gives 2–4× throughput at the same latency ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)).

### 2.2 The scheduler

`scheduler.schedule()` returns `(seqs, is_prefill)`:

- **Prefill first.** It pulls from `waiting` while there is token budget (`max_num_batched_tokens`) and sequence slots (`max_num_seqs`). `can_allocate` returns how many prefix blocks are already cached; only the uncached tokens are scheduled. If the remaining budget is smaller than the sequence and something is already scheduled, it breaks (only the first sequence may be chunk-prefilled).
- **Then decode.** For each running sequence it checks `can_append` (one new block is needed when `len(seq) % block_size == 1`). If not, it **preempts**: the victim is moved back to the front of `waiting`, its blocks are freed, and it will be recomputed later. A request can be preempted by itself when it is the last one running.
- `postprocess()` hashes the newly filled blocks, advances `num_cached_tokens`, appends the sampled token, and deallocates on EOS or max tokens.

The loop is the same one vLLM runs: **schedule → allocate → forward → sample → append/free**. Production engines add policies (priority, chunked prefill, PD disaggregation, preemption by swap), but the shape is identical.

### 2.3 The attention path

`layers/attention.py` uses:

- `flash_attn_varlen_func` for prefill (variable-length packed sequences).
- `flash_attn_with_kvcache` for decode.
- A small Triton kernel `store_kvcache_kernel` that scatters the new K/V vectors into the paged cache using `slot_mapping` (one slot per token; `-1` means skip).

So even the "toy" engine keeps the two-kernel split that real engines have: attention reads the paged cache, a separate kernel writes it.

**Takeaway:** read nano-vLLM before vLLM. The 1,200 lines contain the ideas (paged blocks, prefix sharing, prefill/decode scheduling, preemption, CUDA graphs) without the production surface.

Sources: [nano-vLLM repo](https://github.com/GeeeekExplorer/nano-vllm), [block_manager.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/block_manager.py), [scheduler.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/scheduler.py), [attention.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/attention.py), [PagedAttention paper](https://arxiv.org/abs/2309.06180).

---

## 3. SGLang vs vLLM

Both are high-throughput GPU engines with OpenAI-compatible APIs, continuous batching, prefix caching, TP/PP/DP, speculative decoding and prefill/decode disaggregation. The interesting differences are the cache data structure and the scope of the project.

### 3.1 The cache: radix tree vs block table

- **vLLM (PagedAttention):** KV lives in fixed-size blocks (typically 16 tokens). A request has a block table mapping logical to physical blocks. Prefix caching hashes each full block and reuses blocks whose hash matches. Sharing happens at **block granularity**.
- **SGLang (RadixAttention):** KV lives in a **radix tree** keyed by token sequences. Every node is a shared prefix, children are continuations, and a request matches the longest prefix it can. The default page size is one token, so sharing happens at **token granularity**. Eviction is over leaves, in LRU order by default ([SGLang paper](https://arxiv.org/abs/2312.07104), [LMSYS blog](https://lmsys.org/blog/2024-01-17-sglang/)).

The two designs trade off differently:

| | Block table (vLLM) | Radix tree (SGLang) |
| - | - | - |
| Share unit | block (e.g. 16 tokens) | token (page size configurable) |
| Lookup | hash map per block | tree walk per token |
| Memory overhead | low (few table entries) | higher (tree nodes) |
| Sharing granularity | coarse; a partial block is wasted | fine; any common prefix |
| Eviction | LRU over blocks | LRU/LFU/SLRU/priority/TLRU over leaves |

SGLang now offers several eviction policies (`lru` default, `lfu`, `slru`, `priority`, `tlru`, `state_cost`, `joint_lru`) and documents that a policy only scores candidates; it cannot pin memory ([eviction policy docs](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy.md)). vLLM's prefix caching is one flag and block-hash based.

### 3.2 The rest of each engine

**vLLM strengths:** the largest model/hardware coverage, the reference implementations of many ideas, a V1 engine focused on latency, LoRA, structured outputs, many KV connectors (Mooncake, NIXL, LMCache), and a big ecosystem of papers and extensions.

**SGLang strengths:** the frontend language (`gen`, `select`, `fork`, constraints) for structured programs; RadixAttention and cache-aware scheduling; HiCache (GPU→CPU→disk KV hierarchy); PD disaggregation; DP attention and expert parallelism for MoE; the `sgl-router` for fleet-level routing. SGLang v1.0 consolidates these ([v1.0 announcement](https://lmsys.org/blog/2026-12-04-sglang-v1/)).

### 3.3 Performance claims, carefully

- vLLM's PagedAttention paper: **2–4× throughput** over previous systems at similar latency, with KV waste below 4% ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)).
- SGLang's paper: **up to 6.4× throughput** on its evaluated workloads, from RadixAttention plus the frontend's optimizations ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104), [LMSYS blog](https://lmsys.org/blog/2024-01-17-sglang/)).

These numbers were measured against different baselines on different hardware with different workloads. Do not compare them across papers. For a real choice, run both on your own traffic (vLLM's `vllm bench serve` is the standard harness).

**Practical rule:** if you rely on one of the two ecosystems' features (SGLang's frontend or HiCache, vLLM's connectors or model coverage), pick that one. Otherwise benchmark both for your model and GPU.

Sources: [SGLang docs](https://docs.sglang.ai/), [SGLang paper](https://arxiv.org/abs/2312.07104), [RadixAttention blog](https://lmsys.org/blog/2024-01-17-sglang/), [vLLM docs](https://docs.vllm.ai/en/latest/), [PagedAttention paper](https://arxiv.org/abs/2309.06180), [vLLM blog](https://blog.vllm.ai/2023/06/20/vllm.html).

---

## 4. TGI (Text Generation Inference)

**What it is:** Hugging Face's serving toolkit, written in Rust (router), Python (model server) and gRPC between them ([README](https://github.com/huggingface/text-generation-inference), [architecture doc](https://github.com/huggingface/text-generation-inference/blob/main/docs/source/architecture.md)).

**Architecture:**

- **Router / webserver (Rust):** receives HTTP requests, validates them, forms batches, decides when to start a prefill and when to pause decode, and sends gRPC calls to the shards. It also owns continuous batching, token streaming, and the API surface.
- **Launcher:** starts one or several model servers (one per shard) and the router with matching arguments.
- **Model server (Python + gRPC):** runs the forward pass on the model. When the model is sharded over GPUs, the shards synchronize with NCCL (tensor parallelism).
- The router and the model server can run on different machines.

**Why the split matters:** it keeps the hot forward path simple and puts all the messy request logic in one Rust service. It is the same separation that later engines made inside one process (vLLM's API server vs engine core, SGLang's frontend vs runtime).

**Features it popularized:** continuous batching, token streaming, tensor parallelism, quantization, grammar/guided generation, OpenTelemetry tracing and Prometheus metrics. Its router README explains prefill vs decode and why continuous batching is a latency/throughput trade-off ([router README](https://github.com/huggingface/text-generation-inference/blob/main/router/README.md)).

**Status:** TGI is in **maintenance mode**. The official docs say only minor bug fixes, documentation and light maintenance will be accepted, and point users to vLLM, SGLang, llama.cpp and MLX ([TGI docs](https://huggingface.co/docs/text-generation-inference/index)). For new deployments, do not start with TGI.

**Takeaway:** TGI is the historical bridge between "HF `transformers` in a Flask app" and modern engines. Read its architecture to understand the router/model-server split, not to choose a deployment.

Sources: [TGI docs](https://huggingface.co/docs/text-generation-inference/index), [TGI README](https://github.com/huggingface/text-generation-inference), [TGI architecture](https://github.com/huggingface/text-generation-inference/blob/main/docs/source/architecture.md), [router README](https://github.com/huggingface/text-generation-inference/blob/main/router/README.md), [TGI tensor parallelism](https://huggingface.co/docs/text-generation-inference/conceptual/tensor_parallelism).

---

## 5. Triton for complex fleets

**What it is:** NVIDIA **Triton Inference Server** is a general inference server, not an LLM engine. It hosts models from many frameworks behind one HTTP/gRPC API ([Triton docs](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html)).

**Core concepts:**

- **Model repository:** a directory per model, with `config.pbtxt` and numbered version folders (`1/`, `2/`). Triton discovers, loads and unloads models from it, including at runtime via the model-control API ([model repository docs](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_repository.html)).
- **Backends:** TensorRT, TensorRT-LLM, PyTorch, ONNX Runtime, OpenVINO, Python, vLLM, and more. The backend does the real work; Triton standardises the interface around it.
- **Batchers:** dynamic batching (merge requests that arrive together into one inference), sequence batching (stateful models, e.g. streaming ASR), and ensembles (a DAG of models, e.g. tokenizer → LLM → detokenizer) ([batcher docs](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html)).
- **Instances:** several copies of a model on the same GPU or across GPUs, with concurrent model execution.
- **Metrics and health:** Prometheus metrics, readiness/liveness, per-model statistics.

**Where it fits in an LLM fleet:** a Triton instance can serve an embedding model, a reranker, a classifier, an OCR model, and an LLM backend (vLLM or TensorRT-LLM) behind the same endpoint and the same model repository. Ensembles let you chain them without a custom service. That is the "complex fleet" use case: uniform ops, mixed frameworks, one deployment unit.

**What it does not do:** it does not implement PagedAttention or KV-cache scheduling; the LLM backend does. It also does not autoscale or route across replicas by itself; Kubernetes, Ray Serve, KServe or a gateway do that.

**Alternatives:** Ray Serve (Python-native composition), KServe (Kubernetes CRDs), llm-d (KV-aware routing for vLLM), sgl-router (SGLang), and the vLLM production stack. Triton's advantage is that it already speaks every framework and ships as a container with metrics and model management.

Sources: [Triton docs](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html), [model repository](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_repository.html), [batchers](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html), [vLLM backend](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/backend_guide/vllm.html), [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM).

---

## 6. llama.cpp CPU inference

**What it is:** a C/C++ implementation of LLM inference on top of **ggml**, a tensor library with no dependencies. It runs on CPU and on many GPU backends (CUDA, Metal, Vulkan, SYCL, HIP, CANN, and more) ([llama.cpp](https://github.com/ggml-org/llama.cpp), [build docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)).

**GGUF:** the model format. One file holds everything: key-value metadata (architecture, hyperparameters, tokenizer), tensor info, and tensor data, with alignment and endianness rules. It is designed for fast loading, `mmap`, extensibility and single-file distribution ([GGUF spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)).

**Quantization:** llama.cpp's `quantize` tool converts an F32/BF16 GGUF into a block-wise quantized GGUF, typically 2–8 bits. K-quants (e.g. `Q4_K_M`) keep some tensors at higher precision; an importance matrix (imatrix) reduces quality loss. The tool's own docs warn about accuracy loss and say it is measured with perplexity and KL divergence ([quantize README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)). Quantization is what makes a 7B model fit in 4 GB and run on a laptop.

**Why CPU inference is slow, and what to do:**

- Token generation (decode) is **memory-bandwidth bound**: every token reads all weights once. Fewer bytes per weight (quantization) directly means more tokens per second.
- Prompt processing (prefill) is **compute bound**: it is a big matrix-matrix product, so it benefits from many threads and BLAS.
- Use `-t N` equal to **physical** cores, not logical ones; oversubscribing threads hurts ([performance tips](https://github.com/ggml-org/llama.cpp/blob/master/docs/development/token_generation_performance_tips.md)).
- `-ngl N` offloads layers to a GPU if one is available.

**Multi-GPU:** `--split-mode` controls how the model is spread ([multi-gpu docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md)):

- `layer` (default) = pipeline parallelism: each GPU holds whole layers and passes activations.
- `row` = split tensors by rows; useful for MoE experts.
- `tensor` = tensor parallelism, **experimental**; it requires flash attention and a non-quantized KV cache.

**Server:** `llama-server` is OpenAI-compatible and includes continuous batching, parallel decoding, multimodal input, function calling, speculative decoding, embeddings and reranking ([server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)). It is a real server, just optimized for a different point on the hardware curve.

**When to use it:** no GPU, a laptop/phone/edge device, offline or privacy-critical deployment, or a quick local test. **When not to:** high-concurrency datacenter serving, where vLLM/SGLang/TensorRT-LLM are built for batching many requests on a GPU.

Sources: [llama.cpp](https://github.com/ggml-org/llama.cpp), [build](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md), [multi-GPU](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md), [performance tips](https://github.com/ggml-org/llama.cpp/blob/master/docs/development/token_generation_performance_tips.md), [quantize](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md), [server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md).

---

## 7. Tensor parallelism for serving

**Why:** a model may not fit on one GPU, and even when it does, one GPU may not have enough memory bandwidth to keep a large batch fed. Tensor parallelism (TP) splits **each layer** across GPUs so both memory and bandwidth scale.

**How (Megatron-LM scheme, [arXiv:1909.08053](https://arxiv.org/abs/1909.08053)):**

- **Column parallel:** split weight matrices along the output dimension. QKV projection and the MLP up-projection are column-parallel; each rank computes its slice and needs no communication.
- **Row parallel:** split along the input dimension. The attention output projection and the MLP down-projection are row-parallel; each rank produces a partial sum, and one **all-reduce** combines them.
- Result per transformer block: two all-reduces (one after attention, one after MLP), plus the layernorm replicas.
- Attention heads are split across ranks. **The number of attention heads must be divisible by the TP size**: a model with 32 heads cannot use TP=3 ([vLLM parallelism doc](https://github.com/vllm-project/vllm/blob/main/docs/serving/parallelism_scaling.md)).
- The **KV cache is sharded too**: each rank stores the KV for its own heads, which is why TP also increases the number of concurrent requests that fit.

**Communication matters:**

- Inside a node, NVLink/PCIe. NVLink makes the all-reduces cheap; on GPUs without NVLink, compare TP against pipeline parallelism (PP), which communicates far less ([vLLM doc](https://github.com/vllm-project/vllm/blob/main/docs/serving/parallelism_scaling.md)).
- Across nodes, InfiniBand with GPUDirect RDMA; a raw TCP socket is not efficient for cross-node TP. vLLM's guidance: set `--tensor-parallel-size` to the GPUs per node and `--pipeline-parallel-size` to the number of nodes (e.g. 8 and 2 for two 8-GPU nodes).

**The parallelism family:**

| Strategy | Splits | Communication | Use |
| - | - | - | - |
| TP | every layer's weights and KV heads | all-reduce per layer (heavy) | within a node, model too big or fast single request |
| PP | layers into stages | activations between stages (light) | across nodes, very deep models |
| DP | replicates the model | none (requests independent) | throughput when the model fits |
| EP | MoE experts | all-to-all (heavy) | sparse MoE models |

**In practice:**

- vLLM: `--tensor-parallel-size N`, `--pipeline-parallel-size M`, Ray for multi-node, `mp` for single node.
- TGI: TP shards synchronized via NCCL ([TGI TP doc](https://huggingface.co/docs/text-generation-inference/conceptual/tensor_parallelism)); only for officially supported models.
- llama.cpp: `--split-mode layer` (default pipeline) or the experimental `tensor` mode.
- SGLang: TP plus DP attention and EP for MoE.

**Rule of thumb:** TP inside a node (NVLink), PP or DP across nodes. Start with the smallest TP that fits the model and the target batch, then measure.

Sources: [Megatron-LM](https://arxiv.org/abs/1909.08053), [vLLM parallelism and scaling](https://github.com/vllm-project/vllm/blob/main/docs/serving/parallelism_scaling.md), [TGI tensor parallelism](https://huggingface.co/docs/text-generation-inference/conceptual/tensor_parallelism), [llama.cpp multi-GPU](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md), [SGLang docs](https://docs.sglang.ai/).

---

## Summary

- The landscape has three layers: engine, server/orchestrator, gateway. Pick each separately.
- All modern engines share continuous batching + paged/prefix KV + chunked prefill + speculative decoding; the differences are cache granularity, hardware coverage and ecosystem.
- vLLM = block-table paging; SGLang = radix-tree prefix sharing + structured frontend; TGI = the historical Rust router + Python shards, now maintenance mode; Triton = multi-framework fleet server; llama.cpp = CPU/edge GGUF engine; TensorRT-LLM = NVIDIA-tuned kernels.
- nano-vLLM is the best 1,200-line explanation of the engine loop.
- TP shards every layer and all-reduces; keep it inside a node and make sure the head count divides.

## Sources

- https://arxiv.org/abs/2309.06180 — PagedAttention
- https://arxiv.org/abs/2312.07104 — SGLang
- https://arxiv.org/abs/1909.08053 — Megatron-LM
- https://www.usenix.org/conference/osdi22/presentation/yu — Orca
- https://blog.vllm.ai/2023/06/20/vllm.html
- https://docs.vllm.ai/en/latest/
- https://github.com/vllm-project/vllm/blob/main/docs/serving/parallelism_scaling.md
- https://docs.sglang.ai/
- https://lmsys.org/blog/2024-01-17-sglang/
- https://lmsys.org/blog/2026-12-04-sglang-v1/
- https://docs.sglang.io/docs/advanced_features/radix_eviction_policy.md
- https://huggingface.co/docs/text-generation-inference/index
- https://github.com/huggingface/text-generation-inference
- https://github.com/huggingface/text-generation-inference/blob/main/docs/source/architecture.md
- https://github.com/huggingface/text-generation-inference/blob/main/router/README.md
- https://huggingface.co/docs/text-generation-inference/conceptual/tensor_parallelism
- https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html
- https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_repository.html
- https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html
- https://github.com/ggml-org/llama.cpp
- https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
- https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md
- https://github.com/ggml-org/llama.cpp/blob/master/docs/development/token_generation_performance_tips.md
- https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
- https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- https://github.com/NVIDIA/TensorRT-LLM
- https://github.com/GeeeekExplorer/nano-vllm
- https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/block_manager.py
- https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/scheduler.py
- https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/attention.py
