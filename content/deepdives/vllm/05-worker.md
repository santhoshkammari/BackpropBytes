# 05. Executor, workers and the GPU model runner

> Scope: `vllm/v1/executor/` (abstract.py, uniproc_executor.py, multiproc_executor.py, ray_executor_v2.py, ray_utils.py, cuda_checkpoint_executor.py), `vllm/v1/worker/worker_base.py`, `vllm/v1/worker/gpu_worker.py`, `vllm/v1/worker/gpu/` (model_runner.py, input_batch.py, block_table.py, states.py, buffer_utils.py, async_utils.py, attn_utils.py, cudagraph_utils.py, cudagraph_warmup.py, warmup.py, dp_utils.py, pp_utils.py, kv_connector.py, lora_utils.py, model_states/, mm/, pool/, metrics/), plus short notes on other `vllm/v1/worker/` files. Source: vLLM commit ee7be14.

## In one picture

```mermaid
flowchart TD
    accTitle: In one picture
    accDescr: Flowchart: EngineCore.step(); Executor.execute_model() / sample_tokens(); UniProcExecutor: direct call, same process; MultiprocExecutor: collective_rpc(); RayExecutorV2: same MQ, ...
    EC["EngineCore.step()"] --> EX["Executor.execute_model() / sample_tokens()"]
    EX --> UNI["UniProcExecutor: direct call, same process"]
    EX --> MP["MultiprocExecutor: collective_rpc()"]
    EX --> RAY["RayExecutorV2: same MQ, workers are Ray actors"]
    MP --> MQ["rpc_broadcast_mq: shared-memory MessageQueue"]
    MQ --> WP0["WorkerProc rank 0: worker_busy_loop()"]
    MQ --> WP1["WorkerProc rank N: worker_busy_loop()"]
    WP0 --> WW["WorkerWrapperBase"]
    WW --> W["gpu_worker.Worker"]
    UNI --> WW
    W --> MR["GPUModelRunner (gpu/model_runner.py)"]
    MR --> RS["RequestState + BlockTables: persistent GPU state"]
    MR --> IB["InputBatch: per-step inputs"]
    MR --> CG["ModelCudaGraphManager: FULL replay or PIECEWISE or eager"]
    MR --> SMP["Sampler / RejectionSampler"]
    MR --> AO["AsyncOutput: D2H copy on side stream"]
    AO --> RMQ["worker_response_mq"]
    RMQ --> EX
```

The engine core owns one **executor**. The executor owns one **worker** per GPU. Each worker owns one **model runner**. The model runner keeps request state on the GPU, builds the inputs for each step, runs the model, samples tokens, and copies the result back to the CPU without blocking. The only GPU model runner here is "Model Runner V2" (MRV2) in `vllm/v1/worker/gpu/`. The old `gpu_model_runner.py` is gone.

## What this part does

This part turns a scheduling decision into GPU work and back into token IDs.

- **Input.** A `SchedulerOutput` (from `vllm/v1/core/sched/output.py`). It says which requests run this step, how many tokens each one runs, which new KV blocks each request got, which requests are new, finished or preempted, and which draft tokens to verify. A second call later gives a `GrammarOutput` (a bitmask for structured output) or `None`.
- **Output.** A `ModelRunnerOutput` (from `vllm/v1/outputs.py`): per-request sampled token IDs, optional logprobs, prompt logprobs, KV-connector results, and stats. With async scheduling, the worker first returns an `AsyncModelRunnerOutput`. Its `get_output()` waits for the device-to-host copy and then builds the `ModelRunnerOutput`.
- **Startup duties.** Create the worker processes. Set the device. Start `torch.distributed` and the parallel groups. Load the weights. Measure how much memory is free for the KV cache. Allocate the KV cache. Compile, warm up and capture CUDA graphs.

Three words are used often below:

- **Rank.** One worker process. Usually one rank uses one GPU.
- **Persistent state.** Tensors that are allocated once at startup and that keep a row for each live request (for example the token history and the block table).
- **CUDA graph.** A recorded list of GPU kernels that can be replayed with one CPU call. Replay is fast because the CPU does not launch each kernel. Replay needs fixed tensor addresses and fixed shapes, so the inputs are padded to a captured size.

## File map

| Path | What it does |
|---|---|
| `vllm/v1/executor/abstract.py` | `Executor` base class. `get_class()` picks the backend. Most methods are thin `collective_rpc()` calls. |
| `vllm/v1/executor/uniproc_executor.py` | `UniProcExecutor`: one worker in the engine process. `ExecutorWithExternalLauncher`: one worker per torchrun process. |
| `vllm/v1/executor/multiproc_executor.py` | `MultiprocExecutor`, `WorkerProc`, `FutureWrapper`. Spawns one process per local GPU and talks to them through shared-memory message queues. |
| `vllm/v1/executor/ray_executor_v2.py` | `RayExecutorV2(MultiprocExecutor)` and `RayWorkerProc(WorkerProc)`. Same message-queue control plane; workers are Ray actors placed by a placement group. |
| `vllm/v1/executor/ray_utils.py` | Ray cluster start, placement-group bundle sorting, actor names. |
| `vllm/v1/executor/cuda_checkpoint_executor.py` | `CUDACheckpointExecutor(MultiprocExecutor)`: opt-in sleep mode that suspends whole worker processes with `CudaProcessCheckpoint`. Single node, TP only. |
| `vllm/distributed/device_communicators/shm_broadcast.py` | `MessageQueue` and `ShmRingBuffer` used by the executor (not in this scope, used heavily). |
| `vllm/v1/worker/worker_base.py` | `WorkerBase` (interface) and `WorkerWrapperBase` (lazy construction, extension classes, multimodal receiver cache). |
| `vllm/v1/worker/gpu_worker.py` | `Worker`: device and distributed init, model load, memory profiling, KV cache init, warmup and graph capture, `execute_model()`, sleep/wake, weight updates. |
| `vllm/v1/worker/utils.py` | `request_memory()`, `allocate_kv_cache()`, `AttentionGroup`, `KVBlockZeroer`, `build_slot_mappings_by_layer()`, `LoraState`. |
| `vllm/v1/worker/gpu/model_runner.py` | `GPUModelRunner`: the core. `execute_model()`, `sample_tokens()`, `pool()`, `initialize_kv_cache()`, `_dummy_run()`, `profile_run()`, `capture_model()`. |
| `vllm/v1/worker/gpu/states.py` | `RequestState`: persistent per-request tensors (token IDs, lengths, computed tokens, last sampled token, draft tokens). |
| `vllm/v1/worker/gpu/buffer_utils.py` | `UvaBuffer`, `UvaBufferPool`, `UvaBackedTensor`, `StagedWriteTensor`, `FusedStagedWriter`: race-free CPU-to-GPU state updates. |
| `vllm/v1/worker/gpu/input_batch.py` | `InputBuffers` (fixed-address input tensors), `InputBatch` (one step's inputs), and Triton kernels that build `input_ids`, `positions`, `seq_lens`, `logits_indices`, and that update state after sampling. |
| `vllm/v1/worker/gpu/block_table.py` | `BlockTables`: persistent block tables per KV-cache group, gather into forward tables, compute `slot_mapping`. |
| `vllm/v1/worker/gpu/attn_utils.py` | `init_attn_backend()`, `init_kv_cache()`, `bind_kv_caches()`, `build_attn_metadata()`. |
| `vllm/v1/worker/gpu/model_states/` | `ModelState` interface and kinds: `DefaultModelState`, `EncoderDecoderModelState`, `EncoderOnlyModelState`, `MambaHybridModelState`, plus helpers for prompt embeds, multimodal pruning and RecoverSSM. |
| `vllm/v1/worker/gpu/cudagraph_utils.py` | `BatchExecutionDescriptor`, `CudaGraphManager`, `ModelCudaGraphManager`, `profile_cudagraph_memory()`. |
| `vllm/v1/worker/gpu/cudagraph_warmup.py` | `descs_to_warm()`: warm one graph per "regime" instead of every size. |
| `vllm/v1/worker/gpu/warmup.py` | `warmup_kernels()` and `run_kv_cache_sizing_warmup()`: realistic prefill and decode steps for JIT kernels and for the extensible KV cache. |
| `vllm/v1/worker/gpu/dp_utils.py` | `dispatch_cg_and_sync_dp()`: pick a graph shape and agree on it across data-parallel ranks. |
| `vllm/v1/worker/gpu/pp_utils.py` | `PPHandler`: pipeline-parallel intermediate tensors and the sampled-token broadcast to earlier stages. |
| `vllm/v1/worker/gpu/kv_connector.py` | `KVConnector` (no-op) and `ActiveKVConnector`: hooks for KV transfer (disaggregated prefill, offload). |
| `vllm/v1/worker/gpu/lora_utils.py` | LoRA counts for CUDA-graph capture and dispatch. |
| `vllm/v1/worker/gpu/async_utils.py` | `AsyncOutput`, `AsyncPoolingOutput`, `new_d2h_stream()`, `StepTimingCollector`. |
| `vllm/v1/worker/gpu/mm/` | `EncoderCache`, `EncoderRunner` (vision encoder, its CUDA graphs), M-RoPE positions (`rope.py`), multimodal LoRA. |
| `vllm/v1/worker/gpu/pool/pooling_runner.py` | `PoolingRunner` for embedding and scoring models. |
| `vllm/v1/worker/gpu/metrics/logits.py` | `get_num_nans()` Triton kernel, used by the sampler when `VLLM_COMPUTE_NANS_IN_LOGITS` is on. |
| `vllm/v1/worker/gpu/sample/`, `spec_decode/` | Sampler and speculators. This section only shows where they are called. |
| `vllm/v1/worker/gpu/pcp_manager.py`, `cp_utils.py`, `ubatch_utils.py`, `eplb_utils.py`, `structured_outputs.py`, `shutdown.py` | Prefill context parallel, decode context parallel, dual-batch overlap, expert load balancing, grammar bitmask kernel, teardown. |
| `vllm/v1/worker/cpu_worker.py`, `vllm/v1/worker/cpu/` | `CPUWorker(Worker)` and `CPUModelRunner(GPUModelRunner)` or `StandaloneCPUModelRunner`. |
| `vllm/v1/worker/xpu_worker.py`, `xpu_model_runner.py` | `XPUWorker(Worker)`, `XPUModelRunner(GPUModelRunner)` for Intel GPUs. |
| `vllm/v1/worker/workspace.py` | `WorkspaceManager`: shared scratch memory per (ubatch, lane); locked after graph capture. |
| `vllm/v1/worker/ubatching.py` | `UBatchContext`: thread hand-off for dual-batch overlap (DBO). |
| `vllm/v1/worker/startup_plan.py` | Saves and reuses the profiled KV-cache size across restarts. |
| `vllm/v1/worker/extensible_kv_cache.py` | `ExtensibleKVCache`: reserve address space, commit blocks later, size the cache after warmup. |

## How it works, step by step

### 1. Picking the executor

`Executor.get_class()` in `vllm/v1/executor/abstract.py` reads `parallel_config.distributed_executor_backend`:

| Value | Class |
|---|---|
| `"uni"` | `UniProcExecutor` |
| `"mp"` | `MultiprocExecutor` |
| `"ray"` | `RayExecutorV2` |
| `"external_launcher"` | `ExecutorWithExternalLauncher` |
| a class or a qualified-name string | that class (must subclass `Executor`) |

The default comes from `ParallelConfig.__post_init__` in `vllm/config/parallel.py`. If the world size across DP is above 1, it picks `"mp"`, or `"ray"` when a Ray placement group is active. If the world size is 1, it picks `"uni"`. `CUDACheckpointExecutor` has no short name. You select it with its qualified name `vllm.v1.executor.cuda_checkpoint_executor.CUDACheckpointExecutor`.

The base class keeps almost no logic. Each public method is one `collective_rpc()` call with a method name, such as `determine_available_memory` or `execute_model`.

### 2. One process: `UniProcExecutor`

`UniProcExecutor._init_executor()` makes one `WorkerWrapperBase(rpc_rank=0)`. It then calls `init_worker()`, `init_device()` and `load_model()` on it directly. The init method is a file store (`get_file_store_init_method()`). `collective_rpc()` calls the method with `run_method()` in the same thread. If the result is an `AsyncModelRunnerOutput`, it wraps it in an `AsyncOutputFuture`. That future calls `get_output()` only when the engine asks for the result. So async scheduling also works in one process.

`ExecutorWithExternalLauncher` uses the same code with `env://` init. Each torchrun process runs a full engine with one worker. The KV memory is the minimum across ranks.

### 3. Many processes: `MultiprocExecutor`

`MultiprocExecutor._init_executor()` does these steps:

1. Check `world_size == tp_size * pp_size * pcp_size`.
2. On the leader node of each DP group (`node_rank_within_dp == 0`), create `rpc_broadcast_mq = MessageQueue(world_size, local_world_size, ...)`. This is the **broadcast queue**: one writer (the executor), many readers (the workers). It exports a `Handle` that the workers use to attach.
3. Start one process per local GPU with `WorkerProc.make_worker_process()`. Each process runs `WorkerProc.worker_main()`. Two pipes are made: a **ready pipe** (child to parent, "I am ready") and a **death pipe** (parent keeps the write end; if the parent dies, the child reads EOF and shuts down).
4. `WorkerProc.wait_for_ready()` waits on all ready pipes. Each worker sends `{"status": "READY", "handle": <response MQ handle>}`. The executor attaches to each worker's **response queue** (`worker_response_mq`, one writer, one reader).
5. A daemon thread `MultiprocWorkerMonitor` waits on the process sentinels. If any worker dies, it marks the executor failed, shuts down, and calls the failure callback from the engine.
6. `_get_output_rank()` returns `world_size - tp_size * pcp_size`. That is the first TP rank of the last PP stage. Only this rank sends the `ModelRunnerOutput` for `execute_model` and `sample_tokens`.

<figure class="dg">
<svg viewBox="0 0 480 398" role="img" aria-label="MultiprocExecutor with 4 ranks, TP 2 and PP 2. The executor writes each call into one broadcast queue that all 4 worker processes read. Each worker has its own response queue. Only rank 2, the first TP rank of the last PP stage, replies to execute_model and sample_tokens."><title>MultiprocExecutor with 4 ranks, TP 2 and PP 2. The executor writes each call into one broadcast queue that all 4 worker processes read. Each worker has its own response queue. Only rank 2, the first TP rank of the last PP stage, replies to execute_model and sample_tokens.</title><desc>One shared-memory queue carries each call to every worker; replies come back on one queue per worker, and step results come only from the output rank.</desc>
<defs><marker id="vl05a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl05b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="vl05c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">MultiprocExecutor, TP 2 × PP 2 (example)</text>
<rect class="bxa" x="140" y="42" width="200" height="34" rx="5"/><text class="s mono" x="240" y="64" text-anchor="middle">collective_rpc()</text>
<path class="la" d="M240,76 V98" marker-end="url(#vl05c)"/>
<rect class="bxa" x="60" y="100" width="360" height="34" rx="5"/><text class="s" x="240" y="122" text-anchor="middle">rpc_broadcast_mq: 1 writer, 4 readers</text>
<path class="ln" d="M67.5,134 V168" marker-end="url(#vl05a)"/><rect class="bx" x="20" y="170" width="95" height="50" rx="5"/><text x="67.5" y="190" text-anchor="middle">rank 0</text><text class="s m" x="67.5" y="210" text-anchor="middle">PP 0 TP 0</text><path class="ln" d="M67.5,220 V248" marker-end="url(#vl05a)"/><rect class="bx" x="20" y="250" width="95" height="28" rx="4"/><text class="s" x="67.5" y="269" text-anchor="middle">resp MQ</text><path class="ln dash" d="M67.5,278 V312" marker-end="url(#vl05a)"/><path class="ln" d="M182.5,134 V168" marker-end="url(#vl05a)"/><rect class="bx" x="135" y="170" width="95" height="50" rx="5"/><text x="182.5" y="190" text-anchor="middle">rank 1</text><text class="s m" x="182.5" y="210" text-anchor="middle">PP 0 TP 1</text><path class="ln" d="M182.5,220 V248" marker-end="url(#vl05a)"/><rect class="bx" x="135" y="250" width="95" height="28" rx="4"/><text class="s" x="182.5" y="269" text-anchor="middle">resp MQ</text><path class="ln dash" d="M182.5,278 V312" marker-end="url(#vl05a)"/><path class="ln" d="M297.5,134 V168" marker-end="url(#vl05a)"/><rect class="bxo" x="250" y="170" width="95" height="50" rx="5"/><text x="297.5" y="190" text-anchor="middle">rank 2</text><text class="s m" x="297.5" y="210" text-anchor="middle">PP 1 TP 0</text><path class="ln" d="M297.5,220 V248" marker-end="url(#vl05a)"/><rect class="bx" x="250" y="250" width="95" height="28" rx="4"/><text class="s" x="297.5" y="269" text-anchor="middle">resp MQ</text><path class="lo" d="M297.5,278 V312" marker-end="url(#vl05b)"/><path class="ln" d="M412.5,134 V168" marker-end="url(#vl05a)"/><rect class="bx" x="365" y="170" width="95" height="50" rx="5"/><text x="412.5" y="190" text-anchor="middle">rank 3</text><text class="s m" x="412.5" y="210" text-anchor="middle">PP 1 TP 1</text><path class="ln" d="M412.5,220 V248" marker-end="url(#vl05a)"/><rect class="bx" x="365" y="250" width="95" height="28" rx="4"/><text class="s" x="412.5" y="269" text-anchor="middle">resp MQ</text><path class="ln dash" d="M412.5,278 V312" marker-end="url(#vl05a)"/>
<rect class="bx" x="20" y="314" width="440" height="34" rx="5"/><text class="s" x="240" y="336" text-anchor="middle">executor: FutureWrapper.result(), in call order</text>
<text class="s ok" x="20" y="370">output rank = 4 − 2 × 1 = 2 (step replies)</text>
<text class="s m" x="20" y="386">dashed: other ranks reply only if output_rank is None</text>
</svg>
<figcaption>One shared-memory queue carries each call to every worker; replies come back on one queue per worker, and step results come only from the output rank.</figcaption>
</figure>

Inside the child, `WorkerProc.__init__()` calls `init_worker()`, `init_device()` and `load_model()`. With async scheduling it starts the thread `WorkerAsyncOutputCopy`. It attaches to the broadcast queue (`MessageQueue.create_from_handle()`) and creates its own response queue.

### 4. The RPC path and the shared-memory message queue

`collective_rpc()` sends one tuple through the broadcast queue:

```
(call_id, method_name_or_pickled_fn, args, kwargs, output_rank)
```

The method is usually a string such as `"execute_model"`. A Python callable is sent as `cloudpickle` bytes. `output_rank` is `None` when every rank must reply, or one rank number when only that rank replies.

`MessageQueue.enqueue()` pickles the object. Large CPU tensors (1 MiB or more) are sent as **out-of-band buffers**, so their bytes are not copied into the pickle stream. If the whole message fits in one ring chunk, it is written into the `ShmRingBuffer`. Otherwise the chunk only carries an "overflow" flag, and the bytes go over a ZeroMQ socket. The default chunk size comes from `VLLM_MQ_MAX_CHUNK_BYTES_MB`.

The ring buffer needs no lock. Each chunk has a "written" flag and one "read" flag per reader. The writer reuses a chunk only after all readers read it.

Each worker runs `WorkerProc.worker_busy_loop()`:

```mermaid
flowchart LR
    accTitle: 4. The RPC path and the shared-memory message queue
    accDescr: Flowchart: Executor.collective_rpc(); rpc_broadcast_mq.enqueue(call_id, method, args, kwargs, output_rank); each WorkerProc: rpc_mq.dequeue(); _execute_worker_rpc(): ...
    A["Executor.collective_rpc()"] --> B["rpc_broadcast_mq.enqueue(call_id, method, args, kwargs, output_rank)"]
    B --> C["each WorkerProc: rpc_mq.dequeue()"]
    C --> D["_execute_worker_rpc(): getattr(worker, method)"]
    D --> E["func(*args, **kwargs)"]
    E --> F{"output_rank is None or self.rank == output_rank?"}
    F -->|"no"| C
    F -->|"yes"| G["handle_output()"]
    G --> H{"async scheduling?"}
    H -->|"yes"| I["async_output_queue.put(); copy thread calls get_output()"]
    H -->|"no"| J["enqueue_output() now"]
    I --> K["worker_response_mq.enqueue(call_id, status, result)"]
    J --> K
    K --> L["FutureWrapper.result(): dequeue, skip old call_id"]
```

Between RPCs, the loop also polls finished KV transfers (`next_kv_transfer_poll_time()`, `poll_kv_transfers()`) and feeds a watchdog. An exception inside the RPC becomes a `FAILURE` response with the error text. The executor then raises `RuntimeError("Worker failed with error ...")`, unless fault tolerance is on.

On the executor side, `collective_rpc()` builds a `FutureWrapper`. All futures sit in one `futures_queue` deque in call order. `FutureWrapper.result()` drains older futures first, so replies are read in order. Replies whose `call_id` is lower than the expected one are skipped. With `non_block=True` the engine gets the future at once and can schedule the next step before the GPU finishes.

The KV-connector aggregators (`kv_output_aggregator`, `ec_output_aggregator`) need replies from every rank. When they are set, every rank replies and the aggregator merges the connector outputs into the output-rank reply.

### 5. Ray and CUDA-checkpoint variants

`RayExecutorV2` inherits from `MultiprocExecutor`. It keeps the same `MessageQueue` control plane. Only process creation differs. Workers are `RayWorkerProc` actors on placement-group bundles. The actor is first created with no device. The executor then finds each actor's GPU and calls `initialize_worker()` with the right `local_rank` (not confirmed step by step). The monitor thread watches each actor's `run()` object ref.

`CUDACheckpointExecutor` also inherits from `MultiprocExecutor`. On `sleep()` it calls the normal `sleep()` RPC and then suspends the worker processes with `CudaProcessCheckpoint.suspend(pids)`. `wake_up()` resumes them. It needs Linux, CUDA, the `cumem` sleep backend, one node and pure TP.

### 6. The worker wrapper and the worker class

`WorkerWrapperBase` (`vllm/v1/worker/worker_base.py`) builds the real worker lazily. `init_worker(all_kwargs)` does this:

- Loads general plugins and lets the platform register Triton kernel overrides.
- Resolves `parallel_config.worker_cls`. On CUDA, `"auto"` becomes `"vllm.v1.worker.gpu_worker.Worker"` (`vllm/platforms/cuda.py`).
- If `worker_extension_cls` is set, it adds that class to the worker's base classes at run time. This is how user code adds new RPC methods.
- Creates the multimodal receiver cache. Later, `WorkerWrapperBase.execute_model()` uses it to fill in cached multimodal features before it calls the worker.
- Builds the worker inside `set_current_vllm_config()`.

`__getattr__` forwards any other attribute to the worker. So `collective_rpc("determine_available_memory")` reaches `Worker.determine_available_memory()`.

### 7. Worker init: device, distributed, model

`Worker.init_device()` in `vllm/v1/worker/gpu_worker.py`:

1. Sets `self.device = cuda:<i>` from `local_rank`.
2. Calls `init_worker_distributed_environment()`. This starts the NCCL world group and the TP, PP, PCP and DCP groups (`ensure_model_parallel_initialized()`).
3. Sets the seed and runs a tiny matmul, so cuBLAS handles exist before the memory snapshot. Freezes the GC heap and empties the CUDA cache.
4. Takes `self.init_snapshot = MemorySnapshot(device)`. This is the baseline for memory profiling.
5. Computes `self.requested_memory = request_memory(...)`, that is `total_memory * gpu_memory_utilization`. It fails if free memory is lower.
6. Creates the workspace manager and `GPUModelRunner(vllm_config, device)`.

`Worker.load_model()` calls `GPUModelRunner.load_model()` inside a memory pool tagged `"weights"`, so sleep mode can free the weights later. The runner loads the weights with `get_model_loader(load_config).load_model(...)` and records `model_memory_usage`. Then `_init_runtime_state()` makes the `ModelState` (`init_model_state()`), the `Sampler`, the `RejectionSampler` for spec decode, the `StructuredOutputsWorker`, and the `PoolingRunner` for pooling models.

### 8. Memory profiling and KV cache size

The engine core (`EngineCore._initialize_kv_caches()` in `vllm/v1/engine/core.py`) drives this phase. It calls, in order: `get_kv_cache_layer_configs()`, `determine_available_memory()`, the KV planner (`plan_kv_cache()`, another section), `initialize_from_config(worker_configs)`, then `compile_or_warm_up_model()`.

`Worker.determine_available_memory()` works like this:

1. `maybe_apply_startup_plan()` may reuse a saved result (`vllm/v1/worker/startup_plan.py`).
2. If `cache_config.kv_cache_memory_bytes` is set, it still runs `profile_run()` (to compile) and then returns that fixed number.
3. Otherwise it runs `GPUModelRunner.profile_run()` inside `memory_profiling(init_snapshot, weights_memory)` from `vllm/utils/mem_utils.py`.
4. `profile_run()` profiles the multimodal encoder cache (if any). It then calls `_dummy_run(max_num_tokens, skip_attn=True, is_profile=True)`. That is one forward with the largest token budget, run in eager mode. On the last PP rank it then runs `_dummy_sampler_run()` twice: once with default params and once with "warmup" params that force the FP32 logits path. This captures the peak memory of logits and sampling.
5. `memory_profiling()` computes `total_consumed` (free memory before the engine minus free memory after) and `transient_peak_headroom` (torch peak minus torch allocated). `non_kv_cache_memory = total_consumed + transient_peak_headroom`.
6. If `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` is on (default), `profile_cudagraph_memory()` does a throwaway capture of a sample of graphs and extrapolates their memory (not confirmed in detail).
7. Result: `available_kv_cache_memory_bytes = requested_memory - non_kv_cache_memory - cudagraph_memory_estimate`.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="GPU memory budget. requested_memory is total memory times gpu_memory_utilization. It splits into non-KV memory for weights and the profile peak, the CUDA graph estimate, and the rest, which is available for the KV cache."><title>GPU memory budget. requested_memory is total memory times gpu_memory_utilization. It splits into non-KV memory for weights and the profile peak, the CUDA graph estimate, and the rest, which is available for the KV cache.</title><desc>Profiling measures everything that is not KV cache; what is left of the requested memory becomes KV blocks.</desc>
<text class="h" x="20" y="24">KV cache budget from profiling</text>
<text class="s mono" x="20" y="46">requested = total × gpu_memory_utilization</text>
<rect class="bxa" x="20" y="54" width="390" height="30"/><text class="s" x="215" y="74" text-anchor="middle">requested_memory</text>
<rect class="bx dash" x="410" y="54" width="50" height="30"/><text class="s m" x="435" y="74" text-anchor="middle">rest</text>
<path class="ln dash" d="M20,84 L20,118 M410,84 L460,118"/>
<rect class="bxw" x="20" y="120" width="110" height="36"/><text class="s" x="75" y="143" text-anchor="middle">weights</text>
<rect class="bxw" x="130" y="120" width="100" height="36"/><text class="s" x="180" y="143" text-anchor="middle">profile peak</text>
<rect class="bxw" x="230" y="120" width="60" height="36"/><text class="s" x="260" y="143" text-anchor="middle">graphs</text>
<rect class="bxo" x="290" y="120" width="170" height="36"/><text class="s" x="375" y="143" text-anchor="middle">KV cache</text>
<path class="ln" d="M20,164 v6 H228 v-6 M232,164 v6 H288 v-6 M292,164 v6 H460 v-6"/>
<text class="s mono" x="124" y="186" text-anchor="middle">non_kv_cache_memory</text>
<text class="s" x="260" y="186" text-anchor="middle">CG est.</text>
<text class="s ok" x="376" y="186" text-anchor="middle">available for KV</text>
<text class="s" x="20" y="216">non_kv = total_consumed + transient_peak_headroom</text>
<text class="s ok" x="20" y="236">KV = requested − non_kv − cudagraph_estimate</text>
<text class="s m" x="20" y="258">peak: one profile_run() at max_num_tokens, eager</text>
</svg>
<figcaption>Profiling measures everything that is not KV cache; what is left of the requested memory becomes KV blocks.</figcaption>
</figure>

The engine converts bytes into a number of blocks per worker and sends a `KVCacheConfig` back. `Worker.initialize_from_config()` then:

- Stores `num_gpu_blocks`, layout and hash block size in the cache config.
- Creates the KV transfer connector (`ensure_kv_transfer_initialized()`), because the connector needs the final config.
- Calls `GPUModelRunner.initialize_kv_cache()` inside the `"kv_cache"` memory pool.

`GPUModelRunner.initialize_kv_cache()` builds everything that depends on the KV layout:

1. `init_attn_backend()` (`gpu/attn_utils.py`): groups layers by (backend, KV spec, number of Q heads) into `AttentionGroup` objects, picks a kernel block size per KV-cache group, creates the metadata builders, and reports CUDA-graph support.
2. `BlockTables(...)`: one persistent `[max_num_reqs, max_blocks]` table per KV-cache group.
3. `resolve_cudagraph_mode_and_sizes()` on the compilation config, then `ModelCudaGraphManager(...)`.
4. The speculator gets its attention setup and its own graph manager.
5. `init_kv_cache()`: `allocate_kv_cache()` (`vllm/v1/worker/utils.py`) allocates the backing memory and makes per-layer views, then `bind_kv_caches()` attaches each view to its attention layer in `static_forward_context`.
6. `model_state.initialize_kv_cache()` and `get_kv_connector(...)`.

With `enable_extensible_kv_cache`, `ExtensibleKVCache` reserves virtual address space for all blocks but commits only a few. The real size is measured after warmup (`measure_kv_cache_blocks()`) and set with `extend_kv_cache()`. Captured graphs stay valid because block offsets do not move.

### 9. Warmup and CUDA graph capture

`Worker.compile_or_warm_up_model()` (via `_compile_or_warm_up_model()`):

1. With `VLLM_COMPILE` mode, it runs `_dummy_run(size)` for each compile size that is not a graph size. This triggers `torch.compile`.
2. `warmup_kernels()` (`gpu/warmup.py`) runs realistic prefill and decode steps through `Worker.execute_model()` and `sample_tokens()`, so PP ranks stay in step.
3. `GPUModelRunner.capture_model()` captures graphs, unless `enforce_eager` is set. Then `lock_workspace()` stops any scratch buffer from moving under a graph.
4. It freezes the GC heap and turns on the GPU sync check (`VLLM_GPU_SYNC_CHECK`).

`CudaGraphManager.capture()` (`gpu/cudagraph_utils.py`) captures `PIECEWISE` descriptors first and `FULL` second. Dummy inputs and attention metadata are prepared outside the graph. `descs_to_warm()` (`gpu/cudagraph_warmup.py`) picks which descriptors run eagerly first. With `VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME`, only one per "regime" warms up. A FULL graph writes its output into persistent buffers (`ModelCudaGraphManager.hidden_states`).

### 10. The per-step call from the engine

`EngineCore.step()` does:

```
scheduler_output = scheduler.schedule()
future = executor.execute_model(scheduler_output, non_block=True)
grammar_output = scheduler.get_grammar_bitmask(scheduler_output)
model_output = wait(future)               # usually None
if model_output is None:
    model_output = executor.sample_tokens(grammar_output)
scheduler.update_from_output(scheduler_output, model_output)
```

So one step is **two RPCs**. `execute_model` runs the forward pass and keeps the hidden states in `GPUModelRunner.execute_model_state`. It returns `None` on the last PP rank. The grammar bitmask is computed on the CPU while the GPU runs the forward. `sample_tokens` then computes logits, applies the bitmask, samples, and returns the output.

<figure class="dg">
<svg viewBox="0 0 480 356" role="img" aria-label="Time goes down. The engine schedules, sends RPC 1 execute_model, and builds the grammar bitmask on the CPU while the GPU runs the forward pass. RPC 1 returns None. RPC 2 sample_tokens computes logits, masks and samples, and its ModelRunnerOutput goes to update_from_output."><title>Time goes down. The engine schedules, sends RPC 1 execute_model, and builds the grammar bitmask on the CPU while the GPU runs the forward pass. RPC 1 returns None. RPC 2 sample_tokens computes logits, masks and samples, and its ModelRunnerOutput goes to update_from_output.</title><desc>The forward pass and the CPU grammar work overlap; sampling waits for the bitmask in the second call.</desc>
<defs><marker id="vl05d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl05e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="vl05f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One engine step = two RPCs</text>
<text class="s m" x="110" y="48" text-anchor="middle">EngineCore (CPU)</text>
<text class="s m" x="370" y="48" text-anchor="middle">worker (GPU)</text>
<rect class="bx" x="20" y="60" width="180" height="30" rx="5"/><text class="s mono" x="110" y="80" text-anchor="middle">schedule()</text>
<path class="la" d="M200,84 L276,110" marker-end="url(#vl05e)"/><text class="s ac" x="236" y="86" text-anchor="middle">RPC 1</text>
<rect class="bxa" x="280" y="104" width="180" height="80" rx="5"/>
<text class="s mono" x="370" y="128" text-anchor="middle">execute_model()</text>
<text class="s" x="370" y="148" text-anchor="middle">forward pass</text>
<text class="s m" x="370" y="168" text-anchor="middle">keeps hidden states</text>
<rect class="bx" x="20" y="116" width="180" height="36" rx="5"/><text class="s mono" x="110" y="139" text-anchor="middle">get_grammar_bitmask()</text>
<text class="s m" x="110" y="172" text-anchor="middle">while GPU runs</text>
<path class="ln dash" d="M278,178 L202,190" marker-end="url(#vl05d)"/><text class="s m" x="240" y="176" text-anchor="middle">None</text>
<path class="la" d="M200,208 L276,222" marker-end="url(#vl05e)"/><text class="s ac" x="238" y="208" text-anchor="middle">RPC 2</text>
<rect class="bxa" x="280" y="216" width="180" height="56" rx="5"/>
<text class="s mono" x="370" y="238" text-anchor="middle">sample_tokens()</text>
<text class="s" x="370" y="258" text-anchor="middle">logits, mask, sample</text>
<path class="lo" d="M278,268 L202,284" marker-end="url(#vl05f)"/>
<rect class="bxo" x="20" y="280" width="180" height="40" rx="5"/><text class="s mono" x="110" y="304" text-anchor="middle">update_from_output()</text>
<text class="s m" x="20" y="344">ModelRunnerOutput comes back from RPC 2.</text>
</svg>
<figcaption>The forward pass and the CPU grammar work overlap; sampling waits for the bitmask in the second call.</figcaption>
</figure>

`Worker.execute_model()` adds pipeline-parallel glue. A non-first PP rank first receives `IntermediateTensors` with `self._pp_transport.recv()`. After the runner returns, a non-last rank sends its `IntermediateTensors` with `self._pp_transport.send()`. For pooling models the worker calls `model_runner.pool()` instead of `sample_tokens()`.

### 11. `GPUModelRunner.execute_model()` in detail

This is the core loop. The real code is in `vllm/v1/worker/gpu/model_runner.py`, from line 1943.

```mermaid
flowchart TD
    accTitle: 11. GPUModelRunner.executemodel() in detail
    accDescr: Flowchart: execute_model(scheduler_output); kv_connector.handle_preemptions(); update_pp_decode_requests(); finish_requests(): free rows of finished and preempted requests; ...
    S["execute_model(scheduler_output)"] --> A["kv_connector.handle_preemptions()"]
    A --> B["update_pp_decode_requests()"]
    B --> C["finish_requests(): free rows of finished and preempted requests"]
    C --> D["add_requests(): new rows, stage token ids, block ids, sampling params"]
    D --> E["update_requests(): new block ids, CPU num_computed_tokens, zero and copy blocks"]
    E --> F["block_tables.apply_staged_writes()"]
    F --> G{"total_num_scheduled_tokens == 0?"}
    G -->|"yes"| Z["return kv_connector.no_forward()"]
    G -->|"no"| H["gather_batch_req_state(): sort requests, idx_mapping"]
    H --> I["dispatch_cg_and_sync_dp(): BatchExecutionDescriptor"]
    I --> J["prepare_inputs(): query_start_loc, input_ids, positions, seq_lens, logits_indices"]
    J --> K["prepare_attn(): gather block tables, compute slot mappings"]
    K --> L["model_state.prepare_attn(): build_attn_metadata()"]
    L --> M["inputs_embeds for multimodal, intermediate tensors for PP"]
    M --> N{"cg_mode"}
    N -->|"FULL"| O["cudagraph_manager.run_fullgraph(desc)"]
    N -->|"PIECEWISE"| P["run_pw_graph(model, inputs) in forward context"]
    N -->|"NONE"| Q["model(**inputs) in forward context"]
    O --> R["save ExecuteModelState; return None or IntermediateTensors"]
    P --> R
    Q --> R
```

#### 11.1 Apply the scheduler diff to persistent state

MRV2 keeps a **persistent batch**: each live request owns one row (a **slot**, `req_index`) in many fixed-size tensors, from arrival until it finishes or is preempted. The row never moves. Per-step inputs are gathered from these rows. The design doc `docs/design/model_runner_v2.md` describes this, and the code matches it.

- `finish_requests()` frees the slots of finished and preempted requests, in sorted order so every TP rank does the same. A preempted request comes back later as a new request.
- `add_requests()` handles each `NewRequestData`. `RequestState.add_request()` takes a free slot and stages the prefill token IDs, `total_len` and `num_computed_tokens`. The block tables, model state, LoRA state and sampler (temperature, top-k, seed, penalties) then register the request.
- `update_requests()` handles `scheduled_cached_reqs`. It appends new block IDs to the block table. It writes the scheduler's `num_computed_tokens` only into the **CPU mirror** `num_computed_tokens_np`. The GPU copy is not overwritten here. The GPU copy is advanced by the `post_update` kernel after sampling (see 11.6). It also zeroes freshly allocated blocks (`KVBlockZeroer`) and applies copy-on-write block copies.
- `block_tables.apply_staged_writes()` pushes all block-ID diffs to the GPU with one kernel.

#### 11.2 Race-free state updates: `StagedWriteTensor`

`StagedWriteTensor` (`gpu/buffer_utils.py`) keeps the main tensor on the GPU. `stage_write(row, start, values)` only appends to CPU lists. `apply_write()` packs all staged rows into a few flat arrays, copies them through a pinned buffer that the GPU reads by **UVA** (unified virtual addressing: the GPU reads pinned host memory directly), and launches `_apply_write_kernel` once. No CPU-GPU sync is needed.

The design doc shows the race fix as "copy to a temporary pinned tensor each step". The code does the same thing with a **pool**: `UvaBufferPool` keeps `max_concurrency` pinned buffers and uses them round-robin. `set_default_max_concurrency(vllm_config.max_concurrent_batches)` sizes the pool. So the CPU never writes a pinned buffer that an earlier in-flight step still reads. Small arrays such as `prompt_len` use `UvaBackedTensor`: the CPU NumPy array is the source of truth, and `copy_to_uva()` copies it into the next pool slot.

`RequestState.all_token_ids` can be several GB, so by default it lives in pinned host memory and the GPU reads it by UVA.

#### 11.3 Order the batch and pick the graph shape

`gather_batch_req_state()` sorts the request IDs with `sort_batch_req_ids()`: requests with drafts first, then decode-length requests, then the rest by length. Attention backends that split decodes and prefills rely on this order. It builds `idx_mapping_np` (batch position to slot), `is_prefilling_np`, and `decode_graph_eligible`. It also returns the uniform per-request token count when every request runs the same number of tokens (a **uniform decode**).

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="Persistent RequestState rows: slot 0 C, slot 1 A, slot 2 free, slot 3 B, slot 4 free, slot 5 D. This step's sorted batch is B, A, D, C, so idx_mapping is 3, 1, 5, 0."><title>Persistent RequestState rows: slot 0 C, slot 1 A, slot 2 free, slot 3 B, slot 4 free, slot 5 D. This step's sorted batch is B, A, D, C, so idx_mapping is 3, 1, 5, 0.</title><desc>Each live request keeps one fixed row; every step sorts the scheduled requests and maps batch positions to rows with idx_mapping.</desc>
<defs><marker id="vl05g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Persistent rows, per-step batch</text>
<text class="s m" x="20" y="46">RequestState rows (slots)</text>
<text class="s m" x="310" y="46">batch, sorted</text>
<text class="s m" x="24" y="74">0</text><rect class="bx" x="40" y="56" width="200" height="26"/><text class="s" x="50" y="74">C: prefill</text><text class="s m" x="24" y="104">1</text><rect class="bx" x="40" y="86" width="200" height="26"/><text class="s" x="50" y="104">A: decode</text><text class="s m" x="24" y="134">2</text><rect class="bx dash" x="40" y="116" width="200" height="26"/><text class="s m" x="50" y="134">free</text><text class="s m" x="24" y="164">3</text><rect class="bx" x="40" y="146" width="200" height="26"/><text class="s" x="50" y="164">B: decode + drafts</text><text class="s m" x="24" y="194">4</text><rect class="bx dash" x="40" y="176" width="200" height="26"/><text class="s m" x="50" y="194">free</text><text class="s m" x="24" y="224">5</text><rect class="bx" x="40" y="206" width="200" height="26"/><text class="s" x="50" y="224">D: decode</text><rect class="bxa" x="310" y="56" width="150" height="26"/><text class="s" x="320" y="74">0: B (drafts)</text><path class="la" d="M308,69 L244,159" marker-end="url(#vl05g)"/><rect class="bxa" x="310" y="86" width="150" height="26"/><text class="s" x="320" y="104">1: A</text><path class="la" d="M308,99 L244,99" marker-end="url(#vl05g)"/><rect class="bxa" x="310" y="116" width="150" height="26"/><text class="s" x="320" y="134">2: D</text><path class="la" d="M308,129 L244,219" marker-end="url(#vl05g)"/><rect class="bxa" x="310" y="146" width="150" height="26"/><text class="s" x="320" y="164">3: C (prefill)</text><path class="la" d="M308,159 L244,69" marker-end="url(#vl05g)"/>
<text class="s mono ac" x="20" y="256">idx_mapping = [3, 1, 5, 0]</text>
<text class="s m" x="20" y="278">batch position → slot. Rows never move.</text>
</svg>
<figcaption>Each live request keeps one fixed row; every step sorts the scheduled requests and maps batch positions to rows with idx_mapping.</figcaption>
</figure>

`dispatch_cg_and_sync_dp()` (`gpu/dp_utils.py`) calls `CudaGraphManager.dispatch()`. Dispatch returns a `BatchExecutionDescriptor` with `cg_mode` (`FULL`, `PIECEWISE` or `NONE`), the padded `num_tokens`, and the padded `num_reqs`. A uniform decode first tries the decode graphs keyed by its query length. Other batches take the smallest compatible token-keyed graph. If nothing fits, the descriptor is eager (`NONE`) with no padding. With data parallel (`dp_size > 1`), the ranks run a collective so all ranks agree on the same padded size and mode.

#### 11.4 Build the input tensors on the GPU

`prepare_inputs()` builds an `InputBatch`. All big work happens in Triton kernels in `gpu/input_batch.py`:

1. `idx_mapping` is copied to the GPU with `async_tensor_h2d()` (pinned, non-blocking).
2. Logit counts. Without drafts, each request has one logit row, so `cu_num_logits = arange(num_reqs + 1)`. With drafts, a request has `num_draft + 1` logit rows, and `expand_idx_mapping()` builds a per-logit slot index.
3. `query_start_loc` is a cumulative sum of scheduled tokens (CPU NumPy), padded with the last value up to `max_num_reqs + 1`, and copied into the fixed buffer `input_buffers.query_start_loc`.
4. `prepare_prefill_inputs()`: one program per request. For a prefilling request, it copies `all_token_ids[slot, num_computed : num_computed + query_len]` into `input_ids`.
5. `prepare_pos_seq_lens()`: `positions = num_computed_tokens + arange(query_len)` and `seq_lens = num_computed_tokens + query_len`.
6. `combine_sampled_and_draft_tokens()`: for decoding requests, it writes `last_sampled_tokens[slot]` into the first logit position and the draft tokens after it. It also writes `logits_indices`, the token positions whose hidden states become logits (`query_end - num_logits ... query_end`).

Step 6 is the key to async scheduling. The token sampled in step N is read from `last_sampled_tokens` on the GPU in step N+1. The CPU never needs that token to build the next input. So the scheduler can plan step N+1 before step N has finished.

<figure class="dg">
<svg viewBox="0 0 480 344" role="img" aria-label="Worked example with two decodes and one 4-token prompt. input_ids is L1, L2, p0 to p3. positions is 9, 5, 0, 1, 2, 3. query_start_loc is 0, 1, 2, 6. seq_lens is 10, 6, 4. logits_indices is 0, 1, 5."><title>Worked example with two decodes and one 4-token prompt. input_ids is L1, L2, p0 to p3. positions is 9, 5, 0, 1, 2, 3. query_start_loc is 0, 1, 2, 6. seq_lens is 10, 6, 4. logits_indices is 0, 1, 5.</title><desc>Six tokens are flattened into one batch; decode inputs come from last_sampled_tokens on the GPU, so the CPU never needs the last token.</desc>
<text class="h" x="20" y="24">Inputs for one step (3 requests)</text>
<text class="s m" x="20" y="44">D1: decode, computed 9. D2: decode, computed 5.</text>
<text class="s m" x="20" y="62">P: new prompt, computed 0, 4 tokens.</text>
<text class="s" x="185" y="96" text-anchor="middle">D1</text><text class="s" x="235" y="96" text-anchor="middle">D2</text><text class="s" x="360" y="96" text-anchor="middle">P</text><path class="ln" d="M162,100 H208 M212,100 H258 M262,100 H458"/><text class="s mono" x="20" y="123">input_ids</text><rect class="bxa" x="160" y="104" width="50" height="28"/><text class="s" x="185" y="123" text-anchor="middle">L1</text><rect class="bxa" x="210" y="104" width="50" height="28"/><text class="s" x="235" y="123" text-anchor="middle">L2</text><rect class="bx" x="260" y="104" width="50" height="28"/><text class="s" x="285" y="123" text-anchor="middle">p0</text><rect class="bx" x="310" y="104" width="50" height="28"/><text class="s" x="335" y="123" text-anchor="middle">p1</text><rect class="bx" x="360" y="104" width="50" height="28"/><text class="s" x="385" y="123" text-anchor="middle">p2</text><rect class="bx" x="410" y="104" width="50" height="28"/><text class="s" x="435" y="123" text-anchor="middle">p3</text><text class="s mono" x="20" y="157">positions</text><rect class="bx" x="160" y="138" width="50" height="28"/><text class="s" x="185" y="157" text-anchor="middle">9</text><rect class="bx" x="210" y="138" width="50" height="28"/><text class="s" x="235" y="157" text-anchor="middle">5</text><rect class="bx" x="260" y="138" width="50" height="28"/><text class="s" x="285" y="157" text-anchor="middle">0</text><rect class="bx" x="310" y="138" width="50" height="28"/><text class="s" x="335" y="157" text-anchor="middle">1</text><rect class="bx" x="360" y="138" width="50" height="28"/><text class="s" x="385" y="157" text-anchor="middle">2</text><rect class="bx" x="410" y="138" width="50" height="28"/><text class="s" x="435" y="157" text-anchor="middle">3</text><text class="s mono" x="20" y="196">query_start_loc</text><path class="la" d="M160,172 V182"/><text class="s ac" x="160" y="196" text-anchor="middle">0</text><path class="la" d="M210,172 V182"/><text class="s ac" x="210" y="196" text-anchor="middle">1</text><path class="la" d="M260,172 V182"/><text class="s ac" x="260" y="196" text-anchor="middle">2</text><path class="la" d="M460,172 V182"/><text class="s ac" x="460" y="196" text-anchor="middle">6</text><text class="s mono" x="20" y="225">seq_lens</text><rect class="bx" x="160" y="206" width="50" height="28"/><text class="s" x="185" y="225" text-anchor="middle">10</text><rect class="bx" x="210" y="206" width="50" height="28"/><text class="s" x="235" y="225" text-anchor="middle">6</text><rect class="bx" x="260" y="206" width="200" height="28"/><text class="s" x="360" y="225" text-anchor="middle">4</text><text class="s mono" x="20" y="259">logits_indices</text><rect class="bxo" x="160" y="240" width="50" height="28"/><text class="s" x="185" y="259" text-anchor="middle">0</text><rect class="bxo" x="210" y="240" width="50" height="28"/><text class="s" x="235" y="259" text-anchor="middle">1</text><rect class="bxo" x="410" y="240" width="50" height="28"/><text class="s" x="435" y="259" text-anchor="middle">5</text>
<text class="s" x="20" y="294">L1, L2 = last_sampled_tokens[slot], on GPU</text>
<text class="s m" x="20" y="314">positions = computed + arange(query_len)</text>
<text class="s m" x="20" y="334">seq_lens = computed + query_len</text>
</svg>
<figcaption>Six tokens are flattened into one batch; decode inputs come from last_sampled_tokens on the GPU, so the CPU never needs the last token.</figcaption>
</figure>

`InputBatch` then holds views into the fixed `InputBuffers`: `input_ids[:num_tokens_after_padding]` and `positions[:num_tokens_after_padding]`. Because the buffers never move, a FULL graph captured on them sees the new values.

#### 11.5 Block tables, slot mapping, attention metadata

`prepare_attn()` in the runner:

- `BlockTables.gather_block_tables(...)`. A Triton kernel copies each batch row's block IDs from the persistent table into a fixed **input block table**. For sliding-window groups, blocks below the window become the null block.
- `BlockTables.compute_slot_mappings(idx_mapping, query_start_loc, positions, num_tokens_padded)`. For each token: `block = block_table[slot, pos // block_size]` and `slot_id = block * block_size + pos % block_size`. This is the place in the KV cache where the token's K and V are written. The last program fills the rest with `PAD_SLOT_ID` (-1), so padded tokens write nothing.

Then `model_state.prepare_attn(...)` (for example `DefaultModelState.prepare_attn()` in `gpu/model_states/default.py`) calls `build_attn_metadata()` (`gpu/attn_utils.py`). It makes one `CommonAttentionMetadata` per KV-cache group (`query_start_loc`, `seq_lens`, `block_table_tensor`, `slot_mapping`, `max_query_len`, `max_seq_len`, ...). Each group's builder turns it into backend-specific metadata. The result is a dict from layer name to metadata. In FULL mode it uses the padded sizes. In PIECEWISE and eager mode it uses the real sizes.

#### 11.6 Run the model

The runner builds `model_inputs` from `input_ids`, `positions`, optional `inputs_embeds` (multimodal encoder outputs or prompt embeds, first PP rank only), and `intermediate_tensors` (non-first PP ranks). `ModelState.prepare_inputs()` can add more keys.

- **FULL**: `cudagraph_manager.run_fullgraph(batch_desc)` calls `graph.replay()`. No tensors are passed. The inputs, block tables, slot mappings and metadata were already written into the captured buffers. The output is a slice of the persistent `hidden_states` buffer.
- **PIECEWISE**: inside `set_forward_context(...)`, `run_pw_graph()` calls the torch-compiled model. The compiled graph is split at attention. The pieces between attention calls are CUDA graphs keyed by `BatchDescriptor(num_tokens)`. Attention runs eagerly with the metadata in the forward context. With `VLLM_USE_BREAKABLE_CUDAGRAPH`, a `BreakableCUDAGraphWrapper` does this without `torch.compile`.
- **NONE** (eager): `self.model(**model_inputs)` inside the same forward context.

After the forward, `execute_model()` stores `ExecuteModelState(input_batch, attn_metadata, slot_mappings_by_layer, hidden_states, aux_hidden_states, dp_sync_state, ...)` on the runner. A non-last PP rank returns its `IntermediateTensors` cut to the real token count. The last rank returns `None`.

### 12. `GPUModelRunner.sample_tokens()`

1. Take and clear `execute_model_state`. If it is `None`, the forward failed; return `None`.
2. Non-last PP rank: receive the sampled tokens broadcast from the last rank (`pp_handler.receive()`), advance `num_computed_tokens` on the GPU, and return only the KV-connector output.
3. Last rank: `sample()`:
   - `model_state.select_sample_hidden_states()` picks `hidden_states[logits_indices]`.
   - `compute_sample_logits()` runs the LM head (`model.compute_logits`).
   - Masked token IDs are set to `-inf`.
   - `StructuredOutputsWorker.apply_grammar_bitmask()` applies the grammar bitmask in place.
   - `Sampler(logits, input_batch)` for normal steps, or `RejectionSampler(logits, input_batch, draft_logits)` when drafts are verified.
4. With PP, broadcast the sampled tokens to the earlier stages.
5. Compute prompt logprobs if any request asked for them.
6. Build an empty `ModelRunnerOutput` and an `AsyncOutput`. The `AsyncOutput` constructor starts the device-to-host copy at once (section 13).
7. `kv_connector.post_forward()` collects KV transfer results.
8. `postprocess_sampled()` runs the `post_update` kernel. For each request it writes the last sampled token into `last_sampled_tokens[slot]`, appends the sampled tokens to `all_token_ids`, adds `num_sampled` to `total_len`, updates penalty bin counts, and adds `query_len - num_rejected` to `num_computed_tokens`. All of this is on the GPU.
9. If a speculator exists, `speculator.propose(...)` runs the draft model and writes new draft tokens into `req_states.draft_tokens`.
10. Return the `AsyncOutput` (wrapped by `kv_connector.add_kv_checksums()`).

### 13. Async output copy

`AsyncOutput.__init__()` (`gpu/async_utils.py`) switches to `output_copy_stream`. That stream first waits for the main stream. Then it queues non-blocking copies of `sampled_token_ids`, `num_sampled`, logprobs, prompt logprobs, NaN counts and draft counts into CPU tensors. It records `copy_event` (a blocking-sync event, so the CPU sleeps instead of spinning). It does not wait.

The main stream continues at once with `postprocess_sampled()` and the speculator. The copy runs in parallel on the copy stream.

`AsyncOutput.get_output()` calls `copy_event.synchronize()`, converts the arrays to Python lists, cuts each row to its `num_sampled` length, and fills the `ModelRunnerOutput`.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Three lanes over time. The main stream runs sample, post_update and the speculator without waiting. The copy stream waits for sampling, then copies results to the CPU and records copy_event. The CPU side waits on copy_event in get_output and then builds the ModelRunnerOutput."><title>Three lanes over time. The main stream runs sample, post_update and the speculator without waiting. The copy stream waits for sampling, then copies results to the CPU and records copy_event. The CPU side waits on copy_event in get_output and then builds the ModelRunnerOutput.</title><desc>The device-to-host copy runs on its own stream; only get_output() waits for it, on the copy thread or in the future.</desc>
<defs><marker id="vl05h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl05i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Async output copy</text>
<text class="s" x="20" y="79">main</text>
<rect class="bxa" x="90" y="60" width="80" height="30"/><text class="s" x="130" y="80" text-anchor="middle">sample</text>
<rect class="bxa" x="170" y="60" width="110" height="30"/><text class="s mono" x="225" y="80" text-anchor="middle">post_update</text>
<rect class="bxa" x="280" y="60" width="100" height="30"/><text class="s" x="330" y="80" text-anchor="middle">speculator</text>
<text class="s" x="20" y="139">copy</text>
<path class="ln dash" d="M170,92 V118" marker-end="url(#vl05h)"/>
<rect class="bx" x="172" y="120" width="128" height="30"/><text class="s" x="236" y="140" text-anchor="middle">D2H copies</text>
<circle class="fo" cx="300" cy="135" r="5"/>
<text class="s ok" x="310" y="168">copy_event</text>
<text class="s" x="20" y="199">CPU</text>
<rect class="bx dash" x="120" y="180" width="180" height="30"/><text class="s m" x="210" y="200" text-anchor="middle">synchronize()</text>
<path class="lo" d="M300,142 V178" marker-end="url(#vl05i)"/>
<rect class="bxo" x="300" y="180" width="140" height="30"/><text class="s" x="370" y="200" text-anchor="middle">build output</text>
<path class="ln" d="M90,236 H460" marker-end="url(#vl05h)"/><text class="s m" x="460" y="228" text-anchor="end">time</text>
<text class="s m" x="20" y="262">The main stream never waits for the copy.</text>
</svg>
<figcaption>The device-to-host copy runs on its own stream; only get_output() waits for it, on the copy thread or in the future.</figcaption>
</figure>

Who calls `get_output()`?

- `MultiprocExecutor` with async scheduling: the thread `WorkerAsyncOutputCopy`. The main thread is free for the next RPC.
- `MultiprocExecutor` without async scheduling: `WorkerProc.enqueue_output()`, before the reply.
- `UniProcExecutor`: `AsyncOutputFuture.result()`.

### 14. Dummy runs and pooling

`_dummy_run()` builds a fake `SchedulerOutput` and calls the same `execute_model(..., dummy_run=True)`. The design doc says MRV2 removed the special dummy path, and the code confirms it. In dummy mode the runner skips state updates and uses `InputBatch.make_dummy()` with `PAD_SLOT_ID` slot mappings. It serves `profile_run()`, compile warmup, and `Worker.execute_dummy_batch()`. An idle DP rank runs the dummy batch so MoE collectives still match the busy ranks. Graph capture has its own path.

For pooling models, `Worker.execute_model()` calls `GPUModelRunner.pool()`, which returns an `AsyncPoolingOutput`.

### 15. Other workers and helper files

- `CPUWorker(Worker)` builds `CPUModelRunner(GPUModelRunner)` and reads NUMA memory instead of profiling a GPU. `XPUWorker(Worker)` builds `XPUModelRunner(GPUModelRunner)`.
- `ubatching.py`: **dual-batch overlap** (DBO). Two micro-batches run in two threads, so one computes while the other communicates.
- `workspace.py`: `WorkspaceManager` gives shared scratch buffers. It is locked after capture.
- `startup_plan.py`: saves the profiled KV size and reuses it on the next boot if the fingerprint matches.
- `extensible_kv_cache.py`: see section 8.

## Key data structures

### `BatchExecutionDescriptor` (`gpu/cudagraph_utils.py`)

| Field | Meaning |
|---|---|
| `cg_mode` | `FULL`, `PIECEWISE` or `NONE` for this step. |
| `num_tokens` | Padded token count (the captured size). |
| `num_reqs` | Padded request count, or `None` for PIECEWISE (no request padding). |
| `uniform_token_count` | Tokens per request for a uniform decode graph. |
| `num_active_loras` | LoRA count bucket the graph was captured for. |

### `RequestState` (`gpu/states.py`), one row per slot

| Field | Type / place | Meaning |
|---|---|---|
| `req_id_to_index`, `free_indices` | Python dict / list | Slot assignment. |
| `all_token_ids` | `StagedWriteTensor [max_num_reqs, max_model_len]`, UVA by default | Prompt plus generated tokens. |
| `prompt_len`, `prefill_len` | `UvaBackedTensor` | User prompt length; tokens fed as prefill (can be larger after preemption). |
| `total_len` | `StagedWriteTensor` | Prompt plus output length. |
| `num_computed_tokens` | `StagedWriteTensor` (GPU) | Tokens with KV in the cache. GPU is the truth. |
| `num_computed_tokens_np` | NumPy | Optimistic CPU mirror from the scheduler. |
| `last_sampled_tokens` | GPU `[max_num_reqs, 1]` | Input token for the next decode step. |
| `draft_tokens` | GPU `[max_num_reqs, num_spec_steps]` | Drafts to verify next step. |

### `InputBatch` (`gpu/input_batch.py`), one per step

| Field | Meaning |
|---|---|
| `req_ids`, `num_reqs`, `num_reqs_after_padding` | Batch order and sizes. |
| `idx_mapping` / `idx_mapping_np` | Batch position to slot. |
| `expanded_idx_mapping`, `expanded_local_pos` | Logit row to slot, and position inside the request (spec decode). |
| `num_scheduled_tokens`, `num_tokens`, `num_tokens_after_padding` | Token counts. |
| `query_start_loc` (+ `_np`) | Cumulative token offsets, `[num_reqs + 1]`. |
| `seq_lens`, `seq_lens_cpu_upper_bound` | Context length per request after this step (GPU, and CPU upper bound). |
| `input_ids`, `positions`, `is_padding` | Views into `InputBuffers`. |
| `logits_indices`, `cu_num_logits` | Which hidden-state rows become logits. |

### `BlockTables` (`gpu/block_table.py`)

| Field | Meaning |
|---|---|
| `block_tables` | List (one per KV-cache group) of `StagedWriteTensor [max_num_reqs, max_blocks]`. |
| `num_blocks` | `UvaBackedTensor [groups, max_num_reqs]`: blocks used per row. |
| `input_block_tables` | Fixed-address tables gathered per step (read by graphs and kernels). |
| `slot_mappings` | Fixed `[groups, max_num_batched_tokens]` int64 buffer. |

### `ExecuteModelState` (`gpu/model_runner.py`)

Carries data from `execute_model()` to `sample_tokens()`: `input_batch`, `attn_metadata`, `slot_mappings_by_layer`, `hidden_states`, `aux_hidden_states` (for EAGLE-3 drafters), `dp_sync_state`, `finished_req_ids`, `ec_connector_output`, `cudagraph_stats`, `num_spec_tokens_to_schedule`.

### `ModelRunnerOutput` (`vllm/v1/outputs.py`), main fields

`req_ids`, `sampled_token_ids: list[list[int]]`, `logprobs`, `prompt_logprobs_dict`, `pooler_output`, `kv_connector_output`, `ec_connector_output`, `num_nans_in_logits`, `cudagraph_stats`, plus spec-decode counts `num_drafted_tokens_per_req` and `num_verified_tokens_per_req`.

## Pseudocode

All code below is **simplified**. Names match the real code, but many branches are removed.

### Executor RPC and worker loop (`multiproc_executor.py`)

```python
# Simplified.
class MultiprocExecutor:
    def collective_rpc(self, method, args=(), kwargs={}, non_block=False,
                       unique_reply_rank=None):
        self._next_rpc_id += 1
        call_id = self._next_rpc_id
        self.rpc_broadcast_mq.enqueue((call_id, method, args, kwargs, unique_reply_rank))
        mqs = self.response_mqs if unique_reply_rank is None \
              else [self.response_mqs[unique_reply_rank]]

        def get_response():
            out = []
            for mq in mqs:
                while True:
                    rid, status, result = mq.dequeue()
                    if rid >= call_id:
                        break                     # skip stale replies
                if status != SUCCESS:
                    raise RuntimeError(f"Worker failed with error '{result}'")
                out.append(result)
            return out[0] if unique_reply_rank is not None else out

        fut = FutureWrapper(self.futures_queue, get_response)
        return fut if non_block else fut.result()

class WorkerProc:
    def worker_busy_loop(self):
        while True:
            call_id, method, args, kwargs, out_rank = self.rpc_broadcast_mq.dequeue(indefinite=True)
            func = getattr(self.worker, method) if isinstance(method, str) \
                   else partial(cloudpickle.loads(method), self.worker)
            try:
                output = func(*args, **kwargs)
            except Exception as e:
                output = e
            if out_rank is None or self.rank == out_rank:
                if self.use_async_scheduling:
                    self.async_output_queue.put((call_id, output))   # copy thread
                else:
                    self.enqueue_output(output, call_id)             # get_output() + send
```

### Memory budget for the KV cache (`gpu_worker.py`)

```python
# Simplified.
def determine_available_memory(self) -> int:
    with memory_profiling(self.init_snapshot, weights_memory=runner.model_memory_usage) as p:
        runner.profile_run()          # _dummy_run(max_num_tokens, eager) + sampler runs
    cg = runner.profile_cudagraph_memory() if envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS else 0
    # p.non_kv_cache_memory = (free_before_engine - free_after_profile) + (torch_peak - torch_allocated)
    requested = int(total_gpu_memory * gpu_memory_utilization)
    return requested - p.non_kv_cache_memory - cg
```

### One `execute_model` step (`gpu/model_runner.py`) — the core loop

```python
# Simplified. Last PP rank, no spec decode, no DP, no multimodal.
@torch.inference_mode()
def execute_model(self, so: SchedulerOutput):
    # 1. Apply the scheduler diff to the persistent batch.
    for rid in sorted(so.finished_req_ids | (so.preempted_req_ids or set())):
        self.req_states.remove_request(rid)              # frees the slot
    self.add_requests(so)       # new slot, staged token ids, block ids, sampling params
    self.update_requests(so)    # new block ids; num_computed_tokens on the CPU mirror only
    self.block_tables.apply_staged_writes()
    if so.total_num_scheduled_tokens == 0:
        return empty_output()

    # 2. Order the batch and pick a CUDA graph shape.
    req_ids = sort_batch_req_ids(so.num_scheduled_tokens, so.scheduled_spec_decode_tokens, 1)
    n_sched = np.array([so.num_scheduled_tokens[r] for r in req_ids])
    idx_np  = np.array([self.req_states.req_id_to_index[r] for r in req_ids])
    desc = self.cudagraph_manager.dispatch(len(req_ids), n_sched.sum(), uniform_count(n_sched), 0)

    # 3. Build inputs on the GPU (Triton kernels write into fixed buffers).
    idx = async_tensor_h2d(idx_np, device=self.device)
    qsl_gpu = ...   # cumsum of n_sched, copied into input_buffers.query_start_loc
    prepare_prefill_inputs(input_ids, ..., idx, qsl_gpu, all_token_ids, prefill_len, num_computed)
    prepare_pos_seq_lens(idx, qsl_gpu, num_computed, positions, seq_lens)  # pos = computed + arange
    logits_indices = combine_sampled_and_draft_tokens(input_ids, idx, last_sampled_tokens, ...)

    # 4. Attention inputs: gather block tables, slot mappings, then metadata.
    block_tables, slot_mapping = self.prepare_attn(input_batch)
    attn_metadata = build_attn_metadata(self.attn_groups, ..., block_tables, slot_mapping, ...)

    # 5. Run the model.
    inputs = dict(input_ids=input_ids[:desc.num_tokens], positions=positions[:desc.num_tokens])
    if desc.cg_mode == CUDAGraphMode.FULL:
        hidden = self.cudagraph_manager.run_fullgraph(desc)        # graph.replay()
    else:
        with set_forward_context(attn_metadata, self.vllm_config,
                                 num_tokens=desc.num_tokens, cudagraph_runtime_mode=desc.cg_mode):
            hidden = self.model(**inputs)                           # PIECEWISE or eager

    # 6. Keep state for sample_tokens(); no CPU sync happened.
    self.execute_model_state = ExecuteModelState(input_batch, attn_metadata, ..., hidden, ...)
    return None
```

### `sample_tokens` and the async copy

```python
# Simplified.
def sample_tokens(self, grammar_output):
    st, self.execute_model_state = self.execute_model_state, None
    h = st.hidden_states[st.input_batch.logits_indices]
    logits = self.model.compute_logits(h)
    if grammar_output is not None:
        apply_grammar_bitmask(logits, grammar_output)
    out = self.sampler(logits, st.input_batch)
    async_out = AsyncOutput(ModelRunnerOutput(req_ids=st.input_batch.req_ids),
                            out, out.num_sampled, self.main_stream, self.output_copy_stream)
    post_update(st.input_batch.idx_mapping,                     # all on GPU:
                self.req_states.num_computed_tokens.gpu,        #   num_computed += q_len - rejected
                self.req_states.last_sampled_tokens,            #   next decode input
                ..., out.sampled_token_ids, out.num_sampled, out.num_rejected, ...)
    return async_out

class AsyncOutput:
    def __init__(self, mro, sampler_out, num_sampled, main_stream, copy_stream):
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_stream(main_stream)
            self.ids = sampler_out.sampled_token_ids.to("cpu", non_blocking=True)
            self.n   = num_sampled.to("cpu", non_blocking=True)
            self.event = torch.Event(blocking=True); self.event.record(copy_stream)
        self.mro = mro
    def get_output(self):
        self.event.synchronize()                                # only wait here
        ids = self.ids.tolist()
        self.mro.sampled_token_ids = [row[:k] for row, k in zip(ids, self.n.tolist())]
        return self.mro
```

## Knobs

| Knob | Where read | Effect |
|---|---|---|
| `--distributed-executor-backend` (`ParallelConfig.distributed_executor_backend`) | `Executor.get_class()`, default set in `vllm/config/parallel.py` | `uni`, `mp`, `ray`, `external_launcher`, or a class name. |
| `ParallelConfig.worker_cls` | `WorkerWrapperBase.init_worker()`; `"auto"` resolved in `vllm/platforms/cuda.py` | Worker class to build. |
| `ParallelConfig.worker_extension_cls` | `WorkerWrapperBase.init_worker()` | Mix-in with extra RPC methods. |
| `--gpu-memory-utilization` (`CacheConfig.gpu_memory_utilization`) | `request_memory()` in `vllm/v1/worker/utils.py` | Memory budget for this engine. |
| `--kv-cache-memory-bytes` (`CacheConfig.kv_cache_memory_bytes`) | `Worker.determine_available_memory()` | Fixed KV size; skips the budget math. |
| `CacheConfig.enable_extensible_kv_cache` | `Worker.initialize_from_config()`, `GPUModelRunner.initialize_kv_cache()` | Grow the KV cache after warmup. |
| `--max-num-seqs`, `--max-num-batched-tokens` (`SchedulerConfig`) | `GPUModelRunner.__init__()` | Size of all persistent buffers; profile run size. |
| `--async-scheduling` (`SchedulerConfig.async_scheduling`) | `WorkerProc.__init__()`, `VllmConfig.max_concurrent_batches` | Output copy thread; UVA pool depth. |
| `--enforce-eager` (`ModelConfig.enforce_eager`) | `Worker._compile_or_warm_up_model()` | No graph capture. |
| `CompilationConfig.cudagraph_mode`, `cudagraph_capture_sizes` | `initialize_kv_cache()`, `CudaGraphManager._init_candidates()` | `NONE`, `PIECEWISE`, `FULL`, `FULL_DECODE_ONLY`, `FULL_AND_PIECEWISE`; captured sizes. |
| `VLLM_MQ_MAX_CHUNK_BYTES_MB` | `MultiprocExecutor._init_executor()` | Ring-buffer chunk size; bigger messages overflow to ZeroMQ. |
| `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` | `MultiprocExecutor.execute_model()`, `sample_tokens()` | RPC timeout per step. |
| `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` | `Worker.determine_available_memory()` | Subtract estimated graph memory from the KV budget. |
| `VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME` | `descs_to_warm()` | Warm one graph per regime instead of all. |
| `VLLM_USE_BREAKABLE_CUDAGRAPH` | `ModelCudaGraphManager.capture()` (error message), compilation config | Piecewise graphs without `torch.compile`. |
| `VLLM_COMPUTE_NANS_IN_LOGITS`, `VLLM_RAISE_ON_LOGIT_NANS` | `Sampler.__init__()`, `AsyncOutput.get_output()` | Count NaNs in logits; raise on them. |
| `VLLM_MOE_SKIP_PADDING` | `GPUModelRunner.prepare_inputs()` | Mark padded tokens so MoE skips them. |
| `VLLM_PP_TRANSPORT` | `Worker.load_model()` via `create_pp_transport()` | PP activation transport. |
| `VLLM_GPU_SYNC_CHECK` | `with_gpu_sync_check` on `Worker.execute_model()` | Detect hidden CPU-GPU syncs after warmup. |
| `VLLM_RAY_PER_WORKER_GPUS` | `RayExecutorV2._get_actor_resource_kwargs()` | GPUs per Ray actor. |

## How it connects

**Receives:**

- From the **engine core** (`vllm/v1/engine/core.py`): startup calls (`get_kv_cache_layer_configs`, `determine_available_memory`, `initialize_from_config`, `compile_or_warm_up_model`) and per-step calls (`execute_model`, `sample_tokens`, `take_draft_token_ids`, `execute_dummy_batch`).
- From the **scheduler** (`vllm/v1/core/sched/`): `SchedulerOutput` and `GrammarOutput`. Block IDs come from the **KV cache manager**.
- From the **KV cache planner** (engine side): `KVCacheConfig` per worker.
- From **config** (`vllm/config/`): all sizes and modes.

**Uses:**

- **Model loader and models** (`vllm/model_executor/`): `get_model_loader()`, `model.forward()`, `model.compute_logits()`.
- **Attention backends** (`vllm/v1/attention/`): metadata builders, `CommonAttentionMetadata`, `PAD_SLOT_ID`.
- **Compilation** (`vllm/compilation/`): `torch.compile` piecewise graphs, `CUDAGraphWrapper`, `BreakableCUDAGraphWrapper`.
- **Distributed** (`vllm/distributed/`): parallel groups, `MessageQueue`, PP transport, KV and EC transfer connectors.
- **Sampler and speculators** (`vllm/v1/worker/gpu/sample/`, `spec_decode/`).

**Gives:**

- To the **engine core / scheduler**: `ModelRunnerOutput` (sampled tokens, logprobs, KV transfer results), available KV memory, compilation times, draft token IDs. The scheduler's `update_from_output()` consumes it.
- To **KV transfer** systems: per-layer KV cache tensors (`kv_caches_by_layer`) and step hooks (`pre_forward`, `post_forward`).

## Not confirmed

- The exact shape and math of `profile_cudagraph_memory()` and `_extrapolate_full_graph_memory()` were not read in full (not confirmed in detail).
- The internal flow of `RayExecutorV2._init_executor()` after line 300 (bundle sorting, GPU ID discovery, `initialize_worker()` calls) was read only from its class docstrings (not confirmed step by step).
- `plan_kv_cache()` and how bytes become blocks are owned by the engine and KV cache sections; they are not described here.
- The sampler internals (penalties, logprobs) belong to the sampling section; only the call site is confirmed here.
