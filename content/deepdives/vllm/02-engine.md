# 02. The engine — processes, EngineCore and the busy loop

> Scope: `vllm/engine/` (`llm_engine.py`, `async_llm_engine.py`, `protocol.py`, and `arg_utils.py` only where it builds the engine), `vllm/v1/engine/` (`llm_engine.py`, `async_llm.py`, `core.py`, `core_client.py`, `output_processor.py`, `detokenizer.py`, `logprobs.py`, `parallel_sampling.py`, `coordinator.py`, `admission_control.py`, `tensor_ipc.py`, `checkpoint_resources.py`, `utils.py`, `exceptions.py`, `__init__.py`), `vllm/v1/serial_utils.py`, `vllm/v1/outputs.py`, `vllm/v1/request.py` (engine use), `vllm/v1/utils.py` (process helpers), `vllm/outputs.py`. Source: vLLM commit ee7be14.

## In one picture

```mermaid
flowchart LR
    accTitle: In one picture
    accDescr: Flowchart: Frontend process: API server or LLM class; AsyncLLM or LLMEngine; InputProcessor; OutputProcessor; IncrementalDetokenizer; EngineCoreClient; ...
    subgraph FE["Frontend process: API server or LLM class"]
        A["AsyncLLM or LLMEngine"]
        IP["InputProcessor"]
        OP["OutputProcessor"]
        DT["IncrementalDetokenizer"]
        CL["EngineCoreClient"]
    end
    subgraph EC["EngineCore process"]
        IT["input thread: process_input_sockets"]
        IQ["input_queue"]
        BL["busy loop: run_busy_loop"]
        SC["Scheduler"]
        EX["Executor"]
        OQ["output_queue"]
        OT["output thread: process_output_sockets"]
    end
    subgraph WK["Worker processes, one per GPU"]
        W["Worker and ModelRunner"]
    end
    CO["DPCoordinator process, only when DP size is above 1"]
    A --> IP --> CL
    CL -- "ZMQ ROUTER to DEALER, msgpack EngineCoreRequest" --> IT
    IT --> IQ --> BL
    BL --> SC
    BL --> EX
    EX -- "shared memory MessageQueue" --> W
    BL --> OQ --> OT
    OT -- "ZMQ PUSH to PULL, msgpack EngineCoreOutputs" --> CL
    CL --> OP --> DT
    OP --> A
    CO -.->|"stats and wave messages"| EC
    CO -.->|"load stats"| CL
```

The engine is split in two halves. The **frontend** half lives in the user's process (or the API server process). It turns prompts into `EngineCoreRequest` objects and turns raw token IDs back into text. The **EngineCore** half lives in its own process. It runs a tight loop: schedule, run the model, update state. The two halves talk over ZMQ sockets. They send msgspec/msgpack bytes, not pickled Python objects. The EngineCore drives the GPU workers through an `Executor`.

## What this part does

The engine is the "middle" of vLLM. Above it are the entrypoints (`LLM` class, OpenAI server). Below it are the scheduler, the KV cache manager and the GPU workers.

**Why it exists.** Python has a global interpreter lock (GIL). Only one thread runs Python code at a time. Tokenization, detokenization, HTTP handling and scheduling all need CPU time. If all of this ran in one process, the GPU would wait for the CPU. So vLLM V1 puts the scheduler and GPU control in a separate process (the EngineCore). The frontend can then do text work in parallel. The GPU stays busy.

**What goes in.**
- A prompt (text, token IDs, or multimodal data) plus `SamplingParams` or `PoolingParams`.
- Control calls: abort, pause, sleep, add LoRA, profile, and so on.

**What comes out.**
- `RequestOutput` objects (for generation) or `PoolingRequestOutput` objects (for embeddings and scores). These are defined in `vllm/outputs.py`.
- In streaming mode, many partial outputs per request. In final-only mode, one output per request.

**Main jobs of this part:**
1. Start and stop the processes (`launch_core_engines`, `CoreEngineProcManager`).
2. Move requests and outputs between processes (`EngineCoreClient` subclasses, `MsgpackEncoder`, `MsgpackDecoder`).
3. Run the engine loop (`EngineCore.step()`, `EngineCoreProc.run_busy_loop()`).
4. Turn token IDs into user-facing outputs (`OutputProcessor`, `IncrementalDetokenizer`, `LogprobsProcessor`).
5. Handle abort, stop strings, streaming and parallel sampling (`n > 1`).

## File map

| Path | What it does |
| - | - |
| `vllm/engine/llm_engine.py` | 7 lines. Alias: `LLMEngine = vllm.v1.engine.llm_engine.LLMEngine`. |
| `vllm/engine/async_llm_engine.py` | 7 lines. Alias: `AsyncLLMEngine = vllm.v1.engine.async_llm.AsyncLLM`. |
| `vllm/engine/protocol.py` | `EngineClient` abstract class. The API server codes against this interface. `AsyncLLM` implements it. Also `StreamingInput`. |
| `vllm/engine/arg_utils.py` | `EngineArgs` / `AsyncEngineArgs`. `EngineArgs.create_engine_config()` builds the `VllmConfig` that every engine part reads. |
| `vllm/v1/engine/__init__.py` | Wire types: `EngineCoreRequest`, `EngineCoreOutput`, `EngineCoreOutputs`, `EngineCoreRequestType`, `FinishReason`, `UtilityOutput`, `EngineCoreReadyResponse`, `PauseMode`, `EngineHealthState`. |
| `vllm/v1/engine/llm_engine.py` | `LLMEngine`: synchronous frontend. Used by the offline `LLM` class. You call `add_request()` and then `step()` in a loop. |
| `vllm/v1/engine/async_llm.py` | `AsyncLLM`: asyncio frontend for the online server. `generate()`, `abort()`, background `output_handler` task, admission control. |
| `vllm/v1/engine/core_client.py` | `EngineCoreClient` and its subclasses: `InprocClient`, `MPClient`, `SyncMPClient`, `AsyncMPClient`, `DPAsyncMPClient`, `DPLBAsyncMPClient`. Also `BackgroundResources` for cleanup. |
| `vllm/v1/engine/core.py` | `EngineCore` (schedule/execute/update), `EngineCoreProc` (ZMQ wrapper, busy loop, IO threads), `DPEngineCoreProc` (data-parallel MoE loop), Ray actor variants. |
| `vllm/v1/engine/utils.py` | Process launch: `launch_core_engines()`, `CoreEngineProcManager`, `CoreEngineActorManager` (Ray), `EngineZmqAddresses`, `EngineHandshakeMetadata`, `wait_for_engine_startup()`, `SignalCallback`. |
| `vllm/v1/engine/output_processor.py` | `OutputProcessor`, `RequestState`, `RequestOutputCollector`, `StreamingInputOutputCollector`. Turns `EngineCoreOutput` into `RequestOutput`. |
| `vllm/v1/engine/detokenizer.py` | `IncrementalDetokenizer`, `FastIncrementalDetokenizer` (HF `tokenizers` DecodeStream), `SlowIncrementalDetokenizer`, `check_stop_strings()`. |
| `vllm/v1/engine/logprobs.py` | `LogprobsProcessor`: builds sample and prompt logprobs for the user, decodes logprob token strings. |
| `vllm/v1/engine/parallel_sampling.py` | `ParentRequest`: fans one `n > 1` request out into `n` child requests and merges their outputs. |
| `vllm/v1/engine/coordinator.py` | `DPCoordinator` / `DPCoordinatorProc`: extra process for data parallel. Collects load stats and manages "request waves". |
| `vllm/v1/engine/admission_control.py` | `SharedAdmissionStats`: lock-free request counters shared between many API server processes. |
| `vllm/v1/engine/tensor_ipc.py` | `TensorIpcSender` / `TensorIpcReceiver`: send multimodal tensors through a `torch.multiprocessing` queue in shared memory. |
| `vllm/v1/engine/checkpoint_resources.py` | `prepare()` / `restore()`: release and restore GPU memory and communicators for a process checkpoint. |
| `vllm/v1/engine/exceptions.py` | `EngineGenerateError`, `EngineDeadError`, `EngineUnhealthyError`, `EngineSleepingError`. |
| `vllm/v1/engine/input_processor.py` | `InputProcessor` (prompt to `EngineCoreRequest`). Covered in the inputs section; here we only use `process_inputs()` and `assign_request_id()`. |
| `vllm/v1/serial_utils.py` | `MsgpackEncoder` / `MsgpackDecoder`: msgspec serialization with zero-copy tensors and numpy arrays. `UtilityResult`. |
| `vllm/v1/outputs.py` | Worker-side outputs: `ModelRunnerOutput`, `LogprobsLists`, `LogprobsTensors`, `SamplerOutput`, `KVConnectorOutput`. |
| `vllm/v1/request.py` | `Request` (EngineCore-side request state) and `RequestStatus`. `Request.from_engine_core_request()`. |
| `vllm/v1/utils.py` | Process helpers: `get_engine_client_zmq_addr()`, `APIServerProcessManager`, `shutdown()`, `wait_for_completion_or_failure()`, `record_function_or_nullcontext()`, `tensor_data()`. |
| `vllm/outputs.py` | User-facing outputs: `RequestOutput`, `CompletionOutput`, `PoolingRequestOutput`, `RequestError`. `RequestOutput.add()` merges stream chunks. |

## How it works, step by step

### 1. The process layout

There are four kinds of process. The counts below come from the code.

| Process | Created by | Count | Main loop |
| - | - | - | - |
| Frontend / API server | The user, or `APIServerProcessManager` in `vllm/v1/utils.py` | `--api-server-count`. If unset, `ServeSubcommand.cmd()` in `vllm/entrypoints/cli/serve.py` uses DP size (internal LB), local DP size (hybrid LB), or 1 (external LB, multi-port, Rust frontend) | asyncio event loop (`AsyncLLM`) or the user's own loop (`LLMEngine.step()`) |
| EngineCore | `CoreEngineProcManager` in `vllm/v1/engine/utils.py` | 1 per data-parallel (DP) rank on this node | `EngineCoreProc.run_busy_loop()` |
| GPU worker | The `Executor` inside EngineCore | `TP x PP` per EngineCore, but only when the executor is `MultiprocExecutor` | worker busy loop (see the worker section) |
| DP coordinator | `DPCoordinator` in `vllm/v1/engine/coordinator.py` | 1 when DP > 1 and online and this is DP rank 0 | `DPCoordinatorProc.process_input_socket()` |

**A detail the design doc leaves out.** `docs/design/arch_overview.md` says there is one worker process per GPU. In code, `ParallelConfig.__post_init__` (`vllm/config/parallel.py`) sets `distributed_executor_backend = "uni"` when `world_size == 1`. Then `Executor.get_class()` (`vllm/v1/executor/abstract.py`) picks `UniProcExecutor`. This executor builds the worker inside the EngineCore process. So a single-GPU server has only 2 processes: API server and EngineCore. With `world_size > 1` the default is `"mp"`, which picks `MultiprocExecutor`. That executor starts one worker process per GPU. It talks to them through a shared-memory `MessageQueue` (`rpc_broadcast_mq`).

**How processes start (fork or spawn).** `get_mp_context()` in `vllm/utils/system_utils.py` picks the method. It reads `VLLM_WORKER_MULTIPROC_METHOD` (default `"fork"`). `_maybe_force_spawn()` switches to `"spawn"` if CUDA or XPU is already initialized, if we are in a Ray actor, if NUMA binding is on, or under WSL. The `vllm` CLI sets `"spawn"` itself in `vllm/entrypoints/common/startup.py` when the variable is not set. This matches `docs/design/multiprocessing.md`. API server processes always use `multiprocessing.get_context("spawn")` (`APIServerProcessManager.__init__`).

**Who launches EngineCore.** In the common case the frontend client itself does it. `MPClient.__init__()` in `core_client.py`:
1. Creates a ZMQ input socket (type `ROUTER`, binds) and output socket (type `PULL`, binds). Addresses come from `get_engine_zmq_bind_addresses()`. They are `ipc://` paths when all engines are local, else `tcp://host:0`.
2. Calls the context manager `launch_core_engines()` (`v1/engine/utils.py`). It starts the DP coordinator if needed. It opens a handshake `ROUTER` socket. It starts `CoreEngineProcManager`, which starts one process per local DP rank with target `EngineCoreProc.run_engine_core`.
3. On exit of the context manager, `wait_for_engine_startup()` runs the startup handshake with each engine.
4. Then `MPClient` waits on its input socket for one "ready" message from each engine identity. Each message is an `EngineCoreReadyResponse`. `_apply_ready_response()` reads it (for example the real `max_model_len` after KV-cache sizing).

With many API servers, `run_multi_api_server()` in `vllm/entrypoints/cli/serve.py` does the launch. It calls `bind_engine_zmq_listeners()` and `launch_core_engines()` first. Then `APIServerProcessManager` spawns the API servers and passes them the already-bound listeners in `client_addresses`. In this case `MPClient` takes the `if client_addresses:` branch and does not start engines.

### 2. The startup handshake

The handshake gives each engine the addresses it must connect to. It runs on its own ZMQ socket pair.

1. `EngineCoreProc.__init__()` calls `_perform_handshakes()`. This opens a `DEALER` socket to the handshake address. The socket identity is the engine index as 2 little-endian bytes.
2. `startup_handshake()` sends `{"status": "HELLO", ...}` (msgpack).
3. The frontend side (`wait_for_engine_startup()`) answers with an `EngineHandshakeMetadata`. This holds `EngineZmqAddresses` (`inputs`, `outputs`, coordinator addresses, stats address) and a `parallel_config` dict to patch.
4. The engine builds `EngineCore` (model load, KV cache profile, warmup). This can take minutes.
5. The engine sends `{"status": "READY", ...}` on the handshake socket.
6. The input IO thread connects to every frontend input address and sends the `EngineCoreReadyResponse` payload first. A `ROUTER` socket can only send to a peer after the peer sent something. This first message makes the route.

The engine waits up to `HANDSHAKE_TIMEOUT_MINS = 5` minutes for the init message. The frontend waits for "ready" with no deadline, unless `VLLM_ENGINE_READY_TIMEOUT_S` is set explicitly (`envs.is_set(...)`).

### 3. The ZMQ sockets and the wire format

**Sockets per frontend–engine pair.**

| Direction | Frontend socket | Engine socket | Notes |
| - | - | - | - |
| Requests in | `ROUTER`, bind | `DEALER`, connect, identity = engine index | The frontend picks the engine by putting its identity as the first frame. |
| Outputs out | `PULL`, bind | `PUSH`, connect | One `PUSH` per frontend. `sockets[client_index]` picks the frontend. |
| Coordinator in (DP) | — | `XSUB`, connect | Receives `START_DP_WAVE` broadcasts. |
| Coordinator out (DP) | — | `PUSH`, connect | Sends stats and wave events. Used when `client_index == -1`. |

`make_zmq_socket()` in `vllm/utils/network_utils.py` sets the high-water marks to 0 (no limit) for `PULL`, `PUSH`, `DEALER` and `ROUTER`. So ZMQ never drops messages.

**Message shape.** A request message is a multipart message:
`[engine_identity, request_type_byte, msgpack_bytes, extra_buffer_1, ...]`.
`EngineCoreRequestType` values are single bytes (`ADD = b"\x00"`, `ABORT = b"\x01"`, `START_DP_WAVE = b"\x02"`, `UTILITY = b"\x03"`, `EXECUTOR_FAILED = b"\x04"`, `WAKEUP = b"\x05"`, `FT_PAUSE = b"\x06"`). An output message is `[msgpack_bytes, extra_buffer_1, ...]`. A single-frame message `b"ENGINE_CORE_DEAD"` means the engine died.

**Serialization.** `MsgpackEncoder` and `MsgpackDecoder` in `vllm/v1/serial_utils.py` wrap `msgspec.msgpack`. The main structs (`EngineCoreRequest`, `EngineCoreOutput`, `EngineCoreOutputs`) are `msgspec.Struct` with `array_like=True` (encoded as arrays, not maps, so field names are not sent), `omit_defaults=True` (default fields are not sent) and `gc=False` (the Python garbage collector does not track them).

Tensors and numpy arrays get special handling in `enc_hook()`:
- If the data is smaller than `VLLM_MSGPACK_ZERO_COPY_THRESHOLD` (default 256 bytes), it is put inline as a msgpack extension (`CUSTOM_TYPE_RAW_VIEW`).
- If it is larger, the encoder appends the raw buffer (a `memoryview`) to `aux_buffers`. The msgpack body only stores the buffer index. ZMQ sends each buffer as its own frame with `copy=False`. This is zero-copy.
- If an out-of-band consumer is set (`TensorIpcSender`), a tensor can go through a `torch.multiprocessing` queue in shared memory instead. Only a small dict handle goes in the message.

<figure class="dg">
<svg viewBox="0 0 520 330" role="img" aria-label="A request message is a ZMQ multipart message: engine identity frame, one type byte, the msgpack body, then extra raw buffer frames. Inside the body, data under 256 bytes is inline; a large array such as long prompt token ids is stored as a buffer index and sent as its own frame with zero copy."><title>A request message is a ZMQ multipart message: engine identity frame, one type byte, the msgpack body, then extra raw buffer frames. Inside the body, data under 256 bytes is inline; a large array such as long prompt token ids is stored as a buffer index and sent as its own frame with zero copy.</title><desc>Small data sits inline in the msgpack body; big arrays travel as separate frames with no copy.</desc>
<defs><marker id="vl02b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl02ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">One ADD request on the wire</text>
<rect class="bx" x="14" y="36" width="80" height="34" rx="5"/>
<text class="s" x="54" y="57.2" text-anchor="middle">engine id</text>
<text class="s m" x="54" y="88" text-anchor="middle">2 bytes</text>
<rect class="bx" x="98" y="36" width="56" height="34" rx="5"/>
<text class="s mono" x="126" y="57.2" text-anchor="middle">type</text>
<text class="s m mono" x="126" y="88" text-anchor="middle">b"\x00"</text>
<rect class="bxa" x="158" y="36" width="170" height="34" rx="5"/>
<text class="s" x="243" y="57.2" text-anchor="middle">msgpack body</text>
<text class="s m" x="243" y="88" text-anchor="middle">array_like struct</text>
<rect class="bxo" x="332" y="36" width="90" height="34" rx="5"/>
<text class="s" x="377" y="57.2" text-anchor="middle">buffer 1</text>
<rect class="bx" x="426" y="36" width="50" height="34" rx="5"/>
<text class="s" x="451" y="57.2" text-anchor="middle">…</text>
<text class="s m" x="14" y="126">body fields:</text>
<rect class="bx" x="14" y="136" width="110" height="34" rx="5"/>
<text class="s mono" x="69" y="157.2" text-anchor="middle">request_id</text>
<rect class="bxa" x="128" y="136" width="100" height="34" rx="5"/>
<text class="s mono" x="178" y="157.2" text-anchor="middle">ids → #1</text>
<rect class="bxo" x="232" y="136" width="130" height="34" rx="5"/>
<text class="s mono" x="297" y="157.2" text-anchor="middle">small: inline</text>
<rect class="bx" x="366" y="136" width="50" height="34" rx="5"/>
<text class="s" x="391" y="157.2" text-anchor="middle">…</text>
<path class="la" d="M178,136 C178,104 377.0,110 377.0,74" marker-end="url(#vl02ba)"/>
<text class="s ac" x="380" y="122">index into buffers</text>
<text class="s" x="14" y="206">tensor or numpy array:</text>
<rect class="bxo" x="14" y="218" width="240" height="50" rx="5"/>
<text class="s" x="134" y="239.2" text-anchor="middle">&lt; 256 B</text>
<text class="s m" x="134" y="255.2" text-anchor="middle">inline (raw view ext)</text>
<rect class="bxa" x="266" y="218" width="240" height="50" rx="5"/>
<text class="s" x="386" y="239.2" text-anchor="middle">≥ 256 B</text>
<text class="s m" x="386" y="255.2" text-anchor="middle">own frame, copy=False</text>
<text class="s m" x="14" y="294">prompt_token_ids: int32 numpy array,</text>
<text class="s m" x="14" y="312">so a long prompt is one raw buffer</text>
</svg>
<figcaption>Small data sits inline in the msgpack body; big arrays travel as separate frames with no copy.</figcaption>
</figure>

Other Python objects are refused unless `VLLM_ALLOW_INSECURE_SERIALIZATION=1`. Then they fall back to pickle or cloudpickle.

On the frontend, `_with_packed_prompt()` in `core_client.py` converts `prompt_token_ids` from a Python list to an `int32` numpy array before sending. Long prompts then go as one raw buffer. The engine decodes them without one Python `int` per token.

On the engine output side, `process_output_sockets()` reuses send buffers. It calls `encoder.encode_into(outputs, buffer)` into a recycled `bytearray`. It sends with `track=True`. It keeps the buffer in `pending` until the ZMQ `MessageTracker` says the send is done. Then the buffer goes back to `reuse_buffers`.

### 4. The EngineCoreClient variants

`EngineCoreClient` (`core_client.py`) hides "where is the engine". The frontend code calls the same methods in all cases. `EngineCoreClient.make_client()` picks the class:

| Class | When | How it talks to EngineCore |
| - | - | - |
| `InprocClient` | `LLMEngine` with `multiprocess_mode=False` (for example `VLLM_ENABLE_V1_MULTIPROCESSING=0`) | Direct Python calls. `get_output()` calls `engine_core.step_fn()` itself. No busy loop. |
| `SyncMPClient` | `LLMEngine` with multiprocessing (the default, because `VLLM_ENABLE_V1_MULTIPROCESSING` defaults to `True`) | ZMQ. A background thread `EngineCoreOutputQueueThread` reads the `PULL` socket into a `queue.Queue`. `get_output()` blocks on that queue. |
| `AsyncMPClient` | `AsyncLLM`, DP size 1 | ZMQ with `zmq.asyncio`. An asyncio task `EngineCoreOutputQueueTask` reads outputs into an `asyncio.Queue`. |
| `DPAsyncMPClient` | `AsyncLLM`, DP > 1, external load balancer (`data_parallel_external_lb`) | Like `AsyncMPClient`, but it also subscribes to coordinator stats and stamps each request with `current_wave`. It always sends to its own `core_engine`. |
| `DPLBAsyncMPClient` | `AsyncLLM`, DP > 1, internal load balancing | Picks an engine per request in `get_core_engine_for_request()`. Tracks `reqs_in_flight` to route aborts to the right engine. |

`make_client()` refuses `asyncio_mode=True` with `multiprocess_mode=False`. So `AsyncLLM` always runs EngineCore in a separate process.

**Utility calls.** Control methods (for example `add_lora`, `sleep`, `reset_prefix_cache`, `pause_scheduler`) are "utility" calls. The client makes a `call_id` with `uuid.uuid1().int >> 64`. It stores a future in `utility_results[call_id]`. It sends `UTILITY` with `(client_index, call_id, method_name, args)`. The engine looks up `getattr(self, method_name)` and runs it in the busy loop thread (`_handle_client_request()` → `_invoke_utility_method()`). If the method returns a `concurrent.futures.Future`, the reply waits for that future. The reply comes back as `EngineCoreOutputs(utility_output=UtilityOutput(call_id, ...))`. The output reader calls `_process_utility_output()`, which resolves the future. `DPLBAsyncMPClient.call_utility_async()` sends to all engines and returns the first result.

**Load balancing in `DPLBAsyncMPClient`.** For each engine the score is `max(client_count * inflight, waiting + running)`. If the engine has waiting requests, it adds `waiting * 6.0 * max(0, kv_cache_usage - 0.5)`. The lowest score wins. The scan starts at a rotating `eng_start_index` to break ties. The `waiting` and `running` counts come from the coordinator. A request with `data_parallel_rank` set goes to that rank directly.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Worked example of the DPLBAsyncMPClient score with client_count 1. Engine 0 has 3 in flight, 2 waiting, 4 running, KV usage 0.9: base max(3, 6) is 6, plus 2 times 6.0 times 0.4 equals 4.8, total 10.8. Engine 1 has 5 in flight, 0 waiting, 7 running, KV 0.95: score 7. Engine 1 has the lowest score and gets the request."><title>Worked example of the DPLBAsyncMPClient score with client_count 1. Engine 0 has 3 in flight, 2 waiting, 4 running, KV usage 0.9: base max(3, 6) is 6, plus 2 times 6.0 times 0.4 equals 4.8, total 10.8. Engine 1 has 5 in flight, 0 waiting, 7 running, KV 0.95: score 7. Engine 1 has the lowest score and gets the request.</title><desc>Waiting requests on a nearly full KV cache add a penalty, so engine 1 wins even with more running requests.</desc>
<text class="s mono" x="20" y="22">score = max(c·inflight, waiting + running)</text>
<text class="s mono" x="63" y="40">+ waiting · 6.0 · max(0, kv − 0.5)</text>
<text class="s m" x="100" y="72">inflight 3, waiting 2, running 4, kv 0.9</text>
<text class="s" x="20" y="98">engine 0</text>
<rect class="bxa" x="100" y="80" width="156" height="28" rx="5"/>
<text class="s" x="178" y="98.2" text-anchor="middle">max(3, 6) = 6</text>
<rect class="bxw" x="256" y="80" width="124.8" height="28" rx="5"/>
<text class="s" x="318.4" y="98.2" text-anchor="middle">+4.8</text>
<text class="s wa" x="386.8" y="98">= 10.8</text>
<text class="s m" x="100" y="138">inflight 5, waiting 0, running 7, kv 0.95</text>
<text class="s" x="20" y="164">engine 1</text>
<rect class="bxo" x="100" y="146" width="182" height="28" rx="5"/>
<text class="s" x="191" y="164.2" text-anchor="middle">max(5, 7) = 7</text>
<text class="s ok" x="288" y="164">= 7, lowest: chosen</text>
<path class="ln" d="M100,196 H412"/>
<path class="ln" d="M100,192 v8"/>
<text class="s m" x="100" y="216" text-anchor="middle">0</text>
<path class="ln" d="M152,192 v8"/>
<text class="s m" x="152" y="216" text-anchor="middle">2</text>
<path class="ln" d="M204,192 v8"/>
<text class="s m" x="204" y="216" text-anchor="middle">4</text>
<path class="ln" d="M256,192 v8"/>
<text class="s m" x="256" y="216" text-anchor="middle">6</text>
<path class="ln" d="M308,192 v8"/>
<text class="s m" x="308" y="216" text-anchor="middle">8</text>
<path class="ln" d="M360,192 v8"/>
<text class="s m" x="360" y="216" text-anchor="middle">10</text>
<path class="ln" d="M412,192 v8"/>
<text class="s m" x="412" y="216" text-anchor="middle">12</text>
<text class="s m" x="20" y="216">score</text>
<text class="s m" x="20" y="250">c = client_count = 1 in this toy example.</text>
<text class="s m" x="20" y="270">Engine 1: nothing waits, so no KV term.</text>
</svg>
<figcaption>Waiting requests on a nearly full KV cache add a penalty, so engine 1 wins even with more running requests.</figcaption>
</figure>

**Liveness.** `MPClient.start_engine_core_monitor()` starts a thread `MPClientEngineMonitor`. It calls `engine_manager.monitor_engine_liveness()`, which waits on the process sentinels. If an engine process dies, the thread sets `resources.engine_dead = True` and shuts the client down. The output reader also checks every message with `BackgroundResources.validate_alive()`. The `ENGINE_CORE_DEAD` frame raises `EngineDeadError`.

### 5. Inside the EngineCore process: three threads

`EngineCoreProc` (`core.py`) runs three threads:

1. **Input thread** `process_input_sockets()`. It polls all input `DEALER` sockets and the coordinator `XSUB` socket. For each message it reads the type byte and decodes the body.
   - `ADD`: decode with a typed `MsgpackDecoder(EngineCoreRequest)`. Then call `preprocess_add_request()` here, in the IO thread. This builds the `Request` object (`Request.from_engine_core_request()`), computes prefix-cache block hashes, fills multimodal features from the receiver cache, and starts grammar compilation for structured output. This work overlaps with the GPU step.
   - `ABORT`: put the ID list into **both** `aborts_queue` and `input_queue`. The comment explains why: the busy loop can handle aborts early, and ordering in `input_queue` is kept. Aborting twice is safe.
   - `UTILITY`, `START_DP_WAVE`, others: decode generically.
   - Then `input_queue.put_nowait((request_type, request))`.
   - Errors during preprocessing do not kill the engine. `_handle_request_validation_error()` and `_handle_request_preproc_error()` send an error output for that request only.
2. **Main thread**: `run_busy_loop()`. It reads `input_queue` and steps the engine.
3. **Output thread** `process_output_sockets()`. It takes `(client_index, EngineCoreOutputs)` from `output_queue`, sets `engine_index`, encodes and sends on `sockets[client_index]`. `client_index == -1` means "send to the coordinator".

ZMQ IO and msgpack work release the GIL in large parts. So the IO threads overlap with the model step.

<figure class="dg">
<svg viewBox="0 0 480 546" role="img" aria-label="Inside the EngineCore process: the input thread reads the DEALER and XSUB sockets, decodes, builds Request objects and puts them on input_queue; aborts also go to aborts_queue. The main thread runs the busy loop and puts outputs on output_queue. The output thread encodes them and sends them on a PUSH socket per frontend."><title>Inside the EngineCore process: the input thread reads the DEALER and XSUB sockets, decodes, builds Request objects and puts them on input_queue; aborts also go to aborts_queue. The main thread runs the busy loop and puts outputs on output_queue. The output thread encodes them and sends them on a PUSH socket per frontend.</title><desc>Two IO threads decode and encode messages while the main thread keeps stepping the model.</desc>
<defs><marker id="vl02a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl02aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="vl02aw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="110" y="14" width="260" height="34" rx="5"/>
<text class="s mono" x="240" y="35.2" text-anchor="middle">DEALER sockets + XSUB</text>
<rect class="bx dash" x="70" y="62" width="400" height="400" rx="8"/>
<text class="s m" x="462" y="80" text-anchor="end">EngineCoreProc</text>
<path class="la" d="M240,48 V82" marker-end="url(#vl02aa)"/>
<rect class="bxa" x="110" y="84" width="260" height="64" rx="5"/>
<text x="240" y="102.9" text-anchor="middle">input thread</text>
<text class="s mono" x="240" y="120.9" text-anchor="middle">process_input_sockets()</text>
<text class="s m" x="240" y="138.9" text-anchor="middle">decode, build Request</text>
<path class="la" d="M195,148 V180" marker-end="url(#vl02aa)"/>
<path class="lw" d="M330,148 L380,180" marker-end="url(#vl02aw)"/>
<text class="s wa" x="366" y="166">ABORT</text>
<rect class="bx" x="110" y="182" width="170" height="32" rx="5"/>
<text class="s mono" x="195" y="202.2" text-anchor="middle">input_queue</text>
<rect class="bxw" x="300" y="182" width="150" height="32" rx="5"/>
<text class="s mono" x="375" y="202.2" text-anchor="middle">aborts_queue</text>
<path class="la" d="M195,214 V246" marker-end="url(#vl02aa)"/>
<path class="lw" d="M375,214 V246" marker-end="url(#vl02aw)"/>
<rect class="bxa" x="110" y="248" width="340" height="64" rx="5"/>
<text x="280" y="266.9" text-anchor="middle">main thread: run_busy_loop()</text>
<text class="s" x="280" y="284.9" text-anchor="middle">schedule → execute → update</text>
<text class="s wa" x="280" y="302.9" text-anchor="middle">aborts applied before update</text>
<path class="la" d="M240,312 V344" marker-end="url(#vl02aa)"/>
<rect class="bx" x="110" y="346" width="260" height="32" rx="5"/>
<text class="s mono" x="240" y="366.2" text-anchor="middle">output_queue</text>
<path class="la" d="M240,378 V398" marker-end="url(#vl02aa)"/>
<rect class="bxa" x="110" y="400" width="260" height="50" rx="5"/>
<text x="240" y="420.9" text-anchor="middle">output thread</text>
<text class="s mono" x="240" y="438.9" text-anchor="middle">process_output_sockets()</text>
<path class="la" d="M240,450 V482" marker-end="url(#vl02aa)"/>
<rect class="bxo" x="80" y="484" width="320" height="34" rx="5"/>
<text class="s mono" x="240" y="505.2" text-anchor="middle">PUSH socket per frontend</text>
<text class="s m" x="240" y="538" text-anchor="middle">client_index -1: send to the coordinator</text>
</svg>
<figcaption>Two IO threads decode and encode messages while the main thread keeps stepping the model.</figcaption>
</figure>

### 6. The busy loop

`EngineCoreProc.run_busy_loop()`:

```python
while self._handle_shutdown():
    self._process_input_queue()          # 1) take inputs; block if idle
    self._maybe_publish_request_counts() # DP load stats
    self._process_engine_step()          # 2) step and queue outputs
    self._maybe_publish_request_counts()
raise SystemExit
```

**`_process_input_queue()`.** First it handles inputs that were deferred during the last step (`_deferred_inputs`). Then, while `has_work()` is false, it blocks on `input_queue.get()`. `has_work()` is true when `engines_running` (DP), or the scheduler has requests, or the batch queue is not empty. Before blocking it reports "idle" and clears `aborts_queue` (all aborts also arrive via `input_queue`). After it wakes, it drains all remaining inputs with `get_nowait()`.

**`_handle_client_request()`** dispatches by type:
- `ADD` → reject if shutting down (`_reject_add_in_shutdown`) or paused (`_reject_add_while_paused`, which sends a retryable `engine_paused` error). Else `EngineCore.add_request()` → `scheduler.add_request()`.
- `ABORT` → `abort_requests()` → `scheduler.finish_requests(ids, RequestStatus.FINISHED_ABORTED)`.
- `UTILITY` → run the method, queue a `UtilityOutput`.
- `EXECUTOR_FAILED` → `raise RuntimeError("Executor failed.")`. The executor puts this message into the input queue through its failure callback.
- `WAKEUP` → do nothing. It only wakes a blocked `get()`, for example after a shutdown signal.

**`_process_engine_step()`** calls `self.step_fn()`. Then it puts each `(client_index, EngineCoreOutputs)` into `output_queue`. Then it calls `post_step()`, which reads draft tokens for speculative decoding when async scheduling is off. If the step ran no model but the scheduler still has requests (for example waiting for remote KV), it sleeps 1 ms to free the GIL for background transfer threads.

`step_fn` is `step` or `step_with_batch_queue`. The choice is made in `EngineCore.__init__()`: if `vllm_config.max_concurrent_batches > 1` there is a batch queue. `max_concurrent_batches` (`vllm/config/vllm.py`) equals the pipeline-parallel size, plus `async_scheduling_depth - 1` when async scheduling is on.

### 7. `EngineCore.step()`: schedule → execute → update

This is the simple path (no batch queue):

1. `if not self.scheduler.has_requests(): return {}, False`.
2. `scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())`. The scheduler picks which requests run and how many tokens each gets (see the scheduler section). `_should_throttle_prefills()` is true on steps that are not a multiple of `prefill_schedule_interval`.
3. `future = self.model_executor.execute_model(scheduler_output, non_block=True)`. The forward pass starts on the workers. It does not block.
4. `grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)`. The structured-output bitmask is built on the CPU while the GPU runs.
5. `model_output = self._wait_for_output(future)`. While waiting, `_handle_inputs_while_waiting()` keeps reading `input_queue` (only if the future has `poll()` and `wait_briefly()`, which the `MultiprocExecutor` future has). It handles `ADD`, `ABORT`, `EXECUTOR_FAILED` and `WAKEUP` at once. It defers other types into `_deferred_inputs`. It spins for at most `_INPUT_SPIN_DURATION_S = 1.0` s, then blocks.
6. If `execute_model` returned `None`, sampling is a separate call: `model_output = self.model_executor.sample_tokens(grammar_output)`.
7. `self._process_aborts_queue()`. Aborts that arrived during the forward pass are applied now, before outputs are made. So an aborted request gets no new tokens.
8. `engine_core_outputs = self.scheduler.update_from_output(scheduler_output, model_output)`. The scheduler appends the new token IDs to each `Request`, checks stop conditions, frees finished requests and builds one `EngineCoreOutputs` per frontend (keyed by `request.client_index`).
9. It attaches iteration details and the weight version. It returns `(engine_core_outputs, total_num_scheduled_tokens > 0)`.

**Stop checks in the engine.** In step 8 the scheduler calls `check_stop()` (`vllm/v1/core/sched/utils.py`). It checks, in order: EOS token, `stop_token_ids`, `max_model_len`, `max_tokens`, `min_tokens`, repetition detection. It sets a `RequestStatus` such as `FINISHED_STOPPED` or `FINISHED_LENGTH_CAPPED`. `RequestStatus.get_finished_reason()` maps it to a `FinishReason` for the wire. **Stop strings are not checked in the engine.** The engine has no text. The frontend detokenizer checks them (section 10).

### 8. `step_with_batch_queue()`: overlap steps

With pipeline parallelism (PP) or async scheduling, the engine keeps up to `batch_queue_size` steps in flight. The method docstring gives the order:

1. If the queue is not full and `scheduler.should_schedule()`, schedule a new batch and call `execute_model(..., non_block=True)`. Then call `sample_tokens(..., non_block=True)` at once, unless the batch needs structured-output tokens from earlier steps (`pending_structured_output_tokens`). In that case it stores the batch in `deferred_step` and samples later.
2. Push `(future, scheduler_output, exec_future)` to the left of the deque. If the queue is still not full, return `(None, model_executed)` without waiting. Filling the queue has priority over reading outputs.
3. Else pop the oldest batch from the right and wait for its output. Apply aborts. Call `update_from_output()`.
4. If a deferred step exists and no queued step shares a request with it, compute its grammar bitmask now and submit its `sample_tokens()`.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="step_with_batch_queue: if the queue is not full and the scheduler has work, schedule a new batch, start execute_model and sample_tokens without blocking, push it on the left and return without waiting. If the queue is full, pop the oldest batch from the right, wait for its output, apply aborts and call update_from_output."><title>step_with_batch_queue: if the queue is not full and the scheduler has work, schedule a new batch, start execute_model and sample_tokens without blocking, push it on the left and return without waiting. If the queue is full, pop the oldest batch from the right, wait for its output, apply aborts and call update_from_output.</title><desc>New batches enter on the left without waiting; the oldest batch leaves on the right and is finished.</desc>
<defs><marker id="vl02c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl02ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="vl02co" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="170" y="14" width="140" height="34" rx="17"/>
<text x="240" y="35.9" text-anchor="middle">queue full?</text>
<path class="la" d="M190,48 L120,82" marker-end="url(#vl02ca)"/>
<text class="s ac" x="140" y="66" text-anchor="end">no</text>
<path class="lo" d="M290,48 L360,82" marker-end="url(#vl02co)"/>
<text class="s ok" x="340" y="66">yes</text>
<rect class="bxa" x="14" y="84" width="212" height="72" rx="5"/>
<text class="s mono" x="120" y="108.2" text-anchor="middle">schedule()</text>
<text class="s mono" x="120" y="124.2" text-anchor="middle">execute_model(non_block)</text>
<text class="s mono" x="120" y="140.2" text-anchor="middle">sample_tokens(non_block)</text>
<rect class="bxo" x="254" y="84" width="212" height="72" rx="5"/>
<text class="s" x="360" y="108.2" text-anchor="middle">pop oldest (right)</text>
<text class="s" x="360" y="124.2" text-anchor="middle">wait for its output</text>
<text class="s mono" x="360" y="140.2" text-anchor="middle">update_from_output()</text>
<text class="s m" x="240" y="196" text-anchor="middle">batch_queue (deque)</text>
<rect class="bxa" x="150" y="206" width="60" height="40"/>
<rect class="bx" x="210" y="206" width="60" height="40"/>
<rect class="bxo" x="270" y="206" width="60" height="40"/>
<text class="s mono" x="180" y="231" text-anchor="middle">N+2</text>
<text class="s mono" x="240" y="231" text-anchor="middle">N+1</text>
<text class="s mono" x="300" y="231" text-anchor="middle">N</text>
<text class="s m" x="180" y="264" text-anchor="middle">newest</text>
<text class="s m" x="300" y="264" text-anchor="middle">oldest</text>
<path class="la" d="M120,156 V226 H146" marker-end="url(#vl02ca)"/>
<text class="s ac" x="26" y="214">appendleft</text>
<path class="lo" d="M330,226 H360 V160" marker-end="url(#vl02co)"/>
<text class="s ok" x="372" y="214">pop</text>
<text class="s ac" x="14" y="296">not full after push: return, no wait</text>
<text class="s m" x="14" y="318">size: PP size + async_scheduling_depth − 1</text>
</svg>
<figcaption>New batches enter on the left without waiting; the oldest batch leaves on the right and is finished.</figcaption>
</figure>

With PP and DP size 1 (`_pp_admission`), `_wait_for_new_request()` lets a newly added request wake the loop so it can fill a free slot early.

### 9. Shutdown and errors

`run_engine_core()` is the process entry. It sets the process title (`EngineCore` or `EngineCore_DP<rank>`). It installs `SIGTERM`/`SIGINT` handlers. A signal sets `shutdown_state = EngineShutdownState.REQUESTED`. Then `SignalCallback` puts a `WAKEUP` into `input_queue` so an idle loop wakes up.

`_handle_shutdown()` runs at the top of each loop turn. With `shutdown_timeout == 0` (the default, `VllmConfig.shutdown_timeout`), it aborts all requests and sends abort outputs ("abort" mode). Otherwise it lets them finish ("drain" mode). The loop exits when `has_work()` is false.

On any other exception, `run_engine_core()` calls `_send_engine_dead()`. This puts `ENGINE_CORE_DEAD` into `output_queue` and waits up to 5 s for the output thread to send it. The frontend raises `EngineDeadError`. `AsyncLLM`'s output handler then calls `output_processor.propagate_error(e)`, which puts the error into every open request queue.

### 10. The output path: EngineCoreOutputs → RequestOutput

On the frontend side, one engine step gives one `EngineCoreOutputs` per frontend. It has a list `outputs: list[EngineCoreOutput]`. Each `EngineCoreOutput` has the request ID, `new_token_ids` (usually 1 token, more with speculative decoding), an optional `finish_reason` and `stop_reason`, and optional extras. Sample logprobs for the whole batch come in one `packed_logprobs: LogprobsLists` on `EngineCoreOutputs`.

**`AsyncLLM` output handler** (`_run_output_handler()` → `output_handler()`):
1. `outputs = await engine_core.get_output_async()`.
2. Split `outputs.outputs` into chunks of `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` (default 128). Call `await asyncio.sleep(0)` between chunks, so one big batch does not block the event loop.
3. For each chunk call `output_processor.process_outputs(...)`. This pushes results into per-request queues.
4. If `reqs_to_abort` is not empty, send `abort_requests_async()` to the engine.
5. Record stats with `logger_manager.record(...)`.

**`LLMEngine.step()`** does the same in a synchronous way: `get_output()`, `process_outputs()`, `abort_requests(reqs_to_abort)`, record stats. It returns the list of `RequestOutput`. The offline `LLM` class calls it in `_run_engine()` (`vllm/entrypoints/common/offline.py`) while `has_unfinished_requests()` is true.

**`OutputProcessor.process_outputs()`** is the only loop over the batch on the frontend. For each `EngineCoreOutput`:
1. Find `req_state = self.request_states.get(req_id)`. If none, skip it (it was already aborted).
2. If `error` is set, put the exception into the queue and finish the request.
3. Update stats (`_update_stats_from_output`). On the first output, `observe_prefill()` reads prefix-cache hit counts.
4. For generation: `stop_string = req_state.detokenizer.update(new_token_ids, finish_reason == FinishReason.STOP)`. If a stop string matched, set `finish_reason = FinishReason.STOP`, `stop_reason = stop_string`, and trim extra tokens with `_trim_surplus_tokens()`.
5. `req_state.logprobs_processor.update_from_output(engine_core_output, packed_logprobs, output_idx)`.
6. `request_output = req_state.make_request_output(...)`. If not `None`, put it into `req_state.queue` (AsyncLLM) or append it to the return list (LLMEngine).
7. If finished: `_finish_request(req_state)` removes the state. If the engine did not say it was finished (`not engine_core_output.finished`), the request is still alive in the engine. This happens when a stop string was found here. So its ID goes into `reqs_to_abort`.

**`RequestState.make_request_output()`** decides whether to emit and what:
- `FINAL_ONLY` output kind: return `None` until finished.
- `stream_interval > 1`: emit only on the first token, on finish, or after `stream_interval` new tokens.
- Build a `CompletionOutput` with `_new_completion_output()`. In `DELTA` mode it holds only new text and new token IDs. In `CUMULATIVE` mode it holds everything so far.
- With a `ParentRequest` (n > 1), call `parent_req.get_outputs()` to merge children (section 13).
- Wrap in `RequestOutput(request_id=external_req_id, ...)`. The user sees the external ID, not the internal one.

### 11. The detokenizer and stop strings

`IncrementalDetokenizer.from_new_request()` picks the class:
- No tokenizer (or `detokenize=False`): base `IncrementalDetokenizer`. It only stores token IDs.
- A Hugging Face fast tokenizer (`TokenizersBackend`): `FastIncrementalDetokenizer`. It uses `tokenizers.decoders.DecodeStream`. The stream is seeded with a short prompt tail from `get_decode_stream_seed()`, so the first decoded text joins the prompt correctly without decoding the whole prompt.
- Else: `SlowIncrementalDetokenizer`, which uses `detokenize_incrementally()` with prefix and read offsets.

`BaseIncrementalDetokenizer.update(new_token_ids, stop_terminated)`:
1. If the engine stopped on a stop token and `include_stop_str_in_output` is false, it does not decode the last token. It still appends its ID.
2. It decodes each new token with `decode_next()` and appends text to `output_text`. It records text offsets at token borders.
3. If stop strings exist and `num_output_tokens() > min_tokens`, it calls `check_stop_strings()`. This searches only the new characters (plus enough overlap). If several stop strings match, the one that ends earliest wins.
4. On a match it truncates `output_text` and deletes token IDs after the token that completed the stop string (`bisect_left` on the offsets).

**Hold-back for streaming.** If stop strings exist and are not included in output, `stop_buffer_length = max(len(s) for s in stop) - 1`. `get_next_output_text()` holds back that many characters until the request finishes. So a partial stop string is never streamed to the user.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Worked example with stop string END. The hold-back is 3 minus 1 equals 2 characters. After token &#x27; is 4.&#x27; the user gets &#x27;The answer is &#x27; and 2 characters wait. After &#x27; EN&#x27; the user gets &#x27;4. &#x27; and &#x27;EN&#x27; waits. After &#x27;D&#x27; the text ends with END, so it is cut, the request finishes with reason STOP and the frontend sends an ABORT to the engine."><title>Worked example with stop string END. The hold-back is 3 minus 1 equals 2 characters. After token ' is 4.' the user gets 'The answer is ' and 2 characters wait. After ' EN' the user gets '4. ' and 'EN' waits. After 'D' the text ends with END, so it is cut, the request finishes with reason STOP and the frontend sends an ABORT to the engine.</title><desc>The last 2 characters wait until the frontend knows they are not part of END, so a partial stop string never reaches the user.</desc>
<text class="h" x="20" y="22">stop = ["END"]: hold back 3 − 1 = 2 chars</text>
<text class="s m" x="20" y="52">new token</text>
<text class="s m" x="130" y="52">text: sent | held back</text>
<text class="s mono" x="20" y="84">" is 4."</text>
<rect class="bxo" x="130" y="64" width="112.8" height="30" rx="5"/>
<text class="s mono" x="186.4" y="83.2" text-anchor="middle">The answer is </text>
<rect class="bxw dash" x="246.8" y="64" width="26.4" height="30" rx="5"/>
<text class="s mono" x="260" y="83.2" text-anchor="middle">4.</text>
<text class="s mono" x="20" y="140">" EN"</text>
<rect class="bxo" x="130" y="120" width="134.4" height="30" rx="5"/>
<text class="s mono" x="197.2" y="139.2" text-anchor="middle">The answer is 4. </text>
<rect class="bxw dash" x="268.4" y="120" width="26.4" height="30" rx="5"/>
<text class="s mono" x="281.6" y="139.2" text-anchor="middle">EN</text>
<text class="s mono" x="20" y="196">"D"</text>
<rect class="bxo" x="130" y="176" width="134.4" height="30" rx="5"/>
<text class="s mono" x="197.2" y="195.2" text-anchor="middle">The answer is 4. </text>
<rect class="bxw" x="268.4" y="176" width="33.6" height="30" rx="5"/>
<text class="s mono" x="285.2" y="195.2" text-anchor="middle">END</text>
<path class="lw" d="M272.4,191 H298.0"/>
<text class="s wa" x="310" y="196">cut</text>
<text class="s" x="20" y="254">match: finish_reason STOP, stop_reason "END"</text>
<text class="s m" x="20" y="276">engine did not stop, so its id goes to</text>
<text class="s m" x="20" y="294">reqs_to_abort and an ABORT is sent</text>
<text class="s m" x="20" y="318">Dashed: held back, not streamed yet.</text>
</svg>
<figcaption>The last 2 characters wait until the frontend knows they are not part of END, so a partial stop string never reaches the user.</figcaption>
</figure>

### 12. Logprobs

`LogprobsProcessor` (`logprobs.py`) is made per request when `logprobs` or `prompt_logprobs` is set. `update_from_output()`:
- Sample logprobs: slice this request's rows out of the batch-level `packed_logprobs` with `slice_request(output_idx)`. If tokens were trimmed at a stop string, drop the extra rows too. Add the sampled token logprob (column 0) to `cumulative_logprob`. Append rows to `self.logprobs`, decoding token strings when asked.
- Prompt logprobs: arrive per request in `new_prompt_logprobs_tensors` (`LogprobsTensors`), possibly over several prefill chunks.

### 13. Parallel sampling (n > 1)

The engine core does not know about `n`. The frontend fans out.

In `AsyncLLM.add_request()` (and the same in `LLMEngine.add_request()`):
1. Make `parent_request = ParentRequest(request)`.
2. For `idx in range(n)`: `get_child_info(idx)` returns child ID `f"{idx}_{parent_id}"` and child `SamplingParams` with `n = 1`. If `seed` is set, each child gets `seed + idx`. Else all children share one cached params object.
3. Each child is a shallow `copy()` of the `EngineCoreRequest` (the last child reuses the original).
4. `check_admission(n, ...)` counts all `n` slots.
5. Register all children in `OutputProcessor` with the same queue. Then send each child to the engine as a normal request.

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="One request with n equals 3 and seed 42 becomes three child requests 0_abc, 1_abc and 2_abc with n equal 1 and seeds 42, 43 and 44. The engine core sees three normal requests. On output, streaming modes pass each child output on at once by index; FINAL_ONLY waits in output_aggregator until all three finish and returns one RequestOutput."><title>One request with n equals 3 and seed 42 becomes three child requests 0_abc, 1_abc and 2_abc with n equal 1 and seeds 42, 43 and 44. The engine core sees three normal requests. On output, streaming modes pass each child output on at once by index; FINAL_ONLY waits in output_aggregator until all three finish and returns one RequestOutput.</title><desc>The frontend fans n out into child requests; the engine never sees n.</desc>
<defs><marker id="vl02e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl02ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="vl02eo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="110" y="14" width="260" height="50" rx="5"/>
<text class="s mono" x="240" y="35.2" text-anchor="middle">ParentRequest("abc")</text>
<text class="s" x="240" y="51.2" text-anchor="middle">n = 3, seed = 42</text>
<path class="la" d="M240,64 L85,96" marker-end="url(#vl02ea)"/>
<rect class="bx" x="20" y="98" width="130" height="50" rx="5"/>
<text class="s mono" x="85" y="119.2" text-anchor="middle">0_abc</text>
<text class="s m" x="85" y="135.2" text-anchor="middle">n=1, seed 42</text>
<path class="la" d="M85,148 V178" marker-end="url(#vl02ea)"/>
<path class="la" d="M240,64 L235,96" marker-end="url(#vl02ea)"/>
<rect class="bx" x="170" y="98" width="130" height="50" rx="5"/>
<text class="s mono" x="235" y="119.2" text-anchor="middle">1_abc</text>
<text class="s m" x="235" y="135.2" text-anchor="middle">n=1, seed 43</text>
<path class="la" d="M235,148 V178" marker-end="url(#vl02ea)"/>
<path class="la" d="M240,64 L385,96" marker-end="url(#vl02ea)"/>
<rect class="bx" x="320" y="98" width="130" height="50" rx="5"/>
<text class="s mono" x="385" y="119.2" text-anchor="middle">2_abc</text>
<text class="s m" x="385" y="135.2" text-anchor="middle">n=1, seed 44</text>
<path class="la" d="M385,148 V178" marker-end="url(#vl02ea)"/>
<rect class="bx" x="20" y="180" width="440" height="50" rx="5"/>
<text x="240" y="200.9" text-anchor="middle">EngineCore</text>
<text class="s m" x="240" y="218.9" text-anchor="middle">3 normal requests; knows nothing of n</text>
<path class="lo" d="M130,230 V262" marker-end="url(#vl02eo)"/>
<path class="lo" d="M350,230 V262" marker-end="url(#vl02eo)"/>
<text class="s mono m" x="240" y="252" text-anchor="middle">get_outputs()</text>
<rect class="bxo" x="20" y="264" width="210" height="66" rx="5"/>
<text class="s" x="125" y="285.2" text-anchor="middle">DELTA / CUMULATIVE</text>
<text class="s m" x="125" y="301.2" text-anchor="middle">pass on at once,</text>
<text class="s m" x="125" y="317.2" text-anchor="middle">index = child</text>
<rect class="bxo" x="250" y="264" width="210" height="66" rx="5"/>
<text class="s" x="355" y="285.2" text-anchor="middle">FINAL_ONLY</text>
<text class="s mono m" x="355" y="301.2" text-anchor="middle">output_aggregator</text>
<text class="s m" x="355" y="317.2" text-anchor="middle">waits for all 3</text>
<path class="lo" d="M130,330 V354" marker-end="url(#vl02eo)"/>
<path class="lo" d="M350,330 V354" marker-end="url(#vl02eo)"/>
<rect class="bxo" x="20" y="356" width="440" height="40" rx="5"/>
<text class="s mono" x="240" y="380.2" text-anchor="middle">RequestOutput: outputs[0], [1], [2]</text>
<text class="s m" x="240" y="414" text-anchor="middle">seed + idx only when a seed is set</text>
</svg>
<figcaption>The frontend fans n out into child requests; the engine never sees n.</figcaption>
</figure>

On output, `ParentRequest.get_outputs(child_id, completion_output)`:
- Streaming (`DELTA` or `CUMULATIVE`): return the child output at once. Each `CompletionOutput.index` is the child index. `RequestOutputCollector.put()` uses `RequestOutput.add()`, which merges outputs by `index`. So children do not overwrite each other.
- `FINAL_ONLY`: store each final child output in `output_aggregator[index]`. Return the full list only when all children finished.
- `finished` is true only when `child_requests` is empty.

Abort of a parent ID aborts all children (`OutputProcessor.abort_requests()` looks up `parent_requests`).

### 14. Abort

There are three abort sources:
1. **Client disconnect.** `AsyncLLM.generate()` catches `asyncio.CancelledError` or `GeneratorExit` and calls `self.abort(q.request_id, internal=True)`.
2. **Explicit abort.** The API calls `AsyncLLM.abort(request_id)` with an external ID. `OutputProcessor.abort_requests()` maps the external ID to all internal IDs through `external_req_ids`.
3. **Stop string.** `process_outputs()` returns the ID in `reqs_to_abort`.

`OutputProcessor.abort_requests()` removes the `RequestState`. It also puts a final output with `finish_reason=ABORT` into the queue, so `generate()` ends cleanly. It returns internal IDs. The client sends `ABORT` with these IDs. `DPLBAsyncMPClient.abort_requests_async()` groups them by engine with `reqs_in_flight`.

In the engine, the abort goes to `aborts_queue` and `input_queue`. The busy loop applies it either between steps (`_handle_client_request`) or right before `update_from_output()` (`_process_aborts_queue`). Both call `scheduler.finish_requests(ids, FINISHED_ABORTED)`, which frees KV blocks.

**Internal vs external IDs.** `InputProcessor.assign_request_id()` saves the user's ID as `external_req_id` and sets `request_id = f"{external_req_id}-{random_uuid():.8}"`. So two user requests with the same ID do not collide in the engine. `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION` turns this off (deprecated).

### 15. Streaming output and streaming input

**Streaming output** uses `RequestOutputCollector` (`output_processor.py`). It holds at most one pending output and an `asyncio.Event`. `put()` stores the output, or merges it into the pending one with `RequestOutput.add(next, aggregate=...)`. `aggregate` is true for `DELTA` mode: text and token IDs are concatenated. So if the producer (output handler) is faster than the consumer (`generate()`), no output is lost and no queue grows. `generate()` reads with `q.get_nowait() or await q.get()`. This avoids a task switch when data is ready.

**Streaming input** (resumable requests). `generate()` can take an `AsyncGenerator[StreamingInput]` as the prompt. `_add_streaming_input_request()` starts a task `handle_inputs()`. Each input chunk becomes an `EngineCoreRequest` with `resumable=True` and the same internal ID. When the stream ends, it sends one final non-resumable request. `StreamingInputOutputCollector` does not merge outputs across chunk boundaries. Streaming input is refused for pooling, `n > 1`, `FINAL_ONLY`, or stop strings (`_validate_streaming_input_sampling_params`). In the engine, `Request` has `resumable` and the status `WAITING_FOR_STREAMING_REQ`.

### 16. Admission control

`AsyncLLM.check_admission()` runs before a request is registered. It raises `QueueOverflowError` if `max_num_queued_reqs` would be passed, and `MaxQueuedTokensError` if the prompt tokens of prefilling requests reach `max_num_queued_tokens`. Both become HTTP 503 (per the docstring). With many API servers, each server writes its own count into a shared `RawArray` slot through `SharedAdmissionStats` (`admission_control.py`). Slots are 64 bytes apart to avoid false sharing of CPU cache lines. Readers sum all slots.

### 17. Data parallel: coordinator and waves

For DP > 1 with a MoE model, every DP rank must run the same number of forward passes. The expert layers use collective communication across ranks. So an idle rank must still run "dummy" batches while others work.

`run_engine_core()` creates `DPEngineCoreProc` only when `data_parallel and model_config.is_moe`. For dense models each rank is independent: `parallel_config.reconfigure_for_independent_dp_rank()` and a plain `EngineCoreProc`.

`DPEngineCoreProc.run_busy_loop()` adds to the base loop:
- If no real step ran but `engines_running` is true, run `execute_dummy_batch()`.
- `_has_global_unfinished_reqs()` does a CPU all-reduce across ranks every `dp_sync_interval` steps (and on step 1). This decides if any rank still has work.
- When all ranks are idle, the wave ends. Rank 0 sends `EngineCoreOutputs(wave_complete=current_wave)` to the coordinator. `current_wave` increases.

A **request wave** is one period where all engines run. `DPCoordinatorProc` tracks `current_wave` and `engines_running`. When an idle engine gets a request, `DPEngineCoreProc.add_request()` sets `engines_running = True` and sends `start_wave` to the coordinator. The coordinator broadcasts `START_DP_WAVE` to the other engines (`_send_start_wave()`), so they join. The coordinator also publishes `(counts, wave, running)` to frontends at most every 100 ms (`min_stats_update_interval_ms`). `DPAsyncMPClient` reads it in `run_engine_stats_update_task()`.

### 18. Pause, sleep and checkpoints (short)

These are utility calls into `EngineCore`:
- `pause_scheduler(mode)` with `PauseMode` `"abort"`, `"wait"` or `"keep"`. While paused, new adds are rejected with a retryable error (`_reject_add_while_paused`).
- `sleep()` / `wake_up()` free and restore GPU memory (weights and/or KV cache).
- `checkpoint_prepare()` / `checkpoint_restore()` use `checkpoint_resources.prepare()` and `restore()`. They release KV cache or weights, pause the KV connector and call `checkpoint_prepare` on the workers through `collective_rpc`.

### 19. Multimodal tensor IPC

When `multimodal_config.mm_tensor_ipc == "torch_shm"`, `launch_core_engines()` makes one `get_mp_context().Queue()`. The frontend `MsgpackEncoder` gets a `TensorIpcSender` as its out-of-band consumer. Large tensors are moved to shared memory (`share_memory_()`) and put on the queue. The message only holds `{"sender_id", "message_id", "tensor_id"}`. In the engine, `TensorIpcReceiver` drains the queue into buffers until it finds the matching tensor. The docstring says this path supports DP = 1 only.

### Sequence of one request across processes

```mermaid
sequenceDiagram
    accTitle: Sequence of one request across processes
    accDescr: Sequence: generate(prompt, params, id); InputProcessor.process_inputs to EngineCoreRequest; assign_request_id and check_admission; OutputProcessor.add_request makes RequestState ...
    participant U as Client
    participant G as AsyncLLM_generate
    participant OH as output_handler_task
    participant C as AsyncMPClient
    participant IN as EC_input_thread
    participant BL as EC_busy_loop
    participant W as Workers
    participant OUT as EC_output_thread
    U->>G: generate(prompt, params, id)
    G->>G: InputProcessor.process_inputs to EngineCoreRequest
    G->>G: assign_request_id and check_admission
    G->>G: OutputProcessor.add_request makes RequestState and queue
    G->>C: add_request_async(request)
    C->>IN: ZMQ ROUTER multipart ADD plus msgpack frames
    IN->>IN: decode and preprocess_add_request to Request
    IN->>BL: input_queue.put ADD
    BL->>BL: scheduler.add_request
    loop every engine step
        BL->>BL: scheduler.schedule
        BL->>W: execute_model non_block
        W-->>BL: ModelRunnerOutput with sampled token ids
        BL->>BL: scheduler.update_from_output and check_stop
        BL->>OUT: output_queue.put EngineCoreOutputs
        OUT->>C: ZMQ PUSH msgpack frames
        C->>OH: asyncio outputs_queue
        OH->>OH: process_outputs detokenize and stop strings
        OH->>G: RequestOutputCollector.put RequestOutput
        G-->>U: yield RequestOutput
    end
    Note over OH,C: if a stop string matched, abort_requests_async sends ABORT
    Note over BL: finished request is freed in the scheduler
```

### Busy loop flow

```mermaid
flowchart TD
    accTitle: Busy loop flow
    accDescr: Flowchart: run_busy_loop(); _handle_shutdown() says keep running?; raise SystemExit; _process_input_queue(); has_work()?; block on input_queue.get(); ...
    S["run_busy_loop()"] --> H{"_handle_shutdown() says keep running?"}
    H -- "no" --> X["raise SystemExit"]
    H -- "yes" --> P["_process_input_queue()"]
    P --> W{"has_work()?"}
    W -- "no" --> B["block on input_queue.get()"]
    B --> D["_handle_client_request()"]
    D --> W
    W -- "yes" --> R["drain remaining inputs"]
    R --> F["_process_engine_step()"]
    F --> ST["step_fn(): step or step_with_batch_queue"]
    ST --> SC["scheduler.schedule()"]
    SC --> EX["executor.execute_model(non_block=True)"]
    EX --> WT["_wait_for_output(): handle ADD and ABORT while waiting"]
    WT --> AB["_process_aborts_queue()"]
    AB --> UP["scheduler.update_from_output()"]
    UP --> Q["output_queue.put per client_index"]
    Q --> PS["post_step(): draft token ids"]
    PS --> H
```

## Key data structures

### `EngineCoreRequest` (`vllm/v1/engine/__init__.py`, msgspec Struct, frontend → engine)

| Field | Meaning |
| - | - |
| `request_id` | Internal ID (user ID plus 8 random chars). |
| `prompt_token_ids` | Prompt tokens. A numpy `int32` array on the wire (`_with_packed_prompt`). |
| `mm_features` | Multimodal feature specs (hashes, tensors, positions). |
| `sampling_params` / `pooling_params` | Exactly one is set. `params` property returns it. |
| `arrival_time` | Time the frontend got the request. |
| `lora_request`, `cache_salt` | LoRA adapter; salt for prefix-cache isolation. |
| `data_parallel_rank` | Forced DP rank, or `None` for load balancing. |
| `prompt_embeds` | Optional prompt embedding tensor. |
| `client_index` | Which frontend gets the outputs. Set by `AsyncMPClient.add_request_async()`. |
| `current_wave` | DP wave number at send time. |
| `priority` | For priority scheduling. |
| `resumable` | True for streaming-input chunks. |
| `external_req_id` | The user's original request ID. |
| `abort_immediately` | Add, then abort at once (used to free KV-transfer resources). |
| `block_hashes` | Optional prompt block hashes computed by the frontend. |

### `EngineCoreOutput` / `EngineCoreOutputs` (engine → frontend)

| `EngineCoreOutput` field | Meaning |
| - | - |
| `request_id` | Internal ID. |
| `new_token_ids` | Tokens made this step. |
| `new_prompt_logprobs_tensors` | Prompt logprobs for this prefill chunk. |
| `pooling_output` | Embedding or score tensor for pooling models. |
| `finish_reason` | `FinishReason` (`STOP`, `LENGTH`, `ABORT`, `ERROR`, `REPETITION`), or `None`. An `IntEnum` for compact encoding. |
| `stop_reason` | Stop token ID or string. |
| `events` | `EngineCoreEvent` list (`QUEUED`, `SCHEDULED`, `PREEMPTED`) with monotonic timestamps. |
| `kv_transfer_params` | Data for disaggregated prefill. |
| `prefill_stats` | Cached-token counts after prefill. |
| `error` | `RequestError` for a request-level failure. |
| `finished` (property) | `finish_reason is not None`. |

| `EngineCoreOutputs` field | Meaning |
| - | - |
| `engine_index` | Which DP engine sent it. |
| `outputs` | List of `EngineCoreOutput`. |
| `scheduler_stats` | Stats for logging and load balancing. |
| `timestamp` | `time.monotonic()` at creation (`__post_init__`). |
| `utility_output` | Reply to a utility call. |
| `finished_requests` | IDs that finished since the last send. Used for routing cleanup. |
| `wave_complete`, `start_wave` | DP wave events. |
| `packed_logprobs` | Sample logprobs for all requests in this message. |
| `weight_version` | Weight version string. |

### `Request` (`vllm/v1/request.py`, engine-side state)

| Field | Meaning |
| - | - |
| `request_id`, `client_index`, `priority` | Copied from `EngineCoreRequest`. |
| `status` | `RequestStatus`: `WAITING`, `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`, `WAITING_FOR_REMOTE_KVS`, `WAITING_FOR_STREAMING_REQ`, `RUNNING`, `PREEMPTED`, then finished states. `is_finished()` is `status > PREEMPTED`. |
| `num_computed_tokens` | Tokens already in KV cache. |
| `_output_token_ids`, `_all_token_ids` | Output and prompt+output tokens. Exposed read-only as `ConstantList` (`vllm/v1/utils.py`). |
| `max_tokens` | From sampling params (1 for pooling). |
| `block_hashes` | Prefix-cache hashes, updated by `append_output_token_ids()` → `update_block_hashes()`. |
| `resumable`, `abort_immediately` | Streaming-input and KV-cleanup flags. |

### Frontend state

| Class | Main fields |
| - | - |
| `OutputProcessor` | `request_states: dict[str, RequestState]`, `parent_requests: dict[str, ParentRequest]`, `external_req_ids: dict[str, list[str]]`, `lora_states`, `stream_interval`. |
| `RequestState` | `request_id`, `external_req_id`, `parent_req`, `request_index`, `output_kind`, `prompt`, `prompt_token_ids`, `detokenizer`, `logprobs_processor`, `queue`, `is_prefilling`, `stats`, `stream_interval`, `sent_tokens_offset`, `input_chunk_queue`. |
| `ParentRequest` | `request_id`, `external_req_id`, `sampling_params`, `child_requests: set[str]`, `output_aggregator`, `cached_child_sampling_params`, `num_cached_tokens`. |
| `RequestOutputCollector` | `aggregate` (true for DELTA), `output` (one pending item), `ready: asyncio.Event`. |
| `BackgroundResources` | `ctx`, `engine_manager`, `coordinator`, sockets, `output_queue_task`, `engine_dead`, `stop_requested`. Finalizer for clean shutdown. |

### User-facing outputs (`vllm/outputs.py`)

| Class | Main fields |
| - | - |
| `RequestOutput` | `request_id` (external), `prompt`, `prompt_token_ids`, `prompt_logprobs`, `outputs: list[CompletionOutput]`, `finished`, `metrics`, `num_cached_tokens`, `kv_transfer_params`. `add()` merges chunks by `index`. |
| `CompletionOutput` | `index`, `text`, `token_ids`, `cumulative_logprob`, `logprobs`, `finish_reason` (string), `stop_reason`, `lora_request`. |
| `PoolingRequestOutput` | `request_id`, `outputs` (a `PoolingOutput` with `data` tensor), `prompt_token_ids`, `finished`. |

### Worker outputs (`vllm/v1/outputs.py`)

| Class | Main fields |
| - | - |
| `ModelRunnerOutput` | `req_ids`, `sampled_token_ids: list[list[int]]`, `logprobs: LogprobsLists`, `prompt_logprobs_dict`, `pooler_output`, `kv_connector_output`, `num_nans_in_logits`, `iteration_records`. This is what `update_from_output()` consumes. |
| `LogprobsLists` | numpy `logprob_token_ids`, `logprobs`, `sampled_token_ranks`, `cu_num_generated_tokens`. |
| `LogprobsTensors` | torch versions of the same. |

## Pseudocode

### EngineCore step and busy loop (simplified)

```python
# Simplified from vllm/v1/engine/core.py
class EngineCore:
    def step(self):
        if not self.scheduler.has_requests():
            return {}, False
        sched_out = self.scheduler.schedule()
        fut = self.model_executor.execute_model(sched_out, non_block=True)
        grammar = self.scheduler.get_grammar_bitmask(sched_out)  # CPU, overlaps GPU
        model_out = self._wait_for_output(fut)       # also reads new inputs
        if model_out is None:                        # sampling is a 2nd call
            model_out = self.model_executor.sample_tokens(grammar)
        self._process_aborts_queue()                 # drop aborted reqs first
        outs = self.scheduler.update_from_output(sched_out, model_out)
        return outs, sched_out.total_num_scheduled_tokens > 0  # {client_idx: EngineCoreOutputs}

class EngineCoreProc(EngineCore):
    def run_busy_loop(self):
        while self._handle_shutdown():
            while self._deferred_inputs:
                self._handle_client_request(*self._deferred_inputs.popleft())
            while not self.has_work():
                self._handle_client_request(*self.input_queue.get())  # block
            while not self.input_queue.empty():
                self._handle_client_request(*self.input_queue.get_nowait())
            outs, ran = self.step_fn()
            for client_idx, eco in (outs or {}).items():
                self.output_queue.put_nowait((client_idx, eco))
            self.post_step(ran)
        raise SystemExit
```

### IO threads (simplified)

```python
# Simplified from EngineCoreProc.process_input_sockets / process_output_sockets
def input_thread(self, sockets):
    while True:
        for sock, _ in poller.poll():
            type_frame, *frames = sock.recv_multipart(copy=False)
            kind = EngineCoreRequestType(bytes(type_frame.buffer))
            if kind == ADD:
                req = add_decoder.decode(frames)          # EngineCoreRequest
                payload = self.preprocess_add_request(req) # -> (Request, wave)
            else:
                payload = generic_decoder.decode(frames)
                if kind == ABORT:
                    self.aborts_queue.put_nowait(payload)  # early path
            self.input_queue.put_nowait((kind, payload))

def output_thread(self, push_sockets):
    while True:
        item = self.output_queue.get()
        if item == b"ENGINE_CORE_DEAD":
            for s in push_sockets: s.send(item)
            break
        client_idx, eco = item
        frames = encoder.encode_into(eco, reuse_buffer())  # msgpack + raw buffers
        push_sockets[client_idx].send_multipart(frames, copy=False)
```

### Frontend output processing (simplified)

```python
# Simplified from OutputProcessor.process_outputs
def process_outputs(self, ecos, packed_logprobs):
    to_abort = []
    for i, eco in enumerate(ecos):
        st = self.request_states.get(eco.request_id)
        if st is None:
            continue                              # already aborted
        finish, stop = eco.finish_reason, eco.stop_reason
        stop_str = st.detokenizer.update(eco.new_token_ids, finish == STOP)
        if stop_str:                              # stop strings live here
            finish, stop = FinishReason.STOP, stop_str
        st.logprobs_processor.update_from_output(eco, packed_logprobs, i)
        out = st.make_request_output(eco.new_token_ids, None, finish, stop)
        if out is not None:
            st.queue.put(out) if st.queue else self._results.append(out)
        if finish is not None:
            self._finish_request(st)
            if not eco.finished:                  # engine still runs it
                to_abort.append(eco.request_id)
    return to_abort
```

### Parallel sampling fan-out (simplified)

```python
# Simplified from AsyncLLM.add_request and ParentRequest
parent = ParentRequest(request)                 # holds n, child ids, aggregator
for idx in range(params.n):
    child_id = f"{idx}_{request.request_id}"
    child_params = copy(params); child_params.n = 1
    if params.seed is not None:
        child_params.seed = params.seed + idx   # distinct but reproducible
    child = request if idx == params.n - 1 else copy(request)
    child.request_id, child.sampling_params = child_id, child_params
    output_processor.add_request(child, prompt_text, parent, idx, queue)
    await engine_core.add_request_async(child)  # engine sees n plain requests

def get_outputs(parent, child_id, completion):  # called per child output
    if completion.finished():
        parent.child_requests.discard(child_id)
    if parent.sampling_params.output_kind != FINAL_ONLY:
        return [completion], not parent.child_requests
    parent.output_aggregator[completion.index] = completion
    done = not parent.child_requests
    return (parent.output_aggregator if done else []), done
```

### Stop string check with hold-back (simplified)

```python
# Simplified from BaseIncrementalDetokenizer
def update(self, new_ids, stop_terminated):
    if stop_terminated and not self.include_stop_str_in_output:
        last = new_ids[-1]; new_ids = new_ids[:-1]   # do not decode stop token
    for t in new_ids:
        self.token_ids.append(t)
        self.output_text += self.decode_next(t)
    if self.stop and self.num_output_tokens() > self.min_tokens:
        hit = check_stop_strings(self.output_text, new_char_count, self.stop,
                                 self.include_stop_str_in_output)
        if hit:
            stop_str, cut = hit
            if cut != -1:
                self.output_text = self.output_text[:cut]
            return stop_str
    return None

def get_next_output_text(self, finished, delta):
    hold = 0 if finished else self.stop_buffer_length   # max(len(stop)) - 1
    end = len(self.output_text) - hold
    text = self.output_text[self._last_output_text_offset:end] if delta else self.output_text[:end]
    self._last_output_text_offset = max(self._last_output_text_offset, end)
    return text
```

## Knobs

| Knob | Where read | Effect |
| - | - | - |
| `VLLM_ENABLE_V1_MULTIPROCESSING` (default `1`) | `LLMEngine.from_engine_args()` / `from_vllm_config()` | `1` → `SyncMPClient` (separate EngineCore process). `0` → `InprocClient`. |
| `VLLM_WORKER_MULTIPROC_METHOD` (default `fork`) | `get_mp_context()` in `vllm/utils/system_utils.py` | Start method for EngineCore, coordinator and worker processes. Forced to `spawn` in some cases; the CLI sets `spawn`. |
| `VLLM_ENGINE_READY_TIMEOUT_S` | `MPClient.__init__()` | Deadline for engine "ready" messages, only if set explicitly. |
| `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` (default 128) | `AsyncLLM._run_output_handler()` | Max outputs processed before yielding the event loop. |
| `VLLM_MSGPACK_ZERO_COPY_THRESHOLD` (default 256) | `MsgpackEncoder.__init__()` | Byte size above which tensors/arrays go as separate zero-copy frames. |
| `VLLM_ALLOW_INSECURE_SERIALIZATION` (default `0`) | `MsgpackEncoder.enc_hook()`, `MsgpackDecoder` | Allow pickle fallback and typed utility results. |
| `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION` | `InputProcessor.assign_request_id()` | Do not add the random suffix to request IDs (deprecated). |
| `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS` | `BackgroundResources.__call__()` | Timeout for engine process shutdown during client cleanup. |
| `--shutdown-timeout` → `VllmConfig.shutdown_timeout` (default 0) | `EngineCoreProc._handle_shutdown()` | 0 = abort in-flight requests on shutdown; >0 = drain. |
| `--api-server-count` | `run_multi_api_server()` in `vllm/entrypoints/cli/serve.py` | Number of API server processes. |
| `SchedulerConfig.stream_interval` (default 1) | `OutputProcessor` → `RequestState.make_request_output()` | Emit streaming output every N tokens. `SamplingParams.stream_interval` can only raise it. |
| `SchedulerConfig.max_num_queued_reqs`, `max_num_queued_tokens` (default `None`) | `AsyncLLM.check_admission()` | Admission limits (HTTP 503 on overflow). |
| `SchedulerConfig.async_scheduling`, `async_scheduling_depth` (default 2) | `VllmConfig.max_concurrent_batches`, `EngineCore.__init__()` | Turns on the batch queue and its depth. |
| `SchedulerConfig.prefill_schedule_interval` (default 1) | `EngineCore._should_throttle_prefills()` | Admit new prefills only every Nth step. |
| `ParallelConfig.pipeline_parallel_size` | `VllmConfig.max_concurrent_batches` | PP size sets batch queue size. |
| `ParallelConfig.distributed_executor_backend` (`uni`, `mp`, `ray`, `external_launcher`) | `Executor.get_class()` | Decides if workers are separate processes. |
| `ParallelConfig.data_parallel_size`, `data_parallel_external_lb` | `make_async_mp_client()`, `launch_core_engines()` | Picks DP client class; number of EngineCore processes. |
| `ParallelConfig.dp_sync_interval` | `DPEngineCoreProc._has_global_unfinished_reqs()` | How often DP ranks all-reduce "has unfinished". |
| `--data-parallel-coordinator-startup-timeout-seconds` | `DPCoordinator.wait_for_startup()` | Coordinator start deadline. |
| `MultiModalConfig.mm_tensor_ipc` (`"torch_shm"`) | `launch_core_engines()`, `MPClient.__init__()` | Use shared-memory tensor queue for multimodal tensors. |
| `SamplingParams.output_kind` (`CUMULATIVE`, `DELTA`, `FINAL_ONLY`) | `RequestState`, `RequestOutputCollector` | Streaming mode. |
| `SamplingParams.n`, `seed` | `ParentRequest` | Parallel sampling fan-out and per-child seeds. |
| `SamplingParams.stop`, `include_stop_str_in_output`, `min_tokens` | `BaseIncrementalDetokenizer` | Stop strings and hold-back length. |

## How it connects

**Receives from:**
- **Entrypoints** (`vllm/entrypoints/`): the OpenAI server calls `AsyncLLM.generate()` / `encode()` / `abort()` through the `EngineClient` interface in `vllm/engine/protocol.py`. `build_async_engine_client_from_engine_args()` in `vllm/entrypoints/launchers/api_server/entry.py` creates the `AsyncLLM`. The offline `LLM` class creates `LLMEngine.from_engine_args()` and calls `step()`.
- **Config** (`vllm/engine/arg_utils.py`): `EngineArgs.create_engine_config()` builds the `VllmConfig`.
- **Inputs / renderer** (`vllm/v1/engine/input_processor.py`, `vllm/renderers`): `InputProcessor.process_inputs()` gives the `EngineCoreRequest`.

**Gives to:**
- **Scheduler** (`vllm/v1/core/sched/scheduler.py`): `add_request()`, `finish_requests()`, `schedule()`, `update_from_output()`, `get_grammar_bitmask()`. The scheduler owns the `Request` objects and the KV cache manager.
- **Executor and workers** (`vllm/v1/executor/`, `vllm/v1/worker/`): `execute_model()`, `sample_tokens()`, `execute_dummy_batch()`, `collective_rpc()`, `determine_available_memory()`, `initialize_from_config()`, `compile_or_warm_up_model()` (the last three during `EngineCore._initialize_kv_caches()`).
- **Structured output** (`vllm/v1/structured_output/`): `StructuredOutputManager.grammar_init()` in `preprocess_add_request()`.
- **Metrics** (`vllm/v1/metrics/`): `IterationStats`, `SchedulerStats`, `StatLoggerManager.record()`.
- **Users**: `RequestOutput` / `PoolingRequestOutput` objects.

## Not confirmed

- The exact message flow inside `wait_for_engine_startup()` (frontend side of the handshake) beyond what `EngineCoreProc.startup_handshake()` shows was not read line by line (not confirmed in detail).
- The Ray data-parallel path (`CoreEngineActorManager`, `EngineCoreActor`, `DPMoEEngineCoreActor`) was only skimmed. Its startup differs from the process path (not confirmed in detail).
- Fault-tolerance (`EngineCoreSentinel`, `FT_PAUSE`) and elastic expert parallel scaling (`eep_*` methods) exist in the engine code but were not traced (not confirmed in detail).
- `docs/design/multiprocessing.md` describes the state "at the time of writing in December 2024". The current code still matches its main rules (default `fork`, forced `spawn` on CUDA init, CLI uses `spawn`), but its v0 links and `multiproc_xpu_executor` notes are stale.
