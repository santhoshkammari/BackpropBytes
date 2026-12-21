# 01. Entrypoints and the HTTP server

> Scope: `python/sglang/launch_server.py`, `python/sglang/srt/entrypoints/`, `python/sglang/srt/server_args.py` (`PortArgs`). Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart TD
  A["CLI: python -m sglang.launch_server"] --> B["launch_server.run_server"]
  B --> C["http_server.launch_server"]
  C --> D["Engine._launch_subprocesses"]
  D --> E["TokenizerManager in the main process"]
  D --> F["Scheduler child processes"]
  D --> G["DetokenizerManager child process"]
  C --> H["FastAPI app plus uvicorn or Granian"]
  H --> E
  E -->|"ZMQ"| F
  F -->|"ZMQ"| G
  G -->|"ZMQ"| E
```

The server has two halves. One half is an ordinary Python web server. The other half is a set of child processes that own the GPU. The entrypoint code is the glue: it parses arguments, starts the children, and then runs the web server in the main process.

## What this part does

- **In:** command-line flags, a model path, and HTTP requests in many API shapes.
- **Out:** a running server that answers `/v1/chat/completions`, `/v1/completions`, `/generate`, `/encode`, `/v1/embeddings` and many control routes, and that shuts down cleanly.
- **Why it exists:** Python's global interpreter lock (GIL) lets only one thread run Python bytecode at a time. Web parsing and tokenizing would compete with the GPU scheduling loop. So SGLang puts the GPU loop in its own process and keeps the web work in the main process.

## File map

| Path | One line |
| - | - |
| `python/sglang/launch_server.py` | CLI shim: `run_server(server_args)` calls `http_server.launch_server`. |
| `python/sglang/srt/entrypoints/http_server.py` | The FastAPI `app`, every HTTP route, warmup, uvicorn/Granian launch, and `launch_server`. 3,600+ lines. |
| `python/sglang/srt/entrypoints/engine.py` | `Engine`, the Python API. Launches scheduler, tokenizer and detokenizer processes and exposes `generate`, `encode`, weight updates, LoRA, sessions. |
| `python/sglang/srt/entrypoints/EngineBase.py` | The abstract API that `Engine` implements. |
| `python/sglang/srt/entrypoints/openai/` | OpenAI-compatible request and response adapters: `serving_chat.py`, `serving_completions.py`, `serving_embedding.py`, `protocol.py`, and per-model wire formats. |
| `python/sglang/srt/entrypoints/anthropic/`, `cohere/`, `ollama/`, `systemone/` | Other API dialects, mounted on the same app. |
| `python/sglang/srt/server_args.py` | `ServerArgs` and `PortArgs`, the IPC addresses every process shares. |
| `python/sglang/srt/entrypoints/http_server_engine.py` | An engine that talks to a server over HTTP instead of spawning one. |

## How it works, step by step

### 1. From CLI to `launch_server`

`launch_server.py` is tiny. It builds `ServerArgs` from the command line (`ServerArgs.add_cli_args` / `from_cli_args` in `server_args.py`) and calls `run_server`. `run_server` calls `launch_server` in `entrypoints/http_server.py`. `ServerArgs.resolve_once()` then runs the resolution pipeline in `arg_groups/pipeline.py`: defaults, platform hooks, model config, parallelism checks. It runs exactly once, because the handlers are not idempotent over their own output.

### 2. Reserving the HTTP socket

`launch_server` first calls `_reserve_http_socket(server_args)` and `_limit_tokenizer_intra_op_threads()`. Reserving the socket before anything starts means a busy port fails immediately, and the same socket can be handed to several worker processes later.

### 3. Launching the engine subprocesses

`Engine._launch_subprocesses` is the heart of the startup:

1. `server_args.resolve_once()`, `check_server_args()`, `resolve_auto_parsers()`.
2. `publish(server_args, role="tokenizer")` builds the runtime context: config namespaces (`serving`, `parallel`, `memory`, `exec`, ...) that the rest of the code reads through `runtime_context`.
3. `PortArgs.init_new(server_args)` picks the ZMQ IPC endpoint names and the NCCL port. On one node it uses `ipc://` temporary files. With DP attention across nodes it derives TCP ports from `--dist-init-addr`.
4. `_launch_scheduler_processes` spawns one scheduler process per rank (TP rank × PP rank), or a `DataParallelController` when there is more than one DP rank. Each child gets its args over a `multiprocessing.Pipe`.
5. `_launch_detokenizer_subprocesses` starts the detokenizer process (or several under multi-tokenizer mode).
6. `init_tokenizer_manager` builds the `TokenizerManager` in the main process.

The child processes are real OS processes (`mp.Process` with the `spawn` start method). They inherit nothing but pickled args, which is why `ServerArgs` must be picklable and why the runtime context is rebuilt in each child.

### 4. The three IPC channels

`PortArgs` (in `server_args.py`) is the contract:

| Field | Direction |
| - | - |
| `scheduler_input_ipc_name` | TokenizerManager → Scheduler rank 0 |
| `detokenizer_ipc_name` | Scheduler → DetokenizerManager |
| `tokenizer_ipc_name` | DetokenizerManager → TokenizerManager |
| `metrics_ipc_name` | Scheduler → metrics receiver |
| `nccl_port` | Torch distributed initialization |
| `tokenizer_worker_ipc_name` | Multi-tokenizer router, when `--tokenizer-worker-num > 1` |

The sockets are ZMQ PUSH/PULL pairs, so the sender never blocks on a slow receiver for long, and each side is a separate process.

### 5. The FastAPI app

`app = FastAPI(...)` is created at module import in `http_server.py`. The `lifespan` function (line 338) starts and stops global state around server life. Requests are parsed by `ORJSONRequest` / `ORJSONRoute`, a faster JSON path than the default.

The routes fall into groups:

- **OpenAI style:** `/v1/completions`, `/v1/chat/completions`, `/v1/embeddings`, `/v1/models`, `/v1/responses`, `/v1/score`, `/v1/rerank`.
- **SGLang native:** `/generate`, `/encode`, `/classify`.
- **Other dialects:** `/v1/messages` (Anthropic), `/api/chat`, `/api/generate`, `/api/tags`, `/api/show` (Ollama), `/v2/embed` (Cohere), `/v1/systemone`, `/invocations` (SageMaker), `/vertex_generate`.
- **Health:** `/health`, `/health_generate`, `/ready`, `/ping`.
- **Control:** `/flush_cache`, `/abort_request`, `/start_profile`, `/stop_profile`, `/update_weights_from_disk`, `/update_weights_from_tensor`, `/load_lora_adapter`, `/open_session`, `/pause_generation`, `/continue_generation`, `/set_internal_state`, `/hicache/storage-backend`.

A generation route does little work itself. It validates the body, converts it into `GenerateReqInput`, then iterates over `tokenizer_manager.generate_request(...)`, which yields per-request outputs. If `stream` is set, the route wraps that iterator in a `StreamingResponse` of server-sent events; otherwise it collects the results and returns JSON.

### 6. Running the web server

`_setup_and_run_http_server` stores the `_GlobalState` (tokenizer manager, template manager, scheduler info), writes the multi-tokenizer arguments to shared memory if needed, and then starts the listener. With one tokenizer worker the default is `uvicorn` (or Granian when HTTP/2 is enabled). With several workers it uses `_ReusePortMultiprocess`, where each worker binds the same reserved socket with `SO_REUSEPORT`. A `SubprocessWatchdog` watches the scheduler children, and SIGQUIT/SIGTERM handlers drain or kill them.

Before the server is marked ready, `_execute_server_warmup` sends real requests through the whole stack: a text request, and for vision models an image request. Warmup also triggers CUDA graph capture where that is lazy. `/health` returns 503 until the server is ready.

### 7. The Rust server option

`SGLANG_RUST_SERVER=1` moves the HTTP listener, tokenizer and detokenizer into the Rust server (`srt/rust_server/`). In that mode the Python main process does not run uvicorn at all: it starts the sidecar and waits for the drain signal. The scheduler processes are unchanged. The Rust path is an alternative front end, not a different engine.

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `ServerArgs` | `server_args.py` | Model path, TP/PP/EP/DP sizes, memory fraction, attention backend, port, grammar and parser options, hundreds of knobs. It is assembled from field namespaces in `arg_groups/fields/`. |
| `PortArgs` | `server_args.py` | The IPC names listed above plus `instance_id` and `decoupled_spec_ipc_config`. |
| `_GlobalState` | `http_server.py` | `tokenizer_manager`, `template_manager`, `scheduler_info`. |
| `SchedulerInitResult` | `engine.py` | The child processes, their init pipes, readiness barrier, and reserved sockets. |
| `Engine` | `engine.py` | Holds the launched processes and offers the Python API: `generate`, `encode`, `rerank`, `update_weights_*`, `load_lora_adapter`, `shutdown`. |

## Pseudocode

Simplified startup:

```python
def launch_server(server_args):
    socket = reserve_http_socket(server_args)          # fail fast on a busy port
    tm, template_mgr, port_args, ranks, watchdog = Engine._launch_subprocesses(server_args)
    # ranks: scheduler child processes (TP x PP, or a DP controller)

    set_global_state(tokenizer_manager=tm, template_manager=template_mgr,
                     scheduler_info=ranks.info)

    if not SGLANG_RUST_SERVER:
        wait_for_schedulers_ready(ranks)                # each child writes over its pipe
        execute_server_warmup(server_args)              # real requests through the stack
        uvicorn.run(app, host, port, workers=tokenizer_worker_num)
    else:
        with rust_server_sidecar():
            wait_for_schedulers_to_exit()
```

One generation route, simplified:

```python
@app.post("/v1/chat/completions")
async def chat(request, raw_request):
    obj = adapt_openai_request(request)                 # -> GenerateReqInput
    outputs = tokenizer_manager.generate_request(obj, raw_request)
    if request.stream:
        return StreamingResponse(sse(outputs))
    return JSONResponse(await gather(outputs))
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `--host`, `--port` | `ServerArgs`, `_setup_and_run_http_server` | Where uvicorn listens. |
| `--tokenizer-worker-num` | `ServerArgs`, `_ReusePortMultiprocess` | Number of HTTP/tokenizer worker processes. |
| `--enable-metrics`, `--metrics-server-port` | `PortArgs.init_new`, metrics setup | Prometheus endpoint and its socket. |
| `--dist-init-addr`, `--nnodes`, `--node-rank` | `PortArgs.init_new`, parallel init | Multi-node layout. |
| `--dp-size`, `--tp-size`, `--pp-size`, `--ep-size` | `_launch_scheduler_processes` | How many scheduler children, and how they are grouped. |
| `--enable-http2` | `_setup_and_run_http_server` | Switches from uvicorn to Granian. |
| `SGLANG_RUST_SERVER` | `launch_server`, `_setup_and_run_http_server` | Use the Rust front end. |
| `SGLANG_BLOCK_NONZERO_RANK_CHILDREN` | `_launch_subprocesses` | Whether a non-zero node rank blocks in the launch call. |

## How it connects

- **← From nothing.** This is the top of the stack.
- **→ To §02:** the `TokenizerManager` it creates handles every request.
- **→ To §03:** the scheduler children it spawns are the GPU loop.
- **→ To §11:** rank ranges and DP controller layout come from the parallel config.
- **→ To §14:** nearly every decision here reads `ServerArgs`, which §14 explains.

## Not confirmed

- The exact number and identity of routes changes quickly; the list above is a group map, not a complete inventory.
- I did not trace the Rust server's internal routing beyond confirming that it exists and replaces the Python listener.
