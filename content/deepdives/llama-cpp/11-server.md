# 11. The llama-server

> Scope: `tools/server/` (`main.cpp`, `server.cpp`, `server-context.*`, `server-http.*`, `server-queue.*`, `server-task.*`, `server-chat.*`, `server-common.*`, `server-models.*`, `server-models-sched.*`, `server-stream.*`, `server-realtime.*`, `server-mcp.*`, `server-schema.*`, `server-service.*`, `server-decision.*`, `server-tools.*`, `server-connect.*`, `server-cors-proxy.h`, `README.md`). Source: llama.cpp commit 6a72ead.

## In one picture

`llama-server` is the network front end of llama.cpp. It loads a model, accepts HTTP requests, turns each request into a task, schedules the task on a slot, runs tokens through `llama_context`, samples output, and sends the result back to the client.

The folder has three layers:

- **HTTP layer.** `server-http.*` wraps cpp-httplib. It owns the socket, the thread pool and the middleware (API key, server state, CORS).
- **Route layer.** `server_routes` in `server-context.*` holds one lambda per endpoint. `server_register_routes()` in `server.cpp` binds those lambdas to URL paths.
- **Engine layer.** `server_context_impl` owns the `llama_context`, the slots and the main loop. `server_queue` carries tasks in. The response queue carries results out.

```mermaid
flowchart TD
    CL["HTTP client"]
    HS["server_http_context, cpp-httplib"]
    MW["middleware: API key, state, CORS"]
    RT["server_routes handlers"]
    RQ["server_queue, task queue"]
    LK["server_context main loop"]
    SL["slots, one per parallel request"]
    LC["llama_context"]
    SP["sampler chain"]
    RS["response queue"]
    RD["server_response_reader next"]
    OU["SSE or JSON writer"]
    RO["router proxies"]
    MO["server_models registry"]
    CH["child llama-server processes"]

    CL --> HS
    HS --> MW
    MW --> RT
    RT --> RQ
    RQ --> LK
    LK --> SL
    SL --> LC
    LC --> SP
    SP --> RS
    RS --> RD
    RD --> OU
    OU --> CL
    RT --> RO
    RO --> MO
    MO --> CH
```

Read the diagram from top to bottom. A client hits the HTTP layer. The middleware checks the key. The route handler builds a task and posts it. The main loop picks the task, assigns a slot, decodes and samples. Each result goes back on the response queue. The HTTP thread, still blocked in `next()`, writes the bytes to the socket. In router mode the handler does not build a task: it forwards the request to a child process that owns the model.

## What this part does

The server has three jobs.

1. **Serve the API.** It speaks the native llama.cpp API and several OpenAI-compatible APIs. It also serves Anthropic-style messages, audio, embeddings, reranking and a WebSocket realtime endpoint.
2. **Schedule inference.** Many requests share one GPU. The server keeps a fixed number of slots, batches their tokens together, reuses prompt prefixes and shifts context when the window is full.
3. **Manage models in router mode.** One router process can spawn, load, sleep, evict and proxy to many model instances.

It does not implement attention, sampling math or tokenization. Those live in `llama/`, `common/` and `mtmd/`. The server organizes them.

A process has one of four roles (`server_role_type`, `server-common.h:811`):

- `SERVER_ROLE_ROUTER`: no model. It lists models, spawns instances and proxies requests.
- `SERVER_ROLE_INSTANCE`: serves one model, alone or as a child of a router.
- `SERVER_ROLE_DOWNLOAD`: a child that downloads one model and exits.
- `SERVER_ROLE_MEASURE`: a child that reports the memory a model needs, without loading it.

`server_role_detect()` (`server.cpp:118`) picks the role. No model path, URL, Hugging Face repo or docker repo means router. Otherwise the process is an instance. A child process does not decide anything: the environment variables `LLAMA_SERVER_ROUTER_PORT` and `LLAMA_SERVER_CHILD_ROLE` tell it its role (`server-common.h:840`).

## File map

| File | Role | Key symbols |
| --- | --- | --- |
| `main.cpp` | Entry point, five lines. | `main()` calls `llama_server()`. |
| `server.cpp` | Start-up for all roles. | `llama_server()`, `server_role_detect()`, `server_prepare_params()`, `server_register_routes()`, `server_setup_features()`, `ex_wrapper()` |
| `server-context.h/.cpp` | The engine. 7,764 lines. | `server_context`, `server_context_impl`, `server_routes`, `server_slot`, `server_batch`, main loop |
| `server-http.h/.cpp` | Thin wrapper over cpp-httplib. | `server_http_context`, `server_http_req`, `server_http_res`, API-key middleware |
| `server-queue.h/.cpp` | Thread bridge. | `server_queue`, `server_response`, `server_response_reader` |
| `server-task.h/.cpp` | Task and result types. | `server_task`, `server_task_result`, metrics rendering |
| `server-chat.h/.cpp` | Chat API conversions. | `server_chat_convert_responses_to_chatcmpl()`, `server_chat_convert_anthropic_to_oai()`, `convert_transcriptions_to_chatcmpl()` |
| `server-common.h/.cpp` | Shared helpers and the router protocol. | `oaicompat_chat_params_parse()`, `tokenize_chat_prompt()`, `server_role` |
| `server-models.h/.cpp` | Router model registry and proxy. | `server_models`, `server_models_routes`, `ensure_model_ready()`, `proxy_request()` |
| `server-models-sched.h/.cpp` | Router scheduler. | Limits, least-recently-used eviction, wait queue |
| `server-stream.h/.cpp` | Resumable streams. | `stream_session`, `stream_pipe_producer`, `stream_pipe_consumer`, `server_res_spipe` |
| `server-realtime.h/.cpp` | WebSocket realtime API. | `/v1/realtime` session handling |
| `server-mcp.h/.cpp` | MCP client manager. | `server_mcp` |
| `server-schema.h/.cpp` | JSON schema helpers. | Schema types used by the chat/tool layers |
| `server-service.h/.cpp` | Router service endpoints. | `/service/status`, `/service/spawn`, `/service/stop`, `/service/logs` |
| `server-decision.h/.cpp` | Typed decision models. | `server_decision_question`, `/v1/systemone` |
| `server-tools.h/.cpp` | Built-in agent tools. | `server_tools` |
| `server-connect.h/.cpp` | WebRTC tunnel. | `server_connect` spawns `llama-connect` |
| `server-cors-proxy.h` | Proxy for the Web UI. | `proxy_request()` with a target URL |
| `README.md` | The full HTTP API reference. | Endpoint docs, flags, metrics |

## How it works, step by step

```mermaid
flowchart LR
    A["POST /v1/chat/completions"]
    B["oaicompat_chat_params_parse"]
    C["tokenize_chat_prompt"]
    D["server_task COMPLETION"]
    E["queue_tasks.post"]
    F["process_new_tasks"]
    G["launch_slot_with_task"]
    H["update_slots"]
    I["pre_decode"]
    J["decode, llama_process"]
    K["post_decode and sample"]
    L["stop condition"]
    M["send_partial_response"]
    N["send_final_response"]
    O["response reader next"]
    P["SSE chunk or JSON body"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L
    L -->|"more tokens"| M
    L -->|"stop"| N
    M --> O
    N --> O
    O --> P
```

### 1. Start-up: flags in, server out

`main.cpp` is five lines: `main()` returns `llama_server(argc, argv)` (`main.cpp:3`). The real entry point is `llama_server()` in `server.cpp`.

`common_params_parse` reads `argv` into a `common_params` struct. This is the same parser as every other llama.cpp tool (`common/arg.cpp`). Then the server shape is decided:

- `server_role_detect()` picks the role (`server.cpp:118`).
- `server_prepare_params()` fixes the params for that role (`server.cpp:131`). For an encoder-decoder model it forces `n_parallel = 1` (`server.cpp:149`). When `-np` is at its auto value, it logs `n_parallel is set to auto` and sets `n_parallel = 4` plus `kv_unified = true` (`server.cpp:156`).
- A router builds `server_models` and `server_models_routes`.
- An instance builds `server_context`, calls `load_model()`, `init()` and `server_routes`.
- `server_http_context` starts to listen.
- `server_setup_features()` starts tools, MCP, the CORS proxy, connect, realtime and the service endpoints (`server.cpp:265`).

The HTTP server starts before the model is downloaded and loaded. So `/health` and model-list requests answer while the model is still on its way (comment at `server.cpp:821`).

### 2. The HTTP layer and route registration

`server_http_context` is a small wrapper over cpp-httplib (`server-http.h`). The default listen address is `127.0.0.1` and the default port is `9931` (`server-http.h:92`).

Threading: the pool has `n_threads_http` fixed threads plus up to 1024 dynamic threads that die after their request (`server-http.cpp:668`). When `--threads-http` is not set, the count is `max(n_parallel + 4, hardware_concurrency - 1)` (`server-http.cpp:236`).

Every request passes a pre-routing handler (`server-http.cpp:424`). It does three things:

- **Server state.** While the model is loading, non-public paths get a 503. `/health`, `/v1/health` and the static UI assets are always allowed (`server-http.cpp:59`).
- **API key.** `middleware_validate_api_key` accepts `Authorization: Bearer <key>` or `X-Api-Key` (`server-http.cpp:347`). With no keys configured, everything passes.
- **CORS.** Allowed origins come from `--cors-origins`. The server warns when CORS is `*` and no API key is set (`server.cpp:284`).

Routes are plain lambdas bound to paths in `server_register_routes()` (`server.cpp:199`). Each lambda is wrapped by `ex_wrapper()`, which turns any exception into a JSON error response: `invalid_argument` becomes a 400, other errors a 500 (`server.cpp:76`). The router replaces the handler fields in `server_routes` with proxies before registration, so the same table serves both roles (`server.cpp:198`).

Resumable-stream routes are registered separately: `GET /v1/stream`, `DELETE /v1/stream`, `POST /v1/streams/lookup` (`server.cpp:253`). Vertex AI compatibility is added by `ctx_http.register_gcp_compat()` (`server.cpp:248`).

### 3. The endpoints

`server_routes::init_routes()` fills the handler fields (`server-context.cpp:6183`). The table below groups the paths bound in `server_register_routes()`.

| Path | Method | What it does |
| --- | --- | --- |
| `/health`, `/v1/health` | GET | Returns `{"status":"ok"}`. Public, no API key. Works while sleeping. |
| `/props` | GET | Model info, chat template, settings. Served from a cache while sleeping. |
| `/props` | POST | Change global properties. Needs `--props`. |
| `/metrics` | GET | Prometheus text. Needs `--metrics`. |
| `/slots` | GET | Per-slot state. Needs `--slots` (default enabled). |
| `/slots/:id_slot` | POST | `action=save`, `restore` or `erase`. Needs `--slot-save-path`. |
| `/models`, `/v1/models` | GET | Model list in OpenAI format. |
| `/lora-adapters` | GET, POST | List and hot-swap LoRA adapters. |
| `/completion`, `/completions` | POST | Native text completion. |
| `/v1/completions` | POST | OpenAI-compatible completion. |
| `/chat/completions`, `/v1/chat/completions` | POST | Chat completion, stream or not. |
| `/v1/chat/completions/control` | POST | Control a running response: for example cancel it. |
| `/v1/responses`, `/responses` | POST | OpenAI Responses API, converted to chat internally. |
| `/infill` | POST | Code infill. Needs FIM tokens in the vocabulary. |
| `/embedding`, `/embeddings`, `/v1/embeddings` | POST | Embeddings. Needs `--embeddings`. |
| `/rerank`, `/reranking`, `/v1/rerank`, `/v1/reranking` | POST | Rerank documents by a query. |
| `/tokenize`, `/detokenize`, `/apply-template` | POST | Text helpers. |
| `/chat/completions/input_tokens`, `/v1/chat/completions/input_tokens`, `/responses/input_tokens`, `/v1/responses/input_tokens` | POST | Count prompt tokens without generating. |
| `/v1/messages`, `/v1/messages/count_tokens` | POST | Anthropic Messages API and token count. |
| `/v1/audio/transcriptions`, `/audio/transcriptions` | POST | Speech to text. |
| `/tts`, `/v1/audio/speech`, `/audio/speech` | POST | Text to speech. |
| `/v1/systemone` | POST | Typed decision questions for decision models. |
| `/v1/realtime` | WebSocket | Realtime audio transcription sessions. |
| `/v1/stream` | GET, DELETE | Read or cancel a resumable stream by offset. |
| `/v1/streams/lookup` | POST | Find a stream session. |
| `/service/status`, `/service/spawn`, `/service/stop`, `/service/logs` | GET, POST | Router process control (`server-service.cpp:372`). |

Every inference path ends in a `server_task`. That is the next section.

### 4. Tasks, queues and readers

`server_queue` is the bridge between HTTP threads and the single engine thread (`server-queue.h`). HTTP threads post `server_task` objects. The engine thread consumes them. Results (`server_task_result`) go the other way, through `server_response`.

Task types that reach a slot are handled in one switch: `COMPLETION`, `INFILL`, `TRANSCRIBE_RT`, `REALTIME`, `EMBEDDING`, `RERANK`, `TTS`, `DECISION` (`server-context.cpp:3283`). Two control tasks, `METRICS` and `SLOT_GET`, are also accepted while the engine is inside a decode (`server-context.cpp:3278`). A `CANCEL` task stops a running request (`server-task.h:24`, `server-context.cpp:3374`).

`server_context_impl::init()` wires the queue callbacks (`server-context.cpp:1843`):

- `on_new_task` calls `process_single_task()`.
- `on_update_slots` calls `update_slots()`.
- `on_sleeping_state` calls `handle_sleeping_state()`.

On the HTTP side, `get_response_reader()` returns a `server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS)` (`server-context.cpp:5494`). `next()` waits for the next result for at most one second (`HTTP_POLLING_SECONDS = 1`, `server-context.cpp:48`), then checks `should_stop()`. The one-second poll is how a closed client connection is noticed.

When the client goes away, `next()` calls `stop()` (`server-queue.cpp:568`). `stop()` posts a `CANCEL` task for every pending task id at the front of the queue (`server-queue.cpp:615`). The reader destructor also calls `stop()` (`server-queue.h:225`), so no task is left running by accident.

Priority is a boolean on `post()`. Metrics and slot dumps are posted as high priority (`server-context.cpp:6231`, `server-context.cpp:6273`), so a long generation cannot starve them.

### 5. Slots, continuous batching and the main loop

A **slot** is one in-flight request. At start-up the server creates `n_parallel` slots (`server-context.cpp:1620`) and gives each one an id, the context, a memory object and `n_ctx` (`server-context.cpp:1698`). `n_ctx_slot()` caps a slot's context by the model's training context (`server-context.cpp:5484`).

Each slot has a state (`slot_state`, `server-context.cpp:142`): `IDLE`, `WAIT_OTHER`, `STARTED`, `PROCESSING_PROMPT`, `DONE_PROMPT`, `GENERATING`, `PREEMPTED`.

The loop is driven by the queue (`server_context::start_loop()`, `server-context.cpp:5621`). Its steps repeat:

1. `process_new_tasks()` takes tasks from the queue.
2. `process_single_task()` handles one task: it validates it, assigns a slot with `launch_slot_with_task()` (`server-context.cpp:2202`), or handles a control task.
3. `update_slots()` (`server-context.cpp:3838`) looks at every slot: it adds prompt tokens, samples generated tokens, frees finished slots and handles preemption.
4. `pre_decode()` (`server-context.cpp:4059`) prepares the batch.
5. `decode()` (`server-context.cpp:5064`) calls `llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, ...)`.
6. `post_decode()` reads the logits, runs the sampler and sends partial or final responses.

Continuous batching is what makes this useful. While one slot decodes, new requests can join the batch. The flag `--cont-batching` is on by default (`common/common.h:606`). In `update_slots()` the server checks `if (params_base.cont_batching || batch.size() == 0)` before adding new work (`server-context.cpp:4295`). With `--no-cont-batching`, new work waits until the batch is empty.

`decode()` runs inside `queue_tasks.yield_to_queue()`. During a decode only `METRICS` and `SLOT_GET` tasks are accepted (`server-context.cpp:3276`). Everything else stays queued. This keeps the context single-threaded.

Slot iteration runs in two passes: normal tasks first, child tasks second (`iterate()`, `server-context.cpp:3704`). A child task is a request that depends on a parent request, for example a tool-call follow-up.

Two slots can share one prompt. `start_waiting_slots()` (`server-context.cpp:2051`) finds a donor slot that is already processing the same task prefix. The waiting slot copies the shareable prefix instead of recomputing it.

### 6. Prompt cache, reuse and context shift

The server keeps a prompt cache in RAM, controlled by `--cache-ram`. The default is 8192 MiB (`README.md:170`). For decision models the cache is disabled unless the user sets `--cache-ram` explicitly (`server-context.cpp:1771`).

When a new task starts, the server compares its tokens with the slot's current prompt. The common prefix is kept and only the rest is evaluated. With `--cache-reuse N`, the server can also reuse chunks from a cached prompt by shifting their KV entries to a new position (`server-context.cpp:4470`). Chunk reuse is skipped for multimodal prompts and for prompts shared with another slot.

A second cache can live on disk (`--cache-disk-max-size`, `--cache-disk-min-tokens`, `README.md:172`). A prompt must have at least `--cache-disk-min-tokens` tokens to be saved, because below that it is faster to recompute.

When the context is full, the server can shift the window. Context shift is **disabled by default** (`README.md:177`). `--context-shift` turns it on. The shift keeps a few tokens of the start (the "keep" part) and the most recent tokens, then drops the middle. In a unified KV cache the alternative is preemption: `--kv-unified-preempt` (on by default) pauses the newest request and recomputes it later (`README.md:176`).

### 7. From chat JSON to prompt tokens and a sampler chain

A `/v1/chat/completions` request carries a JSON body. The route handler calls `oaicompat_chat_params_parse()` (`server-common.cpp:1540`). This function:

- Reads `tools`, `tool_choice`, `stream` and `stop`, and checks that tools need `--jinja`.
- Builds a `common_chat_session` from the messages, the template and the tool definitions.
- Collects inline media into `std::vector<raw_buffer> out_files`.
- Copies sampling fields (temperature, top-p, penalties, and so on) into the task parameters.

Then `tokenize_chat_prompt()` (`server-common.cpp:1152`) turns the session prompt into `server_tokens`:

- Without a multimodal context it tokenizes each template part. Special tokens are parsed only for non-input parts. BOS and EOS wrap the whole sequence.
- With a multimodal context (`mctx`), text and media parts go through the `mtmd` tokenizer, so an image marker becomes the right token span.

The slot then builds its sampler. `slot.smpl` is a `common_sampler` created from the task parameters (`common_sampler_init()` in `common/sampling.h`). On each decoded token `post_decode()` calls `common_sampler_sample()` and `common_sampler_accept()`.

Tool calls and reasoning come back the other way. `server-chat.cpp` converts between formats: Responses to chat completions (`server_chat_convert_responses_to_chatcmpl()`, `server-chat.cpp:32`), Anthropic messages to OpenAI (`server_chat_convert_anthropic_to_oai()`, `server-chat.cpp:391`), and transcriptions to chat completions (`convert_transcriptions_to_chatcmpl()`, `server-chat.cpp:727`).

### 8. Streaming and deferred delivery

The HTTP handler never computes anything itself. It posts a task and then waits on the reader. This is the **deferred delivery** model: the engine thread produces results, the HTTP thread consumes them.

For `"stream": true`, the handler writes Server-Sent Events (SSE). Each token becomes a `server_task_result_cmpl_partial`, built by `send_partial_response()` (`server-context.cpp:2616`). The struct carries the token text, the token ids, counts and timings. The reader's `next()` returns it, and the handler writes `data: {json}\n\n`.

The stream can survive a dropped connection. `server-stream.*` defines a `stream_session` that buffers output with an offset. A new HTTP request can read from an offset with `GET /v1/stream` (`stream_session::read_from()`, `server-stream.cpp:122`). The producer keeps appending (`stream_pipe_producer`), and any number of readers consume (`stream_pipe_consumer`). The session drops a prefix when it grows too large and reports that to readers, which then know they lost data. `is_cancelled()` stops both sides. `DELETE /v1/stream` sets it.

Non-streaming requests use the same path with a single final result. The difference is only in the writer.

### 9. Router mode and model switching

A router has no model of its own. `server_models` keeps a registry of instances (`server-models.h`). Each entry has a name, a port, a status (for example unloaded, loading, ready, sleeping), a request counter and a last-used time.

A request carries a model name. The router route handler:

1. Resolves the name (`server_models::get_meta`).
2. Calls `ensure_model_ready(name, should_stop)` (`server-models.cpp:1991`). This joins the scheduler's wait queue, may spawn a child, and waits until the model is ready or sleeping.
3. Forwards the HTTP request with `proxy_request()` (`server-models.cpp:2110`), which updates `last_used`, bumps `req_count` and opens the path on the child's port.

`server_models_routes::init_routes()` (`server-models.cpp:2577`) installs `proxy_get()` (`server-models.cpp:2613`), `proxy_post()` (`server-models.cpp:2645`) and the model-management endpoints. Children run with `LLAMA_SERVER_ROUTER_PORT` set, so they know they are managed. Children in the `DOWNLOAD` and `MEASURE` roles do one job and exit (`server-models-sched.cpp:434`).

`server-models-sched.*` enforces limits: `--models-max` (default 4, `README.md:242`) and a per-device memory margin (`--models-memory-margin`, `README.md:243`). When a new model does not fit, the scheduler unloads the least recently used one. A model that is still serving requests is protected by the queue entry that `ensure_model_ready()` holds.

The router is also a service manager. `/service/status`, `/service/spawn`, `/service/stop` and `/service/logs` let a client inspect and control children (`server-service.cpp:372`).

### 10. Multimodal, embeddings, rerank, realtime, MCP and decision models

- **Multimodal.** The instance owns an `mtmd_context` (`mctx`). `tokenize_chat_prompt()` sends text and media parts through it, so images and audio become token spans plus embedding rows. The batch type `server_batch` has an `embd` vector for those rows (`server-context.cpp:154`).
- **Embeddings.** `handle_embeddings_impl()` (`server-context.cpp:7232`) rejects the request unless `--embeddings` was set. It also rejects pooling type `none` for OpenAI-compatible output, and pooling type `rank`, which points the user to `/rerank`.
- **Rerank.** `/rerank` and its aliases produce a score per document. A model with `RANK` pooling can serve it.
- **Realtime.** `/v1/realtime` is a WebSocket (`server.cpp:220`). `server-realtime.cpp` keeps a session, applies `session.update` messages, and can cancel a response with `SERVER_CONTROL_ACTION_RESPONSE_CANCEL` (`server-realtime.cpp:1427`).
- **MCP and tools.** `--mcp-servers-config` or `--mcp-servers-json` enables MCP servers (`server-mcp.*`). `--tools` enables the built-in agent tools (`server-tools.*`). Both are refused on a non-loopback bind without an API key, unless `--server-tools-allow-unauth` is set (`server.cpp:302`).
- **Decision models.** A decision model answers a typed question in one forward pass and generates no text (`server-decision.h:12`). The endpoint is `/v1/systemone`. The question types are choice, score, number, box and boxes. A request that asks a decision model to generate text gets an error that points to `/v1/systemone` (`server-context.cpp:3293`).
- **TTS.** `/tts` and `/v1/audio/speech` use the audio generation state in the slot (`slot.tts`, `server-context.cpp:3998`).

### 11. Metrics and observability

`/metrics` needs `--metrics`. The handler posts a high-priority `METRICS` task and renders the reply as Prometheus text (`server-context.cpp:6200`). `server_task_result_metrics::to_metrics()` (`server-task.cpp:1674`) writes counters and gauges with the `llamacpp:` prefix (`server-task.cpp:1791`). Examples are `prompt_tokens_total`, `prompt_tokens_cached_total`, `prompt_seconds_total`, `tokens_predicted_total` and `n_decode_total`. Gauges are averaged over the window between two scrapes, and the buckets reset after each scrape (`server-context.cpp:6216`).

Logs are the second signal. Every request logs with `SRV_*`, `SLT_*` and `TMPL_*` macros, at levels from error to trace.

## Key data structures

| Struct | File | Important fields |
| --- | --- | --- |
| `server_slot` | `server-context.cpp:360` | `id`, `ctx_tgt`, `ctx_dft`, `state`, `prompt`, `task`, `smpl`, `n_ctx`, `generated`, `stats`, `tts` |
| `slot_state` | `server-context.cpp:142` | `IDLE`, `WAIT_OTHER`, `STARTED`, `PROCESSING_PROMPT`, `DONE_PROMPT`, `GENERATING`, `PREEMPTED` |
| `server_batch` | `server-context.cpp:154` | `view` (the rendered sub-batch), `tokens` with `id_slot`, `token`, `pos`, `output`, `embd` rows |
| `server_task` | `server-task.h` | `id`, `type`, `index`, `params`, `tokens`, `id_target` (for cancel), `is_child()` |
| `server_task_result` | `server-task.h` | Base of results: `id`, `index`, `is_error()`, `to_json()` |
| `server_response_reader` | `server-queue.h:215` | `id_tasks`, `cancelled`, `next()`, `wait_for_all()`, `stop()` |
| `server_http_req` | `server-http.h` | `path`, `query_string`, `body`, `get_param()`, `should_stop()` |
| `server_http_res` | `server-http.h` | `status`, `headers`, `content_type`, `data` |
| `server_role` | `server-common.h:885` | `get_role()`, `is_managed_by_router()`, `notify_to_router()` |
| `server_model_meta` | `server-models.h` | `name`, `port`, `status`, `last_used`, `is_ready()`, `is_running()` |

## Pseudocode

All blocks are simplified C++.

**Main loop** (`server-context.cpp`, `server_context::start_loop`):

```cpp
void start_loop() {
    while (!stopping) {
        if (!process_new_tasks())      // pull tasks from server_queue
            continue;
        process_single_task(task);    // assign a slot or handle control task
        update_slots();               // prompt chunks, sampling, preemption
        pre_decode();                 // build the batch
        decode();                     // llama_process(DECODE) inside yield_to_queue
        post_decode();                // sampler, send partial or final result
    }
}
```

**Request to task to reader** (`server-context.cpp`, `handle_completions_impl`):

```cpp
auto res = create_response();          // holds a response reader
server_task task(SERVER_TASK_TYPE_COMPLETION);
task.id     = res->rd.get_new_id();
task.params = oaicompat_chat_params_parse(...);
task.tokens = tokenize_chat_prompt(...);
res->rd.post_task(std::move(task));    // HTTP thread posts
while (auto r = res->rd.next(req.should_stop)) {
    write_to_client(r);               // SSE chunk or final body
}
```

**Slot assignment** (`server-context.cpp`, `launch_slot_with_task`):

```cpp
bool launch_slot_with_task(server_slot & slot, server_task && task) {
    if (task.need_sampling() && !decision.can_generate())
        return send_error(task, "decision model", ERROR_TYPE_NOT_SUPPORTED);
    slot.task   = std::make_shared<server_task>(std::move(task));
    slot.state  = SLOT_STATE_STARTED;
    slot.prompt.clear();
    slot.smpl   = common_sampler_init(model, slot.task->params.sampling);
    return true;
}
```

**Prompt reuse and context shift** (`server-context.cpp`, `update_slots`):

```cpp
size_t n_past = slot.prompt.n_tokens();
size_t n_new  = task.tokens.size() - common_prefix(slot.prompt, task.tokens);
if (n_past + n_new > slot.n_ctx) {
    if (!params.context_shift)
        return preempt_or_fail(slot);        // or fail the request
    shift_window(slot);                      // keep head and tail, drop middle
    n_past = slot.prompt.n_tokens();
}
slot.prompt.tokens.keep_first(n_past);
add_prompt_chunk(slot, n_new);                // up to n_batch tokens
```

**Streaming** (`server-queue.cpp`, `server_response_reader::next`):

```cpp
server_task_result_ptr next(should_stop) {
    while (true) {
        if (should_stop()) {
            stop();                       // post CANCEL tasks, front of queue
            return nullptr;
        }
        auto r = queue_results.wait(id_tasks, 1 second);
        if (r) return r;                  // partial, final or error
    }
}
```

**Router proxy** (`server-models.cpp`, `ensure_model_ready` + `proxy_request`):

```cpp
bool ensure_model_ready(name, should_stop) {
    if (meta->is_ready() || meta->status == SLEEPING) return false;
    sched->join(name);                    // protect from eviction while waiting
    spawn_child_if_needed(name);          // llama-server child, env role set
    wait_until_ready(name, should_stop);
    sched->leave(name);
    return true;
}
```

## Knobs

| Flag | Where it is read | What it changes |
| --- | --- | --- |
| `-np, --parallel N` | `server.cpp:131`, `server-context.cpp:1617` | Number of slots. Auto means 4 with unified KV. Encoder-decoder models force 1. |
| `-cb, --cont-batching` / `--no-cont-batching` | `server-context.cpp:4295` | Whether new requests join a running batch. On by default. |
| `-c, --ctx-size N` | `server-context.cpp` (`n_ctx_slot`) | Total context. Split among slots unless KV is unified. |
| `--kv-unified` | `server.cpp:156` | One shared KV pool for all slots. Forced on with auto parallel. |
| `--kv-unified-per-slot N` | `server-context.cpp:5484` | Per-slot context cap in a unified pool. |
| `--kv-unified-preempt` / `--no-kv-unified-preempt` | `update_slots` | Preempt instead of failing when the unified KV cache is full. On by default. |
| `--cache-ram N` (`-cram`) | `server-context.cpp:1771` | Prompt cache size in MiB. Default 8192, 0 disables. |
| `--cache-disk-max-size N`, `--cache-disk-min-tokens N` | prompt cache code | Disk prompt cache limits. |
| `--cache-reuse N` | `server-context.cpp:4470` | Minimum chunk to reuse with KV shifting. |
| `--context-shift` / `--no-context-shift` | `update_slots` | Shift the window on long generation. Off by default. |
| `--jinja` / `--no-jinja` | `server-common.cpp:1555` | Jinja chat template engine. On by default. Required for tools. |
| `--chat-template`, `--chat-template-file`, `--chat-template-kwargs` | chat parsing | Template override. |
| `--slots` / `--no-slots` | `server-context.cpp:6264` | Expose `/slots`. On by default. |
| `--metrics` | `server-context.cpp:6202` | Expose `/metrics`. Off by default. |
| `--props` | `server-context.cpp:6351` | Allow `POST /props`. Off by default. |
| `--api-key KEY`, `--api-key-file FNAME` | `server-http.cpp:347` | Required keys. Comma-separated or one per line. |
| `--threads-http N` | `server-http.cpp:236` | HTTP thread count. Default `max(n_parallel + 4, hw - 1)`. |
| `--host`, `--port` | `server-http.h:92` | Listen address. Default `127.0.0.1:9931`. |
| `--slot-save-path PATH` | `server-context.cpp:6306` | Enables slot save, restore and erase. |
| `--embeddings`, `--rerank` | `server-context.cpp:7234` | Enable the embedding and rerank endpoints. |
| `--models-dir`, `--models-preset` | `server-models.cpp` | Where a router finds models. |
| `--models-max N`, `--models-memory-margin N` | `server-models-sched.cpp` | How many models stay loaded and how much memory to keep free. |
| `--models-autoload` / `--no-models-autoload` | `server-models.cpp` (option table) | Load a model on first request. On by default. |
| `--sleep-idle-seconds N` | `server-context.cpp:5623` | Put the instance to sleep after idleness. Default -1, disabled. |
| `--tools`, `--mcp-servers-config`, `--mcp-servers-json` | `server_setup_features` | Agent tools and MCP servers. |
| `--cors-origins` | `server.cpp:284` | Allowed browser origins. |

## How it connects

- **Down to the core.** The server calls `llama_model_load_from_file`, `llama_init_from_model`, `llama_process`, `llama_get_logits` and the sampler API. It never touches kernels. Section 3 covers the context, section 5 covers sampling.
- **Sideways to common.** `common_params`, `common_chat_*`, `common_sampler_*` and `common_speculative_*` do the heavy lifting. The server mostly glues them.
- **Sideways to mtmd.** `tokenize_chat_prompt` hands media parts to `mtmd`. The server stores the resulting tokens and embedding rows in the slot prompt.
- **To other machines.** Router children are ordinary `llama-server` processes on ports. `llama-connect` (`server-connect.*`) can expose a server to a remote browser over WebRTC.
- **To clients.** Anything that speaks the OpenAI API can use it: the Python `openai` client, the built-in Web UI, or plain curl.

## Not confirmed

- The exact code path that destroys the response generator when a client disconnects. I confirmed that `server_response_reader::next()` calls `stop()` on `should_stop()` and that the destructor calls `stop()` (`server-queue.h:225`), but not every caller.
- The complete `server_task_type` list. I only confirmed the first eight inference types plus `CANCEL`, `METRICS` and `SLOT_GET`.
- Details of `server-decision.cpp`, `server-tools.cpp`, `server-realtime.cpp` and `server-mcp.cpp` beyond their headers and the call sites I read. They are large and I did not read them fully.
- Who uses `server-schema.*`. I list it as schema helpers for the chat/tool layers, but I did not trace its callers.
- The eviction and file-format details of the prompt cache, in RAM and on disk.
- The speculative-decoding path inside `server-context.cpp` (`ctx_dft`, draft tokens, checkpoint restore). I saw the code around `server-context.cpp:4242`, not the whole path.
- The Vertex AI compatibility layer added by `register_gcp_compat()`.
- Whether `/slots` is actually enabled at runtime by default. The README says default enabled, and the handler checks `params.endpoint_slots` (`server-context.cpp:6264`), but I did not run it.
