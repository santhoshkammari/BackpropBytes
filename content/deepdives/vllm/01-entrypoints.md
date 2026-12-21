# 01. Entrypoints and input processing

> Scope: `vllm/entrypoints/` (CLI, launchers, OpenAI / Anthropic / Cohere / pooling / speech / scale-out servers, offline `LLM`), `vllm/renderers/`, `vllm/inputs/`, `vllm/tokenizers/`, `vllm/parser/`, `vllm/tool_parsers/`, `vllm/reasoning/`, `vllm/sampling_params.py`, `vllm/pooling_params.py`, `vllm/tasks.py`, and the hand-off in `vllm/v1/engine/input_processor.py`. Source: vLLM commit ee7be14.

## In one picture

```mermaid
flowchart LR
    accTitle: In one picture
    accDescr: Flowchart: Python user: LLM.generate / LLM.chat; OfflineInferenceMixin (common/offline.py); HTTP client: POST /v1/chat/completions; FastAPI router (chat_completion/api_router.py); ...
    U1["Python user: LLM.generate / LLM.chat"] --> OFF["OfflineInferenceMixin (common/offline.py)"]
    U2["HTTP client: POST /v1/chat/completions"] --> RT["FastAPI router (chat_completion/api_router.py)"]
    RT --> SRV["OpenAIServingChat.create_chat_completion"]
    SRV --> ORN["OnlineRenderer.render_chat"]
    OFF --> REN["BaseRenderer.render_chat / render_cmpl"]
    ORN --> REN
    REN --> TPL["Chat template (HfRenderer + Jinja)"]
    REN --> TOK["Tokenizer (tokenizers/registry.py)"]
    REN --> MM["MM processor: expand placeholders"]
    REN --> EI["EngineInput (inputs/engine.py)"]
    EI --> AL["AsyncLLM.generate / LLMEngine.add_request"]
    SRV --> AL
    AL --> IP["InputProcessor.process_inputs"]
    IP --> ECR["EngineCoreRequest"]
    ECR --> CORE["EngineCoreClient (to engine core)"]
    CORE --> OUT["OutputProcessor -> RequestOutput"]
    OUT --> PAR["Parser.parse_delta: reasoning, content, tool calls"]
    PAR --> SSE["SSE chunks: data: ... then data: [DONE]"]
```

A request enters vLLM in two ways. The offline way is the Python `LLM` class. The online way is an HTTP server that `vllm serve` starts.
Both ways use one shared "renderer". The renderer turns messages or text into token IDs and multimodal tensors. The result is an `EngineInput`.
`InputProcessor.process_inputs()` validates the `EngineInput` and the sampling parameters. It then builds an `EngineCoreRequest`, the message the engine core reads.
On the way back, the output processor gives `RequestOutput` objects. A `Parser` splits model text into reasoning, content and tool calls. The server sends these as JSON or as SSE stream chunks.

## What this part does

This part is the "front door" of vLLM. It does all the work that happens before the scheduler sees a request, and all the text work after the model makes tokens.

**What goes in:**
- A Python prompt: a string, a list of token IDs, a `TextPrompt` / `TokensPrompt` / `EmbedsPrompt` dict, or a list of chat messages.
- An HTTP JSON body: OpenAI Chat Completions, Completions, Responses, Anthropic Messages, Cohere v2 chat, embeddings, scores, audio transcription, and more.
- Server settings from CLI flags: chat template, tool-call parser, reasoning parser, tokenizer mode.

**What comes out (toward the engine):**
- One `EngineCoreRequest` per prompt (`vllm/v1/engine/__init__.py`). It holds `prompt_token_ids`, optional `prompt_embeds`, `mm_features` (multimodal items with their positions), `SamplingParams` or `PoolingParams`, LoRA, priority, and some reasoning flags.

**What comes out (toward the user):**
- A `RequestOutput` list (offline) or an OpenAI-style JSON / SSE stream (online). Reasoning text, normal content and tool calls are separate fields.

Why it exists: the engine core only understands token IDs and tensors. Users speak in messages, images, tools and JSON. This part translates between the two worlds. It also does request validation early, so the engine core gets only good requests.

A key design idea at this commit: **rendering happens in the frontend (API server process), not in the engine**. The renderer runs the chat template, the tokenizer and the multimodal processor. The engine client receives a ready `EngineInput`. Passing a raw prompt to `AsyncLLM.generate()` still works, but the code logs a deprecation warning (`InputProcessor.process_inputs()`).

## File map

### CLI and launchers

| Path | What it does |
|---|---|
| `vllm/entrypoints/cli/main.py` | `main()`: the `vllm` command (from `pyproject.toml`). Builds sub-commands and dispatches. |
| `vllm/entrypoints/cli/serve.py` | `ServeSubcommand`: `vllm serve`. Picks single server, multi API server, headless, DP supervisor or gRPC. |
| `vllm/entrypoints/cli/openai.py` | `vllm chat` and `vllm complete`: small clients for a running server. |
| `vllm/entrypoints/cli/launch.py` | `vllm launch render`: start a CPU-only render server. |
| `vllm/entrypoints/cli/run_batch.py`, `benchmark/`, `collect_env.py`, `download_kernels.py`, `preload.py`, `snapshot.py`, `types.py` | Other sub-commands (`run-batch`, `bench`, `collect-env`, etc.). `types.py` has the `CLISubcommand` base. |
| `vllm/entrypoints/common/cli_args.py` | `FrontendArgs` (all server flags), `make_arg_parser()`, `validate_parsed_serve_args()`, `init_parser_plugin()`. |
| `vllm/entrypoints/common/startup.py` | `cli_env_setup()`, `log_non_default_args()`. |
| `vllm/entrypoints/common/offline.py` | `OfflineInferenceMixin`: render-and-add loop for the offline `LLM`. |
| `vllm/entrypoints/launchers/api_server/entry.py` | `run_server()`, `run_server_worker()`, `build_async_engine_client()`, `build_and_serve()`. |
| `vllm/entrypoints/launchers/api_server/app_state.py` | `init_app_state()`: builds all serving objects and the shared `OnlineRenderer`. |
| `vllm/entrypoints/launchers/api_server/routers.py` | `register_api_routers()`: attaches routers by supported task. |
| `vllm/entrypoints/launchers/app.py` | `build_app()`: makes the FastAPI app, middleware, exception handlers. |
| `vllm/entrypoints/launchers/launcher.py` | `setup_server()` (socket bind), `serve_http()` (uvicorn). |
| `vllm/entrypoints/launchers/frontend_selection.py` | `select_frontend()`: choose Python or Rust frontend. |
| `vllm/entrypoints/launchers/dp_supervisor.py` | Multi-port external-LB data-parallel supervisor. |
| `vllm/entrypoints/launchers/grpc_server.py`, `entrypoints/grpc_server.py` | Python gRPC server (`--grpc`). |
| `vllm/entrypoints/launchers/render/` | Render-only server (no engine). |
| `vllm/entrypoints/launchers/run_batch.py` | Offline batch runner for OpenAI batch files. |
| `vllm/entrypoints/openai/api_server.py` | Deprecated re-export shim of the launcher functions. |

### Offline API

| Path | What it does |
|---|---|
| `vllm/entrypoints/llm.py` | `LLM` class: `generate()`, `chat()`, `enqueue()`, sleep / wake, profiling. Wraps `LLMEngine`. |
| `vllm/entrypoints/generate/beam_search/offline.py` | `BeamSearchOfflineMixin` for `LLM.beam_search()`. |
| `vllm/entrypoints/pooling/offline.py` | `PoolingOfflineMixin`: `embed()`, `classify()`, `score()`. |
| `vllm/entrypoints/rl/offline.py` | `RLOfflineMixin` (weight update helpers). |

### HTTP serving layer

| Path | What it does |
|---|---|
| `vllm/entrypoints/serve/engine/serving.py` | `BaseServing`: model check, request IDs, LoRA lookup, logging. |
| `vllm/entrypoints/generate/base/serving.py` | `GenerateBaseServing`: shared logic for generating endpoints (priority, session ID, errors). |
| `vllm/entrypoints/generate/base/protocol.py` | Shared wire models: `DeltaMessage`, `FunctionCall`, `DeltaToolCall`. |
| `vllm/entrypoints/openai/chat_completion/` | `/v1/chat/completions` router, `OpenAIServingChat`, `ChatStreamProcessor`, message assembly, batch chat. |
| `vllm/entrypoints/openai/completion/` | `/v1/completions` router and `OpenAIServingCompletion`. |
| `vllm/entrypoints/openai/responses/` | `/v1/responses`: protocol, serving, Harmony (gpt-oss) context, streaming events. |
| `vllm/entrypoints/openai/models/` | `/v1/models` and `OpenAIServingModels` (served names, LoRA adapters). |
| `vllm/entrypoints/openai/parser/harmony_utils.py` | Harmony message building for gpt-oss models. |
| `vllm/entrypoints/openai/decisions/` | `/v1/decisions` (OpenAI Decisions API). |
| `vllm/entrypoints/generate/structured_decisions/` | `/v1/systemone` structured decisions API. |
| `vllm/entrypoints/generate/generative_scoring/` | `/generative_scoring`: next-token probability scoring. |
| `vllm/entrypoints/anthropic/` | `/v1/messages`, `/v1/messages/count_tokens`. `AnthropicServingMessages` subclasses `OpenAIServingChat`. |
| `vllm/entrypoints/cohere/` | `/cohere/v2/chat` (needs `VLLM_ENABLE_COHERE_API`). `CohereServingChatV2` subclasses `OpenAIServingChat`. |
| `vllm/entrypoints/pooling/` | `/v1/embeddings`, `/v2/embed`, `/classify`, `/pooling`, `/score`, `/rerank` and their serving classes. |
| `vllm/entrypoints/speech_to_text/` | `/v1/audio/transcriptions`, `/v1/audio/translations`, websocket `/v1/realtime`. |
| `vllm/entrypoints/scale_out/` | Split frontend: `/v1/chat/completions/render`, `.../derender`, `/inference/v1/generate` (token in, token out). |
| `vllm/entrypoints/serve/` | Small routers: health, metrics, tokenize, LoRA load, profile, sleep, dev RPC, SageMaker, middleware, error handling. |
| `vllm/entrypoints/serve/utils/api_utils.py` | `with_cancellation`, `load_aware_call`, `get_max_tokens`, `validate_json_request`. |
| `vllm/entrypoints/serve/utils/sse_keep_alive.py` | `with_sse_keep_alive()`: idle `: keep-alive` comments. |
| `vllm/entrypoints/mcp/` | `ToolServer` for built-in tools in the Responses API. |
| `vllm/entrypoints/rl/online/` | Dev-mode RL endpoints (weight update). |

### Renderers (prompt building)

| Path | What it does |
|---|---|
| `vllm/renderers/base.py` | `BaseRenderer`: render, tokenize, multimodal process, `process_for_engine()`. Thread pools. |
| `vllm/renderers/hf.py` | `HfRenderer`: Jinja chat templates via HF `apply_chat_template`. Template choice and content-format detection. |
| `vllm/renderers/registry.py` | `RENDERER_REGISTRY`, `renderer_from_config()`: pick a renderer class by tokenizer mode. |
| `vllm/renderers/online_renderer.py` | `OnlineRenderer`: server-side request validation, tool checks, Harmony path, `preprocess_chat()`. |
| `vllm/renderers/online_derenderer.py` | `OnlineDerenderer`: token IDs back to OpenAI responses (scale-out derender). |
| `vllm/renderers/params.py` | `ChatParams`, `TokenizeParams` (truncation, length checks, padding). |
| `vllm/renderers/types.py` | `ChatTemplateConfig`, `MultiModalRequestPolicy`, `LiteralChatTemplate`. |
| `vllm/renderers/chat_utils/` | Message parsing (`chat_message.py`), media item tracking (`item_tracker.py`), media fetch (`content_parser.py`), template loading (`chat_template.py`), tool-call IDs (`tool_call.py`). |
| `vllm/renderers/inputs/preprocess.py` | `parse_model_prompt()`, `parse_dec_only_prompt()`, `prompt_to_seq()`, `extract_prompt_components()`. |
| `vllm/renderers/mistral.py`, `deepseek_v32.py`, `deepseek_v4.py`, `qwen4.py`, `kimi_k3.py`, `cohere.py`, `ergo.py`, `inkling.py`, `intellect4.py`, `hy_v4.py`, `terratorch.py`, `unlimited_ocr2.py` | Model-specific renderers. Some render chat straight to token IDs with no Jinja. |
| `vllm/renderers/fingerprint.py` | Render fingerprint (hash of template + tokenizer files) for split frontends. |
| `vllm/renderers/embed_utils.py`, `metrics.py` | Safe load of `prompt_embeds`; render-time Prometheus metric. |

### Inputs, tokenizers, params

| Path | What it does |
|---|---|
| `vllm/inputs/llm.py` | User prompt types: `TextPrompt`, `TokensPrompt`, `EmbedsPrompt`, `PromptType`, `MultiModalDataDict`. |
| `vllm/inputs/engine.py` | Rendered input types: `TokensInput`, `EmbedsInput`, `MultiModalInput`, `EncoderDecoderInput`, `EngineInput`. |
| `vllm/tokenizers/protocol.py` | `TokenizerLike` protocol. |
| `vllm/tokenizers/registry.py` | `_VLLM_TOKENIZERS`, `resolve_tokenizer_args()`, `get_tokenizer()`, `cached_tokenizer_from_config()`. |
| `vllm/tokenizers/hf.py` | `CachedHfTokenizer`, `get_cached_tokenizer()`, `maybe_make_thread_pool()`, offset helpers. |
| `vllm/tokenizers/mistral.py`, `deepseek_v32*.py`, `deepseek_v4*.py`, `deepseek_v41*.py`, `kimi_audio.py`, `ergo.py`, `alpamayo2_super.py` | Special tokenizers. The `*_encoding.py` files build chat prompts in Python. |
| `vllm/tokenizers/detokenizer_utils.py` | Incremental detokenization helpers used on the output side. |
| `vllm/tokenizers/fastokens.py` | Optional `fastokens` patch (`VLLM_USE_FASTOKENS`). |
| `vllm/sampling_params.py` | `SamplingParams`, `StructuredOutputsParams`, `BeamSearchParams`, `RequestOutputKind`. |
| `vllm/pooling_params.py` | `PoolingParams` (embed / classify / token tasks). |
| `vllm/tasks.py` | Task names: `GENERATION_TASKS`, `POOLING_TASKS`, `FRONTEND_TASKS`, `SupportedTask`. |
| `vllm/v1/engine/input_processor.py` | `InputProcessor.process_inputs()`: `EngineInput` + params to `EngineCoreRequest`. |

### Output parsing

| Path | What it does |
|---|---|
| `vllm/parser/abstract_parser.py` | `Parser` base, `StreamState`, `DelegatingParser` (reasoning parser + tool parser pair). |
| `vllm/parser/parser_manager.py` | `ParserManager.get_parser()`: compose one parser class from CLI names. |
| `vllm/parser/engine/` | `ParserEngine`: declarative state machine for tool / reasoning formats; adapters to old interfaces. |
| `vllm/parser/<model>.py` (`qwen3.py`, `mistral.py`, `kimi_k2.py`, `gemma4.py`, ...) | One `ParserEngine` config per model family. |
| `vllm/parser/harmony.py` | `HarmonyParser` for gpt-oss channels. |
| `vllm/parser/response_template.py` | Parser driven by checkpoint `response_template` metadata (`hf` parser). |
| `vllm/tool_parsers/abstract_tool_parser.py` | `ToolParser` base and `ToolParserManager` registry. |
| `vllm/tool_parsers/__init__.py` | `_TOOL_PARSERS_TO_REGISTER`: name to module map (lazy load). |
| `vllm/tool_parsers/structural_tag_registry.py`, `streaming.py`, `utils.py`, `tool_strict_level.py` | Grammar (structural tag) for tool calls, streaming helpers for `required` / named tools, strictness levels. |
| `vllm/reasoning/abs_reasoning_parsers.py` | `ReasoningParser` base and `ReasoningParserManager`. |
| `vllm/reasoning/basic_parsers.py` | `BaseThinkingReasoningParser` for `<think>...</think>` style. |
| `vllm/reasoning/__init__.py` | `_REASONING_PARSERS_TO_REGISTER`: name to module map. |

## How it works, step by step

### 1. `vllm serve`: from the command line to a running server

The `vllm` command is `vllm.entrypoints.cli.main:main` (see `pyproject.toml`).

1. `main()` in `vllm/entrypoints/cli/main.py` first checks `--omni`. If set, it hands control to the `vllm_omni` package.
2. It imports each sub-command module and calls `cmd_init()`. Each returns `CLISubcommand` objects. Each adds its own sub-parser.
3. `ServeSubcommand.subparser_init()` calls `make_arg_parser()` in `common/cli_args.py`. That adds `model_tag`, `--headless`, `--api-server-count`, `--grpc`, then all `FrontendArgs` and all `AsyncEngineArgs` flags.
4. After parsing, `ServeSubcommand.validate()` runs `validate_parsed_serve_args()`. It checks the chat template file, `--enable-auto-tool-choice` (needs `--tool-call-parser`), and other flag pairs. Then `select_frontend()` decides Python or Rust frontend.
5. `ServeSubcommand.cmd()` picks a launch mode:

```mermaid
flowchart TD
    accTitle: 1. vllm serve: from the command line to a running server
    accDescr: Flowchart: vllm serve model --flags; cli/main.py main(); ServeSubcommand.validate(); ServeSubcommand.cmd(); serve_grpc (launchers/grpc_server.py); run_dp_supervisor(); ...
    A["vllm serve model --flags"] --> B["cli/main.py main()"]
    B --> C["ServeSubcommand.validate()"]
    C --> D["ServeSubcommand.cmd()"]
    D -->|"--grpc"| G["serve_grpc (launchers/grpc_server.py)"]
    D -->|"multi-port external LB"| S["run_dp_supervisor()"]
    D -->|"--headless or api_server_count 0"| H["run_headless(): engines only"]
    D -->|"api_server_count above 1 or Rust frontend"| M["run_multi_api_server()"]
    D -->|"default"| R["run_server(args)"]
    M --> L["launch_core_engines() + APIServerProcessManager"]
    L --> W["run_api_server_worker_proc() in each process"]
    W --> RW["run_server_worker()"]
    R --> RW
    RW --> E["build_async_engine_client(): AsyncLLM.from_vllm_config"]
    E --> BS["build_and_serve()"]
    BS --> APP["build_app(): routers by supported task"]
    BS --> ST["init_app_state(): serving objects + OnlineRenderer"]
    BS --> UV["serve_http(): uvicorn on the socket"]
```

- **Default (one API server):** `run_server()` binds the socket with `setup_server()`. Then `run_server_worker()` runs. It loads parser plugins (`init_parser_plugin()`), then opens `build_async_engine_client()`.
- **`build_async_engine_client()`** makes `AsyncEngineArgs.from_cli_args(args)`, then `create_engine_config()`, then `AsyncLLM.from_vllm_config()`. `AsyncLLM` starts the engine core process. It also creates the renderer (`renderer_from_config()`), the `InputProcessor` and the `OutputProcessor`.
- **Multi API server:** `run_multi_api_server()` starts engine core processes first with `launch_core_engines()`. Then `APIServerProcessManager` starts N API server processes. Each runs `run_api_server_worker_proc()` (in `vllm/v1/utils.py`), which calls the same `run_server_worker()`. All share one listening socket with `reuse_port`. The default N is the data-parallel size.
- **Rust frontend:** when `VLLM_USE_RUST_FRONTEND` resolves to a binary, `RustFrontendProcessManager` starts the `vllm-rs` binary instead of Python API servers. The Python process still launches the engines.
- **Headless:** `run_headless()` starts only engine processes (for multi-node data parallel).

### 2. Building the FastAPI app and the shared state

`build_and_serve()` in `launchers/api_server/entry.py` does three things:

1. `supported_tasks = await engine_client.get_supported_tasks()`. Tasks come from `vllm/tasks.py`: `generate`, `transcription`, `realtime`, pooling tasks (`embed`, `classify`, `token_embed`, `token_classify`, `plugin`, `embed&token_classify`) and `render`.
2. `build_app()` in `launchers/app.py`. It creates the `FastAPI` object. `register_api_routers()` attaches routers only for supported tasks. For `generate` it calls `register_generate_api_routers()`, which adds chat, responses, completions, Anthropic, Cohere and generative scoring routers. It always adds health, metrics, tokenize, LoRA, profile and `/v1/models`. Then it adds endpoint plugins, exception handlers and middleware (API key, request ID, CORS).
3. `init_app_state()` in `launchers/api_server/app_state.py`. This builds every "serving" object and stores it on `app.state`. The important parts:
   - `load_chat_template(args.chat_template)` and `engine_client.renderer.set_chat_template_config(ChatTemplateConfig(...))`. So the server-wide chat template lives on the renderer.
   - `state.online_renderer = OnlineRenderer(...)` with the tool parser, reasoning parser, `enable_auto_tool_choice`, and `tool_strict_level`. Then `warmup()`.
   - `state.online_derenderer = OnlineDerenderer(...)`.
   - `init_generate_state()` creates `OpenAIServingChat`, `OpenAIServingCompletion`, `OpenAIServingResponses`, `AnthropicServingMessages`, optional `CohereServingChatV2` and `ServingGenerativeScoring`. They all share the same `OnlineRenderer`.

Finally `serve_http()` runs uvicorn on the socket.

### 3. The HTTP route for `POST /v1/chat/completions`

The route is `create_chat_completion()` in `vllm/entrypoints/openai/chat_completion/api_router.py`.

- FastAPI parses the JSON body into `ChatCompletionRequest` (a Pydantic model in `chat_completion/protocol.py`). The dependency `validate_json_request` checks the content type.
- `@with_cancellation` runs the handler as a task and, in parallel, waits for an HTTP disconnect message (`listen_for_disconnect`). If the client leaves first, it cancels the handler. Cancelling the handler cancels the `generate()` generator, and `AsyncLLM.generate()` then aborts the request in the engine.
- `@load_aware_call` counts in-flight requests when `--enable-server-load-tracking` is on.
- The handler gets `app.state.openai_serving_chat` and calls `handler.create_chat_completion(request, raw_request)`.
- The result is one of three things:
  - `ErrorResponse` → `JSONResponse` with the error code.
  - `ChatCompletionResponse` → `JSONResponse` (non-streaming).
  - An async generator of strings → `StreamingResponse(media_type="text/event-stream")`, wrapped by `with_sse_keep_alive()` when `--sse-keep-alive-interval` is set.

### 4. `OpenAIServingChat`: from request to engine call

`OpenAIServingChat` is in `vllm/entrypoints/openai/chat_completion/serving.py`. It extends `GenerateBaseServing` and `BaseServing`.

At construction it asks `ParserManager.get_parser()` for one `Parser` class (`self.parser_cls`). This class combines the tool parser and the reasoning parser. It also reads the model's `generation_config` defaults with `model_config.get_diff_sampling_param()`.

`create_chat_completion()` first rejects an empty `messages` list. Then `_create_chat_completion()` runs:

1. `chat_template_kwargs = online_renderer.effective_chat_template_kwargs(request)`. This merges request kwargs with server defaults (see step 7).
2. If a parser class exists, `_make_parser()` makes one parser instance for this request.
3. `render_chat_request()` → `_check_model()` (served name / LoRA name check) → `_preflight()` → `online_renderer.render_chat(request)`. It returns `(conversation, engine_inputs)`.
4. The request ID becomes `chatcmpl-<id>`. `_maybe_get_adapters()` finds a LoRA request. A `data_parallel_rank` header may pin a DP rank.
5. For each engine input:
   - `get_max_tokens()` computes `max_tokens`. It is the minimum of `max_model_len - prompt_len`, the request value (or the server default), the `generation_config` override and a platform limit.
   - `request.to_sampling_params(max_tokens, default_sampling_params)` builds `SamplingParams`. Priority: user value, then server default, then OpenAI default. With `stream=True`, `output_kind` is `RequestOutputKind.DELTA`; else `FINAL_ONLY`. `kv_transfer_params` go into `extra_args`.
   - With `use_beam_search`, it builds `BeamSearchParams` and calls `self.beam_search(...)`.
   - Else it calls `self.engine_client.generate(engine_input, sampling_params, sub_request_id, lora_request=..., priority=..., data_parallel_rank=..., session_id=..., reasoning_ended=..., reasoning_parser_kwargs=...)`.
6. `_engine_reasoning_kwargs()` fills the two reasoning fields. `reasoning_ended` comes from `request.resolve_reasoning_ended(parser, prompt_token_ids)`. It tells the engine whether the prompt already closed the reasoning block. Structured outputs (grammar) use it to know when to start the grammar (see `vllm/v1/structured_output/__init__.py`).
7. If `request.stream`, it returns `chat_completion_stream_generator(...)`. Else it awaits `chat_completion_full_generator(...)`.

### 5. `OnlineRenderer.render_chat`: server-side checks

`OnlineRenderer` is in `vllm/renderers/online_renderer.py`. One instance serves all chat-like endpoints. `render_chat()` does:

1. **Mistral fix-ups** when the tokenizer is Mistral (`_mt.maybe_serialize_tool_calls`, `truncate_tool_call_ids`, `validate_request_params`).
2. **Tool-choice checks.** If no tool parser exists (and not Mistral, not Harmony):
   - `tool_choice="auto"` without `--enable-auto-tool-choice` → error.
   - `tool_choice="required"` or a named function → error "requires --tool-call-parser".
3. **Tool list.** `tool_dicts = [tool.model_dump() for tool in request.tools]`. With `tool_choice="none"` and `--exclude-tools-when-tool-choice-none`, tools are dropped.
4. **Normal path:** `validate_chat_template()` rejects a request-supplied template unless `--trust-request-chat-template` is set. Then `preprocess_chat()`.
5. **Harmony path** (model type `gpt_oss`): `_make_request_with_harmony()` builds Harmony messages (system preamble, tools, reasoning effort) and renders token IDs with `render_for_completion()`. No Jinja is used.
6. It records the render time (`observe_request_render_duration`).

`preprocess_chat()` then:

- Validates server-owned template kwargs (`tokenize`, `padding`, `max_length`, `tokenizer_kwargs`, and for HF also `return_dict`, `return_tensors`) are not in the request.
- Validates multimodal kwargs against `MultiModalRequestPolicy` (`--trust-request-mm-kwargs`).
- Builds `TokenizeParams` with `request.build_tok_params(model_config)` and `ChatParams` with `renderer.resolve_chat_params(request.build_chat_params(), template_kwargs={"tools": tool_dicts})`.
- **Token reuse:** with prefill/decode disaggregation, `kv_transfer_params` may carry the prefill node's prompt token IDs. If `_reused_prompt_token_ids()` returns IDs, it skips templating and tokenization and uses `tokens_input(reuse_ids)`.
- Else it calls `renderer.render_chat_async([messages], chat_params, tok_params, ...)`.
- **Parser `adjust_request`:** if a parser exists and tools or reasoning are active, it makes a parser instance, gives it the prompt token IDs, and calls `request_parser.adjust_request(request)`. This step can add a grammar (an xgrammar "structural tag") to `request.structured_outputs`, so the model must produce valid tool-call syntax. See step 13.

### 6. `BaseRenderer.render_chat_async`: the render pipeline

The renderer is the core of input processing. `BaseRenderer` is in `vllm/renderers/base.py`. The concrete class comes from `renderer_from_config()` in `renderers/registry.py`. It loads the tokenizer, reads the tokenizer mode, and looks up `_VLLM_RENDERERS` (for example `"hf"` → `HfRenderer`, `"mistral"` → `MistralRenderer`, `"deepseek_v4"` → `DeepseekV4Renderer`).

The pipeline has three stages. Both chat and completion share stages 2 and 3.

```
Stage 1: render  -> DictPrompt       (messages -> text or token ids, + multi_modal_data)
Stage 2: tokenize -> TokPrompt       (text -> token ids, truncation, length checks)
Stage 3: process_for_engine -> EngineInput  (multimodal processor, placeholders, arrival_time)
```

- **Stage 1 (chat):** `render_messages_async()` per conversation. `_prepare_chat_params()` sets `tokenize` in the template kwargs to `tokenize_in_chat_template` and merges media IO kwargs.
- **Stage 1 (completion):** `render_prompts_async()` copies the prompt dict. A `bytes` prompt is a serialized tensor. It is loaded as `EmbedsPrompt` with `safe_load_prompt_embeds`.
- **Stage 2:** `tokenize_prompts_async()` → `_tokenize_singleton_prompt_async()`. If the prompt already has `prompt_token_ids` or `prompt_embeds`, it skips the tokenizer. Else it calls the tokenizer in the thread pool. Then `TokenizeParams.apply_post_tokenization()` truncates and checks length. If text was cut, it detokenizes to rebuild the prompt text (only when `needs_detokenization`, for `echo`).
- **Stage 3:** `process_for_engine_async()` → `_process_singleton_async()`. For a prompt with `multi_modal_data`, `_process_multimodal()` runs the model's multimodal processor (step 8). Else `tokens_input(ids)`. It sets `engine_input["arrival_time"]`.

**Threading.** The renderer owns two pools. `_executor` (size `renderer_num_workers`) runs tokenization and template rendering. `_mm_executor` (size 1) runs multimodal processing. The single MM worker keeps order and avoids numba concurrency faults (see comments in `BaseRenderer.__init__`). For HF fast tokenizers, `maybe_make_thread_pool()` gives each thread its own deep copy, because HF tokenizers mutate shared state for truncation.

<figure class="dg">
<svg viewBox="0 0 480 356" role="img" aria-label="The render pipeline: messages or a prompt go through stage 1 render to a DictPrompt, stage 2 tokenize to a TokPrompt, and stage 3 process_for_engine to an EngineInput. The _executor thread pool runs stages 1 and 2; the single-thread _mm_executor runs multimodal processing in stage 3."><title>The render pipeline: messages or a prompt go through stage 1 render to a DictPrompt, stage 2 tokenize to a TokPrompt, and stage 3 process_for_engine to an EngineInput. The _executor thread pool runs stages 1 and 2; the single-thread _mm_executor runs multimodal processing in stage 3.</title><desc>Three stages turn messages into an EngineInput; a pool runs template and tokenizer work, and one thread runs all multimodal work.</desc>
<defs><marker id="vl01a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl01aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="vl01ao" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="16" width="270" height="34" rx="5"/>
<text x="155" y="37.9" text-anchor="middle">messages or prompt</text>
<path class="la" d="M155,50 V70" marker-end="url(#vl01aa)"/>
<rect class="bxa" x="20" y="72" width="270" height="50" rx="5"/>
<text x="155" y="92.9" text-anchor="middle">Stage 1: render</text>
<text class="s m" x="155" y="110.9" text-anchor="middle">chat template or copy prompt</text>
<path class="la" d="M155,122 V146" marker-end="url(#vl01aa)"/>
<text class="s mono ac" x="166" y="140">DictPrompt</text>
<rect class="bxa" x="20" y="148" width="270" height="50" rx="5"/>
<text x="155" y="168.9" text-anchor="middle">Stage 2: tokenize</text>
<text class="s m" x="155" y="186.9" text-anchor="middle">truncate, check length</text>
<path class="la" d="M155,198 V222" marker-end="url(#vl01aa)"/>
<text class="s mono ac" x="166" y="216">TokPrompt</text>
<rect class="bxa" x="20" y="224" width="270" height="50" rx="5"/>
<text x="155" y="244.9" text-anchor="middle">Stage 3: process_for_engine</text>
<text class="s m" x="155" y="262.9" text-anchor="middle">MM processor, arrival_time</text>
<path class="lo" d="M155,274 V298" marker-end="url(#vl01ao)"/>
<rect class="bxo" x="20" y="300" width="270" height="34" rx="5"/>
<text class="mono" x="155" y="321.9" text-anchor="middle">EngineInput</text>
<rect class="bx" x="312" y="72" width="156" height="126" rx="6"/>
<text class="mono s" x="390" y="96" text-anchor="middle">_executor</text>
<text class="s m" x="390" y="124" text-anchor="middle">size:</text>
<text class="s mono m" x="390" y="144" text-anchor="middle">renderer_num_workers</text>
<text class="s" x="390" y="182" text-anchor="middle">templates, tokens</text>
<path class="ln dash" d="M312,98 H292 M312,172 H292"/>
<rect class="bx" x="312" y="224" width="156" height="50" rx="5"/>
<text class="s mono" x="390" y="245.2" text-anchor="middle">_mm_executor</text>
<text class="s m" x="390" y="261.2" text-anchor="middle">size 1: keeps order</text>
<path class="ln dash" d="M312,249 H292"/>
<text class="s m" x="390" y="300" text-anchor="middle">thread pools</text>
</svg>
<figcaption>Three stages turn messages into an EngineInput; a pool runs template and tokenizer work, and one thread runs all multimodal work.</figcaption>
</figure>

### 7. Chat templates

`HfRenderer.render_messages_async()` in `vllm/renderers/hf.py` does the chat work:

1. `parse_chat_messages_async()` (in `chat_utils/chat_message.py`) turns OpenAI messages into a `conversation` list. It also collects `mm_data` and `mm_uuids` (step 8).
2. `params.get_apply_chat_template_kwargs()` gives the kwargs: `add_generation_prompt`, `continue_final_message`, `tools`, `documents`, `enable_thinking`, `reasoning_effort` and any user `chat_template_kwargs`.
3. `_apply_chat_template_async(...)` runs `safe_apply_chat_template()` in the thread pool. `_render_with_timeout()` stops it after `VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT` seconds (default 30). On timeout it replaces the stuck pool.
4. `parse_dec_only_prompt(prompt_raw)` makes a `TextPrompt` or `TokensPrompt`. Multimodal data and UUIDs are attached.

**Which template?** `resolve_chat_template()` uses this order:

1. The template given by the request (`chat_template`) or the server (`--chat-template`).
2. A vLLM override file for the model type (`get_chat_template_override_path`, `vllm/transformers_utils/chat_templates/registry.py`).
3. The HF `AutoProcessor` template (only when no tools are given).
4. The HF `AutoTokenizer` template.
5. A vLLM fallback file (for example `template_chatml.jinja`).

If none exist, it raises `ChatTemplateResolutionError`.

<figure class="dg">
<svg viewBox="0 0 480 366" role="img" aria-label="resolve_chat_template tries five sources in order: the request or server template, a vLLM override for the model type, the HF AutoProcessor template when no tools are given, the HF AutoTokenizer template, and a vLLM fallback file. The first one found is used. If none exists it raises ChatTemplateResolutionError."><title>resolve_chat_template tries five sources in order: the request or server template, a vLLM override for the model type, the HF AutoProcessor template when no tools are given, the HF AutoTokenizer template, and a vLLM fallback file. The first one found is used. If none exists it raises ChatTemplateResolutionError.</title><desc>The first template source that exists wins; if all five are missing, the request fails.</desc>
<defs><marker id="vl01b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl01bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="vl01bw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="16" width="300" height="40" rx="5"/>
<text class="s" x="170" y="40.2" text-anchor="middle">1 request or --chat-template</text>
<path class="lo" d="M320,36 H358" marker-end="url(#vl01bo)"/>
<path class="ln" d="M170,56 V72" marker-end="url(#vl01b)"/>
<text class="s m" x="180" y="69">not found</text>
<rect class="bx" x="20" y="74" width="300" height="40" rx="5"/>
<text class="s" x="170" y="98.2" text-anchor="middle">2 vLLM override (model type)</text>
<path class="lo" d="M320,94 H358" marker-end="url(#vl01bo)"/>
<path class="ln" d="M170,114 V130" marker-end="url(#vl01b)"/>
<text class="s m" x="180" y="127">not found</text>
<rect class="bx" x="20" y="132" width="300" height="40" rx="5"/>
<text class="s" x="170" y="156.2" text-anchor="middle">3 HF AutoProcessor (no tools)</text>
<path class="lo" d="M320,152 H358" marker-end="url(#vl01bo)"/>
<path class="ln" d="M170,172 V188" marker-end="url(#vl01b)"/>
<text class="s m" x="180" y="185">not found</text>
<rect class="bx" x="20" y="190" width="300" height="40" rx="5"/>
<text class="s" x="170" y="214.2" text-anchor="middle">4 HF AutoTokenizer template</text>
<path class="lo" d="M320,210 H358" marker-end="url(#vl01bo)"/>
<path class="ln" d="M170,230 V246" marker-end="url(#vl01b)"/>
<text class="s m" x="180" y="243">not found</text>
<rect class="bx" x="20" y="248" width="300" height="40" rx="5"/>
<text class="s" x="170" y="272.2" text-anchor="middle">5 vLLM fallback (chatml)</text>
<path class="lo" d="M320,268 H358" marker-end="url(#vl01bo)"/>
<rect class="bxo" x="362" y="16" width="106" height="272" rx="6"/>
<text class="s ok" x="415" y="136" text-anchor="middle">found:</text>
<text class="s" x="415" y="156" text-anchor="middle">use this</text>
<text class="s" x="415" y="176" text-anchor="middle">template</text>
<path class="lw" d="M170,288 V322" marker-end="url(#vl01bw)"/>
<text class="s wa" x="180" y="310">none found</text>
<rect class="bxw" x="20" y="324" width="300" height="40" rx="5"/>
<text class="s mono" x="170" y="348.2" text-anchor="middle">ChatTemplateResolutionError</text>
</svg>
<figcaption>The first template source that exists wins; if all five are missing, the request fails.</figcaption>
</figure>

**Developer role.** If a message has `role="developer"` and the template does not mention `"developer"`, `safe_apply_chat_template()` converts it to `system` and merges system messages.

**Content format.** Templates read message content in one of two shapes. `"string"` means `content` is one string. `"openai"` means `content` is a list like `[{"type": "text", ...}, {"type": "image"}]`. With `--chat-template-content-format auto`, `_detect_content_format()` parses the Jinja AST. If the template loops over content items, the format is `"openai"`; else `"string"`. The result is cached.

**Kwargs resolution.** `BaseRenderer.resolve_chat_params()` removes unset values (`None`, `"auto"`). It maps `reasoning_effort` through `--reasoning-effort-map`, adds it to template kwargs, and sets `enable_thinking = (effort != "none")` if not given. Then it applies `--default-chat-template-kwargs`.

**Template errors.** If the Jinja template raises (for example for an unsupported `reasoning_effort`), `safe_apply_chat_template()` turns it into `VLLMValidationError`, which the server returns as HTTP 400.

**Non-Jinja renderers.** Some models skip Jinja. `MistralRenderer` uses `mistral_common`. `DeepseekV32Renderer` and `DeepseekV4Renderer` use Python encoders in `tokenizers/deepseek_v*_encoding.py`. `ErgoRenderer`, `InklingRenderer`, `Intellect4Renderer` and `KimiK3Renderer` encode messages in Python. `CohereRenderer` uses the `melody` library. They all return the same `(conversation, DictPrompt)` pair, so the rest of the pipeline does not change.

### 8. Multimodal content and placeholders

A "placeholder" is a special text or token (for example `<image>`) that marks where a media item goes in the prompt. The model's encoder output later replaces these tokens.

The flow has two steps:

**Step A: in message parsing (text level).**
- `parse_chat_message_content_parts()` walks each content part. For an `image_url` part, the content parser (`MultiModalContentParser.parse_image()` or the async variant in `chat_utils/content_parser.py`) fetches the image with a `MediaConnector`. The async parser stores a lazy fetch so many images load in parallel.
- `BaseMultiModalItemTracker.add()` (in `chat_utils/item_tracker.py`) checks the per-prompt limit (`--limit-mm-per-prompt`) and returns `model_cls.get_placeholder_str(modality, i)`. The model class defines this string.
- With content format `"string"`, `get_full_multimodal_text_prompt()` inserts missing placeholders at the front of the message text. If the user already wrote placeholders, it keeps them, and it fails if there are more placeholders than items.
- With content format `"openai"`, the content stays a list of dicts, and the template itself writes the placeholder.
- `mm_tracker.resolve_items()` returns `mm_data` (for example `{"image": [PIL.Image, ...]}`) and `mm_uuids`.

**Step B: in `process_for_engine` (token level).**
- `BaseRenderer._process_multimodal()` builds `MMProcessorInputs` and calls `mm_processor.apply()` (`vllm/multimodal/processing/processor.py`).
- `apply()` runs the HF processor on the media (with a processor cache keyed by item hash). Then it **expands** each placeholder to the real number of feature tokens. One image may become hundreds of tokens.
- It returns a `MultiModalInput` with `prompt_token_ids` (expanded), `mm_kwargs` (tensors such as `pixel_values`), `mm_hashes`, and `mm_placeholders`. Each placeholder is a `PlaceholderRange(offset, length, is_embed)`.

<figure class="dg">
<svg viewBox="0 0 480 352" role="img" aria-label="Step A puts one image placeholder in the text. Step B, mm_processor.apply, expands it to many feature tokens starting at offset 3 and returns a MultiModalInput with expanded token ids, pixel_values tensors and a PlaceholderRange."><title>Step A puts one image placeholder in the text. Step B, mm_processor.apply, expands it to many feature tokens starting at offset 3 and returns a MultiModalInput with expanded token ids, pixel_values tensors and a PlaceholderRange.</title><desc>One placeholder in the text becomes many feature tokens; PlaceholderRange records where they start and how many there are.</desc>
<defs><marker id="vl01c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl01ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Step A: text level (toy tokens)</text>
<rect class="bx" x="20" y="34" width="50" height="32" rx="5"/>
<text class="s mono" x="45" y="54.2" text-anchor="middle">What</text>
<rect class="bx" x="74" y="34" width="40" height="32" rx="5"/>
<text class="s mono" x="94" y="54.2" text-anchor="middle">is</text>
<rect class="bx" x="118" y="34" width="40" height="32" rx="5"/>
<text class="s mono" x="138" y="54.2" text-anchor="middle">in</text>
<rect class="bxa" x="162" y="34" width="76" height="32" rx="5"/>
<text class="s mono" x="200" y="54.2" text-anchor="middle">&lt;image&gt;</text>
<rect class="bx" x="242" y="34" width="34" height="32" rx="5"/>
<text class="s mono" x="259" y="54.2" text-anchor="middle">?</text>
<rect class="bx" x="330" y="34" width="130" height="32" rx="5"/>
<text class="s" x="395" y="54.2" text-anchor="middle">mm_data: image</text>
<path class="la" d="M240,70 V104" marker-end="url(#vl01ca)"/>
<text class="s mono ac" x="252" y="92">mm_processor.apply()</text>
<text class="h" x="20" y="124">Step B: token level</text>
<rect class="bx" x="20" y="150" width="50" height="32" rx="5"/>
<text class="s mono" x="45" y="170.2" text-anchor="middle">What</text>
<rect class="bx" x="74" y="150" width="40" height="32" rx="5"/>
<text class="s mono" x="94" y="170.2" text-anchor="middle">is</text>
<rect class="bx" x="118" y="150" width="40" height="32" rx="5"/>
<text class="s mono" x="138" y="170.2" text-anchor="middle">in</text>
<rect class="bxa" x="162" y="150" width="30" height="32"/>
<rect class="bxa" x="192" y="150" width="30" height="32"/>
<rect class="bxa" x="222" y="150" width="30" height="32"/>
<rect class="bxa" x="252" y="150" width="30" height="32"/>
<text class="s" x="267" y="171" text-anchor="middle">…</text>
<rect class="bxa" x="282" y="150" width="30" height="32"/>
<rect class="bxa" x="312" y="150" width="30" height="32"/>
<rect class="bxa" x="342" y="150" width="30" height="32"/>
<rect class="bx" x="376" y="150" width="34" height="32" rx="5"/>
<text class="s mono" x="393" y="170.2" text-anchor="middle">?</text>
<text class="s mono m" x="45" y="144" text-anchor="middle">0</text>
<text class="s mono m" x="94" y="144" text-anchor="middle">1</text>
<text class="s mono m" x="138" y="144" text-anchor="middle">2</text>
<text class="s mono m" x="177" y="144" text-anchor="middle">3</text>
<path class="ln" d="M163,190 v6 h208 v-6"/>
<text class="s" x="267" y="212" text-anchor="middle">length = feature tokens</text>
<text class="s m" x="267" y="228" text-anchor="middle">(often hundreds)</text>
<rect class="bxo" x="20" y="244" width="440" height="96" rx="6"/>
<text class="s mono ok" x="32" y="266">MultiModalInput</text>
<text class="s mono" x="48" y="286">prompt_token_ids: expanded</text>
<text class="s mono" x="48" y="304">mm_kwargs: pixel_values, ...</text>
<text class="s mono" x="48" y="322">PlaceholderRange(offset=3, length)</text>
</svg>
<figcaption>One placeholder in the text becomes many feature tokens; PlaceholderRange records where they start and how many there are.</figcaption>
</figure>

Later, `InputProcessor.process_inputs()` sorts the items by position and builds one `MultiModalFeatureSpec` per item (data, modality, identifier, `mm_position`, `mm_hash`). These go into `EngineCoreRequest.mm_features`. The multimodal section of this guide explains encoder caching.

**Prompt embeddings in chat.** A content part of type `prompt_embeds` puts a raw embedding tensor into the conversation. `HfRenderer` replaces it with a placeholder token, then builds an `EmbedsPrompt` with `prompt_is_token_ids`, a per-position mask (`True` = real token, `False` = row from `prompt_embeds`). This needs `--enable-prompt-embeds`.

### 9. Tokenization

**Loading.** `cached_tokenizer_from_config()` in `tokenizers/registry.py` returns `None` with `--skip-tokenizer-init`. Else `resolve_tokenizer_args()` picks a mode. With `tokenizer_mode="auto"`, a Mistral repo with `tekken.json` or `tokenizer.model.v*` becomes `"mistral"`; everything else becomes `"hf"`. It also sets `truncation_side`: `left` for generation, `right` for pooling. `_VLLM_TOKENIZERS` maps the mode to a class, for example `"hf"` → `CachedHfTokenizer`, `"mistral"` → `MistralTokenizer`. Results are cached with `lru_cache`.

**Speed.** `get_cached_tokenizer()` (in `tokenizers/hf.py`) makes a subclass that caches slow HF properties (`all_special_ids`, vocab, `len`, `max_token_id`).

**Rules.** `TokenizeParams` (in `renderers/params.py`) holds all tokenization rules for one request:
- `max_total_tokens` (usually `max_model_len`) and `max_output_tokens`. The max input length is the first minus the second.
- `truncate_prompt_tokens` and `truncation_side`.
- `add_special_tokens` (chat uses `False` in the offline path, because the template already adds BOS).
- `needs_detokenization` (for `echo`), `return_token_offsets`.
- `apply_pre_tokenization()` checks or pre-trims text. `apply_post_tokenization()` truncates token lists and raises a validation error if the prompt is too long.

### 10. Request parameters

**`SamplingParams`** (`vllm/sampling_params.py`) is a `msgspec.Struct`. It holds `n`, `temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed`, `stop`, `stop_token_ids`, `max_tokens`, `min_tokens`, `logprobs`, `prompt_logprobs`, `skip_special_tokens`, `output_kind`, `structured_outputs`, `logit_bias`, `allowed_token_ids`, `bad_words`, `thinking_token_budget`, `extra_args` and more.
- `output_kind`: `CUMULATIVE` (full text so far), `DELTA` (only new text, for streaming) or `FINAL_ONLY` (only the last output). The offline `LLM` forces `FINAL_ONLY` in `OfflineInferenceMixin._add_request()`.
- `StructuredOutputsParams` holds one constraint: `json`, `regex`, `choice`, `grammar`, `json_object` or `structural_tag`.
- `BeamSearchParams` is a separate small struct for beam search.

**`PoolingParams`** (`vllm/pooling_params.py`) holds `task`, `dimensions`, `use_activation`, `returned_token_ids`, late-interaction and late-chunking options. `InputProcessor._validate_params()` picks a default `task` when none is set.

**Tasks.** `vllm/tasks.py` lists task names. `InputProcessor._validate_params()` rejects `SamplingParams` if the model has no generation task, and `PoolingParams` if it has no pooling task.

### 11. The hand-off: `AsyncLLM.add_request` and `InputProcessor.process_inputs`

`engine_client.generate()` is `AsyncLLM.generate()` in `vllm/v1/engine/async_llm.py`. It calls `add_request()` and then reads a per-request queue.

`AsyncLLM.add_request()`:

1. Raises `EngineDeadError` if the engine died.
2. If `prompt` is an async generator, it uses the streaming-input path (`_add_streaming_input_request`).
3. If `prompt` is a rendered `EngineInput` (a dict with `"type"`), it calls `input_processor.process_inputs()` directly (fast, no blocking work).
4. If `prompt` is raw (text / tokens), it calls `process_inputs_async()`, which runs in the renderer thread pool. Prompts with multimodal data use the single MM worker.
5. It sets `request.reasoning_ended` and `request.reasoning_parser_kwargs`.
6. `assign_request_id()` keeps the user ID in `external_req_id` and adds 8 random characters to `request_id` (unless `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION`).
7. It makes a `RequestOutputCollector` queue.
8. If `n == 1`: `output_processor.add_request()`, then `engine_core.add_request_async(request)`. If `n > 1`: `ParentRequest` makes `n` child requests with their own IDs and seeds, and sends each.

<figure class="dg">
<svg viewBox="0 0 520 444" role="img" aria-label="AsyncLLM.add_request: an async generator takes the streaming-input path; a rendered EngineInput goes straight to process_inputs; raw text or token ids go to process_inputs_async, which is deprecated. The EngineCoreRequest gets an internal id. If n is 1 it is sent once; if n is above 1 a ParentRequest sends n child requests."><title>AsyncLLM.add_request: an async generator takes the streaming-input path; a rendered EngineInput goes straight to process_inputs; raw text or token ids go to process_inputs_async, which is deprecated. The EngineCoreRequest gets an internal id. If n is 1 it is sent once; if n is above 1 a ParentRequest sends n child requests.</title><desc>A rendered EngineInput takes the fast path; n above 1 is split into child requests in the frontend.</desc>
<defs><marker id="vl01d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl01da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="vl01do" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="vl01dw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="130" y="14" width="260" height="36" rx="5"/>
<text class="mono" x="260" y="36.9" text-anchor="middle">AsyncLLM.add_request()</text>
<path class="ln" d="M200,50 L95,86" marker-end="url(#vl01d)"/>
<path class="la" d="M260,50 V86" marker-end="url(#vl01da)"/>
<path class="lw" d="M320,50 L425,86" marker-end="url(#vl01dw)"/>
<rect class="bx dash" x="10" y="88" width="160" height="66" rx="5"/>
<text class="s" x="90" y="109.2" text-anchor="middle">async generator</text>
<text class="s m" x="90" y="125.2" text-anchor="middle">streaming-input</text>
<text class="s m" x="90" y="141.2" text-anchor="middle">path</text>
<rect class="bxa" x="180" y="88" width="160" height="66" rx="5"/>
<text class="s" x="260" y="109.2" text-anchor="middle">EngineInput dict</text>
<text class="s mono" x="260" y="125.2" text-anchor="middle">process_inputs</text>
<text class="s ok" x="260" y="141.2" text-anchor="middle">fast, no blocking</text>
<rect class="bxw" x="350" y="88" width="160" height="66" rx="5"/>
<text class="s" x="430" y="109.2" text-anchor="middle">raw text / ids</text>
<text class="s mono" x="430" y="125.2" text-anchor="middle">process_inputs_async</text>
<text class="s wa" x="430" y="141.2" text-anchor="middle">deprecated</text>
<path class="la" d="M260,154 V188" marker-end="url(#vl01da)"/>
<path class="lw" d="M430,154 L340,190" marker-end="url(#vl01dw)"/>
<rect class="bxa" x="150" y="190" width="220" height="50" rx="5"/>
<text x="260" y="210.9" text-anchor="middle">EngineCoreRequest</text>
<text class="s m" x="260" y="228.9" text-anchor="middle">id + 8 random chars</text>
<path class="la" d="M260,240 V266" marker-end="url(#vl01da)"/>
<rect class="bx" x="190" y="268" width="140" height="34" rx="17"/>
<text class="mono" x="260" y="289.9" text-anchor="middle">n == 1 ?</text>
<path class="lo" d="M210,302 L140,340" marker-end="url(#vl01do)"/>
<text class="s ok" x="150" y="322" text-anchor="end">yes</text>
<path class="lo" d="M310,302 L380,340" marker-end="url(#vl01do)"/>
<text class="s ok" x="370" y="322">no: n &gt; 1</text>
<rect class="bxo" x="30" y="342" width="220" height="66" rx="5"/>
<text class="s mono" x="140" y="363.2" text-anchor="middle">output_processor</text>
<text class="s mono" x="140" y="379.2" text-anchor="middle">.add_request()</text>
<text class="s mono" x="140" y="395.2" text-anchor="middle">add_request_async()</text>
<rect class="bxo" x="270" y="342" width="220" height="66" rx="5"/>
<text class="s mono" x="380" y="363.2" text-anchor="middle">ParentRequest</text>
<text class="s" x="380" y="379.2" text-anchor="middle">n child requests,</text>
<text class="s" x="380" y="395.2" text-anchor="middle">own ids and seeds</text>
<text class="s m" x="260" y="432" text-anchor="middle">all go to the engine core over ZMQ</text>
</svg>
<figcaption>A rendered EngineInput takes the fast path; n above 1 is split into child requests in the frontend.</figcaption>
</figure>

`InputProcessor.process_inputs()` in `vllm/v1/engine/input_processor.py`:

1. `_validate_params()`: `SamplingParams.verify(...)` (logprobs limits, stop tokens, logit bias, structured outputs), custom logits-processor checks, diffusion checks, `thinking_token_budget` needs a reasoning config, watermarking. For pooling: task choice and `PoolingParams.verify()`.
2. `_validate_lora()` and a `data_parallel_rank` range check.
3. If the prompt is raw, it renders it now with `renderer.render_cmpl()` and logs a deprecation warning.
4. `split_enc_dec_input()` splits encoder and decoder parts. `current_platform.validate_request()` and `_validate_model_inputs()` check length: the prompt must not be empty and must be shorter than `max_model_len`. Each multimodal item must fit in the encoder cache. Token IDs must be in the vocabulary (`renderer.validate_token_ids`). If a check fails, it queues MM cache invalidations so the item is resent next time.
5. `params.clone()`, then apply watermarking. If `max_tokens` is `None`, set it to `max_model_len - prompt_len`. `update_from_generation_config()` adds EOS IDs from `generation_config.json` to `stop_token_ids`. `update_from_tokenizer()` converts `bad_words` to token IDs.
6. For multimodal input, it builds the sorted `mm_features` list.
7. It returns `EngineCoreRequest(request_id, prompt_token_ids, prompt_embeds, prompt_is_token_ids, mm_features, sampling_params, pooling_params, arrival_time, lora_request, cache_salt, priority, data_parallel_rank, trace_headers, resumable, session_id, kv_hints)`.

The `EngineCoreRequest` is a `msgspec.Struct` with `array_like=True`, so it serializes fast over ZMQ to the engine core process.

```mermaid
sequenceDiagram
    accTitle: 11. The hand-off: AsyncLLM.addrequest and InputProcessor.processinputs
    accDescr: Sequence: POST /v1/chat/completions JSON; create_chat_completion(request); render_chat(request); render_chat_async(messages, chat_params, tok_params); parse messages, fetch media, ...
    participant C as Client
    participant R as Router
    participant S as ServingChat
    participant OR as OnlineRenderer
    participant BR as HfRenderer
    participant A as AsyncLLM
    participant IP as InputProcessor
    participant EC as EngineCore
    C->>R: POST /v1/chat/completions JSON
    R->>S: create_chat_completion(request)
    S->>OR: render_chat(request)
    OR->>BR: render_chat_async(messages, chat_params, tok_params)
    BR->>BR: parse messages, fetch media, apply chat template
    BR->>BR: tokenize, truncate, run MM processor
    BR-->>OR: conversation, EngineInput
    OR->>OR: parser.adjust_request adds tool grammar
    OR-->>S: conversation, engine_inputs
    S->>S: to_sampling_params, get_max_tokens
    S->>A: generate(engine_input, sampling_params, request_id)
    A->>IP: process_inputs(...)
    IP-->>A: EngineCoreRequest
    A->>EC: add_request_async over ZMQ
    loop each engine step
        EC-->>A: EngineCoreOutputs
        A->>A: OutputProcessor detokenizes, puts RequestOutput in queue
        A-->>S: RequestOutput delta
        S->>S: ChatStreamProcessor.step, Parser.parse_delta
        S-->>C: data: chunk JSON
    end
    S-->>C: data: [DONE]
```

### 12. The offline path: `LLM.generate()` and `LLM.chat()`

`LLM` is in `vllm/entrypoints/llm.py`. It mixes in `BeamSearchOfflineMixin`, `PoolingOfflineMixin`, `RLOfflineMixin` and `OfflineInferenceMixin`.

**Construction.** `LLM.__init__()` turns its keyword arguments into `EngineArgs`. It refuses `data_parallel_size > 1` (except with the `external_launcher` backend or on TPU). It sets `renderer_num_workers=1` because the offline path is synchronous. Then `LLMEngine.from_engine_args(...)`. It copies `llm_engine.renderer` and sets the chat template config with `ChatTemplateConfig.resolve_offline_chat_template_config()`.

**`LLM.generate(prompts, sampling_params)`:**
1. Checks `runner_type == "generate"`.
2. Uses `get_default_sampling_params()` (from `generation_config`) if `sampling_params` is `None`.
3. `_run_completion()` → `_add_completion_requests()`. For each prompt: `_preprocess_cmpl_one()` → `parse_model_prompt()` → `renderer.render_cmpl()`. This is the same 3-stage pipeline, but synchronous.
4. `_render_and_add_requests()` uses a generator. So prompt *i+1* is rendered only after prompt *i* is added. The engine can start work early.
5. `_add_request()` sets `output_kind = FINAL_ONLY`, makes a counter-based request ID, and calls `llm_engine.add_request()`. `LLMEngine.add_request()` calls the same `InputProcessor.process_inputs()` and sends to the engine core.
6. `_run_engine()` loops `llm_engine.step()` until no requests are left. It collects finished `RequestOutput`s and sorts them by request ID.

**`LLM.chat(messages, ...)`:**
1. `_resolve_chat_params()` builds `ChatParams` with `add_generation_prompt`, `continue_final_message`, `tools` and kwargs.
2. If `enable_thinking` or `tools` is set, `_adjust_params_for_parsing()` may set `skip_special_tokens=False` for Gemma4, because its reasoning and tool markers are special tokens.
3. `_preprocess_chat()` uses `add_special_tokens=False` and calls `renderer.render_chat()`.
4. The offline path does **not** parse tool calls or reasoning. The text in `RequestOutput` is raw model text.

### 13. Tool calls and reasoning: the `Parser` layer

Many models write "reasoning" (thinking text, often in `<think>...</think>`) before the answer. Many models also write tool calls in a model-specific syntax (JSON in tags, Python calls, XML). The `Parser` turns this raw text into OpenAI fields: `reasoning`, `content` and `tool_calls`.

**Choosing a parser.** `ParserManager.get_parser()` in `vllm/parser/parser_manager.py` takes `--tool-call-parser` (only used with `--enable-auto-tool-choice`) and `--reasoning-parser`. `_compose_parser()`:
1. Loads the classes from `ToolParserManager` and `ReasoningParserManager`. Both registries load modules lazily by name (`_TOOL_PARSERS_TO_REGISTER`, `_REASONING_PARSERS_TO_REGISTER`). Plugins can add more with `--tool-parser-plugin` / `--reasoning-parser-plugin`.
2. gpt-oss (`is_harmony`) → `HarmonyParser`.
3. If a class says it is part of a "unified" parser (`unified_parser_cls`), it uses that class. The `hf` parsers use `ResponseTemplateParser`, which reads the format from checkpoint metadata.
4. Special cases for `kimi_k3`, `cohere_command3/4` and `minicpmv`.
5. Else it builds a `DelegatingParser` subclass with `reasoning_parser_cls` and `tool_parser_cls`.
6. `validate_parser_tokenizer()` makes one test instance at startup. If the tokenizer lacks the needed tokens, the server fails early.

**Before generation: `adjust_request`.** `DelegatingParser.adjust_request()` first calls the reasoning parser's `adjust_request`. Then `_apply_structural_tag()` builds an xgrammar structural tag for the tool-call syntax when `tool_choice` is `auto`, `required` or a named function. The tag goes into `request.structured_outputs`. So the engine's grammar backend forces the tool-call syntax and the JSON schema of the arguments. `--tool-strict-level` sets how strict this grammar is. With `parallel_tool_calls=false`, `limit_to_single_tool_call()` allows only one call.

**Non-streaming: `Parser.parse()`.** `DelegatingParser.parse()` calls `extract_reasoning(model_output)` and then `_extract_tool_calls(content)`. It returns `(reasoning, content, tool_calls)`. `assemble_chat_message_fields()` then drops reasoning if `include_reasoning` is false and drops tool calls when the request should not have them.

**Streaming: `Parser.parse_delta()`.** One parser instance per choice keeps a `StreamState`. On each delta:
1. On the first call, it checks the prompt: if the prompt already ends reasoning (`is_reasoning_end(prompt_token_ids)`), reasoning is off from the start.
2. **Reasoning phase:** `extract_reasoning_streaming()` returns reasoning deltas. When the end marker arrives, the state switches. Any text after the marker in the same delta is passed to the tool phase.
3. **Tool phase:** `_extract_tool_calls_streaming()` emits `DeltaToolCall` objects: first the ID and function name, then argument fragments.
4. If no phase is active, the text is plain `content`.
5. On the last delta, `finalize_generation()` flushes any arguments not yet sent.
6. If `include_reasoning` is false, reasoning is dropped.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Streaming model text, delta by delta, and where Parser.parse_delta sends each part: text inside think tags goes to reasoning, the end marker switches phase, plain text goes to content, and text inside tool_call tags becomes a tool call with first its id and name, then argument fragments."><title>Streaming model text, delta by delta, and where Parser.parse_delta sends each part: text inside think tags goes to reasoning, the end marker switches phase, plain text goes to content, and text inside tool_call tags becomes a tool call with first its id and name, then argument fragments.</title><desc>parse_delta walks the deltas through phases and sends each piece to the reasoning, content or tool_calls field.</desc>
<defs><marker id="vl01e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl01ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="vl01eo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">model text deltas</text>
<text class="s m" x="290" y="22">DeltaMessage field</text>
<rect class="bx dash" x="20" y="34" width="220" height="28" rx="5"/>
<text class="s mono m" x="130" y="52.2" text-anchor="middle">&lt;think&gt;</text>
<path class="ln dash" d="M240,48 H286" marker-end="url(#vl01e)"/>
<rect class="bx dash" x="288" y="34" width="172" height="28" rx="5"/>
<text class="s m" x="374" y="52.2" text-anchor="middle">marker: not sent</text>
<rect class="bx" x="20" y="72" width="220" height="28" rx="5"/>
<text class="s mono" x="130" y="90.2" text-anchor="middle">I need the weather</text>
<path class="la" d="M240,86 H286" marker-end="url(#vl01ea)"/>
<rect class="bxa" x="288" y="72" width="172" height="28" rx="5"/>
<text class="s" x="374" y="90.2" text-anchor="middle">reasoning</text>
<rect class="bx dash" x="20" y="110" width="220" height="28" rx="5"/>
<text class="s mono m" x="130" y="128.2" text-anchor="middle">&lt;/think&gt;</text>
<path class="ln dash" d="M240,124 H286" marker-end="url(#vl01e)"/>
<rect class="bx dash" x="288" y="110" width="172" height="28" rx="5"/>
<text class="s m" x="374" y="128.2" text-anchor="middle">marker: phase ends</text>
<rect class="bx" x="20" y="148" width="220" height="28" rx="5"/>
<text class="s mono" x="130" y="166.2" text-anchor="middle">Let me check.</text>
<path class="ln" d="M240,162 H286" marker-end="url(#vl01e)"/>
<rect class="bx" x="288" y="148" width="172" height="28" rx="5"/>
<text class="s" x="374" y="166.2" text-anchor="middle">content</text>
<rect class="bx dash" x="20" y="186" width="220" height="28" rx="5"/>
<text class="s mono m" x="130" y="204.2" text-anchor="middle">&lt;tool_call&gt;</text>
<path class="ln dash" d="M240,200 H286" marker-end="url(#vl01e)"/>
<rect class="bx dash" x="288" y="186" width="172" height="28" rx="5"/>
<text class="s m" x="374" y="204.2" text-anchor="middle">marker: tool phase</text>
<rect class="bx" x="20" y="224" width="220" height="28" rx="5"/>
<text class="s mono" x="130" y="242.2" text-anchor="middle">{"name": "get_weather",</text>
<path class="lo" d="M240,238 H286" marker-end="url(#vl01eo)"/>
<rect class="bxo" x="288" y="224" width="172" height="28" rx="5"/>
<text class="s" x="374" y="242.2" text-anchor="middle">tool call: id + name</text>
<rect class="bx" x="20" y="262" width="220" height="28" rx="5"/>
<text class="s mono" x="130" y="280.2" text-anchor="middle">"arguments": {...}}</text>
<path class="lo" d="M240,276 H286" marker-end="url(#vl01eo)"/>
<rect class="bxo" x="288" y="262" width="172" height="28" rx="5"/>
<text class="s" x="374" y="280.2" text-anchor="middle">tool call: args part</text>
<text class="s m" x="20" y="314">One parser per choice keeps a StreamState.</text>
</svg>
<figcaption>parse_delta walks the deltas through phases and sends each piece to the reasoning, content or tool_calls field.</figcaption>
</figure>

**Two kinds of parser implementation.**
- **Legacy hand-written parsers** subclass `ToolParser` or `ReasoningParser`. They keep `previous_text` and re-scan the growing text with regex or partial JSON.
- **Parser-engine parsers** use `ParserEngine` (`vllm/parser/engine/parser_engine.py`). A model format is a `ParserEngineConfig`: terminals (like `<tool_call>`), states (`CONTENT`, `REASONING`, ...) and transitions. One shared incremental lexer does streaming, buffering of partial markers, and token-ID matching. `make_adapters()` in `parser/engine/adapters.py` wraps one engine as both a reasoning adapter and a tool adapter. These set `engine_based_streaming=True`, and then `StreamState` feeds only deltas (no full-text re-scan).

**Registered tool-call parsers, grouped by kind** (from `vllm/tool_parsers/__init__.py`; base classes and markers checked in each file):

| Kind | `--tool-call-parser` names | How it parses |
|---|---|---|
| Parser engine (declarative state machine) | `deepseek_v32`, `deepseek_v4`, `deepseek_v41`, `ergo`, `gemma4`, `glm45`, `glm47`, `granite`, `granite_toolcall_parser`, `inkling`, `kimi_k2`, `ling3`, `llama3_json`, `llama4_json`, `mimo`, `minimax_m2`, `minimax_m3`, `mistral`, `muse`, `musespark`, `plamo3`, `qwen3_coder`, `qwen3_xml`, `qwen4`, `ripple`, `seed_oss`, `step3p5`, `step5`, `zaya`, `zaya_xml` | Subclass of a `*ParserToolAdapter` from `parser/engine/registered_adapters.py`. Format config lives in `vllm/parser/<model>.py`. |
| Unified parsers (own `Parser` class) | `hf` (response template), `beam`, `intellect4`, `kimi_k3`, `cohere_command3`, `cohere_command4`, `openai` (gpt-oss, via `HarmonyParser`) | The tool-parser module re-exports a class from `vllm/parser/`, or `ParserManager` picks a special parser. |
| JSON inside tags or special tokens (legacy) | `hermes`, `qwen3_json`, `longcat`, `granite4`, `granite-20b-fc`, `internlm`, `apertus`, `xlam`, `phi4_mini_json`, `hunyuan_a13b`, `ernie45`, `dots`, `gigachat3`, `lfm2` | Regex to find the tagged block, then (partial) JSON parse of name and arguments. |
| DeepSeek-style special-token blocks (legacy) | `deepseek_v3`, `deepseek_v31`, `step3` | Regex on `<｜tool▁calls▁begin｜>` / `<｜tool_call_begin｜>` style markers. |
| Key/value XML-like tags (legacy) | `hy_v3`, `hy_v4`, `k2_horizon`, `poolside_v1`, `minicpm5`, `muse_glimmer` | Tags such as `<arg_key>` / `<arg_value>` or `<param>`, rebuilt into JSON arguments. |
| Python call syntax (legacy) | `pythonic`, `llama4_pythonic`, `olmo3` | Parse `[func(a=1), ...]` with Python `ast`. |
| Other custom syntax (legacy) | `functiongemma` | Custom `<start_function_call>` / `<escape>` format. |

**Registered reasoning parsers, grouped by kind** (from `vllm/reasoning/__init__.py`):

| Kind | `--reasoning-parser` names |
|---|---|
| Parser-engine adapters | `deepseek_v4`, `deepseek_v41`, `ergo`, `gemma4`, `glm45`, `glm47`, `granite_thinking_parser`, `inkling`, `ling3`, `mimo`, `minicpmv`, `mistral`, `muse`, `musespark`, `nemotron_v3`, `plamo3`, `qwen3`, `qwen4`, `ripple`, `seed_oss`, `step3p5`, `zaya`, `minimax_m2` |
| `<think>`-style token pair (`BaseThinkingReasoningParser` family) | `deepseek_r1`, `step5`, `ernie45`, `hy_v3`, `minimax_m3`, `k2_horizon` |
| Other hand-written | `deepseek_v3`, `holo2`, `poolside_v1`, `granite`, `hunyuan_a13b`, `hy_v4`, `kimi_k3`, `olmo3`, `step3`, `muse_glimmer`, `minimax_m2_append_think`, `cohere_command3`, `cohere_command4` |
| Unified / special | `hf` (response template), `beam`, `intellect4`, `kimi_k2`, `openai_gptoss` (Harmony) |

**Reasoning in the engine too.** The engine core also needs to know where reasoning ends. Grammars (structured outputs) must apply only to the answer, and `thinking_token_budget` must count thinking tokens. So the frontend sends `reasoning_ended` and `reasoning_parser_kwargs` in the `EngineCoreRequest`. `vllm/v1/request.py` copies them into the structured-output request.

### 14. Streaming the response back

**Inside `AsyncLLM`.** A background task `output_handler()` (started by `_run_output_handler()` on the first request) loops:
1. `outputs = await engine_core.get_output_async()`.
2. In chunks of `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` (default 128), `output_processor.process_outputs()` detokenizes new tokens incrementally, checks stop strings, and puts a `RequestOutput` in each request's `RequestOutputCollector`.
3. Requests that hit a stop string are aborted in the engine.

`RequestOutputCollector.put()` merges outputs when the consumer is slow (for `DELTA`, deltas are joined). `generate()` reads with `q.get_nowait() or await q.get()` and yields each `RequestOutput`.

**Inside `OpenAIServingChat.chat_completion_stream_generator_raw()`:**
1. Makes one `ChatStreamProcessor` per choice (`n`). Each owns one parser instance.
2. On the first `RequestOutput`, sends a chunk with `delta.role` (for example `"assistant"`). With `echo`, it also sends the last message content.
3. For each new output: builds logprobs if asked; calls `processor.step(delta_text, token_ids, finish_reason, prompt_token_ids)`. `step()` calls `parser.parse_delta()`, removes tool calls the request should not get, applies `parallel_tool_calls`, and maps the finish reason (for example to `tool_calls` when tools were streamed).
4. If the parser has nothing to send yet (a partial marker), it skips the chunk.
5. On finish, sends a chunk with `finish_reason`. With `stream_options.include_usage`, sends a last chunk with `usage` (prompt, completion, reasoning tokens, cached tokens).

`chat_completion_stream_generator()` serializes each chunk to `data: {json}\n\n`. At the end it writes `data: [DONE]\n\n`. If serialization fails, it writes an error chunk. FastAPI streams these strings to the client.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The stream of server-sent event chunks for one choice: first a chunk with the role, then one chunk per new output with content, no chunk while the parser holds a partial marker, a chunk with finish_reason, an optional usage chunk, and finally data: [DONE]."><title>The stream of server-sent event chunks for one choice: first a chunk with the role, then one chunk per new output with content, no chunk while the parser holds a partial marker, a chunk with finish_reason, an optional usage chunk, and finally data: [DONE].</title><desc>The client sees a role chunk, content deltas, a finish chunk, optional usage, then [DONE].</desc>
<text class="h" x="20" y="22">SSE chunks (JSON simplified)</text>
<rect class="bx" x="20" y="38" width="300" height="30" rx="4"/>
<text class="s mono" x="30" y="58">data: {"delta":{"role":"assistant"}}</text>
<text class="s m" x="332" y="58">first output</text>
<rect class="bxa" x="20" y="78" width="300" height="30" rx="4"/>
<text class="s mono" x="30" y="98">data: {"delta":{"content":"The"}}</text>
<text class="s m" x="332" y="98">new output</text>
<rect class="bxa" x="20" y="118" width="300" height="30" rx="4"/>
<text class="s mono" x="30" y="138">data: {"delta":{"content":" sky"}}</text>
<text class="s m" x="332" y="138">new output</text>
<rect class="bx dash" x="20" y="158" width="300" height="30" rx="4"/>
<text class="s mono m" x="30" y="178">(partial marker: no chunk)</text>
<text class="s m" x="332" y="178">parser waits</text>
<rect class="bx" x="20" y="198" width="300" height="30" rx="4"/>
<text class="s mono" x="30" y="218">data: {"finish_reason":"stop"}</text>
<text class="s m" x="332" y="218">on finish</text>
<rect class="bx dash" x="20" y="238" width="300" height="30" rx="4"/>
<text class="s mono" x="30" y="258">data: {"usage":{...}}</text>
<text class="s m" x="332" y="258">include_usage</text>
<rect class="bxo" x="20" y="278" width="300" height="30" rx="4"/>
<text class="s mono" x="30" y="298">data: [DONE]</text>
<text class="s m" x="332" y="298">end of stream</text>
</svg>
<figcaption>The client sees a role chunk, content deltas, a finish chunk, optional usage, then [DONE].</figcaption>
</figure>

**Hidden reasoning.** If `include_reasoning=false`, `ChatStreamProcessor.hide_metadata` is true. Then logprobs and token IDs are not sent, so the hidden reasoning cannot leak through them.

**Non-streaming.** `chat_completion_full_generator()` waits for the final `RequestOutput`, then calls `parser.parse()` per choice and builds one `ChatCompletionResponse`.

### 15. The other entrypoints, in short

- **`/v1/completions`** → `OpenAIServingCompletion.create_completion()` → `OnlineRenderer.render_completion()`. It supports `suffix` (fill-in-the-middle) only when the renderer can render it (`render_completion_suffix`). Then `preprocess_completion()` → `render_cmpl_async()`. No chat template and no parser.
- **`/v1/responses`** → `OpenAIServingResponses`. `render_responses()` turns Responses input items into chat messages (or Harmony messages for gpt-oss). `_generate_with_builtin_tools()` can loop: the model calls a built-in tool through the MCP `ToolServer`, the result is added, and generation continues.
- **`/v1/messages` (Anthropic)** → `AnthropicServingMessages` converts the Anthropic request to a `ChatCompletionRequest` and reuses `OpenAIServingChat`. It converts the output back to Anthropic events.
- **`/cohere/v2/chat`** → `CohereServingChatV2`, also a subclass of `OpenAIServingChat`, with `CohereRenderer`.
- **Pooling (`/v1/embeddings`, `/classify`, `/score`, `/rerank`, `/pooling`)** → classes in `entrypoints/pooling/`. They render input with the same renderer and call `engine_client.encode()` with `PoolingParams`.
- **Speech (`/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/realtime`)** → `entrypoints/speech_to_text/`. Audio becomes a multimodal prompt.
- **`/tokenize`, `/detokenize`** → `ServingTokenization`. It uses the processor-only multimodal cache (`skip_mm_cache`), so it does not fill the main cache.
- **Scale-out** (`--enable-scale-out`): `/v1/chat/completions/render` returns token IDs only. `/inference/v1/generate` takes token IDs and returns token IDs. `/v1/chat/completions/derender` turns token IDs back into a chat response with `OnlineDerenderer`. This lets a CPU frontend do render and derender, and a GPU server do only token work. A render fingerprint (`renderers/fingerprint.py`) proves both sides use the same template and tokenizer.
- **`vllm run-batch`** (`launchers/run_batch.py`) reads an OpenAI batch file and calls the same serving classes without HTTP.

## Key data structures

**User prompt types** (`vllm/inputs/llm.py`, all `TypedDict`):

| Type | Main fields |
|---|---|
| `TextPrompt` | `prompt: str`, optional `multi_modal_data`, `mm_processor_kwargs`, `multi_modal_uuids`, `cache_salt`, `media_io_kwargs` |
| `TokensPrompt` | `prompt_token_ids: list[int]`, optional `prompt`, `token_type_ids`, `prompt_token_offsets`, echo masks |
| `EmbedsPrompt` | `prompt_embeds: Tensor`, optional `prompt_token_ids` + `prompt_is_token_ids` (mixed mode) |
| `ExplicitEncoderDecoderPrompt` | `encoder_prompt`, `decoder_prompt` |
| `PromptType` | Union: `str`, `list[int]`, any prompt dict above, or encoder-decoder prompt |

**Rendered engine inputs** (`vllm/inputs/engine.py`, all `TypedDict`):

| Type | `type` tag | Main fields |
|---|---|---|
| `TokensInput` | `"token"` | `prompt_token_ids`, `prompt`, `arrival_time`, `cache_salt` |
| `EmbedsInput` | `"embeds"` | `prompt_embeds`, optional `prompt_token_ids`, `is_token_ids` |
| `MultiModalInput` | `"multimodal"` | `prompt_token_ids` (expanded), `mm_kwargs`, `mm_hashes`, `mm_placeholders`, `skip_mm_cache` |
| `MultiModalEncDecInput` | `"multimodal"` | Same, plus encoder-side token IDs |
| `EncoderDecoderInput` | (no tag) | `encoder_prompt`, `decoder_prompt` |
| `EngineInput` | — | Union of all the above |

**`EngineCoreRequest`** (`vllm/v1/engine/__init__.py`, `msgspec.Struct`, `array_like=True`):

| Field | Meaning |
|---|---|
| `request_id`, `external_req_id` | Internal unique ID; user ID (set by `assign_request_id`) |
| `prompt_token_ids` | Token IDs (a NumPy int32 array on the wire) |
| `prompt_embeds`, `prompt_is_token_ids` | Embedding input and mixed-mode mask |
| `mm_features` | `list[MultiModalFeatureSpec]`: per-item data, modality, hash, position |
| `sampling_params` / `pooling_params` | Exactly one is set |
| `arrival_time`, `priority`, `data_parallel_rank`, `client_index`, `current_wave` | Scheduling and routing |
| `lora_request`, `cache_salt` | LoRA adapter; prefix-cache salt |
| `reasoning_ended`, `reasoning_parser_kwargs` | Reasoning state for grammar and thinking budget |
| `trace_headers`, `resumable`, `session_id`, `kv_hints`, `block_hashes`, `abort_immediately` | Tracing, sessions, KV transfer support |

**`ChatParams`** (`vllm/renderers/params.py`, dataclass):

| Field | Meaning |
|---|---|
| `chat_template` | Template text or name (request or server) |
| `chat_template_content_format` | `"auto"`, `"string"` or `"openai"` |
| `chat_template_kwargs` | `add_generation_prompt`, `continue_final_message`, `tools`, `documents`, `enable_thinking`, user kwargs |
| `media_io_kwargs`, `mm_processor_kwargs` | Media loading and processor options |
| `tool_choice`, `parallel_tool_calls`, `response_format`, `reasoning_effort` | Used by some native renderers and the effort map |

**`TokenizeParams`** (`vllm/renderers/params.py`, dataclass): `max_total_tokens`, `max_output_tokens`, `pad_prompt_tokens`, `truncate_prompt_tokens`, `truncation_side`, `do_lower_case`, `add_special_tokens`, `return_token_offsets`, `needs_detokenization`, and the parameter names used in error messages.

**`ChatTemplateConfig`** (`vllm/renderers/types.py`): `chat_template`, `chat_template_content_format`, `trust_request_chat_template`, `default_chat_template_kwargs`, `reasoning_effort_map`, `raw_chat_template`.

**`StreamState`** (`vllm/parser/abstract_parser.py`, one per streamed choice):

| Field | Meaning |
|---|---|
| `reasoning_ended` | Reasoning phase finished |
| `tool_call_text_started` | Tool phase began |
| `prompt_reasoning_checked` | Prompt already checked for an end marker |
| `previous_text`, `previous_token_ids` | Accumulated text (legacy parsers only) |
| `history_tool_call_cnt` | Count of earlier tool calls (for Kimi-style IDs) |
| `function_name_returned` | For `required` / named tool choice |
| `engine_based` | True if all parsers are parser-engine based (delta-only feeding) |

**`DeltaMessage`** (`vllm/entrypoints/generate/base/protocol.py`): `role`, `content`, `reasoning`, `tool_calls: list[DeltaToolCall]`.

## Pseudocode

**Server startup (simplified):**

```python
# vllm/entrypoints/cli/serve.py + launchers/api_server/entry.py (simplified)
def serve_cmd(args):
    if args.grpc:            return run(serve_grpc(args))
    if multi_port_lb:        return run_dp_supervisor(args)
    if headless(args):       return run_headless(args)        # engines only
    if args.api_server_count > 1 or rust_frontend:
        return run_multi_api_server(args)                     # engines + N servers
    run(run_server(args))

async def run_server(args):
    sock = setup_server(args, reuse_port=False)
    init_parser_plugin(args)
    engine_args = AsyncEngineArgs.from_cli_args(args)
    async_llm = AsyncLLM.from_vllm_config(engine_args.create_engine_config())
    tasks = await async_llm.get_supported_tasks()
    app = build_app(args, tasks)                  # routers per task
    await init_app_state(async_llm, app.state, args, tasks)  # OnlineRenderer, serving objects
    await serve_http(app, sock=sock)
```

**Chat request to engine (simplified):**

```python
# OpenAIServingChat._create_chat_completion (simplified)
async def create_chat(request):
    kwargs = online_renderer.effective_chat_template_kwargs(request)
    parser = parser_cls(tokenizer, request.tools, chat_template_kwargs=kwargs) if parser_cls else None
    conversation, (engine_input,) = await online_renderer.render_chat(request)
    max_tokens = get_max_tokens(max_model_len, request.max_tokens,
                                len(engine_input["prompt_token_ids"]), defaults)
    params = request.to_sampling_params(max_tokens, defaults)  # DELTA if stream
    gen = engine_client.generate(
        engine_input, params, f"chatcmpl-{rid}",
        reasoning_ended=request.resolve_reasoning_ended(parser, prompt_ids))
    return stream_chunks(gen) if request.stream else await full_response(gen, parser)
```

**Render pipeline (simplified):**

```python
# BaseRenderer.render_chat_async + HfRenderer.render_messages_async (simplified)
async def render_chat(messages, chat_params, tok_params):
    conv, mm_data, mm_uuids = await parse_chat_messages_async(messages, content_format)
    #   -> fetches images, inserts placeholder strings like "<image>"
    template = resolve_chat_template(tokenizer, chat_params.chat_template, tools)
    raw = await with_timeout(apply_chat_template(conv, template, **template_kwargs))
    prompt = parse_dec_only_prompt(raw)            # TextPrompt or TokensPrompt
    prompt["multi_modal_data"] = mm_data
    if "prompt_token_ids" not in prompt:            # stage 2: tokenize
        prompt["prompt_token_ids"] = tokenizer(prompt["prompt"], add_special_tokens=False)
    prompt = tok_params.apply_post_tokenization(tokenizer, prompt)  # truncate / length check
    if mm_data:                                     # stage 3: expand placeholders
        engine_input = mm_processor.apply(prompt_ids, mm_data)  # MultiModalInput
    else:
        engine_input = tokens_input(prompt["prompt_token_ids"])
    engine_input["arrival_time"] = time.time()
    return conv, engine_input
```

**Hand-off to the engine (simplified):**

```python
# InputProcessor.process_inputs (simplified)
def process_inputs(request_id, engine_input, params, supported_tasks, **kw):
    watermark = validate_params(params, supported_tasks)   # params.verify(...)
    enc, dec = split_enc_dec_input(engine_input)
    validate_model_inputs(enc, dec)        # 0 < len < max_model_len, vocab range, MM fits cache
    sp = params.clone()
    if sp.max_tokens is None:
        sp.max_tokens = max_model_len - len(dec["prompt_token_ids"])
    sp.update_from_generation_config(gen_cfg, eos_token_id)  # extra stop ids
    sp.update_from_tokenizer(tokenizer)                      # bad_words -> ids
    mm_features = None
    if dec["type"] == "multimodal":
        mm_features = [MultiModalFeatureSpec(data=dec["mm_kwargs"][m][i],
                         modality=m, mm_position=dec["mm_placeholders"][m][i],
                         mm_hash=dec["mm_hashes"][m][i], ...)
                       for m, i in argsort_mm_positions(dec["mm_placeholders"])]
    return EngineCoreRequest(request_id=request_id,
                             prompt_token_ids=dec["prompt_token_ids"],
                             mm_features=mm_features, sampling_params=sp,
                             arrival_time=engine_input["arrival_time"], **kw)
```

**Streaming parse (simplified):**

```python
# DelegatingParser.parse_delta (simplified)
def parse_delta(delta_text, delta_ids, request, prompt_ids, finished):
    s = self._stream_state
    if not s.prompt_reasoning_checked:
        s.prompt_reasoning_checked = True
        s.reasoning_ended = reasoning_parser is None or is_reasoning_end(prompt_ids)
    msg = None
    if not s.reasoning_ended:
        msg = reasoning_parser.extract_reasoning_streaming(..., delta_text, delta_ids)
        if end_marker_seen(delta_ids):
            s.reasoning_ended = True
            delta_text = text_after_marker(msg)      # goes on to the tool phase
    if s.reasoning_ended and tool_parser is not None:
        msg = tool_parser.extract_tool_calls_streaming(..., delta_text, delta_ids)
    if msg is None and no_phase_active():
        msg = DeltaMessage(content=delta_text)
    if finished:
        msg = finalize_generation(msg)               # flush unsent tool arguments
    if msg and not request.include_reasoning:
        msg.reasoning = None
    return msg
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `--chat-template` | `FrontendArgs`; `init_app_state()` → `ChatTemplateConfig` | Server chat template (file path or Jinja text) |
| `--chat-template-content-format` | `FrontendArgs`; `HfRenderer._resolve_content_format()` | `auto` / `string` / `openai` |
| `--trust-request-chat-template` | `BaseRenderer.validate_chat_template()` | Allow `chat_template` in the request |
| `--default-chat-template-kwargs` | `resolve_default_chat_template_kwargs()` | Default kwargs such as `enable_thinking` |
| `--reasoning-effort-map` | `ChatTemplateConfig.resolve_reasoning_effort()` | Map API effort values to template values |
| `--enable-auto-tool-choice`, `--tool-call-parser` | `ParserManager.get_tool_parser()`, `OnlineRenderer.render_chat()` | Turn on tool-call parsing |
| `--tool-parser-plugin`, `--reasoning-parser-plugin` | `init_parser_plugin()` | Load extra parser modules |
| `--reasoning-parser` | `StructuredOutputsConfig.reasoning_parser`; serving classes | Reasoning split (also used by the engine for grammars) |
| `--tool-strict-level` | `ToolStrictLevel.from_name()` in `ParserManager` | Strictness of the tool-call grammar |
| `--exclude-tools-when-tool-choice-none` | `OnlineRenderer.render_chat()` | Drop tools from the template when `tool_choice="none"` |
| `--response-role` | `get_chat_response_role()` | Role in the first stream chunk |
| `--enable-prompt-tokens-details`, `--enable-force-include-usage` | `OpenAIServingChat` | Extra usage fields; usage in every stream |
| `--sse-keep-alive-interval` | `create_chat_completion` route | Idle SSE comments |
| `--trust-request-mm-kwargs` | `MultiModalRequestPolicy` | Allow per-request MM processor kwargs |
| `--enable-prompt-token-ids` | `_reused_prompt_token_ids()` | Accept forwarded prompt IDs in `kv_transfer_params` |
| `--api-server-count`, `--headless`, `--grpc` | `ServeSubcommand.cmd()` | Launch mode |
| `--enable-scale-out`, `--tokens-only` | `FrontendArgs`; scale-out routers | Render / derender / token-in-token-out endpoints |
| `--tokenizer-mode`, `--tokenizer`, `--skip-tokenizer-init` | `ModelConfig`; `tokenizers/registry.py` | Tokenizer and renderer choice |
| `--renderer-num-workers` (`ModelConfig.renderer_num_workers`) | `BaseRenderer.__init__()` | Size of the render thread pool |
| `--limit-mm-per-prompt` | `BaseMultiModalItemTracker._validate_add()` | Max media items per prompt |
| `--enable-prompt-embeds` | `BaseRenderer._process_embeds()`, `HfRenderer` | Allow embedding inputs |
| `VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT` (default 30 s) | `HfRenderer._render_with_timeout()` | Max time for one template render |
| `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` (default 128) | `AsyncLLM._run_output_handler()` | Output processing chunk size |
| `VLLM_USE_RUST_FRONTEND`, `VLLM_RUST_FRONTEND_PATH` | `cli/serve.py`, `frontend_selection.py` | Use the Rust `vllm-rs` frontend |
| `VLLM_SERVER_DEV_MODE` | `register_api_routers()` | Dev and RL endpoints |
| `VLLM_ENABLE_COHERE_API` | `init_generate_state()` | Cohere v2 endpoint |
| `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION` | `InputProcessor.assign_request_id()` | Keep user request IDs as-is |
| `VLLM_USE_FASTOKENS` | `tokenizers/fastokens.py` | Swap HF tokenizer backend |
| `VLLM_MAX_NUM_BAD_WORDS` | `SamplingParams.update_from_tokenizer()` | Limit on `bad_words` |
| `VLLM_ENFORCE_STRICT_TOOL_CALLING` (default on) | `tool_parsers/abstract_tool_parser.py` | Set to 0 to turn off structural-tag tool grammars |

## How it connects

**Receives from:**
- The user: Python calls or HTTP JSON.
- Config (`vllm/config`, `vllm/engine/arg_utils.py`): `ModelConfig` (max length, tokenizer, multimodal config), `StructuredOutputsConfig` (reasoning parser), `LoRAConfig`.
- The multimodal subsystem (`vllm/multimodal`): `mm_registry.create_processor()`, `BaseMultiModalProcessor.apply()`, processor caches, `PlaceholderRange`, `MultiModalFeatureSpec`.
- The model classes (`vllm/model_executor/models`): `get_placeholder_str()` for each modality.

**Gives to:**
- The engine client (`AsyncLLM` / `LLMEngine` in `vllm/v1/engine`): an `EngineInput` plus params. `InputProcessor` turns it into an `EngineCoreRequest`, which `EngineCoreClient` sends over ZMQ to the engine core process (scheduler, KV cache, model runner — later sections).
- The structured-output subsystem (`vllm/v1/structured_output`): the tool-call structural tag in `SamplingParams.structured_outputs`, plus `reasoning_ended` and `reasoning_parser_kwargs`.

**Gets back from the engine:**
- `RequestOutput` objects from the `OutputProcessor` (detokenized text deltas, token IDs, logprobs, finish reason, cached-token counts).
- This part then parses them (`Parser`) and formats them as OpenAI / Anthropic / Cohere JSON or SSE.

## Not confirmed

- The behavior of the Rust frontend binary (`vllm-rs`) is not in this repository. I only confirmed how Python starts it (`RustFrontendProcessManager`) and how `select_frontend()` chooses it.
- The "how it parses" column in the tool-parser table for legacy parsers is based on their base class and the marker strings found in each file. I did not read every legacy parser line by line.
- The exact inner logic of the `OutputProcessor` and the incremental detokenizer (`vllm/v1/engine/output_processor.py`, `detokenizer.py`) belongs to another section. Here I describe only its role and the `RequestOutputCollector` hand-off.
- The `/v1/decisions` and `/v1/systemone` APIs were only identified (routes and protocol docstrings), not traced in depth.
- The internal steps of the multimodal processor cache (`_cached_apply_hf_processor`) were not traced; this guide's multimodal section covers them.
