# 14. The full vLLM source tree

> Source: vLLM commit ee7be14. Counts are .py files and lines, measured with find and wc.

## How to read this tree

- Each line is one folder or file. The text after `#` says what it does, in a few words.
- `→ §05` means section 05 of this guide explains that part in depth.
- `[N py, L lines]` gives the number of Python files and their total lines in that folder (all levels below it).
- Huge leaf folders (hundreds of model files, parsers) show a count and a few sample names, not every file.
- Read top to bottom: the request path goes entrypoints → engine → scheduler → KV cache → worker → model → sampler.

## Repository top level

The whole Python package `vllm/` holds 4111 `.py` files and 1,658,519 lines.

```text
vllm/  (repo root, commit ee7be14)
├── vllm/                 # the Python package: engine, server, models, kernels glue  [4111 py, 1,658,519 lines]
├── csrc/                 # C++/CUDA/HIP kernels, built into torch ops (_C, _moe_C, ...)  [428 files, ~187k lines]  → §08, §11
├── rust/                 # experimental Rust frontend "vllm-rs" (HTTP server, chat, tokenizer, ZMQ client)  [503 .rs, ~243k lines]  → §01
│   ├── src/              # Cargo crates: cmd, server, chat, text, llm, engine-core-client, parser, ...
│   └── proto/            # gRPC/protobuf schemas: inference.proto, control.proto, kv_events.proto
├── tests/                # pytest suites, one folder per subsystem  [2957 py, ~1.15M lines]
├── docs/                 # mkdocs site; docs/design/ has 32 design notes (map only, can be stale)
├── benchmarks/           # standalone benchmark scripts (latency, serving, prefix cache, kernels)  [131 py]
├── examples/             # runnable examples: basic/, features/, disaggregated/, rl/, tool_calling/, chat templates
├── tools/                # build, CI, lint, profiler, kernel autotune and install helper scripts  [68 py]
├── docker/               # Dockerfiles for CUDA, ROCm, CPU, XPU, ppc64le, s390x, Zen; bake files
├── cmake/                # CMake helpers: cuda_archs, cpu_extension, hipify, external_projects/  → §11
│   └── external_projects/ # fetch rules: vllm_flash_attn, flashmla, deepgemm, triton_kernels, fmha_sm100, ...
├── requirements/         # pip lists per target: common, cuda, rocm, cpu, xpu, tpu, build/, test/, docs
├── recipes/              # 208 per-model deployment YAMLs (models/<hf_org>/<repo>.yaml) + manifest.yaml
├── setup.py              # build entry: picks VLLM_TARGET_DEVICE, runs CMake, lists ext_modules  → §11
├── CMakeLists.txt        # native build: arch lists, Torch, extension targets (_C, _moe_C, ...)  → §11
├── pyproject.toml        # package metadata, `vllm` CLI entry point, lint settings
├── MANIFEST.in           # files to include in the source distribution
├── mkdocs.yaml           # docs site config
├── rust-toolchain.toml   # pins the Rust toolchain (channel 1.95)
├── README.md, SECURITY.md, LICENSE, DCO
└── AGENTS.md, CLAUDE.md  # notes for coding agents working in the repo (content, not part of runtime)
```

<figure class="dg">
<svg viewBox="0 0 480 214" role="img" aria-label="Bar chart of lines per top folder: vllm/ 1,658,519 lines in 4111 Python files, tests/ about 1.15 million in 2957 files, rust/ about 243 thousand in 503 files, csrc/ about 187 thousand in 428 files."><title>Bar chart of lines per top folder: vllm/ 1,658,519 lines in 4111 Python files, tests/ about 1.15 million in 2957 files, rust/ about 243 thousand in 503 files, csrc/ about 187 thousand in 428 files.</title><desc>Bar length is line count: the Python package is the biggest part, and the native kernels in csrc/ are a small share of the lines.</desc>
<text class="h" x="20" y="24">Lines of code by top folder</text>
<text class="mono s" x="20" y="60">vllm/</text>
<rect class="bxa" x="100" y="46" width="300" height="18"/><text class="s" x="406" y="60">1,658,519</text>
<text class="s m" x="100" y="80">4111 .py files</text>
<text class="mono s" x="20" y="106">tests/</text>
<rect class="bx" x="100" y="92" width="208" height="18"/><text class="s" x="314" y="106">~1.15M</text>
<text class="s m" x="100" y="126">2957 .py files</text>
<text class="mono s" x="20" y="152">rust/</text>
<rect class="bx" x="100" y="138" width="44" height="18"/><text class="s" x="150" y="152">~243k (503 .rs files)</text>
<text class="mono s" x="20" y="194">csrc/</text>
<rect class="bx" x="100" y="180" width="34" height="18"/><text class="s" x="140" y="194">~187k (428 files)</text>
</svg>
<figcaption>Bar length is line count: the Python package is the biggest part, and the native kernels in csrc/ are a small share of the lines.</figcaption>
</figure>

## The vllm/ package, folder by folder

Sorted in the reading order of this guide. Helper folders with no own section come last.

| Folder | .py files | Lines | What it does | Section |
|---|---:|---:|---|---|
| `entrypoints/` | 256 | 54,294 | CLI, HTTP servers (OpenAI, Anthropic, Cohere, pooling, speech), offline `LLM` | §01 |
| `renderers/` | 35 | 14,384 | Build prompts: chat templates, tokenization, model-specific renderers | §01 |
| `inputs/` | 3 | 716 | Prompt types (`TextPrompt`, `TokensPrompt`) and engine input types | §01 |
| `tokenizers/` | 16 | 5,091 | Tokenizer protocol, registry, HF wrapper, special tokenizers | §01 |
| `parser/` | 52 | 16,718 | Unified output parsers (reasoning + tool calls) per model family | §01 |
| `tool_parsers/` | 66 | 15,253 | Old-style tool-call parsers, one file per format | §01 |
| `reasoning/` | 47 | 4,918 | Reasoning (thinking) parsers, one file per model | §01 |
| `engine/` | 5 | 3,803 | `EngineArgs`, `EngineClient` interface, aliases to the v1 engine | §02, §12 |
| `v1/` | 528 | 221,787 | The real engine: core, scheduler, KV cache, worker, attention, sampling | §02–§06, §09, §10 |
| `config/` | 40 | 20,732 | All config dataclasses; root `VllmConfig` | §12 |
| `model_executor/` | 901 | 427,658 | Model classes, layers, weight loaders, quantization, kernel selection | §07, §08 |
| `models/` | 1409 | 581,444 | New layout: one folder per big model, split by hardware vendor | §07 |
| `transformers_utils/` | 102 | 24,709 | Load HF configs and processors; vLLM's own config classes | §07 |
| `kernels/` | 23 | 4,194 | Implementations for vLLM IR ops (C, AITER, Triton, Helion) | §08, §11 |
| `compilation/` | 47 | 16,637 | torch.compile backend, graph split, fusion passes, CUDA graph wrappers | §11 |
| `ir/` | 8 | 1,075 | vLLM IR op definitions (layernorm, activation, rope) | §11 |
| `platforms/` | 9 | 6,778 | Hardware detection: CUDA, ROCm, XPU, CPU, TPU | §11 |
| `plugins/` | 8 | 1,064 | Plugin loading; IO processor, endpoint and LoRA resolver plugins | §11, §12 |
| `triton_utils/` | 6 | 659 | Triton import guard, kernel overrides, autotune switches | §11 |
| `cute_utils/` | 5 | 844 | CuTe DSL helpers (dtype maps, tcgen05, mbarrier) | §11 |
| `tilelang_utils/` | 1 | 111 | Lazy TileLang import and `tilelang_jit` | §11 |
| `distributed/` | 264 | 122,229 | Process groups, collectives, KV transfer, EPLB, weight transfer | §10 |
| `multimodal/` | 40 | 15,691 | Image/audio/video loading, processing, hashing, caches | §13 |
| `lora/` | 46 | 16,036 | LoRA adapters: load, manage, wrap layers, Punica kernels | §13 |
| `assets/` | 5 | 282 | Test assets (image, audio, video) from a public bucket | §13 |
| `logging_utils/` | 7 | 481 | Log formatters, uvicorn log config, crash dump | §12 |
| `tracing/` | 4 | 807 | OpenTelemetry tracing and startup timing | §12 |
| `profiler/` | 4 | 1,371 | Torch, CUDA and Proton profiler wrappers | §12 |
| `usage/` | 2 | 281 | Anonymous usage stats | §12 |
| `utils/` | 47 | 14,264 | Shared helpers: hashing, memory, network, torch, NUMA | §12 |
| `snapshot/` | 9 | 2,876 | `vllm snapshot`: save and restore a whole engine process tree | §12 |
| `preload/` | 24 | 4,235 | `vllm preload`: weight cache daemons for fast restarts | §12 |
| `vllm_flash_attn/` | 2 | 845 | Python front of vLLM's FlashAttention fork | §06 |
| `third_party/` | 25 | 14,522 | Vendored code: flash-linear-attention ops, pynvml, flashmla stub | — |
| `device_allocator/` | 5 | 1,255 | CuMem/XPU memory pools for sleep mode | — |
| `ray/` | 3 | 147 | Small Ray helpers (is Ray up, env vars to copy) | — |
| `benchmarks/` | 35 | 16,943 | Code behind `vllm bench` (latency, serve, throughput, sweep) | — |

<figure class="dg">
<svg viewBox="0 0 500 270" role="img" aria-label="Bar chart of the largest folders in the vllm package by lines: models/ 581,444, model_executor/ 427,658, v1/ 221,787, distributed/ 122,229, entrypoints/ 54,294, transformers_utils/ 24,709, config/ 20,732. models/ and model_executor/ together are about 61 percent of all lines."><title>Bar chart of the largest folders in the vllm package by lines: models/ 581,444, model_executor/ 427,658, v1/ 221,787, distributed/ 122,229, entrypoints/ 54,294, transformers_utils/ 24,709, config/ 20,732. models/ and model_executor/ together are about 61 percent of all lines.</title><desc>Highlighted bars are model code: the two model folders hold most of the package, while the engine core in v1/ is about 13%.</desc>
<text class="h" x="20" y="24">Biggest folders in vllm/ (lines)</text>
<text class="mono s" x="20" y="60">models/</text><rect class="bxa" x="170" y="47" width="230" height="18"/><text class="s" x="406" y="60">581,444</text>
<text class="mono s" x="20" y="90">model_executor/</text><rect class="bxa" x="170" y="77" width="169" height="18"/><text class="s" x="345" y="90">427,658</text>
<text class="mono s" x="20" y="120">v1/</text><rect class="bx" x="170" y="107" width="88" height="18"/><text class="s" x="264" y="120">221,787</text>
<text class="mono s" x="20" y="150">distributed/</text><rect class="bx" x="170" y="137" width="48" height="18"/><text class="s" x="224" y="150">122,229</text>
<text class="mono s" x="20" y="180">entrypoints/</text><rect class="bx" x="170" y="167" width="22" height="18"/><text class="s" x="198" y="180">54,294</text>
<text class="mono s" x="20" y="210">transformers_utils/</text><rect class="bx" x="170" y="197" width="10" height="18"/><text class="s" x="186" y="210">24,709</text>
<text class="mono s" x="20" y="240">config/</text><rect class="bx" x="170" y="227" width="8" height="18"/><text class="s" x="184" y="240">20,732</text>
<text class="s ac" x="290" y="210">models/ + model_executor/</text>
<text class="s ac" x="290" y="228">≈ 61% of 1,658,519 lines</text>
</svg>
<figcaption>Highlighted bars are model code: the two model folders hold most of the package, while the engine core in v1/ is about 13%.</figcaption>
</figure>

## Full tree of vllm/

### Top-level modules of vllm/

```text
vllm/
├── __init__.py            # public API: LLM, SamplingParams, ... (lazy imports)  [101 lines]
├── envs.py                # ~300 VLLM_* env vars, read lazily  [2786]  → §12
├── env_override.py        # sets process env defaults on import  → §12
├── version.py             # __version__  → §12
├── logger.py              # init_logger(), log config  → §12
├── exceptions.py          # VLLMError tree (4xx / 5xx)  → §12
├── connections.py         # size-limited, retrying HTTP fetch for media  → §12
├── collect_env.py         # `vllm collect-env` bug-report info  → §12
├── sampling_params.py     # SamplingParams, StructuredOutputsParams  [1560]  → §01, §09
├── pooling_params.py      # PoolingParams for embed / classify  → §01
├── tasks.py               # task names: generate, embed, classify, ...  → §01
├── outputs.py             # RequestOutput, CompletionOutput (user-facing)  → §02
├── logprobs.py            # Logprob, FlatLogprobs  → §09
├── logits_process.py      # old LogitsProcessor type alias only  → §09
├── sequence.py            # IntermediateTensors (pipeline-parallel hidden states)  → §05
├── forward_context.py     # ForwardContext, BatchDescriptor, set_forward_context()  → §11
├── scalar_type.py         # ScalarType for packed weight types (uint4b8, fp4, ...)  → §08
├── _custom_ops.py         # Python wrappers over torch.ops._C kernels  [3722]  → §08, §11
├── _aiter_ops.py          # ROCm AITER kernel wrappers  [6659]
├── _cpu_ops.py            # CPU kernel wrappers (MLA decode, slot mapping)
├── _xpu_ops.py            # Intel XPU kernel wrappers (norms)
└── model_inspection.py    # print module tree and chosen backends  → §07
```

### Front door: entrypoints, renderers, parsers

```text
vllm/
├── entrypoints/                       [256 py, 54,294 lines]  → §01
│   ├── llm.py                         # LLM class: offline generate(), chat(), embed()
│   ├── grpc_server.py                 # thin re-export of the gRPC server
│   ├── cli/                           # the `vllm` command
│   │   ├── main.py                    # main(): build sub-commands, dispatch
│   │   ├── serve.py                   # `vllm serve`: pick server mode
│   │   ├── openai.py                  # `vllm chat` / `vllm complete` clients
│   │   ├── launch.py, run_batch.py, preload.py, snapshot.py, collect_env.py, download_kernels.py
│   │   ├── types.py                   # CLISubcommand base
│   │   └── benchmark/                 # `vllm bench ...` sub-commands (10 files)
│   ├── common/
│   │   ├── cli_args.py                # FrontendArgs: all server flags
│   │   ├── startup.py                 # env setup, log non-default args
│   │   ├── offline.py                 # OfflineInferenceMixin: render-and-add loop
│   │   └── stale_rust_frontend.py     # detect a stale packaged vllm-rs binary
│   ├── launchers/
│   │   ├── api_server/                # entry.py run_server(), app_state.py, routers.py
│   │   ├── app.py                     # build_app(): FastAPI app, middleware
│   │   ├── launcher.py                # socket bind, serve_http() with uvicorn
│   │   ├── frontend_selection.py      # choose Python or Rust frontend
│   │   ├── dp_supervisor.py           # multi-port data-parallel supervisor
│   │   ├── grpc_server.py             # Python gRPC server (--grpc)
│   │   ├── render/                    # render-only server (no engine)
│   │   ├── run_batch.py               # OpenAI batch-file runner
│   │   └── utils/                     # uvicorn log config, SSL cert refresh
│   ├── openai/
│   │   ├── chat_completion/           # /v1/chat/completions: serving, stream processor
│   │   ├── completion/                # /v1/completions
│   │   ├── responses/                 # /v1/responses, Harmony (gpt-oss) context
│   │   ├── models/                    # /v1/models, served names, LoRA list
│   │   ├── decisions/                 # /v1/decisions API
│   │   ├── parser/harmony_utils.py    # Harmony message building
│   │   └── api_server.py              # deprecated re-export shim
│   ├── generate/
│   │   ├── base/                      # GenerateBaseServing, shared wire models
│   │   ├── beam_search/               # beam search (offline mixin)
│   │   ├── generative_scoring/        # next-token probability scoring
│   │   ├── structured_decisions/      # /v1/systemone API
│   │   └── label_reads.py             # logprobs of chosen label tokens
│   ├── anthropic/                     # /v1/messages (subclasses chat serving)
│   ├── cohere/                        # /cohere/v2/chat
│   ├── pooling/                       # embed/, classify/, scoring/, pooling/, token_embed/, base/
│   ├── speech_to_text/                # transcription/, translation/, realtime/ websocket
│   ├── scale_out/                     # render/, derender/, token_in_token_out/ (split frontend)
│   ├── serve/                         # small routers: health, metrics, tokenize, lora, profile,
│   │                                  #   sleep (dev/), sagemaker, middleware, exception_handling
│   ├── mcp/                           # ToolServer for built-in tools (Responses API)
│   └── rl/                            # RL weight-update helpers (offline + online dev)
├── renderers/                         [35 py, 14,384]  → §01
│   ├── base.py                        # BaseRenderer: render, tokenize, MM process
│   ├── hf.py                          # HfRenderer: Jinja chat templates
│   ├── registry.py                    # pick renderer by tokenizer mode
│   ├── online_renderer.py             # server-side validation, preprocess_chat()
│   ├── online_derenderer.py           # token IDs back to OpenAI responses
│   ├── params.py, types.py            # ChatParams, TokenizeParams, template config
│   ├── fingerprint.py                 # hash of template + tokenizer (split frontends)
│   ├── chat_utils/                    # message parse, media fetch, template load
│   ├── inputs/preprocess.py           # parse_model_prompt(), prompt_to_seq()
│   └── mistral.py, qwen4.py, kimi_k3.py, deepseek_v4.py, ... (model-specific)
├── inputs/                            # llm.py (user prompt types), engine.py (EngineInput)  → §01
├── tokenizers/                        # protocol.py, registry.py, hf.py, mistral.py, deepseek_v4*.py,
│                                      #   detokenizer_utils.py, fastokens.py  → §01
├── parser/                            [52 py]  → §01
│   ├── abstract_parser.py             # Parser, DelegatingParser (reasoning + tool)
│   ├── parser_manager.py              # compose a parser class from CLI names
│   ├── engine/                        # ParserEngine: declarative state machine
│   ├── harmony.py, response_template.py
│   └── qwen3.py, mistral.py, kimi_k2.py, gemma4.py, deepseek_v4.py, ... (~35 model files)
├── tool_parsers/                      [66 py]  → §01
│   ├── abstract_tool_parser.py        # ToolParser base, ToolParserManager
│   ├── __init__.py                    # name → module map (lazy)
│   ├── structural_tag_registry.py, streaming.py, tool_strict_level.py, utils.py
│   └── hermes_tool_parser.py, mistral_tool_parser.py, pythonic_tool_parser.py,
│       qwen3_engine_tool_parser.py, gptoss_tool_parser.py, ... (~55 parser files)
└── reasoning/                         [47 py]  → §01
    ├── abs_reasoning_parsers.py       # ReasoningParser base, manager
    ├── basic_parsers.py               # <think>...</think> style base
    └── deepseek_r1_reasoning_parser.py, qwen3_engine_reasoning_parser.py,
        gptoss_reasoning_parser.py, ... (~42 parser files)
```

### Engine and config

```text
vllm/
├── engine/                            [5 py]  → §02
│   ├── arg_utils.py                   # EngineArgs, create_engine_config()  → §12
│   ├── protocol.py                    # EngineClient interface for the API server
│   ├── llm_engine.py                  # alias to v1 LLMEngine
│   └── async_llm_engine.py            # alias to v1 AsyncLLM
└── config/                            [40 py, 20,732]  → §12
    ├── vllm.py                        # VllmConfig root, O0–O3 levels, cross-checks
    ├── model.py, model_arch.py        # ModelConfig, normalized architecture facts
    ├── cache.py                       # CacheConfig: block size, GPU memory, prefix caching  → §04
    ├── scheduler.py                   # SchedulerConfig: batch limits, policy  → §03
    ├── parallel.py                    # ParallelConfig (TP/PP/DP/EP), EPLBConfig  → §10
    ├── compilation.py                 # CompilationConfig, CUDAGraphMode  → §11
    ├── speculative.py                 # SpeculativeConfig  → §09
    ├── lora.py, multimodal.py         # LoRAConfig, MultiModalConfig  → §13
    ├── attention.py, kernel.py, quantization.py, load.py, offload.py, device.py
    ├── kv_transfer.py, kv_events.py, ec_transfer.py, ec_events.py  # disaggregation  → §10
    ├── observability.py, logging.py, profiler.py, watchdog_config.py, fault_tolerance.py
    ├── structured_outputs.py, reasoning.py, pooler.py, mamba.py, diffusion.py, ...
    └── utils.py                       # @config decorator, RuntimeDefault, hash_config
```

### vllm/v1/ (the engine core) — part 1: engine, scheduler, KV cache

```text
vllm/v1/                               [528 py, 221,787 lines]
├── request.py                         # Request (engine-side state), RequestStatus  → §02, §03
├── outputs.py                         # ModelRunnerOutput, SamplerOutput, LogprobsTensors  → §02
├── serial_utils.py                    # msgpack encoder/decoder with zero-copy tensors  → §02
├── utils.py                           # ZMQ addresses, APIServerProcessManager, CpuGpuBuffer  → §02
├── kv_cache_interface.py              # KVCacheSpec, AttentionSpec, KVCacheConfig  → §04
├── kv_cache_layout.py                 # KVCacheLayout enum (axis order)  → §04
├── token_buffer.py                    # int32 token buffer for block hashing  → §04
├── conf_compute_utils.py              # keep H2D/D2H copies async under NVIDIA Confidential Compute
├── engine/                            [16 py, 13,505]  → §02
│   ├── __init__.py                    # wire types: EngineCoreRequest, EngineCoreOutput(s)
│   ├── llm_engine.py                  # LLMEngine: sync frontend (offline LLM)
│   ├── async_llm.py                   # AsyncLLM: asyncio frontend (server)
│   ├── core.py                        # EngineCore busy loop: schedule → execute → update  [3345]
│   ├── core_client.py                 # InprocClient, SyncMPClient, AsyncMPClient, DP clients
│   ├── utils.py                       # launch_core_engines(), process managers, handshake
│   ├── input_processor.py             # prompt + params → EngineCoreRequest  → §01
│   ├── output_processor.py            # EngineCoreOutput → RequestOutput
│   ├── detokenizer.py                 # incremental detokenizer, stop strings
│   ├── logprobs.py                    # frontend logprobs building  → §09
│   ├── parallel_sampling.py           # n > 1 fan-out and merge
│   ├── coordinator.py                 # DPCoordinator process (DP waves)  → §10
│   ├── admission_control.py           # shared request counters across API servers
│   ├── tensor_ipc.py                  # send MM tensors via shared memory
│   ├── checkpoint_resources.py        # release/restore GPU state for checkpoint
│   └── exceptions.py                  # EngineDeadError, ...
├── core/                              [22 py, 17,087]
│   ├── sched/                         → §03
│   │   ├── scheduler.py               # Scheduler.schedule(), update_from_output()  [4403]
│   │   ├── async_scheduler.py         # AsyncScheduler: plan next step early
│   │   ├── interface.py               # SchedulerInterface, PauseState
│   │   ├── output.py                  # SchedulerOutput, NewRequestData, CachedRequestData
│   │   ├── request_queue.py           # FCFS deque, priority heap
│   │   ├── utils.py                   # check_stop()
│   │   ├── prefill_utils.py, pp_utils.py, dp_prefill_hold.py
│   │   └── prefix_lm_scheduler.py, diffusion_scheduler.py
│   ├── kv_cache_manager.py            # KVCacheManager: allocate_slots(), free()  → §04
│   ├── kv_cache_coordinator.py        # coordinate KV cache groups, own BlockPool  → §04
│   ├── single_type_kv_cache_manager.py # full, sliding window, Mamba, ... managers  [3692]  → §04
│   ├── block_pool.py                  # BlockPool: free queue, hash map, eviction  → §04
│   ├── kv_cache_utils.py              # KVCacheBlock, block hashing  → §04
│   ├── kv_cache_planning.py           # startup: group layers, count blocks  → §04
│   ├── kv_cache_config_builder.py, kv_cache_metrics.py  → §04
│   └── encoder_cache_manager.py       # encoder output slots for multimodal  → §03, §13
├── kv_offload/                        [81 py, 22,599]  # native KV offload  → §10
│   ├── base.py, config.py, factory.py, async_lookup.py, file_mapper.py
│   ├── cpu/                           # primary CPU tier: manager, worker, policies/, engines/
│   ├── fs/                            # direct GPU-to-file (gds/, hipfile/)
│   └── tiering/                       # secondary tiers: fs/, obj/, p2p/, kvcr/
├── simple_kv_offload/                 # SimpleCPUOffloadConnector internals  → §10
├── hisparse/                          # host-backed sparse KV for sparse attention  → §10
├── kv_hints/protocol.py               # KvHintsEnvelope request field type  → §01
├── fault_tolerance/                   # EngineCoreSentinel: pause, retry, recover  → §12
└── metrics/                           # stats.py, loggers.py (Prometheus), perf.py (MFU)  → §12
```

### vllm/v1/ — part 2: executor and worker

```text
vllm/v1/
├── executor/                          [9 py, 3,622]  → §05
│   ├── abstract.py                    # Executor base; collective_rpc()
│   ├── uniproc_executor.py            # one worker in the engine process
│   ├── multiproc_executor.py          # one process per GPU, shm message queues
│   ├── ray_executor_v2.py, ray_utils.py, ray_env_utils.py  # Ray actors
│   ├── cuda_checkpoint_executor.py    # sleep by suspending worker processes
│   └── vllm_net_devices.py            # GPU-to-NIC mapping for RDMA
└── worker/                            [182 py, 52,452]  → §05
    ├── worker_base.py                 # WorkerBase, WorkerWrapperBase
    ├── gpu_worker.py                  # Worker: init, load, profile, KV init, execute  [2037]
    ├── cpu_worker.py                  # CPUWorker
    ├── xpu_worker.py, xpu_model_runner.py  # Intel GPU
    ├── utils.py                       # allocate_kv_cache(), AttentionGroup, LoraState
    ├── workspace.py                   # shared scratch memory
    ├── extensible_kv_cache.py         # grow-later KV cache
    ├── startup_plan.py                # reuse profiled KV size across restarts
    ├── ubatching.py, ubatch_utils.py  # dual-batch overlap (DBO)
    ├── dp_utils.py                    # sync padding and graph mode across DP  → §10
    ├── cp_utils.py                    # decode context parallel helpers
    ├── lora_model_runner_mixin.py     # LoRA load/activate  → §13
    ├── mm_encoder_model_runner.py     # encoder-only runner  → §13
    ├── encoder_cudagraph.py, encoder_cudagraph_defs.py  # vision encoder graphs  → §13
    ├── mamba_utils.py, replayssm_utils.py  # Mamba state copy, ReplaySSM state
    ├── iteration_timing.py            # non-blocking GPU step timing
    ├── sentinel/                      # worker fault tolerance, EPLB redistribute
    ├── cpu/                           # CPU model runner, sampler, CPU input batch (31 py)
    └── gpu/                           [126 py]  # model runner V2
        ├── model_runner.py            # GPUModelRunner: execute_model(), sample_tokens()  [2803]
        ├── input_batch.py             # InputBuffers, InputBatch, Triton prep kernels
        ├── states.py                  # RequestState: per-request GPU tensors
        ├── block_table.py             # block tables and slot_mapping  → §04
        ├── buffer_utils.py            # UVA buffers, staged CPU→GPU writes
        ├── attn_utils.py              # init attention backends, build metadata  → §06
        ├── cudagraph_utils.py         # CudaGraphManager  → §11
        ├── cudagraph_warmup.py, warmup.py  # warmup and JIT kernels
        ├── dp_utils.py, pp_utils.py   # DP graph sync, PP tensors  → §10
        ├── kv_connector.py, ec_connector.py  # KV / encoder-cache transfer hooks  → §10
        ├── async_utils.py             # async D2H output copy
        ├── lora_utils.py              # LoRA graph capture  → §13
        ├── pcp_manager.py, cp_utils.py, ubatch_utils.py, eplb_utils.py
        ├── structured_outputs.py      # grammar bitmask kernel  → §09
        ├── model_states/              # default, encoder_decoder, encoder_only, mamba_hybrid, ...
        ├── mm/                        # encoder_cache, encoder_runner, rope (M-RoPE), lora  → §13
        ├── pool/pooling_runner.py     # embedding / scoring runs
        ├── metrics/logits.py          # NaN count kernel
        ├── sample/                    [19 py]  → §09
        │   ├── sampler.py             # Sampler: logits → tokens
        │   ├── states.py              # per-slot temperature, top-k/p, seeds
        │   ├── penalties.py, logit_bias.py, bad_words.py, min_p.py
        │   ├── gumbel.py              # Gumbel-max sampling kernels
        │   ├── logprob.py, prompt_logprob.py, output.py
        │   ├── thinking_budget.py, trace_replay.py, batch_shard.py, watermark.py
        │   └── logits_processor/      # V2 LogitsProcessor ABC and loader
        └── spec_decode/               [67 py]  → §09
            ├── speculator.py          # BaseSpeculator, DraftModelSpeculator
            ├── rejection_sampler.py, rejection_sampler_utils.py
            ├── speculator_config.py, draft_logits.py, utils.py
            ├── adaptive_verification.py, acceptance_estimator.py, fly.py
            ├── extract_hidden_states.py
            └── eagle/, mtp/, multi_module_mtp/, gemma4/, autoregressive/,
                target_dependent_ar/, standalone_ar/, ngram/, suffix/, dflash/,
                dflash2/, dspark/, dspine/, lilicorr/, xpress/, dfly/, single_forward/
```

<figure class="dg">
<svg viewBox="0 0 480 410" role="img" aria-label="Three process kinds. The API server process runs entrypoints, renderers, tokenizers and the AsyncLLM frontend with its input and output processors. It sends EngineCoreRequest to the engine core process, which runs the busy loop, the scheduler, the KV cache manager and the executor, and returns EngineCoreOutputs. The engine core sends SchedulerOutput to one worker process per GPU, which runs the model runner, model code, attention and sampling, and returns ModelRunnerOutput."><title>Three process kinds. The API server process runs entrypoints, renderers, tokenizers and the AsyncLLM frontend with its input and output processors. It sends EngineCoreRequest to the engine core process, which runs the busy loop, the scheduler, the KV cache manager and the executor, and returns EngineCoreOutputs. The engine core sends SchedulerOutput to one worker process per GPU, which runs the model runner, model code, attention and sampling, and returns ModelRunnerOutput.</title><desc>Read the tree as three layers of processes: requests flow down on the left, results flow back up on the right.</desc>
<defs><marker id="vl14a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="vl14b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Which process runs which folders</text>
<rect class="bx" x="20" y="40" width="440" height="78" rx="6"/>
<text class="h" x="32" y="62">API server process</text>
<text class="mono s" x="32" y="84">entrypoints/, renderers/, tokenizers/</text>
<text class="mono s" x="32" y="104">async_llm.py, input_processor.py, ...</text>
<path class="la" d="M120,120 V166" marker-end="url(#vl14a)"/><text class="mono s ac" x="128" y="148">EngineCoreRequest</text>
<path class="lo" d="M330,166 V120" marker-end="url(#vl14b)"/><text class="mono s ok" x="338" y="148">EngineCoreOutputs</text>
<rect class="bxa" x="20" y="168" width="440" height="98" rx="6"/>
<text class="h" x="32" y="190">engine core process</text>
<text class="mono s" x="32" y="212">v1/engine/core.py: schedule → execute</text>
<text class="mono s" x="32" y="232">v1/core/sched/, kv_cache_manager.py</text>
<text class="mono s" x="32" y="252">v1/executor/multiproc_executor.py</text>
<path class="la" d="M120,268 V314" marker-end="url(#vl14a)"/><text class="mono s ac" x="128" y="296">SchedulerOutput</text>
<path class="lo" d="M330,314 V268" marker-end="url(#vl14b)"/><text class="mono s ok" x="338" y="296">ModelRunnerOutput</text>
<rect class="bx" x="20" y="316" width="440" height="78" rx="6"/>
<text class="h" x="32" y="338">worker process, one per GPU</text>
<text class="mono s" x="32" y="360">gpu_worker.py, gpu/model_runner.py</text>
<text class="mono s" x="32" y="380">model_executor/, v1/attention/, gpu/sample/</text>
</svg>
<figcaption>Read the tree as three layers of processes: requests flow down on the left, results flow back up on the right.</figcaption>
</figure>

### vllm/v1/ — part 3: attention, sampling helpers, other

```text
vllm/v1/
├── attention/                         [143 py, 87,920]  → §06
│   ├── backend.py                     # AttentionBackend, AttentionImpl, metadata builder ABCs
│   ├── selector.py                    # get_attn_backend()
│   ├── backends/                      [72 py]
│   │   ├── registry.py                # AttentionBackendEnum: name → class path
│   │   ├── utils.py                   # split decodes/prefills, layout helpers
│   │   ├── flash_attn.py              # FLASH_ATTN (FA2/FA3/FA4)
│   │   ├── flashinfer.py              # FLASHINFER  [3539]
│   │   ├── triton_attn.py             # TRITON_ATTN
│   │   ├── flex_attention.py, composite.py, fa_utils.py
│   │   ├── rocm_attn.py, rocm_aiter_fa.py, rocm_*.py  # AMD backends
│   │   ├── xpu_attn.py, cpu_attn.py, zentorch_sdpa.py
│   │   ├── turboquant_attn.py, ultraquant_attn.py, b12x.py, hpc_attn.py
│   │   ├── mamba_attn.py, mamba2_attn.py, gdn_attn.py, linear_attn.py, short_conv_attn.py
│   │   └── mla/                       [37 py]  # MLA decode + sparse backends
│   │       ├── flashmla.py, flashmla_sparse.py, cutlass_mla.py, triton_mla.py,
│   │       │   flashinfer_mla.py, flashattn_mla.py, rocm_aiter_mla.py, indexer.py, ...
│   │       └── prefill/               # MLA prefill backends + selector
│   └── ops/                           [68 py]
│       ├── triton_unified_attention.py # Triton paged attention kernel
│       ├── triton_decode_attention.py, triton_prefill_attention.py, prefix_prefill.py
│       ├── triton_reshape_and_cache_flash.py, paged_attn.py
│       ├── merge_attn_states.py, triton_merge_attn_states.py
│       ├── flashmla.py, dcp.py, pcp.py, shardq.py  # MLA wrapper, context parallel
│       ├── vit_attn_wrappers.py
│       └── ROCm, TurboQuant, UltraQuant, INT4 kernels (rocm_*.py, ultraquant/, ...)
├── sample/ops/                        # top-k / top-p: torch, FlashInfer, Triton  → §09
├── structured_output/                 # StructuredOutputManager, xgrammar/guidance/outlines  → §09
├── spec_decode/                       # metrics.py, dynamic/ (k schedule)  → §09
├── watermarking/                      # Gumbel watermark sampler and detector  → §09
└── pool/                              # pooling metadata, late-interaction (MaxSim) rerank
```

<figure class="dg">
<svg viewBox="0 0 480 370" role="img" aria-label="Stacked bar of the 221,787 lines in vllm/v1: attention 87,920, worker 52,452, kv_offload 22,599, core 17,087, engine 13,505, executor 3,622, and 24,602 lines in the other files and folders."><title>Stacked bar of the 221,787 lines in vllm/v1: attention 87,920, worker 52,452, kv_offload 22,599, core 17,087, engine 13,505, executor 3,622, and 24,602 lines in the other files and folders.</title><desc>Bar height is line count: attention backends and the worker are most of v1/, while the executor that links them is tiny.</desc>
<text class="h" x="20" y="24">Inside vllm/v1/ (221,787 lines)</text>
<rect class="bxa" x="40" y="50" width="80" height="118.9"/>
<rect class="bx" x="40" y="168.9" width="80" height="70.9"/>
<rect class="bx" x="40" y="239.9" width="80" height="30.6"/>
<rect class="bx" x="40" y="270.4" width="80" height="23.1"/>
<rect class="bx" x="40" y="293.6" width="80" height="18.3"/>
<rect class="bx" x="40" y="311.8" width="80" height="4.9"/>
<rect class="bx dash" x="40" y="316.7" width="80" height="33.3"/>
<path class="ln" d="M122,109.5 H150 M122,204.4 H150 M122,255.2 H150 M122,282 L150,280 M122,302.7 L150,304 M122,314.3 L150,326 M122,333.4 L150,348"/>
<text class="s" x="156" y="114"><tspan class="mono">attention/</tspan> 87,920 lines, 143 py</text>
<text class="s" x="156" y="209"><tspan class="mono">worker/</tspan> 52,452 lines, 182 py</text>
<text class="s" x="156" y="260"><tspan class="mono">kv_offload/</tspan> 22,599, 81 py</text>
<text class="s" x="156" y="285"><tspan class="mono">core/</tspan> 17,087, 22 py</text>
<text class="s" x="156" y="309"><tspan class="mono">engine/</tspan> 13,505, 16 py</text>
<text class="s" x="156" y="331"><tspan class="mono">executor/</tspan> 3,622, 9 py</text>
<text class="s m" x="156" y="353">other files and folders: 24,602</text>
</svg>
<figcaption>Bar height is line count: attention backends and the worker are most of v1/, while the executor that links them is tiny.</figcaption>
</figure>

### vllm/model_executor/

```text
vllm/model_executor/                   [901 py, 427,658 lines]
├── custom_op.py                       # CustomOp (per-platform forward_*), PluggableLayer  → §07, §11
├── parameter.py                       # BasevLLMParameter: shard-aware weight params  → §07, §08
├── utils.py                           # set_weight_attrs, replace_parameter  → §07
├── amd_kernels_routes.py              # which AMD kernel routes run here
├── hw_agnostic/                       # hardware-agnostic layer ports (activation, layernorm)
├── determinism/                       # batch-invariant matmul kernels (VLLM_BATCH_INVARIANT)  → §08
├── models/                            [320 py, 214,981]  → §07
│   ├── registry.py                    # architecture name → class, ModelRegistry
│   ├── interfaces.py                  # SupportsPP, SupportsLoRA, SupportsMultiModal, ...
│   ├── interfaces_base.py             # VllmModel protocols
│   ├── utils.py                       # AutoWeightsLoader, make_layers, PPMissingLayer
│   ├── adapters.py                    # turn a generator into embed / classify model
│   ├── config.py                      # per-model config fixes
│   ├── transformers/                  # Transformers backend: wrap HF model, swap layers
│   └── 297 model files, e.g. llama.py, qwen3.py, qwen3_moe.py, mixtral.py,
│       deepseek_v2.py, gemma3.py, gpt_oss.py, llava.py, qwen2_vl.py, whisper.py, bert.py
├── model_loader/                      [30 py]  → §07
│   ├── __init__.py                    # get_model_loader(), get_model()
│   ├── base_loader.py                 # create → load → post-process flow
│   ├── default_loader.py              # download, iterate, model.load_weights()
│   ├── weight_utils.py                # safetensors / pt iterators, download
│   ├── utils.py                       # initialize_model(), process_weights_after_loading()
│   ├── sharded_state_loader.py, tensorizer_loader.py, runai_streamer_loader.py, dummy_loader.py
│   ├── ipc_weight_cache_loader.py, model_share_loader.py, modelexpress_loader.py
│   ├── ep_weight_filter.py, weight_tying.py, weight_checksum.py, checkpoint_weight_patch.py
│   └── reload/                        # in-place weight reload
├── kernels/                           [114 py]  # kernel selection  → §08
│   ├── linear/                        # LinearKernel base, priority lists per platform
│   │   ├── fp8/, int8/, nvfp4/, mxfp4/, mxfp6/, mxfp8/  # one file per backend
│   │   ├── mixed_precision/           # Marlin, Machete, CUTLASS W4A8, Triton W4A16
│   │   └── cute_dsl/                  # skinny GEMMs, GEMM + reduce-scatter
│   ├── attention/dsa/                 # DeepSeek sparse attention indexer kernels
│   └── mhc/                           # hyper-connection kernels
├── offloader/                         # CPU weight offload: UVA, prefetch  → §07
├── warmup/                            # kernel warmup and autotune (22 files)  → §07
└── layers/                            → see next block
```

### vllm/model_executor/layers/

```text
vllm/model_executor/layers/            [396 py, 158,799 lines]
├── linear.py                          # Column/Row/QKV/Merged parallel linear  [1903]  → §07
├── vocab_parallel_embedding.py        # VocabParallelEmbedding, ParallelLMHead  → §07
├── layernorm.py                       # RMSNorm, GemmaRMSNorm, LayerNorm  → §07
├── activation.py                      # SiluAndMul, GeluAndMul, ...  → §07
├── logits_processor.py                # lm_head matmul, TP gather, soft cap  → §07
├── attention_layer_base.py            # AttentionLayerBase ABC  → §06
├── mla.py                             # MLA wrapper: projections, RoPE, indexer  → §06
├── sparse_attn_indexer.py, sparse_mqa_indexer.py, indexer_topk.py  # DSA indexers  → §06
├── dash_attention.py, lightning_attn.py  # DASH attention, Lightning linear attention
├── mhc.py                             # hyper-connection layers (TileLang / AITER)
├── conv.py, resampler.py, interp_pos_embed.py  # conv, perceiver resampler, 2-D pos embed
├── fused_qk_norm_rope.py, fused_embed_norm.py, fused_allreduce_gemma_rms_norm.py
├── hierarchical_lm_head.py            # centroid-based vocab selection
├── rocm_paged_mxfp4_indexer.py        # ROCm sparse indexer
├── utils.py                           # shared layer helpers
├── attention/                         [13 py]  → §06
│   ├── attention.py                   # Attention layer, unified attention custom ops
│   ├── mla_attention.py               # MLAAttention, MLA common backend
│   ├── cross_attention.py, encoder_only_attention.py, mm_encoder_attention.py
│   ├── chunked_local_attention.py, rswa_attention.py, static_sink_attention.py
│   ├── prefill_prefix_lm_attention.py, sparse_mla_attention.py, sparse_mla_mask.py
│   └── kv_transfer_utils.py           # KV connector load/save around a layer
├── rotary_embedding/                  [19 py]  # get_rope() + Llama3, YaRN, MRoPE, ...  → §07
├── fused_moe/                         [130 py, 63,609]  → §07, §08
│   ├── layer.py                       # FusedMoEFactory
│   ├── routed_experts.py              # RoutedExperts weights
│   ├── modular_kernel.py              # prepare → experts → finalize contract
│   ├── fused_moe.py                   # Triton fused MoE kernels
│   ├── fused_moe_method_base.py, unquantized_fused_moe_method.py, config.py
│   ├── moe_align_block_size.py, moe_permute_unpermute.py, topk_weight_and_reduce.py
│   ├── all2all_utils.py, expert_map_manager.py, eplb_triton.py
│   ├── router/                        # top-k, grouped top-k, bias routers, factory
│   ├── runner/                        # MoERunner, shared experts
│   ├── prepare_finalize/              # DeepEP, MoRI, NIXL EP, FlashInfer NVLink, naive
│   ├── experts/                       [47 py]  # triton_moe, cutlass_moe, deep_gemm_moe,
│   │                                  #   marlin_moe, trtllm_*, flashinfer_*, rocm_aiter_moe, ...
│   ├── oracle/                        # backend chooser per quant format  → §08
│   └── configs/                       # 408 tuned kernel JSON configs + README
├── mamba/                             [44 py]  → §07
│   ├── abstract.py                    # MambaBase
│   ├── mamba_mixer2.py, short_conv.py, mamba_utils.py, checkpoint.py
│   ├── gdn/                           # gated delta net (Qwen, Kimi, OLMo)
│   ├── linear/                        # linear attention layers
│   └── ops/                           # SSD scan, causal conv1d, state update kernels
├── pooler/                            # Pooler, seqwise/, tokwise/  → §07
├── quantization/                      [139 py, 45,977]  → §08
│   ├── __init__.py, base_config.py    # method registry, QuantizationConfig
│   ├── fp8.py, auto_gptq.py, auto_awq.py, awq_triton.py, mxfp4.py, modelopt.py
│   ├── moe_wna16.py, w4afp8.py, humming.py, torchao.py, fbgemm_fp8.py, experts_int8.py
│   ├── kv_cache.py, input_quant_fp8.py, input_hadamard.py, dequant_linear.py
│   ├── compressed_tensors/            # llm-compressor format, schemes/, moe/, transform/
│   ├── quark/, inc/, online/, turboquant/
│   └── utils/                         # fp8, marlin, machete, nvfp4, mxfp4 helpers
├── fusion/                            # fused activation + quant producers
├── hpc/                               # HPC fused kernels (gated MLA, RoPE+norm, iHC)
└── minimax_rms_norm/                  # TP-aware QK RMSNorm for MiniMax
```

### vllm/models/ (new hardware-isolated layout)

```text
vllm/models/                           [1409 py, 581,444 lines]  → §07
├── common/ops/                        # shared fused ops (qk RMSNorm, all-reduce RMSNorm, GEMM+RS/AR)
└── 24 model folders. Most split code into vendor folders (nvidia/, amd/, some xpu/ or cpu/)
    plus common/; __init__.py picks the vendor code at import. A few are flat (flint/, nemotron_h/).
    Examples:
    kimi_k3/ (209 py), deepseek_v41/ (184), minimax_m3/ (159), muse_spark/ (99),
    deepseek_v4/ (82), qwen4_exp/ (79), mistral/ (72), glm5next/ (58), qwen3_5/ (25),
    deepseek_v32/ (14), nemotron_h/ (4)
```

### Distributed

```text
vllm/distributed/                      [264 py, 122,229 lines]  → §10
├── parallel_state.py                  # GroupCoordinator, TP/PP/DP/EP groups, init  [2918]
├── communication_op.py                # tensor_model_parallel_all_reduce() etc.
├── utils.py                           # get_pp_indices(), StatelessProcessGroup
├── stateless_coordinator.py           # group without global torch group (elastic EP)
├── kv_events.py                       # BlockStored/BlockRemoved events, ZMQ publisher
├── localization.py, nixl_utils.py, mooncake_store.py
├── device_communicators/              [24 py]
│   ├── base_device_communicator.py    # DeviceCommunicatorBase, All2AllManagerBase
│   ├── cuda_communicator.py           # pick all-reduce and all2all backends
│   ├── pynccl.py, pynccl_wrapper.py, pynccl_allocator.py  # NCCL via ctypes
│   ├── custom_all_reduce.py           # one-node IPC all-reduce
│   ├── symm_mem.py, all_reduce_utils.py, quick_all_reduce.py, aiter_custom_all_reduce.py
│   ├── flashinfer_all_reduce.py, flashinfer_pcie_ipc_all_reduce.py
│   ├── all2all.py, mooncake_ep.py     # MoE dispatch/combine managers
│   ├── shm_broadcast.py               # MessageQueue (executor control plane)  → §05
│   ├── shm_object_storage.py, shm_tensor_arena.py
│   ├── cpu_communicator.py, shm_cpu_all_reduce.py, xpu_communicator.py
│   └── nvlink_fabric.py, mnnvl_compat.py, cuda_wrapper.py
├── kv_transfer/                       [113 py, 63,511]  # disaggregated prefill / offload
│   ├── kv_transfer_state.py           # global worker-side connector
│   ├── kv_checksum/                   # optional checksums for moved blocks
│   └── kv_connector/
│       ├── factory.py                 # name → connector class
│       ├── utils.py                   # KVOutputAggregator
│       └── v1/
│           ├── base.py                # KVConnectorBase_V1 (scheduler + worker hooks)
│           ├── nixl/                  # NIXL pull and push connectors
│           ├── mooncake/, mooncake_store/, moriio/, hf3fs/, umbp/, hisparse/
│           ├── lmcache_connector.py, lmcache_mp_connector.py, lmcache_integration/
│           ├── offloading_connector.py, offloading/, simple_cpu_offload_connector.py
│           ├── multi_connector.py, flexkv_connector.py
│           └── example_connector.py, decode_bench_connector.py, prefill_bench_connector.py
├── ec_transfer/                       # encoder-cache connectors (CPU, tiering, Mooncake)
├── eplb/                              # expert load balancer: state, policy/, rebalance
├── elastic_ep/                        # scale DP/EP while serving
├── pp_transport/                      # PP send/recv: NCCL, copy engine, ROCm SDMA
├── weight_transfer/                   # trainer → worker weight sync engines (nccl, ipc, nixl, ...)
├── aux_output_connector/              # auxiliary per-request outputs (routed experts)
└── engram_pool/                       # row-sharded tables over NVLink / RDMA
```

### Compilation, platforms, IR

```text
vllm/
├── compilation/                       [47 py, 16,637]  → §11
│   ├── decorators.py                  # @support_torch_compile, AOT load/save
│   ├── wrapper.py                     # torch.compile with guards dropped
│   ├── backends.py                    # VllmBackend, split_graph, CompilerManager
│   ├── piecewise_backend.py           # one compiled callable per compile range
│   ├── compiler_interface.py          # Inductor / eager adaptors
│   ├── cuda_graph.py                  # CUDAGraphWrapper: capture and replay
│   ├── breakable_cudagraph.py         # one graph with eager holes for attention
│   ├── cudagraph_pool.py, base_static_graph.py, partition_rules.py
│   ├── caching.py, codegen.py         # compile cache, generated runner code
│   ├── counter.py, monitor.py, depyf_compat.py
│   └── passes/
│       ├── pass_manager.py            # PostGradPassManager
│       ├── inductor_pass.py, vllm_inductor_pass.py, fx_utils.py
│       ├── fusion/                    # rms+quant, act+quant, attn+quant, allreduce+rms,
│       │                              #   rope+kvcache, qk-norm+rope, MLA fusions, ...
│       ├── ir/                        # IR lowering, functionalization, clone elimination
│       └── utility/                   # noop elimination, fix functionalization, cleanup
├── ir/                                # op.py (IrOp, register_op), ops/ (layernorm, activation, rope)
├── kernels/                           # IR implementations  → §08, §11
│   ├── vllm_c.py, aiter_ops.py, oink_ops.py
│   ├── triton/                        # activation, qkv padded FP8 quant, ...
│   └── helion/                        # Helion kernels, config manager, ops/
├── platforms/                         → §11
│   ├── __init__.py                    # detect platform, lazy current_platform
│   ├── interface.py                   # Platform base class
│   ├── cuda.py, rocm.py, xpu.py, cpu.py, zen_cpu.py, tpu.py, rocm_device_memory.py
├── plugins/                           → §11, §12
│   ├── __init__.py                    # load_plugins_by_group()
│   ├── io_processors/, endpoint_plugins/, lora_resolvers/
├── triton_utils/, cute_utils/, tilelang_utils/  # kernel DSL helpers  → §11
└── vllm_flash_attn/flash_attn_interface.py  # FA2/FA3/FA4 Python front  → §06
```

### Multimodal, LoRA, model configs

```text
vllm/
├── multimodal/                        [40 py, 15,691]  → §13
│   ├── __init__.py                    # MULTIMODAL_REGISTRY
│   ├── registry.py                    # register and create processors
│   ├── processing/                    # BaseMultiModalProcessor, context, dummy inputs
│   ├── inputs.py, parse.py, hasher.py # feature specs, data items, MM hashing
│   ├── cache/                         # processor cache: lru, shm, factories
│   ├── media/                         # MediaConnector, image/audio/video IO
│   ├── image.py, audio.py, video.py, video_decoders/, video_prune/
│   ├── encoder_budget.py              # encoder compute and cache budget
│   └── tensor_transport.py, s3_transport.py, azure_transport.py, gpu_ipc_memory.py, utils.py
├── lora/                              [46 py, 16,036]  → §13
│   ├── request.py, resolver.py, peft_helper.py
│   ├── lora_weights.py, lora_model.py # one adapter's A/B weights
│   ├── model_manager.py, worker_manager.py  # register, activate, LRU evict
│   ├── utils.py, dp_manager.py
│   ├── layers/                        # LoRA wrappers: linear, embedding, lm_head, MoE
│   ├── punica_wrapper/                # batched multi-LoRA apply (GPU, CPU, XPU)
│   └── ops/                           # triton_ops/ (shrink, expand), torch_ops/, xpu_ops/
├── assets/                            # ImageAsset, AudioAsset, VideoAsset  → §13
└── transformers_utils/                [102 py, 24,709]  → §07
    ├── config.py                      # get_config(), config parsers, registry
    ├── configs/                       # 50 vLLM config classes for non-HF models
    ├── processors/                    # 37 custom HF-style processors
    ├── processor.py, dynamic_module.py, model_arch_config_convertor.py
    └── repo_utils.py, s3_utils.py, runai_utils.py, utils.py, chat_templates/
```

### Support and operations

```text
vllm/
├── utils/                             [47 py]  # hashing, mem, network, torch, NUMA, NCCL  → §12
├── logging_utils/                     # formatters, uvicorn log, dump_input  → §12
├── tracing/                           # OpenTelemetry, startup_timing.py  → §12
├── profiler/                          # wrapper.py, layerwise_profile.py  → §12
├── usage/usage_lib.py                 # anonymous usage stats  → §12
├── snapshot/                          # CRIU + cuda-checkpoint snapshots  → §12
├── preload/                           # weight cache daemon, model share  → §12
├── device_allocator/                  # CuMemAllocator, sleep-mode backends, XPU pool
├── ray/                               # lazy Ray checks, env vars to copy
├── third_party/                       # flash_linear_attention/ ops (MIT), pynvml.py
└── benchmarks/                        # vllm bench: latency, serve, throughput, startup, sweep/
```

## csrc/ (C++ and CUDA)

```text
csrc/                                  [428 files, ~187k lines]  → §08, §11
├── torch_bindings.cpp                 # registers _C and _C_cache_ops op schemas
├── ops.h                              # C++ declarations of all ops
├── core/                              # registration.h, scalar_type.hpp, cuda_compat.h, vec_dtypes/
├── dispatch_utils.h, cuda_utils.h, type_convert.cuh, cub_helpers.h  # shared helpers
├── attention/                         → §06
│   ├── merge_attn_states.cu           # merge partial attention with LSE
│   ├── mla/                           # CUTLASS SM100 MLA decode kernel
│   ├── dsa/                           # top-k and fused MQA-logits for DeepSeek sparse attention
│   ├── dcp_utils/                     # decode context parallel gather / LSE reduce
│   └── octave_*.cu, octave_rdna4/     # AMD Octave quantized-KV attention
├── cache_kernels.cu                   # reshape_and_cache, concat_and_cache_mla  → §04, §06
├── cache_kernels_fused.cu, nvfp4_kv_cache_kernels.cu, nvfp4_ds_mla_cache_kernels.cu
├── activation_kernels.cu, layernorm_kernels.cu, layernorm_quant_kernels.cu, pos_encoding_kernels.cu
├── sampler.cu, vocab_parallel_embedding_kernels.cu, ngram_embedding_kernels.cu
├── quantization/                      → §08
│   ├── w8a8/                          # cutlass/ (scaled GEMM, c3x/, moe/), fp8/, int8/
│   ├── marlin/                        # Marlin mixed-input GEMM + repack
│   ├── machete/                       # Hopper mixed-input GEMM
│   ├── cutlass_w4a8/                  # INT4 weight, FP8 activation GEMM
│   ├── fp4/                           # NVFP4 / MXFP4 quant and GEMM, MoE
│   ├── awq/, gptq/, hadamard/, fused_kernels/
│   └── activation_kernels.cu, utils.cuh, vectorization*.cuh
├── cutlass_extensions/                # epilogues, custom types, collective builder  → §08
├── moe/                               → §08
│   ├── torch_bindings.cpp             # _moe_C ops
│   ├── topk_softmax_kernels.cu, grouped_topk_kernels.cu, topk_softplus_sqrt*.cu
│   ├── moe_align_sum_kernels.cu, moe_permute_unpermute_op.cu, permute_unpermute_kernels/
│   ├── moe_wna16.cu, marlin_moe_wna16/, lut_b_moe_sm107.cu
├── custom_all_reduce.cu, custom_all_reduce.cuh  # one-node IPC all-reduce  → §10
├── custom_all_gather_reduce_scatter*.{cu,cuh,cpp}, custom_collective_common.cuh, mnnvl_lamport.cuh
├── cumem_allocator.cpp                # CUDA virtual memory pool (sleep mode)
├── fs_io.cpp, spinloop.cpp, cuda_view.cu, cuda_utils_kernels.cu
├── rocm/                              # AMD: attention_kernels.cuh (paged attention), skinny GEMMs,
│                                      #   RDNA attention and quant GEMM/MoE, quickreduce/
├── cpu/                               # CPU: cpu_attn*.hpp, cpu_fused_moe.cpp, sgl-kernels/,
│                                      #   micro_gemm/, neon/, sve/, torch_bindings.cpp
├── model-specific fused kernels:      # fused_*_qknorm_rope_kv_insert*.cu, dsv3_fused_a_gemm.cu,
│                                      #   fp32_router_gemm*.cu, hisparse_kernels.cu, hy_v4_ihc_kernels.cu
└── per-model folders:                 # kimi_k3/, qwen4_exp/, inkling2/, ergo/, beam/, gdn/, mamba/
```

<figure class="dg">
<svg viewBox="0 0 480 466" role="img" aria-label="Build and run path of native kernels. setup.py picks VLLM_TARGET_DEVICE and runs CMake. CMakeLists.txt builds the extension targets. csrc/torch_bindings.cpp registers _C and _C_cache_ops, and csrc/moe/torch_bindings.cpp registers _moe_C. At run time these appear as torch.ops, which vllm/_custom_ops.py wraps for Python callers."><title>Build and run path of native kernels. setup.py picks VLLM_TARGET_DEVICE and runs CMake. CMakeLists.txt builds the extension targets. csrc/torch_bindings.cpp registers _C and _C_cache_ops, and csrc/moe/torch_bindings.cpp registers _moe_C. At run time these appear as torch.ops, which vllm/_custom_ops.py wraps for Python callers.</title><desc>The kernels are compiled once at build time; at run time Python reaches them through torch.ops and the wrappers in _custom_ops.py.</desc>
<defs><marker id="vl14c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl14d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">From csrc/ to a Python call</text>
<rect class="bx" x="90" y="40" width="300" height="44" rx="6"/><text class="mono s" x="240" y="58" text-anchor="middle">setup.py</text><text class="s m" x="240" y="76" text-anchor="middle">picks VLLM_TARGET_DEVICE, runs CMake</text>
<path class="ln" d="M240,84 V104" marker-end="url(#vl14c)"/>
<rect class="bx" x="90" y="106" width="300" height="44" rx="6"/><text class="mono s" x="240" y="124" text-anchor="middle">CMakeLists.txt</text><text class="s m" x="240" y="142" text-anchor="middle">arch lists, extension targets</text>
<path class="ln" d="M200,150 L130,174" marker-end="url(#vl14c)"/>
<path class="ln" d="M280,150 L350,174" marker-end="url(#vl14c)"/>
<rect class="bx" x="20" y="176" width="210" height="48" rx="6"/><text class="mono s" x="125" y="195" text-anchor="middle">torch_bindings.cpp</text><text class="mono s ac" x="125" y="214" text-anchor="middle">_C, _C_cache_ops</text>
<rect class="bx" x="250" y="176" width="210" height="48" rx="6"/><text class="mono s" x="355" y="195" text-anchor="middle">moe/torch_bindings.cpp</text><text class="mono s ac" x="355" y="214" text-anchor="middle">_moe_C</text>
<text class="s m" x="20" y="250">build time</text>
<path class="gr dash" d="M20,258 H460"/>
<text class="s m" x="20" y="276">run time</text>
<path class="la" d="M125,224 L210,288" marker-end="url(#vl14d)"/>
<path class="la" d="M355,224 L270,288" marker-end="url(#vl14d)"/>
<rect class="bxa" x="90" y="290" width="300" height="34" rx="6"/><text class="mono s" x="240" y="312" text-anchor="middle">torch.ops._C.*, torch.ops._moe_C.*</text>
<path class="la" d="M240,324 V344" marker-end="url(#vl14d)"/>
<rect class="bxa" x="90" y="346" width="300" height="44" rx="6"/><text class="mono s" x="240" y="364" text-anchor="middle">vllm/_custom_ops.py</text><text class="s m" x="240" y="382" text-anchor="middle">Python wrappers over the ops</text>
<path class="la" d="M240,390 V410" marker-end="url(#vl14d)"/>
<rect class="bxo" x="90" y="412" width="300" height="34" rx="6"/><text class="s" x="240" y="434" text-anchor="middle">callers in model_executor/</text>
</svg>
<figcaption>The kernels are compiled once at build time; at run time Python reaches them through torch.ops and the wrappers in _custom_ops.py.</figcaption>
</figure>

## Where to start reading

Read these files in this order. Each one opens a door to the next.

1. `vllm/entrypoints/llm.py` — the `LLM` class. The simplest way in: prompt in, text out. → §01
2. `vllm/entrypoints/launchers/api_server/entry.py` — how `vllm serve` builds the HTTP server and engine client. → §01
3. `vllm/v1/engine/async_llm.py` — `AsyncLLM.generate()`: the server side of one request. → §02
4. `vllm/v1/engine/core.py` — `EngineCore.step()`: the busy loop of schedule, execute, update. → §02
5. `vllm/v1/core/sched/scheduler.py` — `Scheduler.schedule()`: which requests run and how many tokens. → §03
6. `vllm/v1/core/kv_cache_manager.py` and `block_pool.py` — paged KV blocks and prefix caching. → §04
7. `vllm/v1/executor/multiproc_executor.py` — how one step reaches many GPU worker processes. → §05
8. `vllm/v1/worker/gpu/model_runner.py` — `GPUModelRunner.execute_model()`: build inputs, run model, sample. → §05
9. `vllm/model_executor/models/qwen3.py` (with `llama.py`) — a full decoder model built from vLLM layers. → §07
10. `vllm/model_executor/layers/attention/attention.py` and `vllm/v1/attention/backends/flash_attn.py` — attention layer and one backend. → §06
11. `vllm/v1/worker/gpu/sample/sampler.py` — logits to next token. → §09
12. `vllm/config/vllm.py` and `vllm/engine/arg_utils.py` — how CLI flags become the one `VllmConfig`. → §12
13. `vllm/compilation/backends.py` and `vllm/compilation/cuda_graph.py` — why the model runs fast after warmup. → §11
14. `vllm/distributed/parallel_state.py` — tensor and pipeline parallel groups. → §10

<figure class="dg">
<svg viewBox="0 0 520 478" role="img" aria-label="Reading order as the request path. 1 the LLM class goes through LLMEngine and 2 vllm serve goes through 3 AsyncLLM.generate, both into 4 EngineCore.step, then 5 Scheduler, 6 KV cache manager and block pool, 7 MultiprocExecutor, 8 GPUModelRunner.execute_model, 9 qwen3 and llama model files, 10 attention, 11 Sampler. Side files: 12 VllmConfig (section 12) at the start, 14 TP and PP groups (section 10) beside the executor, 13 CUDA graphs (section 11) beside the model runner."><title>Reading order as the request path. 1 the LLM class goes through LLMEngine and 2 vllm serve goes through 3 AsyncLLM.generate, both into 4 EngineCore.step, then 5 Scheduler, 6 KV cache manager and block pool, 7 MultiprocExecutor, 8 GPUModelRunner.execute_model, 9 qwen3 and llama model files, 10 attention, 11 Sampler. Side files: 12 VllmConfig (section 12) at the start, 14 TP and PP groups (section 10) beside the executor, 13 CUDA graphs (section 11) beside the model runner.</title><desc>Numbers are the reading steps; the main column is the path one request takes, and the side boxes are files that shape every step.</desc>
<defs><marker id="vl14e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="vl14f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Reading order follows the request path</text>
<rect class="bx" x="20" y="36" width="130" height="28" rx="5"/><circle class="fm" cx="36" cy="50" r="10"/><text class="s" x="36" y="54" text-anchor="middle">1</text><text class="s" x="52" y="54">LLM class</text>
<rect class="bx" x="160" y="36" width="170" height="28" rx="5"/><circle class="fm" cx="176" cy="50" r="10"/><text class="s" x="176" y="54" text-anchor="middle">2</text><text class="s" x="192" y="54">vllm serve</text>
<rect class="bx dash" x="20" y="80" width="130" height="28" rx="5"/><text class="mono s m" x="85" y="98" text-anchor="middle">LLMEngine</text>
<rect class="bx" x="160" y="80" width="170" height="28" rx="5"/><circle class="fm" cx="176" cy="94" r="10"/><text class="s" x="176" y="98" text-anchor="middle">3</text><text class="mono s" x="190" y="98">AsyncLLM.generate</text>
<path class="ln" d="M85,64 V78" marker-end="url(#vl14f)"/><path class="la" d="M245,64 V78" marker-end="url(#vl14e)"/><path class="ln" d="M85,108 V122" marker-end="url(#vl14f)"/><path class="la" d="M245,108 V122" marker-end="url(#vl14e)"/>
<rect class="bxa" x="20" y="124" width="310" height="28" rx="5"/><circle class="fm" cx="36" cy="138" r="10"/><text class="s" x="36" y="142" text-anchor="middle">4</text><text class="mono s" x="52" y="142">EngineCore.step()</text><text class="s ac" x="322" y="142" text-anchor="end">§02</text>
<path class="la" d="M175,152 V166" marker-end="url(#vl14e)"/>
<rect class="bxa" x="20" y="168" width="310" height="28" rx="5"/><circle class="fm" cx="36" cy="182" r="10"/><text class="s" x="36" y="186" text-anchor="middle">5</text><text class="mono s" x="52" y="186">Scheduler.schedule()</text><text class="s ac" x="322" y="186" text-anchor="end">§03</text>
<path class="la" d="M175,196 V210" marker-end="url(#vl14e)"/>
<rect class="bxa" x="20" y="212" width="310" height="28" rx="5"/><circle class="fm" cx="36" cy="226" r="10"/><text class="s" x="36" y="230" text-anchor="middle">6</text><text class="mono s" x="52" y="230">KVCacheManager, BlockPool</text><text class="s ac" x="322" y="230" text-anchor="end">§04</text>
<path class="la" d="M175,240 V254" marker-end="url(#vl14e)"/>
<rect class="bxa" x="20" y="256" width="310" height="28" rx="5"/><circle class="fm" cx="36" cy="270" r="10"/><text class="s" x="36" y="274" text-anchor="middle">7</text><text class="mono s" x="52" y="274">MultiprocExecutor</text><text class="s ac" x="322" y="274" text-anchor="end">§05</text>
<path class="la" d="M175,284 V298" marker-end="url(#vl14e)"/>
<rect class="bxa" x="20" y="300" width="310" height="28" rx="5"/><circle class="fm" cx="36" cy="314" r="10"/><text class="s" x="36" y="318" text-anchor="middle">8</text><text class="mono s" x="52" y="318">GPUModelRunner.execute_model()</text><text class="s ac" x="322" y="318" text-anchor="end">§05</text>
<path class="la" d="M175,328 V342" marker-end="url(#vl14e)"/>
<rect class="bxa" x="20" y="344" width="310" height="28" rx="5"/><circle class="fm" cx="36" cy="358" r="10"/><text class="s" x="36" y="362" text-anchor="middle">9</text><text class="mono s" x="52" y="362">qwen3.py, llama.py</text><text class="s ac" x="322" y="362" text-anchor="end">§07</text>
<path class="la" d="M175,372 V386" marker-end="url(#vl14e)"/>
<rect class="bxa" x="20" y="388" width="310" height="28" rx="5"/><circle class="fm" cx="36" cy="402" r="10"/><text class="s" x="36" y="406" text-anchor="middle">10</text><text class="mono s" x="52" y="406">Attention, flash_attn.py</text><text class="s ac" x="322" y="406" text-anchor="end">§06</text>
<path class="la" d="M175,416 V430" marker-end="url(#vl14e)"/>
<rect class="bxa" x="20" y="432" width="310" height="28" rx="5"/><circle class="fm" cx="36" cy="446" r="10"/><text class="s" x="36" y="450" text-anchor="middle">11</text><text class="mono s" x="52" y="450">Sampler</text><text class="s ac" x="322" y="450" text-anchor="end">§09</text>
<path class="ln dash" d="M332,50 H344"/><rect class="bx" x="344" y="36" width="160" height="28" rx="5"/><circle class="fm" cx="360" cy="50" r="10"/><text class="s" x="360" y="54" text-anchor="middle">12</text><text class="mono s" x="374" y="54">VllmConfig</text><text class="s ac" x="496" y="54" text-anchor="end">§12</text>
<path class="ln dash" d="M332,270 H344"/><rect class="bx" x="344" y="256" width="160" height="28" rx="5"/><circle class="fm" cx="360" cy="270" r="10"/><text class="s" x="360" y="274" text-anchor="middle">14</text><text class="mono s" x="374" y="274">TP/PP groups</text><text class="s ac" x="496" y="274" text-anchor="end">§10</text>
<path class="ln dash" d="M332,314 H344"/><rect class="bx" x="344" y="300" width="160" height="28" rx="5"/><circle class="fm" cx="360" cy="314" r="10"/><text class="s" x="360" y="318" text-anchor="middle">13</text><text class="mono s" x="374" y="318">CUDA graphs</text><text class="s ac" x="496" y="318" text-anchor="end">§11</text>
</svg>
<figcaption>Numbers are the reading steps; the main column is the path one request takes, and the side boxes are files that shape every step.</figcaption>
</figure>
