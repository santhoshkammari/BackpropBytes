# 12. Configuration, plugins and observability

> Scope: `vllm/config/`, `vllm/engine/arg_utils.py`, `vllm/envs.py`, `vllm/plugins/`, `vllm/usage/`, `vllm/logger.py`, `vllm/logging_utils/`, `vllm/v1/metrics/`, `vllm/tracing/`, `vllm/profiler/`, `vllm/v1/fault_tolerance/`, `vllm/snapshot/`, `vllm/preload/`, `vllm/connections.py`, `vllm/collect_env.py`, `vllm/version.py`, `vllm/exceptions.py`, `vllm/utils/`. Source: vLLM commit ee7be14.

## In one picture

```mermaid
flowchart LR
    accTitle: In one picture
    accDescr: Flowchart: vllm serve flags; FlexibleArgumentParser.parse_args(); --config file.yaml; AsyncEngineArgs.from_cli_args(); VLLM_* env vars; vllm/envs.py lazy getters; ...
    CLI["vllm serve flags"] --> FAP["FlexibleArgumentParser.parse_args()"]
    YAML["--config file.yaml"] --> FAP
    FAP --> EA["AsyncEngineArgs.from_cli_args()"]
    ENV["VLLM_* env vars"] --> ENVS["vllm/envs.py lazy getters"]
    EA --> CEC["EngineArgs.create_engine_config()"]
    PLUG["entry point plugins"] --> LGP["load_general_plugins()"]
    LGP --> CEC
    CEC --> VC["VllmConfig and __post_init__ checks"]
    ENVS --> VC
    VC --> CORE["EngineCoreProc"]
    VC --> WORK["Worker processes"]
    CORE --> SS["SchedulerStats"]
    WORK --> PROF["WorkerProfiler"]
    SS --> FE["OutputProcessor and IterationStats"]
    FE --> SLM["StatLoggerManager"]
    SLM --> LOG["LoggingStatLogger log lines"]
    SLM --> PROM["PrometheusStatLogger /metrics"]
    FE --> OTEL["OpenTelemetry spans"]
```

Every vLLM process runs on one big config object, `VllmConfig`.
The CLI and the Python API fill `EngineArgs`. `EngineArgs.create_engine_config()` turns it into a `VllmConfig`.
`VllmConfig.__post_init__()` cross-checks all sub-configs and fills "runtime defaults".
Environment variables (`VLLM_*`) are a second, separate knob channel, read lazily through `vllm/envs.py`.
On the other side, the engine reports stats. The frontend turns them into log lines, Prometheus metrics and OpenTelemetry traces.

## What this part does

This part is the "control panel" and the "dashboard" of vLLM.

**Configuration** answers: "How must this engine run?"
- Input: CLI flags, a YAML config file, Python keyword arguments, environment variables, and the Hugging Face model config.
- Output: one validated, frozen-in-spirit `VllmConfig` object. Every process (API server, engine core, each GPU worker) gets a copy.

**Plugins** answer: "How can outside code change vLLM without a fork?"
- Input: Python packages that declare entry points (the standard `importlib.metadata` mechanism).
- Output: registered models, platforms, stat loggers, IO processors and HTTP routes.

**Observability** answers: "What is the engine doing, and how fast?"
- Input: timestamps and counters from the scheduler, the KV cache manager, the speculative decoder and the frontend.
- Output: periodic log lines, Prometheus metrics at `/metrics`, OpenTelemetry spans, profiler traces, usage stats.

**Support code** (fault tolerance, snapshots, preload daemons, HTTP connections, error classes, `utils/`) keeps the engine alive, fast to restart, and easy to debug.

## File map

### Config package (`vllm/config/`)

| Path | What it does in one line |
|---|---|
| `config/__init__.py` | Re-exports every config class, `set_current_vllm_config`, `get_current_vllm_config`. |
| `config/utils.py` | `@config` decorator (pydantic dataclass, `extra="forbid"`), `RuntimeDefault()`, `get_field`, `replace`, `get_attr_docs`, `hash_config`, `update_config`. |
| `config/vllm.py` | `VllmConfig`: the root object, `__post_init__` cross-checks, optimization levels `O0`–`O3`, CUDA graph sizes, current-config context manager. |
| `config/model.py` | `ModelConfig`: model path, dtype, `max_model_len`, HF config, tokenizer, runner/convert type, quantization name. |
| `config/model_arch.py` | `ModelArchitectureConfig`: normalized architecture facts (architectures, model type, hidden size) that the runtime needs. |
| `config/cache.py` | `CacheConfig`: KV block size, GPU memory fraction, KV cache dtype, prefix caching, Mamba cache dtypes; `metrics_info()` for Prometheus. |
| `config/parallel.py` | `ParallelConfig` (TP, PP, DP, EP, DCP, executor backend, worker class, fault tolerance flag) and `EPLBConfig`. |
| `config/scheduler.py` | `SchedulerConfig`: `max_num_seqs`, `max_num_batched_tokens`, chunked prefill, async scheduling, policy. |
| `config/device.py` | `DeviceConfig`: device type (`auto`, `cuda`, `cpu`, `tpu`, `xpu`). |
| `config/load.py` | `LoadConfig`: weight `load_format`, download dir, safetensors prefetch settings. |
| `config/offload.py` | `OffloadConfig` with `UVAOffloadConfig` and `PrefetchOffloadConfig` for weight offload to CPU. |
| `config/attention.py` | `AttentionConfig` (backend choice and options) and `HiSparseConfig`. |
| `config/compilation.py` | `CompilationConfig`, `CompilationMode`, `CUDAGraphMode`, `PassConfig`, dynamic shapes options. |
| `config/kernel.py` | `KernelConfig` (kernel backends, JIT warmup, FlashInfer autotune), `IrOpPriorityConfig`, `AmdKernelsConfig`. |
| `config/quantization.py` | `QuantizationConfigArgs`, `QuantSpec`, `resolve_quantization_config()` for online quantization arguments. |
| `config/lora.py` | `LoRAConfig`: max LoRAs, max rank, verification against other configs. |
| `config/speculative.py` | `SpeculativeConfig`: method, number of speculative tokens, draft model and draft parallel configs. |
| `config/structured_outputs.py` | `StructuredOutputsConfig`: backend (`auto`, `xgrammar`, `guidance`, `outlines`). |
| `config/reasoning.py` | `ReasoningConfig`: settings for reasoning models. |
| `config/multimodal.py` | `MultiModalConfig` and dummy-input option classes for profiling. |
| `config/mm_tensor_refs.py` | `MMTensorRefsConfig`: settings for tensor references in the generate API. |
| `config/pooler.py` | `PoolerConfig`: pooling behaviour for embedding/classification models. |
| `config/mamba.py` | `MambaConfig` and `MambaBackendEnum`. |
| `config/engram.py` | `EngramConfig`: Engram embedding storage and sharding. |
| `config/diffusion.py` | `DiffusionConfig` for discrete diffusion language models. |
| `config/speech_to_text.py` | `SpeechToTextConfig` and `SpeechToTextParams` for ASR models. |
| `config/kv_transfer.py` | `KVTransferConfig`: KV connector for disaggregated prefill/decode and offload. |
| `config/kv_events.py` | `PublisherConfig` and `KVEventsConfig`: publish KV cache events. |
| `config/ec_transfer.py` | `ECTransferConfig`: encoder cache (EC) transfer between instances. |
| `config/ec_events.py` | `ECEventsConfig`: publish encoder cache events. |
| `config/ec_manager_config.py` | `EncoderCacheManagerConfig`: custom encoder cache manager class name. |
| `config/aux_output.py` | `AuxOutputConfig`: auxiliary outputs (for example routed experts). |
| `config/observability.py` | `ObservabilityConfig`: hidden metrics, OTLP endpoint, KV cache metrics, histogram buckets, MFU metrics. |
| `config/logging.py` | `LoggingConfig`: log level, `text` or `json` formatter, logging config file. |
| `config/profiler.py` | `ProfilerConfig`: `torch`, `cuda` or `proton` profiler and their options. |
| `config/fault_tolerance.py` | `FaultToleranceConfig` plus `warn_ft_config_conflicts()`. |
| `config/watchdog_config.py` | `WatchdogConfig`: stack-dump watchdog timeout, interval, dump dir. |
| `config/watermarking.py` | `WatermarkConfig`: text watermark generation. |
| `config/weight_transfer.py` | `WeightTransferConfig`: weight transfer during RL training. |
| `config/model_share.py` | `ModelShareConfig`: copy weights from live peer engines. |

### Engine arguments, environment and plugins

| Path | What it does in one line |
|---|---|
| `engine/arg_utils.py` | `EngineArgs`, `AsyncEngineArgs`, `add_cli_args()`, `get_kwargs()` (dataclass field → argparse kwargs), `create_engine_config()`. |
| `utils/argparse_utils.py` | `FlexibleArgumentParser`: `--config` YAML, `-O3`, dotted flags like `-cc.mode=none`, `_`/`-` normalizing, human-readable ints. |
| `envs.py` | About 300 env vars in `environment_variables` dict of lambdas; lazy module `__getattr__`; `enable_envs_cache()`; `compile_factors()`. |
| `env_override.py` | Runs on `import vllm`; sets process env defaults (for example `PYTORCH_NVML_BASED_CUDA_CHECK=1`, `TORCHINDUCTOR_COMPILE_THREADS=1`). |
| `plugins/__init__.py` | Plugin group names, `load_plugins_by_group()`, `load_general_plugins()`, `load_endpoint_plugins()`. |
| `plugins/io_processors/` | `IOProcessor` interface and `get_io_processor()` for pooling-model pre/post-processing plugins. |
| `plugins/endpoint_plugins/` | `EndpointPlugin` protocol, attach routes to FastAPI, start/stop lifecycle. |
| `plugins/lora_resolvers/` | Built-in general plugins: filesystem and HF Hub LoRA resolvers. |

### Observability

| Path | What it does in one line |
|---|---|
| `logger.py` | `init_logger()`, `_VllmLogger` once-methods, `configure_logging()`, default format, call tracing. |
| `logging_utils/formatter.py` | `NewLineFormatter`, `ColoredFormatter`. |
| `logging_utils/uvicorn_logging.py` | `UvicornAccessLogFilter`, `create_uvicorn_log_config()`. |
| `logging_utils/dump_input.py` | `dump_engine_exception()`: print config and scheduler state when the engine crashes. |
| `logging_utils/lazy.py`, `log_time.py`, `torch_tensor.py` | `lazy` (format only when logged), `logtime` decorator, tensor-to-string without data. |
| `v1/metrics/stats.py` | `SchedulerStats`, `IterationStats`, `RequestStateStats`, `FinishedRequestStats`, `PrefixCacheStats`, `CachingMetrics`. |
| `v1/metrics/loggers.py` | `StatLoggerBase`, `LoggingStatLogger`, `PrometheusStatLogger`, `StatLoggerManager`. |
| `v1/metrics/prometheus.py` | Multiprocess Prometheus directory setup, registry choice, unregister and shutdown. |
| `v1/metrics/buckets.py` | Default histogram bucket families (request latency, TTFT, ITL, iteration tokens, and more). |
| `v1/metrics/perf.py` | Analytic FLOPs and memory traffic estimates (MFU metrics), `PerfStats`. |
| `v1/metrics/ray_wrappers.py` | Ray-compatible Prometheus metric wrappers for Ray Serve. |
| `v1/metrics/reader.py` | `get_metrics_snapshot()`: read metrics in-process (for `LLM.get_metrics()`-style use). |
| `v1/metrics/iteration_workload.py` | `ScheduledWorkload`, `QueuedWorkload` snapshots for per-iteration details. |
| `v1/metrics/cache_hit_source.py` | `CacheHitSource` enum (where a prefix-cache hit came from). |
| `v1/metrics/utils.py` | `create_metric_per_engine()` helper. |
| `v1/spec_decode/metrics.py` | `SpecDecodingStats`, `SpecDecodingLogging`, `SpecDecodingProm` (acceptance metrics). |
| `tracing/__init__.py`, `tracing/otel.py`, `tracing/utils.py` | OpenTelemetry tracer init, `instrument` decorator, `SpanAttributes`. |
| `tracing/startup_timing.py` | Records startup phases and Triton compile events to a JSON file. |
| `profiler/wrapper.py` | `WorkerProfiler` base, `TorchProfilerWrapper`, `ProtonProfilerWrapper`, `CudaProfilerWrapper`, factories. |
| `profiler/layerwise_profile.py`, `profiler/utils.py` | Per-module CUDA time tables from a torch profile. |
| `usage/usage_lib.py` | Anonymous usage stats: `UsageContext`, `UsageMessage`, `is_usage_stats_enabled()`. |
| `collect_env.py` | `vllm collect-env`: print system, GPU, library and `VLLM_*` env info for bug reports. |
| `version.py` | `__version__`, `_prev_minor_version_was()` used by hidden-metrics logic. |

### Robustness and support

| Path | What it does in one line |
|---|---|
| `v1/fault_tolerance/engine_core_sentinel.py` | `EngineCoreSentinel` and `fault_tolerant_wrapper`: catch busy-loop faults, pause, recover. |
| `v1/fault_tolerance/utils.py` | `FaultToleranceRequest`/`Result`, `ALLOWED_FT_INSTRUCTIONS = {pause, retry, scale_down}`. |
| `snapshot/` | `vllm snapshot` create/restore of a whole engine process tree with CRIU and `cuda-checkpoint`. |
| `preload/` | `vllm preload` weight cache daemons: keep sharded weights in GPU memory for fast restarts. |
| `connections.py` | `HTTPConnection` and `global_http_connection`: size-limited, retrying HTTP fetches (media, files). |
| `exceptions.py` | `VLLMError` tree: client (4xx), server (5xx), and `GracefulHTTPError` with explicit status. |
| `utils/` | Shared helpers (see the utils map below). |

## How it works, step by step

### 1. The `@config` decorator and `RuntimeDefault`

Every config class uses the `@config` decorator from `vllm/config/utils.py`.
`config()` wraps the class with `pydantic.dataclasses.dataclass`. It merges `ConfigDict(extra="forbid")`.
"Extra forbid" means a typo in a field name raises an error. It does not get ignored.
Pydantic also validates types and range constraints, for example `Field(default=0, ge=0)`.

Some fields cannot have a fixed default. Their best value depends on other configs.
For these fields vLLM uses `RuntimeDefault()`.
- `RuntimeDefault()` sets the default to a sentinel object `_RUNTIME_DEFAULT`.
- The sentinel is "falsy", so `if field:` behaves like `None` before resolution.
- Passing `None` from the user also means "unset" (a wrap validator converts it).
- At the very end of `VllmConfig.__post_init__()`, `assert_runtime_defaults_resolved(self)` walks all nested configs. It raises if any field is still the sentinel.

Examples of `RuntimeDefault()` fields: `CompilationConfig.mode`, `CompilationConfig.cudagraph_mode`, `CompilationConfig.use_inductor_graph_partition`, the fusion flags in `PassConfig` (for example `fuse_norm_quant`), and `KernelConfig.enable_flashinfer_autotune`.

Other helpers in `config/utils.py`:
- `get_field(cls, name)` copies a dataclass field (default or default factory) so that `EngineArgs` can reuse the default of a config field.
- `get_attr_docs(cls)` parses the class source with `ast`. It reads the docstring placed after each field. This becomes the `--help` text.
- `hash_config()` hashes `compile_factors()`. This is the key for the `torch.compile` cache.
- `replace()` is a pydantic-safe `dataclasses.replace`.

### 2. From CLI text to `EngineArgs`

`vllm serve` builds a `FlexibleArgumentParser` (`vllm/utils/argparse_utils.py`).
`AsyncEngineArgs.add_cli_args()` first calls `load_general_plugins()`. A plugin can then add choices, for example a new quantization method.
Next, `EngineArgs.add_cli_args()` adds one argument group per config class: `ModelConfig`, `LoadConfig`, `CacheConfig`, `ParallelConfig`, `SchedulerConfig`, and so on.
Each flag gets its argparse kwargs from `get_kwargs(ConfigClass)[field_name]`.

`_compute_kwargs()` maps the Python type hint of each field to argparse settings:

| Field type | argparse result |
|---|---|
| a dataclass (for example `CompilationConfig`) | `type=parse_dataclass` that runs `TypeAdapter(cls).validate_json(val)` |
| `bool` | `argparse.BooleanOptionalAction` → `--x` and `--no-x` |
| `bool | str | None` | optional value: bare flag means `True` |
| `Literal[...]` | `choices=[...]` |
| `list`/`tuple`/`set` | `nargs` with element type |
| `int` | `int`, or `human_readable_int` for `max_num_batched_tokens`, `kv_cache_memory_bytes` and a few more (accepts `1K`, `2M`) |
| `max_model_len` | `human_readable_int_or_auto` |
| `dict` | `json.loads` |
| `X | None` | wrapped by `optional_type` |

`FlexibleArgumentParser.parse_args()` pre-processes the raw `argv` before argparse sees it:
1. For `vllm serve`, it moves `--model X` to the positional slot and warns.
2. `--config file.yaml` is expanded into flags by `_pull_args_from_config()` and `load_config_file()`.
3. Underscores in flag names become dashes (`--max_model_len` works).
4. `-O3`, `-O=3`, or `-O 3` become `--optimization-level 3`.
5. Dotted flags like `-cc.mode=none` or `--compilation-config.cudagraph_mode FULL` are collected into nested dicts. Then they are added back as one JSON string: `-cc '{"mode": "none", ...}'`. A `+` suffix splits a comma list into a JSON list.
6. Duplicate keys produce a warning.

<figure class="dg">
<svg viewBox="0 0 480 324" role="img" aria-label="FlexibleArgumentParser rewrites raw argv before argparse: a config file becomes flags, underscores become dashes, -O3 becomes --optimization-level 3, and dotted -cc keys become one JSON string."><title>FlexibleArgumentParser rewrites raw argv before argparse: a config file becomes flags, underscores become dashes, -O3 becomes --optimization-level 3, and dotted -cc keys become one JSON string.</title><desc>Each raw flag on the left is rewritten into the form on the right before argparse runs.</desc>
<defs><marker id="vl12a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">parse_args() pre-pass on argv</text>
<text class="s m" x="115" y="46" text-anchor="middle">raw argv</text>
<text class="s m" x="365" y="46" text-anchor="middle">what argparse sees</text>
<rect class="bx" x="20" y="58" width="190" height="30" rx="5"/><text class="mono s" x="115" y="78" text-anchor="middle">--config f.yaml</text>
<path class="la" d="M212,73 H266" marker-end="url(#vl12a)"/>
<rect class="bxa" x="270" y="58" width="190" height="30" rx="5"/><text class="s" x="365" y="78" text-anchor="middle">flags read from f.yaml</text>
<text class="s m" x="240" y="106" text-anchor="middle">step 2: YAML file expanded into flags</text>
<rect class="bx" x="20" y="126" width="190" height="30" rx="5"/><text class="mono s" x="115" y="146" text-anchor="middle">--max_model_len 4096</text>
<path class="la" d="M212,141 H266" marker-end="url(#vl12a)"/>
<rect class="bxa" x="270" y="126" width="190" height="30" rx="5"/><text class="mono s" x="365" y="146" text-anchor="middle">--max-model-len 4096</text>
<text class="s m" x="240" y="174" text-anchor="middle">step 3: _ in a flag name becomes -</text>
<rect class="bx" x="20" y="194" width="190" height="30" rx="5"/><text class="mono s" x="115" y="214" text-anchor="middle">-O3</text>
<path class="la" d="M212,209 H266" marker-end="url(#vl12a)"/>
<rect class="bxa" x="270" y="194" width="190" height="30" rx="5"/><text class="mono s" x="365" y="214" text-anchor="middle">--optimization-level 3</text>
<text class="s m" x="240" y="242" text-anchor="middle">step 4: -O3, -O=3 and -O 3 all mean level 3</text>
<rect class="bx" x="20" y="262" width="190" height="30" rx="5"/><text class="mono s" x="115" y="282" text-anchor="middle">-cc.mode=none</text>
<path class="la" d="M212,277 H266" marker-end="url(#vl12a)"/>
<rect class="bxa" x="270" y="262" width="190" height="30" rx="5"/><text class="mono s" x="365" y="282" text-anchor="middle">-cc '{"mode": "none"}'</text>
<text class="s m" x="240" y="310" text-anchor="middle">step 5: dotted keys become one JSON string</text>
</svg>
<figcaption>Each raw flag on the left is rewritten into the form on the right before argparse runs.</figcaption>
</figure>

Then `EngineArgs.from_cli_args(args)` copies every namespace attribute that matches a dataclass field.
`EngineArgs.__post_init__()` turns dict values into config objects (`CompilationConfig(**dict)`, `AttentionConfig(**dict)`, and so on). It resolves quantization args. It calls `load_general_plugins()` again (a no-op after the first call). In HF offline mode, it swaps model IDs for local paths.

### 3. `EngineArgs.create_engine_config()`

This method (in `vllm/engine/arg_utils.py`) builds every sub-config in a fixed order:

1. `create_logging_config()` and `configure_logging_if_needed()`. Logging works from the first step.
2. `current_platform.pre_register_and_update()`. The platform can register things before configs exist.
3. `DeviceConfig(device=current_platform.device_type)`.
4. `current_platform.validate_environ(...)`.
5. `maybe_override_with_speculators(...)`. If the model path is a "speculators" checkpoint, it swaps model, tokenizer and speculative config.
6. `create_model_config()` → `ModelConfig`. This loads the Hugging Face config.
7. `_check_feature_supported()`, `_set_default_chunked_prefill_and_prefix_caching_args()`, `_set_default_reasoning_config_args()`. These defaults depend on the model.
8. `CacheConfig(...)` with resolved `kv_cache_dtype` and sliding window.
9. `ParallelConfig(...)`. Some env vars feed in here, for example `VLLM_RAY_DP_PACK_STRATEGY` and `VLLM_PP_LAYER_PARTITION`.
10. `create_speculative_config()`, `create_diffusion_config()`, `create_watermark_config()`.
11. `_set_default_max_num_seqs_and_batched_tokens_args(usage_context, ...)`. The defaults differ for `LLM` class use and API server use.
12. `SchedulerConfig(...)`, `LoRAConfig(...)` (if LoRA is on), `LoadConfig`, `ObservabilityConfig`, `OffloadConfig`, `CompilationConfig`, `KernelConfig`, and more.
13. Finally `VllmConfig(model_config=..., cache_config=..., ..., shutdown_timeout=...)`. This call runs `VllmConfig.__post_init__()`.

The call sites are `AsyncLLM.from_engine_args()` (`vllm/v1/engine/async_llm.py`), `LLMEngine.from_engine_args()` (`vllm/v1/engine/llm_engine.py`), and the API server launcher `vllm/entrypoints/launchers/api_server/entry.py`.

### 4. `VllmConfig.__post_init__()`: the cross-checks

`VllmConfig` is the root. It holds about 30 sub-config fields. Its `__post_init__()` (`vllm/config/vllm.py`, about 900 lines) is the single place where configs talk to each other. The main steps, in order:

1. Set `instance_id` from `time.time_ns()` (unique name for profiler runs).
2. If `model_config.is_submodel_config`, return early. A sub-model view (for example a text sub-config) reuses the parent's validated state.
3. `_resolve_specialized_decode_switch()`, `_resolve_mm_encoder_only()`. If only the multimodal encoder runs, prefix caching is turned off.
4. If model-share peers exist, set `load_format="model_share"`.
5. `_limit_max_model_len_to_draft()`, then `try_verify_and_update_config()`. This calls the per-architecture hook `MODELS_CONFIG_MAP[arch].verify_and_update_config(self)` from `vllm/model_executor/models/config.py`. Hybrid attention/Mamba models also run `HybridAttentionMambaModelConfig.verify_and_update_config()`. Models can thus change cache, compile or parallel settings.
6. `_reject_mismatched_float_kv_cache()`, `_resolve_and_verify_engram_config()`, `_check_supports_watermarking()`, `parallel_config.set_dcp_defaults()`.
7. `model_config.verify_with_parallel_config(parallel_config)`. It checks, for example, that heads divide by TP size. It sets `parallel_config.is_moe_model`.
8. LoRA checks: `lora_config.verify_with_parallel_config/kernel_config/compilation_config/model_config/speculative_config`.
9. Build `quant_config` with `_get_quantization_config(model_config, load_config)`. DeepGEMM may be auto-disabled for some model types on Blackwell.
10. Async scheduling decision. `Executor.get_class(self).supports_async_scheduling()` is asked. If the user did not choose (`None`), async scheduling is turned on unless: pooling model, an executor that does not support it, or ROCm DeepEP high-throughput DBO.
11. `disable_nccl_for_dp_synchronization` default follows async scheduling and fault tolerance.
12. `--per-request-spec-decode-metrics` requires a speculative config.
13. `enforce_eager=True` sets `compilation_config.mode = NONE` and `cudagraph_mode = NONE`. `TORCH_COMPILE_DISABLE=1` also sets mode `NONE`.
14. `current_platform.apply_config_platform_defaults(self)`.
15. Apply optimization-level defaults: `OPTIMIZATION_LEVEL_TO_CONFIG[self.optimization_level]` is applied by `_apply_optimization_level_defaults()`. It only fills fields that are still `RuntimeDefault`. Values can be functions of the config, for example `enable_norm_fusion(cfg)`. So user choices always win.
16. `_set_max_num_scheduled_tokens()`, CUDA-graph mode checks, `_set_cudagraph_sizes()`.
17. `current_platform.check_and_update_config(self)`. The platform has the last word on many settings (for example the worker class).
18. Multimodal device resolution, `_validate_model_runner()`, `_resolve_extensible_kv_cache()`, `_validate_profiler_config()`, `_set_compile_ranges()`.
19. KV transfer: `_post_init_kv_transfer_config()`, then the hybrid KV cache manager (HMA) rules, then `_verify_kv_transfer_compat()`.
20. `num_hash_lookahead_tokens` is resolved.
21. Last line: `assert_runtime_defaults_resolved(self)`.

The optimization levels are defined in the same file (`OptimizationLevel`):

| Level | Meaning in code |
|---|---|
| `O0` | No fusion passes, `cudagraph_mode=NONE`, FlashInfer autotune off. Fast start. |
| `O1` | Some fusions (norm, act), `cudagraph_mode=PIECEWISE`. |
| `O2` (default) | More fusions (allreduce+RMS, RoPE+KV cache), `cudagraph_mode=FULL_AND_PIECEWISE`. |
| `O3` | Currently the same as `O2`. |

`performance_mode` (`balanced`, `interactivity`, `throughput`) is another top-level field. It changes batch defaults in `EngineArgs`.

<figure class="dg">
<svg viewBox="0 0 500 370" role="img" aria-label="The field cudagraph_mode in three cases. A user value FULL is kept. An unset field gets NONE at O0 or FULL_AND_PIECEWISE at O2 from the level table. Then assert_runtime_defaults_resolved checks no sentinel is left."><title>The field cudagraph_mode in three cases. A user value FULL is kept. An unset field gets NONE at O0 or FULL_AND_PIECEWISE at O2 from the level table. Then assert_runtime_defaults_resolved checks no sentinel is left.</title><desc>The level table fills only unset fields, so a value the user gave is never overwritten.</desc>
<defs><marker id="vl12b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="15" y="24">One RuntimeDefault field: cudagraph_mode</text>
<rect class="bx" x="15" y="40" width="150" height="48" rx="6"/><text x="90" y="61" text-anchor="middle">user sets FULL</text><text class="s m" x="90" y="79" text-anchor="middle">real value</text>
<rect class="bx" x="175" y="40" width="150" height="48" rx="6"/><text x="250" y="61" text-anchor="middle">not set, -O0</text><text class="s m" x="250" y="79" text-anchor="middle">sentinel</text>
<rect class="bx" x="335" y="40" width="150" height="48" rx="6"/><text x="410" y="61" text-anchor="middle">not set, -O2</text><text class="s m" x="410" y="79" text-anchor="middle">sentinel</text>
<path class="ln" d="M90,88 V124" marker-end="url(#vl12b)"/>
<path class="ln" d="M250,88 V124" marker-end="url(#vl12b)"/>
<path class="ln" d="M410,88 V124" marker-end="url(#vl12b)"/>
<rect class="bxa" x="15" y="126" width="470" height="54" rx="6"/>
<text class="mono s" x="250" y="148" text-anchor="middle">_apply_optimization_level_defaults()</text>
<text class="s m" x="250" y="168" text-anchor="middle">fills only fields that are still the sentinel</text>
<path class="ln" d="M90,180 V212" marker-end="url(#vl12b)"/>
<path class="ln" d="M250,180 V212" marker-end="url(#vl12b)"/>
<path class="ln" d="M410,180 V212" marker-end="url(#vl12b)"/>
<rect class="bxo" x="15" y="214" width="150" height="48" rx="6"/><text class="mono s" x="90" y="235" text-anchor="middle">FULL</text><text class="s m" x="90" y="253" text-anchor="middle">user wins</text>
<rect class="bxo" x="175" y="214" width="150" height="48" rx="6"/><text class="mono s" x="250" y="235" text-anchor="middle">NONE</text><text class="s m" x="250" y="253" text-anchor="middle">from O0 table</text>
<rect class="bxo" x="335" y="214" width="150" height="48" rx="6"/><text class="mono s" x="410" y="235" text-anchor="middle">FULL_AND_PIECEWISE</text><text class="s m" x="410" y="253" text-anchor="middle">from O2 table</text>
<path class="ln" d="M90,262 L176,297" marker-end="url(#vl12b)"/>
<path class="ln" d="M250,262 V296" marker-end="url(#vl12b)"/>
<path class="ln" d="M410,262 L324,297" marker-end="url(#vl12b)"/>
<rect class="bx" x="70" y="300" width="360" height="54" rx="6"/>
<text class="mono s" x="250" y="322" text-anchor="middle">assert_runtime_defaults_resolved()</text>
<text class="s wa" x="250" y="342" text-anchor="middle">raises if any sentinel is left</text>
</svg>
<figcaption>The level table fills only unset fields, so a value the user gave is never overwritten.</figcaption>
</figure>

### 5. Global access: `set_current_vllm_config()`

Deep model code (custom ops, layers) needs the config, but the config is not passed through every constructor.
`set_current_vllm_config(vllm_config)` is a context manager. It stores the config in a module global `_current_vllm_config`.
Code reads it with `get_current_vllm_config()`. It raises a clear error if called outside the context.
Workers wrap model building and warmup in this context. See `vllm/v1/worker/gpu_worker.py`, which calls `with set_current_vllm_config(self.vllm_config):` in several places.
`get_cached_compilation_config()` is an `lru_cache` shortcut. The context manager clears it on entry and exit.

### 6. The life of a config value: from flag to worker

Take `--gpu-memory-utilization 0.85`:

1. `EngineArgs.gpu_memory_utilization` has the default `CacheConfig.gpu_memory_utilization`. The flag is added from `cache_kwargs["gpu_memory_utilization"]`, so the help text is the field docstring in `config/cache.py`.
2. argparse parses `0.85` as float. `from_cli_args()` copies it into `EngineArgs`.
3. `create_engine_config()` passes it to `CacheConfig(gpu_memory_utilization=...)`. Pydantic checks `gt=0, le=1`.
4. `VllmConfig(cache_config=...)` runs `__post_init__`.
5. The frontend starts engine core processes. `CoreEngineProcManager` in `vllm/v1/engine/utils.py` passes `vllm_config` in the process kwargs. Python multiprocessing pickles it (spawn) or shares it (fork).
6. The engine core's `MultiprocExecutor` starts workers. `WorkerProc.make_worker_process()` in `vllm/v1/executor/multiproc_executor.py` puts `vllm_config` in `process_kwargs` for `context.Process(target=WorkerProc.worker_main, ...)`.
7. In the worker, `WorkerWrapperBase.init_worker()` (`vllm/v1/worker/worker_base.py`) receives it. It calls `load_general_plugins()` again in this new process. It resolves `parallel_config.worker_cls` by qualified name.
8. `WorkerBase.__init__` stores shortcuts: `self.cache_config = vllm_config.cache_config`, and so on.
9. The GPU worker reads `self.cache_config.resolved_gpu_memory_utilization` when it sizes the KV cache (`vllm/v1/worker/gpu_worker.py`).

Note: workers may still change a few config fields after startup. For example `WorkerBase` sets `cache_config.mamba_block_size` and `parallel_config.cp_kv_cache_interleave_size`. These changes stay local to that process.

```mermaid
sequenceDiagram
    accTitle: 6. The life of a config value: from flag to worker
    accDescr: Sequence: vllm serve model -O3 -cc.mode=none --gpu-memory-utilization 0.85; expand --config, -O, dotted keys to JSON; from_cli_args(namespace); __post_init__ dict to config ...
    participant U as User CLI
    participant P as FlexibleArgumentParser
    participant EA as AsyncEngineArgs
    participant VC as VllmConfig
    participant FE as AsyncLLM frontend
    participant EC as EngineCoreProc
    participant WK as WorkerProc
    U->>P: vllm serve model -O3 -cc.mode=none --gpu-memory-utilization 0.85
    P->>P: expand --config, -O, dotted keys to JSON
    P->>EA: from_cli_args(namespace)
    EA->>EA: __post_init__ dict to config objects, load_general_plugins()
    EA->>VC: create_engine_config() builds sub-configs
    VC->>VC: __post_init__ cross-checks and RuntimeDefault resolution
    VC->>FE: AsyncLLM(vllm_config)
    FE->>EC: spawn process with vllm_config kwarg
    EC->>EC: load_general_plugins(), enable_envs_cache()
    EC->>WK: spawn worker with vllm_config kwarg
    WK->>WK: init_worker(), load_general_plugins(), set_current_vllm_config()
```

### 7. Environment variables (`vllm/envs.py`)

Env vars are not part of `VllmConfig`. They are read through the module `vllm.envs`.

How they are defined:
- Under `if TYPE_CHECKING:` each variable is declared with a type and default. This is only for type checkers and IDEs.
- The real logic is the dict `environment_variables: dict[str, Callable[[], Any]]`. Each value is a lambda that reads `os.getenv()` and converts it. There are about 300 entries at this commit.
- Helpers build validated getters: `env_with_choices()`, `env_list_with_choices()`, `env_set_with_choices()`. An invalid value raises `ValueError` with the allowed choices.

How they are read:
- The module defines `__getattr__(name)`. Python calls it when code reads `envs.VLLM_X`. It runs the lambda **at access time**. So the value is "lazy": a change to `os.environ` after import is seen on the next read.
- `enable_envs_cache()` wraps `__getattr__` with `functools.cache` and reads every variable once. After that, values are frozen. `EngineCoreProc` (`vllm/v1/engine/core.py`) and `WorkerProc` (`vllm/v1/executor/multiproc_executor.py`) call it after initialization, to save time in the hot loop.
- `disable_envs_cache()` unwraps it (used by tests).
- `is_set(name)` tells if the user really set the variable.

<figure class="dg">
<svg viewBox="0 0 480 372" role="img" aria-label="Timeline of reading envs.VLLM_X. Before enable_envs_cache each read runs the lambda and sees the newest os.environ value. After enable_envs_cache the value is frozen and a later change is not seen."><title>Timeline of reading envs.VLLM_X. Before enable_envs_cache each read runs the lambda and sees the newest os.environ value. After enable_envs_cache the value is frozen and a later change is not seen.</title><desc>Before the cache is on, a read sees the newest environment value; after enable_envs_cache() the value stays frozen.</desc>
<defs><marker id="vl12c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Reading envs.VLLM_X over time</text>
<path class="ln" d="M36,52 V360"/>
<text class="s ac" x="56" y="46">lazy: each read runs the lambda again</text>
<circle class="fm" cx="36" cy="68" r="4"/><text class="mono s" x="56" y="72">os.environ["VLLM_X"] = "1"</text>
<circle class="fa" cx="36" cy="104" r="4"/><text class="mono s" x="56" y="108">x = envs.VLLM_X</text>
<path class="ln" d="M170,104 H326" marker-end="url(#vl12c)"/>
<rect class="bxo" x="330" y="91" width="130" height="26" rx="5"/><text class="s" x="395" y="108" text-anchor="middle">returns "1"</text>
<circle class="fm" cx="36" cy="140" r="4"/><text class="mono s" x="56" y="144">os.environ["VLLM_X"] = "2"</text>
<circle class="fa" cx="36" cy="176" r="4"/><text class="mono s" x="56" y="180">x = envs.VLLM_X</text>
<path class="ln" d="M170,176 H326" marker-end="url(#vl12c)"/>
<rect class="bxo" x="330" y="163" width="130" height="26" rx="5"/><text class="s" x="395" y="180" text-anchor="middle">returns "2"</text>
<rect class="bxa" x="20" y="208" width="440" height="36" rx="6"/>
<text class="mono s" x="240" y="231" text-anchor="middle">enable_envs_cache(): read all once, freeze</text>
<text class="s ac" x="56" y="266">cached: functools.cache answers</text>
<circle class="fm" cx="36" cy="290" r="4"/><text class="mono s" x="56" y="294">os.environ["VLLM_X"] = "3"</text>
<circle class="fa" cx="36" cy="326" r="4"/><text class="mono s" x="56" y="330">x = envs.VLLM_X</text>
<path class="ln" d="M170,326 H326" marker-end="url(#vl12c)"/>
<rect class="bxw" x="330" y="313" width="130" height="26" rx="5"/><text class="s" x="395" y="330" text-anchor="middle">returns "2"</text>
<text class="s wa" x="395" y="356" text-anchor="middle">"3" is not seen</text>
</svg>
<figcaption>Before the cache is on, a read sees the newest environment value; after enable_envs_cache() the value stays frozen.</figcaption>
</figure>

`envs.compile_factors()` hashes all env vars except an `ignored_factors` set (ports, paths, logging, credentials, media limits). The result is part of the `torch.compile` cache key in `vllm/compilation/caching.py`. So changing a kernel-related env var invalidates the compile cache, but changing `VLLM_LOGGING_LEVEL` does not.

Important variables by area (all confirmed in `environment_variables`):

| Area | Variables | Effect |
|---|---|---|
| Build/install | `VLLM_TARGET_DEVICE`, `VLLM_MAIN_CUDA_VERSION`, `VLLM_USE_PRECOMPILED`, `MAX_JOBS` | Target device and build options. `VLLM_TARGET_DEVICE=cpu` forces the CPU platform. |
| Paths | `VLLM_CACHE_ROOT`, `VLLM_CONFIG_ROOT`, `VLLM_ASSETS_CACHE`, `VLLM_DEBUG_DUMP_PATH` | Where caches, config and debug dumps go. |
| Networking | `VLLM_HOST_IP`, `VLLM_PORT`, `VLLM_RPC_BASE_PATH`, `VLLM_DP_MASTER_IP`, `VLLM_DP_MASTER_PORT`, `VLLM_NIXL_SIDE_CHANNEL_HOST` | Addresses for distributed and DP communication. |
| Process model | `VLLM_WORKER_MULTIPROC_METHOD`, `VLLM_ENABLE_V1_MULTIPROCESSING`, `VLLM_ENGINE_READY_TIMEOUT_S`, `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`, `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH` | `fork` or `spawn`; engine core in a separate process or not; timeouts. |
| Logging | `VLLM_CONFIGURE_LOGGING`, `VLLM_LOGGING_LEVEL`, `VLLM_LOGGING_CONFIG_PATH`, `VLLM_LOGGING_PREFIX`, `VLLM_LOGGING_STREAM`, `VLLM_LOGGING_COLOR`, `VLLM_LOG_STATS_INTERVAL`, `VLLM_REQUEST_BODY_LOG_LEVEL`, `VLLM_DEBUG_LOG_API_SERVER_RESPONSE`, `VLLM_TRACE_FUNCTION` | Log setup and how often stats are logged. |
| Usage stats | `VLLM_NO_USAGE_STATS`, `VLLM_DO_NOT_TRACK`, `VLLM_USAGE_STATS_SERVER`, `VLLM_USAGE_SOURCE` | Turn off or redirect anonymous usage reporting. |
| Plugins | `VLLM_PLUGINS` | Comma list of plugin names to load. Unset means "load all" (except endpoint plugins). |
| Compile | `VLLM_DISABLE_COMPILE_CACHE`, `VLLM_USE_AOT_COMPILE`, `VLLM_USE_STANDALONE_COMPILE`, `VLLM_USE_BREAKABLE_CUDAGRAPH`, `VLLM_COMPILE_CACHE_SAVE_FORMAT`, `VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE` | `torch.compile` cache and modes. |
| Kernels | `VLLM_USE_DEEP_GEMM`, `VLLM_MOE_USE_DEEP_GEMM`, `VLLM_USE_FLASHINFER_SAMPLER`, `VLLM_DISABLED_KERNELS`, `VLLM_KV_CACHE_LAYOUT`, `VLLM_BATCH_INVARIANT`, `VLLM_ROCM_USE_AITER*` | Kernel choices and deterministic mode. |
| Parallelism | `VLLM_PP_LAYER_PARTITION`, `VLLM_DP_RANK`, `VLLM_DP_SIZE`, `VLLM_RAY_DP_PACK_STRATEGY`, `VLLM_DISABLE_PYNCCL`, `VLLM_ALLREDUCE_USE_SYMM_MEM` | Layout and communication. |
| API server limits | `VLLM_API_KEY`, `VLLM_HTTP_TIMEOUT_KEEP_ALIVE`, `VLLM_HTTP_MAX_REQUEST_BODY_SIZE`, `VLLM_MAX_N_SEQUENCES`, `VLLM_SERVER_DEV_MODE` | Auth, limits, dev endpoints. |
| Media | `VLLM_MEDIA_CACHE`, `VLLM_IMAGE_FETCH_TIMEOUT`, `VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB`, `VLLM_MEDIA_URL_ALLOW_REDIRECTS` | Multimodal fetch behaviour (used by `connections.py`). |
| Safety | `VLLM_ALLOW_LONG_MAX_MODEL_LEN`, `VLLM_ALLOW_INSECURE_SERIALIZATION`, `VLLM_ALLOW_RUNTIME_LORA_UPDATING` | Opt-ins for risky behaviour. |
| Debug and metrics | `VLLM_COMPUTE_NANS_IN_LOGITS`, `VLLM_GPU_SYNC_CHECK`, `VLLM_GC_DEBUG`, `VLLM_DEBUG_MFU_METRICS`, `VLLM_STARTUP_TIMING_DIR`, `VLLM_CUSTOM_SCOPES_FOR_PROFILING`, `VLLM_NVTX_SCOPES_FOR_PROFILING` | Corruption counts, sync checks, startup timing, profiler scopes. |

Some env vars are also read directly with `os.environ` inside `VllmConfig.__post_init__`, for example `TORCH_COMPILE_DISABLE` and `VLLM_WORKER_MULTIPROC_METHOD` (for the `torch_shm` check).

### 8. Plugins

vLLM uses standard Python entry points (`importlib.metadata.entry_points`). A package declares, in its `pyproject.toml` or `setup.py`, a group name and `name = "module:function"`.

`vllm/plugins/__init__.py` defines five groups:

| Group | Constant | Loaded where | What the entry point gives |
|---|---|---|---|
| `vllm.general_plugins` | `DEFAULT_PLUGINS_GROUP` | every process | a function that vLLM calls (for example `ModelRegistry.register_model(...)`) |
| `vllm.platform_plugins` | `PLATFORM_PLUGINS_GROUP` | every process, when `current_platform` is first resolved | a function returning a platform class qualname or `None` |
| `vllm.io_processor_plugins` | `IO_PROCESSOR_PLUGINS_GROUP` | frontend process only | a function returning an `IOProcessor` class qualname |
| `vllm.stat_logger_plugins` | `STAT_LOGGER_PLUGINS_GROUP` | frontend process only | a `StatLoggerBase` subclass |
| `vllm.endpoint_plugins` | `ENDPOINT_PLUGINS_GROUP` | API server only, opt-in | a factory returning an `EndpointPlugin` |

<figure class="dg">
<svg viewBox="0 0 490 306" role="img" aria-label="Grid of the five plugin groups against three process kinds. General and platform plugins load in the API server, the engine core and workers. IO processor and stat logger plugins load only in the API server frontend. Endpoint plugins load only in the API server and only when named."><title>Grid of the five plugin groups against three process kinds. General and platform plugins load in the API server, the engine core and workers. IO processor and stat logger plugins load only in the API server frontend. Endpoint plugins load only in the API server and only when named.</title><desc>General and platform plugins run again in every process; endpoint plugins add HTTP routes, so they load only when VLLM_PLUGINS names them.</desc>
<text class="h" x="20" y="24">Which process loads each plugin group</text>
<text class="s" x="254" y="52" text-anchor="middle">API server</text><text class="s m" x="254" y="68" text-anchor="middle">(frontend)</text>
<text class="s" x="344" y="52" text-anchor="middle">engine core</text>
<text class="s" x="434" y="52" text-anchor="middle">workers</text>
<text class="mono s" x="20" y="100">vllm.general_plugins</text>
<rect class="bxo" x="212" y="80" width="84" height="30" rx="4"/><text class="s" x="254" y="100" text-anchor="middle">load</text>
<rect class="bxo" x="302" y="80" width="84" height="30" rx="4"/><text class="s" x="344" y="100" text-anchor="middle">load</text>
<rect class="bxo" x="392" y="80" width="84" height="30" rx="4"/><text class="s" x="434" y="100" text-anchor="middle">load</text>
<text class="mono s" x="20" y="140">vllm.platform_plugins</text>
<rect class="bxo" x="212" y="120" width="84" height="30" rx="4"/><text class="s" x="254" y="140" text-anchor="middle">load</text>
<rect class="bxo" x="302" y="120" width="84" height="30" rx="4"/><text class="s" x="344" y="140" text-anchor="middle">load</text>
<rect class="bxo" x="392" y="120" width="84" height="30" rx="4"/><text class="s" x="434" y="140" text-anchor="middle">load</text>
<text class="mono s" x="20" y="180">vllm.io_processor_plugins</text>
<rect class="bxo" x="212" y="160" width="84" height="30" rx="4"/><text class="s" x="254" y="180" text-anchor="middle">load</text>
<rect class="bx dash" x="302" y="160" width="84" height="30" rx="4"/><text class="s m" x="344" y="180" text-anchor="middle">-</text>
<rect class="bx dash" x="392" y="160" width="84" height="30" rx="4"/><text class="s m" x="434" y="180" text-anchor="middle">-</text>
<text class="mono s" x="20" y="220">vllm.stat_logger_plugins</text>
<rect class="bxo" x="212" y="200" width="84" height="30" rx="4"/><text class="s" x="254" y="220" text-anchor="middle">load</text>
<rect class="bx dash" x="302" y="200" width="84" height="30" rx="4"/><text class="s m" x="344" y="220" text-anchor="middle">-</text>
<rect class="bx dash" x="392" y="200" width="84" height="30" rx="4"/><text class="s m" x="434" y="220" text-anchor="middle">-</text>
<text class="mono s" x="20" y="260">vllm.endpoint_plugins</text>
<rect class="bxw" x="212" y="240" width="84" height="30" rx="4"/><text class="s" x="254" y="260" text-anchor="middle">opt-in</text>
<rect class="bx dash" x="302" y="240" width="84" height="30" rx="4"/><text class="s m" x="344" y="260" text-anchor="middle">-</text>
<rect class="bx dash" x="392" y="240" width="84" height="30" rx="4"/><text class="s m" x="434" y="260" text-anchor="middle">-</text>
<text class="s m" x="20" y="296">VLLM_PLUGINS unset: load all, except endpoint plugins</text>
</svg>
<figcaption>General and platform plugins run again in every process; endpoint plugins add HTTP routes, so they load only when VLLM_PLUGINS names them.</figcaption>
</figure>

Core functions:
- `plugins_to_load(group)` filters entry points by `VLLM_PLUGINS`. If `VLLM_PLUGINS` is unset, it returns all of them, except for the endpoint group, where it returns none.
- `load_plugins_by_group(group)` logs what it finds, calls `plugin.load()` for each allowed one, and returns `{name: loaded_object}`. A failed load is logged, not raised.
- `load_general_plugins()` loads the general group and **calls** each function. A module flag `plugins_loaded` makes it run once per process. Plugins must be re-entrant because each process runs them again.

Where `load_general_plugins()` is called (confirmed by grep): `EngineArgs.__post_init__()`, `AsyncEngineArgs.add_cli_args()`, `EngineCore.__init__` in `vllm/v1/engine/core.py`, `WorkerWrapperBase.init_worker()` in `vllm/v1/worker/worker_base.py`, and `vllm/model_executor/models/registry.py`.

Platform plugins: `resolve_current_platform_cls_qualname()` in `vllm/platforms/__init__.py` runs the built-in detectors (`tpu`, `cuda`, `rocm`, `xpu`, `cpu`) and the out-of-tree ones. One out-of-tree plugin wins over built-ins. Two active out-of-tree plugins raise an error.

Built-in general plugins: vLLM's own `pyproject.toml` registers `lora_filesystem_resolver` and `lora_hf_hub_resolver` in `vllm.general_plugins`. They point to `vllm/plugins/lora_resolvers/`.

Stat logger plugins: `load_stat_logger_plugin_factories()` in `vllm/v1/metrics/loggers.py` checks that each one is a `StatLoggerBase` subclass.

IO processors: `get_io_processor()` in `vllm/plugins/io_processors/__init__.py` picks a plugin by the `io_processor_plugin` key in the HF config, or by a name given at init.

Endpoint plugins: `load_endpoint_plugins(supported_tasks)` loads a plugin only if `VLLM_PLUGINS` names it. It also skips a plugin whose `required_tasks` do not match the server tasks. The reason is security: these plugins add HTTP routes.

### 9. Logging

`vllm/logger.py` sets up Python logging for the `vllm` logger tree.
- `init_logger(name)` returns a normal `logging.Logger`, patched with `debug_once`, `info_once`, `warning_once`, `error_once`. These use an LRU cache so the same message prints once. A `scope` argument (`local`, `global`, `process`) limits printing to the first local rank or the first global rank.
- `_configure_vllm_root_logger(config)` builds a `dictConfig`. The level and formatter come from `LoggingConfig` (or from env vars at bootstrap). The format includes the process name, pid, level, time, file and line. `formatter="json"` uses `pythonjsonlogger`.
- `_VllmLogRecordFactory` adds `vllm_process_name` to each record. `set_vllm_process_name()` sets it per process.
- `configure_logging_if_needed()` applies a config only if it changed. `create_engine_config()` calls it first.
- `enable_trace_function_call()` writes every function call to a file. `VllmConfig.enable_trace_function_call_for_thread()` turns it on when `VLLM_TRACE_FUNCTION` is set.

`logging_utils/dump_input.py` → `dump_engine_exception()` prints the config and the scheduler output when the engine core crashes, to help bug reports.

### 10. Metrics: where numbers are measured

Metrics are computed in two processes.

**In the engine core** (`vllm/v1/core/sched/scheduler.py`):
`Scheduler.make_stats()` builds a `SchedulerStats` each step, if `collect_stats` is on. It contains:
- `num_running_reqs`, `num_waiting_reqs`, deferred and preempted counts.
- `kv_cache_usage` = `kv_cache_manager.usage` = `BlockPool.get_usage()` = `1 - free_blocks / (num_gpu_blocks - 1)`. The `-1` excludes the null block.
- `prefix_cache_stats` from `kv_cache_manager.make_prefix_cache_stats()`: requests, queries (tokens looked up), hits (tokens found).
- `spec_decoding_stats` (`SpecDecodingStats`): drafts, draft tokens, accepted tokens, per-position counts. The scheduler fills it with `make_spec_decoding_stats()` → `observe_draft_stats_per_req()` after each verification.
- KV connector stats, CUDA graph stats, perf (MFU) stats, KV eviction events.
The stats travel to the frontend inside `EngineCoreOutputs.scheduler_stats`.

The engine core also attaches `EngineCoreEvent`s to each request output: `QUEUED`, `SCHEDULED`, `PREEMPTED`. Each event has a `time.monotonic()` timestamp from the engine core (`vllm/v1/engine/__init__.py`). `EngineCoreOutputs.timestamp` is also a monotonic engine-core time.

**In the frontend** (`vllm/v1/engine/output_processor.py` and `vllm/v1/metrics/stats.py`):
For each batch of outputs, the output processor creates an `IterationStats`. Its `iteration_timestamp` is `time.time()` at creation.
For each request output, `IterationStats.update_from_output()` runs:
- **TTFT (time to first token)**: when the request is still prefilling, `first_token_latency = iteration_timestamp - req_stats.arrival_time`. It goes into `time_to_first_tokens_iter`. So TTFT is measured in the frontend, from arrival to the moment the first token output is processed.
- **ITL (inter-token latency)**: for a decoding request, `itl = engine_core_timestamp - req_stats.last_token_ts`. Both are engine-core monotonic times. It goes into `inter_token_latencies_iter`.
- Events update `queued_ts`, `scheduled_ts` (first schedule only; preemption does not reset it) and `num_preemptions`.

When a request finishes, `update_from_finished_request()` computes:
- `e2e_latency = iteration_timestamp - arrival_time`.
- **queue time** `= scheduled_ts - queued_ts`.
- prefill time `= first_token_ts - scheduled_ts`.
- decode time `= last_token_ts - first_token_ts`.
- inference time `= last_token_ts - scheduled_ts`.
- **TPOT (time per output token)** `= decode_time / (num_generation_tokens - 1)`. The first token is excluded, because it belongs to prefill.

<figure class="dg">
<svg viewBox="0 0 500 318" role="img" aria-label="Timeline of one request with four output tokens. Queue time runs from queued to scheduled, prefill from scheduled to the first token, decode from the first to the last token, inference from scheduled to the last token. TTFT runs from arrival to the first token, e2e latency from arrival to done. ITL is each gap between tokens. TPOT is decode divided by 3."><title>Timeline of one request with four output tokens. Queue time runs from queued to scheduled, prefill from scheduled to the first token, decode from the first to the last token, inference from scheduled to the last token. TTFT runs from arrival to the first token, e2e latency from arrival to done. ITL is each gap between tokens. TPOT is decode divided by 3.</title><desc>Each bar is one metric; the first token is left out of TPOT because it belongs to prefill.</desc>
<defs><marker id="vl12e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="24">One request: what each metric measures</text>
<path class="gr dash" d="M30,98 V248 M90,98 V150 M170,98 V184 M260,98 V218 M410,98 V184 M470,98 V252"/>
<path class="ln" d="M16,90 H486" marker-end="url(#vl12e)"/>
<path class="ln" d="M30,83 V97 M90,83 V97 M170,83 V97 M470,83 V97"/>
<circle class="fa" cx="260" cy="90" r="4"/><circle class="fa" cx="310" cy="90" r="4"/><circle class="fa" cx="360" cy="90" r="4"/><circle class="fa" cx="410" cy="90" r="4"/>
<path class="la" d="M262,84 Q285,64 308,84 M312,84 Q335,64 358,84 M362,84 Q385,64 408,84"/>
<text class="s ac" x="335" y="56" text-anchor="middle">ITL = each gap</text>
<text class="s" x="30" y="114" text-anchor="middle">arrival</text>
<text class="s" x="90" y="114" text-anchor="middle">queued</text>
<text class="s" x="170" y="114" text-anchor="middle">scheduled</text>
<text class="s" x="260" y="114" text-anchor="middle">1st token</text>
<text class="s" x="410" y="114" text-anchor="middle">last token</text>
<text class="s" x="470" y="114" text-anchor="middle">done</text>
<path class="ln" d="M90,140 V150 M90,145 H170 M170,140 V150"/><text class="s" x="130" y="138" text-anchor="middle">queue</text>
<path class="ln" d="M170,140 V150 M170,145 H260 M260,140 V150"/><text class="s" x="215" y="138" text-anchor="middle">prefill</text>
<path class="ln" d="M260,140 V150 M260,145 H410 M410,140 V150"/><text class="s" x="335" y="138" text-anchor="middle">decode</text>
<path class="ln" d="M170,174 V184 M170,179 H410 M410,174 V184"/><text class="s" x="290" y="172" text-anchor="middle">inference</text>
<path class="la" d="M30,208 V218 M30,213 H260 M260,208 V218"/><text class="s ac" x="145" y="206" text-anchor="middle">TTFT</text>
<path class="ln" d="M30,242 V252 M30,247 H470 M470,242 V252"/><text class="s" x="250" y="240" text-anchor="middle">e2e latency</text>
<text class="s ok" x="250" y="280" text-anchor="middle">TPOT = decode ÷ (4 tokens − 1) = decode ÷ 3</text>
<text class="s m" x="250" y="304" text-anchor="middle">TTFT, e2e: frontend clock. ITL: engine-core clock.</text>
</svg>
<figcaption>Each bar is one metric; the first token is left out of TPOT because it belongs to prefill.</figcaption>
</figure>

**Prefix cache hit rate**: `CachingMetrics` in `stats.py` keeps a sliding window over the most recent 1000 requests. `hit_rate = aggregated_query_hit / aggregated_query_total`. A `reset` flag in the stats (after `reset_prefix_cache`) clears the window. Prometheus exports raw counters instead (`vllm:prefix_cache_queries`, `vllm:prefix_cache_hits`), so the dashboard computes the rate.

**Spec decode acceptance**: `SpecDecodingLogging.log()` in `vllm/v1/spec_decode/metrics.py` computes:
- draft acceptance rate `= accepted_tokens / draft_tokens * 100`.
- mean acceptance length `= 1 + accepted_tokens / num_drafts` (the `1` is the bonus token).
- per-position acceptance rates.

### 11. Metrics: how numbers are published

`AsyncLLM.__init__` (`vllm/v1/engine/async_llm.py`) creates a `StatLoggerManager` when stats are on. The output handler task calls `logger_manager.record(scheduler_stats=..., iteration_stats=..., engine_idx=...)` for every engine output batch.

`StatLoggerManager` (`vllm/v1/metrics/loggers.py`):
- Adds custom loggers (from plugins or the user).
- Adds `LoggingStatLogger` (or `AggregatedLoggingStatLogger` for DP) if logging is at INFO and there is one API server.
- Always adds a `PrometheusStatLogger`, unless a custom Prometheus logger is given.
- Per-engine loggers are wrapped in `PerEngineStatLoggerAdapter` for data parallel.

`LoggingStatLogger.log()` is called every `VLLM_LOG_STATS_INTERVAL` seconds by a task in `vllm/entrypoints/launchers/utils/server_utils.py` (via `do_log_stats()`). It prints prompt and generation throughput, running and waiting requests, preemptions, KV cache usage, prefix cache hit rate, and then spec decode and connector lines. It logs at DEBUG when the engine is idle, to avoid noise.

`PrometheusStatLogger.record()` updates `prometheus_client` gauges, counters and histograms. All metrics carry labels `model_name` and `engine`. Main metrics:

| Metric | Type | Source field |
|---|---|---|
| `vllm:num_requests_running`, `vllm:num_requests_waiting` | gauge | `SchedulerStats` |
| `vllm:kv_cache_usage_perc` | gauge | `SchedulerStats.kv_cache_usage` |
| `vllm:prefix_cache_queries`, `vllm:prefix_cache_hits` | counter | `SchedulerStats.prefix_cache_stats` |
| `vllm:external_prefix_cache_queries/hits` | counter | KV connector prefix stats |
| `vllm:mm_cache_queries/hits` | counter | multimodal cache stats |
| `vllm:num_preemptions` | counter | `SchedulerStats.num_preempted_reqs` |
| `vllm:prompt_tokens`, `vllm:generation_tokens`, `vllm:prompt_tokens_cached` | counter | `IterationStats` |
| `vllm:iteration_tokens_total` | histogram | tokens per engine step |
| `vllm:time_to_first_token_seconds` | histogram | TTFT |
| `vllm:inter_token_latency_seconds` | histogram | ITL |
| `vllm:request_time_per_output_token_seconds` | histogram | TPOT per finished request |
| `vllm:e2e_request_latency_seconds` | histogram | end-to-end latency |
| `vllm:request_queue_time_seconds` | histogram | queue time |
| `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds`, `vllm:request_inference_time_seconds` | histogram | phase times |
| `vllm:request_success` | counter | by finish reason |
| `vllm:request_prompt_tokens`, `vllm:request_generation_tokens`, `vllm:request_params_n`, `vllm:request_params_max_tokens` | histogram | per request |
| `vllm:kv_block_lifetime_seconds`, `vllm:kv_block_idle_before_evict_seconds`, `vllm:kv_block_reuse_gap_seconds` | histogram | KV eviction events (with `--kv-cache-metrics`) |
| `vllm:spec_decode_num_drafts`, `..._num_draft_tokens`, `..._num_accepted_tokens`, `..._num_accepted_tokens_per_pos` | counter | `SpecDecodingProm` |
| `vllm:estimated_flops_per_gpu_total` and read/write bytes | counter | `v1/metrics/perf.py` (MFU) |
| `vllm:cache_config_info`, `vllm:lora_requests_info` | gauge as info | config and LoRA state |

Histogram buckets come from `vllm/v1/metrics/buckets.py`. `--custom-histogram-buckets` can override a family.

Prometheus multiprocess mode: `vllm serve` calls `setup_multiprocess_prometheus()` (`vllm/entrypoints/cli/serve.py`). It creates a temp dir and sets `PROMETHEUS_MULTIPROC_DIR`. `get_prometheus_registry()` then uses a `MultiProcessCollector`. The API server mounts `make_asgi_app(registry=...)` at `/metrics` in `vllm/entrypoints/serve/instrumentator/metrics.py`.

```mermaid
flowchart TD
    accTitle: 11. Metrics: how numbers are published
    accDescr: Flowchart: Scheduler.make_stats(); SchedulerStats; BlockPool.get_usage(); KVCacheManager prefix stats; make_spec_decoding_stats(); EngineCoreEvent QUEUED SCHEDULED PREEMPTED; ...
    SCH["Scheduler.make_stats()"] --> SST["SchedulerStats"]
    BP["BlockPool.get_usage()"] --> SST
    KVM["KVCacheManager prefix stats"] --> SST
    SPD["make_spec_decoding_stats()"] --> SST
    EV["EngineCoreEvent QUEUED SCHEDULED PREEMPTED"] --> ECO["EngineCoreOutputs"]
    SST --> ECO
    ECO --> OP["OutputProcessor.process_outputs()"]
    OP --> IT["IterationStats TTFT ITL"]
    OP --> FIN["FinishedRequestStats e2e queue TPOT"]
    OP --> TR["do_tracing() OTel span"]
    IT --> SLM["StatLoggerManager.record()"]
    FIN --> SLM
    SST --> SLM
    SLM --> LSL["LoggingStatLogger.log() every interval"]
    SLM --> PSL["PrometheusStatLogger.record()"]
    SLM --> PLG["stat logger plugins"]
    PSL --> MET["GET /metrics"]
```

### 12. Tracing (OpenTelemetry)

`vllm/tracing/__init__.py` keeps a registry `_REGISTERED_TRACING_BACKENDS` with one backend: `"otel"`.
- `init_tracer(module_name, otlp_traces_endpoint)` is called by `AsyncLLM.__init__` and `LLMEngine.__init__` when `--otlp-traces-endpoint` is set.
- `init_otel_tracer()` in `tracing/otel.py` builds a `TracerProvider` with a `BatchSpanProcessor`. The exporter is gRPC or HTTP/protobuf, chosen by `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL`. It writes the endpoint into `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, so child processes can find it.
- `maybe_init_worker_tracer()` lets worker processes start their own tracer from that env var.
- `instrument(span_name=...)` is a decorator. It wraps a function in an OTel span when OTel is installed. It always wraps it with `startup_timing.wrap()` too. Example: `WorkerWrapperBase.init_worker` is decorated with `@instrument(span_name="Worker init")`.
- Per request, `OutputProcessor.do_tracing()` (`vllm/v1/engine/output_processor.py`) creates a span when the request finishes. It uses the incoming trace headers (`extract_trace_context()`), and sets attributes from `SpanAttributes` in `tracing/utils.py`: TTFT, e2e latency, queue time, prefill and decode time, prompt and completion tokens.
- `--collect-detailed-traces` requires `--otlp-traces-endpoint` (checked in `ObservabilityConfig._validate_tracing_config`).

`tracing/startup_timing.py` is separate from OTel. With `VLLM_STARTUP_TIMING_DIR`, it records startup phases, Triton compile and autotune events, and writes JSON per rank.

### 13. Profiler

`ProfilerConfig` (`--profiler-config`) chooses `torch`, `cuda` or `proton`, an output dir, and options like `delay_iterations`, `max_iterations`, `warmup_iterations`, `active_iterations`.
- The HTTP routes `/start_profile` and `/stop_profile` are in `vllm/entrypoints/serve/profile/api_router.py`. `LLM.start_profile()` is the offline version.
- The call reaches each worker's `profile()` method (`vllm/v1/worker/gpu_worker.py`). On the first start, it calls `create_worker_profiler()` from `vllm/profiler/wrapper.py`.
- `WorkerProfiler.step()` runs each worker step. It handles delayed start and auto-stop after `max_iterations`.
- Concrete classes: `TorchProfilerWrapper` (torch.profiler, Chrome traces), `CudaProfilerWrapper` (cudaProfilerStart/Stop for Nsight), `ProtonProfilerWrapper` (Triton Proton).
- `profiler/layerwise_profile.py` → `LayerwiseProfileResults` builds per-module CUDA time tables from a torch profile.
- `ProfilerAlreadyActiveError` in `exceptions.py` returns an HTTP error if a profile is already running.

### 14. Usage stats

`vllm/usage/usage_lib.py` sends anonymous usage data.
- `is_usage_stats_enabled()` returns `False` if `VLLM_DO_NOT_TRACK`, `DO_NOT_TRACK`, or `VLLM_NO_USAGE_STATS` is set, or if the file `~/.config/vllm/do_not_track` exists.
- `report_usage_stats(vllm_config)` in `vllm/v1/utils.py` is called by GPU worker rank 0 after the model runner is built. It sends architecture, dtype, block size, quantization, TP/DP/PP sizes and similar fields.
- `UsageMessage.report_usage()` starts a daemon thread. It sends once, then sends a heartbeat every 600 seconds. It posts to `VLLM_USAGE_STATS_SERVER` and appends to `~/.config/vllm/usage_stats.json`.
- `UsageContext` records the entry point: `LLM_CLASS`, `OPENAI_API_SERVER`, `ENGINE_CONTEXT`, and so on.

### 15. Fault tolerance

`parallel_config.enable_fault_tolerance` (`--enable-fault-tolerance`) turns it on. `FaultToleranceConfig` sets `engine_recovery_timeout_sec` (default 120) and `request_failure_policy` (`recompute` or `fail`).
- `fault_tolerant_wrapper` (`vllm/v1/fault_tolerance/engine_core_sentinel.py`) decorates the engine core busy loops in `vllm/v1/engine/core.py`.
- If the loop raises, `EngineCoreSentinel.on_fault(exc)` runs. It clears KV blocks that the failed step may have written. With policy `recompute`, it preempts all running requests so that they run again. With policy `fail`, it aborts them.
- The status moves `HEALTHY → DIAGNOSING → UNHEALTHY` (or `DEAD` if the executor failed). The status is pushed to the coordinator.
- The wrapper then waits on `resumed` for up to `engine_recovery_timeout_sec`. A control command (`pause`, `retry`, `scale_down` in `ALLOWED_FT_INSTRUCTIONS`) drives recovery. If no recovery comes in time, the exception is raised again.
- `VllmConfig.__post_init__` forces `disable_nccl_for_dp_synchronization=True` with fault tolerance, because recovery rebuilds only the CPU process group.

<figure class="dg">
<svg viewBox="0 0 480 470" role="img" aria-label="Fault tolerance flow. A busy loop step raises, EngineCoreSentinel.on_fault runs, clears KV blocks, then preempts running requests under recompute or aborts them under fail. Status moves HEALTHY to DIAGNOSING to UNHEALTHY, or DEAD if the executor failed. It waits up to 120 seconds on resumed: a pause, retry or scale_down command drives recovery, else the exception is raised again."><title>Fault tolerance flow. A busy loop step raises, EngineCoreSentinel.on_fault runs, clears KV blocks, then preempts running requests under recompute or aborts them under fail. Status moves HEALTHY to DIAGNOSING to UNHEALTHY, or DEAD if the executor failed. It waits up to 120 seconds on resumed: a pause, retry or scale_down command drives recovery, else the exception is raised again.</title><desc>A fault does not kill the engine at once: the sentinel cleans up, reports status, and waits for a recovery command.</desc>
<defs><marker id="vl12f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl12g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="vl12h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="90" y="16" width="300" height="34" rx="6"/><text x="240" y="38" text-anchor="middle">busy loop step raises</text>
<path class="ln" d="M240,50 V72" marker-end="url(#vl12f)"/>
<rect class="bxa" x="90" y="74" width="300" height="34" rx="6"/><text class="mono s" x="240" y="96" text-anchor="middle">EngineCoreSentinel.on_fault(exc)</text>
<path class="ln" d="M240,108 V130" marker-end="url(#vl12f)"/>
<rect class="bx" x="90" y="132" width="300" height="34" rx="6"/><text class="s" x="240" y="154" text-anchor="middle">clear KV blocks of the failed step</text>
<path class="ln" d="M240,166 L137,195" marker-end="url(#vl12f)"/>
<path class="ln" d="M240,166 L343,195" marker-end="url(#vl12f)"/>
<rect class="bx" x="40" y="198" width="190" height="48" rx="6"/><text x="135" y="218" text-anchor="middle">policy: recompute</text><text class="s m" x="135" y="236" text-anchor="middle">preempt: they run again</text>
<rect class="bx" x="250" y="198" width="190" height="48" rx="6"/><text x="345" y="218" text-anchor="middle">policy: fail</text><text class="s m" x="345" y="236" text-anchor="middle">abort running requests</text>
<path class="ln" d="M135,246 L218,271" marker-end="url(#vl12f)"/>
<path class="ln" d="M345,246 L262,271" marker-end="url(#vl12f)"/>
<rect class="bxw" x="70" y="274" width="340" height="48" rx="6"/><text class="mono s" x="240" y="294" text-anchor="middle">HEALTHY → DIAGNOSING → UNHEALTHY</text><text class="s m" x="240" y="312" text-anchor="middle">(DEAD if the executor failed)</text>
<path class="ln" d="M240,322 V342" marker-end="url(#vl12f)"/>
<rect class="bxa" x="90" y="344" width="300" height="34" rx="6"/><text x="240" y="366" text-anchor="middle">wait on resumed, up to 120 s</text>
<path class="lo" d="M240,378 L137,405" marker-end="url(#vl12g)"/>
<path class="lw" d="M240,378 L343,405" marker-end="url(#vl12h)"/>
<rect class="bxo" x="40" y="408" width="190" height="48" rx="6"/><text class="s" x="135" y="428" text-anchor="middle">command drives recovery</text><text class="mono s" x="135" y="446" text-anchor="middle">pause, retry, scale_down</text>
<rect class="bxw" x="250" y="408" width="190" height="48" rx="6"/><text class="s" x="345" y="428" text-anchor="middle">no recovery in time</text><text class="s" x="345" y="446" text-anchor="middle">exception raised again</text>
</svg>
<figcaption>A fault does not kill the engine at once: the sentinel cleans up, reports status, and waits for a recovery command.</figcaption>
</figure>

`WatchdogConfig` and `vllm/utils/watch_dog.py` are related: `start_watch_dog()` starts a thread that dumps stacks if a process makes no progress for `timeout` seconds, when `dump_dir` is set.

### 16. Snapshot and preload (fast restart)

These two features cut start-up time. Both are CLI subcommands (`vllm/entrypoints/cli/snapshot.py`, `vllm/entrypoints/cli/preload.py`).

**Snapshot** (`vllm/snapshot/`): `create_snapshot()` in `controller.py` launches a child engine. It waits until it is ready and gets an "oracle" (a known output for a test prompt). Then `LocalSnapshotTools.dump()` in `runtime.py` freezes the whole process tree with CRIU and `cuda-checkpoint`. It writes a `SnapshotManifest` (`manifest.py`). `restore_snapshot()` checks that the machine identity matches (`validate_identity()`), restores the tree, releases it at a barrier, and compares a new oracle to the stored one (`oracles_match()` in `types.py`). `attachments.py` carries generated files (for example compile caches) that the image opens by path.

**Preload** (`vllm/preload/`): `WeightCacheDaemon` in `daemon.py` runs one process per GPU. It holds post-quantized, TP-sharded weights in GPU memory. An engine started with `--load-format ipc_cache` maps these weights zero-copy over a Unix domain socket (`protocol.py`, `ipc_backends/`). `warmup_cache/` stores compile and FlashInfer autotune artifacts. `weight_seed/` and `transport.py` let daemons seed each other. `model_share.py` → `ModelShareEngine` shares post-processed weights (related to `ModelShareConfig`).

### 17. Small top-level modules

- `connections.py`: `HTTPConnection` wraps `requests` and `aiohttp`. It enforces size limits (`HTTPResponseSizeExceededError`, `MediaDownloadSizeExceededError`), per-request download budgets, read deadlines, and retries on retryable errors. `global_http_connection` is the shared instance used by media loading.
- `collect_env.py`: gathers OS, compiler, CUDA/ROCm/XPU, GPU, Python package versions, and env vars. It prints only variables that are in `envs.environment_variables` or start with known prefixes (`TORCH`, `NCCL`, ...). It hides values whose names contain `secret`, `token`, `api`, `access`, `password` (not confirmed in detail; the term list is in `get_env_vars()`).
- `version.py`: reads `__version__` from the generated `_version.py`, or falls back to `"dev"`. `_prev_minor_version_was()` supports `--show-hidden-metrics-for-version`, which re-enables metrics deprecated in the previous minor version.
- `exceptions.py`: `VLLMError` is the base. `VLLMClientError` maps to HTTP 4xx, `VLLMServerError` to 5xx. `GracefulHTTPError` carries its own status: `QueueOverflowError` (503), `MaxQueuedTokensError`, `ProfilerAlreadyActiveError`, `EngineFaultedError`.

### 18. Map of `vllm/utils/`

| File | Notable helpers |
|---|---|
| `argparse_utils.py` | `FlexibleArgumentParser`, `human_readable_int`, `SortedHelpFormatter` |
| `async_utils.py` | `make_async`, `run_in_loop`, `cancel_task_threadsafe` |
| `cache.py` | `LRUCache` with stats (`CacheInfo`) |
| `collection_utils.py` | `is_list_of`, `chunk_list`, `flatten_2d_lists`, `full_groupby`, `common_prefix` |
| `counter.py` | `Counter`, `AtomicCounter` |
| `func_utils.py` | `run_once`, `supports_kw`, `get_allowed_kwarg_only_overrides` |
| `gc_utils.py` | `freeze_gc_heap`, `freeze_gc_for_cudagraph_capture`, `GCDebugger` (`VLLM_GC_DEBUG`) |
| `hashing.py` | `sha256`, `sha256_cbor`, `xxhash`, `get_hash_fn_by_name` (prefix-cache block hashes) |
| `import_utils.py` | `resolve_obj_by_qualname`, `import_from_path`, `PlaceholderModule` for optional deps |
| `math_utils.py` | `cdiv`, `round_up`, `next_power_of_2` |
| `mem_utils.py`, `mem_constants.py` | `MemorySnapshot`, `DeviceMemoryProfiler`, constants like `GiB_bytes` |
| `network_utils.py` | `get_ip`, `get_open_port`, `get_distributed_init_method`, `make_zmq_socket` |
| `system_utils.py` | `get_mp_context` (fork or spawn), `update_environment_variables`, `set_env_var` |
| `torch_utils.py` | `STR_DTYPE_TO_TORCH_DTYPE`, `set_default_torch_dtype`, `available_cpu_count`, `direct_register_custom_op` |
| `platform_utils.py` | `cuda_is_initialized`, `is_pin_memory_available`, `is_uva_available` |
| `numa_utils.py`, `numa_wrapper.sh`, `cpu_resource_utils.py`, `ompmultiprocessing.py` | NUMA/CPU binding for workers |
| `nccl.py`, `vmm_driver.py`, `extensible_tensor.py`, `host_memory.py` | NCCL library lookup, CUDA/HIP virtual memory, growable device buffers, host memory pinning |
| `deep_gemm.py`, `flashinfer.py`, `b12x.py`, `hpc.py`, `humming.py`, `mistral.py` | compatibility wrappers for optional libraries |
| `gpu_sync_debug.py`, `jit_monitor.py`, `nvtx_pytorch_hooks.py` | find hidden GPU syncs (`VLLM_GPU_SYNC_CHECK`), unexpected JIT compiles, NVTX layer markers |
| `watch_dog.py` | `ThreadedWatchDog`, `start_watch_dog` |
| `serial_utils.py`, `sparse_utils.py`, `tensor_schema.py`, `jsontree.py` | tensor base64/binary encoding, safe tensor decode, shape checks, nested JSON maps |
| `registry.py` | `ExtensionManager` (named class registry) |
| `cuda_process_checkpoint.py` | `cuda-checkpoint` calls in a separate interpreter (for snapshots) |
| `diffusion.py`, `multi_stream_utils.py`, `print_utils.py`, `tqdm_utils.py`, `pyzes_utils.py`, `file_utils.py`, `torch_version.py` | small single-purpose helpers |
| `__init__.py` | `random_uuid`, `length_from_prompt_token_ids_or_embeds`, `is_moe_layer` |

## Key data structures

### The config tree

```mermaid
flowchart LR
    accTitle: The config tree
    accDescr: Flowchart: VllmConfig; ModelConfig; MultiModalConfig; PoolerConfig; ModelArchitectureConfig; CacheConfig; ...
    VC["VllmConfig"] --> MC["ModelConfig"]
    MC --> MMC["MultiModalConfig"]
    MC --> POC["PoolerConfig"]
    MC --> MAC["ModelArchitectureConfig"]
    VC --> CAC["CacheConfig"]
    VC --> PAC["ParallelConfig"]
    PAC --> EPLB["EPLBConfig"]
    PAC --> FTC["FaultToleranceConfig"]
    VC --> SCC["SchedulerConfig"]
    VC --> DEV["DeviceConfig and LoadConfig"]
    VC --> OFF["OffloadConfig uva and prefetch"]
    VC --> ATT["AttentionConfig and HiSparseConfig"]
    VC --> COC["CompilationConfig"]
    COC --> PSC["PassConfig"]
    VC --> KEC["KernelConfig and IrOpPriorityConfig"]
    VC --> SPC["SpeculativeConfig draft Model and Parallel"]
    VC --> LOC["LoRAConfig"]
    VC --> OBS["ObservabilityConfig LoggingConfig ProfilerConfig"]
    VC --> KVT["KVTransferConfig KVEventsConfig"]
    VC --> ECT["ECTransferConfig ECEventsConfig EncoderCacheManagerConfig"]
    VC --> OTH["Mamba Engram AuxOutput StructuredOutputs Reasoning"]
    VC --> MISC["Watermark Diffusion ModelShare WeightTransfer Watchdog"]
    VC --> QC["quant_config QuantizationConfig"]
```

### `VllmConfig` fields (`vllm/config/vllm.py`)

| Field | Type | Default / note |
|---|---|---|
| `model_config` | `ModelConfig` | `None` until set; nearly always given |
| `cache_config`, `parallel_config`, `scheduler_config`, `device_config`, `load_config`, `offload_config`, `attention_config`, `aux_output_config`, `mamba_config`, `kernel_config`, `structured_outputs_config`, `observability_config`, `logging_config`, `compilation_config`, `profiler_config`, `ec_manager_config`, `watchdog_config` | sub-configs | default factory (always present) |
| `lora_config`, `speculative_config`, `engram_config`, `watermark_config`, `diffusion_config`, `kv_transfer_config`, `kv_events_config`, `ec_events_config`, `ec_transfer_config`, `reasoning_config`, `model_share_config`, `weight_transfer_config` | optional sub-configs | `None` means feature off |
| `quant_config` | `QuantizationConfig | None` | built in `__post_init__` from model and load configs |
| `additional_config` | `dict` or `SupportsCompileFactors` | free space for platform plugins |
| `instance_id` | `str` | set from `time.time_ns()` |
| `optimization_level` | `OptimizationLevel` | `O2` |
| `performance_mode` | `balanced`/`interactivity`/`throughput` | `balanced` |
| `num_hash_lookahead_tokens` | `int` | `init=False`, resolved last |
| `shutdown_timeout` | `int` | `0`, `ge=0` |

### Observability config (`vllm/config/observability.py`)

| Field | Meaning |
|---|---|
| `show_hidden_metrics_for_version` | Re-enable metrics hidden since that version |
| `otlp_traces_endpoint` | OTel collector URL |
| `collect_detailed_traces` | Modules for detailed traces; needs the endpoint |
| `per_request_spec_decode_metrics` | `none`/`summary`/`detailed`; needs spec decode |
| `kv_cache_metrics`, `kv_cache_metrics_sample` | KV block residency histograms and sample rate (0 to 1] |
| `custom_histogram_buckets` | Override histogram bucket families |
| `cudagraph_metrics`, `enable_mfu_metrics`, `enable_mm_processor_stats` | Extra metric families |
| `enable_logging_iteration_details` | Log per-iteration batch details |
| `enable_layerwise_nvtx_tracing` | Deprecated; only marks compiled model calls |
| `jit_monitor_mode`, `jit_monitor_verbose` | Warn or error on JIT compile during inference |

### Stats classes (`vllm/v1/metrics/stats.py`)

| Class | Where made | Main fields |
|---|---|---|
| `SchedulerStats` | engine core, `Scheduler.make_stats()` | `num_running_reqs`, `num_waiting_reqs`, `num_preempted_reqs`, `kv_cache_usage`, `prefix_cache_stats`, `spec_decoding_stats`, `kv_connector_stats`, `cudagraph_stats`, `perf_stats`, `kv_cache_eviction_events` |
| `PrefixCacheStats` | KV cache manager | `requests`, `queries`, `hits`, `preempted_*`, `hits_by_source`, `reset` |
| `RequestStateStats` | frontend, one per request | `arrival_time`, `queued_ts`, `scheduled_ts`, `first_token_ts`, `last_token_ts`, `num_generation_tokens`, `num_preemptions`, `first_token_latency` |
| `IterationStats` | frontend, one per output batch | `iteration_timestamp`, `num_generation_tokens`, `prompt_token_stats`, `time_to_first_tokens_iter`, `inter_token_latencies_iter`, `finished_requests` |
| `FinishedRequestStats` | frontend, on finish | `finish_reason`, `e2e_latency`, `queued_time`, `prefill_time`, `decode_time`, `inference_time`, `mean_time_per_output_token`, token counts |
| `CachingMetrics` | logging logger | sliding window of last 1000 requests, `hit_rate` |
| `SpecDecodingStats` (`v1/spec_decode/metrics.py`) | scheduler | `num_drafts`, `num_draft_tokens`, `num_accepted_tokens`, `num_verified_tokens`, per-position lists |

### Logger classes (`vllm/v1/metrics/loggers.py`)

| Class | Role |
|---|---|
| `StatLoggerBase` | Abstract: `record()`, `log()`, `log_engine_initialized()`, `record_sleep_state()` |
| `AggregateStatLoggerBase` | Base for loggers over many DP engines; optional `record_admission_rejection()` |
| `LoggingStatLogger` | Periodic text log line per engine |
| `AggregatedLoggingStatLogger` | One text line summed over engines |
| `PerEngineStatLoggerAdapter` | Wraps a per-engine logger class for many engines |
| `PrometheusStatLogger` | All `vllm:*` Prometheus metrics with `model_name` and `engine` labels |
| `StatLoggerManager` | Fan-out of `record()`/`log()` to all loggers |

## Pseudocode

### Config build (simplified)

```python
# Simplified from vllm/engine/arg_utils.py and vllm/config/vllm.py
def create_engine_config(args: EngineArgs, usage_context) -> VllmConfig:
    configure_logging_if_needed(args.create_logging_config())
    current_platform.pre_register_and_update()
    device = DeviceConfig(device=current_platform.device_type)
    model = args.create_model_config()            # loads HF config
    args._set_default_chunked_prefill_and_prefix_caching_args(model)
    cache = CacheConfig(block_size=args.block_size,
                        gpu_memory_utilization=args.gpu_memory_utilization, ...)
    parallel = ParallelConfig(tensor_parallel_size=args.tensor_parallel_size, ...)
    args._set_default_max_num_seqs_and_batched_tokens_args(usage_context, model)
    sched = SchedulerConfig(max_num_seqs=args.max_num_seqs, ...)
    return VllmConfig(model_config=model, cache_config=cache,
                      parallel_config=parallel, scheduler_config=sched,
                      device_config=device, ...)   # runs __post_init__

class VllmConfig:
    def __post_init__(self):
        self.try_verify_and_update_config()        # per-arch model hooks
        self.model_config.verify_with_parallel_config(self.parallel_config)
        if self.model_config.enforce_eager:
            self.compilation_config.mode = CompilationMode.NONE
            self.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        current_platform.apply_config_platform_defaults(self)
        self._apply_optimization_level_defaults(
            OPTIMIZATION_LEVEL_TO_CONFIG[self.optimization_level])
        self._set_cudagraph_sizes()
        current_platform.check_and_update_config(self)  # platform last word
        assert_runtime_defaults_resolved(self)          # no sentinel left
```

### RuntimeDefault fill (simplified)

```python
# Simplified from vllm/config/utils.py and VllmConfig._set_config_default
_RUNTIME_DEFAULT = object()          # really a falsy sentinel class

def set_default(cfg_root, obj, key, value):
    if getattr(obj, key) is _RUNTIME_DEFAULT:          # user did not set it
        setattr(obj, key, value(cfg_root) if callable(value) else value)

def apply_level(cfg_root, obj, defaults: dict):
    for key, value in defaults.items():
        cur = getattr(obj, key, None)
        if isinstance(value, dict) and is_dataclass(cur):
            apply_level(cfg_root, cur, value)            # recurse into sub-config
        else:
            set_default(cfg_root, obj, key, value)
```

### Lazy env vars (simplified)

```python
# Simplified from vllm/envs.py
environment_variables = {
    "VLLM_LOGGING_LEVEL": lambda: os.getenv("VLLM_LOGGING_LEVEL", "INFO").upper(),
    "VLLM_PLUGINS": lambda: None if "VLLM_PLUGINS" not in os.environ
                    else os.environ["VLLM_PLUGINS"].split(","),
}

def __getattr__(name):                 # module-level: envs.VLLM_X calls this
    if name in environment_variables:
        return environment_variables[name]()   # read os.environ now
    raise AttributeError(name)

def enable_envs_cache():               # called once the engine is up
    global __getattr__
    __getattr__ = functools.cache(__getattr__)
    for key in environment_variables:
        __getattr__(key)               # freeze all values
```

### Plugin loading (simplified)

```python
# Simplified from vllm/plugins/__init__.py
plugins_loaded = False

def load_plugins_by_group(group):
    allowed = envs.VLLM_PLUGINS        # None means "all"
    out = {}
    for ep in importlib.metadata.entry_points(group=group):
        if allowed is None and group == "vllm.endpoint_plugins":
            continue                   # endpoint plugins are opt-in
        if allowed is None or ep.name in allowed:
            try:
                out[ep.name] = ep.load()
            except Exception:
                logger.exception("Failed to load plugin %s", ep.name)
    return out

def load_general_plugins():
    global plugins_loaded
    if plugins_loaded:
        return
    plugins_loaded = True
    for fn in load_plugins_by_group("vllm.general_plugins").values():
        fn()                           # e.g. ModelRegistry.register_model(...)
```

### Latency metrics (simplified)

```python
# Simplified from IterationStats in vllm/v1/metrics/stats.py
def update_from_output(it, out, engine_ts, is_prefilling, rs):
    if is_prefilling:
        ttft = it.iteration_timestamp - rs.arrival_time      # wall clock
        it.time_to_first_tokens_iter.append(ttft)
        rs.first_token_ts = engine_ts
    else:
        it.inter_token_latencies_iter.append(engine_ts - rs.last_token_ts)
    rs.last_token_ts = engine_ts
    rs.num_generation_tokens += len(out.new_token_ids)

def on_finish(it, rs):
    queued  = rs.scheduled_ts - rs.queued_ts
    prefill = rs.first_token_ts - rs.scheduled_ts
    decode  = rs.last_token_ts - rs.first_token_ts
    n = rs.num_generation_tokens - 1
    tpot = decode / n if n > 0 else 0               # first token not counted
    e2e = it.iteration_timestamp - rs.arrival_time
    return e2e, queued, prefill, decode, tpot
```

### Prefix cache hit rate window (simplified)

```python
# Simplified from CachingMetrics in vllm/v1/metrics/stats.py
class CachingMetrics:
    def __init__(self, max_recent_requests=1000):
        self.q = deque(); self.req = self.total = self.hit = 0
        self.max = max_recent_requests
    def observe(self, s):              # s: PrefixCacheStats from one step
        if s.reset: self.__init__(self.max)
        if s.requests == 0: return
        self.q.append((s.requests, s.queries, s.hits))
        self.req += s.requests; self.total += s.queries; self.hit += s.hits
        while len(self.q) > 1 and self.req > self.max:
            r, qy, h = self.q.popleft()
            self.req -= r; self.total -= qy; self.hit -= h
    @property
    def hit_rate(self):
        return 0.0 if self.total == 0 else self.hit / self.total
```

## Knobs

| Knob | Kind | Read where |
|---|---|---|
| `--config file.yaml` | CLI | `FlexibleArgumentParser._pull_args_from_config()` |
| `-O0`…`-O3`, `--optimization-level` | CLI → `VllmConfig.optimization_level` | `VllmConfig._apply_optimization_level_defaults()` |
| `--performance-mode` | CLI → `VllmConfig.performance_mode` | `EngineArgs` batch defaults |
| `-cc` / `--compilation-config`, dotted `-cc.x=y` | CLI → `CompilationConfig` | `VllmConfig.__post_init__`, compilation |
| `--enforce-eager` | CLI → `ModelConfig.enforce_eager` | `VllmConfig.__post_init__` sets compile and cudagraph modes to NONE |
| `--async-scheduling` / `--no-async-scheduling` | CLI → `SchedulerConfig.async_scheduling` | `VllmConfig.__post_init__` |
| `--log-level`, `--logging-config` | CLI → `LoggingConfig` | `create_logging_config()`, `logger.configure_logging()` |
| `--disable-log-stats` | CLI → `EngineArgs.disable_log_stats` | `AsyncLLM.from_engine_args()` sets `log_stats` |
| `--enable-log-requests` | CLI → `AsyncEngineArgs` | request logging in the frontend |
| `--otlp-traces-endpoint`, `--collect-detailed-traces` | CLI → `ObservabilityConfig` | `AsyncLLM.__init__` → `init_tracer()` |
| `--kv-cache-metrics`, `--kv-cache-metrics-sample` | CLI → `ObservabilityConfig` | KV cache metrics collector, `PrometheusStatLogger` |
| `--custom-histogram-buckets` | CLI → `ObservabilityConfig` | Prometheus histogram creation |
| `--show-hidden-metrics-for-version` | CLI → `ObservabilityConfig` | `PrometheusStatLogger.show_hidden_metrics` |
| `--enable-mfu-metrics`, `--cudagraph-metrics` | CLI → `ObservabilityConfig` | perf and CUDA graph stats |
| `--per-request-spec-decode-metrics` | CLI → `ObservabilityConfig` | requires `--speculative-config` |
| `--profiler-config` | CLI → `ProfilerConfig` | `create_worker_profiler()` in workers |
| `--watchdog-config` | CLI → `WatchdogConfig` | `start_watch_dog()` |
| `--enable-fault-tolerance`, `--fault-tolerance-config` | CLI → `ParallelConfig` | `EngineCoreSentinel` |
| `--additional-config` | CLI → `VllmConfig.additional_config` | platform plugins; hashed into compile factors |
| `VLLM_PLUGINS` | env | `plugins_to_load()` |
| `VLLM_LOG_STATS_INTERVAL` | env | server stats loop, `LLMEngine` |
| `VLLM_LOGGING_LEVEL`, `VLLM_CONFIGURE_LOGGING`, `VLLM_LOGGING_CONFIG_PATH` | env | `logger._configure_vllm_root_logger()`, `LoggingConfig` defaults |
| `VLLM_NO_USAGE_STATS`, `VLLM_DO_NOT_TRACK` | env | `is_usage_stats_enabled()` |
| `VLLM_COMPUTE_NANS_IN_LOGITS` | env | `IterationStats`, `vllm:corrupted_requests` |
| `VLLM_STARTUP_TIMING_DIR` | env | `tracing/startup_timing.py` |
| `PROMETHEUS_MULTIPROC_DIR` | env (prometheus_client) | `setup_multiprocess_prometheus()` |
| `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL` | env (OTel) | `get_span_exporter()` |
| `TORCH_COMPILE_DISABLE` | env (torch) | `VllmConfig.__post_init__` |

## How it connects

- **From the CLI and API layer (section on entrypoints):** `vllm/entrypoints/cli/serve.py` and `vllm/entrypoints/launchers/api_server/entry.py` call `AsyncEngineArgs.from_cli_args()` and `create_engine_config()`. The `LLM` class builds `EngineArgs` from Python kwargs.
- **To the engine core (engine section):** `VllmConfig` is passed to `EngineCoreProc`. The scheduler reads `scheduler_config`, `cache_config`, `speculative_config`. The engine core calls `load_general_plugins()` and `enable_envs_cache()`.
- **To workers and model runner:** `VllmConfig` is passed in process kwargs. `set_current_vllm_config()` lets layers and custom ops read it. The compilation system hashes `VllmConfig.compile_factors()` and `envs.compile_factors()` for its cache key (`vllm/compilation/caching.py`).
- **To platforms:** `current_platform.apply_config_platform_defaults()` and `check_and_update_config()` change the config. Platform plugins choose the platform class.
- **From model code:** `MODELS_CONFIG_MAP[arch].verify_and_update_config()` lets a model adjust configs during `__post_init__`.
- **From the scheduler and KV cache manager:** `SchedulerStats` (KV usage, prefix hits, spec decode stats) flows to the frontend in `EngineCoreOutputs`.
- **From the output processor:** `IterationStats` and OTel spans are built in the frontend. `StatLoggerManager` publishes to logs, Prometheus and custom plugins.
- **To operators:** `/metrics`, `/start_profile`, `/stop_profile`, log lines, OTel traces, `vllm collect-env` output.

## Not confirmed

- The exact behaviour of `get_env_vars()` in `collect_env.py` for hiding secret values: I saw the `secret_terms` tuple but did not read the full masking logic.
- `ObservabilityConfig.collect_model_forward_time` and `collect_model_execute_time` exist as properties, but I found no reader outside `vllm/config/` at this commit (not confirmed whether detailed model-time traces are still produced).
- The full list of steps inside `create_engine_config()` between `CacheConfig` and `VllmConfig` (about 600 lines) was skimmed, not read line by line; the order given is from the main construction calls.
- The internal phases of `LocalSnapshotTools` (CRIU and `cuda-checkpoint` command lines) in `snapshot/runtime.py` were not read in detail.
- The preload IPC backends (`preload/ipc_backends/`) and `weight_seed/` were identified by file names and module docstrings only.
- The `utils/` map lists confirmed top-level names only; the behaviour of each helper was not read in full.
